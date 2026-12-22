//! What stands between the server and its engine.
//!
//! An engine that fails says so: whoever waits for it gets [`Event::Failed`], and its health is `Failed`. Two
//! faults it cannot report. One that hangs in a call of the driver says nothing any more, and one that computes
//! the wrong tokens believes itself healthy. Somebody else notices ([`Guard::stalled`], the self-check of the
//! command line) and condemns the server ([`Guard::condemn`]). From then on it takes no request, and those it
//! has end with an error in the format of their endpoint, without a word from the engine: so a generation's
//! events go through the guard, which can end it by itself.
//!
//! The guard also knows what the machine has left. Where memory is taken from the system only when it is written
//! to, a long prompt could run the machine out of it in the middle of an answer; [`Memory`] refuses it before
//! it starts.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sparkplug_core::arch::StateGeometry;
use sparkplug_core::engine::{Engine, EngineStats, Event, GenerateRequest, Generation};
use sparkplug_core::ids::TokenId;
use sparkplug_core::telemetry::{MemInfo, ProcessMemory};
use sparkplug_core::{EngineError, Health, Rejected};
use tokio::sync::mpsc::{Receiver, Sender};
use tokio::sync::Notify;

use crate::errors::ENGINE_FAILED;
use crate::{ApiError, AppState, Outcome, TokenSource};

/// The engine as the server sees it. See the module.
pub struct Guard {
    engine: Arc<Engine>,
    verdict: Arc<Verdict>,
    memory: Option<Arc<Memory>>,
}

/// Why the server may not go on, once somebody has said so.
#[derive(Default)]
struct Verdict {
    why: OnceLock<String>,
    spoken: Notify,
}

impl Verdict {
    async fn spoken(&self) -> &str {
        loop {
            // Registered before the look, so that a verdict between the two still wakes this.
            let woken = self.spoken.notified();
            if let Some(why) = self.why.get() {
                return why;
            }
            woken.await;
        }
    }
}

/// Events on their way from the engine to a request, besides the ones the engine's own channel holds.
const PASSING: usize = 16;

impl Guard {
    pub fn new(engine: Arc<Engine>) -> Guard {
        Guard { engine, verdict: Arc::default(), memory: None }
    }

    /// Asks `memory` before every request.
    pub fn with_memory(self, memory: Memory) -> Guard {
        Guard { memory: Some(Arc::new(memory)), ..self }
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    pub fn memory(&self) -> Option<&Memory> {
        self.memory.as_deref()
    }

    /// The server may not go on, for the reason `why`: it takes no request from here on, and the open ones end
    /// with an error. The first reason stands. There is no way back but a new process.
    pub fn condemn(&self, why: impl Into<String>) {
        let _ = self.verdict.why.set(why.into());
        self.verdict.spoken.notify_waiters();
    }

    /// Why the server was condemned, if it was.
    pub fn verdict(&self) -> Option<&str> {
        self.verdict.why.get().map(String::as_str)
    }

    /// Resolves with the reason once the server is condemned, at once if it already is.
    pub async fn condemned(&self) -> String {
        self.verdict.spoken().await.to_owned()
    }

    /// The engine's health, which is `Failed` too once the server is condemned.
    pub fn health(&self) -> Health {
        match self.verdict() {
            Some(_) => Health::Failed,
            None => self.engine.health(),
        }
    }

    /// Resolves when the engine has had something to do for `limit` and has got nowhere, with what it looked
    /// like. `limit` has to be longer than anything the engine does without a sign of life: a pass over 8,192
    /// rows of a prompt, a prefix from the SSD.
    pub async fn stalled(&self, limit: Duration) -> String {
        let tick = (limit / 8).clamp(Duration::from_millis(1), Duration::from_secs(5));
        let (mut last, mut still) = (None, Duration::ZERO);
        loop {
            tokio::time::sleep(tick).await;
            let stats = self.engine.stats();
            let now = progress(&stats);
            // Counted in looks, not on the clock: a process that was stopped for an hour has not seen its
            // engine stand still for an hour.
            still = if now.is_some() && now == last { still + tick } else { Duration::ZERO };
            if still >= limit {
                return format!(
                    "the engine stands still: nothing has come of {} active and {} waiting requests for {:.0} s",
                    stats.active,
                    stats.queued,
                    still.as_secs_f64()
                );
            }
            last = now;
        }
    }

    /// Hands a request to the engine, and puts the guard between the two.
    fn take(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        if self.verdict().is_some() {
            return Err(Rejected::NotAccepting);
        }
        let promise = match &self.memory {
            Some(memory) => match memory.admit(req.prompt.len(), req.max_new_tokens) {
                Ok(promise) => Some(promise),
                Err(short) => {
                    tracing::warn!(prompt_tokens = req.prompt.len(), "a request is refused: {short}");
                    why_no_place(Some(short));
                    // The server's way to say no for now: 429, and Retry-After.
                    return Err(Rejected::QueueFull);
                }
            },
            None => None,
        };
        why_no_place(None);
        let mut generation = self.engine.submit(req)?;
        let (to, passed_on) = tokio::sync::mpsc::channel(PASSING);
        let events = std::mem::replace(&mut generation.events, passed_on);
        tokio::spawn(pass_on(events, to, self.verdict.clone(), promise));
        Ok(generation)
    }
}

impl TokenSource for Guard {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        self.take(req)
    }

    fn submit_predicted(&self, req: GenerateRequest, prediction: &[TokenId]) -> Result<Generation, Rejected> {
        self.take(GenerateRequest { prediction: prediction.to_vec(), ..req })
    }

    fn ends_what_is_cancelled(&self) -> bool {
        true
    }
}

/// What changes whenever the engine gets anywhere; `None` if there is nothing for it to do.
fn progress(s: &EngineStats) -> Option<[u64; 7]> {
    (s.active + s.queued > 0).then_some([s.admitted, s.prefill_passes, s.steps, s.generated_tokens, s.completed, s.cancelled, s.failed])
}

/// Passes the events of a generation on: all of them, or up to the verdict, which ends every generation.
async fn pass_on(mut from: Receiver<Event>, to: Sender<Event>, verdict: Arc<Verdict>, mut promise: Option<Promise>) {
    let condemned = verdict.spoken();
    tokio::pin!(condemned);
    loop {
        let event = tokio::select! {
            biased;
            // What is wrong is in the log. The client can only come back later.
            _ = &mut condemned => Some(Event::Failed(EngineError::Device(ENGINE_FAILED.into()))),
            event = from.recv() => event,
        };
        // The channel ends without a last event if the engine's thread died: then so does this one.
        let Some(event) = event else { return };
        let last = matches!(event, Event::Finished { .. } | Event::Failed(_));
        match &mut promise {
            // Whoever comes back at the last event finds the room that this request had, as they find its slot.
            _ if last => promise = None,
            Some(promise) => promise.see(&event),
            None => {}
        }
        // Nobody is there for it any more: with the generation, the request is cancelled.
        if to.send(event).await.is_err() || last {
            return;
        }
    }
}

tokio::task_local! {
    /// Why the request at hand found no place, if it is not the queue that is full.
    static NO_PLACE: RefCell<Option<Shortage>>;
}

/// Notes it for [`no_place`]. Outside a request there is nobody to tell.
fn why_no_place(short: Option<Shortage>) {
    let _ = NO_PLACE.try_with(|why| why.replace(short));
}

/// Why the request at hand found no place, if it is not the queue that is full.
pub(crate) fn no_place() -> Option<Shortage> {
    NO_PLACE.try_with(RefCell::take).ok().flatten()
}

/// Runs the requests that need the engine: refuses them once the server is condemned, as the endpoints refuse
/// them when the engine has failed, and keeps the reason of a refusal for its answer.
pub(crate) async fn ask(State(s): State<AppState>, req: Request, next: Next) -> Response {
    if s.guard().verdict().is_some() {
        let error = ApiError::engine_failed();
        s.metrics().count(Outcome::Rejected);
        tracing::warn!(target: "sparkplug::request", outcome = "rejected", code = error.code, "{} rejected", req.uri().path());
        return error.into_response();
    }
    NO_PLACE.scope(RefCell::default(), next.run(req)).await
}

// ---------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------

/// Where memory stands, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Room {
    /// What the machine can still give without swapping (`MemAvailable`).
    pub available: u64,
    /// What this process has allocated and never written to. It cannot grow by more than that while nothing is
    /// allocated, and the serving path allocates nothing.
    pub untouched: u64,
}

impl Room {
    /// Now; `None` where the kernel does not say.
    pub fn read() -> Option<Room> {
        let (machine, own) = (MemInfo::read()?, ProcessMemory::read()?);
        Some(Room { available: machine.available, untouched: own.committed.saturating_sub(own.anonymous + own.swap) })
    }
}

/// Lets a request start only if the machine has the memory for its state.
///
/// It is for a backend that allocates the state of every slot at the start, but whose pages the system hands out
/// when they are written to: a server that began with room for everything can find that others have taken it.
/// Where the device takes its memory at the start (CUDA), a request needs none, and there is nothing to ask.
pub struct Memory {
    row: u64,
    ring: u64,
    checkpoint: u64,
    anchor_interval: u64,
    checkpoint_budget: u64,
    reserve: u64,
    room: Box<dyn Fn() -> Option<Room> + Send + Sync>,
    /// What the requests that have started may still take.
    promised: Mutex<u64>,
    refused: AtomicU64,
}

/// Rows of an answer that are counted before it starts. Few answers get longer, and most clients name no limit
/// at all; for those that do, there is the reserve, and the next request sees what they have taken.
const ANSWER_ROWS: u32 = 4_096;

/// Checkpoints a request keeps besides its anchors: two tails, and the grid positions before the end of the
/// prompt, at the end of the answer and where the prompt left the cached history.
const KEPT_CHECKPOINTS: u64 = 5;

/// The share of the reserve that is there for requests which take little (one part in so many).
const SMALL: u64 = 8;

impl Memory {
    /// For slots of `geometry`, whose checkpoints lie `anchor_interval` tokens apart and take
    /// `checkpoint_budget` bytes at most. `reserve` bytes of the machine's memory stay free.
    pub fn new(geometry: &StateGeometry, anchor_interval: u32, checkpoint_budget: u64, reserve: u64) -> Memory {
        Memory {
            row: u64::from(geometry.kv_layers) * u64::from(geometry.kv_row_bytes + geometry.index_key_bytes),
            ring: u64::from(geometry.ring_entries) * geometry.recurrent_bytes,
            checkpoint: geometry.recurrent_bytes,
            anchor_interval: anchor_interval.into(),
            checkpoint_budget,
            reserve,
            room: Box::new(Room::read),
            promised: Mutex::new(0),
            refused: AtomicU64::new(0),
        }
    }

    /// Asks `room` instead of the kernel.
    pub fn with_room(self, room: impl Fn() -> Option<Room> + Send + Sync + 'static) -> Memory {
        Memory { room: Box::new(room), ..self }
    }

    pub fn reserve(&self) -> u64 {
        self.reserve
    }

    /// Bytes that the requests that have started may still take.
    pub fn promised(&self) -> u64 {
        *self.promised.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Requests that were refused.
    pub fn refused(&self) -> u64 {
        self.refused.load(Relaxed)
    }

    /// What the state of `rows` tokens takes in a slot: KV rows, the ring, checkpoints.
    fn state(&self, rows: u64) -> u64 {
        let anchors = rows.checked_div(self.anchor_interval).unwrap_or(0);
        rows * self.row + self.ring + ((anchors + KEPT_CHECKPOINTS) * self.checkpoint).min(self.checkpoint_budget)
    }

    fn admit(self: &Arc<Self>, prompt: usize, answer: u32) -> Result<Promise, Shortage> {
        let prompt = self.state(prompt as u64);
        let answer = u64::from(answer.min(ANSWER_ROWS)) * self.row;
        // Held over the look, or two requests would be given the same room.
        let mut promised = self.promised.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(room) = (self.room)() {
            let takes = (*promised + prompt + answer).min(room.untouched);
            if takes > self.reserve / SMALL && takes + self.reserve > room.available {
                self.refused.fetch_add(1, Relaxed);
                return Err(Shortage { needs: prompt + answer, takes, reserve: self.reserve, available: room.available });
            }
        }
        *promised += prompt + answer;
        Ok(Promise { memory: self.clone(), prompt, answer })
    }
}

/// The room a request was given, as far as it has not taken it yet. Goes back when this is dropped.
struct Promise {
    memory: Arc<Memory>,
    prompt: u64,
    answer: u64,
}

impl Promise {
    fn give_back(&self, bytes: u64) {
        *self.memory.promised.lock().unwrap_or_else(PoisonError::into_inner) -= bytes;
    }

    /// What a request has written the kernel counts by itself.
    fn see(&mut self, event: &Event) {
        let written = match event {
            Event::Started { .. } => std::mem::take(&mut self.prompt),
            Event::Tokens { ids, .. } => {
                let rows = (ids.len() as u64 * self.memory.row).min(self.answer);
                self.answer -= rows;
                rows
            }
            _ => 0,
        };
        self.give_back(written);
    }
}

impl Drop for Promise {
    fn drop(&mut self) {
        self.give_back(self.prompt + self.answer);
    }
}

/// Why a request may not start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shortage {
    /// What the state of the request takes at most.
    needs: u64,
    /// By how much the process may grow with it, and with what the others were promised.
    takes: u64,
    reserve: u64,
    available: u64,
}

impl std::fmt::Display for Shortage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |bytes: u64| bytes >> 20;
        write!(
            f,
            "its state takes up to {} MiB; with it the server may grow by {} MiB, and {} MiB have to stay free, of {} MiB available",
            mib(self.needs),
            mib(self.takes),
            mib(self.reserve),
            mib(self.available)
        )
    }
}

#[cfg(test)]
mod tests {
    use sparkplug_core::engine::request::Usage;
    use sparkplug_core::engine::{FinishReason, Timings};

    use super::*;

    const MIB: u64 = 1 << 20;

    /// NemoChonk-Nano's: 5,940 bytes a token, a ring of 4 states, states of 27.1 MiB.
    fn nano() -> StateGeometry {
        StateGeometry { kv_layers: 9, kv_row_bytes: 528, index_key_bytes: 132, recurrent_bytes: 28_409_856, checkpoint_grid: 64, ring_entries: 4 }
    }

    fn tokens(n: u32) -> Event {
        Event::Tokens { ids: (0..n).collect(), logprobs: None }
    }

    fn last() -> Event {
        Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }
    }

    fn memory(reserve: u64, room: Room) -> (Arc<Memory>, Arc<Mutex<Room>>) {
        let room = Arc::new(Mutex::new(room));
        let shown = room.clone();
        (Arc::new(Memory::new(&nano(), 4_096, 4 << 30, reserve).with_room(move || Some(*shown.lock().unwrap()))), room)
    }

    #[test]
    fn a_request_takes_rows_a_ring_and_checkpoints() {
        let (m, _) = memory(0, Room { available: 0, untouched: 0 });
        let (row, state) = (9 * (528 + 132), 28_409_856);
        assert_eq!(m.state(1), row + 4 * state + 5 * state);
        assert_eq!(m.state(131_072), 778_567_680 + 4 * state + (32 + 5) * state, "an anchor every 4,096 tokens");
        // The budget bounds the checkpoints of all slots together.
        let tight = Memory::new(&nano(), 4_096, 2 * state, 0);
        assert_eq!(tight.state(131_072), 778_567_680 + 4 * state + 2 * state);
        let no_anchors = Memory::new(&nano(), 0, 4 << 30, 0);
        assert_eq!(no_anchors.state(131_072), 778_567_680 + 4 * state + 5 * state);
    }

    #[test]
    fn a_long_prompt_is_refused_where_a_short_one_still_fits() {
        // 3 GiB free, of which 2 GiB are to stay.
        let (m, room) = memory(2048 * MIB, Room { available: 3072 * MIB, untouched: 20_480 * MIB });
        let short = m.admit(200, 100).unwrap();
        drop(short);
        let refused = m.admit(131_000, 71).map(drop).unwrap_err();
        assert_eq!((refused.needs, refused.takes), (refused.takes, m.state(131_000) + 71 * m.row));
        assert_eq!(
            refused.to_string(),
            "its state takes up to 1826 MiB; with it the server may grow by 1826 MiB, and 2048 MiB have to stay free, of 3072 MiB available"
        );
        assert_eq!((m.refused(), m.promised()), (1, 0), "a refused request is promised nothing");
        room.lock().unwrap().available = 4096 * MIB;
        assert!(m.admit(131_000, 71).is_ok());
    }

    #[test]
    fn room_is_given_once_and_comes_back_with_what_was_not_written() {
        let (m, room) = memory(1024 * MIB, Room { available: 3072 * MIB, untouched: 20_480 * MIB });
        let mut first = m.admit(131_000, 71).unwrap();
        let all = m.promised();
        assert_eq!(all, m.state(131_000) + 71 * m.row);
        assert!(m.admit(131_000, 71).is_err(), "the same room twice");
        // It has written its prompt: the kernel says so, and the promise is what is left of the answer.
        first.see(&Event::Started { prompt_tokens: 131_000, cached_tokens: 0, queue_wait: Duration::ZERO });
        assert_eq!(m.promised(), 71 * m.row);
        first.see(&tokens(3));
        assert_eq!(m.promised(), 68 * m.row);
        *room.lock().unwrap() = Room { available: 1246 * MIB, untouched: 18_000 * MIB };
        assert!(m.admit(131_000, 71).is_err(), "and what it wrote is not free");
        // An answer may get longer than what was counted for it.
        for _ in 0..100 {
            first.see(&tokens(1));
        }
        assert_eq!(m.promised(), 0);
        drop(first);
        assert_eq!(m.promised(), 0);
    }

    /// On a server that has run for a while every page of the state is there: a request needs nothing, however
    /// long it is and however little is free.
    #[test]
    fn a_process_that_cannot_grow_is_not_held_up() {
        let (m, room) = memory(2048 * MIB, Room { available: 100 * MIB, untouched: 200 * MIB });
        assert!(m.admit(131_000, 71).is_ok());
        room.lock().unwrap().untouched = 300 * MIB;
        assert!(m.admit(131_000, 71).is_err());
        // Where the kernel says nothing there is nothing to go by.
        let blind = Arc::new(Memory::new(&nano(), 4_096, 4 << 30, 2048 * MIB).with_room(|| None));
        assert!(blind.admit(131_000, 71).is_ok());
    }

    #[test]
    fn an_answer_without_a_limit_counts_as_one_of_4096_tokens() {
        let (m, _) = memory(0, Room { available: 1 << 40, untouched: 1 << 40 });
        let open = m.admit(100, 130_972).unwrap();
        assert_eq!(m.promised(), m.state(100) + 4_096 * m.row);
        drop(open);
        assert_eq!(m.promised(), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_running_process_has_room() {
        let room = Room::read().unwrap();
        assert!(room.available > 0 && room.untouched > 0, "{room:?}");
    }

    #[tokio::test]
    async fn events_pass_in_order_up_to_the_last_or_the_verdict() {
        let verdict = Arc::new(Verdict::default());
        let pass = |n| {
            let (engine, from) = tokio::sync::mpsc::channel(n);
            let (to, request) = tokio::sync::mpsc::channel(1);
            (engine, request, tokio::spawn(pass_on(from, to, verdict.clone(), None)))
        };
        let (engine, mut request, passing) = pass(8);
        for event in [tokens(1), tokens(1), last()] {
            engine.try_send(event).unwrap();
        }
        assert_eq!((request.recv().await, request.recv().await), (Some(tokens(1)), Some(tokens(1))));
        assert_eq!((request.recv().await, request.recv().await), (Some(last()), None));
        passing.await.unwrap();
        // The engine's thread is gone, and has said nothing.
        let (engine, mut request, _) = pass(8);
        drop(engine);
        assert_eq!(request.recv().await, None);
        // The request is gone: the engine's channel closes, so that it notices.
        let (engine, request, passing) = pass(8);
        drop(request);
        engine.send(tokens(1)).await.unwrap();
        passing.await.unwrap();
        assert!(engine.is_closed());
        // The verdict ends one that is waiting for the engine, and one that comes later.
        let (_silent, mut request, passing) = pass(8);
        tokio::task::yield_now().await;
        assert!(!passing.is_finished());
        verdict.why.set("test".into()).unwrap();
        verdict.spoken.notify_waiters();
        let failed = Some(Event::Failed(EngineError::Device(ENGINE_FAILED.into())));
        assert_eq!((request.recv().await, request.recv().await), (failed.clone(), None));
        let (engine, mut request, _) = pass(8);
        engine.try_send(tokens(1)).unwrap();
        assert_eq!(request.recv().await, failed, "what the engine says does not count any more");
    }

    #[test]
    fn an_engine_without_work_does_not_stand_still() {
        let idle = EngineStats { steps: 7, ..Default::default() };
        assert_eq!(progress(&idle), None);
        let busy = EngineStats { active: 1, ..idle };
        let further = [
            EngineStats { steps: 8, ..busy.clone() },
            EngineStats { prefill_passes: 1, ..busy.clone() },
            EngineStats { admitted: 1, ..busy.clone() },
            EngineStats { cancelled: 1, ..busy.clone() },
        ];
        assert!(progress(&busy).is_some() && further.iter().all(|s| progress(s) != progress(&busy)));
        let more_waiting = EngineStats { queued: 3, submitted: 3, rejected_queue_full: 9, ..busy.clone() };
        assert_eq!(progress(&more_waiting), progress(&busy), "requests that arrive are not the engine's doing");
    }
}

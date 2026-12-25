//! What stands between the server and its engine.
//!
//! An engine that fails says so: whoever waits for it gets [`Event::Failed`], and its health is `Failed`. Two
//! faults it cannot report. One that hangs in a call of the driver says nothing any more, and one that computes
//! the wrong tokens believes itself healthy. At most it notices that the logits of one request are not numbers, ends
//! that one, and goes on. Somebody else finds out ([`Guard::stalled`], [`Guard::self_check`]) and
//! condemns the server ([`Guard::condemn`]). From then on it takes no request, and those it has end with an error
//! in the format of their endpoint, without a word from the engine: so a generation's events go through the guard,
//! which can end it by itself.
//!
//! That serves a shutdown too. An engine that is told to stop ends its requests and is gone. But it saves
//! conversations only while it has no requests, and nobody can check what it has computed once it is gone. So the
//! guard ends the requests ([`Guard::close`], [`Guard::cut_off`]), and leaves an engine that still answers.
//!
//! The guard also knows what the machine has left. Where memory is taken from the system only when it is written
//! to, a long prompt could run the machine out of it in the middle of an answer; [`Memory`] refuses it before
//! it starts.
use std::cell::RefCell;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sparkplug_core::arch::StateGeometry;
use sparkplug_core::engine::{Engine, EngineStats, Event, GenerateRequest, Generation};
use sparkplug_core::ids::{RequestId, TokenId};
use sparkplug_core::telemetry::{MemInfo, ProcessMemory};
use sparkplug_core::{EngineError, Health, Rejected};
use tokio::sync::mpsc::{Receiver, Sender};
use tokio::sync::Notify;

use crate::errors::ENGINE_FAILED;
use crate::selfcheck::{KnownAnswer, SelfCheck};
use crate::{ApiError, AppState, Outcome, TokenSource};

/// The engine as the server sees it. See the module.
pub struct Guard {
    engine: Arc<Engine>,
    orders: Arc<Orders>,
    memory: Option<Arc<Memory>>,
    check: SelfCheck,
}

/// What ends requests that the engine would go on with. None of it is ever taken back.
#[derive(Default)]
struct Orders {
    /// Why the server may not go on: all of them.
    condemned: Order<String>,
    /// The server shuts down: those of clients that wait for a slot.
    closed: Order<()>,
    /// It has waited long enough: those of clients that have one.
    cut_off: Order<()>,
}

/// Given once, and heard by everybody who waits for it, also by those who come later.
struct Order<T> {
    given: OnceLock<T>,
    call: Notify,
}

impl<T> Default for Order<T> {
    fn default() -> Order<T> {
        Order { given: OnceLock::new(), call: Notify::new() }
    }
}

impl<T> Order<T> {
    fn give(&self, what: T) {
        let _ = self.given.set(what);
        self.call.notify_waiters();
    }

    fn get(&self) -> Option<&T> {
        self.given.get()
    }

    async fn heard(&self) -> &T {
        loop {
            // Registered before the look, so that an order between the two still wakes this.
            let called = self.call.notified();
            if let Some(what) = self.given.get() {
                return what;
            }
            called.await;
        }
    }
}

impl Orders {
    /// Resolves when request `id` of a client has to end because the server shuts down.
    async fn shutdown(&self, engine: &Engine, id: RequestId) {
        self.closed.heard().await;
        if !engine.is_queued(id) {
            self.cut_off.heard().await;
        }
    }
}

/// Whose a request is.
pub(crate) enum Whose {
    /// A client's, with the room it was promised where somebody counts it. It ends with the server.
    Client(Option<Promise>),
    /// The self-check's. It takes the memory it needs, reserve or not, and is heard for as long as the engine is.
    SelfCheck,
}

/// Events on their way from the engine to a request, besides the ones the engine's own channel holds.
const PASSING: usize = 16;

impl Guard {
    pub fn new(engine: Arc<Engine>) -> Guard {
        Guard { engine, orders: Arc::default(), memory: None, check: SelfCheck::default() }
    }

    /// Asks `memory` before every request.
    pub fn with_memory(self, memory: Memory) -> Guard {
        Guard { memory: Some(Arc::new(memory)), ..self }
    }

    /// Checks itself with prompts whose answers are `known` ([`Guard::self_check`]). `mark` tells how far a cache is
    /// that outlives this process; [`Guard::trusted`] gives back what it said. `None` if there is no such cache.
    pub fn with_known_answers(self, known: Vec<KnownAnswer>, mark: impl Fn() -> Option<u64> + Send + Sync + 'static) -> Guard {
        Guard { check: SelfCheck::new(known, Box::new(mark)), ..self }
    }

    pub(crate) fn check(&self) -> &SelfCheck {
        &self.check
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
        self.orders.condemned.give(why.into());
    }

    /// Why the server was condemned, if it was.
    pub fn verdict(&self) -> Option<&str> {
        self.orders.condemned.get().map(String::as_str)
    }

    /// Resolves with the reason once the server is condemned, at once if it already is.
    pub async fn condemned(&self) -> String {
        self.orders.condemned.heard().await.to_owned()
    }

    /// The server shuts down: it takes no request from here on, and says so, also to those that wait for a slot.
    /// The engine goes on with those that have one.
    pub fn close(&self) {
        self.orders.closed.give(());
    }

    /// Ends those that are left after [`Guard::close`], as an engine does that has to stop. This one can then save
    /// what it knows, and be asked for a last self-check.
    pub fn cut_off(&self) {
        self.orders.cut_off.give(());
    }

    /// The engine's health; `Failed` too once the server is condemned, and `Draining` once it is closed.
    pub fn health(&self) -> Health {
        match self.engine.health() {
            _ if self.verdict().is_some() => Health::Failed,
            Health::Ready | Health::Busy if self.orders.closed.get().is_some() => Health::Draining,
            health => health,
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

    /// Hands a request to the engine if the machine has the memory for it.
    fn take(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        let promise = match &self.memory {
            // Tokens that are dictated are those of the client's prompt, though the engine hears of an answer.
            Some(memory) => match memory.admit(req.prompt.len(), req.dictated, req.max_new_tokens.saturating_sub(req.dictated)) {
                Ok(promise) => Some(promise),
                Err(short) => {
                    why_no_place(Some(Refusal { short, prompt_tokens: req.prompt.len() + req.dictated as usize, memory: memory.clone() }));
                    // The server's way to say no for now: 429, and Retry-After.
                    return Err(Rejected::QueueFull);
                }
            },
            None => None,
        };
        why_no_place(None);
        self.start(req, Whose::Client(promise))
    }

    /// Hands a request to the engine, and puts the guard between the two.
    pub(crate) fn start(&self, req: GenerateRequest, whose: Whose) -> Result<Generation, Rejected> {
        if self.verdict().is_some() {
            return Err(Rejected::NotAccepting);
        }
        let mut generation = self.engine.submit(req)?;
        let (to, passed_on) = tokio::sync::mpsc::channel(PASSING);
        let events = std::mem::replace(&mut generation.events, passed_on);
        let (goes_on, promise) = match whose {
            Whose::Client(promise) => (false, promise),
            Whose::SelfCheck => (true, None),
        };
        let (engine, orders, id) = (self.engine.clone(), self.orders.clone(), generation.id);
        let end = async move {
            tokio::select! {
                biased;
                // What is wrong is in the log. The client can only come back later.
                _ = orders.condemned.heard() => EngineError::Device(ENGINE_FAILED.into()),
                () = orders.shutdown(&engine, id), if !goes_on => EngineError::Stopped,
            }
        };
        tokio::spawn(pass_on(events, to, end, promise));
        Ok(generation)
    }
}

impl TokenSource for Guard {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        if self.orders.closed.get().is_some() || self.verdict().is_some() {
            return Err(Rejected::NotAccepting);
        }
        self.take(req)
    }

    fn submit_predicted(&self, req: GenerateRequest, prediction: &[TokenId]) -> Result<Generation, Rejected> {
        self.submit(GenerateRequest { prediction: prediction.to_vec(), ..req })
    }

    fn ends_what_is_cancelled(&self) -> bool {
        true
    }
}

/// What changes whenever the engine gets anywhere; `None` if there is nothing for it to do.
fn progress(s: &EngineStats) -> Option<[u64; 8]> {
    (s.active + s.queued > 0).then_some([s.admitted, s.prefill_passes, s.picture_turns, s.steps, s.generated_tokens, s.completed, s.cancelled, s.failed])
}

/// Passes the events of a generation on: all of them, or up to `end`, which says how it ends then. The engine finds
/// its channel closed at once and cancels the request, however long the client takes to read what there is.
async fn pass_on(mut from: Receiver<Event>, to: Sender<Event>, end: impl Future<Output = EngineError>, mut promise: Option<Promise>) {
    let passing = async {
        // The channel ends without a last event if the engine's thread died: then so does the other one.
        while let Some(event) = from.recv().await {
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
    };
    let how = tokio::select! {
        biased;
        how = end => how,
        () = passing => return,
    };
    drop((from, promise));
    let _ = to.send(Event::Failed(how)).await;
}

tokio::task_local! {
    /// Why the request at hand found no place, if it is not the queue that is full.
    static NO_PLACE: RefCell<Option<Refusal>>;
}

/// A request that the machine has no memory for, until somebody is told.
struct Refusal {
    short: Shortage,
    prompt_tokens: usize,
    memory: Arc<Memory>,
}

impl Refusal {
    /// It ends the request: counts it.
    fn told(self) -> Shortage {
        let Refusal { short, prompt_tokens, memory } = self;
        memory.refused.fetch_add(1, Relaxed);
        tracing::warn!(prompt_tokens, "a request is refused: {short}");
        short
    }
}

/// Notes it for [`no_place`]. Outside a request there is nobody else to tell.
fn why_no_place(refusal: Option<Refusal>) {
    let mut refusal = refusal;
    if NO_PLACE.try_with(|why| why.replace(refusal.take())).is_err() {
        refusal.map(Refusal::told);
    }
}

/// Why the request at hand found no place, if it is not the queue that is full.
pub(crate) fn no_place() -> Option<Shortage> {
    NO_PLACE.try_with(RefCell::take).ok().flatten().map(Refusal::told)
}

/// Has `submit` ask for a further choice of a request, which may wait for a place. The shortage, if waiting for the
/// requests that run does not end it: memory they were promised comes back, what they have written does not.
pub(crate) fn further<T>(submit: impl FnOnce() -> T) -> (T, Option<Shortage>) {
    NO_PLACE.sync_scope(RefCell::default(), || {
        let submitted = submit();
        let lasts = NO_PLACE.with(|why| why.borrow().as_ref().is_some_and(|refusal| refusal.short.lasts));
        (submitted, if lasts { no_place() } else { None })
    })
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

    /// `dictated`: tokens behind the prompt that are said and not read ([`GenerateRequest::dictated`]). All of them come,
    /// so they are counted like those of a prompt, and written like those of an answer.
    fn admit(self: &Arc<Self>, prompt: usize, dictated: u32, answer: u32) -> Result<Promise, Shortage> {
        let said = u64::from(dictated) * self.row;
        let all = self.state(prompt as u64 + u64::from(dictated));
        // The checkpoints of a prompt that is read are there with its first token, those of one that is said come one by
        // one: that room is kept until the end.
        let late = if dictated > 0 { all - said - prompt as u64 * self.row - self.ring } else { 0 };
        let (prompt, answer) = (all - late - said, said + u64::from(answer.min(ANSWER_ROWS)) * self.row);
        let needs = prompt + late + answer;
        // Held over the look, or two requests would be given the same room.
        let mut promised = self.promised.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(room) = (self.room)() {
            let takes = (*promised + needs).min(room.untouched);
            let too_much = |takes: u64| takes > self.reserve / SMALL && takes + self.reserve > room.available;
            if too_much(takes) {
                let lasts = too_much(needs.min(room.untouched));
                return Err(Shortage { needs, takes, reserve: self.reserve, available: room.available, lasts });
            }
        }
        *promised += needs;
        Ok(Promise { memory: self.clone(), prompt, answer, late })
    }
}

/// The room a request was given, as far as it has not taken it yet. Goes back when this is dropped.
pub(crate) struct Promise {
    memory: Arc<Memory>,
    prompt: u64,
    answer: u64,
    /// Goes back with the last event.
    late: u64,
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
        self.give_back(self.prompt + self.answer + self.late);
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
    /// The state of the request is too much by itself, also when no other has a promise any more.
    lasts: bool,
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
        let short = m.admit(200, 0, 100).unwrap();
        drop(short);
        let refused = m.admit(131_000, 0, 71).map(drop).unwrap_err();
        assert_eq!((refused.needs, refused.takes), (refused.takes, m.state(131_000) + 71 * m.row));
        assert_eq!(
            refused.to_string(),
            "its state takes up to 1826 MiB; with it the server may grow by 1826 MiB, and 2048 MiB have to stay free, of 3072 MiB available"
        );
        assert_eq!((m.refused(), m.promised()), (0, 0), "a refused request is promised nothing");
        Refusal { short: refused, prompt_tokens: 131_000, memory: m.clone() }.told();
        assert_eq!((m.refused(), m.promised()), (1, 0), "it counts when it ends the request");
        room.lock().unwrap().available = 4096 * MIB;
        assert!(m.admit(131_000, 0, 71).is_ok());
    }

    #[test]
    fn room_is_given_once_and_comes_back_with_what_was_not_written() {
        let (m, room) = memory(1024 * MIB, Room { available: 3072 * MIB, untouched: 20_480 * MIB });
        let mut first = m.admit(131_000, 0, 71).unwrap();
        let all = m.promised();
        assert_eq!(all, m.state(131_000) + 71 * m.row);
        assert!(m.admit(131_000, 0, 71).is_err(), "the same room twice");
        // It has written its prompt: the kernel says so, and the promise is what is left of the answer.
        first.see(&Event::Started { prompt_tokens: 131_000, cached_tokens: 0, queue_wait: Duration::ZERO });
        assert_eq!(m.promised(), 71 * m.row);
        first.see(&tokens(3));
        assert_eq!(m.promised(), 68 * m.row);
        *room.lock().unwrap() = Room { available: 1246 * MIB, untouched: 18_000 * MIB };
        assert!(m.admit(131_000, 0, 71).is_err(), "and what it wrote is not free");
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
    fn a_text_that_is_dictated_takes_what_it_takes_as_a_prompt() {
        let (m, _) = memory(0, Room { available: 1 << 40, untouched: 1 << 40 });
        let read = m.admit(131_000, 0, 71).unwrap();
        let all = m.promised();
        drop(read);
        let mut said = m.admit(1, 130_999, 71).unwrap();
        assert_eq!(m.promised(), all);
        // It is written like an answer, a row with each token, and a checkpoint now and then.
        said.see(&Event::Started { prompt_tokens: 1, cached_tokens: 0, queue_wait: Duration::ZERO });
        assert_eq!(m.promised(), all - m.row - m.ring);
        for _ in 0..130_999 {
            said.see(&tokens(1));
        }
        assert_eq!(m.promised(), 71 * m.row + (31 + KEPT_CHECKPOINTS) * m.checkpoint);
        said.see(&last());
        drop(said);
        assert_eq!(m.promised(), 0);
    }

    #[test]
    fn a_process_that_cannot_grow_is_not_held_up() {
        let (m, room) = memory(2048 * MIB, Room { available: 100 * MIB, untouched: 200 * MIB });
        assert!(m.admit(131_000, 0, 71).is_ok());
        room.lock().unwrap().untouched = 300 * MIB;
        assert!(m.admit(131_000, 0, 71).is_err());
        // Where the kernel says nothing there is nothing to go by.
        let blind = Arc::new(Memory::new(&nano(), 4_096, 4 << 30, 2048 * MIB).with_room(|| None));
        assert!(blind.admit(131_000, 0, 71).is_ok());
    }

    #[test]
    fn an_answer_without_a_limit_counts_as_one_of_4096_tokens() {
        let (m, _) = memory(0, Room { available: 1 << 40, untouched: 1 << 40 });
        let open = m.admit(100, 0, 130_972).unwrap();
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
    async fn events_pass_in_order_up_to_the_last_or_the_order_to_end() {
        const STUCK: Duration = Duration::from_secs(60);
        async fn next(from: &mut Receiver<Event>) -> Option<Event> {
            tokio::time::timeout(STUCK, from.recv()).await.expect("neither an event nor the end")
        }
        let order = Arc::new(Order::default());
        let pass = |n| {
            let (engine, from) = tokio::sync::mpsc::channel(n);
            let (to, request) = tokio::sync::mpsc::channel(1);
            let order: Arc<Order<EngineError>> = order.clone();
            let end = async move { order.heard().await.clone() };
            (engine, request, tokio::spawn(pass_on(from, to, end, None)))
        };
        let (engine, mut request, passing) = pass(8);
        for event in [tokens(1), tokens(1), last()] {
            engine.try_send(event).unwrap();
        }
        assert_eq!((next(&mut request).await, next(&mut request).await), (Some(tokens(1)), Some(tokens(1))));
        assert_eq!((next(&mut request).await, next(&mut request).await), (Some(last()), None));
        tokio::time::timeout(STUCK, passing).await.expect("it goes on").unwrap();
        // The engine's thread is gone, and has said nothing.
        let (engine, mut request, _) = pass(8);
        drop(engine);
        assert_eq!(next(&mut request).await, None);
        // The request is gone: the engine's channel closes, so that it notices.
        let (engine, request, passing) = pass(8);
        drop(request);
        engine.send(tokens(1)).await.unwrap();
        tokio::time::timeout(STUCK, passing).await.expect("it goes on").unwrap();
        assert!(engine.is_closed());
        // The order ends one that waits for the engine, one whose client does not read, and one that comes later.
        let (_silent, mut request, passing) = pass(8);
        let (engine, mut unread, _) = pass(8);
        for n in 1..=3 {
            engine.try_send(tokens(n)).unwrap();
        }
        tokio::task::yield_now().await;
        assert!(!passing.is_finished());
        order.give(EngineError::Stopped);
        order.give(EngineError::Device("a second one".into()));
        let ended = Some(Event::Failed(EngineError::Stopped));
        assert_eq!((next(&mut request).await, next(&mut request).await), (ended.clone(), None));
        tokio::time::timeout(STUCK, engine.closed()).await.expect("the engine is not told");
        assert_eq!((next(&mut unread).await, next(&mut unread).await), (Some(tokens(1)), ended.clone()));
        let (engine, mut request, _) = pass(8);
        engine.try_send(tokens(1)).unwrap();
        assert_eq!(next(&mut request).await, ended, "what the engine says does not count any more");
    }

    #[test]
    fn an_engine_without_work_does_not_stand_still() {
        let idle = EngineStats { steps: 7, ..Default::default() };
        assert_eq!(progress(&idle), None);
        let busy = EngineStats { active: 1, ..idle };
        let further = [
            EngineStats { steps: 8, ..busy.clone() },
            EngineStats { prefill_passes: 1, ..busy.clone() },
            EngineStats { picture_turns: 1, ..busy.clone() },
            EngineStats { admitted: 1, ..busy.clone() },
            EngineStats { cancelled: 1, ..busy.clone() },
        ];
        assert!(progress(&busy).is_some() && further.iter().all(|s| progress(s) != progress(&busy)));
        let more_waiting = EngineStats { queued: 3, submitted: 3, rejected_queue_full: 9, ..busy.clone() };
        assert_eq!(progress(&more_waiting), progress(&busy), "requests that arrive are not the engine's doing");
    }
}

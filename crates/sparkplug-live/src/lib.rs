//! Live numbers of a running engine: rates, latencies, a ledger of its memory, a table of its requests, and warnings.
//!
//! One thread reads what the engine records already: its spans, the text of `/metrics`, `/proc`, and the GPU's sensors. The engine
//! never waits for it and does not know of it. Once a second is enough while nobody looks; with a viewer a frame goes out four times a
//! second, serialised once for all of them.
//!
//! ```text
//! spans, /metrics, /proc, NVML ──▶ thread ──▶ Sampler::tick ──▶ Snapshot, Frame (schema)
//! ```
mod anomaly;
mod dist;
mod events;
mod export;
mod gpu;
mod history;
mod host;
mod ledger;
mod model;
pub mod moe;
mod pauses;
mod prom;
mod rates;
mod requests;
mod sampler;
pub mod schema;
mod stability;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod tests;
mod watch;

use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use sparkplug_core::engine::{DoneReason, Engine, Health, RequestState};
use sparkplug_core::ids::RequestId;
use sparkplug_core::telemetry::{PanicSite, Pause, Pauses, Shares, Span};
use tokio::sync::{broadcast, watch as latest};

use anomaly::Kind;
use gpu::Sensor;
use host::Host;
use sampler::{Fixed, Input, Mapped, Sampler, Sensed};
use schema::{EngineFacts, EngineState, Request, RequestDetail, Weights, SCHEMA};

pub use history::Resolution;
pub use ledger::{FileRow, MemoryPlan, PictureBudgets};
pub use model::{GB10_PEAK_BYTES_PER_S, GB10_SUSTAINED_BYTES_PER_S};
pub use watch::TokenWatch;

/// What the numbers come from.
pub struct Sources {
    pub engine: Arc<Engine>,
    /// Appends the text that `/metrics` serves. The series from here may be in it already; where they are missing the thread adds them.
    pub exposition: Box<dyn Fn(&mut String) + Send>,
    pub facts: EngineFacts,
    pub weights: Weights,
    pub plan: MemoryPlan,
}

#[derive(Debug, Clone)]
pub struct LiveConfig {
    /// Time between two frames while somebody looks.
    pub frame_every: Duration,
    /// Time between two ticks while nobody does. No JSON is made then.
    pub idle_every: Duration,
    /// Count the pages of the process and those of the artifact in the page cache, once a minute.
    pub profile_mem: bool,
    /// Where `proc` and `sys` are; tests put theirs elsewhere.
    pub root: PathBuf,
}

impl Default for LiveConfig {
    fn default() -> Self {
        LiveConfig { frame_every: Duration::from_millis(250), idle_every: Duration::from_secs(1), profile_mem: false, root: "/".into() }
    }
}

/// Something that a viewer has to hear of besides frames, in the order it happened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    /// `series`, `anomaly`, `done` or `bye`.
    pub name: &'static str,
    /// JSON.
    pub data: Arc<str>,
}

/// One viewer. While it exists there are frames.
pub struct Viewer {
    /// The latest [`schema::Frame`] as JSON: whoever is slow misses some.
    pub frames: latest::Receiver<Arc<str>>,
    /// The last 256 events: whoever falls further behind needs a new snapshot.
    pub events: broadcast::Receiver<Event>,
    /// To be dropped with the connection.
    pub guard: Box<dyn Send>,
}

/// The live numbers of one engine. Dropping it ends its thread, which holds the engine: so it goes before `Engine::shutdown`.
///
/// `/metrics` serves the series from here as well. [`Live::series`] is for whoever writes that page:
///
/// ```no_run
/// use sparkplug_live::{Live, LiveConfig, Sources};
///
/// /// `add` takes another source of series for `/metrics`.
/// fn start(src: Sources, add: impl Fn(Box<dyn Fn(&mut String) + Send + Sync>)) -> std::io::Result<Live> {
///     let live = Live::start(LiveConfig::default(), src)?;
///     add(Box::new(live.series()));
///     Ok(live)
/// }
/// ```
pub struct Live {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

struct Shared {
    engine: Arc<Engine>,
    sampler: Mutex<Sampler>,
    series: Arc<Series>,
    verdicts: watch::Verdicts,
    frames: latest::Sender<Arc<str>>,
    events: broadcast::Sender<Event>,
    viewers: Arc<AtomicUsize>,
    given_up: Arc<AtomicBool>,
    alarm: Mutex<Alarm>,
    woken: Condvar,
}

/// The series that come from here, as text for `/metrics`. Apart from the sampler, because its thread reads that page as well, and
/// apart from [`Live`], so that whoever serves the page holds neither the thread nor the engine.
#[derive(Default)]
struct Series {
    /// Those that never change.
    weights: String,
    /// The others, as of the last second. Empty before the first one and once the thread has ended: a series that stands still would
    /// say that all is well.
    text: Mutex<String>,
}

impl Series {
    fn append(&self, out: &mut String) {
        out.push_str(&self.weights);
        out.push_str(&lock(&self.text));
    }

    /// Appends them to a page that does not have them. Whoever has the first of them has them all.
    fn complete(&self, page: &mut String) {
        let first = |ours: &str| ours.lines().find(|line| line.starts_with("# TYPE ")).map(String::from);
        let Some(first) = first(&self.weights).or_else(|| first(&lock(&self.text))) else { return };
        if page.lines().rev().any(|line| line == first) {
            return;
        }
        if !page.is_empty() && !page.ends_with('\n') {
            page.push('\n');
        }
        self.append(page);
    }
}

/// Why the thread should not sleep on.
#[derive(Default)]
struct Alarm {
    stop: bool,
    /// Somebody has come to look.
    look: bool,
}

/// A panic elsewhere leaves numbers behind that are no worse than before.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn json(v: &impl Serialize) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// `given_up`: [`Live::give_up`].
fn state(h: Health, given_up: &AtomicBool) -> EngineState {
    match h {
        _ if given_up.load(SeqCst) => EngineState::Failed,
        Health::Starting => EngineState::Starting,
        Health::Ready => EngineState::Ready,
        Health::Busy => EngineState::Busy,
        Health::Draining => EngineState::Draining,
        Health::Stopped => EngineState::Stopped,
        Health::Failed => EngineState::Failed,
    }
}

impl Shared {
    fn new(engine: Arc<Engine>, facts: EngineFacts, weights: Weights, plan: MemoryPlan) -> Shared {
        let (records, epoch_unix_us) = (engine.telemetry().enabled(), engine.telemetry().epoch_unix_us());
        Shared {
            series: Arc::new(Series { weights: export::weights(&weights), ..Default::default() }),
            sampler: Mutex::new(Sampler::new(Fixed { facts, weights, plan, records, epoch_unix_us })),
            verdicts: watch::Verdicts::default(),
            frames: latest::Sender::new("".into()),
            events: broadcast::Sender::new(256),
            viewers: Arc::default(),
            given_up: Arc::default(),
            alarm: Mutex::default(),
            woken: Condvar::new(),
            engine,
        }
    }

    fn sampler(&self) -> MutexGuard<'_, Sampler> {
        lock(&self.sampler)
    }

    fn wake(&self, change: impl FnOnce(&mut Alarm)) {
        change(&mut lock(&self.alarm));
        self.woken.notify_all();
    }

    fn tell(&self, name: &'static str, data: &impl Serialize) {
        let _ = self.events.send(Event { name, data: json(data).into() }); // nobody may be listening
    }
}

impl Live {
    /// Starts the thread. `SPARKPLUG_LIVE_AB=10` makes it change its ways every ten seconds, by the clock: asleep, as if nobody looked,
    /// as if somebody did. That is for measuring what it costs, and nothing else.
    pub fn start(cfg: LiveConfig, src: Sources) -> io::Result<Live> {
        let sensor = src.plan.on_device().then(Sensor::open).flatten();
        let turns = std::env::var("SPARKPLUG_LIVE_AB").ok().and_then(|v| v.parse().ok()).filter(|s| *s > 0);
        Self::with(cfg, src, sensor, turns)
    }

    fn with(cfg: LiveConfig, src: Sources, sensor: Option<Sensor>, turns: Option<u64>) -> io::Result<Live> {
        let Sources { engine, exposition, facts, weights, plan } = src;
        let (ring, files) = (&engine.telemetry().ring, plan.files.clone());
        // What was recorded before has its place in the numbers as far as the ring goes back.
        let cursor = ring.written().saturating_sub(ring.capacity() as u64);
        let shared = Arc::new(Shared::new(engine.clone(), facts, weights, plan));
        let probe = Probe {
            cursor,
            engine,
            exposition,
            series: shared.series.clone(),
            sensor,
            host: Host::new(cfg.root.clone()),
            files,
            profile_mem: cfg.profile_mem,
            spans: Vec::with_capacity(1024),
            pauses: Pauses::default(),
            shares: Shares::default(),
            looks_beside: true,
            given_up: shared.given_up.clone(),
            at: None,
        };
        let theirs = shared.clone();
        let thread = std::thread::Builder::new().name("sparkplug-live".into()).spawn(move || theirs.run(&cfg, probe, turns))?;
        Ok(Live { shared, thread: Some(thread) })
    }

    pub fn subscribe(&self) -> Viewer {
        /// It holds the count alone, so that the channels end with the [`Live`] and not with the last viewer.
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, SeqCst);
            }
        }
        self.shared.viewers.fetch_add(1, SeqCst);
        let guard = Box::new(Guard(self.shared.viewers.clone()));
        let viewer = Viewer { frames: self.shared.frames.subscribe(), events: self.shared.events.subscribe(), guard };
        self.shared.wake(|a| a.look = true);
        viewer
    }

    /// The server has failed, whatever the engine says of itself: one that gives wrong answers, or stands still, does not know.
    /// Every frame from here on says so, the next one now, and viewers hear that it is over.
    pub fn give_up(&self) {
        self.shared.given_up.store(true, SeqCst);
        self.look_now();
    }

    /// Has the thread make its next frame now. After the engine has ended, viewers hear so with it, and not up to a quarter of a second later.
    pub fn look_now(&self) {
        self.shared.wake(|a| a.look = true);
    }

    /// [`schema::Snapshot`].
    pub fn snapshot(&self) -> Arc<str> {
        let snapshot = self.shared.sampler().snapshot();
        json(&snapshot).into()
    }

    pub fn history(&self, res: Resolution) -> Arc<str> {
        let past = self.shared.sampler().past(res);
        past.json().into()
    }

    /// The table: `{"schema": 1, "open": […], "recent": […]}`.
    pub fn requests(&self) -> String {
        #[derive(Serialize)]
        struct Page {
            schema: u32,
            open: Vec<Request>,
            recent: Vec<Request>,
        }
        let (open, recent) = self.shared.sampler().requests();
        json(&Page { schema: SCHEMA, open, recent })
    }

    /// [`schema::RequestDetail`]; `None` for a request that is unknown or forgotten.
    pub fn request(&self, id: u64) -> Option<String> {
        let request = self.shared.sampler().request(id)?;
        let telemetry = self.shared.engine.telemetry();
        let mut spans = vec![];
        telemetry.ring.read_from(&mut telemetry.ring.written().saturating_sub(telemetry.ring.capacity() as u64), &mut spans);
        let spans = events::rows(&spans, id, telemetry.epoch_unix_us(), request.submitted_unix_ms);
        Some(json(&RequestDetail { request, spans }))
    }

    /// For the task that writes the stream of `request`, for as long as it does.
    pub fn token_watch(&self, request: u64) -> TokenWatch {
        self.shared.verdicts.watch(request)
    }

    /// Appends the series that come from here, as text for `/metrics`. As of the last second; it waits for nothing.
    pub fn metrics(&self, out: &mut String) {
        self.shared.series.append(out);
    }

    /// The same for a source of `/metrics` that is there for as long as the server. It holds neither the thread nor the engine: with a
    /// [`Live`] in it the page would keep both for ever, or wait for the thread's end while the thread waits for the page.
    pub fn series(&self) -> impl Fn(&mut String) + Send + Sync + 'static {
        let series = self.shared.series.clone();
        move |out| series.append(out)
    }

    /// What the experts were used for: [`moe::json`]. `None`, because nothing counts it yet.
    pub fn experts(&self, _prefill: bool, _window_s: Option<u32>) -> Option<Arc<str>> {
        None
    }

    /// Every row of the memory, and what would still fit.
    pub fn ledger(&self) -> String {
        self.shared.sampler().ledger()
    }

    /// Every rule with its value of now.
    pub fn rules(&self) -> String {
        self.shared.sampler().rules()
    }

    /// Why this server should get no requests; empty if it should. A wrong token of the head screen is a reason for ten seconds; three
    /// of them within a minute are one until the server is started again.
    pub fn not_ready(&self) -> Vec<String> {
        let sampler = self.shared.sampler();
        let bad = [Kind::EngineStuck, Kind::HeadScreenWrong, Kind::WeightsDamaged].into_iter().filter(|k| sampler.is_open(*k));
        let state = match state(self.shared.engine.health(), &self.shared.given_up) {
            EngineState::Ready | EngineState::Busy => None,
            other => Some(other),
        };
        state.map(leaving).into_iter().chain(bad.map(Kind::name)).map(String::from).collect()
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.shared.wake(|a| a.stop = true);
        // While it reads `/metrics` the thread itself may hold the last one. It cannot wait for itself, and ends without that.
        if let Some(thread) = self.thread.take().filter(|t| t.thread().id() != std::thread::current().id()) {
            let _ = thread.join();
        }
    }
}

/// A state in which no request is taken, by its name.
fn leaving(s: EngineState) -> &'static str {
    match s {
        EngineState::Starting => "starting",
        EngineState::Ready => "ready",
        EngineState::Busy => "busy",
        EngineState::Draining => "draining",
        EngineState::Stopped => "stopped",
        EngineState::Failed => "failed",
    }
}

/// How much the thread does.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pace {
    Asleep,
    Idle,
    Watched,
}

/// Until the clock has gone on to the next multiple of `every`, so that every second has a tick of its own.
fn until_next(every: Duration, unix_ms: u64) -> Duration {
    let every = u64::try_from(every.as_millis()).unwrap_or(u64::MAX).max(1);
    Duration::from_millis(every - unix_ms % every)
}

impl Shared {
    fn run(&self, cfg: &LiveConfig, mut probe: Probe, turns: Option<u64>) {
        // SAFETY: a call without pointers. On Linux it is this thread alone that becomes nicer.
        unsafe { libc::nice(10) };
        let (mut input, mut text) = (Input::new(), String::new());
        self.ticks(cfg, turns, |watched| self.tick(&mut probe, &mut input, &mut text, watched));
    }

    /// Calls `tick` when it is time, and tells it whether somebody looks, until the [`Live`] is dropped.
    fn ticks(&self, cfg: &LiveConfig, turns: Option<u64>, mut tick: impl FnMut(bool)) {
        /// However the thread ends, a panic included.
        struct Ends<'a>(&'a Series);
        impl Drop for Ends<'_> {
            fn drop(&mut self) {
                lock(&self.0.text).clear();
            }
        }
        let _ends = Ends(&self.series);
        loop {
            let watched = self.viewers.load(SeqCst) > 0;
            let pace = match turns {
                None if watched => Pace::Watched,
                None => Pace::Idle,
                Some(seconds) => [Pace::Asleep, Pace::Idle, Pace::Watched][(unix_ms() / 1000 / seconds % 3) as usize],
            };
            let watched = pace == Pace::Watched;
            // One that panics is no reason for the next ones not to come: whoever watches would wait for ever, and a server that stops
            // would wait for them. Until one has gone well there are no series, as if the thread had ended.
            if pace != Pace::Asleep && catch_unwind(AssertUnwindSafe(|| tick(watched))).is_err() {
                lock(&self.series.text).clear();
                if watched {
                    self.goodbye(state(self.engine.health(), &self.given_up));
                }
            }
            let sleep = until_next(if watched { cfg.frame_every } else { cfg.idle_every }, unix_ms());
            let alarm = lock(&self.alarm);
            let (mut alarm, _) = self.woken.wait_timeout_while(alarm, sleep, |a| !a.stop && !a.look).unwrap_or_else(PoisonError::into_inner);
            if alarm.stop {
                return;
            }
            alarm.look = false;
        }
    }

    /// `text` is room to write the series in: whoever reads `/metrics` meanwhile gets those of the second before.
    fn tick(&self, probe: &mut Probe, input: &mut Input, text: &mut String, watched: bool) {
        let now = probe.gather(input, watched, &self.verdicts);
        let mut sampler = self.sampler();
        sampler.tick(now, input, &|id| probe.ending(id));
        probe.looks_beside = sampler.looks_beside();
        if input.second {
            text.clear();
            sampler.export(text);
            std::mem::swap(text, &mut *lock(&self.series.text));
        }
        let (anomalies, done) = sampler.news();
        let frame = watched.then(|| sampler.frame());
        if watched && input.page.is_some() {
            self.tell("series", &sampler.changed());
        }
        drop(sampler);
        // Whoever has come since this tick began may have a snapshot without them.
        if watched || self.viewers.load(SeqCst) > 0 {
            anomalies.iter().for_each(|a| self.tell("anomaly", a));
            done.iter().for_each(|r| self.tell("done", r));
        }
        let Some(frame) = frame else { return };
        self.frames.send_replace(json(&frame).into());
        self.goodbye(frame.state);
    }

    /// Says to the viewers that it is over, if it is: again and again, for those who come to look only then.
    fn goodbye(&self, s: EngineState) {
        if matches!(s, EngineState::Draining | EngineState::Stopped | EngineState::Failed) {
            self.tell("bye", &serde_json::json!({"reason": leaving(s)}));
        }
    }
}

/// Everything that is asked of the engine and of the system, while nothing is locked.
struct Probe {
    engine: Arc<Engine>,
    exposition: Box<dyn Fn(&mut String) + Send>,
    series: Arc<Series>,
    sensor: Option<Sensor>,
    host: Host,
    files: Vec<FileRow>,
    profile_mem: bool,
    cursor: u64,
    spans: Vec<Span>,
    /// The streams at their last tokens.
    pauses: Pauses,
    shares: Shares,
    /// Whether it still matters what other programs compute on the GPU.
    looks_beside: bool,
    /// [`Live::give_up`].
    given_up: Arc<AtomicBool>,
    /// The second of the last tick.
    at: Option<u64>,
}

impl Probe {
    /// Fills `input` and returns the time.
    fn gather(&mut self, input: &mut Input, watched: bool, verdicts: &watch::Verdicts) -> u64 {
        let telemetry = self.engine.telemetry();
        (input.unix_ms, input.state) = (unix_ms(), state(self.engine.health(), &self.given_up));
        self.spans.clear();
        input.lost = telemetry.ring.read_from(&mut self.cursor, &mut self.spans);
        let now = telemetry.now_us();
        input.events.clear();
        input.events.extend(self.spans.iter().filter_map(events::event));
        if input.lost > 0 {
            self.pauses.lost();
            self.shares.lost();
        }
        input.pauses.clear();
        input.pauses.extend(self.spans.iter().filter_map(|s| self.pauses.apply(s)).filter(Pause::is_long));
        input.fairness.clear();
        input.fairness.extend(self.spans.iter().filter_map(|s| self.shares.apply(s)));

        let second = input.unix_ms / 1000;
        let every = |n: u64| self.at.is_none_or(|at| at / n != second / n);
        input.second = every(1);
        if input.second {
            // After the spans: a request that this count leaves out is over.
            let (stats, state, recorded) = (self.engine.stats(), telemetry.state(), telemetry.enabled());
            let computed = stats.prompt_tokens.saturating_sub(stats.cached_tokens);
            let mut of_streams = std::mem::take(&mut input.sensed.verdicts);
            verdicts.of_now(&mut of_streams);
            input.sensed = Sensed {
                active: stats.active,
                queued: stats.queued,
                graphs: stats.step_graphs,
                checkpoints: state.checkpoints,
                // One that records nothing does not publish this either. Each request that runs holds one slot.
                leased: if recorded { state.slots_leased as u32 } else { stats.active },
                totals: if recorded { [0; 3] } else { [stats.generated_tokens, computed, stats.cached_tokens] },
                watched: [
                    Some(telemetry.head_audits().1),
                    Some(PanicSite::ALL.iter().map(|site| telemetry.panics(*site)).sum()),
                    None, // the server counts these
                    Some(telemetry.records_dropped()),
                ],
                machine: self.host.machine().unwrap_or_default(),
                process: self.host.process().unwrap_or_default(),
                sensors: self.sensor.as_mut().map(|s| s.read(self.looks_beside)),
                verdicts: of_streams,
            };
        }
        let mut text = input.page.take().unwrap_or_else(|| std::mem::take(&mut input.room));
        // Whatever else is on the page may panic. That is no reason for all the live numbers to end: this time there is no page.
        let read = every(if watched { 2 } else { 5 }) && {
            text.clear();
            catch_unwind(AssertUnwindSafe(|| (self.exposition)(&mut text))).is_ok()
        };
        if read {
            self.series.complete(&mut text);
            input.page = Some(text);
        } else {
            input.room = text;
        }
        if self.profile_mem && every(60) {
            let files = self.files.iter().map(|f| host::cached_bytes(&f.path, f.range.clone())).collect();
            input.mapped = Some(Mapped { files, process: self.host.mappings() });
        }
        self.at = Some(second);
        now
    }

    /// How a request ended: `None` while it waits or runs, `Some(None)` if it does not wait and the engine's log does not go back that
    /// far.
    fn ending(&self, id: u64) -> Option<Option<&'static str>> {
        let id = RequestId(id);
        match self.engine.request_log(id).last() {
            None => (!self.engine.is_queued(id)).then_some(None),
            Some(RequestState::Done(why)) => Some(Some(match why {
                DoneReason::Stop => "stop",
                DoneReason::Length => "length",
                DoneReason::Cancelled => "cancelled",
                DoneReason::Failed => "failed",
                DoneReason::Rejected => "rejected",
            })),
            Some(_) => None,
        }
    }
}

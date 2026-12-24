//! What the tests of several modules use: the small model on the reference backend, an engine that is made up, and a count of what a
//! thread allocates.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

use sparkplug_core::engine::{Constraint, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::{CacheOutcome, DraftSource, Mode};
use sparkplug_core::weights::WeightStore;
use sparkplug_core::{ArchSpec, HostStatePool, Limits, ModelArch, PoolConfig, RecipeId, TokenId};
use sparkplug_format::MemStore;

use crate::events::{Event, Step, What};
use crate::rates::SECOND;
use crate::schema::{EngineFacts, Weights};
use crate::{MemoryPlan, Sources};

struct Counting;

thread_local! {
    /// Bytes that this thread holds, less those it gave back for others.
    static HELD: Cell<isize> = const { Cell::new(0) };
}

fn held(by: isize) {
    let _ = HELD.try_with(|h| h.set(h.get() + by));
}

// SAFETY: every call goes to the system's allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        held(l.size() as isize);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        held(-(l.size() as isize));
        System.dealloc(p, l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        held(l.size() as isize);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        held(size as isize - l.size() as isize);
        System.realloc(p, l, size)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Bytes on the heap that this thread has allocated and not freed.
pub(crate) fn heap() -> isize {
    HELD.with(Cell::get)
}

fn store() -> Arc<MemStore> {
    static ARTIFACT: OnceLock<Vec<u8>> = OnceLock::new();
    let artifact = ARTIFACT.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, r) = sparkplug_format::fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
        std::fs::read(r.output).unwrap()
    });
    Arc::new(MemStore::from_bytes(artifact).unwrap())
}

pub(crate) fn arch() -> Arc<dyn ModelArch> {
    sparkplug_models::arch_from_store(store().as_ref(), &RouterConfig::default()).unwrap()
}

/// What a backend was built for. The only place in these tests that names every field of `Limits`.
pub(crate) fn limits(max_prefill_rows: u32, spec: &ArchSpec, max_step_entries: u32, max_context: u32) -> Limits {
    let max_step_rows = 1 + spec.max_k as u32;
    Limits { max_prefill_rows, max_step_rows, max_step_entries, max_program_rows: max_step_entries * max_step_rows, max_context }
}

/// Everything that [`Live`](crate::Live) wants of such an engine.
pub(crate) fn sources(engine: &Arc<Engine>) -> Sources {
    let (store, arch) = (store(), arch());
    let (geometry, spec) = (arch.state_geometry(), arch.spec().clone());
    let limits = limits(64, &spec, 4, 1024);
    let telemetry = engine.telemetry().clone();
    Sources {
        engine: engine.clone(),
        exposition: Box::new(move |out| telemetry.render_prometheus(out)),
        facts: EngineFacts::of(engine.info(), engine.config(), &geometry, 4, store.tensors(), spec.n_blocks, 2),
        weights: Weights::of(store.tensors(), spec.n_blocks, store.total_bytes()),
        plan: MemoryPlan::new(arch, store.total_bytes(), false, 4, 8 << 20, limits),
    }
}

/// The small model: four slots of 1,024 tokens.
pub(crate) fn engine() -> Engine {
    engine_with(|_| {})
}

pub(crate) fn engine_with(change: impl FnOnce(&mut EngineConfig)) -> Engine {
    let head = HeadConfig { screen: false, ..Default::default() };
    let mut cfg = EngineConfig { max_context: 1024, max_concurrency: 4, max_prefill_rows: 64, default_k: 2, queue_capacity: 32, head, ..Default::default() };
    change(&mut cfg);
    let (store, arch, mut backend) = (store(), arch(), ReferenceBackend::new());
    let pool = PoolConfig { slots: 4, capacity_tokens: 1024, checkpoint_budget: 8 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap()
}

/// A prompt of its own for every `i`.
pub(crate) fn request(i: u32, prompt: u32, tokens: u32) -> GenerateRequest {
    let prompt: Vec<TokenId> = std::iter::once(1).chain((1..prompt).map(|t| 3 + (t * 7 + i * 13) % 500)).collect();
    GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, tokens) }
}

/// Lets everything pass, but only once the other end of the channel is gone.
#[derive(Debug, Clone)]
struct Brake(Arc<Mutex<Receiver<()>>>);

impl Constraint for Brake {
    fn masks(&mut self, _: &[TokenId], masks: &mut [u64]) {
        let _ = crate::lock(&self.0).recv();
        masks.fill(u64::MAX);
    }
    fn draft(&mut self, _: &mut [TokenId], len: usize) -> usize {
        len
    }
    fn commit(&mut self, _: &[TokenId]) {}
    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

/// A request that holds the engine's thread at its first token, until what comes with it is dropped.
pub(crate) fn holding() -> (GenerateRequest, Sender<()>) {
    let (hold, held) = channel();
    (GenerateRequest { constraint: Some(Box::new(Brake(Arc::new(Mutex::new(held))))), ignore_eos: false, ..request(0, 20, 4) }, hold)
}

/// xorshift: the same numbers every time.
pub(crate) struct Dice(pub u64);

impl Dice {
    pub fn roll(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }

    /// From 0 to 1.
    pub fn share(&mut self) -> f64 {
        self.roll(1 << 30) as f64 / (1u64 << 30) as f64
    }
}

struct Stream {
    id: u64,
    slot: u32,
    came: u64,
    prompt: u32,
    position: u32,
    left: u32,
    begun: bool,
}

/// An engine that is made up: what it records, on a clock of its own. Sixteen slots, programs of up to eight streams.
pub(crate) struct Fake {
    pub now: u64,
    pub events: Vec<Event>,
    pub dice: Dice,
    /// The share of the drafts that are right.
    pub right: f64,
    /// Tokens written, and rows read.
    pub written: u64,
    pub read: u64,
    /// Time in programs, and in passes.
    pub decoding: u64,
    pub reading: u64,
    streams: Vec<Stream>,
    ids: u64,
}

impl Fake {
    pub const SLOTS: u32 = 16;
    const PROGRAM: usize = 8;

    pub fn new() -> Fake {
        let dice = Dice(88_172_645_463_325_252);
        Fake { now: SECOND, events: vec![], dice, right: 0.7, written: 0, read: 0, decoding: 0, reading: 0, streams: vec![], ids: 0 }
    }

    pub fn streams(&self) -> usize {
        self.streams.len()
    }

    fn event(&mut self, (request, slot): (u64, u32), start: u64, end: u64, what: What) {
        self.events.push(Event { request, slot, mode: Mode::Speculative, start, end, what });
    }

    /// A request comes, gets a slot and has its prompt read: 3,600 rows a second.
    pub fn begin(&mut self, prompt: u32, tokens: u32) -> u64 {
        let id = self.ids;
        self.ids += 1;
        let slot = (0..Self::SLOTS).find(|s| self.streams.iter().all(|x| x.slot != *s)).expect("a free slot");
        let (who, came) = ((id, slot), self.now);
        self.event((id, 0), came, came, What::Submitted { prompt, max_new: tokens, k: 1, flags: crate::events::STREAM });
        self.event(who, came, came + 40, What::Admitted { prompt });
        self.event(who, came + 40, came + 240, What::Restored { cached: 0, prompt, cache: CacheOutcome::Miss, loss: None });
        self.now += 240;
        for reached in (0..prompt).step_by(1024).map(|from| (from + 1024).min(prompt)) {
            let rows = reached - (reached - 1) / 1024 * 1024;
            let took = rows as u64 * 278 + 500;
            self.event(who, self.now, self.now + took, What::Prefilled { reached, rows });
            (self.now, self.reading, self.read) = (self.now + took, self.reading + took, self.read + rows as u64);
        }
        self.streams.push(Stream { id, slot, came, prompt, position: prompt, left: tokens, begun: false });
        id
    }

    /// One round of steps with windows of `rows` rows; `took` is how long a program of so many entries takes when so many streams run.
    pub fn round(&mut self, rows: u32, took: impl Fn(usize, usize) -> u64) {
        let n = self.streams.len();
        let began = self.now;
        for from in (0..n).step_by(Self::PROGRAM) {
            let entries = (n - from).min(Self::PROGRAM);
            let (start, end) = (self.now, self.now + took(n, entries));
            for i in from..from + entries {
                let accepted = (1..rows).take_while(|_| self.dice.share() < self.right).count() as u32;
                let s = &mut self.streams[i];
                let who = (s.id, s.slot);
                let (what, tokens) = if s.begun {
                    let emitted = (1 + accepted).min(s.left);
                    let (streams, drafted, accepted) = (n as u32, rows - 1, emitted - 1);
                    let source = if drafted > 0 { DraftSource::Mtp } else { DraftSource::None };
                    (What::Step(Step { position: s.position, streams, rows, drafted, emitted, accepted, source, graph: false }), emitted)
                } else {
                    s.begun = true;
                    (What::First { positions: s.prompt }, 1)
                };
                s.position += if matches!(what, What::First { .. }) { 0 } else { tokens };
                s.left -= tokens;
                self.written += tokens as u64;
                self.event(who, start, end, what);
            }
            self.decoding += end - start;
            self.now = end + 60;
        }
        self.event((0, 0), began, self.now, What::Tick);
        while let Some(i) = self.streams.iter().position(|s| s.left == 0) {
            self.end(i, "length");
        }
    }

    /// The request in place `i` is over.
    pub fn end(&mut self, i: usize, finish: &'static str) {
        let s = self.streams.remove(i);
        let tokens = if s.begun { s.position + 1 - s.prompt } else { 0 };
        let what = What::Finished { finish, tokens, cached: 0, kv_bytes: s.position as u64 * 5_940 };
        self.event((s.id, s.slot), s.came, self.now, what);
    }

    /// Time goes by.
    pub fn rest(&mut self, us: u64) {
        self.now += us;
    }

    /// What has been recorded until `now`; the rest stays.
    pub fn until(&mut self, now: u64, out: &mut Vec<Event>) {
        let n = self.events.iter().position(|e| e.end > now).unwrap_or(self.events.len());
        out.clear();
        out.extend(self.events.drain(..n));
    }
}

//! ISO-1…ISO-6: at seam S1, with 4, 8 and 16 slots, every stream is bit for bit the stream it is
//! alone.
//!
//! A case is drawn from a seed: how the engine is set up, and more requests than it has slots.
//! Each request first runs alone, on a fresh engine with one slot. Then all of them run together,
//! and each has to have, step by step, what it had alone:
//!
//! - what a step finds: its window, the KV rows and indexer keys of every committed position, and
//!   the GDP state after the last of them;
//! - what it computes: the GDP state after each row of the window, the readout and the head's output
//!   for it, and the drafts for the next one;
//! - what the client gets: the tokens of each event, their logprobs, the finish reason;
//! - what it leaves in its slot: the state above and the checkpoints.
//!
//! A program that reaches the wrong slot, block or row computes with another conversation's
//! numbers, or leaves its own state unwritten. Either differs in that step or in the next one, also
//! when the tokens stay the same. ISO-4 and ISO-5 plant such faults and expect them to be found.
//!
//! A program has as many rows for every entry as the one with the most drafts needs. The rows an
//! entry has beyond its own drafts are there only because of its neighbours, and nothing of them
//! may reach its stream. In half of the cases, and in ISO-6, they are made as different as can be.
//!
//! The engine makes one draft a slot in programs over many (`EngineConfig::full_k_batch`), and a
//! request alone gets the K it asked for. That changes how its tokens fall into steps, not the tokens
//! (`batching.rs`, B-13). Here every program drafts at the requests' K, so that steps can be compared.
//!
//! `SPARKPLUG_ISOLATION_CASES=n` runs `n` times the cases.
mod common;

use std::collections::{BTreeMap, HashMap};
use std::hash::Hasher;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use common::{artifact, committed_gdp_state, step_entries};
use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::*;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, Generation, HeadConfig, Health, Precapture, MAX_STEP_BATCH,
};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{Position, RecipeId, SlotId, TokenId};
use sparkplug_core::numerics::f32_to_bf16_bytes;
use sparkplug_core::reference::k09::GdpState;
use sparkplug_core::state::Outcome;
use sparkplug_core::telemetry::HeadFallback;
use sparkplug_core::testing::{SharedBackend, SharedPool};
use sparkplug_core::weights::HostRegion;
use sparkplug_core::{CachePolicy, Engine, HostStatePool, ModelArch, PoolConfig, SamplingParams, StatePool};
use sparkplug_format::fixture::{Rng, VOCAB};
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;

/// Which requests a case has. Only slots that are alike share a program: a case of one kind has
/// programs over every slot, a mixed one has several programs side by side.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// Sampled in the program, which drafts and verifies up to two tokens for each.
    Drafting,
    /// Sampled by the host, with drafts.
    Host,
    /// One token a step.
    Plain,
    Mixed,
}

/// How the engine of a case is set up.
#[derive(Debug, Clone)]
struct Setup {
    slots: u32,
    kind: Kind,
    step_batch: u32,
    head: HeadConfig,
    dual_stream: bool,
    /// Step programs as replayed graphs, or launch by launch.
    graphs: bool,
    max_prefill_rows: u32,
    max_context: u32,
    checkpoint_budget: u64,
    /// The rows of a program that no entry verifies read out as zeros. All logits are alike there:
    /// a screen keeps every token, more than a cap below the vocabulary allows.
    blank_padding: bool,
}

/// A request of a case. Its sampling seed is its own: the trace knows it by that.
#[derive(Debug, Clone)]
struct Ask {
    request: GenerateRequest,
    /// What it emits alone at K = 0.
    truth: Vec<TokenId>,
    /// The share of its drafts that a test makes right; most of the others it makes wrong. The
    /// tiny drafter's own are hardly ever accepted.
    right: f32,
    /// The client goes away once it has this many tokens.
    leaves: Option<usize>,
    /// The tokens it emits at least, so that it still decodes when the last request starts to.
    stays: usize,
}

impl Ask {
    fn speculates(&self) -> bool {
        self.request.k.unwrap_or(EngineConfig::default().default_k) > 0
    }

    /// The draft planted for the token at `at` of the conversation; `None` leaves the drafter's.
    fn draft(&self, at: usize) -> Option<TokenId> {
        let truth = *self.truth.get(at.checked_sub(self.request.prompt.len())?)?;
        match Rng::new(self.request.sampling.seed.rotate_left(17) ^ at as u64).uniform() {
            u if u < self.right => Some(truth),
            u if u < 0.9 => Some((truth + 1) % VOCAB as u32),
            _ => None,
        }
    }
}

/// One step of one request. Digests stand for bytes.
#[derive(Debug, Clone)]
struct Step {
    position: Position,
    /// The input token and the drafts the step verifies.
    window: Vec<TokenId>,
    /// KV rows and indexer keys of each layer, up to `position`; then the GDP state there.
    state: Vec<u64>,
    /// The GDP state after each row of the window.
    after: Vec<u64>,
    /// For each row of the window, the trunk's readout and the logits or candidates from it.
    readout: Vec<u64>,
    /// The drafter's own drafts for the next step, each with the hidden state it was read from.
    drafts: Vec<(TokenId, u64)>,
    /// The control block the step starts from. It tells where in the slot's ring the GDP states are,
    /// which depends on how the prompt was prefilled.
    ctl: SpkStepCtl,
}

impl Step {
    /// What this step has that it did not have alone.
    fn difference(&self, alone: &Step) -> Option<String> {
        if (self.position, &self.window) != (alone.position, &alone.window) {
            return Some(format!("the window {:?} at {}, alone {:?} at {}", self.window, self.position, alone.window, alone.position));
        }
        if let Some(i) = (0..alone.state.len()).find(|&i| self.state[i] != alone.state[i]) {
            let what = if i + 1 == alone.state.len() { "GDP state".into() } else { format!("{} of KV layer {}", ["rows", "keys"][i % 2], i / 2) };
            return Some(format!("the {what} before position {}", self.position));
        }
        if let Some(r) = (0..alone.after.len()).find(|&r| self.after.get(r) != Some(&alone.after[r])) {
            return Some(format!("the GDP state after row {r} at position {}", self.position));
        }
        if let Some(r) = (0..alone.readout.len()).find(|&r| self.readout.get(r) != Some(&alone.readout[r])) {
            return Some(format!("the readout of row {r} at position {}", self.position));
        }
        // A program drafts as far as any of its entries can use: at least as far as alone.
        let d = (0..alone.drafts.len()).find(|&d| self.drafts.get(d) != Some(&alone.drafts[d]))?;
        Some(format!("draft {d} after position {}", self.position))
    }
}

/// A wrong index, planted in a run. In a program over every slot entry `e` is the request in slot
/// `e`.
#[derive(Debug, Clone, Copy)]
enum Fault {
    /// In the `FAULTY`-th program over every slot, the `launch`-th launch that takes slot records
    /// finds the record of `slot` at `entry`.
    Record { launch: usize, entry: usize, slot: SlotId },
    /// In the same program, from the first launch that takes slot records up to the head, two
    /// entries have changed places: control blocks and records, which agree with each other.
    Places(usize, usize),
    /// The `pass`-th prefill pass finds the record of `slot`.
    Prefill { pass: usize, slot: SlotId },
}

/// By then every slot has stepped, and none is done.
const FAULTY: usize = 3;

/// The step program that is running.
#[derive(Default)]
struct Program {
    ctl: Dev,
    slot: Dev,
    /// The request of each entry, by its seed.
    seeds: Vec<u64>,
    /// Launches that took slot records so far.
    state_launches: usize,
    head_done: bool,
}

/// What a run writes down and changes at each launch.
struct Watch {
    geom: StateGeometry,
    /// The slot records, as the pool has them.
    views: Vec<SpkSlotView>,
    /// The requests by seed, and the KV layers each keeps: without drafts, not the drafter's.
    asks: HashMap<u64, (Ask, usize)>,
    steps: HashMap<u64, Vec<Step>>,
    /// The request that decoded last in each slot.
    last: HashMap<SlotId, u64>,
    program: Program,
    /// Step programs, by their number of entries, and prefill passes.
    programs: BTreeMap<usize, usize>,
    passes: usize,
    blank_padding: bool,
    /// The rows of the programs that no entry verified.
    padding: usize,
    fault: Option<Fault>,
    /// The clients that go away before the end ([`Ask::leaves`]), and what those that are gone got.
    leaving: HashMap<u64, (usize, Generation)>,
    gone: HashMap<u64, Vec<Event>>,
}

fn digest(parts: &[Vec<u8>]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    parts.iter().for_each(|p| h.write(p));
    h.finish()
}

fn block(b: &SharedBackend, ctl: Dev, entry: usize) -> SpkStepCtl {
    SpkStepCtl::from_bytes(&b.read_bytes(ctl + (entry * SpkStepCtl::BYTES) as u64, SpkStepCtl::BYTES))
}

impl Watch {
    fn launch(&mut self, call: &KernelCall<'_>, b: &mut SharedBackend) -> Result<(), BackendError> {
        match call {
            KernelCall::EmbedGather(a) if a.streams != 0 && a.ids != 0 => self.passes += 1,
            KernelCall::EmbedGather(a) if a.streams != 0 => self.begin(a.ctl, step_entries(call).unwrap() as usize, b),
            KernelCall::HeadScreen(a) if a.ctl != 0 && !self.program.head_done => self.pad(a, b)?,
            _ => {}
        }
        let planted = self.plant(call, b)?;
        let ran = b.launch(call);
        if let Some((at, was)) = planted {
            b.write(at, &was)?;
        }
        ran?;
        match call {
            // A step that falls back to the full head runs it a second time.
            KernelCall::HeadScreen(a) if a.ctl != 0 && !self.program.head_done => self.readout(a, b),
            KernelCall::HeadScreen(a) if a.argmax_out != 0 && a.shortlist != 0 => self.drafts(a, b)?,
            _ => {}
        }
        Ok(())
    }

    /// KV rows and indexer keys of the first `n` positions in `slot`, for `layers` layers.
    fn kv(&self, b: &SharedBackend, slot: SlotId, layers: usize, n: usize) -> Vec<Vec<u8>> {
        let (v, g) = (&self.views[slot as usize], &self.geom);
        let kv = (0..layers).flat_map(|l| [(v.kv_rows[l], g.kv_row_bytes), (v.index_keys[l], g.index_key_bytes)]);
        kv.map(|(at, row)| b.read_bytes(at, n * row as usize)).collect()
    }

    /// The GDP state a step with the control block `ctl` starts from, as a checkpoint would have it.
    /// The ring has some states only as the factors of their update (`SPK_GDP_FACTOR_COMMIT`).
    fn gdp(&self, b: &SharedBackend, ctl: &SpkStepCtl) -> u64 {
        let bytes = |st: GdpState| st.s.iter().flat_map(|v| v.to_le_bytes()).chain(f32_to_bf16_bytes(&st.conv)).collect::<Vec<u8>>();
        digest(&[committed_gdp_state(b, &self.views[ctl.slot_id as usize], ctl).into_iter().flat_map(bytes).collect()])
    }

    /// The GDP state after each row of the window `ctl` has had computed: what the next step starts
    /// from if this one keeps the rows up to there.
    fn after(&self, b: &SharedBackend, ctl: &SpkStepCtl) -> Vec<u64> {
        let ring_base = |r: u32| (ctl.ring_base + r + 1) % self.geom.ring_entries as u32;
        let next = |r: u32| SpkStepCtl { position: ctl.position + r as Position + 1, ring_base: ring_base(r), commit_row: r, ..*ctl };
        (0..=ctl.k_drafts).map(|r| self.gdp(b, &next(r))).collect()
    }

    /// A step program starts: what each entry finds, in the slot its control block names.
    fn begin(&mut self, ctl: Dev, entries: usize, b: &SharedBackend) {
        self.program = Program { ctl, ..Default::default() };
        *self.programs.entry(entries).or_default() += 1;
        for e in 0..entries {
            let c = block(b, ctl, e);
            let k = c.k_drafts as usize;
            assert_eq!(c.context_len, c.position);
            let kv = self.kv(b, c.slot_id, self.asks[&c.request_seed].1, c.position as usize);
            let state = kv.into_iter().map(|s| digest(&[s])).chain([self.gdp(b, &c)]).collect();
            let window = c.window_ids[..=k].to_vec();
            let step = Step { position: c.position, window, state, after: vec![], readout: vec![], drafts: vec![], ctl: c };
            self.steps.entry(c.request_seed).or_default().push(step);
            self.last.insert(c.slot_id, c.request_seed);
            self.program.seeds.push(c.request_seed);
            // Its client goes away here, not whenever a thread gets to it: a case is the same
            // each time it runs.
            let emitted = c.position as usize + 1 - self.asks[&c.request_seed].0.request.prompt.len();
            if self.leaving.get(&c.request_seed).is_some_and(|(n, _)| emitted >= *n) {
                let (_, mut client) = self.leaving.remove(&c.request_seed).unwrap();
                self.gone.insert(c.request_seed, std::iter::from_fn(|| client.events.try_recv().ok()).collect());
            }
        }
    }

    fn step(&mut self, entry: usize) -> &mut Step {
        self.steps.get_mut(&self.program.seeds[entry]).and_then(|s| s.last_mut()).expect("the step of an entry")
    }

    /// The rows after an entry's own drafts are nobody's: counts them, and blanks them if the case
    /// is one that does.
    fn pad(&mut self, a: &SpkHeadArgs, b: &mut SharedBackend) -> Result<(), BackendError> {
        let (entries, x) = (self.program.seeds.len(), a.head.k as usize * 2);
        let window = a.rows as usize / entries;
        for e in 0..entries {
            let own = 1 + block(b, a.ctl, e).k_drafts as usize;
            self.padding += window - own;
            if self.blank_padding {
                b.write(a.x + ((e * window + own) * x) as u64, &vec![0; (window - own) * x])?;
            }
        }
        Ok(())
    }

    /// The rows an entry verifies. The trunk is done with them when the head is.
    fn readout(&mut self, a: &SpkHeadArgs, b: &SharedBackend) {
        self.program.head_done = true;
        let entries = self.program.seeds.len();
        for e in 0..entries {
            let c = block(b, a.ctl, e);
            let row = |r: usize| {
                let at = |dev: Dev, width: usize| dev + ((e * a.rows as usize / entries + r) * width) as u64;
                let (x, n) = (a.head.k as usize * 2, a.head.n as usize * 4);
                let mut parts = vec![b.read_bytes(at(a.x, x), x)];
                if a.ops & SPK_HEAD_SCREEN != 0 {
                    let (cap, kept) = (a.cap as usize * 4, c.cand_count[r].min(a.cap) as usize * 4);
                    parts.extend([a.cand_ids, a.cand_logits].map(|dev| b.read_bytes(at(dev, cap), kept)));
                } else {
                    parts.push(b.read_bytes(at(a.logits, n), n));
                }
                digest(&parts)
            };
            let after = self.after(b, &c);
            let step = self.step(e);
            (step.after, step.readout) = (after, (0..=c.k_drafts as usize).map(row).collect());
        }
    }

    /// One draft of every entry: the drafter's is written down, and the planted one takes its place.
    fn drafts(&mut self, a: &SpkHeadArgs, b: &mut SharedBackend) -> Result<(), BackendError> {
        let j = (a.argmax_out - self.program.ctl - SpkStepCtl::window_id_offset(1)) as usize / 4;
        for e in 0..self.program.seeds.len() {
            let (c, x) = (block(b, self.program.ctl, e), a.head.k as usize * 2);
            let from = digest(&[b.read_bytes(a.x + (e * x) as u64, x)]);
            // A step that is redone for one of its entries drafts again for all.
            let drafts = &mut self.step(e).drafts;
            drafts.truncate(j);
            drafts.push((c.window_ids[1 + j], from));
            if let Some(token) = self.asks[&c.request_seed].0.draft(c.position as usize + 1 + j) {
                b.write(a.argmax_out + e as u64 * a.argmax_stride as u64, &token.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Plants the fault where it is due. A record it replaced is returned: it goes back after the
    /// launch.
    fn plant(&mut self, call: &KernelCall<'_>, b: &mut SharedBackend) -> Result<Option<(Dev, Vec<u8>)>, BackendError> {
        let (ctl, records) = match call {
            KernelCall::GdpDecode(a) => (a.ctl, a.slot),
            KernelCall::GdpPrefill(a) => (0, a.slot),
            KernelCall::DsaIndex(a) => (a.ctl, a.slot),
            KernelCall::SmqaAttend(a) => (a.ctl, a.slot),
            _ => (0, 0),
        };
        let p = &mut self.program;
        if ctl != 0 {
            p.slot = records;
            p.state_launches += 1;
        }
        let due = p.seeds.len() == self.views.len() && self.programs[&p.seeds.len()] == FAULTY;
        let (at, slot) = match self.fault {
            Some(Fault::Record { launch, entry, slot }) if due && ctl != 0 && p.state_launches == launch + 1 => (entry, slot),
            Some(Fault::Prefill { pass, slot }) if records != 0 && ctl == 0 && self.passes == pass + 1 => (0, slot),
            Some(Fault::Places(x, y)) if due => {
                let head = matches!(call, KernelCall::HeadScreen(a) if a.ctl != 0 && !p.head_done);
                if head || (ctl != 0 && p.state_launches == 1) {
                    for (dev, bytes) in [(p.ctl, SpkStepCtl::BYTES), (p.slot, SpkSlotView::BYTES)] {
                        let [x, y] = [x, y].map(|e| dev + (e * bytes) as u64);
                        let (was_x, was_y) = (b.read_bytes(x, bytes), b.read_bytes(y, bytes));
                        b.write(x, &was_y)?;
                        b.write(y, &was_x)?;
                    }
                }
                return Ok(None);
            }
            _ => return Ok(None),
        };
        let at = records + (at * SpkSlotView::BYTES) as u64;
        let was = b.read_bytes(at, SpkSlotView::BYTES);
        b.write(at, &self.views[slot as usize].to_bytes())?;
        Ok(Some((at, was)))
    }
}

/// The reference backend with a watch on every launch. It replays graphs itself, launch by launch,
/// so that the watch sees a replayed program like an issued one.
struct Watched {
    inner: SharedBackend,
    watch: Arc<Mutex<Watch>>,
    graphs: Vec<Vec<OwnedCall>>,
    capture: Option<Vec<OwnedCall>>,
}

impl Backend for Watched {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        assert!(self.capture.is_none(), "a step program copies nothing");
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        if let Some(calls) = &mut self.capture {
            calls.push(OwnedCall::of(call));
            return Ok(());
        }
        self.watch.lock().unwrap().launch(call, &mut self.inner)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.capture = Some(vec![]);
        Ok(())
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.graphs.push(self.capture.take().expect("a capture in progress"));
        Ok(GraphId(self.graphs.len() as u32 - 1))
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let mut watch = self.watch.lock().unwrap();
        self.graphs[g.0 as usize].iter().try_for_each(|c| watch.launch(&c.as_call(), &mut self.inner))
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn max_program_rows(&self) -> u32 {
        self.inner.max_program_rows()
    }
}

/// What a slot holds when all requests are done.
struct Left {
    /// The request that decoded in it last, as an index; `None` for a slot nobody used.
    request: Option<usize>,
    /// Empty if the pool has given the conversation up, for the checkpoint records it held.
    history: Vec<TokenId>,
    /// [`Watch::kv`] up to the end of the history; without a history, up to the last step.
    kv: Vec<Vec<u8>>,
    /// The GDP state after each row of the last step.
    gdp: Vec<u64>,
    /// The whole ring, if nobody used the slot.
    ring: Vec<u8>,
    /// The checkpoints: position and digest.
    checkpoints: Vec<(Position, u64)>,
}

/// How often a run, or all cases of a test, had something the tests are about.
type Seen = BTreeMap<&'static str, u64>;

/// What a run was, request by request and slot by slot.
struct Run {
    events: Vec<Vec<Event>>,
    steps: Vec<Vec<Step>>,
    slots: Vec<Left>,
    seen: Seen,
}

/// Runs `asks` on an engine of its own, all submitted before it starts on the first. An error is a
/// request that did not get to its end.
fn run(s: &Setup, asks: &[Ask], fault: Option<Fault>, guarded: bool) -> Result<Run, String> {
    static MODEL: OnceLock<(Arc<MemStore>, Arc<dyn ModelArch>)> = OnceLock::new();
    let (weights, arch) = MODEL.get_or_init(|| {
        let store = Arc::new(MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap());
        let arch = arch_from_store(store.as_ref(), &Default::default()).unwrap();
        (store, arch)
    });
    let geom = arch.state_geometry();
    let mut backend = SharedBackend::new();
    backend.0.lock().unwrap().mem_mut().guard_slots(guarded);
    let pool = PoolConfig { slots: s.slots, capacity_tokens: s.max_context as u64, checkpoint_budget: s.checkpoint_budget, turn_keep: 8 };
    let mut pool = HostStatePool::new(geom, pool, &mut backend).unwrap();
    // A lease tells where a slot is; one that failed leaves the slot as it was.
    let leases: Vec<_> = (0..s.slots).map(|_| pool.acquire(&[0], CachePolicy::Bypass, &mut backend).unwrap()).collect();
    let views = leases.iter().map(|l| pool.slot_view(l)).collect();
    leases.into_iter().for_each(|l| pool.release(l, Outcome::Faulted));
    let pool = SharedPool::new(pool);
    let layers = |a: &Ask| geom.kv_layers as usize - !a.speculates() as usize;
    let seed = |a: &Ask| a.request.sampling.seed;
    let watch = Watch {
        geom,
        views,
        asks: asks.iter().map(|a| (seed(a), (a.clone(), layers(a)))).collect(),
        steps: HashMap::new(),
        last: HashMap::new(),
        program: Program::default(),
        programs: BTreeMap::new(),
        passes: 0,
        blank_padding: s.blank_padding,
        padding: 0,
        fault,
        leaving: HashMap::new(),
        gone: HashMap::new(),
    };
    let watch = Arc::new(Mutex::new(watch));
    let cfg = EngineConfig {
        max_context: s.max_context,
        max_concurrency: s.slots,
        step_batch: s.step_batch,
        full_k_batch: MAX_STEP_BATCH,
        queue_capacity: asks.len(),
        max_prefill_rows: s.max_prefill_rows,
        precapture: if s.graphs { Precapture::Default } else { Precapture::None },
        head: s.head.clone(),
        dual_stream: s.dual_stream,
        ..Default::default()
    };
    let watched = Watched { inner: backend.clone(), watch: watch.clone(), graphs: vec![], capture: None };
    let parts = EngineParts { arch: arch.clone(), weights: weights.clone(), backend: Box::new(watched), pool: Box::new(pool.clone()) };
    let engine = Engine::open(cfg, parts).unwrap();

    // Admission needs the backend: while it is held here, the engine waits with the first request.
    let held = backend.0.lock().unwrap();
    let mut running = vec![];
    for (i, a) in asks.iter().enumerate() {
        let client = engine.submit(a.request.clone()).unwrap();
        match a.leaves {
            Some(n) => {
                watch.lock().unwrap().leaving.insert(seed(a), (n, client));
            }
            None => running.push((i, client)),
        }
    }
    drop(held);
    let mut events = vec![vec![]; asks.len()];
    for (i, client) in running {
        events[i] = client.collect_blocking();
        match events[i].last() {
            Some(Event::Finished { .. }) => {}
            Some(Event::Failed(e)) => return Err(format!("request {i}: {e}")),
            _ => return Err(format!("request {i}: the engine is gone")),
        }
    }
    engine.drain(Duration::from_secs(60)).map_err(|e| e.to_string())?;
    if engine.health() == Health::Failed {
        return Err("the engine failed after the last client had left".into());
    }

    let mut w = watch.lock().unwrap();
    // A last step of several tokens may have ended a request before its client left.
    let stayed: Vec<_> = w.leaving.drain().map(|(q, (_, client))| (q, client.collect_blocking())).collect();
    w.gone.extend(stayed);
    for (i, a) in asks.iter().enumerate().filter(|(_, a)| a.leaves.is_some()) {
        events[i] = w.gone.remove(&seed(a)).expect("a client that left, or stayed");
    }
    let slots = (0..s.slots).map(|slot| {
        let request = w.last.get(&slot).map(|q| asks.iter().position(|a| seed(a) == *q).unwrap());
        let (history, checkpoints) = (pool.history(slot), pool.checkpoints(slot));
        let (kv, gdp, ring) = match request {
            Some(i) => {
                let last = w.steps[&seed(&asks[i])].last().unwrap();
                let end = if history.is_empty() { last.position as usize } else { history.len() };
                (w.kv(&backend, slot, layers(&asks[i]), end), w.after(&backend, &last.ctl), vec![])
            }
            None => {
                let ring = backend.read_bytes(w.views[slot as usize].ring, geom.ring_entries as usize * geom.recurrent_bytes as usize);
                (w.kv(&backend, slot, geom.kv_layers as usize, s.max_context as usize), vec![], ring)
            }
        };
        let checkpoints = checkpoints.iter().map(|&(at, _, dev)| (at, digest(&[backend.read_bytes(dev, geom.recurrent_bytes as usize)]))).collect();
        Left { request, history, kv, gdp, ring, checkpoints }
    });
    let slots: Vec<Left> = slots.collect();
    let steps: Vec<Vec<Step>> = asks.iter().map(|a| w.steps.get(&seed(a)).cloned().unwrap_or_default()).collect();

    let (st, p, t) = (engine.stats(), pool.stats(), engine.telemetry());
    let drafted: usize = steps.iter().flatten().map(|s| s.window.len() - 1).sum();
    let accepted: usize = events.iter().flatten().map(|e| if let Event::Tokens { ids, .. } = e { ids.len() - 1 } else { 0 }).sum();
    let programs = |entries: u32| w.programs.get(&(entries as usize)).map_or(0, |&n| n as u64);
    let over_every_slot = |kind| if s.kind == kind { programs(s.slots) } else { 0 };
    let finished = |r| events.iter().filter(|e| finish_reason(e) == Some(r)).count() as u64;
    let mut seen = Seen::from([
        ("drafting programs over every slot", over_every_slot(Kind::Drafting)),
        ("host-sampled programs over every slot", over_every_slot(Kind::Host)),
        ("one-row programs over every slot", over_every_slot(Kind::Plain)),
        ("replayed programs", st.graph_programs),
        ("rows no entry verifies", w.padding as u64),
        ("accepted drafts", accepted as u64),
        ("rejected drafts", (drafted.saturating_sub(accepted)) as u64),
        ("steps the host sampled", st.host_sampler_steps),
        ("screens that overflowed", t.head_fallbacks(HeadFallback::Overflow)),
        ("audits that disagreed", t.head_fallbacks(HeadFallback::Audit)),
        ("prefixes forked", p.forks),
        ("prefixes resumed in place", p.in_place),
        ("checkpoints evicted", p.checkpoints_evicted),
        ("requests that met a stop token", finished(FinishReason::Stop)),
        ("clients gone", st.cancelled),
        ("slots filled to the end", slots.iter().filter(|l| l.history.len() == s.max_context as usize).count() as u64),
        ("slots nobody used", slots.iter().filter(|l| l.request.is_none()).count() as u64),
    ]);
    if s.slots == 16 {
        // As on the device, whose programs take eight.
        seen.insert("programs over half of the slots", if s.step_batch == 8 { programs(8) } else { 0 });
    }
    Ok(Run { events, steps, slots, seen })
}

/// The first thing a request of `together` has, or leaves, that it did not alone.
fn compare(asks: &[Ask], together: &Run, alone: &[Run]) -> Result<(), String> {
    let tokens = |ev: &[Event]| -> Vec<String> {
        ev.iter().filter_map(|e| if let Event::Tokens { ids, logprobs } = e { Some(format!("{ids:?} {logprobs:?}")) } else { None }).collect()
    };
    for (i, (a, alone)) in asks.iter().zip(alone).enumerate() {
        let (got, want) = (&together.steps[i], &alone.steps[0]);
        if let Some((n, what)) = got.iter().zip(want).enumerate().find_map(|(n, (g, w))| Some((n, g.difference(w)?))) {
            return Err(format!("request {i} differs in step {n}: {what}"));
        }
        let (got_events, want_events) = (tokens(&together.events[i]), tokens(&alone.events[0]));
        // A client that goes away has had the first of the events.
        let whole = a.leaves.is_none();
        if !want_events.starts_with(&got_events) || (whole && got_events.len() < want_events.len()) {
            return Err(format!("request {i} got {got_events:?}, alone {want_events:?}"));
        }
        let (got_end, want_end) = (finish_reason(&together.events[i]), finish_reason(&alone.events[0]));
        if got.len() > want.len() || (whole && (got.len(), got_end) != (want.len(), want_end)) {
            return Err(format!("request {i} ended with {got_end:?} after {} steps, alone with {want_end:?} after {}", got.len(), want.len()));
        }
    }
    for (slot, left) in together.slots.iter().enumerate() {
        let Some(i) = left.request else {
            if left.kv.iter().flatten().chain(&left.ring).any(|&b| b != 0) {
                return Err(format!("something was written to slot {slot}, which no request used"));
            }
            continue;
        };
        let (n, want) = (left.history.len(), &alone[i].slots[0]);
        if n > 0 && (!want.history.starts_with(&left.history) || (asks[i].leaves.is_none() && n < want.history.len())) {
            return Err(format!("slot {slot} holds {:?}, which is not what request {i} leaves alone", left.history));
        }
        // The rows of what the conversation has here; alone it may have gone on.
        if let Some(p) = (0..left.kv.len()).find(|&p| left.kv[p][..] != want.kv[p][..left.kv[p].len()]) {
            return Err(format!("slot {slot}: the {} of KV layer {} are not what request {i} leaves alone", ["rows", "keys"][p % 2], p / 2));
        }
        let steps = &alone[i].steps[0];
        let last = &steps[together.steps[i].len() - 1];
        if left.gdp != last.after {
            return Err(format!("slot {slot}: the GDP states after position {} are not what request {i} leaves alone", last.position));
        }
        // Every GDP state known from the run alone, by position: what its steps found, what the last
        // of them left at the end of the conversation, and its checkpoints.
        let (end, l) = (want.history.len() as Position, steps.last().unwrap());
        let left_there = end.checked_sub(l.position + 1).map(|row| (end, l.after[row as usize]));
        let found = steps.iter().map(|s| (s.position, *s.state.last().unwrap()));
        let known: HashMap<Position, u64> = found.chain(left_there).chain(want.checkpoints.iter().copied()).collect();
        if let Some((at, _)) = left.checkpoints.iter().find(|(at, d)| known.get(at).is_some_and(|k| k != d)) {
            return Err(format!("slot {slot}: the checkpoint at {at} is not what request {i} leaves alone"));
        }
    }
    Ok(())
}

/// `f` of every item, four at a time.
fn parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let four = |some: &[T]| -> Vec<R> {
        std::thread::scope(|s| {
            let running: Vec<_> = some.iter().map(|x| s.spawn(|| f(x))).collect();
            running.into_iter().map(|t| t.join().unwrap()).collect()
        })
    };
    items.chunks(4).flat_map(four).collect()
}

fn below(r: &mut Rng, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}

fn pick<T: Clone>(r: &mut Rng, of: &[T]) -> T {
    of[below(r, of.len())].clone()
}

/// `n` tokens, the first of which stands for request `i`: no two requests share a prefix unless
/// one is made to continue the other.
fn tokens(r: &mut Rng, i: usize, n: usize) -> Vec<TokenId> {
    std::iter::once(16 + i as TokenId).chain((1..n).map(|_| 16 + below(r, VOCAB - 16) as TokenId)).collect()
}

impl Setup {
    fn draw(slots: u32, case: usize, r: &mut Rng) -> Setup {
        let head = |screen, margin, cap, audit_every| HeadConfig { screen, margin, cap, audit_every, ..Default::default() };
        // The full head; the screen, never audited and now and then; one whose cap many rows
        // overflow; one that often misses, audited in every step.
        let heads = [head(false, 10.0, 512, 0), head(true, 10.0, 512, 0), head(true, 10.0, 512, 3), head(true, 2.0, 90, 0), head(true, 0.0, 512, 1)];
        Setup {
            slots,
            kind: [Kind::Drafting, Kind::Mixed, Kind::Host, Kind::Plain][case % 4],
            // One program for all slots; programs of eight, as on the device; smaller ones.
            step_batch: [16, 8, 16, 16, 8, 5, 1].get(case).copied().unwrap_or_else(|| pick(r, &[16, 16, 8, 5, 3, 1])),
            head: heads[case % heads.len()].clone(),
            dual_stream: pick(r, &[true, false]),
            graphs: pick(r, &[true, true, false]),
            max_prefill_rows: pick(r, &[8192, 100, 64]),
            // Room for every conversation, or an end many of them meet.
            max_context: if case % 8 == 1 { 128 } else { 1024 },
            // Room for hundreds of checkpoints, or for five.
            checkpoint_budget: if case % 3 == 2 { 21 << 10 } else { 1 << 20 },
            blank_padding: case / 4 % 2 == 0,
        }
    }

    /// One program over all slots, each of which drafts.
    fn drafting(slots: u32) -> Setup {
        Setup {
            slots,
            kind: Kind::Drafting,
            step_batch: 16,
            head: HeadConfig::default(),
            dual_stream: true,
            graphs: true,
            max_prefill_rows: 8192,
            max_context: 1024,
            checkpoint_budget: 1 << 20,
            blank_padding: false,
        }
    }

    fn alone(&self) -> Setup {
        Setup { slots: 1, ..self.clone() }
    }
}

impl Ask {
    /// A request with a prompt of its own.
    fn fresh(s: &Setup, r: &mut Rng, i: usize) -> Ask {
        let (host, drafts) = match s.kind {
            Kind::Drafting => (false, true),
            Kind::Host => (true, true),
            Kind::Plain => (false, false),
            Kind::Mixed => (below(r, 4) == 0, below(r, 3) > 0),
        };
        let warm = |temperature, min_p| SamplingParams { temperature, min_p, ..SamplingParams::greedy() };
        // Logprobs, penalties and temperatures above 1 are the host's.
        let (sampling, logprobs) = match (host, below(r, 4)) {
            (false, 0) => (warm(0.8, 0.05), None),
            (false, 1) => (SamplingParams { top_p: 0.9, top_k: 20, ..warm(1.0, 0.02) }, None),
            (false, _) => (SamplingParams::greedy(), None),
            (true, 0) => (SamplingParams { repetition_penalty: 1.3, frequency_penalty: 0.5, ..warm(1.2, 0.0) }, None),
            (true, 1) => (warm(0.8, 0.05), Some(1)),
            (true, _) => (SamplingParams::greedy(), Some(3)),
        };
        let n = 1 + below(r, (s.max_context as usize - 2).min(130));
        let request = GenerateRequest {
            sampling: SamplingParams { seed: r.next_u64() << 8 | i as u64, ..sampling },
            k: if drafts { pick(r, &[None, None, Some(1), Some(2)]) } else { Some(0) },
            logprobs,
            cache: pick(r, &[CachePolicy::UseAndStore, CachePolicy::UseAndStore, CachePolicy::UseAndStore, CachePolicy::UseOnly, CachePolicy::Bypass]),
            ignore_eos: s.kind != Kind::Mixed || below(r, 2) == 0,
            ..GenerateRequest::greedy(tokens(r, i, n), 4 + below(r, if s.max_context < 1024 { 96 } else { 24 }) as u32)
        };
        Ask { request, truth: vec![], right: pick(r, &[0.0, 0.5, 0.9]), leaves: None, stays: 0 }
    }

    /// A request that goes on from somewhere in what `base` emitted, with tokens of its own.
    fn continuing(s: &Setup, r: &mut Rng, i: usize, base: &Ask) -> Ask {
        let mut a = Ask::fresh(s, r, i);
        let mut prompt = base.request.prompt.clone();
        let mut kept = below(r, base.truth.len() + 1);
        // Not from a grid position, where a checkpoint is: the drafter's KV row before it was made
        // with the token `base` has there, and this request would keep it with another.
        if (prompt.len() + kept) % 64 == 0 {
            kept = if kept > 0 { kept - 1 } else { 1 };
        }
        prompt.extend(&base.truth[..kept]);
        let more = 1 + below(r, 40);
        let mut own = tokens(r, i, more);
        if base.truth.get(kept) == Some(&own[0]) {
            own[0] += 100;
        }
        prompt.extend(own);
        prompt.truncate(s.max_context as usize - 2);
        a.request.prompt = prompt;
        a.request.cache = CachePolicy::UseAndStore;
        // The drafter's rows are only there if every request of the conversation kept them.
        a.request.k = Some(if base.speculates() { pick(r, &[1, 2]) } else { 0 });
        a
    }

    /// Runs the request alone: at K = 0, for the tokens its drafts are planted from, and as it is.
    fn alone(&mut self, s: &Setup) -> Run {
        let alone = |a: &Ask| run(&s.alone(), std::slice::from_ref(a), None, true).unwrap_or_else(|e| panic!("alone: {e}\n{a:?}"));
        let plain = alone(&Ask { request: GenerateRequest { k: Some(0), ..self.request.clone() }, ..self.clone() });
        self.truth = emitted_tokens(&plain.events[0]);
        if self.speculates() {
            alone(self)
        } else {
            plain
        }
    }

    /// Runs the request alone, and has some requests stop at a token they emit, and the clients of
    /// others leave before the end.
    fn settle(&mut self, s: &Setup, r: &mut Rng) -> Run {
        let mut alone = self.alone(s);
        let some = self.stays + below(r, self.truth.len() - self.stays);
        match below(r, 6) {
            0 if !self.truth[..self.stays].contains(&self.truth[some]) => {
                self.request.stop_token_ids = [self.truth[some]].into_iter().collect();
                alone = self.alone(s);
            }
            1 if some > 0 => self.leaves = Some(some),
            _ => {}
        }
        alone
    }
}

/// The setup and the requests of a case, and the run of each request alone.
fn draw(slots: u32, case: usize) -> (Setup, Vec<Ask>, Vec<Run>) {
    let mut r = Rng::new((slots as u64) << 32 | case as u64);
    let s = Setup::draw(slots, case, &mut r);
    let n = slots as usize;
    // Most cases have more requests than slots, some leave slots idle.
    let (first, more) = if case % 7 == 5 { (n / 2, 0) } else { (n, n / 2) };
    let settle = |asks: Vec<Ask>, r: &mut Rng| -> Vec<(Ask, Run)> {
        let own: Vec<(Ask, u64)> = asks.into_iter().map(|a| (a, r.next_u64())).collect();
        parallel(&own, |(a, seed)| {
            let mut a = a.clone();
            let alone = a.settle(&s, &mut Rng::new(*seed));
            (a, alone)
        })
    };
    let mut asks: Vec<Ask> = (0..first).map(|i| Ask::fresh(&s, &mut r, i)).collect();
    if s.kind != Kind::Mixed {
        // A tick runs one prefill pass and then a step of up to three tokens for whoever decodes.
        let ticks: usize = asks.iter().map(|a| (a.request.prompt.len() - 1).div_ceil(s.max_prefill_rows as usize)).sum();
        for a in &mut asks {
            a.stays = ticks * if a.speculates() { 3 } else { 1 };
            a.request.max_new_tokens += a.stays as u32;
        }
    }
    let mut settled = settle(asks, &mut r);
    // They get a slot when a request ends, while the others decode. One that continues what has
    // just ended does so in place, if its checkpoints are kept; what still decodes is forked.
    let mut ends: Vec<usize> = (0..first).collect();
    ends.sort_by_key(|&i| settled[i].0.leaves.unwrap_or(settled[i].0.truth.len()));
    let next = |i: usize, r: &mut Rng| {
        let base = match below(r, 4) {
            0 => return Ask::fresh(&s, r, i),
            1 => below(r, first),
            _ => ends[i - first],
        };
        Ask::continuing(&s, r, i, &settled[base].0)
    };
    let asks = (first..first + more).map(|i| next(i, &mut r)).collect();
    settled.extend(settle(asks, &mut r));
    let (asks, alone) = settled.into_iter().unzip();
    (s, asks, alone)
}

/// Draws and runs `cases` cases with `slots` slots.
fn hold(slots: u32, cases: usize) {
    let times: usize = std::env::var("SPARKPLUG_ISOLATION_CASES").map_or(1, |n| n.parse().expect("a number of times"));
    let mut seen = Seen::new();
    for case in 0..cases * times {
        let (s, asks, alone) = draw(slots, case);
        let ran = run(&s, &asks, None, true).and_then(|r| compare(&asks, &r, &alone).map(|()| r.seen));
        let ran = ran.unwrap_or_else(|e| panic!("{slots} slots, case {case}: {e}\n{s:?}"));
        ran.into_iter().for_each(|(what, n)| *seen.entry(what).or_default() += n);
    }
    println!("{slots} slots: {seen:?}");
    let missing: Vec<_> = seen.iter().filter(|(_, n)| **n == 0).collect();
    assert!(missing.is_empty(), "{slots} slots: the cases have no {missing:?}");
}

/// ISO-1: four slots.
#[test]
fn iso1_four_slots() {
    hold(4, 20);
}

/// ISO-2: eight slots.
#[test]
fn iso2_eight_slots() {
    hold(8, 10);
}

/// ISO-3: sixteen slots.
#[test]
fn iso3_sixteen_slots() {
    hold(16, 6);
}

/// A case for faults to show in: a request for each slot, all in one program for a while, and still
/// at it for a while after a fault. Each is run alone, and together without a fault.
struct Telling {
    setup: Setup,
    asks: Vec<Ask>,
    alone: Vec<Run>,
}

impl Telling {
    fn new(setup: Setup, sampling: SamplingParams) -> Telling {
        let slots = setup.slots;
        let mut r = Rng::new(slots as u64);
        let ask = |i: usize| {
            let request = GenerateRequest {
                sampling: SamplingParams { seed: i as u64, ..sampling.clone() },
                ignore_eos: true,
                ..GenerateRequest::greedy(tokens(&mut r, i, 40 + 7 * i), 4 * (slots - i as u32) + 24)
            };
            Ask { request, truth: vec![], right: 0.5, leaves: None, stays: 0 }
        };
        let asks: Vec<Ask> = (0..slots as usize).map(ask).collect();
        let settled = parallel(&asks, |a| {
            let mut a = a.clone();
            let alone = a.alone(&setup);
            (a, alone)
        });
        let (asks, alone) = settled.into_iter().unzip();
        let t = Telling { setup, asks, alone };
        assert_eq!(t.with(None, true), Ok(()));
        t
    }

    fn with(&self, fault: Option<Fault>, guarded: bool) -> Result<(), String> {
        let r = run(&self.setup, &self.asks, fault, guarded)?;
        assert!(r.seen["drafting programs over every slot"] > FAULTY as u64);
        compare(&self.asks, &r, &self.alone)
    }
}

/// ISO-4: one launch of one program finds an entry's slot in the record of another: what a wrong
/// offset into the records does. The reference refuses it, whichever launch it is. Without the
/// guard the engine goes on, and the comparison with the run alone finds it.
#[test]
fn iso4_a_launch_with_another_slots_record_is_found() {
    for slots in [4, 16] {
        let t = Telling::new(Setup::drafting(slots), SamplingParams::greedy());
        let mut r = Rng::new(slots as u64);
        // The trunk's K09, K11 (append and top-k) and K12, and the K11s and K12 of either draft.
        let faults: Vec<(usize, usize, SlotId)> = (0..10)
            .map(|launch| {
                let entry = below(&mut r, slots as usize);
                (launch, entry, (entry as u32 + 1 + below(&mut r, slots as usize - 1) as u32) % slots)
            })
            .collect();
        let found = parallel(&faults, |&(launch, entry, slot)| [true, false].map(|guarded| t.with(Some(Fault::Record { launch, entry, slot }), guarded)));
        for ((launch, entry, slot), [guarded, unguarded]) in faults.into_iter().zip(found) {
            let what = format!("{slots} slots, launch {launch}: entry {entry} with the record of slot {slot}");
            let refused = format!("the control block names slot {entry}, the slot record the state of slot {slot}");
            assert!(guarded.as_ref().is_err_and(|e| e.contains(&refused)), "{what}: {guarded:?}");
            assert!(unguarded.as_ref().is_err_and(|e| e.contains("differs in step")), "{what}, unguarded: {unguarded:?}");
        }
        // There is no eleventh.
        assert_eq!(t.with(Some(Fault::Record { launch: 10, entry: 0, slot: 1 }), true), Ok(()));
    }
}

/// ISO-5: what the guard cannot see, the comparison finds: two entries that run in each other's
/// place with block and record, and a prefill pass that finds the record of a decoding slot — a
/// prefill does not say which slot it is for.
#[test]
fn iso5_faults_without_a_contradiction_are_found() {
    for slots in [4, 8, 16] {
        let t = Telling::new(Setup::drafting(slots), SamplingParams::greedy());
        let last = slots as usize - 1;
        let faults = [Fault::Places(0, 1), Fault::Places(last / 2, last), Fault::Prefill { pass: last, slot: 0 }, Fault::Prefill { pass: 2, slot: 1 }];
        for (fault, found) in faults.iter().zip(parallel(&faults, |&f| t.with(Some(f), true))) {
            assert!(found.as_ref().is_err_and(|e| e.contains("differs in step")), "{slots} slots, {fault:?}: {found:?}");
        }
    }
}

/// ISO-6: a neighbour's drafts do not decide which head serves an entry. Every row that counts keeps
/// exactly as many candidates as the cap allows, while the entry's other rows keep more and set the
/// entry's one overflow flag. The 16 candidates of a margin of 0 are far too few for these requests:
/// what the screen draws is hardly ever what the full head does.
#[test]
fn iso6_the_padding_rows_do_not_choose_the_head() {
    for slots in [4, 8, 16] {
        let setup = Setup { head: HeadConfig { margin: 0.0, cap: 16, ..Default::default() }, blank_padding: true, ..Setup::drafting(slots) };
        let t = Telling::new(setup, SamplingParams { temperature: 1.0, min_p: 0.01, ..SamplingParams::greedy() });
        let padding = run(&t.setup, &t.asks, None, true).unwrap().seen["rows no entry verifies"];
        assert!(padding > 0, "{slots} slots: every row was an entry's own");
    }
}

//! A tiny-fixture engine rig for tests at seam S1: the real artifact, `MemStore`, the reference
//! backend and the host state pool, with the backend and pool shared so a test can observe them.
#![allow(dead_code)]
pub mod bits;
pub mod chat;
pub mod dense;
pub mod dflash;
pub mod muse;
pub mod qwen4;
pub mod slots;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use sparkplug_core::arch::{PrefillFp8, WindowLimits};
use sparkplug_core::backend::{
    Backend, Dev, ExpertRing, KernelCall, SpkEmbedGatherArgs, SpkSlotView, SpkStepCtl, SPK_HEAD_ARGMAX, SPK_HEAD_FULL, SPK_SV_VERIFY,
};
use sparkplug_core::cpu_affinity::CpuSet;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Constraint, DraftRule, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, Generation, HeadConfig,
    HostDraftConfig, HostDrafter, HostDrafterFactory, KPolicy, Precapture, Predicted, Proposal, RouterConfig, Timings, Usage, MAX_PROPOSALS,
};
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::ids::{Position, RecipeId, SlotId, TokenId};
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::reference::k09::{committed_state, GdpState};
use sparkplug_core::reference::vision::{VisionEncoderConfig, VisionEncoderWeights};
use sparkplug_core::state::KvPoolConfig;
use sparkplug_core::telemetry::{DraftSource, Mode};
use sparkplug_core::testing::{
    AfterLaunch, CallFilter, DemandBackend, DemandMemory, Gate, IdleWork, InterposedBackend, LaneLog, OpenOnDrop, SampleRewrite, SharedBackend, SharedPool,
};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{TensorRole, WeightStore};
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig, RuntimeProfile, StatePool};
use sparkplug_format::fixture::dense::Variant;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_models::model_with_window;
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupConfig};

/// The seed of the dense fixture every test converts.
pub const DENSE_SEED: u64 = 7;

/// The bytes of a tiny artifact, converted once per test binary.
pub fn artifact(recipe: RecipeId) -> &'static [u8] {
    static W25: OnceLock<Vec<u8>> = OnceLock::new();
    static MXFP4: OnceLock<Vec<u8>> = OnceLock::new();
    let cell = if recipe == RecipeId::MXFP4 { &MXFP4 } else { &W25 };
    cell.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
        std::fs::read(&report.output).unwrap()
    })
}

/// The bytes of the tiny dense artifact of `variant` (converted on each call: it takes
/// milliseconds).
pub fn dense_artifact(variant: Variant) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = sparkplug_format::fixture::dense::build_artifact(dir.path(), DENSE_SEED, variant).unwrap();
    std::fs::read(&report.output).unwrap()
}

/// An artifact with six blocks in its trunk, two of them with attention: a prefill pass over it can be cut into six
/// parts, one over the fixture of `artifact` into two.
pub fn six_blocks(recipe: RecipeId) -> Vec<u8> {
    let mut params: serde_json::Value = serde_json::from_str(&sparkplug_format::fixture::params_json()).unwrap();
    let pattern = "M-M*EMEM*E";
    (params["hybrid_layer_pattern"], params["n_layers"]) = (pattern.into(), pattern.len().into());
    sparkplug_format::fixture::wide::artifact(&params, recipe, 7).unwrap()
}

/// Makes another architecture of one.
pub type WrapArch = fn(Arc<dyn ModelArch>) -> Arc<dyn ModelArch>;

pub struct RigOptions {
    pub recipe: RecipeId,
    /// The tiny dense artifact of this variant instead of the hybrid fixture of `recipe`.
    pub dense: Option<Variant>,
    /// These bytes instead of either.
    pub artifact: Option<Vec<u8>>,
    /// Not-a-number in the artifact's final norm: no pass computes a finite logit.
    pub nan_norm: bool,
    /// Not-a-number in the embedding of this token: no text goes on behind it, and no other text is touched. Unlike a
    /// hook, it leaves the step programs to run as graphs.
    pub nan_token: Option<TokenId>,
    /// `EngineConfig::runtime_profile` (default `auto`).
    pub runtime_profile: RuntimeProfile,
    pub max_prefill_rows: u32,
    /// `EngineConfig::interleaved_prefill_rows`; `None` keeps the default.
    pub interleaved_prefill_rows: Option<u32>,
    /// `EngineConfig::layered_prefill_rows` (default off).
    pub layered_prefill_rows: u32,
    /// `EngineConfig::queue_capacity`.
    pub queue_capacity: usize,
    pub slots: u32,
    /// `EngineConfig::max_concurrency`; `None` keeps the default (8, clamped to `slots`).
    pub max_concurrency: Option<u32>,
    /// `EngineConfig::telemetry.enabled` (default on).
    pub telemetry: bool,
    /// `EngineConfig::default_k`: 0 here, so a test speculates only when it says so.
    pub default_k: u8,
    /// `EngineConfig::head`: the full head here, so a test screens only when it says so.
    pub head: HeadConfig,
    pub max_context: u32,
    pub pause_on: Option<CallFilter>,
    pub fail_on: Option<CallFilter>,
    pub after: Option<AfterLaunch>,
    pub rewrite_sample: Option<SampleRewrite>,
    /// `EngineConfig::precapture`: step programs as replayed graphs (the default) or launch by
    /// launch (`Precapture::None`).
    pub precapture: Precapture,
    /// The prefix cache: `PoolConfig::checkpoint_budget` (bytes), `turn_keep`, and the pool's
    /// anchor spacing and in-place/fork threshold.
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
    pub anchor_interval: u32,
    pub fork_threshold: f32,
    /// `EngineConfig::step_batch`: the most slots one step program advances.
    pub step_batch: u32,
    /// What the engine gets instead of the artifact's architecture.
    pub arch: Option<WrapArch>,
    /// `EngineConfig::k_policy` (nobody picks a K here) and `full_k_batch`, the most slots of a program
    /// that makes `default_k` drafts for each (every one here): a test decides K by itself.
    pub k_policy: KPolicy,
    pub full_k_batch: u32,
    /// The engine's host drafter (`Engine::open_with_drafter`) and `EngineConfig::host_drafts`.
    pub host: Option<HostDrafterFactory>,
    pub host_drafts: HostDraftConfig,
    /// `EngineConfig::dual_stream`, and where the backend logs its lanes (`log_lanes`).
    pub dual_stream: bool,
    pub lanes: Option<LaneLog>,
    /// Where the backend counts how often the engine waits for it.
    pub waits: Option<Arc<AtomicU64>>,
    /// What the pool does in the engine's idle time; `None` keeps the pool's own work, which is none.
    pub on_idle: Option<IdleWork<HostStatePool>>,
    /// `EngineConfig::reuse_draft_selection`: drafter passes after the first without an indexer.
    pub reuse_draft_selection: bool,
    /// The architecture's windows (version 1's), and the rows of one the backend says it computes
    /// exactly (`None`: what the reference backend says).
    pub window: WindowLimits,
    pub window_rows: Option<u32>,
    /// The rows of a step program the backend says it takes; `None`: as many as the reference backend
    /// does, which is more than the device (`SPK_STEP_ROWS`).
    pub program_rows: Option<u32>,
    /// `EngineConfig::expert_ring`, on a backend whose K07 has this ring.
    pub expert_ring: Option<ExpertRing>,
    /// `EngineConfig::prefill_fp8`.
    pub prefill_fp8: PrefillFp8,
    /// `EngineConfig::engine_cpus`.
    pub engine_cpus: Option<CpuSet>,
    /// `EngineConfig::draft_rule` (greedy drafts by default).
    pub draft_rule: DraftRule,
    /// The backend opens this image encoder, with these weights and for pictures of so many patches.
    pub pictures: Option<(VisionEncoderConfig, VisionEncoderWeights, usize)>,
    /// Picture row cache budget and eviction policy in `EngineConfig`.
    pub picture_cache: u64,
    pub picture_cache_next_use: bool,
    pub picture_repetition: bool,
    /// The router's flags, for the program and the engine. The tiny fixture's program keeps every route whatever they say.
    pub router: RouterConfig,
    /// The bytes of the pool's RAM tier; 0: none.
    pub ram_tier: u64,
    /// `--on-demand-kv`: the bytes of a chunk, and the positions of slots that can have memory at once.
    pub on_demand: Option<(u64, u64)>,
    pub max_new_pictures: u32,
    /// The slots share a pool of KV pages like this, in place of memory of their own (ADR-017).
    pub kv_pool: Option<KvPoolConfig>,
    pub retry_shared_pages: bool,
    /// The host memory that the backend says a captured graph takes.
    pub graph_bytes: Option<u64>,
}

impl Default for RigOptions {
    fn default() -> Self {
        RigOptions {
            recipe: RecipeId::W25_INT4_MXFP8,
            dense: None,
            artifact: None,
            nan_norm: false,
            nan_token: None,
            runtime_profile: RuntimeProfile::Auto,
            max_prefill_rows: 8_192,
            interleaved_prefill_rows: None,
            layered_prefill_rows: 0,
            queue_capacity: 8,
            slots: 1,
            max_concurrency: None,
            telemetry: true,
            default_k: 0,
            head: HeadConfig { screen: false, ..Default::default() },
            max_context: 1024,
            pause_on: None,
            fail_on: None,
            after: None,
            rewrite_sample: None,
            precapture: Precapture::Default,
            checkpoint_budget: 64 << 20,
            turn_keep: 8,
            anchor_interval: 4_096,
            fork_threshold: 0.5,
            step_batch: EngineConfig::default().step_batch,
            arch: None,
            k_policy: KPolicy::Fixed,
            full_k_batch: 8,
            host: None,
            host_drafts: HostDraftConfig::default(),
            dual_stream: EngineConfig::default().dual_stream,
            lanes: None,
            waits: None,
            on_idle: None,
            reuse_draft_selection: false,
            window: WindowLimits::V1,
            window_rows: None,
            program_rows: None,
            expert_ring: None,
            prefill_fp8: PrefillFp8::NONE,
            engine_cpus: None,
            draft_rule: DraftRule::Greedy,
            pictures: None,
            picture_cache: EngineConfig::default().picture_cache,
            picture_cache_next_use: EngineConfig::default().picture_cache_next_use,
            picture_repetition: EngineConfig::default().picture_repetition,
            router: RouterConfig::default(),
            ram_tier: 0,
            on_demand: None,
            max_new_pictures: EngineConfig::default().max_new_pictures,
            kv_pool: None,
            retry_shared_pages: false,
            graph_bytes: None,
        }
    }
}

pub struct Rig {
    /// Dropped before the engine, which waits for its thread.
    _gate_opens: OpenOnDrop,
    pub engine: Engine,
    pub backend: SharedBackend,
    pub pool: SharedPool<HostStatePool>,
    pub gate: Gate,
    pub tokenizer: Tekken,
    pub recurrent_bytes: u64,
    /// The books of the memory on demand, if the rig has it.
    pub memory: Option<DemandMemory>,
}

pub fn rig() -> Rig {
    rig_with(RigOptions::default())
}

pub fn rig_with(o: RigOptions) -> Rig {
    let mut bytes = match (o.artifact, o.dense) {
        (Some(bytes), _) => bytes,
        (None, Some(v)) => dense_artifact(v),
        (None, None) => artifact(o.recipe).to_vec(),
    };
    if o.nan_norm {
        let at = MemStore::from_bytes(&bytes).unwrap().tensor(TensorRole::FinalNorm, None).unwrap().desc.offset as usize;
        bytes[at..at + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    }
    if let Some(token) = o.nan_token {
        let row = {
            let store = MemStore::from_bytes(&bytes).unwrap();
            let d = store.tensor(TensorRole::EmbedTok, None).unwrap().desc;
            assert_eq!((d.shape[0], d.stride_bytes), (512, 2 * d.shape[1] as u64), "a row of BF16 for every token");
            (d.offset + token as u64 * d.stride_bytes) as usize
        };
        bytes[row..row + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    }
    let store = Arc::new(MemStore::from_bytes(&bytes).unwrap());
    let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
    let arch = model_with_window(store.as_ref(), &o.router, o.window).unwrap();
    let arch = match o.arch {
        Some(f) => f(arch),
        None => arch,
    };
    let geom = arch.state_geometry();
    let shared = SharedBackend::new();
    if let Some((cfg, weights, max_patches)) = o.pictures {
        shared.0.lock().unwrap().open_pictures(cfg, weights, max_patches).unwrap();
    }
    let pool_cfg = PoolConfig { slots: o.slots, capacity_tokens: o.max_context as u64, checkpoint_budget: o.checkpoint_budget, turn_keep: o.turn_keep };
    let mut ib = InterposedBackend::new(shared.clone());
    if let Some(f) = o.pause_on {
        ib = ib.pause_on(f);
    }
    if let Some(f) = o.fail_on {
        ib = ib.fail_on(f);
    }
    if let Some(f) = o.after {
        ib = ib.after(f);
    }
    if let Some(f) = o.rewrite_sample {
        ib = ib.rewrite_sample(f);
    }
    if let Some(log) = o.lanes {
        ib = ib.log_lanes(log);
    }
    if let Some(waits) = o.waits {
        ib = ib.count_waits(waits);
    }
    if let Some(rows) = o.window_rows {
        ib = ib.window_rows(rows);
    }
    if let Some(rows) = o.program_rows {
        ib = ib.program_rows(rows);
    }
    if let Some(ring) = o.expert_ring {
        ib = ib.expert_ring(ring);
    }
    if let Some(bytes) = o.graph_bytes {
        ib = ib.graph_bytes(bytes);
    }
    let gate = ib.gate.clone();
    let (mut backend, memory): (Box<dyn Backend>, _) = match o.on_demand {
        None => (Box::new(ib), None),
        Some((chunk, positions)) => {
            let position = geom.kv_layers as u64 * (geom.kv_row_bytes + geom.index_key_bytes) as u64;
            let backend = DemandBackend::new(ib, chunk, positions * position);
            let memory = backend.memory();
            (Box::new(backend), Some(memory))
        }
    };
    // Through the backend that the engine has: its memory on demand is in the books of that one.
    let pool = match o.kv_pool.or_else(|| in_place_of_arenas(arch.as_ref(), &pool_cfg)) {
        Some(pages) => HostStatePool::shared(geom, pool_cfg, pages, backend.as_mut()),
        None => HostStatePool::new(geom, pool_cfg, backend.as_mut()),
    };
    let pool = pool.unwrap().with_policy(o.anchor_interval, o.fork_threshold);
    let pool = SharedPool::new(if o.ram_tier > 0 { pool.with_ram_tier(o.ram_tier, backend.as_mut()).unwrap() } else { pool });
    let pool = match o.on_idle {
        Some(work) => pool.on_idle(work),
        None => pool,
    };
    let mut cfg = EngineConfig {
        max_context: o.max_context,
        retry_shared_pages: o.retry_shared_pages,
        max_prefill_rows: o.max_prefill_rows,
        queue_capacity: o.queue_capacity,
        default_k: o.default_k,
        head: o.head,
        precapture: o.precapture,
        step_batch: o.step_batch,
        k_policy: o.k_policy,
        full_k_batch: o.full_k_batch,
        host_drafts: o.host_drafts,
        runtime_profile: o.runtime_profile,
        expert_ring: o.expert_ring.is_some(),
        prefill_fp8: o.prefill_fp8,
        dual_stream: o.dual_stream,
        engine_cpus: o.engine_cpus,
        draft_rule: o.draft_rule,
        picture_cache: o.picture_cache,
        picture_cache_next_use: o.picture_cache_next_use,
        picture_repetition: o.picture_repetition,
        router: o.router,
        max_new_pictures: o.max_new_pictures,
        reuse_draft_selection: o.reuse_draft_selection,
        ..Default::default()
    };
    if let Some(c) = o.max_concurrency {
        cfg.max_concurrency = c;
    }
    if let Some(rows) = o.interleaved_prefill_rows {
        cfg.interleaved_prefill_rows = rows;
    }
    cfg.layered_prefill_rows = o.layered_prefill_rows;
    cfg.telemetry.enabled = o.telemetry;
    let parts = EngineParts { arch, weights: store, backend, pool: Box::new(pool.clone()) };
    let engine = Engine::open_with_drafter(cfg, parts, o.host).unwrap();
    Rig { _gate_opens: OpenOnDrop(gate.clone()), engine, backend: shared, pool, gate, tokenizer, recurrent_bytes: geom.recurrent_bytes, memory }
}

/// Set for the process of [`again_with_pages`].
const PAGES: &str = "SPARKPLUG_TEST_PAGES_IN_PLACE_OF_ARENAS";

/// What a rig that asks for no pool of pages is given when [`PAGES`] is set: as many pages as its slots would have
/// memory for, and no conversation is kept without a slot.
fn in_place_of_arenas(arch: &dyn ModelArch, cfg: &PoolConfig) -> Option<KvPoolConfig> {
    let positions = cfg.slots.max(1) as u64 * cfg.capacity_tokens.next_multiple_of(KvPoolConfig::PAGE);
    let set = std::env::var_os(PAGES).is_some() && arch.reads_page_tables();
    set.then(|| KvPoolConfig { published: 0, ..KvPoolConfig::of(positions) })
}

/// Runs the tests of this program once more, but for `this` one that asks for it, in a process where the slots of every
/// rig share one pool of KV pages (ADR-017). At least `n` of them have to pass there.
pub fn again_with_pages(this: &str, n: u32) {
    if std::env::var_os(PAGES).is_some() {
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--skip", this]).env(PAGES, "1").output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}\n{}", String::from_utf8_lossy(&out.stderr));
    let passed = said.split("test result: ok. ").nth(1).and_then(|s| s.split(' ').next()).and_then(|n| n.parse::<u32>().ok());
    assert!(passed.is_some_and(|passed| passed >= n), "{said}");
}

impl Rig {
    /// `<s>` followed by the tokenised text.
    pub fn prompt(&self, text: &str) -> Vec<TokenId> {
        let mut ids = vec![1];
        self.tokenizer.encode(text, &mut ids);
        ids
    }

    pub fn run(&self, req: GenerateRequest) -> Vec<Event> {
        self.engine.submit(req).unwrap().collect_blocking()
    }

    pub fn greedy(&self, prompt: &[TokenId], n: u32) -> Vec<TokenId> {
        let ev = self.run(GenerateRequest::greedy(prompt.to_vec(), n));
        assert!(matches!(finish_reason(&ev), Some(FinishReason::Length | FinishReason::Stop)), "{ev:?}");
        emitted_tokens(&ev)
    }
}

/// A prompt of exactly `n` tokens cut from a long tokenised text (BOS first).
pub fn long_prompt(r: &Rig, n: usize) -> Vec<TokenId> {
    let text = "The quick brown fox jumps over the lazy dog. A tiny model reads the text and writes it back. ".repeat(40);
    let mut p = r.prompt(&text);
    assert!(p.len() >= n, "text too short: {} tokens", p.len());
    p.truncate(n);
    p
}

/// A request that runs to its token budget, whatever it emits.
pub fn fixed(prompt: &[TokenId], n: u32) -> GenerateRequest {
    GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), n) }
}

/// The tokens of each step of a finished event list, the first token's included.
pub fn token_events(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

pub fn timings_of(ev: &[Event]) -> Timings {
    match ev.last() {
        Some(Event::Finished { timings, .. }) => *timings,
        other => panic!("{other:?}"),
    }
}

pub fn usage_of(ev: &[Event]) -> Usage {
    match ev.last() {
        Some(Event::Finished { usage, .. }) => *usage,
        other => panic!("{other:?}"),
    }
}

pub fn mode_of(ev: &[Event]) -> Mode {
    timings_of(ev).mode
}

/// Submits `requests` so that they decode side by side from the first rounds on: the engine waits in its
/// first prefill pass, where `r` pauses while `on` is set (`armed`, `prefill_start`), until all are there.
pub fn start_together(r: &Rig, on: &AtomicBool, requests: &[GenerateRequest]) -> Vec<Generation> {
    let first = r.engine.submit(requests[0].clone()).unwrap();
    r.gate.wait_paused();
    let rest = requests[1..].iter().map(|q| r.engine.submit(q.clone()).unwrap());
    let running = std::iter::once(first).chain(rest).collect();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    running
}

/// `f` while `flag` is set.
pub fn armed(flag: &Arc<AtomicBool>, mut f: CallFilter) -> CallFilter {
    let flag = flag.clone();
    Box::new(move |c: &KernelCall<'_>| flag.load(Ordering::SeqCst) && f(c))
}

/// A filter matching the first launch of each prefill pass (K01 reading the prefill id buffer
/// into the wide residual; the drafter's K01 launches write plain rows).
pub fn prefill_start() -> CallFilter {
    Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids != 0 && a.streams != 0))
}

/// A filter matching the first launch of each decode step (K01 reading the step control block).
pub fn decode_start() -> CallFilter {
    Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids == 0))
}

/// Whether the rows are for the trunk, of a prefill pass or a step: the drafter's launches read ids and write
/// plain rows.
pub fn runs_trunk(a: &SpkEmbedGatherArgs) -> bool {
    a.ids == 0 || a.streams != 0
}

/// The entries of a decode step's program, if `call` is its first launch.
pub fn step_entries(call: &KernelCall<'_>) -> Option<u32> {
    match call {
        KernelCall::EmbedGather(a) if a.ids == 0 && a.streams != 0 => Some(a.rows.checked_div(a.entry_rows).unwrap_or(1)),
        _ => None,
    }
}

/// What a test makes of one draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Draft {
    /// What the drafter wrote.
    Natural,
    /// The token the request will emit at the draft's position.
    Right,
    /// Another token.
    Wrong,
}

#[derive(Default)]
struct SlotScript {
    prompt_len: usize,
    truth: Vec<TokenId>,
    /// Per program that drafts (the first token, then each step), its drafts, the last of which
    /// goes for those after it; cycled.
    pattern: Vec<Vec<Draft>>,
    programs: usize,
}

#[derive(Default)]
struct ScriptState {
    slots: HashMap<SlotId, SlotScript>,
    ctl: Dev,
    slot: Dev,
    /// The slot record of each slot, as its last program found it.
    views: HashMap<SlotId, SpkSlotView>,
    /// Drafts rewritten, by kind `[right, wrong]`.
    rewritten: [u64; 2],
    /// The trunk ran, and nothing has verified its rows yet.
    trunk_ran: bool,
    /// The slots of each program that made drafts behind a step.
    on_demand: Vec<usize>,
}

impl ScriptState {
    /// Keeps the slot records of the program whose `entries` control blocks are at `ctl`.
    fn note_views(&mut self, backend: &mut dyn Backend, ctl: Dev, entries: u64) {
        for e in 0..if self.slot == 0 { 0 } else { entries } {
            let (mut c, mut v) = ([0u8; SpkStepCtl::BYTES], [0u8; SpkSlotView::BYTES]);
            backend.read(ctl + e * SpkStepCtl::BYTES as u64, &mut c).unwrap();
            backend.read(self.slot + e * SpkSlotView::BYTES as u64, &mut v).unwrap();
            self.views.insert(SpkStepCtl::from_bytes(&c).slot_id, SpkSlotView::from_bytes(&v));
        }
    }

    /// What the script makes of draft `j` of the slot `ctl` drives, after K14 advanced the block:
    /// the token at `position + 1 + j`. `None` leaves the drafter's.
    fn draft(&mut self, ctl: &SpkStepCtl, j: usize) -> Option<(Draft, TokenId)> {
        let script = self.slots.get_mut(&ctl.slot_id)?;
        if j == 0 {
            script.programs += 1;
        }
        let n = script.pattern.len();
        if n == 0 {
            return None;
        }
        let drafts = &script.pattern[(script.programs - 1) % n];
        let kind = drafts[j.min(drafts.len() - 1)];
        let at = (ctl.position as usize + 1 + j).checked_sub(script.prompt_len)?;
        let truth = *script.truth.get(at)?;
        match kind {
            Draft::Natural => None,
            Draft::Right => Some((kind, truth)),
            Draft::Wrong => Some((kind, (truth + 1) % 512)),
        }
    }
}

/// Rewrites the drafter's drafts right after the draft head wrote them, so a test decides how
/// many each window accepts: verification, commit and rollback are then exercised on demand,
/// whatever the tiny fixture's drafter would have drafted.
#[derive(Clone, Default)]
pub struct DraftScript(Arc<Mutex<ScriptState>>);

impl DraftScript {
    /// Scripts the request in slot 0: `truth` are the tokens it emits after a prompt of
    /// `prompt_len` tokens (from a run without drafts).
    pub fn set(&self, prompt_len: usize, truth: &[TokenId], pattern: &[impl AsRef<[Draft]>]) {
        self.set_slot(0, prompt_len, truth, pattern);
    }

    pub fn set_slot(&self, slot: SlotId, prompt_len: usize, truth: &[TokenId], pattern: &[impl AsRef<[Draft]>]) {
        let pattern = pattern.iter().map(|drafts| drafts.as_ref().to_vec()).collect();
        self.0.lock().unwrap().slots.insert(slot, SlotScript { prompt_len, truth: truth.to_vec(), pattern, programs: 0 });
    }

    /// The programs that drafted for `slot` since it was scripted; an empty pattern only counts them.
    pub fn programs(&self, slot: SlotId) -> usize {
        self.0.lock().unwrap().slots[&slot].programs
    }

    /// Drafts rewritten so far: `(right, wrong)`.
    pub fn rewritten(&self) -> (u64, u64) {
        let s = self.0.lock().unwrap();
        (s.rewritten[0], s.rewritten[1])
    }

    /// How many slots each program had that made drafts behind a step: it verifies the step's windows again.
    pub fn on_demand(&self) -> Vec<usize> {
        self.0.lock().unwrap().on_demand.clone()
    }

    /// The address of the step control block, once a program has sampled.
    pub fn ctl_addr(&self) -> Dev {
        self.0.lock().unwrap().ctl
    }

    /// The address of the active-slot record, once a program has run attention.
    pub fn slot_addr(&self) -> Dev {
        self.0.lock().unwrap().slot
    }

    /// The slot record of `slot`, as the last program that ran in it found it.
    pub fn view_of(&self, slot: SlotId) -> SpkSlotView {
        self.0.lock().unwrap().views[&slot]
    }

    pub fn hook(&self) -> AfterLaunch {
        let state = self.0.clone();
        Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
            let mut st = state.lock().unwrap();
            match call {
                KernelCall::EmbedGather(a) if runs_trunk(a) => st.trunk_ran = true,
                KernelCall::SampleVerify(a) => {
                    st.ctl = a.ctl;
                    let entries = a.rows.checked_div(a.entry_rows).unwrap_or(1) as u64;
                    // A program that drafts samples and verifies in two launches.
                    if a.ops & SPK_SV_VERIFY != 0 && !std::mem::take(&mut st.trunk_ran) {
                        st.on_demand.push(entries as usize);
                    }
                    st.note_views(backend, a.ctl, entries);
                }
                KernelCall::DsaIndex(a) => {
                    st.slot = a.slot;
                    // A step whose tokens the host samples has no K14, and a prefill pass no control block.
                    if a.ctl != 0 {
                        st.note_views(backend, a.ctl, a.rows.checked_div(a.entry_rows).unwrap_or(1) as u64);
                    }
                }
                // The draft head: the shortlist's argmax for each entry, into its control block's
                // `window_ids[1 + j]`.
                KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
                    let j = ((a.argmax_out - st.ctl - SpkStepCtl::window_id_offset(1)) / 4) as usize;
                    for e in 0..a.rows as u64 {
                        let mut bytes = [0u8; SpkStepCtl::BYTES];
                        backend.read(st.ctl + e * SpkStepCtl::BYTES as u64, &mut bytes).unwrap();
                        let Some((kind, token)) = st.draft(&SpkStepCtl::from_bytes(&bytes), j) else { continue };
                        replace_draft(backend, st.ctl + e * SpkStepCtl::BYTES as u64, j, token);
                        st.rewritten[(kind == Draft::Wrong) as usize] += 1;
                    }
                }
                _ => {}
            }
        })
    }
}

/// A scripted token has no confidence of its own. Discard the score of the token it replaces.
pub fn replace_draft(backend: &mut dyn Backend, ctl: Dev, j: usize, token: TokenId) {
    backend.write(ctl + SpkStepCtl::window_id_offset(1 + j), &token.to_le_bytes()).unwrap();
    let offset = std::mem::offset_of!(SpkStepCtl, draft_confidence) + 4 * j;
    backend.write(ctl + offset as u64, &0.0f32.to_le_bytes()).unwrap();
}

/// Drafts by slot, position and index.
type Drafts = BTreeMap<(SlotId, Position, u64), TokenId>;

/// What the drafter wrote, before any script: draft `j` of the step that left slot `slot` at
/// `position`, by `(slot, position, j)`.
#[derive(Clone, Default)]
pub struct DraftLog(Arc<Mutex<Drafts>>);

impl DraftLog {
    /// Logs each draft, then runs `then`.
    pub fn hook(&self, mut then: AfterLaunch) -> AfterLaunch {
        let (log, mut ctl) = (self.0.clone(), 0);
        Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
            match call {
                KernelCall::SampleVerify(a) => ctl = a.ctl,
                KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
                    let j = (a.argmax_out - ctl - SpkStepCtl::window_id_offset(1)) / 4;
                    for e in 0..a.rows as u64 {
                        let mut bytes = [0u8; SpkStepCtl::BYTES];
                        backend.read(ctl + e * SpkStepCtl::BYTES as u64, &mut bytes).unwrap();
                        let c = SpkStepCtl::from_bytes(&bytes);
                        log.lock().unwrap().insert((c.slot_id, c.position, j), c.window_ids[1 + j as usize]);
                    }
                }
                _ => {}
            }
            then(call, backend)
        })
    }

    /// The drafts of one slot, by `(position, j)`.
    pub fn of(&self, slot: SlotId) -> BTreeMap<(Position, u64), TokenId> {
        self.0.lock().unwrap().iter().filter(|(at, _)| at.0 == slot).map(|(at, &draft)| ((at.1, at.2), draft)).collect()
    }
}

/// A rig that speculates at `k`, with its drafts scripted.
pub fn scripted_rig(k: u8, o: RigOptions) -> (Rig, DraftScript) {
    let script = DraftScript::default();
    let r = rig_with(RigOptions { default_k: k, after: Some(script.hook()), ..o });
    (r, script)
}

/// The GDP state the next step of a slot starts from, mixer by mixer, when `ctl` is its control
/// block. The ring's own bytes depend on how the last step's rows were stored
/// (`SPK_GDP_FACTOR_COMMIT`), so two runs are compared by this.
pub fn committed_gdp_state(backend: &SharedBackend, view: &SpkSlotView, ctl: &SpkStepCtl) -> Vec<GdpState> {
    use sparkplug_format::fixture::{GDP_DK, GDP_DV, GDP_HEADS, GDP_NH};
    let g = GdpGeom { heads: GDP_HEADS as u32, key_dim: GDP_DK as u32, value_dim: GDP_DV as u32, householder: GDP_NH as u32 };
    assert_eq!(view.recurrent_bytes % g.state_bytes(), 0);
    let backend = backend.0.lock().unwrap();
    let mixer = |i: u64| committed_state(backend.mem(), view, ctl, i * g.state_bytes(), &g, true).unwrap();
    (0..view.recurrent_bytes / g.state_bytes()).map(mixer).collect()
}

/// The logits the full head gave a lone request, by the position of the token they are for.
#[derive(Clone, Default)]
pub struct HeadLogits(Arc<Mutex<HashMap<Position, Vec<f32>>>>);

impl HeadLogits {
    pub fn at(&self, position: Position) -> Vec<f32> {
        self.0.lock().unwrap()[&position].clone()
    }

    pub fn hook(&self) -> AfterLaunch {
        let rows = self.0.clone();
        Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| match call {
            // The draft head has no control block.
            KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_FULL != 0 && a.ctl != 0 => {
                let (mut ctl, mut row) = ([0u8; SpkStepCtl::BYTES], [0u8; 4 * 512]);
                backend.read(a.ctl, &mut ctl).unwrap();
                for r in 0..a.rows as u64 {
                    backend.read(a.logits + r * row.len() as u64, &mut row).unwrap();
                    rows.lock().unwrap().insert(SpkStepCtl::from_bytes(&ctl).position + 1 + r, f32_slice(&row));
                }
            }
            _ => {}
        })
    }
}

/// What a finished request left in slot 0: the trunk's and the drafter's KV rows and indexer keys
/// of the committed positions, and the GDP state the next step would start from.
pub struct SlotState {
    pub context_len: Position,
    pub trunk: (Vec<u8>, Vec<u8>),
    pub drafter: (Vec<u8>, Vec<u8>),
    pub gdp: Vec<f32>,
}

pub fn slot_state(r: &Rig, script: &DraftScript) -> SlotState {
    let (ctl, view) = (r.ctl(script), r.slot_view(script));
    assert_eq!(view.kv_layers, 2, "the trunk's DSA mixer and the drafter's");
    let gdp = r.gdp_state(&view, &ctl);
    SlotState { context_len: ctl.context_len, trunk: r.kv(&view, 0, ctl.context_len), drafter: r.kv(&view, 1, ctl.context_len), gdp }
}

/// The state stored at position `at` of slot 0's history.
pub fn checkpoint_bytes(r: &Rig, at: Position) -> Vec<u8> {
    let (_, _, dev) = *r.pool.checkpoints(0).iter().find(|c| c.0 == at).unwrap_or_else(|| panic!("no checkpoint at {at}"));
    r.backend.read_bytes(dev, r.recurrent_bytes as usize)
}

impl Rig {
    /// The step control block as the last program left it.
    pub fn ctl(&self, script: &DraftScript) -> SpkStepCtl {
        SpkStepCtl::from_bytes(&self.backend.read_bytes(script.ctl_addr(), SpkStepCtl::BYTES))
    }

    /// The active-slot record as the last program found it.
    pub fn slot_view(&self, script: &DraftScript) -> SpkSlotView {
        SpkSlotView::from_bytes(&self.backend.read_bytes(script.slot_addr(), SpkSlotView::BYTES))
    }

    /// [`committed_gdp_state`] as numbers: recurrent state, then conv window, mixer by mixer.
    pub fn gdp_state(&self, view: &SpkSlotView, ctl: &SpkStepCtl) -> Vec<f32> {
        assert_eq!(view.recurrent_bytes, self.recurrent_bytes);
        committed_gdp_state(&self.backend, view, ctl).into_iter().flat_map(|st| [st.s, st.conv].concat()).collect()
    }

    /// The KV rows and indexer keys of positions `[0, upto)` of one KV layer, wherever the slot has them.
    pub fn kv(&self, view: &SpkSlotView, layer: usize, upto: Position) -> (Vec<u8>, Vec<u8>) {
        use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
        let runs = self.runs(view, upto);
        let read = |at: u64, row: u64| runs.iter().flat_map(|&(first, n)| self.backend.read_bytes(at + first * row, (n * row) as usize)).collect();
        (read(view.kv_rows[layer], kv_row_bytes(32) as u64), read(view.index_keys[layer], index_key_bytes(16) as u64))
    }

    /// Where the rows of the positions `[0, upto)` lie in the arrays: `(first, how many)`, one run for each page of a
    /// slot that has a page table.
    fn runs(&self, view: &SpkSlotView, upto: Position) -> Vec<(u64, u64)> {
        const PAGE: u64 = KvPoolConfig::PAGE;
        if view.page_table == 0 {
            return vec![(0, upto)];
        }
        let names = self.backend.read_bytes(view.page_table, 4 * upto.div_ceil(PAGE) as usize);
        let names = names.chunks_exact(4).map(|p| u32::from_le_bytes(p.try_into().unwrap()) as u64);
        names.enumerate().map(|(i, page)| (page * PAGE, PAGE.min(upto - i as u64 * PAGE))).collect()
    }
}

/// What a [`Directed`] host drafter proposes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostPlan {
    /// Its proposals `(drafts, right)`, one for each step, and again from the first: so many drafts, as far
    /// as there is room, of which the first `right` are the tokens the request emits at K = 0 and the others
    /// are not.
    pub windows: &'static [(usize, usize)],
    /// How likely it says each draft is right behind the ones before it. `None`: it cannot tell.
    pub sure: Option<f32>,
}

/// Proposals that are certain, whatever becomes of them: a window holds them unless there are more MTP
/// drafts for it.
pub const fn proposals(windows: &'static [(usize, usize)]) -> HostPlan {
    HostPlan { windows, sure: Some(1.0) }
}

/// What the engine asked and told a [`Directed`] drafter.
#[derive(Debug, Clone, PartialEq)]
pub enum Call {
    Begin,
    Extend(Vec<TokenId>),
    /// Before a step, or behind the one before: the room there is, and how many drafts it proposed.
    Propose {
        room: usize,
        proposed: usize,
    },
    /// After a step that ran drafts of its.
    Observe {
        drafted: usize,
        accepted: usize,
        refused: bool,
    },
}

/// The calls the drafters of an engine got, in order, each with its request: the place of its
/// conversation among those [`directed`] was given.
#[derive(Clone, Default)]
pub struct CallLog(Arc<Mutex<Vec<(usize, Call)>>>);

impl CallLog {
    pub fn all(&self) -> Vec<(usize, Call)> {
        self.0.lock().unwrap().clone()
    }

    /// The calls made for request `i`.
    pub fn of(&self, i: usize) -> Vec<Call> {
        self.all().into_iter().filter(|c| c.0 == i).map(|c| c.1).collect()
    }

    fn sum(&self, f: impl Fn(&Call) -> (u64, u64)) -> (u64, u64) {
        self.0.lock().unwrap().iter().map(|(_, c)| f(c)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    /// Host drafts that ran, and those kept.
    pub fn observed(&self) -> (u64, u64) {
        self.sum(|c| if let Call::Observe { drafted, accepted, .. } = c { (*drafted as u64, *accepted as u64) } else { (0, 0) })
    }
}

/// A host drafter that knows what its request will emit: it drafts right or wrong tokens as its plan
/// says, checks the tokens it is told of, and writes down every call.
struct Directed {
    conversations: Arc<Vec<(Vec<TokenId>, HostPlan)>>,
    request: usize,
    at: usize,
    asked: usize,
    log: CallLog,
}

impl Directed {
    fn note(&self, c: Call) {
        self.log.0.lock().unwrap().push((self.request, c));
    }
}

impl HostDrafter for Directed {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.request = self.conversations.iter().position(|(c, _)| c.starts_with(prompt)).expect("a prompt of one of the conversations");
        (self.at, self.asked) = (prompt.len(), 0);
        self.note(Call::Begin);
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        let (conversation, _) = &self.conversations[self.request];
        assert_eq!(conversation.get(self.at..self.at + emitted.len()), Some(emitted), "not the tokens of K = 0");
        self.at += emitted.len();
        self.note(Call::Extend(emitted.to_vec()));
    }
    fn propose(&mut self, _: &mut [TokenId]) -> usize {
        panic!("the engine asks for all there is")
    }
    fn proposals(&mut self, most: usize, out: &mut [Proposal; MAX_PROPOSALS]) -> usize {
        let (conversation, plan) = &self.conversations[self.request];
        let (drafts, right) = plan.windows[self.asked % plan.windows.len()];
        let ahead = &conversation[self.at..];
        let n = drafts.min(most).min(ahead.len());
        out[0] = Proposal { drafts: n, given: plan.sure.map(|p| [p; 7]), ..Default::default() };
        for (j, (o, &t)) in out[0].tokens[..n].iter_mut().zip(ahead).enumerate() {
            *o = if j < right { t } else { (t + 1) % 512 };
        }
        self.asked += 1;
        self.note(Call::Propose { room: most, proposed: n });
        (n > 0) as usize
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.note(Call::Observe { drafted, accepted, refused });
    }
}

/// Host drafters that go by `plan` for requests whose conversations — a prompt, and what K = 0 emits
/// behind it — are known.
pub fn directed(conversations: &[Vec<TokenId>], plan: HostPlan) -> (HostDrafterFactory, CallLog) {
    directed_each(conversations.iter().map(|c| (c.clone(), plan)).collect())
}

/// [`directed`], with a plan for each conversation.
pub fn directed_each(conversations: Vec<(Vec<TokenId>, HostPlan)>) -> (HostDrafterFactory, CallLog) {
    let (log, conversations) = (CallLog::default(), Arc::new(conversations));
    let l = log.clone();
    let new = move || Box::new(Directed { conversations: conversations.clone(), request: 0, at: 0, asked: 0, log: l.clone() }) as Box<dyn HostDrafter>;
    (Arc::new(new), log)
}

/// Goes on as the text did after the last place that had the same two tokens: a lookup drafter at its
/// simplest, which cannot tell how likely it is right. The text is a document, the prompt and what was
/// emitted; the drafter allocates nothing for as much as fits into 4,096 tokens.
pub struct Copying {
    doc: usize,
    text: Vec<TokenId>,
}

impl Copying {
    pub fn new(doc: &[TokenId]) -> Copying {
        let mut text = Vec::with_capacity(4_096.max(doc.len()));
        text.extend_from_slice(doc);
        Copying { doc: doc.len(), text }
    }

    pub fn factory(doc: Vec<TokenId>) -> HostDrafterFactory {
        Arc::new(move || Box::new(Copying::new(&doc)))
    }
}

impl HostDrafter for Copying {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.text.truncate(self.doc);
        self.text.extend_from_slice(prompt);
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.text.extend_from_slice(emitted);
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        let n = self.text.len();
        let Some(at) = (2..n).rev().find(|&i| self.text[i - 2..i] == self.text[n - 2..]) else { return 0 };
        let more = out.len().min(n - at);
        out[..more].copy_from_slice(&self.text[at..at + more]);
        more
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        // A stop token may have ended the step before the next draft was looked at.
        assert!(drafted > 0 && accepted <= drafted && (accepted < drafted || !refused));
    }
}

/// A drafter that ships, on a request whose answer quotes a document its index has seen: `doc`, indexed
/// before the prompt.
struct Quoting<D> {
    inner: D,
    doc: Arc<Vec<TokenId>>,
}

impl<D: HostDrafter> HostDrafter for Quoting<D> {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.inner.begin(&self.doc);
        self.inner.extend(prompt);
    }
    fn predict(&mut self, prediction: &[TokenId]) {
        self.inner.predict(prediction);
    }
    fn predicted(&self) -> Predicted {
        self.inner.predicted()
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.inner.extend(emitted);
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        self.inner.propose(out)
    }
    fn proposals(&mut self, most: usize, out: &mut [Proposal; MAX_PROPOSALS]) -> usize {
        self.inner.proposals(most, out)
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.inner.observe(drafted, accepted, refused);
    }
}

pub fn quoting<D: HostDrafter + Clone + Sync + 'static>(doc: Vec<TokenId>, proto: D) -> HostDrafterFactory {
    let doc = Arc::new(doc);
    Arc::new(move || Box::new(Quoting { inner: proto.clone(), doc: doc.clone() }))
}

/// The hybrid drafter that ships, with an index for the fixture's short texts.
pub fn hybrid() -> HybridDrafter {
    HybridDrafter::new(HybridConfig { lookup: LookupConfig { capacity: 1 << 12, ..Default::default() }, ..Default::default() }).unwrap()
}

/// How many drafts of `source` the step series of the telemetry count, and how many of them were kept.
pub fn drafts_by(r: &Rig, source: DraftSource) -> (u64, u64) {
    let steps = r.engine.telemetry().steps_by_shape().into_iter().filter(|s| s.source == source);
    steps.fold((0, 0), |(ran, kept), s| (ran + s.drafted.iter().sum::<u64>(), kept + s.accepted.iter().sum::<u64>()))
}

/// The token that ends a text: the fixture's EOS.
pub const END: TokenId = 2;

/// What may come next in a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Next {
    /// One bit for each of the fixture's 512 tokens.
    pub may: [u64; 8],
    /// The token a constraint drafts there. It may be another one that comes.
    pub certain: Option<TokenId>,
}

impl Next {
    pub fn of(may: impl Fn(TokenId) -> bool) -> Next {
        let word = |w: usize| (0..64).fold(0, |word, i| word | (may((w * 64 + i) as TokenId) as u64) << i);
        Next { may: std::array::from_fn(word), certain: None }
    }
    pub fn only(token: TokenId) -> Next {
        Next { certain: Some(token), ..Next::of(|t| t == token) }
    }
    pub fn has(&self, token: TokenId) -> bool {
        self.may[token as usize / 64] >> (token % 64) & 1 == 1
    }
}

/// What may come after a text, for every text.
pub type Rule = Arc<dyn Fn(&[TokenId]) -> Next + Send + Sync>;

/// Which token may follow another in the free text of a [`form`].
pub type Pair = fn(TokenId, TokenId) -> bool;
/// A third of the vocabulary, another one behind every token: the model's own choice seldom is in it, and
/// the token next to it never is.
pub const THIRD: Pair = |before, t| t >= 16 && (t + before) % 3 == 0;
/// Half of it, and the token next to one that may come mostly may, too.
pub const HALF: Pair = |_, t| t >= 256;

/// A form of so many fields: a label of three tokens, for which there is one text, then `free` tokens of
/// which each `may` follow the one before; behind the last field the end, and nothing else.
pub fn form(fields: usize, free: usize, may: Pair) -> Rule {
    Arc::new(move |text| {
        let (field, at) = (text.len() / (3 + free), text.len() % (3 + free));
        if field == fields {
            Next::only(END)
        } else if at < 3 {
            Next::only((20 + 40 * field + at) as TokenId)
        } else {
            let before = text[text.len() - 1];
            Next::of(|t| may(before, t))
        }
    })
}

/// How long the text of a [`form`] is, the end included.
pub const fn form_len(fields: usize, free: usize) -> usize {
    fields * (3 + free) + 1
}

/// `rule`, certain of a token wherever it allows one: of `text`'s, which is what comes, or, behind a token
/// in three, of another one that may.
pub fn guessing(rule: &Rule, text: &[TokenId]) -> Rule {
    let (rule, comes) = (rule.clone(), text.to_vec());
    Arc::new(move |text| {
        let next = rule(text);
        let right = comes.get(text.len()).copied().filter(|&t| next.has(t));
        let wrong = (0..512).find(|&t| next.has(t) && Some(t) != right);
        Next { certain: if text.last().is_some_and(|t| t % 3 == 0) { wrong.or(right) } else { right.or(wrong) }, ..next }
    })
}

/// `req` for a text that goes by `rule`, and what the engine asks and says about it.
pub fn under(rule: &Rule, req: GenerateRequest) -> (GenerateRequest, Arc<Asked>) {
    let c = Ruled::new(rule);
    let asked = c.asked.clone();
    (GenerateRequest { constraint: Some(Box::new(c)), ignore_eos: false, ..req }, asked)
}

/// What the engine asked of a [`Ruled`] constraint and its copies.
#[derive(Debug, Default)]
pub struct Asked {
    /// The windows it wanted masks for, as so many drafts.
    pub masks: Mutex<Vec<usize>>,
    /// The tokens it said were emitted.
    pub commits: Mutex<Vec<TokenId>>,
}

/// A constraint that goes by a rule, and holds the engine to what it promises.
#[derive(Clone)]
pub struct Ruled {
    rule: Rule,
    text: Vec<TokenId>,
    pub asked: Arc<Asked>,
}

impl std::fmt::Debug for Ruled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ruled after {:?}", self.text)
    }
}

impl Ruled {
    pub fn new(rule: &Rule) -> Ruled {
        Ruled { rule: rule.clone(), text: vec![], asked: Arc::default() }
    }

    fn after(&self, drafts: &[TokenId]) -> Next {
        let text = [&self.text, drafts].concat();
        // Nothing follows the end.
        if text.last() == Some(&END) {
            Next::of(|_| false)
        } else {
            (self.rule)(&text)
        }
    }
}

impl Constraint for Ruled {
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
        assert_eq!(masks.len(), 8 * (1 + drafts.len()));
        assert!(masks.iter().all(|&w| w == 0), "the masks are empty at first");
        for (i, mask) in masks.chunks_exact_mut(8).enumerate() {
            assert!(i == 0 || self.after(&drafts[..i - 1]).has(drafts[i - 1]), "a draft that `draft` would have cut: {drafts:?}");
            mask.copy_from_slice(&self.after(&drafts[..i]).may);
        }
        self.asked.masks.lock().unwrap().push(drafts.len());
    }
    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
        let mut n = 0;
        while n < len && self.after(&drafts[..n]).has(drafts[n]) {
            n += 1;
        }
        while n < drafts.len() {
            let Some(certain) = self.after(&drafts[..n]).certain else { break };
            drafts[n] = certain;
            n += 1;
        }
        n
    }
    fn commit(&mut self, emitted: &[TokenId]) {
        for &t in emitted {
            assert!(self.after(&[]).has(t), "{t} after {:?}", self.text);
            self.text.push(t);
        }
        self.asked.commits.lock().unwrap().extend(emitted);
    }
    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

/// Prompts that share nothing, the tokens K = 0 emits behind each, and the two put together.
pub fn conversations(n: usize, tokens: u32) -> (Vec<GenerateRequest>, Vec<Vec<TokenId>>, Vec<Vec<TokenId>>) {
    let r = rig();
    let requests: Vec<_> = (0..n).map(|i| fixed(&r.prompt(&format!("{i}: conversation number {i}")), tokens)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect();
    let whole = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
    (requests, want, whole)
}

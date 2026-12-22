//! A tiny-fixture engine rig for tests at seam S1: the real artifact, `MemStore`, the reference
//! backend and the host state pool, with the backend and pool shared so a test can observe them.
#![allow(dead_code)]
pub mod dense;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use sparkplug_core::arch::{ModelArch, WindowLimits};
use sparkplug_core::backend::{Backend, Dev, KernelCall, SpkSlotView, SpkStepCtl, SPK_HEAD_ARGMAX};
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, HeadConfig, HostDraftConfig, HostDrafterFactory,
    Precapture, RouterConfig,
};
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::ids::{Position, RecipeId, SlotId, TokenId};
use sparkplug_core::reference::k09::{committed_state, GdpState};
use sparkplug_core::testing::{AfterLaunch, CallFilter, Gate, IdleWork, InterposedBackend, LaneLog, OpenOnDrop, SampleRewrite, SharedBackend, SharedPool};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{TensorRole, WeightStore};
use sparkplug_core::{HostStatePool, PoolConfig, RuntimeProfile};
use sparkplug_format::fixture::dense::Variant;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_models::model_with_window;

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

/// Makes another architecture of one.
pub type WrapArch = fn(Arc<dyn ModelArch>) -> Arc<dyn ModelArch>;

pub struct RigOptions {
    pub recipe: RecipeId,
    /// The tiny dense artifact of this variant instead of the hybrid fixture of `recipe`.
    pub dense: Option<Variant>,
    /// Not-a-number in the artifact's final norm: no pass computes a finite logit.
    pub nan_norm: bool,
    /// `EngineConfig::runtime_profile` (default `auto`).
    pub runtime_profile: RuntimeProfile,
    pub max_prefill_rows: u32,
    /// `EngineConfig::interleaved_prefill_rows`; `None` keeps the default.
    pub interleaved_prefill_rows: Option<u32>,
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
    /// `EngineConfig::full_k_batch`: the most slots of a program that makes `default_k` drafts
    /// for each; every one here, so that a test decides K by itself.
    pub full_k_batch: u32,
    /// A host drafter (`Engine::open_with_drafter`) and `EngineConfig::host_drafts`.
    pub host: Option<HostDrafterFactory>,
    pub host_drafts: HostDraftConfig,
    /// `EngineConfig::dual_stream`, and where the backend logs its lanes (`log_lanes`).
    pub dual_stream: bool,
    pub lanes: Option<LaneLog>,
    /// What the pool does in the engine's idle time; `None` keeps the pool's own work, which is none.
    pub on_idle: Option<IdleWork<HostStatePool>>,
    /// The architecture's windows (version 1's), and the rows of one the backend says it computes
    /// exactly (`None`: what the reference backend says).
    pub window: WindowLimits,
    pub window_rows: Option<u32>,
    /// The rows of a step program the backend says it takes; `None`: as many as the reference backend
    /// does, which is more than the device (`SPK_STEP_ROWS`).
    pub program_rows: Option<u32>,
}

impl Default for RigOptions {
    fn default() -> Self {
        RigOptions {
            recipe: RecipeId::W25_INT4_MXFP8,
            dense: None,
            nan_norm: false,
            runtime_profile: RuntimeProfile::Auto,
            max_prefill_rows: 8_192,
            interleaved_prefill_rows: None,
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
            full_k_batch: 8,
            host: None,
            host_drafts: HostDraftConfig::default(),
            dual_stream: EngineConfig::default().dual_stream,
            lanes: None,
            on_idle: None,
            window: WindowLimits::V1,
            window_rows: None,
            program_rows: None,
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
}

pub fn rig() -> Rig {
    rig_with(RigOptions::default())
}

pub fn rig_with(o: RigOptions) -> Rig {
    let mut bytes = match o.dense {
        Some(v) => dense_artifact(v),
        None => artifact(o.recipe).to_vec(),
    };
    if o.nan_norm {
        let at = MemStore::from_bytes(&bytes).unwrap().tensor(TensorRole::FinalNorm, None).unwrap().desc.offset as usize;
        bytes[at..at + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    }
    let store = Arc::new(MemStore::from_bytes(&bytes).unwrap());
    let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
    let arch = model_with_window(store.as_ref(), &RouterConfig::default(), o.window).unwrap();
    let arch = match o.arch {
        Some(f) => f(arch),
        None => arch,
    };
    let geom = arch.state_geometry();
    let mut shared = SharedBackend::new();
    let pool_cfg = PoolConfig { slots: o.slots, capacity_tokens: o.max_context as u64, checkpoint_budget: o.checkpoint_budget, turn_keep: o.turn_keep };
    let pool = SharedPool::new(HostStatePool::new(geom, pool_cfg, &mut shared).unwrap().with_policy(o.anchor_interval, o.fork_threshold));
    let pool = match o.on_idle {
        Some(work) => pool.on_idle(work),
        None => pool,
    };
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
    if let Some(rows) = o.window_rows {
        ib = ib.window_rows(rows);
    }
    if let Some(rows) = o.program_rows {
        ib = ib.program_rows(rows);
    }
    let gate = ib.gate.clone();
    let backend: Box<dyn Backend> = Box::new(ib);
    let mut cfg = EngineConfig {
        max_context: o.max_context,
        max_prefill_rows: o.max_prefill_rows,
        queue_capacity: o.queue_capacity,
        default_k: o.default_k,
        head: o.head,
        precapture: o.precapture,
        step_batch: o.step_batch,
        full_k_batch: o.full_k_batch,
        runtime_profile: o.runtime_profile,
        host_drafts: o.host_drafts,
        dual_stream: o.dual_stream,
        ..Default::default()
    };
    if let Some(c) = o.max_concurrency {
        cfg.max_concurrency = c;
    }
    if let Some(rows) = o.interleaved_prefill_rows {
        cfg.interleaved_prefill_rows = rows;
    }
    cfg.telemetry.enabled = o.telemetry;
    let parts = EngineParts { arch, weights: store, backend, pool: Box::new(pool.clone()) };
    let engine = Engine::open_with_drafter(cfg, parts, o.host).unwrap();
    Rig { _gate_opens: OpenOnDrop(gate.clone()), engine, backend: shared, pool, gate, tokenizer, recurrent_bytes: geom.recurrent_bytes }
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

/// `f` while `flag` is set.
pub fn armed(flag: &Arc<std::sync::atomic::AtomicBool>, mut f: CallFilter) -> CallFilter {
    let flag = flag.clone();
    Box::new(move |c: &KernelCall<'_>| flag.load(std::sync::atomic::Ordering::SeqCst) && f(c))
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
}

impl ScriptState {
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
                KernelCall::SampleVerify(a) => {
                    st.ctl = a.ctl;
                    let slot = st.slot;
                    let entries = if slot == 0 { 0 } else { a.rows.checked_div(a.entry_rows).unwrap_or(1) } as u64;
                    for e in 0..entries {
                        let (mut c, mut v) = ([0u8; SpkStepCtl::BYTES], [0u8; SpkSlotView::BYTES]);
                        backend.read(a.ctl + e * SpkStepCtl::BYTES as u64, &mut c).unwrap();
                        backend.read(slot + e * SpkSlotView::BYTES as u64, &mut v).unwrap();
                        st.views.insert(SpkStepCtl::from_bytes(&c).slot_id, SpkSlotView::from_bytes(&v));
                    }
                }
                KernelCall::DsaIndex(a) => st.slot = a.slot,
                // The draft head: the shortlist's argmax for each entry, into its control block's
                // `window_ids[1 + j]`.
                KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
                    let j = ((a.argmax_out - st.ctl - SpkStepCtl::window_id_offset(1)) / 4) as usize;
                    for e in 0..a.rows as u64 {
                        let mut bytes = [0u8; SpkStepCtl::BYTES];
                        backend.read(st.ctl + e * SpkStepCtl::BYTES as u64, &mut bytes).unwrap();
                        let Some((kind, token)) = st.draft(&SpkStepCtl::from_bytes(&bytes), j) else { continue };
                        backend.write(a.argmax_out + e * a.argmax_stride as u64, &token.to_le_bytes()).unwrap();
                        st.rewritten[(kind == Draft::Wrong) as usize] += 1;
                    }
                }
                _ => {}
            }
        })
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

    /// The KV rows and indexer keys of positions `[0, upto)` of one KV layer.
    pub fn kv(&self, view: &SpkSlotView, layer: usize, upto: Position) -> (Vec<u8>, Vec<u8>) {
        use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
        let rows = self.backend.read_bytes(view.kv_rows[layer], upto as usize * kv_row_bytes(32) as usize);
        let keys = self.backend.read_bytes(view.index_keys[layer], upto as usize * index_key_bytes(16) as usize);
        (rows, keys)
    }
}

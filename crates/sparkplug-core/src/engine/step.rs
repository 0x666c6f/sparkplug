//! The engine thread: its rounds, the step loop and finalisation (ARCHITECTURE.md §7.2, §9.2), for
//! up to `min(max_concurrency, slots)` active requests. (`admit` has the way from the queue to the
//! first step.)
//!
//! A round is one prefill pass, over one or more prompts, and then one
//! step of every request that decodes: continuous batching with chunked prefill interleaved with decode
//! (ADR-003 revised). So every stream has as many steps as any other, however many programs a round
//! takes, and waits for no more than one pass between two of them. Which decoding slots share a step
//! program, and how long its windows are, is [`plan_steps`]' to say: a program has up to `step_batch`
//! entries, up to sixteen on the device. The windows of all its slots go through the
//! weights together, and every slot's state is reached through its own step control block and slot
//! record, entry by entry behind the control addresses. A block is written only when the host changed
//! it or another request was there, so a stable set of slots writes nothing between steps. What a
//! program computes for a slot does not depend on the others: a request emits what it emits alone.
//!
//! A step is a window of `1 + K` rows (ARCHITECTURE.md §9.3): the request's last token and K drafts,
//! which the previous step left or the host wrote (`window`). Verification keeps the leading rows whose
//! draft was the token sampled for it; the commit is what follows from that — the tokens fed to the
//! kept rows join the slot's history, `context_len` and `ring_base` move past them — and rollback is that
//! the other rows' KV rows and ring entries are beyond both. K is the request's, or what pays in the
//! program (`k`), bounded by the drafts at hand, by the tokens left to generate and by the room left in
//! the slot.
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::admit::{CutPass, Wait};
use super::batch::{plan_steps, BatchPlan, StepClass, StepEntry, MAX_STEP_BATCH};
use super::draft::window_ks;
use super::fault::{faulted, numeric_fault, too_many, Faults};
use super::fifo::{Next, Queued};
use super::host::{Asked, Drawing, Drawn, HostHead, Path};
use super::k::{KRule, Need};
use super::pictures::Desk;
use super::prefill::Turns;
use super::window::Drafting;
use super::*;
use crate::arch::{
    BoundArch, ControlAddrs, Drafter, HeadMode, Limits, PackedScales, ProgramOutputs, ScratchMap, StepPart, StepShape, W2Columns, WindowLimits, FP8_SCRATCH,
};
use crate::backend::{Backend, Dev, GraphCapture, GraphId, MemClass, SpkSlotView, SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, SlotId, TokenId};
use crate::picture::unmarked;
use crate::profile::ResolvedProfile;
use crate::sampled_drafts::{self, Coupled, Records};
use crate::sampler::{verify_commit, Sampler, SamplerSite};
use crate::speculation::{program_rows, Operands};
use crate::state::{CheckpointKind, KvPoolConfig, Outcome, SlotLease, StatePool};
use crate::telemetry::{
    mtp_observe, CacheLoss, CacheOutcome, ChunkRecord, DraftSource, Ending, HeadFallback, LiveCounters, Mode, PanicSite, Quantiles, RequestRecord, SpanKind,
    StateGauges, StepNote, StepShapeWord, MTP_POSITIONS,
};
use crate::weights::{Residency, TensorRole, WeightStore};

pub(super) struct Runner {
    pub(super) cfg: EngineConfig,
    pub(super) backend: Box<dyn Backend>,
    pub(super) pool: Box<dyn StatePool>,
    pub(super) bound: Box<dyn BoundArch>,
    pub(super) control: ControlAddrs,
    pub(super) outputs: ProgramOutputs,
    pub(super) vocab: usize,
    /// The logits the host samples from.
    pub(super) head: HostHead,
    pub(super) eos: TokenId,
    pub(super) ring_entries: u32,
    pub(super) capacity: Position,
    /// Whose prompt the next prefill pass reads.
    pub(super) turns: Turns,
    /// The prefill pass that is under way in parts.
    pub(super) cut: Option<CutPass>,
    /// For each slot, the token after the last one of its history: what the drafter's last KV row
    /// there was made with.
    pub(super) next_token: Vec<Option<TokenId>>,
    /// For each slot, whether a request has it.
    pub(super) taken: Vec<bool>,
    /// Whether the slots share a pool of KV pages.
    pub(super) paged: bool,
    /// The request whose turn it is, if there were too few free pages for it to begin.
    /// A departure or a newly shareable page can let it try again.
    pub(super) pageless: Option<RequestId>,
    pub(super) lossy: bool,
    /// The runtime profile this engine runs (ADR-011): fixed for its life, on every request record.
    pub(super) runtime_profile: ResolvedProfile,
    /// KV arena bytes per committed position (all layers, rows + keys).
    pub(super) kv_per_pos: u64,
    /// Blocks of the trunk with a router: how often a row of a step is routed.
    moe_blocks: u64,
    /// The most entries of a step program: `EngineConfig::step_batch`, within what the backend and
    /// the architecture's program take and what can be active.
    pub(super) step_batch: usize,
    /// The most rows of a step program, over the windows of all its entries ([`program_rows`]).
    pub(super) step_rows: usize,
    /// `EngineConfig::full_k_batch`.
    pub(super) full_k: usize,
    /// What the rows cost where the engine picks the K; `None` if it does so for nobody.
    pub(super) costs: Option<StepCosts>,
    /// Step programs run so far.
    pub(super) programs: u64,
    /// The time the step that runs has spent capturing graphs, µs.
    captured_us: u64,
    /// The requests whose step control blocks and slot records are in control memory, by entry.
    pub(super) residents: Vec<Option<RequestId>>,
    /// `DeviceCaps::in_graph_stochastic` of the backend.
    pub(super) stochastic_in_graph: bool,
    /// The largest K of a step, with drafts of the MTP drafter's and with the host's ([`window_ks`]).
    pub(super) k_max: u8,
    pub(super) host_k_max: u8,
    /// The host drafters nobody has: there is one for every request that can be active.
    pub(super) drafters: Vec<Box<dyn HostDrafter>>,
    /// The Q2 screen serves the steps of eligible requests.
    pub(super) screen: bool,
    /// The draft records of all slots, `sampled_drafts::SLOT_BYTES` each; 0: every request has greedy drafts.
    pub(super) draft_records: Dev,
    /// Screened steps since the last audited one.
    pub(super) since_audit: u32,
    /// The step programs captured as graphs, by [`StepShape::program`]; `None` for one the backend could not
    /// capture, which runs launch by launch.
    pub(super) graphs: HashMap<StepShape, Option<GraphId>>,
    /// Control blocks and slot records on their way to control memory and back.
    bytes: Vec<u8>,
    /// What `EngineConfig::packed_scales` did.
    packed_scales: PackedScales,
    /// What `EngineConfig::w2_columns` did.
    w2_columns: W2Columns,
    /// The numeric faults of the last while: too many end the engine.
    faults: Faults,
    /// `None` without an image encoder.
    pub(super) desk: Option<Desk>,
    // Keeps adopted weight memory alive for as long as the backend may read it.
    pub(super) _weights: Arc<dyn WeightStore>,
}

/// On the engine thread's stack from its first statement to its last. However the thread ends, an
/// engine nobody stopped does not go on looking alive.
pub(super) struct Ended(pub Arc<Shared>);

impl Drop for Ended {
    fn drop(&mut self) {
        let panicking = std::thread::panicking();
        if panicking {
            self.0.tel.panicked(PanicSite::Engine);
        }
        if panicking || !self.0.stopping.load(Ordering::SeqCst) {
            self.0.fail(&EngineError::Device("the engine thread ended".into()));
        }
    }
}

pub(crate) fn engine_thread(
    cfg: EngineConfig,
    parts: EngineParts,
    runtime_profile: ResolvedProfile,
    drafter: Option<HostDrafterFactory>,
    sh: Arc<Shared>,
    ready: Sender<Result<(), EngineError>>,
) {
    let _ended = Ended(sh.clone());
    let mut runner = match Runner::start(cfg, parts, runtime_profile, drafter, sh.fifo.slots) {
        Ok(r) => r,
        Err(e) => {
            sh.fail(&e);
            let _ = ready.send(Err(e));
            return;
        }
    };
    runner.publish_state(&sh);
    sh.stat(|s| {
        s.packed_scales = runner.packed_scales;
        s.w2_columns = runner.w2_columns;
    });
    sh.set_health(Health::Ready);
    let _ = ready.send(Ok(()));
    let mut active: Vec<Active> = Vec::new();
    // A panic is a fault like a device error: it ends the engine, and nobody is left waiting. The
    // panic hook has printed what and where; clients learn only that it happened.
    let served = catch_unwind(AssertUnwindSafe(|| runner.serve(&sh, &mut active)));
    let fault = match served {
        Ok(Ok(())) => return,
        Ok(Err(e)) => e,
        Err(_) => {
            sh.tel.panicked(PanicSite::Engine);
            EngineError::Device("the engine thread panicked".into())
        }
    };
    sh.fail(&fault);
    runner.publish_positions(&sh, &[]);
    for a in &active {
        runner.fail(&sh, a, &fault);
    }
    // Everyone has their last event. Now the pool forgets what the faulted requests left in their
    // slots — last, because the pool may be what panicked.
    for a in active {
        if let Some(lease) = a.lease {
            runner.pool.release(lease, Outcome::Faulted);
        }
    }
    runner.publish_state(&sh);
}

/// Finishes a request that never ran (queued at shutdown).
pub(crate) fn finish_unrun(sh: &Shared, q: Queued, reason: FinishReason) {
    sh.finished(&q, sh.unrun, 0, Ending::Cancelled, [0; 3]);
    sh.stat(|s| s.cancelled += 1);
    sh.transition(q.id, RequestState::Done(DoneReason::Cancelled));
    let _ = q.tx.try_send(Event::Finished { reason, usage: Usage::default(), timings: Timings::default() });
}

/// Fails a request that never ran (queued when the engine failed).
pub(crate) fn fail_unrun(sh: &Shared, q: Queued, e: EngineError) {
    sh.finished(&q, sh.unrun, 0, Ending::Failed, [0; 3]);
    sh.stat(|s| s.failed += 1);
    sh.transition(q.id, RequestState::Done(DoneReason::Failed));
    let _ = q.tx.try_send(Event::Failed(e));
}

/// What ended a request early.
pub(super) enum Stop {
    Cancelled,
    Fatal(EngineError),
}

impl From<EngineError> for Stop {
    fn from(e: EngineError) -> Self {
        Stop::Fatal(e)
    }
}
impl From<crate::error::BackendError> for Stop {
    fn from(e: crate::error::BackendError) -> Self {
        Stop::Fatal(e.into())
    }
}
impl From<crate::error::ArchError> for Stop {
    fn from(e: crate::error::ArchError) -> Self {
        Stop::Fatal(e.into())
    }
}
impl From<crate::error::StateError> for Stop {
    fn from(e: crate::error::StateError) -> Self {
        Stop::Fatal(e.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    /// Has no slot yet: a request ahead of it reads a prefix of its prompt.
    Waiting,
    Prefill,
    Decode,
}

/// The tokens of an answer whose steps allocate nothing: the lists that grow with it have room for as many
/// from the start. A longer one grows them now and then.
pub(super) const ROOM: usize = 4_096;

/// What telemetry accumulates about one request (exact samples; folded into a `RequestRecord`).
#[derive(Default)]
pub(super) struct Trace {
    pub(super) restore_us: u64,
    pub(super) shared_prefix: u64,
    pub(super) cache: CacheOutcome,
    pub(super) loss: Option<CacheLoss>,
    pub(super) chunks: Vec<ChunkRecord>,
    pub(super) step_us: Vec<u64>,
    pub(super) itl_us: Vec<u64>,
    pub(super) first_emit: Option<Instant>,
    pub(super) last_emit: Option<Instant>,
    pub(super) drafted: [u32; MTP_POSITIONS],
    pub(super) accepted: [u32; MTP_POSITIONS],
    pub(super) committed: u64,
    pub(super) candidates: u64,
    pub(super) k_max: u8,
    /// The drafter ran, if only to keep its rows, in a step that had room for a draft.
    pub(super) drafter: bool,
    pub(super) max_batch: u32,
    /// It was left out of a round since its last token: its client had not read what was there.
    pub(super) waited: bool,
}

/// What becomes of a request after its step.
enum After {
    Step,
    Finish(FinishReason),
    /// Its constraint allows no token where its text stands, and the text is not at its end.
    DeadEnd,
    /// Its logits were not numbers.
    Fault,
}

/// What becomes of the entries of a step program.
type Outcomes = SmallVec<[(RequestId, After); MAX_STEP_BATCH as usize]>;

/// The control blocks of a program's entries.
type Ctls = SmallVec<[SpkStepCtl; MAX_STEP_BATCH as usize]>;

/// The entries of a step program after sampling and verification.
type Samples = SmallVec<[Sampled; MAX_STEP_BATCH as usize]>;

/// The control block a program found, with what the trunk and the head counted in it since, and whether that was
/// numbers: for another program over the same window.
fn again((pre, after): (&SpkStepCtl, &SpkStepCtl)) -> SpkStepCtl {
    let flags_out = pre.flags_out | (after.flags_out & CTL_NUMERIC_FAULT);
    SpkStepCtl { active_routes: after.active_routes, cand_count: after.cand_count, flags_out, ..*pre }
}

/// One entry of a step program after sampling and verification.
struct Sampled {
    /// Its control block after the program.
    ctl: SpkStepCtl,
    /// The host drew its tokens, for whatever reason; otherwise K14 did.
    host: bool,
    /// The Q2 screen served it.
    screened: bool,
    logprobs: Option<Vec<TokenLogprobs>>,
    /// Its constraint allows nothing behind these tokens: they are the last ones, and what the program made
    /// of the window does not count.
    dead_end: Option<SmallVec<[TokenId; 8]>>,
}

impl Sampled {
    fn emitted(&self) -> &[TokenId] {
        &self.ctl.emit_ids[..self.ctl.n_emit as usize]
    }
    fn stopped(&self) -> bool {
        self.ctl.flags_out & CTL_STOP_HIT != 0
    }
    /// What the program made of its window counts: its logits were numbers, and its constraint allows the tokens.
    fn stands(&self) -> bool {
        !faulted(&self.ctl) && self.dead_end.is_none()
    }
    /// A matched stop token counts, even when the verifier also matched drafts after it.
    fn kept(&self, k: u8) -> usize {
        self.ctl.n_acc.min(self.ctl.n_emit).min(k as u32) as usize
    }
}

/// An admitted request.
pub(super) struct Active {
    pub(super) q: Queued,
    pub(super) sampler: Box<dyn Sampler>,
    pub(super) lease: Option<SlotLease>,
    pub(super) slot: SlotId,
    pub(super) view: SpkSlotView,
    /// This request's step control block (authoritative while another request is resident).
    pub(super) ctl: SpkStepCtl,
    /// Its stop tokens that the block has no room for, in order. With any, it runs without drafts.
    pub(super) more_stops: Vec<TokenId>,
    pub(super) phase: Phase,
    /// While it waits: for whom.
    pub(super) wait: Wait,
    /// The next row of the prompt to read: the rows before it are in the slot.
    pub(super) read: Position,
    pub(super) base: u32,
    pub(super) emitted: Vec<TokenId>,
    /// The Q2 screen serves this request's steps: K14 samples it, from parameters the screen's
    /// candidates are exact for.
    pub(super) screened: bool,
    /// The request runs steps with drafts of the MTP drafter: its prefill and every one of its steps keep
    /// that one's KV rows.
    pub(super) speculates: bool,
    /// The drafts of its windows.
    pub(super) drafting: Drafting,
    /// What its constraint allows at each row of the window that runs. Empty: nobody has asked
    /// ([`HostHead::ask`]).
    pub(super) masks: Vec<u64>,
    /// The sampled drafts of the window that runs, where the host samples its rows.
    pub(super) coupled: Coupled,
    /// The number of its last program (`Runner::programs`); of the next one when its prompt was read.
    pub(super) stepped: u64,
    pub(super) usage: Usage,
    pub(super) timings: Timings,
    pub(super) t_admit: Instant,
    /// The shared pool has pages for its next row and for no window behind it: a step without drafts (`grow`).
    pub(super) cramped: bool,
    pub(super) k_requested: u8,
    /// Every program runs at `k_requested`; otherwise that is the most, and the engine picks.
    pub(super) fixed_k: bool,
    pub(super) tr: Trace,
}

impl Active {
    /// What its tokens are drawn with on the host.
    pub(super) fn drawing(&mut self) -> Drawing<'_> {
        Drawing {
            req: &mut self.q.req,
            sampler: &mut self.sampler,
            constraint: &mut self.drafting.constraint,
            masks: &mut self.masks,
            emitted: &mut self.emitted,
            coupled: &mut self.coupled,
        }
    }
    fn interrupted(&self, sh: &Shared) -> bool {
        if self.q.cancelled() {
            return true;
        }
        if sh.stopping.load(Ordering::SeqCst) {
            if let Some(d) = *locked(&sh.deadline) {
                return Instant::now() >= d;
            }
        }
        false
    }
    pub(super) fn check(&self, sh: &Shared) -> Result<(), Stop> {
        if self.interrupted(sh) {
            Err(Stop::Cancelled)
        } else {
            Ok(())
        }
    }
    /// Whether the client's stream has room for all a step may send: how many tokens there are and
    /// they, and the end. A request whose client does not read waits; nobody waits for that client.
    fn heard(&self) -> bool {
        self.q.tx.capacity() >= 3
    }
    /// Sends an event; a closed stream means the client is gone, which cancels the request.
    fn send(&self, e: Event) -> Result<(), Stop> {
        self.q.tx.try_send(e).map_err(|_| Stop::Cancelled)
    }
    /// Takes token ids into the answer.
    fn keep(&mut self, sh: &Shared, ids: &[TokenId]) {
        self.emitted.extend_from_slice(ids);
        if sh.tel.enabled() {
            LiveCounters::add(&sh.tel.live.decode_tokens, ids.len() as u64);
        }
    }
    /// Sends token ids, recording the engine-side inter-token latency.
    fn emit(&mut self, sh: &Shared, ids: SmallVec<[TokenId; 8]>, logprobs: Option<Vec<TokenLogprobs>>) -> Result<(), Stop> {
        let now = Instant::now();
        match self.tr.last_emit {
            Some(prev) => {
                let us = now.saturating_duration_since(prev).as_micros() as u64;
                self.tr.itl_us.push(us);
                sh.tel.itl(us);
            }
            None => self.tr.first_emit = Some(now),
        }
        self.tr.last_emit = Some(now);
        self.send(Event::Tokens { ids, logprobs })
    }
    pub(super) fn state(&self, sh: &Shared, s: RequestState) {
        sh.transition(self.q.id, s);
    }
    /// The steps of a request whose drafts never paid carried the drafter all the same: their times are
    /// not those of K = 0. An answer too short for a draft counts as K = 0, as it always has.
    pub(super) fn mode(&self, lossy: bool) -> Mode {
        Mode::of(self.tr.k_max.max(self.tr.drafter as u8), lossy)
    }
    /// Rows of the prompt still to read: all but the last token's, which is the first step's.
    pub(super) fn prefill_left(&self) -> Position {
        self.q.req.prompt.len() as Position - 1 - self.read
    }
}

struct ControlSizes {
    controls: usize,
    ctl: u64,
    slot: u64,
    ids: u64,
    bitmap: u64,
}

impl ControlSizes {
    fn new(active_slots: u32, entries: u32, prefill_rows: u32) -> Self {
        // Prefill can place more slots than a decode graph has entries.
        let controls = active_slots.min(prefill_rows).max(entries) as u64;
        Self {
            controls: controls as usize,
            ctl: controls * SpkStepCtl::BYTES as u64,
            slot: controls * SpkSlotView::BYTES as u64,
            ids: prefill_rows as u64 * 2 * 4, // Packed ids and their per-row successors.
            bitmap: controls * 16,
        }
    }
}

/// Engine control and ID buffer bytes outside the architecture's scratch plan.
pub fn control_bytes(active_slots: u32, entries: u32, prefill_rows: u32) -> u64 {
    let sizes = ControlSizes::new(active_slots, entries, prefill_rows);
    sizes.ctl + sizes.slot + sizes.ids + sizes.bitmap
}

impl Runner {
    /// `slots` requests are active at once, at most.
    fn start(
        cfg: EngineConfig,
        parts: EngineParts,
        runtime_profile: ResolvedProfile,
        drafter: Option<HostDrafterFactory>,
        slots: usize,
    ) -> Result<Runner, EngineError> {
        let EngineParts { arch, weights, mut backend, pool } = parts;
        let geom = arch.state_geometry();
        if pool.geometry() != &geom {
            return Err(EngineError::Config("state pool geometry differs from the architecture's".into()));
        }
        let held = pool.stats();
        let capacity = context(&cfg, arch.spec(), &held) as Position;
        let kv_per_pos = geom.kv_layers as u64 * (geom.kv_row_bytes + geom.index_key_bytes) as u64;
        // A kernel on a device cannot refuse a row behind the end of a slot, only leave it out (K11): a text that got
        // there would go on without it, and nobody would know. (A pool that names no bytes says nothing about it.)
        let paged = held.pages.total > 0;
        let room = match paged {
            true => Some(held.pages.per_slot as u64 * KvPoolConfig::PAGE),
            false => held.kv_bytes_reserved.checked_div(held.slots as u64 * kv_per_pos),
        };
        if let Some(room) = room.filter(|room| (1..capacity).contains(room)) {
            return Err(EngineError::Config(format!("state pool slots of {room} tokens for a context of {capacity}")));
        }
        if paged && !arch.reads_page_tables() {
            return Err(EngineError::Config(format!(
                "the kernels of {} do not read KV rows through a page table: it runs without a shared KV pool",
                arch.spec().name
            )));
        }
        if arch.needs_dense_kernels() && !backend.has_dense_kernels() {
            return Err(EngineError::Config(format!(
                "{} needs the dense GQA kernels (K15, K16), which {} does not have: run it on the reference backend",
                arch.spec().name,
                backend.caps().name
            )));
        }
        if let Err(e) = backend.require_v3(&arch.needs_v3()) {
            return Err(EngineError::Config(format!("{}: {e}", arch.spec().name)));
        }
        if weights.residency() == Residency::HostOnly {
            backend.adopt(weights.payload_region(), true)?;
        }
        let step_rows = program_rows(runtime_profile, backend.max_program_rows(), Operands::One);
        let entries = cfg.step_batch.min(backend.caps().step_entries).min(arch.max_step_entries()).min(step_rows).clamp(1, slots as u32);
        let sizes = ControlSizes::new(slots as u32, entries, cfg.max_prefill_rows);
        let ctl = backend.alloc(sizes.ctl, MemClass::Control)?;
        let slot = backend.alloc(sizes.slot, MemClass::Control)?;
        let ids = backend.alloc(sizes.ids, MemClass::Scratch)?;
        let bitmap = backend.alloc(sizes.bitmap, MemClass::Control)?;
        let control = ControlAddrs { ctl: ctl.dev, slot: slot.dev, ids: ids.dev, checkpoint_bitmap: bitmap.dev, checkpoint_out: pool.checkpoint_staging() };
        let spec = arch.spec().clone();
        // Row `r` of a window writes ring entry `ring_base + 1 + r`, and the entry at `ring_base`
        // has to outlive the window (`WindowLimits`). The ring holds the recurrent (GDP) state
        // only: an architecture without any (the dense GQA program) has nothing to outlive. One that
        // keeps its state by position has it in one entry, which every program and copy goes by.
        let ring = geom.ring_entries as u32;
        let ring_holds = if arch.state_by_position() { ring == 1 } else { ring >= spec.max_window_k as u32 + 2 };
        let ring_short = geom.recurrent_bytes > 0 && !ring_holds;
        if spec.max_k > spec.max_window_k || spec.max_window_k as u32 >= WindowLimits::MAX_ROWS || ring_short {
            return Err(EngineError::Config(format!(
                "windows of {} drafts ({} for the MTP drafter) over {} ring entries",
                spec.max_window_k, spec.max_k, geom.ring_entries
            )));
        }
        // The drafter's program uses kernel operations a backend may lack (docs/M2_NOTES.md): without
        // them it runs K = 0.
        let (k_max, host_k_max) = window_ks(&spec, backend.as_ref(), cfg.host_drafts.max_k);
        // The architecture's program refuses a step of more rows than it has scratch for, so no window
        // the kernels would compute differently can run, whoever asks for it.
        let limits = Limits {
            max_prefill_rows: cfg.max_prefill_rows,
            // The largest window, the MTP drafter's or the host's.
            max_step_rows: 1 + k_max.max(host_k_max) as u32,
            max_step_entries: entries,
            max_program_rows: step_rows,
            max_context: capacity as u32,
        };
        let mut scratch = ScratchMap { control, ..Default::default() };
        let mut plan = arch.scratch_plan(&limits);
        if let Some(ring) = backend.expert_ring().filter(|_| cfg.expert_ring) {
            arch.plan_for_ring(&mut plan, &limits, ring);
        }
        if !cfg.prefill_fp8.is_empty() {
            arch.plan_for_fp8(&mut plan, &limits, cfg.prefill_fp8);
        }
        for (name, bytes) in plan.buffers {
            scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch)?);
        }
        // The drafter's layer comes after the trunk's.
        let moe_blocks = weights.tensors().iter().filter(|t| t.role() == Some(TensorRole::MoeGate) && t.layer < spec.n_blocks).count() as u64;
        let mut bound = arch.bind(weights.as_ref(), &scratch, weights.recipe())?;
        let outputs = bound.outputs();
        let desk = match backend.pictures() {
            Some(_) if !bound.takes_pictures() => return Err(EngineError::Config(format!("{} takes no pictures", spec.name))),
            Some(pictures) => Some(Desk::open(pictures, &spec, weights.as_ref(), cfg.picture_cache, backend.as_mut())?),
            None => None,
        };
        let stochastic_in_graph = backend.caps().in_graph_stochastic;
        // So does the screened head: without them a device runs the full one.
        let head_screen = backend.caps().head_screen;
        let screen = head_screen && cfg.head.screen && bound.enable_screen(cfg.head.margin, cfg.head.cap);
        // Lever L1 builds the draft head's Q2 copy here, once, through the backend.
        if head_screen && cfg.head.draft_screen && k_max > 0 {
            bound.enable_draft_screen(backend.as_mut(), cfg.head.margin, cfg.head.cap)?;
        }
        // This writes into the weights: into the engine's own copies, never into a mapped file.
        let packed_scales = match weights.residency() {
            Residency::Device if cfg.packed_scales => bound.pack_scales(backend.as_mut())?,
            _ => PackedScales::default(),
        };
        // So does this.
        let w2_columns = match weights.residency() {
            Residency::Device if cfg.w2_columns => bound.store_w2_columns(backend.as_mut())?,
            _ => W2Columns::default(),
        };
        if cfg.dual_stream {
            bound.enable_dual_stream();
        }
        // The lossy switch (`--prefill-fp8`): only a backend that has the path, and has its scratch, gets calls
        // that ask for it.
        if let Some(buf) = scratch.buffers.get(FP8_SCRATCH) {
            if backend.prefill_fp8(buf.dev, buf.bytes)? {
                bound.enable_prefill_fp8(cfg.prefill_fp8);
            }
        }
        // Sampled drafts need both screens and K14's draw, and windows that only the MTP drafter writes: a
        // host drafter's choice between its drafts and those depends on what was drawn.
        let sampled = matches!(cfg.draft_rule, DraftRule::Residual { .. }) && screen && k_max > 0 && stochastic_in_graph && drafter.is_none();
        let draft_records = if sampled && bound.enable_sampled_drafts() {
            let bytes = held.slots as u64 * sampled_drafts::SLOT_BYTES;
            let records = backend.alloc(bytes, MemClass::Scratch)?.dev;
            backend.write(records, &vec![0xFF; bytes as usize])?;
            records
        } else {
            0
        };
        if cfg.reuse_draft_selection {
            bound.reuse_draft_selection();
        }
        Ok(Runner {
            capacity,
            turns: Turns::default(),
            cut: None,
            next_token: vec![None; held.slots as usize],
            taken: vec![false; held.slots as usize],
            paged,
            pageless: None,
            lossy: cfg.is_lossy(),
            runtime_profile,
            kv_per_pos,
            moe_blocks,
            step_batch: entries as usize,
            step_rows: step_rows as usize,
            full_k: cfg.full_k_batch as usize,
            costs: match cfg.k_policy {
                KPolicy::Fixed => None,
                KPolicy::Priced(costs) => Some(costs),
            },
            programs: 0,
            captured_us: 0,
            residents: vec![None; sizes.controls],
            cfg,
            backend,
            pool,
            bound,
            control,
            outputs,
            vocab: spec.vocab_size as usize,
            head: HostHead::new(spec.vocab_size as usize),
            eos: spec.eos,
            ring_entries: geom.ring_entries as u32,
            stochastic_in_graph,
            k_max,
            host_k_max,
            drafters: drafter.filter(|_| host_k_max > 0).map_or(vec![], |new| (0..slots).map(|_| new()).collect()),
            screen,
            draft_records,
            since_audit: 0,
            graphs: HashMap::new(),
            bytes: vec![],
            packed_scales,
            w2_columns,
            faults: Faults::default(),
            desk,
            _weights: weights,
        })
    }

    /// The engine's life while nothing is wrong with it: admission and rounds, until the queue is
    /// closed and the last active request has ended. An error ends the engine; the requests it
    /// leaves in `active`, the one it happened in among them, are the caller's to fail.
    fn serve(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        let mut closed = false;
        loop {
            // Admission, in arrival order, while a slot is free. Blocks only when nothing is active.
            while !closed && active.len() < sh.fifo.slots {
                let next = if active.is_empty() {
                    // Idle is Ready before the engine waits for work.
                    sh.turn(Health::Busy, Health::Ready);
                    Some(self.next_when_idle(sh))
                } else {
                    sh.fifo.try_pop()
                };
                let q = match next {
                    None => break,
                    Some(Next::Stop) => {
                        closed = true;
                        break;
                    }
                    Some(Next::Cancelled(q)) => {
                        finish_unrun(sh, *q, FinishReason::Cancelled);
                        continue;
                    }
                    Some(Next::Request(q)) => *q,
                };
                sh.turn(Health::Ready, Health::Busy);
                active.push(self.admit(sh, q));
                if let Some(a) = active.last_mut() {
                    self.lend(a);
                }
                sh.stat(|s| s.max_active = s.max_active.max(active.len() as u32));
                self.line_up(active);
                self.wake(sh, active)?;
            }
            if active.is_empty() {
                if closed {
                    self.finish_idle_work(sh);
                    return Ok(());
                }
                continue;
            }
            self.round(sh, active)?;
        }
    }

    /// Enqueues the step program of `shape`: the replay of its graph, captured the first time
    /// that program runs (ARCHITECTURE.md §9.3), or the same launch list one launch at a time —
    /// with `Precapture::None`, and for a shape the backend did not capture.
    ///
    /// A program is a function of its shape: every pointer in it is an engine-lifetime address,
    /// and what changes from step to step (the window, the position, the slot, the sampling
    /// parameters) reaches the kernels through the control block and the slot record behind
    /// `ControlAddrs`. That is what lets one capture serve every later step of the shape, and of
    /// the other shapes with the same program ([`StepShape::program`]).
    fn run_step(&mut self, sh: &Shared, shape: StepShape) -> Result<(), Stop> {
        if self.cfg.precapture == Precapture::None {
            return Ok(self.bound.emit_step(shape, self.backend.as_mut())?);
        }
        let program = shape.program();
        let graph = match self.graphs.get(&program) {
            Some(g) => *g,
            None => {
                let t = Instant::now();
                let g = self.capture(shape);
                let us = t.elapsed().as_micros() as u64;
                self.graphs.insert(program, g);
                self.captured_us += us;
                let held = self.backend.graph_host_bytes();
                sh.stat(|s| {
                    s.step_graph_host_bytes = held;
                    s.step_graphs += g.is_some() as u64;
                    s.graph_capture_us += us;
                });
                g
            }
        };
        match graph {
            Some(g) => {
                self.backend.run_graph(g)?;
                sh.stat(|s| s.graph_programs += 1);
            }
            None => self.bound.emit_step(shape, self.backend.as_mut())?,
        }
        Ok(())
    }

    /// The graph of `shape`'s program, or `None`: the backend does not capture (the shadow
    /// backend, a profiling or an interposed one), or the capture failed. An error of the program
    /// itself is found again, and reported, when the shape then runs launch by launch.
    fn capture(&mut self, shape: StepShape) -> Option<GraphId> {
        let mut capture = GraphCapture::begin(self.backend.as_mut()).ok()?;
        self.bound.emit_step(shape, capture.backend()).ok()?;
        capture.end().ok()
    }

    fn write_ctls<'a>(&mut self, ctls: impl Iterator<Item = &'a SpkStepCtl>) -> Result<(), EngineError> {
        self.bytes.clear();
        ctls.for_each(|c| self.bytes.extend_from_slice(&c.to_bytes()));
        self.backend.write(self.control.ctl, &self.bytes)?;
        Ok(())
    }

    /// Reads the full head's logits of `rows` rows from row `first` on into `self.head`.
    fn read_logits(&mut self, first: usize, rows: usize) -> Result<(), Stop> {
        Ok(self.head.read(self.backend.as_mut(), self.outputs.logits + (first * self.vocab * 4) as u64, rows)?)
    }

    /// The sampled drafts of the window that `pre` was the control block of when its step began, for the host's
    /// samples of its rows: from the generation of the slot's records that the step began with, which the drafts
    /// made since have left alone.
    fn read_drafts(&mut self, a: &mut Active, pre: &SpkStepCtl) -> Result<(), Stop> {
        a.coupled = match Records::current(pre).filter(|_| pre.k_drafts > 0) {
            Some(at) => Coupled::of(&Records::read(at, pre.k_drafts as usize, |at, out| self.backend.read(at, out))?, pre),
            None => Coupled::default(),
        };
        Ok(())
    }

    /// The tokens K14 sampled for the first `rows` rows.
    fn read_sampled(&mut self, rows: usize) -> Result<Vec<TokenId>, Stop> {
        let mut b = vec![0u8; rows * 4];
        self.backend.read(self.outputs.sampled, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Whether an overflow reaches a token the step of an entry emits, so that the full head has to
    /// serve it. From the full head's logits an overflow is K14's, of any row, and has its flag.
    ///
    /// On a screened step (the audit's included: K14 draws from the candidates there too) it is
    /// K13's alone — K14 draws from at most `cap` (≤ 512) candidates, inside its working set of
    /// SPK_SV_KEEP_MAX — and the candidate counts of the emitted rows tell, not the flag. A row
    /// that overflowed the screen keeps `cap` candidates; one that had exactly `cap` looks the same
    /// and counts as overflowed too. SCREEN_OVERFLOW cannot tell them apart, being one bit for all
    /// rows of the entry: the rows after the commit row, which emit nothing, and those after the
    /// entry's own drafts, which are there only because another entry of the program has more. By
    /// the flag, the neighbours would decide which head serves the entry, and which token it emits
    /// if the screen is a lossy one. A `cap` of the whole vocabulary cuts no row.
    fn overflow_is_emitted(&self, head: HeadMode, ctl: &SpkStepCtl) -> bool {
        if head == HeadMode::Full {
            return ctl.flags_out & CTL_SCREEN_OVERFLOW != 0;
        }
        let (cap, last) = (self.cfg.head.cap, (ctl.commit_row as usize).min(ctl.cand_count.len() - 1));
        (cap as usize) < self.vocab && ctl.cand_count[..=last].iter().any(|&n| n >= cap)
    }

    /// The control blocks of the first `n` entries after a program ran. The one of an entry whose logits were not
    /// numbers says so ([`faulted`]): that ends its request, and is no error of the program.
    fn ctls_after(&mut self, n: usize) -> Result<Ctls, Stop> {
        self.bytes.resize(n * SpkStepCtl::BYTES, 0);
        self.backend.read(self.control.ctl, &mut self.bytes)?;
        Ok(self.bytes.chunks_exact(SpkStepCtl::BYTES).map(SpkStepCtl::from_bytes).collect())
    }

    /// Puts the slot records and step control blocks of `run` behind the control addresses, entry
    /// by entry, as far as other requests are there — and the blocks if `changed`, when the host
    /// changed one. A set of slots that stays together is written once.
    pub(super) fn place<'a>(&mut self, run: impl Iterator<Item = &'a Active> + Clone, mut changed: bool) -> Result<(), EngineError> {
        let here = run.clone().map(|a| Some(a.q.id));
        if !here.clone().eq(self.residents.iter().copied().take(here.clone().count())) {
            self.bytes.clear();
            run.clone().for_each(|a| self.bytes.extend_from_slice(&a.view.to_bytes()));
            self.backend.write(self.control.slot, &self.bytes)?;
            for a in run.clone() {
                self.displace(a.q.id);
            }
            for (entry, id) in self.residents.iter_mut().zip(here) {
                *entry = id;
            }
            changed = true;
        }
        if changed {
            self.write_ctls(run.map(|a| &a.ctl))?;
        }
        Ok(())
    }

    /// `id`'s control block in control memory is no longer the request's.
    pub(super) fn displace(&mut self, id: RequestId) {
        self.residents.iter_mut().filter(|r| **r == Some(id)).for_each(|r| *r = None);
    }

    /// The next request, for an engine with nothing active. The work the pool keeps for idle time
    /// ([`StatePool::maintain`]) runs unit by unit while the queue is empty, so a request that
    /// arrives meanwhile waits for one unit at most.
    fn next_when_idle(&mut self, sh: &Shared) -> Next {
        loop {
            if let Some(next) = sh.fifo.try_pop() {
                return next;
            }
            let work = self.pool.maintain(self.backend.as_mut());
            self.publish_memory(sh);
            let next = match work {
                Some(wait) => sh.fifo.pop_within(wait),
                None => return sh.fifo.pop(),
            };
            if let Some(next) = next {
                return next;
            }
        }
    }

    /// The same work once the last request has ended at a shutdown, until none is left or the
    /// deadline of the shutdown has come: what the pool has put off is lost otherwise.
    fn finish_idle_work(&mut self, sh: &Shared) {
        let deadline = locked(&sh.deadline).unwrap_or_else(Instant::now);
        while Instant::now() < deadline {
            match self.pool.maintain(self.backend.as_mut()) {
                Some(wait) => std::thread::sleep(wait.min(deadline.saturating_duration_since(Instant::now()))),
                None => return,
            }
        }
    }

    /// What the backend holds on demand now, into the engine's counters: after whatever may have taken memory
    /// or given it back. A backend that has none leaves them at 0.
    pub(super) fn publish_memory(&self, sh: &Shared) {
        let held = self.backend.demand_memory_stats();
        if held.enabled {
            sh.stat(|s| (s.kv_on_demand_reserved_bytes, s.kv_on_demand_mapped_bytes) = (held.reserved_bytes, held.committed_bytes));
        }
    }

    pub(super) fn publish_state(&self, sh: &Shared) {
        self.publish_memory(sh);
        if !sh.tel.enabled() && !self.paged {
            return;
        }
        let p = self.pool.stats();
        if self.paged {
            sh.stat(|s| s.kv_pages = p.pages);
        }
        if !sh.tel.enabled() {
            return;
        }
        sh.tel.set_state(StateGauges {
            kv_used: p.kv_bytes_used,
            kv_reserved: p.kv_bytes_reserved,
            ring: p.ring_bytes,
            checkpoints: p.checkpoint_bytes,
            checkpoint_count: p.checkpoints as u64,
            slots_leased: p.slots_leased as u64,
            checkpoint_kinds: [p.tail_checkpoints as u64, p.turn_checkpoints as u64, p.anchor_checkpoints as u64],
        });
    }

    /// How many positions the slots of `active` hold now ([`LiveCounters::kv_positions`]).
    fn publish_positions(&self, sh: &Shared, active: &[Active]) {
        if sh.tel.enabled() {
            let held = |a: &Active| if a.phase == Phase::Decode { a.ctl.context_len } else { a.read };
            sh.tel.live.kv_positions.store(active.iter().filter(|a| a.lease.is_some()).map(held).sum(), Ordering::Relaxed);
        }
    }

    /// One round: one packed prefill pass at most, then a step for every stream.
    fn round(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        // Requests whose client is gone leave first, whatever they were doing.
        let mut i = 0;
        while i < active.len() {
            let read_for = self.cut.as_ref().is_some_and(|cut| cut.reads_for(active[i].q.id));
            match active[i].check(sh) {
                Ok(()) => i += 1,
                // Its slot is still written to. It leaves when the pass has ended.
                Err(_) if read_for => i += 1,
                Err(_) => {
                    let a = active.remove(i);
                    self.finalize(sh, a, FinishReason::Cancelled);
                }
            }
        }
        self.wake(sh, active)?;
        // Beside an image encoder, whoever left while a cut pass read for it has no step when the pass ends.
        let readers = self.cut.as_ref().filter(|_| self.desk.is_some()).map(CutPass::readers).unwrap_or_default();
        let encoded = self.encode_pictures(sh, active)?;
        // A stream waits for one of the two, never for both.
        let read = !(encoded && active.iter().any(|a| a.phase == Phase::Decode)) && self.read_prompts(sh, active)?;
        if read && self.cfg.retry_shared_pages && self.cut.is_none() {
            self.retry_shared_pages(active);
        }
        // Who waited for a prefix that was read in this round has a slot now, and may decode at once.
        self.wake(sh, active)?;
        if self.cut.is_none() {
            for id in readers {
                if let Some(i) = active.iter().position(|a| a.q.id == id && a.check(sh).is_err()) {
                    let a = active.remove(i);
                    self.finalize(sh, a, FinishReason::Cancelled);
                }
            }
        }
        let stepped = self.step_streams(sh, active)?;
        self.publish_positions(sh, active);
        if !stepped && !read && !encoded && !active.is_empty() {
            // Only streams whose clients do not read.
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }

    /// One step for every request that decodes, in the programs that get the most done. Returns whether
    /// there was one.
    fn step_streams(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<bool, EngineError> {
        // A reader may free space during growth. A slot skipped here must also miss this step, or it
        // could write a row it never mapped. Growth can remove requests, so remember them by ID.
        let blocked = (self.paged && self.cfg.kv_grow_ready_only).then(|| {
            let waiting = active.iter().filter(|a| a.phase == Phase::Decode && !a.heard());
            waiting.map(|a| a.q.id).collect::<SmallVec<[RequestId; MAX_STEP_BATCH as usize]>>()
        });
        self.grow_slots(sh, active, blocked.as_deref().unwrap_or_default())?;
        let mut decoding = SmallVec::<[StepEntry; 16]>::new();
        for a in active.iter_mut().filter(|a| a.phase == Phase::Decode) {
            if blocked.as_ref().map_or_else(|| a.heard(), |ids| !ids.contains(&a.q.id)) {
                decoding.push(self.step_entry(a));
            } else {
                a.tr.waited = true;
            }
        }
        if decoding.is_empty() {
            return Ok(false);
        }
        let t0 = Instant::now();
        let batch = decoding.len() as u32;
        let plans = plan_steps(&decoding, self.step_batch, &self.rule());
        for plan in &plans {
            let mut run: SmallVec<[&mut Active; MAX_STEP_BATCH as usize]> = active.iter_mut().filter(|a| plan.ids.contains(&a.q.id)).collect();
            let outcomes = match self.decode_step(sh, &mut run, plan, batch) {
                Ok(o) => o,
                // A program that failed fails the engine, and with it every active request.
                Err(Stop::Fatal(e)) => return Err(e),
                Err(Stop::Cancelled) => unreachable!("a client gone ends its own request"),
            };
            drop(run);
            let mut one_too_many = false;
            for (id, after) in outcomes {
                if let After::Step = after {
                    continue;
                }
                let i = active.iter().position(|a| a.q.id == id).expect("an entry of the plan is active");
                let a = active.remove(i);
                match after {
                    After::Finish(reason) => self.finalize(sh, a, reason),
                    After::Fault => one_too_many |= self.isolate(sh, a),
                    _ => self.refuse(sh, a),
                }
            }
            // Whose answer is complete with this step has it by now.
            if one_too_many {
                return Err(too_many());
            }
        }
        let (entries, k) = plans.iter().map(|p| (p.entries() as u32, p.k)).max().unwrap_or_default();
        sh.tel.batch(t0, t0.elapsed(), batch, entries, k);
        Ok(true)
    }

    /// Tokens the request may still emit.
    fn tokens_left(a: &Active) -> u32 {
        a.q.req.max_new_tokens.saturating_sub(a.emitted.len() as u32)
    }

    /// Whether a window at `position`, and the drafts made after it, stay inside the slot: the
    /// window writes KV rows up to `position + K`, and the passes that draft for the next window
    /// up to K − 1 rows past the furthest position that window can start at.
    fn room_to_speculate(&self, position: Position) -> bool {
        position + 2 * self.k_max.max(self.host_k_max) as Position + 2 < self.capacity
    }

    /// What the next programs go by: who shares them, and their K.
    fn rule(&self) -> KRule {
        let costs = self.costs.unwrap_or_default();
        // A program of the host's has the full head. That one finds tokens which a lossy screen misses, so behind
        // such a screen a request would emit other tokens for sharing a program with one that the host samples.
        let costs = if self.screen && self.cfg.head.is_lossy() { costs.apart() } else { costs };
        KRule { full: self.full_k, rows: self.step_rows, costs, programs: self.programs }
    }

    /// Gives the request a host drafter, if the engine has them and the request takes what they draft. It
    /// is among the active ones by now: a drafter that panics over its prompt fails it with the others.
    fn lend(&mut self, a: &mut Active) {
        if a.drafting.takes_host_drafts() {
            a.drafting.host = self.drafters.pop();
            if let Some(h) = a.drafting.host.as_mut() {
                match &self.desk {
                    // What it drafts goes to the device: tokens, no marks.
                    Some(desk) if !a.q.req.pictures.is_empty() => h.begin(&a.q.req.prompt.iter().map(|&t| unmarked(t, desk.spec.image)).collect::<Vec<_>>()),
                    _ => h.begin(&a.q.req.prompt),
                }
                if !a.q.req.prediction.is_empty() {
                    h.predict(&a.q.req.prediction);
                }
            }
        }
    }

    /// A decoding request as the step plan sees it, with the drafts for its next window: to be asked for
    /// once in every step.
    fn step_entry(&self, a: &mut Active) -> StepEntry {
        let host = a.sampler.site() == SamplerSite::Host;
        let room = !a.cramped && self.room_to_speculate(a.ctl.position);
        let first = a.emitted.is_empty() && a.q.req.prediction.is_empty();
        let confidence = (!a.fixed_k && a.ctl.draft_records == 0).then_some(&a.ctl.draft_confidence);
        let (windows, next) = a.drafting.look_with_confidence(Self::tokens_left(a), room, first, confidence);
        let class = StepClass { host, screened: a.screened, speculates: a.speculates, room };
        StepEntry { id: a.q.id, class, windows, next, fixed: a.fixed_k, stepped: a.stepped }
    }

    fn budget_left(&self, a: &Active) -> Option<FinishReason> {
        if Self::tokens_left(a) == 0 || a.ctl.position >= self.capacity {
            Some(FinishReason::Length)
        } else {
            None
        }
    }

    /// One decode step of the entries of `plan`, as one program; `batch` slots decode in this
    /// tick. A request's first step samples its first token, from the prompt's last
    /// ([`Self::prefilled`]). Returns what became of each entry; an error is the program's.
    fn decode_step(&mut self, sh: &Shared, run: &mut [&mut Active], plan: &BatchPlan, batch: u32) -> Result<Outcomes, Stop> {
        // The control blocks name the windows; the host writes them only when a window changes, or when
        // the drafts are its own.
        let mut changed = false;
        for (a, &k) in run.iter_mut().zip(&plan.drafts) {
            let shape = (plan.window() as u32, k as u32);
            changed |= (a.ctl.rows, a.ctl.k_drafts) != shape;
            (a.ctl.rows, a.ctl.k_drafts) = shape;
            changed |= a.drafting.write(&mut a.ctl.window_ids, k as usize);
            // They were those of another window.
            a.masks.clear();
            a.coupled.clear();
        }
        self.place(run.iter().map(|a| &**a), changed)?;
        let pre: Ctls = run.iter().map(|a| a.ctl).collect();
        let t = Instant::now();
        self.captured_us = 0;
        let mut head = HeadMode::Full;
        if plan.class.screened {
            let every = self.cfg.head.audit_every;
            self.since_audit = self.since_audit.saturating_add(1);
            head = if every > 0 && self.since_audit >= every { HeadMode::Audit } else { HeadMode::Screen };
        }
        let shape = StepShape { entries: run.len() as u8, k: plan.k, head, part: StepPart::Whole, drafter: plan.drafter };
        let mut sampled = if plan.class.host { self.host_sampled(sh, run, &pre, shape)? } else { self.graph_sampled(sh, run, &pre, shape)? };
        self.programs += 1;
        for ((a, e), &k) in run.iter_mut().zip(&sampled).zip(&plan.drafts).filter(|((_, e), _)| e.stands()) {
            a.drafting.observe(k as usize, e.kept(k), e.stopped(), e.emitted());
        }
        let left = match plan.drafter {
            Drafter::Track => self.draft_on_demand(sh, run, &pre, &mut sampled, plan)?,
            made => made.drafts(),
        };
        let dur = t.elapsed();
        if sh.tel.enabled() {
            // The routers add up in the control blocks, over all rows of the windows, and nobody resets them.
            let routes = pre.iter().zip(&sampled).map(|(p, e)| e.ctl.active_routes.wrapping_sub(p.active_routes) as u64).sum();
            LiveCounters::add(&sh.tel.live.routes, routes);
            LiveCounters::add(&sh.tel.live.routed_rows, (plan.entries() * plan.window()) as u64 * self.moe_blocks);
        }
        let mut out = Outcomes::new();
        for (b, (a, e)) in run.iter_mut().zip(sampled).enumerate() {
            if faulted(&e.ctl) {
                // Nothing of the window is kept or said.
                out.push((a.q.id, After::Fault));
                continue;
            }
            if let Some(last) = e.dead_end {
                a.keep(sh, &last);
                if !last.is_empty() {
                    // The client may be gone: the request ends either way.
                    let _ = a.emit(sh, last, e.logprobs);
                }
                out.push((a.q.id, After::DeadEnd));
                continue;
            }
            a.ctl = e.ctl;
            a.drafting.leave(&a.ctl.window_ids, left);
            a.stepped = self.programs;
            a.tr.drafter |= plan.drafter != Drafter::Off && !a.emitted.is_empty() && Self::tokens_left(a) > 1;
            let word =
                StepShapeWord { batch: batch as u8, graph_batch: plan.entries() as u8, k: plan.drafts[b], rows: plan.window() as u8, n_emit: 0, n_acc: 0 };
            let after = match self.commit_step(sh, a, &pre[b], e, word, (t, dur)) {
                Err(Stop::Fatal(e)) => return Err(Stop::Fatal(e)),
                Err(Stop::Cancelled) => After::Finish(FinishReason::Cancelled),
                Ok(None) => After::Step,
                Ok(Some(reason)) => After::Finish(reason),
            };
            out.push((a.q.id, after));
        }
        Ok(out)
    }

    /// MTP drafts behind a program that made none: its windows were copies, and only now it is known which
    /// of them go on and who has nothing better for the next step. As many as pay for the slots of the
    /// program; returns how many there are.
    ///
    /// The drafter reads the readout of the windows' rows and the tokens sampled for them, which the
    /// program left and nothing has overwritten: what runs is the drafter's half of a step's own program,
    /// as it runs behind host-sampled tokens ([`Self::verify`]). It writes the MTP block's KV rows of the
    /// windows again, with the same values, and verifies the windows again, with the same result; the
    /// drafts follow the token each slot emitted last.
    fn draft_on_demand(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], sampled: &mut [Sampled], plan: &BatchPlan) -> Result<u8, Stop> {
        let need = |(a, e): (&mut &mut Active, &Sampled)| {
            if e.stopped() || !e.stands() {
                return Need::none(a.fixed_k);
            }
            let left = Self::tokens_left(a).saturating_sub(e.ctl.n_emit);
            let (windows, right) = a.drafting.behind(left, !a.cramped && self.room_to_speculate(e.ctl.position));
            Need::behind(&windows, right, a.fixed_k)
        };
        let needs: SmallVec<[Need; MAX_STEP_BATCH as usize]> = run.iter_mut().zip(&*sampled).map(need).collect();
        let n = self.rule().make(&needs, false);
        if n == 0 {
            return Ok(0);
        }
        let blocks: Ctls = pre.iter().zip(sampled.iter().map(|e| &e.ctl)).map(again).collect();
        self.write_ctls(blocks.iter())?;
        self.run_step(sh, StepShape { entries: run.len() as u8, k: plan.k, head: HeadMode::Full, part: StepPart::DraftOnly, drafter: Drafter::Draft(n) })?;
        self.backend.sync()?;
        // The tokens stand: a second verification that came to another end would leave a slot at a
        // position they did not reach.
        let end = |c: &SpkStepCtl| (c.n_emit, c.n_acc, c.commit_row, c.position, c.context_len, c.ring_base, c.window_ids[0]);
        for (e, ctl) in sampled.iter_mut().zip(self.ctls_after(run.len())?) {
            if end(&ctl) != end(&e.ctl) || ctl.emit_ids[..ctl.n_emit as usize] != *e.emitted() {
                return Err(EngineError::Device("the drafter behind a step verified its window differently".into()).into());
            }
            e.ctl = ctl;
        }
        sh.stat(|s| s.mtp_on_demand += 1);
        Ok(n)
    }

    /// The commit of one entry's step: the tokens fed to its kept rows join the slot's history, a
    /// grid position inside them its checkpoints, and the sampled tokens go to the client.
    fn commit_step(
        &mut self,
        sh: &Shared,
        a: &mut Active,
        pre: &SpkStepCtl,
        step: Sampled,
        mut shape: StepShapeWord,
        (t, dur): (Instant, Duration),
    ) -> Result<Option<FinishReason>, Stop> {
        let (k, kept) = (shape.k, step.kept(shape.k));
        let stopped = step.stopped() || step.emitted().iter().any(|t| a.more_stops.binary_search(t).is_ok());
        let Sampled { ctl, host, screened, logprobs, .. } = step;
        let n_emit = ctl.n_emit as usize;
        // Commit: the tokens fed to the kept rows — the input and the accepted drafts before the
        // commit row — are final. Rows after the commit row are rolled back by `context_len` and
        // `ring_base` not reaching them.
        let lease = a.lease.as_mut().unwrap();
        self.pool.commit(lease, &pre.window_ids[..n_emit], ctl.context_len);
        // A grid position P inside the commit: the state after tokens [0, P) is the ring entry
        // row P − 1 − position wrote.
        let grid = (pre.position / 64 + 1) * 64;
        if grid <= ctl.context_len {
            let entry = (pre.ring_base + 1 + (grid - 1 - pre.position) as u32) % self.ring_entries;
            self.pool.store_checkpoint(lease, grid, CheckpointKind::Tail, entry as u8, self.backend.as_mut())?;
        }
        let ids: SmallVec<[TokenId; 8]> = ctl.emit_ids[..n_emit].iter().copied().collect();
        self.next_token[a.slot as usize] = ids.last().copied();
        let first = a.emitted.is_empty();
        a.keep(sh, &ids);
        let candidates: u64 = if screened { ctl.cand_count[..=k as usize].iter().map(|&c| c as u64).sum() } else { 0 };
        a.tr.candidates += candidates;
        sh.tel.sampler_step(host);
        sh.tel.head_step(screened, candidates);
        a.tr.k_max = a.tr.k_max.max(k);
        let ran = a.drafting.ran();
        let note = StepNote { source: ran.source, waited: std::mem::take(&mut a.tr.waited), graph_us: self.captured_us };
        sh.stat(|s| {
            s.steps += !first as u64;
            s.step_time_total_s += if first { 0.0 } else { dur.as_secs_f64() };
            s.host_draft_steps += (ran.host.ran > 0) as u64;
            s.host_drafted += ran.host.ran as u64;
            s.host_accepted += ran.host.kept as u64;
            s.predicted_drafted += ran.predicted.ran as u64;
            s.predicted_accepted += ran.predicted.kept as u64;
            s.forced_drafted += ran.forced.ran as u64;
            s.forced_accepted += ran.forced.kept as u64;
        });
        if first {
            // Its time is the first token's, not a decode step's: `steps` and what is averaged
            // over it begin with the next one.
            sh.tel.span(SpanKind::FirstToken, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [pre.position, shape.pack(), 0, note.pack()]);
            a.timings.ttft = a.t_admit.elapsed() + a.timings.queue_wait;
            let prompt_tokens = a.q.req.prompt.len() as u32;
            a.send(Event::Started { prompt_tokens, cached_tokens: a.usage.cached_tokens, queue_wait: a.timings.queue_wait })?;
            a.emit(sh, ids, logprobs)?;
            if stopped {
                return Ok(Some(FinishReason::Stop));
            }
            a.state(sh, RequestState::Decoding);
            return Ok(self.budget_left(a));
        }
        a.timings.steps += 1;
        // Telemetry: one decode-step record, exact per-request samples.
        a.tr.max_batch = a.tr.max_batch.max(shape.batch as u32);
        (shape.n_emit, shape.n_acc) = (n_emit as u8, kept as u8);
        // How often the MTP drafter is right, place by place, is counted over its own windows.
        if ran.source == DraftSource::Mtp {
            let (d, acc) = mtp_observe(k, kept as u8);
            for p in 0..MTP_POSITIONS {
                a.tr.drafted[p] += d[p];
                a.tr.accepted[p] += acc[p];
            }
        }
        a.tr.committed += ctl.n_emit as u64;
        a.tr.step_us.push(dur.as_micros() as u64);
        sh.tel.step_from(note, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, pre.position, shape, candidates);
        a.emit(sh, ids, logprobs)?;
        if stopped {
            return Ok(Some(FinishReason::Stop));
        }
        Ok(self.budget_left(a))
    }

    /// The step program of requests the host samples, and of those that share it with them though K14 could
    /// sample them (`batch`): the full head's logits, each request's sampler, then verification of what they
    /// drew.
    fn host_sampled(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], shape: StepShape) -> Result<Samples, Stop> {
        let (n, window) = (run.len(), 1 + shape.k as usize);
        sh.stat(|s| s.host_sampler_steps += n as u64);
        self.run_step(sh, StepShape { part: StepPart::TargetOnly, ..shape })?;
        run.iter_mut().zip(pre).for_each(|(a, pre)| Self::count(sh, self.head.ask(a, pre)));
        self.backend.sync()?;
        let mut ctls = self.ctls_after(n)?;
        self.read_logits(0, n * window)?;
        for (a, pre) in run.iter_mut().zip(pre) {
            self.read_drafts(a, pre)?;
        }
        let drawn = self.head.draw(run, pre, &mut ctls, window);
        // Those of an entry whose logits are not numbers stay 0: the rest of the program takes them as it takes any others.
        let mut tokens = vec![0; n * window];
        drawn.iter().zip(tokens.chunks_exact_mut(window)).for_each(|(d, tokens)| Self::take(sh, &d.path, tokens));
        let ctls = self.verify(sh, ctls, &tokens, shape)?;
        let sampled = |(ctl, Drawn { path, logprobs }): (SpkStepCtl, Drawn)| {
            let dead_end = path.dead_end.then_some(path.tokens);
            Sampled { ctl, host: true, screened: false, logprobs, dead_end }
        };
        Ok(ctls.into_iter().zip(drawn).map(sampled).collect())
    }

    /// The step program of requests K14 samples, from the screen's candidates or from the full
    /// logits; for the entries it does not serve, the host's samples from the full logits.
    fn graph_sampled(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], shape: StepShape) -> Result<Samples, Stop> {
        let (n, window, head) = (run.len(), 1 + shape.k as usize, shape.head);
        self.run_step(sh, shape)?;
        // With the logits there, a token refused is drawn again at once, so what may come there is found out
        // while the device is at it. Behind the screen it has a whole head to compute first (below).
        if head != HeadMode::Screen {
            run.iter_mut().zip(pre).for_each(|(a, pre)| Self::count(sh, self.head.ask(a, pre)));
        }
        self.backend.sync()?;
        let mut ctls = self.ctls_after(n)?;
        // A screen that kept more candidates than its cap in a row the step emits, a draw of K14
        // that kept more tokens than its working set, or a screen whose tokens are not the full
        // head's, does not serve this step. Nor does K14 where the request's constraint refuses a
        // token: then those it drew stand, as far as they are allowed. For each entry that is not
        // served, how many of them do. (No other head makes numbers of an entry that has none.)
        let mut failed: SmallVec<[Option<usize>; MAX_STEP_BATCH as usize]> = SmallVec::from_elem(None, n);
        for b in 0..n {
            let reason = if faulted(&ctls[b]) {
                continue;
            } else if self.overflow_is_emitted(head, &ctls[b]) {
                HeadFallback::Overflow
            } else if head == HeadMode::Audit && self.audit_disagrees(sh, run[b], b * window, &pre[b], &mut ctls[b])? {
                HeadFallback::Audit
            } else {
                let drawn = ctls[b].n_emit as usize;
                failed[b] = (!run[b].drafting.allows(&ctls[b].emit_ids[..drawn])).then_some(drawn);
                continue;
            };
            failed[b] = Some(0);
            sh.tel.head_fallback(reason);
        }
        if head == HeadMode::Audit {
            self.since_audit = 0;
        }
        let mut dead_ends: SmallVec<[Option<SmallVec<[TokenId; 8]>>; MAX_STEP_BATCH as usize]> = SmallVec::from_elem(None, n);
        let redone = failed.iter().flatten().count();
        if redone > 0 {
            sh.stat(|s| s.host_sampler_steps += redone as u64);
            // The step again from its head on: the control blocks as the step found them (the
            // counts of the trunk's routes and the screen's candidates stand), the full logits over
            // the readout the trunk left, the host's samples from them — K14's tokens where the
            // screen served — then verification and the drafter as for any host-sampled step.
            let mut redo: Ctls = pre.iter().zip(&ctls).map(again).collect();
            self.write_ctls(redo.iter())?;
            if head == HeadMode::Screen {
                self.run_step(sh, StepShape { head: HeadMode::Full, part: StepPart::HeadOnly, ..shape })?;
                for (b, _) in failed.iter().enumerate().filter(|(_, drawn)| drawn.is_some()) {
                    Self::count(sh, self.head.ask(run[b], &pre[b]));
                }
                self.backend.sync()?;
                redo = self.ctls_after(n)?;
            }
            let mut tokens = self.read_sampled(n * window)?;
            for (b, drawn) in failed.iter().enumerate().filter_map(|(b, drawn)| Some((b, (*drawn)?))) {
                let rows = 1 + pre[b].k_drafts as usize;
                self.read_logits(b * window, rows)?;
                // The full head has made logits that the screen left out.
                if !self.head.sound(0, rows, &mut redo[b]) {
                    continue;
                }
                self.read_drafts(run[b], &pre[b])?;
                let path = self.head.path(&ctls[b].emit_ids[..drawn], run[b], &pre[b]);
                Self::take(sh, &path, &mut tokens[b * window..]);
                dead_ends[b] = path.dead_end.then_some(path.tokens);
            }
            ctls = self.verify(sh, redo, &tokens, shape)?;
        }
        let sampled = |((ctl, failed), dead_end): ((SpkStepCtl, Option<usize>), _)| {
            let host = failed.is_some();
            Sampled { ctl, host, screened: head != HeadMode::Full && !host, logprobs: None, dead_end }
        };
        Ok(ctls.into_iter().zip(failed).zip(dead_ends).map(sampled).collect())
    }

    /// The tokens that the host found for a window, into `tokens`, which has a place for each of its rows.
    fn take(sh: &Shared, path: &Path, tokens: &mut [TokenId]) {
        tokens[..path.tokens.len()].copy_from_slice(&path.tokens);
        Self::count(sh, path.asked);
        if path.redrawn > 0 {
            sh.stat(|s| s.redrawn += path.redrawn);
            sh.tel.redrawn(path.redrawn);
        }
    }

    /// The masks that a constraint was asked for. Whoever asked it, on whatever thread, brings the numbers here: the
    /// live counters are the engine's thread's alone.
    fn count(sh: &Shared, asked: Asked) {
        if asked.masks > 0 && sh.tel.enabled() {
            LiveCounters::add(&sh.tel.live.masks, asked.masks);
            LiveCounters::add(&sh.tel.live.mask_ns, asked.ns);
        }
    }

    /// The audit of a screened step (`--head-audit`) for the entry whose window starts at `row`:
    /// the tokens K14 emitted from the screen's candidates against the host's samples from the
    /// full logits of the same rows.
    fn audit_disagrees(&mut self, sh: &Shared, a: &mut Active, row: usize, pre: &SpkStepCtl, ctl: &mut SpkStepCtl) -> Result<bool, Stop> {
        let n = ctl.n_emit as usize;
        self.read_logits(row, n)?;
        if !self.head.sound(0, n, ctl) {
            return Ok(false);
        }
        self.read_drafts(a, pre)?;
        let disagrees = (0..n).any(|r| self.head.token(r, a, pre.position + 1 + r as Position) != ctl.emit_ids[r]);
        sh.tel.head_audit(disagrees);
        Ok(disagrees)
    }

    /// Verification of the tokens sampled for the windows `ctls` describe (`tokens`: every
    /// entry's rows): K14's, in the program that also runs the drafter (ARCHITECTURE.md §9.3), or
    /// the host's when there is no drafter to run.
    fn verify(&mut self, sh: &Shared, mut ctls: Ctls, tokens: &[TokenId], shape: StepShape) -> Result<Ctls, Stop> {
        if shape.drafter == Drafter::Off {
            for (ctl, sampled) in ctls.iter_mut().zip(tokens.chunks_exact(1 + shape.k as usize)) {
                verify_commit(ctl, sampled, self.ring_entries);
            }
            self.write_ctls(ctls.iter())?;
            return Ok(ctls);
        }
        // The drafter pairs the rows with these tokens before K14 verifies them.
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.outputs.sampled, &bytes)?;
        self.run_step(sh, StepShape { part: StepPart::DraftOnly, ..shape })?;
        self.backend.sync()?;
        let mut verified = self.ctls_after(ctls.len())?;
        // The device has not heard of a fault that only the host saw.
        verified.iter_mut().zip(&ctls).for_each(|(v, c)| v.flags_out |= c.flags_out & CTL_NUMERIC_FAULT);
        Ok(verified)
    }

    /// The record of a request that ran, and before it the request's last span: whoever has the record finds
    /// every span in the ring.
    fn record(&self, sh: &Shared, a: &Active, ending: Ending) -> RequestRecord {
        let steps = a.tr.step_us.len() as u32;
        let n = a.emitted.len() as u32;
        let tpot_us = match (a.tr.first_emit, a.tr.last_emit) {
            (Some(f), Some(l)) if n > 1 => (l - f).as_micros() as u64 / (n as u64 - 1),
            _ => 0,
        };
        let kv_bytes = a.ctl.context_len * self.kv_per_pos;
        sh.finished(&a.q, a.mode(self.lossy), a.slot, ending, [n as u64, a.usage.cached_tokens as u64, kv_bytes]);
        RequestRecord {
            request: a.q.id.0,
            slot: a.slot,
            mode: a.mode(self.lossy),
            runtime_profile: self.runtime_profile,
            k_requested: a.k_requested,
            k_effective_max: a.tr.k_max,
            max_batch: a.tr.max_batch,
            prompt_tokens: a.usage.prompt_tokens,
            cached_tokens: a.usage.cached_tokens,
            shared_prefix: a.tr.shared_prefix,
            cache: a.tr.cache,
            // One that is refused counts for nothing. What it read stays cached, if it comes again.
            loss: a.tr.loss.filter(|_| ending != Ending::Rejected),
            queue_wait_us: a.timings.queue_wait.as_micros() as u64,
            restore_us: a.tr.restore_us,
            prefill_us: a.tr.chunks.iter().map(|c| c.dur_us).sum(),
            prefill_chunks: a.tr.chunks.clone(),
            ttft_us: if a.tr.first_emit.is_some() { a.timings.ttft.as_micros() as u64 } else { 0 },
            completion_tokens: n,
            decode_steps: steps,
            step_us: Quantiles::of(&a.tr.step_us),
            itl_us: Quantiles::of(&a.tr.itl_us),
            tpot_us,
            mtp_drafted: a.tr.drafted,
            mtp_accepted: a.tr.accepted,
            mean_a: if steps == 0 { 0.0 } else { a.tr.committed as f64 / steps as f64 },
            head_candidates: a.tr.candidates,
            finish: ending.name(),
            kv_bytes,
        }
    }

    /// Finalizing → Done: releases the slot, folds the request into telemetry and the counters, and
    /// only then sends the last event: whoever reads them because the request ended finds it there.
    pub(super) fn finalize(&mut self, sh: &Shared, mut a: Active, reason: FinishReason) {
        a.state(sh, RequestState::Finalizing);
        let cancelled = reason == FinishReason::Cancelled;
        // While the request still has its drafter.
        let came = a.drafting.host.as_ref().map(|h| h.predicted()).unwrap_or_default();
        (a.usage.accepted_prediction_tokens, a.usage.rejected_prediction_tokens) = (came.accepted, came.rejected);
        self.vacate(sh, &mut a, if cancelled { Outcome::Cancelled } else { Outcome::Ok });
        a.usage.completion_tokens = a.emitted.len() as u32;
        a.timings.decode = a.tr.first_emit.map_or(Duration::ZERO, |first| first.elapsed());
        let (ending, done) = match reason {
            FinishReason::Stop => (Ending::Stop, DoneReason::Stop),
            FinishReason::Length => (Ending::Length, DoneReason::Length),
            FinishReason::Cancelled => (Ending::Cancelled, DoneReason::Cancelled),
        };
        let rec = self.record(sh, &a, ending);
        a.timings.mode = rec.mode;
        a.timings.mean_a = rec.mean_a;
        a.timings.itl = rec.itl_us;
        a.timings.cache = rec.cache;
        a.timings.max_batch = rec.max_batch;
        sh.tel.finish_request(rec);
        sh.stat(|s| {
            s.generated_tokens += a.emitted.len() as u64;
            if cancelled {
                s.cancelled += 1;
            } else {
                s.completed += 1;
            }
        });
        sh.fifo.give_back(a.q.id);
        a.state(sh, RequestState::Done(done));
        let _ = a.send(Event::Finished { reason, usage: a.usage, timings: a.timings });
    }

    /// Takes back what a request was lent: its place in control memory, its drafter and its slot.
    fn vacate(&mut self, sh: &Shared, a: &mut Active, outcome: Outcome) {
        // Of one that ends without a slot all of it was a wait for one.
        self.begin(sh, a, Instant::now());
        self.displace(a.q.id);
        self.drafters.extend(a.drafting.host.take());
        if let Some(lease) = a.lease.take() {
            self.taken[lease.slot as usize] = false;
            self.pool.release_with_backend(lease, outcome, self.backend.as_mut());
        }
        self.pageless = None;
        self.publish_state(sh);
    }

    /// Ends a request whose constraint allows no token where its text stands. That is an error of the
    /// request alone, and what it said so far stays in the slot for the next one that begins with it.
    fn refuse(&mut self, sh: &Shared, mut a: Active) {
        self.vacate(sh, &mut a, Outcome::Ok);
        self.end_failed(sh, &a, &EngineError::Config("the request's constraint allows no token after the text so far".into()), true);
    }

    /// Ends a request that asks for what this engine does not do, before it has said anything (`pictures`). What its slot
    /// has of the prompt stays for the next one that begins with it.
    pub(super) fn turn_away(&mut self, sh: &Shared, mut a: Active, e: &EngineError) {
        self.vacate(sh, &mut a, Outcome::Cancelled);
        self.end_failed(sh, &a, e, true);
    }

    /// Ends a request for whose state the machine has no memory left (`grow`). What it has computed is sound and
    /// stays the pool's to keep or to give back; nobody else notices.
    pub(super) fn starve(&mut self, sh: &Shared, mut a: Active, e: &EngineError) {
        self.vacate(sh, &mut a, Outcome::Cancelled);
        sh.stat(|s| s.out_of_memory += 1);
        self.end_failed(sh, &a, e, true);
    }

    /// Ends a request whose logits were not numbers. That can have begun in any row it has computed, so nobody goes on
    /// from one of them: its slot is cleared, and so is whatever was copied out of it ([`Outcome::Faulted`]). Returns
    /// whether there have been too many of these lately ([`Faults`]).
    pub(super) fn isolate(&mut self, sh: &Shared, mut a: Active) -> bool {
        self.vacate(sh, &mut a, Outcome::Faulted);
        if let Some(desk) = &mut self.desk {
            // Nor from the rows of a picture that it may have read.
            desk.kept.clear();
            sh.stat(|s| s.picture_cache_bytes = 0);
        }
        sh.count_numeric_fault();
        self.fail(sh, &a, &numeric_fault());
        self.faults.one_too_many(a.t_admit, Instant::now())
    }

    /// Finalizing → Done for a request that a fault ends, the engine's or its own.
    fn fail(&self, sh: &Shared, a: &Active, e: &EngineError) {
        self.end_failed(sh, a, e, false);
    }

    /// Finalizing → Done for a request that an error ends: recorded, counted and told. `refused`: the error is no
    /// fault. Asks nothing of the pool or the backend, either of which may be what broke.
    fn end_failed(&self, sh: &Shared, a: &Active, e: &EngineError, refused: bool) {
        a.state(sh, RequestState::Finalizing);
        let (ending, done) = if refused { (Ending::Rejected, DoneReason::Rejected) } else { (Ending::Failed, DoneReason::Failed) };
        sh.tel.finish_request(self.record(sh, a, ending));
        sh.stat(|s| {
            s.generated_tokens += a.emitted.len() as u64;
            s.failed += 1;
            s.refused += refused as u64;
        });
        sh.fifo.give_back(a.q.id);
        a.state(sh, RequestState::Done(done));
        let _ = a.send(Event::Failed(e.clone()));
    }
}

//! The engine thread: admission, restore, prefill, the step loop and finalisation
//! (ARCHITECTURE.md §7.2, §9.2), for up to `min(max_concurrency, slots)` active requests.
//!
//! An engine tick is one prefill pass, for a prompt that is not read yet, or a few short ones, and
//! then one decode step of every decoding request: continuous batching with chunked prefill
//! interleaved with decode (ADR-003 revised). While anything decodes the pass is a short one
//! (`interleaved_prefill_rows`), because every stream waits for it; whose it is is [`Turns`]' to
//! say. The decoding slots run in as few step programs as their needs allow ([`plan_steps`]), each a
//! program over up to `step_batch` entries: the windows of all its slots go through the weights
//! together, and every slot's state is reached through its own step control block and slot record,
//! entry by entry behind the control addresses. A block is written only when the host changed it or
//! another request was there, so a stable set of slots writes nothing between steps. What a program
//! computes for a slot does not depend on the others: a request emits what it emits alone.
//!
//! A step is a window of `1 + K` rows (ARCHITECTURE.md §9.3): the request's last token and the K
//! drafts the previous step left. Verification keeps the leading rows whose draft was the token
//! sampled for it; the commit is what follows from that — the tokens fed to the kept rows join
//! the slot's history, `context_len` and `ring_base` move past them — and rollback is that the
//! other rows' KV rows and ring entries are beyond both. K is the request's, bounded by the drafts
//! at hand, by the tokens left to generate and by the room left in the slot.
//!
//! The drafts are the MTP drafter's, which the previous program left in the control block, or the
//! host's ([`HostDrafter`]): before a step the host drafter of each request proposes drafts for the
//! tokens after its last one, and a proposal becomes the request's window — `window_ids[1…K]`,
//! written with the control block — in a program that runs no draft step (`Off`, or `Track` while the
//! requests keep their MTP block's KV rows). Verification and the commit are those of every window.
//! When a host drafter has nothing for the step after, it can ask for the MTP drafts such a step did
//! not make: the drafter's half of the same program runs once more, this time with its draft steps
//! ([`Runner::draft_on_demand`]).
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::batch::{bounded, drafts_for_rows, plan_steps, BatchPlan, StepClass, StepEntry};
use super::draft::{window_ks, HostDrafter, HostDrafterFactory, MtpWindow};
use super::fifo::{Next, Queued};
use super::prefill::{pass_rows, Turns};
use super::*;
use crate::arch::{BoundArch, ControlAddrs, Drafter, HeadMode, Limits, PrefillRows, ProgramOutputs, ScratchMap, StepPart, StepShape, WindowLimits};
use crate::backend::{Backend, Dev, GraphId, MemClass, SpkSlotView, SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, SlotId, TokenId};
use crate::profile::ResolvedProfile;
use crate::sampler::{sample_logits, verify_commit, GraphSampler, History, HostSampler, LogitRows, Sampler, SamplerSite};
use crate::speculation::{program_rows, Operands};
use crate::state::{CheckpointKind, Outcome, SlotLease, StatePool};
use crate::telemetry::{
    mtp_observe, CacheOutcome, ChunkRecord, HeadFallback, Mode, Quantiles, RequestRecord, SpanKind, StateGauges, StepShapeWord, MTP_POSITIONS,
};
use crate::weights::{Residency, WeightStore};

struct Runner {
    cfg: EngineConfig,
    backend: Box<dyn Backend>,
    pool: Box<dyn StatePool>,
    bound: Box<dyn BoundArch>,
    control: ControlAddrs,
    outputs: ProgramOutputs,
    vocab: usize,
    eos: TokenId,
    ring_entries: u32,
    capacity: Position,
    /// Whose prompt the next prefill pass reads.
    turns: Turns,
    lossy: bool,
    /// The runtime profile this engine runs (ADR-011): fixed for its life, on every request record.
    runtime_profile: ResolvedProfile,
    /// KV arena bytes per committed position (all layers, rows + keys).
    kv_per_pos: u64,
    /// The most entries of a step program: `EngineConfig::step_batch`, within what the backend and
    /// the architecture's program take and what can be active.
    step_batch: usize,
    /// The most rows of a step program, over the windows of all its entries ([`program_rows`]).
    step_rows: usize,
    /// `EngineConfig::full_k_batch`.
    full_k: usize,
    /// Step programs run so far.
    programs: u64,
    /// The requests whose step control blocks and slot records are in control memory, by entry.
    residents: Vec<Option<RequestId>>,
    /// What [`Runner::write_entries`] writes, kept so that a step's host turn allocates nothing.
    records: Vec<u8>,
    /// `DeviceCaps::in_graph_stochastic` of the backend.
    stochastic_in_graph: bool,
    /// The largest K of an MTP window: the architecture's, within the rows the backend computes
    /// exactly, or 0 on a backend whose kernels do not run the drafter's program ([`window_ks`]).
    k_max: u8,
    /// The largest K of a host window: `EngineConfig::host_drafts` within the architecture's
    /// windows and the backend's rows, or 0 without a host drafter or on a backend whose kernels
    /// cannot verify drafts.
    host_k_max: u8,
    /// The host drafters no active request holds: one per request the engine can hold active,
    /// built at start-up and lent at admission.
    drafters: Vec<Box<dyn HostDrafter>>,
    /// The Q2 screen serves the steps of eligible requests.
    screen: bool,
    /// Screened steps since the last audited one.
    since_audit: u32,
    /// The step programs captured as graphs, by shape; `None` for a shape the backend could not
    /// capture, which runs launch by launch.
    graphs: HashMap<StepShape, Option<GraphId>>,
    // Keeps adopted weight memory alive for as long as the backend may read it.
    _weights: Arc<dyn WeightStore>,
}

/// On the engine thread's stack from its first statement to its last. However the thread ends, an
/// engine nobody stopped does not go on looking alive.
pub(super) struct Ended(pub Arc<Shared>);

impl Drop for Ended {
    fn drop(&mut self) {
        if std::thread::panicking() || !self.0.stopping.load(Ordering::SeqCst) {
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
    sh.set_health(Health::Ready);
    let _ = ready.send(Ok(()));
    let mut active: Vec<Active> = Vec::new();
    // A panic is a fault like a device error: it ends the engine, and nobody is left waiting. The
    // panic hook has printed what and where; clients learn only that it happened.
    let served = catch_unwind(AssertUnwindSafe(|| runner.serve(&sh, &mut active)));
    let fault = match served {
        Ok(Ok(())) => return,
        Ok(Err(e)) => e,
        Err(_) => EngineError::Device("the engine thread panicked".into()),
    };
    sh.fail(&fault);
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
    sh.stat(|s| s.cancelled += 1);
    sh.transition(q.id, RequestState::Done(DoneReason::Cancelled));
    let _ = q.tx.try_send(Event::Finished { reason, usage: Usage::default(), timings: Timings::default() });
}

/// Fails a request that never ran (queued when the engine failed).
pub(crate) fn fail_unrun(sh: &Shared, q: Queued, e: EngineError) {
    sh.stat(|s| s.failed += 1);
    sh.transition(q.id, RequestState::Done(DoneReason::Failed));
    let _ = q.tx.try_send(Event::Failed(e));
}

/// What ended a request early.
enum Stop {
    Cancelled,
    Fatal(EngineError),
}

impl From<EngineError> for Stop {
    fn from(e: EngineError) -> Self {
        Stop::Fatal(e)
    }
}
impl From<crate::error::StateError> for Stop {
    fn from(e: crate::error::StateError) -> Self {
        Stop::Fatal(e.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

/// What telemetry accumulates about one request (exact samples; folded into a `RequestRecord`).
#[derive(Default)]
struct Trace {
    restore_us: u64,
    shared_prefix: u64,
    cache: CacheOutcome,
    chunks: Vec<ChunkRecord>,
    step_us: Vec<u64>,
    itl_us: Vec<u64>,
    first_emit: Option<Instant>,
    last_emit: Option<Instant>,
    drafted: [u32; MTP_POSITIONS],
    accepted: [u32; MTP_POSITIONS],
    committed: u64,
    candidates: u64,
    k_max: u8,
    max_batch: u32,
}

/// The requests that ended with a step program.
type Endings = SmallVec<[(RequestId, FinishReason); 8]>;

/// One entry of a step program after sampling and verification.
struct Sampled {
    /// Its control block after the program.
    ctl: SpkStepCtl,
    /// The host drew its tokens; otherwise K14 did.
    host: bool,
    /// The Q2 screen served it.
    screened: bool,
    logprobs: Option<Vec<TokenLogprobs>>,
}

/// An admitted request.
struct Active {
    q: Queued,
    sampler: Box<dyn Sampler>,
    lease: Option<SlotLease>,
    slot: SlotId,
    view: SpkSlotView,
    /// This request's step control block (authoritative while another request is resident).
    ctl: SpkStepCtl,
    phase: Phase,
    /// The next row of the prompt to read: the rows before it are in the slot.
    read: Position,
    base: u32,
    emitted: Vec<TokenId>,
    /// The Q2 screen serves this request's steps: K14 samples it, from parameters the screen's
    /// candidates are exact for.
    screened: bool,
    /// The request runs steps with K > 0: its prefill and every one of its steps keep the
    /// drafter's KV rows.
    speculates: bool,
    /// Drafts the last program left in `ctl.window_ids[1…]`.
    drafts: u8,
    /// The number of its last program (`Runner::programs`); of the next one when its prompt was read.
    stepped: u64,
    /// The host drafter lent to this request, and the most host drafts one of its windows holds.
    host: Option<Box<dyn HostDrafter>>,
    host_k: u8,
    usage: Usage,
    timings: Timings,
    t_admit: Instant,
    k_requested: u8,
    tr: Trace,
}

impl Active {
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
    fn check(&self, sh: &Shared) -> Result<(), Stop> {
        if self.interrupted(sh) {
            Err(Stop::Cancelled)
        } else {
            Ok(())
        }
    }
    /// Sends an event; a closed stream means the client is gone, which cancels the request.
    fn send(&self, e: Event) -> Result<(), Stop> {
        self.q.tx.blocking_send(e).map_err(|_| Stop::Cancelled)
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
    fn state(&self, sh: &Shared, s: RequestState) {
        sh.transition(self.q.id, s);
    }
    fn mode(&self, lossy: bool) -> Mode {
        Mode::of(self.tr.k_max, lossy)
    }
    /// Rows of the prompt still to read: all but the last token's, which is the first step's.
    fn prefill_left(&self) -> Position {
        self.q.req.prompt.len() as Position - 1 - self.read
    }
}

impl Runner {
    /// `slots` requests are active at once, at most.
    fn start(
        cfg: EngineConfig,
        parts: EngineParts,
        runtime_profile: ResolvedProfile,
        host: Option<HostDrafterFactory>,
        slots: usize,
    ) -> Result<Runner, EngineError> {
        let EngineParts { arch, weights, mut backend, pool } = parts;
        let geom = arch.state_geometry();
        if pool.geometry() != &geom {
            return Err(EngineError::Config("state pool geometry differs from the architecture's".into()));
        }
        if arch.needs_dense_kernels() && !backend.has_dense_kernels() {
            return Err(EngineError::Config(format!(
                "{} needs the dense GQA kernels (K15, K16), which {} does not have: run it on the reference backend",
                arch.spec().name,
                backend.caps().name
            )));
        }
        if weights.residency() == Residency::HostOnly {
            backend.adopt(weights.payload_region(), true)?;
        }
        let entries = cfg.step_batch.min(backend.caps().step_entries).min(arch.max_step_entries()).clamp(1, slots as u32);
        let ctl = backend.alloc(entries as u64 * SpkStepCtl::BYTES as u64, MemClass::Control)?;
        let slot = backend.alloc(entries as u64 * SpkSlotView::BYTES as u64, MemClass::Control)?;
        // One id more than a pass has rows: the drafter pairs each row with the token after it.
        let ids = backend.alloc((cfg.max_prefill_rows as u64 + 1) * 4, MemClass::Scratch)?;
        let bitmap = backend.alloc(16, MemClass::Control)?;
        let control = ControlAddrs { ctl: ctl.dev, slot: slot.dev, ids: ids.dev, checkpoint_bitmap: bitmap.dev, checkpoint_out: pool.checkpoint_staging() };
        let spec = arch.spec().clone();
        // Row `r` of a window writes ring entry `ring_base + 1 + r`, and the entry at `ring_base`
        // has to outlive the window (`WindowLimits`). The ring holds the recurrent (GDP) state
        // only: an architecture without any (the dense GQA program) has nothing to outlive.
        let ring_short = geom.recurrent_bytes > 0 && (geom.ring_entries as u32) < spec.max_window_k as u32 + 2;
        if spec.max_k > spec.max_window_k || spec.max_window_k as u32 >= WindowLimits::MAX_ROWS || ring_short {
            return Err(EngineError::Config(format!(
                "windows of {} drafts ({} for the MTP drafter) over {} ring entries",
                spec.max_window_k, spec.max_k, geom.ring_entries
            )));
        }
        let (k_max, host_k_max) = window_ks(&spec, backend.as_ref(), host.is_some().then_some(cfg.host_drafts.max_k));
        let step_rows = program_rows(runtime_profile, backend.max_program_rows(), Operands::One);
        // The architecture's program refuses a step of more rows than it has scratch for, so no window
        // the kernels would compute differently can run, whoever asks for it.
        let limits = Limits {
            max_prefill_rows: cfg.max_prefill_rows,
            // The largest window, the MTP drafter's or the host's.
            max_step_rows: 1 + k_max.max(host_k_max) as u32,
            max_step_entries: entries,
            max_program_rows: step_rows,
            max_context: cfg.max_context,
        };
        let mut scratch = ScratchMap { control, ..Default::default() };
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch)?);
        }
        let mut bound = arch.bind(weights.as_ref(), &scratch, weights.recipe())?;
        let outputs = bound.outputs();
        let stochastic_in_graph = backend.caps().in_graph_stochastic;
        // The drafter's program and the screened head use kernel operations a backend may lack
        // (docs/M2_NOTES.md): without them a device runs K = 0, or the full head.
        let head_screen = backend.caps().head_screen;
        let drafters = match &host {
            Some(build) if host_k_max > 0 => (0..slots).map(|_| build()).collect(),
            _ => vec![],
        };
        let screen = head_screen && cfg.head.screen && bound.enable_screen(cfg.head.margin, cfg.head.cap);
        // Lever L1 builds the draft head's Q2 copy here, once, through the backend.
        if head_screen && cfg.head.draft_screen && k_max > 0 {
            bound.enable_draft_screen(backend.as_mut(), cfg.head.margin, cfg.head.cap)?;
        }
        if cfg.dual_stream {
            bound.enable_dual_stream();
        }
        Ok(Runner {
            capacity: cfg.max_context.min(spec.max_context) as Position,
            turns: Turns::default(),
            lossy: cfg.is_lossy(),
            runtime_profile,
            kv_per_pos: geom.kv_layers as u64 * (geom.kv_row_bytes + geom.index_key_bytes) as u64,
            step_batch: entries as usize,
            step_rows: step_rows as usize,
            full_k: cfg.full_k_batch as usize,
            programs: 0,
            residents: vec![None; entries as usize],
            records: Vec::with_capacity(entries as usize * SpkStepCtl::BYTES),
            cfg,
            backend,
            pool,
            bound,
            control,
            outputs,
            vocab: spec.vocab_size as usize,
            eos: spec.eos,
            ring_entries: geom.ring_entries as u32,
            stochastic_in_graph,
            k_max,
            host_k_max,
            drafters,
            screen,
            since_audit: 0,
            graphs: HashMap::new(),
            _weights: weights,
        })
    }

    /// The engine's life while nothing is wrong with it: admission and ticks, until the queue is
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
                sh.stat(|s| s.max_active = s.max_active.max(active.len() as u32));
                let last = active.len() - 1;
                match self.restore(sh, &mut active[last]) {
                    Ok(()) => {}
                    Err(Stop::Cancelled) => self.finalize(sh, active.remove(last), FinishReason::Cancelled),
                    Err(Stop::Fatal(e)) => return Err(e),
                }
            }
            if active.is_empty() {
                // Closed: the admission loop ends without a request only then.
                self.finish_idle_work(sh);
                return Ok(());
            }
            self.tick(sh, active)?;
        }
    }

    /// Enqueues the step program of `shape`: the replay of its graph, captured the first time
    /// the shape runs (ARCHITECTURE.md §9.3), or the same launch list one launch at a time —
    /// with `Precapture::None`, and for a shape the backend did not capture.
    ///
    /// A program is a function of its shape: every pointer in it is an engine-lifetime address,
    /// and what changes from step to step (the window, the position, the slot, the sampling
    /// parameters) reaches the kernels through the control block and the slot record behind
    /// `ControlAddrs`. That is what lets one capture serve every later step of the shape.
    fn run_step(&mut self, sh: &Shared, shape: StepShape) -> Result<(), EngineError> {
        if self.cfg.precapture == Precapture::None {
            return Ok(self.bound.emit_step(shape, self.backend.as_mut())?);
        }
        let graph = match self.graphs.get(&shape) {
            Some(g) => *g,
            None => {
                let t = Instant::now();
                let g = self.capture(shape);
                let us = t.elapsed().as_micros() as u64;
                self.graphs.insert(shape, g);
                sh.stat(|s| {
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
        if self.backend.begin_graph().is_err() {
            return None;
        }
        let emitted = self.bound.emit_step(shape, self.backend.as_mut());
        let ended = self.backend.end_graph();
        match (emitted, ended) {
            (Ok(()), Ok(g)) => Some(g),
            _ => None,
        }
    }

    /// Writes one record per entry behind the control address `at`.
    fn write_entries<const N: usize>(&mut self, at: Dev, records: impl Iterator<Item = [u8; N]>) -> Result<(), EngineError> {
        self.records.clear();
        records.for_each(|r| self.records.extend_from_slice(&r));
        self.backend.write(at, &self.records)?;
        Ok(())
    }

    fn write_ctls(&mut self, ctls: &[SpkStepCtl]) -> Result<(), EngineError> {
        self.write_entries(self.control.ctl, ctls.iter().map(|c| c.to_bytes()))
    }

    /// The full head's logits of `rows` rows from row `first` on, which have to be numbers.
    fn read_logits(&mut self, first: usize, rows: usize) -> Result<Vec<f32>, EngineError> {
        let mut b = vec![0u8; rows * self.vocab * 4];
        self.backend.read(self.outputs.logits + (first * self.vocab * 4) as u64, &mut b)?;
        let logits = crate::numerics::f32_slice(&b);
        if logits.iter().any(|l| !l.is_finite()) {
            return Err(numeric_fault());
        }
        Ok(logits)
    }

    /// The tokens K14 sampled for the first `rows` rows.
    fn read_sampled(&mut self, rows: usize) -> Result<Vec<TokenId>, EngineError> {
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

    /// The control blocks of the first `n` entries after a program ran; a numeric fault of its
    /// head is the engine's.
    fn ctls_after(&mut self, n: usize) -> Result<Vec<SpkStepCtl>, EngineError> {
        let mut b = vec![0u8; n * SpkStepCtl::BYTES];
        self.backend.read(self.control.ctl, &mut b)?;
        let ctls: Vec<SpkStepCtl> = b.chunks_exact(SpkStepCtl::BYTES).map(SpkStepCtl::from_bytes).collect();
        if ctls.iter().any(|c| c.flags_out & CTL_NUMERIC_FAULT != 0) {
            return Err(numeric_fault());
        }
        Ok(ctls)
    }

    /// Puts the slot records and step control blocks of `run` behind the control addresses, entry
    /// by entry, as far as other requests are there — and the blocks if `changed`, when the host
    /// changed one. A set of slots that stays together is written once.
    fn place<'a>(&mut self, run: impl Iterator<Item = &'a Active> + Clone, mut changed: bool) -> Result<(), EngineError> {
        let here = run.clone().map(|a| Some(a.q.id));
        if !here.clone().eq(self.residents.iter().copied().take(here.clone().count())) {
            self.write_entries(self.control.slot, run.clone().map(|a| a.view.to_bytes()))?;
            for a in run.clone() {
                self.displace(a.q.id);
            }
            for (entry, id) in self.residents.iter_mut().zip(here) {
                *entry = id;
            }
            changed = true;
        }
        if changed {
            self.write_entries(self.control.ctl, run.map(|a| a.ctl.to_bytes()))?;
        }
        Ok(())
    }

    /// `id`'s control block in control memory is no longer the request's.
    fn displace(&mut self, id: RequestId) {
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
            let next = match self.pool.maintain(self.backend.as_mut()) {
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

    fn publish_state(&self, sh: &Shared) {
        if !sh.tel.enabled() {
            return;
        }
        let p = self.pool.stats();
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

    /// Admitted: configures the control block and the sampler, and lends the request a host drafter.
    fn admit(&mut self, sh: &Shared, q: Queued) -> Active {
        let t_admit = Instant::now();
        // K14 samples what it supports (ARCHITECTURE.md §3.5): greedy, and on a device whose K14
        // draws, temperature > 0 — from the screen's candidates or from the full logits.
        // Everything else is the host sampler's, from the full logits: the same algorithm, the
        // same token.
        let greedy = q.req.sampling.temperature == 0.0;
        let in_graph = GraphSampler.supports(&q.req.sampling, q.req.logprobs) && (greedy || self.stochastic_in_graph);
        let sampler: Box<dyn Sampler> = if in_graph { Box::new(GraphSampler) } else { Box::new(HostSampler::default()) };
        let mut ctl = SpkStepCtl { k_drafts: 0, rows: 1, ..Default::default() };
        let mut sampler = sampler;
        sampler.configure(&q.req.sampling, &mut ctl);
        let mut stops: Vec<TokenId> = q.req.stop_token_ids.to_vec();
        if !q.req.ignore_eos && !stops.contains(&self.eos) {
            stops.push(self.eos);
        }
        stops.truncate(16);
        ctl.n_stop_ids = stops.len() as u32;
        ctl.stop_ids[..stops.len()].copy_from_slice(&stops);
        let k_requested = q.req.k.unwrap_or(self.cfg.default_k);
        // Host drafts, as many as the engine allows and the request's K, when it names one: a
        // request at K = 0 runs none.
        let host_k = self.host_k_max.min(q.req.k.unwrap_or(u8::MAX));
        let host = if host_k > 0 { self.drafters.pop() } else { None };
        let a = Active {
            sampler,
            screened: in_graph && self.screen,
            speculates: k_requested.min(self.k_max) > 0,
            drafts: 0,
            stepped: 0,
            host_k: if host.is_some() { host_k } else { 0 },
            host,
            lease: None,
            slot: 0,
            view: SpkSlotView::default(),
            ctl,
            phase: Phase::Prefill,
            read: 0,
            base: 0,
            emitted: vec![],
            usage: Usage { prompt_tokens: q.req.prompt.len() as u32, ..Default::default() },
            timings: Timings { queue_wait: t_admit - q.enqueued, ..Default::default() },
            t_admit,
            k_requested,
            tr: Trace::default(),
            q,
        };
        a.state(sh, RequestState::Admitted);
        sh.stat(|s| s.admitted += 1);
        let mode = a.mode(self.lossy);
        sh.tel.span(SpanKind::QueueWait, mode, a.q.id.0, 0, a.q.enqueued, a.timings.queue_wait, [a.q.req.prompt.len() as u64, 0, 0, 0]);
        a
    }

    /// Restoring → Prefilling: hands the prompt to the host drafter, leases a slot and restores the
    /// longest cached prefix. Prefill runs in later ticks, if there is anything left to read.
    fn restore(&mut self, sh: &Shared, a: &mut Active) -> Result<(), Stop> {
        a.check(sh)?;
        a.state(sh, RequestState::Restoring);
        if let Some(h) = a.host.as_mut() {
            h.begin(&a.q.req.prompt);
        }
        let t = Instant::now();
        let lease = self.pool.acquire(&a.q.req.prompt, a.q.req.cache, self.backend.as_mut())?;
        a.slot = lease.slot;
        a.view = self.pool.slot_view(&lease);
        a.ctl.slot_id = lease.slot;
        a.ctl.slot_of_row = [lease.slot; 8];
        let restored = lease.restored_to;
        let l = a.q.req.prompt.len() as Position;
        a.base = lease.ring_base;
        a.tr.shared_prefix = lease.shared_prefix;
        a.tr.cache = CacheOutcome::classify(restored, lease.shared_prefix, l);
        // The recompute is `[restore point, L − 1)`: the prompt's last token is the first step's.
        a.read = restored;
        a.lease = Some(lease);
        a.usage.cached_tokens = restored as u32;
        sh.stat(|s| {
            s.prompt_tokens += l;
            s.cached_tokens += restored;
        });
        let dur = t.elapsed();
        a.tr.restore_us = dur.as_micros() as u64;
        sh.tel.span(SpanKind::Restore, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [restored, a.tr.shared_prefix, l, a.tr.cache as u64]);
        self.publish_state(sh);
        a.check(sh)?;
        a.state(sh, RequestState::Prefilling);
        if a.prefill_left() == 0 {
            self.prefilled(a)?;
        }
        Ok(())
    }

    /// One engine tick: a prefill pass, or a few short ones that take no longer, and then one decode
    /// step of every decoding request, the ones whose prompt was read to its end in it included. So a
    /// stream waits for that long at most between two of its steps, however many prompts there are.
    fn tick(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        // Requests whose client is gone leave first, whatever they were doing.
        let mut i = 0;
        while i < active.len() {
            if active[i].interrupted(sh) {
                self.finalize(sh, active.remove(i), FinishReason::Cancelled);
            } else {
                i += 1;
            }
        }
        self.read_prompts(sh, active)?;
        self.step_streams(sh, active)
    }

    /// The prefill passes of a tick, for the requests whose turn it is.
    fn read_prompts(&mut self, sh: &Shared, active: &mut [Active]) -> Result<(), EngineError> {
        let decoding = active.iter().any(|a| a.phase == Phase::Decode);
        let share = decoding.then_some(self.cfg.max_prefill_rows.min(self.cfg.interleaved_prefill_rows));
        let waiting = active.iter().filter(|a| a.phase == Phase::Prefill).map(|a| (a.q.id, a.prefill_left()));
        let turns = self.turns.next(waiting, share);
        let max_rows = share.unwrap_or(self.cfg.max_prefill_rows);
        for a in active.iter_mut().filter(|a| turns.contains(&a.q.id)) {
            self.prefill_unit(sh, a, max_rows)?;
        }
        Ok(())
    }

    /// One decode step of every decoding request, in as few programs as that takes.
    fn step_streams(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        let batch = active.iter().filter(|a| a.phase == Phase::Decode).count();
        if batch == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let share = batch.min(self.step_batch);
        let decoding: SmallVec<[StepEntry; 16]> = active.iter_mut().filter(|a| a.phase == Phase::Decode).map(|a| self.step_entry(a, share)).collect();
        let plans = plan_steps(&decoding, self.step_batch, self.step_rows, self.full_k);
        for plan in &plans {
            let mut run: SmallVec<[&mut Active; 8]> = active.iter_mut().filter(|a| plan.ids.contains(&a.q.id)).collect();
            // A program that failed fails the engine, and with it every active request.
            let endings = self.decode_step(sh, &mut run, plan, batch as u32)?;
            drop(run);
            for (id, reason) in endings {
                let i = active.iter().position(|a| a.q.id == id).expect("an entry of the plan is active");
                self.finalize(sh, active.remove(i), reason);
            }
        }
        let (entries, k) = plans.iter().map(|p| (p.entries() as u32, p.mtp_k())).max().unwrap_or_default();
        sh.tel.batch(t0, t0.elapsed(), batch as u32, entries, k);
        Ok(())
    }

    /// One eager prefill pass of at most `max_rows`; after the last one the request decodes
    /// ([`Self::prefilled`]).
    fn prefill_unit(&mut self, sh: &Shared, a: &mut Active, max_rows: u32) -> Result<(), EngineError> {
        self.place(std::iter::once(&*a), false)?;
        let (i, start, last) = (a.tr.chunks.len(), a.read, a.q.req.prompt.len() as Position - 1);
        let lease = a.lease.as_mut().expect("a request that reads has a slot");
        // The pool bounds the checkpoints per pass.
        let len = pass_rows(start, last, max_rows, |start, max| self.pool.prefill_pass_rows(lease, start, max));
        let t = Instant::now();
        // With the drafter, each row pairs with the token after it: one id more.
        let end = start as usize + len as usize;
        let ids_end = if a.speculates { end + 1 } else { end };
        let ids: Vec<u8> = a.q.req.prompt[start as usize..ids_end].iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.control.ids, &ids)?;
        let bitmap = self.pool.wanted_checkpoints(lease, start, len);
        self.backend.write(self.control.checkpoint_bitmap, &bitmap.0.to_le_bytes())?;
        let ring_out = (a.base + 1) % self.ring_entries;
        let rows = PrefillRows { start, len, checkpoints: bitmap, ring_in: a.base, ring_out, mtp: a.speculates };
        self.bound.emit_prefill(rows, self.backend.as_mut())?;
        self.backend.sync()?;
        self.pool.absorb_checkpoints(lease, &bitmap.positions(start), self.backend.as_mut())?;
        self.pool.commit(lease, &a.q.req.prompt[start as usize..end], end as Position);
        sh.stat(|s| s.prefill_passes += 1);
        a.base = ring_out;
        a.read = end as Position;
        let dur = t.elapsed();
        let us = dur.as_micros() as u64;
        a.tr.chunks.push(ChunkRecord { start, rows: len, dur_us: us });
        if sh.tel.enabled() {
            sh.tel.prefill_chunk.observe(us);
        }
        sh.tel.span(SpanKind::PrefillChunk, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [start, len as u64, i as u64, 0]);
        if a.prefill_left() == 0 {
            self.prefilled(a)?;
        }
        Ok(())
    }

    /// The slot holds the prompt but for its last token: the request decodes from here on. That
    /// token is the input of its first step — a window of one row at position L − 1, like any other
    /// step — whose sample is the first token.
    ///
    /// The state at L − 1 is worth a checkpoint of its own, off the grid: a repeat of the prompt
    /// resumes there and starts with that step, instead of the up to 63 rows from the last grid
    /// position, which cost a prefill pass (ADR-006).
    fn prefilled(&mut self, a: &mut Active) -> Result<(), EngineError> {
        let end = a.q.req.prompt.len() as Position - 1;
        let lease = a.lease.as_mut().unwrap();
        if lease.restored_to < end {
            self.pool.store_checkpoint(lease, end, CheckpointKind::Turn, a.base as u8, self.backend.as_mut())?;
        }
        // `commit_row` 0: the state at `ring_base` is stored in full (`SPK_GDP_FACTOR_COMMIT`).
        (a.ctl.position, a.ctl.context_len, a.ctl.ring_base, a.ctl.commit_row) = (end, end, a.base, 0);
        a.ctl.window_ids[0] = a.q.req.prompt[end as usize];
        (a.ctl.rows, a.ctl.k_drafts) = (1, 0);
        // The block changed on the host: the first step writes it.
        self.displace(a.q.id);
        a.timings.prefill = a.t_admit.elapsed();
        // Behind the streams that wait for their next step already.
        a.stepped = self.programs + 1;
        a.phase = Phase::Decode;
        Ok(())
    }

    /// Tokens the request may still emit.
    fn tokens_left(a: &Active) -> u32 {
        a.q.req.max_new_tokens.saturating_sub(a.emitted.len() as u32)
    }

    /// Whether a window at `position`, and the drafts made after it, stay inside the slot: the
    /// window writes KV rows up to `position + K`, and the passes that draft for the next window
    /// up to K − 1 rows past the furthest position that window can start at.
    fn room_to_speculate(&self, position: Position) -> bool {
        position + 2 * self.k_max as Position + 2 < self.capacity
    }

    /// A decoding request as the step plan sees it, once its host drafter had its turn: drafts for this
    /// step, which take the place of those at hand, or how many the MTP drafter makes in it for the
    /// next one. Up to `slots` requests share a program and its rows.
    fn step_entry(&self, a: &mut Active, slots: usize) -> StepEntry {
        let (host, position) = (a.sampler.site() == SamplerSite::Host, a.ctl.position);
        let mut e = StepEntry {
            id: a.q.id,
            class: StepClass { host, screened: a.screened, speculates: a.speculates, room: self.room_to_speculate(position) },
            k: a.k_requested.min(self.k_max),
            drafts: a.drafts,
            proposed: 0,
            depth: u8::MAX,
            // Row K writes the KV rows of `position + K`; a host window drafts nothing past itself.
            fits: bounded(self.capacity.saturating_sub(position + 1)),
            left: Self::tokens_left(a),
            stepped: a.stepped,
        };
        let Some(h) = a.host.as_mut() else { return e };
        let rows = drafts_for_rows(slots, self.step_rows);
        let most = e.usable(slots, self.full_k).min(rows);
        // A window of 1 + K rows emits up to 1 + K tokens. The first token's has one row, whose input
        // is the prompt's last.
        let room = if a.emitted.is_empty() { 0 } else { a.host_k.min(rows).min(bounded(e.left - 1)).min(e.fits) };
        if room > 0 {
            let mut proposal = [0 as TokenId; WindowLimits::MAX_ROWS as usize - 1];
            let mtp = a.speculates.then(|| MtpWindow { drafts: &a.ctl.window_ids[1..=e.verifies().min(rows) as usize], most });
            let n = h.propose_beside(mtp, &mut proposal[..room as usize]).min(room as usize);
            a.ctl.window_ids[1..=n].copy_from_slice(&proposal[..n]);
            e.proposed = n as u8;
        }
        if e.proposed == 0 && most > 0 {
            e.depth = h.mtp_drafts(most);
        }
        e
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
    /// ([`Self::prefilled`]). Returns the requests that ended with it; an error is the program's.
    fn decode_step(&mut self, sh: &Shared, run: &mut [&mut Active], plan: &BatchPlan, batch: u32) -> Result<Endings, EngineError> {
        // The control blocks name the windows; the host writes them only when a window changes, and
        // whenever the drafts are its own.
        let mut reshaped = plan.proposed;
        for (a, &k) in run.iter_mut().zip(&plan.drafts) {
            let shape = (plan.window() as u32, k as u32);
            reshaped |= (a.ctl.rows, a.ctl.k_drafts) != shape;
            (a.ctl.rows, a.ctl.k_drafts) = shape;
        }
        self.place(run.iter().map(|a| &**a), reshaped)?;
        let pre: SmallVec<[SpkStepCtl; 8]> = run.iter().map(|a| a.ctl).collect();
        let t = Instant::now();
        let mut head = HeadMode::Full;
        if plan.class.screened {
            let every = self.cfg.head.audit_every;
            self.since_audit += 1;
            head = if every > 0 && self.since_audit >= every { HeadMode::Audit } else { HeadMode::Screen };
        }
        let shape = StepShape { entries: run.len() as u8, k: plan.k, head, part: StepPart::Whole, drafter: plan.drafter };
        let sampled = if plan.class.host { self.host_sampled(sh, run, &pre, shape)? } else { self.graph_sampled(sh, run, &pre, shape)? };
        let mut dur = t.elapsed();
        self.programs += 1;
        for (b, (a, e)) in run.iter_mut().zip(&sampled).enumerate() {
            a.stepped = self.programs;
            a.ctl = e.ctl;
            a.drafts = plan.drafter.drafts();
            self.commit_step(a, &pre[b], plan.drafts[b], plan.proposed)?;
        }
        if plan.proposed && plan.class.speculates {
            dur += self.draft_on_demand(sh, run, plan, &pre)?;
        }
        let mut endings = Endings::new();
        for (b, (a, e)) in run.iter_mut().zip(sampled).enumerate() {
            let shape = StepShapeWord {
                batch: batch as u8,
                graph_batch: plan.entries() as u8,
                k: if plan.proposed { 0 } else { plan.drafts[b] },
                rows: plan.window() as u8,
                n_emit: e.ctl.n_emit as u8,
                n_acc: e.ctl.n_acc.min(plan.drafts[b] as u32) as u8,
            };
            match self.report_step(sh, a, &pre[b], e, shape, (t, dur)) {
                Ok(None) => {}
                Ok(Some(reason)) => endings.push((a.q.id, reason)),
                Err(_) => endings.push((a.q.id, FinishReason::Cancelled)),
            }
        }
        Ok(endings)
    }

    /// The commit of one entry's step, whose window had `k` drafts, the host's if `proposed`: the
    /// tokens fed to its kept rows join the slot's history, a grid position inside them its
    /// checkpoints, and the sampled tokens the answer and what the host drafter knows of it.
    fn commit_step(&mut self, a: &mut Active, pre: &SpkStepCtl, k: u8, proposed: bool) -> Result<(), EngineError> {
        let ctl = &a.ctl;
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
        let ids = &ctl.emit_ids[..n_emit];
        a.emitted.extend_from_slice(ids);
        if let Some(h) = a.host.as_mut() {
            let (k, n_acc) = (k as usize, ctl.n_acc.min(k as u32) as usize);
            // A stop token ends the request: the draft after it was not refused.
            let refused = n_acc < k && ctl.flags_out & CTL_STOP_HIT == 0;
            if proposed {
                h.observe(k, n_acc, refused);
            } else if k > 0 {
                h.observe_mtp(k, n_acc, refused);
            }
            h.extend(ids);
        }
        Ok(())
    }

    /// MTP drafts behind a step of host drafts, which made none: as many as the host drafters of its
    /// entries ask for ([`HostDrafter::mtp_on_demand`]) and their next windows can verify. The entries'
    /// control blocks are those after the step, and `pre` the ones it started from. Returns the time
    /// it took.
    ///
    /// The drafter reads the readout of the windows' rows and the tokens sampled for them, which
    /// the step left and nothing has overwritten: what runs is the drafter's half of the step's
    /// own program, as it runs behind host-sampled tokens ([`Self::verify`]). It writes the MTP
    /// block's KV rows of the windows again, with the same values, and verifies the windows again,
    /// with the same result; the drafts follow the token each entry emitted last.
    fn draft_on_demand(&mut self, sh: &Shared, run: &mut [&mut Active], plan: &BatchPlan, pre: &[SpkStepCtl]) -> Result<Duration, EngineError> {
        // The program drafts for every entry, for one that has ended as well.
        if !run.iter().all(|a| self.room_to_speculate(a.ctl.position)) {
            return Ok(Duration::ZERO);
        }
        let mut n = 0;
        for a in run.iter_mut().filter(|a| a.ctl.flags_out & CTL_STOP_HIT == 0) {
            let next = a.k_requested.min(self.k_max).min(bounded(Self::tokens_left(a).saturating_sub(1)));
            let most = drafts_for_batch(next, plan.entries(), self.full_k).min(drafts_for_rows(plan.entries(), self.step_rows));
            match a.host.as_mut() {
                Some(h) if most > 0 => n = n.max(h.mtp_on_demand(most).min(most)),
                _ => {}
            }
        }
        if n == 0 {
            return Ok(Duration::ZERO);
        }
        let t = Instant::now();
        let again = run.iter().zip(pre).map(|(a, p)| SpkStepCtl { active_routes: a.ctl.active_routes, cand_count: a.ctl.cand_count, ..*p });
        self.write_entries(self.control.ctl, again.map(|c| c.to_bytes()))?;
        let (entries, drafter) = (plan.entries() as u8, Drafter::Draft(n));
        self.run_step(sh, StepShape { entries, k: plan.k, head: HeadMode::Full, part: StepPart::DraftOnly, drafter })?;
        self.backend.sync()?;
        let ctls = self.ctls_after(run.len())?;
        // The tokens are committed: a second verification that came to another end would leave a
        // slot at a position they did not reach.
        let end = |c: &SpkStepCtl| (c.n_emit, c.n_acc, c.commit_row, c.position, c.context_len, c.ring_base, c.window_ids[0]);
        for (a, ctl) in run.iter_mut().zip(ctls) {
            let emitted = ..a.ctl.n_emit as usize;
            if end(&ctl) != end(&a.ctl) || ctl.emit_ids[emitted] != a.ctl.emit_ids[emitted] {
                return Err(EngineError::Device("the drafter behind a step verified its window differently".into()));
            }
            (a.ctl, a.drafts) = (ctl, n);
        }
        sh.stat(|s| s.mtp_on_demand += 1);
        Ok(t.elapsed())
    }

    /// One entry's step, `shape`, for telemetry and for the client, who gets its tokens. `shape.k` is
    /// 0 for a window of host drafts: the MTP drafter's acceptance counts its own.
    fn report_step(
        &self,
        sh: &Shared,
        a: &mut Active,
        pre: &SpkStepCtl,
        step: Sampled,
        shape: StepShapeWord,
        (t, dur): (Instant, Duration),
    ) -> Result<Option<FinishReason>, Stop> {
        let Sampled { ctl, host, screened, logprobs } = step;
        let ids: SmallVec<[TokenId; 8]> = SmallVec::from_slice(&ctl.emit_ids[..ctl.n_emit as usize]);
        // The drafts the window verified, whoever made them.
        let k = pre.k_drafts as u8;
        let candidates: u64 = if screened { ctl.cand_count[..=k as usize].iter().map(|&c| c as u64).sum() } else { 0 };
        a.tr.candidates += candidates;
        sh.tel.sampler_step(host);
        sh.tel.head_step(screened, candidates);
        let stopped = ctl.flags_out & CTL_STOP_HIT != 0;
        if a.tr.first_emit.is_none() {
            // Its time is the first token's, not a decode step's: `steps` and what is averaged
            // over it begin with the next one.
            sh.tel.span(SpanKind::FirstToken, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [pre.position, 0, 0, 0]);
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
        let host_drafts = (k - shape.k) as u64;
        sh.stat(|s| {
            s.steps += 1;
            s.step_time_total_s += dur.as_secs_f64();
            if host_drafts > 0 {
                s.host_draft_steps += 1;
                s.host_drafted += host_drafts;
                s.host_accepted += shape.n_acc as u64;
            }
        });
        // Telemetry: one decode-step record, exact per-request samples.
        a.tr.k_max = a.tr.k_max.max(k);
        a.tr.max_batch = a.tr.max_batch.max(shape.batch as u32);
        let (d, acc) = mtp_observe(shape.k, shape.n_acc);
        for p in 0..MTP_POSITIONS {
            a.tr.drafted[p] += d[p];
            a.tr.accepted[p] += acc[p];
        }
        a.tr.committed += 1 + shape.n_acc as u64;
        a.tr.step_us.push(dur.as_micros() as u64);
        sh.tel.step(a.mode(self.lossy), a.q.id.0, a.slot, t, dur, pre.position, shape, candidates);
        a.emit(sh, ids, logprobs)?;
        if stopped {
            return Ok(Some(FinishReason::Stop));
        }
        Ok(self.budget_left(a))
    }

    /// The step program of requests the host samples: the full head's logits, each request's
    /// sampler, then verification of what they drew.
    fn host_sampled(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], shape: StepShape) -> Result<Vec<Sampled>, EngineError> {
        let (n, window, vocab) = (run.len(), 1 + shape.k as usize, self.vocab);
        sh.stat(|s| s.host_sampler_steps += n as u64);
        self.run_step(sh, StepShape { part: StepPart::TargetOnly, ..shape })?;
        self.backend.sync()?;
        let ctls = self.ctls_after(n)?;
        let logits = self.read_logits(0, n * window)?;
        let rows = |b: usize| LogitRows { data: &logits[b * window * vocab..(b + 1) * window * vocab], vocab };
        let mut tokens = Vec::with_capacity(n * window);
        for (b, a) in run.iter_mut().enumerate() {
            tokens.extend(self.sample_on_host(a, rows(b), pre[b].position + 1));
        }
        let logprobs = |b: usize, a: &Active, ctl: &SpkStepCtl| {
            let one = |r: usize, top: u8| top_logprobs(rows(b).row(r), tokens[b * window + r], top as usize);
            a.q.req.logprobs.map(|top| (0..ctl.n_emit as usize).map(|r| one(r, top)).collect())
        };
        let ctls = self.verify(sh, ctls, &tokens, shape)?;
        Ok(ctls.into_iter().enumerate().map(|(b, ctl)| Sampled { ctl, host: true, screened: false, logprobs: logprobs(b, run[b], &ctl) }).collect())
    }

    /// The step program of requests K14 samples, from the screen's candidates or from the full
    /// logits; for the entries it does not serve, the host's samples from the full logits.
    fn graph_sampled(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], shape: StepShape) -> Result<Vec<Sampled>, EngineError> {
        let (n, window, head) = (run.len(), 1 + shape.k as usize, shape.head);
        self.run_step(sh, shape)?;
        self.backend.sync()?;
        let mut ctls = self.ctls_after(n)?;
        // A screen that kept more candidates than its cap in a row the step emits, a draw of K14
        // that kept more tokens than its working set, or a screen whose tokens are not the full
        // head's, does not serve this step.
        let mut failed: SmallVec<[bool; 8]> = SmallVec::from_elem(false, n);
        for b in 0..n {
            let reason = if self.overflow_is_emitted(head, &ctls[b]) {
                HeadFallback::Overflow
            } else if head == HeadMode::Audit && self.audit_disagrees(sh, run[b], b * window, &pre[b], &ctls[b])? {
                HeadFallback::Audit
            } else {
                continue;
            };
            failed[b] = true;
            sh.tel.head_fallback(reason);
            sh.stat(|s| s.host_sampler_steps += 1);
        }
        if head == HeadMode::Audit {
            self.since_audit = 0;
        }
        if failed.contains(&true) {
            // The step again from its head on: the control blocks as the step found them (the
            // counts of the trunk's routes and the screen's candidates stand), the full logits over
            // the readout the trunk left, the host's samples from them — K14's tokens where the
            // screen served — then verification and the drafter as for any host-sampled step.
            let count = |(p, c): (&SpkStepCtl, &SpkStepCtl)| SpkStepCtl { active_routes: c.active_routes, cand_count: c.cand_count, ..*p };
            let mut redo: Vec<SpkStepCtl> = pre.iter().zip(&ctls).map(count).collect();
            self.write_ctls(&redo)?;
            if head == HeadMode::Screen {
                self.run_step(sh, StepShape { head: HeadMode::Full, part: StepPart::HeadOnly, ..shape })?;
                self.backend.sync()?;
                redo = self.ctls_after(n)?;
            }
            let mut tokens = self.read_sampled(n * window)?;
            for b in (0..n).filter(|&b| failed[b]) {
                let logits = self.read_logits(b * window, window)?;
                let drawn = self.sample_on_host(run[b], LogitRows { data: &logits, vocab: self.vocab }, pre[b].position + 1);
                tokens[b * window..(b + 1) * window].copy_from_slice(&drawn);
            }
            ctls = self.verify(sh, redo, &tokens, shape)?;
        }
        Ok(ctls.into_iter().zip(failed).map(|(ctl, host)| Sampled { ctl, host, screened: head != HeadMode::Full && !host, logprobs: None }).collect())
    }

    /// The audit of a screened step (`--head-audit`) for the entry whose window starts at `row`:
    /// the tokens K14 emitted from the screen's candidates against the host's samples from the
    /// full logits of the same rows.
    fn audit_disagrees(&mut self, sh: &Shared, a: &mut Active, row: usize, pre: &SpkStepCtl, ctl: &SpkStepCtl) -> Result<bool, EngineError> {
        let n = ctl.n_emit as usize;
        let logits = self.read_logits(row, n)?;
        let sampled = self.sample_on_host(a, LogitRows { data: &logits, vocab: self.vocab }, pre.position + 1);
        let disagrees = sampled[..] != ctl.emit_ids[..n];
        sh.tel.head_audit(disagrees);
        Ok(disagrees)
    }

    /// One token per row of `logits`, sampled on the host for the positions from `first` on: by
    /// the request's host sampler, or — for a request K14 samples, whose parameters involve no
    /// history — by the same algorithm from the same seed and positions.
    fn sample_on_host(&self, a: &mut Active, logits: LogitRows<'_>, first: Position) -> SmallVec<[TokenId; 8]> {
        let positions: SmallVec<[Position; 8]> = (0..logits.rows() as Position).map(|r| first + r).collect();
        if a.sampler.site() == SamplerSite::Host {
            let history = History { prompt: &a.q.req.prompt, emitted: &a.emitted };
            return a.sampler.sample(logits, &positions, history).iter().map(|s| s.token).collect();
        }
        let p = &a.q.req.sampling;
        positions.iter().enumerate().map(|(r, &at)| sample_logits(logits.row(r), p.temperature, p.top_k, p.top_p, p.min_p, p.seed, at).token).collect()
    }

    /// Verification of the tokens sampled for the windows `ctls` describe (`tokens`: every
    /// entry's rows): K14's, in the program that also runs the drafter (ARCHITECTURE.md §9.3), or
    /// the host's when there is no drafter to run.
    fn verify(&mut self, sh: &Shared, mut ctls: Vec<SpkStepCtl>, tokens: &[TokenId], shape: StepShape) -> Result<Vec<SpkStepCtl>, EngineError> {
        if shape.drafter == Drafter::Off {
            for (ctl, sampled) in ctls.iter_mut().zip(tokens.chunks_exact(1 + shape.k as usize)) {
                verify_commit(ctl, sampled, self.ring_entries);
            }
            self.write_ctls(&ctls)?;
            return Ok(ctls);
        }
        // The drafter pairs the rows with these tokens before K14 verifies them.
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.outputs.sampled, &bytes)?;
        self.run_step(sh, StepShape { part: StepPart::DraftOnly, ..shape })?;
        self.backend.sync()?;
        self.ctls_after(ctls.len())
    }

    fn record(&self, a: &Active, finish: &'static str) -> RequestRecord {
        let steps = a.tr.step_us.len() as u32;
        let n = a.emitted.len() as u32;
        let tpot_us = match (a.tr.first_emit, a.tr.last_emit) {
            (Some(f), Some(l)) if n > 1 => (l - f).as_micros() as u64 / (n as u64 - 1),
            _ => 0,
        };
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
            finish,
            kv_bytes: a.ctl.context_len * self.kv_per_pos,
        }
    }

    /// Finalizing → Done: releases the slot, folds the request into telemetry and the counters, and
    /// only then sends the last event: whoever reads them because the request ended finds it there.
    fn finalize(&mut self, sh: &Shared, mut a: Active, reason: FinishReason) {
        a.state(sh, RequestState::Finalizing);
        self.displace(a.q.id);
        if let Some(h) = a.host.take() {
            self.drafters.push(h);
        }
        let cancelled = reason == FinishReason::Cancelled;
        if let Some(lease) = a.lease.take() {
            self.pool.release(lease, if cancelled { Outcome::Cancelled } else { Outcome::Ok });
        }
        self.publish_state(sh);
        a.usage.completion_tokens = a.emitted.len() as u32;
        a.timings.decode = a.t_admit.elapsed().saturating_sub(a.timings.ttft);
        let (finish, done) = match reason {
            FinishReason::Stop => ("stop", DoneReason::Stop),
            FinishReason::Length => ("length", DoneReason::Length),
            FinishReason::Cancelled => ("cancelled", DoneReason::Cancelled),
        };
        let rec = self.record(&a, finish);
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
        sh.fifo.give_back();
        a.state(sh, RequestState::Done(done));
        let _ = a.send(Event::Finished { reason, usage: a.usage, timings: a.timings });
    }

    /// Finalizing → Done for a request the engine's fault ends: recorded, counted and told. Asks
    /// nothing of the pool or the backend, either of which may be what broke, and does not wait for
    /// a client that is slow to read.
    fn fail(&self, sh: &Shared, a: &Active, e: &EngineError) {
        a.state(sh, RequestState::Finalizing);
        sh.tel.finish_request(self.record(a, "failed"));
        sh.stat(|s| {
            s.generated_tokens += a.emitted.len() as u64;
            s.failed += 1;
        });
        sh.fifo.give_back();
        a.state(sh, RequestState::Done(DoneReason::Failed));
        let _ = a.q.tx.try_send(Event::Failed(e.clone()));
    }
}

fn numeric_fault() -> EngineError {
    EngineError::Device("non-finite logits".into())
}

/// Log-probabilities of the model distribution (log-softmax of the raw logits).
fn top_logprobs(logits: &[f32], token: TokenId, n: usize) -> TokenLogprobs {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lz = (logits.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>()).ln() as f32 + m;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    TokenLogprobs { token, logprob: logits[token as usize] - lz, top: idx.iter().take(n).map(|&i| (i as TokenId, logits[i] - lz)).collect() }
}

//! The engine thread: admission, restore, prefill, the step loop and finalisation
//! (ARCHITECTURE.md §7.2, §9.2), for up to `min(max_concurrency, slots)` active requests.
//!
//! An engine tick is one decode step for every request that decodes, in admission order, and then one
//! prefill pass for one of those that do not yet: continuous batching with chunked prefill
//! interleaved with decode (ADR-003 revised). While anything decodes the pass is a short one
//! (`interleaved_prefill_rows`), because every stream waits for it, or a few short prompts take its
//! place; whose they are is [`Turns`]' to say. The decoding requests of a tick form one batch step
//! ([`BatchPlan`]): its size, graph batch and K (the MTP concurrency policy) are recorded per step.
//! The reference backend executes a batch as one B = 1 program per slot behind the same control
//! addresses (the slot's step control block and slot record are swapped in only when the resident
//! slot changes, so a lone request writes nothing between steps — the B = 1 fast path); the CUDA
//! backend runs it as one per-batch-size graph over `SpkBatchView` (M1–M2).
//!
//! A step is a window of `1 + K` rows (ARCHITECTURE.md §9.3): the request's last token and the K
//! drafts the previous step left. Verification keeps the leading rows whose draft was the token
//! sampled for it; the commit is what follows from that — the tokens fed to the kept rows join
//! the slot's history, `context_len` and `ring_base` move past them — and rollback is that the
//! other rows' KV rows and ring entries are beyond both. K is the request's, bounded by the batch
//! policy, by the drafts at hand, by the tokens left to generate and by the room left in the slot.
//!
//! The drafts are the MTP drafter's, which the previous program left in the control block, or
//! the host's ([`HostDrafter`]): before a step the host drafter of the request proposes drafts
//! for the tokens after its last one, and a proposal becomes the window — `window_ids[1…K]`,
//! written with the control block — of a step that runs no draft step (the drafter program
//! `Off`, or `Track` while the request keeps its MTP block's KV rows). Verification and the
//! commit are those of every window. When the host drafter has nothing for the step after, it can
//! ask for the MTP drafts such a step did not make: the drafter's half of the same step's program
//! runs once more, this time with its draft steps ([`Runner::draft_on_demand`]).
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::batch::BatchPlan;
use super::draft::{host_k_for_batch, window_ks, HostDrafter, HostDrafterFactory, MtpWindow};
use super::fifo::{Next, Queued};
use super::prefill::{pass_rows, Turns};
use super::*;
use crate::arch::{BoundArch, ControlAddrs, Drafter, FirstToken, HeadMode, Limits, PrefillRows, ProgramOutputs, ScratchMap, StepPart, StepShape, WindowLimits};
use crate::backend::{Backend, GraphId, MemClass, SpkSlotView, SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, SlotId, TokenId};
use crate::profile::ResolvedProfile;
use crate::sampler::{sample_logits, verify_commit, GraphSampler, History, HostSampler, LogitRows, Sampler, SamplerSite};
use crate::speculation::{k_for_batch, Operands};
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
    /// The request whose step control block and slot record are in control memory.
    resident: Option<RequestId>,
    /// `DeviceCaps::in_graph_stochastic` of the backend.
    stochastic_in_graph: bool,
    /// The largest K a step runs with: the architecture's, within the rows the backend computes
    /// exactly, or 0 on a backend whose kernels do not run the drafter's program
    /// ([`window_ks`]).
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
    /// The next row of the prompt to prefill: the rows before it are in the slot.
    prefilled: Position,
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
    /// `drafter` with as many draft steps as the host drafter lets the MTP drafter run.
    fn mtp_depth(&mut self, drafter: Drafter) -> Drafter {
        match (drafter, self.host.as_mut()) {
            (Drafter::Draft(most), Some(h)) => match h.mtp_drafts(most).min(most) {
                0 => Drafter::Track,
                n => Drafter::Draft(n),
            },
            _ => drafter,
        }
    }
    fn mode(&self, lossy: bool) -> Mode {
        Mode::of(self.tr.k_max, lossy)
    }
    /// Rows of the prompt still to prefill.
    fn prefill_left(&self) -> Position {
        self.q.req.prompt.len() as Position - self.prefilled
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
        let ctl = backend.alloc(SpkStepCtl::BYTES as u64, MemClass::Control)?;
        let slot = backend.alloc(SpkSlotView::BYTES as u64, MemClass::Control)?;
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
        // The largest window: the MTP drafter's or the host's, within the rows the backend
        // computes exactly. The program refuses a step of more rows than it has scratch for, so
        // no window the kernels would compute differently can run, whoever asks for it.
        let max_step_rows = (1 + spec.max_window_k as u32).min(backend.max_window_rows()).max(1);
        let limits = Limits { max_prefill_rows: cfg.max_prefill_rows, max_step_rows, max_context: cfg.max_context };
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
        let (k_max, host_k_max) = window_ks(&spec, backend.as_ref(), host.is_some().then_some(cfg.host_drafts.max_k));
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
            resident: None,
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
                    Some(sh.fifo.pop())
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
    fn run_step(&mut self, sh: &Shared, shape: StepShape) -> Result<(), Stop> {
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

    fn read_ctl(&mut self) -> Result<SpkStepCtl, Stop> {
        let mut b = [0u8; SpkStepCtl::BYTES];
        self.backend.read(self.control.ctl, &mut b)?;
        Ok(SpkStepCtl::from_bytes(&b))
    }

    fn write_ctl(&mut self, c: &SpkStepCtl) -> Result<(), Stop> {
        self.backend.write(self.control.ctl, &c.to_bytes())?;
        Ok(())
    }

    /// The full head's logits of the first `rows` rows, which have to be numbers.
    fn read_logits(&mut self, rows: usize) -> Result<Vec<f32>, Stop> {
        let mut b = vec![0u8; rows * self.vocab * 4];
        self.backend.read(self.outputs.logits, &mut b)?;
        let logits = crate::numerics::f32_slice(&b);
        if logits.iter().any(|l| !l.is_finite()) {
            return Err(numeric_fault());
        }
        Ok(logits)
    }

    /// Whether a step's SCREEN_OVERFLOW reaches a token it emits. A row that overflowed the
    /// screen keeps `cap` candidates, and the rows after the commit row emit nothing: when every
    /// emitted row of a screened step kept fewer, the overflow was a later row's and the step
    /// stands, its tokens the full head's. On a screened step (the audit's included: K14 draws
    /// from the candidates there too) the flag is K13's alone — K14 draws from at most `cap`
    /// (≤ 512) candidates, inside its working set of SPK_SV_KEEP_MAX — while from the logits it
    /// may be K14's, of any row.
    fn overflow_is_emitted(&self, head: HeadMode, ctl: &SpkStepCtl) -> bool {
        if head == HeadMode::Full {
            return true;
        }
        let last = (ctl.commit_row as usize).min(ctl.cand_count.len() - 1);
        ctl.cand_count[..=last].iter().any(|&n| n >= self.cfg.head.cap)
    }

    /// The control block after a program ran; a numeric fault of its head ends the request.
    fn ctl_after(&mut self) -> Result<SpkStepCtl, Stop> {
        let ctl = self.read_ctl()?;
        if ctl.flags_out & CTL_NUMERIC_FAULT != 0 {
            return Err(numeric_fault());
        }
        Ok(ctl)
    }

    /// Puts `a`'s slot record and step control block behind the control addresses, if another
    /// request's are there. With one active request this happens once per request.
    fn ensure_resident(&mut self, a: &Active) -> Result<(), Stop> {
        if self.resident != Some(a.q.id) {
            self.backend.write(self.control.slot, &a.view.to_bytes())?;
            self.write_ctl(&a.ctl)?;
            self.resident = Some(a.q.id);
        }
        Ok(())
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
            host_k: if host.is_some() { host_k } else { 0 },
            host,
            lease: None,
            slot: 0,
            view: SpkSlotView::default(),
            ctl,
            phase: Phase::Prefill,
            prefilled: 0,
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
    /// longest cached prefix. Prefill runs in later ticks.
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
        // Left to prefill: the tail recompute `[restore point, prompt end)`.
        a.prefilled = restored;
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
        Ok(())
    }

    /// One engine tick: a decode step for every request that decodes, then one prefill pass, or a few
    /// that take no longer. So a stream's next token waits for that long at most, however many prompts
    /// there are to read.
    fn tick(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        let decoding: SmallVec<[SlotId; 16]> = active.iter().filter(|a| a.phase == Phase::Decode).map(|a| a.slot).collect();
        let k_req = active.iter().filter(|a| a.phase == Phase::Decode).map(|a| a.k_requested).max().unwrap_or(0);
        let plan = BatchPlan::new(&decoding, k_req, self.k_max, self.runtime_profile);
        let t0 = Instant::now();
        self.advance(sh, active, Phase::Decode, |r, a| r.decode_step(sh, a, &plan))?;
        sh.tel.batch(t0, t0.elapsed(), plan.batch_size(), plan.graph_batch, plan.k);
        // Of the requests with a prompt to read, those whose turn it is get their pass; the others are
        // only asked whether their client is still there.
        let decoding = active.iter().filter(|a| a.phase == Phase::Decode).count() as u32;
        let share = (decoding > 0).then_some(self.cfg.max_prefill_rows.min(self.cfg.interleaved_prefill_rows));
        let waiting = active.iter().filter(|a| a.phase == Phase::Prefill).map(|a| (a.q.id, a.prefill_left()));
        let turns = self.turns.next(waiting, share);
        let max_rows = share.unwrap_or(self.cfg.max_prefill_rows);
        // Requests share a tick only to end their prompts in it: then all of them decode in the next.
        let batch = decoding + turns.len() as u32;
        self.advance(sh, active, Phase::Prefill, |r, a| match turns.contains(&a.q.id) {
            true => r.prefill_unit(sh, a, max_rows, batch),
            false => a.check(sh).map(|()| None),
        })
    }

    /// Does `unit` for each active request in `phase`, in admission order; the ones that end are
    /// finalized. A fault leaves the request it happened in where it is: they all end together.
    fn advance(
        &mut self,
        sh: &Shared,
        active: &mut Vec<Active>,
        phase: Phase,
        mut unit: impl FnMut(&mut Runner, &mut Active) -> Result<Option<FinishReason>, Stop>,
    ) -> Result<(), EngineError> {
        let mut i = 0;
        while i < active.len() {
            if active[i].phase != phase {
                i += 1;
                continue;
            }
            match unit(self, &mut active[i]) {
                Ok(None) => i += 1,
                Ok(Some(reason)) => self.finalize(sh, active.remove(i), reason),
                Err(Stop::Cancelled) => self.finalize(sh, active.remove(i), FinishReason::Cancelled),
                Err(Stop::Fatal(e)) => return Err(e),
            }
        }
        Ok(())
    }

    /// One eager prefill pass of at most `max_rows`; after the last one, the first token of a request
    /// that decodes in a batch of `batch` from the next tick on.
    fn prefill_unit(&mut self, sh: &Shared, a: &mut Active, max_rows: u32, batch: u32) -> Result<Option<FinishReason>, Stop> {
        a.check(sh)?;
        self.ensure_resident(a)?;
        let (i, start, l) = (a.tr.chunks.len(), a.prefilled, a.q.req.prompt.len() as Position);
        // The pool bounds the checkpoints per pass.
        let len = pass_rows(start, l, max_rows, |start, max| self.pool.prefill_pass_rows(a.lease.as_ref().unwrap(), start, max));
        let last = start + len as Position == l;
        let t = Instant::now();
        let entries = self.ring_entries;
        // With the drafter, each row pairs with the token after it: one id more. Behind the last
        // pass that id is the first emitted token, which `first_token` puts there.
        let end = start as usize + len as usize;
        let ids_end = if a.speculates && !last { end + 1 } else { end };
        let ids: Vec<u8> = a.q.req.prompt[start as usize..ids_end].iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.control.ids, &ids)?;
        let lease = a.lease.as_mut().unwrap();
        let bitmap = self.pool.wanted_checkpoints(lease, start, len);
        self.backend.write(self.control.checkpoint_bitmap, &bitmap.0.to_le_bytes())?;
        let ring_out = (a.base + 1) % entries;
        let rows = PrefillRows { start, len, want_logits: last, checkpoints: bitmap, ring_in: a.base, ring_out, mtp: a.speculates };
        self.bound.emit_prefill(rows, self.backend.as_mut())?;
        self.backend.sync()?;
        if last {
            // The head ran: a fault it raised ends the request before a token is sampled from it.
            self.ctl_after()?;
        }
        self.pool.absorb_checkpoints(lease, &bitmap.positions(start), self.backend.as_mut())?;
        self.pool.commit(lease, &a.q.req.prompt[start as usize..end], end as Position);
        sh.stat(|s| s.prefill_passes += 1);
        a.base = ring_out;
        a.prefilled = end as Position;
        let dur = t.elapsed();
        let us = dur.as_micros() as u64;
        a.tr.chunks.push(ChunkRecord { start, rows: len, dur_us: us });
        if sh.tel.enabled() {
            sh.tel.prefill_chunk.observe(us);
        }
        sh.tel.span(SpanKind::PrefillChunk, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [start, len as u64, i as u64, 0]);
        if !last {
            return Ok(None);
        }
        a.timings.prefill = a.t_admit.elapsed();
        self.first_token(sh, a, rows, batch)
    }

    /// Tokens the request may still emit.
    fn tokens_left(a: &Active) -> u32 {
        a.q.req.max_new_tokens.saturating_sub(a.emitted.len() as u32)
    }

    /// The request's K under the runtime profile's batch rule for a batch of `batch` decoding
    /// slots (one activation operand, as [`BatchPlan::new`]).
    fn k_of(&self, a: &Active, batch: u32) -> u8 {
        k_for_batch(self.runtime_profile, a.k_requested.min(self.k_max), batch, Operands::One)
    }

    /// Whether a window at `position`, and the drafts made after it, stay inside the slot: the
    /// window writes KV rows up to `position + K`, and the passes that draft for the next window
    /// up to K − 1 rows past the furthest position that window can start at.
    fn room_to_speculate(&self, position: Position) -> bool {
        position + 2 * self.k_max as Position + 2 < self.capacity
    }

    /// The most host drafts `a`'s next window can hold in a batch of `batch` decoding slots, with
    /// `left` tokens to emit: the request's, under the batch policy, within the tokens left (a
    /// window of 1 + K rows emits up to 1 + K) and the room left in the slot (row K writes the KV
    /// rows of `position + K`; a host window drafts nothing past itself).
    fn host_room(&self, a: &Active, batch: u32, left: u32) -> u8 {
        if a.host.is_none() {
            return 0;
        }
        let room = self.capacity.saturating_sub(a.ctl.position + 1);
        (host_k_for_batch(a.host_k, batch) as u64).min(left.saturating_sub(1) as u64).min(room) as u8
    }

    /// What the drafter does after the tokens of a program are sampled, for a request that will
    /// have `left` tokens to emit before that program and runs at `k`: drafts for the next step
    /// if that step can verify any (it emits at least one token itself), otherwise only the KV
    /// rows that keep the drafter's context whole.
    fn drafter_for(&self, a: &Active, k: u8, left: u32, position: Position) -> Drafter {
        if !a.speculates {
            return Drafter::Off;
        }
        let usable = left.saturating_sub(2).min(k as u32) as u8;
        if usable > 0 && self.room_to_speculate(position) {
            Drafter::Draft(usable)
        } else {
            Drafter::Track
        }
    }

    /// The first token: the last prompt row as row 0 of a K = 0 window at position L − 1, sampled
    /// from the logits the last prefill pass `rows` left. The drafter makes what a batch of `batch`,
    /// the next tick's, has a use for.
    fn first_token(&mut self, sh: &Shared, a: &mut Active, rows: PrefillRows, batch: u32) -> Result<Option<FinishReason>, Stop> {
        let l = a.q.req.prompt.len() as Position;
        let entries = self.ring_entries;
        a.ctl.position = l - 1;
        a.ctl.context_len = l - 1;
        a.ctl.ring_base = (a.base + entries - 1) % entries;
        a.ctl.window_ids[0] = a.q.req.prompt[l as usize - 1];
        (a.ctl.rows, a.ctl.k_drafts) = (1, 0);
        self.write_ctl(&a.ctl)?;
        let t = Instant::now();
        let drafter = self.drafter_for(a, self.k_of(a, batch), Self::tokens_left(a), l - 1);
        // K14 samples the first token as it samples any other, from the full head's logits
        // (CUDA_KERNELS.md K14). A draw that does not fit its working set is the host's, as is
        // every token of a request the host samples.
        let mut host = a.sampler.site() == SamplerSite::Host;
        let drafter = a.mtp_depth(drafter);
        if !host {
            self.bound.emit_first(rows, FirstToken { sample: true, drafter }, self.backend.as_mut())?;
            self.backend.sync()?;
            if self.ctl_after()?.flags_out & CTL_SCREEN_OVERFLOW != 0 {
                // The control block as the program found it; the logits are still the head's.
                sh.tel.head_fallback(HeadFallback::Overflow);
                self.write_ctl(&a.ctl)?;
                host = true;
            }
        }
        let mut logprobs = None;
        if host {
            sh.stat(|s| s.host_sampler_steps += 1);
            let logits = self.read_logits(1)?;
            let logits = LogitRows { data: &logits, vocab: self.vocab };
            let token = self.sample_on_host(a, logits, l)[0];
            logprobs = a.q.req.logprobs.map(|n| vec![top_logprobs(logits.row(0), token, n as usize)]);
            if drafter == Drafter::Off {
                verify_commit(&mut a.ctl, &[token], entries);
                self.write_ctl(&a.ctl)?;
            } else {
                // Behind the pass's ids, where the drafter pairs the last row with it and K14 verifies it.
                self.backend.write(self.control.ids + 4 * rows.len as u64, &token.to_le_bytes())?;
                self.bound.emit_first(rows, FirstToken { sample: false, drafter }, self.backend.as_mut())?;
                self.backend.sync()?;
            }
        }
        a.ctl = self.ctl_after()?;
        a.drafts = drafter.drafts();
        sh.tel.sampler_step(host);
        sh.tel.head_step(false);
        sh.tel.span(SpanKind::FirstToken, a.mode(self.lossy), a.q.id.0, a.slot, t, t.elapsed(), [l - 1, 0, 0, 0]);
        a.timings.ttft = a.t_admit.elapsed() + a.timings.queue_wait;
        a.send(Event::Started { prompt_tokens: l as u32, cached_tokens: a.usage.cached_tokens, queue_wait: a.timings.queue_wait })?;
        let first = a.ctl.emit_ids[0];
        a.emitted.push(first);
        if let Some(h) = a.host.as_mut() {
            h.extend(&[first]);
        }
        a.emit(sh, SmallVec::from_slice(&[first]), logprobs)?;
        if a.ctl.flags_out & CTL_STOP_HIT != 0 {
            return Ok(Some(FinishReason::Stop));
        }
        a.state(sh, RequestState::Decoding);
        a.phase = Phase::Decode;
        Ok(self.budget_left(a))
    }

    fn budget_left(&self, a: &Active) -> Option<FinishReason> {
        if Self::tokens_left(a) == 0 || a.ctl.position >= self.capacity {
            Some(FinishReason::Length)
        } else {
            None
        }
    }

    /// One decode step of `a`'s slot as part of the batch step `plan`.
    fn decode_step(&mut self, sh: &Shared, a: &mut Active, plan: &BatchPlan) -> Result<Option<FinishReason>, Stop> {
        if let Some(r) = self.budget_left(a) {
            return Ok(Some(r));
        }
        a.check(sh)?;
        // The window: the host's drafts when it proposes any, otherwise as many of the drafts at
        // hand as the batch policy, the tokens left (a window of 1 + K rows emits up to 1 + K) and
        // the room in the slot allow.
        let left = Self::tokens_left(a);
        let k_policy = self.k_of(a, plan.batch_size());
        let mtp_k = if self.room_to_speculate(a.ctl.position) { a.drafts.min(k_policy).min((left - 1).min(u8::MAX as u32) as u8) } else { 0 };
        let mtp_next = self.drafter_for(a, k_policy, left, a.ctl.position);
        let room = self.host_room(a, plan.batch_size(), left) as usize;
        let mut proposal = [0 as TokenId; WindowLimits::MAX_ROWS as usize - 1];
        let proposed = match a.host.as_mut() {
            Some(h) if room > 0 => {
                let mtp = a.speculates.then(|| MtpWindow { drafts: &a.ctl.window_ids[1..=mtp_k as usize], most: mtp_next.drafts() });
                h.propose_beside(mtp, &mut proposal[..room]).min(room)
            }
            _ => 0,
        };
        let (k, drafter) = if proposed > 0 {
            a.ctl.window_ids[1..=proposed].copy_from_slice(&proposal[..proposed]);
            // No draft step: the MTP block only keeps its KV rows, for a request that drafts
            // with it in other steps.
            (proposed as u8, if a.speculates { Drafter::Track } else { Drafter::Off })
        } else {
            (mtp_k, a.mtp_depth(mtp_next))
        };
        let rows = 1 + k as u32;
        // The control block names the window; the host writes it when the window changes, and
        // whenever the drafts are its own.
        let reshaped = (a.ctl.rows, a.ctl.k_drafts) != (rows, k as u32);
        (a.ctl.rows, a.ctl.k_drafts) = (rows, k as u32);
        if self.resident == Some(a.q.id) && (reshaped || proposed > 0) {
            self.write_ctl(&a.ctl)?;
        }
        self.ensure_resident(a)?;
        let pre = a.ctl;
        let t = Instant::now();
        // Where this step's tokens are sampled: the request's site, or the host after a fallback.
        let mut host = a.sampler.site() == SamplerSite::Host;
        let mut head = HeadMode::Full;
        let mut logprobs = None;
        let ctl = if host {
            sh.stat(|s| s.host_sampler_steps += 1);
            let shape = StepShape { k, head, part: StepPart::TargetOnly, drafter };
            self.run_step(sh, shape)?;
            self.backend.sync()?;
            let ctl = self.ctl_after()?;
            let logits = self.read_logits(rows as usize)?;
            let logits = LogitRows { data: &logits, vocab: self.vocab };
            let sampled = self.sample_on_host(a, logits, pre.position + 1);
            let ctl = self.verify(sh, ctl, &sampled, shape)?;
            logprobs = a.q.req.logprobs.map(|n| (0..ctl.n_emit as usize).map(|r| top_logprobs(logits.row(r), sampled[r], n as usize)).collect());
            ctl
        } else {
            if a.screened {
                let every = self.cfg.head.audit_every;
                self.since_audit += 1;
                head = if every > 0 && self.since_audit >= every { HeadMode::Audit } else { HeadMode::Screen };
            }
            let shape = StepShape { k, head, part: StepPart::Whole, drafter };
            self.run_step(sh, shape)?;
            self.backend.sync()?;
            let mut ctl = self.ctl_after()?;
            // A screen that kept more candidates than its cap in a row the step emits, a draw of
            // K14 that kept more tokens than its working set, or a screen whose tokens are not the
            // full head's, does not serve this step.
            let failed = if ctl.flags_out & CTL_SCREEN_OVERFLOW != 0 && self.overflow_is_emitted(head, &ctl) {
                Some(HeadFallback::Overflow)
            } else if head == HeadMode::Audit && self.audit_disagrees(sh, a, &pre, &ctl)? {
                Some(HeadFallback::Audit)
            } else {
                None
            };
            if let Some(reason) = failed {
                sh.tel.head_fallback(reason);
                sh.stat(|s| s.host_sampler_steps += 1);
                // The step again from its head on: the control block as the step found it (the
                // trunk's route count stands), the full logits over the readout the trunk left,
                // the host's samples from them, then verification and the drafter as for any
                // host-sampled step.
                let mut redo = SpkStepCtl { active_routes: ctl.active_routes, ..pre };
                self.write_ctl(&redo)?;
                if head == HeadMode::Screen {
                    self.run_step(sh, StepShape { head: HeadMode::Full, part: StepPart::HeadOnly, ..shape })?;
                    self.backend.sync()?;
                    redo = self.ctl_after()?;
                }
                (head, host) = (HeadMode::Full, true);
                let logits = self.read_logits(rows as usize)?;
                let sampled = self.sample_on_host(a, LogitRows { data: &logits, vocab: self.vocab }, pre.position + 1);
                ctl = self.verify(sh, redo, &sampled, shape)?;
            }
            ctl
        };
        let mut dur = t.elapsed();
        a.ctl = ctl;
        a.drafts = drafter.drafts();
        a.timings.steps += 1;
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
        a.emitted.extend_from_slice(&ids);
        let n_acc = ctl.n_acc.min(k as u32) as u8;
        let stopped = ctl.flags_out & CTL_STOP_HIT != 0;
        if let Some(h) = a.host.as_mut() {
            // A stop token ends the request: the draft after it was not refused.
            let refused = n_acc < k && !stopped;
            if proposed > 0 {
                h.observe(proposed, n_acc as usize, refused);
            } else if k > 0 {
                h.observe_mtp(k as usize, n_acc as usize, refused);
            }
            h.extend(&ids);
        }
        if proposed > 0 && a.speculates && !stopped {
            dur += self.draft_on_demand(sh, a, &pre, k_policy)?;
        }
        sh.stat(|s| {
            s.steps += 1;
            s.step_time_total_s += dur.as_secs_f64();
            if proposed > 0 {
                s.host_draft_steps += 1;
                s.host_drafted += k as u64;
                s.host_accepted += n_acc as u64;
            }
        });
        // Telemetry: one decode-step record, exact per-request samples.
        let b = plan.batch_size().max(1);
        a.tr.k_max = a.tr.k_max.max(k);
        a.tr.max_batch = a.tr.max_batch.max(b);
        let screened = head != HeadMode::Full;
        let candidates: u64 = if screened { ctl.cand_count[..rows as usize].iter().map(|&c| c as u64).sum() } else { 0 };
        let shape = StepShapeWord { batch: b as u8, graph_batch: plan.graph_batch as u8, k, rows: rows as u8, n_emit: n_emit as u8, n_acc };
        // The MTP drafter's acceptance by position counts its own drafts only.
        if proposed == 0 {
            let (d, acc) = mtp_observe(k, n_acc);
            for p in 0..MTP_POSITIONS {
                a.tr.drafted[p] += d[p];
                a.tr.accepted[p] += acc[p];
            }
        }
        // So does the record's K: a window of host drafts is one of K = 0 with more rows than one.
        let shape = if proposed > 0 { StepShapeWord { k: 0, ..shape } } else { shape };
        a.tr.committed += 1 + n_acc as u64;
        a.tr.candidates += candidates;
        a.tr.step_us.push(dur.as_micros() as u64);
        sh.tel.sampler_step(host);
        sh.tel.head_step(screened);
        sh.tel.step(a.mode(self.lossy), a.q.id.0, a.slot, t, dur, pre.position, shape, candidates);
        a.emit(sh, ids, logprobs)?;
        if stopped {
            return Ok(Some(FinishReason::Stop));
        }
        Ok(self.budget_left(a))
    }

    /// MTP drafts behind a step of host drafts, which made none: as many as the host drafter asks
    /// for ([`HostDrafter::mtp_on_demand`]) and the next window can verify. `a.ctl` is the control
    /// block after the step and `pre` the one the step started from. Returns the time it took.
    ///
    /// The drafter reads the readout of the window's rows and the tokens sampled for them, which
    /// the step left and nothing has overwritten: what runs is the drafter's half of the step's
    /// own program, as it runs behind host-sampled tokens ([`Self::verify`]). It writes the MTP
    /// block's KV rows of the window again, with the same values, and verifies the window again,
    /// with the same result; the drafts follow the token the step emitted last.
    fn draft_on_demand(&mut self, sh: &Shared, a: &mut Active, pre: &SpkStepCtl, k_policy: u8) -> Result<Duration, Stop> {
        let most = k_policy.min(Self::tokens_left(a).saturating_sub(1).min(u8::MAX as u32) as u8);
        if most == 0 || !self.room_to_speculate(a.ctl.position) {
            return Ok(Duration::ZERO);
        }
        let n = a.host.as_mut().map_or(0, |h| h.mtp_on_demand(most)).min(most);
        if n == 0 {
            return Ok(Duration::ZERO);
        }
        let t = Instant::now();
        let done = a.ctl;
        self.write_ctl(&SpkStepCtl { active_routes: done.active_routes, ..*pre })?;
        self.run_step(sh, StepShape { k: pre.k_drafts as u8, head: HeadMode::Full, part: StepPart::DraftOnly, drafter: Drafter::Draft(n) })?;
        self.backend.sync()?;
        let ctl = self.ctl_after()?;
        // The tokens are committed: a second verification that came to another end would leave
        // the slot at a position they did not reach.
        let end = |c: &SpkStepCtl| (c.n_emit, c.n_acc, c.commit_row, c.position, c.context_len, c.ring_base, c.window_ids[0]);
        let emitted = ..done.n_emit as usize;
        if end(&ctl) != end(&done) || ctl.emit_ids[emitted] != done.emit_ids[emitted] {
            return Err(Stop::Fatal(EngineError::Device("the drafter behind a step verified its window differently".into())));
        }
        a.ctl = ctl;
        a.drafts = n;
        sh.stat(|s| s.mtp_on_demand += 1);
        Ok(t.elapsed())
    }

    /// The audit of a screened step (`--head-audit`): the tokens K14 emitted from the screen's
    /// candidates against the host's samples from the full logits of the same rows.
    fn audit_disagrees(&mut self, sh: &Shared, a: &mut Active, pre: &SpkStepCtl, ctl: &SpkStepCtl) -> Result<bool, Stop> {
        self.since_audit = 0;
        let n = ctl.n_emit as usize;
        let logits = self.read_logits(n)?;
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

    /// Verification of the tokens the host sampled for the window `ctl` describes: K14's, in the
    /// program that also runs the drafter (ARCHITECTURE.md §9.3), or the host's when there is no
    /// drafter to run.
    fn verify(&mut self, sh: &Shared, mut ctl: SpkStepCtl, sampled: &[TokenId], shape: StepShape) -> Result<SpkStepCtl, Stop> {
        if shape.drafter == Drafter::Off {
            verify_commit(&mut ctl, sampled, self.ring_entries);
            self.write_ctl(&ctl)?;
            return Ok(ctl);
        }
        // The drafter pairs the rows with these tokens before K14 verifies them.
        let bytes: SmallVec<[u8; 32]> = sampled.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.outputs.sampled, &bytes)?;
        self.run_step(sh, StepShape { part: StepPart::DraftOnly, ..shape })?;
        self.backend.sync()?;
        self.ctl_after()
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
        if self.resident == Some(a.q.id) {
            self.resident = None;
        }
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

fn numeric_fault() -> Stop {
    Stop::Fatal(EngineError::Device("non-finite logits".into()))
}

/// Log-probabilities of the model distribution (log-softmax of the raw logits).
fn top_logprobs(logits: &[f32], token: TokenId, n: usize) -> TokenLogprobs {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lz = (logits.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>()).ln() as f32 + m;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    TokenLogprobs { token, logprob: logits[token as usize] - lz, top: idx.iter().take(n).map(|&i| (i as TokenId, logits[i] - lz)).collect() }
}

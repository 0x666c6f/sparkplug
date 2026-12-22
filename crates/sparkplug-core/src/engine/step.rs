//! The engine thread: admission, restore, prefill, the step loop and finalisation
//! (ARCHITECTURE.md §7.2, §9.2), for up to `min(max_concurrency, slots)` active requests.
//!
//! Each engine tick runs one prefill pass, for the prefilling request that has had the fewest, and
//! then one decode step of every decoding request: continuous batching with chunked prefill
//! interleaved with decode (ADR-003 revised). The decoding slots run in as few step programs as
//! their needs allow ([`plan_steps`]), each a program over up to `step_batch` entries: the windows
//! of all its slots go through the weights together, and every slot's state is reached through its
//! own step control block and slot record, entry by entry behind the control addresses. A block is
//! written only when the host changed it or another request was there, so a stable set of slots
//! writes nothing between steps. What a program computes for a slot does not depend on the
//! others: a request emits what it emits alone.
//!
//! A step is a window of `1 + K` rows (ARCHITECTURE.md §9.3): the request's last token and the K
//! drafts the previous step left. Verification keeps the leading rows whose draft was the token
//! sampled for it; the commit is what follows from that — the tokens fed to the kept rows join
//! the slot's history, `context_len` and `ring_base` move past them — and rollback is that the
//! other rows' KV rows and ring entries are beyond both. K is the request's, bounded by the drafts
//! at hand, by the tokens left to generate and by the room left in the slot.
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::batch::{plan_steps, BatchPlan, StepClass, StepEntry};
use super::fifo::{Next, Queued};
use super::prefill::passes_with;
use super::*;
use crate::arch::{BoundArch, ControlAddrs, Drafter, HeadMode, Limits, PrefillRows, ProgramOutputs, ScratchMap, StepPart, StepShape};
use crate::backend::{Backend, GraphId, MemClass, SpkSlotView, SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, SlotId, TokenId};
use crate::sampler::{sample_logits, verify_commit, GraphSampler, History, HostSampler, LogitRows, Sampler, SamplerSite};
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
    /// Requests active at once: `min(max_concurrency, slots)`.
    cap: usize,
    lossy: bool,
    /// KV arena bytes per committed position (all layers, rows + keys).
    kv_per_pos: u64,
    /// The most entries of a step program: `EngineConfig::step_batch`, within what the backend
    /// runs and what can be active.
    step_batch: usize,
    /// `EngineConfig::full_k_batch`.
    full_k: usize,
    /// The requests whose step control blocks and slot records are in control memory, by entry.
    residents: Vec<Option<RequestId>>,
    /// `DeviceCaps::in_graph_stochastic` of the backend.
    stochastic_in_graph: bool,
    /// The largest K a step runs with: the architecture's, or 0 on a backend whose kernels do
    /// not run the drafter's program (`DeviceCaps::mtp_drafter`).
    k_max: u8,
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

pub(crate) fn engine_thread(cfg: EngineConfig, parts: EngineParts, sh: Arc<Shared>, ready: Sender<Result<(), EngineError>>) {
    let mut runner = match Runner::start(cfg, parts) {
        Ok(r) => r,
        Err(e) => {
            sh.set_health(Health::Failed);
            let _ = ready.send(Err(e));
            return;
        }
    };
    sh.set_health(Health::Ready);
    let _ = ready.send(Ok(()));
    runner.publish_state(&sh);
    let mut active: Vec<Active> = Vec::new();
    let mut closed = false;
    loop {
        if active.is_empty() && sh.health() == Health::Busy {
            sh.set_health(Health::Ready);
        }
        // Admission, in arrival order, while a slot is free. Blocks only when nothing is active.
        let mut fatal = None;
        while !closed && active.len() < runner.cap {
            // Idle is Ready before the engine waits for work — also when the request just taken
            // ended inside its admission (a client gone before its slot was leased).
            if active.is_empty() && sh.health() == Health::Busy {
                sh.set_health(Health::Ready);
            }
            let next = if active.is_empty() { Some(sh.fifo.pop()) } else { sh.fifo.try_pop() };
            let q = match next {
                None => break,
                Some(Next::Stop) => {
                    closed = true;
                    break;
                }
                Some(Next::Request(q)) => *q,
            };
            if q.cancelled() {
                finish_unrun(&sh, q, FinishReason::Cancelled);
                continue;
            }
            if sh.health() == Health::Ready {
                sh.set_health(Health::Busy);
            }
            let (a, r) = runner.admit(&sh, q);
            match r {
                Ok(()) => active.push(a),
                Err(stop) => {
                    if let Err(e) = runner.finalize(&sh, a, Err(stop)) {
                        fatal = Some(e);
                        break;
                    }
                }
            }
        }
        if fatal.is_none() {
            if active.is_empty() {
                if closed {
                    break;
                }
                continue;
            }
            fatal = runner.tick(&sh, &mut active).err();
        }
        if let Some(e) = fatal {
            sh.set_health(Health::Failed);
            for a in active.drain(..) {
                let _ = runner.finalize(&sh, a, Err(Stop::Fatal(e.clone())));
            }
            for q in sh.fifo.close() {
                fail_unrun(&sh, q, e.clone());
            }
            break;
        }
    }
}

/// Finishes a request that never ran (queued at shutdown).
pub(crate) fn finish_unrun(sh: &Shared, q: Queued, reason: FinishReason) {
    sh.transition(q.id, RequestState::Done(DoneReason::Cancelled));
    sh.stat(|s| s.cancelled += 1);
    let _ = q.tx.try_send(Event::Finished { reason, usage: Usage::default(), timings: Timings::default() });
}

fn fail_unrun(sh: &Shared, q: Queued, e: EngineError) {
    sh.transition(q.id, RequestState::Done(DoneReason::Failed));
    sh.stat(|s| s.failed += 1);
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

/// What became of the entries of a step program: still decoding, finished, or cancelled.
type Outcomes = SmallVec<[(RequestId, Result<Option<FinishReason>, Stop>); 8]>;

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
    plan: Vec<(Position, u32)>,
    next_pass: usize,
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
            if let Some(d) = *sh.deadline.lock().unwrap() {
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
    fn emit(&mut self, sh: &Shared, ids: SmallVec<[TokenId; 4]>, logprobs: Option<Vec<TokenLogprobs>>) -> Result<(), Stop> {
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
}

impl Runner {
    fn start(cfg: EngineConfig, parts: EngineParts) -> Result<Runner, EngineError> {
        let EngineParts { arch, weights, mut backend, pool } = parts;
        let geom = arch.state_geometry();
        if pool.geometry() != &geom {
            return Err(EngineError::Config("state pool geometry differs from the architecture's".into()));
        }
        if weights.residency() == Residency::HostOnly {
            backend.adopt(weights.payload_region(), true)?;
        }
        let cap = cfg.max_concurrency.min(pool.stats().slots).max(1) as usize;
        let entries = cfg.step_batch.min(backend.caps().step_entries).clamp(1, cap as u32);
        let ctl = backend.alloc(entries as u64 * SpkStepCtl::BYTES as u64, MemClass::Control)?;
        let slot = backend.alloc(entries as u64 * SpkSlotView::BYTES as u64, MemClass::Control)?;
        // One id more than a pass has rows: the drafter pairs each row with the token after it.
        let ids = backend.alloc((cfg.max_prefill_rows as u64 + 1) * 4, MemClass::Scratch)?;
        let bitmap = backend.alloc(16, MemClass::Control)?;
        let control = ControlAddrs { ctl: ctl.dev, slot: slot.dev, ids: ids.dev, checkpoint_bitmap: bitmap.dev, checkpoint_out: pool.checkpoint_staging() };
        let spec = arch.spec().clone();
        let limits =
            Limits { max_prefill_rows: cfg.max_prefill_rows, max_step_rows: 1 + spec.max_k as u32, max_step_entries: entries, max_context: cfg.max_context };
        let mut scratch = ScratchMap { control, ..Default::default() };
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch)?);
        }
        let mut bound = arch.bind(weights.as_ref(), &scratch, weights.recipe())?;
        let outputs = bound.outputs();
        let stochastic_in_graph = backend.caps().in_graph_stochastic;
        // The drafter's program and the screened head use kernel operations a backend may lack
        // (docs/M2_NOTES.md): without them a device runs K = 0, or the full head.
        let (drafter, head_screen) = (backend.caps().mtp_drafter, backend.caps().head_screen);
        let k_max = if drafter { spec.max_k } else { 0 };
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
            cap,
            lossy: cfg.is_lossy(),
            kv_per_pos: geom.kv_layers as u64 * (geom.kv_row_bytes + geom.index_key_bytes) as u64,
            step_batch: entries as usize,
            full_k: cfg.full_k_batch as usize,
            residents: vec![None; entries as usize],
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
            screen,
            since_audit: 0,
            graphs: HashMap::new(),
            _weights: weights,
        })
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

    fn write_ctls(&mut self, ctls: &[SpkStepCtl]) -> Result<(), Stop> {
        let bytes: Vec<u8> = ctls.iter().flat_map(|c| c.to_bytes()).collect();
        self.backend.write(self.control.ctl, &bytes)?;
        Ok(())
    }

    /// The full head's logits of `rows` rows from row `first` on, which have to be numbers.
    fn read_logits(&mut self, first: usize, rows: usize) -> Result<Vec<f32>, Stop> {
        let mut b = vec![0u8; rows * self.vocab * 4];
        self.backend.read(self.outputs.logits + (first * self.vocab * 4) as u64, &mut b)?;
        let logits = crate::numerics::f32_slice(&b);
        if logits.iter().any(|l| !l.is_finite()) {
            return Err(numeric_fault());
        }
        Ok(logits)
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

    /// The control blocks of the first `n` entries after a program ran; a numeric fault of its
    /// head is the engine's.
    fn ctls_after(&mut self, n: usize) -> Result<Vec<SpkStepCtl>, Stop> {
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
    fn place<'a>(&mut self, run: impl Iterator<Item = &'a Active> + Clone, mut changed: bool) -> Result<(), Stop> {
        let here = run.clone().map(|a| Some(a.q.id));
        if !here.clone().eq(self.residents.iter().copied().take(here.clone().count())) {
            let slots: Vec<u8> = run.clone().flat_map(|a| a.view.to_bytes()).collect();
            self.backend.write(self.control.slot, &slots)?;
            for a in run.clone() {
                self.displace(a.q.id);
            }
            for (entry, id) in self.residents.iter_mut().zip(here) {
                *entry = id;
            }
            changed = true;
        }
        if changed {
            let ctls: Vec<SpkStepCtl> = run.map(|a| a.ctl).collect();
            self.write_ctls(&ctls)?;
        }
        Ok(())
    }

    /// `id`'s control block in control memory is no longer the request's.
    fn displace(&mut self, id: RequestId) {
        self.residents.iter_mut().filter(|r| **r == Some(id)).for_each(|r| *r = None);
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

    /// Admitted → Restoring → Prefilling: configures the control block and the sampler, leases a
    /// slot and restores the longest cached prefix. Prefill runs in later ticks.
    fn admit(&mut self, sh: &Shared, q: Queued) -> (Active, Result<(), Stop>) {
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
        let mut a = Active {
            sampler,
            screened: in_graph && self.screen,
            speculates: k_requested.min(self.k_max) > 0,
            drafts: 0,
            lease: None,
            slot: 0,
            view: SpkSlotView::default(),
            ctl,
            phase: Phase::Prefill,
            plan: vec![],
            next_pass: 0,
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
        sh.stat(|s| {
            s.admitted += 1;
            s.active += 1;
            s.max_active = s.max_active.max(s.active);
        });
        let mode = a.mode(self.lossy);
        sh.tel.span(SpanKind::QueueWait, mode, a.q.id.0, 0, a.q.enqueued, a.timings.queue_wait, [a.q.req.prompt.len() as u64, 0, 0, 0]);
        let r = self.restore(sh, &mut a);
        (a, r)
    }

    fn restore(&mut self, sh: &Shared, a: &mut Active) -> Result<(), Stop> {
        a.check(sh)?;
        a.state(sh, RequestState::Restoring);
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
        // The recompute `[restore point, L − 1)`: the prompt's last token is the first step's. The
        // pool bounds the checkpoints per pass.
        a.plan = passes_with(restored, l - 1, self.cfg.max_prefill_rows, |start, max| self.pool.prefill_pass_rows(&lease, start, max));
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
        if a.plan.is_empty() {
            self.prefilled(a)?;
        }
        Ok(())
    }

    /// One engine tick: one prefill pass, then one decode step of every decoding request, the one
    /// whose last pass this was included. Requests that end are finalized.
    fn tick(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        // One pass between two decode steps, whatever the number of prompts: the running streams
        // stall for one pass at most, and a short prompt behind a long one waits for one.
        let prefill = active.iter().filter(|a| a.phase == Phase::Prefill).min_by_key(|a| a.next_pass).map(|a| a.q.id);
        let mut i = 0;
        while i < active.len() {
            let a = &mut active[i];
            let mut r = a.check(sh);
            if r.is_ok() && prefill == Some(a.q.id) {
                r = self.prefill_unit(sh, a);
            }
            match r {
                Ok(()) if a.phase == Phase::Decode && self.budget_left(a).is_some() => self.finalize(sh, active.remove(i), Ok(FinishReason::Length))?,
                Ok(()) => i += 1,
                Err(stop) => self.finalize(sh, active.remove(i), Err(stop))?,
            }
        }
        let decoding: SmallVec<[StepEntry; 8]> = active.iter().filter(|a| a.phase == Phase::Decode).map(|a| self.step_entry(a)).collect();
        if decoding.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let batch = decoding.len() as u32;
        let plans = plan_steps(&decoding, self.step_batch, self.full_k);
        for plan in &plans {
            let mut run: SmallVec<[&mut Active; 8]> = active.iter_mut().filter(|a| plan.ids.contains(&a.q.id)).collect();
            let outcomes = match self.decode_step(sh, &mut run, plan, batch) {
                Ok(o) => o,
                // A program that failed fails the engine, and with it every active request.
                Err(Stop::Fatal(e)) => return Err(e),
                Err(Stop::Cancelled) => unreachable!("a client gone ends its own request"),
            };
            drop(run);
            for (id, r) in outcomes {
                let r = match r {
                    Ok(None) => continue,
                    Ok(Some(reason)) => Ok(reason),
                    Err(stop) => Err(stop),
                };
                let i = active.iter().position(|a| a.q.id == id).expect("an entry of the plan is active");
                self.finalize(sh, active.remove(i), r)?;
            }
        }
        let (entries, k) = plans.iter().map(|p| (p.entries() as u32, p.k)).max().unwrap_or_default();
        sh.tel.batch(t0, t0.elapsed(), batch, entries, k);
        Ok(())
    }

    /// One eager prefill pass; after the last one the request decodes ([`Self::prefilled`]).
    fn prefill_unit(&mut self, sh: &Shared, a: &mut Active) -> Result<(), Stop> {
        self.place(std::iter::once(&*a), false)?;
        let i = a.next_pass;
        let (start, len) = a.plan[i];
        let t = Instant::now();
        // With the drafter, each row pairs with the token after it: one id more.
        let end = start as usize + len as usize;
        let ids_end = if a.speculates { end + 1 } else { end };
        let ids: Vec<u8> = a.q.req.prompt[start as usize..ids_end].iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.control.ids, &ids)?;
        let lease = a.lease.as_mut().unwrap();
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
        a.next_pass += 1;
        let dur = t.elapsed();
        let us = dur.as_micros() as u64;
        a.tr.chunks.push(ChunkRecord { start, rows: len, dur_us: us });
        if sh.tel.enabled() {
            sh.tel.prefill_chunk.observe(us);
        }
        sh.tel.span(SpanKind::PrefillChunk, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [start, len as u64, i as u64, 0]);
        if a.next_pass == a.plan.len() {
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
    fn prefilled(&mut self, a: &mut Active) -> Result<(), Stop> {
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

    /// A decoding request as the step plan sees it.
    fn step_entry(&self, a: &Active) -> StepEntry {
        let host = a.sampler.site() == SamplerSite::Host;
        StepEntry {
            id: a.q.id,
            class: StepClass { host, screened: a.screened, speculates: a.speculates, room: self.room_to_speculate(a.ctl.position) },
            k: a.k_requested.min(self.k_max),
            drafts: a.drafts,
            left: Self::tokens_left(a),
        }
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
        // The control blocks name the windows; the host writes them only when a window changes.
        let mut reshaped = false;
        for (a, &k) in run.iter_mut().zip(&plan.drafts) {
            let shape = (plan.window() as u32, k as u32);
            reshaped |= (a.ctl.rows, a.ctl.k_drafts) != shape;
            (a.ctl.rows, a.ctl.k_drafts) = shape;
        }
        self.place(run.iter().map(|a| &**a), reshaped)?;
        let pre: Vec<SpkStepCtl> = run.iter().map(|a| a.ctl).collect();
        let t = Instant::now();
        let mut head = HeadMode::Full;
        if plan.class.screened {
            let every = self.cfg.head.audit_every;
            self.since_audit += 1;
            head = if every > 0 && self.since_audit >= every { HeadMode::Audit } else { HeadMode::Screen };
        }
        let shape = StepShape { entries: run.len() as u8, k: plan.k, head, part: StepPart::Whole, drafter: plan.drafter };
        let sampled = if plan.class.host { self.host_sampled(sh, run, &pre, shape)? } else { self.graph_sampled(sh, run, &pre, shape)? };
        let dur = t.elapsed();
        for (a, e) in run.iter_mut().zip(&sampled) {
            a.ctl = e.ctl;
            a.drafts = plan.drafter.drafts();
        }
        let mut out = Outcomes::new();
        for (b, (a, e)) in run.iter_mut().zip(sampled).enumerate() {
            let word =
                StepShapeWord { batch: batch as u8, graph_batch: plan.entries() as u8, k: plan.drafts[b], rows: plan.window() as u8, n_emit: 0, n_acc: 0 };
            match self.commit_step(sh, a, &pre[b], e, word, (t, dur)) {
                Err(Stop::Fatal(e)) => return Err(Stop::Fatal(e)),
                r => out.push((a.q.id, r)),
            }
        }
        Ok(out)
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
        let Sampled { ctl, host, screened, logprobs } = step;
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
        let ids: SmallVec<[TokenId; 4]> = ctl.emit_ids[..n_emit].iter().copied().collect();
        let first = a.emitted.is_empty();
        a.emitted.extend_from_slice(&ids);
        let k = shape.k;
        let candidates: u64 = if screened { ctl.cand_count[..=k as usize].iter().map(|&c| c as u64).sum() } else { 0 };
        a.tr.candidates += candidates;
        sh.tel.sampler_step(host);
        sh.tel.head_step(screened, candidates);
        let stopped = ctl.flags_out & CTL_STOP_HIT != 0;
        if first {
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
        sh.stat(|s| {
            s.steps += 1;
            s.step_time_total_s += dur.as_secs_f64();
        });
        // Telemetry: one decode-step record, exact per-request samples.
        a.tr.k_max = a.tr.k_max.max(k);
        a.tr.max_batch = a.tr.max_batch.max(shape.batch as u32);
        (shape.n_emit, shape.n_acc) = (n_emit as u8, ctl.n_acc.min(k as u32) as u8);
        let (d, acc) = mtp_observe(k, shape.n_acc);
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
    fn host_sampled(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], shape: StepShape) -> Result<Vec<Sampled>, Stop> {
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
    fn graph_sampled(&mut self, sh: &Shared, run: &mut [&mut Active], pre: &[SpkStepCtl], shape: StepShape) -> Result<Vec<Sampled>, Stop> {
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
    fn audit_disagrees(&mut self, sh: &Shared, a: &mut Active, row: usize, pre: &SpkStepCtl, ctl: &SpkStepCtl) -> Result<bool, Stop> {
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
    fn sample_on_host(&self, a: &mut Active, logits: LogitRows<'_>, first: Position) -> SmallVec<[TokenId; 4]> {
        let positions: SmallVec<[Position; 4]> = (0..logits.rows() as Position).map(|r| first + r).collect();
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
    fn verify(&mut self, sh: &Shared, mut ctls: Vec<SpkStepCtl>, tokens: &[TokenId], shape: StepShape) -> Result<Vec<SpkStepCtl>, Stop> {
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

    /// Finalizing → Done: releases the slot, folds the request into telemetry, sends the last
    /// event. A fatal stop fails the engine and is returned.
    fn finalize(&mut self, sh: &Shared, mut a: Active, result: Result<FinishReason, Stop>) -> Result<(), EngineError> {
        let (reason, outcome, fatal) = match result {
            Ok(r) => (Some(r), Outcome::Ok, None),
            Err(Stop::Cancelled) => (Some(FinishReason::Cancelled), Outcome::Cancelled, None),
            Err(Stop::Fatal(e)) => (None, Outcome::Faulted, Some(e)),
        };
        a.state(sh, RequestState::Finalizing);
        self.displace(a.q.id);
        if let Some(lease) = a.lease.take() {
            self.pool.release(lease, outcome);
        }
        sh.stat(|s| {
            s.active -= 1;
            s.generated_tokens += a.emitted.len() as u64;
        });
        self.publish_state(sh);
        match (reason, fatal) {
            (Some(reason), _) => {
                a.usage.completion_tokens = a.emitted.len() as u32;
                a.timings.decode = a.t_admit.elapsed().saturating_sub(a.timings.ttft);
                let finish = match reason {
                    FinishReason::Stop => "stop",
                    FinishReason::Length => "length",
                    FinishReason::Cancelled => "cancelled",
                };
                let rec = self.record(&a, finish);
                a.timings.mode = rec.mode;
                a.timings.mean_a = rec.mean_a;
                a.timings.itl = rec.itl_us;
                a.timings.cache = rec.cache;
                a.timings.max_batch = rec.max_batch;
                // The record, the state and the counts are final before the client sees the end of
                // the stream.
                sh.tel.finish_request(rec);
                let done = match reason {
                    FinishReason::Stop => DoneReason::Stop,
                    FinishReason::Length => DoneReason::Length,
                    FinishReason::Cancelled => DoneReason::Cancelled,
                };
                a.state(sh, RequestState::Done(done));
                sh.stat(|s| if reason == FinishReason::Cancelled { s.cancelled += 1 } else { s.completed += 1 });
                let _ = a.send(Event::Finished { reason, usage: a.usage, timings: a.timings });
                Ok(())
            }
            (None, Some(e)) => {
                sh.set_health(Health::Failed);
                sh.tel.finish_request(self.record(&a, "failed"));
                a.state(sh, RequestState::Done(DoneReason::Failed));
                sh.stat(|s| s.failed += 1);
                let _ = a.q.tx.blocking_send(Event::Failed(e.clone()));
                Err(e)
            }
            (None, None) => unreachable!(),
        }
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

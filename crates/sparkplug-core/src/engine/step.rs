//! The engine thread: admission, restore, prefill, the K = 0 step loop and finalisation
//! (ARCHITECTURE.md §7.2, §9.2), for up to `min(max_concurrency, slots)` active requests.
//!
//! Each engine tick advances every active request by one unit — one prefill pass, or one decode
//! step — in admission order: continuous batching with chunked prefill interleaved with decode
//! (ADR-003 revised). The decoding requests of a tick form one batch step ([`BatchPlan`]): its
//! size, graph batch and K (the MTP concurrency policy) are recorded per step. The reference
//! backend executes a batch as one B = 1 program per slot behind the same control addresses (the
//! slot's step control block and slot record are swapped in only when the resident slot changes,
//! so a lone request writes nothing between steps — the B = 1 fast path); the CUDA backend runs it
//! as one per-batch-size graph over `SpkBatchView` (M1–M2).
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use smallvec::SmallVec;

use super::batch::BatchPlan;
use super::fifo::{Next, Queued};
use super::prefill::passes_with;
use super::*;
use crate::arch::{BoundArch, ControlAddrs, HeadMode, Limits, PrefillRows, ProgramOutputs, ScratchMap, StepPart, StepShape};
use crate::backend::{Backend, MemClass, SpkSlotView, SpkStepCtl, CTL_NUMERIC_FAULT, CTL_STOP_HIT};
use crate::ids::{Position, SlotId, TokenId};
use crate::sampler::{verify_commit, GraphSampler, HostSampler, LogitRows, Sampler, SamplerSite};
use crate::state::{CheckpointKind, Outcome, SlotLease, StatePool};
use crate::telemetry::{mtp_observe, CacheOutcome, ChunkRecord, Mode, Quantiles, RequestRecord, SpanKind, StateGauges, StepShapeWord, MTP_POSITIONS};
use crate::weights::{Residency, WeightStore};

/// The largest K this engine runs (the drafter arrives in M2).
const SUPPORTED_K: u8 = 0;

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
    /// The request whose step control block and slot record are in control memory.
    resident: Option<RequestId>,
    /// `DeviceCaps::in_graph_stochastic` of the backend.
    stochastic_in_graph: bool,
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
    let _ = q.tx.try_send(Event::Finished { reason, usage: Usage::default(), timings: Timings::default() });
    sh.transition(q.id, RequestState::Done(DoneReason::Cancelled));
    sh.stat(|s| s.cancelled += 1);
}

fn fail_unrun(sh: &Shared, q: Queued, e: EngineError) {
    let _ = q.tx.try_send(Event::Failed(e));
    sh.transition(q.id, RequestState::Done(DoneReason::Failed));
    sh.stat(|s| s.failed += 1);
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
    plan: Vec<(Position, u32)>,
    next_pass: usize,
    base: u32,
    history: Vec<TokenId>,
    emitted: Vec<TokenId>,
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
        let ctl = backend.alloc(SpkStepCtl::BYTES as u64, MemClass::Control)?;
        let slot = backend.alloc(SpkSlotView::BYTES as u64, MemClass::Control)?;
        let ids = backend.alloc(cfg.max_prefill_rows as u64 * 4, MemClass::Scratch)?;
        let bitmap = backend.alloc(16, MemClass::Control)?;
        let control = ControlAddrs { ctl: ctl.dev, slot: slot.dev, ids: ids.dev, checkpoint_bitmap: bitmap.dev, checkpoint_out: pool.checkpoint_staging() };
        let spec = arch.spec().clone();
        let limits = Limits { max_prefill_rows: cfg.max_prefill_rows, max_step_rows: 1 + spec.max_k as u32, max_context: cfg.max_context };
        let mut scratch = ScratchMap { control, ..Default::default() };
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch)?);
        }
        let bound = arch.bind(weights.as_ref(), &scratch, weights.recipe())?;
        let outputs = bound.outputs();
        let cap = cfg.max_concurrency.min(pool.stats().slots).max(1) as usize;
        let stochastic_in_graph = backend.caps().in_graph_stochastic;
        Ok(Runner {
            capacity: cfg.max_context.min(spec.max_context) as Position,
            cap,
            lossy: cfg.is_lossy(),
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
            _weights: weights,
        })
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

    fn read_logits(&mut self) -> Result<Vec<f32>, Stop> {
        let mut b = vec![0u8; self.vocab * 4];
        self.backend.read(self.outputs.logits, &mut b)?;
        Ok(crate::numerics::f32_slice(&b))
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

    /// Admitted → Restoring → Prefilling: configures the control block and the sampler, leases a
    /// slot and restores the longest cached prefix. Prefill runs in later ticks.
    fn admit(&mut self, sh: &Shared, q: Queued) -> (Active, Result<(), Stop>) {
        let t_admit = Instant::now();
        // The device samples in the graph when it can; a backend whose K14 is greedy-only hands
        // temperature > 0 to the host sampler (same algorithm, from the full logits).
        let in_graph =
            q.req.logprobs.is_none() && GraphSampler.supports(&q.req.sampling, None) && (self.stochastic_in_graph || q.req.sampling.temperature == 0.0);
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
            lease: None,
            slot: 0,
            view: SpkSlotView::default(),
            ctl,
            phase: Phase::Prefill,
            plan: vec![],
            next_pass: 0,
            base: 0,
            history: vec![],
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
        // The tail recompute `[restore point, prompt end)`; the pool bounds the checkpoints per pass.
        a.plan = passes_with(restored, l, self.cfg.max_prefill_rows, |start, max| self.pool.prefill_pass_rows(&lease, start, max));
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

    /// One engine tick: one unit of work for every active request; finished ones are finalized.
    fn tick(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        let decoding: SmallVec<[SlotId; 16]> = active.iter().filter(|a| a.phase == Phase::Decode).map(|a| a.slot).collect();
        let k_req = active.iter().filter(|a| a.phase == Phase::Decode).map(|a| a.k_requested).max().unwrap_or(0);
        let plan = BatchPlan::new(&decoding, k_req, SUPPORTED_K);
        let t0 = Instant::now();
        let mut i = 0;
        while i < active.len() {
            let r = match active[i].phase {
                Phase::Prefill => self.prefill_unit(sh, &mut active[i]),
                Phase::Decode => self.decode_step(sh, &mut active[i], &plan),
            };
            match r {
                Ok(None) => i += 1,
                Ok(Some(reason)) => self.finalize(sh, active.remove(i), Ok(reason))?,
                Err(stop) => self.finalize(sh, active.remove(i), Err(stop))?,
            }
        }
        sh.tel.batch(t0, t0.elapsed(), plan.batch_size(), plan.graph_batch, plan.k);
        Ok(())
    }

    /// One eager prefill pass; after the last one, the first token.
    fn prefill_unit(&mut self, sh: &Shared, a: &mut Active) -> Result<Option<FinishReason>, Stop> {
        a.check(sh)?;
        self.ensure_resident(a)?;
        let i = a.next_pass;
        let (start, len) = a.plan[i];
        let t = Instant::now();
        let entries = self.ring_entries;
        let ids: Vec<u8> = a.q.req.prompt[start as usize..start as usize + len as usize].iter().flat_map(|t| t.to_le_bytes()).collect();
        self.backend.write(self.control.ids, &ids)?;
        let lease = a.lease.as_mut().unwrap();
        let bitmap = self.pool.wanted_checkpoints(lease, start, len);
        self.backend.write(self.control.checkpoint_bitmap, &bitmap.0.to_le_bytes())?;
        let ring_out = (a.base + 1) % entries;
        let rows = PrefillRows { start, len, want_logits: i + 1 == a.plan.len(), checkpoints: bitmap, ring_in: a.base, ring_out };
        self.bound.emit_prefill(rows, self.backend.as_mut())?;
        self.backend.sync()?;
        self.pool.absorb_checkpoints(lease, &bitmap.positions(start), self.backend.as_mut())?;
        self.pool.commit(lease, &a.q.req.prompt[start as usize..(start + len as Position) as usize], start + len as Position);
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
        if a.next_pass < a.plan.len() {
            return Ok(None);
        }
        a.timings.prefill = a.t_admit.elapsed();
        self.first_token(sh, a)
    }

    /// The first token: the last prompt row as row 0 of a K = 0 step at position L − 1.
    fn first_token(&mut self, sh: &Shared, a: &mut Active) -> Result<Option<FinishReason>, Stop> {
        let l = a.q.req.prompt.len() as Position;
        let entries = self.ring_entries;
        a.ctl.position = l - 1;
        a.ctl.context_len = l - 1;
        a.ctl.ring_base = (a.base + entries - 1) % entries;
        a.ctl.window_ids[0] = a.q.req.prompt[l as usize - 1];
        self.write_ctl(&a.ctl)?;
        let t = Instant::now();
        let logprobs = self.sample(sh, &mut *a.sampler, a.q.req.logprobs, false, &a.q.req.prompt)?;
        a.ctl = self.read_ctl()?;
        if a.ctl.flags_out & CTL_NUMERIC_FAULT != 0 {
            return Err(Stop::Fatal(EngineError::Device("non-finite logits".into())));
        }
        sh.tel.span(SpanKind::FirstToken, a.mode(self.lossy), a.q.id.0, a.slot, t, t.elapsed(), [l - 1, 0, 0, 0]);
        a.timings.ttft = a.t_admit.elapsed() + a.timings.queue_wait;
        a.send(Event::Started { prompt_tokens: l as u32, cached_tokens: a.usage.cached_tokens, queue_wait: a.timings.queue_wait })?;
        let first = a.ctl.emit_ids[0];
        a.emitted.push(first);
        a.emit(sh, SmallVec::from_slice(&[first]), logprobs)?;
        if a.ctl.flags_out & CTL_STOP_HIT != 0 {
            return Ok(Some(FinishReason::Stop));
        }
        a.state(sh, RequestState::Decoding);
        a.history = a.q.req.prompt.clone();
        a.history.push(first);
        a.phase = Phase::Decode;
        Ok(self.budget_left(a))
    }

    fn budget_left(&self, a: &Active) -> Option<FinishReason> {
        if a.emitted.len() >= a.q.req.max_new_tokens as usize || a.ctl.position >= self.capacity {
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
        self.ensure_resident(a)?;
        let (input, position) = (a.ctl.window_ids[0], a.ctl.position);
        let t = Instant::now();
        let logprobs = self.sample(sh, &mut *a.sampler, a.q.req.logprobs, true, &a.history)?;
        let ctl = self.read_ctl()?;
        let dur = t.elapsed();
        a.ctl = ctl;
        if ctl.flags_out & CTL_NUMERIC_FAULT != 0 {
            return Err(Stop::Fatal(EngineError::Device("non-finite logits".into())));
        }
        a.timings.steps += 1;
        let lease = a.lease.as_mut().unwrap();
        self.pool.commit(lease, &[input], ctl.context_len);
        if ctl.context_len % 64 == 0 {
            self.pool.store_checkpoint(lease, ctl.context_len, CheckpointKind::Tail, ctl.ring_base as u8, self.backend.as_mut())?;
        }
        let ids: SmallVec<[TokenId; 4]> = ctl.emit_ids[..ctl.n_emit as usize].iter().copied().collect();
        a.emitted.extend_from_slice(&ids);
        a.history.extend_from_slice(&ids);
        sh.stat(|s| {
            s.steps += 1;
            s.step_time_total_s += dur.as_secs_f64();
        });
        // Telemetry: one decode-step record, exact per-request samples.
        let (b, k) = (plan.batch_size().max(1), plan.k);
        a.tr.k_max = a.tr.k_max.max(k);
        a.tr.max_batch = a.tr.max_batch.max(b);
        let rows = ctl.rows.clamp(1, 8);
        let candidates: u64 = ctl.cand_count[..rows as usize].iter().map(|&c| c as u64).sum();
        let n_acc = ctl.n_acc.min(k as u32) as u8;
        let shape = StepShapeWord { batch: b as u8, graph_batch: plan.graph_batch as u8, k, rows: rows as u8, n_emit: ctl.n_emit as u8, n_acc };
        let (d, acc) = mtp_observe(k, n_acc);
        for p in 0..MTP_POSITIONS {
            a.tr.drafted[p] += d[p];
            a.tr.accepted[p] += acc[p];
        }
        a.tr.committed += 1 + n_acc as u64;
        a.tr.candidates += candidates;
        a.tr.step_us.push(dur.as_micros() as u64);
        sh.tel.step(a.mode(self.lossy), a.q.id.0, a.slot, t, dur, position, shape, candidates);
        a.emit(sh, ids, logprobs)?;
        if ctl.flags_out & CTL_STOP_HIT != 0 {
            return Ok(Some(FinishReason::Stop));
        }
        Ok(self.budget_left(a))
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
        if self.resident == Some(a.q.id) {
            self.resident = None;
        }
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
                // The record reaches the flight recorder before the client sees the end of the stream.
                sh.tel.finish_request(rec);
                let _ = a.send(Event::Finished { reason, usage: a.usage, timings: a.timings });
                let done = match reason {
                    FinishReason::Stop => DoneReason::Stop,
                    FinishReason::Length => DoneReason::Length,
                    FinishReason::Cancelled => DoneReason::Cancelled,
                };
                a.state(sh, RequestState::Done(done));
                sh.stat(|s| if reason == FinishReason::Cancelled { s.cancelled += 1 } else { s.completed += 1 });
                Ok(())
            }
            (None, Some(e)) => {
                sh.set_health(Health::Failed);
                sh.tel.finish_request(self.record(&a, "failed"));
                let _ = a.q.tx.blocking_send(Event::Failed(e.clone()));
                a.state(sh, RequestState::Done(DoneReason::Failed));
                sh.stat(|s| s.failed += 1);
                Err(e)
            }
            (None, None) => unreachable!(),
        }
    }

    /// Runs the head and samples one row: in "graph" (K14) or on the host. `step` selects a full
    /// decode step; otherwise the logits of the last prefill row are sampled.
    fn sample(
        &mut self,
        sh: &Shared,
        sampler: &mut dyn Sampler,
        want: Option<u8>,
        step: bool,
        history: &[TokenId],
    ) -> Result<Option<Vec<TokenLogprobs>>, Stop> {
        let host = sampler.site() == SamplerSite::Host;
        if step {
            let part = if host { StepPart::TargetOnly } else { StepPart::Whole };
            self.bound.emit_step(StepShape { k: 0, head: HeadMode::Full, part }, self.backend.as_mut())?;
        } else if !host {
            self.bound.emit_sample(self.backend.as_mut())?;
        }
        self.backend.sync()?;
        if !host {
            return Ok(None);
        }
        sh.stat(|s| s.host_sampler_steps += 1);
        let logits = self.read_logits()?;
        let mut ctl = self.read_ctl()?;
        let pos = ctl.position + 1;
        let s = sampler.sample(LogitRows { data: &logits, vocab: self.vocab }, &[pos], history);
        let tok = s[0].token;
        verify_commit(&mut ctl, &[tok], self.ring_entries);
        self.write_ctl(&ctl)?;
        Ok(want.map(|n| vec![top_logprobs(&logits, tok, n as usize)]))
    }
}

/// Log-probabilities of the model distribution (log-softmax of the raw logits).
fn top_logprobs(logits: &[f32], token: TokenId, n: usize) -> TokenLogprobs {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lz = (logits.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>()).ln() as f32 + m;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    TokenLogprobs { token, logprob: logits[token as usize] - lz, top: idx.iter().take(n).map(|&i| (i as TokenId, logits[i] - lz)).collect() }
}

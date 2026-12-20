//! The engine thread: admission, restore, prefill, the K = 0 step loop and finalisation
//! (ARCHITECTURE.md §7.2, §9.2).
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use smallvec::SmallVec;

use super::fifo::{Next, Queued};
use super::prefill::passes;
use super::*;
use crate::arch::{BoundArch, ControlAddrs, HeadMode, Limits, PrefillRows, ProgramOutputs, ScratchMap, StepPart, StepShape};
use crate::backend::{Backend, MemClass, SpkStepCtl, CTL_NUMERIC_FAULT, CTL_STOP_HIT};
use crate::ids::{Position, TokenId};
use crate::sampler::{verify_commit, GraphSampler, HostSampler, LogitRows, Sampler, SamplerSite};
use crate::state::{CheckpointKind, Outcome, SlotLease, StatePool};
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
    loop {
        let q = match sh.fifo.pop() {
            Next::Stop => break,
            Next::Request(q) => *q,
        };
        if q.cancelled() {
            finish_unrun(&sh, q, FinishReason::Cancelled);
            continue;
        }
        if sh.health() == Health::Ready {
            sh.set_health(Health::Busy);
        }
        let fatal = runner.run(&sh, q).err();
        if let Some(e) = fatal {
            sh.set_health(Health::Failed);
            for q in sh.fifo.close() {
                fail_unrun(&sh, q, e.clone());
            }
            break;
        }
        if sh.health() == Health::Busy {
            sh.set_health(Health::Ready);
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

struct Active<'a> {
    sh: &'a Shared,
    q: Queued,
    sampler: Box<dyn Sampler>,
    lease: Option<SlotLease>,
    emitted: Vec<TokenId>,
    usage: Usage,
    timings: Timings,
    t_admit: Instant,
}

impl Active<'_> {
    fn interrupted(&self) -> bool {
        if self.q.cancelled() {
            return true;
        }
        if self.sh.stopping.load(Ordering::SeqCst) {
            if let Some(d) = *self.sh.deadline.lock().unwrap() {
                return Instant::now() >= d;
            }
        }
        false
    }
    fn check(&self) -> Result<(), Stop> {
        if self.interrupted() {
            Err(Stop::Cancelled)
        } else {
            Ok(())
        }
    }
    /// Sends an event; a closed stream means the client is gone, which cancels the request.
    fn send(&self, e: Event) -> Result<(), Stop> {
        self.q.tx.blocking_send(e).map_err(|_| Stop::Cancelled)
    }
    fn state(&self, s: RequestState) {
        self.sh.transition(self.q.id, s);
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
        let slot = backend.alloc(crate::backend::SpkSlotView::BYTES as u64, MemClass::Control)?;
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
        Ok(Runner {
            capacity: cfg.max_context.min(spec.max_context) as Position,
            cfg,
            backend,
            pool,
            bound,
            control,
            outputs,
            vocab: spec.vocab_size as usize,
            eos: spec.eos,
            ring_entries: geom.ring_entries as u32,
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

    fn run(&mut self, sh: &Shared, q: Queued) -> Result<(), EngineError> {
        let t_admit = Instant::now();
        let sampler: Box<dyn Sampler> =
            if q.req.logprobs.is_none() && GraphSampler.supports(&q.req.sampling, None) { Box::new(GraphSampler) } else { Box::new(HostSampler::default()) };
        let mut a = Active {
            sh,
            sampler,
            lease: None,
            emitted: vec![],
            usage: Usage { prompt_tokens: q.req.prompt.len() as u32, ..Default::default() },
            timings: Timings { queue_wait: t_admit - q.enqueued, ..Default::default() },
            q,
            t_admit,
        };
        a.state(RequestState::Admitted);
        sh.stat(|s| {
            s.admitted += 1;
            s.active += 1;
            s.max_active = s.max_active.max(s.active);
        });
        let result = self.drive(&mut a);
        let (reason, outcome, fatal) = match result {
            Ok(r) => (Some(r), Outcome::Ok, None),
            Err(Stop::Cancelled) => (Some(FinishReason::Cancelled), Outcome::Cancelled, None),
            Err(Stop::Fatal(e)) => (None, Outcome::Faulted, Some(e)),
        };
        a.state(RequestState::Finalizing);
        if let Some(lease) = a.lease.take() {
            self.pool.release(lease, outcome);
        }
        sh.stat(|s| {
            s.active -= 1;
            s.generated_tokens += a.emitted.len() as u64;
        });
        match (reason, fatal) {
            (Some(reason), _) => {
                a.usage.completion_tokens = a.emitted.len() as u32;
                a.timings.decode = t_admit.elapsed().saturating_sub(a.timings.ttft);
                let _ = a.send(Event::Finished { reason, usage: a.usage, timings: a.timings });
                let done = match reason {
                    FinishReason::Stop => DoneReason::Stop,
                    FinishReason::Length => DoneReason::Length,
                    FinishReason::Cancelled => DoneReason::Cancelled,
                };
                a.state(RequestState::Done(done));
                sh.stat(|s| if reason == FinishReason::Cancelled { s.cancelled += 1 } else { s.completed += 1 });
                Ok(())
            }
            (None, Some(e)) => {
                let _ = a.q.tx.blocking_send(Event::Failed(e.clone()));
                a.state(RequestState::Done(DoneReason::Failed));
                sh.stat(|s| s.failed += 1);
                Err(e)
            }
            (None, None) => unreachable!(),
        }
    }

    fn drive(&mut self, a: &mut Active<'_>) -> Result<FinishReason, Stop> {
        let req = a.q.req.clone();
        // Admitted: configure the control block and the sampler.
        let mut ctl = SpkStepCtl { k_drafts: 0, rows: 1, ..Default::default() };
        a.sampler.configure(&req.sampling, &mut ctl);
        let mut stops: Vec<TokenId> = req.stop_token_ids.to_vec();
        if !stops.contains(&self.eos) {
            stops.push(self.eos);
        }
        stops.truncate(16);
        ctl.n_stop_ids = stops.len() as u32;
        ctl.stop_ids[..stops.len()].copy_from_slice(&stops);
        a.check()?;

        // Restoring.
        a.state(RequestState::Restoring);
        let lease = self.pool.acquire(&req.prompt, req.cache, self.backend.as_mut())?;
        let view = self.pool.slot_view(&lease);
        self.backend.write(self.control.slot, &view.to_bytes())?;
        let restored = lease.restored_to;
        let mut base = lease.ring_base;
        a.lease = Some(lease);
        a.usage.cached_tokens = restored as u32;
        a.sh.stat(|s| {
            s.prompt_tokens += req.prompt.len() as u64;
            s.cached_tokens += restored;
        });
        a.check()?;

        // Prefilling.
        a.state(RequestState::Prefilling);
        let l = req.prompt.len() as Position;
        let plan = passes(restored, l, self.cfg.max_prefill_rows);
        let entries = self.ring_entries;
        for (i, &(start, len)) in plan.iter().enumerate() {
            let ids: Vec<u8> = req.prompt[start as usize..start as usize + len as usize].iter().flat_map(|t| t.to_le_bytes()).collect();
            self.backend.write(self.control.ids, &ids)?;
            let lease = a.lease.as_mut().unwrap();
            let bitmap = self.pool.wanted_checkpoints(lease, start, len);
            self.backend.write(self.control.checkpoint_bitmap, &bitmap.0.to_le_bytes())?;
            let ring_out = (base + 1) % entries;
            let rows = PrefillRows { start, len, want_logits: i + 1 == plan.len(), checkpoints: bitmap, ring_in: base, ring_out };
            self.bound.emit_prefill(rows, self.backend.as_mut())?;
            self.backend.sync()?;
            self.pool.absorb_checkpoints(lease, &bitmap.positions(start), self.backend.as_mut())?;
            self.pool.commit(lease, &req.prompt[start as usize..(start + len as Position) as usize], start + len as Position);
            a.sh.stat(|s| s.prefill_passes += 1);
            base = ring_out;
            if i + 1 < plan.len() {
                a.check()?;
            }
        }
        a.timings.prefill = a.t_admit.elapsed();

        // The first token: the last prompt row as row 0 of a K = 0 step at position L − 1.
        ctl.position = l - 1;
        ctl.context_len = l - 1;
        ctl.ring_base = (base + entries - 1) % entries;
        ctl.window_ids[0] = req.prompt[l as usize - 1];
        self.write_ctl(&ctl)?;
        let logprobs = self.sample(a, false, &req.prompt)?;
        let ctl = self.read_ctl()?;
        if ctl.flags_out & CTL_NUMERIC_FAULT != 0 {
            return Err(Stop::Fatal(EngineError::Device("non-finite logits".into())));
        }
        a.timings.ttft = a.t_admit.elapsed() + a.timings.queue_wait;
        a.send(Event::Started { prompt_tokens: l as u32, cached_tokens: restored as u32, queue_wait: a.timings.queue_wait })?;
        let first = ctl.emit_ids[0];
        a.emitted.push(first);
        a.send(Event::Tokens { ids: SmallVec::from_slice(&[first]), logprobs })?;
        if ctl.flags_out & CTL_STOP_HIT != 0 {
            return Ok(FinishReason::Stop);
        }

        // Decoding.
        a.state(RequestState::Decoding);
        let mut history = req.prompt.clone();
        history.push(first);
        loop {
            if a.emitted.len() >= req.max_new_tokens as usize {
                return Ok(FinishReason::Length);
            }
            let ctl = self.read_ctl()?;
            if ctl.position >= self.capacity {
                return Ok(FinishReason::Length);
            }
            a.check()?;
            let input = ctl.window_ids[0];
            let t = Instant::now();
            let logprobs = self.sample(a, true, &history)?;
            let ctl = self.read_ctl()?;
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
            history.extend_from_slice(&ids);
            a.sh.stat(|s| {
                s.steps += 1;
                s.step_time_total_s += t.elapsed().as_secs_f64();
            });
            a.send(Event::Tokens { ids, logprobs })?;
            if ctl.flags_out & CTL_STOP_HIT != 0 {
                return Ok(FinishReason::Stop);
            }
        }
    }

    /// Runs the head and samples one row: in "graph" (K14) or on the host. `step` selects a full
    /// decode step; otherwise the logits of the last prefill row are sampled.
    fn sample(&mut self, a: &mut Active<'_>, step: bool, history: &[TokenId]) -> Result<Option<Vec<TokenLogprobs>>, Stop> {
        let host = a.sampler.site() == SamplerSite::Host;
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
        a.sh.stat(|s| s.host_sampler_steps += 1);
        let logits = self.read_logits()?;
        let mut ctl = self.read_ctl()?;
        let pos = ctl.position + 1;
        let s = a.sampler.sample(LogitRows { data: &logits, vocab: self.vocab }, &[pos], history);
        let tok = s[0].token;
        verify_commit(&mut ctl, &[tok], self.ring_entries);
        self.write_ctl(&ctl)?;
        Ok(a.q.req.logprobs.map(|n| vec![top_logprobs(&logits, tok, n as usize)]))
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

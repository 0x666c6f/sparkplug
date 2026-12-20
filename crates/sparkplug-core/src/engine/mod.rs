//! The engine: token prompt in, token events out (seam S1, ARCHITECTURE.md §3.1, §7).
//!
//! One OS thread owns the backend, the state pool and the bound architecture; the bounded FIFO
//! queue is its command channel. There is no scheduler and no lock around the model.
mod fifo;
mod metrics;
mod prefill;
pub mod request;
mod step;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub use metrics::{EngineStats, TransitionLog};
pub use request::*;

use crate::arch::ModelArch;
use crate::backend::Backend;
use crate::error::{EngineError, Rejected};
use crate::ids::{ArchId, RecipeId, RequestId};
use crate::state::StatePool;
use crate::weights::WeightStore;
use fifo::{Fifo, Queued};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precapture {
    #[default]
    Default,
    All,
    None,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouterConfig {
    pub min_k: u32,
    pub cum_mass: f32,
    pub unpruned_blocks: Vec<u16>,
    pub pruning: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        RouterConfig { min_k: 6, cum_mass: 0.90, unpruned_blocks: vec![27], pruning: true }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadConfig {
    pub margin: f32,
    pub cap: u32,
    pub audit_every: u32,
    pub screen: bool,
}

impl Default for HeadConfig {
    fn default() -> Self {
        HeadConfig { margin: 10.0, cap: 512, audit_every: 0, screen: true }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheConfig {
    pub slots: u32,
    pub checkpoint_budget: u64,
    pub anchor_interval: u32,
    pub turn_keep: u32,
    pub fork_threshold: f32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig { slots: 4, checkpoint_budget: 4 << 30, anchor_interval: 4096, turn_keep: 8, fork_threshold: 0.5 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    pub max_context: u32,
    pub default_k: u8,
    pub queue_capacity: usize,
    pub max_prefill_rows: u32,
    pub precapture: Precapture,
    pub router: RouterConfig,
    pub head: HeadConfig,
    pub cache: CacheConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            max_context: 131_072,
            default_k: 2,
            queue_capacity: 8,
            max_prefill_rows: 8_192,
            precapture: Precapture::Default,
            router: RouterConfig::default(),
            head: HeadConfig::default(),
            cache: CacheConfig::default(),
        }
    }
}

/// The four adapters an engine is wired from.
pub struct EngineParts {
    pub arch: Arc<dyn ModelArch>,
    pub weights: Arc<dyn WeightStore>,
    pub backend: Box<dyn Backend>,
    pub pool: Box<dyn StatePool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub arch: ArchId,
    pub recipe: RecipeId,
    pub vocab_size: u32,
    pub max_context: u32,
    pub bos: u32,
    pub eos: u32,
    pub backend: String,
}

/// Engine lifecycle (ARCHITECTURE.md §7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    Starting,
    Ready,
    Busy,
    Draining,
    Stopped,
    Failed,
}

impl Health {
    fn code(self) -> u8 {
        self as u8
    }
    fn from_code(c: u8) -> Health {
        [Health::Starting, Health::Ready, Health::Busy, Health::Draining, Health::Stopped, Health::Failed][c as usize]
    }
}

pub(crate) struct Shared {
    pub fifo: Fifo,
    pub health: std::sync::atomic::AtomicU8,
    pub stats: Mutex<EngineStats>,
    pub log: Mutex<TransitionLog>,
    pub next_id: AtomicU64,
    /// Set by `shutdown`: the deadline after which the active request is cancelled.
    pub deadline: Mutex<Option<Instant>>,
    pub stopping: AtomicBool,
}

impl Shared {
    pub fn set_health(&self, h: Health) {
        self.health.store(h.code(), Ordering::SeqCst);
    }
    pub fn health(&self) -> Health {
        Health::from_code(self.health.load(Ordering::SeqCst))
    }
    pub fn transition(&self, id: RequestId, s: RequestState) {
        self.log.lock().unwrap().push(id, s);
    }
    pub fn stat(&self, f: impl FnOnce(&mut EngineStats)) {
        f(&mut self.stats.lock().unwrap());
    }
}

pub struct Engine {
    shared: Arc<Shared>,
    info: ModelInfo,
    cfg: EngineConfig,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Engine {
    /// Wires the engine from its adapters and starts the engine thread. Returns once the
    /// architecture is bound and the engine is `Ready`, or with the start-up error.
    pub fn open(cfg: EngineConfig, parts: EngineParts) -> Result<Engine, EngineError> {
        if cfg.max_context < 64 || cfg.max_context > 524_288 || cfg.max_context % 64 != 0 {
            return Err(EngineError::Config("max_context must be a multiple of 64 in [64, 524288]".into()));
        }
        if cfg.queue_capacity == 0 || cfg.max_prefill_rows == 0 || cfg.max_prefill_rows > 8192 {
            return Err(EngineError::Config("queue_capacity ≥ 1 and max_prefill_rows in 1..=8192".into()));
        }
        if parts.weights.arch_id() != parts.arch.id() {
            return Err(EngineError::Config(format!("artifact is for {}, architecture is {}", parts.weights.arch_id().name(), parts.arch.id().name())));
        }
        let spec = parts.arch.spec().clone();
        let info = ModelInfo {
            name: spec.name.to_string(),
            arch: parts.arch.id(),
            recipe: parts.weights.recipe(),
            vocab_size: spec.vocab_size,
            max_context: cfg.max_context.min(spec.max_context),
            bos: spec.bos,
            eos: spec.eos,
            backend: parts.backend.caps().name.clone(),
        };
        let shared = Arc::new(Shared {
            fifo: Fifo::new(cfg.queue_capacity),
            health: std::sync::atomic::AtomicU8::new(Health::Starting.code()),
            stats: Mutex::new(EngineStats::default()),
            log: Mutex::new(TransitionLog::default()),
            next_id: AtomicU64::new(1),
            deadline: Mutex::new(None),
            stopping: AtomicBool::new(false),
        });
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let sh = shared.clone();
        let c = cfg.clone();
        let thread = std::thread::Builder::new()
            .name("sparkplug-engine".into())
            .spawn(move || step::engine_thread(c, parts, sh, ready_tx))
            .map_err(|e| EngineError::Config(format!("cannot spawn the engine thread: {e}")))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Engine { shared, info, cfg, thread: Mutex::new(Some(thread)) }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(e)
            }
            Err(_) => {
                let _ = thread.join();
                Err(EngineError::Stopped)
            }
        }
    }

    /// Enqueues a request; fails immediately if the queue is full or the engine is not accepting.
    pub fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        match self.health() {
            Health::Ready | Health::Busy => {}
            _ => return Err(Rejected::NotAccepting),
        }
        if req.prompt.is_empty() {
            return Err(Rejected::Invalid("empty prompt".into()));
        }
        if req.max_new_tokens == 0 {
            return Err(Rejected::Invalid("max_new_tokens must be at least 1".into()));
        }
        if let Some(&bad) = req.prompt.iter().find(|&&t| t >= self.info.vocab_size) {
            return Err(Rejected::Invalid(format!("token id {bad} outside the vocabulary")));
        }
        req.sampling.validate().map_err(Rejected::Invalid)?;
        if req.prompt.len() as u64 + 1 > self.info.max_context as u64 {
            return Err(Rejected::TooLong { prompt: req.prompt.len(), max_context: self.info.max_context });
        }
        let id = RequestId(self.shared.next_id.fetch_add(1, Ordering::SeqCst));
        let (tx, rx) = tokio::sync::mpsc::channel(4096);
        let cancel = Arc::new(AtomicBool::new(false));
        let q = Queued { id, req, tx, cancel: cancel.clone(), enqueued: Instant::now() };
        self.shared.stat(|s| s.submitted += 1);
        match self.shared.fifo.push(q, |q| self.shared.transition(q.id, RequestState::Queued)) {
            Ok(cancelled) => {
                for c in cancelled {
                    step::finish_unrun(&self.shared, c, FinishReason::Cancelled);
                }
                Ok(Generation { id, events: rx, cancel })
            }
            Err(e) => {
                let (r, _) = *e;
                if r == Rejected::QueueFull {
                    self.shared.stat(|s| s.rejected_queue_full += 1);
                }
                Err(r)
            }
        }
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    pub fn health(&self) -> Health {
        self.shared.health()
    }

    pub fn stats(&self) -> EngineStats {
        let mut s = self.shared.stats.lock().unwrap().clone();
        s.queued = self.shared.fifo.len() as u32;
        s
    }

    /// The state transitions recorded for a request.
    pub fn request_log(&self, id: RequestId) -> Vec<RequestState> {
        self.shared.log.lock().unwrap().of(id)
    }

    /// Stops admitting, lets the active request finish until `deadline`, then cancels it; queued
    /// requests are cancelled. Returns once the engine thread has stopped.
    pub fn shutdown(self, deadline: Duration) -> Result<(), EngineError> {
        self.stop(deadline)
    }

    fn stop(&self, deadline: Duration) -> Result<(), EngineError> {
        if self.health() != Health::Failed {
            self.shared.set_health(Health::Draining);
        }
        *self.shared.deadline.lock().unwrap() = Some(Instant::now() + deadline);
        self.shared.stopping.store(true, Ordering::SeqCst);
        for q in self.shared.fifo.close() {
            step::finish_unrun(&self.shared, q, FinishReason::Cancelled);
        }
        if let Some(t) = self.thread.lock().unwrap().take() {
            t.join().map_err(|_| EngineError::Stopped)?;
        }
        if self.health() != Health::Failed {
            self.shared.set_health(Health::Stopped);
        }
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stop(Duration::ZERO);
    }
}

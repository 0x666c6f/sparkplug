//! A tiny-fixture engine rig for tests at seam S1: the real artifact, `MemStore`, the reference
//! backend and the host state pool, with the backend and pool shared so a test can observe them.
#![allow(dead_code)]
use std::sync::{Arc, OnceLock};

use sparkplug_core::backend::{Backend, KernelCall};
use sparkplug_core::engine::{emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::testing::{CallFilter, Gate, InterposedBackend, SharedBackend, SharedPool};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_format::{MemStore, Tekken};
use sparkplug_models::arch_from_store;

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

pub struct RigOptions {
    pub recipe: RecipeId,
    pub max_prefill_rows: u32,
    pub slots: u32,
    /// `EngineConfig::max_concurrency`; `None` keeps the default (8, clamped to `slots`).
    pub max_concurrency: Option<u32>,
    /// `EngineConfig::telemetry.enabled` (default on).
    pub telemetry: bool,
    pub pause_on: Option<CallFilter>,
    pub fail_on: Option<CallFilter>,
    /// The prefix cache: `PoolConfig::checkpoint_budget` (bytes), `turn_keep`, and the pool's
    /// anchor spacing and in-place/fork threshold.
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
    pub anchor_interval: u32,
    pub fork_threshold: f32,
}

impl Default for RigOptions {
    fn default() -> Self {
        RigOptions {
            recipe: RecipeId::W25_INT4_MXFP8,
            max_prefill_rows: 8_192,
            slots: 1,
            max_concurrency: None,
            telemetry: true,
            pause_on: None,
            fail_on: None,
            checkpoint_budget: 64 << 20,
            turn_keep: 8,
            anchor_interval: 4_096,
            fork_threshold: 0.5,
        }
    }
}

pub struct Rig {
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
    let store = Arc::new(MemStore::from_bytes(artifact(o.recipe)).unwrap());
    let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
    let arch = arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let geom = arch.state_geometry();
    let mut shared = SharedBackend::new();
    let pool_cfg = PoolConfig { slots: o.slots, capacity_tokens: 1024, checkpoint_budget: o.checkpoint_budget, turn_keep: o.turn_keep };
    let pool = SharedPool::new(HostStatePool::new(geom, pool_cfg, &mut shared).unwrap().with_policy(o.anchor_interval, o.fork_threshold));
    let mut ib = InterposedBackend::new(shared.clone());
    if let Some(f) = o.pause_on {
        ib = ib.pause_on(f);
    }
    if let Some(f) = o.fail_on {
        ib = ib.fail_on(f);
    }
    let gate = ib.gate.clone();
    let backend: Box<dyn Backend> = Box::new(ib);
    let mut cfg = EngineConfig { max_context: 1024, max_prefill_rows: o.max_prefill_rows, queue_capacity: 8, ..Default::default() };
    if let Some(c) = o.max_concurrency {
        cfg.max_concurrency = c;
    }
    cfg.telemetry.enabled = o.telemetry;
    let parts = EngineParts { arch, weights: store, backend, pool: Box::new(pool.clone()) };
    let engine = Engine::open(cfg, parts).unwrap();
    Rig { engine, backend: shared, pool, gate, tokenizer, recurrent_bytes: geom.recurrent_bytes }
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

/// A filter matching the first launch of each prefill pass (K01 reading the prefill id buffer).
pub fn prefill_start() -> CallFilter {
    Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids != 0))
}

/// A filter matching the first launch of each decode step (K01 reading the step control block).
pub fn decode_start() -> CallFilter {
    Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids == 0))
}

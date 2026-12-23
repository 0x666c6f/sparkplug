//! Tiny-fixture engine rigs for the GPU tests: the real artifact, `MemStore`, the host state
//! pool, and one of three backends — the reference (the oracle), the CUDA backend, or the shadow
//! backend that runs both on the same memory and compares every launch.
#![allow(dead_code)]
use std::sync::{Arc, OnceLock};

use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::Backend;
use sparkplug_core::engine::{emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_cuda::shadow::{ParityHandle, ShadowBackend};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_models::arch_with_window;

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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Which {
    Reference,
    Cuda,
    Shadow,
}

pub struct Rig {
    pub engine: Engine,
    pub tokenizer: Tekken,
    /// The parity report of a shadow rig.
    pub parity: Option<ParityHandle>,
}

pub fn rig(which: Which, recipe: RecipeId, max_prefill_rows: u32) -> Rig {
    let mut parity = None;
    let backend: Box<dyn Backend> = match which {
        Which::Reference => Box::new(ReferenceBackend::new()),
        Which::Cuda => Box::new(CudaBackend::new().expect("CUDA backend")),
        Which::Shadow => {
            let (b, h) = ShadowBackend::new().expect("shadow backend");
            parity = Some(h);
            Box::new(b)
        }
    };
    Rig { parity, ..rig_on(backend, recipe, max_prefill_rows) }
}

/// The rig over a backend the test built (an interposed one, say).
pub fn rig_on(backend: Box<dyn Backend>, recipe: RecipeId, max_prefill_rows: u32) -> Rig {
    rig_cfg(backend, recipe, EngineConfig { max_prefill_rows, ..Default::default() })
}

/// The rig with the engine configured by `cfg` (its context length and queue are the rig's).
pub fn rig_cfg(backend: Box<dyn Backend>, recipe: RecipeId, cfg: EngineConfig) -> Rig {
    rig_window(backend, recipe, WindowLimits::V1, cfg)
}

/// [`rig_cfg`] with windows of `window` over the state ring they need.
pub fn rig_window(backend: Box<dyn Backend>, recipe: RecipeId, window: WindowLimits, cfg: EngineConfig) -> Rig {
    rig_over(backend, artifact(recipe), window, 1, cfg)
}

/// The rig over the bytes of any artifact.
pub fn rig_of(backend: Box<dyn Backend>, bytes: &[u8], cfg: EngineConfig) -> Rig {
    rig_slots(backend, bytes, 1, cfg)
}

/// [`rig_of`] for so many requests side by side.
pub fn rig_slots(backend: Box<dyn Backend>, bytes: &[u8], slots: u32, cfg: EngineConfig) -> Rig {
    rig_over(backend, bytes, WindowLimits::V1, slots, cfg)
}

fn rig_over(mut backend: Box<dyn Backend>, bytes: &[u8], window: WindowLimits, slots: u32, cfg: EngineConfig) -> Rig {
    let store = Arc::new(MemStore::from_bytes(bytes).unwrap());
    let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
    let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), window).unwrap();
    let geom = arch.state_geometry();
    let pool_cfg = PoolConfig { slots, capacity_tokens: 1024, checkpoint_budget: 64 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(geom, pool_cfg, backend.as_mut()).unwrap();
    let cfg = EngineConfig { max_context: 1024, queue_capacity: 8, ..cfg };
    let parts = EngineParts { arch, weights: store, backend, pool: Box::new(pool) };
    let engine = Engine::open(cfg, parts).unwrap();
    Rig { engine, tokenizer, parity: None }
}

impl Rig {
    pub fn run(&self, req: GenerateRequest) -> Vec<Event> {
        self.engine.submit(req).unwrap().collect_blocking()
    }

    pub fn greedy(&self, prompt: &[TokenId], n: u32) -> Vec<TokenId> {
        let ev = self.run(GenerateRequest::greedy(prompt.to_vec(), n));
        assert!(matches!(finish_reason(&ev), Some(FinishReason::Length | FinishReason::Stop)), "{ev:?}");
        emitted_tokens(&ev)
    }

    /// A prompt of exactly `n` tokens cut from a long tokenised text (BOS first).
    pub fn long_prompt(&self, n: usize) -> Vec<TokenId> {
        let text = "The quick brown fox jumps over the lazy dog. A tiny model reads the text and writes it back. ".repeat(40);
        let mut p = vec![1];
        self.tokenizer.encode(&text, &mut p);
        assert!(p.len() >= n, "text too short: {} tokens", p.len());
        p.truncate(n);
        p
    }
}

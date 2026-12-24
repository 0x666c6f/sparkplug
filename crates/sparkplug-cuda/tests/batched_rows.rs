//! The rows of an ordinary batched step on the device (feature `cuda`): requests that share their step programs are
//! each what they are alone.
//!
//! The router and the routed experts take all rows of such a step in one launch. A request's tokens, the
//! log-probabilities of its best tokens and the recurrent states its slot keeps on the grid are compared bit for bit
//! with the same request alone, over the tiny fixture and over NemoChonk-Nano's widths.
//!
//! The artifact is opened from a file, as a server opens one. K06 takes a call of 5 to 32 rows with the kernel that gives
//! every row its bits alone if the experts' records lie on lines of 128 bytes, which they do in a mapped file. In a
//! [`MemStore`] they lie as the allocator has it, 16 bytes behind a line, and from 9 rows on K06 then takes a kernel that
//! sums in another order. The requests come one after the other, each when the one before it has its first token, and
//! all at once: then their prompts share the prefill passes as well (`tests/prefill_rows.rs` has the kernels of those).
//!
//! Needs a CUDA device; without the `cuda` feature this file compiles to nothing.
#![cfg(feature = "cuda")]

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::artifact;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, KernelCall, SPK_EXPERT_PREFILL, SPK_STEP_ROWS};
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, Event, GenerateRequest, HeadConfig, KPolicy, RouterConfig};
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::testing::{IdleWork, InterposedBackend, SharedPool};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig, StatePool};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::fixture::wide;
use sparkplug_format::{MemStore, MmapStore, OpenOptions, Tekken};
use sparkplug_models::arch_with_window;

const SLOTS: u32 = 16;
const NEW: u32 = 100;

/// What a request came to: its tokens, the bits of the log-probabilities of its best tokens, and the recurrent states
/// its slot kept, by position.
#[derive(PartialEq)]
struct Row {
    tokens: Vec<TokenId>,
    logprobs: Vec<Vec<(TokenId, u32)>>,
    states: Vec<(Position, Vec<u8>)>,
}

/// The states of every slot by its history, as the engine left them when it last came to rest.
type States = Arc<Mutex<BTreeMap<Vec<TokenId>, Vec<(Position, Vec<u8>)>>>>;

struct Rig {
    engine: Engine,
    states: States,
    /// The most rows that a step's launch of the routed experts had.
    rows: Arc<AtomicU32>,
}

fn rig(bytes: &[u8], k: u8) -> Rig {
    let (rows, states) = (Arc::new(AtomicU32::new(0)), States::default());
    let most = rows.clone();
    let after = Box::new(move |call: &KernelCall<'_>, _: &mut dyn Backend| {
        if let KernelCall::W25Decode(a) | KernelCall::Mxfp4Moe(a) = call {
            if a.flags & SPK_EXPERT_PREFILL == 0 {
                most.fetch_max(a.rows, Relaxed);
            }
        }
    });
    let mut backend: Box<dyn Backend> = Box::new(InterposedBackend::new(CudaBackend::new().expect("CUDA backend")).after(after));
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), bytes).unwrap();
    let store = Arc::new(MmapStore::open_on(file.path(), OpenOptions::default(), backend.as_mut()).unwrap().0);
    let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::V1).unwrap();
    let geometry = arch.state_geometry();
    let kept = states.clone();
    let idle: IdleWork<HostStatePool> = Box::new(move |pool, backend| {
        backend.sync().unwrap();
        let mut kept = kept.lock().unwrap();
        for slot in 0..SLOTS {
            let mut state = |dev| {
                let mut bytes = vec![0u8; geometry.recurrent_bytes as usize];
                backend.read(dev, &mut bytes).unwrap();
                bytes
            };
            let of_slot = pool.checkpoints(slot).into_iter().map(|(at, _, dev)| (at, state(dev))).collect();
            kept.insert(pool.history(slot), of_slot);
        }
        None
    });
    let pool_cfg = PoolConfig { slots: SLOTS, capacity_tokens: 1024, checkpoint_budget: 1 << 30, turn_keep: 8 };
    let pool = SharedPool::new(HostStatePool::new(geometry, pool_cfg, backend.as_mut()).unwrap()).on_idle(idle);
    let cfg = EngineConfig {
        max_context: 1024,
        queue_capacity: 32,
        // The engine would make no drafts for these texts, which nobody can guess: here every slot has its own K, as far
        // as the rows of a program go.
        default_k: k,
        k_policy: KPolicy::Fixed,
        full_k_batch: SLOTS,
        max_concurrency: SLOTS,
        step_batch: SLOTS,
        head: HeadConfig { screen: false, ..Default::default() },
        ..Default::default()
    };
    Rig { engine: Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) }).unwrap(), states, rows }
}

impl Rig {
    /// The requests `prompts`, which share their steps. Unless they come `at_once`, each is sent when the one before it
    /// has its first token: every prompt is read alone then.
    fn run(&self, prompts: &[Vec<TokenId>], at_once: bool) -> Vec<Row> {
        self.states.lock().unwrap().clear();
        let ask = |p: &Vec<TokenId>| GenerateRequest { ignore_eos: true, logprobs: Some(5), ..GenerateRequest::greedy(p.clone(), NEW) };
        let streams: Vec<_> = prompts
            .iter()
            .map(|p| {
                let (mut stream, mut heard) = (self.engine.submit(ask(p)).unwrap(), vec![]);
                while !at_once && !heard.iter().any(|e| matches!(e, Event::Tokens { .. })) {
                    heard.push(stream.next_blocking().expect("a first token"));
                }
                (stream, heard)
            })
            .collect();
        let mut out: Vec<Row> = streams
            .into_iter()
            .map(|(s, heard)| {
                let mut row = Row { tokens: vec![], logprobs: vec![], states: vec![] };
                for e in heard.into_iter().chain(s.collect_blocking()) {
                    if let Event::Tokens { ids, logprobs } = e {
                        row.tokens.extend(ids);
                        row.logprobs.extend(logprobs.unwrap().iter().map(|l| l.top.iter().map(|&(t, p)| (t, p.to_bits())).collect()));
                    }
                }
                assert_eq!((row.tokens.len(), row.logprobs.len()), (NEW as usize, NEW as usize));
                row
            })
            .collect();
        // A slot's history ends where its context does, at the last token or the one before it.
        let deadline = Instant::now() + Duration::from_secs(60);
        for (row, prompt) in out.iter_mut().zip(prompts) {
            let whole = [&prompt[..], &row.tokens].concat();
            row.states = loop {
                let found = self.states.lock().unwrap().iter().find(|(h, _)| h.len() + 2 > whole.len() && whole.starts_with(h)).map(|(_, s)| s.clone());
                match found {
                    Some(s) => break s,
                    None => assert!(Instant::now() < deadline, "the engine did not come to rest"),
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            assert!(row.states.iter().any(|s| s.0 > prompt.len() as Position), "no state from behind the prompt");
        }
        out
    }
}

/// Requests that step together, up to 16 of them, are each what they are alone.
fn every_batch(name: &str, bytes: &[u8]) {
    let tokenizer = Tekken::from_store(&MemStore::from_bytes(bytes).unwrap()).unwrap();
    let mut text = vec![];
    tokenizer.encode(&"The quick brown fox jumps over the lazy dog. A tiny model reads the text and writes it back. ".repeat(40), &mut text);
    // A text of its own for each: another place in it, and another length.
    let prompts: Vec<Vec<TokenId>> = (0..SLOTS as usize).map(|i| [&[1], &text[7 * i..7 * i + 40 + i]].concat()).collect();
    for k in [0, 2] {
        let alone: Vec<Row> = {
            let r = rig(bytes, k);
            prompts.iter().flat_map(|p| r.run(std::slice::from_ref(p), false)).collect()
        };
        for (streams, at_once) in [(3usize, false), (8, false), (9, false), (12, false), (16, false), (16, true)] {
            let r = rig(bytes, k);
            for (i, (got, want)) in r.run(&prompts[..streams], at_once).iter().zip(&alone).enumerate() {
                let at = format!("{name}, K = {k}, stream {i} of {streams}, at once: {at_once}");
                assert!(got.tokens == want.tokens, "{at}: the tokens");
                let first = got.logprobs.iter().zip(&want.logprobs).position(|(g, w)| g != w);
                assert_eq!(first, None, "{at}: the first token with other log-probabilities");
                let positions = |r: &Row| r.states.iter().map(|s| s.0).collect::<Vec<_>>();
                assert_eq!(positions(got), positions(want), "{at}: the states");
                assert!(got.states == want.states, "{at}: the bits of a state");
            }
            let rows = r.rows.load(Relaxed);
            eprintln!("{name}, K = {k}, {streams} streams, at once: {at_once}: up to {rows} rows in a step, every row as alone");
            // A program has 32 rows at most: windows of three rows for up to 10 slots, and of two for 16. While the
            // streams come one after another there are fewer of them with longer windows, which can be more rows.
            let window = if k == 0 { 1 } else { (SPK_STEP_ROWS as usize / streams).min(3) };
            assert!(rows as usize >= streams * window, "{name}, K = {k}: {streams} streams never stepped together, {rows} rows at most");
        }
    }
}

/// NemoChonk-Nano's widths in one block of every kind, with an index that leaves nothing out.
fn wide_model(recipe: RecipeId) -> Vec<u8> {
    let mut params = wide::nemochonk(wide::EVERY_BLOCK);
    params["dsa"]["topk"] = 8.into();
    wide::artifact(&params, recipe, 7).unwrap()
}

#[test]
fn a_request_among_others_has_the_bits_it_has_alone_tiny() {
    every_batch("tiny, w25", artifact(RecipeId::W25_INT4_MXFP8));
    every_batch("tiny, mxfp4", artifact(RecipeId::MXFP4));
}

#[test]
fn a_request_among_others_has_the_bits_it_has_alone_wide_w25() {
    every_batch("wide, w25", &wide_model(RecipeId::W25_INT4_MXFP8));
}

#[test]
fn a_request_among_others_has_the_bits_it_has_alone_wide_mxfp4() {
    every_batch("wide, mxfp4", &wide_model(RecipeId::MXFP4));
}

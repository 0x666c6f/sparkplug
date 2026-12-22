//! The program of Qwen4 MoE's text model on the reference backend, against the reference model: the
//! same numbers, bit for bit, whatever passes, windows and slots they are computed in; and through the
//! engine. (`tests/qwen4.rs` holds the reference model to transformers.)
mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use common::dense::{argmax, logprobs, same_bits, AsDevice};
use common::fixed;
use serde_json::{json, Value};
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::backend_v3::{Elem, V3Op};
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, HostDraftConfig, HostDrafter, HostDrafterFactory,
    RouterConfig,
};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{WeightStore, LAYER_GLOBAL};
use sparkplug_core::{HostStatePool, PoolConfig};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::convert::qwen4 as checkpoint;
use sparkplug_format::fixture::{parts::Parts, qwen4 as fx, wide, VOCAB};
use sparkplug_format::MemStore;
use sparkplug_models::dense::MAX_CONTEXT_CAP;
use sparkplug_models::model_from_store;
use sparkplug_models::qwen4::{Artifact, BlockState, Config, Model, Qwen4Arch};

const SEED: u64 = 7;
const CAPACITY: u64 = 256;
const BOTH: [Elem; 2] = [Elem::F32, Elem::Bf16];
/// The last block with an index.
const LAST_SPARSE: usize = 4;

fn artifact(recipe: RecipeId) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = fx::build_artifact(dir.path(), SEED, recipe).unwrap();
    std::fs::read(&report.output).unwrap()
}

/// The stock artifact, converted once.
fn stock() -> &'static Arc<MemStore> {
    static STOCK: OnceLock<Arc<MemStore>> = OnceLock::new();
    STOCK.get_or_init(|| Arc::new(MemStore::from_bytes(&artifact(RecipeId::FP8)).unwrap()))
}

fn arch() -> Qwen4Arch {
    Qwen4Arch::from_store(stock().as_ref()).unwrap()
}

/// 150 tokens with four ends of text among them. The first 44 are those of
/// `tests/data/qwen4_moe_ref.json`.
fn tokens() -> Vec<TokenId> {
    (0..150).map(|i| if [9, 10, 25, 100].contains(&i) { fx::EOS } else { 16 + (5 + 53 * i) % 480 }).collect()
}

/// What a reference model says of some tokens, one after another.
struct Said {
    model: Model,
    streams: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
    /// The rows of the n-gram table, and the groups the last index picked.
    rows: Vec<Vec<u64>>,
    groups: Vec<Vec<u32>>,
}

/// The reference model of `store` says `tokens`; `sparse` is the block whose index it tells of.
fn say(store: &MemStore, tokens: &[TokenId], sparse: usize) -> Said {
    let table = Artifact::open(store).unwrap();
    let model = table.model().unwrap();
    let mut st = model.start();
    let (mut streams, mut logits, mut rows, mut groups) = (vec![], vec![], vec![], vec![]);
    for &t in tokens {
        rows.push(model.ngram.as_ref().unwrap().hash.rows(&st.ngram.as_ref().unwrap().context, t));
        let h = model.step(&mut st, t, &table).unwrap();
        logits.push(model.logits(&h));
        streams.push(h);
        let BlockState::Sparse(b) = &st.blocks[sparse] else { panic!("block {sparse} has no index") };
        groups.push(b.selected.groups.iter().map(|&g| g as u32).collect());
    }
    Said { model, streams, logits, rows, groups }
}

/// What the stock model says of [`tokens`].
fn said() -> &'static Said {
    static SAID: OnceLock<Said> = OnceLock::new();
    SAID.get_or_init(|| say(stock(), &tokens(), LAST_SPARSE))
}

/// The largest difference between two lists of numbers.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// One slot of the program, driven directly.
struct Slot {
    b: ReferenceBackend,
    arch: Qwen4Arch,
    bound: Box<dyn BoundArch>,
    scratch: ScratchMap,
    view: SpkSlotView,
    elem: Elem,
}

impl Slot {
    fn new(arch: Qwen4Arch, elem: Elem) -> Slot {
        Slot::of(stock(), arch, elem)
    }

    /// A slot of the model in `store`, which has to outlive it.
    fn of(store: &MemStore, arch: Qwen4Arch, elem: Elem) -> Slot {
        let arch = arch.with_rows(elem);
        let mut b = ReferenceBackend::new();
        b.adopt(store.payload_region(), true).unwrap();
        let mut alloc = |bytes: u64| b.alloc(bytes, MemClass::State).unwrap();
        let g = arch.state_geometry();
        let mut view = SpkSlotView {
            ring: alloc(g.ring_entries as u64 * g.recurrent_bytes).dev,
            capacity_tokens: CAPACITY,
            kv_layers: g.kv_layers as u32,
            ring_entries: g.ring_entries as u32,
            recurrent_bytes: g.recurrent_bytes,
            ..Default::default()
        };
        (view.kv_rows[0], view.index_keys[0]) = (alloc(CAPACITY * g.kv_row_bytes as u64).dev, alloc(CAPACITY * g.index_key_bytes as u64).dev);
        let control = ControlAddrs {
            ctl: alloc(SpkStepCtl::BYTES as u64).dev,
            slot: alloc(SpkSlotView::BYTES as u64).dev,
            ids: alloc(4 * CAPACITY).dev,
            checkpoint_bitmap: alloc(16).dev,
            checkpoint_out: alloc(4 * g.recurrent_bytes).dev,
        };
        let limits = Limits {
            max_prefill_rows: CAPACITY as u32,
            max_step_rows: 1 + arch.spec().max_window_k as u32,
            max_step_entries: 1,
            max_program_rows: 1 + arch.spec().max_window_k as u32,
            max_context: CAPACITY as u32,
        };
        let buffers = arch.scratch_plan(&limits).buffers.into_iter().map(|(name, bytes)| (name, alloc(bytes))).collect();
        b.write(control.slot, &view.to_bytes()).unwrap();
        let scratch = ScratchMap { buffers, control };
        let bound = arch.bind(store, &scratch, RecipeId::FP8).unwrap();
        Slot { b, arch, bound, scratch, view, elem }
    }

    fn read(&mut self, at: Dev, bytes: u64) -> Vec<u8> {
        let mut out = vec![0u8; bytes as usize];
        self.b.read(at, &mut out).unwrap();
        out
    }

    fn logits(&mut self, rows: usize) -> Vec<Vec<f32>> {
        let at = self.bound.outputs().logits;
        f32_slice(&self.read(at, (rows * VOCAB * 4) as u64)).chunks(VOCAB).map(<[f32]>::to_vec).collect()
    }

    /// A scratch buffer in whole.
    fn scratch(&mut self, name: &str) -> Vec<u8> {
        let b = self.scratch.buffers[name];
        self.read(b.dev, b.bytes)
    }

    fn streams(&mut self) -> Vec<f32> {
        let (b, elem) = (self.scratch("streams"), self.elem);
        if elem == Elem::F32 {
            f32_slice(&b)
        } else {
            bf16_slice_to_f32(&b)
        }
    }

    fn entry(&mut self, e: u32) -> Vec<u8> {
        let v = self.view;
        self.read(v.ring + e as u64 * v.recurrent_bytes, v.recurrent_bytes)
    }

    /// The KV rows and the index keys of the first `n` tokens.
    fn committed(&mut self, n: u64) -> [Vec<u8>; 2] {
        let (g, v) = (self.arch.state_geometry(), self.view);
        let group = fx::IDX_GROUP as u64;
        [self.read(v.kv_rows[0], n * g.kv_row_bytes as u64), self.read(v.index_keys[0], n / group * group * g.index_key_bytes as u64)]
    }

    /// Prefills `tokens` from position `start` on, from one ring entry to another, and leaves the
    /// checkpoints of `grid`.
    fn prefill(&mut self, start: u64, tokens: &[TokenId], [ring_in, ring_out]: [u32; 2], grid: u128) {
        let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.b.write(self.scratch.control.ids, &ids).unwrap();
        self.b.write(self.scratch.control.checkpoint_bitmap, &grid.to_le_bytes()).unwrap();
        let rows = PrefillRows { start, len: tokens.len() as u32, checkpoints: GridBitmap(grid), ring_in, ring_out, mtp: false };
        self.bound.emit_prefill(rows, &mut self.b).unwrap();
    }

    /// Runs a window at `position` from ring entry `ring_base` and returns the logits of every row.
    fn window(&mut self, position: u64, ring_base: u32, tokens: &[TokenId]) -> Vec<Vec<f32>> {
        let mut ctl = SpkStepCtl { position, ring_base, rows: tokens.len() as u32, ..Default::default() };
        ctl.window_ids[..tokens.len()].copy_from_slice(tokens);
        self.b.write(self.scratch.control.ctl, &ctl.to_bytes()).unwrap();
        let shape = StepShape { entries: 1, k: tokens.len() as u8 - 1, head: HeadMode::Full, part: StepPart::TargetOnly, drafter: Drafter::Off };
        self.bound.emit_step(shape, &mut self.b).unwrap();
        let flags = SpkStepCtl::from_bytes(&self.read(self.scratch.control.ctl, SpkStepCtl::BYTES as u64)).flags_out;
        assert_eq!(flags, 0);
        self.logits(tokens.len())
    }
}

/// Gate G-QW2. Every token's streams after the last block and its scores are the reference model's, bit
/// for bit, and so are the rows of the n-gram table and the groups it attends to. Against
/// transformers itself both are as far off as `tests/qwen4.rs` says.
#[test]
fn the_program_is_the_reference_model() {
    let (want, mut s) = (said(), Slot::new(arch(), Elem::F32));
    let golden: Value = serde_json::from_str(include_str!("data/qwen4_moe_ref.json")).unwrap();
    let ints = |key: &str| golden[key].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>();
    assert_eq!(ints("tokens"), tokens()[..44].iter().map(|&t| t as usize).collect::<Vec<_>>());
    let mut worst = 0f64;
    for (p, &t) in tokens().iter().enumerate() {
        let logits = s.window(p as u64, p as u32 % 2, &[t]).remove(0);
        let streams = s.streams();
        // The scratch of a step holds a pass; its first row is the token.
        let streams = &streams[..want.streams[p].len()];
        assert!(same_bits(streams, &want.streams[p]), "the streams of position {p} are up to {} off", apart(streams, &want.streams[p]));
        assert!(same_bits(&logits, &want.logits[p]), "the scores of position {p} are up to {} off", apart(&logits, &want.logits[p]));
        let rows: Vec<u64> = s.scratch("ngram_rows").chunks(8).take(want.rows[p].len()).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(rows, want.rows[p], "the n-grams that end at {p}");
        let groups = s.scratch("groups").chunks(4).take(fx::IDX_BUDGET / fx::IDX_GROUP).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(groups.into_iter().filter(|&g| g != u32::MAX).collect::<Vec<_>>(), want.groups[p], "what position {p} attends to");
        if let Some(i) = ints("positions").iter().position(|&q| q == p) {
            let far = |(&id, w): (&usize, &Value)| (logits[id] as f64 - w.as_f64().unwrap()).abs();
            worst = ints("ids").iter().zip(golden["logits"][i].as_array().unwrap()).map(far).fold(worst, f64::max);
        }
    }
    eprintln!("the program is the reference over {} tokens; against transformers {}: at most {worst:.2e}", tokens().len(), golden["commit"]);
    assert!(worst < 1e-4, "{worst}");
}

/// So it is as wide as the released model, in two blocks with one mixer each: over a pass that fills
/// the index past its budget, made two groups here, then token by token.
#[test]
fn at_the_released_widths_it_is_the_reference_model_too() {
    let mut params = wide::qwen4();
    params["sparse_attention"]["index"]["budget"] = json!(8);
    let store = MemStore::from_bytes(&wide::artifact(&params, RecipeId::FP8, SEED).unwrap()).unwrap();
    let tokens = &tokens()[..16];
    let want = say(&store, tokens, 1);
    assert!(want.groups[13..].iter().all(|g| g.len() == 2) && want.groups[13] != want.groups[15], "{:?}", want.groups);
    let mut s = Slot::of(&store, Qwen4Arch::from_store(&store).unwrap(), Elem::F32);
    s.prefill(0, &tokens[..13], [0, 1], 0);
    for p in 13..tokens.len() {
        let logits = s.window(p as u64, p as u32 % 2, &tokens[p..=p]).remove(0);
        let streams = &s.streams()[..want.streams[p].len()];
        assert!(same_bits(streams, &want.streams[p]), "the streams of position {p} are up to {} off", apart(streams, &want.streams[p]));
        assert!(same_bits(&logits, &want.logits[p]), "the scores of position {p} are up to {} off", apart(&logits, &want.logits[p]));
    }
}

/// Prompt passes of any lengths compute what decoding computes, and leave the same slot: the ring entry
/// a pass ends in, the KV rows and index keys, and at the positions of the grid the state to come back
/// to.
#[test]
fn passes_of_any_length_are_decoding() {
    let tokens = tokens();
    for e in BOTH {
        let mut one = Slot::new(arch(), e);
        let mut entries = vec![];
        for (p, &t) in tokens.iter().enumerate() {
            one.window(p as u64, p as u32 % 2, &[t]);
            entries.push(one.entry((p as u32 + 1) % 2));
        }
        let kept = one.committed(tokens.len() as u64);
        for passes in [vec![150], vec![64, 86], vec![1, 2, 130, 17], vec![63, 66, 21]] {
            let (mut s, mut p) = (Slot::new(arch(), e), 0);
            for (i, &len) in passes.iter().enumerate() {
                let (start, ring) = (p, [i as u32 % 2, (i as u32 + 1) % 2]);
                let grid = GridBitmap(3).positions(start).into_iter().filter(|&g| g <= start + len).collect::<Vec<_>>();
                p += len;
                s.prefill(start, &tokens[start as usize..p as usize], ring, (1 << grid.len()) - 1);
                assert!(s.entry(ring[1]) == entries[p as usize - 1], "{e:?}, passes {passes:?}: the state at {p}");
                let bytes = s.view.recurrent_bytes;
                for (i, &g) in grid.iter().enumerate() {
                    let at = s.scratch.control.checkpoint_out + i as u64 * bytes;
                    assert!(s.read(at, bytes) == entries[g as usize - 1], "{e:?}, passes {passes:?}: the checkpoint at {g}");
                }
            }
            assert!(s.committed(p) == kept, "{e:?}, passes {passes:?}: the rows and keys of the slot");
        }
    }
}

/// A window computes, row for row, what decoding its tokens one by one computes, wherever in a group it
/// begins; and after any number of accepted rows the slot goes on as if the refused ones had never
/// been: the state from the ring, rows and keys by being written again.
#[test]
fn windows_are_decoding_and_leave_nothing_behind() {
    const ROWS: usize = 4;
    let (truth, window) = (tokens(), WindowLimits::for_k(ROWS as u8 - 1).unwrap());
    for e in BOTH {
        let decoded = |start: usize, more: &[TokenId]| {
            let mut s = Slot::new(arch(), e);
            s.prefill(0, &truth[..start], [0, 1], 0);
            more.iter().enumerate().map(|(i, &t)| s.window((start + i) as u64, (1 + i as u32) % 2, &[t]).remove(0)).collect::<Vec<_>>()
        };
        let mut s = Slot::new(arch().with_window(window), e);
        let (mut p, mut base) = (18, 1);
        s.prefill(0, &truth[..p], [0, base], 0);
        // Each accepts a number of rows after which the next begins elsewhere in its group. The drafts
        // after the accepted ones are other tokens; one is an end of text.
        for accepted in [1, 2, 4, 3, 1, 1, 4, 2, 3, 3] {
            let mut drafts = truth[p..p + ROWS].to_vec();
            drafts[accepted..].iter_mut().enumerate().for_each(|(i, t)| *t = if i == 0 { fx::EOS } else { (*t + 9) % 480 });
            let (got, want) = (s.window(p as u64, base, &drafts), decoded(p, &drafts));
            for r in 0..ROWS {
                assert!(same_bits(&got[r], &want[r]), "{e:?}: row {r} of the window at {p}, up to {} off", apart(&got[r], &want[r]));
            }
            (p, base) = (p + accepted, (base + accepted as u32) % window.ring_entries as u32);
        }
        assert_eq!(p, 42);
        if e == Elem::F32 {
            // The windows' own rows are the reference's, too.
            let last = s.window(p as u64, base, &truth[p..p + 1]).remove(0);
            assert!(same_bits(&last, &said().logits[p]));
        }
    }
}

/// With BF16 rows, a device's, the scores move by hundredths of what they are apart from each other.
#[test]
fn rows_in_bf16_are_close() {
    let (want, mut s) = (said(), Slot::new(arch(), Elem::Bf16));
    let (mut worst, mut moved, mut total) = (0f32, 0f64, 0f64);
    for (p, &t) in tokens().iter().enumerate() {
        let got = s.window(p as u64, p as u32 % 2, &[t]).remove(0);
        worst = worst.max(apart(&got, &want.logits[p]));
        let mean = want.logits[p].iter().sum::<f32>() / got.len() as f32;
        for (a, b) in got.iter().zip(&want.logits[p]) {
            moved += ((a - b) as f64).powi(2);
            total += ((b - mean) as f64).powi(2);
        }
    }
    let relative = (moved / total).sqrt();
    eprintln!("BF16 rows move the scores by {:.2} % of their spread, at most by {worst:.3}", 100.0 * relative);
    assert!(relative < 0.1, "{relative}");
    let g = [Elem::F32, Elem::Bf16].map(|e| arch().with_rows(e).state_geometry());
    assert_eq!((g[0].kv_row_bytes, g[0].index_key_bytes), (2 * g[1].kv_row_bytes, 2 * g[1].index_key_bytes));
}

/// An engine over the stock artifact, with a prefix cache.
fn engine(arch: Arc<dyn ModelArch>, slots: u32, max_prefill_rows: u32, host: Option<HostDrafterFactory>) -> Engine {
    engine_of(stock().clone(), arch, slots, max_prefill_rows, host)
}

fn engine_of(weights: Arc<MemStore>, arch: Arc<dyn ModelArch>, slots: u32, max_prefill_rows: u32, host: Option<HostDrafterFactory>) -> Engine {
    let mut backend = ReferenceBackend::new();
    let pool = PoolConfig { slots, capacity_tokens: CAPACITY, checkpoint_budget: 64 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    let mut cfg = EngineConfig { max_context: CAPACITY as u32, max_prefill_rows, default_k: 0, ..Default::default() };
    cfg.head.screen = false;
    cfg.host_drafts = HostDraftConfig { max_k: arch.spec().max_window_k.max(1) };
    let parts = EngineParts { arch, weights, backend: Box::new(backend), pool: Box::new(pool) };
    Engine::open_with_drafter(cfg, parts, host).unwrap()
}

/// Tokens emitted, and how many of the prompt came from the cache.
fn answer(events: &[Event]) -> (Vec<TokenId>, u32) {
    assert_eq!(finish_reason(events), Some(FinishReason::Length), "{events:?}");
    let cached = events.iter().find_map(|e| if let Event::Started { cached_tokens, .. } = e { Some(*cached_tokens) } else { None });
    (emitted_tokens(events), cached.unwrap())
}

/// The reference model's greedy continuation of `prompt`, and its scores of every token of it.
fn greedy(prompt: &[TokenId], n: usize) -> (Vec<TokenId>, Vec<Vec<f32>>) {
    let table = Artifact::open(stock().as_ref()).unwrap();
    let (model, mut streams, mut out) = (&said().model, vec![], (vec![], vec![]));
    let mut st = model.start();
    for &t in prompt {
        streams = model.step(&mut st, t, &table).unwrap();
    }
    while out.0.len() < n {
        let logits = model.logits(&streams);
        out.0.push(argmax(&logits));
        out.1.push(logits);
        streams = model.step(&mut st, *out.0.last().unwrap(), &table).unwrap();
    }
    out
}

/// The engine serves an artifact of this model with the program its header names: the reference model's
/// greedy tokens and their logprobs, a prompt in one pass or many, and the next turn from a checkpoint
/// of the last.
#[test]
fn the_engine_serves_it() {
    let prompt = &tokens()[..70];
    let (want, scores) = greedy(prompt, 12);
    let arch = model_from_store(stock().as_ref(), &RouterConfig::default()).unwrap();
    for rows in [512, 7] {
        let e = engine(arch.clone(), 1, rows, None);
        let events = e.submit(GenerateRequest { logprobs: Some(4), ..fixed(prompt, 12) }).unwrap().collect_blocking();
        assert_eq!(answer(&events), (want.clone(), 0));
        for (lp, z) in logprobs(&events).iter().zip(&scores) {
            let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum = z.iter().map(|&z| (z as f64 - top).exp()).sum::<f64>().ln() + top;
            for &(t, l) in &lp.top {
                assert!((z[t as usize] as f64 - sum - l as f64).abs() < 1e-5, "{t}: {l}");
            }
        }
        // The next turn repeats the first prompt and its answer. It goes on from that prompt's last token, where the
        // engine keeps a checkpoint of every prompt it has read.
        let next: Vec<TokenId> = prompt.iter().chain(&want).copied().chain(tokens()[90..110].iter().copied()).collect();
        let (said, cached) = answer(&e.submit(fixed(&next, 8)).unwrap().collect_blocking());
        assert_eq!((said, cached), (greedy(&next, 8).0, 69));
        // Another prompt in the same slot starts from nothing.
        let other = &tokens()[95..130];
        assert_eq!(answer(&e.submit(fixed(other, 6)).unwrap().collect_blocking()), (greedy(other, 6).0, 0));
        // Its steps are replays of a graph.
        assert!(e.stats().graph_programs >= 5, "{}", e.stats().graph_programs);
    }
}

/// Requests that take turns in two slots say what each says alone.
#[test]
fn two_requests_at_a_time_keep_to_their_slots() {
    let e = engine(Arc::new(arch().with_rows(Elem::Bf16)), 2, 16, None);
    let prompts = [&tokens()[..40], &tokens()[60..123]];
    let both = prompts.map(|p| e.submit(fixed(p, 16)).unwrap());
    let both = both.map(|h| answer(&h.collect_blocking()).0);
    for (p, got) in prompts.iter().zip(&both) {
        let alone = engine(Arc::new(arch().with_rows(Elem::Bf16)), 1, 512, None);
        assert_eq!(*got, answer(&alone.submit(fixed(p, 16)).unwrap().collect_blocking()).0);
    }
}

/// Drafts the answer, but that every third token is wrong.
struct Drafts {
    text: Arc<Vec<TokenId>>,
    at: usize,
    accepted: Arc<std::sync::atomic::AtomicUsize>,
}

impl HostDrafter for Drafts {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.at = prompt.len();
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.at += emitted.len();
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        let n = out.len().min(self.text.len() - self.at);
        for (i, o) in out[..n].iter_mut().enumerate() {
            let at = self.at + i;
            *o = if at % 3 == 0 { (self.text[at] + 1) % 480 } else { self.text[at] };
        }
        n
    }
    fn observe(&mut self, _drafted: usize, accepted: usize, _refused: bool) {
        self.accepted.fetch_add(accepted, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Host drafts change how many steps an answer takes, not the answer.
#[test]
fn drafted_windows_say_the_same() {
    let prompt = &tokens()[..30];
    let (want, _) = greedy(prompt, 24);
    let text: Arc<Vec<TokenId>> = Arc::new(prompt.iter().chain(&want).copied().collect());
    let accepted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = accepted.clone();
    let host: HostDrafterFactory = Arc::new(move || Box::new(Drafts { text: text.clone(), at: 0, accepted: count.clone() }));
    let e = engine(Arc::new(arch().with_window(WindowLimits::for_k(3).unwrap())), 1, 512, Some(host));
    let events = e.submit(GenerateRequest { k: Some(3), ..fixed(prompt, 24) }).unwrap().collect_blocking();
    assert_eq!(answer(&events).0, want);
    let steps = events.iter().filter(|e| matches!(e, Event::Tokens { .. })).count();
    let accepted = accepted.load(std::sync::atomic::Ordering::SeqCst);
    eprintln!("24 tokens in {steps} steps, {accepted} of them drafts");
    assert!(steps <= 14 && accepted >= 10, "{steps} steps, {accepted} accepted");
}

/// A step in parts, for a host that samples: the target's part leaves the readout and the logits, the
/// head's the logits again, and the last verifies the tokens the host wrote. Together they are the
/// whole step.
#[test]
fn the_parts_of_a_step_make_the_whole() {
    let (start, drafts) = (20, tokens()[20..24].to_vec());
    let run = |parts: &[StepPart]| {
        let mut s = Slot::new(arch().with_window(WindowLimits::for_k(3).unwrap()), Elem::Bf16);
        s.prefill(0, &tokens()[..start], [0, 1], 0);
        let mut ctl = SpkStepCtl { position: start as u64, ring_base: 1, rows: 4, k_drafts: 3, ..Default::default() };
        ctl.window_ids[..4].copy_from_slice(&drafts);
        s.b.write(s.scratch.control.ctl, &ctl.to_bytes()).unwrap();
        for &part in parts {
            if part != StepPart::TargetOnly && part != StepPart::Whole {
                // Whatever the part before left there is computed again, or the host's to write.
                let (outputs, logits) = (s.bound.outputs(), s.logits(4));
                if part == StepPart::HeadOnly {
                    s.b.write(outputs.logits, &vec![0; 4 * VOCAB * 4]).unwrap();
                } else {
                    let sampled: Vec<u8> = logits.iter().flat_map(|z| argmax(z).to_le_bytes()).collect();
                    s.b.write(outputs.sampled, &sampled).unwrap();
                }
            }
            s.bound.emit_step(StepShape { entries: 1, k: 3, head: HeadMode::Full, part, drafter: Drafter::Off }, &mut s.b).unwrap();
        }
        let sampled = s.read(s.bound.outputs().sampled, 16);
        (s.read(s.scratch.control.ctl, SpkStepCtl::BYTES as u64), sampled, s.logits(4).concat())
    };
    let whole = run(&[StepPart::Whole]);
    let after = SpkStepCtl::from_bytes(&whole.0);
    assert!(after.n_emit > 0 && after.position == start as u64 + after.n_emit as u64, "{after:?}");
    for parts in [&[StepPart::TargetOnly, StepPart::DraftOnly][..], &[StepPart::TargetOnly, StepPart::HeadOnly, StepPart::DraftOnly]] {
        let got = run(parts);
        assert!(same_bits(&got.2, &whole.2), "{parts:?}: the logits");
        assert!((&got.0, &got.1) == (&whole.0, &whole.1), "{parts:?}: the control block and the tokens");
    }
}

/// Scores that are not numbers end the request.
#[test]
fn a_numeric_fault_ends_the_request() {
    let mut parts = Parts::of(&artifact(RecipeId::FP8)).unwrap();
    parts.tensor("final.norm").1[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    let store = Arc::new(MemStore::from_bytes(&parts.seal().unwrap()).unwrap());
    let e = engine_of(store.clone(), model_from_store(store.as_ref(), &RouterConfig::default()).unwrap(), 1, 512, None);
    let events = e.submit(fixed(&tokens()[..12], 8)).unwrap().collect_blocking();
    assert!(matches!(events.last(), Some(Event::Failed(e)) if e.to_string().contains("finite")), "{events:?}");
}

/// What the program asks an artifact for is what the converter writes, by role, block, format and
/// shape: for the fixture, and for the released model, whose slot takes what ADR-014 says.
#[test]
fn it_needs_every_tensor_of_the_recipe() {
    type Listed = BTreeSet<(u16, Option<u16>, u16, Vec<u32>)>;
    let block = |layer: u16| (layer != LAYER_GLOBAL).then_some(layer);
    let needed = |a: &Qwen4Arch| -> Listed {
        let list = a.required_tensors(RecipeId::FP8);
        let set: Listed = list.iter().map(|t| (t.role as u16, t.layer, t.format as u16, t.shape.clone())).collect();
        assert_eq!(set.len(), list.len());
        set
    };
    let held: Listed = stock().tensors().iter().map(|t| (t.role, block(t.layer), t.format, t.dims().to_vec())).collect();
    assert_eq!(needed(&arch()), held);

    let all: Value = serde_json::from_str(include_str!("../../sparkplug-format/tests/data/qwen4_35b_a3b.json")).unwrap();
    let r = &all["Qwen/Qwen4-35B-A3B-FP8"];
    let bytes = |v: &Value| serde_json::to_vec(v).unwrap();
    let params = bytes(&checkpoint::Config::read(&bytes(&r["config"]), Some(&bytes(&r["generation_config"]))).unwrap().to_canonical());
    let plan = tensors(&Dims::from_params(&params).unwrap(), RecipeId::FP8, None, None).unwrap();
    let planned: Listed = plan.iter().map(|t| (t.role as u16, block(t.layer), t.format as u16, t.shape.clone())).collect();
    let released = Qwen4Arch::from_config(Config::from_params(&params).unwrap()).unwrap();
    assert_eq!((planned.len(), needed(&released)), (660, planned));

    // The bytes the reference model counts (`Config::token_bytes` and `checkpoint_bytes`), the latter up to
    // a whole line of 64.
    let c = &released.config;
    let (token, entry) = (c.token_bytes() as u64, c.checkpoint_bytes() as u64);
    let g = released.clone().with_rows(Elem::Bf16).state_geometry();
    assert_eq!(((g.kv_row_bytes + g.index_key_bytes) as u64, g.recurrent_bytes, g.ring_entries), (token, entry.next_multiple_of(64), 2));
    assert_eq!((token, g.recurrent_bytes), (21_120, 64_544_320));
    assert_eq!((g.kv_layers, g.checkpoint_grid), (1, 64));
    // Its context is longer than the runtime's; its texts begin after the token that ends one, and its
    // turns end with another.
    let said = |a: &Qwen4Arch| (a.spec().max_context, a.spec().bos, a.spec().eos);
    assert_eq!((c.max_position, said(&released)), (1 << 20, (MAX_CONTEXT_CAP, 248_044, 248_046)));
    assert_eq!(said(&arch()), (arch().config.max_position as u32, fx::EOS, fx::TURN_END));
}

/// What the program does not do it says, before it has run anything.
#[test]
fn what_it_does_not_run_is_refused() {
    let refusal = |r: Result<(), sparkplug_core::error::ArchError>| r.unwrap_err().to_string();
    let open = |store: &MemStore, router: &RouterConfig| refusal(model_from_store(store, router).map(|_| ()));
    let said = open(&MemStore::from_bytes(&artifact(RecipeId::INT4_FP8)).unwrap(), &RouterConfig::default());
    assert!(said.contains("tiny_qwen4 in int4-fp8") && said.contains("the release's own weights (recipe fp8)"), "{said}");
    let said = open(stock(), &RouterConfig { min_k: 2, ..Default::default() });
    assert!(said.contains("runs all routes"), "{said}");
    model_from_store(stock().as_ref(), &RouterConfig { pruning: false, ..Default::default() }).unwrap();

    // Parameters the arguments of a launch have no room for.
    type Edit = fn(&mut Config);
    let edits: [(Edit, &str); 4] = [
        (|c| c.attention.head_dim = 33, "heads of odd widths"),
        (|c| c.attention.index.dim = 34, "an index wider than the attention"),
        (|c| c.attention.index.group = 7, "whole bytes a token"),
        (|c| c.ngram.as_mut().unwrap().max_n = 9, "n-grams that long"),
    ];
    for (edit, says) in edits {
        let mut config = arch().config;
        edit(&mut config);
        let said = refusal(Qwen4Arch::from_config(config).map(|_| ()));
        assert!(said.contains(says) && said.contains("the kernels do not have"), "{said}");
    }

    // A rotation that is not the parameters'.
    let mut parts = Parts::of(&artifact(RecipeId::FP8)).unwrap();
    let table = &mut parts.tensor("rope.inv_freq").1;
    let f = f32::from_le_bytes(table[4..8].try_into().unwrap());
    table[4..8].copy_from_slice(&(f * 1.01).to_le_bytes());
    let said = open(&MemStore::from_bytes(&parts.seal().unwrap()).unwrap(), &RouterConfig::default());
    assert!(said.contains("ROPE_INV_FREQ is not the table"), "{said}");

    // An engine does not open on a device without K15 and K16, nor on one that has only those.
    let on_device = |dense_kernels| {
        let (arch_, mut device) = (Arc::new(arch()), AsDevice::new(dense_kernels));
        let pool = PoolConfig { slots: 1, capacity_tokens: CAPACITY, checkpoint_budget: 0, turn_keep: 0 };
        let pool = Box::new(HostStatePool::new(arch_.state_geometry(), pool, &mut device).unwrap());
        let cfg = EngineConfig { max_context: CAPACITY as u32, ..Default::default() };
        Engine::open(cfg, EngineParts { arch: arch_, weights: stock().clone(), backend: Box::new(device), pool }).err().unwrap().to_string()
    };
    assert!(on_device(false).contains("tiny_qwen4 needs the dense GQA kernels (K15, K16)"));
    let said = on_device(true);
    assert!(said.contains("tiny_qwen4") && said.contains("gated_delta (K17)") && said.contains("ngram_mix (K18)"), "{said}");

    // Nor does the program launch anything on one, for whoever drives it without an engine.
    let mut s = Slot::new(arch(), Elem::F32);
    let mut device = AsDevice::new(true);
    let rows = PrefillRows { start: 0, len: 4, checkpoints: GridBitmap(0), ring_in: 0, ring_out: 1, mtp: false };
    let said = refusal(s.bound.emit_prefill(rows, &mut device));
    let ops = [V3Op::EmbedStreams, V3Op::GatedDelta, V3Op::AttendGroups, V3Op::GroupIndex, V3Op::Experts, V3Op::NgramMix];
    assert!(ops.iter().all(|op| said.contains(&op.to_string())) && said.contains("on a device"), "{said}");
    let shape = StepShape { entries: 1, k: 0, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Off };
    assert_eq!(refusal(s.bound.emit_step(shape, &mut device)), said);

    // And what a caller may ask of another program.
    let mut asked = |shape| refusal(s.bound.emit_step(shape, &mut s.b));
    assert!(asked(StepShape { k: 1, ..shape }).contains("K = 1 (at most 0)"));
    assert!(asked(StepShape { entries: 2, ..shape }).contains("a step program of 2 slots"));
    assert!(asked(StepShape { head: HeadMode::Screen, ..shape }).contains("no Q2 screen"));
    assert!(asked(StepShape { drafter: Drafter::Draft(1), ..shape }).contains("the draft layer is not part of the program"));
    assert!(refusal(s.bound.emit_prefill(PrefillRows { mtp: true, ..rows }, &mut s.b)).contains("the draft layer"));
    let said = refusal(arch().bind(stock().as_ref(), &s.scratch, RecipeId::INT4_FP8).map(|_| ()));
    assert!(said.contains("binding recipe int4-fp8 to an artifact of recipe fp8"), "{said}");
}

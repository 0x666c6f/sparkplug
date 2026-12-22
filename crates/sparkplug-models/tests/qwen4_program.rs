//! The program of Qwen4 MoE's text model on the reference backend, against the reference model: the
//! same numbers, bit for bit, whatever passes, windows and slots they are computed in; and through the
//! engine. (`tests/qwen4.rs` holds the reference model to transformers.)
mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use common::dense::{argmax, logprobs, same_bits, AsDevice};
use common::fixed;
use common::qwen4::{artifact, stock, BOTH, SEED};
use common::slots::apart;
use serde_json::{json, Value};
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::backend_v3::{Elem, V3Call, V3Op};
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, HostDraftConfig, HostDrafter, HostDrafterFactory,
    RouterConfig,
};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{HostStatePool, PoolConfig, SamplingParams};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::convert::qwen4 as checkpoint;
use sparkplug_format::fixture::{parts::Parts, qwen4 as fx, wide, VOCAB};
use sparkplug_format::{convert, ConvertOptions, MemStore};
use sparkplug_models::dense::MAX_CONTEXT_CAP;
use sparkplug_models::model_from_store;
use sparkplug_models::qwen4::{Artifact, BlockState, Config, Model, Qwen4Arch, MAX_DRAFTS};

const CAPACITY: u64 = 256;
/// The last block with an index.
const LAST_SPARSE: usize = 4;

/// NVIDIA's release of the same model, converted once: the experts of its blocks in NVFP4.
fn nvfp4() -> &'static Arc<MemStore> {
    static NVFP4: OnceLock<Arc<MemStore>> = OnceLock::new();
    NVFP4.get_or_init(|| Arc::new(MemStore::from_bytes(&artifact(RecipeId::NVFP4)).unwrap()))
}

/// The tokens that the draft layer of [`listed`] drafts from.
fn list() -> Vec<TokenId> {
    (0..256).map(|i| 2 * i + 1).collect()
}

/// The stock artifact again, converted with a list of tokens for its draft layer.
fn listed() -> &'static Arc<MemStore> {
    static LISTED: OnceLock<Arc<MemStore>> = OnceLock::new();
    LISTED.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("list.json");
        std::fs::write(&file, json!(list()).to_string()).unwrap();
        let checkpoint = fx::write_checkpoint(dir.path(), SEED, checkpoint::Form::Fp8).unwrap();
        let options = ConvertOptions::new(checkpoint, dir.path().join("listed.splug"));
        let report = convert(&ConvertOptions { recipe: RecipeId::FP8, shortlist: Some(file), ..options }).unwrap();
        Arc::new(MemStore::open(&report.output).unwrap())
    })
}

/// Models as wide as the released ones, in FP8 and in NVFP4: two blocks, one with each mixer, and the
/// draft layer. Their indexes keep two groups.
fn released_widths() -> &'static [Arc<MemStore>; 2] {
    static WIDE: OnceLock<[Arc<MemStore>; 2]> = OnceLock::new();
    WIDE.get_or_init(|| {
        let mut params = wide::qwen4();
        params["sparse_attention"]["index"]["budget"] = json!(8);
        [RecipeId::FP8, RecipeId::NVFP4].map(|recipe| Arc::new(MemStore::from_bytes(&wide::artifact(&params, recipe, SEED).unwrap()).unwrap()))
    })
}

/// The program of the stock artifact: the trunk, and two drafts a step.
fn arch() -> Qwen4Arch {
    drafting(stock())
}

/// The program of any artifact, with all the drafts its draft layer can make.
fn drafting(store: &MemStore) -> Qwen4Arch {
    Qwen4Arch::from_store(store).unwrap().with_drafts(MAX_DRAFTS).unwrap()
}

/// The program of any artifact as a model opens: without the draft layer.
fn trunk_of(store: &MemStore) -> Qwen4Arch {
    Qwen4Arch::from_store(store).unwrap()
}

/// The program of the stock artifact as it opens.
fn trunk() -> Qwen4Arch {
    trunk_of(stock())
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

/// The reference model of `store`, with rows of `e`, says `tokens`; `sparse` is the block whose index it
/// tells of.
fn say(store: &MemStore, e: Elem, tokens: &[TokenId], sparse: usize) -> Said {
    let table = Artifact::open(store).unwrap();
    let model = table.model_with_rows(e).unwrap();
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

/// What the stock model says of [`tokens`], with rows of `e`.
fn said(e: Elem) -> &'static Said {
    static SAID: [OnceLock<Said>; 2] = [OnceLock::new(), OnceLock::new()];
    SAID[(e == Elem::Bf16) as usize].get_or_init(|| say(stock(), e, &tokens(), LAST_SPARSE))
}

/// What the reference's draft layer makes of a text. Of every token but the last: its streams after it,
/// its guess at the token after the next, and from its own streams the guess at the one after that. It
/// guesses one of a `list` of tokens, if there is one.
struct Guessed {
    streams: Vec<Vec<f32>>,
    chained: Vec<Vec<f32>>,
    drafts: Vec<[TokenId; 2]>,
}

fn guess(store: &MemStore, said: &Said, tokens: &[TokenId], list: Option<&[TokenId]>) -> Guessed {
    let layer = Artifact::open(store).unwrap().draft_layer().unwrap();
    let (mut st, mut out) = (layer.start(), Guessed { streams: vec![], chained: vec![], drafts: vec![] });
    let best = |h: &[f32]| {
        let logits = layer.logits(&said.model, h);
        let Some(list) = list else { return argmax(&logits) };
        list[argmax(&list.iter().map(|&t| logits[t as usize]).collect::<Vec<_>>()) as usize]
    };
    for (h, &next) in said.streams.iter().zip(&tokens[1..]) {
        let h = layer.step(&said.model, &mut st, h, next).unwrap();
        let first = best(&h);
        let chained = layer.step(&said.model, &mut st.clone(), &h, first).unwrap();
        out.drafts.push([first, best(&chained)]);
        out.streams.push(h);
        out.chained.push(chained);
    }
    out
}

/// What the stock model's draft layer makes of [`tokens`].
fn guessed() -> &'static Guessed {
    static GUESSED: OnceLock<Guessed> = OnceLock::new();
    GUESSED.get_or_init(|| guess(stock(), said(Elem::F32), &tokens(), None))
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
            ids: alloc(4 * (CAPACITY + 1)).dev,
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
        let bound = arch.bind(store, &scratch, store.recipe()).unwrap();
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
        self.values("streams")
    }

    /// A scratch buffer of rows.
    fn values(&mut self, name: &str) -> Vec<f32> {
        let (b, elem) = (self.scratch(name), self.elem);
        if elem == Elem::F32 {
            f32_slice(&b)
        } else {
            bf16_slice_to_f32(&b)
        }
    }

    fn ctl(&mut self) -> SpkStepCtl {
        SpkStepCtl::from_bytes(&self.read(self.scratch.control.ctl, SpkStepCtl::BYTES as u64))
    }

    fn put_ctl(&mut self, ctl: &SpkStepCtl) {
        self.b.write(self.scratch.control.ctl, &ctl.to_bytes()).unwrap();
    }

    fn put_u32s(&mut self, at: Dev, v: &[u32]) {
        self.b.write(at, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }

    fn emit(&mut self, k: usize, part: StepPart, drafter: Drafter) {
        self.bound.emit_step(StepShape { entries: 1, k: k as u8, head: HeadMode::Full, part, drafter }, &mut self.b).unwrap();
    }

    /// A step whose tokens the host samples: the trunk's part over `window`, and the rest with `sampled`
    /// for the tokens after its rows.
    fn step(&mut self, position: u64, ring_base: u32, window: &[TokenId], sampled: &[TokenId], drafter: Drafter) -> SpkStepCtl {
        let k = window.len() - 1;
        let mut ctl = SpkStepCtl { position, ring_base, rows: 1 + k as u32, k_drafts: k as u32, ..Default::default() };
        ctl.window_ids[..=k].copy_from_slice(window);
        self.put_ctl(&ctl);
        self.emit(k, StepPart::TargetOnly, drafter);
        self.put_u32s(self.bound.outputs().sampled, sampled);
        self.emit(k, StepPart::DraftOnly, drafter);
        self.ctl()
    }

    /// The first `n` tokens of `text` one by one, with the draft layer keeping up but drafting nothing.
    /// Returns the ring entry they end in.
    fn follow(&mut self, text: &[TokenId], n: usize) -> u32 {
        (0..n).fold(0, |base, p| self.step(p as u64, base, &text[p..=p], &text[p + 1..p + 2], Drafter::Track).ring_base)
    }

    /// A pass over `text` from `start` on, for a request that speculates: behind its ids is the token that
    /// follows.
    fn pass(&mut self, text: &[TokenId], start: usize, len: usize, [ring_in, ring_out]: [u32; 2]) {
        self.put_u32s(self.scratch.control.ids, &text[start..=start + len]);
        let rows = PrefillRows { start: start as u64, len: len as u32, checkpoints: GridBitmap(0), ring_in, ring_out, mtp: true };
        self.bound.emit_prefill(rows, &mut self.b).unwrap();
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
        self.put_ctl(&ctl);
        self.emit(tokens.len() - 1, StepPart::TargetOnly, Drafter::Off);
        assert_eq!(self.ctl().flags_out, 0);
        self.logits(tokens.len())
    }
}

/// Gate G-QW2. Every token's streams after the last block and its scores are the reference model's, bit
/// for bit, and so are the rows of the n-gram table and the groups it attends to: with FP32 rows, and
/// with BF16 rows a reference's that rounds where they do. Against transformers itself FP32 rows are as
/// far off as `tests/qwen4.rs` says.
#[test]
fn the_program_is_the_reference_model() {
    let golden: Value = serde_json::from_str(include_str!("data/qwen4_moe_ref.json")).unwrap();
    let ints = |key: &str| golden[key].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>();
    assert_eq!(ints("tokens"), tokens()[..44].iter().map(|&t| t as usize).collect::<Vec<_>>());
    for e in BOTH {
        let (want, mut s) = (said(e), Slot::new(trunk(), e));
        let mut worst = 0f64;
        for (p, &t) in tokens().iter().enumerate() {
            let logits = s.window(p as u64, p as u32 % 2, &[t]).remove(0);
            let streams = s.streams();
            // The scratch of a step holds a pass; its first row is the token.
            let streams = &streams[..want.streams[p].len()];
            assert!(same_bits(streams, &want.streams[p]), "{e:?}: the streams of position {p} are up to {} off", apart(streams, &want.streams[p]));
            assert!(same_bits(&logits, &want.logits[p]), "{e:?}: the scores of position {p} are up to {} off", apart(&logits, &want.logits[p]));
            let rows = s.scratch("ngram_rows").chunks(8).take(want.rows[p].len()).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!(rows, want.rows[p], "the n-grams that end at {p}");
            let most = fx::IDX_BUDGET / fx::IDX_GROUP;
            let groups = s.scratch("groups").chunks(4).take(most).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!(groups.into_iter().filter(|&g| g != u32::MAX).collect::<Vec<_>>(), want.groups[p], "{e:?}: what position {p} attends to");
            if let Some(i) = ints("positions").iter().position(|&q| q == p) {
                let far = |(&id, w): (&usize, &Value)| (logits[id] as f64 - w.as_f64().unwrap()).abs();
                worst = ints("ids").iter().zip(golden["logits"][i].as_array().unwrap()).map(far).fold(worst, f64::max);
            }
        }
        eprintln!("{e:?}: the program is the reference over {} tokens; against transformers {}: at most {worst:.2e}", tokens().len(), golden["commit"]);
        assert!(e == Elem::Bf16 || worst < 1e-4, "{worst}");
    }
}

/// Prompt passes of any lengths compute what decoding computes, and leave the same slot: the ring entry
/// a pass ends in, the KV rows and index keys, and at the positions of the grid the state to come back
/// to.
#[test]
fn passes_of_any_length_are_decoding() {
    let tokens = tokens();
    for e in BOTH {
        let mut one = Slot::new(trunk(), e);
        let mut entries = vec![];
        for (p, &t) in tokens.iter().enumerate() {
            one.window(p as u64, p as u32 % 2, &[t]);
            entries.push(one.entry((p as u32 + 1) % 2));
        }
        let kept = one.committed(tokens.len() as u64);
        for passes in [vec![150], vec![64, 86], vec![1, 2, 130, 17], vec![63, 66, 21]] {
            let (mut s, mut p) = (Slot::new(trunk(), e), 0);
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
            let mut s = Slot::new(trunk(), e);
            s.prefill(0, &truth[..start], [0, 1], 0);
            more.iter().enumerate().map(|(i, &t)| s.window((start + i) as u64, (1 + i as u32) % 2, &[t]).remove(0)).collect::<Vec<_>>()
        };
        let mut s = Slot::new(trunk().with_window(window), e);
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
        // The windows' own rows are the reference's, too.
        let last = s.window(p as u64, base, &truth[p..p + 1]).remove(0);
        assert!(same_bits(&last, &said(e).logits[p]));
    }
}

/// With BF16 rows, a device's, the scores move by hundredths of what they are apart from each other.
#[test]
fn rows_in_bf16_are_close() {
    let (mut worst, mut moved, mut total) = (0f32, 0f64, 0f64);
    for (got, want) in said(Elem::Bf16).logits.iter().zip(&said(Elem::F32).logits) {
        worst = worst.max(apart(got, want));
        let mean = want.iter().sum::<f32>() / got.len() as f32;
        for (a, b) in got.iter().zip(want) {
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
    engine_on(ReferenceBackend::new(), weights, arch, slots, max_prefill_rows, host)
}

fn engine_on(
    mut backend: impl Backend + 'static,
    weights: Arc<MemStore>,
    arch: Arc<dyn ModelArch>,
    slots: u32,
    max_prefill_rows: u32,
    host: Option<HostDrafterFactory>,
) -> Engine {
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

/// The stock model's greedy continuation of `prompt` by the reference, and its scores of every token of it.
fn greedy(prompt: &[TokenId], n: usize) -> (Vec<TokenId>, Vec<Vec<f32>>) {
    greedy_of(stock(), prompt, n)
}

/// The same of the model in `store`.
fn greedy_of(store: &MemStore, prompt: &[TokenId], n: usize) -> (Vec<TokenId>, Vec<Vec<f32>>) {
    let table = Artifact::open(store).unwrap();
    let (model, mut streams, mut out) = (table.model().unwrap(), vec![], (vec![], vec![]));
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

/// Steps over `text` from position `p` and ring entry `base` on, up to its last few tokens: windows whose
/// drafts the text confirms or does not, by turns, with one or two drafts after each. The scores of every
/// accepted row are the reference's, bit for bit, and with FP32 rows so are the draft layer's streams and its
/// drafts. Returns the position and the ring entry it ends in, and how many steps it took.
fn steps_of_the_reference(s: &mut Slot, text: &[TokenId], (said, guessed): (&Said, &Guessed), mut p: usize, mut base: u32) -> (usize, u32, usize) {
    // The drafts in a window, and how many of them the text confirms.
    const WINDOWS: [(usize, usize); 6] = [(0, 0), (1, 0), (2, 1), (2, 2), (1, 1), (2, 0)];
    let mut steps = 0;
    while p + 4 < text.len() {
        let (k, kept) = WINDOWS[steps % WINDOWS.len()];
        let mut window = text[p..=p + k].to_vec();
        window[1 + kept..].iter_mut().for_each(|t| *t = (*t + 9) % 480);
        let n = 1 + steps / 6 % 2;
        let ctl = s.step(p as u64, base, &window, &text[p + 1..p + 2 + k], Drafter::Draft(n as u8));
        let from = p + kept;
        assert_eq!((ctl.position as usize, ctl.commit_row as usize, ctl.window_ids[0]), (from + 1, kept, text[from + 1]));
        for (r, got) in s.logits(1 + kept).iter().enumerate() {
            assert!(same_bits(got, &said.logits[p + r]), "{:?}: the scores of position {} are up to {} off", s.elem, p + r, apart(got, &said.logits[p + r]));
        }
        if s.elem == Elem::F32 {
            let streams = if n == 1 { &guessed.streams[from] } else { &guessed.chained[from] };
            let got = &s.values("draft_streams")[..streams.len()];
            assert!(same_bits(got, streams), "{n} drafts after position {from}: the streams are up to {} off", apart(got, streams));
            assert_eq!(ctl.window_ids[1..=n], guessed.drafts[from][..n], "after position {from}");
        }
        (p, base, steps) = (from + 1, ctl.ring_base, steps + 1);
    }
    (p, base, steps)
}

/// The draft layer drafts what the reference's does, bit for bit in what it computes: the second draft
/// of a step from its own streams, too, and whatever the steps before refused. And refused drafts
/// leave nothing in the slot: after 150 tokens its KV rows, its index keys and its ring entry, with the
/// window of the n-gram layer in it, are those of steps that drafted nothing.
#[test]
fn it_drafts_what_the_reference_does_and_leaves_no_trace() {
    let text = tokens();
    for e in BOTH {
        let mut s = Slot::new(arch(), e);
        let (p, base, steps) = steps_of_the_reference(&mut s, &text, (said(e), guessed()), 0, 0);
        assert!(steps > 70 && p + 4 >= text.len(), "{steps} steps to {p}");
        let mut calm = Slot::new(arch(), e);
        let end = calm.follow(&text, p);
        assert!(s.committed(p as u64) == calm.committed(p as u64), "{e:?}: the rows and keys of the slot");
        assert!(s.entry(base) == calm.entry(end), "{e:?}: the state");
    }
}

/// An artifact can list the tokens its draft layer drafts (`convert --shortlist`). A draft is then the best
/// of these, by their rows of the model's own head; and drafts from a list change the answer as little.
#[test]
fn it_drafts_from_a_list_of_tokens() {
    let text = tokens();
    let (want, all) = (guess(listed(), said(Elem::F32), &text, Some(&list())), guessed());
    let others = want.drafts.iter().zip(&all.drafts).filter(|(a, b)| a != b).count();
    assert!(want.drafts.iter().flatten().all(|t| t % 2 == 1) && others > 50, "{others} pairs of drafts are others");
    let mut s = Slot::of(listed(), drafting(listed()), Elem::F32);
    let (_, _, steps) = steps_of_the_reference(&mut s, &text, (said(Elem::F32), &want), 0, 0);
    assert!(steps > 70, "{steps}");
    let prompt = &text[..70];
    speculates(listed(), &cold(listed()), prompt, &greedy(prompt, ANSWER).0, &[(1, OWN, 512), (2, MIXED, 512)]);
}

/// NVIDIA's release runs from its own codes: after a pass the scores and the drafts of steps are, bit for
/// bit, those of the reference model on the weights that the codes stand for. (`tests/qwen4.rs` has it that
/// these are the checkpoint's.) They are near those of FP8, and not the same.
#[test]
fn it_runs_an_nvfp4_release() {
    let text = tokens();
    let want = say(nvfp4(), Elem::F32, &text, LAST_SPARSE);
    let guessed = guess(nvfp4(), &want, &text, None);
    let mut s = Slot::of(nvfp4(), drafting(nvfp4()), Elem::F32);
    s.pass(&text, 0, 64, [0, 1]);
    let (_, _, steps) = steps_of_the_reference(&mut s, &text, (&want, &guessed), 64, 1);
    assert!(steps > 35, "{steps}");

    let (mut moved, mut total) = (0f64, 0f64);
    for (a, b) in want.logits.iter().zip(&said(Elem::F32).logits) {
        let mean = b.iter().sum::<f32>() / b.len() as f32;
        a.iter().zip(b).for_each(|(a, b)| (moved, total) = (moved + ((a - b) as f64).powi(2), total + ((b - mean) as f64).powi(2)));
    }
    let relative = (moved / total).sqrt();
    eprintln!("NVFP4 experts move the scores by {:.1} % of their spread", 100.0 * relative);
    assert!(0.01 < relative && relative < 0.7, "{relative}");
}

/// As wide as the released models, in FP8 and in NVFP4, the program is the reference too: over a pass that
/// fills the indexes past their budget, then in steps with drafts.
#[test]
fn at_the_released_widths_it_is_the_reference_model_too() {
    let text = &tokens()[..32];
    for (store, e) in released_widths().iter().flat_map(|s| BOTH.map(|e| (s, e))) {
        let want = say(store, e, text, 1);
        let guessed = guess(store, &want, text, None);
        let picked = &want.groups[13..];
        assert!(picked.iter().all(|g| g.len() == 2) && picked.iter().any(|g| *g != picked[0]), "the index has nothing to choose: {picked:?}");
        let mut s = Slot::of(store, drafting(store), e);
        s.pass(text, 0, 13, [0, 1]);
        let (p, _, steps) = steps_of_the_reference(&mut s, text, (&want, &guessed), 13, 1);
        assert!(steps >= 8 && p >= 28, "{steps} steps to {p}");
    }
}

/// Passes over a prompt leave the draft layer where decoding leaves it, and the drafts of the step after
/// them are the reference's.
#[test]
fn passes_leave_the_draft_layer_where_decoding_does() {
    let (text, want) = (tokens(), guessed());
    for e in BOTH {
        for passes in [vec![60], vec![64, 22], vec![1, 2, 30, 17], vec![63, 3], vec![1]] {
            let (mut s, mut calm, mut p) = (Slot::new(arch(), e), Slot::new(arch(), e), 0);
            let ring = s.view.ring_entries;
            for (i, &len) in (0..).zip(&passes) {
                s.pass(&text, p, len, [i % ring, (i + 1) % ring]);
                p += len;
            }
            let (base, end) = (passes.len() as u32 % ring, calm.follow(&text, p));
            assert!(s.committed(p as u64) == calm.committed(p as u64), "{e:?}, passes {passes:?}: the rows and keys of the slot");
            assert!(s.entry(base) == calm.entry(end), "{e:?}, passes {passes:?}: the state");
            let ctl = s.step(p as u64, base, &text[p..=p], &text[p + 1..p + 2], Drafter::Draft(2));
            assert_eq!((ctl.position as usize, ctl.window_ids[0]), (p + 1, text[p + 1]));
            if e == Elem::F32 {
                assert_eq!(ctl.window_ids[1..3], want.drafts[p], "passes {passes:?}");
                assert!(same_bits(&s.values("draft_streams")[..want.chained[p].len()], &want.chained[p]), "passes {passes:?}");
            }
        }
    }
}

/// A step whose tokens the host samples again, because the device's draw did not fit, is the step the
/// host would have sampled at once. The device's attempt has drafted by then, from both drafts accepted,
/// which is as far along the ring as a chained pass gets; the state before the window is still there.
#[test]
fn a_step_done_again_is_the_step_done_once() {
    let prompt = &tokens()[..30];
    let (answer, _) = greedy(prompt, 4);
    let text = [prompt, &answer].concat();
    for e in BOTH {
        // The passes over a prompt end before its last token, the first step's.
        let begun = || {
            let mut s = Slot::new(arch(), e);
            s.pass(&text, 0, 29, [0, 1]);
            s
        };
        let (mut once, mut again) = (begun(), begun());
        let step = |s: &mut Slot, pre: &SpkStepCtl, first: StepPart, sampled: &[TokenId]| {
            let k = pre.k_drafts as usize;
            let before = s.entry(pre.ring_base);
            s.put_ctl(pre);
            s.emit(k, first, Drafter::Draft(2));
            assert!(s.entry(pre.ring_base) == before, "{e:?}: the state before the window");
            if first == StepPart::Whole {
                assert_eq!(s.ctl().n_emit as usize, 1 + k, "the device keeps every row");
                s.put_ctl(pre);
            }
            s.put_u32s(s.bound.outputs().sampled, sampled);
            s.emit(k, StepPart::DraftOnly, Drafter::Draft(2));
            let ctl = s.ctl();
            (ctl, (ctl.to_bytes(), s.committed(ctl.position), s.entry(ctl.ring_base)))
        };
        // The prompt's last token, for which the host draws another than the device; the same step again, with
        // the device's; and a window of which the device keeps every row and the host two.
        let other = (answer[0] + 1) % 480;
        let steps = [(29, 1, vec![other], 1), (29, 1, vec![answer[0]], 1), (30, 2, vec![answer[1], other, other], 2)];
        for (position, ring_base, sampled, n_emit) in steps {
            let rows = sampled.len();
            let mut pre = SpkStepCtl { position, ring_base, rows: rows as u32, k_drafts: rows as u32 - 1, ..Default::default() };
            pre.window_ids[..rows].copy_from_slice(&text[position as usize..][..rows]);
            let (_, got) = step(&mut again, &pre, StepPart::Whole, &sampled);
            let (ctl, want) = step(&mut once, &pre, StepPart::TargetOnly, &sampled);
            assert_eq!((ctl.n_emit, ctl.ring_base), (n_emit, (pre.ring_base + n_emit) % 5));
            assert!(got == want, "{e:?}: {rows} rows at {position} with {sampled:?}");
        }
    }
}

/// What becomes of a draft on its way into the control block.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Draft {
    Right,
    Wrong,
    /// It stays what the draft layer said.
    Own,
}
use Draft::*;

/// Every way two drafts can go, one pair after another.
const MIXED: &[[Draft; 2]] = &[[Right, Right], [Right, Wrong], [Wrong, Right], [Right, Right], [Wrong, Wrong], [Right, Own], [Own, Own]];

/// The reference backend, rewriting drafts by a pattern over the steps: random weights draft the right
/// token too seldom to show what an accepted draft does. It has to see every launch as it runs, so it
/// captures no graph.
struct Scripted {
    b: ReferenceBackend,
    /// A prompt and the answer to it.
    text: Vec<TokenId>,
    pattern: &'static [[Draft; 2]],
    /// The control block, and the verifications so far.
    ctl: Dev,
    steps: usize,
}

impl Backend for Scripted {
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        self.b.launch_v3(call)?;
        let V3Call::DraftHead(a) = call else { return Ok(()) };
        let j = (0..2).find(|&j| a.out == self.ctl + SpkStepCtl::window_id_offset(1 + j)).expect("a draft goes into the window");
        let mut ctl = vec![0; SpkStepCtl::BYTES];
        self.b.read(self.ctl, &mut ctl)?;
        // The newest token is at `position`.
        let at = SpkStepCtl::from_bytes(&ctl).position as usize + 1 + j;
        let token = match (self.pattern[self.steps % self.pattern.len()][j], self.text.get(at)) {
            (Right, Some(&t)) => t,
            (Wrong, Some(&t)) => (t + 1) % 480,
            _ => return Ok(()),
        };
        self.b.write(a.out, &token.to_le_bytes())
    }
    fn supports_v3(&self, op: V3Op) -> bool {
        self.b.supports_v3(op)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        if let KernelCall::SampleVerify(a) = call {
            self.ctl = a.ctl;
            self.steps += (a.ops & SPK_SV_VERIFY != 0) as usize;
        }
        self.b.launch(call)
    }
    fn caps(&self) -> &DeviceCaps {
        self.b.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.b.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.b.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.b.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.b.copy(dst, src)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("drafts are rewritten launch by launch".into()))
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.b.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.b.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.b.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.b.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.b.read(src, out)
    }
    fn has_dense_kernels(&self) -> bool {
        self.b.has_dense_kernels()
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        self.b.launch_dense(call)
    }
}

/// An engine whose drafts go by `pattern` along `text`. If they stay its own, its steps are replays of graphs.
fn scripted(store: &Arc<MemStore>, arch: Qwen4Arch, rows: u32, text: Vec<TokenId>, pattern: &'static [[Draft; 2]]) -> Engine {
    if pattern == OWN {
        return engine_of(store.clone(), Arc::new(arch), 1, rows, None);
    }
    let b = Scripted { b: ReferenceBackend::new(), text, pattern, ctl: 0, steps: 0 };
    engine_on(b, store.clone(), Arc::new(arch), 1, rows, None)
}

/// New tokens of the answers that speculation must not change.
const ANSWER: usize = 150;
/// What each pair of drafts becomes: nothing but what the draft layer says, or what the answer has.
const OWN: &[[Draft; 2]] = &[[Own, Own]];
const RIGHT: &[[Draft; 2]] = &[[Right, Right]];

/// Speculation says what decoding says: the greedy answer `want` to `prompt`, for each K, pattern of
/// drafts and length of a pass in `runs`, side by side. And the next turn goes on from a checkpoint a
/// window left, and says what it says on `plain`, an engine that never speculated.
fn speculates(store: &Arc<MemStore>, plain: &Engine, prompt: &[TokenId], want: &[TokenId], runs: &[(u8, &'static [[Draft; 2]], u32)]) {
    let arch = || drafting(store);
    let text = [prompt, want].concat();
    let next = [&text[..], &tokens()[90..100]].concat();
    let request = |k| GenerateRequest { k: Some(k), ..fixed(&next, 6) };
    let after = answer(&plain.submit(request(0)).unwrap().collect_blocking()).0;
    let run = &|(k, pattern, rows): (u8, &'static [[Draft; 2]], u32)| {
        let e = scripted(store, arch(), rows, text.clone(), pattern);
        let events = e.submit(GenerateRequest { k: Some(k), ..fixed(prompt, want.len() as u32) }).unwrap().collect_blocking();
        assert_eq!(answer(&events), (want.to_vec(), 0), "K = {k}, {pattern:?}, passes of {rows}");
        let steps = events.iter().filter(|e| matches!(e, Event::Tokens { .. })).count();
        let (drafted, accepted) = ([0, 1].map(|p| e.telemetry().mtp_drafted(p)), [0, 1].map(|p| e.telemetry().mtp_accepted(p)));
        eprintln!("K = {k}, {pattern:?}: {} tokens in {steps} steps, {accepted:?} of {drafted:?} drafts accepted", want.len());
        assert!(drafted[0] > 0 && (drafted[1] > 0) == (k > 1), "{drafted:?}");
        assert_eq!(e.stats().graph_programs > 0, pattern == OWN);
        if pattern == RIGHT {
            // The first step has the prompt's last token alone. After it every window but the last is full.
            assert_eq!(steps, 1 + (want.len() - 1).div_ceil(1 + k as usize));
        }
        // From the last position of the grid, which a row within a window has left.
        let kept = (text.len() - 1) as u32 / 64 * 64;
        assert_eq!(answer(&e.submit(request(k)).unwrap().collect_blocking()), (after.clone(), kept), "K = {k}, {pattern:?}: the next turn");
    };
    std::thread::scope(|s| runs.iter().for_each(|&r| drop(s.spawn(move || run(r)))));
}

/// An engine that has said nothing yet.
fn cold(store: &Arc<MemStore>) -> Engine {
    engine_of(store.clone(), Arc::new(trunk_of(store)), 1, 512, None)
}

/// Over 150 tokens, with the draft layer's own drafts and with scripted ones, accepted and refused in
/// every way, the engine says what the reference model says.
#[test]
fn speculation_changes_no_token() {
    let prompt = &tokens()[..70];
    let want = greedy(prompt, ANSWER).0;
    let runs = [(1, OWN, 512), (2, OWN, 7), (1, RIGHT, 7), (2, RIGHT, 512), (1, MIXED, 512), (2, MIXED, 512), (2, MIXED, 7)];
    speculates(stock(), &cold(stock()), prompt, &want, &runs);
}

/// And so it does on NVIDIA's release.
#[test]
fn speculation_changes_no_token_of_an_nvfp4_release() {
    let prompt = &tokens()[..70];
    let want = greedy_of(nvfp4(), prompt, ANSWER).0;
    assert_ne!(want, greedy(prompt, ANSWER).0, "the same answer from other weights");
    speculates(nvfp4(), &cold(nvfp4()), prompt, &want, &[(1, MIXED, 512), (2, MIXED, 7), (2, OWN, 512)]);
}

/// And at the released widths, against an engine that does not speculate.
fn speculates_at_the_released_widths(store: &Arc<MemStore>) {
    let (prompt, plain) = (&tokens()[..20], cold(store));
    let want = answer(&plain.submit(fixed(prompt, ANSWER as u32)).unwrap().collect_blocking()).0;
    speculates(store, &plain, prompt, &want, &[(1, MIXED, 512), (2, MIXED, 512)]);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes; run it with --release")]
fn speculation_changes_no_token_at_the_released_widths() {
    speculates_at_the_released_widths(&released_widths()[0]);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes; run it with --release")]
fn speculation_changes_no_token_of_an_nvfp4_release_at_its_widths() {
    speculates_at_the_released_widths(&released_widths()[1]);
}

/// With rows as a device has them, and tokens that K14 draws, or the host, or the host where K14's draw
/// keeps more tokens than it has room for: over 150 tokens the answer is that of decoding.
#[test]
fn speculation_changes_no_drawn_token() {
    let prompt = &tokens()[..70];
    let drawn = SamplingParams { temperature: 0.9, min_p: 0.02, seed: 5, ..Default::default() };
    let wide = SamplingParams { temperature: 1.0, min_p: 0.005, seed: 5, ..Default::default() };
    let run = &|(sampling, logprobs): (SamplingParams, Option<u8>)| {
        let ask = |e: Engine, k| {
            let r = GenerateRequest { sampling: sampling.clone(), logprobs, k: Some(k), ..fixed(prompt, ANSWER as u32) };
            answer(&e.submit(r).unwrap().collect_blocking()).0
        };
        let bf16 = || arch().with_rows(Elem::Bf16);
        let want = ask(engine(Arc::new(bf16()), 1, 512, None), 0);
        let text = [prompt, &want].concat();
        for k in [1, 2] {
            assert_eq!(ask(scripted(stock(), bf16(), 512, text.clone(), MIXED), k), want, "K = {k}, {sampling:?}, {logprobs:?}");
        }
    };
    let runs = [(SamplingParams::greedy(), None), (drawn.clone(), None), (drawn, Some(2)), (wide, None)];
    std::thread::scope(|s| runs.into_iter().for_each(|r| drop(s.spawn(move || run(r)))));
}

/// A step in parts, for a host that samples: the target's part leaves the readout and the logits, the
/// head's the logits again, and the last verifies the tokens the host wrote. Together they are the
/// whole step.
#[test]
fn the_parts_of_a_step_make_the_whole() {
    let (start, drafts) = (20, tokens()[20..24].to_vec());
    let run = |parts: &[StepPart]| {
        let mut s = Slot::new(trunk().with_window(WindowLimits::for_k(3).unwrap()), Elem::Bf16);
        s.prefill(0, &tokens()[..start], [0, 1], 0);
        let mut ctl = SpkStepCtl { position: start as u64, ring_base: 1, rows: 4, k_drafts: 3, ..Default::default() };
        ctl.window_ids[..4].copy_from_slice(&drafts);
        s.put_ctl(&ctl);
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
    let needed = |a: &Qwen4Arch, recipe: RecipeId| -> Listed {
        let list = a.required_tensors(recipe);
        let set: Listed = list.iter().map(|t| (t.role as u16, t.layer, t.format as u16, t.shape.clone())).collect();
        assert_eq!(set.len(), list.len());
        set
    };
    for store in [stock(), nvfp4()] {
        let held: Listed = store.tensors().iter().map(|t| (t.role, block(t.layer), t.format, t.dims().to_vec())).collect();
        assert_eq!(needed(&arch(), store.recipe()), held);
    }

    let all: Value = serde_json::from_str(include_str!("../../sparkplug-format/tests/data/qwen4_35b_a3b.json")).unwrap();
    let r = &all["Qwen/Qwen4-35B-A3B-FP8"];
    let bytes = |v: &Value| serde_json::to_vec(v).unwrap();
    let params = bytes(&checkpoint::Config::read(&bytes(&r["config"]), Some(&bytes(&r["generation_config"]))).unwrap().to_canonical());
    let released = Qwen4Arch::from_config(Config::from_params(&params).unwrap()).unwrap();
    for recipe in [RecipeId::FP8, RecipeId::NVFP4] {
        let plan = tensors(&Dims::from_params(&params).unwrap(), recipe, None, None).unwrap();
        let planned: Listed = plan.iter().map(|t| (t.role as u16, block(t.layer), t.format as u16, t.shape.clone())).collect();
        assert_eq!((planned.len(), needed(&released, recipe)), (660, planned));
    }

    // The bytes the reference model counts (`Config::token_bytes` and `checkpoint_bytes`), the latter up to
    // a whole line of a device.
    let c = &released.config;
    let (token, entry) = (c.token_bytes() as u64, c.checkpoint_bytes() as u64);
    let slot = |drafts| {
        let g = released.clone().with_rows(Elem::Bf16).with_drafts(drafts).unwrap().state_geometry();
        assert_eq!((g.kv_layers, g.checkpoint_grid), (1, 64));
        ((g.kv_row_bytes + g.index_key_bytes) as u64, g.recurrent_bytes, g.ring_entries)
    };
    assert_eq!(slot(0), (token, entry.next_multiple_of(128), 2));
    assert_eq!(slot(0), (21_120, 64_544_384, 2));
    // The draft layer is an eleventh attention: K and V, an index key for four tokens, and the keys of a
    // group that is not complete. Two drafts take an entry for the pass between them.
    assert_eq!((slot(1), slot(2)), ((23_232, 64_545_152, 3), (23_232, 64_545_152, 5)));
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
    assert!(said.contains("tiny_qwen4 in int4-fp8") && said.contains("a release's own weights (recipes fp8 and nvfp4)"), "{said}");
    let said = open(stock(), &RouterConfig { min_k: 2, ..Default::default() });
    assert!(said.contains("runs all routes"), "{said}");
    model_from_store(stock().as_ref(), &RouterConfig { pruning: false, ..Default::default() }).unwrap();

    // Parameters the arguments of a launch have no room for.
    type Edit = fn(&mut Config);
    let edits: [(Edit, &str); 5] = [
        (|c| c.attention.head_dim = 33, "heads of odd widths"),
        (|c| c.attention.index.dim = 34, "an index wider than the attention"),
        (|c| c.attention.index.group = 7, "whole bytes a token"),
        (|c| (c.attention.index.dim, c.attention.index.group) = (24, 3), "groups are open where checkpoints are taken"),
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
    assert!(["tiny_qwen4", "draft_head (K13)", "gated_delta (K17)", "ngram_mix (K18)"].iter().all(|lacks| said.contains(lacks)), "{said}");

    // Nor does the program launch anything on one, for whoever drives it without an engine. It asks for the
    // draft head only if it drafts.
    let mut device = AsDevice::new(true);
    let rows = PrefillRows { start: 0, len: 4, checkpoints: GridBitmap(0), ring_in: 0, ring_out: 1, mtp: false };
    assert!(refusal(Slot::new(arch(), Elem::F32).bound.emit_prefill(rows, &mut device)).contains("draft_head (K13)"));
    let mut s = Slot::new(trunk(), Elem::F32);
    let said = refusal(s.bound.emit_prefill(rows, &mut device));
    let ops = [V3Op::EmbedStreams, V3Op::GatedDelta, V3Op::AttendGroups, V3Op::GroupIndex, V3Op::Experts, V3Op::NgramMix];
    assert!(ops.iter().all(|op| said.contains(&op.to_string())) && said.contains("on a device"), "{said}");
    assert!(!said.contains("draft_head"), "{said}");
    let shape = StepShape { entries: 1, k: 0, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Off };
    assert_eq!(refusal(s.bound.emit_step(shape, &mut device)), said);

    // And what a caller may ask of another program.
    let mut asked = |shape| refusal(s.bound.emit_step(shape, &mut s.b));
    assert!(asked(StepShape { k: 1, ..shape }).contains("K = 1 (at most 0)"));
    assert!(asked(StepShape { entries: 2, ..shape }).contains("a step program of 2 slots"));
    assert!(asked(StepShape { head: HeadMode::Screen, ..shape }).contains("no Q2 screen"));
    for drafter in [Drafter::Draft(1), Drafter::Track] {
        assert!(asked(StepShape { drafter, ..shape }).contains("the draft layer is not part of this program"));
    }
    assert!(refusal(s.bound.emit_prefill(PrefillRows { mtp: true, ..rows }, &mut s.b)).contains("the draft layer"));

    // More drafts than the ring has room for, or than there is a draft layer to make.
    let mut s = Slot::new(arch(), Elem::F32);
    let mut asked = |shape| refusal(s.bound.emit_step(shape, &mut s.b));
    assert!(asked(StepShape { drafter: Drafter::Draft(3), ..shape }).contains("3 drafts a step (at most 2)"));
    let mut s = Slot::new(arch().with_window(WindowLimits::with_ring(4, 6).unwrap()), Elem::F32);
    let said = refusal(s.bound.emit_step(StepShape { k: 4, drafter: Drafter::Draft(2), ..shape }, &mut s.b));
    assert!(said.contains("chained drafts after a window of 5 rows in a ring of 6 entries"), "{said}");
    assert!(refusal(arch().with_drafts(3).map(|_| ())).contains("tiny_qwen4: 3 drafts a step (at most 2)"));
    assert_eq!([arch(), arch().with_drafts(1).unwrap(), trunk()].map(|a| a.spec().max_k), [2, 1, 0]);
    assert_eq!(arch().with_drafts(0).unwrap().state_geometry(), trunk().state_geometry());
    let mut plain = arch().config;
    plain.draft = false;
    let plain = Qwen4Arch::from_config(plain).unwrap();
    assert_eq!((plain.spec().max_k, plain.state_geometry()), (0, trunk().state_geometry()));
    assert!(refusal(plain.with_drafts(1).map(|_| ())).contains("1 drafts a step (at most 0)"));
    let said = refusal(arch().bind(stock().as_ref(), &s.scratch, RecipeId::INT4_FP8).map(|_| ()));
    assert!(said.contains("binding recipe int4-fp8 to an artifact of recipe fp8"), "{said}");
}

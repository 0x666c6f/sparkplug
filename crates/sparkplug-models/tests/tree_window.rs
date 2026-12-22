//! TV-1…TV-10: draft trees verified in one pass over the trunk (docs/V2_SPEC_TREE.md §7.5), at seam
//! S2: the step program of the tiny hybrid fixture, emitted through [`TreeSink`] on the reference
//! backend. The engine does not run trees, so [`Seam`] drives the program as it would: prefill,
//! the first token's step, then a control block and a window record before every step.
//!
//! A tree's program stores the GDP state after every row whole, since any row may be another's parent,
//! where a chain's stores most as factors (`SPK_GDP_FACTOR_COMMIT`). So the host resets `commit_row`
//! before a tree's step — the state it starts from is whole — and a chain whose rows are compared with
//! a tree's runs through [`WholeStates`].
//!
//! The oracle is always the same program without a tree. A row of a tree computes what a chain
//! over its root path computes (TV-1); a step that accepts a path leaves the slot as K = 0 leaves
//! it after as many steps (TV-2); so a generation emits the tokens of K = 0 whatever its trees
//! hold (TV-3); the trees `sparkplug-spec` makes of the stock drafters' candidates among them
//! (TV-10). Comparisons are of bits. A backend that lowers the tree launches is held to these.
mod common;

use std::sync::Arc;

use common::{artifact, DENSE_SEED};
use sparkplug_core::arch::{
    BoundArch, ControlAddrs, Drafter, GridBitmap, HeadMode, Limits, ModelArch, PrefillRows, ScratchMap, StateGeometry, StepPart, StepShape, WindowLimits,
};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{HeadConfig, RouterConfig};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::numerics::{f32_slice, uniform_at};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::sampler::sample_logits;
use sparkplug_core::speculation::WindowShape;
use sparkplug_core::tree::{SpkTreeWindow, TreeSink};
use sparkplug_core::{SamplingParams, WeightStore};
use sparkplug_format::MemStore;
use sparkplug_models::arch_with_window;
use sparkplug_spec::lookup::{LookupConfig, LookupIndex};
use sparkplug_spec::projection::{self, Head, StepModel};
use sparkplug_spec::tree::{DraftTree, Sources, TreeBuilder, SPK_TREE_WINDOW_BYTES};

const CAPACITY: u64 = 256;
const VOCAB: u32 = 512;
/// The tiny fixture selects 16 positions, so contexts around 16 tokens cross from "every visible
/// position" to a scored selection.
const PROMPTS: [usize; 4] = [5, 12, 15, 40];
const RECIPES: [RecipeId; 2] = [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4];

const R: u32 = SPK_TREE_ROOT;
/// Trees of up to 8 rows as parent rows. The first four fit the 4 rows the device's window kernels
/// compute exactly; the last is not laid out depth first.
const TREES: [(&str, &[u32]); 9] = [
    ("two first drafts", &[R, 0, 0]),
    ("a chain of two and a sibling", &[R, 0, 1, 0]),
    ("a sibling, then a chain of two", &[R, 0, 0, 2]),
    ("three first drafts", &[R, 0, 0, 0]),
    ("two chains side by side", &[R, 0, 1, 2, 0, 4, 5]),
    ("a comb", &[R, 0, 0, 1, 1, 3, 3]),
    ("a fork in every row", &[R, 0, 1, 1, 0, 4, 4]),
    ("a deep chain with siblings behind it", &[R, 0, 1, 2, 3, 0, 1, 2]),
    ("breadth first", &[R, 0, 0, 1, 2, 3, 4, 6]),
];

/// A pseudo-random number below `n`, the `i`-th of stream `seed`.
fn below(seed: u64, i: u64, n: u32) -> u32 {
    (uniform_at(seed ^ DENSE_SEED << 32, i) * n as f32) as u32
}

fn prompt_of(len: usize) -> Vec<TokenId> {
    // `<s>`, then regular tokens (the fixture's specials are 0..16).
    std::iter::once(1).chain((1..len as u64).map(|i| 16 + below(1, i, VOCAB - 16))).collect()
}

/// One slot of the tiny hybrid on the reference backend.
struct Seam {
    b: ReferenceBackend,
    bound: Box<dyn BoundArch>,
    control: ControlAddrs,
    /// Where the host writes the window record: one address for every step.
    record: Dev,
    geom: StateGeometry,
    view: SpkSlotView,
    _store: Arc<MemStore>,
}

/// The reference backend for a chain's program that stores every GDP state whole, as a tree's does:
/// states are compared by their bytes in the ring. It has no tree launches.
struct WholeStates<'a>(&'a mut ReferenceBackend);

impl Backend for WholeStates<'_> {
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        match call {
            KernelCall::GdpDecode(a) => {
                let whole = SpkGdpDecodeArgs { flags: a.flags & !SPK_GDP_FACTOR_COMMIT, ..**a };
                self.0.launch(&KernelCall::GdpDecode(&whole))
            }
            _ => self.0.launch(call),
        }
    }
    fn caps(&self) -> &DeviceCaps {
        self.0.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.0.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.0.free(buf)
    }
    fn adopt(&mut self, region: sparkplug_core::weights::HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.0.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.0.copy(dst, src)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.0.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.0.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.0.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.0.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.0.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.read(src, out)
    }
}

/// What a row of a window leaves: its logits, its KV row and indexer key in every trunk layer, and
/// the GDP state after it.
#[derive(PartialEq)]
struct RowOutput {
    logits: Vec<u8>,
    kv: Vec<Vec<u8>>,
    gdp: Vec<u8>,
}

/// What a step leaves for the next one: the token to feed, the context's KV rows and indexer keys
/// in every layer, the drafter's included, and the GDP state.
#[derive(PartialEq)]
struct SlotState {
    context_len: u64,
    next: TokenId,
    kv: Vec<Vec<u8>>,
    gdp: Vec<u8>,
}

/// A generation at K = 0, and the slot after each of its programs.
struct Truth {
    prompt: Vec<TokenId>,
    sampling: SamplingParams,
    /// The first token, then one per step.
    tokens: Vec<TokenId>,
    /// `states[i]`: the slot once `tokens[i]` is emitted. Then the drafts the MTP drafter makes.
    states: Vec<SlotState>,
    drafts: Vec<[TokenId; 2]>,
}

impl Seam {
    fn new(recipe: RecipeId) -> Seam {
        let store = Arc::new(MemStore::from_bytes(artifact(recipe)).unwrap());
        let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::for_k(7).unwrap()).unwrap();
        let mut b = ReferenceBackend::new();
        b.adopt(store.payload_region(), true).unwrap();
        let mut alloc = |bytes: u64, class| b.alloc(bytes, class).unwrap().dev;
        let control = ControlAddrs {
            ctl: alloc(SpkStepCtl::BYTES as u64, MemClass::Control),
            slot: alloc(SpkSlotView::BYTES as u64, MemClass::Control),
            ids: alloc(4 * (CAPACITY + 1), MemClass::Scratch),
            checkpoint_bitmap: alloc(16, MemClass::Control),
            checkpoint_out: 0,
        };
        let record = alloc(SpkTreeWindow::BYTES as u64, MemClass::Control);
        let limits = Limits {
            max_prefill_rows: CAPACITY as u32,
            max_step_rows: WindowLimits::MAX_ROWS,
            max_step_entries: 1,
            max_program_rows: SPK_STEP_ROWS,
            max_context: CAPACITY as u32,
        };
        let mut scratch = ScratchMap { control, ..Default::default() };
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            let class = MemClass::Scratch;
            scratch.buffers.insert(name, Buf { dev: alloc(bytes, class), bytes, class });
        }
        let geom = arch.state_geometry();
        let mut view = SpkSlotView {
            ring: alloc(geom.ring_entries as u64 * geom.recurrent_bytes, MemClass::State),
            capacity_tokens: CAPACITY,
            kv_layers: geom.kv_layers as u32,
            ring_entries: geom.ring_entries as u32,
            recurrent_bytes: geom.recurrent_bytes,
            ..Default::default()
        };
        for l in 0..geom.kv_layers as usize {
            view.kv_rows[l] = alloc(CAPACITY * geom.kv_row_bytes as u64, MemClass::State);
            view.index_keys[l] = alloc(CAPACITY * geom.index_key_bytes as u64, MemClass::State);
        }
        let mut bound = arch.bind(store.as_ref(), &scratch, recipe).unwrap();
        let head = HeadConfig::default();
        assert!(bound.enable_screen(head.margin, head.cap));
        b.write(control.slot, &view.to_bytes()).unwrap();
        Seam { b, bound, control, record, geom, view, _store: store }
    }

    fn read(&mut self, at: Dev, bytes: u64) -> Vec<u8> {
        let mut out = vec![0u8; bytes as usize];
        self.b.read(at, &mut out).unwrap();
        out
    }

    fn ctl(&mut self) -> SpkStepCtl {
        SpkStepCtl::from_bytes(&self.read(self.control.ctl, SpkStepCtl::BYTES as u64))
    }

    fn put(&mut self, ctl: &SpkStepCtl) {
        self.b.write(self.control.ctl, &ctl.to_bytes()).unwrap();
    }

    /// The prompt but for its last token in one pass, and the step of one row over that token, whose
    /// sample is the first one; the MTP drafter runs `drafter`.
    fn start(&mut self, prompt: &[TokenId], sampling: &SamplingParams, drafter: Drafter) {
        let end = prompt.len() - 1;
        self.b.write(self.view.ring, &vec![0; self.geom.recurrent_bytes as usize]).unwrap();
        // The drafter pairs each row with the token after it: the last one is there for it.
        self.b.write(self.control.ids, &prompt.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let rows = PrefillRows { start: 0, len: end as u32, checkpoints: GridBitmap(0), ring_in: 0, ring_out: 1, mtp: drafter != Drafter::Off };
        self.bound.emit_prefill(rows, &mut self.b).unwrap();
        let mut ctl = SpkStepCtl {
            request_seed: sampling.seed,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            min_p: sampling.min_p,
            position: end as u64,
            context_len: end as u64,
            ring_base: 1,
            ..Default::default()
        };
        ctl.window_ids[0] = prompt[end];
        self.put(&ctl);
        self.step_k0(drafter);
    }

    /// Puts `tokens` in the window of the next step, behind its row 0, and returns the control
    /// block and the record of the tree with parent rows `parents`.
    fn window(&mut self, tokens: &[TokenId], parents: &[u32]) -> (SpkStepCtl, SpkTreeWindow) {
        let mut ctl = self.ctl();
        (ctl.rows, ctl.k_drafts, ctl.commit_row) = (1 + tokens.len() as u32, tokens.len() as u32, 0);
        ctl.window_ids[1..=tokens.len()].copy_from_slice(tokens);
        self.put(&ctl);
        (ctl, SpkTreeWindow::new(&WindowShape::from_parents(parents).unwrap(), &ctl.window_ids[..parents.len()]).unwrap())
    }

    /// Emits the program of `shape` as `tree`'s.
    fn emit(&mut self, shape: StepShape, tree: &SpkTreeWindow) {
        self.b.write(self.record, &tree.to_bytes()).unwrap();
        self.bound.emit_step(shape, &mut TreeSink::new(&mut self.b, self.record, self.control.slot, &self.geom)).unwrap();
    }

    /// One whole step over a tree of `tokens`; the control block after it.
    fn step(&mut self, tokens: &[TokenId], parents: &[u32], head: HeadMode, drafter: Drafter) -> SpkStepCtl {
        let (_, tree) = self.window(tokens, parents);
        self.emit(StepShape { entries: 1, k: tokens.len() as u8, head, part: StepPart::Whole, drafter }, &tree);
        self.ctl()
    }

    /// One whole step at K = 0, with no tree anywhere.
    fn step_k0(&mut self, drafter: Drafter) -> SpkStepCtl {
        self.window(&[], &[R]);
        self.bound.emit_step(StepShape { entries: 1, k: 0, head: HeadMode::Full, part: StepPart::Whole, drafter }, &mut self.b).unwrap();
        self.ctl()
    }

    fn sampled(&mut self, rows: usize) -> Vec<TokenId> {
        let at = self.bound.outputs().sampled;
        self.read(at, 4 * rows as u64).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn logits(&mut self, row: usize) -> Vec<u8> {
        let bytes = VOCAB as u64 * 4;
        let at = self.bound.outputs().logits + row as u64 * bytes;
        self.read(at, bytes)
    }

    fn gdp(&mut self, entry: u32) -> Vec<u8> {
        let g = self.geom;
        self.read(self.view.ring + (entry % g.ring_entries as u32) as u64 * g.recurrent_bytes, g.recurrent_bytes)
    }

    /// KV rows, then indexer keys, of arena rows `[from, from + n)` in `layer`.
    fn kv(&mut self, layer: usize, from: u64, n: u64) -> Vec<u8> {
        let (kv, key) = (self.geom.kv_row_bytes as u64, self.geom.index_key_bytes as u64);
        let mut out = self.read(self.view.kv_rows[layer] + from * kv, n * kv);
        out.extend(self.read(self.view.index_keys[layer] + from * key, n * key));
        out
    }

    /// What row `row` of the last trunk pass, over a window at `at`, left.
    fn row(&mut self, at: &SpkStepCtl, row: usize) -> RowOutput {
        let trunk = 0..self.geom.kv_layers as usize - 1;
        RowOutput {
            logits: self.logits(row),
            kv: trunk.map(|l| self.kv(l, at.position + row as u64, 1)).collect(),
            gdp: self.gdp(at.ring_base + 1 + row as u32),
        }
    }

    fn state(&mut self) -> SlotState {
        let ctl = self.ctl();
        assert_eq!(ctl.context_len, ctl.position);
        SlotState {
            context_len: ctl.context_len,
            next: ctl.window_ids[0],
            kv: (0..self.geom.kv_layers as usize).map(|l| self.kv(l, 0, ctl.context_len)).collect(),
            gdp: self.gdp(ctl.ring_base),
        }
    }

    fn truth(&mut self, prompt: &[TokenId], sampling: SamplingParams, steps: usize) -> Truth {
        self.start(prompt, &sampling, Drafter::Draft(2));
        let mut t = Truth { prompt: prompt.to_vec(), sampling, tokens: vec![], states: vec![], drafts: vec![] };
        for i in 0..=steps {
            if i > 0 {
                self.step_k0(Drafter::Draft(2));
            }
            let ctl = self.ctl();
            t.tokens.push(ctl.emit_ids[0]);
            t.drafts.push([ctl.window_ids[1], ctl.window_ids[2]]);
            t.states.push(self.state());
        }
        t
    }
}

impl Truth {
    /// The tokens after token `i`.
    fn after(&self, i: usize) -> &[TokenId] {
        &self.tokens[i + 1..]
    }

    /// Tokens for a window behind token `i`: K = 0's own on the root path of row `leaf`, and on
    /// every other row one that is neither K = 0's there nor a sibling's.
    fn window(&self, i: usize, parents: &[u32], leaf: usize) -> Vec<TokenId> {
        let shape = WindowShape::from_parents(parents).unwrap();
        let next = |r: usize| self.after(i).get(shape.depth(r) as usize - 1).copied().unwrap_or(0);
        (1..parents.len()).map(|r| if shape.sees(leaf, r) { next(r) } else { (next(r) + r as u32) % VOCAB }).collect()
    }

    fn expect(&self, s: &mut Seam, i: usize, what: &str) {
        let got = s.state();
        let want = &self.states[i];
        assert_eq!((got.context_len, got.next), (want.context_len, want.next), "{what}");
        for (l, (g, w)) in got.kv.iter().zip(&want.kv).enumerate() {
            assert!(g == w, "{what}: KV layer {l}");
        }
        assert!(got.gdp == want.gdp, "{what}: the GDP state");
    }
}

fn greedy() -> SamplingParams {
    SamplingParams { temperature: 0.0, ..Default::default() }
}

fn seeded(seed: u64) -> SamplingParams {
    SamplingParams { temperature: 0.9, min_p: 0.01, top_p: 0.98, seed, ..Default::default() }
}

/// TV-1: a row of a tree computes what the last row of a chain over its root path computes, for any
/// tokens: the logits, the KV rows and indexer keys, the GDP state and the sampled token.
#[test]
fn tv1_a_row_computes_what_a_chain_over_its_path_computes() {
    for recipe in RECIPES {
        let mut s = Seam::new(recipe);
        let mut ignored = 0;
        for len in PROMPTS {
            s.start(&prompt_of(len), &seeded(len as u64), Drafter::Off);
            let base = s.ctl();
            for (t, (name, parents)) in TREES.iter().enumerate() {
                let what = format!("{recipe:?}, prompt of {len}, {name}");
                let k = parents.len() - 1;
                let tokens: Vec<TokenId> = (1..=k as u64).map(|r| 16 + below(2, 64 * (8 * len as u64 + t as u64) + r, VOCAB - 16)).collect();
                let shape = |k: usize, part| StepShape { entries: 1, k: k as u8, head: HeadMode::Full, part, drafter: Drafter::Off };
                s.put(&base);
                let (ctl, tree) = s.window(&tokens, parents);
                s.emit(shape(k, StepPart::Whole), &tree);
                let sampled = s.sampled(k + 1);
                s.put(&ctl);
                s.emit(shape(k, StepPart::TargetOnly), &tree);
                let rows: Vec<RowOutput> = (0..=k).map(|r| s.row(&ctl, r)).collect();
                for (r, row) in rows.iter().enumerate() {
                    let path = tree.path(r as u32);
                    let chain: Vec<TokenId> = path[1..].iter().map(|&a| ctl.window_ids[a as usize]).collect();
                    let depth = chain.len();
                    s.put(&base);
                    let (ctl, _) = s.window(&chain, WindowShape::chain(depth as u8).parents());
                    s.bound.emit_step(shape(depth, StepPart::TargetOnly), &mut WholeStates(&mut s.b)).unwrap();
                    assert!(s.row(&ctl, depth) == *row, "{what}: row {r} at depth {depth}");
                    s.put(&ctl);
                    s.bound.emit_step(shape(depth, StepPart::Whole), &mut WholeStates(&mut s.b)).unwrap();
                    assert_eq!(s.sampled(depth + 1)[depth], sampled[r], "{what}: the sample of row {r}");
                }
                // The comparison sees the tree: run as a chain, rows behind a jump come out otherwise.
                s.put(&ctl);
                s.bound.emit_step(shape(k, StepPart::TargetOnly), &mut WholeStates(&mut s.b)).unwrap();
                ignored += (0..=k).filter(|&r| s.row(&ctl, r) != rows[r]).count();
            }
        }
        let behind_a_jump: usize = TREES.iter().map(|(_, p)| (1..p.len()).filter(|&r| (1..=r).any(|q| p[q] as usize != q - 1)).count()).sum();
        assert_eq!(ignored, PROMPTS.len() * behind_a_jump, "every row behind a jump depends on the tree");
    }
}

/// TV-2: a step that accepts the path to any row of a tree leaves the slot as K = 0 leaves it after
/// as many steps, and drafts what the MTP drafter drafts there; so do the steps after it.
#[test]
fn tv2_a_step_commits_the_path_it_accepts() {
    for (recipe, len) in [(RECIPES[0], 5), (RECIPES[0], 12), (RECIPES[1], 40)] {
        let mut s = Seam::new(recipe);
        let truth = s.truth(&prompt_of(len), seeded(3), 12);
        for (t, (name, parents)) in TREES.iter().enumerate() {
            for leaf in 0..parents.len() {
                let what = format!("{recipe:?}, prompt of {len}, {name}, accepted to row {leaf}");
                s.start(&truth.prompt, &truth.sampling, Drafter::Draft(2));
                // Not always at the ring entry the prefill left.
                for _ in 0..t % 3 {
                    s.step_k0(Drafter::Draft(2));
                }
                let head = if leaf % 2 == 0 { HeadMode::Screen } else { HeadMode::Full };
                let pre = s.ctl();
                let ctl = s.step(&truth.window(t % 3, parents, leaf), parents, head, Drafter::Draft(2));
                let path =
                    SpkTreeWindow::new(&WindowShape::from_parents(parents).unwrap(), &(0..parents.len() as u32).collect::<Vec<_>>()).unwrap().path(leaf as u32);
                let (n, at) = (path.len(), t % 3 + path.len());
                assert_eq!((ctl.n_emit as usize, ctl.n_acc as usize, ctl.commit_row as usize), (n, n - 1, leaf), "{what}");
                assert_eq!(ctl.emit_ids[..n], truth.tokens[t % 3 + 1..=at], "{what}");
                assert_eq!((ctl.prev_position, ctl.prev_ring_base), (pre.position, pre.ring_base), "{what}");
                truth.expect(&mut s, at, &what);
                assert_eq!(ctl.window_ids[1..3], truth.drafts[at], "{what}: the drafts for the next step");
                // Every depth of the path has its GDP state in the ring: what a checkpoint of a grid
                // position inside the step is taken from.
                for (d, &row) in path.iter().enumerate() {
                    assert!(s.gdp(pre.ring_base + 1 + row) == truth.states[t % 3 + 1 + d].gdp, "{what}: the state at depth {d}");
                }
                s.step_k0(Drafter::Draft(2));
                truth.expect(&mut s, at + 1, &format!("{what}, and a step"));
            }
        }
    }
}

/// A tree whose rows are K = 0's tokens on a random path of random length, for the step behind
/// token `i`; and nothing at all now and then.
fn random_tree(seed: u64, i: usize, truth: &Truth) -> (Vec<TokenId>, &'static [u32]) {
    let pick = |j: u64, n: u32| below(seed, 8 * i as u64 + j, n) as usize;
    let parents: &[u32] = if pick(0, 6) == 0 { &[R] } else { TREES[pick(1, TREES.len() as u32)].1 };
    (truth.window(i, parents, pick(2, parents.len() as u32)), parents)
}

/// TV-3: generations whose every step verifies some tree emit the tokens of K = 0, greedy and
/// seeded, with either head and whatever the MTP drafter does beside, and end with its slot.
#[test]
fn tv3_a_generation_with_trees_is_k0s() {
    let steps = 40;
    let mut tokens_per_step = vec![];
    for (c, (recipe, len)) in [(RECIPES[0], 5), (RECIPES[0], 40), (RECIPES[1], 12)].into_iter().enumerate() {
        let mut s = Seam::new(recipe);
        for sampling in [greedy(), seeded(11), seeded(12)] {
            // The windows of the last steps reach past the tokens that are compared.
            let truth = s.truth(&prompt_of(len), sampling, steps + 8);
            for (d, drafter) in [Drafter::Off, Drafter::Track, Drafter::Draft(1), Drafter::Draft(2)].into_iter().enumerate() {
                let what = format!("{recipe:?}, prompt of {len}, seed {}, {drafter:?}", truth.sampling.seed);
                s.start(&truth.prompt, &truth.sampling, drafter);
                let mut out = s.ctl().emit_ids[..1].to_vec();
                let mut taken = 0;
                while out.len() <= steps {
                    let (tokens, parents) = random_tree((c * 4 + d) as u64, out.len() - 1, &truth);
                    let head = if taken % 3 == 0 { HeadMode::Full } else { HeadMode::Screen };
                    let ctl = s.step(&tokens, parents, head, drafter);
                    out.extend_from_slice(&ctl.emit_ids[..ctl.n_emit as usize]);
                    taken += 1;
                }
                assert_eq!(out, truth.tokens[..out.len()], "{what}");
                if drafter == Drafter::Off {
                    // The drafter's KV layer is not kept: compare the trunk's.
                    let (got, want) = (s.state(), &truth.states[out.len() - 1]);
                    assert!(got.kv[..got.kv.len() - 1] == want.kv[..want.kv.len() - 1] && got.gdp == want.gdp, "{what}");
                } else {
                    truth.expect(&mut s, out.len() - 1, &what);
                }
                tokens_per_step.push((out.len() - 1) as f64 / taken as f64);
            }
        }
    }
    let mean = tokens_per_step.iter().sum::<f64>() / tokens_per_step.len() as f64;
    assert!(mean > 1.7, "the trees were accepted {mean:.2} tokens deep");
}

/// TV-4: MTP drafts on demand behind a tree's step that made none. The drafter's half of the
/// program runs again from the control block the step started from, and commits its own KV layer
/// alone: the trunk's rows are in line, and moving them twice would break them.
#[test]
fn tv4_drafts_on_demand_behind_a_tree() {
    let mut s = Seam::new(RECIPES[0]);
    let truth = s.truth(&prompt_of(12), seeded(5), 12);
    let mtp_layer = s.geom.kv_layers as u32 - 1;
    let mut broken = 0;
    for (name, parents) in TREES {
        for leaf in 0..parents.len() {
            for all_layers in [false, true] {
                s.start(&truth.prompt, &truth.sampling, Drafter::Track);
                let (pre, tree) = s.window(&truth.window(0, parents, leaf), parents);
                let k = parents.len() as u8 - 1;
                s.emit(StepShape { entries: 1, k, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Track }, &tree);
                let done = s.ctl();
                truth.expect(&mut s, done.n_emit as usize, name);
                s.put(&pre);
                let shape = StepShape { entries: 1, k, head: HeadMode::Full, part: StepPart::DraftOnly, drafter: Drafter::Draft(2) };
                let sink = TreeSink::new(&mut s.b, s.record, s.control.slot, &s.geom);
                s.bound.emit_step(shape, &mut if all_layers { sink } else { sink.committing_only(mtp_layer) }).unwrap();
                let ctl = s.ctl();
                assert_eq!((ctl.n_emit, ctl.commit_row, ctl.ring_base), (done.n_emit, done.commit_row, done.ring_base));
                assert_eq!(ctl.window_ids[1..3], truth.drafts[ctl.n_emit as usize], "{name}, accepted to row {leaf}");
                if all_layers {
                    broken += u32::from(s.state().kv != truth.states[ctl.n_emit as usize].kv);
                } else {
                    truth.expect(&mut s, ctl.n_emit as usize, &format!("{name}, accepted to row {leaf}, and drafts"));
                }
            }
        }
    }
    assert!(broken > 0, "a second move of every layer copies rows that have moved");
}

/// TV-5: the host samples (penalties, logprobs, an overflowed screen): the trunk and the head, one
/// token per row at the row's position, then the drafter's half of the program from those tokens.
/// It runs without a drafter too, for the KV moves.
#[test]
fn tv5_host_sampled_trees() {
    let mut s = Seam::new(RECIPES[0]);
    let truth = s.truth(&prompt_of(40), seeded(6), 40);
    for drafter in [Drafter::Off, Drafter::Track, Drafter::Draft(2)] {
        s.start(&truth.prompt, &truth.sampling, drafter);
        let mut at = 0;
        while at < 30 {
            let (tokens, parents) = random_tree(9, at, &truth);
            let (ctl, tree) = s.window(&tokens, parents);
            let shape = StepShape { entries: 1, k: tokens.len() as u8, head: HeadMode::Full, part: StepPart::TargetOnly, drafter };
            s.emit(shape, &tree);
            let p = &truth.sampling;
            let sampled: Vec<u8> = (0..parents.len())
                .flat_map(|r| {
                    let position = ctl.position + tree.depth[r] as u64 + 1;
                    sample_logits(&f32_slice(&s.logits(r)), p.temperature, p.top_k, p.top_p, p.min_p, p.seed, position).token.to_le_bytes()
                })
                .collect();
            s.b.write(s.bound.outputs().sampled, &sampled).unwrap();
            s.emit(StepShape { part: StepPart::DraftOnly, ..shape }, &tree);
            let n = s.ctl().n_emit as usize;
            assert_eq!(s.ctl().emit_ids[..n], truth.after(at)[..n], "{drafter:?}, token {at}");
            at += n;
            let (got, want) = (s.state(), &truth.states[at]);
            let layers = got.kv.len() - usize::from(drafter == Drafter::Off);
            assert!(got.kv[..layers] == want.kv[..layers] && got.gdp == want.gdp, "{drafter:?}, token {at}");
        }
    }
}

/// TV-6: the tree is data behind a fixed address. One captured graph per row count serves every
/// tree of that many rows, and does what the launches do.
#[test]
fn tv6_one_graph_serves_every_tree_of_its_size() {
    let mut s = Seam::new(RECIPES[0]);
    let truth = s.truth(&prompt_of(12), seeded(7), 48);
    let mut graphs = std::collections::BTreeMap::new();
    s.start(&truth.prompt, &truth.sampling, Drafter::Draft(2));
    let (mut at, mut steps) = (0, 0);
    while at < 40 {
        let (tokens, parents) = random_tree(10, at, &truth);
        let (_, tree) = s.window(&tokens, parents);
        s.b.write(s.record, &tree.to_bytes()).unwrap();
        let graph = *graphs.entry(tokens.len()).or_insert_with(|| {
            s.b.begin_graph().unwrap();
            let shape = StepShape { entries: 1, k: tokens.len() as u8, head: HeadMode::Screen, part: StepPart::Whole, drafter: Drafter::Draft(2) };
            s.bound.emit_step(shape, &mut TreeSink::new(&mut s.b, s.record, s.control.slot, &s.geom)).unwrap();
            s.b.end_graph().unwrap()
        });
        s.b.run_graph(graph).unwrap();
        let n = s.ctl().n_emit as usize;
        assert_eq!(s.ctl().emit_ids[..n], truth.after(at)[..n], "token {at}");
        at += n;
        steps += 1;
        truth.expect(&mut s, at, &format!("token {at}"));
    }
    assert!(steps > 2 * graphs.len(), "{steps} steps over {} graphs", graphs.len());
}

/// TV-7: a stop token inside an accepted path ends the step with itself, and a row whose state may
/// not be committed ends it before itself; either way the slot is K = 0's after that many steps.
#[test]
fn tv7_a_stop_token_or_a_dead_row_cuts_the_path() {
    let mut s = Seam::new(RECIPES[0]);
    let truth = s.truth(&prompt_of(15), greedy(), 12);
    let next: Vec<TokenId> = truth.after(0).to_vec();
    for (name, parents) in TREES {
        let shape = WindowShape::from_parents(parents).unwrap();
        for leaf in 1..parents.len() {
            let deepest = shape.depth(leaf) as usize;
            for cut in 1..=deepest {
                let what = format!("{name}, accepted to row {leaf}, cut at depth {cut}");
                s.start(&truth.prompt, &truth.sampling, Drafter::Draft(2));
                let (mut ctl, tree) = s.window(&truth.window(0, parents, leaf), parents);
                let step = StepShape { entries: 1, k: ctl.k_drafts as u8, head: HeadMode::Screen, part: StepPart::Whole, drafter: Drafter::Draft(2) };
                // The token sampled at depth `cut − 1` stops the request.
                let first = next.iter().position(|&t| t == next[cut - 1]).unwrap();
                (ctl.n_stop_ids, ctl.stop_ids[0]) = (1, next[cut - 1]);
                s.put(&ctl);
                s.emit(step, &tree);
                let out = s.ctl();
                assert_eq!((out.n_emit as usize, out.flags_out & CTL_STOP_HIT), (first + 1, CTL_STOP_HIT), "{what}");
                truth.expect(&mut s, first + 1, &format!("{what} by a stop token"));
                // The row at depth `cut` of the path may not be committed, nor those below it.
                s.start(&truth.prompt, &truth.sampling, Drafter::Draft(2));
                let (_, mut tree) = s.window(&truth.window(0, parents, leaf), parents);
                let dead = tree.path(leaf as u32)[cut] as usize;
                tree.live = (0..parents.len()).filter(|&r| !shape.sees(r, dead)).map(|r| 1 << r).sum();
                s.emit(step, &tree);
                assert_eq!((s.ctl().n_emit as usize, s.ctl().flags_out & CTL_STOP_HIT), (cut, 0), "{what}");
                truth.expect(&mut s, cut, &format!("{what} by a dead row"));
            }
        }
    }
}

/// TV-8: a chain's record gives the program of a chain, launch by launch and bit for bit: a tree
/// lowering can be held to the kernels it extends before it sees a tree.
#[test]
fn tv8_a_chains_record_is_a_chain() {
    for recipe in RECIPES {
        let (mut a, mut b) = (Seam::new(recipe), Seam::new(recipe));
        // Both, so that the arenas hold the same leftovers beyond the committed rows.
        let [truth, _] = [&mut a, &mut b].map(|s| s.truth(&prompt_of(12), seeded(8), 16));
        for k in 0..=7u8 {
            for right in [0, k / 2, k] {
                for s in [&mut a, &mut b] {
                    s.start(&truth.prompt, &truth.sampling, Drafter::Draft(2));
                }
                let chain = WindowShape::chain(k);
                let tokens = truth.window(0, chain.parents(), right as usize);
                let shape = StepShape { entries: 1, k, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Draft(2) };
                let (_, tree) = a.window(&tokens, chain.parents());
                a.emit(shape, &tree);
                b.window(&tokens, chain.parents());
                b.bound.emit_step(shape, &mut WholeStates(&mut b.b)).unwrap();
                assert_eq!(a.ctl().to_bytes(), b.ctl().to_bytes(), "K = {k}, {right} right");
                assert!(a.state() == b.state(), "K = {k}, {right} right");
                truth.expect(&mut a, right as usize + 1, "the chain");
            }
        }
        // Everything either program wrote is the same, beyond the committed rows too.
        for l in 0..a.geom.kv_layers as usize {
            assert!(a.kv(l, 0, CAPACITY) == b.kv(l, 0, CAPACITY), "KV layer {l}");
        }
        for e in 0..a.geom.ring_entries as u32 {
            assert!(a.gdp(e) == b.gdp(e), "ring entry {e}");
        }
    }
}

/// TV-9: what the reference backend refuses. A device takes these on trust, so the host must not
/// write them: a record that is no tree, one whose tokens are not those K01 embeds, one of another
/// window, and a control block whose state a chain's step stored as factors.
#[test]
fn tv9_records_that_are_not_the_windows_are_refused() {
    let mut s = Seam::new(RECIPES[0]);
    s.start(&prompt_of(12), &greedy(), Drafter::Track);
    let base = s.ctl();
    let parents: &[u32] = &[R, 0, 1, 0];
    type Fault = (&'static str, fn(&mut SpkTreeWindow, &mut SpkStepCtl));
    let faults: [Fault; 6] = [
        ("no fault", |_, _| ()),
        ("a parent behind its child", |t, _| t.parent[2] = 3),
        ("another token than the control block's", |t, _| t.window_ids[2] += 1),
        ("a record of fewer rows", |t, _| (t.rows, t.live, t.next_sibling[1]) = (3, 0b111, 0xFF)),
        ("a control block of fewer drafts", |_, c| c.k_drafts = 2),
        ("a state to start from that is stored as factors", |_, c| c.commit_row = 1),
    ];
    for (what, fault) in faults {
        s.put(&base);
        let (mut ctl, mut tree) = s.window(&[20, 21, 22], parents);
        fault(&mut tree, &mut ctl);
        s.put(&ctl);
        s.b.write(s.record, &tree.to_bytes()).unwrap();
        let shape = StepShape { entries: 1, k: 3, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Track };
        let r = s.bound.emit_step(shape, &mut TreeSink::new(&mut s.b, s.record, s.control.slot, &s.geom));
        assert_eq!(r.is_ok(), what == "no fault", "{what}: {r:?}");
    }
    // A backend without the tree launches says so instead of running a chain.
    let Seam { mut b, bound, control, record, geom, .. } = s;
    let mut b = WholeStates(&mut b);
    assert!(!b.has_tree_kernels());
    let shape = StepShape { entries: 1, k: 3, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Track };
    let e = bound.emit_step(shape, &mut TreeSink::new(&mut b, record, control.slot, &geom)).unwrap_err();
    assert!(e.to_string().contains("draft trees"), "{e}");
}

/// TV-10: the stock candidates, end to end. Every step merges the MTP drafter's two drafts with the
/// lookup drafter's chain token by token, cuts the tree to what the step model says pays, and runs
/// the record `sparkplug-spec` writes. The answer quotes a document with every ninth token changed.
/// The fixture's MTP drafter has random weights and is hardly ever right, so in one step of three
/// the drafts are those of a drafter that is.
#[test]
fn tv10_trees_of_the_stock_drafters_candidates() {
    let mut s = Seam::new(RECIPES[0]);
    // Accepted drafts by who proposed them, and how many of them stood behind a jump.
    let (mut by_mtp, mut by_lookup, mut by_both, mut jumped, mut trees) = (0, 0, 0, 0, 0);
    for (sampling, max_drafts) in [(greedy(), 3), (greedy(), 7), (seeded(21), 3), (seeded(22), 7)] {
        let truth = s.truth(&prompt_of(12), sampling, 100);
        let mut index = LookupIndex::new(LookupConfig { capacity: 1 << 10, ..Default::default() }).unwrap();
        index.extend(&truth.tokens.iter().enumerate().map(|(i, &t)| if i % 9 == 8 { (t + 1) % VOCAB } else { t }).collect::<Vec<_>>());
        index.extend(&truth.prompt);
        index.extend(&truth.tokens[..1]);
        let mut builder = TreeBuilder::new(16);
        let (mut tree, mut record) = (DraftTree::new(0), sparkplug_spec::tree::SpkTreeWindow::zeroed());
        s.start(&truth.prompt, &truth.sampling, Drafter::Draft(2));
        let (mut at, mut steps) = (0, 0);
        while at < 90 {
            let what = format!("seed {}, K ≤ {max_drafts}, token {at}", truth.sampling.seed);
            let mut ctl = s.ctl();
            let mtp = if steps % 3 == 0 { &truth.after(at)[..2] } else { &ctl.window_ids[1..3] };
            builder.begin(ctl.window_ids[0]);
            builder.add_chain(builder.root(), &[(mtp[0], 0.6501), (mtp[1], 0.6214)], Sources::MTP);
            let mut chain = [(0, 0.0); 7];
            let n = index.draft(&mut chain);
            builder.add_chain(builder.root(), &chain[..n], Sources::LOOKUP);
            builder.rank(max_drafts, 0.0);
            let (k, _) = StepModel::REFERENCE.best_ranked_prefix(&builder, projection::Drafter::Mtp { steps: 2 }, Head::Screen);
            builder.build(k, &mut tree);
            tree.fill_window(u64::MAX, &mut record);
            let mut bytes = [0; SPK_TREE_WINDOW_BYTES];
            record.write_le(&mut bytes).unwrap();

            (ctl.rows, ctl.k_drafts, ctl.commit_row) = (tree.rows() as u32, k as u32, 0);
            ctl.window_ids[..=k].copy_from_slice(tree.tokens());
            s.put(&ctl);
            s.emit(
                StepShape { entries: 1, k: k as u8, head: HeadMode::Screen, part: StepPart::Whole, drafter: Drafter::Draft(2) },
                &SpkTreeWindow::from_bytes(&bytes),
            );
            let out = s.ctl();
            let emitted = &out.emit_ids[..out.n_emit as usize];
            assert_eq!(emitted, &truth.after(at)[..emitted.len()], "{what}");
            index.extend(emitted);
            at += emitted.len();
            steps += 1;
            truth.expect(&mut s, at, &what);
            assert_eq!(out.window_ids[1..3], truth.drafts[at], "{what}: the drafts for the next step");

            let mut path = [0; sparkplug_spec::MAX_ROWS];
            let depth = tree.path(out.commit_row as usize, &mut path);
            for (i, &row) in path[..depth].iter().enumerate().skip(1) {
                match tree.sources(row as usize) {
                    Sources::MTP => by_mtp += 1,
                    Sources::LOOKUP => by_lookup += 1,
                    _ => by_both += 1,
                }
                jumped += u32::from(row as usize != i);
            }
            trees += u32::from(!tree.is_chain());
        }
    }
    assert!(by_mtp > 10 && by_lookup > 50 && by_both > 10 && jumped > 10 && trees > 50, "{by_mtp} {by_lookup} {by_both} {jumped} {trees}");
}

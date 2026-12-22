//! What the tests of the dense program share: a request's logprobs held to an f64 oracle, and the
//! bound program driven directly ([`Seam`]), whose windows have to be sequential decoding whatever
//! the model's block is.
use std::sync::Arc;

use sparkplug_core::arch::{BoundArch, ControlAddrs, GridBitmap, HeadMode, Limits, ModelArch, PrefillRows, ScratchMap};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{Event, GenerateRequest, TokenLogprobs};
use sparkplug_core::error::{ArchError, BackendError};
use sparkplug_core::ids::TokenId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::speculation::{verify_tree, WindowShape};
use sparkplug_core::weights::{HostRegion, WeightStore};
use sparkplug_core::CachePolicy;
use sparkplug_format::MemStore;
use sparkplug_models::{BoundDense, DenseArch};

use super::fixed;

/// The logprobs of every emitted token, in order.
pub fn logprobs(ev: &[Event]) -> Vec<TokenLogprobs> {
    ev.iter().filter_map(|e| if let Event::Tokens { logprobs: Some(l), .. } = e { Some(l.clone()) } else { None }).flatten().collect()
}

pub fn with_logprobs(prompt: &[TokenId], n: u32, cache: CachePolicy) -> GenerateRequest {
    GenerateRequest { logprobs: Some(8), cache, ..fixed(prompt, n) }
}

/// Holds the logprobs of emitted tokens to an oracle's logits for the same positions: the largest
/// `|logprob − oracle's|` over the top 8 of every position, in standard deviations of the position's
/// logits, and the number of positions whose emitted token is the oracle's argmax among those where
/// its first two are further apart than `2 · tol`, with the number of those.
pub fn against_oracle(lps: &[TokenLogprobs], oracle: &[Vec<f64>], tol: f64) -> (f64, usize, usize) {
    assert_eq!(lps.len(), oracle.len());
    let (mut worst, mut right, mut decided) = (0f64, 0, 0);
    for (lp, logits) in lps.iter().zip(oracle) {
        let n = logits.len() as f64;
        let mean = logits.iter().sum::<f64>() / n;
        let sd = (logits.iter().map(|l| (l - mean) * (l - mean)).sum::<f64>() / n).sqrt();
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z = logits.iter().map(|l| (l - m).exp()).sum::<f64>().ln() + m;
        let ls: Vec<f64> = logits.iter().map(|l| l - z).collect();
        for &(tok, l) in &lp.top {
            worst = worst.max((ls[tok as usize] - l as f64).abs() / sd);
        }
        let mut order: Vec<usize> = (0..ls.len()).collect();
        order.sort_by(|&a, &b| ls[b].total_cmp(&ls[a]));
        if ls[order[0]] - ls[order[1]] > 2.0 * tol * sd {
            right += (lp.token as usize == order[0]) as usize;
            decided += 1;
        }
    }
    (worst, right, decided)
}

/// One slot of a tiny dense model on the reference backend, driven directly: prefill, then windows
/// at a position the host sets, or steps as the engine runs them.
pub struct Seam {
    pub b: ReferenceBackend,
    pub bound: BoundDense,
    pub scratch: ScratchMap,
    pub control: ControlAddrs,
    /// The slot's record.
    pub slot: SpkSlotView,
    row_bytes: u64,
    vocab: usize,
    _store: Arc<MemStore>,
}

const CAPACITY: u64 = 512;

impl Seam {
    pub fn new(bytes: &[u8]) -> Seam {
        Seam::with(bytes, |_| ())
    }

    /// The model of `bytes` as `edit` changes it.
    pub fn with(bytes: &[u8], edit: impl FnOnce(&mut DenseArch)) -> Seam {
        Seam::open(bytes, CAPACITY as u32, edit).unwrap()
    }

    /// The same with scratch for passes of `max_prefill_rows`, if the program can be bound to it.
    pub fn open(bytes: &[u8], max_prefill_rows: u32, edit: impl FnOnce(&mut DenseArch)) -> Result<Seam, ArchError> {
        let store = Arc::new(MemStore::from_bytes(bytes).unwrap());
        let mut arch = DenseArch::from_store(store.as_ref()).unwrap();
        edit(&mut arch);
        let mut b = ReferenceBackend::new();
        b.adopt(store.payload_region(), true).unwrap();
        let ctl = b.alloc(SpkStepCtl::BYTES as u64, MemClass::Control).unwrap();
        let slot = b.alloc(SpkSlotView::BYTES as u64, MemClass::Control).unwrap();
        let ids = b.alloc(4 * CAPACITY, MemClass::Scratch).unwrap();
        let (geom, mut view) = (arch.state_geometry(), SpkSlotView { capacity_tokens: CAPACITY, kv_layers: 1, ring_entries: 1, ..Default::default() });
        let (row_bytes, recurrent_bytes) = (geom.kv_row_bytes as u64, geom.recurrent_bytes);
        view.kv_rows[0] = b.alloc(CAPACITY * row_bytes, MemClass::State).unwrap().dev;
        // A ring, and records for the copies of one pass.
        let (mut checkpoint_bitmap, mut checkpoint_out) = (0, 0);
        if recurrent_bytes > 0 {
            (view.ring, view.recurrent_bytes) = (b.alloc(recurrent_bytes, MemClass::State).unwrap().dev, recurrent_bytes);
            checkpoint_bitmap = b.alloc(16, MemClass::Control).unwrap().dev;
            checkpoint_out = b.alloc(2 * recurrent_bytes, MemClass::State).unwrap().dev;
        }
        b.write(slot.dev, &view.to_bytes()).unwrap();
        let control = ControlAddrs { ctl: ctl.dev, slot: slot.dev, ids: ids.dev, checkpoint_bitmap, checkpoint_out };
        let limits = Limits {
            max_prefill_rows,
            max_step_rows: SPK_MAX_WINDOW_ROWS,
            max_step_entries: 1,
            max_program_rows: SPK_MAX_WINDOW_ROWS,
            max_context: CAPACITY as u32,
        };
        let mut scratch = ScratchMap { control, ..Default::default() };
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            scratch.buffers.insert(name, b.alloc(bytes, MemClass::Scratch).unwrap());
        }
        let bound = arch.bind_dense(store.as_ref(), &scratch, store.recipe())?;
        assert_eq!(bound.window_buffers().rows, SPK_MAX_WINDOW_ROWS);
        Ok(Seam { b, bound, scratch, control, slot: view, row_bytes, vocab: arch.dims.vocab as usize, _store: store })
    }

    pub fn logits(&mut self, rows: usize) -> Vec<Vec<f32>> {
        self.scores_at(self.bound.outputs().logits, rows)
    }

    /// `rows` rows of a score for every token.
    pub fn scores_at(&mut self, at: Dev, rows: usize) -> Vec<Vec<f32>> {
        let mut bytes = vec![0u8; rows * self.vocab * 4];
        self.b.read(at, &mut bytes).unwrap();
        sparkplug_core::numerics::f32_slice(&bytes).chunks(self.vocab).map(<[f32]>::to_vec).collect()
    }

    /// The control block, as the last program left it.
    pub fn ctl(&mut self) -> SpkStepCtl {
        let mut bytes = [0u8; SpkStepCtl::BYTES];
        self.b.read(self.control.ctl, &mut bytes).unwrap();
        SpkStepCtl::from_bytes(&bytes)
    }

    pub fn set_ctl(&mut self, ctl: &SpkStepCtl) {
        self.b.write(self.control.ctl, &ctl.to_bytes()).unwrap();
    }

    pub fn write_tokens(&mut self, at: Dev, tokens: &[TokenId]) {
        self.b.write(at, &tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }

    /// Reads `tokens` at positions `0..len` and returns the logits after the last.
    pub fn prefill(&mut self, tokens: &[TokenId]) -> Vec<f32> {
        self.prefill_at(0, tokens)
    }

    /// Reads `tokens` at positions `start..start + len` as the engine reads a prompt — all but the
    /// last in a prefill pass, and the last as a window of one row — and returns that row's logits.
    pub fn prefill_at(&mut self, start: u64, tokens: &[TokenId]) -> Vec<f32> {
        let (&last, before) = tokens.split_last().unwrap();
        if !before.is_empty() {
            self.pass(start, before, false);
        }
        self.window(start + before.len() as u64, &[last], None).remove(0)
    }

    /// A pass of a prompt; `mtp` is for a request that has a drafter.
    pub fn pass(&mut self, start: u64, tokens: &[TokenId], mtp: bool) -> PrefillRows {
        self.pass_keeping(start, tokens, mtp, &[])
    }

    /// The same, and a copy of the slot's ring at each of the positions `keep` on the grid of 64.
    pub fn pass_keeping(&mut self, start: u64, tokens: &[TokenId], mtp: bool, keep: &[u64]) -> PrefillRows {
        self.write_tokens(self.control.ids, tokens);
        let checkpoints = GridBitmap(keep.iter().map(|p| 1 << ((p - GridBitmap::first_grid(start)) / 64)).sum());
        if self.control.checkpoint_bitmap != 0 {
            self.b.write(self.control.checkpoint_bitmap, &checkpoints.0.to_le_bytes()).unwrap();
        }
        let rows = PrefillRows { start, len: tokens.len() as u32, checkpoints, ring_in: 0, ring_out: 0, mtp };
        self.bound.emit_prefill(rows, &mut self.b).unwrap();
        rows
    }

    /// Runs a window of `tokens` at `position` (a chain without `parents`), returning every row's
    /// logits.
    pub fn window(&mut self, position: u64, tokens: &[TokenId], parents: Option<&[u32]>) -> Vec<Vec<f32>> {
        let ctl = SpkStepCtl { position, rows: tokens.len() as u32, ..Default::default() };
        self.b.write(self.control.ctl, &ctl.to_bytes()).unwrap();
        let w = self.bound.window_buffers();
        self.b.write(w.ids, &tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        if let Some(p) = parents {
            self.b.write(w.tree, &p.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        self.bound.emit_window(tokens.len() as u32, parents.is_some(), HeadMode::Full, &mut self.b).unwrap();
        self.logits(tokens.len())
    }

    /// Sequential decoding: one-row windows at `position`, `position + 1`, …
    pub fn decode(&mut self, position: u64, tokens: &[TokenId]) -> Vec<Vec<f32>> {
        tokens.iter().enumerate().map(|(i, &t)| self.window(position + i as u64, &[t], None).remove(0)).collect()
    }

    /// Commits a verdict's moves (window rows → path rows) for a window of `rows` rows at `position`.
    pub fn commit(&mut self, position: u64, rows: u32, moves: &[(u32, u32)]) {
        let ctl = SpkStepCtl { position, ..Default::default() };
        self.b.write(self.control.ctl, &ctl.to_bytes()).unwrap();
        let m: Vec<u8> = moves.iter().flat_map(|&(f, t)| [f.to_le_bytes(), t.to_le_bytes()].concat()).collect();
        if !m.is_empty() {
            self.b.write(self.bound.window_buffers().moves, &m).unwrap();
        }
        self.bound.emit_kv_moves(rows, moves.len() as u32, &mut self.b).unwrap();
    }

    pub fn kv_rows(&mut self, from: u64, n: u64) -> Vec<u8> {
        let mut out = vec![0u8; (n * self.row_bytes) as usize];
        self.b.read(self.slot.kv_rows[0] + from * self.row_bytes, &mut out).unwrap();
        out
    }
}

pub fn argmax(l: &[f32]) -> TokenId {
    l.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) }).0 as TokenId
}

pub fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A prompt and the greedy continuation of `n` tokens, sequentially decoded on `s`.
fn greedy_on(s: &mut Seam, prompt: &[TokenId], n: usize) -> Vec<TokenId> {
    let mut next = argmax(&s.prefill(prompt));
    let mut out = vec![next];
    for i in 0..n - 1 {
        next = argmax(&s.decode(prompt.len() as u64 + i as u64, &[next])[0]);
        out.push(next);
    }
    out
}

pub fn prompt_ids() -> Vec<TokenId> {
    // `<s>` and 40 regular tokens (no specials: the fixture's are 0..16).
    std::iter::once(1).chain((0..40u32).map(|i| 16 + (i * 37 + 11) % 496)).collect()
}

/// A chain window of K drafts computes, row for row, what K + 1 decode steps compute: the same
/// logits and the same KV rows, bit for bit — for K = 6 and 7 (one operand) and 12 and 15 (two).
pub fn chain_windows_are_decoding(bytes: &[u8]) {
    let prompt = prompt_ids();
    let p = prompt.len() as u64;
    for k in [6usize, 7, 12, 15] {
        let (mut win, mut seq) = (Seam::new(bytes), Seam::new(bytes));
        assert!(same_bits(&win.prefill(&prompt), &seq.prefill(&prompt)));
        // Row 0 the last emitted token, then K drafts — any tokens: a window computes what it is given.
        let tokens: Vec<TokenId> = (0..=k as u32).map(|i| 16 + (i * 101 + 7) % 496).collect();
        let got = win.window(p, &tokens, None);
        let want = seq.decode(p, &tokens);
        assert_eq!(got.len(), k + 1);
        for r in 0..=k {
            assert!(same_bits(&got[r], &want[r]), "K = {k}: row {r}");
        }
        assert_eq!(win.kv_rows(0, p + k as u64 + 1), seq.kv_rows(0, p + k as u64 + 1), "K = {k}: the KV arena");
    }
}

/// A draft tree runs every row against its own path: each row's logits are those sequential
/// decoding gives its root path. Verification walks the tree with the target's own tokens,
/// the KV moves put the accepted path in line, and decoding continues exactly as if the path had
/// been decoded one token at a time.
pub fn tree_windows_are_decoding(bytes: &[u8]) {
    let prompt = prompt_ids();
    let p = prompt.len() as u64;
    // The target's own continuation, which the drafts below get partly right.
    let truth = greedy_on(&mut Seam::new(bytes), &prompt, 16);
    // Each tree with the rows whose drafts are right; every other draft is off by one token.
    let cases = [
        // A deep tree of K = 12: the chain is right to draft 2, then draft 3's sibling (row 15).
        (WindowShape::deep(12, 16).unwrap(), vec![1, 2, 15]),
        // A comb of 4 levels of 2: the spine twice, then the third level's second child.
        (WindowShape::comb(4, 2).unwrap(), vec![1, 3, 6]),
        // Off the first draft at once: every row of the path moves.
        (WindowShape::from_parents(&[SPK_TREE_ROOT, 0, 0, 2, 2, 3, 5]).unwrap(), vec![2, 3, 5, 6]),
    ];
    for (shape, right) in &cases {
        let rows = shape.rows() as usize;
        let tokens: Vec<TokenId> = (0..rows)
            .map(|r| {
                let t = truth[shape.depth(r) as usize];
                if r == 0 || right.contains(&r) {
                    t
                } else {
                    (t + 1) % 512
                }
            })
            .collect();
        let mut win = Seam::new(bytes);
        win.prefill(&prompt);
        // The window's input is the first emitted token, at position p.
        let got = win.window(p, &tokens, Some(shape.parents()));
        let mut seq = Seam::new(bytes);
        seq.prefill(&prompt);
        for (r, logits) in got.iter().enumerate() {
            let mut path = vec![r];
            while let Some(q) = shape.parent(*path.last().unwrap()) {
                path.push(q);
            }
            let path_tokens: Vec<TokenId> = path.iter().rev().map(|&q| tokens[q]).collect();
            let want = seq.decode(p, &path_tokens).pop().unwrap();
            assert!(same_bits(logits, &want), "{:?}: row {r} (depth {})", shape.parents(), shape.depth(r));
        }
        let sampled: Vec<TokenId> = got.iter().map(|l| argmax(l)).collect();
        let v = verify_tree(shape, &tokens, &sampled);
        let accepted = v.accepted() as usize;
        let path: Vec<u32> = std::iter::once(0).chain(right.iter().map(|&r| r as u32)).collect();
        assert_eq!(v.path.as_slice(), path.as_slice(), "{:?}", shape.parents());
        assert_eq!(v.emitted.as_slice(), &truth[1..accepted + 2], "the tree emits the target's own tokens");
        let moves: Vec<(u32, u32)> = path.iter().enumerate().filter(|&(i, &n)| n as usize != i).map(|(i, &n)| (n, i as u32)).collect();
        assert_eq!(v.moves.as_slice(), moves.as_slice());
        win.commit(p, rows as u32, &v.moves);
        // The committed context is the path, in line; the next window starts after it.
        let mut cold = Seam::new(bytes);
        cold.prefill(&prompt);
        cold.decode(p, &truth[..accepted + 1]);
        let next = p + accepted as u64 + 1;
        assert_eq!(win.kv_rows(0, next), cold.kv_rows(0, next), "{:?}: the committed KV rows", shape.parents());
        let a = win.decode(next, &truth[accepted + 1..accepted + 4]);
        let b = cold.decode(next, &truth[accepted + 1..accepted + 4]);
        assert!(a.iter().zip(&b).all(|(x, y)| same_bits(x, y)), "{:?}: decoding after the commit", shape.parents());
    }
}

/// The reference backend posing as a device, with the dense attention kernels (K15, K16) or, as
/// every device backend today, without them.
pub struct AsDevice {
    inner: ReferenceBackend,
    caps: DeviceCaps,
    dense_kernels: bool,
}

impl AsDevice {
    pub fn new(dense_kernels: bool) -> AsDevice {
        let inner = ReferenceBackend::new();
        let caps = DeviceCaps { name: "a device".into(), is_reference: false, ..inner.caps().clone() };
        AsDevice { inner, caps, dense_kernels }
    }
}

impl Backend for AsDevice {
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.inner.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn max_program_rows(&self) -> u32 {
        self.inner.max_program_rows()
    }
    fn has_dense_kernels(&self) -> bool {
        self.dense_kernels
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_dense(call)
    }
}

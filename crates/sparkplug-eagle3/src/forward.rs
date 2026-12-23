// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Derived in part from spark.cu (https://github.com/andginja/spark.cu): the fusion of the 3-tap drafter.
// Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE.

//! The CPU reference of the 3-tap drafter (ADR-013 §2.3): taps → fusion → the MTP block → the head.
//!
//! The fusion follows spark.cu v7's kernels (BF16 at every buffer, FP32 inside); the block follows
//! sparkplug's own reference kernels for the MTP draft step (`hybrid.rs` `mtp_append`, `mtp_attend`,
//! `mtp_ffn`, `mtp_head`; `reference/k02,k03,k05,k06,k11,k12,k13`), rounding where they round:
//!
//! | Value | Rounded to | As in |
//! |---|---|---|
//! | `[norm_e(emb) ‖ norm_h(h)]`, block input `x`, `qkv`, attention, `r1` | BF16 | K02 pair, K03, K12 |
//! | the K and V of a row, and its indexer key | FP8, a power-of-two scale per 128 values | K11 |
//! | router logits | FP32 | K05 |
//! | latent `lat_a` (MXFP4 experts take FP16) | FP16 | K03 `Epi::Half` |
//! | expert hidden `h = relu²_clamped(W1·a)·¼` | FP16 | K06/K08 |
//! | `Σ slots (W2·h)·w·4`, latent norm, `latent_up + r1`, shared, output, `out_norm` | BF16 | K06, K03 |
//!
//! Attention is MQA over the rows that the DSA indexer selects: all of them while the context has no more
//! than `idx_topk` (2,048), then the `idx_topk` with the highest scores. The indexer is frozen: it is in the
//! base, and not in a drafter's file.
//!
//! So [`draft`] is the engine's drafter to the bit, as the reference kernels run it. `tests/engine.rs`
//! compares the two: what the engine stores of every row, and the output and the logits of every draft.
//!
//! A drafter whose values run out of a format's range is one that drafts badly, and nothing worse: the trunk
//! rejects what it does not say itself. So values that are no numbers go through the block, and where they are
//! ranked it is as the device's kernels rank them: behind every number, and never the head's choice but in its
//! first row. What the caller gets wrong, a token without an embedding or a vector of another length, panics.
use std::cmp::Ordering;

use sparkplug_core::layouts::GroupMatrix;
use sparkplug_core::numerics::{clamped_relu2_bf16, clamped_relu2_f32, e4m3_to_f32, f32_to_e4m3, round_bf16, round_f16, sigmoid};

use crate::arch::Eagle3Arch;

/// A decoded linear weight `[n, k]`.
#[derive(Debug, Clone, PartialEq)]
pub enum Mat {
    /// Row-major FP32 values (a RAW_BF16 tensor, or the HF tensor itself).
    Dense { n: usize, k: usize, w: Vec<f32> },
    /// INT4 or MXFP8: per-32-column groups, the scale applied to each group's partial sum (K03).
    Group(GroupMatrix),
}

impl Mat {
    pub fn dense(n: usize, k: usize, w: Vec<f32>) -> Mat {
        assert_eq!(w.len(), n * k, "dense matrix [{n}, {k}]");
        Mat::Dense { n, k, w }
    }
    pub fn zeros(n: usize, k: usize) -> Mat {
        Mat::dense(n, k, vec![0.0; n * k])
    }
    pub fn n(&self) -> usize {
        match self {
            Mat::Dense { n, .. } => *n,
            Mat::Group(g) => g.n,
        }
    }
    pub fn k(&self) -> usize {
        match self {
            Mat::Dense { k, .. } => *k,
            Mat::Group(g) => g.k,
        }
    }
    /// `W · x` in FP32, each row's dot in index order.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.k());
        let mut y = vec![0.0f32; self.n()];
        match self {
            Mat::Dense { n, k, w } => {
                for (r, yr) in y.iter_mut().enumerate().take(*n) {
                    *yr = dot(&w[r * k..(r + 1) * k], x);
                }
            }
            Mat::Group(g) => g.matvec(x, &mut y),
        }
        y
    }
}

/// One routed expert, decoded: `W1 [n_mid, k_lat]`, `W2 [k_lat, n_mid]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Expert {
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
}

/// The block's DSA indexer: which rows of a long context a row attends to.
#[derive(Debug, Clone, PartialEq)]
pub struct Indexer {
    /// The queries `[idx_heads · idx_dim, d]`.
    pub wq: Mat,
    /// `wk ‖ wp` `[idx_dim + idx_heads, d]`: the key of a row, and what each head counts for it.
    pub wk_wp: Vec<f32>,
    /// LayerNorms, weight and bias: of the input that the queries read `[d]`, and of the keys `[idx_dim]`.
    pub q_norm: [Vec<f32>; 2],
    pub k_norm: [Vec<f32>; 2],
}

/// The MTP block's weights (the overlay's 24 tensors plus the frozen ones it reads).
#[derive(Debug, Clone, PartialEq)]
pub struct BlockWeights {
    pub norm_e: Vec<f32>,
    pub norm_h: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub shortcut_norm: Vec<f32>,
    pub out_norm: Vec<f32>,
    /// `mtp_linear` `[d, 2·d]` (`MTP_EAGLE`).
    pub eagle: Mat,
    /// `wq ‖ wk ‖ wv` `[q + 2·head_dim, d]`.
    pub qkv: Mat,
    pub indexer: Indexer,
    pub o_proj: Mat,
    pub gate: Mat,
    pub router_bias: Vec<f32>,
    pub latent_down: Mat,
    pub latent_norm: Vec<f32>,
    pub latent_up: Mat,
    pub experts: Vec<Expert>,
    pub shared_w1: Mat,
    pub shared_w2: Mat,
}

/// Everything a draft step reads.
#[derive(Debug, Clone, PartialEq)]
pub struct DrafterWeights {
    pub arch: Eagle3Arch,
    /// `[d, 3·d]`; `None` is the plain MTP drafter.
    pub fc_3tap: Option<Mat>,
    pub block: BlockWeights,
    /// `[vocab, d]`, BF16 values.
    pub embed: Vec<f32>,
    /// The draft head `[rows, d]` and, for a shortlist head, the token of each row.
    pub head: Mat,
    pub head_ids: Option<Vec<u32>>,
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// RMSNorm as sparkplug's reference computes it: FP32 mean square in index order, `1 / √(ms + ε)`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

fn bf16(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(round_bf16).collect()
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `u(x)`: RMSNorm with unit weights, rounded to BF16 (`eagle3_pack_tap_unit_rmsnorm_bf16_kernel`).
pub fn unit_rms_bf16(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().map(|v| round_bf16(v * r)).collect()
}

/// The three taps of one trunk row, as the trunk stores them.
#[derive(Debug, Clone, PartialEq)]
pub struct Taps {
    /// `u(xa)` of the two mixer-input taps.
    pub t0: Vec<f32>,
    pub t1: Vec<f32>,
    /// `fin`, verbatim.
    pub t2: Vec<f32>,
}

impl Taps {
    /// Capture: `xa0`, `xa1` are the two tapped blocks' normed mixer inputs, `fin` the readout.
    pub fn capture(xa0: &[f32], xa1: &[f32], fin: &[f32], eps: f32) -> Taps {
        Taps { t0: unit_rms_bf16(xa0, eps), t1: unit_rms_bf16(xa1, eps), t2: fin.to_vec() }
    }

    /// `h_cat = [t₀ ‖ t₁ ‖ u(t₂)]` (`eagle3_build_hcat_bf16_kernel`).
    pub fn hcat(&self, eps: f32) -> Vec<f32> {
        let mut h = Vec::with_capacity(3 * self.t0.len());
        h.extend_from_slice(&self.t0);
        h.extend_from_slice(&self.t1);
        h.extend(unit_rms_bf16(&self.t2, eps));
        h
    }
}

/// `h_fused = bf16(bf16(fc · h_cat) + fin)`: the linear writes BF16, the residual add is FP32
/// then rounded (`plain_residual_add_bf16_kernel`).
pub fn fuse(fc: &Mat, taps: &Taps, fin: &[f32], eps: f32) -> Vec<f32> {
    let d = fc.n();
    assert_eq!([taps.t0.len(), taps.t1.len(), taps.t2.len(), fin.len()], [d; 4], "the taps and the readout of a trunk with {d} dimensions");
    let f = bf16(fc.matvec(&taps.hcat(eps)));
    bf16(add(&f, fin))
}

/// What the drafter's context keeps of a row, as K11 stores it.
#[derive(Debug, Clone, PartialEq)]
pub struct KvRow {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// The indexer's key.
    pub key: Vec<f32>,
}

/// The drafter's context: a row for every position.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftKv {
    pub rows: Vec<KvRow>,
}

impl DraftKv {
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    /// Rolls the context back to its first `n` rows. That is all it takes to undo a window whose drafts were
    /// rejected: a row depends on nothing behind it, and what was drafted from it is not in the context.
    pub fn truncate(&mut self, n: usize) {
        assert!(n <= self.len(), "a context of {} rows does not go back to {n}", self.len());
        self.rows.truncate(n);
    }
}

/// What one pass of the block yields for one row.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockOut {
    /// `out_norm(out)`: what the head reads and the next chained draft pairs.
    pub normed: Vec<f32>,
    pub logits: Vec<f32>,
    /// The head's argmax (lowest row on ties), as a token id.
    pub token: u32,
}

/// The larger one first and what is no number last, in an order that is total but for zeros and NaNs, which
/// are alike.
fn descending(a: f32, b: f32) -> Ordering {
    b.partial_cmp(&a).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// K05 without pruning (the drafter's MoE routes all `top_k`): `σ(logit) + bias` picks, `σ(logit)`
/// weighs, the kept weights renormalised to sum 1 and scaled by `routed_scale`. Ties go to the
/// lower expert, and a key that is no number is −∞.
pub fn select_routes(logits: &[f32], bias: &[f32], top_k: usize, routed_scale: f32) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let key = |e: usize| Some(sigmoid(logits[e]) + bias[e]).filter(|k| !k.is_nan()).unwrap_or(f32::NEG_INFINITY);
    order.sort_by(|&a, &b| descending(key(a), key(b)).then(a.cmp(&b)));
    let routes: Vec<(usize, f32)> = order[..top_k].iter().map(|&e| (e, sigmoid(logits[e]))).collect();
    let kept: f32 = routes.iter().map(|r| r.1).sum();
    routes.into_iter().map(|(e, w)| (e, w / kept * routed_scale)).collect()
}

/// Index of the largest value; the lowest index on ties. A NaN is larger than nothing, and nothing is larger
/// than a NaN that comes first: that one is the pick, as it is the engine's.
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// `x` as FP8 with one scale gives it back. The scale is K11's: the power of two at or above the largest
/// magnitude over 448, and 1 for zeros.
fn fp8(x: &[f32]) -> Vec<f32> {
    let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let s = f32::from_bits(((amax / 448.0).to_bits() + 0x7F_FFFF) & 0x7F80_0000);
    let s = if s == 0.0 || !s.is_finite() { 1.0 } else { s };
    x.iter().map(|v| e4m3_to_f32(f32_to_e4m3(v / s)) * s).collect()
}

/// The dot product in the order that K11 defines for `wk_wp`, whose results become state: 64 strided
/// sums, neighbours added, then pairwise with strides 16 to 1.
fn dot_lanes64(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 64];
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        s[i % 64] += x * y;
    }
    let mut v: [f32; 32] = std::array::from_fn(|l| s[2 * l] + s[2 * l + 1]);
    for stride in [16, 8, 4, 2, 1] {
        v = std::array::from_fn(|l| v[l] + v[l ^ stride]);
    }
    v[0]
}

fn layer_norm(x: &[f32], [w, b]: &[Vec<f32>; 2]) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + 1e-6).sqrt();
    x.iter().zip(w.iter().zip(b)).map(|(v, (g, bias))| (v - mean) * r * g + bias).collect()
}

/// K11's top-k: the rows of `context` that the last of them attends to, in order. Of two that score alike
/// it is the later one, and one whose score is no number comes after all others.
fn select<'a>(w: &DrafterWeights, row: &Entered, context: &[&'a KvRow]) -> Vec<&'a KvRow> {
    let (ix, dim) = (&w.block.indexer, w.arch.idx_dim);
    if context.len() <= w.arch.idx_topk {
        return context.to_vec();
    }
    let q = bf16(ix.wq.matvec(&row.x_ln));
    let score = |key: &[f32]| q.chunks(dim).zip(&row.head_w).map(|(q, w)| w * dot(q, key).max(0.0)).sum::<f32>();
    let mut order: Vec<(f32, usize)> = context.iter().enumerate().map(|(i, r)| (score(&r.key), i)).collect();
    order.sort_by(|a, b| descending(a.0, b.0).then(b.1.cmp(&a.1)));
    order.truncate(w.arch.idx_topk);
    order.sort_unstable_by_key(|&(_, i)| i);
    order.into_iter().map(|(_, i)| context[i]).collect()
}

/// MQA of one query row over `rows`, per K12: scores `k·q / √hd`, softmax, weighted V.
fn attend(q: &[f32], rows: &[&KvRow], heads: usize, hd: usize) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; heads * hd];
    for h in 0..heads {
        let qh = &q[h * hd..(h + 1) * hd];
        let sc: Vec<f32> = rows.iter().map(|r| dot(&r.k, qh) * scale).collect();
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
        let z: f32 = p.iter().sum();
        for (p, r) in p.iter().zip(rows) {
            for (o, v) in out[h * hd..(h + 1) * hd].iter_mut().zip(&r.v) {
                *o += p / z * v;
            }
        }
    }
    out
}

/// A row that has entered the block: what the rest of it goes on with, and what the context keeps.
#[derive(Debug, Clone, PartialEq)]
pub struct Entered {
    /// The block's input, and the queries of its attention.
    pub x: Vec<f32>,
    pub q: Vec<f32>,
    /// For the indexer: the input its queries are made of, and what each of its heads counts.
    pub x_ln: Vec<f32>,
    pub head_w: Vec<f32>,
    pub kv: KvRow,
}

/// The first part of the block, which needs no context: the pair `(token, hidden)` → block input → the row
/// that K11 appends. For the rows of a prompt it is all that the engine runs.
pub fn enter(w: &DrafterWeights, token: u32, hidden: &[f32]) -> Entered {
    let (a, b, ix) = (&w.arch, &w.block, &w.block.indexer);
    let (d, hd, q) = (a.d_model, a.head_dim, a.dsa_q());
    assert!((token as usize) < a.vocab, "token {token} in a vocabulary of {}", a.vocab);
    assert_eq!(hidden.len(), d, "the hidden vector beside token {token}");
    let emb = &w.embed[token as usize * d..(token as usize + 1) * d];
    let mut pair = bf16(rms_norm(emb, &b.norm_e, a.eps));
    pair.extend(bf16(rms_norm(hidden, &b.norm_h, a.eps)));
    let x = bf16(b.eagle.matvec(&pair));
    let xa = bf16(rms_norm(&x, &b.attn_norm, a.eps));
    let mut qkv = bf16(b.qkv.matvec(&xa));
    let stored = |x: &[f32]| x.chunks(128).flat_map(fp8).collect::<Vec<f32>>();
    let (k, v) = (stored(&qkv[q..q + hd]), stored(&qkv[q + hd..]));
    qkv.truncate(q);
    let mut key: Vec<f32> = ix.wk_wp.chunks(d).map(|r| dot_lanes64(r, &xa)).collect();
    let hs = 1.0 / ((a.idx_dim as f32).sqrt() * (a.idx_heads as f32).sqrt());
    let head_w = key.split_off(a.idx_dim).iter().map(|v| v * hs).collect();
    let key = fp8(&layer_norm(&key, &ix.k_norm));
    Entered { x, q: qkv, x_ln: bf16(layer_norm(&xa, &ix.q_norm)), head_w, kv: KvRow { k, v, key } }
}

/// The rest of the block: attention over `context`, whose last row is this one's, then latent MoE and
/// shared expert → `out_norm` → head.
pub fn leave(w: &DrafterWeights, row: &Entered, context: &[&KvRow]) -> BlockOut {
    let (a, b, x) = (&w.arch, &w.block, &row.x);
    let att = bf16(attend(&row.q, &select(w, row, context), a.heads, a.head_dim));
    let r1 = bf16(add(&b.o_proj.matvec(&att), x));
    // The FFN: shared expert on the normed residual, routed experts on the normed block input.
    let shared_x = bf16(rms_norm(&r1, &b.ffn_norm, a.eps));
    let routed_x = bf16(rms_norm(x, &b.shortcut_norm, a.eps));
    let routes = select_routes(&b.gate.matvec(&routed_x), &b.router_bias, a.top_k, a.routed_scale);
    let lat_a: Vec<f32> = b.latent_down.matvec(&routed_x).into_iter().map(round_f16).collect();
    let (nm, kl) = (a.expert.n_mid, a.expert.k_lat);
    let mut lat_sum = vec![0.0f32; kl];
    for &(e, rw) in &routes {
        let ex = &b.experts[e];
        let h: Vec<f32> = (0..nm).map(|i| round_f16(clamped_relu2_f32(dot(&ex.w1[i * kl..(i + 1) * kl], &lat_a), a.clamp) * 0.25)).collect();
        for (j, s) in lat_sum.iter_mut().enumerate() {
            *s += dot(&ex.w2[j * nm..(j + 1) * nm], &h) * rw * 4.0;
        }
    }
    let lat_out = bf16(rms_norm(&lat_sum, &b.latent_norm, a.eps));
    let lat_up = bf16(add(&b.latent_up.matvec(&lat_out), &r1));
    let shared_h: Vec<f32> = b.shared_w1.matvec(&shared_x).into_iter().map(|v| clamped_relu2_bf16(round_bf16(v), a.clamp)).collect();
    let out = bf16(add(&b.shared_w2.matvec(&shared_h), &lat_up));
    let normed = bf16(rms_norm(&out, &b.out_norm, a.eps));
    let logits = w.head.matvec(&normed);
    let row = argmax(&logits);
    let token = w.head_ids.as_ref().map_or(row as u32, |ids| ids[row]);
    BlockOut { normed, logits, token }
}

/// One row through the whole block, its KV row appended to `kv`.
pub fn block(w: &DrafterWeights, kv: &mut DraftKv, token: u32, hidden: &[f32]) -> BlockOut {
    let row = enter(w, token, hidden);
    kv.rows.push(row.kv.clone());
    leave(w, &row, &kv.rows.iter().collect::<Vec<_>>())
}

/// One trunk row as the drafter pairs it: the token sampled from it, its readout and its taps.
#[derive(Debug, Clone, Copy)]
pub struct TrunkRow<'a> {
    pub token: u32,
    pub fin: &'a [f32],
    pub taps: Option<&'a Taps>,
}

/// The hidden input the block pairs with a trunk row: `h_fused` when the drafter has `fc_3tap` and
/// the row its taps, `fin` otherwise.
pub fn trunk_hidden(w: &DrafterWeights, row: &TrunkRow) -> Vec<f32> {
    match (&w.fc_3tap, row.taps) {
        (Some(fc), Some(t)) => fuse(fc, t, row.fin, w.arch.eps),
        _ => row.fin.to_vec(),
    }
}

/// The drafts behind a trunk row that has entered the block and is the last of `context`, as many as are
/// taken. The first is the block's output for the row. Every other one pairs the draft before it with the
/// output that made it, and its KV row is the chain's alone: it lies beyond the context, and the next window
/// writes that position again from what was sampled (`hybrid.rs` `mtp_more_drafts`).
pub fn chain<'a>(w: &'a DrafterWeights, row: &'a Entered, context: &'a [&'a KvRow]) -> impl Iterator<Item = BlockOut> + 'a {
    let (mut own, mut last) = (Vec::<KvRow>::new(), None::<BlockOut>);
    std::iter::from_fn(move || {
        let next = last.as_ref().map(|prev| enter(w, prev.token, &prev.normed));
        own.extend(next.iter().map(|e| e.kv.clone()));
        let context: Vec<&KvRow> = context.iter().copied().chain(&own).collect();
        last = Some(leave(w, next.as_ref().unwrap_or(row), &context));
        last.clone()
    })
}

/// A step's drafting: the trunk rows, in order, join the context, and `k` drafts are made behind the last
/// of them, the commit row ([`chain`]).
pub fn draft(w: &DrafterWeights, kv: &mut DraftKv, rows: &[TrunkRow], k: usize) -> Vec<BlockOut> {
    let mut last = None;
    for r in rows {
        let row = enter(w, r.token, &trunk_hidden(w, r));
        kv.rows.push(row.kv.clone());
        last = Some(row);
    }
    last.map_or_else(Vec::new, |row| chain(w, &row, &kv.rows.iter().collect::<Vec<_>>()).take(k).collect())
}

#[cfg(test)]
mod tests {
    use sparkplug_core::ArchId;
    use sparkplug_format::fixture::Rng;
    use sparkplug_format::MemStore;

    use super::*;
    use crate::{fixture, load};

    #[test]
    fn unit_rms_is_scale_free_and_normalised() {
        let x: Vec<f32> = (0..64).map(|i| round_bf16((i as f32 - 20.0) * 0.37)).collect();
        let u = unit_rms_bf16(&x, 1e-5);
        let ms = u.iter().map(|v| (v * v) as f64).sum::<f64>() / 64.0;
        assert!((ms - 1.0).abs() < 0.01, "{ms}");
        // ×2 is exact in FP32 and BF16: the same output to the bit.
        let x2: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
        assert_eq!(unit_rms_bf16(&x2, 0.0), unit_rms_bf16(&x, 0.0));
        assert!(u.iter().all(|&v| round_bf16(v) == v));
    }

    #[test]
    fn hcat_concatenates_the_two_captured_taps_and_the_normed_final() {
        let d = 32;
        let xa0: Vec<f32> = (0..d).map(|i| i as f32).collect();
        let xa1: Vec<f32> = (0..d).map(|i| -(i as f32) * 0.5).collect();
        let fin: Vec<f32> = (0..d).map(|i| round_bf16(1.0 + i as f32 * 0.01)).collect();
        let t = Taps::capture(&xa0, &xa1, &fin, 1e-5);
        assert_eq!(t.t2, fin, "the final tap is stored verbatim");
        let h = t.hcat(1e-5);
        assert_eq!(h.len(), 3 * d);
        assert_eq!(&h[..d], &unit_rms_bf16(&xa0, 1e-5)[..]);
        assert_eq!(&h[d..2 * d], &unit_rms_bf16(&xa1, 1e-5)[..]);
        assert_eq!(&h[2 * d..], &unit_rms_bf16(&fin, 1e-5)[..]);
    }

    #[test]
    fn a_zero_fusion_matrix_leaves_the_hidden_input_unchanged() {
        let d = 32;
        let fin: Vec<f32> = (0..d).map(|i| round_bf16((i as f32).sin() * 3.0)).collect();
        let t = Taps::capture(&fin, &fin, &fin, 1e-5);
        assert_eq!(fuse(&Mat::zeros(d, 3 * d), &t, &fin, 1e-5), fin);
        // A unit selector on the third tap: h_fused = bf16(u(fin) + fin).
        let mut sel = vec![0.0f32; d * 3 * d];
        for r in 0..d {
            sel[r * 3 * d + 2 * d + r] = 1.0;
        }
        let u = unit_rms_bf16(&fin, 1e-5);
        let want: Vec<f32> = u.iter().zip(&fin).map(|(a, b)| round_bf16(a + b)).collect();
        assert_eq!(fuse(&Mat::dense(d, 3 * d, sel), &t, &fin, 1e-5), want);
    }

    #[test]
    fn routes_follow_k05() {
        let logits = [0.0, 2.0, -1.0, 2.0, 0.5];
        let bias = [0.0, 0.0, 3.0, 0.0, 0.0];
        let r = select_routes(&logits, &bias, 3, 3.16);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 1, 3], "bias picks; ties to the lower expert");
        let s: f32 = r.iter().map(|x| x.1).sum();
        assert!((s - 3.16).abs() < 1e-5);
        assert!((r[0].1 / r[1].1 - sigmoid(-1.0) / sigmoid(2.0)).abs() < 1e-6, "weights are σ(logit), not the key");
        assert_eq!(argmax(&[1.0, 3.0, 3.0, -1.0]), 1);
    }

    /// Sorting panics over an order that is none, which it is if a NaN is as good as every number.
    #[test]
    fn experts_whose_logits_are_no_numbers_come_last() {
        let mut rng = Rng::new(3);
        for of in [2, 3, 20, 200] {
            let logits: Vec<f32> = (0..512).map(|_| if rng.next_u64() % of == 0 { f32::NAN } else { rng.normal() }).collect();
            let mut want: Vec<usize> = (0..512).filter(|&e| !logits[e].is_nan()).collect();
            want.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let routes = select_routes(&logits, &[0.0; 512], 10, 3.16);
            assert_eq!(routes.iter().map(|r| r.0).collect::<Vec<_>>(), want[..10], "one NaN in {of}");
            assert!((routes.iter().map(|r| r.1).sum::<f32>() - 3.16).abs() < 1e-4);
        }
        // With too few others, the first of them.
        let mut logits = [f32::NAN; 40];
        logits[7] = -3.0;
        assert_eq!(select_routes(&logits, &[0.0; 40], 3, 1.0).iter().map(|r| r.0).collect::<Vec<_>>(), [7, 0, 1]);
    }

    /// Where a score is in the order of the device's K11 (`k11_dsa.cu`, `okey`).
    fn device_key(score: f32) -> u32 {
        match score.to_bits() {
            b if b << 1 == 0 => 1 << 31,
            _ if score.is_nan() => 0,
            b if b >> 31 == 1 => !b,
            b => b | 1 << 31,
        }
    }

    /// A head whose weight overflows makes an infinity of every score but 0, and a NaN of that.
    #[test]
    fn the_rows_attended_to_are_those_of_the_device_whatever_their_scores_are() {
        let a = fixture::tiny();
        let mut w = load(&MemStore::from_bytes(&fixture::base_artifact(&a, ArchId::TINY_FIXTURE, 7)).unwrap(), &a).unwrap();
        // The first head asks for what a key begins with, and the other one for nothing.
        let first = |n: usize| (0..n).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
        w.block.indexer.wq = Mat::dense(a.idx_heads * a.idx_dim, a.d_model, first(a.idx_heads * a.idx_dim * a.d_model));
        let mut rng = Rng::new(4);
        for weight in [1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for n in [a.idx_topk + 1, 40, 200] {
                let begins: Vec<f32> = (0..n).map(|_| (rng.next_u64() % 9) as f32 - 4.0).collect();
                let rows: Vec<KvRow> = begins.iter().map(|&b| KvRow { k: vec![], v: vec![], key: first(a.idx_dim).iter().map(|x| b * x).collect() }).collect();
                let row = Entered { x: vec![], q: vec![], x_ln: first(a.d_model), head_w: vec![weight, 0.0], kv: rows[n - 1].clone() };
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by_key(|&i| std::cmp::Reverse((device_key(weight * begins[i].max(0.0)), i)));
                let mut want = order[..a.idx_topk].to_vec();
                want.sort_unstable();
                let context: Vec<&KvRow> = rows.iter().collect();
                let at = |r: &KvRow| rows.iter().position(|x| std::ptr::eq(x, r)).unwrap();
                assert_eq!(select(&w, &row, &context).into_iter().map(at).collect::<Vec<_>>(), want, "{n} rows by {weight}");
            }
        }
    }
}

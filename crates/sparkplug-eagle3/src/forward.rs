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
mod mat;
pub use mat::Mat;
pub(crate) use mat::LANES;

use std::borrow::Cow;
use std::cmp::Ordering;

use sparkplug_core::numerics::{clamped_relu2_bf16, clamped_relu2_f32, round_bf16, sigmoid};

use crate::arch::Eagle3Arch;
use mat::products;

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
    assert_eq!(a.len(), b.len(), "the dot of two vectors");
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// RMSNorm as sparkplug's reference computes it: FP32 mean square in index order, `1 / √(ms + ε)`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len(), "a vector and the weights of its norm");
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

fn bf16(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(round_bf16).collect()
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    debug_assert_eq!(a.len(), b.len());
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
        assert_eq!([xa0.len(), xa1.len()], [fin.len(); 2], "the taps of one row");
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

/// `of` every one of `n` rows.
fn each<T>(n: usize, of: impl Fn(usize) -> T) -> Vec<T> {
    (0..n).map(of).collect()
}

/// `h_fused = bf16(bf16(fc · h_cat) + fin)`: the linear writes BF16, the residual add is FP32
/// then rounded (`plain_residual_add_bf16_kernel`).
pub fn fuse(fc: &Mat, taps: &Taps, fin: &[f32], eps: f32) -> Vec<f32> {
    fuse_all(fc, &[(taps, fin)], eps).remove(0)
}

/// [`fuse`] for many rows.
fn fuse_all(fc: &Mat, rows: &[(&Taps, &[f32])], eps: f32) -> Vec<Vec<f32>> {
    let d = fc.n();
    let hcat = each(rows.len(), |i| {
        let (taps, fin) = rows[i];
        assert_eq!([taps.t0.len(), taps.t1.len(), taps.t2.len(), fin.len()], [d; 4], "the taps and the readout of a trunk with {d} dimensions");
        taps.hcat(eps)
    });
    fc.matvecs(&hcat).into_iter().zip(rows).map(|(f, (_, fin))| bf16(add(&bf16(f), fin))).collect()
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
    assert_eq!(logits.len(), bias.len(), "the experts' logits and their biases");
    assert!(top_k <= logits.len(), "{top_k} routes to {} experts", logits.len());
    let key = |(logit, bias): (&f32, &f32)| Some(sigmoid(*logit) + bias).filter(|k| !k.is_nan()).unwrap_or(f32::NEG_INFINITY);
    let keys: Vec<f32> = logits.iter().zip(bias).map(key).collect();
    let chosen = first((0..keys.len()).collect(), top_k, |a, b| descending(keys[*a], keys[*b]).then(a.cmp(b)));
    let routes: Vec<(usize, f32)> = chosen.into_iter().map(|e| (e, sigmoid(logits[e]))).collect();
    let kept: f32 = routes.iter().map(|r| r.1).sum();
    routes.into_iter().map(|(e, w)| (e, w / kept * routed_scale)).collect()
}

/// The first `n` of `all` in the order of `by`, which has to be a total one.
fn first(mut all: Vec<usize>, n: usize, by: impl Fn(&usize, &usize) -> Ordering) -> Vec<usize> {
    if n < all.len() {
        all.select_nth_unstable_by(n, &by);
        all.truncate(n);
    }
    all.sort_unstable_by(by);
    all
}

/// Index of the largest value; the lowest index on ties. A NaN is larger than nothing, and nothing is larger
/// than a NaN that comes first: that one is the pick, as it is the engine's.
pub fn argmax(v: &[f32]) -> usize {
    assert!(!v.is_empty(), "the largest of no values");
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// `x` as the nearest value of a float with `mantissa` bits whose normal values begin at 2^`least`, and as the even one
/// of two. How far that float goes is up to the caller.
fn nearest(x: f32, mantissa: u32, least: i32) -> f32 {
    let exponent = (x.to_bits() & 0x7F80_0000).max(((127 + least) as u32) << 23);
    // The power of two beside which FP32 is as coarse as that float is where `x` is: their sum rounds as it should.
    let coarse = f32::from_bits(exponent + ((23 - mantissa) << 23));
    ((x.abs() + coarse) - coarse).copysign(x)
}

/// [`round_f16`](sparkplug_core::numerics::round_f16) without its logarithms.
fn round_f16(x: f32) -> f32 {
    // From halfway between its largest value and 2^16 on, FP16 has an infinity. A NaN stays one.
    if x.abs() < 65520.0 {
        nearest(x, 10, -14)
    } else {
        x * f32::INFINITY
    }
}

/// `e4m3_to_f32(f32_to_e4m3(x))` without its logarithms: FP8 ends at 448, and has no infinity.
fn round_e4m3(x: f32) -> f32 {
    nearest(x.clamp(-448.0, 448.0), 3, -6)
}

/// `x` as FP8 with one scale gives it back. The scale is K11's: the power of two at or above the largest
/// magnitude over 448, and 1 for zeros.
fn fp8(x: &[f32]) -> Vec<f32> {
    let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let s = f32::from_bits(((amax / 448.0).to_bits() + 0x7F_FFFF) & 0x7F80_0000);
    let s = if s == 0.0 || !s.is_finite() { 1.0 } else { s };
    x.iter().map(|v| round_e4m3(v / s) * s).collect()
}

/// [`clamped_relu2_f32`] or [`clamped_relu2_bf16`]: both are 0 where `x` is not above 0, and that takes no `tanh`.
fn relu2(of: fn(f32, f32) -> f32, x: f32, clamp: f32) -> f32 {
    if x > 0.0 {
        of(x, clamp)
    } else {
        0.0
    }
}

/// The dot product in the order that K11 defines for `wk_wp`, whose results become state: 64 strided
/// sums, neighbours added, then pairwise with strides 16 to 1.
fn dot_lanes64(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 64];
    for (a, b) in a.chunks(64).zip(b.chunks(64)) {
        s.iter_mut().zip(a.iter().zip(b)).for_each(|(s, (x, y))| *s += x * y);
    }
    let mut v: [f32; 32] = std::array::from_fn(|l| s[2 * l] + s[2 * l + 1]);
    for stride in [16, 8, 4, 2, 1] {
        v = std::array::from_fn(|l| v[l] + v[l ^ stride]);
    }
    v[0]
}

fn layer_norm(x: &[f32], [w, b]: &[Vec<f32>; 2]) -> Vec<f32> {
    assert_eq!([w.len(), b.len()], [x.len(); 2], "a vector and the weights of its norm");
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + 1e-6).sqrt();
    x.iter().zip(w.iter().zip(b)).map(|(v, (g, bias))| (v - mean) * r * g + bias).collect()
}

/// K11's top-k: the rows of `context` that the last of them attends to, in order. Of two that score alike
/// it is the later one, and one whose score is no number comes after all others.
fn select<'a>(w: &DrafterWeights, row: &Entered, context: &[&'a KvRow]) -> Vec<&'a KvRow> {
    let (ix, dim, most) = (&w.block.indexer, w.arch.idx_dim, w.arch.idx_topk);
    if context.len() <= most {
        return context.to_vec();
    }
    let q = bf16(ix.wq.matvec(&row.x_ln));
    let mut scores = vec![-0.0f32; context.len()];
    for (dots, w) in dots(context, |r| &r.key, &q, dim).iter().zip(&row.head_w) {
        scores.iter_mut().zip(dots).for_each(|(s, dot)| *s += w * dot.max(0.0));
    }
    let mut chosen = first((0..scores.len()).collect(), most, |a, b| descending(scores[*a], scores[*b]).then(b.cmp(a)));
    chosen.sort_unstable();
    chosen.into_iter().map(|i| context[i]).collect()
}

/// The queries of all heads, `dim` values each, with one of the vectors that the context keeps of every row: a head's
/// dots with all of them, head by head.
fn dots(rows: &[&KvRow], key: impl Fn(&KvRow) -> &[f32], queries: &[f32], dim: usize) -> Vec<Vec<f32>> {
    products(&rows.iter().map(|r| key(r)).collect::<Vec<_>>(), None, &queries.chunks(dim).collect::<Vec<_>>())
}

/// MQA of one query row over `rows`, per K12: scores `k·q / √hd`, softmax, weighted V.
fn attend(q: &[f32], rows: &[&KvRow], hd: usize) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    let share = |dots: Vec<f32>| {
        let sc: Vec<f32> = dots.into_iter().map(|dot| dot * scale).collect();
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
        let z: f32 = p.iter().sum();
        p.into_iter().map(|p| p / z).collect::<Vec<f32>>()
    };
    let shares: Vec<Vec<f32>> = dots(rows, |r| &r.k, q, hd).into_iter().map(share).collect();
    let mut out = vec![0.0f32; q.len()];
    for (i, row) in rows.iter().enumerate() {
        for (out, share) in out.chunks_mut(hd).zip(&shares) {
            out.iter_mut().zip(&row.v).for_each(|(o, v)| *o += share[i] * v);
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
    enter_all(w, &[(token, hidden)]).remove(0)
}

/// [`enter`] for many rows.
fn enter_all(w: &DrafterWeights, rows: &[(u32, &[f32])]) -> Vec<Entered> {
    let (a, b, ix, n) = (&w.arch, &w.block, &w.block.indexer, rows.len());
    let (d, hd, q) = (a.d_model, a.head_dim, a.dsa_q());
    let pair = each(n, |i| {
        let (token, hidden) = rows[i];
        assert!((token as usize) < a.vocab, "token {token} in a vocabulary of {}", a.vocab);
        assert_eq!(hidden.len(), d, "the hidden vector beside token {token}");
        let emb = &w.embed[token as usize * d..(token as usize + 1) * d];
        let mut pair = bf16(rms_norm(emb, &b.norm_e, a.eps));
        pair.extend(bf16(rms_norm(hidden, &b.norm_h, a.eps)));
        pair
    });
    let x: Vec<Vec<f32>> = b.eagle.matvecs(&pair).into_iter().map(bf16).collect();
    let xa = each(n, |i| bf16(rms_norm(&x[i], &b.attn_norm, a.eps)));
    let entered = |((x, xa), qkv): ((Vec<f32>, &Vec<f32>), Vec<f32>)| {
        let mut qkv = bf16(qkv);
        let stored = |x: &[f32]| x.chunks(128).flat_map(fp8).collect::<Vec<f32>>();
        let (k, v) = (stored(&qkv[q..q + hd]), stored(&qkv[q + hd..]));
        qkv.truncate(q);
        let mut key: Vec<f32> = ix.wk_wp.chunks(d).map(|r| dot_lanes64(r, xa)).collect();
        let hs = 1.0 / ((a.idx_dim as f32).sqrt() * (a.idx_heads as f32).sqrt());
        let head_w = key.split_off(a.idx_dim).iter().map(|v| v * hs).collect();
        let key = fp8(&layer_norm(&key, &ix.k_norm));
        Entered { x, q: qkv, x_ln: bf16(layer_norm(xa, &ix.q_norm)), head_w, kv: KvRow { k, v, key } }
    };
    x.into_iter().zip(&xa).zip(b.qkv.matvecs(&xa)).map(entered).collect()
}

/// What the routed experts make of a row: `Σ (W2·h)·w·4` over its routes, in the order of their selection (K06).
fn experts(w: &DrafterWeights, routes: &[(usize, f32)], lat_a: &[f32]) -> Vec<f32> {
    let (kl, clamp) = (w.arch.expert.k_lat, w.arch.clamp);
    let times = |m: &[f32], x: &[f32]| products(&m.chunks_exact(x.len()).collect::<Vec<_>>(), None, &[x]).remove(0);
    routes.iter().fold(vec![-0.0; kl], |sum, &(e, weight)| {
        // K05 drops a route without weight, and its slot stays 0 whatever the expert would have made of the row.
        if weight == 0.0 {
            return add(&sum, &vec![0.0; kl]);
        }
        let ex = &w.block.experts[e];
        let h: Vec<f32> = times(&ex.w1, lat_a).into_iter().map(|v| round_f16(relu2(clamped_relu2_f32, v, clamp) * 0.25)).collect();
        add(&sum, &times(&ex.w2, &h).into_iter().map(|v| v * weight * 4.0).collect::<Vec<_>>())
    })
}

/// The rest of the block: attention over `context`, whose last row is this one's, then latent MoE and
/// shared expert → `out_norm` → head.
pub fn leave(w: &DrafterWeights, row: &Entered, context: &[&KvRow]) -> BlockOut {
    leave_all(w, &[(row, context)]).remove(0)
}

/// [`leave`] for many rows, each with its context.
fn leave_all(w: &DrafterWeights, rows: &[(&Entered, &[&KvRow])]) -> Vec<BlockOut> {
    let (a, b, n) = (&w.arch, &w.block, rows.len());
    let norm = |x: &[f32], g: &[f32]| bf16(rms_norm(x, g, a.eps));
    let att = each(n, |i| {
        let (row, context) = rows[i];
        assert!(!context.is_empty(), "a row attends to itself at the least, and its context has no row");
        bf16(attend(&row.q, &select(w, row, context), a.head_dim))
    });
    let o = b.o_proj.matvecs(&att);
    let r1 = each(n, |i| bf16(add(&o[i], &rows[i].0.x)));
    // The FFN: shared expert on the normed residual, routed experts on the normed block input.
    let shared_x = each(n, |i| norm(&r1[i], &b.ffn_norm));
    let routed_x = each(n, |i| norm(&rows[i].0.x, &b.shortcut_norm));
    let (gate, down) = (b.gate.matvecs(&routed_x), b.latent_down.matvecs(&routed_x));
    let lat_out = each(n, |i| {
        let routes = select_routes(&gate[i], &b.router_bias, a.top_k, a.routed_scale);
        let lat_a: Vec<f32> = down[i].iter().map(|v| round_f16(*v)).collect();
        norm(&experts(w, &routes, &lat_a), &b.latent_norm)
    });
    let up = b.latent_up.matvecs(&lat_out);
    let h = b.shared_w1.matvecs(&shared_x);
    let shared_h: Vec<Vec<f32>> = each(n, |i| h[i].iter().map(|v| relu2(clamped_relu2_bf16, round_bf16(*v), a.clamp)).collect());
    let shared = b.shared_w2.matvecs(&shared_h);
    let normed = each(n, |i| {
        let lat_up = bf16(add(&up[i], &r1[i]));
        norm(&bf16(add(&shared[i], &lat_up)), &b.out_norm)
    });
    let logits = w.head.matvecs(&normed);
    let drafted = |(normed, logits): (Vec<f32>, Vec<f32>)| {
        let row = argmax(&logits);
        let token = w.head_ids.as_ref().map_or(row as u32, |ids| ids[row]);
        BlockOut { normed, logits, token }
    };
    normed.into_iter().zip(logits).map(drafted).collect()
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

/// The hidden input the block pairs with a trunk row: `h_fused` when the drafter has `fc_3tap`, which
/// takes the row's taps, and `fin` otherwise.
pub fn trunk_hidden(w: &DrafterWeights, row: &TrunkRow) -> Vec<f32> {
    trunk_hidden_all(w, &[*row]).remove(0)
}

fn trunk_hidden_all(w: &DrafterWeights, rows: &[TrunkRow]) -> Vec<Vec<f32>> {
    let Some(fc) = &w.fc_3tap else { return rows.iter().map(|r| r.fin.to_vec()).collect() };
    let read = rows.iter().map(|r| (r.taps.expect("a 3-tap drafter reads the taps of a row, and this one comes without"), r.fin));
    fuse_all(fc, &read.collect::<Vec<_>>(), w.arch.eps)
}

/// [`enter`] for rows of a trunk.
pub(crate) fn enter_trunk(w: &DrafterWeights, rows: &[TrunkRow]) -> Vec<Entered> {
    let hidden = trunk_hidden_all(w, rows);
    enter_all(w, &rows.iter().zip(&hidden).map(|(r, hidden)| (r.token, &hidden[..])).collect::<Vec<_>>())
}

/// A chain of drafts behind a trunk row. The first is the block's output for the row. Every other one pairs the
/// draft before it with the output that made it, and its KV row is the chain's alone: it lies beyond the context,
/// and the next window writes that position again from what was sampled (`hybrid.rs` `mtp_more_drafts`).
struct Chain<'a> {
    context: &'a [&'a KvRow],
    /// The row that the next draft is made from, and the KV rows of the drafts so far.
    row: Cow<'a, Entered>,
    own: Vec<KvRow>,
}

impl<'a> Chain<'a> {
    fn new(row: &'a Entered, context: &'a [&'a KvRow]) -> Chain<'a> {
        Chain { context, row: Cow::Borrowed(row), own: vec![] }
    }

    /// The next draft of every one of them.
    fn drafts(w: &DrafterWeights, chains: &[&Chain]) -> Vec<BlockOut> {
        let contexts: Vec<Vec<&KvRow>> = chains.iter().map(|c| c.context.iter().copied().chain(&c.own).collect()).collect();
        leave_all(w, &chains.iter().zip(&contexts).map(|(c, context)| (&*c.row, &context[..])).collect::<Vec<_>>())
    }

    /// Goes on behind a draft, which has entered the block.
    fn push(&mut self, row: Entered) {
        self.own.push(row.kv.clone());
        self.row = Cow::Owned(row);
    }
}

/// The drafts behind a trunk row that has entered the block and is the last of `context`, as many as are
/// taken.
pub fn chain<'a>(w: &'a DrafterWeights, row: &'a Entered, context: &'a [&'a KvRow]) -> impl Iterator<Item = BlockOut> + 'a {
    let (mut chain, mut last) = (Chain::new(row, context), None::<BlockOut>);
    std::iter::from_fn(move || {
        if let Some(prev) = &last {
            chain.push(enter(w, prev.token, &prev.normed));
        }
        last = Chain::drafts(w, &[&chain]).pop();
        last.clone()
    })
}

/// [`chain`] behind many trunk rows, [`LANES`] at a time: where one ends, the next row takes its place. `goes_on` is
/// told every draft, with what came with the row, and has the last word. Gives those back in the order that the
/// chains ended in.
pub(crate) fn chains<'a, T>(
    w: &DrafterWeights,
    mut rows: impl Iterator<Item = (T, &'a Entered, &'a [&'a KvRow])>,
    mut goes_on: impl FnMut(&mut T, &BlockOut) -> bool,
) -> Vec<T> {
    let (mut live, mut ended) = (Vec::<(T, Chain)>::new(), vec![]);
    loop {
        let free = LANES - live.len();
        live.extend(rows.by_ref().take(free).map(|(of, row, context)| (of, Chain::new(row, context))));
        if live.is_empty() {
            return ended;
        }
        let drafts = Chain::drafts(w, &live.iter().map(|c| &c.1).collect::<Vec<_>>());
        let mut on = vec![];
        for ((mut of, chain), draft) in std::mem::take(&mut live).into_iter().zip(drafts) {
            if goes_on(&mut of, &draft) {
                live.push((of, chain));
                on.push(draft);
            } else {
                ended.push(of);
            }
        }
        let entered = enter_all(w, &on.iter().map(|draft| (draft.token, &draft.normed[..])).collect::<Vec<_>>());
        live.iter_mut().zip(entered).for_each(|((_, chain), row)| chain.push(row));
    }
}

/// A step's drafting: the trunk rows, in order, join the context, and `k` drafts are made behind the last
/// of them, the commit row ([`chain`]).
pub fn draft(w: &DrafterWeights, kv: &mut DraftKv, rows: &[TrunkRow], k: usize) -> Vec<BlockOut> {
    let mut last = None;
    for rows in rows.chunks(LANES) {
        let mut entered = enter_trunk(w, rows);
        kv.rows.extend(entered.iter().map(|row| row.kv.clone()));
        last = entered.pop();
    }
    last.map_or_else(Vec::new, |row| chain(w, &row, &kv.rows.iter().collect::<Vec<_>>()).take(k).collect())
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use sparkplug_core::numerics::{self, e4m3_to_f32, f16_to_f32, f32_to_e4m3};
    use sparkplug_core::ArchId;
    use sparkplug_format::fixture::Rng;
    use sparkplug_format::MemStore;

    use super::*;
    use crate::{fixture, load};

    /// All NaNs are alike.
    fn bits(x: f32) -> u32 {
        if x.is_nan() { f32::NAN } else { x }.to_bits()
    }

    /// Values so different in size that their sum in any other order is another one.
    fn wide(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal() * 2f32.powi((rng.next_u64() % 24) as i32 - 12)).collect()
    }

    /// A drafter with random weights. It has a fusion.
    fn drafter() -> DrafterWeights {
        let a = fixture::tiny();
        let mut rng = Rng::new(8);
        let fc = (0..3 * a.d_model * a.d_model).map(|_| 0.1 * rng.normal()).collect();
        let plain = load(&MemStore::from_bytes(&fixture::base_artifact(&a, ArchId::TINY_FIXTURE, 7)).unwrap(), &a).unwrap();
        DrafterWeights { fc_3tap: Some(Mat::dense(a.d_model, 3 * a.d_model, fc)), ..plain }
    }

    /// Where the rounding to a float of these values can go wrong: at each of them, halfway to the next one and right
    /// beside both, at the ends of the formats, and anywhere. In either sign.
    fn turns(values: impl Iterator<Item = f32>) -> Vec<f32> {
        let values: Vec<f32> = values.collect();
        let halfway = values.windows(2).map(|v| (v[0] + v[1]) / 2.0);
        let ends = [464.0, 480.0, 65520.0, 65536.0, f32::MIN_POSITIVE, f32::MAX, f32::INFINITY, f32::NAN];
        let at = values.iter().copied().chain(halfway).chain(ends).map(f32::to_bits);
        let mut rng = Rng::new(9);
        let anywhere = (0..100_000).map(|_| rng.next_u64() as u32);
        at.flat_map(|x| [x.saturating_sub(1), x, x + 1]).chain(anywhere).flat_map(|x| [x, x ^ 1 << 31]).map(f32::from_bits).collect()
    }

    #[test]
    fn rounding_is_the_engine_s_to_the_bit() {
        for x in turns((0..0x7C00).map(f16_to_f32)) {
            assert_eq!(bits(round_f16(x)), bits(numerics::round_f16(x)), "{x:e} as FP16");
        }
        for x in turns((0..0x7F).map(e4m3_to_f32)) {
            assert_eq!(bits(round_e4m3(x)), bits(e4m3_to_f32(f32_to_e4m3(x))), "{x:e} as FP8");
        }
    }

    /// With the scale of its largest value, FP8 is off by a sixteenth of a value, or by half of the least step it has.
    #[test]
    fn what_the_context_keeps_is_near_and_stays_as_it_is() {
        let mut rng = Rng::new(10);
        for exponent in (-148..=120).step_by(4) {
            let x: Vec<f32> = (0..128).map(|_| rng.normal() * 2f32.powi(exponent)).collect();
            let kept = fp8(&x);
            let most = x.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            // The scale is at most twice what the largest one needs, unless FP32 has no normal power of two so small.
            let step = (most / 224.0).max(f32::MIN_POSITIVE) / 512.0;
            for (x, kept) in x.iter().zip(&kept) {
                assert!((x - kept).abs() <= (x.abs() / 16.0).max(step / 2.0), "{kept:e} for {x:e} beside {most:e}");
            }
            assert_eq!(fp8(&kept), kept, "stored again");
        }
        // A largest value of 448 powers of two has that power as its scale, and leaves the least step what it is. One that
        // is any larger has the next one, whose steps are twice as wide.
        for power in [-100, 0, 100].map(|e| 2f32.powi(e)) {
            let (most, least) = (448.0 * power, 2f32.powi(-9) * power);
            assert_eq!(fp8(&[most, least]), [most, least]);
            assert_eq!(fp8(&[f32::from_bits(most.to_bits() + 1), least]), [most, 0.0]);
        }
        assert!(fp8(&[0.0, -0.0]).into_iter().map(bits).eq([0.0, -0.0].map(bits)), "a zero keeps its sign");
    }

    #[test]
    fn an_activation_that_leaves_out_what_is_nothing_is_the_engine_s() {
        let mut rng = Rng::new(11);
        let odd = [0.0, 1e-45, f32::MIN_POSITIVE, 1e-20, 16.0, 1e6, f32::MAX, f32::INFINITY, f32::NAN];
        let of: [fn(f32, f32) -> f32; 2] = [clamped_relu2_f32, clamped_relu2_bf16];
        for x in odd.into_iter().chain((0..10_000).map(|_| 8.0 * rng.normal())).flat_map(|x| [x, -x]) {
            for (of, clamp) in of.into_iter().flat_map(|of| [(of, 16.0), (of, 1e-3)]) {
                assert_eq!(bits(relu2(of, x, clamp)), bits(of(x, clamp)), "{x:e} up to {clamp}");
            }
        }
    }

    /// K11 adds up 64 columns at a time, and then the halves of what it has.
    #[test]
    fn the_sums_of_k11_do_not_depend_on_where_a_row_ends() {
        let mut rng = Rng::new(12);
        for n in [0, 1, 63, 64, 65, 127, 128, 130, 3072] {
            let (a, b) = (wide(&mut rng, n), wide(&mut rng, n));
            let mut strided = [0.0f32; 64];
            (0..n).for_each(|i| strided[i % 64] += a[i] * b[i]);
            let mut sums: Vec<f32> = strided.chunks(2).map(|two| two[0] + two[1]).collect();
            while let [_, _, ..] = sums[..] {
                let (one, other) = sums.split_at(sums.len() / 2);
                sums = add(one, other);
            }
            assert_eq!(bits(dot_lanes64(&a, &b)), bits(sums[0]), "{n} columns");
        }
    }

    /// A row of zeros is zeros behind its norm, and so is one whose square is beyond FP32.
    #[test]
    fn a_norm_has_an_answer_for_every_row() {
        let norms = |x: &[f32]| [rms_norm(x, &[1.0; 8], 1e-5), unit_rms_bf16(x, 1e-5)];
        for v in [0.0, -0.0, 1e20, -1e38, f32::MAX] {
            assert_eq!(norms(&[v; 8]), [[0.0; 8]; 2], "{v:e}");
        }
        let with = |odd: f32| norms(&[1.0, odd, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        for x in with(f32::INFINITY) {
            assert!(x.iter().enumerate().all(|(i, v)| if i == 1 { v.is_nan() } else { *v == 0.0 }), "an infinity is nothing to the others: {x:?}");
        }
        assert!(with(f32::NAN).iter().flatten().all(|v| v.is_nan()), "and a NaN is in all of them");
    }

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

    /// A matrix that hands on one of the three vectors adds this one to the readout.
    #[test]
    fn a_fusion_reads_every_tap_where_it_lies() {
        let d = 32;
        let mut rng = Rng::new(13);
        let [xa0, xa1, fin] = [(); 3].map(|_| bf16(wide(&mut rng, d)));
        let taps = Taps::capture(&xa0, &xa1, &fin, 1e-5);
        for (at, tap) in [&xa0, &xa1, &fin].into_iter().enumerate() {
            let mut one = vec![0.0; d * 3 * d];
            (0..d).for_each(|r| one[r * 3 * d + at * d + r] = 1.0);
            assert_eq!(fuse(&Mat::dense(d, 3 * d, one), &taps, &fin, 1e-5), bf16(add(&unit_rms_bf16(tap, 1e-5), &fin)), "tap {at}");
        }
    }

    /// The shares of the rows add up to one: whatever the scores are, there is nothing in the output that is not between
    /// the values it is made of.
    #[test]
    fn attention_stays_between_the_values_it_reads() {
        let (heads, hd) = (3, 16);
        let mut rng = Rng::new(14);
        for (by, n) in [0.0, 1e-20, 1.0, 1e3, 1e18].into_iter().flat_map(|by| [(by, 1), (by, 2), (by, 40)]) {
            let mut any = |by: f32, n: usize| (0..n).map(|_| by * rng.normal()).collect::<Vec<f32>>();
            let rows: Vec<KvRow> = (0..n).map(|_| KvRow { k: any(by, hd), v: any(1.0, hd), key: vec![] }).collect();
            let out = attend(&any(by, heads * hd), &rows.iter().collect::<Vec<_>>(), hd);
            assert_eq!(out.len(), heads * hd);
            for (i, o) in out.into_iter().enumerate() {
                let of = |pick: fn(f32, f32) -> f32| rows.iter().map(|r| r.v[i % hd]).reduce(pick).unwrap();
                let (least, most) = (of(f32::min), of(f32::max));
                assert!(o >= least - 1e-5 && o <= most + 1e-5, "{o} of {n} rows from {least} to {most}, scores by {by:e}");
            }
        }
    }

    /// Rows enter the block, and chains go on, many at a time: each of them as it does alone.
    #[test]
    fn a_draft_is_the_same_in_any_company() {
        let w = &drafter();
        let mut rng = Rng::new(15);
        let mut any = || (0..w.arch.d_model).map(|_| round_bf16(rng.normal())).collect::<Vec<f32>>();
        // More rows than two passes take, and than a draft attends to.
        let n = 2 * LANES + 8;
        let text: Vec<Taps> = (0..n).map(|_| Taps::capture(&any(), &any(), &any(), w.arch.eps)).collect();
        let rows: Vec<TrunkRow> = text.iter().enumerate().map(|(p, t)| TrunkRow { token: 12 * p as u32, fin: &t.t2, taps: Some(t) }).collect();
        let alone: Vec<Entered> = rows.iter().map(|r| enter(w, r.token, &trunk_hidden(w, r))).collect();
        assert!(enter_trunk(w, &rows) == alone, "a row that enters with others");
        // Of one to three drafts: where one chain ends, another one takes its place beside those that go on.
        let context: Vec<&KvRow> = alone.iter().map(|r| &r.kv).collect();
        let want: Vec<Vec<BlockOut>> = (0..n).map(|p| chain(w, &alone[p], &context[..=p]).take(1 + p % 3).collect()).collect();
        let mut drafts = vec![vec![]; n];
        let mut ended = chains(w, (0..n).map(|p| (p, &alone[p], &context[..=p])), |p, draft| {
            drafts[*p].push(draft.clone());
            drafts[*p].len() < 1 + *p % 3
        });
        assert!(drafts == want, "a chain beside others");
        ended.sort_unstable();
        assert_eq!(ended, (0..n).collect::<Vec<_>>(), "every one of them ends once");
        assert!(chains(w, std::iter::empty::<(usize, _, _)>(), |_, _| true).is_empty());
    }

    /// What a mistake says of itself, and nothing if it is none.
    fn said<T>(mistake: impl FnOnce() -> T) -> String {
        let Err(panic) = catch_unwind(AssertUnwindSafe(|| drop(mistake()))) else { return String::new() };
        panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap()
    }

    /// Vectors of different lengths have a product, a norm and a fusion of what they have in common, and nobody would
    /// see it in the drafts.
    #[test]
    fn what_does_not_fit_together_is_a_mistake() {
        let w = &drafter();
        let (one, two) = (&[1.0][..], &[1.0, 2.0][..]);
        assert!(said(|| dot(one, two)).contains("the dot of two vectors"));
        assert!(said(|| rms_norm(two, one, 1e-5)).contains("a vector and the weights of its norm"));
        assert!(said(|| layer_norm(two, &[two.to_vec(), one.to_vec()])).contains("a vector and the weights of its norm"));
        assert!(said(|| Taps::capture(two, one, two, 1e-5)).contains("the taps of one row"));
        assert!(said(|| select_routes(two, one, 1, 1.0)).contains("the experts' logits and their biases"));
        assert!(said(|| select_routes(two, two, 3, 1.0)).contains("3 routes to 2 experts"));
        assert!(said(|| argmax(&[])).contains("the largest of no values"));

        let fin = vec![1.0; w.arch.d_model];
        assert!(said(|| leave(w, &enter(w, 0, &fin), &[])).contains("a row attends to itself at the least"));
        let without = [TrunkRow { token: 0, fin: &fin, taps: None }];
        assert!(said(|| draft(w, &mut DraftKv::default(), &without, 1)).contains("a 3-tap drafter reads the taps of a row"));
        // One without a fusion has no use for them.
        let plain = DrafterWeights { fc_3tap: None, ..w.clone() };
        assert_eq!(said(|| draft(&plain, &mut DraftKv::default(), &without, 1)), "");
    }

    /// As K05 finds them, which sorts all experts.
    #[test]
    fn the_routes_are_the_first_ones_of_a_full_sort() {
        let mut rng = Rng::new(16);
        for n in [1, 2, 8, 64, 512] {
            for top_k in [0, 1, 2, 10, n / 2, n - 1, n].into_iter().filter(|&k| k <= n) {
                // Of few values, so that many experts are as good as one another.
                let mut few = || (rng.next_u64() % 7) as f32 / 2.0 - 1.5;
                let (logits, bias): (Vec<f32>, Vec<f32>) = (0..n).map(|_| (few(), few())).unzip();
                let key = |e: usize| sigmoid(logits[e]) + bias[e];
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap());
                let sum: f32 = order[..top_k].iter().map(|&e| sigmoid(logits[e])).sum();
                let want: Vec<(usize, f32)> = order[..top_k].iter().map(|&e| (e, sigmoid(logits[e]) / sum * 3.16)).collect();
                assert_eq!(select_routes(&logits, &bias, top_k, 3.16), want, "{top_k} of {n}");
            }
        }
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
        let mut w = drafter();
        let a = w.arch.clone();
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

    /// The LayerNorm behind K11's `x_ln` is written three times: in the reference of sparkplug-core, in the drafter of
    /// sparkplug-eagle3 and in the ranks of sparkplug-tp. Each has this test, with the same rows and digests: who changes
    /// the order of a sum in one of them changes it in all three. In FP32, as BF16 hides most of it. One value in 64 is
    /// 1,024 times larger, and the seed is one whose rows show a mean or a variance added in 8 to 256 lanes, in
    /// pairs, backwards or as the kernel adds it.
    #[test]
    fn layer_norm_has_the_bits_of_its_two_copies() {
        for (d, want) in [(300, 0x2F00_071E_39EF_76A0u64), (3072, 0x54D8_C001_1C29_18F2)] {
            let mut state = 811u32;
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state
            };
            let half_to_one = |r: u32| f32::from_bits(0x3F00_0000 | r & 0x007F_0000);
            let (mut x, mut weight, mut bias) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..d {
                let r = next();
                let exponent = 120 + (r >> 8 & 7) + if r >> 11 & 63 == 0 { 10 } else { 0 };
                x.push(f32::from_bits(r & 0x807F_0000 | exponent << 23));
                weight.push(half_to_one(next()));
                bias.push((half_to_one(next()) - 0.75) / 16.0);
            }
            let y = layer_norm(&x, &[weight, bias]);
            assert_eq!(y.len(), d);
            let digest = y.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01B3));
            assert_eq!(digest, want, "{d} values: {digest:#018x}");
        }
    }
}

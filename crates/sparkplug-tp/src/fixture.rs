//! The tiny fixture of `sparkplug-format` (WEIGHT_FORMAT.md §10), value for value: the weights
//! that [`crate::step`] computes with, on one rank or on one of two.
//!
//! `sparkplug-format` draws the fixture from a seed, writes it as a checkpoint and converts that
//! into an artifact. This module draws the same numbers in the same order and applies the same
//! quantisers (recipe `w25-int4-mxfp8`), so it holds what the tensors of the artifact decode to.
//! It reads no file, and this crate still depends on `libc` alone. What holds it to the
//! original is `tests/fixture_step.rs`: digests of every tensor, recorded from the converted artifact.
//!
//! [`Fixture::rank_view`] is one rank's part of it under a [`Plan`]: everything the plan gives
//! to the other rank is NaN there, so a step that read it could not end with the right tokens.
use crate::rankops::{Matrix, Rng};
use crate::rankview::{Geometry, Plan, Split};
use crate::scalar::{bf16, e2m1, e4m3, e8m0, fp16, fp8_scale, E4M3_MAX};
use std::ops::Range;

/// The sizes of the fixture, as indices.
pub mod size {
    use super::Geometry;
    const G: Geometry = Geometry::TINY_FIXTURE;
    pub const D: usize = G.d_model as usize;
    pub const VOCAB: usize = G.vocab as usize;
    pub const GDP_HEADS: usize = G.gdp_heads as usize;
    pub const DK: usize = G.gdp_key_dim as usize;
    pub const DV: usize = G.gdp_value_dim as usize;
    /// Householder reflections per head and token.
    pub const NH: usize = G.gdp_householder as usize;
    pub const CONV: usize = G.gdp_conv_kernel as usize;
    /// Channels of the GDP mixer that the convolution covers: queries, keys, values.
    pub const GDP_Q: usize = GDP_HEADS * DK;
    pub const GDP_K: usize = GDP_HEADS * NH * DK;
    pub const GDP_V: usize = GDP_HEADS * NH * DV;
    pub const GDP_OUT: usize = GDP_HEADS * DV;
    pub const CHANNELS: usize = GDP_Q + GDP_K + GDP_V;
    pub const HEADS: usize = G.dsa_query_heads as usize;
    /// Values of one query head, and of one KV row's key and value.
    pub const HEAD_DIM: usize = G.dsa_head_dim as usize;
    pub const IDX_HEADS: usize = G.dsa_indexer_heads as usize;
    pub const IDX_DIM: usize = G.dsa_indexer_dim as usize;
    pub const TOP_K: usize = G.dsa_top_k as usize;
    pub const EXPERTS: usize = G.moe_experts as usize;
    pub const ROUTED: usize = G.moe_top_k as usize;
    pub const LATENT: usize = G.moe_latent as usize;
    pub const HIDDEN: usize = G.moe_hidden as usize;
    pub const MLP: usize = G.mlp_hidden as usize;
    pub const SHORTLIST: usize = G.shortlist_rows as usize;
    /// The first token id that is not a control token.
    pub const SPECIAL: usize = 16;
}
use size::*;

/// The seed of the artifact that the engine's tests share.
pub const SEED: u64 = 7;

/// The codebook of the W25 experts: FP16 `0xBE0B`, `0xB73F`, `0x373F`, `0x3E0B`.
const W25_CODEBOOK: [f32; 4] = [-1.510_742_2, -0.452_880_86, 0.452_880_86, 1.510_742_2];

/// An INT4 or MXFP8 matrix: a value for each weight — `code − zero point`, or an E4M3 value — and
/// a scale for each row and group of 32 columns.
#[derive(Debug, Clone, PartialEq)]
pub struct Grouped {
    pub rows: usize,
    pub cols: usize,
    pub q: Vec<f32>,
    pub scale: Vec<f32>,
}

impl Grouped {
    /// Row `row` of `W·x` over the columns `columns`: every group's sum from left to right, times
    /// its scale, and the groups from left to right (K03 as built).
    pub fn dot(&self, row: usize, x: &[f32], columns: Range<usize>) -> f32 {
        let (q, scale) = (&self.q[row * self.cols..][..self.cols], &self.scale[row * self.cols / 32..]);
        let mut total = 0f32;
        let mut at = columns.start;
        while at < columns.end {
            let end = (at / 32 * 32 + 32).min(columns.end);
            let mut sum = 0f32;
            for (q, x) in q[at..end].iter().zip(&x[at..end]) {
                sum += q * x;
            }
            total += scale[at / 32] * sum;
            at = end;
        }
        total
    }

    /// The rows `rows` of `W·x`, whole.
    pub fn rows_of(&self, rows: Range<usize>, x: &[f32]) -> Vec<f32> {
        rows.map(|row| self.dot(row, x, 0..self.cols)).collect()
    }
}

/// One routed expert: `y = w2 · f(w1 · x)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Expert {
    /// `[hidden, latent]`.
    pub w1: Matrix,
    /// `[latent, hidden]`.
    pub w2: Matrix,
}

/// The gated delta mixer.
#[derive(Debug, Clone, PartialEq)]
pub struct Gdp {
    /// Queries, keys, values and gate, one part after the other, each by heads.
    pub wqkv_gate: Grouped,
    /// The decay of every head, then the step size of every head's reflections.
    pub decay_beta: Matrix,
    pub conv1d: Matrix,
    /// `A_log`, then the bias of the time step.
    pub decay: Matrix,
    pub o_norm: Matrix,
    pub o_proj: Grouped,
}

/// The sparse attention mixer; its norms hold the weight, then the bias.
#[derive(Debug, Clone, PartialEq)]
pub struct Dsa {
    pub qkv_proj: Grouped,
    pub o_proj: Grouped,
    pub wq_b: Grouped,
    pub wk_wp: Matrix,
    pub q_norm: Matrix,
    pub k_norm: Matrix,
}

/// A dense MLP, or the shared expert.
#[derive(Debug, Clone, PartialEq)]
pub struct Mlp {
    pub w1: Grouped,
    pub w2: Grouped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Moe {
    pub gate: Matrix,
    pub router_biases: Matrix,
    pub latent_down: Grouped,
    pub latent_norm: Matrix,
    pub latent_up: Grouped,
    pub shared: Mlp,
    pub experts: Vec<Expert>,
    /// The experts work in the basis of [`crate::scalar::wht64`] (W25); those of the drafter do not (MXFP4).
    pub rotated: bool,
}

/// The norms and residual logits around the two sublayers of a block.
#[derive(Debug, Clone, PartialEq)]
pub struct Residual {
    pub mixer_norm: Matrix,
    /// Read, write and retention logits of the three streams.
    pub mixer_logits: Matrix,
    pub ffn_norm: Matrix,
    pub ffn_logits: Matrix,
}

/// The multi-token-prediction block and its head.
#[derive(Debug, Clone, PartialEq)]
pub struct Drafter {
    /// One norm per row, in the order of [`Drafter::NORM_E`] to [`Drafter::NORM_OUT`].
    pub norms: Matrix,
    pub eagle: Grouped,
    pub dsa: Dsa,
    pub moe: Moe,
    /// The rows of the head that belong to the shortlist.
    pub head: Grouped,
    /// The token id of each of them, ascending.
    pub shortlist: Matrix,
}

impl Drafter {
    pub const NORM_E: usize = 0;
    pub const NORM_H: usize = 1;
    pub const NORM_ATTENTION: usize = 2;
    pub const NORM_FFN: usize = 3;
    pub const NORM_SHORTCUT: usize = 4;
    pub const NORM_OUT: usize = 5;
}

/// The whole model: block 0 is a GDP mixer and a dense MLP, block 1 sparse attention and a latent MoE.
#[derive(Debug, Clone, PartialEq)]
pub struct Fixture {
    pub embed: Matrix,
    pub residual: [Residual; 2],
    pub gdp: Gdp,
    pub mlp: Mlp,
    pub dsa: Dsa,
    /// The norm weight of the routed experts' input, then its three read logits.
    pub shortcut: Matrix,
    pub moe: Moe,
    /// The norm weight of the last hidden state, then its three read logits.
    pub final_norm: Matrix,
    pub head: Grouped,
    pub drafter: Drafter,
}

/// The values of one tensor, as [`Fixture::tensors`] hands them out.
pub enum Values<'a> {
    Grouped(&'a mut Grouped),
    Raw(&'a mut Matrix),
    Experts(&'a mut [Expert]),
}

impl Values<'_> {
    /// All of them in one row: the weights in row order, then the scales; expert by expert.
    pub fn flat(&self) -> Vec<f32> {
        match self {
            Values::Grouped(m) => [&m.q[..], &m.scale].concat(),
            Values::Raw(m) => m.values.clone(),
            Values::Experts(e) => e.iter().flat_map(|e| [&e.w1.values[..], &e.w2.values].concat()).collect(),
        }
    }
}

/// The generator of the checkpoint. What it draws, it draws in the order of the checkpoint's tensors.
struct Draw(Rng);

impl Draw {
    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f32 {
        (self.0.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The sum of four uniforms, scaled to variance 1.
    fn gauss(&mut self) -> f32 {
        let sum = (0..4).fold(0f32, |sum, _| sum + self.uniform());
        (sum - 2.0) * 1.732_050_8
    }

    /// A BF16 tensor.
    fn normal(&mut self, rows: usize, cols: usize, mean: f32, std: f32) -> Matrix {
        Matrix { rows, cols, values: (0..rows * cols).map(|_| bf16(mean + std * self.gauss())).collect() }
    }

    fn matrix(&mut self, rows: usize, cols: usize) -> Matrix {
        self.normal(rows, cols, 0.0, 1.0 / (cols as f32).sqrt())
    }

    fn norm(&mut self, cols: usize) -> Matrix {
        self.normal(1, cols, 1.0, 0.1)
    }

    /// The weight of a LayerNorm and, below it, the bias.
    fn layer_norm(&mut self, cols: usize) -> Matrix {
        let weight = self.norm(cols);
        below(&[weight, self.normal(1, cols, 0.0, 0.05)])
    }

    /// The residual logits of a sublayer.
    fn logits(&mut self) -> Matrix {
        self.normal(3, 3, 0.0, 1.0)
    }

    /// A tensor with scales of its own in the checkpoint: a power of two for each group of 32.
    /// `on_grid` puts every weight on the E4M3 grid of its scale.
    fn scaled(&mut self, rows: usize, cols: usize, on_grid: bool) -> Grouped {
        let (mut weights, mut scales) = (Vec::new(), Vec::new());
        for _ in 0..rows * cols / 32 {
            let scale = 2f32.powi(-8 + (self.0.next_u64() % 3) as i32);
            scales.push(scale);
            for _ in 0..32 {
                let x = self.gauss() / (cols as f32).sqrt();
                weights.push(bf16(if on_grid { e4m3(x / scale) * scale } else { x }));
            }
        }
        mxfp8(&weights, scales, cols)
    }

    fn dsa(&mut self) -> Dsa {
        // Queries, keys and values are drawn one after the other: the rows of one matrix.
        Dsa {
            qkv_proj: self.scaled((HEADS + 2) * HEAD_DIM, D, true),
            o_proj: self.scaled(D, HEADS * HEAD_DIM, true),
            wq_b: self.scaled(IDX_HEADS * IDX_DIM, D, false),
            wk_wp: self.matrix(IDX_DIM + IDX_HEADS, D),
            q_norm: self.layer_norm(D),
            k_norm: self.layer_norm(IDX_DIM),
        }
    }

    /// A MoE without its experts, and the norm of their input.
    fn moe(&mut self) -> (Moe, Matrix) {
        let moe = Moe {
            gate: self.matrix(EXPERTS, D),
            router_biases: Matrix { rows: 1, cols: EXPERTS, values: (0..EXPERTS).map(|_| 0.1 * self.gauss()).collect() },
            latent_down: online(&self.matrix(LATENT, D)),
            latent_norm: self.norm(LATENT),
            latent_up: online(&self.matrix(D, LATENT)),
            shared: Mlp { w1: int4(&self.matrix(HIDDEN, D)), w2: int4(&self.matrix(D, HIDDEN)) },
            experts: Vec::new(),
            rotated: false,
        };
        (moe, self.norm(D))
    }

    /// The experts in MXFP4: 4-bit codes, one scale byte for 32 columns.
    fn mxfp4_experts(&mut self) -> Vec<Expert> {
        let mut matrix = |rows: usize, cols: usize| {
            let codes: Vec<u8> = (0..rows * cols / 2).map(|_| self.0.next_u64() as u8).collect();
            let scales: Vec<u8> = (0..rows * cols / 32).map(|_| 118 + (self.0.next_u64() % 4) as u8).collect();
            // The even column is in the low half of a byte.
            let code = |i: usize| codes[i / 2] >> (4 * (i % 2)) & 15;
            Matrix { rows, cols, values: (0..rows * cols).map(|i| e2m1(code(i)) * e8m0(scales[i / 32])).collect() }
        };
        (0..EXPERTS).map(|_| Expert { w1: matrix(HIDDEN, LATENT), w2: matrix(LATENT, HIDDEN) }).collect()
    }

    /// One expert in W25: 2-bit codes, one FP16 scale for 64 columns. The record's codes are drawn
    /// before its scales.
    fn w25_expert(&mut self) -> Expert {
        let shapes = [(HIDDEN, LATENT), (LATENT, HIDDEN)];
        let codes = shapes.map(|(rows, cols)| (0..rows * cols / 4).map(|_| self.0.next_u64() as u8).collect::<Vec<u8>>());
        let scales = shapes.map(|(rows, cols)| (0..rows * cols / 64).map(|_| fp16(0.02 + 0.04 * self.uniform())).collect::<Vec<f32>>());
        let matrix = |m: usize| {
            let (rows, cols) = shapes[m];
            // 16 bytes hold 64 weights: weight i of them is two bits of byte 2·⌊i/8⌋ + i mod 2.
            let code = |i: usize| codes[m][i / 64 * 16 + i % 64 / 8 * 2 + i % 2] >> (i / 2 % 4 * 2) & 3;
            Matrix { rows, cols, values: (0..rows * cols).map(|i| W25_CODEBOOK[code(i) as usize] * scales[m][i / 64]).collect() }
        };
        Expert { w1: matrix(0), w2: matrix(1) }
    }
}

/// The parts as one matrix, each below the one before.
fn below(parts: &[Matrix]) -> Matrix {
    assert!(parts.iter().all(|p| p.cols == parts[0].cols));
    Matrix { rows: parts.iter().map(|p| p.rows).sum(), cols: parts[0].cols, values: parts.iter().flat_map(|p| p.values.clone()).collect() }
}

/// The parts as one row, each after the one before.
fn beside(parts: &[&Matrix]) -> Matrix {
    let values: Vec<f32> = parts.iter().flat_map(|p| p.values.clone()).collect();
    Matrix { rows: 1, cols: values.len(), values }
}

fn mxfp8(weights: &[f32], scale: Vec<f32>, cols: usize) -> Grouped {
    let q = weights.iter().enumerate().map(|(i, w)| e4m3((w / scale[i / 32]).clamp(-E4M3_MAX, E4M3_MAX))).collect();
    Grouped { rows: weights.len() / cols, cols, q, scale }
}

/// MXFP8 for a tensor that has no scales in the checkpoint.
fn online(m: &Matrix) -> Grouped {
    mxfp8(&m.values, m.values.chunks(32).map(fp8_scale).collect(), m.cols)
}

/// INT4 in groups of 32 with a zero point; of seven ranges the one with the smallest squared error.
fn int4(m: &Matrix) -> Grouped {
    let (mut q, mut scale) = (Vec::with_capacity(m.values.len()), Vec::new());
    for group in m.values.chunks(32) {
        let (low, high) = group.iter().fold((0f32, 0f32), |(low, high), &x| (low.min(x), high.max(x)));
        let mut best = (f32::INFINITY, 0.0, Vec::new());
        for shrink in [1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76] {
            let s = bf16(((high - low) * shrink / 15.0).max(f32::MIN_POSITIVE));
            let zero = (-low * shrink / s).round_ties_even().clamp(0.0, 15.0);
            let codes: Vec<f32> = group.iter().map(|x| ((x / s).round_ties_even() + zero).clamp(0.0, 15.0) - zero).collect();
            let error = codes.iter().zip(group).fold(0f32, |sum, (q, x)| sum + (q * s - x) * (q * s - x));
            if error < best.0 {
                best = (error, s, codes);
            }
        }
        scale.push(best.1);
        q.extend(best.2);
    }
    Grouped { rows: m.rows, cols: m.cols, q, scale }
}

impl Fixture {
    /// The fixture that `sparkplug_format::fixture::build_artifact` makes of `seed`.
    pub fn new(seed: u64) -> Fixture {
        let mut draw = Draw(Rng::new(seed ^ 0x5eed_5eed_5eed_5eed));
        let r = &mut draw;
        // Block 0. The parts of a stacked tensor are drawn one after the other, with the same variance.
        let (mixer_norm, mixer_logits) = (r.norm(D), r.logits());
        let wqkv_gate = int4(&r.matrix(CHANNELS + GDP_OUT, D));
        let decay_beta = r.matrix(GDP_HEADS + GDP_HEADS * NH, D);
        let conv1d = r.normal(CHANNELS, CONV, 0.0, 0.5);
        let a_log = Matrix { rows: 1, cols: GDP_HEADS, values: (1..=GDP_HEADS).map(|i| bf16((i as f32 * 2.0).ln())).collect() };
        let decay = below(&[a_log, r.normal(1, GDP_HEADS, -1.0, 0.3)]);
        let o_norm = r.norm(GDP_OUT);
        let gdp = Gdp { wqkv_gate, decay_beta, conv1d, decay, o_norm, o_proj: int4(&r.matrix(D, GDP_OUT)) };
        let first = Residual { mixer_norm, mixer_logits, ffn_norm: r.norm(D), ffn_logits: r.logits() };
        let mlp = Mlp { w1: int4(&r.matrix(MLP, D)), w2: int4(&r.matrix(D, MLP)) };
        // Block 1.
        let (mixer_norm, mixer_logits) = (r.norm(D), r.logits());
        let dsa = r.dsa();
        let second = Residual { mixer_norm, mixer_logits, ffn_norm: r.norm(D), ffn_logits: r.logits() };
        let (mut moe, shortcut_norm) = r.moe();
        let shortcut = beside(&[&shortcut_norm, &r.normal(1, 3, 0.0, 1.0)]);
        // The checkpoint's own experts of this block; the W25 records at the end take their place.
        let _ = r.mxfp4_experts();
        // Around the blocks.
        let final_norm = r.norm(D);
        let final_norm = beside(&[&final_norm, &r.normal(1, 3, 0.0, 1.0)]);
        let head = int4(&r.matrix(VOCAB, D));
        let embed = r.normal(VOCAB, D, 0.0, 1.0);
        // The drafter.
        let (norm_e, norm_h, norm_out) = (r.norm(D), r.norm(D), r.norm(D));
        let eagle = int4(&r.matrix(D, 2 * D));
        let (norm_attention, norm_ffn) = (r.norm(D), r.norm(D));
        let drafter_dsa = r.dsa();
        let (mut drafter_moe, norm_shortcut) = r.moe();
        drafter_moe.experts = r.mxfp4_experts();
        // The W25 file, then the shortlist.
        moe.experts = (0..EXPERTS).map(|_| r.w25_expert()).collect();
        moe.rotated = true;
        let mut ids: Vec<usize> = (SPECIAL..VOCAB).collect();
        while ids.len() > SHORTLIST {
            ids.remove((r.0.next_u64() % ids.len() as u64) as usize);
        }
        let rows = |values: &[f32], cols: usize| ids.iter().flat_map(|&id| values[id * cols..(id + 1) * cols].to_vec()).collect();
        let drafter = Drafter {
            norms: below(&[norm_e, norm_h, norm_attention, norm_ffn, norm_shortcut, norm_out]),
            eagle,
            dsa: drafter_dsa,
            moe: drafter_moe,
            head: Grouped { rows: SHORTLIST, cols: D, q: rows(&head.q, D), scale: rows(&head.scale, D / 32) },
            shortlist: Matrix { rows: 1, cols: SHORTLIST, values: ids.iter().map(|&id| id as f32).collect() },
        };
        Fixture { embed, residual: [first, second], gdp, mlp, dsa, shortcut, moe, final_norm, head, drafter }
    }

    /// Every tensor: its name in the artifact, its role in the plan of
    /// [`Geometry::TINY_FIXTURE`], its values. The Q2 screen is missing: no step here runs it.
    /// The artifact keeps the drafter's two indexer norms side by side in one tensor.
    pub fn tensors(&mut self) -> Vec<(String, &'static str, Values<'_>)> {
        use Values::{Experts, Grouped, Raw};
        let mut out = Vec::new();
        let mut add = |name: String, role: &'static str, values| out.push((name, role, values));
        for (b, r) in self.residual.iter_mut().enumerate() {
            add(format!("blk.{b}.mixer_norm"), "mixer norm weight", Raw(&mut r.mixer_norm));
            add(format!("blk.{b}.mixer_logits"), "mixer residual logits", Raw(&mut r.mixer_logits));
            add(format!("blk.{b}.ffn_norm"), "FFN norm weight", Raw(&mut r.ffn_norm));
            add(format!("blk.{b}.ffn_logits"), "FFN residual logits", Raw(&mut r.ffn_logits));
        }
        let g = &mut self.gdp;
        add("blk.0.gdp.wqkv_gate".into(), "gdp.wqkv_gate", Grouped(&mut g.wqkv_gate));
        add("blk.0.gdp.decay_beta".into(), "gdp.w_decay_beta", Raw(&mut g.decay_beta));
        add("blk.0.gdp.conv1d".into(), "gdp.conv1d", Raw(&mut g.conv1d));
        add("blk.0.gdp.decay".into(), "gdp.decay params", Raw(&mut g.decay));
        add("blk.0.gdp.o_norm".into(), "gdp.o_norm weight", Raw(&mut g.o_norm));
        add("blk.0.gdp.o_proj".into(), "gdp.o_proj", Grouped(&mut g.o_proj));
        add("blk.0.mlp.w1".into(), "mlp.w1", Grouped(&mut self.mlp.w1));
        add("blk.0.mlp.w2".into(), "mlp.w2", Grouped(&mut self.mlp.w2));
        add("blk.1.moe.shortcut".into(), "moe.shortcut", Raw(&mut self.shortcut));
        add("final.norm".into(), "final norm and readout logits", Raw(&mut self.final_norm));
        add("head.lm".into(), "head.lm", Grouped(&mut self.head));
        add("embed.tok".into(), "embed.tok", Raw(&mut self.embed));
        let d = &mut self.drafter;
        add("mtp.norms".into(), "mtp.norms", Raw(&mut d.norms));
        add("mtp.eagle".into(), "mtp.eagle", Grouped(&mut d.eagle));
        add("mtp.draft_head".into(), "mtp.draft_head", Grouped(&mut d.head));
        add("mtp.shortlist_ids".into(), "mtp.shortlist_ids", Raw(&mut d.shortlist));
        const DSA: [[&str; 2]; 6] = [
            ["dsa.qkv_proj", "mtp.dsa.qkv_proj"],
            ["dsa.o_proj", "mtp.dsa.o_proj"],
            ["dsa.indexer.wq_b", "mtp.dsa.indexer.wq_b"],
            ["dsa.indexer.wk_weights_proj", "mtp.dsa.indexer.wk_weights_proj"],
            ["dsa.indexer.q_input_norm", "mtp.dsa.indexer norms"],
            ["dsa.indexer.k_norm", "mtp.dsa.indexer norms"],
        ];
        const MOE: [[&str; 2]; 8] = [
            ["moe.gate", "mtp.moe.gate"],
            ["moe.router_biases", "mtp.moe.router_biases"],
            ["moe.latent_down", "mtp.moe.latent_down"],
            ["moe.latent_norm weight", "mtp.moe.latent_norm weight"],
            ["moe.latent_up", "mtp.moe.latent_up"],
            ["moe.shared.w1", "mtp.moe.shared.w1"],
            ["moe.shared.w2", "mtp.moe.shared.w2"],
            ["moe.experts", "mtp.moe.experts"],
        ];
        for (at, prefix, dsa, moe) in [(0, "blk.1", &mut self.dsa, &mut self.moe), (1, "mtp", &mut d.dsa, &mut d.moe)] {
            add(format!("{prefix}.dsa.qkv_proj"), DSA[0][at], Grouped(&mut dsa.qkv_proj));
            add(format!("{prefix}.dsa.o_proj"), DSA[1][at], Grouped(&mut dsa.o_proj));
            add(format!("{prefix}.dsa.indexer.wq_b"), DSA[2][at], Grouped(&mut dsa.wq_b));
            add(format!("{prefix}.dsa.indexer.wk_wp"), DSA[3][at], Raw(&mut dsa.wk_wp));
            add(format!("{prefix}.dsa.indexer.q_norm"), DSA[4][at], Raw(&mut dsa.q_norm));
            add(format!("{prefix}.dsa.indexer.k_norm"), DSA[5][at], Raw(&mut dsa.k_norm));
            add(format!("{prefix}.moe.gate"), MOE[0][at], Raw(&mut moe.gate));
            add(format!("{prefix}.moe.router_biases"), MOE[1][at], Raw(&mut moe.router_biases));
            add(format!("{prefix}.moe.latent_down"), MOE[2][at], Grouped(&mut moe.latent_down));
            add(format!("{prefix}.moe.latent_norm"), MOE[3][at], Raw(&mut moe.latent_norm));
            add(format!("{prefix}.moe.latent_up"), MOE[4][at], Grouped(&mut moe.latent_up));
            add(format!("{prefix}.moe.shared.w1"), MOE[5][at], Grouped(&mut moe.shared.w1));
            add(format!("{prefix}.moe.shared.w2"), MOE[6][at], Grouped(&mut moe.shared.w2));
            add(format!("{prefix}.moe.experts"), MOE[7][at], Experts(&mut moe.experts));
        }
        out
    }

    /// What rank `rank` may read of the fixture under `plan`: a copy in which every other row,
    /// column and scale is NaN.
    pub fn rank_view(&self, plan: &Plan, rank: usize) -> Fixture {
        let mut view = self.clone();
        for (name, role, values) in view.tensors() {
            let tensor = plan.tensor(role);
            let mine = |ranges: &[Range<u32>], i: usize| ranges.iter().any(|r| r.contains(&(i as u32)));
            let rows = tensor.rank_rows(rank);
            let columns = tensor.rank_columns(rank);
            match (&tensor.split, values) {
                (Split::Both, _) => {}
                (Split::Rows(_), Values::Grouped(m)) => {
                    let groups = m.cols / 32;
                    m.q.iter_mut().enumerate().filter(|(i, _)| !mine(&rows, i / m.cols)).for_each(|(_, v)| *v = f32::NAN);
                    m.scale.iter_mut().enumerate().filter(|(i, _)| !mine(&rows, i / groups)).for_each(|(_, v)| *v = f32::NAN);
                }
                (Split::Rows(_), Values::Raw(m)) => {
                    m.values.iter_mut().enumerate().filter(|(i, _)| !mine(&rows, i / m.cols)).for_each(|(_, v)| *v = f32::NAN);
                }
                (Split::Columns, Values::Grouped(m)) => {
                    let groups = m.cols as u32 / 32;
                    m.q.iter_mut().enumerate().filter(|(i, _)| !columns.contains(&((i % m.cols) as u32))).for_each(|(_, v)| *v = f32::NAN);
                    let read = |i: usize| (i as u32 % groups * 32) < columns.end && (i as u32 % groups * 32 + 32) > columns.start;
                    m.scale.iter_mut().enumerate().filter(|(i, _)| !read(*i)).for_each(|(_, v)| *v = f32::NAN);
                }
                (Split::Hidden, Values::Experts(experts)) => {
                    let units = crate::rankops::half(rank, HIDDEN);
                    for e in experts {
                        e.w1.values.iter_mut().enumerate().filter(|(i, _)| !units.contains(&(i / LATENT))).for_each(|(_, v)| *v = f32::NAN);
                        e.w2.values.iter_mut().enumerate().filter(|(i, _)| !units.contains(&(i % HIDDEN))).for_each(|(_, v)| *v = f32::NAN);
                    }
                }
                (split, _) => panic!("{name}: no view for {split:?}"),
            }
        }
        view
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rankview::{MoeSplit, RANKS};

    #[test]
    fn every_role_of_the_plan_has_its_tensors() {
        let plan = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
        let mut fixture = Fixture::new(SEED);
        let tensors = fixture.tensors();
        let mut names: Vec<&str> = tensors.iter().map(|(name, ..)| name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), tensors.len(), "a name appears twice");
        for t in &plan.tensors {
            let values: Vec<usize> = tensors.iter().filter(|(_, role, _)| *role == t.role).map(|(_, _, v)| v.flat().len()).collect();
            let (rows, cols) = (t.rows as usize, t.cols as usize);
            match t.role {
                "head.q2.codes" | "head.q2.params" => assert!(values.is_empty()),
                // The artifact has one tensor of 80 columns, the fixture one matrix per norm.
                "mtp.dsa.indexer norms" => assert_eq!(values, [2 * D, 2 * IDX_DIM]),
                "moe.experts" | "mtp.moe.experts" => assert_eq!(values, [EXPERTS * 2 * HIDDEN * LATENT]),
                role => {
                    let scales = if matches!(t.format, crate::rankview::Format::Int4G32T16 | crate::rankview::Format::Mxfp8T16) { rows * cols / 32 } else { 0 };
                    assert_eq!(values, vec![rows * cols + scales; t.count as usize], "{role}");
                }
            }
        }
    }

    /// Between them the two ranks see every value, and what both see is what the plan says both read.
    #[test]
    fn the_two_views_cover_the_fixture() {
        let plan = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
        let mut whole = Fixture::new(SEED);
        let mut views = [0, 1].map(|rank| whole.rank_view(&plan, rank));
        let [first, second] = &mut views;
        let mut cut = 0;
        for (((name, role, whole), (_, _, a)), (_, _, b)) in whole.tensors().into_iter().zip(first.tensors()).zip(second.tensors()) {
            let (whole, a, b) = (whole.flat(), a.flat(), b.flat());
            assert!(whole.iter().all(|v| v.is_finite()), "{name}");
            let mut seen = [0usize; RANKS + 1];
            for ((w, a), b) in whole.iter().zip(&a).zip(&b) {
                assert!(!a.is_nan() || !b.is_nan(), "{name}: a value neither rank may read");
                assert!((a.is_nan() || a == w) && (b.is_nan() || b == w), "{name}: a view changes a value");
                seen[(!a.is_nan()) as usize + (!b.is_nan()) as usize] += 1;
            }
            let tensor = plan.tensor(role);
            match &tensor.split {
                Split::Both => assert_eq!(seen[2], whole.len(), "{name}"),
                Split::Hidden => assert_eq!(seen[2], 0, "{name}"),
                Split::Columns => assert_eq!(seen[2], if role == "gdp.o_proj" { D } else { 0 }, "{name}: the scales of a group that is cut"),
                Split::Rows(runs) => {
                    let both: u32 = runs.iter().filter(|r| !r.halved).map(|r| r.rows).sum();
                    assert_eq!(seen[2], both as usize * whole.len() / tensor.rows as usize, "{name}");
                }
                other => panic!("{other:?}"),
            }
            cut += (tensor.split != Split::Both) as u32;
        }
        let planned = plan.tensors.iter().filter(|t| t.split != Split::Both && !t.role.starts_with("head.q2"));
        assert_eq!(cut, planned.map(|t| t.count).sum::<u32>(), "tensors that are cut in two");
    }

    #[test]
    fn a_row_sum_goes_group_by_group() {
        let m = Grouped { rows: 2, cols: 64, q: (0..128).map(|i| (i % 7) as f32 - 3.0).collect(), scale: vec![0.5, 2.0, 1.0, 0.25] };
        let x: Vec<f32> = (0..64).map(|i| 0.1 * i as f32).collect();
        let group = |row: usize, columns: Range<usize>| columns.fold(0f32, |sum, c| sum + m.q[row * 64 + c] * x[c]);
        assert_eq!(m.dot(1, &x, 0..64), group(1, 0..32) + 0.25 * group(1, 32..64));
        assert_eq!(m.dot(0, &x, 32..64), 2.0 * group(0, 32..64));
        assert_eq!(m.dot(0, &x, 16..48), 0.5 * group(0, 16..32) + 2.0 * group(0, 32..48), "groups that the range cuts");
        assert_eq!(m.rows_of(0..2, &x), [m.dot(0, &x, 0..64), m.dot(1, &x, 0..64)]);
    }
}

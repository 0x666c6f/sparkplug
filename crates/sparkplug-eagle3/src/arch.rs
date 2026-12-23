// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Derived in part from spark.cu (https://github.com/andginja/spark.cu): the 3-tap drafter.
// Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE.

//! What the 3-tap EAGLE-3 drafter is (ADR-013 §2): three trunk activations, one fusion matrix, and
//! the MTP block sparkplug already runs.
//!
//! spark.cu v7 (MIT, © 2026 André Ginja; `src/model.hpp` `kEagle3Taps = {2, 20, 39}`,
//! `src/model.cu` `eagle3_pack_tap_unit_rmsnorm_bf16_kernel`, `eagle3_build_hcat_bf16_kernel`,
//! `run_mtp_body_on_stream`):
//!
//! ```text
//! t₀ = u(xa of block 3)      captured after block 3's mixer read: the output of layer 2, normed
//! t₁ = u(xa of block 21)     the same for layer 20
//! t₂ = fin                   the trunk's readout after the final norm (layer 39's output), verbatim
//! h_cat   = [t₀ ‖ t₁ ‖ u(t₂)]                     [3·d], BF16
//! h_fused = bf16(bf16(fc_3tap · h_cat) + fin)      zero-initialised residual: fc = 0 ⇒ h_fused = fin
//! ```
//!
//! `u(x) = bf16(x / √(mean(x²) + ε))` is RMSNorm with unit weights. `h_fused` replaces `fin` as the
//! hidden input of the MTP block (`norm_h`) on every row paired with a trunk row — the window's
//! rows, whose drafter KV entries this writes, and the commit row that yields the first draft. The
//! chained drafts after the first pair the block's own normed output, as today, and use no taps.
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::weights::LAYER_GLOBAL;

/// Where a tap reads the trunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapPoint {
    /// Block `block`'s normed mixer input (K02 READ_A's output `xa`), which is the output of HF
    /// layer `block − 1` as the trunk holds it; unit-RMS-normed when captured.
    MixerInput { block: u16 },
    /// The trunk's final readout after the final norm (`fin`); stored verbatim, unit-normed when fused.
    Final,
}

/// Dimensions of the trunk interface and of the drafter's block.
#[derive(Debug, Clone, PartialEq)]
pub struct Eagle3Arch {
    pub d_model: usize,
    pub vocab: usize,
    /// Trunk blocks; the MTP block's tensors carry layer `n_layers`.
    pub n_layers: u16,
    /// HF layer indices whose outputs are tapped (the last one is the final layer).
    pub taps: [u16; 3],
    pub eps: f32,
    /// DSA: `heads × head_dim` query columns, one K and one V head of `head_dim`.
    pub heads: usize,
    pub head_dim: usize,
    /// The frozen indexer: `idx_heads × idx_dim` query columns, and the most rows it selects for a row to
    /// attend to.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    /// Routed expert `W1 [n_mid, k_lat]`, `W2 [k_lat, n_mid]`.
    pub expert: ExpertGeom,
    /// The shared expert's hidden width (`w1 [shared_hidden, d]`).
    pub shared_hidden: usize,
    /// `squared_relu_tanh_clamp_scale`.
    pub clamp: f32,
    /// Rows of the draft head (the shortlist).
    pub shortlist: usize,
}

impl Eagle3Arch {
    /// NemoChonk-Nano-95B-A7B (SPEC.md §3, `[CKPT]`) with the v7 tap layers.
    pub fn nemochonk_nano() -> Eagle3Arch {
        Eagle3Arch {
            d_model: 3072,
            vocab: 262_144,
            n_layers: 40,
            taps: [2, 20, 39],
            eps: 1e-5,
            heads: 16,
            head_dim: 256,
            idx_heads: 4,
            idx_dim: 128,
            idx_topk: 2048,
            experts: 512,
            top_k: 10,
            routed_scale: 3.16,
            expert: ExpertGeom { n_mid: 4096, k_lat: 768 },
            shared_hidden: 4096,
            clamp: 16.0,
            shortlist: 44_800,
        }
    }

    /// A drafter small enough for exhaustive CPU tests, with every axis a multiple of what the
    /// formats tile by (16 rows, 32 columns).
    pub fn tiny() -> Eagle3Arch {
        Eagle3Arch {
            d_model: 64,
            vocab: 96,
            n_layers: 6,
            taps: [1, 3, 5],
            eps: 1e-5,
            heads: 2,
            head_dim: 32,
            idx_heads: 2,
            idx_dim: 16,
            idx_topk: 16,
            experts: 8,
            top_k: 2,
            routed_scale: 3.16,
            expert: ExpertGeom { n_mid: 128, k_lat: 64 },
            shared_hidden: 128,
            clamp: 16.0,
            shortlist: 32,
        }
    }

    /// The MTP block's layer index.
    pub fn mtp_layer(&self) -> u16 {
        self.n_layers
    }

    /// The tap points in tap order. A tap on the last layer reads `fin`; any other on layer `l`
    /// reads block `l + 1`'s mixer input, which is there for taps that [`Self::check_taps`] accepts.
    pub fn tap_points(&self) -> [TapPoint; 3] {
        self.taps.map(|l| if l.checked_add(1) == Some(self.n_layers) { TapPoint::Final } else { TapPoint::MixerInput { block: l.saturating_add(1) } })
    }

    /// Query columns of the drafter's attention.
    pub fn dsa_q(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Rows of the packed `wq ‖ wk ‖ wv` projection.
    pub fn qkv_rows(&self) -> usize {
        self.dsa_q() + 2 * self.head_dim
    }

    /// Checks the taps describe what the fusion expects: two mixer-input taps in increasing
    /// order, then the final hidden state. The engine opens an artifact by the same rule.
    pub fn check_taps(&self) -> Result<(), String> {
        let [a, b, last] = self.taps;
        if a < b && b < last && last.checked_add(1) == Some(self.n_layers) {
            return Ok(());
        }
        Err(format!("taps {:?} of a trunk of {} layers: need two mixer-input taps in order, then the final layer", self.taps, self.n_layers))
    }

    /// Checks that a drafter can have these dimensions: none is zero or more than a tensor's shape holds, the
    /// weights they make fit in memory as FP32, so that no size or offset computed from them overflows, the
    /// draft head has a token for every row, and what the norms and the clamp divide by is a positive number.
    /// The taps are left to [`Self::check_taps`]: a plain drafter has none.
    pub fn check(&self) -> Result<(), String> {
        let ExpertGeom { n_mid, k_lat } = self.expert;
        let dims = [
            ("d_model", self.d_model),
            ("vocab", self.vocab),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("idx_heads", self.idx_heads),
            ("idx_dim", self.idx_dim),
            ("experts", self.experts),
            ("expert.n_mid", n_mid),
            ("expert.k_lat", k_lat),
            ("shared_hidden", self.shared_hidden),
            ("top_k", self.top_k),
            ("idx_topk", self.idx_topk),
        ];
        if let Some((name, n)) = dims.into_iter().find(|&(_, n)| n == 0 || u32::try_from(n).is_err()) {
            return Err(format!("{name} is {n}"));
        }
        if self.n_layers == 0 || self.n_layers == LAYER_GLOBAL {
            return Err(format!("n_layers is {}", self.n_layers));
        }
        if self.top_k > self.experts {
            return Err(format!("top_k is {} of {} experts", self.top_k, self.experts));
        }
        if self.shortlist > self.vocab {
            return Err(format!("the draft head has {} rows for a vocabulary of {}", self.shortlist, self.vocab));
        }
        for (name, x) in [("eps", self.eps), ("routed_scale", self.routed_scale), ("clamp", self.clamp)] {
            if !(x.is_finite() && x > 0.0) {
                return Err(format!("{name} is {x}"));
            }
        }
        let [d, vocab, heads, head, idx_heads, idx, experts, mid, lat, shared, ..] = dims.map(|(_, n)| n as u128);
        let (qkv, idx_q) = ((heads + 2) * head, idx_heads * idx);
        // Embedding and head, `eagle` and `fc_3tap`, attention, the indexer, the MoE around the experts, norms.
        let block = d * (2 * vocab + 5 * d + 2 * qkv + idx_q + idx_heads + idx + experts + 2 * lat + 2 * shared + 8);
        let weights = block + 2 * experts * mid * lat;
        if qkv.max(idx_q) > u32::MAX.into() || 4 * weights > isize::MAX as u128 {
            return Err(format!("{weights} weights, {qkv} rows of queries, keys and values and {idx_q} of the indexer's queries: {self:?}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use sparkplug_format::fixture::Rng;

    use super::*;
    use crate::inventory::hf_tensors;
    use crate::splug::{plan, Precision};

    type Dim = fn(&mut Eagle3Arch) -> &mut usize;
    const DIMS: [(&str, Dim); 12] = [
        ("d_model", |a| &mut a.d_model),
        ("vocab", |a| &mut a.vocab),
        ("heads", |a| &mut a.heads),
        ("head_dim", |a| &mut a.head_dim),
        ("idx_heads", |a| &mut a.idx_heads),
        ("idx_dim", |a| &mut a.idx_dim),
        ("idx_topk", |a| &mut a.idx_topk),
        ("experts", |a| &mut a.experts),
        ("top_k", |a| &mut a.top_k),
        ("expert.n_mid", |a| &mut a.expert.n_mid),
        ("expert.k_lat", |a| &mut a.expert.k_lat),
        ("shared_hidden", |a| &mut a.shared_hidden),
    ];

    #[test]
    fn v7_taps_read_blocks_3_and_21_and_the_final_hidden() {
        let a = Eagle3Arch::nemochonk_nano();
        assert_eq!(a.tap_points(), [TapPoint::MixerInput { block: 3 }, TapPoint::MixerInput { block: 21 }, TapPoint::Final]);
        assert!(a.check_taps().is_ok());
        assert_eq!((a.dsa_q(), a.qkv_rows(), a.mtp_layer()), (4096, 4608, 40));
        assert!(Eagle3Arch::tiny().check_taps().is_ok());
        let mut bad = a.clone();
        bad.taps = [20, 2, 39];
        assert!(bad.check_taps().is_err());
        bad.taps = [2, 20, 38];
        assert!(bad.check_taps().is_err());
    }

    /// An artifact with other taps does not open in the engine (`hybrid.rs` `TapPlan`).
    #[test]
    fn taps_are_layers_of_the_trunk_in_order_and_the_last_of_them() {
        let with = |taps| Eagle3Arch { taps, ..Eagle3Arch::tiny() }.check_taps();
        for taps in [[0, 1, 5], [1, 3, 5], [3, 4, 5]] {
            assert_eq!(with(taps), Ok(()), "{taps:?}");
        }
        for taps in [[3, 1, 5], [1, 1, 5], [0, 5, 5], [0, 2, 4], [1, 6, 5], [1, 9, 5], [1, 3, 6], [1, u16::MAX, 5], [1, 3, u16::MAX], [0; 3]] {
            let why = with(taps).expect_err(&format!("{taps:?}"));
            assert!(why.contains("two mixer-input taps in order, then the final layer"), "{taps:?}: {why}");
        }
    }

    #[test]
    fn dimensions_that_no_drafter_can_have_are_refused() {
        for a in [Eagle3Arch::nemochonk_nano(), Eagle3Arch::tiny()] {
            assert_eq!(a.check(), Ok(()));
            // A plain drafter has no taps, and one with the full head no shortlist.
            assert_eq!(Eagle3Arch { taps: [0; 3], shortlist: 0, ..a }.check(), Ok(()));
        }
        let why = |change: &dyn Fn(&mut Eagle3Arch)| {
            let mut a = Eagle3Arch::tiny();
            change(&mut a);
            a.check().unwrap_err()
        };
        for (name, dim) in DIMS {
            for n in [0, 1 << 32, usize::MAX] {
                assert_eq!(why(&|a| *dim(a) = n), format!("{name} is {n}"));
            }
        }
        for n in [0, u16::MAX] {
            assert_eq!(why(&|a| a.n_layers = n), format!("n_layers is {n}"));
        }
        assert_eq!(why(&|a| a.top_k = a.experts + 1), "top_k is 9 of 8 experts");
        for shortlist in [97, usize::MAX] {
            assert_eq!(why(&|a| a.shortlist = shortlist), format!("the draft head has {shortlist} rows for a vocabulary of 96"));
        }
        assert_eq!(Eagle3Arch { shortlist: 96, ..Eagle3Arch::tiny() }.check(), Ok(()), "one that has them all");
        for x in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(why(&|a| a.eps = x), format!("eps is {x}"));
            assert_eq!(why(&|a| a.routed_scale = x), format!("routed_scale is {x}"));
            assert_eq!(why(&|a| a.clamp = x), format!("clamp is {x}"));
        }
        // Each in its bounds, and together too much: rows for a shape, and weights for the memory.
        assert!(why(&|a| a.head_dim = 1 << 31).contains(" 8589934592 rows of queries, keys and values"));
        assert!(why(&|a| a.d_model = 1 << 31).contains(" weights, 128 rows of queries, keys and values"));
    }

    /// An overflow is a panic in a test.
    #[test]
    fn dimensions_that_pass_have_sizes() {
        let some = [1, 7, 32, 1 << 10, 1 << 16, 1 << 24, 1 << 31, u32::MAX as usize];
        let (mut rng, mut passed) = (Rng::new(1), 0);
        for _ in 0..50_000 {
            let mut a = Eagle3Arch::tiny();
            for (_, dim) in DIMS {
                *dim(&mut a) = some[rng.next_u64() as usize % some.len()];
            }
            if a.check().is_err() {
                continue;
            }
            passed += 1;
            for t in plan(&a, Precision::Production) {
                let shape: Vec<usize> = t.desc(a.mtp_layer()).dims().iter().map(|&n| n as usize).collect();
                assert_eq!(shape, t.shape, "{} of {a:?}", t.name);
            }
            assert!(hf_tensors(&a).iter().map(|t| t.bytes()).sum::<u64>() > 0);
        }
        assert!(passed > 1_000, "{passed}");
    }
}

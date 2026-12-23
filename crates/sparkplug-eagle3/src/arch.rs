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
    /// reads block `l + 1`'s mixer input.
    pub fn tap_points(&self) -> [TapPoint; 3] {
        self.taps.map(|l| if l + 1 == self.n_layers { TapPoint::Final } else { TapPoint::MixerInput { block: l + 1 } })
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
    /// order, then the final hidden state.
    pub fn check_taps(&self) -> Result<(), String> {
        match self.tap_points() {
            [TapPoint::MixerInput { block: a }, TapPoint::MixerInput { block: b }, TapPoint::Final] if a < b => Ok(()),
            p => Err(format!("taps {:?} → {p:?}: need two mixer-input taps in order, then the final layer", self.taps)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

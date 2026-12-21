//! Levers L1–L4 (SPEC.md §4.5; ROADMAP.md §5 items 7–10): the four optimisations of the M2 step
//! that leave the emitted distribution alone.
//!
//! | Lever | Module | Entry point | What the CPU side here is |
//! |---|---|---|---|
//! | L1 Q2 screen for the draft head | [`l1_draft_screen`] | `spk_m2_draft_head_screen` | builder of the Q2 copy, the screen rule |
//! | L2 sparse-W2 copy of the drafter's experts | [`l2_sparse_w2`] | `spk_m2_mxfp4_w2_sparse` | layout, builder, segmented sum |
//! | L3 factor commit of the GDP state ring | [`l3_factor_commit`] | `spk_m2_gdp_decode_factor`, `spk_m2_gdp_materialize` | factor record, replay, ring protocol |
//! | L4 launch fusion | [`l4_fusion`] | `spk_m2_router_latent`, `spk_m2_dsa_select`, `spk_m2_experts_latent_up` | fusion patterns, launch model |
//!
//! L1 and L2 are properties of a bound program: it calls their entry points when it bound their
//! tensors. L3 and L4 are rewrites of a launch list, switched by [`Levers`] and applied by
//! [`sink::LeverSink`], which is also how a program that only knows the 14-family `Backend`
//! reaches the L1 and L2 entry points (see the routing rules there).
pub mod l1_draft_screen;
pub mod l2_sparse_w2;
pub mod l3_factor_commit;
pub mod l4_fusion;
pub mod sink;

/// `SpkHeadArgs::reserved` of a head call on the draft head: with `SPK_HEAD_SCREEN` the call is
/// routed to `spk_m2_draft_head_screen`.
pub use sparkplug_core::backend::SPK_M2_HEAD_DRAFT;
/// `SpkWeight::format` of the sparse-W2 copy (L2).
pub const SPK_M2_FMT_MXFP4_W2T: u32 = 0x113;
/// `SpkGdpDecodeArgs::flags` bit 0: factor commit (L3).
pub const SPK_GDP_FACTOR_COMMIT: u32 = 1;

/// The launch-list rewrites in force.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Levers {
    /// L3: every K09 decode commits factors. The engine must then materialise the state before
    /// anything but a decode step reads the ring ([`l3_factor_commit`]).
    pub l3_factor_commit: bool,
    /// L4: runs of launchers the step emits back to back become one fused call.
    pub l4_fusion: bool,
}

impl Levers {
    /// Every rewrite on: the configuration of the M2 gate.
    pub const ALL: Levers = Levers { l3_factor_commit: true, l4_fusion: true };
    /// No rewrite: the launch list of M1.
    pub const NONE: Levers = Levers { l3_factor_commit: false, l4_fusion: false };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step_graph::glue::{header_constant, HEADER};

    #[test]
    fn header_constants_match_the_rust_ones() {
        for (name, v) in [
            ("SPK_M2_HEAD_DRAFT", SPK_M2_HEAD_DRAFT as u64),
            ("SPK_M2_FMT_MXFP4_W2T", SPK_M2_FMT_MXFP4_W2T as u64),
            ("SPK_GDP_FACTOR_COMMIT", SPK_GDP_FACTOR_COMMIT as u64),
            ("SPK_M2_SCREEN_ROWS", l1_draft_screen::SPK_M2_SCREEN_ROWS as u64),
            ("SPK_M2_SCREEN_BLOCKS", l1_draft_screen::SPK_M2_SCREEN_BLOCKS as u64),
            ("SPK_M2_SCREEN_LEVELS", l1_draft_screen::SPK_M2_SCREEN_LEVELS as u64),
            ("SPK_M2_SCREEN_CAP", l1_draft_screen::SPK_M2_SCREEN_CAP as u64),
            ("SPK_M2_SCREEN_MAX_VOCAB", l1_draft_screen::SPK_M2_SCREEN_MAX_VOCAB as u64),
            ("SPK_M2_SCREEN_MAX_D", l1_draft_screen::SPK_M2_SCREEN_MAX_D as u64),
            ("SPK_M2_W2_MAX_MID", l2_sparse_w2::SPK_M2_W2_MAX_MID as u64),
        ] {
            assert_eq!(header_constant(name), Some(v), "{name}");
        }
    }

    /// Every M2 entry point is declared once in the header, and the fused ones carry the names
    /// `M2Call::name` reports.
    #[test]
    fn the_header_declares_every_entry_point() {
        use crate::step_graph::launch::M2Call;
        let calls = [
            M2Call::SgBegin(Default::default()),
            M2Call::SgEnd(Default::default()),
            M2Call::DraftHeadScreen(Default::default()),
            M2Call::SparseW2(Default::default()),
            M2Call::GdpDecodeFactor(Default::default()),
            M2Call::GdpMaterialize(Default::default()),
            M2Call::RouterLatent(Default::default(), Default::default()),
            M2Call::DsaSelect(Default::default(), Default::default()),
            M2Call::ExpertsLatentUp(Default::default(), Default::default()),
        ];
        for call in calls {
            let decl = format!("SpkStatus {}(SpkRt*, ", call.name());
            assert_eq!(HEADER.matches(&decl).count(), 1, "{}", call.name());
        }
        // One more is no call of a step: the probe of K14's weights (`CudaBackend::sample_weights`).
        assert_eq!(HEADER.matches("SpkStatus spk_m2_sample_weights(SpkRt*, ").count(), 1);
        assert_eq!(HEADER.matches("\nSpkStatus spk_").count(), calls.len() + 1, "an entry point without an M2Call");
    }
}

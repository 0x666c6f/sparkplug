//! Levers L1–L4 (SPEC.md §4.5; ROADMAP.md §5 items 7–10): the four optimisations of the M2 step
//! that leave the emitted distribution alone.
//!
//! | Lever | Module | Entry point | What the CPU side here is |
//! |---|---|---|---|
//! | L1 Q2 screen for the draft head | [`l1_draft_screen`] | `spk_m2_draft_head_screen` | builder of the Q2 copy, the screen rule |
//! | L2 sparse-W2 copy of the drafter's experts | [`l2_sparse_w2`] | `spk_m2_mxfp4_w2_sparse` | layout, builder, segmented sum |
//! | L3 factor commit of the GDP state ring | [`l3_factor_commit`] | `spk_m2_gdp_decode_factor`, `spk_m2_gdp_materialize` | factor record, replay, ring protocol |
pub mod l1_draft_screen;
pub mod l2_sparse_w2;
pub mod l3_factor_commit;

/// `SpkHeadArgs::reserved` of a head call on the draft head: with `SPK_HEAD_SCREEN` the call is
/// routed to `spk_m2_draft_head_screen`.
pub const SPK_M2_HEAD_DRAFT: u32 = 1;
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

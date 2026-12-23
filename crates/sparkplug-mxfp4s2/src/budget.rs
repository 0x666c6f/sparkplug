//! What MXFP4-S2 saves per decode step — `[ROOFLINE]`: bytes only, at a stated bandwidth, with no
//! kernel measured (the tags of ADR-013). The saving is per distinct expert a step streams.
use sparkplug_core::layouts::ExpertGeom;

use crate::record::Layout;

/// The real expert geometry (`W1 [4096, 768]`, `W2 [768, 4096]`).
pub const REAL: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
/// Latent-MoE blocks of the trunk.
pub const MOE_LAYERS: u64 = 28;
/// The ceiling of SPEC.md §4.2's occupancy model: distinct experts per latent MoE as rows grow.
pub const EXPERTS: f64 = 92.0;
/// Mean routes per token of the trunk's router (SPEC.md §4.5, lever L6): the model's slope at 0 rows.
pub const MEAN_ACTIVE_K: f64 = 8.46;
/// Routes per token of the drafter's MoE, which keeps every route.
pub const DRAFTER_ROUTES: u64 = 10;
/// The practical bandwidth of SPEC.md §4.3.
pub const PRACTICAL_GB_S: f64 = 225.0;

/// Distinct experts per latent MoE for `rows` rows of a window — SPEC.md §4.2's occupancy model,
/// the same expression as `sparkplug-tp`'s projection (ADR-009). A single row's routes are distinct
/// by construction, so one row's exact figure is `MEAN_ACTIVE_K`, where the model gives 8.08.
pub fn distinct_experts(rows: u32) -> f64 {
    EXPERTS * (1.0 - (-MEAN_ACTIVE_K * rows as f64 / EXPERTS).exp())
}

/// Exponent bytes saved per expert streamed, with no row falling back.
pub fn saved_per_expert() -> u64 {
    let (orig, s2) = Layout::new(REAL).scale_bytes();
    orig - s2
}

/// Bytes a step saves when the trunk's experts are `MXFP4_S2` (recipe `mxfp4`): `rows` window rows.
pub fn trunk_saving(rows: u32) -> f64 {
    distinct_experts(rows) * MOE_LAYERS as f64 * saved_per_expert() as f64
}

/// Bytes a step saves on the drafter's MXFP4 experts (both recipes): `drafts` one-row passes. `u64::MAX` where that many
/// save more.
pub fn drafter_saving(drafts: u64) -> u64 {
    drafts.saturating_mul(DRAFTER_ROUTES * saved_per_expert())
}

/// Milliseconds `bytes` take at `gb_s`.
pub fn ms(bytes: f64, gb_s: f64) -> f64 {
    bytes / (gb_s * 1e9) * 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_step_savings_pin_the_adr_numbers() {
        assert_eq!(saved_per_expert(), 138_496);
        // K = 2 (3 rows): 22.18 distinct experts per layer.
        assert!((distinct_experts(3) - 22.18).abs() < 0.01);
        let trunk = trunk_saving(3);
        assert!((trunk / 1e6 - 86.0).abs() < 0.1, "{trunk}");
        assert!((ms(trunk, PRACTICAL_GB_S) - 0.382).abs() < 0.001);
        // K = 0 (1 row): the row's 8.46 routes are distinct, 32.8 MB (ADR-013 §4.3); the occupancy
        // model's 8.08 would give 31.3 MB.
        let one_row = MEAN_ACTIVE_K * MOE_LAYERS as f64 * saved_per_expert() as f64;
        assert!((one_row / 1e6 - 32.8).abs() < 0.05, "{one_row}");
        assert!((ms(one_row, PRACTICAL_GB_S) - 0.146).abs() < 0.001);
        assert!((trunk_saving(1) / 1e6 - 31.3).abs() < 0.1);
        // The drafter: 2 drafts × 10 routes.
        assert_eq!(drafter_saving(2), 2_769_920);
        assert!((ms(drafter_saving(2) as f64, PRACTICAL_GB_S) - 0.0123).abs() < 0.0001);
    }

    #[test]
    fn the_model_holds_at_the_ends_of_its_range() {
        // No rows route to no experts, one row to no more than its routes, and no window to more than there are.
        assert_eq!((distinct_experts(0), trunk_saving(0), drafter_saving(0)), (0.0, 0.0, 0));
        assert!(distinct_experts(1) < MEAN_ACTIVE_K);
        assert!((1..200).all(|rows| distinct_experts(rows) > distinct_experts(rows - 1) && distinct_experts(rows) < EXPERTS));
        assert_eq!(distinct_experts(u32::MAX), EXPERTS);
        // More drafts than there are bytes to save: a release build gave a small number, a debug build none.
        let most = u64::MAX / drafter_saving(1);
        assert_eq!(drafter_saving(most), most * 1_384_960);
        assert_eq!([most + 1, 1 << 50, u64::MAX].map(drafter_saving), [u64::MAX; 3]);
    }

    #[test]
    fn the_artifact_grows_by_the_s2_region_and_padding() {
        let l = Layout::new(REAL);
        let per_moe = 512 * (l.record_bytes - l.mxfp4_bytes);
        assert_eq!(per_moe, 31_457_280, "15 × 2 MiB per latent MoE");
        // Recipe mxfp4: 28 trunk MoEs + the drafter's = 29 × 31.5 MB = 0.91 GB.
        assert_eq!(29 * per_moe, 912_261_120);
    }
}

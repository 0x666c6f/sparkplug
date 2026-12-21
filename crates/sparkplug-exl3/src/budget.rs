//! What a routed-expert format costs per decode step (SPEC.md §4, ADR-010 "Byte budget").
//!
//! Every figure is the roofline of SPEC.md §4 with one term replaced: the routed-expert bytes.
//! `step = streamed bytes ÷ bandwidth + launches × 2.5 µs`.
use sparkplug_core::layouts::ExpertGeom;

/// The routed expert of NemoChonk-Nano: `W1 [4096, 768]`, `W2 [768, 4096]`.
pub const EXPERT: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
/// Weights of one routed expert.
pub const EXPERT_WEIGHTS: u64 = 2 * 4096 * 768;
/// Bytes of one `W25Q2` record (WEIGHT_FORMAT.md §6.5).
pub const W25_RECORD_BYTES: u64 = 1_769_472;
/// Bytes of one `MXFP4` record (WEIGHT_FORMAT.md §6.6).
pub const MXFP4_RECORD_BYTES: u64 = 3_342_336;
/// Routed-expert records one K = 2 step streams at c1: 28 MoE blocks × 22.18 distinct experts (SPEC.md §4.2).
pub const RECORDS_PER_STEP: f64 = 28.0 * 22.18;
/// MB one K = 2 step streams at c1 with the W25 recipe (SPEC.md §4.2).
pub const STEP_MB: f64 = 4_049.7;
/// Kernel launches of one K = 2 step (SPEC.md §4.3).
pub const STEP_LAUNCHES: f64 = 526.0;
/// Cost of one launch inside the step graph, in ms.
pub const LAUNCH_MS: f64 = 0.0025;
/// Tokens one K = 2 step emits at 57.14 % draft acceptance.
pub const TOKENS_PER_STEP: f64 = 2.143;
/// The practical bandwidth the design is sized for, GB/s.
pub const PRACTICAL_GB_S: f64 = 225.0;
/// The peak bandwidth of the memory system, GB/s; never observed on the device.
pub const PEAK_GB_S: f64 = 273.0;

/// MB of routed experts one K = 2 step streams with records of `record_bytes`.
pub fn expert_mb(record_bytes: u64) -> f64 {
    RECORDS_PER_STEP * record_bytes as f64 / 1e6
}

/// Stored bits per weight of a record, scales included.
pub fn record_bpw(record_bytes: u64) -> f64 {
    record_bytes as f64 * 8.0 / EXPERT_WEIGHTS as f64
}

/// Step time in ms with records of `record_bytes` at `gb_per_s`.
pub fn step_ms(record_bytes: u64, gb_per_s: f64) -> f64 {
    (STEP_MB - expert_mb(W25_RECORD_BYTES) + expert_mb(record_bytes)) / gb_per_s + STEP_LAUNCHES * LAUNCH_MS
}

/// Tokens per second at c1 with records of `record_bytes` at `gb_per_s`.
pub fn tokens_per_second(record_bytes: u64, gb_per_s: f64) -> f64 {
    TOKENS_PER_STEP * 1e3 / step_ms(record_bytes, gb_per_s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TrellisExpert;
    use crate::trellis::TrellisSpec;

    #[test]
    fn the_w25_row_reproduces_the_spec() {
        assert!((expert_mb(W25_RECORD_BYTES) - 1_098.9).abs() < 0.05, "SPEC.md §4.2: 1,098.9 MB");
        assert!((step_ms(W25_RECORD_BYTES, PRACTICAL_GB_S) - 19.31).abs() < 0.01, "SPEC.md §4.3: 19.31 ms");
        assert!((tokens_per_second(W25_RECORD_BYTES, PRACTICAL_GB_S) - 111.0).abs() < 0.1, "SPEC.md §4.3: 111.0 tok/s");
        assert!((record_bpw(W25_RECORD_BYTES) - 2.25).abs() < 1e-12 && (record_bpw(MXFP4_RECORD_BYTES) - 4.25).abs() < 1e-12);
        assert!((expert_mb(MXFP4_RECORD_BYTES) - expert_mb(W25_RECORD_BYTES) - 976.8).abs() < 0.1, "ADR-004: MXFP4 experts cost 976.8 MB more");
        assert!((step_ms(W25_RECORD_BYTES, PEAK_GB_S) - 16.15).abs() < 0.006 && (tokens_per_second(W25_RECORD_BYTES, PEAK_GB_S) - 132.7).abs() < 0.06);
        assert!(
            (step_ms(MXFP4_RECORD_BYTES, PRACTICAL_GB_S) - 23.66).abs() < 0.006 && (tokens_per_second(MXFP4_RECORD_BYTES, PRACTICAL_GB_S) - 90.6).abs() < 0.06
        );
    }

    /// The byte-budget table of ADR-010, row by row.
    #[test]
    fn the_ladder_of_adr_010() {
        // (half-bits, record bytes, stored bpw, MB per step, ms at 225 GB/s, tok/s at 225, ms at 273, tok/s at 273)
        let rows = [
            (4, 1_631_744, 2.0749, 1_013.4, 18.93, 113.2, 15.84, 135.3),
            (5, 2_024_960, 2.5749, 1_257.6, 20.02, 107.0, 16.73, 128.1),
            (6, 2_418_176, 3.0749, 1_501.8, 21.10, 101.5, 17.62, 121.6),
            (7, 2_811_392, 3.5749, 1_746.0, 22.19, 96.6, 18.52, 115.7),
            (8, 3_204_608, 4.0749, 1_990.2, 23.27, 92.1, 19.41, 110.4),
        ];
        for (h, bytes, bpw, mb, ms, tps, ms_peak, tps_peak) in rows {
            let record = TrellisExpert::record_size(EXPERT, &TrellisSpec::production(h).unwrap());
            assert_eq!(record, bytes);
            assert!((record_bpw(record) - bpw).abs() < 5e-5, "h {h}: {} bpw", record_bpw(record));
            assert!((expert_mb(record) - mb).abs() < 0.05, "h {h}: {} MB", expert_mb(record));
            assert!((step_ms(record, PRACTICAL_GB_S) - ms).abs() < 0.006, "h {h}: {} ms", step_ms(record, PRACTICAL_GB_S));
            assert!((tokens_per_second(record, PRACTICAL_GB_S) - tps).abs() < 0.06, "h {h}: {} tok/s", tokens_per_second(record, PRACTICAL_GB_S));
            assert!((step_ms(record, PEAK_GB_S) - ms_peak).abs() < 0.006, "h {h}: {} ms at the peak", step_ms(record, PEAK_GB_S));
            assert!((tokens_per_second(record, PEAK_GB_S) - tps_peak).abs() < 0.06, "h {h}: {} tok/s at the peak", tokens_per_second(record, PEAK_GB_S));
        }
    }
}

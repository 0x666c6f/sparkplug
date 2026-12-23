//! What a routed-expert format costs per decode step (SPEC.md §4, ADR-010 "Byte budget").
//!
//! Every figure is the roofline of SPEC.md §4 with one term replaced: the routed-expert bytes.
//! `step = streamed bytes ÷ bandwidth + launches × 2.5 µs`.
use sparkplug_core::layouts::ExpertGeom;

use crate::matrix::TrellisMatrix;
use crate::trellis::TrellisSpec;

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

/// Routed experts of the model: 28 MoE blocks × 512.
pub const EXPERT_COUNT: u64 = 28 * 512;
/// Bytes of the `w25-int4-mxfp8` artifact (WEIGHT_FORMAT.md §8.4).
pub const W25_ARTIFACT_BYTES: u64 = 31_794_925_568;

/// Bytes of an artifact whose routed experts are records of `record_bytes`, everything else as in `w25-int4-mxfp8`.
/// Saturates at `u64::MAX`.
///
/// It counts the records and nothing around them, so for most sizes it is a **lower bound**. The routed experts of a
/// MoE block are a section of their own, which ends on a 2 MiB boundary (WEIGHT_FORMAT.md §2), and a tensor of trellis
/// records begins with a directory of 4,096 bytes ([`crate::tensor`]). The 512 records of W25 and of MXFP4 fill whole
/// sections and have no directory: for them the figure is exact. For any other size the file is larger, by less than
/// 2 MiB and the directory for each of the 28 MoE blocks, 58.8 MB at most. A budget that has to hold the file, such
/// as the memory the weights are pinned in, needs that much room beside this figure.
pub fn artifact_bytes(record_bytes: u64) -> u64 {
    (W25_ARTIFACT_BYTES - EXPERT_COUNT * W25_RECORD_BYTES).saturating_add(EXPERT_COUNT.saturating_mul(record_bytes))
}

/// The dense matrices of lever L8 (SPEC.md §4.5) as `(rows, columns, matrices per step)`:
/// `moe.shared.w1` and `.w2` of the 28 latent MoE blocks and `mlp.w1` and `.w2` of the four dense
/// MLPs (WEIGHT_FORMAT.md §8.4). All are `INT4G32_T16` and a step streams each once.
pub const L8_MATRICES: [(usize, usize, u64); 4] = [(4_096, 3_072, 28), (3_072, 4_096, 28), (12_288, 3_072, 4), (3_072, 12_288, 4)];
/// Stored bits per weight of `INT4G32_T16` (WEIGHT_FORMAT.md §6.3).
pub const INT4_G32_BPW: f64 = 4.625;

/// Weights of the L8 matrices one step streams.
pub fn l8_weights() -> u64 {
    L8_MATRICES.iter().map(|&(rows, cols, count)| (rows * cols) as u64 * count).sum()
}

/// MB of the L8 matrices one step streams as `INT4G32_T16`.
pub fn l8_int4_mb() -> f64 {
    l8_weights() as f64 * INT4_G32_BPW / 8e6
}

/// MB of the L8 matrices one step streams as trellis sequences of `spec`, scales included.
pub fn l8_trellis_mb(spec: &TrellisSpec) -> f64 {
    let bytes: u64 = L8_MATRICES.iter().map(|&(rows, cols, count)| TrellisMatrix::plane_bytes(rows, cols, spec).iter().sum::<u64>() * count).sum();
    bytes as f64 / 1e6
}

/// Step time in ms at c1, K = 2, with `saved_mb` fewer streamed MB than the W25 recipe.
pub fn step_ms_saving(saved_mb: f64, gb_per_s: f64) -> f64 {
    (STEP_MB - saved_mb) / gb_per_s + STEP_LAUNCHES * LAUNCH_MS
}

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

/// MB both ranks of TP = 2 read in full at c1, K = 2: the k and v rows of the DSA projections, the
/// indexer, the latent down-projections, the router gates, the KV gather, the indexer scan and the
/// drafter's share of them (ADR-009; `sparkplug-tp` computes the same figure from its parts).
pub const TP2_DUPLICATED_MB: f64 = 245.7;
/// Exchange points of one K = 2 step (ADR-009).
pub const TP2_EXCHANGES: f64 = 111.0;
/// Assumed cost of one exchange in µs: 8.7 µs for a small one-way write and 1.0 µs of skew (ADR-009).
pub const TP2_EXCHANGE_US: f64 = 9.7;
/// FP32 bytes one rank sends in the exchanges of one K = 2 step (ADR-009).
pub const TP2_PAYLOAD_BYTES: f64 = 2_994_688.0;
/// Assumed payload rate of one rail in Gb/s (ADR-009).
pub const TP2_RAIL_GBIT_S: f64 = 98.0;

/// Time of all exchanges of one K = 2 step in ms. An assumption about the link until G-T0 and G-T1 measure it.
pub fn tp2_exchange_ms() -> f64 {
    (TP2_EXCHANGES * TP2_EXCHANGE_US + TP2_PAYLOAD_BYTES * 8.0 / (TP2_RAIL_GBIT_S * 1e3)) / 1e3
}

/// MB each rank of TP = 2 streams per step when the tensors a rank reads half of are `saved_split_mb`
/// smaller than in the W25 recipe. Routed experts and the LM head are such tensors.
pub fn tp2_rank_mb(saved_split_mb: f64) -> f64 {
    (STEP_MB - TP2_DUPLICATED_MB - saved_split_mb) / 2.0 + TP2_DUPLICATED_MB
}

/// Step time in ms at c1, K = 2, TP = 2, with `saved_split_mb` fewer MB of split tensors than the W25 recipe.
pub fn tp2_step_ms_saving(saved_split_mb: f64, gb_per_s: f64) -> f64 {
    tp2_rank_mb(saved_split_mb) / gb_per_s + STEP_LAUNCHES * LAUNCH_MS + tp2_exchange_ms()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::TrellisExpert;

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

    #[test]
    fn artifact_sizes() {
        assert_eq!(EXPERT_COUNT * W25_RECORD_BYTES, 25_367_150_592, "WEIGHT_FORMAT.md §8.4: the EXPERTS section");
        assert_eq!(artifact_bytes(MXFP4_RECORD_BYTES), 54_343_503_872, "WEIGHT_FORMAT.md §8.4: the mxfp4 recipe");
        let sizes: Vec<u64> = (4..=8).map(|h| artifact_bytes(TrellisExpert::record_size(EXPERT, &TrellisSpec::recipe(h).unwrap()))).collect();
        assert_eq!(sizes, [29_820_456_960, 35_457_601_536, 41_094_746_112, 46_731_890_688, 52_369_035_264]);
        assert_eq!(EXPERT_COUNT * EXPERT_WEIGHTS, 90_194_313_216, "weights to encode per rate");
        assert_eq!((artifact_bytes(0), artifact_bytes(u64::MAX)), (6_427_774_976, u64::MAX), "no record size makes it small again");
    }

    /// Lever L8 with a trellis instead of the 2.25 bpw of SPEC.md §4.5 (docs/V2_IDEAS.md).
    #[test]
    fn the_l8_ladder() {
        assert_eq!(l8_weights(), 1_006_632_960);
        assert!((l8_int4_mb() - 582.0).abs() < 0.05, "shared experts and dense MLPs today: {} MB", l8_int4_mb());
        assert!((l8_int4_mb() * (1.0 - 2.25 / INT4_G32_BPW) - 298.9).abs() < 0.1, "SPEC.md §4.5: L8 saves 298.9 MB at 2.25 bpw");
        // (half-bits, MB per step, MB saved, tok/s at 225 GB/s)
        let rows = [(4, 260.05, 321.91, 119.8), (5, 322.96, 259.00, 118.0), (6, 385.88, 196.08, 116.2), (7, 448.79, 133.17, 114.5), (8, 511.71, 70.25, 112.8)];
        for (h, mb, saved, tps) in rows {
            let got = l8_trellis_mb(&TrellisSpec::recipe(h).unwrap());
            assert!((got - mb).abs() < 0.006, "h {h}: {got} MB");
            assert!((l8_int4_mb() - got - saved).abs() < 0.006, "h {h}: saves {} MB", l8_int4_mb() - got);
            let t = TOKENS_PER_STEP * 1e3 / step_ms_saving(l8_int4_mb() - got, PRACTICAL_GB_S);
            assert!((t - tps).abs() < 0.06, "h {h}: {t} tok/s");
        }
    }

    /// The TP = 2 column of docs/V2_IDEAS.md §3.3 and the reference row of ADR-009.
    #[test]
    fn the_tp2_rows_reproduce_adr_009() {
        assert!((tp2_exchange_ms() - 1.32).abs() < 0.006, "ADR-009: 1.32 ms of exchanges, got {}", tp2_exchange_ms());
        assert!((tp2_rank_mb(0.0) - 2_147.7).abs() < 0.05, "ADR-009: 2,147.7 MB per rank, got {}", tp2_rank_mb(0.0));
        assert!((tp2_step_ms_saving(0.0, PRACTICAL_GB_S) - 12.18).abs() < 0.006, "ADR-009: 12.18 ms");
        assert!((TOKENS_PER_STEP * 1e3 / tp2_step_ms_saving(0.0, PRACTICAL_GB_S) - 175.9).abs() < 0.06, "ADR-009: 175.9 tok/s");
        assert!((TOKENS_PER_STEP * 1e3 / tp2_step_ms_saving(0.0, PEAK_GB_S) - 204.0).abs() < 0.06, "ADR-009: 204.0 tok/s at the peak");
        // (half-bits, tok/s under TP = 2), docs/V2_IDEAS.md §3.3.
        for (h, tps) in [(3, 187.2), (4, 178.7), (5, 171.0), (6, 163.9), (7, 157.3), (8, 151.3)] {
            let record = TrellisExpert::record_size(EXPERT, &TrellisSpec::recipe(h).unwrap());
            let saved = expert_mb(W25_RECORD_BYTES) - expert_mb(record);
            let got = TOKENS_PER_STEP * 1e3 / tp2_step_ms_saving(saved, PRACTICAL_GB_S);
            assert!((got - tps).abs() < 0.06, "h {h}: {got} tok/s under TP = 2");
        }
    }

    /// The same step, as `sparkplug-tp` builds it from its parts: the two crates must not drift apart.
    #[test]
    fn the_tp2_model_agrees_with_sparkplug_tp() {
        use sparkplug_tp::projection::{c1_k2, LINK};
        let step = c1_k2();
        assert!((step.tp1_mb() - STEP_MB).abs() < 1e-9 && step.launches == STEP_LAUNCHES && step.tokens_per_step == TOKENS_PER_STEP);
        assert!((step.duplicated_mb - TP2_DUPLICATED_MB).abs() < 0.05, "duplicated MB: {} here, {} there", TP2_DUPLICATED_MB, step.duplicated_mb);
        assert!((step.exchange_ms(&LINK) - tp2_exchange_ms()).abs() < 1e-9, "exchange time");
        assert!((step.tp2_ms(PRACTICAL_GB_S, &LINK) - tp2_step_ms_saving(0.0, PRACTICAL_GB_S)).abs() < 5e-4, "TP = 2 step");
        // Routed experts are read by halves: a saving of s MB is s/2 per rank.
        let lighter = sparkplug_tp::projection::Step { split_mb: step.split_mb - 100.0, ..step };
        assert!((lighter.tp2_ms(PRACTICAL_GB_S, &LINK) - tp2_step_ms_saving(100.0, PRACTICAL_GB_S)).abs() < 5e-4);
    }

    /// `artifact_bytes` is the sum of the records. It was read as the size of the file, which it is only where the records
    /// of a MoE block fill whole sections.
    #[test]
    fn the_artifact_bytes_are_a_lower_bound_by_less_than_a_section_for_each_block() {
        const SECTION: u64 = 2 << 20;
        let blocks = EXPERT_COUNT / 512;
        // The file, with every block's records in a section of their own behind a directory of `directory` bytes.
        let file = |record_bytes: u64, directory: u64| artifact_bytes(0) + blocks * (directory + 512 * record_bytes).next_multiple_of(SECTION);
        assert_eq!((file(W25_RECORD_BYTES, 0), artifact_bytes(W25_RECORD_BYTES)), (W25_ARTIFACT_BYTES, W25_ARTIFACT_BYTES));
        assert_eq!(file(MXFP4_RECORD_BYTES, 0), artifact_bytes(MXFP4_RECORD_BYTES));
        let directory = crate::tensor::directory_bytes(512);
        assert_eq!(directory, 4_096);
        let mut most = 0;
        for h in 4..=8 {
            let record = TrellisExpert::record_size(EXPERT, &TrellisSpec::recipe(h).unwrap());
            let beside = file(record, directory) - artifact_bytes(record);
            assert!(beside >= blocks * directory && beside < blocks * (SECTION + directory), "h {h}: {beside} bytes beside the records");
            most = most.max(beside);
        }
        assert!(most > 0 && blocks * (SECTION + directory) < 58_900_000, "{most} bytes at most on this ladder");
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
            let record = TrellisExpert::record_size(EXPERT, &TrellisSpec::recipe(h).unwrap());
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

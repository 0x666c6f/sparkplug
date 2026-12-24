//! The step-time model behind the first figures of ADR-009: the roofline of SPEC.md §4 with the
//! streamed bytes of one rank and the cost of the exchanges added. The ADR's tables come from
//! [`crate::overlap`] and [`crate::measured`] today; this is the arithmetic to check them with.
//!
//! `TP = 1 step = (split + duplicated) ÷ bandwidth + launches × 2.5 µs`
//! `TP = 2 step = (split ÷ 2 + duplicated) ÷ bandwidth + launches × 2.5 µs + exchanges`
//!
//! `split` are the bytes of tensors a rank reads half of (by rows, by columns or by heads),
//! `duplicated` the bytes both ranks read in full. Everything here is an estimate; the inputs
//! are the measured or tool-exact figures of SPEC.md §4.2 and CUDA_KERNELS.md §4, and three
//! assumptions about the link that ADR-009 states and that only a measurement on the two
//! Sparks can replace.

/// Cost of one kernel launch inside the step graph, in ms (SPEC.md §4.1).
pub const LAUNCH_MS: f64 = 0.0025;
/// The practical bandwidth the design is sized for, GB/s (SPEC.md §3.1).
pub const PRACTICAL_GB_S: f64 = 225.0;
/// The peak bandwidth of the memory system, GB/s; never observed on the device.
pub const PEAK_GB_S: f64 = 273.0;

/// What one decode step streams and launches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub name: &'static str,
    /// MB of tensors and state a rank reads half of.
    pub split_mb: f64,
    /// MB both ranks read in full.
    pub duplicated_mb: f64,
    pub launches: f64,
    /// All-reduces and candidate merges of the step.
    pub exchanges: f64,
    /// FP32 bytes one rank sends in all of them.
    pub payload_bytes: f64,
    pub tokens_per_step: f64,
}

/// The link between the two Sparks, as the exchanges see it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkModel {
    /// One-way time of a small write, flag included, in µs.
    pub base_us: f64,
    /// Payload rate of one rail in Gb/s.
    pub rail_gbit_s: f64,
    /// Mean time a rank waits for a slower peer at an exchange, in µs.
    pub skew_us: f64,
}

/// Half the published 16.7–18.0 µs ping-pong of NCCL's GPU-initiated networking (arXiv
/// 2511.15076, H100, InfiniBand), one 98 Gb/s rail (the lower measured `ib_write_bw` figure of
/// a Spark pair), and 1 µs of skew. Assumptions until measured on the pair.
pub const LINK: LinkModel = LinkModel { base_us: 8.7, rail_gbit_s: 98.0, skew_us: 1.0 };
/// A link at the best plausible end: half the base time, both rails.
pub const LINK_FAST: LinkModel = LinkModel { base_us: 4.4, rail_gbit_s: 196.0, skew_us: 0.5 };
/// A host-proxied link on a bad day: three times the base time.
pub const LINK_SLOW: LinkModel = LinkModel { base_us: 26.0, rail_gbit_s: 98.0, skew_us: 3.0 };

/// Bytes both ranks read in full at one row, MB: the k and v rows of `dsa.qkv_proj` (13.0),
/// `dsa.indexer.wq_b` (13.0), `moe.latent_down` (68.1), the router gates (88.1) and the indexer
/// key projection (6.5). WEIGHT_FORMAT.md §8.4.
pub const TRUNK_DUPLICATED_WEIGHTS_MB: f64 = 13.0 + 13.0 + 68.1 + 88.1 + 6.5;

/// Distinct routed experts of one MoE block over `rows` rows (the occupancy model of SPEC.md §4.2).
pub fn distinct_experts(rows: f64) -> f64 {
    92.0 * (1.0 - (-8.46 * rows / 92.0).exp())
}

/// FP32 bytes one rank sends per step with `rows` rows in the trunk and `drafts` one-row draft steps.
pub fn payload_bytes(rows: f64, drafts: f64) -> f64 {
    // Trunk: 72 all-reduces of [rows, 3072] (32 GDP, 8 DSA, 4 dense MLP, 28 MoE outputs),
    // 28 of the latent [rows, 768], and one merge of 64 (token, logit) candidates per row.
    let trunk = rows * (72.0 * 3072.0 * 4.0 + 28.0 * 768.0 * 4.0 + 64.0 * 8.0);
    // Draft step, one row: the Eagle fusion, the DSA mixer and the MoE output, the latent, the head merge.
    trunk + drafts * (3.0 * 3072.0 * 4.0 + 768.0 * 4.0 + 64.0 * 8.0)
}

/// c1, K = 2, `speculative`: the step of SPEC.md §4.2 (4,049.7 MB, 526 launches).
pub fn c1_k2() -> Step {
    // Split: K03 without the duplicated tensors, the routed experts, the GDP weights of K09, the
    // Q2 screen, the GDP state and the rescore. Drafter: 333.6 MB split and 19.3 MB duplicated.
    let duplicated = TRUNK_DUPLICATED_WEIGHTS_MB + 30.3 + 7.4 + 19.3;
    Step {
        name: "c1, K = 2",
        split_mb: 4_049.7 - duplicated,
        duplicated_mb: duplicated,
        launches: 526.0,
        exchanges: 111.0,
        payload_bytes: payload_bytes(3.0, 2.0),
        tokens_per_step: 2.143,
    }
}

/// `rows` slots, K = 0, `lossless_k0`: the exact step of CUDA_KERNELS.md §4.2 (at one row
/// 3,070.5 MB of weights and about 65 MB of state, 481 launches), with the occupancy model
/// applied across slots.
pub fn k0(rows: f64) -> Step {
    let experts = 28.0 * distinct_experts(rows) * 1.769_472;
    // One read and one write of each slot's GDP state; KV gather and indexer scan at 5,633 tokens.
    let gdp_state = rows * 2.0 * 25.165_824;
    let (kv, scan) = (8.0 * rows * 2_048.0 * 528.0 / 1e6, 8.0 * rows * 5_633.0 * 132.0 / 1e6);
    let total = 2_204.4 + experts + 465.6 + gdp_state + kv + scan;
    let duplicated = TRUNK_DUPLICATED_WEIGHTS_MB + kv + scan;
    Step {
        name: "K = 0",
        split_mb: total - duplicated,
        duplicated_mb: duplicated,
        launches: 481.0,
        exchanges: 101.0,
        payload_bytes: payload_bytes(rows, 0.0),
        tokens_per_step: rows,
    }
}

/// c1, K = 0.
pub fn c1_k0() -> Step {
    Step { name: "c1, K = 0", ..k0(1.0) }
}

/// c8, K = 0.
pub fn c8_k0() -> Step {
    Step { name: "c8, K = 0", ..k0(8.0) }
}

/// Speed-up of a prefill split by position over two ranks: rank 1 runs the second half of the
/// rows one mixer behind rank 0, whose state at the split position it needs.
pub fn prefill_speedup(mixers: f64) -> f64 {
    2.0 / (1.0 + 1.0 / mixers)
}

impl Step {
    /// MB one step streams on one rank at TP = 1.
    pub fn tp1_mb(&self) -> f64 {
        self.split_mb + self.duplicated_mb
    }

    /// MB one step streams on each rank at TP = 2.
    pub fn tp2_mb(&self) -> f64 {
        self.split_mb / 2.0 + self.duplicated_mb
    }

    /// Step time at TP = 1 in ms.
    pub fn tp1_ms(&self, gb_per_s: f64) -> f64 {
        self.tp1_mb() / gb_per_s + self.launches * LAUNCH_MS
    }

    /// Time of all exchanges of one step in ms.
    pub fn exchange_ms(&self, link: &LinkModel) -> f64 {
        (self.exchanges * (link.base_us + link.skew_us) + self.payload_bytes * 8.0 / (link.rail_gbit_s * 1e3)) / 1e3
    }

    /// Step time at TP = 2 in ms.
    pub fn tp2_ms(&self, gb_per_s: f64, link: &LinkModel) -> f64 {
        self.tp2_mb() / gb_per_s + self.launches * LAUNCH_MS + self.exchange_ms(link)
    }

    /// Tokens per second for a step time in ms.
    pub fn tokens_per_second(&self, step_ms: f64) -> f64 {
        self.tokens_per_step * 1e3 / step_ms
    }

    /// The cost of one exchange at which TP = 2 is exactly as fast as TP = 1, in µs.
    pub fn break_even_exchange_us(&self, gb_per_s: f64) -> f64 {
        (self.tp1_mb() - self.tp2_mb()) / gb_per_s / self.exchanges * 1e3
    }

    /// Step time in ms when the leader runs both rank views alone after a fault: the split bytes once, the duplicated bytes twice.
    pub fn both_views_ms(&self, gb_per_s: f64) -> f64 {
        (self.split_mb + 2.0 * self.duplicated_mb) / gb_per_s + self.launches * LAUNCH_MS
    }
}

/// TP = 2 on a build whose TP = 1 step is `measured_ms`, of which `at_bound_ms` is streaming at
/// the memory bound: only that part shrinks with the bytes; the rest is assumed unchanged.
pub fn as_built_tp2_ms(step: &Step, measured_ms: f64, at_bound_ms: f64, link: &LinkModel) -> f64 {
    at_bound_ms * step.tp2_mb() / step.tp1_mb() + (measured_ms - at_bound_ms) + step.exchange_ms(link)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!((got - want).abs() <= tolerance, "{what}: {got}, expected {want}");
    }

    #[test]
    fn the_tp1_rows_reproduce_the_spec() {
        let k2 = c1_k2();
        close(k2.tp1_mb(), 4_049.7, 1e-9, "SPEC.md §4.2 streamed MB");
        close(k2.tp1_ms(PRACTICAL_GB_S), 19.31, 0.006, "SPEC.md §4.3 step");
        close(k2.tokens_per_second(k2.tp1_ms(PRACTICAL_GB_S)), 111.0, 0.06, "SPEC.md §4.3 tok/s");
        close(k2.tokens_per_second(k2.tp1_ms(PEAK_GB_S)), 132.7, 0.06, "SPEC.md §4.3 tok/s at the peak");
        let k0 = c1_k0();
        close(k0.tp1_ms(PRACTICAL_GB_S), 15.14, 0.01, "CUDA_KERNELS.md §4.2: 15.1 ms");
        close(k0.tokens_per_second(k0.tp1_ms(PRACTICAL_GB_S)), 66.1, 0.06, "CUDA_KERNELS.md §4.2: 66 tok/s");
        close(distinct_experts(3.0), 22.18, 0.005, "SPEC.md §4.2: 22.18 distinct experts");
        close(28.0 * distinct_experts(1.0) * 1.769_472, 400.5, 0.06, "CUDA_KERNELS.md §4.2: 400.5 MB at one row");
    }

    #[test]
    fn what_a_rank_streams() {
        let k2 = c1_k2();
        close(k2.duplicated_mb, 245.7, 0.05, "duplicated MB at c1, K = 2");
        close(k2.tp2_mb(), 2_147.7, 0.05, "MB per rank at c1, K = 2");
        close(payload_bytes(3.0, 2.0), 2_994_688.0, 0.5, "payload bytes at c1, K = 2");
        close(c1_k0().tp2_mb(), 1_669.4, 0.06, "MB per rank at c1, K = 0");
        close(c8_k0().tp1_mb(), 5_563.2, 0.2, "MB at c8, K = 0");
        close(c8_k0().tp2_mb(), 2_934.3, 0.2, "MB per rank at c8, K = 0");
    }

    /// The projection table of ADR-009 as first written, row by row.
    #[test]
    fn the_first_projections_of_adr_009() {
        // (step, bandwidth, TP = 1 ms, TP = 1 tok/s, exchange ms, TP = 2 ms, TP = 2 tok/s, ratio)
        let rows = [
            (c1_k2(), PRACTICAL_GB_S, 19.31, 111.0, 1.32, 12.18, 175.9, 1.585),
            (c1_k2(), PEAK_GB_S, 16.15, 132.7, 1.32, 10.50, 204.0, 1.537),
            (c1_k0(), PRACTICAL_GB_S, 15.14, 66.1, 1.06, 9.68, 103.3, 1.564),
            (c8_k0(), PRACTICAL_GB_S, 25.93, 308.5, 1.61, 15.86, 504.5, 1.635),
        ];
        for (step, bandwidth, tp1_ms, tp1_tps, exchange_ms, tp2_ms, tp2_tps, ratio) in rows {
            let what = format!("{} at {bandwidth} GB/s", step.name);
            close(step.tp1_ms(bandwidth), tp1_ms, 0.006, &what);
            close(step.tokens_per_second(step.tp1_ms(bandwidth)), tp1_tps, 0.06, &what);
            close(step.exchange_ms(&LINK), exchange_ms, 0.006, &what);
            close(step.tp2_ms(bandwidth, &LINK), tp2_ms, 0.006, &what);
            close(step.tokens_per_second(step.tp2_ms(bandwidth, &LINK)), tp2_tps, 0.06, &what);
            close(step.tp1_ms(bandwidth) / step.tp2_ms(bandwidth, &LINK), ratio, 0.0006, &what);
        }
    }

    #[test]
    fn two_ranks_against_two_independent_engines() {
        // Eight requests: one TP = 2 step of eight rows, or two machines with four rows each.
        let (together, apart) = (c8_k0(), k0(4.0));
        let tp2 = together.tokens_per_second(together.tp2_ms(PRACTICAL_GB_S, &LINK));
        let replicated = 2.0 * apart.tokens_per_second(apart.tp1_ms(PRACTICAL_GB_S));
        close(replicated, 391.0, 0.3, "two engines at c4");
        close(tp2 / replicated, 1.29, 0.006, "TP = 2 over replication at eight requests");
        // At one request replication adds nothing; TP = 2 breaks even at 76 µs per exchange.
        close(c1_k2().break_even_exchange_us(PRACTICAL_GB_S), 76.2, 0.06, "break-even exchange");
        close(c1_k2().exchange_ms(&LINK) * 1e3 / 111.0, 11.9, 0.06, "mean exchange at c1, µs");
        close(prefill_speedup(40.0), 1.951, 0.0006, "prefill split by position");
    }

    #[test]
    fn sensitivity_to_the_link_and_to_the_build() {
        let k2 = c1_k2();
        close(k2.tokens_per_second(k2.tp2_ms(PRACTICAL_GB_S, &LINK_FAST)), 185.9, 0.06, "fast link");
        close(k2.tokens_per_second(k2.tp2_ms(PRACTICAL_GB_S, &LINK_SLOW)), 149.6, 0.06, "slow link");
        // The live acceptance of 52.71 % gives 2.054 tokens per step (SPEC.md §4.3).
        close(2.054e3 / k2.tp2_ms(PRACTICAL_GB_S, &LINK), 168.6, 0.06, "live acceptance");
        // The leader alone with both rank views after a fault.
        close(k2.both_views_ms(PRACTICAL_GB_S), 20.41, 0.006, "both views on one rank");
        // M1 as built (M1_NOTES.md §3): 16.4 ms per K = 0 step, 12.7 ms of it streaming at the bound
        // (V2_IDEAS.md §3.1).
        let k0 = c1_k0();
        let as_built = as_built_tp2_ms(&k0, 16.4, 12.7, &LINK);
        close(as_built, 11.52, 0.006, "as built, TP = 2");
        close(1e3 / as_built, 86.8, 0.06, "as built, TP = 2 tok/s");
        close(16.4 / as_built, 1.42, 0.006, "as built, TP = 2 over TP = 1");
        // The first ADR-009's row: the 19.2 ms step from before M1's performance pass.
        let adr_009 = as_built_tp2_ms(&k0, 19.2, 12.7, &LINK);
        close(adr_009, 14.32, 0.006, "the first ADR-009's row, TP = 2");
        close(1e3 / adr_009, 69.8, 0.06, "the first ADR-009's row, TP = 2 tok/s");
    }
}

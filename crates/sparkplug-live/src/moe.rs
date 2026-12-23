//! What counts of routes say about the experts of a model. Pure functions: nothing on the device counts yet.
use base64::Engine as _;
use serde::Serialize;

use crate::schema::{ExpertLine, SCHEMA};

/// Rows after which an expert without a route is called silent: one with a hundredth of the even share would be missed with a
/// probability below 0.001.
pub const SILENT_ROWS: u64 = 41_800;

/// What one router counted, as its counters stand: 32 bits that wrap and are never reset.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Counters {
    pub launches: u32,
    pub rows: u32,
    /// Different experts of a launch, added up over the launches.
    pub distinct: u32,
    pub routes: Vec<u32>,
}

/// The counts of one block over a time.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Counts {
    pub launches: u64,
    pub rows: u64,
    pub distinct: u64,
    pub routes: Vec<u64>,
}

impl Counts {
    /// Adds what the counters went up by between two readings.
    pub fn add(&mut self, before: &Counters, after: &Counters) {
        let up = |a: u32, b: u32| b.wrapping_sub(a) as u64;
        self.launches += up(before.launches, after.launches);
        self.rows += up(before.rows, after.rows);
        self.distinct += up(before.distinct, after.distinct);
        if self.routes.len() < after.routes.len() {
            self.routes.resize(after.routes.len(), 0);
        }
        for (i, (sum, &now)) in self.routes.iter_mut().zip(&after.routes).enumerate() {
            *sum += up(before.routes.get(i).copied().unwrap_or(0), now);
        }
    }

    /// Not in whole numbers: of those 64 bits may be too few for the sum.
    fn total(&self) -> f64 {
        self.routes.iter().map(|&n| n as f64).sum()
    }

    /// Routes of each expert against the mean of the block. Ten and more: overloaded.
    pub fn load(&self) -> Vec<f64> {
        let mean = self.total() / self.routes.len().max(1) as f64;
        self.routes.iter().map(|&n| if mean > 0.0 { n as f64 / mean } else { 0.0 }).collect()
    }

    /// As many equally likely experts would be as hard to guess: e^H of their shares. 0 without routes.
    pub fn effective(&self) -> f64 {
        let total = self.total();
        if total == 0.0 {
            return 0.0;
        }
        let entropy: f64 = self.routes.iter().filter(|&&n| n > 0).map(|&n| n as f64 / total).map(|p| -p * p.ln()).sum();
        entropy.exp()
    }

    /// Different experts that a launch needs; `None` before the first one.
    pub fn distinct_per_launch(&self) -> Option<f64> {
        (self.launches > 0).then(|| self.distinct as f64 / self.launches as f64)
    }

    /// The fewest experts that take `share` of all routes.
    pub fn coverage(&self, share: f64) -> usize {
        let mut sorted = self.routes.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let (want, mut sum) = (share * self.total(), 0.0);
        let mut enough = 0;
        while sum < want && enough < sorted.len() {
            sum += sorted[enough] as f64;
            enough += 1;
        }
        enough
    }

    /// Experts without a route, once enough rows went by to say so.
    pub fn silent(&self) -> Option<u32> {
        (self.rows >= SILENT_ROWS).then(|| self.routes.iter().filter(|&&n| n == 0).count() as u32)
    }
}

/// The line about experts in a frame; `None` before anything was counted.
pub fn line(blocks: &[Counts]) -> Option<ExpertLine> {
    let distinct: Vec<f64> = blocks.iter().filter_map(Counts::distinct_per_launch).collect();
    let mut effective: Vec<f64> = blocks.iter().filter(|b| b.total() > 0.0).map(Counts::effective).collect();
    effective.sort_by(f64::total_cmp);
    let n = effective.len();
    Some(ExpertLine {
        distinct_per_step: distinct.iter().sum::<f64>() / Some(distinct.len()).filter(|&n| n > 0)? as f64,
        effective_min: *effective.first()?,
        effective_median: (effective[(n - 1) / 2] + effective[n / 2]) / 2.0,
        silent: blocks.iter().filter_map(Counts::silent).sum(),
    })
}

/// The answer of `/v1/telemetry/experts`. `window_s` is `None` for everything since the start.
pub fn json(phase: &str, window_s: Option<u32>, ids: &[u32], blocks: &[Counts]) -> String {
    #[derive(Serialize)]
    struct Answer<'a> {
        schema: u32,
        phase: &'a str,
        window_s: Option<u32>,
        blocks: &'a [u32],
        experts: usize,
        rows: Vec<u64>,
        launches: Vec<u64>,
        distinct: Vec<u64>,
        counts_b64: String,
    }
    let experts = blocks.iter().map(|b| b.routes.len()).max().unwrap_or(0);
    let mut bytes = Vec::with_capacity(4 * experts * blocks.len());
    for b in blocks {
        (0..experts).for_each(|i| bytes.extend(u32::try_from(b.routes.get(i).copied().unwrap_or(0)).unwrap_or(u32::MAX).to_le_bytes()));
    }
    let each = |f: fn(&Counts) -> u64| blocks.iter().map(f).collect();
    let answer = Answer {
        schema: SCHEMA,
        phase,
        window_s,
        blocks: ids,
        experts,
        rows: each(|b| b.rows),
        launches: each(|b| b.launches),
        distinct: each(|b| b.distinct),
        counts_b64: base64::engine::general_purpose::STANDARD.encode(bytes),
    };
    serde_json::to_string(&answer).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn counts(routes: &[u64], rows: u64) -> Counts {
        Counts { launches: 10, rows, distinct: 222, routes: routes.to_vec() }
    }

    #[test]
    fn counters_that_wrap_still_count() {
        let at = |launches, routes: [u32; 3]| Counters { launches, rows: 3 * launches, distinct: 2 * launches, routes: routes.into() };
        let mut c = Counts::default();
        c.add(&Counters::default(), &at(5, [1, 0, u32::MAX - 4]));
        c.add(&at(5, [1, 0, u32::MAX - 4]), &at(7, [1, 2, 5]));
        assert_eq!(c, Counts { launches: 7, rows: 21, distinct: 14, routes: vec![1, 2, u32::MAX as u64 - 4 + 10] });
    }

    /// A reading that is cut short must not take away what the others have counted.
    #[test]
    fn a_reading_with_fewer_experts_forgets_none() {
        let at = |routes: &[u32]| Counters { routes: routes.into(), ..Default::default() };
        let mut c = Counts::default();
        c.add(&Counters::default(), &at(&[5, 6, 7]));
        c.add(&at(&[5, 6, 7]), &at(&[8]));
        assert_eq!(c.routes, [8, 6, 7]);
        c.add(&at(&[8]), &at(&[8, 1, 1, 1]));
        assert_eq!(c.routes, [8, 7, 8, 1]);
    }

    #[test]
    fn the_effective_number_of_experts_is_that_of_equal_ones() {
        assert!((counts(&[7; 92], 0).effective() - 92.0).abs() < 1e-9);
        let mut half = vec![5; 46];
        half.resize(512, 0);
        assert!((counts(&half, 0).effective() - 46.0).abs() < 1e-9);
        assert!((counts(&[9, 0, 0], 0).effective() - 1.0).abs() < 1e-12);
        assert_eq!(counts(&[0; 512], 0).effective(), 0.0);
        // Two experts at 3 : 1.
        let h: f64 = -(0.75f64 * 0.75f64.ln() + 0.25 * 0.25f64.ln());
        assert!((counts(&[3, 1], 0).effective() - h.exp()).abs() < 1e-12);
    }

    #[test]
    fn load_and_coverage_say_which_experts_do_the_work() {
        let c = counts(&[40, 10, 0, 30, 20, 0, 0, 0, 0, 0], 0);
        assert_eq!(c.load()[..3], [4.0, 1.0, 0.0]);
        assert_eq!([0.0, 0.4, 0.5, 0.7, 0.9, 1.0].map(|s| c.coverage(s)), [0, 1, 2, 2, 3, 4]);
        assert_eq!((counts(&[0; 4], 0).coverage(0.9), counts(&[0; 4], 0).load()), (0, vec![0.0; 4]));
    }

    #[test]
    fn counts_of_any_size_have_their_share() {
        let c = counts(&[u64::MAX, 0, u64::MAX, 0], 0);
        assert_eq!((c.load(), [0.5, 1.0].map(|s| c.coverage(s))), (vec![2.0, 0.0, 2.0, 0.0], [1, 2]));
        assert!((c.effective() - 2.0).abs() < 1e-9 && line(&[c]).is_some());
    }

    #[test]
    fn an_expert_is_silent_only_after_enough_rows() {
        assert_eq!((counts(&[1, 0, 0], SILENT_ROWS - 1).silent(), counts(&[1, 0, 0], SILENT_ROWS).silent()), (None, Some(2)));
    }

    #[test]
    fn the_line_sums_up_all_blocks() {
        let blocks = [counts(&[5; 8], SILENT_ROWS), counts(&[5, 5, 0, 0, 0, 0, 0, 0], SILENT_ROWS), counts(&[1; 6], 100)];
        let l = line(&blocks).unwrap();
        assert!((l.effective_min - 2.0).abs() < 1e-9 && (l.effective_median - 6.0).abs() < 1e-9);
        assert_eq!((l.distinct_per_step.round(), l.silent), (22.0, 6));
        assert_eq!((line(&[]), line(&[Counts::default()])), (None, None));
    }

    #[test]
    fn the_answer_has_the_counts_as_little_endian_words() {
        let v: Value = serde_json::from_str(&json("decode", Some(60), &[3, 4], &[counts(&[1, 258], 9), counts(&[0, u64::MAX], 9)])).unwrap();
        let want = json!({"schema": 1, "phase": "decode", "window_s": 60, "blocks": [3, 4], "experts": 2, "rows": [9, 9], "launches": [10, 10],
            "distinct": [222, 222], "counts_b64": "AQAAAAIBAAAAAAAA/////w=="});
        assert_eq!(v, want);
    }
}

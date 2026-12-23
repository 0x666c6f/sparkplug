//! What a run wrote down about its drafts and its routes, and what that decides: the censuses E-M3 and
//! E-M4 of ADR-012 (docs/V2_SPEC_TREE.md §7.8).
//!
//! - [`Census`] adds up what was seen: records of windows, one JSON object each, or the counters of a
//!   server, sparkplug's or a vLLM that runs the same model with the same MTP drafter.
//! - [`Verdict`] says whether windows that branch beat the best chain, at what main has timed a row at.
//! - [`AtCopies`] tells how much more often the MTP drafter is right where the text copies itself, from
//!   the log of a server and the texts it wrote meanwhile.
//!
//! It is for tools: it allocates.
use crate::json::Json;
use crate::offer::MAX_WINDOW_DRAFTS;
use crate::projection::StepModel;
use crate::SpecError;

mod copies;
mod costs;
pub use copies::{AtCopies, Interval, Output};
pub use costs::BatchCosts;

/// The candidates of the drafter that a census tells apart.
pub const RANKS: usize = 8;
const WINDOW_ROWS: usize = MAX_WINDOW_DRAFTS + 1;

/// A sum, and the number of things it is over. Of things that are so or not it is how many are.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Mean {
    pub sum: f64,
    pub of: f64,
}

impl Mean {
    fn add(&mut self, sum: f64, of: f64) {
        (self.sum, self.of) = (self.sum + sum, self.of + of);
    }

    /// `None` of nothing.
    pub fn get(&self) -> Option<f64> {
        (self.of > 0.0).then(|| self.sum / self.of)
    }

    /// The standard error of a share.
    pub fn error(&self) -> f64 {
        self.get().map_or(f64::INFINITY, |p| (p * (1.0 - p) / self.of).sqrt())
    }
}

/// Of every position, how often each candidate of the drafter is the token there, where all the drafts
/// before it are right.
pub type Given = [[f64; RANKS]; MAX_WINDOW_DRAFTS];

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Census {
    /// By position in the window: of the drafts behind right ones, those that were right.
    pub right: [Mean; MAX_WINDOW_DRAFTS],
    /// `ranked[p][r]`: of the tokens at position `p`, those that were candidate `r + 1` of the drafter.
    pub ranked: [[Mean; RANKS]; MAX_WINDOW_DRAFTS],
    /// Experts that a row reads of a block.
    pub routes: Mean,
    /// `distinct[m]`: experts that the first `m + 1` rows of a window read of a block together.
    pub distinct: [Mean; WINDOW_ROWS],
    /// Of the experts of a sibling, those that the chain of its window reads as well.
    pub shared: Mean,
}

impl Census {
    /// Adds a record. A window of drafts is `{"ranks": [1, 1, 3]}`: of every position up to the first
    /// draft that was wrong, which candidate of the drafter the token was, 1 for the draft itself and 0
    /// for none of its first 8. The routes of a window in one block are `{"chain": [[3, 17], [3, 40]],
    /// "siblings": [[3, 9]]}`: the experts of row 0 and of the drafts behind it, and those of rows that
    /// hold another candidate for the position of one of them. Other members are ignored.
    pub fn record(&mut self, r: &Json) -> Result<(), SpecError> {
        let number = |v: &Json| v.number().filter(|n| (0.0..=f64::from(u32::MAX)).contains(n) && n.fract() == 0.0).map(|n| n as u32);
        let numbers = |v: &Json| -> Option<Vec<u32>> { v.array()?.iter().map(number).collect() };
        if let Some(ranks) = r.get("ranks") {
            let ranks = numbers(ranks).filter(|r| r.len() <= MAX_WINDOW_DRAFTS && r.iter().all(|&r| r as usize <= RANKS));
            let ranks = ranks.ok_or(SpecError::Config("ranks: up to 7 numbers of 0 to 8"))?;
            if ranks.iter().rev().skip(1).any(|&r| r != 1) {
                return Err(SpecError::Config("ranks: nothing is known behind a draft that was wrong"));
            }
            for (p, &rank) in ranks.iter().enumerate() {
                self.right[p].add(f64::from(rank == 1), 1.0);
                (1..).zip(&mut self.ranked[p]).for_each(|(r, m)| m.add(f64::from(rank == r), 1.0));
            }
            return Ok(());
        }
        let rows = |name| r.get(name).map_or(Some(vec![]), |rows| rows.array()?.iter().map(numbers).collect::<Option<Vec<_>>>());
        let (Some(chain), Some(siblings)) = (rows("chain"), rows("siblings")) else {
            return Err(SpecError::Config("chain, siblings: a list of experts for each row"));
        };
        if chain.is_empty() || chain.len() > WINDOW_ROWS {
            return Err(SpecError::Config("a record: ranks, or the routes of a chain of 1 to 8 rows"));
        }
        let mut seen: Vec<u32> = vec![];
        for (row, distinct) in chain.iter().zip(&mut self.distinct) {
            self.routes.add(row.len() as f64, 1.0);
            seen.extend(row);
            seen.sort_unstable();
            seen.dedup();
            distinct.add(seen.len() as f64, 1.0);
        }
        for s in &siblings {
            self.shared.add(s.iter().filter(|e| seen.binary_search(e).is_ok()).count() as f64, s.len() as f64);
        }
        Ok(())
    }

    /// Adds what a server counted of its windows between two readings of its `/metrics`: sparkplug, or a
    /// vLLM, whose windows all have as many drafts. sparkplug's have one draft in a large batch and two in
    /// a small one. It counts the windows with a draft at a position, and not how many of them were right
    /// before it. That is taken to be the share that all windows were right, and at least as many as were
    /// right at the position itself: an engine that goes by the confidence of its drafter has a second draft
    /// where the first is likely right.
    ///
    /// Counters only grow. Where one of a server is less than it was, the server was started again, and what
    /// it says is what it has counted since.
    pub fn counted(&mut self, before: &str, after: &str) {
        // The windows of a server, by the position of a draft if it counts them so, and those that were right.
        let servers = [
            ("vllm:spec_decode_num_drafts_total", false, "vllm:spec_decode_num_accepted_tokens_per_pos_total"),
            ("sparkplug_mtp_drafted_total", true, "sparkplug_mtp_accepted_total"),
        ];
        for (drafts, by_position, accepted) in servers {
            let read = |text: &str| -> [[Option<f64>; 2]; MAX_WINDOW_DRAFTS] {
                std::array::from_fn(|p| {
                    let at = format!("position=\"{p}\"");
                    [metric(text, drafts, if by_position { &at } else { "" }), metric(text, accepted, &at)]
                })
            };
            let (was, is) = (read(before), read(after));
            let anew = was.iter().flatten().zip(is.iter().flatten()).any(|(was, is)| is.unwrap_or(0.0) < was.unwrap_or(0.0));
            // The windows with a draft at the position before, and those of them that were right there.
            let (mut had, mut held) = (1.0, 1.0);
            for (right, (was, is)) in self.right.iter_mut().zip(was.iter().zip(&is)) {
                let since = |i: usize| Some(is[i]? - was[i].filter(|_| !anew).unwrap_or(0.0));
                let (Some(drafted), Some(accepted)) = (since(0).filter(|n| *n > 0.0), since(1)) else { break };
                right.add(accepted, (held * drafted / had).max(accepted));
                (had, held) = (drafted, accepted);
            }
        }
    }

    /// Adds what the router metrics of a reading say, when every call of a block was one window of
    /// `rows` rows, 1 to 8: of a lone stream.
    pub fn routed(&mut self, metrics: &str, rows: usize) -> Result<(), SpecError> {
        let of_rows = rows.checked_sub(1).and_then(|row| self.distinct.get_mut(row)).ok_or(SpecError::Config("rows: a window has 1 to 8"))?;
        let gauge = |name| metric(metrics, name, "").filter(|v| *v > 0.0);
        if let (Some(routes), Some(distinct)) = (gauge("vllm:moe_active_k"), gauge("vllm:moe_distinct_experts_per_step")) {
            self.routes.add(routes, 1.0);
            of_rows.add(distinct, 1.0);
        }
        Ok(())
    }

    /// The experts that `rows` rows would read of a block if they were drawn as the occupancy model of
    /// the step model draws them, each row as many as here.
    pub fn expected_distinct(&self, rows: usize) -> Option<f64> {
        let pool = StepModel::REFERENCE.shape.expert_pool;
        Some(pool * (1.0 - (-self.routes.get()? * rows as f64 / pool).exp()))
    }

    /// The rates of the candidates. Where only the drafts themselves were counted, the others are taken
    /// to be never right; and so is everything behind the last position that was seen.
    pub fn given(&self) -> Given {
        let mut given = [[0.0; RANKS]; MAX_WINDOW_DRAFTS];
        for (p, given) in given.iter_mut().enumerate() {
            given[0] = self.right[p].get().unwrap_or(0.0);
            given.iter_mut().zip(&self.ranked[p]).skip(1).for_each(|(g, m)| *g = m.get().unwrap_or(0.0));
        }
        given
    }
}

/// The value of a metric in a Prometheus text, over all its series that have `label`. One whose value is no
/// number, or none that a thing counted or an average can have, says nothing.
fn metric(text: &str, name: &str, label: &str) -> Option<f64> {
    let value = |l: &str| {
        // `name{labels} value`, and maybe the time of the sample. A longer name is another metric.
        let sample = l.strip_prefix(name).filter(|s| s.starts_with(['{', ' ', '\t']))?;
        let (labels, numbers) = sample.split_at(sample.rfind('}').map_or(0, |end| end + 1));
        let value = numbers.split_whitespace().next()?.parse::<f64>().ok()?;
        (labels.contains(label) && (0.0..f64::INFINITY).contains(&value)).then_some(value)
    };
    let mut values = text.lines().filter_map(value).peekable();
    values.peek()?;
    Some(values.sum())
}

/// The row of a sibling, a candidate that is not the first of its position, in a program of `streams`
/// windows, in ms `[ESTIMATE]`: what `costs` has for the third row of every window, with the experts it
/// reads and no other row of its program does for those that such a row is expected to add, and a jump,
/// because it starts from another GDP state than the one the row before it left. `shared`: how many of
/// its experts others read. From 11 streams on one launch does not serve the third row of every window: then it is
/// the price of the last rows that it does serve, without a second pass over the weights. No row takes less than no
/// time, even where `costs` has more for an expert than for the row that reads it.
pub fn sibling_ms(shared: f64, streams: usize, costs: &BatchCosts) -> f64 {
    let streams = BatchCosts::sharing(streams);
    let (each, model) = (streams as f64, &StepModel::REFERENCE);
    let rows = (3 * streams).min(BatchCosts::ROWS_PER_LAUNCH as usize);
    let row = (costs.rows_ms[rows] - costs.rows_ms[rows - streams]) / each;
    let expected = (model.distinct_experts(rows as f64) - model.distinct_experts((rows - streams) as f64)) / each;
    (row + costs.expert_ms * ((1.0 - shared) * model.shape.active_routes - expected) + costs.alone().jump_ms).max(0.0)
}

/// The best window of its kind for each of some streams that all draft alike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Best {
    /// Its drafts, and those of them that are siblings.
    pub drafts: usize,
    pub siblings: usize,
    /// The tokens it is expected to emit, and its part of the step's time.
    pub tokens: f64,
    pub ms: f64,
}

impl Best {
    /// Tokens per ms.
    pub fn rate(&self) -> f64 {
        self.tokens / self.ms
    }
}

/// What the parts of a window cost each of the streams of a program, in ms.
struct Prices {
    /// Row 0 and what every step has, the MTP drafter's first draft included.
    first: f64,
    /// `chain[p]`: the row of the first candidate of position `p`.
    chain: [f64; MAX_WINDOW_DRAFTS],
    sibling: f64,
    /// Another draft of the MTP drafter: all the candidates of one position below one node.
    draft: f64,
    /// The cheapest row there is.
    least: f64,
}

impl Prices {
    fn new(shared: f64, streams: usize, costs: &BatchCosts) -> Self {
        let streams = BatchCosts::sharing(streams);
        let sibling = sibling_ms(shared, streams, costs);
        let row_ms = |drafts: usize| (costs.rows_ms[streams * (1 + drafts)] - costs.rows_ms[streams * drafts]) / streams as f64;
        let chain: [f64; MAX_WINDOW_DRAFTS] = std::array::from_fn(|p| row_ms(p + 1));
        let least = chain.iter().fold(sibling, |least, &ms| least.min(ms));
        let each = streams as f64;
        Prices { first: costs.program_ms(streams, streams, Some(1)) / each, chain, sibling, draft: costs.draft_ms[streams] / each, least }
    }

    /// Adds to `into` what pays at position `at`, below a node that holds with probability `path`, and
    /// behind it, where a ms is worth `rate` tokens and a position has its first `ranks` candidates to
    /// give. Returns what that is worth.
    fn grow(&self, given: &Given, ranks: usize, at: usize, path: f64, rate: f64, into: &mut Best) -> f64 {
        let Some(given_here) = given.get(at) else { return 0.0 };
        let draft = if at > 0 { self.draft } else { 0.0 };
        let (mut with, mut worth) = (Best { ms: into.ms + draft, ..*into }, -rate * draft);
        for (rank, g) in given_here[..ranks].iter().enumerate() {
            let (path, ms) = (path * g, if rank == 0 { self.chain[at] } else { self.sibling });
            // Nothing below it holds more often.
            if path <= rate * self.least {
                continue;
            }
            let mut node = Best { drafts: with.drafts + 1, siblings: with.siblings + usize::from(rank > 0), tokens: with.tokens + path, ms: with.ms + ms };
            let all = path - rate * ms + self.grow(given, ranks, at + 1, path, rate, &mut node);
            if all > 0.0 {
                (with, worth) = (node, worth + all);
            }
        }
        if worth <= 0.0 {
            return 0.0;
        }
        *into = with;
        worth
    }

    fn best(&self, given: &Given, ranks: usize) -> Best {
        let alone = Best { drafts: 0, siblings: 0, tokens: 1.0, ms: self.first };
        let mut best = alone;
        // What is best at the rate of one window has a higher one, until none has. No rate is higher than NaN, so
        // costs that are no numbers end this, too.
        loop {
            let mut next = alone;
            self.grow(given, ranks, 0, 1.0, best.rate(), &mut next);
            if next.rate() - best.rate() > 1e-9 * best.rate().abs() {
                best = next;
            } else {
                return best;
            }
        }
    }
}

/// Windows that branch against chains `[ESTIMATE]`: the best of each.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    pub chain: Best,
    pub tree: Best,
}

impl Verdict {
    /// The tokens per second that trees have to gain on chains to be built: ADR-012 closes a lever that
    /// is worth less than 3 %.
    pub const GO: f64 = 0.03;

    /// Of a drafter whose candidates are right as `given` says, for each of `streams` streams that share
    /// a program, a sibling at the price of [`sibling_ms`]. A tree of more rows than one launch serves is
    /// not charged the second pass, which can only speak for it. More than 16 streams run in several programs,
    /// and are priced as those of a full one.
    pub fn of(given: &Given, shared: f64, streams: usize, costs: &BatchCosts) -> Verdict {
        let prices = Prices::new(shared, streams, costs);
        Verdict { chain: prices.best(given, 1), tree: prices.best(given, RANKS) }
    }

    /// The chain of `drafts` drafts, at most the 7 that a window has room for, whether they pay or not.
    pub fn chain(given: &Given, drafts: usize, streams: usize, costs: &BatchCosts) -> Best {
        let (drafts, streams) = (drafts.min(MAX_WINDOW_DRAFTS), BatchCosts::sharing(streams));
        let mut path = 1.0;
        let tokens = given[..drafts].iter().fold(1.0, |tokens, g| {
            path *= g[0];
            tokens + path
        });
        let ms = costs.program_ms(streams * (1 + drafts), streams, Some(drafts)) / streams as f64;
        Best { drafts, siblings: 0, tokens, ms }
    }

    /// What the best tree has more tokens per second than the best chain: nothing where that is a chain.
    pub fn gain(&self) -> f64 {
        self.tree.rate() / self.chain.rate() - 1.0
    }

    pub fn go(&self) -> bool {
        self.gain() >= Self::GO
    }

    /// The least share of its wrong drafts that the drafter's second candidate has to make up for, the
    /// same at every position, for trees to gain more than `gain`; `None` if they do not when it makes up
    /// for all of them. `right`: how often its first candidate is right, by position.
    pub fn least_caught(right: &[f64], shared: f64, streams: usize, costs: &BatchCosts, gain: f64) -> Option<f64> {
        let gains = |caught: f64| {
            let mut given: Given = [[0.0; RANKS]; MAX_WINDOW_DRAFTS];
            right.iter().zip(&mut given).for_each(|(r, g)| (g[0], g[1]) = (*r, caught * (1.0 - r)));
            Verdict::of(&given, shared, streams, costs).gain() > gain
        };
        (1..=1_000).map(|c| f64::from(c) / 1e3).find(|&c| gains(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    fn census(records: &[&str]) -> Census {
        let mut c = Census::default();
        records.iter().for_each(|r| c.record(&Json::parse(r).unwrap()).unwrap());
        c
    }

    #[test]
    fn a_census_adds_up_its_records() {
        let c = census(&[
            r#"{"ranks": [1, 1, 3]}"#,
            r#"{"ranks": [1, 2], "slot": 4}"#,
            r#"{"ranks": [0]}"#,
            r#"{"ranks": []}"#,
            r#"{"block": 3, "chain": [[1, 2], [4, 3, 2]], "siblings": [[4, 9]]}"#,
            r#"{"block": 4, "chain": [[7, 7, 5]]}"#,
        ]);
        let mean = |sum, of| Mean { sum, of };
        assert_eq!(c.right[..4], [mean(2.0, 3.0), mean(1.0, 2.0), mean(0.0, 1.0), Mean::default()]);
        let given = c.given();
        assert_eq!(given[0][..2], [2.0 / 3.0, 0.0]);
        assert_eq!(given[1][..3], [0.5, 0.5, 0.0]);
        assert_eq!((given[2][..4].to_vec(), given[3]), (vec![0.0, 0.0, 1.0, 0.0], [0.0; RANKS]));
        assert_eq!((c.routes, c.shared), (mean(8.0, 3.0), mean(1.0, 2.0)));
        assert_eq!(c.distinct[..3], [mean(4.0, 2.0), mean(4.0, 1.0), Mean::default()]);
        assert!((c.expected_distinct(2).unwrap() - 92.0 * (1.0 - (-16.0f64 / 3.0 / 92.0).exp())).abs() < 1e-12);
        assert!((mean(1.0, 4.0).error() - 0.1875f64.sqrt() / 2.0).abs() < 1e-12 && Mean::default().error() == f64::INFINITY);
        assert_eq!((Census::default().expected_distinct(3), Census::default().given()), (None, [[0.0; RANKS]; MAX_WINDOW_DRAFTS]));

        for bad in [
            r#"{"ranks": [2, 1]}"#,
            r#"{"ranks": [9]}"#,
            r#"{"ranks": [1.5]}"#,
            r#"{"ranks": [-1]}"#,
            r#"{"ranks": 3}"#,
            r#"{"ranks": [1, 1, 1, 1, 1, 1, 1, 1]}"#,
            r#"{"chain": []}"#,
            r#"{"chain": [[1], 2]}"#,
            r#"{"chain": [[4294967296]]}"#,
            r#"{"chain": [[1]], "siblings": 4}"#,
            r#"{"chain": [[1], [1], [1], [1], [1], [1], [1], [1], [1]]}"#,
            r#"{"siblings": [[1]]}"#,
            "{}",
            "[1]",
        ] {
            let mut same = c.clone();
            assert!(same.record(&Json::parse(bad).unwrap()).is_err() && same == c, "{bad}");
        }
    }

    #[test]
    fn the_counters_of_a_server_are_read_as_what_they_grew_by() {
        let metrics = |drafts: u32, first: u32, second: u32| {
            format!(
                "# HELP vllm:moe_active_k Mean active routes per token.\nvllm:moe_active_k 8.5\nvllm:moe_active_k_max 40.0\n\
                 vllm:moe_distinct_experts_per_step 19.0\n\
                 vllm:spec_decode_num_drafts_total{{engine=\"0\",model_name=\"m\"}} {drafts}.0\n\
                 vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine=\"0\",position=\"0\"}} {first}.0\n\
                 vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine=\"0\",position=\"1\"}} {second}.0\n"
            )
        };
        let mut c = Census::default();
        c.counted(&metrics(100, 60, 30), &metrics(300, 200, 100));
        assert_eq!(c.right[..3], [Mean { sum: 140.0, of: 200.0 }, Mean { sum: 70.0, of: 140.0 }, Mean::default()]);
        // A second server adds to it, from its start.
        c.counted("", &metrics(100, 60, 30));
        assert_eq!(c.right[..2], [Mean { sum: 200.0, of: 300.0 }, Mean { sum: 100.0, of: 200.0 }]);
        c.routed(&metrics(0, 0, 0), 3).unwrap();
        assert_eq!((c.routes.get(), c.distinct[2].get(), c.distinct[1].get()), (Some(8.5), Some(19.0), None));
        assert!((c.expected_distinct(3).unwrap() - 22.27).abs() < 0.01);
        // sparkplug's windows have one draft or two: 100 of the 400 have a second one, and 70 of those are taken
        // to have been right before it, as 280 of all are.
        let mut s = Census::default();
        s.counted(&own([50, 50], [30, 20]), &own([450, 150], [310, 70]));
        assert_eq!(s.right[..3], [Mean { sum: 280.0, of: 400.0 }, Mean { sum: 50.0, of: 70.0 }, Mean::default()]);
        // What was not counted changes nothing.
        let same = c.clone();
        c.counted("", "");
        c.counted(&own([7, 7], [5, 3]), &own([7, 7], [5, 3]));
        c.routed("vllm:moe_active_k 0.0\nvllm:moe_distinct_experts_per_step 0.0\n", 3).unwrap();
        // Nor does a window of no size.
        assert!([0, 9, usize::MAX].iter().all(|&rows| c.routed(&metrics(0, 0, 0), rows).is_err()));
        assert_eq!(c, same);
    }

    /// What sparkplug counts of its windows, by the position of the draft.
    fn own(drafted: [u32; 2], accepted: [u32; 2]) -> String {
        let of = |name: &str, n: [u32; 2]| format!("sparkplug_{name}_total{{position=\"0\"}} {}\nsparkplug_{name}_total{{position=\"1\"}} {}\n", n[0], n[1]);
        of("mtp_drafted", drafted) + &of("mtp_accepted", accepted)
    }

    /// An engine that goes by the confidence of its drafter has a second draft where the first is likely right.
    /// By the share of all windows whose first draft was right there would be fewer than were right in the end.
    #[test]
    fn no_draft_was_right_more_often_than_it_was_there() {
        let mut c = Census::default();
        c.counted("", &own([1_000, 100], [500, 80]));
        assert_eq!(c.right[..2], [Mean { sum: 500.0, of: 1_000.0 }, Mean { sum: 80.0, of: 80.0 }]);
        assert_eq!((c.given()[1][0], c.right[1].error()), (1.0, 0.0));
    }

    /// What a server counted before it was started again is in no counter, not even in one that has passed its
    /// old value since. A server beside it has nothing to do with that.
    #[test]
    fn a_server_that_was_started_again_is_counted_from_its_start() {
        let vllm = |n: u32| {
            let accepted = "vllm:spec_decode_num_accepted_tokens_per_pos_total";
            format!("vllm:spec_decode_num_drafts_total {n}\n{accepted}{{position=\"0\"}} {n}\n{accepted}{{position=\"1\"}} 0\n")
        };
        for (before, after) in [
            // Every counter fell; all but one have passed their old values since.
            (own([900, 700], [500, 300]), own([400, 100], [280, 35])),
            (own([390, 90], [290, 30]), own([400, 100], [280, 35])),
        ] {
            let mut c = Census::default();
            c.counted(&(before + &vllm(10)), &(after + &vllm(11)));
            let right = |sum, of| Mean { sum, of };
            assert_eq!(c.right[..3], [right(280.0 + 1.0, 400.0 + 1.0), right(35.0, 70.0 + 1.0), Mean::default()]);
        }
    }

    #[test]
    fn a_metric_is_read_as_a_server_can_write_it() {
        let read = |line: &str| metric(&format!("# HELP m_total 7\n{line}\n"), "m_total", "position=\"0\"");
        for line in [
            "m_total{position=\"0\"} 5",
            // The time of the sample, and whatever a label holds.
            "m_total{position=\"0\"} 5.0 1766480000123",
            "m_total{model=\"a} 7\",position=\"0\"}\t5e0 ",
        ] {
            assert_eq!(read(line), Some(5.0), "{line}");
        }
        for line in [
            "m_total{position=\"0\"} NaN",
            "m_total{position=\"0\"} +Inf",
            "m_total{position=\"0\"} -5",
            "m_total{position=\"0\"}",
            "m_total{position=\"1\"} 5",
            // Another metric, whatever it begins with.
            "m_total_created{position=\"0\"} 5",
        ] {
            assert_eq!(read(line), None, "{line}");
        }
        assert_eq!(metric("m\t1 1766480000123\nm{of=\"b\"} 4\nm NaN\nmm 8\n", "m", ""), Some(5.0), "over all its series");
    }

    /// Tokens, ms and rows of every window there is below a node, for a node that holds for sure.
    fn all(p: &Prices, given: &Given, ranks: usize, depth: usize, at: usize) -> Vec<(f64, f64, usize)> {
        let mut windows = vec![(0.0, 0.0, 0)];
        if at < depth {
            let below = all(p, given, ranks, depth, at + 1);
            for (rank, g) in given[at][..ranks].iter().enumerate() {
                let ms = if rank == 0 { p.chain[at] } else { p.sibling };
                let node = |w: &(f64, f64, usize)| below.iter().map(|b| (w.0 + g * (1.0 + b.0), w.1 + ms + b.1, w.2 + 1 + b.2)).collect::<Vec<_>>();
                let with: Vec<_> = windows.iter().flat_map(node).collect();
                windows.extend(with);
            }
            windows.iter_mut().filter(|w| at > 0 && w.2 > 0).for_each(|w| w.1 += p.draft);
        }
        windows
    }

    #[test]
    fn the_best_window_is_the_best_of_all_there_are() {
        let mut rng = SplitMix64(5);
        let (mut branched, mut chains) = (0, 0);
        for case in 0..60 {
            let mut given: Given = [[0.0; RANKS]; MAX_WINDOW_DRAFTS];
            for g in &mut given[..3] {
                g[0] = 0.2 + 0.7 * rng.unit();
                g[1] = (1.0 - g[0]) * rng.unit();
            }
            let costs = if case % 2 == 0 { BatchCosts::device() } else { BatchCosts::measured() };
            let (shared, streams) = (rng.unit(), [1, 2, 4, 8][case % 4]);
            let prices = Prices::new(shared, streams, &costs);
            let v = Verdict::of(&given, shared, streams, &costs);
            for (ranks, best) in [(1, v.chain), (2, v.tree)] {
                let windows = all(&prices, &given, ranks, 3, 0);
                assert_eq!(windows.len(), [4, 676][ranks - 1]);
                let rate = windows.iter().map(|w| (1.0 + w.0) / (prices.first + w.1)).fold(0.0, f64::max);
                assert!((best.rate() - rate).abs() < 1e-9, "case {case}, {ranks} ranks: {best:?}, not {rate}");
            }
            assert!(v.chain.siblings == 0 && v.gain() >= 0.0 && (v.gain() > 0.0) == (v.tree.siblings > 0), "{v:?}");
            branched += usize::from(v.tree.siblings > 0);
            chains += usize::from(v.tree == v.chain);
        }
        assert!(branched > 5 && chains > 5 && branched + chains == 60, "{branched}, {chains}");
    }

    #[test]
    fn a_chain_costs_here_what_its_program_does() {
        for costs in [BatchCosts::device(), BatchCosts::measured()] {
            for streams in [1, 3, 4, 8] {
                let given: Given = std::array::from_fn(|_| [0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                let v = Verdict::of(&given, 0.5, streams, &costs);
                let chains = [0, 1, 2, 3, 4, 5, 6, 7].map(|drafts| Verdict::chain(&given, drafts, streams, &costs));
                let best = chains.iter().max_by(|a, b| a.rate().total_cmp(&b.rate())).unwrap();
                assert!(best.drafts > 0 && best.drafts == v.chain.drafts, "{v:?}, not {best:?}");
                assert!((best.ms - v.chain.ms).abs() < 1e-9 && (best.tokens - v.chain.tokens).abs() < 1e-9, "{v:?}, not {best:?}");
                assert_eq!((v.tree, v.go()), (v.chain, false));
            }
        }
        // Main's row holds the experts such a row is expected to add: one that reads as many costs a jump more.
        let (costs, model) = (BatchCosts::device(), StepModel::REFERENCE);
        let expected = (model.distinct_experts(3.0) - model.distinct_experts(2.0)) / model.shape.active_routes;
        assert!((sibling_ms(1.0 - expected, 1, &costs) - 1.74 - costs.alone().jump_ms).abs() < 1e-9);
        assert!(sibling_ms(1.0, 8, &costs) > 1.5 && sibling_ms(0.0, 1, &costs) < 2.3);
    }

    /// The third rows of 11 windows and more are not of one launch any more. A second pass over the weights is a
    /// price of the program, and not of a sibling in it.
    #[test]
    fn a_sibling_costs_no_pass_over_the_weights() {
        for streams in 1..=16 {
            let [cheap, dear] = [10.0, 1_000.0].map(|pass_ms| sibling_ms(0.5, streams, &BatchCosts::line(pass_ms, 1.0)));
            assert!((cheap - dear).abs() < 1e-9 && cheap > 0.0, "{streams} streams: {cheap} and {dear}");
        }
    }

    /// Streams that no program holds, drafts that no window holds and costs that no program has.
    #[test]
    fn there_is_a_verdict_whatever_it_is_asked_for() {
        let given: Given = std::array::from_fn(|_| [0.7, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let (of, chain) = crate::within_a_minute(move || {
            let costs = BatchCosts::device();
            let of = [0, 1, 16, 17, usize::MAX].map(|streams| Verdict::of(&given, 0.5, streams, &costs));
            let chain = [(7, 1), (8, 0), (7, 16), (usize::MAX, 40)].map(|(drafts, streams)| Verdict::chain(&given, drafts, streams, &costs));
            for (pass_ms, row_ms) in [(f64::NAN, 1.0), (0.0, f64::NAN), (f64::INFINITY, 1.0), (-1e3, 0.0)] {
                for given in [given, [[0.0; RANKS]; MAX_WINDOW_DRAFTS]] {
                    assert!(!Verdict::of(&given, 0.5, 1, &BatchCosts::line(pass_ms, row_ms)).go(), "{pass_ms} ms and {row_ms}");
                }
            }
            // Of rows that cost next to nothing the best windows are full ones, and a chain is a tree, too.
            for row_ms in [0.0, 0.5, 1.0] {
                let v = Verdict::of(&given, 1.0, 1, &BatchCosts::line(10.0, row_ms));
                assert!(v.gain() >= 0.0 && v.chain.drafts > 2, "{row_ms} ms: {v:?}");
            }
            (of, chain)
        });
        assert_eq!((of[0], of[3], of[4]), (of[1], of[2], of[2]), "none is one, and more than 16 run in full programs");
        assert_eq!((chain[1], chain[3]), (chain[0], chain[2]), "a window has room for 7");
        assert!(of[1] != of[2] && chain[0] != chain[2]);
        let sibling = |streams| sibling_ms(0.5, streams, &BatchCosts::device());
        assert_eq!([0, 17, usize::MAX].map(sibling), [1, 16, 16].map(sibling));
    }

    #[test]
    fn a_tree_needs_a_second_candidate_that_is_often_right() {
        let right = [0.676, 0.596];
        for costs in [BatchCosts::device(), BatchCosts::measured()] {
            let least = |shared, streams, gain| Verdict::least_caught(&right, shared, streams, &costs, gain);
            let mut last = 1.0;
            for shared in [0.0, 0.5, 1.0] {
                let (even, go) = (least(shared, 1, 0.0).unwrap(), least(shared, 1, Verdict::GO).unwrap());
                assert!(even < go && go < last, "{shared}: {even}, {go}");
                last = go;
                // At the least share it goes, and just below it does not.
                let given =
                    |caught: f64| std::array::from_fn(|p| right.get(p).map_or([0.0; RANKS], |r| [*r, caught * (1.0 - r), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
                assert!(Verdict::of(&given(go), shared, 1, &costs).go() && !Verdict::of(&given(go - 0.002), shared, 1, &costs).go());
            }
            // In a step that others share a ms is worth more. From four streams on no second candidate makes
            // up for it, were it right wherever the first is wrong and every expert of its row read anyway.
            assert!(least(1.0, 2, 0.0) > least(1.0, 1, 0.0));
            assert_eq!([4, 5, 6, 8].map(|streams| least(1.0, streams, Verdict::GO)), [None; 4]);
            assert_eq!(least(1.0, 8, 0.0), None);
        }
    }
}

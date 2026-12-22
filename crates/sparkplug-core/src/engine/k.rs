//! The K of a step program: how many drafts its windows verify, and how many the drafter makes for
//! the next one (ADR-003).
//!
//! A draft takes a row in the window of its slot. The row emits a token if the draft and all before it
//! are right, and it makes the program take longer: time in which the streams would have had tokens
//! without it. So a row runs only if its draft is right more often than the row costs. The engine knows
//! both sides: what programs take, from steps timed on the device ([`StepCosts`]), and how often the
//! drafts for a request were right so far ([`Acceptance`]). A lone slot has a pass over the weights to
//! itself, and another row adds a tenth to its step; with eight slots in the program, a row in each of
//! them adds a third. For a text that the drafter is as good at as it is on average, that makes two
//! drafts a slot up to three slots, and one from four on.
//!
//! K decides how many tokens a step emits and never which: verification keeps a draft only where it is
//! the token sampled for its position.
use super::batch::{drafts_for_batch, drafts_for_rows};
use crate::arch::WindowLimits;
use crate::ids::TokenId;

/// Drafts of the longest window: `SpkStepCtl::window_ids` holds eight tokens.
pub const MAX_DRAFTS: usize = WindowLimits::MAX_ROWS as usize - 1;

/// How likely the first draft of a window is right, the first two are, and so on.
pub type Chances = [f32; MAX_DRAFTS];

/// Drafts a slot has a use for.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Drafts {
    pub most: u8,
    pub chances: Chances,
    /// The request has a K of its own, and these are what goes with it: it has them whatever they cost.
    pub fixed: bool,
}

impl Drafts {
    /// How many of the `k`-th drafts of `slots` are expected to be right: a slot that has fewer adds
    /// nothing to that and a row to the program.
    fn right(slots: &[Drafts], k: usize) -> f64 {
        slots.iter().filter(|d| d.most as usize >= k).map(|d| d.chances[k - 1] as f64).sum()
    }

    fn most(slots: &[Drafts], of: impl Fn(&Drafts) -> bool) -> usize {
        slots.iter().filter(|d| of(d)).map(|d| d.most).max().unwrap_or(0) as usize
    }
}

/// Who picks the K of a request that does not name one ([`GenerateRequest::k`]).
///
/// [`GenerateRequest::k`]: super::GenerateRequest::k
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KPolicy {
    /// Nobody: it is `default_k`, or 1 in a program over more than `full_k_batch` slots, as for a
    /// request that names it. The same requests run the same programs every time.
    Fixed,
    /// The engine, program by program: up to `default_k` drafts, as many as pay at these costs.
    Priced(StepCosts),
}

impl Default for KPolicy {
    fn default() -> Self {
        KPolicy::Priced(StepCosts::default())
    }
}

/// What a step program takes, in ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCosts {
    /// The pass over the weights, which all its rows share.
    pub pass_ms: f64,
    /// Every row, whichever slot it is of.
    pub row_ms: f64,
    /// Once, with more than one entry: a lone slot has a faster step of its own.
    pub batch_ms: f64,
    /// Every entry, besides its rows: its state and its index keys.
    pub entry_ms: f64,
    /// Every draft the drafter makes for the next step, for the first entry and for each further one.
    /// Where it only keeps its KV rows, that is charged as one draft, the most it can take.
    pub draft_ms: f64,
    pub draft_entry_ms: f64,
}

impl Default for StepCosts {
    /// A line through the steps of 1 to 8 slots at K = 0, 1 and 2 that ADR-003 timed on a GB10 with
    /// the stock artifact. It misses none by more than 4 %, and those of a lone slot at K = 3 to 7
    /// (docs/M2_NOTES.md §12), which it was not drawn through, by no more than 6 % `[ESTIMATE]`.
    fn default() -> Self {
        StepCosts { pass_ms: 11.4, row_ms: 1.74, batch_ms: 2.1, entry_ms: 0.1375, draft_ms: 0.85, draft_entry_ms: 0.11 }
    }
}

impl StepCosts {
    /// A program of `rows` rows over `entries` slots whose drafter makes `drafts` for each of them, or
    /// does not run.
    pub fn program_ms(&self, rows: usize, entries: usize, drafts: Option<usize>) -> f64 {
        let shared = if entries > 1 { self.batch_ms } else { 0.0 };
        let draft = self.draft_ms + entries.saturating_sub(1) as f64 * self.draft_entry_ms;
        self.pass_ms + shared + rows as f64 * self.row_ms + entries as f64 * self.entry_ms + drafts.map_or(0.0, |n| n.max(1) as f64 * draft)
    }

    /// How many drafts to make for each of `entries` slots, `most` at most, so that they emit the most
    /// tokens per ms if every step makes and verifies that many; and how many tokens per ms these are.
    /// `right(k)`: how many of their `k`-th drafts are expected to be right, all before them included.
    pub(super) fn cycle(&self, entries: usize, most: usize, right: impl Fn(usize) -> f64) -> (usize, f64) {
        let mut tokens = entries as f64;
        let mut best = (0, tokens / self.program_ms(entries, entries, Some(0)));
        for k in 1..=most {
            tokens += right(k);
            let rate = tokens / self.program_ms(entries * (1 + k), entries, Some(k));
            if rate > best.1 {
                best = (k, rate);
            }
        }
        best
    }

    /// How many of the drafts at hand to verify, `most` a slot at most: as many as are right more often
    /// than their rows cost, at `rate` tokens per ms. `right` is as in [`cycle`](Self::cycle).
    pub(super) fn depth(&self, entries: usize, most: usize, rate: f64, right: impl Fn(usize) -> f64) -> usize {
        let price = rate * entries as f64 * self.row_ms;
        // A later draft is never right more often than one before it.
        (1..=most).take_while(|&k| right(k) > price).count()
    }

    pub fn validate(&self) -> Result<(), String> {
        let StepCosts { pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms } = *self;
        let all = [pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms];
        if all.iter().all(|ms| ms.is_finite() && *ms >= 0.0) && pass_ms + row_ms > 0.0 {
            Ok(())
        } else {
            Err(format!("step costs in ms: none below 0, and a step takes some time: {self:?}"))
        }
    }
}

/// What the K of the programs of a round goes by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KRule {
    /// Where a slot has a K of its own: the most slots of a program that makes so many drafts for it
    /// (`EngineConfig::full_k_batch`).
    pub full: usize,
    /// Where the engine picks it: what a row has to be worth.
    pub costs: StepCosts,
    /// Step programs run so far.
    pub programs: u64,
}

impl KRule {
    /// One program in so many makes one draft more than pays. Nobody verifies that draft unless it
    /// turns out to be worth its row, but the next step shows whether it was right, and a text that has
    /// become easy to predict is noticed. A prime, and more than the programs of a round, so that every
    /// group of slots has its turn.
    pub(super) const PROBE_EVERY: u64 = 17;

    /// Whether the `i`-th program of the round makes that draft.
    pub(super) fn probes(&self, i: usize) -> bool {
        (self.programs + i as u64 + 1) % Self::PROBE_EVERY == 0
    }

    /// How many drafts the drafter makes for every slot of a program, and how many tokens per ms the
    /// slots are then expected to emit. `next`: what each has a use for in its next window. `probe`: one
    /// draft more than pays.
    pub(super) fn make(&self, next: &[Drafts], probe: bool) -> (u8, f64) {
        // What the program has no rows for is nothing to compare with either.
        let (n, rows) = (next.len(), drafts_for_rows(next.len()) as usize);
        let own = drafts_for_batch(Drafts::most(next, |d| d.fixed) as u8, n, self.full) as usize;
        let most = Drafts::most(next, |_| true).min(rows);
        let (best, rate) = self.costs.cycle(n, most, |k| Drafts::right(next, k));
        let picked = if next.iter().all(|d| d.fixed) { 0 } else { (best + probe as usize).min(most) };
        (own.min(rows).max(picked) as u8, rate)
    }

    /// How many drafts the windows of a program verify, at `rate` tokens per ms. `at_hand`: what each
    /// slot has.
    pub(super) fn verify(&self, at_hand: &[Drafts], rate: f64) -> u8 {
        let (n, rows) = (at_hand.len(), drafts_for_rows(at_hand.len()) as usize);
        let most = |of: fn(&Drafts) -> bool| Drafts::most(at_hand, of).min(rows);
        let picked = if at_hand.iter().all(|d| d.fixed) { 0 } else { self.costs.depth(n, most(|_| true), rate, |k| Drafts::right(at_hand, k)) };
        most(|d| d.fixed).max(picked) as u8
    }
}

/// How often a drafter is right on average: with the first draft of a window, and with a later one
/// behind drafts that were right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Average {
    pub first: f32,
    pub later: f32,
}

impl Average {
    /// The MTP drafter: 0.69 of the first drafts `[MEASURED: ADR-003]`, and 0.62 of the second ones
    /// behind them `[PUBLISHED]` — 0.54 on the prompts of ADR-003, and 0.64 on the c1 prompt of the
    /// decode suite.
    pub const MTP: Average = Average { first: 0.69, later: 0.62 };
    /// A host drafter that copies from the text and does not say how sure it is: the mean of the 17 kinds
    /// of text in docs/V2_LOOKUP_ACCEPTANCE.md §3.2 `[MEASURED-CPU-REPLAY]`, which are far apart (0.22 to
    /// 0.97 for the first draft).
    pub const COPY: Average = Average { first: 0.61, later: 0.73 };
    /// Text a constraint is certain of: right as far as the model cuts it into the same tokens
    /// `[ASSUMPTION]`.
    pub const FORCED: Average = Average { first: 0.9, later: 0.9 };
}

/// How often the drafts for a request are right, by their place in the window, as far as the ones
/// before them were. It starts from the drafter's average and follows the text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Acceptance {
    average: Average,
    /// For each place, the drafts that were right and all of them; the older, the less they count.
    right: [f32; MAX_DRAFTS],
    seen: [f32; MAX_DRAFTS],
}

impl Acceptance {
    /// What a draft still counts once the next one at its place is seen: half after 34.
    const MEMORY: f32 = 0.98;
    /// The drafts the average counts as much as.
    const PRIOR: f32 = 8.0;

    pub fn of(average: Average) -> Acceptance {
        Acceptance { average, right: [0.0; MAX_DRAFTS], seen: [0.0; MAX_DRAFTS] }
    }

    /// The drafts made for a window, and the tokens its step emitted, which are what the drafts should
    /// have been, whether a row verified them or not. The ones behind a wrong draft tell nothing.
    pub fn observe(&mut self, drafts: &[TokenId], emitted: &[TokenId]) {
        for (j, (draft, token)) in drafts.iter().zip(emitted).take(MAX_DRAFTS).enumerate() {
            let right = draft == token;
            self.right[j] = self.right[j] * Self::MEMORY + right as u8 as f32;
            self.seen[j] = self.seen[j] * Self::MEMORY + 1.0;
            if !right {
                return;
            }
        }
    }

    pub fn chances(&self) -> Chances {
        let odds = |p: f32| p / (1.0 - p);
        let Average { first, later } = self.average;
        let mut out = [0.0; MAX_DRAFTS];
        // `usual`: how often a draft at the place before is right on average, `rate` how often here.
        let (mut path, mut rate, mut usual) = (1.0, first, first);
        for (j, chance) in out.iter_mut().enumerate() {
            // A text whose drafts are right at one place more often than usual has them right at the next
            // more often, too, as long as nothing else is known of that one.
            let expected = if j == 0 { odds(first) } else { odds(later) * odds(rate) / odds(usual) };
            let expected = expected / (1.0 + expected);
            rate = (self.right[j] + Self::PRIOR * expected) / (self.seen[j] + Self::PRIOR);
            usual = if j == 0 { first } else { later };
            path *= rate;
            *chance = path;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COSTS: StepCosts = StepCosts { pass_ms: 11.4, row_ms: 1.74, batch_ms: 2.1, entry_ms: 0.1375, draft_ms: 0.85, draft_entry_ms: 0.11 };

    /// ADR-003's table: slots, K, and the ms of a step.
    const TIMED: [(usize, usize, f64); 14] = [
        (1, 2, 18.45),
        (2, 1, 22.4),
        (2, 2, 25.5),
        (3, 1, 26.2),
        (3, 2, 30.8),
        (4, 1, 28.9),
        (4, 2, 36.2),
        (5, 1, 33.3),
        (5, 2, 44.5),
        (6, 1, 37.4),
        (6, 2, 49.7),
        (8, 0, 28.25),
        (8, 1, 44.2),
        (8, 2, 59.1),
    ];

    #[test]
    fn the_default_costs_are_those_of_the_steps_timed_on_the_device() {
        assert_eq!((KPolicy::default(), StepCosts::default()), (KPolicy::Priced(COSTS), COSTS));
        for (slots, k, ms) in TIMED {
            let estimate = COSTS.program_ms(slots * (1 + k), slots, (k > 0).then_some(k));
            assert!((estimate / ms - 1.0).abs() < 0.04, "{slots} slots at K = {k}: {estimate:.2} ms for {ms}");
        }
        assert_eq!(COSTS.program_ms(8, 8, Some(0)), COSTS.program_ms(8, 8, Some(1)), "keeping the drafter's rows is charged as one draft");
    }

    /// docs/M2_NOTES.md §12, a lone slot on the c1 prompt: K, the ms between two steps, the tokens of a
    /// step, and tok/s.
    const TIMED_LONGER: [(usize, f64, f64, f64); 5] =
        [(2, 18.15, 2.12, 116.6), (3, 20.89, 2.41, 114.8), (4, 23.21, 2.60, 111.8), (5, 26.66, 2.63, 98.7), (7, 29.87, 2.66, 89.5)];

    #[test]
    fn the_costs_go_on_to_windows_of_eight_rows() {
        let step = |k: usize| COSTS.program_ms(1 + k, 1, Some(k));
        for (k, ms, _, _) in TIMED_LONGER {
            assert!((step(k) / ms - 1.0).abs() < 0.06, "K = {k}: {:.2} ms for {ms}", step(k));
        }
        // What a K brings against K = 2, as timed and by the costs: they pick the same.
        let (_, _, tokens, speed) = TIMED_LONGER[0];
        for (k, _, n, tok_s) in TIMED_LONGER {
            let (timed, priced) = (tok_s / speed, (n / step(k)) / (tokens / step(2)));
            assert!(timed <= 1.0 && priced <= 1.0 && (timed - priced).abs() < 0.04, "K = {k}: {priced:.3} for {timed:.3}");
        }
        let average = Acceptance::of(Average::MTP).chances();
        let best = |slots: usize| COSTS.cycle(slots, MAX_DRAFTS, |k| slots as f64 * average[k - 1] as f64).0;
        assert_eq!([1, 2, 3, 4, 5, 6, 8].map(best), [2, 2, 2, 1, 1, 1, 1], "a third draft of the MTP drafter pays nowhere");
        // One that is nearly always right pays to the end of the window.
        assert_eq!([1, 2, 3].map(|n| COSTS.cycle(n, MAX_DRAFTS, |k| n as f64 * 0.97f64.powi(k as i32)).0), [7, 7, 7]);
    }

    /// The drafts made for each of `slots` slots, and the ones verified if they are all at hand.
    fn picked(slots: usize, chances: Chances) -> (usize, usize) {
        let right = |k: usize| slots as f64 * chances[k - 1] as f64;
        let (make, rate) = COSTS.cycle(slots, 2, right);
        (make, COSTS.depth(slots, make, rate, right))
    }

    #[test]
    fn at_the_drafters_average_the_second_draft_pays_up_to_three_slots() {
        let average = Acceptance::of(Average::MTP).chances();
        assert!((average[0] - 0.69).abs() < 1e-6 && (average[1] - 0.69 * 0.62).abs() < 1e-6, "{average:?}");
        // As ADR-003 measured it.
        assert_eq!([1, 2, 3, 4, 5, 6, 8].map(|n| picked(n, average)), [(2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1)]);
    }

    #[test]
    fn a_row_runs_only_if_its_draft_is_right_more_often_than_it_costs() {
        let at = |first: f32, second: f32| {
            let mut c = [0.0; MAX_DRAFTS];
            (c[0], c[1]) = (first, first * second);
            c
        };
        // Eight slots: a first draft pays from 0.46 on, whatever the second one is like.
        assert_eq!([0.10, 0.45, 0.47, 0.69].map(|p| picked(8, at(p, 0.5)).0), [0, 0, 1, 1]);
        // The second one at 0.69 before it: from 0.87 on. A few percent above what ADR-003 says.
        assert_eq!([0.62, 0.85, 0.88, 0.95].map(|p| picked(8, at(0.69, p))), [(1, 1), (1, 1), (2, 2), (2, 2)]);
        // A lone slot's step costs so much without them that nearly every draft pays.
        assert_eq!([(0.10, 0.5), (0.15, 0.1), (0.5, 0.3), (0.5, 0.6)].map(|(a, b)| picked(1, at(a, b)).0), [0, 1, 1, 2]);
        // No drafts at hand, or none that could be used.
        assert_eq!((COSTS.depth(8, 0, 0.3, |_| 8.0), COSTS.cycle(8, 0, |_| 8.0).0), (0, 0));
        // Where rows cost nothing, everything runs; where nothing else does, no draft that may be wrong.
        let free = StepCosts { row_ms: 0.0, draft_ms: 0.0, draft_entry_ms: 0.0, ..COSTS };
        assert_eq!(free.cycle(8, 2, |_| 0.1), (2, 8.2 / free.program_ms(0, 8, None)));
        let dear = StepCosts { row_ms: 1.0, pass_ms: 0.0, batch_ms: 0.0, entry_ms: 0.0, draft_ms: 0.0, draft_entry_ms: 0.0 };
        assert_eq!((dear.cycle(8, 2, |_| 7.9).0, dear.depth(8, 2, 1.0, |_| 7.9)), (0, 0));
    }

    #[test]
    fn costs_are_validated() {
        let bad = |f: fn(&mut StepCosts)| {
            let mut c = COSTS;
            f(&mut c);
            c.validate().is_err()
        };
        assert!(COSTS.validate().is_ok());
        assert!(bad(|c| c.row_ms = -0.1) && bad(|c| c.draft_ms = f64::NAN) && bad(|c| c.pass_ms = f64::INFINITY));
        assert!(bad(|c| (c.pass_ms, c.row_ms) = (0.0, 0.0)), "a step that takes no time");
        assert!(!bad(|c| (c.batch_ms, c.entry_ms, c.draft_ms, c.draft_entry_ms) = (0.0, 0.0, 0.0, 0.0)));
    }

    #[test]
    fn acceptance_follows_the_text() {
        let mut a = Acceptance::of(Average::MTP);
        let start = a.chances();
        // 100 windows with both drafts right.
        (0..100).for_each(|_| a.observe(&[5, 6], &[5, 6, 7]));
        let sure = a.chances();
        assert!(sure[0] > 0.9 && sure[1] > 0.85, "{sure:?}");
        // Then the second one is always wrong, the first one stays right.
        (0..100).for_each(|_| a.observe(&[5, 6], &[5, 9]));
        let c = a.chances();
        assert!(c[0] > 0.9 && c[1] < 0.25, "{c:?}");
        // Then every one is wrong: not worth a row for a lone slot either, whose step costs the most.
        (0..200).for_each(|_| a.observe(&[5, 6], &[8]));
        let c = a.chances();
        assert!(c[0] < 0.12 && c[1] < c[0], "{c:?}");
        assert_eq!(picked(1, c).0, 0);
        // A chance never rises along the window, and none is 0 or 1.
        for c in [start, sure, c] {
            assert!(c.windows(2).all(|w| w[1] < w[0]) && c[0] < 1.0 && c[MAX_DRAFTS - 1] > 0.0, "{c:?}");
        }
    }

    #[test]
    fn what_the_first_drafts_are_like_says_something_about_the_second() {
        let second = |right: u32, wrong: u32| {
            let mut a = Acceptance::of(Average::MTP);
            (0..right).for_each(|_| a.observe(&[5], &[5, 6]));
            (0..wrong).for_each(|_| a.observe(&[5], &[8]));
            let c = a.chances();
            c[1] / c[0]
        };
        assert!((second(0, 0) - 0.62).abs() < 1e-6);
        assert!(second(20, 0) > 0.8 && second(0, 20) < 0.2, "{} {}", second(20, 0), second(0, 20));
    }

    #[test]
    fn a_draft_nobody_verified_is_seen_and_one_behind_a_wrong_one_is_not() {
        let of = |drafts: &[TokenId], emitted: &[TokenId]| {
            let mut a = Acceptance::of(Average::MTP);
            a.observe(drafts, emitted);
            (a.right, a.seen)
        };
        let places = |n: usize| std::array::from_fn(|j| (j < n) as u8 as f32);
        // A window of one row emits one token: it tells of the first draft. One of two rows whose
        // draft was right emits two, and tells of the second.
        assert_eq!(of(&[5, 6], &[5]), (places(1), places(1)));
        assert_eq!(of(&[5, 6], &[5, 6]), (places(2), places(2)));
        assert_eq!(of(&[5, 6], &[5, 7]), (places(1), places(2)));
        assert_eq!(of(&[5, 6], &[4]), (places(0), places(1)));
        assert_eq!(of(&[], &[4]), (places(0), places(0)));
    }

    /// Eight slots have two drafts each at most, for which a program has rows: that is what a row is
    /// measured against, and not the seven they would have if they could.
    #[test]
    fn a_row_is_measured_against_programs_that_can_run() {
        let rule = KRule { full: 3, costs: COSTS, programs: 0 };
        let of = |most, chances| [Drafts { most, chances, fixed: false }; 8];
        let sure = of(7, [0.99; MAX_DRAFTS]);
        let (make, rate) = rule.make(&sure, false);
        assert_eq!((make, rule.make(&sure, true).0), (2, 2));
        let reachable = 8.0 * (1.0 + 2.0 * 0.99) / COSTS.program_ms(24, 8, Some(2));
        assert!((rate - reachable).abs() < 1e-6, "{rate} tokens per ms for {reachable}");
        assert_eq!(rule.verify(&sure, rate), 2);
        // Drafts at hand that pay at that rate, and would not at the other one.
        let (_, unreachable) = COSTS.cycle(8, 7, |_| 8.0 * 0.99);
        let between = (0.5 * (rate + unreachable) * COSTS.row_ms) as f32;
        let fair = of(2, [between; MAX_DRAFTS]);
        assert_eq!((rule.verify(&fair, rate), rule.verify(&fair, unreachable)), (2, 0), "right {between} of the time");
    }

    #[test]
    fn every_group_of_slots_has_its_turn_to_probe() {
        // Rounds of 1 to 16 programs, one after the other: each place probes, one program in 17.
        for programs in 1..=16usize {
            let mut probed = vec![0; programs];
            for round in 0..17 {
                let rule = KRule { full: 3, costs: COSTS, programs: (round * programs) as u64 };
                (0..programs).filter(|&i| rule.probes(i)).for_each(|i| probed[i] += 1);
            }
            assert_eq!(probed, vec![1; programs], "rounds of {programs}");
        }
    }
}

//! The K of a step program: how many drafts its windows verify, and how many the drafter makes for
//! the next one (ADR-003).
//!
//! A draft takes a row in the window of its slot. The row emits a token if the draft and all before it
//! are right, and it makes the program take longer: time in which the streams would have had tokens
//! without it. So a row runs only if its draft is right more often than the row costs. The engine knows
//! both sides: what programs take, from steps timed on the device ([`StepCosts`]), and how often the
//! drafts for a request were right so far ([`Acceptance`]) or how sure its drafter is of them. A lone
//! slot has a pass over the weights to itself, and another row adds a tenth to its step; with eight slots in
//! the program, a row in each of them adds a third. For a text that the drafter is as good at as it is on
//! average, that makes two drafts a slot up to three slots, and one from four on.
//!
//! What each slot can do with a window is in its [`Windows`]. Which slots share a program, and the depth of
//! its windows, comes out of those of all slots together ([`plan_steps`](super::batch::plan_steps)); how many
//! drafts the MTP drafter makes behind it is [`KRule::make`]'s to say.
//!
//! K decides how many tokens a step emits and never which: verification keeps a draft only where it is
//! the token sampled for its position.
use super::batch::{drafts_for_batch, drafts_for_rows};
use super::costs::StepCosts;
use crate::arch::{Drafter, WindowLimits};
use crate::ids::TokenId;

/// Drafts of the longest window: `SpkStepCtl::window_ids` holds eight tokens.
pub const MAX_DRAFTS: usize = WindowLimits::MAX_ROWS as usize - 1;

/// How likely each draft of a window is right if the ones before it are.
pub type Chances = [f32; MAX_DRAFTS];

/// The window that a slot is expected to get the most out of, among those of up to so many drafts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub drafts: usize,
    /// The tokens its step is expected to emit.
    pub tokens: f64,
    /// How likely the step after it has a use for drafts of the MTP drafter. A copy that holds goes on, and
    /// has none.
    pub needs: f64,
    /// The host has to write it: its drafts are not simply those that the last program left.
    pub written: bool,
    /// Which of the slot's chains of drafts it begins.
    pub(super) chain: usize,
}

impl Window {
    /// One row, for the token that is certain.
    pub const PLAIN: Window = Window { drafts: 0, tokens: 1.0, needs: 1.0, written: false, chain: 0 };
}

/// By the drafts that a program has rows for, from none on. A deeper window never emits less: if a slot has
/// no use for its last rows, it has the window of a program without them.
pub type Windows = [Window; MAX_DRAFTS + 1];

/// What a slot has from drafts that the MTP drafter makes for its next step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Need {
    /// How likely it has a use for any.
    pub chance: f64,
    /// The tokens its next window is expected to emit if none are made, by the drafts there are rows for.
    pub without: [f64; MAX_DRAFTS + 1],
    /// How likely the first of them is right, the first two are, and so on: 0 for those it may not have.
    pub right: [f64; MAX_DRAFTS],
    /// The request has a K of its own: they are made whatever they cost.
    pub fixed: bool,
}

impl Need {
    /// Before the step that makes the drafts: the slot has nothing else for the next one, so likely.
    pub fn before(chance: f64, right: [f64; MAX_DRAFTS], fixed: bool) -> Need {
        Need { chance, without: [1.0; MAX_DRAFTS + 1], right, fixed }
    }

    /// Behind that step, once it is known what the slot has for the next one.
    pub fn behind(windows: &Windows, right: [f64; MAX_DRAFTS], fixed: bool) -> Need {
        Need { chance: 1.0, without: windows.map(|w| w.tokens), right, fixed }
    }

    /// Of a slot that has no next step.
    pub fn none(fixed: bool) -> Need {
        Need::before(1.0, [0.0; MAX_DRAFTS], fixed)
    }

    /// The most drafts it may have.
    fn most(&self) -> usize {
        self.right.iter().take_while(|&&right| right > 0.0).count()
    }

    /// The tokens that so many drafts are worth to it, from none on, if its rows for so many drafts cost `price`
    /// tokens.
    fn gains(&self, price: &[f64; MAX_DRAFTS + 1]) -> [f64; MAX_DRAFTS + 1] {
        let without = self.without.iter().zip(price).map(|(tokens, price)| tokens - price).fold(f64::NEG_INFINITY, f64::max);
        let (mut tokens, mut with) = (1.0, 1.0);
        std::array::from_fn(|k| {
            if k > 0 {
                tokens += self.right[k - 1];
                with = f64::max(with, tokens - price[k]);
            }
            f64::max(with - without, 0.0)
        })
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

/// What the programs of a round go by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KRule {
    /// Where a slot has a K of its own: the most slots of a program that makes so many drafts for it
    /// (`EngineConfig::full_k_batch`).
    pub full: usize,
    /// The most rows of a program, over the windows of all its slots.
    pub rows: usize,
    /// Where the engine picks it: what a row has to be worth. And for whoever has its K: what slots of both
    /// sampler sites take in one program, and what they take in two.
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

    /// The most drafts of a window in a program over `slots`.
    pub(super) fn deepest(&self, slots: usize) -> usize {
        drafts_for_rows(slots, self.rows) as usize
    }

    /// How many drafts the MTP drafter makes for each slot of a program: as many as are worth the time of
    /// making them, and of their rows in the next step. `probe`: one more than that.
    ///
    /// That time is worth the tokens that the slots would have in it with the MTP drafter at its best. So slots
    /// alike get the drafts that bring the most tokens per ms if every step is like this one. Of slots that differ
    /// each is taken to pay for its own rows, though those of a program are equally long: which slots share the next
    /// one is not known yet, and those that go deep share it with their like if there are enough of them.
    pub fn make(&self, slots: &[Need], probe: bool) -> u8 {
        let n = slots.len();
        let most = slots.iter().map(Need::most).max().unwrap_or(0).min(self.deepest(n));
        let ms = |window, drafter| self.costs.program_ms(n, window, drafter);
        let (mut tokens, mut rate) = (n as f64, n as f64 / ms(1, Drafter::Track));
        for k in 1..=most {
            tokens += slots.iter().map(|s| s.right[k - 1]).sum::<f64>();
            rate = rate.max(tokens / ms(1 + k, Drafter::Draft(k as u8)));
        }
        let price = std::array::from_fn(|k| rate * (ms(1 + k, Drafter::Off) - ms(1, Drafter::Off)) / n as f64);
        let mut worth = [0.0; MAX_DRAFTS + 1];
        for s in slots {
            worth.iter_mut().zip(s.gains(&price)).for_each(|(worth, gain)| *worth += s.chance * gain);
        }
        let mut best = (0, 0.0);
        for (k, worth) in worth.into_iter().enumerate().take(1 + most).skip(1) {
            let worth = worth - rate * (ms(1, Drafter::Draft(k as u8)) - ms(1, Drafter::Track));
            if worth > best.1 {
                best = (k, worth);
            }
        }
        let needs = |s: &&Need| s.fixed && s.chance == 1.0 && s.gains(&[0.0; MAX_DRAFTS + 1])[MAX_DRAFTS] > 0.0;
        let own = slots.iter().filter(needs).map(Need::most).max().unwrap_or(0).min(most);
        let picked = if slots.iter().all(|s| s.fixed) { 0 } else { (best.0 + probe as usize).min(most) };
        drafts_for_batch(own as u8, n, self.full).max(picked as u8)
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
    /// The MTP drafter: 0.71 of the first drafts, and 0.56 of the second ones behind them. The eight
    /// prompts of the decode suite brought 1.714 tokens a step at K = 1 and 2.116 at K = 2 `[MEASURED:
    /// ADR-003]`.
    pub const MTP: Average = Average { first: 0.71, later: 0.56 };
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
    /// The drafts the average counts as much as. So few that a request whose drafts are all wrong gets
    /// none in the end, even alone in its program, where a draft pays if one in ten is right.
    const PRIOR: f32 = 6.0;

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

    /// Each draft's own chance, behind drafts that are right.
    pub fn chances(&self) -> Chances {
        let odds = |p: f32| p / (1.0 - p);
        let Average { first, later } = self.average;
        // `usual`: how often a draft at the place before is right on average, `rate` how often here.
        let (mut rate, mut usual) = (first, first);
        std::array::from_fn(|j| {
            // A text whose drafts are right at one place more often than usual has them right at the next
            // more often, too, as long as nothing else is known of that one.
            let expected = if j == 0 { odds(first) } else { odds(later) * odds(rate) / odds(usual) };
            let expected = expected / (1.0 + expected);
            rate = (self.right[j] + Self::PRIOR * expected) / (self.seen[j] + Self::PRIOR);
            usual = if j == 0 { first } else { later };
            rate
        })
    }

    /// How likely the first draft is right, the first two are, and so on, up to `most`; 0 behind them.
    pub fn right(&self, most: usize) -> [f64; MAX_DRAFTS] {
        Self::prefixes(self.chances(), most)
    }

    /// The current draft has a score of its own. For the next window the score only
    /// hints at local predictability, so give it equal weight with past acceptance at
    /// the same depth. Never train the acceptance history on predictions.
    pub(super) fn estimate(&self, confidence: &[f32], most: usize) -> (Chances, [f64; MAX_DRAFTS]) {
        let mut current = self.chances();
        let mut next = current;
        for (i, &p) in confidence.iter().enumerate() {
            if p > 0.0 && p <= 1.0 {
                let acceptance = current[i];
                // Give a marginal first draft a chance before we have any observations.
                // The harmonic mean lifts a low score by at most a factor of two.
                current[i] = if i == 0 && self.seen[0] == 0.0 && p < acceptance { 2.0 * p * acceptance / (p + acceptance) } else { p };
                next[i] = (acceptance + p) * 0.5;
            }
        }
        (current, Self::prefixes(next, most))
    }

    fn prefixes(chances: Chances, most: usize) -> [f64; MAX_DRAFTS] {
        let mut path = 1.0;
        std::array::from_fn(|j| {
            path = if j < most { path * chances[j] as f64 } else { 0.0 };
            path
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::costs::CostLine;
    use super::*;

    /// What the steps of 7a314ff take by the line of ADR-003, whose figures the tests below go by.
    fn line() -> StepCosts {
        CostLine::default().costs().unwrap()
    }

    fn rule(costs: StepCosts) -> KRule {
        KRule { full: 3, rows: 24, costs, programs: 0 }
    }

    /// Tokens per ms of slots that have so many drafts in every step, the first right so often, the first two,
    /// and so on.
    fn speed(costs: &StepCosts, slots: usize, right: &[f64]) -> f64 {
        slots as f64 * (1.0 + right.iter().sum::<f64>()) / costs.program_ms(slots, 1 + right.len(), Drafter::Draft(right.len() as u8))
    }

    /// The drafts that `slots` slots make in every step to emit the most, out of drafts that are right so often.
    fn best(costs: &StepCosts, slots: usize, right: &[f64; MAX_DRAFTS]) -> usize {
        let deepest = rule(*costs).deepest(slots);
        (0..=deepest).max_by(|&a, &b| speed(costs, slots, &right[..a]).total_cmp(&speed(costs, slots, &right[..b]))).unwrap()
    }

    /// How many drafts are made for so many slots alike.
    fn made(costs: &StepCosts, slots: usize, right: [f64; MAX_DRAFTS]) -> usize {
        rule(*costs).make(&vec![Need::before(1.0, right, false); slots], false) as usize
    }

    fn two(first: f64, second: f64) -> [f64; MAX_DRAFTS] {
        let mut right = [0.0; MAX_DRAFTS];
        (right[0], right[1]) = (first, first * second);
        right
    }

    /// A lone slot on the c1 prompt: K, the tokens of a step, and tok/s for each of K = 2's.
    const LONGER: [(usize, f64, f64); 4] = [(2, 2.12, 1.0), (3, 2.41, 0.984), (4, 2.60, 0.977), (7, 2.66, 0.809)];

    #[test]
    fn the_costs_go_on_to_windows_of_eight_rows() {
        let average = Acceptance::of(Average::MTP).right(MAX_DRAFTS);
        for (costs, off) in [(line(), 0.04), (StepCosts::default(), 0.05)] {
            let speed = |k: usize, tokens: f64| tokens / costs.program_ms(1, 1 + k, Drafter::Draft(k as u8));
            for (k, tokens, timed) in LONGER {
                let priced = speed(k, tokens) / speed(2, LONGER[0].1);
                assert!((timed - priced).abs() < off, "K = {k}: {priced:.3} for {timed}");
            }
            assert_eq!([1, 2, 3, 5, 6, 8].map(|slots| best(&costs, slots, &average)), [2, 2, 2, 1, 1, 1], "a third draft of the MTP drafter pays nowhere");
            // One that is nearly always right pays to the end of the window.
            let sure = std::array::from_fn(|k| 0.97f64.powi(k as i32 + 1));
            assert_eq!([1, 2, 3].map(|slots| best(&costs, slots, &sure)), [7, 7, 7]);
        }
    }

    #[test]
    fn the_drafts_that_are_made_are_the_ones_that_pay_in_every_step() {
        let average = Acceptance::of(Average::MTP).right(2);
        assert!((average[0] - 0.71).abs() < 1e-6 && (average[1] - 0.71 * 0.56).abs() < 1e-6 && average[2] == 0.0, "{average:?}");
        for costs in [line(), StepCosts::default()] {
            for slots in 1..=8 {
                assert_eq!(made(&costs, slots, average), best(&costs, slots, &average).min(2), "{slots} slots");
            }
        }
        // By the table without a file it is one from four slots on.
        assert_eq!([1, 2, 3, 4, 5, 6, 7, 8].map(|n| made(&StepCosts::default(), n, average)), [2, 2, 2, 1, 1, 1, 1, 1]);
    }

    /// How often a first draft has to be right for the slots of a program to have one, and how often both of two
    /// that are right as often as each other: ADR-003 has the table.
    #[test]
    fn a_draft_pays_from_the_acceptance_on_that_adr_003_has() {
        let costs = StepCosts::default();
        let from = |slots, right: &dyn Fn(f64) -> [f64; MAX_DRAFTS], k| {
            let pays = |p: &f64| made(&costs, slots, right(*p)) >= k;
            (1..=100).map(|p| p as f64 / 100.0).find(pays).unwrap()
        };
        let first: Vec<f64> = (1..=8).map(|n| from(n, &|p| two(p, 0.0), 1)).collect();
        let second: Vec<f64> = (1..=8).map(|n| from(n, &|p| two(p, p), 2)).collect();
        let near = |got: &[f64], want: [f64; 8]| assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.015), "{got:?} for {want:?}");
        near(&first, [0.10, 0.28, 0.29, 0.30, 0.37, 0.38, 0.40, 0.39]);
        near(&second, [0.45, 0.46, 0.60, 0.62, 0.62, 0.71, 0.70, 0.71]);
    }

    #[test]
    fn drafts_are_made_for_those_who_are_likely_to_need_them() {
        let (rule, right) = (rule(StepCosts::default()), two(0.71, 0.56));
        let make = |needs: &[Need]| rule.make(needs, false);
        let slots = |chance| vec![Need::before(chance, right, false); 8];
        assert_eq!((make(&slots(1.0)), make(&slots(0.05))), (1, 0));
        // Seven that emit their last token now leave them to one: a program over eight makes none for it alone.
        let one = |n: usize| -> Vec<Need> { (0..n).map(|i| Need::before(1.0, if i == 0 { right } else { [0.0; MAX_DRAFTS] }, false)).collect() };
        assert_eq!((make(&one(8)), make(&one(1))), (0, 2));
        assert_eq!(make(&vec![Need::before(1.0, [0.0; MAX_DRAFTS], false); 3]), 0);
        // Known behind the step: a next window that emits more without them than they would add.
        let with = |tokens: [f64; 4]| {
            let without = std::array::from_fn(|k| tokens[k.min(3)]);
            make(&[Need { without, ..Need::before(1.0, right, false) }])
        };
        assert_eq!([with([1.0; 4]), with([1.0, 1.2, 1.25, 1.25]), with([1.0, 1.9, 2.7, 3.4])], [2, 2, 0]);
    }

    #[test]
    fn a_k_of_its_own_is_made_whatever_it_costs() {
        let rule = rule(StepCosts::default());
        let own = |k| Need::before(1.0, std::array::from_fn(|i| if i < k { 0.01 } else { 0.0 }), true);
        let make = |needs: &[Need]| rule.make(needs, false);
        // One of them in a program over more than `full` slots.
        assert_eq!([1, 3, 4, 8].map(|n| make(&vec![own(2); n])), [2, 2, 1, 1]);
        assert_eq!((make(&[own(0), own(1), own(2)]), make(&[own(0)]), make(&[own(7), own(1), own(1), own(1)])), (2, 0, 1));
        assert_eq!(make(&vec![own(7); 3]), 7);
        // Beside others, who have them then as well. Nobody probes for a request that named its K.
        let none = Need::before(1.0, [0.01; MAX_DRAFTS], false);
        assert_eq!((make(&[own(2), none]), rule.make(&[own(1); 2], true), rule.make(&[none; 2], true)), (2, 1, 1));
        // A copy that may go on waits for the end of the step, and then has none if they would not have the window.
        let copies = Need { chance: 0.9, ..own(2) };
        let goes_on = Need { without: std::array::from_fn(|k| 1.0 + 0.5 * k as f64), ..own(2) };
        assert_eq!((make(&[copies]), make(&[goes_on])), (0, 0));
    }

    #[test]
    fn acceptance_follows_the_text() {
        let mut a = Acceptance::of(Average::MTP);
        let start = a.right(MAX_DRAFTS);
        // 100 windows with both drafts right.
        (0..100).for_each(|_| a.observe(&[5, 6], &[5, 6, 7]));
        let sure = a.right(MAX_DRAFTS);
        assert!(sure[0] > 0.9 && sure[1] > 0.85, "{sure:?}");
        // Then the second one is always wrong, the first one stays right.
        (0..100).for_each(|_| a.observe(&[5, 6], &[5, 9]));
        let c = a.right(MAX_DRAFTS);
        assert!(c[0] > 0.9 && c[1] < 0.25, "{c:?}");
        // Then every one is wrong: not worth a row for a lone slot either, whose step costs the most.
        (0..300).for_each(|_| a.observe(&[5, 6], &[8]));
        let c = a.right(MAX_DRAFTS);
        assert!(c[0] < 0.08 && c[1] < c[0], "{c:?}");
        assert_eq!(made(&line(), 1, c), 0);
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
            a.chances()[1]
        };
        assert!((second(0, 0) - 0.56).abs() < 1e-6);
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

    #[test]
    fn every_group_of_slots_has_its_turn_to_probe() {
        // Rounds of 1 to 16 programs, one after the other: each place probes, one program in 17.
        for programs in 1..=16usize {
            let mut probed = vec![0; programs];
            for round in 0..17 {
                let rule = KRule { programs: (round * programs) as u64, ..rule(line()) };
                (0..programs).filter(|&i| rule.probes(i)).for_each(|i| probed[i] += 1);
            }
            assert_eq!(probed, vec![1; programs], "rounds of {programs}");
        }
    }
}

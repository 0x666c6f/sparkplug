//! The hybrid drafter (docs/V2_SPEC_TREE.md §7.4): one window per step, filled from the lookup
//! index where the sequence repeats itself and by the stock MTP drafter where it does not, each as
//! deep as its acceptance pays for.
//!
//! **What it decides.** Before a step, whether the window holds lookup drafts and how many
//! ([`HybridDrafter::propose`]). After it, how many drafts the MTP drafter makes for the next one:
//! inside the program of a step that ran no lookup drafts ([`HybridDrafter::mtp_drafts`]), or in a
//! program of its own behind one that did ([`HybridDrafter::mtp_on_demand`]), when the copy has
//! ended and nothing else is at hand. None of it reaches a token: verification keeps a draft only
//! where it is the token sampled for its row, so these choices set how many tokens a step emits
//! and never which (§5.1). A lookup draft is a function of the tokens before it, for which that
//! rule accepts exactly as often as rejection sampling does, at any temperature (§5.3).
//!
//! **How.** Time is priced at the MTP drafter's own rate `r`, the tokens per ms of its best cycle
//! under [`StepCosts`] and the acceptance seen so far. Against that a window of `n` lookup drafts
//! with path probabilities `P₁ … Pₙ` is worth
//!
//! ```text
//! 1 + P₁ + … + Pₙ − r × (window_ms[n] + track_ms + (1 − Pₙ) × (the MTP drafts, on demand))
//! ```
//!
//! tokens more than the same time spent with the MTP drafter, and the same sum for the MTP window
//! at hand is what it has to beat. The last term is what a copy that breaks costs: the step after
//! it needs MTP drafts that the step did not make.
//!
//! **What it learns.** The probabilities are Beta posteriors that forget: lookup drafts by the
//! length of the match they continue and by how far the earlier occurrences agree
//! ([`Agreement`]), MTP drafts by depth. Every chain is compared with the tokens that were
//! emitted, whether it ran or not, so a kind of match that stopped paying is taken up again when
//! it would have paid.
//!
//! Nothing is allocated after [`HybridDrafter::new`] (`tests/no_alloc.rs`).
use crate::lookup::{len_bucket, Calibrator, LookupConfig, LookupIndex, LEN_BUCKETS};
use crate::projection::{Drafter, Head, StepModel, Window};
use crate::{SpecError, TokenId};

/// The most drafts one window holds: the step control block has 8 rows (`SpkStepCtl`).
pub const MAX_WINDOW_DRAFTS: usize = 7;

/// The weight of a prior, in observations.
const PRIOR_WEIGHT: f32 = 8.0;
/// What an observation of a lookup cell keeps of its weight at the cell's next one, and what one
/// of the MTP drafter keeps at the next MTP window: memories of 50 and 33.
const LOOKUP_DECAY: f32 = 0.98;
const MTP_DECAY: f32 = 0.97;

/// What the steps of a request cost, in ms: the prices the drafter weighs tokens against.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCosts {
    /// `window_ms[k]`: a step whose window holds `k` drafts, without any pass of the MTP block.
    pub window_ms: [f64; MAX_WINDOW_DRAFTS + 1],
    /// One draft of the MTP drafter, the KV rows of the window it follows included.
    pub draft_ms: f64,
    /// The MTP block's KV rows alone, in a step that makes no MTP drafts.
    pub track_ms: f64,
    /// What MTP drafts cost on top when they are made behind a step instead of in it: a second
    /// submission and a second read of the control block.
    pub on_demand_ms: f64,
}

impl StepCosts {
    /// The times of `model` `[ESTIMATE]`. Keeping the KV rows is charged as a whole draft step,
    /// its upper bound. `on_demand_ms` is an `[ASSUMPTION]`: 0.1 ms, somewhat more than the
    /// 0.07 ms the device was measured idle per host round trip.
    pub fn of(model: &StepModel, head: Head) -> Self {
        let ms = |k: usize, drafter| model.step_ms(&Window::chain(k), drafter, head);
        let draft_ms = ms(2, Drafter::Mtp { steps: 1 }) - ms(2, Drafter::None);
        StepCosts { window_ms: std::array::from_fn(|k| ms(k, Drafter::None)), draft_ms, track_ms: draft_ms, on_demand_ms: 0.1 }
    }

    fn validate(&self) -> Result<(), SpecError> {
        let positive = |ms: f64| ms.is_finite() && ms > 0.0;
        if !self.window_ms.iter().all(|&ms| positive(ms)) || !positive(self.draft_ms) {
            return Err(SpecError::Config("a positive time for every window and for an MTP draft"));
        }
        if [self.track_ms, self.on_demand_ms].iter().any(|&ms| !ms.is_finite() || ms < 0.0) {
            return Err(SpecError::Config("no negative time for the MTP block's upkeep"));
        }
        Ok(())
    }
}

impl Default for StepCosts {
    /// [`StepModel::REFERENCE`] with the screened head.
    fn default() -> Self {
        StepCosts::of(&StepModel::REFERENCE, Head::Screen)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridConfig {
    pub lookup: LookupConfig,
    /// The most lookup drafts in one window, 1 to [`MAX_WINDOW_DRAFTS`].
    pub max_drafts: usize,
    pub costs: StepCosts,
    /// What the MTP drafter's draft of each depth is taken to be accepted with, given the one
    /// before it, until its windows have shown it.
    pub mtp_acceptance: [f32; MAX_WINDOW_DRAFTS],
}

impl Default for HybridConfig {
    /// Up to 7 drafts, the reference step model, and the stock MTP drafter as SPEC.md §4.3 has
    /// it: 65.0 % of its first drafts accepted and 62.1 % of the second ones behind them.
    fn default() -> Self {
        let mut mtp_acceptance = [0.6214; MAX_WINDOW_DRAFTS];
        mtp_acceptance[0] = 0.6501;
        HybridConfig { lookup: LookupConfig::default(), max_drafts: MAX_WINDOW_DRAFTS, costs: StepCosts::default(), mtp_acceptance }
    }
}

/// The MTP drafter beside a proposal: what the step would run without one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpBeside {
    /// Its drafts the step would verify. 0 when the step before made none.
    pub at_hand: usize,
    /// The most drafts it may make for the step after.
    pub most: usize,
}

/// How far the earlier occurrences of the suffix agree on the first draft of a chain
/// ([`LookupIndex::followed_by`]). It splits what match length alone cannot: a two-token match
/// seen once, and one seen thirty times with as many continuations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    /// At most one occurrence. Drafts after the first are counted here too: their suffix has not
    /// been looked up.
    Sole = 0,
    /// Several, all followed by the draft.
    Unanimous = 1,
    /// At least half of them.
    Majority = 2,
    Minority = 3,
}

impl Agreement {
    const CLASSES: usize = 4;

    fn of((same, all): (u32, u32)) -> Self {
        match all {
            0 | 1 => Agreement::Sole,
            _ if same == all => Agreement::Unanimous,
            _ if 2 * same >= all => Agreement::Majority,
            _ => Agreement::Minority,
        }
    }
}

/// Accepted and verified drafts of one kind, each weighing less the longer ago it was.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Cell {
    accepted: f32,
    verified: f32,
}

impl Cell {
    fn fade(&mut self, decay: f32) {
        self.accepted *= decay;
        self.verified *= decay;
    }

    fn observe(&mut self, accepted: bool) {
        self.accepted += f32::from(u8::from(accepted));
        self.verified += 1.0;
    }

    fn rate(&self, prior: f32) -> f64 {
        ((prior * PRIOR_WEIGHT + self.accepted) / (PRIOR_WEIGHT + self.verified)) as f64
    }
}

/// The lookup drafts that follow the current suffix.
#[derive(Debug, Clone, Copy)]
struct Chain {
    /// Looked up since the sequence last changed.
    known: bool,
    drafts: usize,
    tokens: [TokenId; MAX_WINDOW_DRAFTS],
    /// Tokens of the suffix the chain's occurrence matches.
    len: u32,
    agreement: Agreement,
}

impl Chain {
    const UNKNOWN: Chain = Chain { known: false, drafts: 0, tokens: [0; MAX_WINDOW_DRAFTS], len: 0, agreement: Agreement::Sole };

    /// The calibration cell of draft `i`: the match it continues is `i` tokens longer.
    fn cell(&self, i: usize) -> (usize, usize) {
        let class = if i == 0 { self.agreement } else { Agreement::Sole };
        (class as usize, len_bucket(self.len.saturating_add(i as u32)))
    }
}

/// The cycle of the MTP drafter at its best depth: a step that verifies `drafts` drafts and makes
/// as many. Every other choice is priced against it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cycle {
    drafts: usize,
    /// Tokens per ms.
    rate: f64,
    /// ms of the MTP block in a step that makes `drafts` drafts, in one that makes none, and of
    /// making them behind that one.
    draft_ms: f64,
    track_ms: f64,
    on_demand_ms: f64,
}

/// The lookup index and the MTP drafter as one drafter.
#[derive(Debug, Clone)]
pub struct HybridDrafter {
    cfg: HybridConfig,
    index: LookupIndex,
    chain: Chain,
    /// The room of the last proposal: what the next one will have, short of a request's end.
    room: usize,
    prior: [f32; LEN_BUCKETS],
    lookup: [[Cell; LEN_BUCKETS]; Agreement::CLASSES],
    mtp: [Cell; MAX_WINDOW_DRAFTS],
}

impl HybridDrafter {
    pub fn new(cfg: HybridConfig) -> Result<Self, SpecError> {
        if cfg.max_drafts == 0 || cfg.max_drafts > MAX_WINDOW_DRAFTS {
            return Err(SpecError::Config("1 to 7 lookup drafts per window"));
        }
        cfg.costs.validate()?;
        if cfg.mtp_acceptance.iter().any(|a| !(0.0..=1.0).contains(a)) {
            return Err(SpecError::Config("MTP acceptance between 0 and 1"));
        }
        Ok(HybridDrafter {
            index: LookupIndex::new(cfg.lookup)?,
            chain: Chain::UNKNOWN,
            room: cfg.max_drafts,
            prior: Calibrator::default().prior,
            lookup: Default::default(),
            mtp: Default::default(),
            cfg,
        })
    }

    pub fn config(&self) -> &HybridConfig {
        &self.cfg
    }

    pub fn index(&self) -> &LookupIndex {
        &self.index
    }

    /// The acceptance expected of a lookup draft that follows a match of `len` tokens, by what
    /// the occurrences say of it.
    pub fn lookup_acceptance(&self, agreement: Agreement, len: u32) -> f64 {
        let b = len_bucket(len);
        self.lookup[agreement as usize][b].rate(self.prior[b])
    }

    /// The acceptance expected of the MTP drafter's draft `i` (0 is the first), given the one
    /// before it.
    pub fn mtp_acceptance(&self, i: usize) -> f64 {
        self.mtp[i].rate(self.cfg.mtp_acceptance[i])
    }

    /// A new sequence: forgets the last one (what was learned about acceptance stays) and
    /// indexes `prompt`.
    pub fn begin(&mut self, prompt: &[TokenId]) {
        self.index.clear();
        self.index.extend(prompt);
        self.chain = Chain::UNKNOWN;
    }

    /// Tokens the sequence emitted, in order: the first one, then each step's. If the lookup
    /// drafts for them are known, they are compared, whether or not the step ran them.
    pub fn extend(&mut self, emitted: &[TokenId]) {
        let chain = self.chain;
        for (i, (draft, token)) in chain.tokens[..chain.drafts].iter().zip(emitted).enumerate() {
            let (class, bucket) = chain.cell(i);
            let cell = &mut self.lookup[class][bucket];
            cell.fade(LOOKUP_DECAY);
            cell.observe(draft == token);
            if draft != token {
                break;
            }
        }
        self.index.extend(emitted);
        self.chain = Chain::UNKNOWN;
    }

    /// Up to `out.len()` lookup drafts for the tokens after the last one, where they beat what the
    /// step does without them: `mtp`'s window, or a step of one token. `None` when the sequence
    /// runs without the MTP drafter. Returns how many were written; with an empty `out` nothing is
    /// looked up.
    pub fn propose(&mut self, mtp: Option<MtpBeside>, out: &mut [TokenId]) -> usize {
        self.room = out.len().min(self.cfg.max_drafts);
        if self.room == 0 {
            return 0;
        }
        self.look_up();
        let cycle = self.cycle(mtp.map(|m| m.most));
        let at_hand = mtp.map_or(0, |m| m.at_hand.min(MAX_WINDOW_DRAFTS));
        let otherwise = 1.0 + self.mtp_tokens(at_hand) - cycle.rate * (self.cfg.costs.window_ms[at_hand] + cycle.draft_ms);
        let (n, value) = self.best_window(&cycle);
        if n == 0 || value <= otherwise {
            return 0;
        }
        out[..n].copy_from_slice(&self.chain.tokens[..n]);
        n
    }

    /// How many drafts, up to `most`, the MTP drafter should make for the next step: 1 where the
    /// second rarely holds, 2 where it does, `most` at the published acceptance of `most = 2`.
    /// Never 0 unless `most` is: a drafter that is not run cannot show that it has recovered.
    pub fn mtp_drafts(&self, most: usize) -> usize {
        self.cycle(Some(most)).drafts
    }

    /// Behind a step of lookup drafts, whose tokens have been given ([`extend`](Self::extend)):
    /// how many drafts, up to `most`, the MTP drafter should make for the next step. 0 when the
    /// sequence goes on repeating itself and the next step takes lookup drafts again.
    pub fn mtp_on_demand(&mut self, most: usize) -> usize {
        let cycle = self.cycle(Some(most));
        if cycle.drafts == 0 {
            return 0;
        }
        self.look_up();
        // With the MTP drafts made, the next step is the cycle's: it is worth 0, less their time.
        let (n, value) = self.best_window(&cycle);
        if n > 0 && value > -cycle.rate * cycle.on_demand_ms {
            0
        } else {
            cycle.drafts
        }
    }

    /// What verification made of a window of MTP drafts: the leading `accepted` were the tokens
    /// sampled for their rows, and `refused` tells whether the next one was tested and refused.
    pub fn observe_mtp(&mut self, accepted: usize, refused: bool) {
        // A depth that is no longer drafted drifts back to its prior, and is tried again.
        for cell in &mut self.mtp {
            cell.fade(MTP_DECAY);
        }
        for cell in self.mtp.iter_mut().take(accepted) {
            cell.observe(true);
        }
        if let Some(cell) = self.mtp.get_mut(accepted).filter(|_| refused) {
            cell.observe(false);
        }
    }

    /// Looks the current suffix up, once per change of the sequence: at full depth, so that what
    /// a deeper window would have accepted is learned from every step.
    fn look_up(&mut self) {
        if self.chain.known {
            return;
        }
        self.chain = Chain { known: true, ..Chain::UNKNOWN };
        let Some(m) = self.index.longest_match() else { return };
        self.chain.drafts = self.index.continuation(&m, &mut self.chain.tokens);
        self.chain.len = m.len;
        self.chain.agreement = Agreement::of(self.index.followed_by(self.chain.tokens[0], m.len));
    }

    /// The best prefix of the chain within the room, and what it is worth: `(0, _)` without one.
    fn best_window(&self, cycle: &Cycle) -> (usize, f64) {
        let mut best = (0, f64::NEG_INFINITY);
        let (mut path, mut tokens) = (1.0f64, 1.0f64);
        for i in 0..self.chain.drafts.min(self.room) {
            let (class, bucket) = self.chain.cell(i);
            path *= self.lookup[class][bucket].rate(self.prior[bucket]);
            tokens += path;
            let ms = self.cfg.costs.window_ms[i + 1] + cycle.track_ms + (1.0 - path) * cycle.on_demand_ms;
            let value = tokens - cycle.rate * ms;
            if value > best.1 {
                best = (i + 1, value);
            }
        }
        best
    }

    /// The tokens a window of `drafts` MTP drafts is expected to emit besides its own one.
    fn mtp_tokens(&self, drafts: usize) -> f64 {
        let mut path = 1.0;
        (0..drafts).fold(0.0, |tokens, i| {
            path *= self.mtp_acceptance(i);
            tokens + path
        })
    }

    /// The MTP drafter's best cycle with at most `most` drafts, or the step without it: `None`
    /// when the sequence runs without the MTP drafter, `Some(0)` when it may not draft now and
    /// only keeps its KV rows.
    fn cycle(&self, most: Option<usize>) -> Cycle {
        let c = &self.cfg.costs;
        let track_ms = if most.is_some() { c.track_ms } else { 0.0 };
        let mut best = Cycle { drafts: 0, rate: 1.0 / (c.window_ms[0] + track_ms), draft_ms: track_ms, track_ms, on_demand_ms: 0.0 };
        for k in 1..=most.unwrap_or(0).min(MAX_WINDOW_DRAFTS) {
            let draft_ms = k as f64 * c.draft_ms;
            let rate = (1.0 + self.mtp_tokens(k)) / (c.window_ms[k] + draft_ms);
            if k == 1 || rate > best.rate {
                best = Cycle { drafts: k, rate, draft_ms, track_ms, on_demand_ms: draft_ms + c.on_demand_ms };
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MTP: Option<MtpBeside> = Some(MtpBeside { at_hand: 2, most: 2 });

    fn drafter() -> HybridDrafter {
        HybridDrafter::new(HybridConfig { lookup: LookupConfig { capacity: 1 << 12, ..Default::default() }, ..Default::default() }).unwrap()
    }

    /// A text without a repeated pair of tokens.
    fn text(from: TokenId, n: u32) -> Vec<TokenId> {
        (from..from + n).collect()
    }

    /// Drives `d` over `tokens` one step at a time as an engine would whose MTP drafts are never
    /// right, and returns the lookup drafts proposed at each step.
    fn walk(d: &mut HybridDrafter, tokens: &[TokenId]) -> Vec<usize> {
        let (mut at, mut proposals) = (0, vec![]);
        let mut at_hand = 2;
        while at < tokens.len() {
            let mut out = [0; MAX_WINDOW_DRAFTS];
            let room = (tokens.len() - at - 1).min(MAX_WINDOW_DRAFTS);
            let n = d.propose(Some(MtpBeside { at_hand, most: 2 }), &mut out[..room]);
            let accepted = out[..n].iter().zip(&tokens[at..]).take_while(|(a, b)| a == b).count();
            proposals.push(n);
            if n == 0 && at_hand > 0 {
                d.observe_mtp(0, true);
            }
            d.extend(&tokens[at..at + accepted + 1]);
            at_hand = if n > 0 { d.mtp_on_demand(2) } else { d.mtp_drafts(2) };
            at += accepted + 1;
        }
        proposals
    }

    #[test]
    fn the_costs_are_the_step_model_s() {
        let c = StepCosts::default();
        for (k, ms) in [14.19, 15.97, 17.61, 19.12, 20.50, 21.78, 22.96, 24.05].into_iter().enumerate() {
            assert!((c.window_ms[k] - ms).abs() < 0.006, "{k} drafts: {}", c.window_ms[k]);
        }
        assert!((c.draft_ms - 0.85).abs() < 0.005 && c.track_ms == c.draft_ms);
        // The cycle at the published acceptance is version 1's step: 2.054 tokens in 19.31 ms.
        let cycle = drafter().cycle(Some(2));
        assert_eq!(cycle.drafts, 2);
        assert!((cycle.rate * 1e3 - 106.4).abs() < 0.1, "{} tok/s", cycle.rate * 1e3);
    }

    /// The figures of docs/V2_SPEC_TREE.md §7.4: the best window of a chain whose every draft holds
    /// with the same probability, what it is worth, and the least probability it is taken at.
    #[test]
    fn section_7_4_what_a_window_is_worth() {
        fn best(a: f64, room: usize, cycle: &Cycle) -> (usize, f64) {
            let mut d = drafter();
            d.lookup = [[Cell { accepted: 1e6 * a as f32, verified: 1e6 }; LEN_BUCKETS]; Agreement::CLASSES];
            d.chain = Chain { known: true, drafts: MAX_WINDOW_DRAFTS, len: 4, ..Chain::UNKNOWN };
            d.room = room;
            d.best_window(cycle)
        }
        let d = drafter();
        let beside = d.cycle(Some(2));
        // Probability; then drafts and worth in tokens with room for 3 drafts, and for 7.
        let want = [
            ["0.50", "2 -0.36", "2 -0.36"],
            ["0.60", "3 -0.10", "3 -0.10"],
            ["0.70", "3 +0.28", "5 +0.37"],
            ["0.80", "3 +0.73", "7 +1.36"],
            ["0.90", "3 +1.26", "7 +2.95"],
            ["0.95", "3 +1.56", "7 +4.02"],
        ];
        for want in want {
            let a: f64 = want[0].parse().unwrap();
            let [three, seven] = [3, 7].map(|room| best(a, room, &beside)).map(|(n, value)| format!("{n} {value:+.2}"));
            assert_eq!([three.as_str(), seven.as_str()], want[1..], "drafts that hold with probability {a}");
        }
        // What a window has to beat, in tokens, and the least probability that does.
        let least = |worth: f64, room, cycle: &Cycle| (1..1_000).map(|m| m as f64 / 1e3).find(|&a| best(a, room, cycle).1 > worth).unwrap();
        let mtp_window = |at_hand: usize| 1.0 + d.mtp_tokens(at_hand) - beside.rate * (d.cfg.costs.window_ms[at_hand] + beside.draft_ms);
        let on_demand = -beside.rate * beside.on_demand_ms;
        for (worth, tokens, probability) in [(mtp_window(2), "0.00", "0.63"), (on_demand, "-0.19", "0.57"), (mtp_window(0), "-0.69", "0.24")] {
            // Adding 0.0 keeps a worth of nothing from printing as `-0.00`.
            assert_eq!(format!("{:.2}", (worth * 1e2).round() / 1e2 + 0.0), tokens);
            for room in [3, 7] {
                assert_eq!(format!("{:.2}", least(worth, room, &beside)), probability, "against {tokens} tokens, room for {room}");
            }
        }
        // Without the MTP drafter: against a step of one token.
        assert_eq!(format!("{:.2}", least(0.0, 7, &d.cycle(None))), "0.13");
        // The second MTP draft pays while it holds more often than this behind a right first one:
        // at the published acceptance of the first, and at that of the bench prompt (M2_NOTES.md §3).
        for (first, second) in [(0.6501f32, 0.376f32), (0.5205, 0.433)] {
            let depth = |second: f32| {
                let mut mtp_acceptance = [second; MAX_WINDOW_DRAFTS];
                mtp_acceptance[0] = first;
                HybridDrafter::new(HybridConfig { mtp_acceptance, ..Default::default() }).unwrap().mtp_drafts(2)
            };
            assert_eq!((depth(second - 0.001), depth(second + 0.001)), (1, 2), "{first} then {second}");
        }
    }

    #[test]
    fn new_text_is_the_mtp_drafter_s() {
        let mut d = drafter();
        d.begin(&text(1_000, 300));
        assert_eq!(walk(&mut d, &text(5_000, 200)), vec![0; 200], "no suffix repeats: every step is left to it");
    }

    #[test]
    fn a_copy_is_drafted_as_deep_as_the_window_goes_and_mtp_takes_over_behind_it() {
        let mut d = drafter();
        let doc = text(1_000, 300);
        d.begin(&doc);
        // The first quote: priors only. It is taken up once the match is long enough to beat the
        // MTP window, and runs at full depth from there on.
        let first = walk(&mut d, &doc[40..140]);
        let started = first.iter().position(|&n| n > 0).expect("the copy is seen");
        assert!(started <= 9, "after {started} steps");
        let deep = first[started..].iter().filter(|&&n| n == MAX_WINDOW_DRAFTS).count();
        assert!(deep * 10 >= first[started..].len() * 7, "{first:?}");
        // The copy ends: nothing repeats any more, and MTP drafts are asked for behind the step.
        d.extend(&[9_999]);
        assert_eq!(d.mtp_on_demand(2), 2);
        assert_eq!(d.propose(MTP, &mut [0; 7]), 0);
        // While it runs, they are not.
        d.extend(&doc[100..130]);
        assert_eq!(d.mtp_on_demand(2), 0);
        let mut out = [0; 7];
        assert_eq!(d.propose(Some(MtpBeside { at_hand: 0, most: 2 }), &mut out), 7);
        assert_eq!(out[..], doc[130..137]);
        assert_eq!(d.propose(MTP, &mut out[..3]), 3, "the room of a 4-row window");
        assert_eq!(d.propose(MTP, &mut out[..0]), 0);
    }

    #[test]
    fn a_weak_match_takes_a_step_only_where_mtp_has_nothing_better() {
        let mut d = drafter();
        // A pair of tokens seen once: accepted 30 % of the time as far as anyone knows.
        d.begin(&[7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 7, 8]);
        let mut out = [0; 7];
        assert_eq!(d.propose(MTP, &mut out), 0, "less than the MTP window's two drafts");
        // Without the MTP drafter the alternative is a step of one token, and a row costs an
        // eighth of it.
        let alone = d.propose(None, &mut out);
        assert!(alone >= 1 && out[0] == 9, "{alone} drafts");
        // A drafter that proposes nothing is not asked to make up for it.
        assert_eq!(d.mtp_on_demand(0), 0);
    }

    #[test]
    fn a_gate_that_shut_opens_again() {
        let mut d = drafter();
        let doc = text(1_000, 400);
        d.begin(&doc);
        walk(&mut d, &doc[..60]);
        let sure = d.lookup_acceptance(Agreement::Sole, 40);
        // Text that keeps starting copies and leaving them: long matches stop paying.
        for i in 0..120 {
            d.extend(&doc[100..140]);
            d.propose(MTP, &mut [0; 7]);
            d.extend(&[20_000 + i]);
        }
        let shut = d.lookup_acceptance(Agreement::Sole, 40);
        d.extend(&doc[100..140]);
        assert_eq!(d.propose(MTP, &mut [0; 7]), 0, "{sure} before, {shut} now: not proposed");
        // Copies that hold again are noticed although none of them is proposed at first.
        for _ in 0..40 {
            d.extend(&[30_000]);
            d.extend(&doc[200..240]);
            d.propose(MTP, &mut [0; 7]);
            d.extend(&doc[240..248]);
        }
        d.extend(&[30_001]);
        d.extend(&doc[200..240]);
        assert!(d.propose(MTP, &mut [0; 7]) > 0, "back at {}", d.lookup_acceptance(Agreement::Sole, 40));
    }

    #[test]
    fn occurrences_that_disagree_are_told_from_those_that_agree() {
        assert_eq!(Agreement::of((0, 0)), Agreement::Sole);
        assert_eq!(Agreement::of((1, 1)), Agreement::Sole);
        assert_eq!(Agreement::of((3, 3)), Agreement::Unanimous);
        assert_eq!(Agreement::of((2, 4)), Agreement::Majority);
        assert_eq!(Agreement::of((1, 4)), Agreement::Minority);
        // `7 8` is followed by something else each time, `3 4 5` always continues the same way.
        let mut d = drafter();
        d.begin(&[1]);
        for i in 0..60 {
            d.extend(&[100 + i, 7, 8]);
            d.look_up();
            d.extend(&[200 + i, 3, 4]);
            d.look_up();
            d.extend(&[5, 6, 300 + i]);
        }
        let (split, agreed) = (d.lookup_acceptance(Agreement::Minority, 2), d.lookup_acceptance(Agreement::Unanimous, 2));
        assert!(split < 0.1 && agreed > 0.8, "{split} against {agreed}: both are matches of two tokens");
    }

    #[test]
    fn the_mtp_depth_follows_its_acceptance() {
        let mut d = drafter();
        assert_eq!((d.mtp_drafts(0), d.mtp_drafts(1), d.mtp_drafts(2)), (0, 1, 2));
        // First drafts hold half of the time, second ones never: one draft per step.
        for i in 0..60 {
            d.observe_mtp(i % 2, true);
        }
        assert_eq!(d.mtp_drafts(2), 1, "{} then {}", d.mtp_acceptance(0), d.mtp_acceptance(1));
        // Nothing is learned about a second draft while none is made: it is taken up again once
        // the first ones hold.
        for _ in 0..60 {
            d.observe_mtp(1, false);
        }
        assert_eq!(d.mtp_drafts(2), 2, "{} then {}", d.mtp_acceptance(0), d.mtp_acceptance(1));
        // Even a hopeless drafter makes one, or it could never show better.
        for _ in 0..200 {
            d.observe_mtp(0, true);
        }
        assert_eq!(d.mtp_drafts(2), 1);
        assert_eq!(d.mtp_drafts(7), 1);
    }

    #[test]
    fn settings_out_of_range_are_refused() {
        let ok = HybridConfig::default();
        assert!(HybridDrafter::new(ok).is_ok());
        for max_drafts in [0, 8] {
            assert!(HybridDrafter::new(HybridConfig { max_drafts, ..ok }).is_err());
        }
        let mut costs = ok.costs;
        costs.window_ms[3] = 0.0;
        assert!(HybridDrafter::new(HybridConfig { costs, ..ok }).is_err());
        assert!(HybridDrafter::new(HybridConfig { costs: StepCosts { on_demand_ms: -1.0, ..ok.costs }, ..ok }).is_err());
        assert!(HybridDrafter::new(HybridConfig { costs: StepCosts { draft_ms: f64::NAN, ..ok.costs }, ..ok }).is_err());
        assert!(HybridDrafter::new(HybridConfig { mtp_acceptance: [1.1; 7], ..ok }).is_err());
    }
}

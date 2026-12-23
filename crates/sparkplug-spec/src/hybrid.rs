//! The hybrid drafter (docs/V2_SPEC_TREE.md §7.4): one window per step, filled from the lookup
//! index where the sequence repeats itself and by the stock MTP drafter where it does not, each as
//! deep as its acceptance pays for.
//!
//! **In the engine it offers, and the engine decides.** The drafter says which drafts the text has for the next
//! window and how likely each is right. Which of them run is up to the engine, who knows which streams share
//! the program and what its rows cost (ADR-003). What follows, up to what it learns, is for whoever asks it
//! for a window and has no such plan, like the replays of one stream: it takes the stream to be alone.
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
//! **What it learns.** The probabilities are Beta posteriors that forget: lookup drafts by what is
//! known of them before they are verified ([`crate::acceptance`]), MTP drafts by depth.
//!
//! Nothing is allocated after [`HybridDrafter::new`] (`tests/no_alloc.rs`).
use crate::acceptance::{Cell, Priors};
use crate::lookup::LookupConfig;
pub use crate::offer::MAX_WINDOW_DRAFTS;
use crate::offer::{Chain, Copies, Evidence, Source};
use crate::projection::{Drafter, Head, StepModel, Window};
pub use crate::shape::Shape;
use crate::shape::{Filled, Rescues, Shapes, MAX_FILLING};
use crate::tree::{DraftTree, Sources};
use crate::{SpecError, TokenId};

/// What an observation of the MTP drafter keeps of its weight at the next MTP window: a memory of
/// 33.
const MTP_DECAY: f32 = 0.97;

/// What the steps of a request cost, in ms: the prices the drafter weighs tokens against.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCosts {
    /// `window_ms[k]`: a step whose window holds `k` drafts, but for what the MTP block adds to it.
    pub window_ms: [f64; MAX_WINDOW_DRAFTS + 1],
    /// What each draft of the MTP drafter adds to the step that makes it, the KV rows of the window it
    /// follows included. 0 where `window_ms` holds it already ([`line`](Self::line)).
    pub draft_ms: f64,
    /// What the MTP block's KV rows alone add to a step that makes no MTP drafts.
    pub track_ms: f64,
    /// One draft of the MTP drafter in a program of its own, behind a step instead of in it.
    pub behind_ms: f64,
    /// What such a program costs besides its drafts: a second submission and a second read of the
    /// control block.
    pub on_demand_ms: f64,
    /// A row whose parent is not the row before it, on top of the row: one more read of the GDP
    /// state.
    pub jump_ms: f64,
}

impl StepCosts {
    /// The device as main has it since 411c82a: the line 12.75 ms + 1.913 ms per row (docs/V2_SPEC_TREE.md
    /// §2.6). It was fitted to the steps timed at K = 2 with 1, 4 and 8 streams, and is within 3 % of
    /// those timed along with them for that many at K = 0 and 1. A row in it has the time of its MTP
    /// draft, which a lookup draft does not take. So the 28.05 ms it has for 7 lookup drafts are the
    /// dearest `[ESTIMATE]` there is: [`BatchCosts::alone`](crate::census::BatchCosts::alone) and
    /// [`of`](Self::of) have less. The drafter does best by the line even where one of those holds
    /// (docs/V2_LOOKUP_ACCEPTANCE.md §4.6).
    pub fn measured() -> Self {
        Self::line(12.75, 1.913)
    }

    /// Whole steps along a line: `step_ms`, and `row_ms` for every row. A step is timed with whatever the
    /// MTP block did in it, so `draft_ms` and `track_ms` are 0: to add them would be to charge the MTP
    /// drafter twice. What no step holds, a program behind it and a jump, is as in [`of`](Self::of).
    pub fn line(step_ms: f64, row_ms: f64) -> Self {
        let window_ms = std::array::from_fn(|k| step_ms + (k + 1) as f64 * row_ms);
        StepCosts { window_ms, draft_ms: 0.0, track_ms: 0.0, ..Self::of(&StepModel::REFERENCE, Head::Screen) }
    }

    /// The times of `model` `[ESTIMATE]`. Keeping the KV rows is charged as a whole draft step,
    /// its upper bound. `on_demand_ms` is an `[ASSUMPTION]`: 0.1 ms, somewhat more than the
    /// 0.07 ms the device was measured idle per host round trip.
    pub fn of(model: &StepModel, head: Head) -> Self {
        let ms = |k: usize, drafter| model.step_ms(&Window::chain(k), drafter, head);
        let draft_ms = ms(2, Drafter::Mtp { steps: 1 }) - ms(2, Drafter::None);
        let jump_ms = model.step_ms(&Window { jumps: 1.0, ..Window::chain(2) }, Drafter::None, head) - ms(2, Drafter::None);
        let window_ms = std::array::from_fn(|k| ms(k, Drafter::None));
        StepCosts { window_ms, draft_ms, track_ms: draft_ms, behind_ms: draft_ms, on_demand_ms: 0.1, jump_ms }
    }

    fn validate(&self) -> Result<(), SpecError> {
        if !self.window_ms.iter().all(|ms| ms.is_finite() && *ms > 0.0) {
            return Err(SpecError::Config("a positive time for every window"));
        }
        if [self.draft_ms, self.track_ms, self.behind_ms, self.on_demand_ms, self.jump_ms].iter().any(|ms| !ms.is_finite() || *ms < 0.0) {
            return Err(SpecError::Config("no negative time for the MTP block, or for a jump"));
        }
        Ok(())
    }
}

impl Default for StepCosts {
    /// [`measured`](Self::measured).
    fn default() -> Self {
        Self::measured()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridConfig {
    pub lookup: LookupConfig,
    pub evidence: Evidence,
    /// What the lookup drafts are taken to be accepted with until the text has shown it.
    pub priors: Priors,
    /// The most lookup drafts in one window, 1 to [`MAX_WINDOW_DRAFTS`].
    pub max_drafts: usize,
    pub costs: StepCosts,
    /// What the MTP drafter's draft of each depth is taken to be accepted with, given the one
    /// before it, until its windows have shown it.
    pub mtp_acceptance: [f32; MAX_WINDOW_DRAFTS],
    /// What a window may be that the drafter is asked for: a chain of lookup drafts, unless it is told otherwise.
    /// What the other shapes are worth is in docs/V2_LOOKUP_ACCEPTANCE.md §6.
    pub shape: Shape,
}

impl Default for HybridConfig {
    /// Up to 7 drafts, the steps main has measured, and the stock MTP drafter as SPEC.md §4.3 has
    /// it: 65.0 % of its first drafts accepted and 62.1 % of the second ones behind them.
    fn default() -> Self {
        let mut mtp_acceptance = [0.6214; MAX_WINDOW_DRAFTS];
        mtp_acceptance[0] = 0.6501;
        HybridConfig {
            lookup: LookupConfig::default(),
            evidence: Evidence::default(),
            priors: Priors::default(),
            max_drafts: MAX_WINDOW_DRAFTS,
            costs: StepCosts::default(),
            mtp_acceptance,
            shape: Shape::Chain,
        }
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

/// The MTP drafts at hand by their tokens, for a window that can hold them too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpDrafts<'a> {
    pub tokens: &'a [TokenId],
    /// The most drafts the MTP drafter may make for the step after.
    pub most: usize,
}

impl From<MtpDrafts<'_>> for MtpBeside {
    fn from(m: MtpDrafts<'_>) -> Self {
        MtpBeside { at_hand: m.tokens.len(), most: m.most }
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

impl Cycle {
    /// What a step with a window of host drafts is worth beside the cycle, in tokens.
    fn worth(&self, w: &Filled, costs: &StepCosts) -> f64 {
        let ms = costs.window_ms[w.drafts] + w.jumps as f64 * costs.jump_ms + self.track_ms + (1.0 - w.runs_on) * self.on_demand_ms;
        w.tokens - self.rate * ms
    }
}

/// A window of host drafts: the first `drafts` of a chain, and what they are worth beside the MTP
/// drafter's cycle, in tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Best {
    chain: Chain,
    drafts: usize,
    value: f64,
}

/// The lookup index and the MTP drafter as one drafter.
#[derive(Debug, Clone)]
pub struct HybridDrafter {
    cfg: HybridConfig,
    copies: Copies,
    /// The room of the last proposal: what the next one will have, short of a request's end.
    room: usize,
    /// The last proposal ([`proposal`](Self::proposal)).
    proposal: Chain,
    mtp: [Cell; MAX_WINDOW_DRAFTS],
    shapes: Option<Shapes>,
    /// The MTP drafts whose outcome the next tokens tell: those the window proposed last could hold.
    beside: Option<Chain>,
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
            copies: Copies::new(cfg.lookup, cfg.evidence, cfg.priors)?,
            room: cfg.max_drafts,
            proposal: Chain::NONE,
            mtp: Default::default(),
            shapes: (cfg.shape != Shape::Chain).then(Shapes::new),
            beside: None,
            cfg,
        })
    }

    pub fn config(&self) -> &HybridConfig {
        &self.cfg
    }

    /// The lookup side: the index, the marks of its copies, what is on offer and what was learned.
    pub fn copies(&self) -> &Copies {
        &self.copies
    }

    /// Bytes held outside the value itself, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        self.copies.memory_bytes() + self.shapes.as_ref().map_or(0, Shapes::memory_bytes)
    }

    /// What was learned about branches, unless windows are chains of lookup drafts.
    pub fn rescues(&self) -> Option<&Rescues> {
        self.shapes.as_ref().map(Shapes::rescues)
    }

    /// The acceptance expected of the MTP drafter's draft `i` (0 is the first), given the one
    /// before it.
    pub fn mtp_acceptance(&self, i: usize) -> f64 {
        self.mtp[i].rate(self.cfg.mtp_acceptance[i])
    }

    /// A new sequence: forgets the last one (what was learned about acceptance stays) and
    /// indexes `prompt`.
    pub fn begin(&mut self, prompt: &[TokenId]) {
        self.copies.clear();
        self.copies.extend(prompt);
        self.nothing_proposed();
        if let Some(shapes) = &mut self.shapes {
            shapes.clear();
        }
    }

    /// No window was proposed yet, and the first one may have all the room there is.
    fn nothing_proposed(&mut self) {
        (self.room, self.proposal, self.beside) = (self.cfg.max_drafts, Chain::NONE, None);
    }

    /// The answer that is expected behind the tokens it was given: what a request sent along as its
    /// Predicted Outputs (docs/V2_SPEC_TREE.md §3.6). It is drafted from like text that came before, its
    /// first token next. Between two steps it can be told at any time: behind [`begin`](Self::begin), or, for a model
    /// that thinks first, once the thinking has ended.
    /// [`CopyTrace::predicted`](crate::trace::CopyTrace::predicted) says what came of it.
    pub fn predict(&mut self, prediction: &[TokenId]) {
        self.copies.predict(prediction);
    }

    /// Forgets everything: what it does from here on is what a new drafter would do.
    pub fn reset(&mut self) {
        self.copies.reset();
        self.mtp = Default::default();
        self.nothing_proposed();
        if let Some(shapes) = &mut self.shapes {
            shapes.reset();
        }
    }

    /// Tokens the sequence emitted, in order: the first one, then each step's. If the lookup
    /// drafts for them are known, they are compared, whether or not the step ran them. Without a token
    /// nothing changes.
    pub fn extend(&mut self, emitted: &[TokenId]) {
        if emitted.is_empty() {
            return;
        }
        self.copies.extend(emitted);
        if let Some(shapes) = &mut self.shapes {
            shapes.learn(emitted);
        }
        if let Some(mtp) = self.beside.take() {
            let right = mtp.tokens[..mtp.drafts].iter().zip(emitted).take_while(|(a, b)| a == b).count();
            self.observe_mtp(right, right < mtp.drafts.min(emitted.len()));
        }
    }

    /// The chains the sequence offers for the tokens after the last one.
    pub fn offer(&mut self) -> &[Chain] {
        self.copies.offer()
    }

    /// Up to `out.len()` lookup drafts for the tokens after the last one, where they beat what the
    /// step does without them: `mtp`'s window, or a step of one token. `None` when the sequence
    /// runs without the MTP drafter. Returns how many were written; with an empty `out` nothing is
    /// looked up.
    pub fn propose(&mut self, mtp: Option<MtpBeside>, out: &mut [TokenId]) -> usize {
        self.room = out.len().min(self.cfg.max_drafts);
        (self.proposal, self.beside) = (Chain::NONE, None);
        if self.room == 0 {
            return 0;
        }
        let cycle = self.cycle(mtp.map(|m| m.most));
        let otherwise = self.otherwise(mtp.map_or(0, |m| m.at_hand), &cycle);
        if let Some(best) = self.best_window(&cycle).filter(|best| best.value > otherwise) {
            out[..best.drafts].copy_from_slice(&best.chain.tokens[..best.drafts]);
            self.proposal = Chain { drafts: best.drafts, ..best.chain };
        }
        self.proposal.drafts
    }

    /// The window that [`propose`](Self::propose) returned last: where its drafts come from, and how likely
    /// each holds behind the ones before it. Without a draft if it proposed none, or a window joined from
    /// several chains.
    pub fn proposal(&self) -> &Chain {
        &self.proposal
    }

    /// [`propose`](Self::propose) told the MTP drafts at hand. Unless windows are chains of lookup
    /// drafts ([`HybridConfig::shape`]), this one can start with them.
    ///
    /// After a step that ran the window, [`extend`](Self::extend) tells what became of the MTP
    /// drafts in it too: [`observe_mtp`](Self::observe_mtp) is for windows of MTP drafts alone.
    pub fn propose_chain(&mut self, mtp: Option<MtpDrafts<'_>>, out: &mut [TokenId]) -> usize {
        if self.shapes.is_none() {
            return self.propose(mtp.map(Into::into), out);
        }
        let mut window = DraftTree::new(0);
        let drafts = self.window(mtp, out.len(), false, &mut window);
        out[..drafts].copy_from_slice(&window.tokens()[1..]);
        drafts
    }

    /// [`propose_chain`](Self::propose_chain) for a backend that runs trees: a window of up to
    /// `room` drafts, laid out in `out` behind the last token. It branches where that pays, under
    /// [`Shape::Tree`] only. Returns how many drafts it holds, 0 when the step runs without host
    /// drafts.
    pub fn propose_tree(&mut self, mtp: Option<MtpDrafts<'_>>, room: usize, out: &mut DraftTree) -> usize {
        self.window(mtp, room, self.cfg.shape == Shape::Tree, out)
    }

    fn window(&mut self, mtp: Option<MtpDrafts<'_>>, room: usize, branches: bool, out: &mut DraftTree) -> usize {
        let index = self.copies.index();
        let root = index.len().checked_sub(1).and_then(|last| index.token(last)).unwrap_or_default();
        out.reset(root);
        self.room = room.min(self.cfg.max_drafts);
        (self.proposal, self.beside) = (Chain::NONE, None);
        if self.room == 0 {
            return 0;
        }
        let cycle = self.cycle(mtp.map(|m| m.most));
        let otherwise = self.otherwise(mtp.map_or(0, |m| m.tokens.len()), &cycle);
        let alone = self.best_window(&cycle).filter(|best| best.value > otherwise);
        let at_hand = self.mtp_chain(mtp.map_or(&[], |m| m.tokens));
        if let Some((drafts, value)) = self.fill(root, at_hand.as_ref(), branches, &cycle) {
            if value > alone.map_or(otherwise, |best| best.value) {
                self.shapes.as_mut().expect("it was filled").build(drafts, out);
                self.beside = at_hand;
                return drafts;
            }
        }
        let Some(best) = alone else { return 0 };
        self.proposal = Chain { drafts: best.drafts, ..best.chain };
        for i in 0..best.drafts {
            out.push(i, best.chain.tokens[i], best.chain.given[i] as f32, Sources::LOOKUP).expect("a chain of at most 7 drafts");
        }
        best.drafts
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
        // With the MTP drafts made, the next step is the cycle's: it is worth 0, less their time.
        match self.best_window(&cycle) {
            Some(best) if best.value > -cycle.rate * cycle.on_demand_ms => 0,
            _ => cycle.drafts,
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

    /// What a step without host drafts is worth: `at_hand` MTP drafts, or one token.
    fn otherwise(&self, at_hand: usize, cycle: &Cycle) -> f64 {
        let at_hand = at_hand.min(MAX_WINDOW_DRAFTS);
        1.0 + self.mtp_tokens(at_hand) - cycle.rate * (self.cfg.costs.window_ms[at_hand] + cycle.draft_ms)
    }

    /// The best prefix of a chain on offer within the room. `None` when nothing is on offer.
    fn best_window(&mut self, cycle: &Cycle) -> Option<Best> {
        let (costs, room) = (self.cfg.costs, self.room);
        best_of(self.copies.offer(), room, &costs, cycle)
    }

    /// The MTP drafts as a chain. `None` for none.
    fn mtp_chain(&self, tokens: &[TokenId]) -> Option<Chain> {
        let mut chain = Chain { source: Source::Mtp, len: 1, drafts: tokens.len().min(MAX_WINDOW_DRAFTS), ..Chain::NONE };
        for (i, &token) in tokens.iter().take(chain.drafts).enumerate() {
            (chain.tokens[i], chain.given[i]) = (token, self.mtp_acceptance(i));
        }
        (chain.drafts > 0).then_some(chain)
    }

    /// Ranks the drafts of all there is to go on with, and returns the best window of them: its
    /// drafts, and what it is worth. `None` when there is only one chain, or none.
    fn fill(&mut self, root: TokenId, mtp: Option<&Chain>, branches: bool, cycle: &Cycle) -> Option<(usize, f64)> {
        let (costs, room) = (self.cfg.costs, self.room);
        let shapes = self.shapes.as_mut()?;
        let mut chains = [Chain::NONE; MAX_FILLING];
        let mut n = 0;
        for chain in self.copies.offer().iter().chain(mtp) {
            chains[n] = *chain;
            n += 1;
        }
        // The spine first, the others in their order. What `other` finds is no spine: it is a guess
        // for the case that the rest is wrong.
        let spine = best_of(&chains[..n], room, &costs, cycle)?.chain.source;
        let at = chains[..n].iter().position(|c| c.source == spine)?;
        chains[..=at].rotate_right(1);
        if branches {
            let first = chains.map(|c| c.tokens[0]);
            if let Some(other) = self.copies.other(&first[..n]) {
                chains[n] = other;
                n += 1;
            }
        }
        if n < 2 {
            return None;
        }
        shapes.fill(root, &chains[..n], room, branches);
        Some(shapes.best(|w| cycle.worth(w, &costs)))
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
                best = Cycle { drafts: k, rate, draft_ms, track_ms, on_demand_ms: k as f64 * c.behind_ms + c.on_demand_ms };
            }
        }
        best
    }
}

/// The best of `chains`, cut where it is worth most, at `room` drafts at the latest.
fn best_of(chains: &[Chain], room: usize, costs: &StepCosts, cycle: &Cycle) -> Option<Best> {
    let mut best: Option<Best> = None;
    for chain in chains {
        let (drafts, value) = best_prefix(chain, room, costs, cycle);
        if drafts > 0 && best.is_none_or(|b| value > b.value) {
            best = Some(Best { chain: *chain, drafts, value });
        }
    }
    best
}

/// How many drafts of `chain` to run, `room` at most, and what they are worth beside `cycle`.
/// `(0, _)` for an empty chain.
fn best_prefix(chain: &Chain, room: usize, costs: &StepCosts, cycle: &Cycle) -> (usize, f64) {
    let mut best = (0, f64::NEG_INFINITY);
    let mut w = Filled { drafts: 0, jumps: 0, tokens: 1.0, runs_on: 0.0 };
    let mut path = 1.0;
    for p in &chain.given[..chain.drafts.min(room)] {
        path *= p;
        w.drafts += 1;
        w.tokens += path;
        // Behind MTP drafts there is nothing to copy.
        w.runs_on = if chain.source == Source::Mtp { 0.0 } else { path };
        let value = cycle.worth(&w, costs);
        if value > best.1 {
            best = (w.drafts, value);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acceptance::{Agreement, Kind};
    use crate::rng::SplitMix64;
    use crate::trace::Mark;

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

    /// The cycle of a drafter with other prices, and its rate in tokens per second.
    fn cycle_of(costs: StepCosts) -> (Cycle, f64) {
        let cycle = HybridDrafter::new(HybridConfig { costs, ..Default::default() }).unwrap().cycle(Some(2));
        (cycle, cycle.rate * 1e3)
    }

    #[test]
    fn the_step_model_s_costs_are_its_steps() {
        let c = StepCosts::of(&StepModel::REFERENCE, Head::Screen);
        for (k, ms) in [14.19, 15.97, 17.61, 19.12, 20.50, 21.78, 22.96, 24.05].into_iter().enumerate() {
            assert!((c.window_ms[k] - ms).abs() < 0.006, "{k} drafts: {}", c.window_ms[k]);
        }
        assert!((c.draft_ms - 0.85).abs() < 0.005 && c.track_ms == c.draft_ms && c.behind_ms == c.draft_ms);
        // The cycle at the published acceptance is version 1's step: 2.054 tokens in 19.31 ms.
        let (cycle, tok_s) = cycle_of(c);
        assert_eq!(cycle.drafts, 2);
        assert!((tok_s - 106.4).abs() < 0.1, "{tok_s} tok/s");
    }

    #[test]
    fn a_step_costs_what_main_measured() {
        let c = StepCosts::default();
        assert_eq!(c, StepCosts::measured());
        for (k, ms) in [14.66, 16.58, 18.49, 20.40, 22.32, 24.23, 26.14, 28.05].into_iter().enumerate() {
            assert!((c.window_ms[k] - ms).abs() < 0.006, "{k} drafts: {}", c.window_ms[k]);
        }
        // The step of a lone stream with its two MTP drafts was timed at 18.45 ms, 411c82a. The line has
        // the drafts in it; the step model's price for them on top would make it 20.19 ms.
        let (cycle, tok_s) = cycle_of(c);
        let model = StepCosts::of(&StepModel::REFERENCE, Head::Screen);
        assert_eq!((cycle.drafts, c.draft_ms, c.track_ms, c.behind_ms), (2, 0.0, 0.0, model.draft_ms));
        assert!((c.window_ms[2] - 18.45).abs() < 0.05 && (tok_s - 111.1).abs() < 0.1, "{} ms, {tok_s} tok/s", c.window_ms[2]);
        assert!((c.window_ms[2] + 2.0 * model.draft_ms - 20.19).abs() < 0.01);
        // Behind a step the drafts are a program of their own, which no line of steps holds.
        assert!((cycle.on_demand_ms - 1.80).abs() < 0.01, "{}", cycle.on_demand_ms);
    }

    /// The figures of docs/V2_SPEC_TREE.md §7.4: the best window of a chain whose every draft holds
    /// with the same probability, what it is worth, and the least probability it is taken at.
    #[test]
    fn section_7_4_what_a_window_is_worth() {
        let d = drafter();
        let chain = |a: f64| Chain { drafts: MAX_WINDOW_DRAFTS, given: [a; MAX_WINDOW_DRAFTS], ..Chain::NONE };
        let best = |a: f64, room: usize, cycle: &Cycle| best_prefix(&chain(a), room, &d.cfg.costs, cycle);
        let beside = d.cycle(Some(2));
        // Probability; then drafts and worth in tokens with room for 3 drafts, and for 7.
        let want = [
            ["0.50", "1 -0.44", "1 -0.44"],
            ["0.60", "2 -0.22", "2 -0.22"],
            ["0.70", "3 +0.13", "4 +0.14"],
            ["0.80", "3 +0.59", "6 +0.90"],
            ["0.90", "3 +1.12", "7 +2.47"],
            ["0.95", "3 +1.41", "7 +3.55"],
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
        for (worth, tokens, probability) in [(mtp_window(2), "0.00", "0.67"), (on_demand, "-0.20", "0.61"), (mtp_window(0), "-0.63", "0.34")] {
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
        for (first, second) in [(0.6501f32, 0.293f32), (0.5205, 0.337)] {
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
    fn an_answer_that_was_predicted_is_drafted_from_its_first_token() {
        let answer = text(5_000, 160);
        let came_of = |d: &HybridDrafter| (d.copies().trace().predicted().accepted, d.copies().trace().predicted().rejected);
        let mut d = drafter();
        d.begin(&text(1_000, 300));
        d.predict(&answer);
        assert_eq!(walk(&mut d, &answer), [7; 20], "a window of 7 drafts at every step, and every draft right");
        assert_eq!(came_of(&d), (160, 0));
        // One that is wrong costs a window. The rest is the MTP drafter's, as without it.
        d.reset();
        d.begin(&text(1_000, 300));
        d.predict(&text(8_000, 160));
        let steps = walk(&mut d, &answer);
        assert_eq!((steps[0], steps[1..].iter().sum::<usize>(), steps.len()), (7, 0, 160));
        assert_eq!(came_of(&d), (0, 160));
        // Told behind some text of its own, a model's thinking, it is what comes next there.
        d.reset();
        d.begin(&text(1_000, 300));
        d.extend(&text(9_000, 500));
        d.predict(&answer);
        assert_eq!(walk(&mut d, &answer), [7; 20]);
        // It ends with its request.
        d.begin(&text(1_000, 300));
        assert_eq!((came_of(&d), walk(&mut d, &answer)), ((0, 0), vec![0; 160]));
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
        let lookup = LookupConfig { capacity: 1 << 14, ..Default::default() };
        let mut d = HybridDrafter::new(HybridConfig { lookup, ..Default::default() }).unwrap();
        let doc = text(1_000, 10_000);
        d.begin(&doc);
        // Every quote is of a part that was never quoted before: all first drafts are of one kind.
        let kind = Kind::matched(Agreement::Sole, Mark::New, 40);
        let sure = d.copies().acceptance().rate(kind);
        assert!(sure > 0.95);
        let quote = |i: usize| &doc[50 * i..50 * i + 48];
        // Text that keeps starting copies and leaving them: long matches stop paying.
        for i in 0..120 {
            d.extend(&quote(i)[..40]);
            d.propose(MTP, &mut [0; 7]);
            d.extend(&[20_000 + i as TokenId]);
        }
        let shut = d.copies().acceptance().rate(kind);
        d.extend(&quote(120)[..40]);
        assert_eq!(d.propose(MTP, &mut [0; 7]), 0, "{sure} before, {shut} now: not proposed");
        // Copies that hold again are noticed although none of them is proposed at first.
        for i in 121..160 {
            d.extend(&[30_000]);
            d.extend(&quote(i)[..40]);
            d.propose(MTP, &mut [0; 7]);
            d.extend(&quote(i)[40..]);
        }
        d.extend(&[30_001]);
        d.extend(&quote(160)[..40]);
        assert!(d.propose(MTP, &mut [0; 7]) > 0, "back at {}", d.copies().acceptance().rate(kind));
    }

    #[test]
    fn a_place_that_varies_is_left_alone_until_it_settles() {
        let mut d = drafter();
        let (key, rest) = (text(1_000, 12), text(2_000, 12));
        d.begin(&[key.as_slice(), &[50], &rest].concat());
        let mut out = [0; 7];
        let mut field = |value: TokenId| {
            d.extend(&key);
            let n = d.propose(MTP, &mut out);
            d.extend(&[value]);
            let behind = d.propose(MTP, &mut out);
            d.extend(&rest);
            (n, behind)
        };
        // Another value every time. Behind it the copy is resumed, once that has held a few times.
        let varies: Vec<_> = (0..40).map(|i| field(60 + i)).collect();
        assert!(varies[20..].iter().all(|&(n, behind)| n == 0 && behind == 7), "{varies:?}");
        // The same value from now on.
        let settles: Vec<_> = (0..12).map(|_| field(500)).collect();
        assert!(settles[4..].iter().all(|&(n, _)| n == 7), "{settles:?}");
    }

    #[test]
    fn occurrences_that_disagree_are_told_from_those_that_agree() {
        // `7 8` is followed by something else each time, `3 4 5` always continues the same way.
        let mut d = drafter();
        d.begin(&[1]);
        for i in 0..60 {
            d.extend(&[100 + i, 7, 8]);
            d.offer();
            d.extend(&[200 + i, 3, 4]);
            d.offer();
            d.extend(&[5, 6, 300 + i]);
        }
        let rate = |agreement, mark| d.copies().acceptance().rate(Kind::matched(agreement, mark, 2));
        let (split, agreed) = (rate(Agreement::Minority, Mark::Changed), rate(Agreement::Unanimous, Mark::Copied));
        assert!(split < 0.1 && agreed > 0.8, "{split} against {agreed}: both are matches of two tokens");
    }

    #[test]
    fn a_reset_drafter_is_a_new_one() {
        let doc = text(1_000, 300);
        let (mut used, mut fresh) = (drafter(), drafter());
        used.begin(&doc);
        walk(&mut used, &doc[..200]);
        (0..40).for_each(|_| used.observe_mtp(0, true));
        assert_eq!((used.mtp_drafts(2), fresh.mtp_drafts(2)), (1, 2));
        used.reset();
        for d in [&mut used, &mut fresh] {
            d.begin(&doc);
        }
        assert_eq!(walk(&mut used, &doc[40..240]), walk(&mut fresh, &doc[40..240]));
        assert_eq!((used.copies().acceptance(), used.mtp, used.room), (fresh.copies().acceptance(), fresh.mtp, fresh.room));
    }

    /// Text that repeats parts of itself, with changes, over few tokens.
    fn patchwork(seed: u64, n: usize) -> Vec<TokenId> {
        let mut rng = SplitMix64(seed);
        let mut t = vec![0; 1];
        while t.len() < n {
            let from = rng.below(t.len() as u64) as usize;
            for i in from..from + 2 + rng.below(12) as usize {
                let copied = t.get(i).copied().filter(|_| rng.below(8) > 0);
                t.push(copied.unwrap_or(rng.below(40) as TokenId));
            }
        }
        t.truncate(n);
        t
    }

    #[test]
    fn without_trees_the_window_is_the_chain() {
        let (mut chains, mut windows) = (drafter(), drafter());
        let text = patchwork(3, 3_000);
        let mut tree = DraftTree::new(0);
        let mut proposed = 0;
        for d in [&mut chains, &mut windows] {
            d.begin(&text[..100]);
        }
        for (at, &t) in text.iter().enumerate().skip(100) {
            let mtp = (at % 3 > 0).then_some([t, 41]);
            let (at_hand, room) = (at / 3 % 3, at % 8);
            let mut out = [0; MAX_WINDOW_DRAFTS];
            let n = chains.propose(mtp.map(|_| MtpBeside { at_hand, most: 2 }), &mut out[..room]);
            let m = windows.propose_tree(mtp.as_ref().map(|d| MtpDrafts { tokens: &d[..at_hand], most: 2 }), room, &mut tree);
            assert_eq!((m, tree.is_chain(), tree.tokens()), (n, true, &[&[text[at - 1]], &out[..n]].concat()[..]));
            proposed += n;
            for d in [&mut chains, &mut windows] {
                d.extend(&[t]);
            }
        }
        assert!(proposed > 2_000, "{proposed}");
        assert_eq!((chains.memory_bytes(), chains.rescues()), (windows.memory_bytes(), None));
    }

    #[test]
    fn a_tree_holds_what_the_two_drafters_disagree_on() {
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        let cfg = HybridConfig { lookup, shape: Shape::Tree, ..Default::default() };
        let prompt = [7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 7, 8];
        let beside = |tokens| Some(MtpDrafts { tokens, most: 2 });
        let mut t = DraftTree::new(0);
        let mut d = HybridDrafter::new(cfg).unwrap();
        d.begin(&prompt);
        assert_eq!(d.propose_tree(beside(&[30, 31]), 7, &mut t), 0, "a match of two is not worth a row beside MTP drafts");
        // Where a row costs next to nothing it is.
        let costs = StepCosts { window_ms: std::array::from_fn(|k| 14.2 + 0.1 * k as f64), jump_ms: 0.0, ..cfg.costs };
        let mut d = HybridDrafter::new(HybridConfig { costs, ..cfg }).unwrap();
        d.begin(&prompt);
        assert_eq!(d.propose_tree(beside(&[30, 31]), 7, &mut t), 7);
        t.validate().unwrap();
        let children: Vec<_> = t.children(0).map(|r| (t.token(r), t.sources(r))).collect();
        assert_eq!(children, [(9, Sources::LOOKUP), (30, Sources::MTP)]);
        // What became of its drafts is seen from the tokens.
        let before = d.mtp_acceptance(0);
        d.extend(&[30, 31, 5]);
        assert!(d.mtp_acceptance(0) > before);
        // They agree: one chain, that goes on where the MTP drafts end.
        d.extend(&[11, 12]);
        assert_eq!(d.propose_tree(beside(&[13, 14]), 7, &mut t), 7);
        assert!(t.sources(1) == Sources::LOOKUP | Sources::MTP && t.sources(3) == Sources::LOOKUP, "{t:?}");
        // Windows of MTP drafts alone are `observe_mtp`'s to tell.
        d.extend(&[50]);
        assert_eq!(d.propose_tree(beside(&[60, 61]), 7, &mut t), 0);
        let before = d.mtp_acceptance(0);
        d.extend(&[60, 61, 62]);
        assert_eq!(d.mtp_acceptance(0), before);
        assert_eq!((d.propose_tree(beside(&[1, 2]), 0, &mut t), t.rows()), (0, 1));
        assert!(d.memory_bytes() > drafter().memory_bytes());
    }

    #[test]
    fn a_reset_drafter_of_trees_is_a_new_one() {
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        // The step model's rows: at what they cost on the device, few of these windows branch.
        let costs = StepCosts::of(&StepModel::REFERENCE, Head::Screen);
        let new = || HybridDrafter::new(HybridConfig { lookup, costs, shape: Shape::Tree, ..Default::default() }).unwrap();
        let run = |d: &mut HybridDrafter, seed: u64| {
            let text = patchwork(seed, 2_000);
            d.begin(&text[..50]);
            let (mut t, mut windows, mut at) = (DraftTree::new(0), vec![], 50);
            while at < text.len() {
                d.propose_tree(Some(MtpDrafts { tokens: &[text[at], 41], most: 2 }), 7.min(text.len() - at - 1), &mut t);
                windows.push((t.tokens().to_vec(), t.parents().to_vec()));
                let step = (1 + at % 3).min(text.len() - at);
                d.extend(&text[at..at + step]);
                at += step;
            }
            windows
        };
        let (mut used, mut fresh) = (new(), new());
        let first = run(&mut used, 1);
        assert!(first.iter().filter(|w| w.1.windows(2).any(|p| p[1] != p[0].wrapping_add(1))).count() > 50, "some of them branch");
        used.reset();
        assert_eq!(run(&mut used, 2), run(&mut fresh, 2));
        assert_eq!(used.rescues(), fresh.rescues());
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
        let mut priors = Priors::default();
        priors.0[0] = f32::NAN;
        assert!(HybridDrafter::new(HybridConfig { priors, ..ok }).is_err());
    }

    /// Nothing emitted is nothing seen, of the lookup drafts, of the branches and of the MTP drafts in the
    /// window.
    #[test]
    fn a_step_without_a_token_teaches_nothing() {
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        let costs = StepCosts::of(&StepModel::REFERENCE, Head::Screen);
        let text = patchwork(5, 1_500);
        for shape in [Shape::Chain, Shape::Joined, Shape::Tree] {
            let [mut told, mut plain] = [(); 2].map(|()| HybridDrafter::new(HybridConfig { lookup, costs, shape, ..Default::default() }).unwrap());
            let (mut a, mut b, mut windows) = (DraftTree::new(0), DraftTree::new(0), 0);
            for d in [&mut told, &mut plain] {
                d.begin(&text[..50]);
            }
            for at in 50..text.len() {
                let mtp = [text[at], 41];
                for (d, t) in [(&mut told, &mut a), (&mut plain, &mut b)] {
                    d.propose_tree(Some(MtpDrafts { tokens: &mtp, most: 2 }), 7, t);
                }
                assert_eq!((a.tokens(), a.parents()), (b.tokens(), b.parents()), "{shape:?} at {at}");
                windows += usize::from(a.drafts() > 0);
                told.extend(&[]);
                for d in [&mut told, &mut plain] {
                    d.extend(&text[at..=at]);
                }
            }
            assert!(windows > 200, "{shape:?}: {windows}");
            assert_eq!((told.mtp, told.rescues()), (plain.mtp, plain.rescues()), "{shape:?}");
            assert_eq!(told.copies().acceptance(), plain.copies().acceptance(), "{shape:?}");
        }
    }

    /// The last window of a request has little room, and says nothing of the next one's.
    #[test]
    fn a_sequence_does_not_begin_where_the_last_one_ended() {
        let doc = text(1_000, 300);
        for forget in [|d: &mut HybridDrafter| d.begin(&text(1_000, 300)), |d: &mut HybridDrafter| d.reset()] {
            let mut d = drafter();
            d.begin(&doc);
            d.extend(&doc[40..80]);
            assert_eq!((d.propose(MTP, &mut [0; 1]), d.proposal().drafts), (1, 1));
            forget(&mut d);
            assert_eq!((d.proposal(), d.room), (&Chain::NONE, 7), "no window was proposed for it yet");
            d.begin(&doc);
            // The copy runs, and pays from two drafts on.
            d.extend(&doc[40..80]);
            assert_eq!(d.mtp_on_demand(2), 0);
        }
    }

    /// The tokens tell of the drafts of the window that was proposed last, and of no other.
    #[test]
    fn a_window_that_was_asked_for_again_is_the_one_that_counts() {
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        let costs = StepCosts { window_ms: std::array::from_fn(|k| 14.2 + 0.1 * k as f64), jump_ms: 0.0, ..Default::default() };
        let mut d = HybridDrafter::new(HybridConfig { lookup, costs, shape: Shape::Tree, ..Default::default() }).unwrap();
        d.begin(&[7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 7, 8]);
        let mut t = DraftTree::new(0);
        assert_eq!(d.propose_tree(Some(MtpDrafts { tokens: &[30, 31], most: 2 }), 7, &mut t), 7);
        assert!(t.child_with_token(0, 30).is_some_and(|row| t.sources(row) == Sources::MTP));
        // The caller has no room for a tree after all: a chain of lookup drafts, or none, runs instead.
        d.propose(MTP, &mut [0; 7]);
        let before = d.mtp;
        d.extend(&[30, 31, 5]);
        assert_eq!(d.mtp, before, "it held none of the MTP drafts: `observe_mtp` tells of those");
    }
}

//! Offline replay (docs/V2_SPEC_TREE.md §8): what the lookup drafter would have drafted on a
//! recorded token sequence, and what the step model makes of it.
//!
//! Under the equality rule a draft is accepted exactly when it is the token the trunk emits, so a
//! transcript of emitted tokens is all that is needed to know which lookup drafts a run would
//! have accepted: no model, no device. The replay walks the transcript step by step as the engine
//! would — draft from the index, accept the leading drafts that match the recording, emit one
//! bonus token, push what was emitted — and adds up the step times of [`StepModel`].
//!
//! The drafts are those of [`LookupDrafter`], the engine's host drafter: the replay asks it for
//! a chain before each step and reports what the recording accepted, as the engine does after
//! verification.
//!
//! The acceptance it reports is measured on the transcript it is given. The tokens per second
//! are the step model's and so are `[ESTIMATE]`.
//!
//! [`replay_hybrid`] does the same for [`HybridDrafter`], and [`replay_hybrid_at`] where the steps
//! take other times than the drafter goes by. What the MTP drafter would have drafted needs the
//! model: [`SimulatedMtp`] stands in for it, right as often on a copy as anywhere or, as a
//! [`StandIn`], more often, and what depends on it is `[ESTIMATE]` too.
//! [`replay_mtp`] is the MTP drafter alone, to compare with, and [`replay_trees`] the same drafter
//! with windows that may branch. With feature `engine`, `replay_engine` runs requests side by side on the
//! streams of an engine, whose own code picks the windows.
pub use crate::drafter::DraftPolicy;
use crate::drafter::{LookupDrafter, MIN_MATCH};
use crate::hybrid::{HybridDrafter, MtpBeside, MtpDrafts, StepCosts, MAX_WINDOW_DRAFTS};
use crate::lookup::{LookupConfig, LookupIndex, LEN_BUCKETS};
use crate::projection::{Drafter, Head, Link, StepModel, Window};
use crate::rng::{uniform_at, SplitMix64};
use crate::tree::DraftTree;
use crate::{Position, SpecError, TokenId, MAX_ROWS};

mod batch;
#[cfg(feature = "engine")]
mod engine;
pub use batch::{BatchReport, Request, Served};
#[cfg(feature = "engine")]
pub use engine::{replay_engine, Steps};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayConfig {
    /// Tokens of the sequence that are the prompt: indexed, not emitted. At least 1.
    pub prompt_tokens: usize,
    /// The most drafts per step (at most 63).
    pub max_drafts: usize,
    pub policy: DraftPolicy,
    pub lookup: LookupConfig,
    /// The shortest match drafted from ([`LookupDrafter::with_min_match`]).
    pub min_match: u32,
    pub model: StepModel,
    pub head: Head,
    /// `Some`: the steps are timed at TP = 2 over this link ([`StepModel::tp2_step_ms`]).
    pub link: Option<Link>,
    /// `Some`: the steps are timed by these and not by the model. On one Spark, up to 7 drafts.
    pub costs: Option<StepCosts>,
}

impl ReplayConfig {
    /// Seven drafts at most (the 8 rows one launch holds), fixed, on the reference step model
    /// and one Spark.
    pub fn new(prompt_tokens: usize) -> Self {
        ReplayConfig {
            prompt_tokens,
            max_drafts: 7,
            policy: DraftPolicy::Fixed,
            lookup: LookupConfig::default(),
            min_match: MIN_MATCH,
            model: StepModel::REFERENCE,
            head: Head::Screen,
            link: None,
            costs: None,
        }
    }

    fn validate(&self) -> Result<(), SpecError> {
        if self.max_drafts >= MAX_ROWS {
            return Err(SpecError::Config("at most 63 drafts per step"));
        }
        if self.costs.is_some() && (self.max_drafts > MAX_WINDOW_DRAFTS || self.link.is_some()) {
            return Err(SpecError::Config("step costs are of up to 7 drafts on one Spark"));
        }
        Ok(())
    }

    /// Modelled time in ms of a step whose window is row 0 and a chain of `drafts` lookup drafts.
    pub fn step_ms(&self, drafts: usize) -> f64 {
        if let Some(costs) = &self.costs {
            return costs.window_ms[drafts];
        }
        let w = Window::chain(drafts);
        match &self.link {
            Some(link) => self.model.tp2_step_ms(&w, Drafter::None, self.head, link),
            None => self.model.step_ms(&w, Drafter::None, self.head),
        }
    }

    /// Modelled time in ms that one MTP draft step adds to a step.
    pub fn draft_step_ms(&self) -> f64 {
        if let Some(costs) = &self.costs {
            return costs.draft_ms;
        }
        let w = Window::chain(2);
        let ms = |drafter| match &self.link {
            Some(link) => self.model.tp2_step_ms(&w, drafter, self.head, link),
            None => self.model.step_ms(&w, drafter, self.head),
        };
        ms(Drafter::Mtp { steps: 1 }) - ms(Drafter::None)
    }
}

/// What a replay measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayReport {
    /// Emitted tokens: the sequence after its prompt.
    pub emitted: u64,
    pub steps: u64,
    /// Steps that carried at least one draft, the tokens they emitted and their modelled time.
    pub draft_steps: u64,
    pub draft_tokens: u64,
    pub draft_ms: f64,
    /// Modelled time of the steps without a draft (one token each).
    pub plain_ms: f64,
    /// Steps without a draft right after a step with one. Beside the MTP drafter such a step has
    /// no MTP drafts at hand, because the step before made none, unless they are made on demand:
    /// [`HybridDrafter`] asks the engine for them, [`LookupDrafter`] does not.
    pub resumes: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Rows over all steps.
    pub rows: u64,
    /// Drafts proposed and accepted at each depth (index 0 is depth 1).
    pub drafted_by_depth: [u64; MAX_ROWS],
    pub accepted_by_depth: [u64; MAX_ROWS],
    /// `(accepted, verified)` drafts by bucket of match length.
    pub by_match_len: [(u64, u64); LEN_BUCKETS],
}

impl ReplayReport {
    /// Tokens committed per step.
    pub fn mean_a(&self) -> f64 {
        self.emitted as f64 / self.steps.max(1) as f64
    }

    /// Accepted ÷ drafted.
    pub fn acceptance_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    /// Share of the steps that had a lookup draft.
    pub fn coverage(&self) -> f64 {
        self.draft_steps as f64 / self.steps.max(1) as f64
    }

    /// Mean rows per step.
    pub fn mean_rows(&self) -> f64 {
        self.rows as f64 / self.steps.max(1) as f64
    }

    /// Tokens per second with the lookup drafter alone `[ESTIMATE]`: steps without a match emit
    /// one token.
    pub fn tok_s(&self) -> f64 {
        self.emitted as f64 * 1e3 / (self.draft_ms + self.plain_ms).max(f64::MIN_POSITIVE)
    }

    /// Tokens per second when the tokens no lookup draft covered come from steps of another
    /// drafter instead, each `step_ms` long and committing `tokens_per_step` `[ESTIMATE]`: the MTP
    /// drafter is 19.31 ms on the step model and 2.054 tokens. `upkeep_ms` is what every step with
    /// lookup drafts spends so that the other drafter can draft a later step: the MTP block keeps
    /// KV rows of its own for the positions a step commits, which costs at most one draft step
    /// ([`ReplayConfig::draft_step_ms`]). It assumes that drafter does as well on those tokens as
    /// on average, which only a run on the device can tell.
    pub fn blended_tok_s(&self, step_ms: f64, tokens_per_step: f64, upkeep_ms: f64) -> f64 {
        let plain_tokens = (self.emitted - self.draft_tokens) as f64;
        let ms = self.draft_ms + self.draft_steps as f64 * upkeep_ms + plain_tokens / tokens_per_step * step_ms;
        self.emitted as f64 * 1e3 / ms.max(f64::MIN_POSITIVE)
    }

    /// [`blended_tok_s`](Self::blended_tok_s) as the engine runs [`LookupDrafter`], which has no
    /// MTP drafts made on demand (docs/V2_SPEC_TREE.md §7.4): each step that resumes the other
    /// drafter after lookup drafts ([`resumes`](Self::resumes)) emits one token in `resume_ms`,
    /// the drafts it runs for the next step included `[ESTIMATE]`.
    pub fn blended_tok_s_without_on_demand(&self, step_ms: f64, tokens_per_step: f64, upkeep_ms: f64, resume_ms: f64) -> f64 {
        let plain_tokens = (self.emitted - self.draft_tokens - self.resumes) as f64;
        let ms = self.draft_ms + self.draft_steps as f64 * upkeep_ms + self.resumes as f64 * resume_ms + plain_tokens / tokens_per_step * step_ms;
        self.emitted as f64 * 1e3 / ms.max(f64::MIN_POSITIVE)
    }
}

impl ReplayConfig {
    /// The drafter this configuration replays: a fresh index, `max_drafts`, the policy over the
    /// step model's times.
    pub fn drafter(&self) -> Result<LookupDrafter, SpecError> {
        self.validate()?;
        let d = LookupDrafter::new(self.lookup, self.max_drafts)?.with_min_match(self.min_match);
        match self.policy {
            DraftPolicy::Fixed => Ok(d),
            DraftPolicy::Economic => {
                let mut step_ms = [0.0f64; MAX_ROWS];
                for (k, ms) in step_ms[..=self.max_drafts].iter_mut().enumerate() {
                    *ms = self.step_ms(k);
                }
                d.economic(&step_ms[..=self.max_drafts])
            }
        }
    }
}

/// Replays `tokens` (prompt, then the tokens the model emitted) through a fresh
/// [`LookupDrafter`].
pub fn replay(tokens: &[TokenId], cfg: &ReplayConfig) -> Result<ReplayReport, SpecError> {
    if cfg.prompt_tokens == 0 || cfg.prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    let mut drafter = cfg.drafter()?;
    drafter.begin(&tokens[..cfg.prompt_tokens]);
    replay_with(&mut drafter, tokens, cfg)
}

/// [`replay`] through `drafter`, which has indexed the prompt: its calibration carries over from
/// earlier sequences, as it does from one request to the next in an engine slot.
pub fn replay_with(drafter: &mut LookupDrafter, tokens: &[TokenId], cfg: &ReplayConfig) -> Result<ReplayReport, SpecError> {
    if cfg.prompt_tokens == 0 || cfg.prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    cfg.validate()?;
    let max_drafts = cfg.max_drafts.min(drafter.max_drafts());
    let observed_before: [(u64, u64); LEN_BUCKETS] = std::array::from_fn(|b| drafter.index().calibrator().observed(b));
    let mut rep = ReplayReport {
        emitted: 0,
        steps: 0,
        draft_steps: 0,
        draft_tokens: 0,
        draft_ms: 0.0,
        plain_ms: 0.0,
        resumes: 0,
        drafted: 0,
        accepted: 0,
        rows: 0,
        drafted_by_depth: [0; MAX_ROWS],
        accepted_by_depth: [0; MAX_ROWS],
        by_match_len: [(0, 0); LEN_BUCKETS],
    };
    let mut drafted_last = false;
    let mut step_ms = [0.0f64; MAX_ROWS];
    for (k, ms) in step_ms[..=max_drafts].iter_mut().enumerate() {
        *ms = cfg.step_ms(k);
    }
    let mut drafts = [0 as TokenId; MAX_ROWS];
    let mut pos = cfg.prompt_tokens;
    while pos < tokens.len() {
        let left = tokens.len() - pos;
        // A draft past the end of the recording could not be checked.
        let room = max_drafts.min(left - 1);
        let n = drafter.propose(&mut drafts[..room]);
        let accepted = drafts[..n].iter().zip(&tokens[pos..]).take_while(|(d, t)| d == t).count();
        let emitted = accepted + 1;
        drafter.observe(accepted, accepted < n);
        drafter.extend(&tokens[pos..pos + emitted]);
        pos += emitted;
        rep.steps += 1;
        rep.emitted += emitted as u64;
        rep.rows += 1 + n as u64;
        rep.drafted += n as u64;
        rep.accepted += accepted as u64;
        for d in 0..n {
            rep.drafted_by_depth[d] += 1;
            rep.accepted_by_depth[d] += (d < accepted) as u64;
        }
        if n > 0 {
            rep.draft_steps += 1;
            rep.draft_tokens += emitted as u64;
            rep.draft_ms += step_ms[n];
        } else {
            rep.plain_ms += step_ms[0];
            rep.resumes += drafted_last as u64;
        }
        drafted_last = n > 0;
    }
    for (b, slot) in rep.by_match_len.iter_mut().enumerate() {
        let (a, v) = drafter.index().calibrator().observed(b);
        *slot = (a - observed_before[b].0, v - observed_before[b].1);
    }
    Ok(rep)
}

/// A stand-in for the stock MTP drafter, which a replay cannot run: its drafts are right with a
/// fixed probability by depth, drawn from the position of the text they are for, so that every
/// policy over one text meets the same drafter. The real one is right more often where the text copies
/// itself, which is where lookup drafts are right as well: [`StandIn`] is one that is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimulatedMtp {
    /// Of the first draft, and of the second where the first is right.
    pub acceptance: [f32; 2],
    pub seed: u64,
}

impl SimulatedMtp {
    /// The acceptance of the stock drafter as SPEC.md §4.3 has it, live: 2.054 tokens per step.
    pub const LIVE: SimulatedMtp = SimulatedMtp { acceptance: [0.6501, 0.6214], seed: 0 };

    /// How many of `drafts` drafts for the tokens from `position` on are right.
    pub fn right(&self, position: Position, drafts: usize) -> usize {
        self.held(position, drafts, |i| self.acceptance[i])
    }

    fn held(&self, position: Position, drafts: usize, acceptance: impl Fn(usize) -> f32) -> usize {
        let held = |&i: &usize| uniform_at(self.seed, 2 * position + i as u64) < acceptance(i);
        (0..drafts.min(self.acceptance.len())).take_while(held).count()
    }

    /// No token of any vocabulary: a wrong draft of this drafter is never the lookup drafter's too.
    pub const WRONG_TOKEN: TokenId = TokenId::MAX;
}

/// A [`SimulatedMtp`] that need not be right as often on a copy as elsewhere. [`FITTED`](Self::FITTED) is
/// the better likeness. [`LIVE`](Self::LIVE) is as good on every text, so a lookup drafter gains more
/// beside it than it can hope for. Both have the same draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StandIn {
    pub mtp: SimulatedMtp,
    /// The acceptance of drafts for tokens that the text copies from itself ([`copied_tokens`]). `None`
    /// where that makes no difference.
    pub copied: Option<[f32; 2]>,
}

impl From<SimulatedMtp> for StandIn {
    fn from(mtp: SimulatedMtp) -> Self {
        StandIn { mtp, copied: None }
    }
}

impl StandIn {
    pub const LIVE: StandIn = StandIn { mtp: SimulatedMtp::LIVE, copied: None };

    /// The stock drafter as the baseline's logs have it `[ESTIMATE]`, fitted to 349,677 windows
    /// ([`AtCopies`](crate::census::AtCopies), docs/V2_LOOKUP_ACCEPTANCE.md §4.5): 92.4 % of its first
    /// drafts are right where the text copies itself and 63.6 % elsewhere, and of the second ones behind
    /// those 90.2 % and 52.8 %.
    pub const FITTED: StandIn = StandIn { mtp: SimulatedMtp { acceptance: [0.636, 0.528], seed: 0 }, copied: Some([0.924, 0.902]) };

    /// The same drafter with other draws.
    pub fn seeded(self, seed: u64) -> Self {
        StandIn { mtp: SimulatedMtp { seed, ..self.mtp }, ..self }
    }

    /// The same drafter with the draws of request `i`: every request has its own, and every seed.
    pub fn of_request(self, i: usize) -> Self {
        self.seeded(self.mtp.seed << 32 | i as u64)
    }

    /// Its drafts for `tokens`, of which the first `prompt_tokens` are given.
    pub fn over(self, tokens: &[TokenId], prompt_tokens: usize) -> SimulatedDrafts {
        SimulatedDrafts { of: self, copied: if self.copied.is_some() { copied_tokens(tokens, prompt_tokens) } else { vec![] } }
    }
}

/// What a [`StandIn`] drafts for one text.
#[derive(Debug, Clone)]
pub struct SimulatedDrafts {
    of: StandIn,
    /// Of every token, where that makes a difference.
    copied: Vec<bool>,
}

impl SimulatedDrafts {
    /// How many of `drafts` drafts for the tokens from `position` on are right.
    pub fn right(&self, position: usize, drafts: usize) -> usize {
        self.of.mtp.held(position as Position, drafts, |i| match self.of.copied {
            Some(copied) if self.copied.get(position + i) == Some(&true) => copied[i],
            _ => self.of.mtp.acceptance[i],
        })
    }

    /// The drafts themselves for the tokens `ahead`, the first of which is at `position`: as many as
    /// `out` holds. One that is wrong is [`SimulatedMtp::WRONG_TOKEN`].
    pub fn drafts(&self, position: usize, ahead: &[TokenId], out: &mut [TokenId]) {
        let right = self.right(position, out.len());
        out.fill(SimulatedMtp::WRONG_TOKEN);
        out[..right].copy_from_slice(&ahead[..right]);
    }
}

/// Of every token of a text, whether it is part of a copy: the longest match before it, of 4 tokens or
/// more, was followed by it. None of the first `prompt_tokens` is.
pub fn copied_tokens(tokens: &[TokenId], prompt_tokens: usize) -> Vec<bool> {
    let mut index = LookupIndex::new(LookupConfig::default()).expect("the default sizes");
    let prompt = prompt_tokens.min(tokens.len());
    index.extend(&tokens[..prompt]);
    let mut copied = vec![false; prompt];
    copied.extend(tokens[prompt..].iter().map(|&t| {
        let said = index.longest_match().filter(|m| m.len >= 4).and_then(|m| index.token(m.source));
        index.push(t);
        said == Some(t)
    }));
    copied
}

/// Steps whose window held drafts of one drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Windows {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
}

impl Windows {
    fn add(&mut self, drafted: usize, accepted: usize) {
        self.steps += 1;
        self.drafted += drafted as u64;
        self.accepted += accepted as u64;
    }

    /// Accepted ÷ drafted.
    pub fn acceptance_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    /// Tokens per step of these: the accepted drafts and one more.
    pub fn tokens_per_step(&self) -> f64 {
        1.0 + self.accepted as f64 / self.steps.max(1) as f64
    }
}

/// What [`replay_hybrid`] counted, over every sequence it was given.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HybridReport {
    pub lookup: Windows,
    pub mtp: Windows,
    /// Steps without a draft: one token each.
    pub plain: u64,
    /// Programs that made MTP drafts behind a step of lookup drafts.
    pub on_demand: u64,
    /// `depths[n]`: steps with `n` lookup drafts.
    pub depths: [u64; MAX_WINDOW_DRAFTS + 1],
    /// Modelled time of the steps and of those programs.
    pub ms: f64,
}

impl HybridReport {
    pub fn steps(&self) -> u64 {
        self.lookup.steps + self.mtp.steps + self.plain
    }

    /// Tokens the steps emitted.
    pub fn emitted(&self) -> u64 {
        self.steps() + self.lookup.accepted + self.mtp.accepted
    }

    pub fn tokens_per_step(&self) -> f64 {
        self.emitted() as f64 / self.steps().max(1) as f64
    }

    /// Tokens per second under the drafter's step costs `[ESTIMATE]`.
    pub fn tok_s(&self) -> f64 {
        self.emitted() as f64 * 1e3 / self.ms.max(f64::MIN_POSITIVE)
    }
}

/// Replays `tokens`, whose first `prompt_tokens` `drafter` has indexed, as the engine runs a
/// request beside the MTP drafter, `mtp` standing in for it (docs/V2_SPEC_TREE.md §7.4): the same
/// calls with the same arguments in the same order (`hybrid_drafter.rs` HD-11). `None` replays a
/// request that runs without it: then only the lookup drafter drafts, and only its time is a model.
///
/// The first token after the prompt is the prefill's, and in no step. The counts are added to
/// `into`; what the drafter learns stays with it, as from one request of an engine slot to the next.
pub fn replay_hybrid(
    drafter: &mut HybridDrafter,
    tokens: &[TokenId],
    prompt_tokens: usize,
    mtp: Option<impl Into<StandIn>>,
    into: &mut HybridReport,
) -> Result<(), SpecError> {
    let costs = drafter.config().costs;
    replay_hybrid_at(&costs, drafter, tokens, prompt_tokens, mtp, into)
}

/// [`replay_hybrid`] on a device whose steps take `costs`, whatever the drafter takes them to cost
/// ([`HybridConfig::costs`](crate::HybridConfig::costs)): what prices that are off lose.
pub fn replay_hybrid_at(
    costs: &StepCosts,
    drafter: &mut HybridDrafter,
    tokens: &[TokenId],
    prompt_tokens: usize,
    mtp: Option<impl Into<StandIn>>,
    into: &mut HybridReport,
) -> Result<(), SpecError> {
    let simulated = mtp.map(|m| m.into().over(tokens, prompt_tokens));
    let mut drafts = [0 as TokenId; MAX_WINDOW_DRAFTS];
    replay_steps(costs, drafter, tokens, prompt_tokens, simulated.as_ref(), into, |d, beside, room, at| {
        let n = d.propose(beside, &mut drafts[..room]);
        let accepted = drafts[..n].iter().zip(&tokens[at..]).take_while(|(d, t)| d == t).count();
        HostWindow { drafts: n, accepted, ms: costs.window_ms[n] }
    })
}

/// What [`replay_trees`] counted.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TreeReport {
    /// As for chains; `lookup` are the windows of host drafts, whatever else is in them.
    pub steps: HybridReport,
    /// Windows with more than one path, and the rows in them whose parent is not the row before.
    pub branched: u64,
    pub jumps: u64,
    /// Windows of which another path than the first one was accepted.
    pub rescued: u64,
}

/// [`replay_hybrid`] with windows that may branch ([`HybridDrafter::propose_tree`]), on a backend
/// that runs them. Of the drafter's [`Shape`](crate::shape::Shape), chains count as they do there.
pub fn replay_trees(
    drafter: &mut HybridDrafter,
    tokens: &[TokenId],
    prompt_tokens: usize,
    mtp: Option<impl Into<StandIn>>,
    into: &mut TreeReport,
) -> Result<(), SpecError> {
    let costs = drafter.config().costs;
    let simulated = mtp.map(|m| m.into().over(tokens, prompt_tokens));
    let mut tree = DraftTree::new(0);
    let TreeReport { steps, branched, jumps, rescued } = into;
    replay_steps(&costs, drafter, tokens, prompt_tokens, simulated.as_ref(), steps, |d, beside, room, at| {
        let mut ids = [0 as TokenId; MAX_WINDOW_DRAFTS];
        let at_hand = &mut ids[..beside.map_or(0, |b| b.at_hand)];
        if let Some(m) = &simulated {
            m.drafts(at, &tokens[at..], at_hand);
        }
        let n = d.propose_tree(beside.map(|b| MtpDrafts { tokens: at_hand, most: b.most }), room, &mut tree);
        let (mut row, mut accepted) = (0, 0);
        while let Some(next) = tree.child_with_token(row, tokens[at + accepted]) {
            (row, accepted) = (next, accepted + 1);
        }
        *branched += u64::from(tree.jumps() > 0);
        *jumps += tree.jumps() as u64;
        *rescued += u64::from(row != accepted);
        HostWindow { drafts: n, accepted, ms: costs.window_ms[n] + tree.jumps() as f64 * costs.jump_ms }
    })
}

/// A window of host drafts that ran; none when it holds none.
struct HostWindow {
    drafts: usize,
    accepted: usize,
    /// Without the MTP block.
    ms: f64,
}

/// The steps of a request, on a device where they take `costs`. `host(drafter, MTP drafter beside the
/// step, room, position of the next token)` proposes and verifies the step's window of host drafts.
fn replay_steps(
    costs: &StepCosts,
    drafter: &mut HybridDrafter,
    tokens: &[TokenId],
    prompt_tokens: usize,
    mtp: Option<&SimulatedDrafts>,
    into: &mut HybridReport,
    mut host: impl FnMut(&mut HybridDrafter, Option<MtpBeside>, usize, usize) -> HostWindow,
) -> Result<(), SpecError> {
    if prompt_tokens == 0 || prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    if prompt_tokens == tokens.len() {
        return Ok(());
    }
    let max_drafts = drafter.config().max_drafts;
    // The most drafts the MTP drafter may make for a window that is to emit at most `left` tokens.
    let most = |left: usize| if mtp.is_some() { left.saturating_sub(1).min(SimulatedMtp::LIVE.acceptance.len()) } else { 0 };
    // The prefill's program drafts as a step's does, for the window behind the token it emits.
    let mut at_hand = drafter.mtp_drafts(most(tokens.len() - prompt_tokens - 1));
    drafter.extend(&tokens[prompt_tokens..=prompt_tokens]);
    let mut at = prompt_tokens + 1;
    while at < tokens.len() {
        let left = tokens.len() - at;
        let (k, next) = (at_hand.min(left - 1), most(left - 1));
        let window = host(drafter, mtp.map(|_| MtpBeside { at_hand: k, most: next }), max_drafts.min(left - 1), at);
        let accepted;
        if window.drafts > 0 {
            accepted = window.accepted;
            into.lookup.add(window.drafts, accepted);
            into.depths[window.drafts] += 1;
            into.ms += window.ms + if mtp.is_some() { costs.track_ms } else { 0.0 };
            drafter.extend(&tokens[at..=at + accepted]);
            at_hand = drafter.mtp_on_demand(most(left - accepted - 1));
            if at_hand > 0 {
                into.on_demand += 1;
                into.ms += at_hand as f64 * costs.behind_ms + costs.on_demand_ms;
            }
        } else {
            at_hand = drafter.mtp_drafts(next);
            accepted = mtp.map_or(0, |m| m.right(at, k));
            if k > 0 {
                into.mtp.add(k, accepted);
                drafter.observe_mtp(accepted, accepted < k);
            } else {
                into.plain += 1;
            }
            into.ms += costs.window_ms[k];
            if mtp.is_some() {
                into.ms += if at_hand > 0 { at_hand as f64 * costs.draft_ms } else { costs.track_ms };
            }
            drafter.extend(&tokens[at..=at + accepted]);
        }
        at += accepted + 1;
    }
    Ok(())
}

/// Replays `tokens` as the engine runs a request with the stock MTP drafter alone: two drafts in
/// every step, `mtp` standing in for the drafter, the same accounts as [`replay_hybrid`]'s. A draft
/// for a position is right in both replays or in neither, so what one gains on the other is not the
/// luck of the draws.
pub fn replay_mtp(tokens: &[TokenId], prompt_tokens: usize, mtp: impl Into<StandIn>, costs: &StepCosts, into: &mut HybridReport) -> Result<(), SpecError> {
    if prompt_tokens == 0 || prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    let mtp = mtp.into().over(tokens, prompt_tokens);
    let most = |left: usize| left.saturating_sub(1).min(mtp.of.mtp.acceptance.len());
    // The first token is the prefill's, whose program makes the drafts of the first step.
    let mut at = prompt_tokens + 1;
    let mut at_hand = most(tokens.len().saturating_sub(at));
    while at < tokens.len() {
        let left = tokens.len() - at;
        let (k, next) = (at_hand.min(left - 1), most(left - 1));
        let accepted = mtp.right(at, k);
        if k > 0 {
            into.mtp.add(k, accepted);
        } else {
            into.plain += 1;
        }
        into.ms += costs.window_ms[k] + if next > 0 { next as f64 * costs.draft_ms } else { costs.track_ms };
        (at, at_hand) = (at + accepted + 1, next);
    }
    Ok(())
}

/// How often the first lookup draft is the next token, position by position and whatever K is:
/// `(positions with a match, of which the draft was right, positions)` over the emitted part.
pub fn next_token_hits(tokens: &[TokenId], prompt_tokens: usize, lookup: LookupConfig) -> Result<(u64, u64, u64), SpecError> {
    if prompt_tokens == 0 || prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    let mut ix = LookupIndex::new(lookup)?;
    ix.extend(&tokens[..prompt_tokens]);
    let (mut matched, mut right) = (0u64, 0u64);
    let mut next = [(0, 0.0f32); 1];
    for &t in &tokens[prompt_tokens..] {
        if ix.draft(&mut next) == 1 {
            matched += 1;
            right += (next[0].0 == t) as u64;
        }
        ix.push(t);
    }
    Ok((matched, right, (tokens.len() - prompt_tokens) as u64))
}

/// Synthetic token sequences with the repetition structure of four kinds of text. They exercise
/// the index and the replay; they say nothing about the acceptance of real transcripts.
pub mod synth {
    use super::*;

    /// A sequence and how many of its first tokens are the prompt.
    pub type Sequence = (Vec<TokenId>, usize);

    const VOCAB: u64 = 50_000;

    /// An answer that quotes a retrieved document: the prompt is `doc_len` random tokens, the
    /// output alternates a few new tokens with a span of `span_len` tokens copied from the
    /// document, each copied token replaced by a new one with probability `noise`.
    pub fn quoting(seed: u64, doc_len: usize, spans: usize, span_len: usize, noise: f64) -> Sequence {
        let mut rng = SplitMix64(seed);
        let mut t: Vec<TokenId> = (0..doc_len).map(|_| rng.below(VOCAB) as TokenId).collect();
        for _ in 0..spans {
            for _ in 0..2 + rng.below(4) {
                t.push(rng.below(VOCAB) as TokenId);
            }
            let from = rng.below((doc_len - span_len) as u64) as usize;
            for k in 0..span_len {
                let copied = t[from + k];
                t.push(if rng.unit() < noise { rng.below(VOCAB) as TokenId } else { copied });
            }
        }
        (t, doc_len)
    }

    /// Records of one schema, as a tool emits JSON: every record repeats the same keys and
    /// punctuation around values that are an enumeration, a number or free text. The prompt holds
    /// two records.
    pub fn records(seed: u64, records: usize, fields: usize) -> Sequence {
        let mut rng = SplitMix64(seed);
        let (open, close, colon, comma, quote) = (1, 2, 3, 4, 5);
        let keys: Vec<Vec<TokenId>> = (0..fields).map(|_| (0..1 + rng.below(3)).map(|_| 100 + rng.below(2_000) as TokenId).collect()).collect();
        let enums: Vec<Vec<TokenId>> = (0..fields).map(|_| (0..2 + rng.below(4)).map(|_| 3_000 + rng.below(500) as TokenId).collect()).collect();
        let mut t = vec![];
        let mut prompt = 0;
        for r in 0..records + 2 {
            if r == 2 {
                prompt = t.len();
            }
            t.push(open);
            for f in 0..fields {
                t.push(quote);
                t.extend(&keys[f]);
                t.extend([quote, colon]);
                match f % 3 {
                    0 => t.push(enums[f][rng.below(enums[f].len() as u64) as usize]),
                    1 => t.extend((0..1 + rng.below(2)).map(|_| 10_000 + rng.below(1_000) as TokenId)),
                    _ => {
                        t.push(quote);
                        t.extend((0..2 + rng.below(4)).map(|_| 20_000 + rng.below(20_000) as TokenId));
                        t.push(quote);
                    }
                }
                t.push(if f + 1 == fields { close } else { comma });
            }
        }
        (t, prompt)
    }

    /// Statements over a small set of identifiers, as code has them: calls, assignments and
    /// blocks from a few templates, with identifiers drawn from a skewed distribution. The prompt
    /// is the first fifth.
    pub fn code(seed: u64, statements: usize) -> Sequence {
        let mut rng = SplitMix64(seed);
        let (lp, rp, semi, eq, dot, comma, lb, rb, kw_if, kw_let, kw_ret) = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        let idents: Vec<TokenId> = (0..60).map(|_| 1_000 + rng.below(30_000) as TokenId).collect();
        // Skewed: the square of a uniform variate favours the first identifiers.
        let ident = |rng: &mut SplitMix64| idents[(rng.unit() * rng.unit() * idents.len() as f64) as usize];
        let mut t = vec![];
        for _ in 0..statements {
            match rng.below(5) {
                0 => {
                    let (a, b, c) = (ident(&mut rng), ident(&mut rng), ident(&mut rng));
                    t.extend([kw_let, a, eq, b, dot, c, lp, rp, semi]);
                }
                1 => {
                    let (a, b, c) = (ident(&mut rng), ident(&mut rng), ident(&mut rng));
                    t.extend([a, lp, b, comma, c, rp, semi]);
                }
                2 => {
                    let (a, b) = (ident(&mut rng), ident(&mut rng));
                    t.extend([kw_if, lp, a, dot, b, lp, rp, rp, lb, kw_ret, a, semi, rb]);
                }
                3 => {
                    let (a, b) = (ident(&mut rng), ident(&mut rng));
                    t.extend([a, dot, b, eq, a, dot, b, lp, rp, semi]);
                }
                _ => {
                    // The idiom every file has: the same line again.
                    t.extend([idents[0], dot, idents[1], lp, idents[2], rp, semi]);
                }
            }
        }
        let prompt = (t.len() / 5).max(1);
        (t, prompt)
    }

    /// Tokens with no structure: nothing here can be drafted from the sequence.
    pub fn prose(seed: u64, len: usize) -> Sequence {
        let mut rng = SplitMix64(seed);
        ((0..len).map(|_| rng.below(VOCAB) as TokenId).collect(), (len / 5).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::economic_prefix;
    use crate::hybrid::HybridConfig;
    use crate::shape::Shape;

    fn run(seq: &synth::Sequence, policy: DraftPolicy) -> ReplayReport {
        replay(&seq.0, &ReplayConfig { policy, ..ReplayConfig::new(seq.1) }).unwrap()
    }

    fn check_accounts(rep: &ReplayReport, seq: &synth::Sequence) {
        assert_eq!(rep.emitted as usize, seq.0.len() - seq.1, "every token after the prompt is emitted once");
        assert_eq!(rep.emitted, rep.steps + rep.accepted, "a step emits its accepted drafts and one bonus token");
        assert_eq!(rep.rows, rep.steps + rep.drafted);
        assert_eq!((rep.drafted_by_depth.iter().sum::<u64>(), rep.accepted_by_depth.iter().sum::<u64>()), (rep.drafted, rep.accepted));
        assert!(rep.accepted_by_depth.iter().zip(&rep.drafted_by_depth).all(|(a, d)| a <= d));
        assert!(rep.accepted_by_depth.windows(2).all(|w| w[1] <= w[0]), "a draft is accepted only below an accepted draft");
        let verified: u64 = rep.by_match_len.iter().map(|b| b.1).sum();
        assert!(rep.by_match_len.iter().map(|b| b.0).sum::<u64>() == rep.accepted && verified >= rep.accepted && verified <= rep.drafted);
        assert!(rep.resumes <= rep.draft_steps && rep.resumes <= rep.steps - rep.draft_steps, "a resume ends a run of steps with drafts");
    }

    #[test]
    fn quoted_text_is_drafted_almost_entirely() {
        // 2,000 document tokens; 40 quotes of 48 tokens between a few new tokens.
        let s = synth::quoting(1, 2_000, 40, 48, 0.0);
        let rep = run(&s, DraftPolicy::Fixed);
        check_accounts(&rep, &s);
        let (matched, right, positions) = next_token_hits(&s.0, s.1, LookupConfig::default()).unwrap();
        // Inside a quote every next token is in the document; a match needs two quoted tokens to start.
        assert!(matched as f64 / positions as f64 > 0.85 && right as f64 / matched as f64 > 0.93, "{matched} {right} {positions}");
        assert!(rep.acceptance_rate() > 0.80 && rep.mean_a() > 4.5, "{rep:?}");
        assert!(rep.tok_s() > 200.0, "{} tok/s", rep.tok_s());
        // With one token in ten paraphrased the chains break more often but still pay.
        let noisy = synth::quoting(1, 2_000, 40, 48, 0.1);
        let rep10 = run(&noisy, DraftPolicy::Fixed);
        check_accounts(&rep10, &noisy);
        assert!(rep10.mean_a() > 2.2 && rep10.mean_a() < rep.mean_a() && rep10.tok_s() > 125.0, "{rep10:?}");
    }

    #[test]
    fn records_and_code_repeat_their_structure() {
        let json = synth::records(2, 60, 8);
        let rep = run(&json, DraftPolicy::Fixed);
        check_accounts(&rep, &json);
        // Keys and punctuation repeat; values do not: a chain runs until the next value.
        assert!(rep.coverage() > 0.35 && rep.mean_a() > 2.2 && rep.accepted_by_depth[0] * 10 > rep.drafted_by_depth[0] * 7, "{rep:?}");
        let code = synth::code(3, 600);
        let rep = run(&code, DraftPolicy::Fixed);
        check_accounts(&rep, &code);
        // Punctuation follows identifiers, but which identifier comes next is rarely the one that came last time.
        assert!(rep.coverage() > 0.7 && rep.mean_a() > 1.8 && rep.acceptance_rate() < 0.3, "{rep:?}");
    }

    #[test]
    fn text_that_does_not_repeat_is_left_alone() {
        let s = synth::prose(4, 5_000);
        let rep = run(&s, DraftPolicy::Fixed);
        check_accounts(&rep, &s);
        // Random tokens of a 50,000-token vocabulary: a bigram repeats by chance a few times.
        assert!(rep.coverage() < 0.01 && rep.mean_a() < 1.01, "{rep:?}");
        // Behind single tokens, which repeat by chance one time in twenty, nothing is accepted.
        let one = replay(&s.0, &ReplayConfig { min_match: 1, ..ReplayConfig::new(s.1) }).unwrap();
        check_accounts(&one, &s);
        assert!(one.coverage() > 0.04 && one.accepted == rep.accepted && one.tok_s() < 0.98 * rep.tok_s(), "{one:?}");
        // Then the step is the K = 0 step and the rate its rate.
        let k0 = StepModel::REFERENCE.tok_s(&Window::chain(0), Drafter::None, Head::Screen, 1.0);
        assert!((rep.tok_s() - k0).abs() < 1.0, "{} against {k0}", rep.tok_s());
        // The blend hands those tokens to the MTP drafter of version 1: its 106.4 tok/s.
        assert!((rep.blended_tok_s(19.31, 2.054, 0.0) - 106.4).abs() < 1.0);
        // Upkeep is charged to the steps with lookup drafts: next to none here, most on a copy.
        let upkeep = ReplayConfig::new(s.1).draft_step_ms();
        assert!((upkeep - 0.85).abs() < 0.01, "{upkeep}");
        assert!(rep.blended_tok_s(19.31, 2.054, upkeep) > rep.blended_tok_s(19.31, 2.054, 0.0) - 0.1);
        let quote = synth::quoting(1, 2_000, 40, 48, 0.0);
        let rep = run(&quote, DraftPolicy::Fixed);
        let (with, without) = (rep.blended_tok_s(19.31, 2.054, upkeep), rep.blended_tok_s(19.31, 2.054, 0.0));
        let ms = |rate: f64| rep.emitted as f64 * 1e3 / rate;
        assert!((ms(with) - ms(without) - rep.draft_steps as f64 * upkeep).abs() < 1e-6);
        // Without the MTP drafter on demand, each of the 40 returns to new text resumes it with a
        // step of one token.
        assert!(rep.resumes > 30 && rep.resumes <= 41, "{}", rep.resumes);
        let resume_ms = 14.19 + 2.0 * upkeep;
        let built = rep.blended_tok_s_without_on_demand(19.31, 2.054, upkeep, resume_ms);
        assert!((ms(built) - ms(with) - rep.resumes as f64 * (resume_ms - 19.31 / 2.054)).abs() < 1e-6);
        assert!(built < with);
    }

    #[test]
    fn the_economic_policy_spends_rows_where_they_pay() {
        // Text whose deep drafts mostly fail: seven-draft chains waste rows on them.
        let code = synth::code(3, 600);
        let (fixed, economic) = (run(&code, DraftPolicy::Fixed), run(&code, DraftPolicy::Economic));
        check_accounts(&economic, &code);
        assert!(fixed.mean_rows() > 6.5 && economic.mean_rows() < 3.5, "{} rows against {}", economic.mean_rows(), fixed.mean_rows());
        assert!(economic.acceptance_rate() > 2.0 * fixed.acceptance_rate());
        assert!(economic.tok_s() > 1.12 * fixed.tok_s(), "{} tok/s against {}", economic.tok_s(), fixed.tok_s());
        // Where the drafts hold, it keeps them.
        let quote = synth::quoting(1, 2_000, 40, 48, 0.0);
        let (fixed, economic) = (run(&quote, DraftPolicy::Fixed), run(&quote, DraftPolicy::Economic));
        assert!(economic.tok_s() > 0.98 * fixed.tok_s() && economic.mean_a() > 4.5);
    }

    #[test]
    fn the_economic_prefix_is_the_step_model_s_on_one_spark_and_longer_on_two() {
        let one = ReplayConfig::new(1);
        let two = ReplayConfig { link: Some(crate::projection::LINK), ..one };
        let ms = |cfg: &ReplayConfig| (0..MAX_ROWS).map(|k| cfg.step_ms(k)).collect::<Vec<_>>();
        let mut longer = 0;
        for a in [0.3f32, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97] {
            let path: Vec<f32> = (1..=7).map(|k| a.powi(k)).collect();
            let k = economic_prefix(&ms(&one), &path, 1e3 / one.step_ms(0));
            assert_eq!(k, StepModel::REFERENCE.best_prefix(&path, Drafter::None, Head::Screen).0, "acceptance {a}");
            // A step on two Sparks is shorter but a row costs half: drafts pay further down the chain.
            let k2 = economic_prefix(&ms(&two), &path, 1e3 / two.step_ms(0));
            assert!(k2 >= k, "acceptance {a}: {k2} drafts on two Sparks, {k} on one");
            longer += (k2 > k) as u32;
        }
        assert!(longer >= 1);
        assert!((two.step_ms(2) - 11.11).abs() < 0.01 && (one.step_ms(2) - 17.61).abs() < 0.01);
    }

    fn hybrid(seq: &synth::Sequence, max_drafts: usize, mtp: Option<impl Into<StandIn>>) -> HybridReport {
        let mut d = HybridDrafter::new(HybridConfig { max_drafts, ..HybridConfig::default() }).unwrap();
        d.begin(&seq.0[..seq.1]);
        let mut rep = HybridReport::default();
        replay_hybrid(&mut d, &seq.0, seq.1, mtp, &mut rep).unwrap();
        // The prefill's token is in no step.
        assert_eq!(rep.emitted() as usize, seq.0.len() - seq.1 - 1);
        assert!(rep.on_demand <= rep.lookup.steps && rep.depths[max_drafts + 1..].iter().all(|&n| n == 0));
        let drafts = |of: &[u64]| of.iter().zip(0u64..).map(|(&steps, n)| steps * n).sum::<u64>();
        assert_eq!((rep.depths.iter().sum::<u64>(), drafts(&rep.depths)), (rep.lookup.steps, rep.lookup.drafted));
        rep
    }

    #[test]
    fn the_hybrid_drafter_leaves_new_text_to_the_mtp_drafter() {
        let s = synth::prose(4, 50_000);
        let rep = hybrid(&s, 7, Some(SimulatedMtp::LIVE));
        // SPEC.md §4.3: 65.0 % of first drafts, 62.1 % of second ones, so 2.054 tokens; 18.49 ms on the
        // measured line.
        assert!(rep.lookup.steps * 100 < rep.steps(), "{rep:?}");
        assert!((rep.mtp.tokens_per_step() - 2.054).abs() < 0.02 && (rep.tok_s() - 111.1).abs() < 1.0, "{} tok/s", rep.tok_s());
        // The MTP drafter alone, over the same draws. The two part where the hybrid drafter drafts
        // less than two deep or takes a step, and meet again at the next position both stand at.
        let mut mtp = HybridReport::default();
        replay_mtp(&s.0, s.1, SimulatedMtp::LIVE, &StepCosts::default(), &mut mtp).unwrap();
        assert_eq!((mtp.emitted(), mtp.lookup.steps, mtp.on_demand), (rep.emitted(), 0, 0));
        assert!((mtp.mtp.tokens_per_step() - 2.054).abs() < 0.02 && (mtp.tok_s() - 111.1).abs() < 1.0, "{} tok/s", mtp.tok_s());
        assert!((rep.tok_s() / mtp.tok_s() - 1.0).abs() < 0.002, "{} tok/s against {}", rep.tok_s(), mtp.tok_s());
        // Without it every token is a plain step.
        let alone = hybrid(&s, 7, None::<StandIn>);
        assert_eq!((alone.mtp.steps, alone.on_demand), (0, 0));
        assert!((alone.tok_s() - 68.2).abs() < 0.5, "{} tok/s", alone.tok_s());
    }

    #[test]
    fn the_hybrid_drafter_drafts_copies_deep_and_beats_the_gate_it_replaces() {
        let costs = StepCosts::default();
        let (mtp_ms, resume_ms) = (costs.window_ms[2] + 2.0 * costs.draft_ms, costs.window_ms[0] + 2.0 * costs.draft_ms);
        // Copies without a change leave the gate little to lose; those that break do. They are
        // drafted as deep as the window goes, and in the records up to the next field that varies.
        let quotes = |noise| synth::quoting(1, 2_000, 40, 48, noise);
        for (seq, gain, deep) in [(quotes(0.0), 1.04, 6.9), (quotes(0.1), 1.12, 6.6), (synth::records(2, 60, 8), 1.2, 5.6)] {
            let gate = ReplayConfig { costs: Some(costs), ..ReplayConfig::new(seq.1) };
            let beside: Vec<f64> = (0..=7).map(|n| gate.step_ms(n) + if n > 0 { costs.track_ms } else { 0.0 }).collect();
            let mut d = LookupDrafter::new(gate.lookup, 7).unwrap().economic_over(&beside, 2.054e3 / mtp_ms).unwrap();
            d.begin(&seq.0[..seq.1]);
            let before = replay_with(&mut d, &seq.0, &gate).unwrap().blended_tok_s_without_on_demand(mtp_ms, 2.054, costs.track_ms, resume_ms);
            let rep = hybrid(&seq, 7, Some(SimulatedMtp::LIVE));
            assert!(rep.tok_s() > gain * before, "{} tok/s against {before}", rep.tok_s());
            assert!(rep.lookup.drafted as f64 > deep * rep.lookup.steps as f64, "{:?}", rep.depths);
        }
    }

    #[test]
    fn a_step_takes_what_the_device_has_for_it_whatever_the_drafter_goes_by() {
        let s = synth::quoting(1, 2_000, 40, 48, 0.1);
        let (line, model) = (StepCosts::measured(), StepCosts::of(&StepModel::REFERENCE, Head::Screen));
        let run = |takes: &StepCosts, goes_by: StepCosts| {
            let mut d = HybridDrafter::new(HybridConfig { costs: goes_by, ..HybridConfig::default() }).unwrap();
            d.begin(&s.0[..s.1]);
            let mut rep = HybridReport::default();
            replay_hybrid_at(takes, &mut d, &s.0, s.1, Some(SimulatedMtp::LIVE), &mut rep).unwrap();
            rep
        };
        // At the drafter's own prices it is `replay_hybrid`.
        assert_eq!(run(&line, line), hybrid(&s, 7, Some(SimulatedMtp::LIVE)));
        // At others it opens the same windows, and only their time is another.
        let (own, other) = (run(&line, line), run(&model, line));
        assert_eq!(HybridReport { ms: own.ms, ..other }, own);
        assert!(other.ms < 0.95 * own.ms, "{} ms against {}", other.ms, own.ms);
        // Going by the prices that hold is worth something: dearer rows make shorter windows.
        let right = run(&model, model);
        assert!(right.lookup.drafted > other.lookup.drafted && right.tok_s() > other.tok_s(), "{} tok/s against {}", right.tok_s(), other.tok_s());
    }

    #[test]
    fn trees_are_accounted_for_like_chains() {
        let replay = |seq: &synth::Sequence, shape, mtp| {
            let mut d = HybridDrafter::new(HybridConfig { shape, ..Default::default() }).unwrap();
            let mut r = TreeReport::default();
            d.begin(&seq.0[..seq.1]);
            replay_trees(&mut d, &seq.0, seq.1, mtp, &mut r).unwrap();
            r
        };
        for seq in [synth::records(2, 60, 8), synth::code(3, 600), synth::quoting(1, 2_000, 40, 48, 0.05)] {
            for mtp in [None, Some(SimulatedMtp::LIVE)] {
                let chains = replay(&seq, Shape::Chain, mtp);
                assert_eq!(chains, TreeReport { steps: hybrid(&seq, MAX_WINDOW_DRAFTS, mtp), ..Default::default() }, "chains are the other replay's");
                let joined = replay(&seq, Shape::Joined, mtp);
                assert_eq!((joined.steps.emitted(), joined.branched), (chains.steps.emitted(), 0));
                assert!(mtp.is_none() || joined != chains, "the simulated drafter's drafts are in some of its windows");
                let trees = replay(&seq, Shape::Tree, mtp);
                assert_eq!(trees.steps.emitted(), chains.steps.emitted());
                assert!(trees.jumps >= trees.branched && trees.branched >= trees.rescued && trees.steps.lookup.steps >= trees.branched, "{trees:?}");
                assert!(trees.rescued > 0, "{trees:?}");
            }
        }
        // The simulated drafter's drafts by their tokens.
        let ahead = [5, 6, 7];
        let simulated = StandIn::LIVE.over(&[], 0);
        for position in 0..200 {
            let mut ids = [0; 2];
            simulated.drafts(position, &ahead, &mut ids);
            let right = ids.iter().zip(&ahead).take_while(|(a, b)| a == b).count();
            assert_eq!([right; 2], [simulated.right(position, 2), SimulatedMtp::LIVE.right(position as Position, 2)]);
            assert!(ids[right..].iter().all(|&t| t == SimulatedMtp::WRONG_TOKEN));
        }
    }

    #[test]
    fn the_fitted_stand_in_is_better_at_copies_and_there_alone() {
        // 20 new tokens, 100 of the document, 20 new ones.
        let doc = synth::prose(7, 2_000).0;
        let text = [&doc[..], &synth::prose(8, 20).0, &doc[300..400], &synth::prose(9, 20).0].concat();
        let copied = copied_tokens(&text, 2_000);
        assert_eq!(copied.len(), text.len());
        // Four tokens have to come back before the match says anything.
        assert!(copied.iter().enumerate().all(|(t, &c)| c == (2_024..2_120).contains(&t)));
        assert_eq!(copied_tokens(&text, 5_000), vec![false; text.len()], "a prompt is given");

        let drafts = |of: StandIn, at: std::ops::Range<usize>| -> Vec<usize> {
            let copied = if of.copied.is_some() { &copied[..] } else { &[] };
            let all = (0..500).map(|i| SimulatedDrafts { of: of.of_request(i), copied: copied.to_vec() });
            all.flat_map(|d| at.clone().map(move |t| d.right(t, 2))).collect()
        };
        let near = |held: &[usize], want: [f64; 2]| {
            let share = |k: usize| held.iter().filter(|&&n| n >= k).count() as f64 / held.len() as f64;
            assert!((share(1) - want[0]).abs() < 0.02 && (share(2) - want[1]).abs() < 0.02, "{} and {}, not {want:?}", share(1), share(2));
        };
        near(&drafts(StandIn::FITTED, 2_024..2_119), [0.924, 0.924 * 0.902]);
        for elsewhere in [2_000..2_018, 2_121..2_138] {
            let held = drafts(StandIn::FITTED, elsewhere.clone());
            near(&held, [0.636, 0.636 * 0.528]);
            let flat = StandIn { copied: None, ..StandIn::FITTED };
            assert_eq!(held, drafts(flat, elsewhere), "over the same draws");
        }
        // The hybrid drafter gains on such a one too, though less: it goes deeper than two.
        let quote = synth::quoting(1, 2_000, 40, 48, 0.0);
        let gain = [StandIn::LIVE, StandIn::FITTED].map(|mtp| {
            let mut alone = HybridReport::default();
            replay_mtp(&quote.0, quote.1, mtp, &StepCosts::default(), &mut alone).unwrap();
            hybrid(&quote, 7, Some(mtp)).tok_s() / alone.tok_s()
        });
        assert!(gain[0] > 1.8 && gain[1] > 1.3 && gain[1] < 0.85 * gain[0], "{gain:?}");
    }

    #[test]
    fn bad_inputs_are_refused() {
        let s = synth::prose(1, 100);
        let mut d = HybridDrafter::new(HybridConfig::default()).unwrap();
        let mut rep = HybridReport::default();
        assert!([0, 101].iter().all(|&p| replay_hybrid(&mut d, &s.0, p, None::<StandIn>, &mut rep).is_err()));
        assert!(replay_hybrid(&mut d, &s.0, 100, None::<StandIn>, &mut rep).is_ok() && rep == HybridReport::default());
        let mut mtp = |p| replay_mtp(&s.0, p, SimulatedMtp::LIVE, &StepCosts::default(), &mut rep);
        assert!(mtp(0).is_err() && mtp(101).is_err() && mtp(100).is_ok() && rep == HybridReport::default());
        assert!(replay(&s.0, &ReplayConfig::new(0)).is_err() && replay(&s.0, &ReplayConfig::new(101)).is_err());
        assert!(replay(&s.0, &ReplayConfig { max_drafts: 64, ..ReplayConfig::new(10) }).is_err());
        // Step costs know windows of up to 7 drafts, and one Spark.
        let timed = ReplayConfig { costs: Some(StepCosts::default()), ..ReplayConfig::new(10) };
        assert!(replay(&s.0, &timed).is_ok());
        let link = Some(crate::projection::LINK);
        assert!([ReplayConfig { max_drafts: 8, ..timed }, ReplayConfig { link, ..timed }].iter().all(|cfg| replay(&s.0, cfg).is_err()));
        assert!(next_token_hits(&s.0, 0, LookupConfig::default()).is_err());
        // A sequence that is all prompt emits nothing.
        let rep = replay(&s.0, &ReplayConfig::new(100)).unwrap();
        assert_eq!((rep.steps, rep.emitted, rep.mean_a()), (0, 0, 0.0));
    }
}

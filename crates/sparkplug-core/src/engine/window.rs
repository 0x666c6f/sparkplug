//! The drafts of one request: what its next window could hold, and what became of the last one.
//!
//! They come from three places. The MTP drafter leaves some in the step control block behind each step it
//! drafts in. A host drafter proposes others from the text (`draft`). A constraint cuts either where they
//! break its rules, and goes on with the text it is certain of (`constraint`). So a request can have several
//! chains of drafts for the same tokens, and a window holds the beginning of one of them: for every depth
//! that of the chain which is expected to emit the most. As far as a proposal says what the MTP drafts say,
//! the surer of the two is right about it.
//!
//! In every step of the request, in this order: [`look`](Drafting::look), and the plan of the round picks
//! how many of the drafts run; [`write`](Drafting::write); then, with the tokens the step emitted,
//! [`observe`](Drafting::observe); behind a step that made no MTP drafts, [`behind`](Drafting::behind); and
//! [`leave`](Drafting::leave). A replay of recorded texts does the same without a model
//! (`sparkplug_spec::replay`).
use super::constraint::allowed;
use super::draft::{HostDrafter, Proposal, MAX_PROPOSALS};
use super::k::{Acceptance, Average, Chances, Window, Windows, MAX_DRAFTS};
use crate::constraint::Constraint;
use crate::ids::TokenId;
use crate::telemetry::DraftSource;

/// Whose drafts a chain begins with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum By {
    Mtp,
    Host {
        /// They are copied from what the request said it would answer.
        predicted: bool,
        /// The drafter says how likely they are right.
        sure: bool,
    },
}

/// Drafts for the next tokens, one behind the other.
#[derive(Debug, Clone, Copy)]
struct Chain {
    by: By,
    drafts: [TokenId; MAX_DRAFTS],
    /// How likely each is right if the ones before it are.
    chances: Chances,
    /// The first `own` are `by`'s, and `forced` more are the constraint's.
    own: usize,
    forced: usize,
}

impl Chain {
    const NONE: Chain = Chain { by: By::Mtp, drafts: [0; MAX_DRAFTS], chances: [0.0; MAX_DRAFTS], own: 0, forced: 0 };

    fn len(&self) -> usize {
        self.own + self.forced
    }

    /// Cuts the chain's own drafts where the constraint does, and goes on with what it is certain of, up to
    /// `most` drafts in all.
    fn follow(&mut self, rules: &mut dyn Constraint, forced: &Chances, most: usize) {
        self.own = allowed(rules, &self.drafts[..self.own]);
        self.forced = rules.draft(&mut self.drafts[..most], self.own).min(most).saturating_sub(self.own);
        self.chances[self.own..].iter_mut().zip(forced).for_each(|(chance, forced)| *chance = *forced);
    }
}

/// Of the drafts of a window, those that ran and those that were kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Kept {
    pub ran: usize,
    pub kept: usize,
}

/// What became of a window: for the counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ran {
    /// Who drafted it. It has one source: the constraint, if it was certain of any token in it.
    pub source: DraftSource,
    /// The host drafter's drafts, those of them that are copied from the request's prediction, and the
    /// forced ones.
    pub host: Kept,
    pub predicted: Kept,
    pub forced: Kept,
}

/// What a request has for its next window, and what its drafts were like so far.
pub struct Drafting {
    /// The K of windows with drafts of the MTP drafter, and of those the host writes.
    mtp_k: u8,
    host_k: u8,
    /// Lent to the request, if the engine has one for it.
    pub host: Option<Box<dyn HostDrafter>>,
    pub constraint: Option<Box<dyn Constraint>>,
    /// The drafts the last program left, `left` of them.
    mtp: [TokenId; MAX_DRAFTS],
    left: usize,
    /// The chains for the next window: the host drafter's proposals, `proposed` of them once it was asked,
    /// and behind them the one that begins with the MTP drafts.
    chains: [Chain; MAX_PROPOSALS + 1],
    proposed: Option<usize>,
    windows: Windows,
    /// The last window.
    ran: Ran,
    /// How often each kind was right.
    mtp_right: Acceptance,
    host_right: Acceptance,
    forced_right: Acceptance,
}

impl Drafting {
    pub fn new(mtp_k: u8, host_k: u8, constraint: Option<Box<dyn Constraint>>) -> Drafting {
        Drafting {
            mtp_k,
            host_k,
            host: None,
            constraint,
            mtp: [0; MAX_DRAFTS],
            left: 0,
            chains: [Chain::NONE; MAX_PROPOSALS + 1],
            proposed: None,
            windows: [Window::PLAIN; MAX_DRAFTS + 1],
            ran: Ran::default(),
            mtp_right: Acceptance::of(Average::MTP),
            host_right: Acceptance::of(Average::COPY),
            forced_right: Acceptance::of(Average::FORCED),
        }
    }

    /// Whether the request's constraint, if it has one, allows `tokens` one after the other.
    pub fn allows(&mut self, tokens: &[TokenId]) -> bool {
        self.constraint.as_mut().is_none_or(|c| allowed(c.as_mut(), tokens) == tokens.len())
    }

    /// Whether the host may write windows for the request.
    pub fn takes_host_drafts(&self) -> bool {
        self.host_k > 0
    }

    /// What the next window can hold, and how likely the drafts are right that the MTP drafter could make for
    /// the window after it: the first, the first two, and so on. `most_left`: the tokens the request may
    /// still emit, the next step's included. `room`: whether windows fit into the slot. `first`: the next step
    /// emits the first token, and the request has not said what that will be: the host drafter is not asked.
    ///
    /// To be called once for every step.
    pub fn look(&mut self, most_left: u32, room: bool, first: bool) -> (Windows, [f64; MAX_DRAFTS]) {
        self.look_with_confidence(most_left, room, first, None)
    }

    /// Only automatic K uses the screened head's scores. Ignore any tail left by a deeper window.
    pub(super) fn look_with_confidence(&mut self, most_left: u32, room: bool, first: bool, confidence: Option<&Chances>) -> (Windows, [f64; MAX_DRAFTS]) {
        // A step emits one token more than the drafts it keeps, and so does the step before it.
        let most = within(self.mtp_k, most_left, 2, room);
        let scores = confidence.map_or(&[][..], |p| &p[..self.left]);
        let (current, next) = self.mtp_right.estimate(scores, most);
        self.gather(most_left, room, first, current);
        (self.windows, next)
    }

    /// Behind a step whose program made no MTP drafts, once its tokens are observed: what the next window can hold
    /// without any, and how likely they would be right. `most_left` and `room` are as in [`look`](Self::look),
    /// for the next step.
    pub fn behind(&mut self, most_left: u32, room: bool) -> (Windows, [f64; MAX_DRAFTS]) {
        self.gather(most_left, room, false, self.mtp_right.chances());
        (self.windows, self.mtp_right.right(within(self.mtp_k, most_left, 1, room)))
    }

    /// The chains there are for the next window, and the best windows out of them.
    fn gather(&mut self, most_left: u32, room: bool, first: bool, chances: Chances) {
        let at_hand = self.left.min(within(self.mtp_k, most_left, 1, room));
        let most = if first { 0 } else { within(self.host_k, most_left, 1, room) };
        let forced = self.forced_right.chances();
        let hosts = match self.proposed {
            Some(hosts) => hosts,
            None => self.ask(most, &forced),
        };
        self.proposed = Some(hosts);
        let mut mtp = Chain { by: By::Mtp, drafts: self.mtp, chances, own: at_hand, forced: 0 };
        if let Some(c) = self.constraint.as_mut().filter(|_| most.max(at_hand) > 0) {
            mtp.follow(c.as_mut(), &forced, most.max(at_hand));
        }
        self.chains[hosts] = mtp;
        self.windows = best_of(&self.chains[..=hosts]);
    }

    /// Has the host drafter write the first chains: what it proposes, as far as the constraint goes along.
    fn ask(&mut self, most: usize, forced: &Chances) -> usize {
        let Some(h) = self.host.as_mut().filter(|_| most > 0) else { return 0 };
        let mut proposals = [Proposal::default(); MAX_PROPOSALS];
        let proposed = h.proposals(most, &mut proposals).min(MAX_PROPOSALS);
        for (chain, p) in self.chains.iter_mut().zip(&proposals[..proposed]) {
            let by = By::Host { predicted: p.predicted, sure: p.given.is_some() };
            let chances = p.given.unwrap_or_else(|| self.host_right.chances());
            *chain = Chain { by, drafts: p.tokens, chances, own: p.drafts.min(most), forced: 0 };
            if let Some(c) = self.constraint.as_mut() {
                chain.follow(c.as_mut(), forced, most);
            }
        }
        proposed
    }

    /// The chain that the window of `k` drafts begins.
    fn of(&self, k: usize) -> &Chain {
        &self.chains[self.windows[k].chain]
    }

    /// Puts a window's `k` drafts into the control block, as many as one of [`look`](Self::look)'s windows has.
    /// Returns whether that changed it: the MTP drafter's are there already.
    pub fn write(&self, window_ids: &mut [TokenId; MAX_DRAFTS + 1], k: usize) -> bool {
        let written = self.windows[k].written;
        if written {
            window_ids[1..=k].copy_from_slice(&self.of(k).drafts[..k]);
        }
        written
    }

    /// After a step that ran the window of `k` drafts, kept `kept` of them and emitted `emitted`; a
    /// stop token may have ended it (`stopped`).
    pub fn observe(&mut self, k: usize, kept: usize, stopped: bool, emitted: &[TokenId]) {
        // All the drafts there were, whether the program verified them or not: the tokens tell.
        self.mtp_right.observe(&self.mtp[..self.left], emitted);
        let hosts = self.proposed.take().unwrap_or(0);
        for c in self.chains[..hosts].iter().filter(|c| matches!(c.by, By::Host { sure: false, .. })) {
            self.host_right.observe(&c.drafts[..c.own], emitted);
        }
        // Of the window that ran, or the one it could have been.
        let c = *self.of(if k > 0 { k } else { MAX_DRAFTS });
        let (own, forced) = c.drafts[..c.len()].split_at(c.own);
        if let Some(behind) = emitted.strip_prefix(own) {
            self.forced_right.observe(forced, behind);
        }
        let own = Kept { ran: k.min(c.own), kept: kept.min(c.own) };
        let (host, predicted) = match c.by {
            By::Mtp => (Kept::default(), Kept::default()),
            By::Host { predicted, .. } => (own, if predicted { own } else { Kept::default() }),
        };
        let source = match c.by {
            _ if k == 0 => DraftSource::None,
            _ if k > c.own => DraftSource::Forced,
            By::Mtp => DraftSource::Mtp,
            By::Host { predicted: true, .. } => DraftSource::Prediction,
            By::Host { .. } => DraftSource::Lookup,
        };
        self.ran = Ran { source, host, predicted, forced: Kept { ran: k - own.ran, kept: kept - own.kept } };
        if let Some(h) = self.host.as_mut() {
            if host.ran > 0 {
                // A stop token ends the request: the draft after it was not refused.
                h.observe(host.ran, host.kept, host.kept < host.ran && !stopped);
            }
            h.extend(emitted);
        }
        if let Some(c) = self.constraint.as_mut() {
            c.commit(emitted);
        }
        self.left = 0;
    }

    /// What became of the window last [`observe`](Self::observe)d.
    pub fn ran(&self) -> Ran {
        self.ran
    }

    /// The drafts the MTP drafter left behind the step, in the control block.
    pub fn leave(&mut self, window_ids: &[TokenId; MAX_DRAFTS + 1], drafts: u8) {
        self.mtp.copy_from_slice(&window_ids[1..]);
        self.left = drafts as usize;
    }
}

/// How many of `k` drafts a request can use that may still emit `most_left` tokens, `others` of them without a
/// draft.
fn within(k: u8, most_left: u32, others: u32, room: bool) -> usize {
    if room {
        (k as u32).min(most_left.saturating_sub(others)) as usize
    } else {
        0
    }
}

/// For every depth the beginning of a chain that is expected to emit the most: the first of several that are as
/// good. The last one is the MTP drafter's.
fn best_of(chains: &[Chain]) -> Windows {
    let mtp = chains[chains.len() - 1];
    let mut best = [Window::PLAIN; MAX_DRAFTS + 1];
    for (chain, c) in chains.iter().enumerate() {
        let (mut path, mut tokens, mut same) = (1.0, 1.0, true);
        for i in 0..c.len() {
            same &= i < mtp.own && c.drafts[i] == mtp.drafts[i];
            let chance = if same { c.chances[i].max(mtp.chances[i]) } else { c.chances[i] };
            path *= chance as f64;
            tokens += path;
            let (drafts, copied) = (i + 1, c.by != By::Mtp && c.own > 0);
            if best[drafts].drafts == 0 || tokens > best[drafts].tokens {
                let written = c.by != By::Mtp || drafts > c.own;
                best[drafts] = Window { drafts, tokens, needs: if copied { 1.0 - path } else { 1.0 }, written, chain };
            }
        }
    }
    for k in 1..=MAX_DRAFTS {
        if best[k].drafts == 0 || best[k].tokens < best[k - 1].tokens {
            best[k] = best[k - 1];
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    /// Proposes what it is told to, and writes down what it hears.
    #[derive(Clone, Default)]
    struct Told {
        /// Drafts, and how sure it is of each.
        proposals: Vec<(Vec<TokenId>, Option<f32>)>,
        /// It copies from the request's prediction.
        foretold: bool,
        heard: Arc<Mutex<Vec<String>>>,
    }

    impl Told {
        fn new(drafts: &[TokenId], sure: Option<f32>) -> Told {
            Told { proposals: vec![(drafts.to_vec(), sure)], ..Default::default() }
        }

        fn hear(&self, what: String) {
            self.heard.lock().unwrap().push(what);
        }
    }

    impl HostDrafter for Told {
        fn begin(&mut self, _: &[TokenId]) {}
        fn extend(&mut self, emitted: &[TokenId]) {
            self.hear(format!("extend {emitted:?}"));
        }
        fn propose(&mut self, _: &mut [TokenId]) -> usize {
            unreachable!("the engine asks for all there is")
        }
        fn proposals(&mut self, most: usize, out: &mut [Proposal; MAX_PROPOSALS]) -> usize {
            self.hear(format!("propose {most}"));
            for (p, (drafts, sure)) in out.iter_mut().zip(&self.proposals) {
                *p = Proposal { drafts: drafts.len(), given: sure.map(|p| [p; MAX_DRAFTS]), predicted: self.foretold, ..Default::default() };
                p.tokens[..drafts.len()].copy_from_slice(drafts);
            }
            self.proposals.len()
        }
        fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
            self.hear(format!("observe {drafted} {accepted} {refused}"));
        }
    }

    /// Allows one text, and is certain of its tokens from `certain` on.
    #[derive(Debug, Clone)]
    struct Only {
        text: Vec<TokenId>,
        at: usize,
        certain: usize,
    }

    impl Constraint for Only {
        fn masks(&mut self, _: &[TokenId], _: &mut [u64]) {
            unreachable!("drafts need no masks")
        }
        fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
            let text = &self.text[self.at..];
            let n = drafts[..len].iter().zip(text).take_while(|(d, t)| d == t).count();
            if self.at + n < self.certain {
                return n;
            }
            let more = drafts.len().min(text.len());
            drafts[n..more].copy_from_slice(&text[n..more]);
            more.max(n)
        }
        fn commit(&mut self, emitted: &[TokenId]) {
            assert_eq!(emitted, &self.text[self.at..][..emitted.len()]);
            self.at += emitted.len();
        }
        fn boxed(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
    }

    /// A request whose last program left the drafts 5 and 6.
    fn drafting(ks: (u8, u8), host: Option<&Told>, constraint: Option<Only>) -> Drafting {
        let mut d = Drafting::new(ks.0, ks.1, constraint.map(|c| c.boxed()));
        d.host = host.map(|h| Box::new(h.clone()) as Box<dyn HostDrafter>);
        d.leave(&[9, 5, 6, 0, 0, 0, 0, 0], 2);
        d
    }

    /// Looks at the next window: the drafts of those with room for up to 0, 1, … of them, as far as they go,
    /// whether the host writes them, and how many MTP drafts there could be behind the step.
    fn look(d: &mut Drafting) -> (Vec<(Vec<TokenId>, bool)>, usize) {
        let (windows, next) = d.look(50, true, false);
        let block = |w: &Window| {
            let mut ids = [0; 8];
            ids[1..].copy_from_slice(&d.mtp);
            assert_eq!(d.write(&mut ids, w.drafts), w.written);
            (ids[1..=w.drafts].to_vec(), w.written)
        };
        let deepest = windows[MAX_DRAFTS].drafts;
        assert!(windows[deepest..].iter().all(|w| *w == windows[deepest]));
        (windows[..=deepest].iter().map(block).collect(), count(&next))
    }

    fn count(next: &[f64; MAX_DRAFTS]) -> usize {
        next.iter().filter(|p| **p > 0.0).count()
    }

    fn heard(h: &Told) -> Vec<String> {
        std::mem::take(&mut *h.heard.lock().unwrap())
    }

    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-6, "{a} for {b}");
    }

    #[test]
    fn a_window_holds_the_mtp_drafts_within_the_k_the_budget_and_the_room() {
        let look = |left, room| {
            let mut d = drafting((2, 0), None, None);
            d.leave(&[9, 5, 6, 7, 0, 0, 0, 0], 3);
            let (windows, next) = d.look(left, room, false);
            assert!(windows.iter().all(|w| !w.written && w.needs == 1.0));
            (windows[MAX_DRAFTS].drafts, count(&next))
        };
        // A window of three rows emits up to three tokens, and the drafts made in it are for the step after.
        assert_eq!([50, 4, 3, 2, 1].map(|left| look(left, true)), [(2, 2), (2, 2), (2, 1), (1, 0), (0, 0)]);
        assert_eq!(look(50, false), (0, 0));
        let mut d = drafting((2, 0), None, None);
        let (windows, next) = d.look(50, true, false);
        [1.0, 1.71, 1.71 + 0.71 * 0.56, 1.71 + 0.71 * 0.56].iter().zip(&windows).for_each(|(tokens, w)| near(w.tokens, *tokens));
        near(next[1], 0.71 * 0.56);
        d.observe(2, 1, false, &[5, 9]);
        assert_eq!(d.ran(), Ran { source: DraftSource::Mtp, ..Default::default() });
    }

    #[test]
    fn confidence_prices_both_the_available_window_and_the_next_draft_passes() {
        use crate::engine::batch::{plan_steps, StepClass, StepEntry};
        use crate::engine::k::KRule;
        use crate::ids::RequestId;

        let plan = |d: &mut Drafting, scores: Chances| {
            let (windows, next) = d.look_with_confidence(50, true, false, Some(&scores));
            let class = StepClass { host: false, screened: true, speculates: true, room: true };
            let slot = StepEntry { id: RequestId(1), windows, next, class, fixed: false, stepped: 0 };
            let rule = KRule { full: 8, rows: 24, costs: Default::default(), programs: 0 };
            let plans = plan_steps(&[slot], 1, &rule);
            (plans[0].k, plans[0].drafter.drafts())
        };
        let fresh = |scores| {
            let mut d = Drafting::new(7, 0, None);
            d.leave(&[9, 1, 2, 3, 4, 5, 6, 7], 7);
            plan(&mut d, scores)
        };
        let usual = fresh([0.0; 7]);
        let high = fresh([0.99; 7]);
        let low = fresh([0.01; 7]);
        assert_eq!((low.0, high.0), (0, 7));
        assert!(low.1 < usual.1 && usual.1 < high.1, "{low:?}, {usual:?}, {high:?}");
        assert_eq!(fresh([0.99, 0.01, 0.99, 0.99, 0.99, 0.99, 0.99]).0, 1);

        // A marginal first draft gets one verification row while the request has no history.
        // The same scores still price the next pass, and can then drop verification to K = 0.
        let mut d = drafting((2, 0), None, None);
        let marginal = [0.04; 7];
        assert_eq!(plan(&mut d, marginal), (1, 1));
        d.observe(1, 0, false, &[9]);
        d.leave(&[9, 5, 0, 0, 0, 0, 0, 0], 1);
        assert_eq!(plan(&mut d, marginal), (0, 1));
    }

    #[test]
    fn absent_invalid_and_out_of_window_scores_leave_acceptance_unchanged() {
        let look = |scores| drafting((7, 0), None, None).look_with_confidence(50, true, false, Some(&scores));
        let baseline = drafting((7, 0), None, None).look(50, true, false);
        assert_eq!(look([0.0; 7]), baseline);
        assert_eq!(look([f32::NAN, -0.5, 1.0, 1.0, 1.0, 1.0, 1.0]), baseline);
        assert_eq!(look([1.1, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0]), baseline);
        let (windows, next) = look([0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(windows[1], baseline.0[1]);
        near(windows[2].tokens, 1.71 + 0.71 * 0.9);
        near(next[1], 0.71 * (0.56 + 0.9) * 0.5);
    }

    #[test]
    fn a_window_begins_the_chain_that_is_expected_to_emit_the_most() {
        let mtp = |n: usize| (vec![5, 6][..n].to_vec(), false);
        // As sure as copies are on average: less than of the MTP drafts, but there are more of them.
        let unsure = Told::new(&[30, 31, 32], None);
        let mut d = drafting((2, 3), Some(&unsure), None);
        assert_eq!(look(&mut d), (vec![mtp(0), mtp(1), mtp(2), (vec![30, 31, 32], true)], 2));
        near(d.windows[3].tokens, 1.0 + 0.61 + 0.61 * 0.73 + 0.61 * 0.73 * 0.73);
        near(d.windows[3].needs, 1.0 - 0.61 * 0.73 * 0.73);
        // A drafter that knows better says so.
        let sure = Told::new(&[30, 31, 32], Some(0.9));
        let host = |n: usize| (vec![30, 31, 32][..n].to_vec(), n > 0);
        assert_eq!(look(&mut drafting((2, 3), Some(&sure), None)).0, [0, 1, 2, 3].map(host));
        assert_eq!(look(&mut drafting((2, 2), Some(&sure), None)).0, [0, 1, 2].map(host), "within the K of the host's");
        // Two that go on differently: each has the windows that it is the better one for.
        let two = Told { proposals: vec![(vec![30], Some(0.9)), (vec![40, 41, 42], Some(0.8))], ..Default::default() };
        let windows = look(&mut drafting((2, 7), Some(&two), None)).0;
        assert_eq!(windows, [mtp(0), (vec![30], true), (vec![40, 41], true), (vec![40, 41, 42], true)]);
        // Where a proposal says what the MTP drafts say, it is as sure as they are, and goes on behind them.
        let agrees = Told::new(&[5, 6, 7], Some(0.3));
        let mut d = drafting((2, 3), Some(&agrees), None);
        assert_eq!(look(&mut d).0, [mtp(0), (vec![5], true), (vec![5, 6], true), (vec![5, 6, 7], true)]);
        near(d.windows[3].tokens, 1.71 + 0.71 * 0.56 * 1.3);
        let parts = Told::new(&[5, 9, 7], Some(0.3));
        assert_eq!(look(&mut drafting((2, 3), Some(&parts), None)).0, [mtp(0), (vec![5], true), mtp(2)], "up to where it says something else");
    }

    #[test]
    fn a_host_drafter_hears_what_became_of_its_drafts() {
        let h = Told::new(&[30, 31, 32], Some(0.9));
        let mut d = drafting((2, 3), Some(&h), None);
        look(&mut d);
        // The plan ran two of them, and the second was refused.
        d.observe(2, 1, false, &[30, 40]);
        assert_eq!(d.ran(), Ran { source: DraftSource::Lookup, host: Kept { ran: 2, kept: 1 }, ..Default::default() });
        assert_eq!(heard(&h), ["propose 3", "observe 2 1 true", "extend [30, 40]"]);
        // Behind a stop token nothing was refused.
        look(&mut d);
        d.observe(2, 0, true, &[7]);
        assert_eq!(heard(&h), ["propose 3", "observe 2 0 false", "extend [7]"]);
        // Nothing of it ran: there is nothing to observe. For a window that the budget leaves no draft for it is not
        // asked, and neither for the first one.
        look(&mut d);
        d.observe(0, 0, false, &[41]);
        d.look(1, true, false);
        d.observe(0, 0, false, &[42]);
        assert_eq!((d.look(50, true, true).0[MAX_DRAFTS].drafts, heard(&h)), (0, ["propose 3", "extend [41]", "extend [42]"].map(String::from).to_vec()));
        // A window of the MTP drafter's own tells it nothing but the tokens.
        let h = Told::new(&[30], Some(0.1));
        let mut d = drafting((2, 3), Some(&h), None);
        look(&mut d);
        d.observe(2, 2, false, &[5, 6, 7]);
        assert_eq!((d.ran().source, heard(&h)), (DraftSource::Mtp, ["propose 3", "extend [5, 6, 7]"].map(String::from).to_vec()));
    }

    #[test]
    fn behind_a_step_the_next_window_is_known_without_mtp_drafts() {
        let h = Told::new(&[30, 31, 32], Some(0.9));
        let mut d = drafting((2, 3), Some(&h), None);
        look(&mut d);
        d.observe(3, 3, false, &[30, 31, 32, 33]);
        // The drafts of the last program are used up, and those made now are for this very step.
        let (windows, right) = d.behind(50, true);
        assert_eq!((windows[MAX_DRAFTS].drafts, count(&right)), (3, 2));
        near(windows[3].tokens, 1.0 + 0.9 + 0.81 + 0.729);
        assert_eq!([3, 2, 1].map(|left| count(&d.behind(left, true).1)), [2, 1, 0]);
        // Once they are there, the window can hold them; nobody is asked twice.
        d.leave(&[33, 30, 8, 0, 0, 0, 0, 0], 2);
        assert_eq!(look(&mut d).0.len(), 4);
        near(d.windows[3].tokens, 1.0 + 0.9 + 0.81 + 0.729);
        d.observe(1, 1, false, &[30, 50]);
        assert_eq!(heard(&h), ["propose 3", "observe 3 3 false", "extend [30, 31, 32, 33]", "propose 3", "observe 1 1 false", "extend [30, 50]"]);
        // A request that runs without the MTP drafter has no use for any.
        let mut d = drafting((0, 3), Some(&h), None);
        assert_eq!((look(&mut d).1, count(&d.behind(50, true).1)), (0, 0));
    }

    /// Of a request whose text goes on in one way: `certain` says from which token on nothing else is allowed.
    fn text(certain: usize) -> Option<Only> {
        Some(Only { text: vec![5, 6, 7, 8, 9], at: 0, certain })
    }

    #[test]
    fn drafts_that_break_the_rules_do_not_run_and_certain_text_is_drafted_behind_the_others() {
        let deepest = |d: &mut Drafting| {
            let (windows, next) = look(d);
            (windows.last().unwrap().clone(), next)
        };
        let of = |ks, certain, drafts: [TokenId; 2]| {
            let mut d = drafting(ks, None, text(certain));
            d.leave(&[1, drafts[0], drafts[1], 0, 0, 0, 0, 0], 2);
            d
        };
        // The second one is not what the text says; behind the first nothing is certain.
        assert_eq!(deepest(&mut of((2, 3), 5, [5, 9])), ((vec![5], false), 2));
        // The same where the text goes on in one way only: the window is the host's then.
        let mut d = of((2, 3), 1, [5, 9]);
        assert_eq!(deepest(&mut d), ((vec![5, 6, 7], true), 2));
        near(d.windows[3].tokens, 1.71 + 0.71 * 0.9 + 0.71 * 0.9 * 0.9);
        assert_eq!(d.windows[3].needs, 1.0, "no copy that goes on");
        // Of the drafts that ran, the first two were the model's tokens as well.
        d.observe(3, 3, false, &[5, 6, 7, 8]);
        assert_eq!(d.ran(), Ran { source: DraftSource::Forced, forced: Kept { ran: 2, kept: 2 }, ..Default::default() });
        assert_eq!(deepest(&mut d), ((vec![9], true), 2));
        // MTP drafts that are all allowed and leave no room for more stay the MTP drafter's.
        assert_eq!(deepest(&mut of((2, 2), 1, [5, 6])), ((vec![5, 6], false), 2));
        // A request that runs without drafts is not asked for any.
        assert_eq!(deepest(&mut of((0, 0), 0, [5, 6])), ((vec![], false), 0));
    }

    #[test]
    fn a_proposal_is_cut_and_continued_as_the_mtp_drafts_are() {
        // Against the rules: the window is the MTP drafter's.
        let h = Told::new(&[40, 41], Some(0.9));
        let mut d = drafting((2, 3), Some(&h), text(5));
        assert_eq!(look(&mut d).0.last().unwrap(), &(vec![5, 6], false));
        d.observe(2, 2, false, &[5, 6, 7]);
        assert_eq!((d.ran().source, heard(&h)), (DraftSource::Mtp, ["propose 3", "extend [5, 6, 7]"].map(String::from).to_vec()));
        // Right as far as it goes, and then what is certain.
        let h = Told::new(&[5, 41], Some(0.95));
        let mut d = drafting((0, 3), Some(&h), text(1));
        assert_eq!(look(&mut d).0.last().unwrap(), &(vec![5, 6, 7], true));
        d.observe(3, 3, false, &[5, 6, 7, 8]);
        let ran = Ran { source: DraftSource::Forced, host: Kept { ran: 1, kept: 1 }, forced: Kept { ran: 2, kept: 2 }, ..Default::default() };
        assert_eq!((d.ran(), heard(&h)), (ran, ["propose 3", "observe 1 1 false", "extend [5, 6, 7, 8]"].map(String::from).to_vec()));
    }

    #[test]
    fn a_window_says_who_drafted_it() {
        use DraftSource::{Forced, Lookup, Mtp, None as Nobody, Prediction};
        // Of windows with 0, 1, … drafts, all kept: whose they are, and how many are from the prediction.
        let of = |host: Option<Told>, constraint: Option<Only>| -> Vec<(DraftSource, usize)> {
            let deepest = look(&mut drafting((2, 4), host.as_ref(), constraint.clone())).0.len();
            let ran = |k: usize| {
                let mut d = drafting((2, 4), host.as_ref(), constraint.clone());
                look(&mut d);
                d.observe(k, k, false, &[5, 6, 7, 8, 9][..=k]);
                (d.ran().source, d.ran().predicted.kept)
            };
            (0..deepest).map(ran).collect()
        };
        let copies = |foretold| Some(Told { foretold, ..Told::new(&[5, 6, 7], Some(0.9)) });
        assert_eq!(of(None, None), [(Nobody, 0), (Mtp, 0), (Mtp, 0)]);
        assert_eq!(of(copies(false), None), [(Nobody, 0), (Lookup, 0), (Lookup, 0), (Lookup, 0)]);
        assert_eq!(of(copies(true), None), [(Nobody, 0), (Prediction, 1), (Prediction, 2), (Prediction, 3)]);
        // One token the constraint is certain of makes the window the constraint's.
        assert_eq!(of(None, text(1)), [(Nobody, 0), (Mtp, 0), (Mtp, 0), (Forced, 0), (Forced, 0)]);
        assert_eq!(of(copies(true), text(1)), [(Nobody, 0), (Prediction, 1), (Prediction, 2), (Prediction, 3), (Forced, 3)]);
    }

    #[test]
    fn what_nobody_verified_counts_too() {
        // Twenty windows whose proposal would have been right, and whose MTP drafts would not.
        let h = Told::new(&[30, 31], None);
        let mut d = drafting((2, 3), Some(&h), None);
        for _ in 0..20 {
            look(&mut d);
            d.observe(0, 0, false, &[30]);
            d.leave(&[30, 5, 6, 0, 0, 0, 0, 0], 2);
        }
        look(&mut d);
        assert!(d.windows[1].written && d.windows[1].tokens > 1.85, "{:?}", d.windows[1]);
        assert!(d.look(50, true, false).1[0] < 0.3, "{:?}", d.mtp_right);
        // One that says how sure it is, is believed.
        let mut d = drafting((0, 3), Some(&Told::new(&[30, 31], Some(0.5))), None);
        for _ in 0..20 {
            look(&mut d);
            d.observe(0, 0, false, &[30]);
        }
        look(&mut d);
        near(d.windows[2].tokens, 1.75);
    }
}

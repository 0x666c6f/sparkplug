//! The drafts of one request: what its next window could hold, and what became of the last one.
//!
//! They come from three places. The MTP drafter leaves some in the step control block behind each step it
//! drafts in. A host drafter proposes others from the text (`draft`). A constraint cuts either where they
//! break its rules, and goes on with the text it is certain of (`constraint`). So a window is the MTP
//! drafter's, or the host writes it: a proposal, or the MTP drafts, and forced tokens behind them.
//!
//! In every step of the request, in this order: [`look`](Drafting::look), and the plan of the round picks
//! how many of the drafts run; [`write`](Drafting::write); then, with the tokens the step emitted,
//! [`observe`](Drafting::observe) and [`leave`](Drafting::leave). A replay of recorded texts does the same
//! without a model (`sparkplug_spec::replay`).
use super::constraint::allowed;
use super::draft::{HostDrafter, MtpWindow};
use super::k::{Acceptance, Average, Drafts, MAX_DRAFTS};
use crate::constraint::Constraint;
use crate::ids::TokenId;
use crate::telemetry::DraftSource;

/// Whose drafts a window begins with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum By {
    Mtp,
    Host,
}

/// Of the drafts of a window, those that ran and those that were kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Kept {
    pub ran: usize,
    pub kept: usize,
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
    /// The next window's: the first `own` are `by`'s, and `forced` more are the constraint's.
    window: [TokenId; MAX_DRAFTS],
    by: By,
    own: usize,
    forced: usize,
    /// The host drafter's last proposal is copied from what the request said it would answer.
    predicted: bool,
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
            window: [0; MAX_DRAFTS],
            by: By::Mtp,
            own: 0,
            forced: 0,
            predicted: false,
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

    /// The drafts for the next window, whether the host writes it, and those the MTP drafter could make
    /// for the window after it. `most_left`: the tokens the request may still emit, the next step's
    /// included. `room`: whether windows fit into the slot. `first`: the next step emits the first token, and
    /// the request has not said what that will be: the host drafter is not asked.
    ///
    /// Asks the host drafter and the constraint: to be called once for every step.
    pub fn look(&mut self, most_left: u32, room: bool, first: bool) -> (Drafts, bool, Drafts) {
        // A step emits one token more than the drafts it keeps, and so does the step before it.
        let within = |k: u8, others: u32| if room { (k as u32).min(most_left.saturating_sub(others)) as usize } else { 0 };
        let (at_hand, mut next) = (self.left.min(within(self.mtp_k, 1)), within(self.mtp_k, 2) as u8);
        let most = if first { 0 } else { within(self.host_k, 1) };
        let mut chances = self.mtp_right.chances();
        let mtp_chances = chances;
        let mut proposal = [0; MAX_DRAFTS];
        let mut proposed = 0;
        if let Some(h) = self.host.as_mut().filter(|_| most > 0) {
            let mtp = MtpWindow { drafts: &self.mtp[..at_hand], most: next };
            proposed = h.propose_beside((self.mtp_k > 0).then_some(mtp), &mut proposal[..most]).min(most);
            self.predicted = proposed > 0 && h.from_prediction();
        }
        if proposed > 0 {
            (self.by, self.window, self.own) = (By::Host, proposal, proposed);
            self.follow_rules(most);
        }
        if proposed > 0 && self.own + self.forced > 0 {
            chances = self.host_right.chances();
            if let Some(h) = self.host.as_mut() {
                // Of the whole proposal, whatever the constraint has left of it.
                let mut own = [0.0; MAX_DRAFTS];
                if h.chances(&mut own[..proposed]) {
                    chances[..proposed].copy_from_slice(&own[..proposed]);
                }
            }
            // What it is likely to go on with is the host drafter's to say, behind the step.
            next = if self.own > 0 { 0 } else { next };
        } else {
            (self.by, self.window, self.own) = (By::Mtp, self.mtp, at_hand);
            self.follow_rules(most.max(at_hand));
        }
        if let (By::Mtp, Some(h), true) = (self.by, self.host.as_mut(), next > 0) {
            next = h.mtp_drafts(next).min(next);
        }
        if self.forced > 0 {
            let before = self.own.checked_sub(1).map_or(1.0, |last| chances[last]);
            for (c, forced) in chances[self.own..].iter_mut().zip(self.forced_right.chances()) {
                *c = before * forced;
            }
        }
        let drafts = |most: usize, chances| Drafts { most: most as u8, chances, fixed: false };
        (drafts(self.own + self.forced, chances), self.written(self.own + self.forced), drafts(next as usize, mtp_chances))
    }

    /// Cuts the window's own drafts where the constraint does, and goes on with what it is certain of, up
    /// to `most` drafts in all.
    fn follow_rules(&mut self, most: usize) {
        self.forced = 0;
        if let Some(c) = self.constraint.as_mut().filter(|_| most > 0) {
            self.own = allowed(c.as_mut(), &self.window[..self.own]);
            self.forced = c.draft(&mut self.window[..most], self.own).min(most).saturating_sub(self.own);
        }
    }

    /// Whether the first `k` drafts of the window are not simply the MTP drafter's.
    pub fn written(&self, k: usize) -> bool {
        k > 0 && (self.by == By::Host || k > self.own)
    }

    /// Puts the window's first `k` drafts into the control block. Returns whether that changed it: the
    /// MTP drafter's are there already.
    pub fn write(&self, window_ids: &mut [TokenId; MAX_DRAFTS + 1], k: usize) -> bool {
        if self.written(k) {
            window_ids[1..=k].copy_from_slice(&self.window[..k]);
        }
        self.written(k)
    }

    /// Who drafted a window whose first `k` drafts ran. It has one source: the constraint, if it was certain
    /// of any token in it.
    pub fn source(&self, k: usize) -> DraftSource {
        match self.by {
            _ if k == 0 => DraftSource::None,
            _ if k > self.own => DraftSource::Forced,
            By::Mtp => DraftSource::Mtp,
            By::Host => DraftSource::Lookup,
        }
    }

    /// Whether the host drafter's drafts in the window are copied from the request's prediction.
    pub fn from_prediction(&self) -> bool {
        self.by == By::Host && self.predicted
    }

    /// Of a window whose first `k` drafts ran and `kept` of them were kept: the host drafter's, and the
    /// forced ones.
    pub fn shares(&self, k: usize, kept: usize) -> (Kept, Kept) {
        let own = Kept { ran: k.min(self.own), kept: kept.min(self.own) };
        let host = if self.by == By::Host { own } else { Kept::default() };
        (host, Kept { ran: k - own.ran, kept: kept - own.kept })
    }

    /// After a step that ran the window's first `k` drafts, kept `kept` of them and emitted `emitted`; a
    /// stop token may have ended it (`stopped`).
    pub fn observe(&mut self, k: usize, kept: usize, stopped: bool, emitted: &[TokenId]) {
        // All the drafts there were, whether the program verified them or not: the tokens tell.
        self.mtp_right.observe(&self.mtp[..self.left], emitted);
        let (own, forced) = self.window[..self.own + self.forced].split_at(self.own);
        if self.by == By::Host {
            self.host_right.observe(own, emitted);
        }
        if let Some(behind) = emitted.strip_prefix(own) {
            self.forced_right.observe(forced, behind);
        }
        let own = Kept { ran: k.min(self.own), kept: kept.min(self.own) };
        if let Some(h) = self.host.as_mut() {
            // A stop token ends the request: the draft after it was not refused.
            let refused = own.kept < own.ran && !stopped;
            match self.by {
                _ if own.ran == 0 => {}
                By::Host => h.observe(own.ran, own.kept, refused),
                By::Mtp => h.observe_mtp(own.ran, own.kept, refused),
            }
            h.extend(emitted);
        }
        if let Some(c) = self.constraint.as_mut() {
            c.commit(emitted);
        }
    }

    /// Behind a step that ran `k` drafts of the window: how many the host drafter wants the MTP drafter to
    /// make for the next one, where that did not draft in the step. `most_left` is as in
    /// [`look`](Self::look), for the next step.
    pub fn on_demand(&mut self, k: usize, most_left: u32) -> Drafts {
        let most = (self.mtp_k as u32).min(most_left.saturating_sub(1)) as u8;
        let asks = self.by == By::Host && k.min(self.own) > 0 && most > 0;
        let wanted = self.host.as_mut().filter(|_| asks).map_or(0, |h| h.mtp_on_demand(most).min(most));
        Drafts { most: wanted, chances: self.mtp_right.chances(), fixed: false }
    }

    /// The drafts the MTP drafter left behind the step, in the control block.
    pub fn leave(&mut self, window_ids: &[TokenId; MAX_DRAFTS + 1], drafts: u8) {
        self.mtp.copy_from_slice(&window_ids[1..]);
        self.left = drafts as usize;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    /// Proposes what it is told to, and writes down what it hears.
    #[derive(Clone, Default)]
    struct Told {
        proposal: Vec<TokenId>,
        sure: Option<f32>,
        /// It copies from the request's prediction.
        foretold: bool,
        makes: Option<u8>,
        behind: u8,
        heard: Arc<Mutex<Vec<String>>>,
    }

    impl Told {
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
            unreachable!("the engine says what there is beside it")
        }
        fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
            self.hear(format!("propose {} beside {:?}", out.len(), mtp.map(|m| (m.drafts.to_vec(), m.most))));
            let n = self.proposal.len().min(out.len());
            out[..n].copy_from_slice(&self.proposal[..n]);
            n
        }
        fn chances(&mut self, out: &mut [f32]) -> bool {
            self.sure.map(|p| out.fill(p)).is_some()
        }
        fn from_prediction(&self) -> bool {
            self.foretold
        }
        fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
            self.hear(format!("observe {drafted} {accepted} {refused}"));
        }
        fn mtp_drafts(&mut self, most: u8) -> u8 {
            self.hear(format!("mtp_drafts {most}"));
            self.makes.unwrap_or(most)
        }
        fn mtp_on_demand(&mut self, most: u8) -> u8 {
            self.hear(format!("on_demand {most}"));
            self.behind
        }
        fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
            self.hear(format!("observe_mtp {drafted} {accepted} {refused}"));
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

    fn drafting(ks: (u8, u8), host: Option<Told>, constraint: Option<Only>) -> Drafting {
        let mut d = Drafting::new(ks.0, ks.1, constraint.map(|c| c.boxed()));
        d.host = host.map(|h| Box::new(h) as Box<dyn HostDrafter>);
        d
    }

    /// The window the control block holds with the first `k` drafts of what `d` has.
    fn block(d: &Drafting, k: usize) -> Vec<TokenId> {
        let mut ids = [0; 8];
        ids[1..].copy_from_slice(&d.mtp);
        d.write(&mut ids, k);
        ids[1..=k].to_vec()
    }

    fn heard(h: &Told) -> Vec<String> {
        std::mem::take(&mut *h.heard.lock().unwrap())
    }

    #[test]
    fn a_window_holds_the_mtp_drafts_within_the_k_the_budget_and_the_room() {
        let mut d = drafting((2, 0), None, None);
        d.leave(&[9, 5, 6, 7, 0, 0, 0, 0], 3);
        let mut look = |left, room| {
            let (at_hand, written, next) = d.look(left, room, false);
            assert!(!written);
            (at_hand.most, next.most)
        };
        // A window of three rows emits up to three tokens, and the drafts made in it are for the step after.
        assert_eq!([50, 4, 3, 2, 1].map(|left| look(left, true)), [(2, 2), (2, 2), (2, 1), (1, 0), (0, 0)]);
        assert_eq!((look(50, false), look(50, true)), ((0, 0), (2, 2)));
        assert_eq!((block(&d, 2), d.written(2), d.shares(2, 1)), (vec![5, 6], false, Default::default()));
    }

    #[test]
    fn a_proposal_takes_the_window_from_the_mtp_drafter() {
        let h = Told { proposal: vec![30, 31, 32], ..Default::default() };
        let mut d = drafting((2, 3), Some(h.clone()), None);
        d.leave(&[9, 5, 6, 0, 0, 0, 0, 0], 2);
        let (at_hand, written, next) = d.look(50, true, false);
        assert_eq!((at_hand.most, written, next.most), (3, true, 0));
        assert_eq!((block(&d, 3), block(&d, 1)), (vec![30, 31, 32], vec![30]));
        // The plan ran two of them, and the second was refused.
        assert_eq!(d.shares(2, 1), (Kept { ran: 2, kept: 1 }, Kept::default()));
        d.observe(2, 1, false, &[30, 40]);
        let said = ["propose 3 beside Some(([5, 6], 2))", "observe 2 1 true", "extend [30, 40]"];
        assert_eq!(heard(&h), said);
        // Nothing of it ran: there is nothing to observe. A window the budget leaves no draft for is not
        // asked for, and neither is the first one, nor drafts nobody could use.
        d.look(50, true, false);
        d.observe(0, 0, false, &[41]);
        d.look(1, true, false);
        d.look(2, true, true);
        assert_eq!(heard(&h), ["propose 3 beside Some(([5, 6], 2))", "extend [41]"]);
        // The first step may be drafted behind.
        d.look(50, true, true);
        assert_eq!(heard(&h), ["mtp_drafts 2"]);
    }

    #[test]
    fn without_a_proposal_the_host_drafter_says_how_deep_the_mtp_drafter_goes() {
        let h = Told { makes: Some(1), behind: 5, ..Default::default() };
        let mut d = drafting((2, 3), Some(h.clone()), None);
        d.leave(&[9, 5, 6, 0, 0, 0, 0, 0], 2);
        let (at_hand, written, next) = d.look(50, true, false);
        assert_eq!((at_hand.most, written, next.most), (2, false, 1));
        d.observe(2, 0, true, &[7]);
        assert_eq!((d.on_demand(2, 50).most, d.on_demand(0, 50).most), (0, 0), "it drafted in the step");
        assert_eq!(heard(&h), ["propose 3 beside Some(([5, 6], 2))", "mtp_drafts 2", "observe_mtp 2 0 false", "extend [7]"]);
        // Behind a window of its own it may ask for drafts, within the K and the tokens left.
        let h = Told { proposal: vec![30], behind: 5, ..Default::default() };
        let mut d = drafting((2, 3), Some(h.clone()), None);
        d.look(50, true, false);
        assert_eq!([(1, 50), (1, 2), (1, 1), (0, 50)].map(|(k, left)| d.on_demand(k, left).most), [2, 1, 0, 0]);
        // A request that runs without the MTP drafter has no use for any, and says so.
        let mut d = drafting((0, 3), Some(h.clone()), None);
        heard(&h);
        assert_eq!((d.look(50, true, false).2.most, d.on_demand(1, 50).most), (0, 0));
        assert_eq!(heard(&h), ["propose 3 beside None"]);
    }

    #[test]
    fn drafts_that_break_the_rules_do_not_run_and_certain_text_is_drafted_behind_the_others() {
        let text = |certain| Some(Only { text: vec![5, 6, 7, 8, 9], at: 0, certain });
        let look = |d: &mut Drafting| {
            let (at_hand, written, next) = d.look(50, true, false);
            (block(d, at_hand.most as usize), written, next.most)
        };
        let left = |d: &mut Drafting, drafts: [TokenId; 2]| d.leave(&[1, drafts[0], drafts[1], 0, 0, 0, 0, 0], 2);
        // The second one is not what the text says; behind the first nothing is certain.
        let mut d = drafting((2, 3), None, text(5));
        left(&mut d, [5, 9]);
        assert_eq!(look(&mut d), (vec![5], false, 2));
        // The same where the text goes on in one way only: the window is the host's then.
        let mut d = drafting((2, 3), None, text(1));
        left(&mut d, [5, 9]);
        assert_eq!((look(&mut d), d.shares(3, 2)), ((vec![5, 6, 7], true, 2), (Kept::default(), Kept { ran: 2, kept: 1 })));
        // Of the drafts that ran, the first two were the model's tokens as well.
        d.observe(3, 3, false, &[5, 6, 7, 8]);
        assert_eq!((look(&mut d), d.shares(1, 1)), ((vec![9], true, 2), (Kept::default(), Kept { ran: 1, kept: 1 })));
        // MTP drafts that are all allowed and leave no room for more stay the MTP drafter's.
        let mut d = drafting((2, 2), None, text(1));
        left(&mut d, [5, 6]);
        assert_eq!(look(&mut d), (vec![5, 6], false, 2));
        // A request that runs without drafts is not asked for any.
        let mut d = drafting((0, 0), None, text(0));
        assert_eq!(look(&mut d), (vec![], false, 0));
    }

    #[test]
    fn a_proposal_against_the_rules_leaves_the_window_to_the_mtp_drafter() {
        let text = |certain| Some(Only { text: vec![5, 6, 7, 8, 9], at: 0, certain });
        let h = Told { proposal: vec![40, 41], ..Default::default() };
        let mut d = drafting((2, 3), Some(h.clone()), text(5));
        d.leave(&[1, 5, 6, 0, 0, 0, 0, 0], 2);
        let (at_hand, written, next) = d.look(50, true, false);
        assert_eq!((block(&d, at_hand.most as usize), written, next.most), (vec![5, 6], false, 2));
        d.observe(2, 2, false, &[5, 6, 7]);
        assert_eq!(heard(&h), ["propose 3 beside Some(([5, 6], 2))", "mtp_drafts 2", "observe_mtp 2 2 false", "extend [5, 6, 7]"]);
        // One that is right as far as it goes is continued.
        let h = Told { proposal: vec![5, 41], ..Default::default() };
        let mut d = drafting((2, 3), Some(h.clone()), text(1));
        let (at_hand, written, next) = d.look(50, true, false);
        assert_eq!((block(&d, at_hand.most as usize), written, next.most), (vec![5, 6, 7], true, 0));
        assert_eq!(d.shares(3, 3), (Kept { ran: 1, kept: 1 }, Kept { ran: 2, kept: 2 }));
        d.observe(3, 3, false, &[5, 6, 7, 8]);
        assert_eq!(heard(&h), ["propose 3 beside Some(([], 2))", "observe 1 1 false", "extend [5, 6, 7, 8]"]);
    }

    #[test]
    fn a_window_says_who_drafted_it() {
        let text = |certain| Some(Only { text: vec![5, 6, 7, 8, 9], at: 0, certain });
        let of = |host: Option<Told>, constraint| {
            let mut d = drafting((2, 4), host, constraint);
            d.leave(&[1, 5, 6, 0, 0, 0, 0, 0], 2);
            let at_hand = d.look(50, true, false).0.most as usize;
            ((0..=at_hand).map(|k| d.source(k)).collect::<Vec<_>>(), d.from_prediction())
        };
        use DraftSource::{Forced, Lookup, Mtp, None as Nobody};
        let copies = |foretold| Some(Told { proposal: vec![5, 6, 7], foretold, ..Default::default() });
        assert_eq!(of(None, None), (vec![Nobody, Mtp, Mtp], false));
        assert_eq!(of(copies(false), None), (vec![Nobody, Lookup, Lookup, Lookup], false));
        assert_eq!(of(copies(true), None), (vec![Nobody, Lookup, Lookup, Lookup], true));
        // One token the constraint is certain of makes the window the constraint's.
        assert_eq!(of(None, text(1)), (vec![Nobody, Mtp, Mtp, Forced, Forced], false));
        assert_eq!(of(copies(true), text(1)), (vec![Nobody, Lookup, Lookup, Lookup, Forced], true));
        // A prediction against the rules is nobody's draft: the window is the MTP drafter's.
        let against = Some(Told { proposal: vec![40], foretold: true, ..Default::default() });
        assert_eq!(of(against, text(5)), (vec![Nobody, Mtp, Mtp], false));
    }

    #[test]
    fn how_likely_a_window_is_right_follows_what_its_drafts_come_from() {
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} for {b}");
        let h = Told { proposal: vec![30, 31], ..Default::default() };
        let text = |certain| Some(Only { text: vec![30, 31, 32, 33], at: 0, certain });
        // The averages, until the text shows better.
        let mut d = drafting((2, 3), Some(h.clone()), None);
        let (at_hand, _, next) = d.look(50, true, false);
        near(at_hand.chances[1], 0.61 * 0.73);
        near(next.chances[1], 0.71 * 0.56);
        // Forced tokens behind them are as likely as the last of them, times their own chance.
        let mut d = drafting((2, 3), Some(h.clone()), text(2));
        near(d.look(50, true, false).0.chances[2], 0.61 * 0.73 * 0.9);
        let mut d = drafting((2, 3), None, text(0));
        near(d.look(50, true, false).0.chances[2], 0.9 * 0.9 * 0.9);
        // A drafter that knows better says so.
        let mut d = drafting((2, 3), Some(Told { sure: Some(0.97), ..h.clone() }), text(2));
        let c = d.look(50, true, false).0.chances;
        near(c[1], 0.97);
        near(c[2], 0.97 * 0.9);
        // Drafts that nobody verified count as well: twenty windows whose proposal would have been right.
        let mut d = drafting((2, 3), Some(h), None);
        for _ in 0..20 {
            d.look(50, true, false);
            d.observe(0, 0, false, &[30]);
        }
        let (at_hand, _, next) = d.look(50, true, false);
        assert!(at_hand.chances[0] > 0.85, "{at_hand:?}");
        near(next.chances[0], 0.71);
    }
}

//! Multi-slot continuous batching policy (ADR-003 revised): which decoding slots share a step
//! program, and the window that program runs.
//!
//! Every decoding slot is in one program of the round. A program runs one window size and one drafter for
//! all of its entries, so an entry with fewer drafts than the others verifies its own and pads the rest;
//! what a program computes for an entry never depends on the others.
//!
//! A program reads the trunk's weights once for all of its rows, so in a batch it is rows that streams
//! compete for. A draft that pays for a slot alone, whose step takes 14 ms before the first one, need not
//! pay in a step that seven others share. So [`plan_steps`] picks the programs and their windows out of what
//! all slots have on hand:
//!
//! **What it goes for** is the time that all streams take together, and not the most tokens per ms in this
//! round. A copy has only so many tokens to give, and they come cheap in any step: hurrying through them is
//! worth little. So the tokens of a slot are measured by the time they take it at its best, the least ms per
//! token of a program of slots like it, and the plan is the one that gets the most of such work done per
//! ms.
//!
//! **How it finds it.** The slots of a class stand in the order of what depth is worth to them, and programs
//! are stretches of that order. For work `w` and programs that take `t` ms the stretches that are best in
//! `w − r × t` are found exactly; then `r` is their `w ÷ t`, and so on until it no longer grows, which is the
//! most there is. It takes a few rounds and some microseconds. Only the order is a guess: of all the ways to put
//! random slots into programs, the best one gets 0.04 % more done on average, and 3 % at worst
//! `[MEASURED-CPU]`.
//!
//! **Who samples.** K14 samples most requests inside the program, and the host the others, from the logits of the
//! full head. The host draws for any request the token that K14 would, so a program of the host's can take slots of
//! K14's along. It takes longer than one of K14's, by the rest of the head and by what the host reads and draws
//! ([`HostCosts`](super::costs::HostCosts)), but far less than another pass over the weights. So a round with both
//! kinds is planned with them apart and with them together, and the plan that gets more done per ms runs. A round
//! with one kind has no such choice, and the programs it always had.
//!
//! Slots whose requests name their K have it, or one draft in a program over many ([`drafts_for_batch`]);
//! where all of them do, they take turns, and the same requests run the same programs every time.
use std::ops::Range;

use smallvec::SmallVec;

use super::k::{KRule, Need, Window, Windows, MAX_DRAFTS};
use crate::arch::Drafter;
use crate::backend::{SPK_MAX_BATCH, SPK_MAX_ENTRIES};
use crate::ids::RequestId;
use crate::speculation::k_for_batch;

/// `--max-concurrency` default.
pub const DEFAULT_MAX_CONCURRENCY: u32 = 8;
/// `--max-concurrency` maximum.
pub const MAX_CONCURRENCY: u32 = SPK_MAX_BATCH;
/// `--step-batch` default: the entries of one step program on the device.
pub const DEFAULT_STEP_BATCH: u32 = SPK_MAX_ENTRIES;
/// `EngineConfig::step_batch` maximum: every active slot in one program, on a backend that takes
/// as many entries (`DeviceCaps::step_entries`).
pub const MAX_STEP_BATCH: u32 = MAX_CONCURRENCY;

/// Drafts a program over `entries` slots makes for each of them when their requests have a fixed K:
/// `k` up to `full` slots, one above.
///
/// Another draft adds a row to every window. In a small batch the rows share the weights they
/// stream, and a row costs little; in a large one they share little more, and the second draft,
/// which is right about half as often as the first, no longer pays (ADR-003 has the measurements).
/// The first one does at every size.
pub fn drafts_for_batch(k: u8, entries: usize, full: usize) -> u8 {
    if entries <= full {
        k
    } else {
        k.min(1)
    }
}

/// The most drafts a window of a program over `entries` slots has: the windows of a program are
/// equally long and have `rows` rows together at most (`Backend::max_program_rows`), whatever the
/// requests ask for.
pub fn drafts_for_rows(entries: usize, rows: usize) -> u8 {
    k_for_batch(MAX_DRAFTS as u8, entries as u32, rows as u32)
}

/// What two slots must have in common to decode in one program, but for one thing: where both sampler sites are
/// in a round, those of the graph may go with the host's ([`StepClass::goes_with`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct StepClass {
    /// The host samples the step, from the full head's logits.
    pub host: bool,
    /// The Q2 screen serves the step.
    pub screened: bool,
    /// The drafter runs behind the step.
    pub speculates: bool,
    /// The slot has room for a window of drafts and for the drafts made after it. Without it the
    /// padding of the others' windows would write past the slot's end.
    pub room: bool,
}

impl StepClass {
    /// Whether a slot of this class, which K14 samples, can go through a program of the host's class `host`. The
    /// host draws the same token for it, by the same algorithm from the same seed.
    fn goes_with(self, host: StepClass) -> bool {
        !self.host && host.host && (self.speculates, self.room) == (host.speculates, host.room)
    }
}

/// A decoding slot as the plan sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepEntry {
    pub id: RequestId,
    pub class: StepClass,
    /// What its next window can hold.
    pub windows: Windows,
    /// The drafts that the MTP drafter could make for the step after it: how likely the first is right, the
    /// first two are, and so on.
    pub next: [f64; MAX_DRAFTS],
    /// Its request has a K of its own, and `windows` and `next` are what goes with it: it has them whatever
    /// they cost.
    pub fixed: bool,
    /// When the slot had its last step: the number of its program.
    pub stepped: u64,
}

/// One step program: its entries, in admission order, and its shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    pub class: StepClass,
    pub ids: SmallVec<[RequestId; MAX_STEP_BATCH as usize]>,
    /// The drafts each entry verifies, at most `k`.
    pub drafts: SmallVec<[u8; MAX_STEP_BATCH as usize]>,
    /// The program's windows have `1 + k` rows.
    pub k: u8,
    /// What the drafter does once the rows are sampled.
    pub drafter: Drafter,
}

impl BatchPlan {
    pub fn entries(&self) -> usize {
        self.ids.len()
    }

    /// Rows of each entry's window.
    pub fn window(&self) -> usize {
        1 + self.k as usize
    }
}

/// The depths of a window: 0 to 7 drafts.
const DEPTHS: usize = MAX_DRAFTS + 1;

/// Rounds of a search at the most. It takes a few; the bound is there for figures that nobody can reckon with, from
/// a table of costs or a drafter: they make a poor plan, and must not keep the engine at it.
const ROUNDS: usize = 32;

/// Slots that share a program: a stretch of the order, and the drafts their windows have rows for.
#[derive(Debug, Clone, PartialEq)]
struct Group {
    of: Range<usize>,
    k: usize,
}

/// The programs of a round while they are looked for. The first ones, at a rate of nothing, are one for each slot.
type Groups = SmallVec<[Group; MAX_CONCURRENCY as usize]>;

/// The programs of a round: one or two, or for sixteen slots with nothing but copies four of four.
pub type Plans = SmallVec<[BatchPlan; 8]>;

/// Slots that may share a program: a stretch of the order. If their requests all name their K, they take turns.
struct Class {
    of: Range<usize>,
    turns: bool,
    /// Whether the drafter runs behind their steps.
    speculates: bool,
}

/// The best programs for the first slots of a class: the last of them has those from `from` on.
struct Cut {
    value: f64,
    from: usize,
    k: usize,
}

/// The least drafts of a program whose slots have a K of their own.
#[derive(Default)]
struct Own {
    /// Of the MTP drafter: made for a program of this size already.
    made: usize,
    /// Of the host, who did not know how many slots would share the program.
    written: usize,
}

impl Own {
    fn add(&mut self, slot: &StepEntry) {
        let Window { drafts, written, .. } = slot.windows[MAX_DRAFTS];
        if slot.fixed {
            let of = if written { &mut self.written } else { &mut self.made };
            *of = drafts.max(*of);
        }
    }

    fn least(&self, slots: usize, rule: &KRule) -> usize {
        self.made.max(drafts_for_batch(self.written as u8, slots, rule.full) as usize).min(rule.deepest(slots))
    }
}

/// The slots of a round, in the order in which programs are cut out of them.
struct Search<'a> {
    slots: &'a [StepEntry],
    rule: &'a KRule,
    /// The most slots of a program.
    most: usize,
    /// Whether some that K14 samples can go with some of the host's: then it counts who samples a program.
    both: bool,
    order: SmallVec<[usize; 16]>,
    classes: SmallVec<[Class; 4]>,
    /// The work that the slots before one of the order get done, by the drafts there are rows for.
    before: SmallVec<[[f64; DEPTHS]; 17]>,
}

impl<'a> Search<'a> {
    /// `together`: a class of the host's joins one that it can take into its programs.
    fn new(slots: &'a [StepEntry], max_entries: usize, rule: &'a KRule, together: bool) -> Self {
        let most = max_entries.clamp(1, rule.rows.clamp(1, MAX_STEP_BATCH as usize));
        let work: SmallVec<[[f64; DEPTHS]; 16]> = slots
            .iter()
            .map(|s| {
                // The time of a token in a program of slots like it, as many as there are and have the rows.
                let like_it = |k: usize| match slots.len().min(most).min(rule.rows / (1 + k)) {
                    0 => f64::INFINITY,
                    entries => ms(rule, entries, k, s.class.speculates) / (entries as f64 * s.windows[k].tokens),
                };
                let token_ms = (0..DEPTHS).map(like_it).fold(f64::INFINITY, f64::min);
                s.windows.map(|w| w.tokens * token_ms)
            })
            .collect();
        let goes_with = |h: &StepEntry| slots.iter().map(|s| s.class).find(|s| s.goes_with(h.class));
        let both = rule.costs.mixes() && slots.iter().any(|h| goes_with(h).is_some());
        let class: SmallVec<[StepClass; 16]> = slots.iter().map(|s| goes_with(s).filter(|_| both && together).unwrap_or(s.class)).collect();
        let host = |i: usize| slots[i].class.host;
        let mut order: SmallVec<[usize; 16]> = (0..slots.len()).collect();
        order.sort_unstable_by_key(|&i| (class[i], i));
        let mut classes = SmallVec::new();
        let mut from = 0;
        while from < order.len() {
            let of = from..from + order[from..].iter().take_while(|&&i| class[i] == class[order[from]]).count();
            let these = &mut order[of.clone()];
            let turns = these.iter().all(|&i| slots[i].fixed);
            if turns {
                // Those that ran together part only if others have left. If the first program is the host's anyway, it is
                // the host's that move up into it, and otherwise the others.
                let first = these.iter().map(|&i| slots[i].stepped).min();
                let hosts = these.iter().any(|&i| host(i) && Some(slots[i].stepped) == first);
                these.sort_unstable_by_key(|&i| (slots[i].stepped, host(i) != hosts, i));
            } else {
                // Slots that go deep are beside their like.
                let depth = |i: usize| work[i][MAX_DRAFTS] - work[i][0];
                these.sort_unstable_by(|&a, &b| host(a).cmp(&host(b)).then(depth(b).total_cmp(&depth(a))).then(a.cmp(&b)));
            }
            classes.push(Class { of: of.clone(), turns, speculates: class[order[from]].speculates });
            from = of.end;
        }
        let mut before: SmallVec<[[f64; DEPTHS]; 17]> = SmallVec::from_elem([0.0; DEPTHS], 1);
        for (j, &i) in order.iter().enumerate() {
            before.push(std::array::from_fn(|k| before[j][k] + work[i][k]));
        }
        Search { slots, rule, most, both, order, classes, before }
    }

    /// The programs that get the most done per ms, in the order they run, and how much that is.
    fn best(&self) -> (Groups, f64) {
        let mut groups = Groups::new();
        let mut rate = 0.0;
        for _ in 0..ROUNDS {
            groups.clear();
            for class in &self.classes {
                if class.turns {
                    self.take_turns(class, &mut groups);
                } else {
                    self.cut(class, rate, &mut groups);
                }
            }
            let work: f64 = groups.iter().map(|g| self.work(g.of.clone(), g.k)).sum();
            let ms: f64 = groups.iter().map(|g| self.ms(g)).sum();
            // Each round's programs do more per ms than the last one's, until there are no better ones.
            if work <= rate * ms * (1.0 + 1e-9) {
                break;
            }
            rate = work / ms;
        }
        groups.sort_unstable_by_key(|g| self.order[g.of.clone()].iter().map(|&i| (self.slots[i].stepped, i)).min());
        (groups, rate)
    }

    fn work(&self, of: Range<usize>, k: usize) -> f64 {
        self.before[of.end][k] - self.before[of.start][k]
    }

    /// What a program over so many slots takes longer, by its K, if the `host` samples one of them and so all of them.
    /// It counts where a round has both kinds: one of a single kind is planned by the same times whichever that is.
    fn host_ms(&self, slots: usize, host: bool) -> [f64; DEPTHS] {
        if self.both && host {
            std::array::from_fn(|k| self.rule.costs.host_ms(slots * (1 + k)))
        } else {
            [0.0; DEPTHS]
        }
    }

    fn ms(&self, g: &Group) -> f64 {
        let (n, class) = (g.of.len(), |j: usize| self.slots[self.order[j]].class);
        ms(self.rule, n, g.k, class(g.of.start).speculates) + self.host_ms(n, g.of.clone().any(|j| class(j).host))[g.k]
    }

    /// Whether by these programs nobody waits for more of them than there are others. Behind the last step of a slot
    /// came the rest of that round's, and before its next one come those ahead of its own.
    fn fair(&self, groups: &[Group]) -> bool {
        let behind = |i: usize| self.rule.programs.saturating_sub(self.slots[i].stepped) as usize;
        let others = (0..self.slots.len()).map(behind).max().unwrap_or(0).max(groups.len() - 1);
        groups.iter().enumerate().all(|(ahead, g)| self.order[g.of.clone()].iter().all(|&i| behind(i) + ahead <= others))
    }

    /// Programs of slots whose requests name their K: those that have waited longest are in the first one. By
    /// that order the programs keep their slots from round to round, those of one that has lost a slot move
    /// up, and a new stream comes last.
    fn take_turns(&self, class: &Class, groups: &mut Groups) {
        for from in class.of.clone().step_by(self.most) {
            let of = from..(from + self.most).min(class.of.end);
            let mut own = Own::default();
            self.order[of.clone()].iter().for_each(|&i| own.add(&self.slots[i]));
            groups.push(Group { k: own.least(of.len(), self.rule), of });
        }
    }

    /// The programs for the slots of a class that are worth the most, where a ms is worth `rate`.
    fn cut(&self, class: &Class, rate: f64, groups: &mut Groups) {
        let start = class.of.start;
        let mut cuts: SmallVec<[Cut; 17]> = SmallVec::new();
        cuts.push(Cut { value: 0.0, from: start, k: 0 });
        for to in start + 1..=class.of.end {
            let mut best = Cut { value: f64::NEG_INFINITY, from: to - 1, k: 0 };
            let (mut own, mut host) = (Own::default(), false);
            for from in (start.max(to.saturating_sub(self.most))..to).rev() {
                let slot = &self.slots[self.order[from]];
                own.add(slot);
                host |= slot.class.host;
                let entries = to - from;
                let more = self.host_ms(entries, host);
                let ms = |k: usize| ms(self.rule, entries, k, class.speculates) + more[k];
                for k in own.least(entries, self.rule)..=self.rule.deepest(entries) {
                    let value = cuts[from - start].value + self.work(from..to, k) - rate * ms(k);
                    if value > best.value {
                        best = Cut { value, from, k };
                    }
                }
            }
            cuts.push(best);
        }
        let mut to = class.of.end;
        while to > start {
            let Cut { from, k, .. } = cuts[to - start];
            groups.push(Group { of: from..to, k });
            to = from;
        }
    }
}

/// The time of a program whose windows hold `k` drafts, as far as the search can know it: how many the MTP
/// drafter makes behind it is picked afterwards.
fn ms(rule: &KRule, entries: usize, k: usize, speculates: bool) -> f64 {
    rule.costs.program_ms(entries, 1 + k, if speculates { Drafter::Draft(1) } else { Drafter::Off })
}

/// The programs of one round, at most `max_entries` slots of one class to each, and each slot in one of
/// them. Slots that K14 samples go with some of the host's where that gets more done per ms.
///
/// The first program is the one with the slot that has waited longest, and so on. So a slot never waits for
/// more programs than there are others, whoever comes or goes in between: before its next step come only
/// those with a slot that has waited as long, and behind its last one came the others. Slots of both kinds that
/// take turns together part only if that stays so.
pub fn plan_steps(decoding: &[StepEntry], max_entries: usize, rule: &KRule) -> Plans {
    let mut search = Search::new(decoding, max_entries, rule, false);
    let (mut groups, rate) = search.best();
    if search.both {
        let together = Search::new(decoding, max_entries, rule, true);
        let (theirs, more) = together.best();
        if more > rate || !search.fair(&groups) {
            (search, groups) = (together, theirs);
        }
    }
    let mut plans = Plans::new();
    for Group { of, k } in groups {
        let mut entries: SmallVec<[usize; MAX_STEP_BATCH as usize]> = search.order[of].into();
        // In admission order, a set of slots that stays together keeps its places.
        entries.sort_unstable();
        // One slot that the host samples makes it a program of the host's.
        let class = entries.iter().map(|&i| decoding[i].class).max_by_key(|c| c.host).expect("a program has a slot");
        plans.push(BatchPlan {
            class,
            ids: entries.iter().map(|&i| decoding[i].id).collect(),
            drafts: entries.iter().map(|&i| decoding[i].windows[k].drafts as u8).collect(),
            k: k as u8,
            drafter: if class.speculates { Drafter::Track } else { Drafter::Off },
        });
    }
    for (i, p) in plans.iter_mut().enumerate() {
        let needs = decoding.iter().filter(|e| p.ids.contains(&e.id)).map(|e| Need::before(e.windows[p.k as usize].needs, e.next, e.fixed));
        let needs: SmallVec<[Need; MAX_STEP_BATCH as usize]> = needs.collect();
        // Where every slot may go on without them, it is known behind the step who needs some
        // (`Runner::draft_on_demand`), and otherwise the drafter only keeps its KV rows.
        if p.class.speculates && needs.iter().any(|n| n.chance == 1.0) {
            let made = rule.make(&needs, rule.probes(i));
            p.drafter = if made > 0 { Drafter::Draft(made) } else { Drafter::Track };
        }
    }
    plans
}

#[cfg(test)]
mod tests {
    use super::super::costs::{CostLine, HostCosts, StepCosts};
    use super::super::k::{Acceptance, Average};
    use super::*;

    const SCREENED: StepClass = StepClass { host: false, screened: true, speculates: true, room: true };
    const HOST: StepClass = StepClass { host: true, screened: false, ..SCREENED };
    /// The rows of a step program on the device.
    const ROWS: usize = crate::backend::SPK_STEP_ROWS as usize;

    /// How often the first draft of the MTP drafter is right, and the first two: on average, and for a text
    /// that it is good at or bad at.
    const USUAL: [f64; 2] = [0.71, 0.40];
    const EASY: [f64; 2] = [0.95, 0.90];
    const HARD: [f64; 2] = [0.20, 0.05];

    /// A slot with drafts at hand of which the first is right so often, the first two, and so on; and the same
    /// of those that the MTP drafter could make for the step after.
    fn slot(id: u64, at_hand: &[f64], next: &[f64]) -> StepEntry {
        let windows = std::array::from_fn(|k| {
            let right = &at_hand[..k.min(at_hand.len())];
            Window { drafts: right.len(), tokens: 1.0 + right.iter().sum::<f64>(), ..Window::PLAIN }
        });
        let mut likely = [0.0; MAX_DRAFTS];
        likely[..next.len()].copy_from_slice(next);
        StepEntry { id: RequestId(id), class: SCREENED, windows, next: likely, fixed: false, stepped: 0 }
    }

    /// One that copies, `drafts` ahead: each is right so often behind the ones before it.
    fn copy(id: u64, drafts: usize, sure: f64) -> StepEntry {
        let right: Vec<f64> = (1..=drafts as i32).map(|n| sure.powi(n)).collect();
        let mut e = slot(id, &right, &USUAL);
        for w in e.windows.iter_mut().filter(|w| w.drafts > 0) {
            (w.written, w.needs) = (true, 1.0 - right[w.drafts - 1]);
        }
        e
    }

    /// One whose request names its K, with so many drafts at hand, and a use for so many in the step after.
    fn own(id: u64, at_hand: usize, next: usize) -> StepEntry {
        let right = Acceptance::of(Average::MTP).right(MAX_DRAFTS);
        StepEntry { fixed: true, ..slot(id, &right[..at_hand], &right[..next]) }
    }

    fn written(e: StepEntry) -> StepEntry {
        StepEntry { windows: e.windows.map(|w| Window { written: w.drafts > 0, ..w }), ..e }
    }

    /// The same slot, of a request that the host samples.
    fn hosts(e: StepEntry) -> StepEntry {
        StepEntry { class: StepClass { host: true, screened: false, ..e.class }, ..e }
    }

    /// The same slots, the host sampling those named.
    fn some_hosts(e: &[StepEntry], named: &[u64]) -> Vec<StepEntry> {
        e.iter().map(|e| if named.contains(&e.id.0) { hosts(*e) } else { *e }).collect()
    }

    fn rule(full: usize, programs: u64) -> KRule {
        KRule { full, rows: ROWS, costs: StepCosts::default(), programs }
    }

    fn planned(decoding: &[StepEntry], max_entries: usize, full: usize) -> Plans {
        plan_steps(decoding, max_entries, &rule(full, 0))
    }

    fn all(n: u64, of: impl Fn(u64) -> StepEntry) -> Vec<StepEntry> {
        (0..n).map(of).collect()
    }

    /// Who shares a program, and the drafts of its windows.
    fn cut(plans: &[BatchPlan]) -> Vec<(Vec<u64>, u8)> {
        plans.iter().map(|p| (p.ids.iter().map(|i| i.0).collect(), p.k)).collect()
    }

    #[test]
    fn slots_of_one_class_share_a_program() {
        let e = all(5, |i| own(i, 2, 2));
        let p = planned(&e, 8, 8);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].entries(), p[0].k, p[0].window(), p[0].drafter), (5, 2, 3, Drafter::Draft(2)));
        assert_eq!(p[0].drafts[..], [2; 5]);
        let sizes = |max| planned(&e, max, 8).iter().map(|p| p.entries()).collect::<Vec<_>>();
        assert_eq!((sizes(4), sizes(1), sizes(0)), (vec![4, 1], vec![1; 5], vec![1; 5]));
        assert!(planned(&[], 8, 8).is_empty());
        assert_eq!((DEFAULT_MAX_CONCURRENCY, MAX_CONCURRENCY), (8, 16));
        assert_eq!((DEFAULT_STEP_BATCH, MAX_STEP_BATCH), (16, 16));
    }

    #[test]
    fn an_entry_verifies_its_own_drafts_and_pads_the_rest() {
        let p = &planned(&[own(0, 0, 2), own(1, 1, 2), own(2, 2, 2), own(3, 1, 0), own(4, 0, 0)], 8, 8)[0];
        assert_eq!((p.k, &p.drafts[..]), (2, &[0, 1, 2, 1, 0][..]));
        let p = &planned(&[own(0, 1, 1), own(1, 0, 1)], 8, 8)[0];
        assert_eq!((p.k, p.drafter), (1, Drafter::Draft(1)));
    }

    #[test]
    fn the_drafter_makes_what_the_next_step_can_verify() {
        let drafter = |next: &[usize]| {
            let e: Vec<StepEntry> = next.iter().enumerate().map(|(i, &n)| own(i as u64, 0, n)).collect();
            planned(&e, 8, 8)[0].drafter
        };
        assert_eq!([drafter(&[2]), drafter(&[1]), drafter(&[0])], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Track]);
        assert_eq!(drafter(&[0, 1, 0]), Drafter::Draft(1), "the entry that can use the most decides");
    }

    #[test]
    fn a_large_batch_makes_one_draft_a_slot() {
        let drafter = |n: u64, k: usize, full: usize| {
            let p = &planned(&all(n, |i| own(i, k, k)), 8, full)[0];
            assert_eq!(p.k, k as u8, "the drafts at hand are verified whatever the batch");
            p.drafter
        };
        assert_eq!([1, 3, 4, 8].map(|n| drafter(n, 2, 3)), [Drafter::Draft(2), Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([drafter(8, 2, 8), drafter(1, 2, 0), drafter(8, 1, 3)], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([(2, 3), (2, 4), (1, 4), (0, 4), (0, 1)].map(|(k, n)| drafts_for_batch(k, n, 3)), [2, 1, 1, 0, 0]);
        // Slots that cannot share a program are counted program by program.
        assert_eq!(planned(&all(6, |i| own(i, 2, 2)), 3, 3).iter().map(|p| p.drafter).collect::<Vec<_>>(), [Drafter::Draft(2); 2]);
    }

    #[test]
    fn drafts_the_host_wrote_are_cut_as_the_drafters_are_made() {
        // Where the K is the request's own: one draft in a program over many slots.
        let k = |n: u64| {
            let p = &planned(&all(n, |i| written(own(i, 2, 0))), 8, 3)[0];
            (p.k, p.drafter)
        };
        assert_eq!([1, 3, 4, 8].map(k), [(2, Drafter::Track), (2, Drafter::Track), (1, Drafter::Track), (1, Drafter::Track)]);
        // The drafter's were made for a program of this size already, and a row that is there is used.
        let p = &planned(&all(4, |i| if i == 0 { written(own(i, 2, 0)) } else { own(i, 2, 2) }), 8, 3)[0];
        assert_eq!((p.k, &p.drafts[..]), (2, &[2, 2, 2, 2][..]));
    }

    #[test]
    fn compatible_streams_fill_one_program_before_splitting() {
        for n in (1..=17).chain([31, 32, 33]) {
            for k in [0, 1] {
                let slots = all(n, |i| own(i, k, k));
                let plans = planned(&slots, DEFAULT_STEP_BATCH as usize, 3);
                let ids: Vec<_> = (0..n).collect();
                let expected: Vec<_> = ids.chunks(16).map(|group| (group.to_vec(), k as u8)).collect();
                assert_eq!(cut(&plans), expected);
                assert!(plans.iter().all(|p| p.drafts.len() == p.entries() && p.entries() * p.window() <= ROWS));
            }
        }
        for n in 9..=16 {
            let slots = all(n, |i| slot(i, &USUAL[..1], &USUAL));
            assert_eq!(cut(&planned(&slots, 16, 3)), [((0..n).collect(), 1)]);
        }
        let slots = all(17, |i| own(i, 1, 1));
        assert_eq!(planned(&slots, 17, 3).len(), 2);
    }

    #[test]
    fn a_program_has_at_most_32_rows() {
        let deepest = [7, 7, 7, 7, 5, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1];
        assert_eq!(std::array::from_fn(|i| drafts_for_rows(i + 1, ROWS)), deepest);
        for (n, k) in (1..=16u64).zip(deepest) {
            // Seven drafts at hand, and room to make seven more, at every size: the requests' own, and those of
            // drafters that are nearly always right.
            for of in [&|i| own(i, 7, 7), &|i| written(own(i, 7, 7))] as [&dyn Fn(u64) -> StepEntry; 2] {
                let p = &planned(&all(n, of), 16, 16)[0];
                let drafter = if k > 0 { Drafter::Draft(k) } else { Drafter::Track };
                assert_eq!((p.k, &p.drafts[..], p.drafter), (k, &vec![k; n as usize][..], drafter), "{n} slots");
            }
            for of in [&|i| slot(i, &[0.99; 7], &[0.99; 7]), &|i| copy(i, 7, 0.99)] as [&dyn Fn(u64) -> StepEntry; 2] {
                let p = planned(&all(n, of), 16, 16);
                assert!(p.iter().all(|p| p.entries() * p.window() <= ROWS && p.entries() * (1 + p.drafter.drafts() as usize) <= ROWS), "{n} slots");
                assert_eq!(p.iter().map(|p| p.entries()).sum::<usize>(), n as usize);
            }
        }
        // Version 1's windows fit a program of eight.
        let p = &planned(&all(8, |i| own(i, 2, 2)), 8, 8)[0];
        assert_eq!((p.k, p.drafter), (2, Drafter::Draft(2)));
    }

    #[test]
    fn the_slot_that_has_waited_longest_is_in_the_first_program() {
        let plain = StepClass { speculates: false, ..SCREENED };
        let e = |id, class, stepped| StepEntry { class, stepped, ..own(id, 0, 0) };
        let order = |entries: &[StepEntry], max| -> Vec<Vec<u64>> { cut(&planned(entries, max, 8)).into_iter().map(|(ids, _)| ids).collect() };
        // Request 1 was in the first program of the last round, and 2 and 3 in the second. With
        // request 0 gone, 2 is the first in admission order.
        assert_eq!(order(&[e(2, plain, 7), e(3, plain, 7), e(1, SCREENED, 6)], 8), [vec![1], vec![2, 3]]);
        // Sixteen slots in programs of eight; the first one of them ends.
        let sixteen = all(16, |i| e(i, SCREENED, 1 + i / 8));
        assert_eq!(order(&sixteen, 8), [(0..8).collect::<Vec<_>>(), (8..16).collect()]);
        assert_eq!(order(&sixteen[1..], 8), [(1..9).collect::<Vec<_>>(), (9..16).collect()]);
        // One that starts now goes last, though it came before most of the others.
        let late = [&[e(0, SCREENED, 1), e(20, SCREENED, 3)], &sixteen[1..10]].concat();
        assert_eq!(order(&late, 8), [(0..8).collect::<Vec<_>>(), vec![20, 8, 9]]);
        // Where the engine picks the programs, those with drafts to run are beside each other; the turns are the same.
        let mixed = |first: u64| {
            all(11, |i| StepEntry { stepped: if i == first { 1 } else { 2 }, ..if i % 4 == 1 { copy(i, 7, 0.98) } else { slot(i, &HARD, &HARD) } })
        };
        assert_eq!(cut(&planned(&mixed(9), 8, 3))[0], (vec![1, 5, 9], 7));
        let p = cut(&planned(&mixed(4), 8, 3));
        assert_eq!((p[0].1, p[0].0.contains(&4), p[1].clone()), (0, true, (vec![1, 5, 9], 7)), "{p:?}");
    }

    #[test]
    fn slots_that_need_different_programs_do_not_share_one() {
        let other = |id, class| StepEntry { class, ..own(id, 2, 2) };
        let full = StepClass { room: false, ..SCREENED };
        let plain = StepClass { speculates: false, ..SCREENED };
        // One of the host's goes with others that need the same of the drafter and have as much room: with none here.
        let host = StepClass { speculates: false, room: false, ..HOST };
        for fixed in [true, false] {
            // What a slot without room can run is one row.
            let cramped = StepEntry { class: full, ..own(1, 0, 0) };
            let e = [own(0, 2, 2), cramped, other(2, host), own(3, 1, 2), other(4, plain)].map(|e| StepEntry { fixed, ..e });
            let p = planned(&e, 8, 8);
            assert_eq!(cut(&p).into_iter().map(|(ids, _)| ids).collect::<Vec<_>>(), [vec![0, 3], vec![1], vec![2], vec![4]]);
            assert_eq!((p[1].k, p[1].drafter), (0, Drafter::Track), "no room for a window: one row, and the drafter keeps its context");
            assert_eq!(p[3].drafter, Drafter::Off);
        }
    }

    /// What a round takes if a program for each kind of slot is one way to run it, and one for all of them is
    /// another: `graphs` slots that K14 samples and `hosts` of the host's, with windows of `window` rows.
    fn apart_and_together(costs: StepCosts, graphs: usize, hosts: usize, window: usize) -> (f64, f64) {
        let ms = |slots| costs.program_ms(slots, window, Drafter::Draft(1));
        (ms(graphs) + ms(hosts) + costs.host_ms(hosts * window), ms(graphs + hosts) + costs.host_ms((graphs + hosts) * window))
    }

    #[test]
    fn a_slot_that_the_host_samples_takes_the_others_into_its_program() {
        for drafts in 0..=2 {
            for fixed in [true, false] {
                // Seven requests with the default sampling and one, say, with log-probabilities.
                let default = all(8, |i| StepEntry { fixed, ..own(i, drafts, drafts) });
                let p = planned(&some_hosts(&default, &[3]), 8, 8);
                assert_eq!((p.len(), p[0].class), (1, HOST), "{drafts} drafts at hand: one pass over the weights");
                let (apart, together) = apart_and_together(StepCosts::default(), 7, 1, p[0].window());
                assert!(together < apart, "{together} ms for {apart}");
                // It is the program of eight default ones but for who samples it, and all are in their places.
                let alike = planned(&default, 8, 8);
                assert_eq!(alike.len(), 1);
                assert_eq!(p[0], BatchPlan { class: HOST, ..alike[0].clone() });
            }
        }
        // Whoever is the odd one, and however many there are of each kind.
        for named in [&[0][..], &[7], &[1, 4, 6], &[0, 1, 2, 3, 4, 5, 6]] {
            let p = planned(&some_hosts(&all(8, |i| own(i, 1, 1)), named), 8, 8);
            assert_eq!((p.len(), p[0].class, p[0].entries()), (1, HOST, 8), "{named:?}");
        }
    }

    #[test]
    fn a_round_of_one_kind_is_planned_as_if_there_were_no_other() {
        let round = |e: &[StepEntry]| planned(e, 8, 8).iter().map(|p| (p.class, p.entries(), p.k)).collect::<Vec<_>>();
        let default = all(8, |i| own(i, 1, 1));
        assert_eq!(round(&default), [(SCREENED, 8, 1)]);
        assert_eq!(round(&some_hosts(&default, &[0, 1, 2, 3, 4, 5, 6, 7])), [(HOST, 8, 1)]);
        // Whatever the host's sampling costs: the programs are those of a planner that knows nothing of it.
        let costs = [HostCosts::default(), HostCosts { program_ms: 0.0, row_ms: 0.0 }, HostCosts { program_ms: 1e3, row_ms: 1e3 }];
        let mut rng = Rng(31);
        for trial in 0..500 {
            let kind = rng.below(3);
            let default: Vec<StepEntry> = (0..1 + rng.below(16)).map(|i| StepEntry { fixed: kind == 0 || rng.below(3) < kind, ..rng.slot(i, 1) }).collect();
            let named: Vec<u64> = (0..16).collect();
            let rule = rule(3, trial);
            let want = plan_steps(&default, 8, &KRule { costs: rule.costs.apart(), ..rule });
            assert!(want.iter().all(|p| p.class == SCREENED));
            for host in costs {
                let rule = KRule { costs: rule.costs.with_host(host), ..rule };
                assert_eq!(plan_steps(&default, 8, &rule), want, "trial {trial}, {host:?}");
                let of_the_host = plan_steps(&some_hosts(&default, &named), 8, &rule);
                assert!(of_the_host.iter().all(|p| p.class == HOST));
                assert_eq!(of_the_host.into_iter().map(|p| BatchPlan { class: SCREENED, ..p }).collect::<Plans>(), want, "trial {trial}, {host:?}");
            }
        }
    }

    #[test]
    fn where_another_pass_costs_less_than_the_hosts_rows_the_kinds_part() {
        let e = some_hosts(&all(8, |i| own(i, 0, 0)), &[3]);
        let plan = |costs| plan_steps(&e, 8, &KRule { costs, ..rule(8, 0) }).iter().map(|p| (p.class, p.entries())).collect::<Vec<_>>();
        // Weights that are read in no time, and a head that takes long for every row.
        let light = CostLine { pass_ms: 0.5, batch_ms: 0.1, ..CostLine::default() }.costs().unwrap();
        assert_eq!(plan(light.with_host(HostCosts { program_ms: 2.0, row_ms: 2.0 })), [(SCREENED, 7), (HOST, 1)]);
        // It is the table that decides, from one program to two.
        let mut were = vec![];
        for costs in [StepCosts::default(), light] {
            for row_ms in [0.0, 0.05, 0.15, 0.5, 1.5, 2.5, 5.0] {
                let costs = costs.with_host(HostCosts { row_ms, ..HostCosts::default() });
                let (apart, together) = apart_and_together(costs, 7, 1, 1);
                let programs = plan(costs).len();
                assert_eq!(programs, if together < apart { 1 } else { 2 }, "{row_ms} ms a row: {together} ms for {apart}");
                were.push(programs);
            }
        }
        assert_eq!(were, [1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 2, 2]);
        // What the full head takes once is paid with the host's own slot already, and does not part them.
        assert_eq!(plan(StepCosts::default().with_host(HostCosts { program_ms: 100.0, row_ms: 0.0 })), [(HOST, 8)]);
        // An engine whose screen may miss a token has no such programs at all.
        assert_eq!(plan(StepCosts::default().apart()), [(SCREENED, 7), (HOST, 1)]);
    }

    #[test]
    fn a_program_of_both_kinds_keeps_to_the_bounds_of_any() {
        let plan = |e: &[StepEntry], most| planned(e, most, 3);
        // More slots than a program takes: no more programs than there have to be, and one is the host's.
        let p = plan(&some_hosts(&all(12, |i| own(i, 0, 0)), &[5]), 8);
        assert_eq!((p.len(), p.iter().filter(|p| p.class == HOST).count()), (2, 1), "{p:?}");
        assert!(p.iter().all(|p| p.entries() <= 8));
        assert_eq!(plan(&some_hosts(&all(3, |i| own(i, 0, 0)), &[1]), 1).len(), 3, "a program for each slot");
        // Four copies fill the rows of a program, so another slot has to have one of its own.
        let copies = [copy(0, 7, 0.99), copy(1, 7, 0.99), copy(2, 7, 0.99), copy(3, 7, 0.99)];
        let p = plan(&[&copies[..], &[hosts(copy(4, 7, 0.99))]].concat(), 8);
        assert!(p.iter().all(|p| p.entries() * p.window() <= ROWS), "{p:?}");
        // Who names a K has it, and the others verify what they have beside it.
        let p = &plan(&[own(0, 1, 1), hosts(own(1, 2, 2)), own(2, 0, 0)], 8)[0];
        assert_eq!((p.class, p.k, &p.drafts[..], p.drafter), (HOST, 2, &[1, 2, 0][..], Drafter::Draft(2)));
        // One without the drafter, or without room for a window, does not go with those that have them.
        for other in [StepClass { speculates: false, ..HOST }, StepClass { room: false, ..HOST }] {
            let p = plan(&[own(0, 0, 0), StepEntry { class: other, ..own(1, 0, 0) }], 8);
            assert_eq!(p.iter().map(|p| p.class).collect::<Vec<_>>(), [SCREENED, other]);
        }
    }

    #[test]
    fn by_turns_programs_of_both_kinds_keep_their_slots() {
        for named in [&[5][..], &[0, 9], &[2, 3, 11]] {
            let mut slots = some_hosts(&all(12, |i| own(i, 1, 1)), named);
            let mut programs = 0;
            let mut round = |slots: &mut Vec<StepEntry>| {
                let plans = planned(slots, 8, 3);
                for p in &plans {
                    programs += 1;
                    slots.iter_mut().filter(|e| p.ids.contains(&e.id)).for_each(|e| e.stepped = programs);
                }
                cut(&plans)
            };
            round(&mut slots);
            let second = round(&mut slots);
            assert_eq!(second.len(), 2);
            for _ in 0..5 {
                assert_eq!(round(&mut slots), second, "{named:?}");
            }
        }
    }

    #[test]
    fn nobody_who_names_a_k_waits_for_more_programs_than_there_are_others() {
        let mut rng = Rng(41);
        // Streams come and go, and of ten so many are the host's.
        for (most, of_the_host) in [(8, 0), (8, 1), (8, 5), (3, 4), (8, 10)] {
            let (mut slots, mut programs, mut before, mut both): (Vec<StepEntry>, u64, u64, usize) = (vec![], 0, 0, 0);
            for id in 0..4_000 {
                slots.retain(|_| rng.below(40) > 0);
                if slots.len() < 16 && rng.below(2) == 0 {
                    let new = StepEntry { stepped: programs + 1, ..own(id, 1, 1) };
                    slots.push(if rng.below(10) < of_the_host { hosts(new) } else { new });
                }
                let plans = plan_steps(&slots, most, &rule(8, programs));
                let others = before.max(plans.len() as u64).max(1) - 1;
                let ran = programs;
                for p in &plans {
                    let ahead = programs - ran;
                    programs += 1;
                    let mut kinds = [false; 2];
                    for e in slots.iter_mut().filter(|e| p.ids.contains(&e.id)) {
                        let waited = ran.saturating_sub(e.stepped) + ahead;
                        assert!(waited <= others, "round {id}: request {} waited for {waited} programs, and there are {others} others", e.id.0);
                        kinds[e.class.host as usize] = true;
                        e.stepped = programs;
                    }
                    both += usize::from(kinds == [true; 2]);
                }
                before = plans.len() as u64;
            }
            assert_eq!(both > 500, (1..10).contains(&of_the_host), "{both} programs of both kinds");
        }
    }

    #[test]
    fn the_engine_picks_what_pays_for_the_slots_of_a_program() {
        let plan = |right: &[[f64; 2]]| {
            let e: Vec<StepEntry> = right.iter().enumerate().map(|(i, r)| slot(i as u64, r, r)).collect();
            let p = planned(&e, 8, 3);
            assert!(p.iter().all(|p| p.drafts.iter().all(|&d| d == p.k)), "every slot has two drafts at hand");
            p.iter().map(|p| (p.entries(), p.k, p.drafter.drafts())).collect::<Vec<_>>()
        };
        // With the usual drafts it makes what the fixed rule does. Two that are there already pay for five slots.
        assert_eq!([1, 3, 5, 8].map(|n| plan(&vec![USUAL; n])), [(1, 2, 2), (3, 2, 2), (5, 2, 1), (8, 1, 1)].map(|p| vec![p]));
        // Slots for whom the drafter is nearly always right, and slots for whom it seldom is.
        assert_eq!((plan(&[EASY; 8]), plan(&[HARD; 8])), (vec![(8, 2, 2)], vec![(8, 0, 0)]));
        // It is the sum over the slots of a program that counts.
        assert_eq!(plan(&[EASY, EASY, EASY, EASY, EASY, EASY, USUAL, USUAL]), [(8, 2, 2)]);
        // Of the second draft that is made for three of eight only the next plan can say that it has no row.
        assert_eq!(plan(&[EASY, EASY, EASY, HARD, HARD, HARD, HARD, HARD]), [(8, 1, 2)]);
        // And how it is packed: of slots that cannot all share a program, those that are alike do.
        let mixed = all(8, |i| if i % 2 == 0 { slot(i, &EASY, &EASY) } else { slot(i, &HARD, &HARD) });
        assert_eq!(cut(&planned(&mixed, 4, 3)), [(vec![0, 2, 4, 6], 2), (vec![1, 3, 5, 7], 0)]);
    }

    #[test]
    fn a_draft_that_pays_alone_need_not_pay_beside_others() {
        let new = |i| slot(i, &USUAL, &USUAL);
        let plan = |copies: u64, others: u64| cut(&planned(&all(copies + others, |i| if i < copies { copy(i, 7, 0.97) } else { new(i) }), 8, 3));
        // A copy runs to the end of the window, alone or among its like: three of them fill a program that way.
        assert_eq!([plan(1, 0), plan(3, 0)], [vec![(vec![0], 7)], vec![(vec![0, 1, 2], 7)]]);
        // Beside others its depth costs a row of each: no more than pay for them too.
        let (ids, k) = plan(1, 7).swap_remove(0);
        assert!(ids == (0..8).collect::<Vec<_>>() && k <= 2, "{ids:?} {k}");
        // Another program for three that copy would cost all of them a pass over the weights. Where there has to be
        // another one, it is theirs.
        assert_eq!((plan(3, 5), plan(3, 8)), (vec![((0..8).collect(), 2)], vec![(vec![0, 1, 2], 7), ((3..11).collect(), 2)]));
    }

    /// Random numbers from a seed: SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        /// A slot with drafts of any kind: most are short of certain.
        fn slot(&mut self, id: u64, classes: u64) -> StepEntry {
            let class = StepClass { screened: self.below(classes) == 0, speculates: self.below(4 * classes) < 4, ..SCREENED };
            let class = if classes > 1 && self.below(3) == 0 { StepClass { host: true, screened: false, ..class } } else { class };
            let (drafts, copies) = (self.below(MAX_DRAFTS as u64 + 1) as usize, self.below(2) == 0);
            let sure = self.unit();
            let mut right = |n: usize| {
                let mut path = 1.0;
                let mut next = || {
                    path *= 1.0 - (1.0 - sure) * self.unit();
                    path
                };
                (0..n).map(|_| next()).collect::<Vec<f64>>()
            };
            let (at_hand, next) = (right(if copies { drafts } else { drafts.min(2) }), right(2));
            let e = StepEntry { class, stepped: self.below(4), ..slot(id, &at_hand, &next[..if class.speculates { 2 } else { 0 }]) };
            if copies {
                written(e)
            } else {
                e
            }
        }
    }

    /// Work and ms of every way to put `left` into programs of up to `most` slots.
    fn every_plan(s: &Search<'_>, most: usize, left: &[usize], done: (f64, f64), each: &mut impl FnMut(f64, f64)) {
        let Some((&first, rest)) = left.split_first() else { return each(done.0, done.1) };
        let class = s.classes.iter().find(|c| c.of.contains(&first)).unwrap();
        // The first slot's program: with any of the others.
        for with in 0..1u32 << rest.len() {
            let (mine, others): (Vec<_>, Vec<_>) = rest.iter().enumerate().partition(|(i, _)| with >> i & 1 == 1);
            let of = |slots: Vec<(usize, &usize)>| slots.into_iter().map(|(_, &j)| j).collect::<Vec<_>>();
            let (group, others) = ([vec![first], of(mine)].concat(), of(others));
            if group.len() > most || !group.iter().all(|j| class.of.contains(j)) {
                continue;
            }
            let more = s.host_ms(group.len(), group.iter().any(|&j| s.slots[s.order[j]].class.host));
            let ms = |k: usize| ms(s.rule, group.len(), k, class.speculates) + more[k];
            for k in 0..=s.rule.deepest(group.len()) {
                let work: f64 = group.iter().map(|&j| s.work(j..j + 1, k)).sum();
                every_plan(s, most, &others, (done.0 + work, done.1 + ms(k)), each);
            }
        }
    }

    #[test]
    fn hardly_another_plan_gets_more_done_per_ms() {
        let mut rng = Rng(77);
        // The last costs make another pass over the weights free, so that slots of one class part.
        let free_pass = CostLine { pass_ms: 0.0, batch_ms: 0.0, ..CostLine::default() }.costs().unwrap();
        for (costs, parts) in [(StepCosts::default(), 0), (CostLine::default().costs().unwrap(), 0), (free_pass, 15)] {
            for rows in [40, 24, 11] {
                let rule = KRule { rows, costs, ..rule(3, 0) };
                let (mut parted, mut short, trials) = (0, 0.0, 300);
                for trial in 0..trials {
                    let slots: Vec<StepEntry> = (0..1 + rng.below(5)).map(|i| rng.slot(i, 1 + trial % 2)).collect();
                    let s = Search::new(&slots, 5, &rule, true);
                    let (groups, rate) = s.best();
                    // The kinds may part here too, as they do in the plan that keeps them apart.
                    assert!(Search::new(&slots, 5, &rule, false).best().1 <= rate * (1.0 + 1e-6), "trial {trial}");
                    let work: f64 = groups.iter().map(|g| s.work(g.of.clone(), g.k)).sum();
                    let time: f64 = groups.iter().map(|g| s.ms(g)).sum();
                    let mut best = 0.0f64;
                    every_plan(&s, 5, &(0..slots.len()).collect::<Vec<_>>(), (0.0, 0.0), &mut |work, ms| best = best.max(work / ms));
                    // The order that slots part in is a guess.
                    let of = work / time / best;
                    assert!(of <= 1.0 + 1e-9 && of > 0.96, "trial {trial}: {of} of the best plan");
                    short += 1.0 - of;
                    parted += usize::from(groups.len() > s.classes.len());
                }
                assert!(short < 1e-3 * trials as f64, "{rows} rows: {short} plans' worth is lost in {trials}");
                assert!(parted >= parts, "{rows} rows: {parted} of {trials} part by choice");
            }
        }
    }

    #[test]
    fn figures_that_make_no_sense_make_a_plan_too() {
        let odd = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0, 1e308, 5e-324];
        let line = |ms| CostLine { pass_ms: ms, row_ms: ms, batch_ms: 0.0, entry_ms: 0.0, draft_ms: 0.0, draft_entry_ms: 0.0 };
        let costs = [StepCosts::default(), line(1e308).costs().unwrap(), line(5e-324).costs().unwrap()];
        let mut rng = Rng(9);
        for trial in 0..500 {
            let mut slots: Vec<StepEntry> = (0..1 + rng.below(16)).map(|i| StepEntry { fixed: rng.below(3) == 0, ..rng.slot(i, 1) }).collect();
            for w in slots.iter_mut().flat_map(|e| &mut e.windows) {
                if rng.below(4) == 0 {
                    w.tokens = odd[rng.below(odd.len() as u64) as usize];
                }
            }
            let of_the_host = StepCosts::default().with_host(HostCosts { program_ms: odd[trial as usize % 7], row_ms: odd[trial as usize / 7 % 7] });
            let slots = some_hosts(&slots, &[1, 4, 5][..trial as usize % 4]);
            for costs in costs.into_iter().chain([of_the_host]) {
                let plans = plan_steps(&slots, 8, &KRule { costs, ..rule(3, trial) });
                assert_eq!(plans.iter().map(|p| p.entries()).sum::<usize>(), slots.len(), "trial {trial}");
                assert!(plans.iter().all(|p| p.entries() <= 8 && p.entries() * p.window() <= ROWS), "trial {trial}: {plans:?}");
            }
        }
    }

    #[test]
    fn a_plan_has_every_slot_once_and_no_window_it_cannot_run() {
        let mut rng = Rng(5);
        let (mut parted, mut mixed) = (0, 0);
        for trial in 0..2_000 {
            let slots: Vec<StepEntry> = (0..rng.below(17)).map(|i| StepEntry { fixed: rng.below(3) == 0, ..rng.slot(i, 2) }).collect();
            let (max_entries, rows) = (1 + rng.below(16) as usize, 1 + rng.below(40) as usize);
            let plans = plan_steps(&slots, max_entries, &KRule { rows, ..rule(3, trial) });
            let mut seen: Vec<u64> = plans.iter().flat_map(|p| p.ids.iter().map(|id| id.0)).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..slots.len() as u64).collect::<Vec<_>>(), "trial {trial}");
            for p in &plans {
                let of: Vec<&StepEntry> = p.ids.iter().map(|id| &slots[id.0 as usize]).collect();
                assert!(p.entries() <= max_entries && p.entries() * p.window() <= rows.max(1) && p.ids.windows(2).all(|w| w[0].0 < w[1].0));
                // Its class is that of all its slots, or the host's with some that K14 could sample.
                assert!(of.iter().any(|e| e.class == p.class) && of.iter().all(|e| e.class == p.class || e.class.goes_with(p.class)));
                mixed += usize::from(of.iter().any(|e| e.class != p.class));
                assert!(of.iter().zip(&p.drafts).all(|(e, &d)| d <= p.k && d as usize == e.windows[p.k as usize].drafts));
                // No row that nobody uses, and no drafts that nobody may have.
                assert_eq!(p.drafts.iter().max(), Some(&p.k), "trial {trial}: {p:?}");
                let most = of.iter().map(|e| e.next.iter().filter(|p| **p > 0.0).count()).max().unwrap();
                assert!(p.drafter.drafts() as usize <= most && (p.drafter == Drafter::Off) == !p.class.speculates, "trial {trial}: {p:?}");
            }
            // The first program is that of the slot that has waited longest, and so on.
            let waited: Vec<(u64, u64)> = plans.iter().map(|p| p.ids.iter().map(|id| (slots[id.0 as usize].stepped, id.0)).min().unwrap()).collect();
            assert!(waited.windows(2).all(|w| w[0] < w[1]), "trial {trial}: {waited:?}");
            parted += usize::from(plans.len() > 1);
        }
        assert!(parted > 500 && mixed > 500, "{parted} {mixed}");
    }

    #[test]
    fn slots_that_cannot_use_a_draft_do_not_pay_for_one() {
        // Eight slots of which one has two drafts at hand: they are not worth a row in every window.
        let p = &planned(&all(8, |i| slot(i, if i == 3 { &USUAL } else { &[] }, &USUAL)), 8, 3)[0];
        assert_eq!((p.k, &p.drafts[..], p.drafter), (0, &[0; 8][..], Drafter::Draft(1)));
        // Seven that emit their last token now leave the drafts of the next step to one: a program over
        // eight slots makes none for it alone.
        let p = &planned(&all(8, |i| if i == 0 { slot(i, &USUAL, &USUAL) } else { slot(i, &[], &[]) }), 8, 3)[0];
        assert_eq!((p.k, p.drafter), (0, Drafter::Track));
        // Alone it has two, or as many as it has a use for.
        let alone = |at_hand, next| {
            let p = &planned(&[slot(0, &USUAL[..at_hand], &USUAL[..next])], 8, 3)[0];
            (p.k, p.drafter.drafts())
        };
        assert_eq!([alone(0, 0), alone(1, 0), alone(2, 1), alone(2, 2)], [(0, 0), (1, 0), (2, 1), (2, 2)]);
    }

    #[test]
    fn a_program_of_copies_leaves_the_drafts_until_it_is_known_who_needs_them() {
        let drafter = |e: &[StepEntry]| planned(e, 8, 3).iter().map(|p| p.drafter).collect::<Vec<_>>();
        assert_eq!(drafter(&all(3, |i| copy(i, 7, 0.9))), [Drafter::Track]);
        // One that has none for the step needs some for the next one, and then all have them.
        assert!(drafter(&[copy(0, 7, 0.9), slot(1, &[], &USUAL)]).iter().all(|d| d.drafts() > 0));
        // The same for requests that name their K.
        let own_copy = |i| StepEntry { fixed: true, ..copy(i, 2, 0.9) };
        assert_eq!((drafter(&all(3, own_copy)), drafter(&[own_copy(0), own(1, 0, 2)])), (vec![Drafter::Track], vec![Drafter::Draft(2)]));
    }

    #[test]
    fn a_slot_with_a_k_of_its_own_has_it_beside_the_others() {
        // Its two rows run in every window, so the others verify what they have, and get two drafts.
        let p = &planned(&all(8, |i| if i == 5 { own(5, 2, 2) } else { slot(i, &HARD[..i as usize % 3], &HARD) }), 8, 8)[0];
        assert_eq!((p.k, &p.drafts[..], p.drafter), (2, &[0, 1, 2, 0, 1, 2, 0, 1][..], Drafter::Draft(2)));
        // K = 0 is a K of its own, too, and holds nobody back. A draft beside it costs two rows, though: a
        // second one that would pay for a lone slot does not.
        let beside = |e: &[StepEntry]| planned(e, 8, 3)[0].drafts.to_vec();
        let other = slot(1, &[0.71, 0.33], &USUAL);
        assert_eq!((beside(&[other]), beside(&[own(0, 0, 0), other])), (vec![2], vec![0, 1]));
    }

    #[test]
    fn now_and_then_a_program_makes_a_draft_more_than_pays() {
        let drafts = |right: [f64; 2], programs| {
            let p = &plan_steps(&all(8, |i| slot(i, &right, &right)), 8, &rule(3, programs))[0];
            (p.k, p.drafter)
        };
        // The seventeenth program: nobody verifies more for it.
        assert_eq!((drafts(HARD, 15), drafts(HARD, 16), drafts(HARD, 17)), ((0, Drafter::Track), (0, Drafter::Draft(1)), (0, Drafter::Track)));
        assert_eq!((drafts(USUAL, 15), drafts(USUAL, 16)), ((1, Drafter::Draft(1)), (1, Drafter::Draft(2))));
        assert_eq!(drafts(EASY, 16), (2, Drafter::Draft(2)), "not more than the most");
        // A program whose slots all have a K of their own does not.
        assert_eq!(plan_steps(&all(8, |i| own(i, 1, 2)), 8, &rule(3, 16))[0].drafter, Drafter::Draft(1));
    }
}

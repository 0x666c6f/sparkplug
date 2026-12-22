//! Multi-slot continuous batching policy (ADR-003 revised): which decoding slots share a step
//! program, and the window that program runs.
//!
//! The decoding slots of a round run in as few programs as their needs allow. A program runs one
//! window size and one drafter for all of its entries, so an entry with fewer drafts than the
//! others verifies its own and pads the rest; what a program computes for an entry never depends
//! on the others. How many drafts its windows hold is picked for each program, by what they are worth
//! to its slots (`k`); slots whose requests name their K have it, or one draft in a program over many
//! ([`drafts_for_batch`]).
use smallvec::SmallVec;

use super::k::{Drafts, KRule, MAX_DRAFTS};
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

/// What two slots must have in common to decode in one program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// A decoding slot as the plan sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepEntry {
    pub id: RequestId,
    pub class: StepClass,
    /// The drafts its window can verify now.
    pub at_hand: Drafts,
    /// The host wrote them, and did not know how many slots would share the program.
    pub written: bool,
    /// The drafts the MTP drafter could make for the step after it.
    pub next: Drafts,
    /// When the slot had its last step: the number of its program.
    pub stepped: u64,
}

/// One step program: its entries, in admission order, and its shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    pub class: StepClass,
    pub ids: SmallVec<[RequestId; 8]>,
    /// The drafts each entry verifies, at most `k`.
    pub drafts: SmallVec<[u8; 8]>,
    /// The program's windows have `1 + k` rows.
    pub k: u8,
    /// What the drafter does once the rows are sampled.
    pub drafter: Drafter,
}

impl BatchPlan {
    /// `probe`: make a draft more than pays (`KRule::PROBE_EVERY`).
    fn of(class: StepClass, entries: &[&StepEntry], rule: &KRule, probe: bool) -> BatchPlan {
        let n = entries.len();
        // Without room for a window none is written, whatever there is at hand.
        let within = |d: Drafts| if class.room { d } else { Drafts { most: 0, ..d } };
        let at_hand = |e: &&StepEntry| {
            let d = within(e.at_hand);
            // The MTP drafter's were made by the rule for the last program.
            let most = if e.written && d.fixed { drafts_for_batch(d.most, n, rule.full) } else { d.most };
            Drafts { most, ..d }
        };
        let at_hand: SmallVec<[Drafts; 8]> = entries.iter().map(at_hand).collect();
        let next: SmallVec<[Drafts; 8]> = entries.iter().map(|e| within(e.next)).collect();
        let (make, rate) = rule.make(&next, probe);
        let k = rule.verify(&at_hand, rate);
        BatchPlan {
            class,
            ids: entries.iter().map(|e| e.id).collect(),
            k,
            // Rows that run for others are an entry's to use.
            drafts: at_hand.iter().map(|d| d.most.min(k)).collect(),
            drafter: match class.speculates {
                false => Drafter::Off,
                true if make > 0 => Drafter::Draft(make),
                // The KV rows that keep the drafter's context whole.
                true => Drafter::Track,
            },
        }
    }

    pub fn entries(&self) -> usize {
        self.ids.len()
    }

    /// Rows of each entry's window.
    pub fn window(&self) -> usize {
        1 + self.k as usize
    }
}

/// The programs of one round: the decoding slots grouped by class, at most `max_entries` to a
/// program, and each slot in one of them, with as many drafts as `rule` has for the program.
///
/// The slots that have waited longest are in the first program. By that order the programs keep
/// their slots from round to round, those of one that has lost a slot move up, and a new stream
/// comes last — so a slot never waits for more programs than there are others, whoever comes or
/// goes in between.
pub fn plan_steps(decoding: &[StepEntry], max_entries: usize, rule: &KRule) -> SmallVec<[BatchPlan; 2]> {
    let mut waited: SmallVec<[usize; 16]> = (0..decoding.len()).collect();
    waited.sort_by_key(|&i| decoding[i].stepped);
    let mut groups: SmallVec<[(StepClass, SmallVec<[usize; 8]>); 2]> = SmallVec::new();
    for i in waited {
        let class = decoding[i].class;
        match groups.iter_mut().find(|(c, g)| *c == class && g.len() < max_entries.max(1)) {
            Some((_, g)) => g.push(i),
            None => groups.push((class, SmallVec::from_slice(&[i]))),
        }
    }
    let plan = |(i, (class, mut g)): (usize, (StepClass, SmallVec<[usize; 8]>))| {
        g.sort_unstable();
        BatchPlan::of(class, &g.iter().map(|&i| &decoding[i]).collect::<SmallVec<[_; 8]>>(), rule, rule.probes(i))
    };
    groups.into_iter().enumerate().map(plan).collect()
}

#[cfg(test)]
mod tests {
    use super::super::costs::CostLine;
    use super::super::k::{Acceptance, Average, Chances};
    use super::*;

    const SCREENED: StepClass = StepClass { host: false, screened: true, speculates: true, room: true };
    /// The rows of a step program on the device.
    const ROWS: usize = crate::backend::SPK_STEP_ROWS as usize;

    /// A slot whose request names its K, with so many drafts at hand, and a use for so many in the step
    /// after.
    fn entry(id: u64, at_hand: u8, next: u8) -> StepEntry {
        let drafts = |most| Drafts { most, chances: Acceptance::of(Average::MTP).chances(), fixed: true };
        StepEntry { id: RequestId(id), class: SCREENED, at_hand: drafts(at_hand), written: false, next: drafts(next), stepped: 0 }
    }

    /// One that leaves it to the engine, with drafts that are right so often.
    fn free(id: u64, at_hand: u8, next: u8, right: [f32; 2]) -> StepEntry {
        let mut chances = Chances::default();
        chances[..2].copy_from_slice(&right);
        let drafts = |most| Drafts { most, chances, fixed: false };
        StepEntry { at_hand: drafts(at_hand), next: drafts(next), ..entry(id, 0, 0) }
    }

    fn rule(full: usize, programs: u64) -> KRule {
        KRule { full, rows: ROWS, costs: CostLine::default().costs().unwrap(), programs, floor: 0.0, mtp: 0 }
    }

    fn planned(decoding: &[StepEntry], max_entries: usize, full: usize) -> SmallVec<[BatchPlan; 2]> {
        plan_steps(decoding, max_entries, &rule(full, 0))
    }

    #[test]
    fn slots_of_one_class_share_a_program() {
        let e: Vec<StepEntry> = (0..5).map(|i| entry(i, 2, 2)).collect();
        let p = planned(&e, 8, 8);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].entries(), p[0].k, p[0].window(), p[0].drafter), (5, 2, 3, Drafter::Draft(2)));
        assert_eq!(p[0].drafts[..], [2; 5]);
        let sizes = |max| planned(&e, max, 8).iter().map(|p| p.entries()).collect::<Vec<_>>();
        assert_eq!((sizes(4), sizes(1), sizes(0)), (vec![4, 1], vec![1; 5], vec![1; 5]));
        assert!(planned(&[], 8, 8).is_empty());
        assert_eq!((DEFAULT_MAX_CONCURRENCY, MAX_CONCURRENCY), (8, 16));
        assert_eq!((DEFAULT_STEP_BATCH, MAX_STEP_BATCH), (8, 16));
    }

    #[test]
    fn an_entry_verifies_its_own_drafts_and_pads_the_rest() {
        let p = &planned(&[entry(0, 0, 2), entry(1, 1, 2), entry(2, 2, 2), entry(3, 1, 0), entry(4, 0, 0)], 8, 8)[0];
        assert_eq!((p.k, &p.drafts[..]), (2, &[0, 1, 2, 1, 0][..]));
        let p = &planned(&[entry(0, 1, 1), entry(1, 0, 1)], 8, 8)[0];
        assert_eq!((p.k, p.drafter), (1, Drafter::Draft(1)));
    }

    #[test]
    fn the_drafter_makes_what_the_next_step_can_verify() {
        let drafter = |next: &[u8]| {
            let e: Vec<StepEntry> = next.iter().enumerate().map(|(i, &n)| entry(i as u64, 0, n)).collect();
            planned(&e, 8, 8)[0].drafter
        };
        assert_eq!([drafter(&[2]), drafter(&[1]), drafter(&[0])], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Track]);
        assert_eq!(drafter(&[0, 1, 0]), Drafter::Draft(1), "the entry that can use the most decides");
    }

    #[test]
    fn a_large_batch_makes_one_draft_a_slot() {
        let drafter = |n: u64, k: u8, full: usize| {
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, k, k)).collect();
            let p = &planned(&e, 8, full)[0];
            assert_eq!(p.k, k, "the drafts at hand are verified whatever the batch");
            p.drafter
        };
        assert_eq!([1, 3, 4, 8].map(|n| drafter(n, 2, 3)), [Drafter::Draft(2), Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([drafter(8, 2, 8), drafter(1, 2, 0), drafter(8, 1, 3)], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([(2, 3), (2, 4), (1, 4), (0, 4), (0, 1)].map(|(k, n)| drafts_for_batch(k, n, 3)), [2, 1, 1, 0, 0]);
        // Slots that cannot share a program are counted program by program.
        let e: Vec<StepEntry> = (0..6).map(|i| entry(i, 2, 2)).collect();
        assert_eq!(planned(&e, 3, 3).iter().map(|p| p.drafter).collect::<Vec<_>>(), [Drafter::Draft(2); 2]);
    }

    #[test]
    fn drafts_the_host_wrote_are_cut_as_the_drafters_are_made() {
        let written = |e: StepEntry| StepEntry { written: true, ..e };
        // Where the K is the request's own: one draft in a program over many slots.
        let k = |n: u64| {
            let e: Vec<StepEntry> = (0..n).map(|i| written(entry(i, 2, 0))).collect();
            (planned(&e, 8, 3)[0].k, planned(&e, 8, 3)[0].drafter)
        };
        assert_eq!([1, 3, 4, 8].map(k), [(2, Drafter::Track), (2, Drafter::Track), (1, Drafter::Track), (1, Drafter::Track)]);
        // The drafter's were made for a program of this size already.
        let e: Vec<StepEntry> = (0..4).map(|i| if i == 0 { written(entry(i, 2, 0)) } else { entry(i, 2, 2) }).collect();
        assert_eq!((planned(&e, 8, 3)[0].k, &planned(&e, 8, 3)[0].drafts[..]), (2, &[1, 2, 2, 2][..]));
        // Where the engine picks it, by what they are worth: eight copies of a text are, one is not.
        let copies = |n: u64| -> Vec<StepEntry> { (0..8).map(|i| if i < n { written(free(i, 2, 0, [0.95, 0.90])) } else { free(i, 0, 2, USUAL) }).collect() };
        assert_eq!((planned(&copies(8), 8, 3)[0].k, planned(&copies(1), 8, 3)[0].k), (2, 0));
    }

    #[test]
    fn a_program_has_at_most_24_rows() {
        let deepest = [7, 7, 7, 5, 3, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
        assert_eq!(std::array::from_fn(|i| drafts_for_rows(i + 1, ROWS)), deepest);
        for (n, k) in (1..=16u64).zip(deepest) {
            // Seven drafts at hand, and room to make seven more, at every size: the requests' own, those of
            // drafters that are nearly always right, and drafts the host wrote.
            let sure = |e: StepEntry| {
                let drafts = Drafts { most: 7, chances: [0.99; 7], fixed: false };
                StepEntry { at_hand: drafts, next: drafts, ..e }
            };
            let own = |i| entry(i, 7, 7);
            let kinds: [&dyn Fn(u64) -> StepEntry; 3] = [&own, &|i| sure(own(i)), &|i| StepEntry { written: true, ..sure(own(i)) }];
            for of in kinds {
                let e: Vec<StepEntry> = (0..n).map(of).collect();
                let p = &planned(&e, 16, 16)[0];
                let drafter = if k > 0 { Drafter::Draft(k) } else { Drafter::Track };
                assert_eq!((p.k, &p.drafts[..], p.drafter), (k, &vec![k; n as usize][..], drafter), "{n} slots");
                assert!(p.entries() * p.window() <= ROWS, "{n} slots");
            }
        }
        // Version 1's windows fit a program of eight.
        let e: Vec<StepEntry> = (0..8).map(|i| entry(i, 2, 2)).collect();
        assert_eq!((planned(&e, 8, 8)[0].k, planned(&e, 8, 8)[0].drafter), (2, Drafter::Draft(2)));
    }

    #[test]
    fn the_slot_that_has_waited_longest_is_in_the_first_program() {
        let host = StepClass { host: true, screened: false, ..SCREENED };
        let e = |id, class, stepped| StepEntry { class, stepped, ..entry(id, 0, 0) };
        let order = |entries: &[StepEntry], max| -> Vec<Vec<u64>> { planned(entries, max, 8).iter().map(|p| p.ids.iter().map(|i| i.0).collect()).collect() };
        // Request 1 was in the first program of the last round, and 2 and 3 in the second. With
        // request 0 gone, 2 is the first in admission order.
        assert_eq!(order(&[e(2, host, 7), e(3, host, 7), e(1, SCREENED, 6)], 8), [vec![1], vec![2, 3]]);
        // Sixteen slots in programs of eight; the first one of them ends.
        let all: Vec<StepEntry> = (0..16).map(|i| e(i, SCREENED, 1 + i / 8)).collect();
        assert_eq!(order(&all, 8), [(0..8).collect::<Vec<_>>(), (8..16).collect()]);
        assert_eq!(order(&all[1..], 8), [(1..9).collect::<Vec<_>>(), (9..16).collect()]);
        // One that starts now goes last, though it came before most of the others.
        let late = [&[e(0, SCREENED, 1), e(20, SCREENED, 3)], &all[1..10]].concat();
        assert_eq!(order(&late, 8), [(0..8).collect::<Vec<_>>(), vec![20, 8, 9]]);
    }

    #[test]
    fn slots_that_need_different_programs_do_not_share_one() {
        let other = |id, class| StepEntry { class, ..entry(id, 2, 2) };
        let full = StepClass { room: false, ..SCREENED };
        let host = StepClass { host: true, screened: false, ..SCREENED };
        let plain = StepClass { speculates: false, ..SCREENED };
        let p = planned(&[entry(0, 2, 2), other(1, full), other(2, host), entry(3, 1, 2), other(4, plain)], 8, 8);
        let ids: Vec<Vec<u64>> = p.iter().map(|p| p.ids.iter().map(|i| i.0).collect()).collect();
        assert_eq!(ids, [vec![0, 3], vec![1], vec![2], vec![4]]);
        assert_eq!((p[1].k, p[1].drafter), (0, Drafter::Track), "no room for a window: one row, and the drafter keeps its context");
        assert_eq!(p[3].drafter, Drafter::Off);
    }

    const USUAL: [f32; 2] = [0.71, 0.40];

    #[test]
    fn the_engine_picks_what_pays_for_the_slots_of_a_program() {
        let plan = |right: &[[f32; 2]]| {
            let e: Vec<StepEntry> = right.iter().enumerate().map(|(i, &r)| free(i as u64, 2, 2, r)).collect();
            let p = &planned(&e, 8, 3)[0];
            assert!(p.drafts.iter().all(|&d| d == p.k), "every slot has two drafts at hand");
            (p.k, p.drafter)
        };
        // With the usual drafts it makes what the fixed rule does. In a program over five slots a second
        // draft is not worth making, but one that is there is worth its row.
        assert_eq!([1, 3, 5, 8].map(|n| plan(&vec![USUAL; n])), [(2, 2), (2, 2), (2, 1), (1, 1)].map(|(k, make)| (k, Drafter::Draft(make))));
        // Slots for whom the drafter is nearly always right, and slots for whom it seldom is.
        let (easy, hard) = ([0.95, 0.90], [0.20, 0.05]);
        assert_eq!((plan(&[easy; 8]), plan(&[hard; 8])), ((2, Drafter::Draft(2)), (0, Drafter::Track)));
        // It is the sum over the slots of a program that counts.
        assert_eq!(plan(&[easy, easy, easy, easy, easy, easy, USUAL, USUAL]).0, 2);
        assert_eq!(plan(&[easy, easy, easy, hard, hard, hard, hard, hard]).0, 1);
        // And how it is packed: two programs of four, each by what its slots are like.
        let mixed: Vec<StepEntry> = (0..8).map(|i| free(i, 2, 2, if i < 4 { easy } else { hard })).collect();
        assert_eq!(planned(&mixed, 4, 3).iter().map(|p| p.k).collect::<Vec<_>>(), [2, 0]);
    }

    #[test]
    fn slots_that_cannot_use_a_draft_do_not_pay_for_one() {
        // Eight slots of which one has two drafts at hand: they are not worth a row in every window.
        let e: Vec<StepEntry> = (0..8).map(|i| free(i, if i == 3 { 2 } else { 0 }, 2, USUAL)).collect();
        let p = &planned(&e, 8, 3)[0];
        assert_eq!((p.k, &p.drafts[..], p.drafter), (0, &[0; 8][..], Drafter::Draft(1)));
        // Seven that emit their last token now leave the drafts of the next step to one: a program over
        // eight slots makes none for it alone.
        let e: Vec<StepEntry> = (0..8).map(|i| if i == 0 { free(i, 2, 2, USUAL) } else { free(i, 0, 0, USUAL) }).collect();
        let p = &planned(&e, 8, 3)[0];
        assert_eq!((p.k, p.drafter), (0, Drafter::Track));
        // Alone it has two, or as many as it has a use for.
        let alone = |at_hand, next| {
            let p = &planned(&[free(0, at_hand, next, USUAL)], 8, 3)[0];
            (p.k, p.drafter.drafts())
        };
        assert_eq!([alone(0, 0), alone(1, 0), alone(2, 1), alone(2, 2)], [(0, 0), (1, 0), (2, 1), (2, 2)]);
        // No room for a window: one row, and no drafts.
        let full = StepEntry { class: StepClass { room: false, ..SCREENED }, ..free(0, 2, 2, USUAL) };
        assert_eq!((planned(&[full], 8, 3)[0].k, planned(&[full], 8, 3)[0].drafter), (0, Drafter::Track));
    }

    #[test]
    fn a_slot_with_a_k_of_its_own_has_it_beside_the_others() {
        let hard = [0.20, 0.05];
        // Its two rows run in every window, so the others verify what they have, and get two drafts.
        let e: Vec<StepEntry> = (0..8).map(|i| if i == 5 { entry(5, 2, 2) } else { free(i, i as u8 % 3, 2, hard) }).collect();
        let p = &planned(&e, 8, 8)[0];
        assert_eq!((p.k, &p.drafts[..], p.drafter), (2, &[0, 1, 2, 0, 1, 2, 0, 1][..], Drafter::Draft(2)));
        // K = 0 is a K of its own, too, and holds nobody back. A draft beside it costs two rows, though: a
        // second one that would pay for a lone slot does not.
        let beside = |e: &[StepEntry]| planned(e, 8, 3)[0].drafts.to_vec();
        let other = free(1, 2, 2, [0.71, 0.30]);
        assert_eq!((beside(&[other]), beside(&[entry(0, 0, 0), other])), (vec![2], vec![0, 1]));
    }

    #[test]
    fn now_and_then_a_program_makes_a_draft_more_than_pays() {
        let drafts = |right, programs| {
            let e: Vec<StepEntry> = (0..8).map(|i| free(i, 2, 2, right)).collect();
            let p = &plan_steps(&e, 8, &rule(3, programs))[0];
            (p.k, p.drafter)
        };
        let (hard, easy) = ([0.20, 0.05], [0.95, 0.90]);
        // The seventeenth program: nobody verifies more for it.
        assert_eq!((drafts(hard, 15), drafts(hard, 16), drafts(hard, 17)), ((0, Drafter::Track), (0, Drafter::Draft(1)), (0, Drafter::Track)));
        assert_eq!((drafts(USUAL, 15), drafts(USUAL, 16)), ((1, Drafter::Draft(1)), (1, Drafter::Draft(2))));
        assert_eq!(drafts(easy, 16), (2, Drafter::Draft(2)), "not more than the most");
        // A program whose slots all have a K of their own does not.
        let e: Vec<StepEntry> = (0..8).map(|i| entry(i, 1, 2)).collect();
        assert_eq!(plan_steps(&e, 8, &rule(3, 16))[0].drafter, Drafter::Draft(1));
    }
}

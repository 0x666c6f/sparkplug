//! Multi-slot continuous batching policy (ADR-003 revised): which decoding slots share a step
//! program, and the window that program runs.
//!
//! The decoding slots of a tick run in as few programs as their needs allow. A program runs one
//! window size and one drafter for all of its entries, so an entry with fewer drafts than the
//! others verifies its own and pads the rest; what a program computes for an entry never depends
//! on the others. A program over many entries makes fewer drafts for each ([`drafts_for_batch`]),
//! and none has more rows than the backend's kernels take ([`drafts_for_rows`]).
//!
//! Slots whose windows hold drafts of the host ([`HostDrafter`](super::HostDrafter)) have programs of
//! their own: those verify more drafts than the MTP drafter makes, and make none.
use smallvec::SmallVec;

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

/// Drafts a program over `entries` slots makes for each of them when their requests ask for `k`:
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
    k_for_batch(u8::MAX, entries as u32, rows as u32)
}

/// What two slots must have in common to decode in one program, beside who drafted their windows
/// ([`StepEntry::proposed`]).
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepEntry {
    pub id: RequestId,
    pub class: StepClass,
    /// The request's K, within what the architecture and the backend run.
    pub k: u8,
    /// Drafts the slot's last step left in its window.
    pub drafts: u8,
    /// Drafts its host drafter has for this step, which take the place of those. They fit the
    /// request, the slot and the rows of a program (`Runner::step_entry`).
    pub proposed: u8,
    /// The most drafts its host drafter wants made for the next step (`HostDrafter::mtp_drafts`);
    /// `u8::MAX` without one.
    pub depth: u8,
    /// The most drafts a window at the slot's position can have, padding included: a longer one
    /// writes KV rows past the slot's end.
    pub fits: u8,
    /// Tokens the request may still emit, at least 1.
    pub left: u32,
    /// When the slot had its last step: the number of its program.
    pub stepped: u64,
}

impl StepEntry {
    /// The drafts this step verifies: the host's, or those at hand, unless the slot has no room for
    /// a window or the request fewer tokens left than a window emits.
    pub fn verifies(&self) -> u8 {
        if self.proposed > 0 {
            self.proposed
        } else if self.class.room {
            self.drafts.min(self.k).min(bounded(self.left - 1))
        } else {
            0
        }
    }

    /// The drafts the next step can verify, in a program over `entries` slots: it emits at least
    /// one token itself. What the MTP drafter is asked for, before the host drafter has its say.
    pub fn usable(&self, entries: usize, full: usize) -> u8 {
        if self.class.speculates && self.class.room {
            drafts_for_batch(self.k.min(bounded(self.left.saturating_sub(2))), entries, full)
        } else {
            0
        }
    }
}

/// One step program: its entries, in admission order, and its shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    pub class: StepClass,
    /// The entries' drafts are the host's.
    pub proposed: bool,
    pub ids: SmallVec<[RequestId; 8]>,
    /// The drafts each entry verifies, at most `k`.
    pub drafts: SmallVec<[u8; 8]>,
    /// The program's windows have `1 + k` rows.
    pub k: u8,
    /// What the drafter does once the rows are sampled.
    pub drafter: Drafter,
}

impl BatchPlan {
    fn of(decoding: &[StepEntry], group: &Group, max_rows: usize, full: usize) -> BatchPlan {
        let (class, entries) = (group.class, || group.entries.iter().map(|&i| &decoding[i]));
        // Slots that drafted in a smaller company may have more drafts at hand than this program
        // has rows for: it verifies the first ones.
        let most = drafts_for_rows(group.entries.len(), max_rows);
        let made = match group.proposed {
            // A step of host drafts makes none; the host drafter asks for some behind it if it wants
            // any (`HostDrafter::mtp_on_demand`).
            true => 0,
            false => entries().map(|e| e.usable(group.entries.len(), full).min(e.depth)).max().unwrap_or(0).min(most),
        };
        BatchPlan {
            class,
            proposed: group.proposed,
            ids: entries().map(|e| e.id).collect(),
            drafts: entries().map(|e| e.verifies().min(most)).collect(),
            k: group.k.min(most),
            drafter: match class.speculates {
                false => Drafter::Off,
                true if made > 0 => Drafter::Draft(made),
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

    /// K as telemetry has it, which counts the MTP drafter's drafts: a program of host drafts is one
    /// of K = 0 with more rows than one.
    pub fn mtp_k(&self) -> u8 {
        if self.proposed {
            0
        } else {
            self.k
        }
    }
}

/// `n` drafts or rows, as many as a `u8` counts.
pub(super) fn bounded(n: impl Into<u64>) -> u8 {
    n.into().min(u8::MAX as u64) as u8
}

/// Entries that share a program, while it fills up.
struct Group {
    class: StepClass,
    proposed: bool,
    /// Which of the decoding slots they are.
    entries: SmallVec<[usize; 8]>,
    /// The most drafts of an entry, and the most that all of them have room for. The program may have
    /// rows for fewer.
    k: u8,
    fits: u8,
}

impl Group {
    fn new(i: usize, e: &StepEntry) -> Group {
        Group { class: e.class, proposed: e.proposed > 0, entries: SmallVec::from_slice(&[i]), k: e.verifies(), fits: e.fits }
    }

    /// Adds `e`, slot `i`, unless the program would do for `e` what it does not need, or grow past
    /// `max_entries`, `max_rows` or the end of a slot. For one slot more it has shorter windows of the
    /// MTP drafter's drafts, but not of the host's: those were proposed for the rows there are.
    fn take(&mut self, i: usize, e: &StepEntry, max_entries: usize, max_rows: usize) -> bool {
        let (n, k, fits) = (self.entries.len() + 1, self.k.max(e.verifies()), self.fits.min(e.fits));
        let alike = self.class == e.class && self.proposed == (e.proposed > 0);
        let most = drafts_for_rows(n, max_rows);
        if !alike || n > max_entries || n > max_rows || (self.proposed && k > most) || k.min(most) > fits {
            return false;
        }
        self.entries.push(i);
        (self.k, self.fits) = (k, fits);
        true
    }
}

/// The programs of one tick: the decoding slots grouped by class, at most `max_entries` slots and
/// `max_rows` rows to a program, and each slot in one of them. Programs over more than `full` slots
/// make one draft for each.
///
/// The slots that have waited longest are in the first program. By that order the programs keep
/// their slots from tick to tick, those of one that has lost a slot move up, and a new stream
/// comes last — so a slot never waits for more programs than there are others, whoever comes or
/// goes in between.
pub fn plan_steps(decoding: &[StepEntry], max_entries: usize, max_rows: usize, full: usize) -> SmallVec<[BatchPlan; 2]> {
    let mut waited: SmallVec<[usize; 16]> = (0..decoding.len()).collect();
    waited.sort_by_key(|&i| decoding[i].stepped);
    let mut groups: SmallVec<[Group; 2]> = SmallVec::new();
    for i in waited {
        if !groups.iter_mut().any(|g| g.take(i, &decoding[i], max_entries, max_rows)) {
            groups.push(Group::new(i, &decoding[i]));
        }
    }
    let plan = |mut g: Group| {
        g.entries.sort_unstable();
        BatchPlan::of(decoding, &g, max_rows, full)
    };
    groups.into_iter().map(plan).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREENED: StepClass = StepClass { host: false, screened: true, speculates: true, room: true };
    /// The rows of a step program on the device.
    const ROWS: usize = crate::backend::SPK_STEP_ROWS as usize;

    fn entry(id: u64, k: u8, drafts: u8, left: u32) -> StepEntry {
        StepEntry { id: RequestId(id), class: SCREENED, k, drafts, proposed: 0, depth: u8::MAX, fits: u8::MAX, left, stepped: 0 }
    }

    /// An entry whose host drafter has `n` drafts.
    fn proposes(id: u64, n: u8) -> StepEntry {
        StepEntry { proposed: n, ..entry(id, 2, 2, 50) }
    }

    fn ids(p: &[BatchPlan]) -> Vec<Vec<u64>> {
        p.iter().map(|p| p.ids.iter().map(|i| i.0).collect()).collect()
    }

    #[test]
    fn slots_of_one_class_share_a_program() {
        let e: Vec<StepEntry> = (0..5).map(|i| entry(i, 2, 2, 100)).collect();
        let p = plan_steps(&e, 8, ROWS, 8);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].entries(), p[0].k, p[0].window(), p[0].drafter), (5, 2, 3, Drafter::Draft(2)));
        assert_eq!(p[0].drafts[..], [2; 5]);
        let sizes = |max| plan_steps(&e, max, ROWS, 8).iter().map(|p| p.entries()).collect::<Vec<_>>();
        assert_eq!((sizes(4), sizes(1), sizes(0)), (vec![4, 1], vec![1; 5], vec![1; 5]));
        assert!(plan_steps(&[], 8, ROWS, 8).is_empty());
        assert_eq!((DEFAULT_MAX_CONCURRENCY, MAX_CONCURRENCY), (8, 16));
        assert_eq!((DEFAULT_STEP_BATCH, MAX_STEP_BATCH), (8, 16));
    }

    #[test]
    fn an_entry_verifies_its_own_drafts_and_pads_the_rest() {
        // No drafts yet, one draft, two, and two of which the budget admits one, or none.
        let p = &plan_steps(&[entry(0, 2, 0, 50), entry(1, 2, 1, 50), entry(2, 2, 2, 50), entry(3, 2, 2, 2), entry(4, 2, 2, 1)], 8, ROWS, 8)[0];
        assert_eq!((p.k, &p.drafts[..]), (2, &[0, 1, 2, 1, 0][..]));
        // K is the request's.
        let p = &plan_steps(&[entry(0, 1, 2, 50), entry(1, 1, 0, 50)], 8, ROWS, 8)[0];
        assert_eq!((p.k, p.drafter), (1, Drafter::Draft(1)));
    }

    #[test]
    fn the_drafter_makes_what_the_next_step_can_verify() {
        let drafter = |left: &[u32]| {
            let e: Vec<StepEntry> = left.iter().enumerate().map(|(i, &l)| entry(i as u64, 2, 0, l)).collect();
            plan_steps(&e, 8, ROWS, 8)[0].drafter
        };
        assert_eq!([drafter(&[4]), drafter(&[3]), drafter(&[2]), drafter(&[1])], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Track, Drafter::Track]);
        assert_eq!(drafter(&[1, 3, 2]), Drafter::Draft(1), "the entry that can use the most decides");
        // And no more than the host drafters want, where there are any.
        let wants = |depths: &[u8]| {
            let e: Vec<StepEntry> = depths.iter().enumerate().map(|(i, &depth)| StepEntry { depth, ..entry(i as u64, 2, 2, 50) }).collect();
            let p = &plan_steps(&e, 8, ROWS, 8)[0];
            assert_eq!(p.k, 2, "the drafts at hand are verified all the same");
            p.drafter
        };
        assert_eq!([wants(&[1]), wants(&[0]), wants(&[0, 1]), wants(&[0, 0])], [Drafter::Draft(1), Drafter::Track, Drafter::Draft(1), Drafter::Track]);
        assert_eq!(wants(&[0, u8::MAX]), Drafter::Draft(2), "a request without a host drafter");
    }

    #[test]
    fn a_large_batch_makes_one_draft_a_slot() {
        let drafter = |n: u64, k: u8, full: usize| {
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, k, 2, 50)).collect();
            let p = &plan_steps(&e, 8, ROWS, full)[0];
            assert_eq!(p.k, k, "the drafts at hand are verified whatever the batch");
            p.drafter
        };
        assert_eq!([1, 3, 4, 8].map(|n| drafter(n, 2, 3)), [Drafter::Draft(2), Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([drafter(8, 2, 8), drafter(1, 2, 0), drafter(8, 1, 3)], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([(2, 3), (2, 4), (1, 4), (0, 4), (0, 1)].map(|(k, n)| drafts_for_batch(k, n, 3)), [2, 1, 1, 0, 0]);
        // Slots that cannot share a program are counted program by program.
        let e: Vec<StepEntry> = (0..6).map(|i| entry(i, 2, 2, 50)).collect();
        assert_eq!(plan_steps(&e, 3, ROWS, 3).iter().map(|p| p.drafter).collect::<Vec<_>>(), [Drafter::Draft(2); 2]);
    }

    #[test]
    fn the_slot_that_has_waited_longest_is_in_the_first_program() {
        let host = StepClass { host: true, screened: false, ..SCREENED };
        let e = |id, class, stepped| StepEntry { class, stepped, ..entry(id, 0, 0, 50) };
        let order = |entries: &[StepEntry], max| ids(&plan_steps(entries, max, ROWS, 8));
        // Request 1 was in the first program of the last tick, and 2 and 3 in the second. With
        // request 0 gone, 2 is the first in admission order.
        assert_eq!(order(&[e(2, host, 7), e(3, host, 7), e(1, SCREENED, 6)], 8), [vec![1], vec![2, 3]]);
        // Sixteen slots in programs of eight; the first one of them ends.
        let all: Vec<StepEntry> = (0..16).map(|i| e(i, SCREENED, 1 + i / 8)).collect();
        assert_eq!(order(&all, 8), [(0..8).collect::<Vec<_>>(), (8..16).collect()]);
        assert_eq!(order(&all[1..], 8), [(1..9).collect::<Vec<_>>(), (9..16).collect()]);
        // One that starts now goes last, though it came before most of the others. In a program, the
        // entries are in admission order.
        let late = [&[e(0, SCREENED, 1), e(20, SCREENED, 3)], &all[1..10]].concat();
        assert_eq!(order(&late, 8), [(0..8).collect::<Vec<_>>(), vec![20, 8, 9]]);
    }

    #[test]
    fn a_program_has_at_most_24_rows() {
        assert_eq!([1, 2, 3, 4, 5, 6, 7, 8].map(|n| drafts_for_rows(n, ROWS)), [23, 11, 7, 5, 3, 3, 2, 2]);
        for n in 1..=8u64 {
            // Seven drafts at hand, and room to make seven more at every size.
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, 7, 7, 50)).collect();
            let p = &plan_steps(&e, 8, ROWS, 8)[0];
            let k = drafts_for_rows(n as usize, ROWS).min(7);
            assert_eq!((p.k, &p.drafts[..], p.drafter), (k, &vec![k; n as usize][..], Drafter::Draft(k)), "{n} slots");
            assert!(p.entries() * p.window() <= ROWS, "{n} slots");
            // Version 1's windows fit whatever the batch.
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, 2, 2, 50)).collect();
            assert_eq!((plan_steps(&e, 8, ROWS, 8)[0].k, plan_steps(&e, 8, ROWS, 8)[0].drafter), (2, Drafter::Draft(2)));
        }
    }

    #[test]
    fn slots_that_need_different_programs_do_not_share_one() {
        let other = |id, class| StepEntry { class, ..entry(id, 2, 2, 50) };
        let full = StepClass { room: false, ..SCREENED };
        let host = StepClass { host: true, screened: false, ..SCREENED };
        let plain = StepClass { speculates: false, ..SCREENED };
        let p = plan_steps(&[entry(0, 2, 2, 50), other(1, full), other(2, host), entry(3, 2, 1, 50), other(4, plain)], 8, ROWS, 8);
        assert_eq!(ids(&p), [vec![0, 3], vec![1], vec![2], vec![4]]);
        assert_eq!((p[1].k, p[1].drafter), (0, Drafter::Track), "no room for a window: one row, and the drafter keeps its context");
        assert_eq!(p[3].drafter, Drafter::Off);
    }

    #[test]
    fn windows_of_host_drafts_have_programs_of_their_own() {
        let plain = |e: StepEntry| StepEntry { class: StepClass { speculates: false, ..e.class }, ..e };
        let p = plan_steps(&[entry(0, 2, 2, 50), proposes(1, 5), entry(2, 2, 1, 50), proposes(3, 2), plain(proposes(4, 3))], 8, ROWS, 8);
        assert_eq!(ids(&p), [vec![0, 2], vec![1, 3], vec![4]]);
        assert_eq!((p[0].proposed, p[0].k, p[0].drafter), (false, 2, Drafter::Draft(2)));
        // The host's drafts replace the ones at hand, and nothing is drafted behind them.
        assert_eq!((p[1].proposed, p[1].k, &p[1].drafts[..], p[1].drafter), (true, 5, &[5, 2][..], Drafter::Track));
        assert_eq!((p[0].mtp_k(), p[1].mtp_k()), (2, 0));
        assert_eq!((p[2].proposed, p[2].k, p[2].drafter), (true, 3, Drafter::Off));
        // The slot of a proposal has room for it, if not for what the MTP drafter would do.
        let last = StepEntry { class: StepClass { room: false, ..SCREENED }, fits: 1, ..proposes(0, 1) };
        assert_eq!((plan_steps(&[last], 8, ROWS, 8)[0].k, last.usable(1, 8)), (1, 0));
    }

    #[test]
    fn no_program_has_more_rows_than_the_kernels_take() {
        let sizes = |e: &[StepEntry], rows| plan_steps(e, 8, rows, 8).iter().map(|p| (p.entries(), p.window())).collect::<Vec<_>>();
        // The MTP drafter's windows are cut to the rows there are, and the slots stay together: what a
        // second program costs is worth more than the drafts.
        let eight: Vec<StepEntry> = (0..8).map(|i| entry(i, 2, 2, 50)).collect();
        assert_eq!([ROWS, 16, 12, 7].map(|rows| sizes(&eight, rows)), [vec![(8, 3)], vec![(8, 2)], vec![(8, 1)], vec![(7, 1), (1, 3)]]);
        // The host's are not. Three windows of eight rows fill a program; a shorter one would have eight
        // rows there too.
        let host: Vec<StepEntry> = [7, 7, 7, 1, 7, 2].iter().enumerate().map(|(i, &n)| proposes(i as u64, n)).collect();
        assert_eq!(sizes(&host, ROWS), [(3, 8), (3, 8)]);
        for rows in 8..=64 {
            assert!(sizes(&host, rows).iter().all(|(n, window)| n * window <= rows), "{rows} rows");
        }
    }

    #[test]
    fn padding_stays_inside_every_slot() {
        // Request 1 is two rows from the end of its slot: windows of up to three rows fit there.
        let near = |id, proposed| StepEntry { class: StepClass { room: false, ..SCREENED }, fits: 2, ..proposes(id, proposed) };
        let far = |id, proposed| StepEntry { fits: 40, ..near(id, proposed) };
        let p = plan_steps(&[far(0, 7), near(1, 2), far(2, 2), far(3, 3)], 8, ROWS, 8);
        assert_eq!(ids(&p), [vec![0, 2, 3], vec![1]]);
        let p = plan_steps(&[near(1, 1), far(2, 2), far(0, 7)], 8, ROWS, 8);
        assert_eq!((ids(&p), p[0].k), (vec![vec![1, 2], vec![0]], 2));
    }
}

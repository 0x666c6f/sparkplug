//! Multi-slot continuous batching policy (ADR-003 revised): which decoding slots share a step
//! program, and the window that program runs.
//!
//! The decoding slots of a tick run in as few programs as their needs allow. A program runs one
//! window size and one drafter for all of its entries, so an entry with fewer drafts than the
//! others verifies its own and pads the rest; what a program computes for an entry never depends
//! on the others. A program over many entries makes fewer drafts for each ([`drafts_for_batch`]).
use smallvec::SmallVec;

use crate::arch::{ArchSpec, Drafter};
use crate::backend::{Backend, SPK_MAX_BATCH, SPK_MAX_ENTRIES, SPK_STEP_ROWS};
use crate::ids::RequestId;

/// `--max-concurrency` default.
pub const DEFAULT_MAX_CONCURRENCY: u32 = 8;
/// `--max-concurrency` maximum.
pub const MAX_CONCURRENCY: u32 = SPK_MAX_BATCH;
/// `--step-batch` default and maximum: the entries of one step program.
pub const MAX_STEP_BATCH: u32 = SPK_MAX_ENTRIES;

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

/// The most drafts a window of a program over `entries` slots has: its rows are
/// [`SPK_STEP_ROWS`] at most, whatever the requests ask for.
pub fn drafts_for_rows(entries: usize) -> u8 {
    bounded((SPK_STEP_ROWS / entries.max(1) as u32).saturating_sub(1))
}

/// The largest K a step runs with: the architecture's, within the rows the backend computes as it
/// computes a row alone, or 0 on a backend whose kernels do not run the drafter's program.
pub(super) fn max_k(spec: &ArchSpec, backend: &dyn Backend) -> u8 {
    if backend.caps().mtp_drafter {
        spec.max_k.min(bounded(backend.max_window_rows().saturating_sub(1)))
    } else {
        0
    }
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepEntry {
    pub id: RequestId,
    pub class: StepClass,
    /// The request's K, within what the architecture and the backend run.
    pub k: u8,
    /// Drafts the slot's last step left in its window.
    pub drafts: u8,
    /// Tokens the request may still emit, at least 1.
    pub left: u32,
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
    fn of(class: StepClass, entries: &[&StepEntry], full: usize) -> BatchPlan {
        // An entry verifies the drafts at hand, unless the slot has no room for a window, the
        // request fewer tokens left than a window emits, or the program no rows for them: slots
        // that drafted in a smaller company may have more at hand than this one runs.
        let most = drafts_for_rows(entries.len());
        let verifies = |e: &StepEntry| if class.room { e.drafts.min(e.k).min(bounded(e.left - 1)).min(most) } else { 0 };
        // Drafts for the next step are worth making if that step can verify any: it emits at
        // least one token itself.
        let usable = entries.iter().map(|e| e.k.min(bounded(e.left.saturating_sub(2)))).max().unwrap_or(0);
        let usable = drafts_for_batch(usable, entries.len(), full).min(most);
        let drafts: SmallVec<[u8; 8]> = entries.iter().map(|e| verifies(e)).collect();
        BatchPlan {
            class,
            ids: entries.iter().map(|e| e.id).collect(),
            k: drafts.iter().copied().max().unwrap_or(0),
            drafts,
            drafter: match class.speculates {
                false => Drafter::Off,
                true if class.room && usable > 0 => Drafter::Draft(usable),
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

fn bounded(n: u32) -> u8 {
    n.min(u8::MAX as u32) as u8
}

/// The programs of one tick: the decoding slots grouped by class in admission order, at most
/// `max_entries` to a program. Programs over more than `full` slots make one draft for each.
pub fn plan_steps(decoding: &[StepEntry], max_entries: usize, full: usize) -> SmallVec<[BatchPlan; 2]> {
    type Group<'a> = SmallVec<[&'a StepEntry; 8]>;
    let mut groups: SmallVec<[(StepClass, Group<'_>); 2]> = SmallVec::new();
    for e in decoding {
        match groups.iter_mut().find(|(class, g)| *class == e.class && g.len() < max_entries.max(1)) {
            Some((_, g)) => g.push(e),
            None => groups.push((e.class, SmallVec::from_slice(&[e]))),
        }
    }
    groups.iter().map(|(class, g)| BatchPlan::of(*class, g, full)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREENED: StepClass = StepClass { host: false, screened: true, speculates: true, room: true };

    fn entry(id: u64, k: u8, drafts: u8, left: u32) -> StepEntry {
        StepEntry { id: RequestId(id), class: SCREENED, k, drafts, left }
    }

    #[test]
    fn slots_of_one_class_share_a_program() {
        let e: Vec<StepEntry> = (0..5).map(|i| entry(i, 2, 2, 100)).collect();
        let p = plan_steps(&e, 8, 8);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].entries(), p[0].k, p[0].window(), p[0].drafter), (5, 2, 3, Drafter::Draft(2)));
        assert_eq!(p[0].drafts[..], [2; 5]);
        let sizes = |max| plan_steps(&e, max, 8).iter().map(|p| p.entries()).collect::<Vec<_>>();
        assert_eq!((sizes(4), sizes(1), sizes(0)), (vec![4, 1], vec![1; 5], vec![1; 5]));
        assert!(plan_steps(&[], 8, 8).is_empty());
        assert_eq!((DEFAULT_MAX_CONCURRENCY, MAX_CONCURRENCY, MAX_STEP_BATCH), (8, 16, 8));
    }

    #[test]
    fn an_entry_verifies_its_own_drafts_and_pads_the_rest() {
        // No drafts yet, one draft, two, and two of which the budget admits one, or none.
        let p = &plan_steps(&[entry(0, 2, 0, 50), entry(1, 2, 1, 50), entry(2, 2, 2, 50), entry(3, 2, 2, 2), entry(4, 2, 2, 1)], 8, 8)[0];
        assert_eq!((p.k, &p.drafts[..]), (2, &[0, 1, 2, 1, 0][..]));
        // K is the request's.
        let p = &plan_steps(&[entry(0, 1, 2, 50), entry(1, 1, 0, 50)], 8, 8)[0];
        assert_eq!((p.k, p.drafter), (1, Drafter::Draft(1)));
    }

    #[test]
    fn the_drafter_makes_what_the_next_step_can_verify() {
        let drafter = |left: &[u32]| {
            let e: Vec<StepEntry> = left.iter().enumerate().map(|(i, &l)| entry(i as u64, 2, 0, l)).collect();
            plan_steps(&e, 8, 8)[0].drafter
        };
        assert_eq!([drafter(&[4]), drafter(&[3]), drafter(&[2]), drafter(&[1])], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Track, Drafter::Track]);
        assert_eq!(drafter(&[1, 3, 2]), Drafter::Draft(1), "the entry that can use the most decides");
    }

    #[test]
    fn a_large_batch_makes_one_draft_a_slot() {
        let drafter = |n: u64, k: u8, full: usize| {
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, k, 2, 50)).collect();
            let p = &plan_steps(&e, 8, full)[0];
            assert_eq!(p.k, k, "the drafts at hand are verified whatever the batch");
            p.drafter
        };
        assert_eq!([1, 3, 4, 8].map(|n| drafter(n, 2, 3)), [Drafter::Draft(2), Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([drafter(8, 2, 8), drafter(1, 2, 0), drafter(8, 1, 3)], [Drafter::Draft(2), Drafter::Draft(1), Drafter::Draft(1)]);
        assert_eq!([(2, 3), (2, 4), (1, 4), (0, 4), (0, 1)].map(|(k, n)| drafts_for_batch(k, n, 3)), [2, 1, 1, 0, 0]);
        // Slots that cannot share a program are counted program by program.
        let e: Vec<StepEntry> = (0..6).map(|i| entry(i, 2, 2, 50)).collect();
        assert_eq!(plan_steps(&e, 3, 3).iter().map(|p| p.drafter).collect::<Vec<_>>(), [Drafter::Draft(2); 2]);
    }

    #[test]
    fn a_program_has_at_most_24_rows() {
        assert_eq!([1, 2, 3, 4, 5, 6, 7, 8].map(drafts_for_rows), [23, 11, 7, 5, 3, 3, 2, 2]);
        for n in 1..=8u64 {
            // Seven drafts at hand, and room to make seven more at every size.
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, 7, 7, 50)).collect();
            let p = &plan_steps(&e, 8, 8)[0];
            let k = drafts_for_rows(n as usize).min(7);
            assert_eq!((p.k, &p.drafts[..], p.drafter), (k, &vec![k; n as usize][..], Drafter::Draft(k)), "{n} slots");
            assert!(p.entries() * p.window() <= SPK_STEP_ROWS as usize, "{n} slots");
            // Version 1's windows fit whatever the batch.
            let e: Vec<StepEntry> = (0..n).map(|i| entry(i, 2, 2, 50)).collect();
            assert_eq!((plan_steps(&e, 8, 8)[0].k, plan_steps(&e, 8, 8)[0].drafter), (2, Drafter::Draft(2)));
        }
    }

    #[test]
    fn slots_that_need_different_programs_do_not_share_one() {
        let other = |id, class| StepEntry { class, ..entry(id, 2, 2, 50) };
        let full = StepClass { room: false, ..SCREENED };
        let host = StepClass { host: true, screened: false, ..SCREENED };
        let plain = StepClass { speculates: false, ..SCREENED };
        let p = plan_steps(&[entry(0, 2, 2, 50), other(1, full), other(2, host), entry(3, 2, 1, 50), other(4, plain)], 8, 8);
        let ids: Vec<Vec<u64>> = p.iter().map(|p| p.ids.iter().map(|i| i.0).collect()).collect();
        assert_eq!(ids, [vec![0, 3], vec![1], vec![2], vec![4]]);
        assert_eq!((p[1].k, p[1].drafter), (0, Drafter::Track), "no room for a window: one row, and the drafter keeps its context");
        assert_eq!(p[3].drafter, Drafter::Off);
    }
}

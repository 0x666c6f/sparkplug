//! Multi-slot continuous batching policy (ADR-003 revised): which graph runs a batch of B decoding
//! slots, and the MTP concurrency rule (K > 0 only while B ≤ 2).
use smallvec::SmallVec;

use crate::backend::{Dev, SpkBatchView, SPK_MAX_BATCH, SPK_MTP_MAX_BATCH};
use crate::ids::SlotId;

/// `--max-concurrency` default.
pub const DEFAULT_MAX_CONCURRENCY: u32 = 8;
/// `--max-concurrency` maximum.
pub const MAX_CONCURRENCY: u32 = SPK_MAX_BATCH;
/// Batch sizes with a captured step graph.
pub const GRAPH_BATCHES: [u32; 4] = [1, 2, 4, 8];

/// K under the MTP concurrency policy: the requested K for B ≤ 2, otherwise 0 (at B > 2 the batch
/// already fills the step with useful rows, and drafts would multiply the rows per step by 1 + K).
pub fn mtp_k_for_batch(requested: u8, batch: u32) -> u8 {
    if batch <= SPK_MTP_MAX_BATCH {
        requested
    } else {
        0
    }
}

/// The smallest captured graph batch that holds `b` slots (8 for any `b > 8`; see [`graph_launches`]).
pub fn graph_batch(b: u32) -> u32 {
    GRAPH_BATCHES.iter().copied().find(|&g| g >= b).unwrap_or(8)
}

/// The graph launches of one batch step: one launch for `b ≤ 8`; above, launches of the B = 8 graph
/// and one for the remainder.
pub fn graph_launches(b: u32) -> SmallVec<[u32; 2]> {
    let mut out = SmallVec::new();
    let mut left = b;
    while left > 8 {
        out.push(8);
        left -= 8;
    }
    if left > 0 {
        out.push(graph_batch(left));
    }
    out
}

/// One batch step: the decoding slots in engine order and the shape they run with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    pub slot_ids: SmallVec<[SlotId; 16]>,
    pub graph_batch: u32,
    pub launches: SmallVec<[u32; 2]>,
    /// K of every slot this step.
    pub k: u8,
}

impl BatchPlan {
    /// `requested_k`: the largest K any decoding request asks for; `supported_k`: what the
    /// architecture and the backend can run (0 without a drafter program).
    pub fn new(slot_ids: &[SlotId], requested_k: u8, supported_k: u8) -> BatchPlan {
        let b = slot_ids.len() as u32;
        BatchPlan {
            slot_ids: slot_ids.iter().copied().collect(),
            graph_batch: graph_batch(b.max(1)),
            launches: graph_launches(b),
            k: mtp_k_for_batch(requested_k.min(supported_k), b),
        }
    }

    pub fn batch_size(&self) -> u32 {
        self.slot_ids.len() as u32
    }

    /// B = 1 runs the dedicated single-slot path: one full-step graph, `ctl->batch == NULL`.
    pub fn is_fast_path(&self) -> bool {
        self.slot_ids.len() == 1
    }

    /// The batch view the kernels read for this step (B > 1).
    pub fn view(&self, ctls: Dev, slot_table: Dev, staging: Dev) -> SpkBatchView {
        let mut v = SpkBatchView {
            batch_size: self.batch_size(),
            graph_batch: self.graph_batch,
            k_drafts: self.k as u32,
            ctls,
            slot_table,
            staging,
            ..Default::default()
        };
        for (i, &s) in self.slot_ids.iter().take(16).enumerate() {
            v.slot_ids[i] = s;
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_runs_only_up_to_two_slots() {
        assert_eq!(mtp_k_for_batch(2, 1), 2);
        assert_eq!(mtp_k_for_batch(2, 2), 2);
        assert_eq!(mtp_k_for_batch(2, 3), 0);
        assert_eq!(mtp_k_for_batch(1, 8), 0);
        assert_eq!(mtp_k_for_batch(0, 1), 0);
    }

    #[test]
    fn batches_round_up_to_a_captured_graph() {
        let got: Vec<u32> = (1..=8).map(graph_batch).collect();
        assert_eq!(got, vec![1, 2, 4, 4, 8, 8, 8, 8]);
        assert_eq!(graph_launches(1).to_vec(), vec![1]);
        assert_eq!(graph_launches(5).to_vec(), vec![8]);
        assert_eq!(graph_launches(11).to_vec(), vec![8, 4]);
        assert_eq!(graph_launches(16).to_vec(), vec![8, 8]);
        assert!(graph_launches(0).is_empty());
    }

    #[test]
    fn a_plan_carries_the_real_slot_ids() {
        let p = BatchPlan::new(&[3, 1, 6], 2, 2);
        assert_eq!((p.batch_size(), p.graph_batch, p.k, p.is_fast_path()), (3, 4, 0, false));
        let v = p.view(0x100, 0x200, 0x300);
        assert_eq!(&v.slot_ids[..4], &[3, 1, 6, 0]);
        assert_eq!((v.batch_size, v.graph_batch, v.k_drafts, v.ctls), (3, 4, 0, 0x100));
        let one = BatchPlan::new(&[5], 2, 2);
        assert!(one.is_fast_path());
        assert_eq!((one.k, one.slot_ids[0]), (2, 5), "B = 1 keeps MTP and its own slot id");
        assert_eq!(BatchPlan::new(&[5], 2, 0).k, 0, "a backend without the drafter's program runs K = 0");
        assert_eq!(DEFAULT_MAX_CONCURRENCY, 8);
        assert_eq!(MAX_CONCURRENCY, 16);
    }
}

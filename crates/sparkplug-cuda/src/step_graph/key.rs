//! Which graph runs a step: the key of a captured graph and the policy that picks keys
//! (ARCHITECTURE.md §9.3, CUDA_KERNELS.md §1.4).
use std::fmt;

use sparkplug_core::arch::{Drafter, HeadMode, StepPart, StepShape};
use sparkplug_core::backend::{SPK_FULL_K_ENTRIES, SPK_MAX_BATCH};
use sparkplug_core::engine::{drafts_for_batch, Precapture};

use super::glue::{MAX_DRAFTS, SPK_SG_ADVANCE, SPK_SG_PUBLISH};
use crate::levers::Levers;

/// Batch sizes with a captured step graph.
pub const GRAPH_BATCHES: [u32; 4] = [1, 2, 4, 8];

/// The smallest captured graph batch that holds `b` slots (8 for any `b > 8`; see [`graph_launches`]).
pub fn graph_batch(b: u32) -> u32 {
    GRAPH_BATCHES.iter().copied().find(|&g| g >= b).unwrap_or(8)
}

/// The graph launches of one batch step: one launch for `b ≤ 8`; above, launches of the B = 8 graph
/// and one for the remainder.
pub fn graph_launches(b: u32) -> Vec<u32> {
    let mut out = vec![8; (b.saturating_sub(1) / 8) as usize];
    let left = b - 8 * out.len() as u32;
    if left > 0 {
        out.push(graph_batch(left));
    }
    out
}

/// The shape of one captured step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphKey {
    /// B: entries of the graph — 1 (the fast path), 2, 4 or 8.
    pub batch: u8,
    /// K: drafts the graph's drafter proposes per slot.
    pub k: u8,
    /// L: drafts the graph verifies per slot; every entry runs `1 + L` rows.
    pub verify: u8,
    pub head: HeadMode,
    pub part: StepPart,
}

impl GraphKey {
    /// The B = 1 fast path: a whole step that verifies `verify` drafts and proposes `k`.
    pub fn fast(k: u8, verify: u8, head: HeadMode) -> GraphKey {
        GraphKey { batch: 1, k, verify, head, part: StepPart::Whole }
    }

    /// A whole step of a batch graph.
    pub fn batched(batch: u8, k: u8, verify: u8, head: HeadMode) -> GraphKey {
        GraphKey { batch, k, verify, head, part: StepPart::Whole }
    }

    pub fn with_part(self, part: StepPart) -> GraphKey {
        GraphKey { part, ..self }
    }

    /// Whether the graph runs on a batch view (B > 1) rather than on the fast path's own block.
    pub fn is_batched(&self) -> bool {
        self.batch > 1
    }

    /// Rows per entry.
    pub fn rows(&self) -> u32 {
        1 + self.verify as u32
    }

    /// The shape an architecture emits: `StepShape::k` is the draft length this step verifies (L),
    /// and its drafter proposes K drafts for the next step — or does nothing when K = 0.
    pub fn shape(&self) -> StepShape {
        let drafter = if self.k > 0 { Drafter::Draft(self.k) } else { Drafter::Off };
        StepShape { entries: 1, k: self.verify, head: self.head, part: self.part, drafter }
    }

    /// A batched graph starts with `spk_sg_begin`.
    pub fn has_begin(&self) -> bool {
        self.is_batched()
    }

    /// Every graph ends with `spk_sg_end` except the fast path's `TargetOnly` and `HeadOnly`,
    /// which leave the control block to the host sampler.
    pub fn has_end(&self) -> bool {
        self.is_batched() || !matches!(self.part, StepPart::TargetOnly | StepPart::HeadOnly)
    }

    /// `SpkSgArgs::flags` of the graph's `spk_sg_end`. A graph that ends a step (`Whole`,
    /// `DraftOnly`) advances the windows — with K = 0 that leaves one-row windows — and publishes;
    /// `TargetOnly` and `HeadOnly` only store the working records back for the host sampler.
    pub fn end_flags(&self, staging: bool) -> u32 {
        match self.part {
            StepPart::TargetOnly | StepPart::HeadOnly => 0,
            StepPart::Whole | StepPart::DraftOnly => SPK_SG_ADVANCE | if staging { SPK_SG_PUBLISH } else { 0 },
        }
    }

    /// Why the key cannot name a graph, if it cannot.
    pub fn check(&self) -> Result<(), String> {
        if !GRAPH_BATCHES.contains(&(self.batch as u32)) {
            return Err(format!("B = {} (graphs exist for B = 1, 2, 4, 8)", self.batch));
        }
        if self.k as u32 > MAX_DRAFTS || self.verify as u32 > MAX_DRAFTS {
            return Err(format!("k = {}, L = {} (a window holds at most {MAX_DRAFTS} drafts)", self.k, self.verify));
        }
        if self.batch as u32 > graph_batch(SPK_FULL_K_ENTRIES) && self.k.max(self.verify) > 1 {
            return Err(format!("B = {} drafts one token an entry (K > 1 only for up to {SPK_FULL_K_ENTRIES} slots)", self.batch));
        }
        Ok(())
    }

    /// A dense code of the key, ordered by (B, part, head, k, L): the table's index.
    pub fn code(&self) -> u32 {
        let head = match self.head {
            HeadMode::Screen => 0,
            HeadMode::Full => 1,
            HeadMode::Audit => 2,
        };
        let part = match self.part {
            StepPart::Whole => 0,
            StepPart::TargetOnly => 1,
            StepPart::DraftOnly => 2,
            StepPart::HeadOnly => 3,
        };
        (self.batch as u32) << 16 | part << 12 | head << 8 | (self.k as u32) << 4 | self.verify as u32
    }
}

impl fmt::Display for GraphKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "B={} k={} L={} {:?} {:?}", self.batch, self.k, self.verify, self.head, self.part)
    }
}

/// What the engine's configuration fixes about the graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphPolicy {
    /// K of the fast path: 2 with the drafter, 0 for exact decode.
    pub k: u8,
    /// The head of in-graph steps.
    pub head: HeadMode,
    /// `--max-concurrency`.
    pub max_concurrency: u32,
    pub precapture: Precapture,
    /// `--allow-eager`: a default graph that cannot be captured runs eagerly instead of failing.
    pub allow_eager: bool,
    /// The levers applied to every launch list.
    pub levers: Levers,
}

impl Default for GraphPolicy {
    fn default() -> Self {
        GraphPolicy { k: 2, head: HeadMode::Screen, max_concurrency: 8, precapture: Precapture::Default, allow_eager: false, levers: Levers::default() }
    }
}

/// One graph launch of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedLaunch {
    pub key: GraphKey,
    /// The first batch entry of the launch's window (0 on the fast path).
    pub first: u32,
    /// The live entries of the launch; the graph's other entries are padding.
    pub live: u32,
}

impl GraphPolicy {
    /// What exact decode runs as built: K = 0, the full head.
    pub fn exact_decode(max_concurrency: u32) -> GraphPolicy {
        GraphPolicy { k: 0, head: HeadMode::Full, max_concurrency, ..Default::default() }
    }

    /// K of a batch of `batch` slots, the engine's rule: the policy's K for up to three slots, at
    /// most 1 above.
    pub fn k_for_batch(&self, batch: u32) -> u8 {
        drafts_for_batch(self.k, batch as usize, SPK_FULL_K_ENTRIES as usize)
    }

    /// The default graph: the fast path's full step.
    pub fn default_key(&self) -> GraphKey {
        GraphKey::fast(self.k, self.k, self.head)
    }

    /// The graphs captured at start-up, the default graph first (ARCHITECTURE.md §9.3):
    ///
    /// * the default graph, and the fast path's graph for every shorter draft length L < K;
    /// * with `max_concurrency > 1`, the batch graphs a batch can reach: B = 2 with K, B = 4 with
    ///   K (three slots) and with one draft (four), B = 8 with one draft;
    /// * with `Precapture::All`, the fast path at every smaller K and the B = 2 graph at every
    ///   shorter draft length.
    ///
    /// Host-sampler graphs (`Full`, `TargetOnly` + `DraftOnly`) are captured on first use.
    pub fn startup_keys(&self) -> Vec<GraphKey> {
        if self.precapture == Precapture::None {
            return vec![];
        }
        let mut keys = vec![self.default_key()];
        keys.extend((0..self.k).rev().map(|l| GraphKey::fast(self.k, l, self.head)));
        let largest = self.max_concurrency.clamp(1, SPK_MAX_BATCH).min(8);
        for b in 2..=largest {
            let k = self.k_for_batch(b);
            keys.push(GraphKey::batched(graph_batch(b) as u8, k, k, self.head));
        }
        keys.dedup();
        if self.precapture == Precapture::All {
            for k in (0..self.k).rev() {
                keys.extend((0..=k).rev().map(|l| GraphKey::fast(k, l, self.head)));
            }
            if largest >= 2 {
                let k = self.k_for_batch(2);
                keys.extend((0..k).rev().map(|l| GraphKey::batched(2, k, l, self.head)));
            }
        }
        keys
    }

    /// The graph of the fast path's next step for a slot whose window holds `drafts` drafts (the
    /// `next_drafts()` of its last record; 0 after prefill). The fast path has no `spk_sg_begin`
    /// to fit the window, so the graph must verify exactly the drafts it holds.
    pub fn fast_key(&self, drafts: u32) -> GraphKey {
        GraphKey::fast(self.k, drafts.min(MAX_DRAFTS) as u8, self.head)
    }

    /// The launches of one step of a batch of `batch_size` slots whose windows hold `drafts[e]`
    /// drafts (one per batch entry; missing entries count as 0).
    ///
    /// One slot runs the fast path. Otherwise the batch runs the smallest graph size that holds
    /// it, more than 8 slots as launches of the B = 8 graph and one for the rest; `spk_sg_end`
    /// moves the batch window from one launch to the next. A batch verifies the longest draft any
    /// of its slots holds, capped by its K: `spk_sg_begin` pads the shorter windows.
    pub fn plan(&self, batch_size: u32, drafts: &[u32]) -> Vec<PlannedLaunch> {
        let b = batch_size.min(SPK_MAX_BATCH);
        if b == 0 {
            return vec![];
        }
        let held = |e: u32| drafts.get(e as usize).copied().unwrap_or(0);
        if b == 1 {
            return vec![PlannedLaunch { key: self.fast_key(held(0)), first: 0, live: 1 }];
        }
        let k = self.k_for_batch(b);
        let verify = (0..b).map(held).max().unwrap_or(0).min(k as u32) as u8;
        let mut first = 0;
        graph_launches(b)
            .iter()
            .map(|&size| {
                let live = size.min(b - first);
                let launch = PlannedLaunch { key: GraphKey::batched(size as u8, k, verify, self.head), first, live };
                first += live;
                launch
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn show(keys: &[GraphKey]) -> Vec<String> {
        keys.iter().map(|k| format!("{}/{}/{}", k.batch, k.k, k.verify)).collect()
    }

    #[test]
    fn start_up_captures_the_documented_graphs() {
        let p = GraphPolicy::default();
        assert_eq!(p.default_key(), GraphKey { batch: 1, k: 2, verify: 2, head: HeadMode::Screen, part: StepPart::Whole });
        // Default first, then L = 1, 0, then K = 2 for two and three slots, one draft for more.
        assert_eq!(show(&p.startup_keys()), ["1/2/2", "1/2/1", "1/2/0", "2/2/2", "4/2/2", "4/1/1", "8/1/1"]);
        let single = GraphPolicy { max_concurrency: 1, ..p };
        assert_eq!(show(&single.startup_keys()), ["1/2/2", "1/2/1", "1/2/0"]);
        let three = GraphPolicy { max_concurrency: 3, ..p };
        assert_eq!(show(&three.startup_keys()), ["1/2/2", "1/2/1", "1/2/0", "2/2/2", "4/2/2"]);
        let all = GraphPolicy { precapture: Precapture::All, max_concurrency: 2, ..p };
        assert_eq!(show(&all.startup_keys()), ["1/2/2", "1/2/1", "1/2/0", "2/2/2", "1/1/1", "1/1/0", "1/0/0", "2/2/1", "2/2/0"]);
        assert!(GraphPolicy { precapture: Precapture::None, ..p }.startup_keys().is_empty());
        // Exact decode as built: one graph per batch size.
        assert_eq!(show(&GraphPolicy::exact_decode(8).startup_keys()), ["1/0/0", "2/0/0", "4/0/0", "8/0/0"]);
        assert!(p.startup_keys().iter().chain(&all.startup_keys()).all(|k| k.check().is_ok()));
    }

    #[test]
    fn batches_round_up_to_a_captured_graph() {
        let got: Vec<u32> = (1..=8).map(graph_batch).collect();
        assert_eq!(got, vec![1, 2, 4, 4, 8, 8, 8, 8]);
        assert_eq!(graph_launches(1), vec![1]);
        assert_eq!(graph_launches(5), vec![8]);
        assert_eq!(graph_launches(8), vec![8]);
        assert_eq!(graph_launches(11), vec![8, 4]);
        assert_eq!(graph_launches(16), vec![8, 8]);
        assert!(graph_launches(0).is_empty());
        let k = |k, batch| GraphPolicy { k, ..Default::default() }.k_for_batch(batch);
        assert_eq!([k(2, 3), k(2, 4), k(1, 8), k(0, 1), k(0, 8)], [2, 1, 1, 0, 0]);
    }

    #[test]
    fn keys_know_their_glue() {
        let fast = GraphKey::fast(2, 1, HeadMode::Screen);
        assert_eq!((fast.rows(), fast.is_batched(), fast.has_begin(), fast.has_end()), (2, false, false, true));
        assert_eq!(fast.end_flags(true), SPK_SG_ADVANCE | SPK_SG_PUBLISH);
        assert_eq!(fast.end_flags(false), SPK_SG_ADVANCE);
        let target = fast.with_part(StepPart::TargetOnly);
        assert!(!target.has_end(), "the fast path's TargetOnly leaves the block to the host sampler");
        let b2 = GraphKey::batched(2, 2, 2, HeadMode::Full).with_part(StepPart::TargetOnly);
        assert!(b2.has_begin() && b2.has_end());
        assert_eq!(b2.end_flags(true), 0, "a batched TargetOnly only stores the working records back");
        assert_eq!(fast.with_part(StepPart::DraftOnly).end_flags(true), SPK_SG_ADVANCE | SPK_SG_PUBLISH);
        // L = 1 drafts verified, K = 2 proposed; K = 0 has no drafter.
        assert_eq!(fast.shape(), StepShape { entries: 1, k: 1, head: HeadMode::Screen, part: StepPart::Whole, drafter: Drafter::Draft(2) });
        assert_eq!(GraphKey::fast(0, 0, HeadMode::Full).shape().drafter, Drafter::Off);
        let head_only = fast.with_part(StepPart::HeadOnly);
        assert!(!head_only.has_end() && head_only.end_flags(true) == 0, "HeadOnly leaves the block to the host sampler");
        assert_eq!(fast.to_string(), "B=1 k=2 L=1 Screen Whole");
    }

    #[test]
    fn malformed_keys_are_rejected_and_codes_are_distinct() {
        assert!(GraphKey::fast(2, 2, HeadMode::Screen).check().is_ok());
        assert!(GraphKey::batched(3, 0, 0, HeadMode::Screen).check().is_err());
        assert!(GraphKey::batched(4, 2, 2, HeadMode::Screen).check().is_ok(), "three slots and a padding entry");
        assert!(GraphKey::batched(8, 1, 1, HeadMode::Screen).check().is_ok());
        assert!(GraphKey::batched(8, 2, 0, HeadMode::Screen).check().is_err(), "one draft above three slots");
        assert!(GraphKey::fast(8, 0, HeadMode::Screen).check().is_err());
        let mut codes = vec![];
        for batch in [1u8, 2, 4, 8] {
            for k in 0..=2 {
                for verify in 0..=2 {
                    for head in [HeadMode::Screen, HeadMode::Full, HeadMode::Audit] {
                        for part in [StepPart::Whole, StepPart::TargetOnly, StepPart::DraftOnly, StepPart::HeadOnly] {
                            codes.push(GraphKey { batch, k, verify, head, part }.code());
                        }
                    }
                }
            }
        }
        let n = codes.len();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), n);
    }

    #[test]
    fn the_fast_path_runs_the_graph_of_the_draft_it_holds() {
        let p = GraphPolicy::default();
        assert_eq!(p.plan(1, &[]), [PlannedLaunch { key: GraphKey::fast(2, 0, HeadMode::Screen), first: 0, live: 1 }]);
        assert_eq!(p.plan(1, &[1])[0].key, GraphKey::fast(2, 1, HeadMode::Screen));
        assert_eq!(p.plan(1, &[2])[0].key, p.default_key());
        assert!(p.plan(0, &[]).is_empty());
    }

    #[test]
    fn batches_pad_to_the_next_graph_size_and_split_above_eight() {
        let p = GraphPolicy::default();
        // Two slots verify the longest draft either holds.
        assert_eq!(p.plan(2, &[1, 2]), [PlannedLaunch { key: GraphKey::batched(2, 2, 2, HeadMode::Screen), first: 0, live: 2 }]);
        assert_eq!(p.plan(2, &[1, 0])[0].key.verify, 1);
        assert_eq!(p.plan(2, &[])[0].key.verify, 0);
        // Three slots: the B = 4 graph with one padding entry. Four: one draft each, the second
        // of a window that holds two is dropped.
        assert_eq!(p.plan(3, &[2, 2, 2]), [PlannedLaunch { key: GraphKey::batched(4, 2, 2, HeadMode::Screen), first: 0, live: 3 }]);
        assert_eq!(p.plan(4, &[2, 1, 0, 2]), [PlannedLaunch { key: GraphKey::batched(4, 1, 1, HeadMode::Screen), first: 0, live: 4 }]);
        assert_eq!(p.plan(5, &[]), [PlannedLaunch { key: GraphKey::batched(8, 1, 0, HeadMode::Screen), first: 0, live: 5 }]);
        // Eleven slots: the B = 8 graph, then the B = 4 graph on entries 8..11.
        let eleven = p.plan(11, &[]);
        assert_eq!(eleven.iter().map(|l| (l.key.batch, l.first, l.live)).collect::<Vec<_>>(), [(8, 0, 8), (4, 8, 3)]);
        let sixteen = p.plan(16, &[]);
        assert_eq!(sixteen.iter().map(|l| (l.key.batch, l.first, l.live)).collect::<Vec<_>>(), [(8, 0, 8), (8, 8, 8)]);
        assert_eq!(p.plan(40, &[]).len(), 2, "a batch is at most 16 slots");
    }
}

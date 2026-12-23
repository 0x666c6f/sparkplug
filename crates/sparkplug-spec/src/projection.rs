//! The step model of SPEC.md §4 with the window as a parameter (docs/V2_SPEC_TREE.md §2).
//!
//! `step = streamed MB ÷ bandwidth + launches × 2.5 µs`, as everywhere in the specification. What
//! is new is that the streamed bytes are written as a function of the window: the dense trunk and
//! the head are read once per launch whatever the rows, while every row adds its routed experts
//! (the ones the other rows did not already read), one write of the GDP state, its KV gathers and
//! its rescored candidates; a row whose parent is not the row before it adds one read of the GDP
//! state. The model reproduces the published step (3 rows, two MTP draft steps: 4,049.7 MB, 526
//! launches, 19.31 ms) and is otherwise an estimate: every figure it yields is `[ESTIMATE]`.
use crate::coroute::ExpertFormat;
use crate::tree::{DraftTree, TreeBuilder};

/// Cost of one kernel launch inside the step graph, in ms (SPEC.md §4.1).
pub const LAUNCH_MS: f64 = 0.0025;
/// The practical bandwidth the design is sized for, GB/s (SPEC.md §3.1).
pub const PRACTICAL_GB_S: f64 = 225.0;
/// The peak bandwidth of the memory system, GB/s; never observed on the device.
pub const PEAK_GB_S: f64 = 273.0;

/// What a decode step of the model streams, by part (SPEC.md §4.2, CUDA_KERNELS.md §4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelShape {
    /// Dense trunk, MB: K03 2,086.6 + router gates 88.1 + GDP weights 23.2 + indexer weights 6.5.
    pub dense_trunk_mb: f64,
    /// Q2 screen of the LM head, MB.
    pub screen_mb: f64,
    /// Full INT4 head, MB.
    pub full_head_mb: f64,
    pub moe_blocks: f64,
    /// Occupancy model of the distinct routed experts of one block over `M` rows:
    /// `pool × (1 − e^(−active × M ÷ pool))` `[STUDY §2.3]`.
    pub expert_pool: f64,
    pub active_routes: f64,
    /// Recurrent GDP state of all mixers, MB: one read or one write.
    pub gdp_state_mb: f64,
    pub dsa_mixers: f64,
    /// KV rows one row gathers in one DSA mixer, and their size in bytes.
    pub kv_gather_rows: f64,
    pub kv_row_bytes: f64,
    /// Bytes of one indexer key: a scan reads one per context token.
    pub index_key_bytes: f64,
    /// Candidate tiles rescored per row `[ASSUMPTION]` and their size in bytes.
    pub rescore_tiles: f64,
    pub rescore_tile_bytes: f64,
    /// Launches of a trunk step without its head.
    pub trunk_launches: f64,
    /// One MTP draft step: weights in MB, KV gathers, launches.
    pub mtp_step_mb: f64,
    pub mtp_step_gathers: f64,
    pub mtp_step_launches: f64,
}

/// NemoChonk as SPEC.md §4.2 and CUDA_KERNELS.md §4 count it.
pub const NEMOCHONK: ModelShape = ModelShape {
    dense_trunk_mb: 2_204.4,
    screen_mb: 251.7,
    full_head_mb: 465.6,
    moe_blocks: 28.0,
    expert_pool: 92.0,
    active_routes: 8.46,
    gdp_state_mb: 25.165_824,
    dsa_mixers: 8.0,
    kv_gather_rows: 2_048.0,
    kv_row_bytes: 528.0,
    index_key_bytes: 132.0,
    rescore_tiles: 40.0,
    rescore_tile_bytes: 28_416.0,
    trunk_launches: 480.0,
    mtp_step_mb: 352.9 / 2.0,
    mtp_step_gathers: 2.0,
    mtp_step_launches: 22.0,
};

/// The drafter that runs on the device. The lookup drafter is not one: it streams nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drafter {
    /// No drafter kernel: the drafts, if any, come from the lookup drafter.
    None,
    /// The MTP drafter, `steps` autoregressive draft steps (2 in version 1).
    Mtp { steps: u32 },
}

/// How the LM head is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// Q2 screen and exact rescore (two launches): `speculative` requests it is eligible for.
    Screen,
    /// The full INT4 head (one launch).
    Full,
}

/// The rows of one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    /// Rows: 1 + drafts.
    pub rows: f64,
    /// Rows whose parent is not the row before them: each reloads a GDP state.
    pub jumps: f64,
    /// Distinct routed experts per block when measured (the co-routing planner's union); `None`
    /// uses the occupancy model.
    pub experts_per_block: Option<f64>,
}

impl Window {
    /// Row 0 and a chain of `drafts` drafts.
    pub fn chain(drafts: usize) -> Self {
        Window { rows: 1.0 + drafts as f64, jumps: 0.0, experts_per_block: None }
    }

    pub fn of(tree: &DraftTree) -> Self {
        Window { rows: tree.rows() as f64, jumps: tree.jumps() as f64, experts_per_block: None }
    }

    pub fn with_experts(self, experts_per_block: f64) -> Self {
        Window { experts_per_block: Some(experts_per_block), ..self }
    }
}

/// The streamed bytes and the launches of one step, by part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCost {
    pub trunk_mb: f64,
    pub experts_mb: f64,
    pub head_mb: f64,
    pub drafter_mb: f64,
    pub gdp_state_mb: f64,
    pub kv_gather_mb: f64,
    pub scan_mb: f64,
    pub rescore_mb: f64,
    pub launches: f64,
}

impl StepCost {
    pub fn total_mb(&self) -> f64 {
        self.trunk_mb + self.experts_mb + self.head_mb + self.drafter_mb + self.gdp_state_mb + self.kv_gather_mb + self.scan_mb + self.rescore_mb
    }
}

/// The link between the two Sparks at TP = 2, as ADR-009 assumes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    /// One-way time of a small write plus the mean wait for the slower rank, µs.
    pub exchange_us: f64,
    /// Payload rate of one rail, Gb/s.
    pub rail_gbit_s: f64,
}

/// ADR-009: 8.7 µs + 1.0 µs of skew per exchange, one 98 Gb/s rail `[ASSUMPTION]`.
pub const LINK: Link = Link { exchange_us: 9.7, rail_gbit_s: 98.0 };

/// The step model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepModel {
    pub shape: ModelShape,
    pub format: ExpertFormat,
    pub bandwidth_gb_s: f64,
    pub launch_ms: f64,
    /// Rows one launch of the decode kernels handles (8 as built): a larger window is run in
    /// several passes, each streaming the dense trunk again.
    pub rows_per_launch: f64,
    /// Tokens of context the indexer scans (5,633 at the benchmark prompt).
    pub context_tokens: f64,
}

impl StepModel {
    /// NemoChonk with `W25Q2` experts at the practical bandwidth and the benchmark prompt.
    pub const REFERENCE: StepModel = StepModel {
        shape: NEMOCHONK,
        format: ExpertFormat::W25,
        bandwidth_gb_s: PRACTICAL_GB_S,
        launch_ms: LAUNCH_MS,
        rows_per_launch: 8.0,
        context_tokens: 5_633.0,
    };

    /// Distinct routed experts of one block over `rows` rows that share a launch.
    pub fn distinct_experts(&self, rows: f64) -> f64 {
        let s = &self.shape;
        s.expert_pool * (1.0 - (-s.active_routes * rows / s.expert_pool).exp())
    }

    /// Passes a window takes: `ceil(rows ÷ rows_per_launch)`.
    pub fn passes(&self, w: &Window) -> f64 {
        (w.rows / self.rows_per_launch).ceil().max(1.0)
    }

    pub fn cost(&self, w: &Window, drafter: Drafter, head: Head) -> StepCost {
        let s = &self.shape;
        let passes = self.passes(w);
        let steps = match drafter {
            Drafter::None => 0.0,
            Drafter::Mtp { steps } => steps as f64,
        };
        let record_mb = self.format.record_bytes() as f64 / 1e6;
        // Rows of different passes cannot share an expert read.
        let experts = w.experts_per_block.unwrap_or(passes * self.distinct_experts(w.rows / passes));
        let (head_mb, head_launches) = match head {
            Head::Screen => (s.screen_mb, 2.0),
            Head::Full => (s.full_head_mb, 1.0),
        };
        let gather_mb = s.kv_gather_rows * s.kv_row_bytes / 1e6;
        let scan_mb = self.context_tokens * s.index_key_bytes / 1e6;
        StepCost {
            trunk_mb: passes * s.dense_trunk_mb,
            experts_mb: s.moe_blocks * experts * record_mb,
            head_mb: passes * head_mb,
            drafter_mb: steps * s.mtp_step_mb,
            gdp_state_mb: (1.0 + w.jumps + w.rows) * s.gdp_state_mb,
            kv_gather_mb: (s.dsa_mixers * w.rows + steps * s.mtp_step_gathers) * gather_mb,
            scan_mb: (s.dsa_mixers * passes + steps) * scan_mb,
            rescore_mb: match head {
                Head::Screen => w.rows * s.rescore_tiles * s.rescore_tile_bytes / 1e6,
                Head::Full => 0.0,
            },
            launches: passes * (s.trunk_launches + head_launches) + steps * s.mtp_step_launches,
        }
    }

    pub fn step_mb(&self, w: &Window, drafter: Drafter, head: Head) -> f64 {
        self.cost(w, drafter, head).total_mb()
    }

    /// Step time in ms.
    pub fn step_ms(&self, w: &Window, drafter: Drafter, head: Head) -> f64 {
        let c = self.cost(w, drafter, head);
        c.total_mb() / self.bandwidth_gb_s + c.launches * self.launch_ms
    }

    /// Tokens per second of a step that commits `tokens_per_step` on average (mean_a).
    pub fn tok_s(&self, w: &Window, drafter: Drafter, head: Head, tokens_per_step: f64) -> f64 {
        tokens_per_step * 1e3 / self.step_ms(w, drafter, head)
    }

    /// Step time at TP = 2 in ms (ADR-009): a rank streams half of what is split and all of what
    /// is duplicated, and the ranks meet at every exchange.
    pub fn tp2_step_ms(&self, w: &Window, drafter: Drafter, head: Head, link: &Link) -> f64 {
        let c = self.cost(w, drafter, head);
        let steps = match drafter {
            Drafter::None => 0.0,
            Drafter::Mtp { steps } => steps as f64,
        };
        // Both ranks read in full: 188.7 MB of trunk weights per pass, the KV gathers, the scans
        // and 9.65 MB of each draft step.
        let duplicated = self.passes(w) * 188.7 + c.kv_gather_mb + c.scan_mb + steps * 9.65;
        let exchanges = self.passes(w) * 101.0 + steps * 5.0;
        let payload = w.rows * (72.0 * 3072.0 * 4.0 + 28.0 * 768.0 * 4.0 + 64.0 * 8.0) + steps * (3.0 * 3072.0 * 4.0 + 768.0 * 4.0 + 64.0 * 8.0);
        let streamed = (c.total_mb() - duplicated) / 2.0 + duplicated;
        streamed / self.bandwidth_gb_s + c.launches * self.launch_ms + (exchanges * link.exchange_us + payload * 8.0 / (link.rail_gbit_s * 1e3)) / 1e3
    }

    /// How many new experts per block one committed token is worth at an operating point: the
    /// `experts_per_token` of [`crate::CoRoutePolicy::DropByValue`]. A row is worth adding while
    /// the time of the experts it adds, over all blocks, is below its acceptance probability
    /// times the time the step spends per committed token.
    pub fn experts_per_token(&self, step_ms: f64, tokens_per_step: f64) -> f64 {
        let record_mb = self.format.record_bytes() as f64 / 1e6;
        step_ms / tokens_per_step * self.bandwidth_gb_s / (record_mb * self.shape.moe_blocks)
    }

    /// The economic K of a chain: how many of the drafts to keep so that tokens per second is
    /// largest, where `path_prob[i]` is the probability that draft `i + 1` is accepted. Returns
    /// `(drafts, tokens per second)`.
    pub fn best_prefix(&self, path_prob: &[f32], drafter: Drafter, head: Head) -> (usize, f64) {
        let mut best = (0usize, self.tok_s(&Window::chain(0), drafter, head, 1.0));
        let mut tokens = 1.0f64;
        for (i, &p) in path_prob.iter().enumerate() {
            tokens += p as f64;
            let rate = self.tok_s(&Window::chain(i + 1), drafter, head, tokens);
            if rate > best.1 {
                best = (i + 1, rate);
            }
        }
        best
    }

    /// The economic prefix of a ranking ([`TreeBuilder::rank`]): how many of the ranked drafts to
    /// keep so that tokens per second is largest, each prefix costed as the window
    /// [`TreeBuilder::build`] lays out, with its rows and its jumps. Returns `(drafts, tokens per
    /// second)`. Over a ranking that is a chain this is [`StepModel::best_prefix`].
    pub fn best_ranked_prefix(&self, ranking: &TreeBuilder, drafter: Drafter, head: Head) -> (usize, f64) {
        let mut w = Window::chain(0);
        let mut best = (0usize, self.tok_s(&w, drafter, head, 1.0));
        let mut tokens = 1.0f64;
        for i in 0..ranking.ranked() {
            tokens += ranking.ranked_path_prob(i) as f64;
            w.rows += 1.0;
            w.jumps += f64::from(ranking.ranked_jump(i));
            let rate = self.tok_s(&w, drafter, head, tokens);
            if rate > best.1 {
                best = (i + 1, rate);
            }
        }
        best
    }
}

/// Tokens a chain commits per step when draft `i + 1` is accepted with probability `accept[i]`
/// given that the drafts before it were: `1 + a₁ + a₁a₂ + …`.
pub fn chain_tokens_per_step(accept: &[f64]) -> f64 {
    let mut path = 1.0;
    let mut tokens = 1.0;
    for &a in accept {
        path *= a;
        tokens += path;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::Sources;

    const M: StepModel = StepModel::REFERENCE;

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!((got - want).abs() <= tolerance, "{what}: {got}, expected {want}");
    }

    #[test]
    fn the_published_step_is_reproduced_part_by_part() {
        // SPEC.md §4.2 and CUDA_KERNELS.md §4.2: c1, K = 2, the MTP drafter, the screened head.
        let c = M.cost(&Window::chain(2), Drafter::Mtp { steps: 2 }, Head::Screen);
        close(c.trunk_mb, 2_204.4, 1e-9, "dense trunk");
        close(M.distinct_experts(3.0), 22.18, 0.005, "distinct experts at three rows");
        close(c.experts_mb, 1_098.9, 0.05, "routed experts");
        close(c.head_mb, 251.7, 1e-9, "Q2 screen");
        close(c.drafter_mb, 352.9, 1e-9, "drafter");
        close(c.gdp_state_mb, 100.7, 0.05, "GDP state, 1 read + 3 writes");
        close(c.kv_gather_mb, 30.3, 0.05, "KV gather, (8 × 3 + 3 + 1) × 2,048 × 528 B");
        close(c.scan_mb, 7.4, 0.05, "indexer scan, 10 × 5,633 × 132 B");
        close(c.rescore_mb, 3.4, 0.05, "rescore, 3 × 40 × 28,416 B");
        close(c.total_mb(), 4_049.7, 0.1, "streamed bytes");
        assert_eq!(c.launches, 526.0);
        let w = Window::chain(2);
        close(M.step_ms(&w, Drafter::Mtp { steps: 2 }, Head::Screen), 19.31, 0.006, "step at 225 GB/s");
        close(M.tok_s(&w, Drafter::Mtp { steps: 2 }, Head::Screen, 2.143), 111.0, 0.06, "tok/s at 57.14 % acceptance");
        close(M.tok_s(&w, Drafter::Mtp { steps: 2 }, Head::Screen, 2.054), 106.4, 0.06, "tok/s at the live 52.71 %");
        for (gb_s, ms, tok_s) in [(200.0, 21.56, 99.4), (PEAK_GB_S, 16.15, 132.7)] {
            let m = StepModel { bandwidth_gb_s: gb_s, ..M };
            close(m.step_ms(&w, Drafter::Mtp { steps: 2 }, Head::Screen), ms, 0.006, "step");
            close(m.tok_s(&w, Drafter::Mtp { steps: 2 }, Head::Screen, 2.143), tok_s, 0.06, "tok/s");
        }
        // CUDA_KERNELS.md §4.2: the exact K = 0 step, full head, 481 launches: 15.1 ms, 66 tok/s.
        let k0 = M.cost(&Window::chain(0), Drafter::None, Head::Full);
        assert_eq!(k0.launches, 481.0);
        close(k0.experts_mb, 400.5, 0.06, "experts at one row");
        close(M.step_ms(&Window::chain(0), Drafter::None, Head::Full), 15.14, 0.01, "K = 0 step");
        close(M.tok_s(&Window::chain(0), Drafter::None, Head::Full, 1.0), 66.1, 0.06, "K = 0 tok/s");
        // ADR-009: the same step on two ranks, 12.18 ms and 175.9 tok/s.
        let tp2 = M.tp2_step_ms(&w, Drafter::Mtp { steps: 2 }, Head::Screen, &LINK);
        close(tp2, 12.18, 0.006, "TP = 2 step");
        close(2.143e3 / tp2, 175.9, 0.06, "TP = 2 tok/s");
    }

    #[test]
    fn a_row_costs_its_experts_and_little_else() {
        // What the fourth row of a lookup chain adds: 6.1 experts in each of 28 blocks, one GDP
        // state write, eight KV gathers and its rescore.
        let (three, four) = (M.cost(&Window::chain(2), Drafter::None, Head::Screen), M.cost(&Window::chain(3), Drafter::None, Head::Screen));
        close(M.distinct_experts(4.0) - M.distinct_experts(3.0), 6.13, 0.01, "new experts per block");
        close(four.experts_mb - three.experts_mb, 303.9, 0.1, "experts");
        close(four.total_mb() - three.total_mb(), 338.9, 0.1, "the whole row");
        assert_eq!((four.trunk_mb, four.head_mb, four.launches), (three.trunk_mb, three.head_mb, three.launches));
        // 1.51 ms on a 17.6 ms step: the row pays for itself when its draft is accepted more
        // than about one time in five at 2.5 tokens per step.
        let step = M.step_ms(&Window::chain(2), Drafter::None, Head::Screen);
        close(step, 17.61, 0.01, "three lookup rows");
        close((four.total_mb() - three.total_mb()) / M.bandwidth_gb_s, 1.51, 0.01, "ms per row");
        close(M.experts_per_token(19.31, 2.143), 40.9, 0.1, "experts a token is worth at the published step");
        // Sharing: rows never cost more experts than the first one, and less with every row.
        let mut last = f64::MAX;
        for rows in 1..=8 {
            let add = M.distinct_experts(rows as f64) - M.distinct_experts(rows as f64 - 1.0);
            assert!(add < last && add > 0.0);
            last = add;
        }
        // A measured union replaces the occupancy model.
        let measured = M.cost(&Window::chain(3).with_experts(20.0), Drafter::None, Head::Screen);
        close(measured.experts_mb, 28.0 * 20.0 * 1.769_472, 1e-9, "measured union");
        // A branch reloads one GDP state.
        let tree = DraftTree::from_parents(0, &[1, 2, 3], &[0, 0, 2]).unwrap();
        let w = Window::of(&tree);
        assert_eq!((w.rows, w.jumps), (4.0, 1.0));
        close(M.step_mb(&w, Drafter::None, Head::Screen) - four.total_mb(), 25.165_824, 1e-9, "one state read");
    }

    #[test]
    fn windows_beyond_one_launch_stream_the_trunk_again() {
        let (eight, nine) = (Window::chain(7), Window::chain(8));
        assert_eq!((M.passes(&eight), M.passes(&nine)), (1.0, 2.0));
        let (a, b) = (M.cost(&eight, Drafter::None, Head::Screen), M.cost(&nine, Drafter::None, Head::Screen));
        assert_eq!((b.trunk_mb, b.head_mb, b.launches), (2.0 * a.trunk_mb, 2.0 * a.head_mb, 2.0 * a.launches));
        assert!(M.step_ms(&nine, Drafter::None, Head::Screen) > M.step_ms(&eight, Drafter::None, Head::Screen) + 10.0);
        // A kernel set written for 16 rows would not pay that.
        let wide = StepModel { rows_per_launch: 16.0, ..M };
        assert!(wide.step_ms(&nine, Drafter::None, Head::Screen) < wide.step_ms(&eight, Drafter::None, Head::Screen) + 1.5);
    }

    #[test]
    fn the_economic_k_stops_where_a_draft_no_longer_pays_for_its_row() {
        // A lookup chain accepted 90 % per draft: path probabilities 0.9, 0.81, …
        let good: Vec<f32> = (1..=12).map(|k| 0.9f32.powi(k)).collect();
        let (k, rate) = M.best_prefix(&good, Drafter::None, Head::Screen);
        assert_eq!(k, 7, "the eighth draft would open a second pass");
        close(rate, 236.8, 0.1, "tok/s of the 8-row window");
        close(chain_tokens_per_step(&[0.9; 7]), 1.0 + good[..7].iter().map(|&p| p as f64).sum::<f64>(), 1e-6, "tokens per step");
        // At 50 % only the first drafts are worth their experts.
        let poor: Vec<f32> = (1..=12).map(|k| 0.5f32.powi(k)).collect();
        assert_eq!(M.best_prefix(&poor, Drafter::None, Head::Screen).0, 2);
        // Drafts never accepted are never drafted.
        assert_eq!(M.best_prefix(&[0.0; 4], Drafter::None, Head::Screen).0, 0);
        assert_eq!(M.best_prefix(&[], Drafter::None, Head::Screen).0, 0);
    }

    #[test]
    fn the_economic_prefix_of_a_ranking_pays_for_its_jumps() {
        const MTP: Drafter = Drafter::Mtp { steps: 2 };
        let mut rng = crate::rng::SplitMix64(11);
        let mut b = TreeBuilder::new(64);
        let mut tree = DraftTree::new(0);
        let mut elsewhere = 0;
        for case in 0..200 {
            // Three candidates under row 0 and under the best node of each depth, or under every node.
            b.begin(0);
            let mut level = vec![b.root()];
            let mut token = 1;
            for _ in 0..3 {
                let mut below = vec![];
                for &node in &level {
                    let mut left = 1.0f32;
                    for _ in 0..3 {
                        let conf = left * (0.2 + 0.6 * rng.unit() as f32);
                        left -= conf;
                        below.extend(b.add_child(node, token, conf, Sources::MTP));
                        token += 1;
                    }
                    if case % 2 == 0 {
                        below.truncate(1);
                    }
                }
                level = below;
            }
            let ranked = b.rank(15, 0.0);
            let (k, rate) = M.best_ranked_prefix(&b, MTP, Head::Screen);
            // Every prefix, built and costed as the window it is.
            let mut best = (0, 0.0);
            let mut jumps = 0;
            for i in 0..=ranked {
                assert_eq!(b.build(i, &mut tree), i);
                if i > 0 {
                    jumps += b.ranked_jump(i - 1) as usize;
                }
                assert_eq!(tree.jumps(), jumps, "case {case}, {i} drafts");
                let r = M.tok_s(&Window::of(&tree), MTP, Head::Screen, 1.0 + tree.expected_accepted() as f64);
                if r > best.1 + 1e-9 {
                    best = (i, r);
                }
            }
            assert_eq!(k, best.0, "case {case}");
            close(rate, best.1, 1e-3, "tok/s of the economic prefix");
            // Costed as a chain, a ranking with siblings looks cheaper than it is.
            let path: Vec<f32> = (0..ranked).map(|i| b.ranked_path_prob(i)).collect();
            let as_chain = M.best_prefix(&path, MTP, Head::Screen);
            assert!(as_chain.1 >= rate - 1e-9, "case {case}");
            elsewhere += (as_chain.0 != k) as u32;
        }
        assert!(elsewhere > 0, "some rankings are cut elsewhere once their jumps are counted");
    }
}

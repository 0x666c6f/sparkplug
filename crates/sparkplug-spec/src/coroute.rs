//! The co-routing planner (docs/V2_SPEC_TREE.md §6): which routed experts a window streams.
//!
//! In a latent MoE every row of the window routes to its own experts, and K06 reads each
//! *distinct* expert once for all the rows that chose it. The bytes a wider window adds are
//! therefore the experts its rows do not share, and this is where a draft tree is paid for. The
//! planner turns the routes of all rows into
//!
//! - the **expert union**: each distinct expert once, in increasing id, with the `(row, slot,
//!   weight)` entries it serves — the `Groups` record of K05, byte for byte ([`CoRouter::write_groups`]);
//! - the gather index of every route into that union;
//! - the bytes the union streams, against what the rows would stream one by one ([`ByteReport`]);
//!
//! and can hold the union under a budget. A budget is honoured without touching any distribution
//! by **dropping rows**: a dropped row runs no expert, is reported dead, and the verifier treats
//! its draft as unverified. Trimming routes instead keeps the row but changes its output, which is
//! a `lossy` step: such rows are reported in [`CoRouter::altered`].
use crate::tree::DraftTree;
use crate::{SpecError, MAX_ROWS};

/// The most routes per row the planner handles.
pub const MAX_TOP_K: usize = 32;
/// Bytes of the router gate of one latent MoE (BF16 [512, 3072]), read once per launch.
pub const ROUTER_GATE_BYTES: u64 = 3_145_728;

const NONE: u16 = u16::MAX;

/// Router selection parameters (K05).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterConfig {
    /// Adaptive pruning on (every block but the last, and never the MTP block).
    pub prune: bool,
    pub min_k: usize,
    pub cum_mass: f32,
    pub routed_scale: f32,
}

impl RouterConfig {
    /// NemoChonk: `min_k = 6`, `cum_mass = 0.90`, `routed_scale = 3.16`.
    pub const NEMOCHONK: RouterConfig = RouterConfig { prune: true, min_k: 6, cum_mass: 0.90, routed_scale: 3.16 };
}

/// The stored form of one routed expert, which fixes the bytes a distinct expert streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    /// `W25Q2`: 1,769,472 B.
    W25,
    /// MXFP4: 3,342,336 B.
    Mxfp4,
    /// Trellis-coded at `h` half-bits per weight, 4 to 8 (`exl3-2.0` … `exl3-4.0`, ADR-010):
    /// 393,216·h + 58,880 B.
    Trellis(u8),
    /// Any other record size, in bytes.
    Custom(u64),
}

impl ExpertFormat {
    pub const fn record_bytes(self) -> u64 {
        match self {
            ExpertFormat::W25 => 1_769_472,
            ExpertFormat::Mxfp4 => 3_342_336,
            ExpertFormat::Trellis(h) => 1_631_744 + (h as u64).saturating_sub(4) * 393_216,
            ExpertFormat::Custom(bytes) => bytes,
        }
    }
}

/// What the planner may do to keep the expert union small.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoRoutePolicy {
    /// Every live row keeps every route.
    Exact,
    /// Rows are admitted in order of path probability while the union stays within `max_experts`
    /// (a row that adds no expert always is); a row that does not fit is dropped with the rows
    /// below it. Lossless.
    DropRows { max_experts: usize },
    /// A row is admitted when the experts it adds are worth its chance of being accepted: at most
    /// `path probability × experts_per_token` new experts, or none. Lossless.
    DropByValue { experts_per_token: f32 },
    /// Routes to experts beyond a union of `max_experts` are removed and the row's remaining
    /// weights rescaled to the same total; a row left with fewer than `min_keep` routes is
    /// dropped, unless it had fewer to begin with and keeps them all. The rows it changes no
    /// longer compute the model: `lossy`.
    TrimRoutes { max_experts: usize, min_keep: usize },
}

/// What one plan streams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ByteReport {
    /// Rows of the window, and those that run experts.
    pub rows: u32,
    pub live_rows: u32,
    /// `(row, expert)` routes executed.
    pub routes: u32,
    /// Distinct experts among them.
    pub union_experts: u32,
    pub record_bytes: u64,
    /// Bytes of expert records streamed: each distinct expert once per `rows_per_pass` rows it serves.
    pub expert_bytes: u64,
    /// The same routes if every row streamed its own experts.
    pub per_row_bytes: u64,
    /// `per_row_bytes − expert_bytes`: what sharing saves.
    pub saved_bytes: u64,
    pub dropped_rows: u32,
    pub trimmed_routes: u32,
}

impl ByteReport {
    /// Milliseconds the expert records of the plan take to stream at `bandwidth_gb_s`: 225 is the
    /// practical bandwidth of the GB10 (SPEC.md §3.1).
    pub fn stream_ms(&self, bandwidth_gb_s: f64) -> f64 {
        self.expert_bytes as f64 / (bandwidth_gb_s * 1e6)
    }
}

/// The co-routing planner of one latent MoE. Sized once; planning allocates nothing.
#[derive(Debug, Clone)]
pub struct CoRouter {
    n_experts: usize,
    top_k: usize,
    max_rows: usize,
    rows_per_pass: usize,
    rows: usize,
    /// Rows of the last plan: 0 until the routed window has one.
    planned: usize,
    /// Routes as selected (K05): expert id or −1, and weight, per (row, slot).
    ids: Vec<i32>,
    weights: Vec<f32>,
    /// Routes as planned: what the device executes.
    plan_ids: Vec<i32>,
    plan_weights: Vec<f32>,
    /// Per expert: entries in the plan, then its index in the union.
    count: Vec<u16>,
    index: Vec<u16>,
    n_union: usize,
    union: Vec<u16>,
    offsets: Vec<u32>,
    entry_row: Vec<u8>,
    entry_slot: Vec<u8>,
    entry_weight: Vec<f32>,
    gather: Vec<u16>,
    fill: Vec<u32>,
    live_out: u64,
    altered: u64,
    report: ByteReport,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl CoRouter {
    /// A planner for windows of up to `max_rows` rows routing `top_k` of `n_experts` experts.
    /// `rows_per_pass` is how many rows one read of an expert record serves: 8 in the kernels of K06 for a
    /// program of 5 rows or more (`kRoutes` in `k06_batch.cu`).
    pub fn new(n_experts: usize, top_k: usize, max_rows: usize, rows_per_pass: usize) -> Result<Self, SpecError> {
        if n_experts == 0 || n_experts >= NONE as usize {
            return Err(SpecError::Config("n_experts must be 1 to 65,534"));
        }
        if top_k == 0 || top_k > MAX_TOP_K || top_k > n_experts {
            return Err(SpecError::Config("top_k must be 1 to 32 and at most n_experts"));
        }
        if max_rows == 0 || max_rows > MAX_ROWS || rows_per_pass == 0 {
            return Err(SpecError::Config("max_rows must be 1 to 64 and rows_per_pass at least 1"));
        }
        let routes = max_rows * top_k;
        let union = routes.min(n_experts);
        Ok(CoRouter {
            n_experts,
            top_k,
            max_rows,
            rows_per_pass,
            rows: 0,
            planned: 0,
            ids: vec![-1; routes],
            weights: vec![0.0; routes],
            plan_ids: vec![-1; routes],
            plan_weights: vec![0.0; routes],
            count: vec![0; n_experts],
            index: vec![NONE; n_experts],
            n_union: 0,
            union: vec![0; union],
            offsets: vec![0; union + 1],
            entry_row: vec![0; routes],
            entry_slot: vec![0; routes],
            entry_weight: vec![0.0; routes],
            gather: vec![NONE; routes],
            fill: vec![0; union],
            live_out: 0,
            altered: 0,
            report: ByteReport::default(),
        })
    }

    pub fn memory_bytes(&self) -> usize {
        let routes = self.max_rows * self.top_k;
        routes * (4 + 4 + 4 + 4 + 1 + 1 + 4 + 2) + self.n_experts * 4 + self.union.len() * (2 + 4) + (self.union.len() + 1) * 4
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Rows routed by the last [`CoRouter::route`] or [`CoRouter::set_routes`].
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Router selection for `rows` rows, as K05 computes it: `logits` is `[rows, n_experts]`,
    /// `bias` is `[n_experts]`. Given the same logits the ids and the weights are those of the
    /// reference backend, bit for bit (`tests/seam.rs`). A row whose experts all have weight 0 is
    /// refused: K05 divides by their sum. After an error in a row nothing is routed, and nothing is planned
    /// before the next [`plan`](Self::plan).
    pub fn route(&mut self, logits: &[f32], bias: &[f32], cfg: &RouterConfig, rows: usize) -> Result<(), SpecError> {
        let (e, k) = (self.n_experts, self.top_k);
        if rows == 0 || rows > self.max_rows {
            return Err(SpecError::Capacity("a window has a row, and no more than the planner was built for"));
        }
        if logits.len() != rows * e || bias.len() != e {
            return Err(SpecError::Rows("router logits are [rows, n_experts] and the bias [n_experts]"));
        }
        // From here on the routes of the last window are written over.
        self.rows = 0;
        self.forget_plan();
        for r in 0..rows {
            let row = &logits[r * e..(r + 1) * e];
            // The `top_k` largest keys, largest first; equal keys keep the lower expert id first.
            let mut keys = [0.0f32; MAX_TOP_K];
            let mut chosen = [0usize; MAX_TOP_K];
            let mut held = 0usize;
            for (x, (&logit, &b)) in row.iter().zip(bias).enumerate() {
                let key = sigmoid(logit) + b;
                if key.is_nan() {
                    return Err(SpecError::Rows("a router logit or bias is not a number"));
                }
                let mut j = held;
                while j > 0 && key > keys[j - 1] {
                    j -= 1;
                }
                if j < k {
                    let end = held.min(k - 1);
                    keys.copy_within(j..end, j + 1);
                    chosen.copy_within(j..end, j + 1);
                    (keys[j], chosen[j]) = (key, x);
                    held = (held + 1).min(k);
                }
            }
            let ids = &mut self.ids[r * k..(r + 1) * k];
            let weights = &mut self.weights[r * k..(r + 1) * k];
            for s in 0..k {
                (ids[s], weights[s]) = (chosen[s] as i32, sigmoid(row[chosen[s]]));
            }
            if cfg.prune {
                // Slots by decreasing weight, equal weights by increasing expert id.
                let mut by_w = [0usize; MAX_TOP_K];
                for s in 0..k {
                    let mut j = s;
                    while j > 0 && (weights[s] > weights[by_w[j - 1]] || (weights[s] == weights[by_w[j - 1]] && ids[s] < ids[by_w[j - 1]])) {
                        by_w[j] = by_w[j - 1];
                        j -= 1;
                    }
                    by_w[j] = s;
                }
                let mut total = 0.0f32;
                for &w in weights.iter() {
                    total += w;
                }
                let mut before = 0.0f32;
                for (rank, &s) in by_w[..k].iter().enumerate() {
                    let w = weights[s];
                    let keep = rank < cfg.min_k || before / total < cfg.cum_mass;
                    before += w;
                    if !keep {
                        (ids[s], weights[s]) = (-1, 0.0);
                    }
                }
            }
            let mut kept = 0.0f32;
            for s in 0..k {
                if ids[s] >= 0 {
                    kept += weights[s];
                }
            }
            if kept <= 0.0 {
                return Err(SpecError::Rows("no expert of a row has any weight"));
            }
            for s in 0..k {
                if ids[s] >= 0 {
                    weights[s] = weights[s] / kept * cfg.routed_scale;
                }
            }
        }
        self.rows = rows;
        Ok(())
    }

    /// Takes routes selected elsewhere (the `ids` and `weights` K05 wrote): `[rows, top_k]`,
    /// id −1 for a pruned route. The last plan is not of these: it is forgotten.
    pub fn set_routes(&mut self, ids: &[i32], weights: &[f32], rows: usize) -> Result<(), SpecError> {
        if rows == 0 || rows > self.max_rows {
            return Err(SpecError::Capacity("a window has a row, and no more than the planner was built for"));
        }
        let n = rows * self.top_k;
        if ids.len() != n || weights.len() != n {
            return Err(SpecError::Rows("routes are [rows, top_k]"));
        }
        self.ids[..n].copy_from_slice(ids);
        self.weights[..n].copy_from_slice(weights);
        self.rows = rows;
        self.forget_plan();
        Ok(())
    }

    /// What the last plan says is of the window it was made for, which may have had other rows.
    fn forget_plan(&mut self) {
        (self.planned, self.n_union, self.live_out, self.altered) = (0, 0, 0, 0);
        self.report = ByteReport::default();
    }

    /// The routes as selected: `(ids, weights)`, `[rows, top_k]`.
    pub fn routes(&self) -> (&[i32], &[f32]) {
        let n = self.rows * self.top_k;
        (&self.ids[..n], &self.weights[..n])
    }

    #[inline]
    fn active(&self, r: usize, s: usize) -> Option<usize> {
        let (id, w) = (self.ids[r * self.top_k + s], self.weights[r * self.top_k + s]);
        (id >= 0 && (id as usize) < self.n_experts && w != 0.0).then_some(id as usize)
    }

    /// Plans the expert reads of the routed window.
    ///
    /// `live_in` are the rows still live when the window reaches this latent MoE (rows an earlier
    /// block dropped stay dropped), `protect` the rows a policy may neither drop nor trim (row 0
    /// always is). The plan is read through the accessors; the report is returned.
    pub fn plan(&mut self, tree: &DraftTree, live_in: u64, policy: CoRoutePolicy, protect: u64, format: ExpertFormat) -> Result<ByteReport, SpecError> {
        let (rows, k) = (self.rows, self.top_k);
        if tree.rows() != rows {
            return Err(SpecError::Rows("the routed rows are not the rows of the draft tree"));
        }
        let live = tree.close_live(live_in | 1);
        // A protected row needs the rows above it.
        let mut protect = protect | 1;
        for r in (1..rows).rev() {
            if protect >> r & 1 == 1 {
                protect |= 1 << tree.parent(r).unwrap_or(0);
            }
        }
        // Protected rows first, then the others, each in admission order (decreasing path
        // probability): a parent comes before the rows below it either way.
        let mut admit = [0u8; MAX_ROWS];
        tree.admission_order(&mut admit);
        let mut order = [0u8; MAX_ROWS];
        let mut at = 0;
        for pass in [1, 0] {
            for &r in admit[..rows].iter().filter(|&&r| protect >> r & 1 == pass) {
                order[at] = r;
                at += 1;
            }
        }
        let n = rows * k;
        self.plan_ids[..n].fill(-1);
        self.plan_weights[..n].fill(0.0);
        self.count.fill(0);
        let (mut live_out, mut altered) = (0u64, 0u64);
        let mut in_union = 0usize;
        let mut trimmed = 0u32;
        for &r in &order[..rows] {
            let r = r as usize;
            let parent_live = tree.parent(r).is_none_or(|p| live_out >> p & 1 == 1);
            if live >> r & 1 == 0 || !parent_live {
                continue;
            }
            let protected = protect >> r & 1 == 1;
            let mut fresh = 0usize;
            for s in 0..k {
                if let Some(x) = self.active(r, s) {
                    fresh += (self.count[x] == 0) as usize;
                }
            }
            // How many of the row's new experts the policy lets in, or `None` to drop the row.
            let room = match policy {
                _ if protected => Some(fresh),
                CoRoutePolicy::Exact => Some(fresh),
                CoRoutePolicy::DropRows { max_experts } => (fresh == 0 || in_union + fresh <= max_experts).then_some(fresh),
                CoRoutePolicy::DropByValue { experts_per_token } => (fresh == 0 || fresh as f32 <= tree.path_prob(r) * experts_per_token).then_some(fresh),
                CoRoutePolicy::TrimRoutes { max_experts, min_keep } => {
                    let room = fresh.min(max_experts.saturating_sub(in_union));
                    let routes = (0..k).filter(|&s| self.active(r, s).is_some()).count();
                    (routes - (fresh - room) >= min_keep.min(routes)).then_some(room)
                }
            };
            let Some(mut room) = room else { continue };
            let (mut total, mut kept) = (0.0f32, 0.0f32);
            let trimmed_before = trimmed;
            for s in 0..k {
                let Some(x) = self.active(r, s) else { continue };
                let w = self.weights[r * k + s];
                total += w;
                if self.count[x] == 0 {
                    if room == 0 {
                        trimmed += 1;
                        continue;
                    }
                    room -= 1;
                    in_union += 1;
                }
                self.count[x] += 1;
                (self.plan_ids[r * k + s], self.plan_weights[r * k + s]) = (x as i32, w);
                kept += w;
            }
            // The two sums do not tell: a route can weigh too little to change them. Then the others keep their
            // weights to the bit.
            if trimmed > trimmed_before {
                altered |= 1 << r;
                if kept > 0.0 && kept != total {
                    for w in &mut self.plan_weights[r * k..(r + 1) * k] {
                        *w = *w / kept * total;
                    }
                }
            }
            live_out |= 1 << r;
        }
        // The union in increasing expert id, then the entries of each expert in (row, slot) order.
        let mut n_union = 0usize;
        let mut entries = 0u32;
        let mut passes = 0u64;
        for x in 0..self.n_experts {
            self.index[x] = NONE;
            if self.count[x] > 0 {
                self.index[x] = n_union as u16;
                self.union[n_union] = x as u16;
                self.offsets[n_union] = entries;
                self.fill[n_union] = entries;
                entries += self.count[x] as u32;
                passes += (self.count[x] as u64).div_ceil(self.rows_per_pass as u64);
                n_union += 1;
            }
        }
        self.offsets[n_union] = entries;
        self.gather[..n].fill(NONE);
        for r in 0..rows {
            for s in 0..k {
                let id = self.plan_ids[r * k + s];
                if id < 0 {
                    continue;
                }
                let u = self.index[id as usize];
                let at = self.fill[u as usize] as usize;
                (self.entry_row[at], self.entry_slot[at], self.entry_weight[at]) = (r as u8, s as u8, self.plan_weights[r * k + s]);
                self.fill[u as usize] += 1;
                self.gather[r * k + s] = u;
            }
        }
        self.planned = rows;
        self.n_union = n_union;
        self.live_out = live_out;
        self.altered = altered;
        let record_bytes = format.record_bytes();
        let (expert_bytes, per_row_bytes) = (passes.saturating_mul(record_bytes), u64::from(entries).saturating_mul(record_bytes));
        self.report = ByteReport {
            rows: rows as u32,
            live_rows: live_out.count_ones(),
            routes: entries,
            union_experts: n_union as u32,
            record_bytes,
            expert_bytes,
            per_row_bytes,
            saved_bytes: per_row_bytes - expert_bytes,
            dropped_rows: (live.count_ones() - live_out.count_ones()),
            trimmed_routes: trimmed,
        };
        Ok(self.report)
    }

    /// The report of the last plan.
    pub fn report(&self) -> &ByteReport {
        &self.report
    }

    /// Rows that run experts under the last plan: `live_in` minus the rows the policy dropped.
    /// It is the `live_in` of the next latent MoE and, after the last one, of the verifier.
    pub fn live_out(&self) -> u64 {
        self.live_out
    }

    /// Rows whose routes the last plan changed. Their output is not the model's: a lossless step
    /// must clear them from the live set before verification.
    pub fn altered(&self) -> u64 {
        self.altered
    }

    /// The distinct experts of the last plan, in increasing id.
    pub fn union(&self) -> &[u16] {
        &self.union[..self.n_union]
    }

    /// The rows, slots and weights the `u`-th expert of the union serves, in (row, slot) order.
    pub fn entries(&self, u: usize) -> (&[u8], &[u8], &[f32]) {
        let offsets = &self.offsets[..=self.n_union];
        let (a, b) = (offsets[u] as usize, offsets[u + 1] as usize);
        (&self.entry_row[a..b], &self.entry_slot[a..b], &self.entry_weight[a..b])
    }

    /// For each `(row, slot)`, `[rows, top_k]`: the index in the union of the expert the route
    /// reads, or `u16::MAX` for a route that is pruned, trimmed or on a dropped row.
    pub fn gather(&self) -> &[u16] {
        &self.gather[..self.planned * self.top_k]
    }

    /// The routes as planned, `(ids, weights)`, `[rows, top_k]`: what replaces the output of K05
    /// when a policy dropped rows or trimmed routes.
    pub fn planned_routes(&self) -> (&[i32], &[f32]) {
        let n = self.planned * self.top_k;
        (&self.plan_ids[..n], &self.plan_weights[..n])
    }

    /// Bytes of the `Groups` record for the routed window (K05): `i32 size; i32 expert[limit];
    /// i32 count[limit]; i32 token[slots]; i32 slot[slots]; f32 weight[slots]`.
    pub fn groups_bytes(&self) -> usize {
        let (limit, slots) = self.groups_layout();
        4 * (1 + 2 * limit + 3 * slots)
    }

    fn groups_layout(&self) -> (usize, usize) {
        (self.n_experts + (self.rows * self.top_k).div_ceil(16), self.n_experts * 32 + self.rows * self.top_k)
    }

    /// Writes the plan of the routed window as the `Groups` record K06 consumes, little-endian, one group
    /// per distinct expert. Only the used part of each array is written. Returns the record size.
    pub fn write_groups(&self, out: &mut [u8]) -> Result<usize, SpecError> {
        if self.planned == 0 {
            return Err(SpecError::Rows("the routed window has no plan yet"));
        }
        let bytes = self.groups_bytes();
        if out.len() < bytes {
            return Err(SpecError::Capacity("no room for the Groups record"));
        }
        let (limit, slots) = self.groups_layout();
        let (expert_off, count_off, token_off) = (4, 4 + 4 * limit, 4 + 8 * limit);
        let (slot_off, weight_off) = (token_off + 4 * slots, token_off + 8 * slots);
        let mut put = |at: usize, v: [u8; 4]| out[at..at + 4].copy_from_slice(&v);
        put(0, (self.n_union as i32).to_le_bytes());
        for u in 0..self.n_union {
            put(expert_off + 4 * u, (self.union[u] as i32).to_le_bytes());
            put(count_off + 4 * u, ((self.offsets[u + 1] - self.offsets[u]) as i32).to_le_bytes());
        }
        for i in 0..self.offsets[self.n_union] as usize {
            put(token_off + 4 * i, (self.entry_row[i] as i32).to_le_bytes());
            put(slot_off + 4 * i, (self.entry_slot[i] as i32).to_le_bytes());
            put(weight_off + 4 * i, self.entry_weight[i].to_le_bytes());
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::tree::Sources;

    const W25: u64 = 1_769_472;

    /// Rows of router logits in which row `r` prefers the experts of `prefs[r]`, most preferred first.
    fn logits_for(prefs: &[&[usize]], n_experts: usize) -> Vec<f32> {
        let mut l = vec![-8.0f32; prefs.len() * n_experts];
        for (r, p) in prefs.iter().enumerate() {
            for (rank, &x) in p.iter().enumerate() {
                l[r * n_experts + x] = 4.0 - rank as f32 * 0.5;
            }
        }
        l
    }

    fn plain() -> RouterConfig {
        RouterConfig { prune: false, ..RouterConfig::NEMOCHONK }
    }

    #[test]
    fn record_sizes() {
        assert_eq!(ExpertFormat::W25.record_bytes(), 1_769_472);
        assert_eq!(ExpertFormat::Mxfp4.record_bytes(), 3_342_336);
        assert_eq!((4..=8).map(|h| ExpertFormat::Trellis(h).record_bytes()).collect::<Vec<_>>(), [1_631_744, 2_024_960, 2_418_176, 2_811_392, 3_204_608]);
        assert_eq!(ExpertFormat::Custom(7).record_bytes(), 7);
        // 28 gates are the 88.1 MB of CUDA_KERNELS.md K05.
        assert_eq!(28 * ROUTER_GATE_BYTES, 88_080_384);
    }

    #[test]
    fn a_routed_expert_two_rows_choose_is_read_once() {
        // Three rows, two routes each, of eight experts. Rows 0 and 1 share expert 5; row 2 shares
        // expert 1 with row 0.
        let tree = DraftTree::chain(0, &[1, 2]).unwrap();
        let mut c = CoRouter::new(8, 2, 8, 16).unwrap();
        c.route(&logits_for(&[&[5, 1], &[5, 6], &[3, 1]], 8), &[0.0; 8], &plain(), 3).unwrap();
        assert_eq!(c.routes().0, &[5, 1, 5, 6, 3, 1]);
        let rep = c.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
        assert_eq!(c.union(), &[1, 3, 5, 6]);
        assert_eq!((rep.rows, rep.live_rows, rep.routes, rep.union_experts), (3, 3, 6, 4));
        assert_eq!((rep.expert_bytes, rep.per_row_bytes, rep.saved_bytes), (4 * W25, 6 * W25, 2 * W25));
        // 7.08 MB at the practical bandwidth of the GB10: 31 µs.
        assert!((rep.stream_ms(225.0) - 4.0 * 1.769_472 / 225.0).abs() < 1e-12 && (rep.stream_ms(225.0) - 0.0315).abs() < 1e-4);
        // Expert 1 serves row 0 slot 1 and row 2 slot 1; expert 5 serves rows 0 and 1, slot 0.
        let (rows, slots, weights) = c.entries(0);
        assert_eq!((rows, slots), (&[0u8, 2][..], &[1u8, 1][..]));
        assert_eq!(c.entries(2).0, &[0, 1]);
        assert_eq!(c.gather(), &[2, 0, 2, 3, 1, 0]);
        // Weights are the routes' own: each row's sum to `routed_scale`.
        let (_, w) = c.routes();
        assert!((w[0] + w[1] - 3.16).abs() < 1e-5 && weights[0] == w[1] && weights[1] == w[5]);
        assert_eq!((c.live_out(), c.altered()), (0b111, 0));
        assert_eq!(c.planned_routes(), c.routes());
    }

    #[test]
    fn pruning_keeps_the_mass_k05_keeps() {
        // One dominant expert: after `min_k` routes the mass before a route is already ≥ 0.90.
        let mut c = CoRouter::new(16, 10, 1, 16).unwrap();
        let mut l = vec![-9.0f32; 16];
        for (x, v) in [(3, 6.0), (7, -1.0), (1, -1.5), (9, -2.0), (4, -2.5), (12, -3.0), (0, -3.5), (15, -4.0), (2, -4.5), (5, -5.0)] {
            l[x] = v;
        }
        c.route(&l, &[0.0; 16], &RouterConfig { min_k: 2, ..RouterConfig::NEMOCHONK }, 1).unwrap();
        let (ids, w) = c.routes();
        // σ: 0.9975, 0.2689, 0.1824, 0.1192, 0.0759, … total 1.74: the mass before rank 5 is 0.94.
        assert_eq!(ids, &[3, 7, 1, 9, 4, -1, -1, -1, -1, -1]);
        assert!((w[..5].iter().sum::<f32>() - 3.16).abs() < 1e-5 && w[5..].iter().all(|&x| x == 0.0));
        // The bias moves the selection, not the weights.
        let mut bias = [0.0f32; 16];
        bias[11] = 2.0;
        c.route(&l, &bias, &plain(), 1).unwrap();
        let (ids, w) = c.routes();
        assert_eq!(ids[0], 11, "the biased expert is selected first");
        assert!(w[0] < w[1], "with its own, small weight");
        assert!(matches!(c.route(&[f32::NAN; 16], &bias, &plain(), 1), Err(SpecError::Rows(_))));
        assert!(matches!(c.route(&l, &bias, &plain(), 2), Err(SpecError::Capacity(_))));
    }

    #[test]
    fn a_budget_drops_whole_rows_and_what_hangs_below_them() {
        // Row:    0  1  2  3  4      parents: -, 0, 1, 0, 3     path probabilities: 1, .8, .64, .1, .05
        let mut tree = DraftTree::new(0);
        tree.push(0, 1, 0.8, Sources::LOOKUP).unwrap();
        tree.push(1, 2, 0.8, Sources::LOOKUP).unwrap();
        tree.push(0, 3, 0.1, Sources::MTP).unwrap();
        tree.push(3, 4, 0.5, Sources::MTP).unwrap();
        let mut c = CoRouter::new(32, 2, 8, 16).unwrap();
        c.route(&logits_for(&[&[0, 1], &[1, 2], &[2, 3], &[10, 11], &[0, 1]], 32), &[0.0; 32], &plain(), 5).unwrap();
        let exact = c.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
        assert_eq!((exact.union_experts, exact.routes, exact.dropped_rows), (6, 10, 0));
        // Four experts: rows 0, 1 and 2 fit (0 1 2 3). Row 3 would add two and is dropped; row 4
        // adds none but hangs below row 3.
        let capped = c.plan(&tree, u64::MAX, CoRoutePolicy::DropRows { max_experts: 4 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!((c.live_out(), c.altered()), (0b00111, 0));
        assert_eq!((capped.union_experts, capped.live_rows, capped.dropped_rows, capped.routes), (4, 3, 2, 6));
        assert_eq!(c.union(), &[0, 1, 2, 3]);
        assert_eq!(&c.gather()[6..], &[u16::MAX; 4], "a dropped row reads nothing");
        assert_eq!(&c.planned_routes().0[6..], &[-1; 4]);
        // A budget row 0 alone exceeds still runs row 0.
        let tight = c.plan(&tree, u64::MAX, CoRoutePolicy::DropRows { max_experts: 1 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!((c.live_out(), tight.union_experts), (1, 2));
        // A protected row is admitted first and whatever it costs: row 3 takes the places rows 1
        // and 2 had, and row 4, which adds nothing, comes with it.
        c.plan(&tree, u64::MAX, CoRoutePolicy::DropRows { max_experts: 4 }, 1 << 3, ExpertFormat::W25).unwrap();
        assert_eq!((c.live_out(), c.union()), (0b11001, &[0, 1, 10, 11][..]));
        // Protecting a row protects the rows above it.
        c.plan(&tree, u64::MAX, CoRoutePolicy::DropRows { max_experts: 2 }, 1 << 4, ExpertFormat::W25).unwrap();
        assert_eq!(c.live_out(), 0b11001);
        // Rows dead on entry stay dead, with their subtree.
        c.plan(&tree, 0b11101, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
        assert_eq!(c.live_out(), 0b11001);
        // By value: a row may add path probability × 4 experts. Row 1 (0.8) adds one, row 2
        // (0.64) adds one, row 3 (0.1) adds two and is refused.
        c.plan(&tree, u64::MAX, CoRoutePolicy::DropByValue { experts_per_token: 4.0 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!(c.live_out(), 0b00111);
        c.plan(&tree, u64::MAX, CoRoutePolicy::DropByValue { experts_per_token: 1.2 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!(c.live_out(), 0b00001, "row 1 adds one expert and is worth 0.96");
    }

    #[test]
    fn trimming_changes_rows_and_says_so() {
        let tree = DraftTree::chain(0, &[1, 2]).unwrap();
        let mut c = CoRouter::new(32, 3, 8, 16).unwrap();
        c.route(&logits_for(&[&[0, 1, 2], &[1, 5, 6], &[7, 8, 9]], 32), &[0.0; 32], &plain(), 3).unwrap();
        let rep = c.plan(&tree, u64::MAX, CoRoutePolicy::TrimRoutes { max_experts: 4, min_keep: 2 }, 0, ExpertFormat::W25).unwrap();
        // Row 0 keeps all three. Row 1 keeps expert 1 and gets the last free place for expert 5;
        // expert 6 is trimmed. Row 2 would keep nothing and is dropped.
        assert_eq!((c.live_out(), c.altered()), (0b011, 0b010));
        assert_eq!((rep.union_experts, rep.trimmed_routes, rep.dropped_rows, rep.routes), (4, 1, 1, 5));
        let (ids, w) = c.planned_routes();
        assert_eq!(&ids[3..6], &[1, 5, -1]);
        assert!((w[3] + w[4] - 3.16).abs() < 1e-5 && w[5] == 0.0, "the kept weights carry the row's total");
        assert_eq!(c.routes().0[5], 6, "the selection itself is untouched");
        // With nothing to trim the policy is the exact one.
        let rep = c.plan(&tree, u64::MAX, CoRoutePolicy::TrimRoutes { max_experts: 32, min_keep: 2 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!((c.altered(), rep.trimmed_routes, rep.union_experts, rep.routes), (0, 0, 8, 9));
        assert_eq!(c.planned_routes(), c.routes());
        // A row with fewer routes than `min_keep` stays while all of them fit, and goes with the
        // first that does not.
        let rep = c.plan(&tree, u64::MAX, CoRoutePolicy::TrimRoutes { max_experts: 32, min_keep: 5 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!((c.live_out(), c.altered(), rep.dropped_rows, rep.routes), (0b111, 0, 0, 9));
        let rep = c.plan(&tree, u64::MAX, CoRoutePolicy::TrimRoutes { max_experts: 4, min_keep: 5 }, 0, ExpertFormat::W25).unwrap();
        assert_eq!((c.live_out(), c.altered(), rep.trimmed_routes, rep.union_experts, rep.routes), (0b001, 0, 0, 3, 3));
    }

    #[test]
    fn the_plan_is_a_permutation_of_the_routes() {
        let mut rng = SplitMix64(3);
        let mut c = CoRouter::new(512, 10, 64, 16).unwrap();
        let bytes = c.memory_bytes();
        for trial in 0..60 {
            let rows = 1 + rng.below(64) as usize;
            // A random tree over the rows and random logits with a part all rows share, so that rows overlap.
            let mut tree = DraftTree::new(0);
            for r in 1..rows {
                tree.push(rng.below(r as u64) as usize, r as u32, 0.2 + 0.7 * rng.unit() as f32, Sources::MTP).unwrap();
            }
            let shared: Vec<f32> = (0..512).map(|_| rng.normal() as f32 * 2.0).collect();
            let logits: Vec<f32> = (0..rows * 512).map(|i| shared[i % 512] + rng.normal() as f32).collect();
            let bias: Vec<f32> = (0..512).map(|_| rng.normal() as f32 * 0.01).collect();
            c.route(&logits, &bias, &RouterConfig::NEMOCHONK, rows).unwrap();
            let live_in = rng.next_u64() | rng.next_u64();
            let policy = match trial % 3 {
                0 => CoRoutePolicy::Exact,
                1 => CoRoutePolicy::DropRows { max_experts: 20 + rng.below(80) as usize },
                _ => CoRoutePolicy::DropByValue { experts_per_token: 20.0 },
            };
            let rep = c.plan(&tree, live_in, policy, 0, ExpertFormat::W25).unwrap();
            let live = c.live_out();
            assert_eq!(live & !tree.close_live(live_in | 1), 0, "no row comes back to life");
            assert_eq!(live, tree.close_live(live), "a live row has a live parent");
            // Every active route of a live row appears exactly once, under its own expert.
            let (ids, weights) = c.routes();
            let mut seen = vec![false; rows * 10];
            let mut entries = 0;
            for (u, &x) in c.union().iter().enumerate() {
                assert!(u == 0 || c.union()[u - 1] < x, "increasing expert ids");
                let (er, es, ew) = c.entries(u);
                assert!(!er.is_empty());
                for i in 0..er.len() {
                    let at = er[i] as usize * 10 + es[i] as usize;
                    assert!(i == 0 || (er[i - 1], es[i - 1]) < (er[i], es[i]), "(row, slot) order");
                    assert!(live >> er[i] & 1 == 1 && ids[at] == x as i32 && weights[at] == ew[i] && !seen[at]);
                    assert_eq!(c.gather()[at] as usize, u);
                    seen[at] = true;
                    entries += 1;
                }
            }
            let active = (0..rows * 10).filter(|&at| live >> (at / 10) & 1 == 1 && ids[at] >= 0).count();
            assert_eq!((entries, rep.routes as usize), (active, active));
            assert!((0..rows * 10).all(|at| seen[at] || c.gather()[at] == u16::MAX));
            // Up to 16 rows share one read of an expert; beyond, an expert serving more rows is read again.
            assert!(rep.expert_bytes >= rep.union_experts as u64 * W25 && rep.expert_bytes + rep.saved_bytes == rep.per_row_bytes);
            if rows <= 16 {
                assert_eq!(rep.expert_bytes, rep.union_experts as u64 * W25);
            }
            if let CoRoutePolicy::DropRows { max_experts } = policy {
                let row0 = (0..10).filter(|&s| ids[s] >= 0).count();
                assert!(rep.union_experts as usize <= max_experts.max(row0));
            }
        }
        assert_eq!(c.memory_bytes(), bytes);
    }

    #[test]
    fn sizes_out_of_range_are_refused() {
        assert!(CoRouter::new(0, 1, 1, 16).is_err() && CoRouter::new(8, 9, 1, 16).is_err() && CoRouter::new(64, 33, 1, 16).is_err());
        assert!(CoRouter::new(8, 2, 65, 16).is_err() && CoRouter::new(8, 2, 0, 16).is_err() && CoRouter::new(8, 2, 8, 0).is_err());
        let mut c = CoRouter::new(8, 2, 4, 16).unwrap();
        assert!(matches!(c.set_routes(&[0, 1, 2], &[1.0; 3], 2), Err(SpecError::Rows(_))));
        // No row at all is as little a window as one row too many.
        for rows in [0, 5] {
            let refused = Err(SpecError::Capacity("a window has a row, and no more than the planner was built for"));
            assert_eq!(c.set_routes(&vec![0; rows * 2], &vec![1.0; rows * 2], rows), refused, "{rows} rows");
            assert_eq!(c.route(&vec![0.0; rows * 8], &[0.0; 8], &plain(), rows), refused, "{rows} rows");
        }
        c.set_routes(&[0, 1, 9, -1], &[1.0, 2.0, 1.0, 0.0], 2).unwrap();
        // A tree of another size is not this window.
        assert!(matches!(c.plan(&DraftTree::new(0), 1, CoRoutePolicy::Exact, 0, ExpertFormat::W25), Err(SpecError::Rows(_))));
        // Ids out of range and pruned routes are dropped from the plan, as K05 drops them.
        let rep = c.plan(&DraftTree::chain(0, &[1]).unwrap(), 3, CoRoutePolicy::Exact, 0, ExpertFormat::Mxfp4).unwrap();
        assert_eq!((rep.routes, rep.union_experts, rep.expert_bytes), (2, 2, 2 * 3_342_336));
        let mut out = vec![0u8; c.groups_bytes()];
        assert_eq!(c.write_groups(&mut out).unwrap(), 4 * (1 + 2 * (8 + 1) + 3 * (8 * 32 + 4)));
        assert_eq!(&out[..12], &[2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
        assert!(c.write_groups(&mut out[1..]).is_err());
    }

    /// A route can weigh too little to show in the sum of its row. The row is not the model's without it
    /// all the same, and a lossless step has to hear of it.
    #[test]
    fn a_row_that_lost_a_route_is_reported_however_little_it_weighed() {
        let tree = DraftTree::chain(0, &[1]).unwrap();
        let mut c = CoRouter::new(8, 3, 4, 16).unwrap();
        for light in [1e-9f32, 1e-3] {
            c.set_routes(&[0, 1, 2, 0, 1, 3], &[1.0, 1.0, 1.0, 0.7, 0.8, light], 2).unwrap();
            let rep = c.plan(&tree, u64::MAX, CoRoutePolicy::TrimRoutes { max_experts: 3, min_keep: 1 }, 0, ExpertFormat::W25).unwrap();
            assert_eq!((c.live_out(), c.altered(), rep.trimmed_routes), (0b11, 0b10, 1), "a route of {light}");
            // The others are scaled to the total of the row. Where that is what it was, so are they: 0.8 over 1.5
            // times 1.5 is more than 0.8.
            let (kept, total) = (0.7 + 0.8f32, 0.7 + 0.8 + light);
            let scaled = |w: f32| if kept == total { w } else { w / kept * total };
            assert_eq!((&c.planned_routes().0[3..], &c.planned_routes().1[3..]), (&[0, 1, -1][..], &[scaled(0.7), scaled(0.8), 0.0][..]));
            assert!(0.8 / kept * kept != 0.8);
        }
    }

    /// `σ` of a logit under −89 is 0 in single precision: weights that are all 0 cannot be scaled to a sum.
    #[test]
    fn a_window_that_cannot_be_routed_leaves_no_routes_behind() {
        let tree = DraftTree::chain(0, &[1]).unwrap();
        let mut c = CoRouter::new(4, 2, 2, 16).unwrap();
        for (what, bad) in [("a row without a weight", -100.0), ("a row of what is no number", f32::NAN)] {
            c.route(&[1.0; 8], &[0.0; 4], &plain(), 2).unwrap();
            c.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
            // Row 0 is in order and was routed before row 1 was looked at.
            let logits = [0.0, 0.0, 1.0, 1.0, bad, bad, bad, bad];
            assert!(matches!(c.route(&logits, &[0.0; 4], &plain(), 2), Err(SpecError::Rows(_))), "{what}");
            assert_eq!((c.rows(), c.routes().0.len()), (0, 0), "{what}: neither the last window's routes nor half of this one's");
            assert!(matches!(c.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25), Err(SpecError::Rows(_))), "{what}");
        }
        // Next to an expert that has some weight, one that has none is a route like any other.
        c.route(&[0.0, -100.0, -100.0, -100.0], &[0.0; 4], &plain(), 1).unwrap();
        assert_eq!(c.routes(), (&[0, 1][..], &[3.16, 0.0][..]));
    }

    /// Of a window that is routed and not planned yet, the plan before it says nothing: it may have had other rows,
    /// and its record would be read as this one's.
    #[test]
    fn a_plan_is_of_the_window_that_is_routed() {
        let tree = DraftTree::chain(0, &[1, 2]).unwrap();
        let mut c = CoRouter::new(8, 2, 4, 16).unwrap();
        let mut out = vec![0u8; 4 * (1 + 2 * (8 + 1) + 3 * (8 * 32 + 8))];
        let trim = CoRoutePolicy::TrimRoutes { max_experts: 3, min_keep: 1 };
        type Next = fn(&mut CoRouter) -> Result<(), SpecError>;
        let next: [(&str, Next, bool); 4] = [
            ("selected elsewhere", |c| c.set_routes(&[7, 0], &[1.0; 2], 1), true),
            ("routed here", |c| c.route(&[1.0; 8], &[0.0; 8], &plain(), 1), true),
            ("a row that cannot be routed", |c| c.route(&[f32::NAN; 8], &[0.0; 8], &plain(), 1), false),
            ("selected elsewhere, as many rows", |c| c.set_routes(&[7, 0, 7, 0, 7, 0], &[1.0; 6], 3), true),
        ];
        for (what, next, routed) in next {
            assert_eq!(c.write_groups(&mut out), Err(SpecError::Rows("the routed window has no plan yet")), "before {what}");
            c.set_routes(&[5, 1, 5, 6, 3, 1], &[1.0; 6], 3).unwrap();
            c.plan(&tree, u64::MAX, trim, 0, ExpertFormat::W25).unwrap();
            assert!((c.union().len(), c.altered(), c.gather().len()) == (3, 0b100, 6) && c.write_groups(&mut out).is_ok());
            // What is refused at once leaves everything as it was.
            assert!(c.set_routes(&[0], &[1.0], 1).is_err() && c.route(&[0.0; 7], &[0.0; 8], &plain(), 1).is_err());
            assert!(c.write_groups(&mut out).is_ok());

            assert_eq!(next(&mut c).is_ok(), routed, "{what}");
            assert_eq!((c.union(), c.gather(), c.planned_routes()), (&[][..], &[][..], (&[][..], &[][..])), "{what}");
            assert_eq!((c.live_out(), c.altered(), *c.report()), (0, 0, ByteReport::default()), "{what}");
            // Where the union holds no expert there is none whose entries could be read.
            assert!(std::panic::catch_unwind(|| c.entries(0).0.len()).is_err(), "{what}");
        }
    }

    /// Three experts for four routes, in records of any size: a sum that 64 bits do not hold is the largest they do.
    #[test]
    fn a_plan_counts_the_bytes_of_records_of_any_size() {
        let mut c = CoRouter::new(8, 2, 4, 16).unwrap();
        c.set_routes(&[0, 1, 1, 2], &[1.0; 4], 2).unwrap();
        for (record, union, apart) in [(0, 0, 0), (7, 21, 28), (1 << 62, 3 << 62, u64::MAX), (1 << 63, u64::MAX, u64::MAX), (u64::MAX, u64::MAX, u64::MAX)] {
            let rep = c.plan(&DraftTree::chain(0, &[1]).unwrap(), u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::Custom(record)).unwrap();
            assert_eq!((rep.expert_bytes, rep.per_row_bytes, rep.saved_bytes), (union, apart, apart - union), "{record} bytes");
        }
    }

    #[test]
    fn a_row_that_adds_no_expert_is_worth_it_at_any_price() {
        // Row 1 can never be accepted, and reads what row 0 reads.
        let mut tree = DraftTree::new(0);
        tree.push(0, 1, 0.0, Sources::OTHER).unwrap();
        let mut c = CoRouter::new(8, 2, 4, 16).unwrap();
        c.set_routes(&[0, 1, 1, 0], &[1.0; 4], 2).unwrap();
        for experts_per_token in [0.0, 4.0, f32::INFINITY] {
            c.plan(&tree, u64::MAX, CoRoutePolicy::DropByValue { experts_per_token }, 0, ExpertFormat::W25).unwrap();
            assert_eq!(c.live_out(), 0b11, "{experts_per_token} experts per token");
        }
    }
}

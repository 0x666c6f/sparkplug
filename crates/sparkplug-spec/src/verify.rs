//! Verification of a draft tree (docs/V2_SPEC_TREE.md §5): which drafts the trunk accepts, the
//! tokens the step emits, and how the KV arena and the GDP state ring roll back to the accepted
//! path.
//!
//! Every rule emits exactly the distribution a K = 0 step samples from, whatever the drafter
//! proposed. They differ in how often a draft is accepted and in what else they promise:
//!
//! - [`Rule::Equality`] is the rule of K14 walked down a tree: sample the token of the next
//!   position from the trunk's distribution with the variate of that position, and descend into
//!   the child that carries it. It puts no condition on the drafter, on the shape of the tree or on
//!   which rows were dropped, and the emitted sequence is the K = 0 sequence token for token
//!   (invariant I8). With [`Draw::GumbelMax`] the sampler's variate is one Gumbel noise per token,
//!   which a drafter can share ([`gumbel_top_k`]): the draft then *is* the trunk's sample whenever
//!   the two distributions agree.
//! - [`Rule::Residual`] is rejection sampling against a declared draft distribution `q`: accept a
//!   child drawn from `q` with probability `min(1, p ÷ q)`, otherwise continue with the next child
//!   on the residual `max(p − q, 0)`. It accepts more often than equality when the children are
//!   independent draws, but the emitted sequence depends on the drafts: it preserves the
//!   distribution, not the sequence.
//!
//! Nothing here allocates after [`Verifier::new`].
use std::cmp::Ordering;
use std::fmt;

use crate::rng::{gumbel, uniform53, uniform_at, weight, STREAM_ACCEPT, STREAM_DRAFT, STREAM_RESIDUAL};
use crate::tree::DraftTree;
use crate::{Position, SpecError, TokenId, MAX_ROWS};

/// How a token is drawn from the kept candidates of a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Draw {
    /// Inverse CDF over the candidates in order of decreasing logit, with the variate of the
    /// position: the draw of K14, bit for bit.
    #[default]
    InverseCdf,
    /// The kept candidate with the largest `logit ÷ temperature + g(seed, position, token)`. The
    /// same distribution, drawn with noise a drafter can reproduce.
    GumbelMax,
}

/// The sampling parameters K14 implements in graph (penalties and logit bias stay on the host).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// 0 is greedy: the largest logit, ties to the lower token id. So is one so small that the
    /// largest logit over it overflows.
    pub temperature: f32,
    /// 0 is off.
    pub top_k: u32,
    /// In `(0, 1]`; 1 is off.
    pub top_p: f32,
    /// In `[0, 1]`; 0 is off.
    pub min_p: f32,
    pub seed: u64,
    pub draw: Draw,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0, draw: Draw::InverseCdf }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        SamplingParams::default()
    }

    /// Plain temperature sampling.
    pub fn sampled(temperature: f32, seed: u64) -> Self {
        SamplingParams { temperature, seed, ..SamplingParams::default() }
    }

    pub fn validate(&self) -> Result<(), SpecError> {
        if !(self.temperature >= 0.0 && self.temperature.is_finite()) {
            return Err(SpecError::Config("temperature must be finite and at least 0"));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(SpecError::Config("top_p must be in (0, 1]"));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(SpecError::Config("min_p must be in [0, 1]"));
        }
        Ok(())
    }
}

/// The logits of one row of the window.
#[derive(Debug, Clone, Copy)]
pub enum Row<'a> {
    /// One logit per token id.
    Dense(&'a [f32]),
    /// The candidates of the row (K13 in screen mode): distinct token ids and their logits.
    Sparse { ids: &'a [TokenId], logits: &'a [f32] },
}

impl Row<'_> {
    /// Candidates in the row.
    pub fn len(&self) -> usize {
        match self {
            Row::Dense(l) => l.len(),
            Row::Sparse { ids, .. } => ids.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The trunk's output for the rows of one window. Only rows on the accepted path are read.
pub trait TargetRows {
    fn rows(&self) -> usize;
    fn row(&self, row: usize) -> Row<'_>;
}

/// Full logits, row after row.
#[derive(Debug, Clone, Copy)]
pub struct DenseRows<'a> {
    pub data: &'a [f32],
    pub vocab: usize,
}

impl TargetRows for DenseRows<'_> {
    fn rows(&self) -> usize {
        self.data.len().checked_div(self.vocab).unwrap_or(0)
    }
    fn row(&self, row: usize) -> Row<'_> {
        Row::Dense(&self.data[row * self.vocab..(row + 1) * self.vocab])
    }
}

/// Candidate lists: row `r` holds `counts[r]` candidates starting at `r × stride`, at most `stride`. One
/// that is said to hold more, or that the lists end before, is a row without candidates, which nothing is
/// sampled from: the rest of it would be the next row's.
#[derive(Debug, Clone, Copy)]
pub struct SparseRows<'a> {
    pub ids: &'a [TokenId],
    pub logits: &'a [f32],
    pub counts: &'a [u32],
    pub stride: usize,
}

impl TargetRows for SparseRows<'_> {
    fn rows(&self) -> usize {
        self.counts.len()
    }
    fn row(&self, row: usize) -> Row<'_> {
        let (at, n) = (row.saturating_mul(self.stride), self.counts[row] as usize);
        let list = at..at.saturating_add(n);
        match (self.ids.get(list.clone()), self.logits.get(list)) {
            (Some(ids), Some(logits)) if n <= self.stride => Row::Sparse { ids, logits },
            _ => Row::Sparse { ids: &[], logits: &[] },
        }
    }
}

/// What a drafter declares to [`Rule::Residual`] about the children of each row.
///
/// The contract, per row and in rank order: the first [`DraftDists::deterministic`] children are
/// proposals that involved no randomness (a lookup match, the drafter's most probable token);
/// every later child was drawn from [`DraftDists::dist`] restricted to the tokens that are not
/// already a child of the row, with variates independent of the verifier's ([`sample_children`]
/// does exactly that). Whether a row gets another child may depend on the children it already has,
/// never on the token that would be drawn: pruning sampled children by their value breaks the rule.
pub trait DraftDists {
    /// The distribution the sampled children of `row` were drawn from: token ids in any order and
    /// their weights (non-negative, any scale). One that is listed more than once has the sum of its
    /// weights, as [`sample_children`] draws it. `None`: every child of the row is deterministic.
    fn dist(&self, row: usize) -> Option<(&[TokenId], &[f32])>;

    /// How many of the row's first children are deterministic proposals.
    fn deterministic(&self, row: usize) -> usize {
        let _ = row;
        0
    }
}

/// How drafts are accepted.
#[derive(Clone, Copy)]
pub enum Rule<'a> {
    /// Accept the child that carries the token sampled from the trunk. Exact for any tree.
    Equality,
    /// Rejection sampling against the declared draft distributions. Exact when the children obey
    /// the contract of [`DraftDists`]; at temperature 0 it is the equality rule. Whatever is
    /// declared, it emits no token the trunk rules out: masked, or dropped by a truncation.
    Residual(&'a dyn DraftDists),
}

impl fmt::Debug for Rule<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Rule::Equality => "Equality",
            Rule::Residual(_) => "Residual",
        })
    }
}

/// The per-sequence state a step starts from (the fields of the step control block K14 advances).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepState {
    /// Position of row 0's token. The token sampled at a row of depth `d` is the token of
    /// position `position + d + 1`.
    pub position: Position,
    /// Ring entry holding the GDP state before row 0. Row `r` writes entry
    /// `(ring_base + 1 + r) mod ring_entries` and reads the entry of its parent row.
    pub ring_base: u32,
    /// Entries in the GDP state ring: at least rows + 1.
    pub ring_entries: u32,
    /// GDP states are checkpointed where the number of tokens they cover is a multiple of this
    /// (64 in version 1); 0 is no checkpoint.
    pub checkpoint_grid: u32,
}

/// One verification.
#[derive(Debug, Clone, Copy)]
pub struct VerifyInput<'a> {
    pub params: SamplingParams,
    pub rule: Rule<'a>,
    /// Emission stops after the first of these.
    pub stop_ids: &'a [TokenId],
    /// The most tokens the step may emit (at least 1): what is left of the request's budget.
    pub max_emit: usize,
    /// Rows whose logits are usable: bit `r` for row `r`. Rows the co-routing planner dropped are
    /// not; a row below a dropped row is not either. Row 0 always is.
    pub live: u64,
    pub state: StepState,
}

/// A KV row to move after verification: arena index `position + src` to index `position + dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvMove {
    pub src: u8,
    pub dst: u8,
}

/// A GDP state to copy to the checkpoint store: it covers the tokens before `position`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    /// Tokens the state covers: a multiple of the grid.
    pub position: Position,
    /// The row that wrote it.
    pub row: u8,
    pub ring_entry: u32,
}

/// The state after the step, as indices into what the step wrote.
///
/// Row `r` wrote its KV rows at arena index `position + r` and its GDP state at ring entry
/// `(ring_base + 1 + r) mod ring_entries`. The accepted path is rows `a_0 = 0 < a_1 < … < a_c`;
/// slot `position + a_i` moves to `position + i` (in increasing `i`: `a_i ≥ i`, so no move
/// overwrites a row still to be moved), the arena is cut at `context_len`, and the ring base
/// becomes the entry of `a_c`. Nothing else the step wrote is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rollback {
    /// Position of the next step's row 0: the bonus token.
    pub position: Position,
    /// KV rows valid once the moves are done.
    pub context_len: u64,
    /// Ring entry holding the GDP state the next step starts from.
    pub ring_base: u32,
    /// The last accepted row, `a_c`.
    pub commit_row: u8,
    /// The position and ring base the step started from.
    pub prev_position: Position,
    pub prev_ring_base: u32,
    n_moves: u8,
    moves: [KvMove; MAX_ROWS],
}

impl Rollback {
    /// The KV rows to move, in the order to move them. Empty when the accepted path is rows
    /// `0..=c`, which the layout of [`crate::TreeBuilder`] arranges for the greedy path (the best
    /// child at every row).
    pub fn moves(&self) -> &[KvMove] {
        &self.moves[..self.n_moves as usize]
    }
}

/// What a step emits and commits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    n_emit: u8,
    path: [u8; MAX_ROWS],
    emitted: [TokenId; MAX_ROWS],
    grid: u32,
    ring_entries: u32,
    /// The last emitted token is a stop token.
    pub stop_hit: bool,
    /// The walk ended on a draft that was right but whose row was not live.
    pub live_cut: bool,
    pub rollback: Rollback,
}

impl Outcome {
    /// Tokens emitted: the accepted drafts and the bonus token.
    pub fn n_emit(&self) -> usize {
        self.n_emit as usize
    }

    /// Drafts accepted and committed: `n_emit − 1`.
    pub fn accepted(&self) -> usize {
        self.n_emit as usize - 1
    }

    /// The emitted tokens: `emitted()[i]` is the token of position `prev_position + 1 + i`.
    pub fn emitted(&self) -> &[TokenId] {
        &self.emitted[..self.n_emit as usize]
    }

    /// The accepted path: `path()[i]` is the row committed at depth `i`; `path()[0]` is row 0.
    pub fn path(&self) -> &[u8] {
        &self.path[..self.n_emit as usize]
    }

    /// The bonus token: sampled at the last accepted row, it is the last token emitted and row 0
    /// of the next step.
    pub fn bonus(&self) -> TokenId {
        self.emitted[self.n_emit as usize - 1]
    }

    /// The GDP states on the accepted path that fall on the checkpoint grid.
    pub fn checkpoints(&self) -> Checkpoints<'_> {
        let p = self.rollback.prev_position;
        let next = match self.grid as u64 {
            0 => u64::MAX,
            g => (p / g + 1) * g,
        };
        Checkpoints { out: self, next }
    }
}

/// Iterator of [`Outcome::checkpoints`].
#[derive(Debug, Clone)]
pub struct Checkpoints<'a> {
    out: &'a Outcome,
    next: u64,
}

impl Iterator for Checkpoints<'_> {
    type Item = Checkpoint;
    fn next(&mut self) -> Option<Checkpoint> {
        let o = self.out;
        let p = o.rollback.prev_position;
        // A state covering `P` tokens was written by the path row of position `P − 1`.
        if self.next == u64::MAX || self.next > p + o.n_emit as u64 {
            return None;
        }
        let position = self.next;
        let row = o.path[(position - 1 - p) as usize];
        self.next += o.grid as u64;
        Some(Checkpoint { position, row, ring_entry: ring_entry(o.rollback.prev_ring_base, row as usize, o.ring_entries) })
    }
}

/// The verifier and its scratch.
#[derive(Debug, Clone)]
pub struct Verifier {
    /// Candidates of the row at hand, without the masked ones. Once a distribution is asked for: the ones
    /// `min_p` keeps, sorted by decreasing logit.
    c: Vec<(TokenId, f32)>,
    /// Their weights relative to the best candidate ([`weight`]), before `top_k` and `top_p`. Under the
    /// rejection rule, once those that are kept are in `r`, what the drafter declares for them.
    p: Vec<f64>,
    /// The residual over the kept candidates.
    r: Vec<f64>,
    /// The declared draft distribution as it is listed, and the places in that list by increasing token id.
    d: Vec<f64>,
    by_id: Vec<u32>,
    cap: usize,
}

impl Verifier {
    /// A verifier for rows of up to `max_candidates` candidates (the vocabulary size for dense
    /// rows) and declared distributions of up to as many tokens.
    pub fn new(max_candidates: usize) -> Self {
        let n = max_candidates.max(1);
        Verifier {
            c: Vec::with_capacity(n),
            p: Vec::with_capacity(n),
            r: Vec::with_capacity(n),
            d: Vec::with_capacity(n),
            by_id: Vec::with_capacity(n),
            cap: n,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.cap * (8 + 3 * 8 + 4)
    }

    /// The token the trunk emits after a row: `sample_rows` of K14 for one row. `position` is
    /// the position of the sampled token.
    pub fn sample_row(&mut self, row: Row<'_>, params: &SamplingParams, position: Position) -> Result<TokenId, SpecError> {
        params.validate()?;
        self.load(row)?;
        Ok(self.sample_loaded(params, position))
    }

    /// `sample_rows` of K14 for a draft tree: `out[r]` is the token sampled at live row `r`, for
    /// the position `position + depth(r) + 1`. Entries of rows that are not live are left alone.
    pub fn sample_rows<T: TargetRows + ?Sized>(
        &mut self,
        tree: &DraftTree,
        rows: &T,
        params: &SamplingParams,
        position: Position,
        live: u64,
        out: &mut [TokenId],
    ) -> Result<(), SpecError> {
        params.validate()?;
        if rows.rows() < tree.rows() {
            return Err(SpecError::Rows("fewer rows than the draft tree has"));
        }
        if out.len() < tree.rows() {
            return Err(SpecError::Capacity("no room for a token of every row"));
        }
        room_behind(position, 0)?;
        let live = tree.close_live(live | 1);
        for (r, y) in out.iter_mut().enumerate().take(tree.rows()) {
            if live >> r & 1 == 1 {
                self.load(rows.row(r))?;
                *y = self.sample_loaded(params, position + tree.depth(r) as u64 + 1);
            }
        }
        Ok(())
    }

    /// `verify_commit` of K14 for a draft tree, from the token sampled at every live row
    /// ([`Verifier::sample_rows`], or a device that samples all rows in one launch). Equality
    /// rule only: the rejection rule needs the distributions, not their samples.
    pub fn commit(tree: &DraftTree, sampled: &[TokenId], input: &VerifyInput<'_>) -> Result<Outcome, SpecError> {
        if !matches!(input.rule, Rule::Equality) {
            return Err(SpecError::Config("the rejection rule verifies from the rows, not from their samples"));
        }
        if sampled.len() < tree.rows() {
            return Err(SpecError::Rows("fewer samples than the draft tree has rows"));
        }
        check(tree, input)?;
        walk(tree, input, |row, _| Ok((sampled[row], tree.child_with_token(row, sampled[row]))))
    }

    /// Verifies a draft tree against the trunk's rows, sampling only along the accepted path.
    pub fn verify<T: TargetRows + ?Sized>(&mut self, tree: &DraftTree, rows: &T, input: &VerifyInput<'_>) -> Result<Outcome, SpecError> {
        if rows.rows() < tree.rows() {
            return Err(SpecError::Rows("fewer rows than the draft tree has"));
        }
        check(tree, input)?;
        let params = &input.params;
        walk(tree, input, |row, position| {
            self.load(rows.row(row))?;
            match input.rule {
                Rule::Residual(dists) if params.temperature != 0.0 && tree.children(row).next().is_some() => {
                    self.reject_children(tree, row, dists, params, position)
                }
                _ => {
                    let y = self.sample_loaded(params, position);
                    Ok((y, tree.child_with_token(row, y)))
                }
            }
        })
    }

    /// The distribution the sampler draws from at a row: the kept candidates in order of
    /// decreasing probability. Returns how many were written.
    pub fn kept_distribution(&mut self, row: Row<'_>, params: &SamplingParams, ids: &mut [TokenId], probs: &mut [f64]) -> Result<usize, SpecError> {
        params.validate()?;
        self.load(row)?;
        if params.temperature == 0.0 {
            if ids.is_empty() || probs.is_empty() {
                return Err(SpecError::Capacity("no room for the kept candidates"));
            }
            (ids[0], probs[0]) = (self.argmax(), 1.0);
            return Ok(1);
        }
        let (keep, z2) = self.distribution(params);
        if ids.len() < keep || probs.len() < keep {
            return Err(SpecError::Capacity("no room for the kept candidates"));
        }
        for i in 0..keep {
            (ids[i], probs[i]) = (self.c[i].0, self.p[i] / z2);
        }
        Ok(keep)
    }

    /// A drafter's half of the coupled rule under a sampler that truncates: [`gumbel_top_k`] over
    /// the candidates `min_p`, `top_k` and `top_p` keep of the drafter's own row, each with its
    /// probability among those. Given the trunk's row, the first is the token [`Draw::GumbelMax`]
    /// samples there whatever the truncation, where `gumbel_top_k` ranks the whole row and can
    /// propose a token the sampler does not keep. Temperature 0: the largest logits, masked tokens not
    /// among them. A row that cannot be sampled from has no drafts, and is an error as it is there.
    pub fn coupled_drafts(&mut self, row: Row<'_>, params: &SamplingParams, position: Position, out: &mut [(TokenId, f32)]) -> Result<usize, SpecError> {
        params.validate()?;
        if params.temperature == 0.0 {
            // The masked ones come last.
            let n = out.len().min(self.unmasked(row)?);
            return Ok(gumbel_top_k(row, 0.0, params.seed, position, &mut out[..n]));
        }
        self.load(row)?;
        let (keep, z2) = self.distribution(params);
        let n = out.len().min(keep).min(MAX_ROWS);
        let mut keys = [f64::NEG_INFINITY; MAX_ROWS];
        let mut held = 0usize;
        for (c, &p) in self.c[..keep].iter().zip(&self.p) {
            let key = (c.1 / params.temperature) as f64 + gumbel(params.seed, position, c.0);
            // Insertion into the best `n` so far; of equal keys the more probable stays ahead, as
            // the sampler has it.
            let mut j = held;
            while j > 0 && key > keys[j - 1] {
                j -= 1;
            }
            if j < n {
                let end = held.min(n - 1);
                keys.copy_within(j..end, j + 1);
                out.copy_within(j..end, j + 1);
                (keys[j], out[j]) = (key, (c.0, (p / z2) as f32));
                held = (held + 1).min(n);
            }
        }
        Ok(held)
    }

    fn load(&mut self, row: Row<'_>) -> Result<(), SpecError> {
        self.c.clear();
        let unmasked = self.unmasked(row)?;
        match row {
            Row::Dense(logits) => self.c.extend(logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l))),
            Row::Sparse { ids, logits } => self.c.extend(ids.iter().copied().zip(logits.iter().copied())),
        }
        if unmasked < self.c.len() {
            self.c.retain(|c| c.1 > f32::NEG_INFINITY);
        }
        Ok(())
    }

    /// How many candidates of `row` are not masked. A row that cannot be sampled from is an error.
    fn unmasked(&self, row: Row<'_>) -> Result<usize, SpecError> {
        if row.is_empty() {
            return Err(SpecError::Rows("a row without candidates"));
        }
        if row.len() > self.cap {
            return Err(SpecError::Capacity("a row has more candidates than the verifier was built for"));
        }
        let logits = match row {
            Row::Dense(logits) => logits,
            Row::Sparse { ids, logits } if ids.len() == logits.len() => logits,
            Row::Sparse { .. } => return Err(SpecError::Rows("candidate ids and logits differ in number")),
        };
        // Counted to the end: a loop that can stop early looks at one logit at a time. Not a number is not less
        // than anything.
        if logits.iter().filter(|l| **l < f32::INFINITY).count() < logits.len() {
            return Err(SpecError::Rows("a logit is neither finite nor −∞"));
        }
        match logits.iter().filter(|l| **l > f32::NEG_INFINITY).count() {
            0 => Err(SpecError::Rows("every candidate of a row is masked")),
            n => Ok(n),
        }
    }

    /// The greedy pick of the loaded candidates: the largest logit, ties to the lower id.
    fn best(&self) -> (TokenId, f32) {
        let mut best = self.c[0];
        for &c in &self.c[1..] {
            if c.1 > best.1 || (c.1 == best.1 && c.0 < best.0) {
                best = c;
            }
        }
        best
    }

    fn argmax(&self) -> TokenId {
        self.best().0
    }

    /// What `min_p`, `top_k` and `top_p` keep of the loaded candidates, with the arithmetic and
    /// its order of `sparkplug_core::sampler::{kept_candidates, draw}`: `min_p` keeps the
    /// candidates whose [`weight`] is at least `min_p` (the best one's is 1), which are sorted by
    /// decreasing logit (ties to the lower id) with their weights in `p`; then `top_k` keeps the
    /// first k, and `top_p` the shortest prefix whose share of the weight still kept reaches
    /// `top_p`. A candidate without a weight, masked or too far behind the best one, is never drawn
    /// there and not kept here. Where the best logit over the temperature overflows there are no weights,
    /// and the best candidate is all that is kept, as `RowSampler` there has it. Returns how many
    /// candidates are kept and their total weight.
    fn distribution(&mut self, params: &SamplingParams) -> (usize, f64) {
        let t = params.temperature;
        let best = self.best();
        let m = best.1 / t;
        if !m.is_finite() {
            self.c.clear();
            self.c.push(best);
            self.p.clear();
            self.p.push(1.0);
            return (1, 1.0);
        }
        if params.min_p > 0.0 {
            let min_p = params.min_p as f64;
            self.c.retain(|&(_, l)| weight(l, t, m) >= min_p);
        }
        // A total order, so the kept list is the same whatever order the candidates came in.
        self.c.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
        self.p.clear();
        self.p.extend(self.c.iter().map(|&(_, l)| weight(l, t, m)));
        let mut keep = self.p.partition_point(|&w| w > 0.0);
        if params.top_k > 0 {
            keep = keep.min(params.top_k as usize);
        }
        if params.top_p < 1.0 {
            let bound = params.top_p as f64 * total(&self.p[..keep]);
            let (mut cum, mut n) = (0.0f64, 0usize);
            for &v in &self.p[..keep] {
                n += 1;
                cum += v;
                if cum >= bound {
                    break;
                }
            }
            keep = n.max(1);
        }
        (keep, total(&self.p[..keep]))
    }

    fn sample_loaded(&mut self, params: &SamplingParams, position: Position) -> TokenId {
        if params.temperature == 0.0 {
            return self.argmax();
        }
        let (keep, z2) = self.distribution(params);
        match params.draw {
            Draw::InverseCdf => {
                let u = uniform_at(params.seed, position) as f64 * z2;
                let (mut cum, mut pick) = (0.0f64, keep - 1);
                for (i, &v) in self.p[..keep].iter().enumerate() {
                    cum += v;
                    if u < cum {
                        pick = i;
                        break;
                    }
                }
                self.c[pick].0
            }
            Draw::GumbelMax => {
                let (mut best, mut pick) = (f64::NEG_INFINITY, 0usize);
                for (i, c) in self.c[..keep].iter().enumerate() {
                    let key = (c.1 / params.temperature) as f64 + gumbel(params.seed, position, c.0);
                    if key > best {
                        (best, pick) = (key, i);
                    }
                }
                self.c[pick].0
            }
        }
    }

    /// The rejection rule at one row: the token emitted after it and the child it accepts.
    fn reject_children(
        &mut self,
        tree: &DraftTree,
        row: usize,
        dists: &dyn DraftDists,
        params: &SamplingParams,
        position: Position,
    ) -> Result<(TokenId, Option<usize>), SpecError> {
        let (keep, z2) = self.distribution(params);
        self.r.clear();
        self.r.extend(self.p[..keep].iter().map(|&v| v / z2));
        let declared = dists.dist(row);
        let deterministic = if declared.is_some() { dists.deterministic(row) } else { usize::MAX };
        let (ids, weights) = declared.unwrap_or_default();
        self.d.clear();
        self.by_id.clear();
        if declared.is_some() {
            if ids.len() != weights.len() {
                return Err(SpecError::Draft("draft ids and weights differ in number"));
            }
            if ids.len() > self.cap {
                return Err(SpecError::Capacity("a declared distribution has more tokens than the verifier was built for"));
            }
            if !weights.iter().all(|w| *w >= 0.0 && w.is_finite()) {
                return Err(SpecError::Draft("a draft weight is negative or not finite"));
            }
            self.d.extend(weights.iter().map(|&w| w as f64));
            let all = total(&self.d);
            if all <= 0.0 {
                return Err(SpecError::Draft("a declared distribution has no mass"));
            }
            for v in &mut self.d {
                *v /= all;
            }
            // Both sides can be a whole vocabulary: the kept candidates are looked up in the declared tokens,
            // and not every one compared with every other.
            self.by_id.extend(0..ids.len() as u32);
            self.by_id.sort_unstable_by_key(|&j| ids[j as usize]);
            for (q, c) in self.p.iter_mut().zip(&self.c[..keep]) {
                *q = places(&self.by_id, ids, c.0).iter().map(|&j| self.d[j as usize]).sum();
            }
        }
        for (rank, child) in tree.children(row).enumerate() {
            let token = tree.token(child);
            let at = self.c[..keep].iter().position(|c| c.0 == token);
            let target = at.map_or(0.0, |i| self.r[i]);
            let u = uniform53(params.seed, position, STREAM_ACCEPT, rank as u32);
            let in_draft = places(&self.by_id, ids, token);
            let sampled = rank >= deterministic;
            let accept = if sampled {
                let q: f64 = in_draft.iter().map(|&j| self.d[j as usize]).sum();
                if q <= 0.0 {
                    return Err(SpecError::Draft("a sampled child has no probability under its declared distribution"));
                }
                target >= q || u < target / q
            } else {
                u < target
            };
            if accept {
                return Ok((token, Some(child)));
            }
            // Rejected: what is left of the target once the proposal has had its share.
            if sampled {
                for (r, &q) in self.r.iter_mut().zip(&self.p) {
                    *r = (*r - q).max(0.0);
                }
            } else if let Some(i) = at {
                self.r[i] = 0.0;
            }
            let left = total(&self.r);
            if left <= 0.0 {
                // Only rounding leads here: a rejection means the target had mass elsewhere. The child is
                // emitted after all, or the best candidate where the target has nothing for the child.
                return Ok(if target > 0.0 { (token, Some(child)) } else { (self.c[0].0, None) });
            }
            for v in &mut self.r {
                *v /= left;
            }
            // The token leaves the draft distribution: later children are drawn without it.
            if !in_draft.is_empty() {
                for &j in in_draft {
                    self.d[j as usize] = 0.0;
                }
                if let Some(i) = at {
                    self.p[i] = 0.0;
                }
                let left = total(&self.d);
                if left > 0.0 {
                    for v in self.d.iter_mut().chain(&mut self.p[..keep]) {
                        *v /= left;
                    }
                }
            }
        }
        // Every child was rejected: the bonus token comes from the residual.
        let u = uniform53(params.seed, position, STREAM_RESIDUAL, 0);
        let (mut cum, mut pick) = (0.0f64, 0usize);
        for (i, &v) in self.r.iter().enumerate() {
            if v > 0.0 {
                pick = i;
                cum += v;
                if u < cum {
                    break;
                }
            }
        }
        Ok((self.c[pick].0, None))
    }
}

/// The places of `token` in `ids`, whose places by increasing id are `by_id`: one, or none, or as many as
/// the token is listed times.
fn places<'a>(by_id: &'a [u32], ids: &[TokenId], token: TokenId) -> &'a [u32] {
    let from = &by_id[by_id.partition_point(|&j| ids[j as usize] < token)..];
    &from[..from.iter().take_while(|&&j| ids[j as usize] == token).count()]
}

fn check(tree: &DraftTree, input: &VerifyInput<'_>) -> Result<(), SpecError> {
    input.params.validate()?;
    if input.max_emit == 0 {
        return Err(SpecError::Config("a step emits at least one token"));
    }
    let s = &input.state;
    if (s.ring_entries as usize) < tree.rows() + 1 {
        return Err(SpecError::Ring("the state ring needs one entry per row and one for the base"));
    }
    if s.ring_base >= s.ring_entries {
        return Err(SpecError::Ring("the ring base is outside the ring"));
    }
    room_behind(s.position, s.checkpoint_grid)
}

/// Every token of the largest window has a position behind that of row 0, and so has the checkpoint after them.
fn room_behind(position: Position, checkpoint_grid: u32) -> Result<(), SpecError> {
    match position.checked_add(MAX_ROWS as u64 + u64::from(checkpoint_grid)) {
        Some(_) => Ok(()),
        None => Err(SpecError::Capacity("no positions are left for the tokens of a window")),
    }
}

/// The entry of a state ring of `entries` that row `row` of a step writes when `base` holds the state
/// before it. In 64 bits, where the sum has room for any ring.
fn ring_entry(base: u32, row: usize, entries: u32) -> u32 {
    ((base as u64 + 1 + row as u64) % entries as u64) as u32
}

/// The walk every rule shares. `step(row, position)` returns the token emitted after `row` (the
/// token of `position`) and the child of `row` that was accepted for it, if any.
fn walk(
    tree: &DraftTree,
    input: &VerifyInput<'_>,
    mut step: impl FnMut(usize, Position) -> Result<(TokenId, Option<usize>), SpecError>,
) -> Result<Outcome, SpecError> {
    let s = input.state;
    let live = tree.close_live(input.live | 1);
    let mut path = [0u8; MAX_ROWS];
    let mut emitted: [TokenId; MAX_ROWS] = [0; MAX_ROWS];
    let (mut row, mut depth) = (0usize, 0usize);
    let (mut stop_hit, mut live_cut) = (false, false);
    loop {
        let (token, child) = step(row, s.position + depth as u64 + 1)?;
        emitted[depth] = token;
        if input.stop_ids.contains(&token) {
            stop_hit = true;
            break;
        }
        if depth + 1 >= input.max_emit {
            break;
        }
        match child {
            Some(c) if live >> c & 1 == 1 => {
                depth += 1;
                path[depth] = c as u8;
                row = c;
            }
            Some(_) => {
                live_cut = true;
                break;
            }
            None => break,
        }
    }
    let n_emit = depth + 1;
    let mut moves = [KvMove::default(); MAX_ROWS];
    let mut n_moves = 0usize;
    for (i, &a) in path.iter().enumerate().take(n_emit).skip(1) {
        if a as usize != i {
            moves[n_moves] = KvMove { src: a, dst: i as u8 };
            n_moves += 1;
        }
    }
    let rollback = Rollback {
        position: s.position + n_emit as u64,
        context_len: s.position + n_emit as u64,
        ring_base: ring_entry(s.ring_base, row, s.ring_entries),
        commit_row: row as u8,
        prev_position: s.position,
        prev_ring_base: s.ring_base,
        n_moves: n_moves as u8,
        moves,
    };
    Ok(Outcome { n_emit: n_emit as u8, path, emitted, grid: s.checkpoint_grid, ring_entries: s.ring_entries, stop_hit, live_cut, rollback })
}

/// A drafter's half of the coupled rule: the `out.len()` candidates with the largest
/// `logit ÷ temperature + g(seed, position, token)`, largest first, each with its probability
/// under `softmax(logit ÷ temperature)`. Returns how many were written.
///
/// The first is a draw from that distribution and the first `n` are a draw without replacement
/// (the Gumbel-top-k trick). `position` is the position of the drafted token. With the same seed
/// and [`Draw::GumbelMax`] the verifier perturbs the trunk's logits with the same noise, so where
/// the drafter's distribution equals the trunk's the first candidate is the trunk's sample.
/// Temperature 0, or one so small that logits overflow: the largest logits, with their probabilities
/// at temperature 1.
///
/// The whole row is ranked: masked tokens come last, with probability 0. A sampler with `min_p`,
/// `top_k` or `top_p` draws among the candidates it keeps, and a draft outside them is never accepted:
/// [`Verifier::coupled_drafts`] ranks only what the truncation keeps of the drafter's row, and refuses a
/// row that is broken. Here a logit that is no number or `+∞` is left out, and a row with nothing but such
/// and masked ones has no drafts.
pub fn gumbel_top_k(row: Row<'_>, temperature: f32, seed: u64, position: Position, out: &mut [(TokenId, f32)]) -> usize {
    match row {
        Row::Dense(logits) => perturbed_top_k(logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l)), temperature, seed, position, out),
        Row::Sparse { ids, logits } => perturbed_top_k(ids.iter().copied().zip(logits.iter().copied()), temperature, seed, position, out),
    }
}

/// [`gumbel_top_k`] over the candidates of a row, compiled for each kind of row: whole vocabularies are ranked.
fn perturbed_top_k(row: impl Iterator<Item = (TokenId, f32)> + Clone, temperature: f32, seed: u64, position: Position, out: &mut [(TokenId, f32)]) -> usize {
    let n = out.len().min(MAX_ROWS);
    // What is no logit does not count, and not a number is not less than anything. Masked and not skipped here,
    // because a pass without a branch is many times faster.
    let top = row.clone().map(|c| if c.1 < f32::INFINITY { c.1 } else { f32::NEG_INFINITY }).fold(f32::NEG_INFINITY, f32::max);
    if n == 0 || top == f32::NEG_INFINITY {
        return 0;
    }
    let candidates = row.filter(|c| c.1 < f32::INFINITY);
    // Over the largest number all logits are as good as the same, and a masked one is still −∞.
    let temperature = if temperature == f32::INFINITY { f32::MAX } else { temperature };
    // A temperature so small that logits overflow leaves the sampler nothing but the best one, as 0 does.
    let temperature = if (top / temperature).is_finite() { temperature } else { 0.0 };
    let scale = if temperature > 0.0 { temperature } else { 1.0 };
    let mut keys = [f64::NEG_INFINITY; MAX_ROWS];
    let mut picks: [(TokenId, f32); MAX_ROWS] = [(0, 0.0); MAX_ROWS];
    let mut held = 0usize;
    for (id, logit) in candidates.clone() {
        let key = if temperature > 0.0 { (logit / scale) as f64 + gumbel(seed, position, id) } else { logit as f64 };
        // Insertion into the best `n` so far; ties keep the lower token id first.
        let mut j = held;
        while j > 0 && (key > keys[j - 1] || (key == keys[j - 1] && id < picks[j - 1].0)) {
            j -= 1;
        }
        if j < n {
            let end = held.min(n - 1);
            keys.copy_within(j..end, j + 1);
            picks.copy_within(j..end, j + 1);
            (keys[j], picks[j]) = (key, (id, logit));
            held = (held + 1).min(n);
        }
    }
    let m = top / scale;
    let mut z = 0.0f64;
    for (_, logit) in candidates {
        z += ((logit / scale - m) as f64).exp();
    }
    for (o, &(id, logit)) in out.iter_mut().zip(&picks[..held]) {
        *o = (id, (((logit / scale - m) as f64).exp() / z) as f32);
    }
    held
}

/// A drafter's half of the rejection rule: draws `out.len()` children for one row, without
/// replacement, from the weights of `ids` restricted to tokens outside `exclude` (the row's
/// deterministic children). Returns how many were drawn, fewer when the distribution runs out of
/// tokens. `position` is the position of the children's token; the variates are those of
/// [`STREAM_DRAFT`], independent of the ones the verifier accepts with.
pub fn sample_children(ids: &[TokenId], weights: &[f32], exclude: &[TokenId], seed: u64, position: Position, out: &mut [TokenId]) -> usize {
    for drawn in 0..out.len() {
        let taken = &out[..drawn];
        // The weights still open to a draw, in order.
        let open = || ids.iter().zip(weights).filter(|(id, w)| **w > 0.0 && w.is_finite() && !exclude.contains(id) && !taken.contains(id));
        let total: f64 = open().map(|(_, &w)| w as f64).sum();
        if total <= 0.0 {
            return drawn;
        }
        let u = uniform53(seed, position, STREAM_DRAFT, drawn as u32) * total;
        let (mut cum, mut pick) = (0.0f64, 0);
        for (&id, &w) in open() {
            pick = id;
            cum += w as f64;
            if u < cum {
                break;
            }
        }
        out[drawn] = pick;
    }
    out.len()
}

/// The sum of `w`, front to back in double precision, as K14 adds the kept weights.
fn total(w: &[f64]) -> f64 {
    let mut z = 0.0f64;
    for &v in w {
        z += v;
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::Sources;

    const STATE: StepState = StepState { position: 100, ring_base: 2, ring_entries: 8, checkpoint_grid: 64 };

    fn input(params: SamplingParams) -> VerifyInput<'static> {
        VerifyInput { params, rule: Rule::Equality, stop_ids: &[], max_emit: MAX_ROWS, live: u64::MAX, state: STATE }
    }

    /// Dense rows over `vocab` tokens in which row `r` puts its largest logit on `argmax[r]`.
    fn rows_with_argmax(argmax: &[TokenId], vocab: usize) -> Vec<f32> {
        let mut data = vec![0.0f32; argmax.len() * vocab];
        for (r, &t) in argmax.iter().enumerate() {
            data[r * vocab + t as usize] = 5.0;
        }
        data
    }

    #[test]
    fn a_greedy_chain_commits_the_leading_matches_as_k14_does() {
        // Root 9, drafts 3 4 5. The trunk samples 3, 4, 7, 1: two drafts accepted, bonus 7.
        let tree = DraftTree::chain(9, &[3, 4, 5]).unwrap();
        let data = rows_with_argmax(&[3, 4, 7, 1], 10);
        let rows = DenseRows { data: &data, vocab: 10 };
        let mut v = Verifier::new(10);
        let out = v.verify(&tree, &rows, &input(SamplingParams::greedy())).unwrap();
        assert_eq!((out.n_emit(), out.accepted(), out.emitted(), out.path(), out.bonus()), (3, 2, &[3, 4, 7][..], &[0, 1, 2][..], 7));
        assert!(!out.stop_hit && !out.live_cut);
        let r = out.rollback;
        assert_eq!((r.position, r.context_len, r.commit_row, r.prev_position, r.prev_ring_base), (103, 103, 2, 100, 2));
        assert_eq!(r.ring_base, 5, "the entry row 2 wrote: (2 + 1 + 2) mod 8");
        assert!(r.moves().is_empty(), "a chain is already in place");
        // No draft: one token, the base moves to row 0's entry.
        let out = v.verify(&DraftTree::new(9), &rows, &input(SamplingParams::greedy())).unwrap();
        assert_eq!((out.emitted(), out.rollback.ring_base, out.rollback.position), (&[3][..], 3, 101));
    }

    #[test]
    fn a_tree_commits_the_branch_the_trunk_takes_and_moves_its_rows_down() {
        // Row:    0     1     2     3     4     5
        // Token:  9     3     4     8     6     2
        // Parent: -     0     1     0     3     4
        let tree = DraftTree::from_parents(9, &[3, 4, 8, 6, 2], &[0, 1, 0, 3, 4]).unwrap();
        // The trunk says 8 after the root, 6 after row 3, 2 after row 4, 5 after row 5.
        let data = rows_with_argmax(&[8, 0, 0, 6, 2, 5], 10);
        let rows = DenseRows { data: &data, vocab: 10 };
        let mut v = Verifier::new(10);
        let out = v.verify(&tree, &rows, &input(SamplingParams::greedy())).unwrap();
        assert_eq!((out.emitted(), out.path()), (&[8, 6, 2, 5][..], &[0, 3, 4, 5][..]));
        let r = out.rollback;
        assert_eq!(r.moves(), &[KvMove { src: 3, dst: 1 }, KvMove { src: 4, dst: 2 }, KvMove { src: 5, dst: 3 }]);
        assert_eq!((r.position, r.context_len, r.commit_row, r.ring_base), (104, 104, 5, (2 + 1 + 5) % 8));
        // From the samples of all rows, as a device would hand them over.
        let mut sampled = [0; 6];
        v.sample_rows(&tree, &rows, &SamplingParams::greedy(), 100, u64::MAX, &mut sampled).unwrap();
        assert_eq!(sampled, [8, 0, 0, 6, 2, 5]);
        assert_eq!(Verifier::commit(&tree, &sampled, &input(SamplingParams::greedy())).unwrap(), out);
    }

    #[test]
    fn stop_tokens_the_budget_and_dead_rows_end_the_walk() {
        let tree = DraftTree::chain(9, &[3, 4, 5]).unwrap();
        let data = rows_with_argmax(&[3, 4, 5, 1], 10);
        let rows = DenseRows { data: &data, vocab: 10 };
        let mut v = Verifier::new(10);
        let all = v.verify(&tree, &rows, &input(SamplingParams::greedy())).unwrap();
        assert_eq!(all.emitted(), &[3, 4, 5, 1]);
        // A stop token is emitted and nothing after it.
        let stop = v.verify(&tree, &rows, &VerifyInput { stop_ids: &[4, 77], ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!((stop.emitted(), stop.stop_hit, stop.rollback.commit_row, stop.rollback.position), (&[3, 4][..], true, 1, 102));
        // A budget of two tokens.
        let cap = v.verify(&tree, &rows, &VerifyInput { max_emit: 2, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!((cap.emitted(), cap.stop_hit, cap.rollback.commit_row), (&[3, 4][..], false, 1));
        // Row 2 was not computed: its token is still emitted, as the bonus; row 3 is below it.
        let cut = v.verify(&tree, &rows, &VerifyInput { live: 0b1011, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!((cut.emitted(), cut.live_cut, cut.rollback.commit_row, cut.rollback.ring_base), (&[3, 4][..], true, 1, 4));
        // Row 0 is live whatever the mask says.
        let none = v.verify(&tree, &rows, &VerifyInput { live: 0, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!((none.emitted(), none.live_cut), (&[3][..], true));
    }

    #[test]
    fn checkpoints_fall_on_the_grid_of_the_accepted_path() {
        // Six tokens from position 61: positions 62..=67 are emitted, so the state covering 64
        // tokens is the one written by the path row of position 63.
        let tree = DraftTree::from_parents(9, &[1, 2, 3, 4, 5, 6], &[0, 0, 2, 3, 4, 5]).unwrap();
        let data = rows_with_argmax(&[2, 0, 3, 4, 5, 6, 7], 10);
        let rows = DenseRows { data: &data, vocab: 10 };
        let state = StepState { position: 61, ring_base: 6, ring_entries: 8, checkpoint_grid: 64 };
        let mut v = Verifier::new(10);
        let out = v.verify(&tree, &rows, &VerifyInput { state, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!(out.path(), &[0, 2, 3, 4, 5, 6]);
        let cps: Vec<Checkpoint> = out.checkpoints().collect();
        assert_eq!(cps, [Checkpoint { position: 64, row: 3, ring_entry: (6 + 1 + 3) % 8 }]);
        // A finer grid has several; none without a grid; none when the step stays inside a cell.
        let fine = v.verify(&tree, &rows, &VerifyInput { state: StepState { checkpoint_grid: 2, ..state }, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!(fine.checkpoints().map(|c| (c.position, c.row)).collect::<Vec<_>>(), [(62, 0), (64, 3), (66, 5)]);
        let off = v.verify(&tree, &rows, &VerifyInput { state: StepState { checkpoint_grid: 0, ..state }, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!(off.checkpoints().count(), 0);
        let inside = v.verify(&tree, &rows, &VerifyInput { state: StepState { position: 64, ..state }, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!((inside.n_emit(), inside.checkpoints().count()), (6, 0));
        let edge = v.verify(&tree, &rows, &VerifyInput { state: StepState { position: 63, ..state }, max_emit: 1, ..input(SamplingParams::greedy()) }).unwrap();
        assert_eq!(edge.checkpoints().collect::<Vec<_>>(), [Checkpoint { position: 64, row: 0, ring_entry: 7 }]);
    }

    #[test]
    fn what_cannot_be_verified_is_refused() {
        let tree = DraftTree::chain(9, &[3, 4]).unwrap();
        let data = rows_with_argmax(&[3, 4, 1], 10);
        let rows = DenseRows { data: &data, vocab: 10 };
        let mut v = Verifier::new(10);
        let ok = input(SamplingParams::greedy());
        assert!(matches!(v.verify(&tree, &DenseRows { data: &data[..20], vocab: 10 }, &ok), Err(SpecError::Rows(_))));
        assert!(matches!(v.verify(&tree, &rows, &VerifyInput { max_emit: 0, ..ok }), Err(SpecError::Config(_))));
        assert!(matches!(v.verify(&tree, &rows, &VerifyInput { state: StepState { ring_entries: 3, ..STATE }, ..ok }), Err(SpecError::Ring(_))));
        assert!(matches!(v.verify(&tree, &rows, &VerifyInput { state: StepState { ring_base: 8, ..STATE }, ..ok }), Err(SpecError::Ring(_))));
        assert!(matches!(v.verify(&tree, &rows, &input(SamplingParams { top_p: 0.0, ..SamplingParams::greedy() })), Err(SpecError::Config(_))));
        assert!(matches!(Verifier::new(4).verify(&tree, &rows, &ok), Err(SpecError::Capacity(_))));
        let mut bad = data.clone();
        bad[3] = f32::NAN;
        assert!(matches!(v.verify(&tree, &DenseRows { data: &bad, vocab: 10 }, &ok), Err(SpecError::Rows(_))));
        let masked = vec![f32::NEG_INFINITY; 30];
        assert!(matches!(v.verify(&tree, &DenseRows { data: &masked, vocab: 10 }, &ok), Err(SpecError::Rows(_))));
        // The rejection rule cannot run from samples, and refuses a child its drafter never declared.
        struct Declared;
        impl DraftDists for Declared {
            fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
                Some((&[1, 2], &[0.5, 0.5]))
            }
        }
        let residual = VerifyInput { params: SamplingParams::sampled(1.0, 1), rule: Rule::Residual(&Declared), ..ok };
        assert!(matches!(Verifier::commit(&tree, &[3, 4, 1], &residual), Err(SpecError::Config(_))));
        assert!(matches!(v.verify(&tree, &rows, &residual), Err(SpecError::Draft(_))));
    }

    #[test]
    fn sparse_rows_sample_as_dense_rows_over_the_same_candidates() {
        let mut rng = crate::rng::SplitMix64(7);
        let mut v = Verifier::new(64);
        for trial in 0..200u64 {
            let logits: Vec<f32> = (0..40).map(|_| (rng.normal() * 2.0) as f32).collect();
            let ids: Vec<TokenId> = (0..40).collect();
            let params = SamplingParams {
                temperature: 0.8,
                top_k: (trial % 3) as u32 * 7,
                top_p: 0.9,
                min_p: 0.01,
                seed: trial,
                draw: if trial % 2 == 0 { Draw::InverseCdf } else { Draw::GumbelMax },
            };
            let dense = v.sample_row(Row::Dense(&logits), &params, trial).unwrap();
            // The same candidates listed backwards: the order they come in does not matter.
            let (rid, rlog): (Vec<TokenId>, Vec<f32>) = ids.iter().rev().map(|&i| (i, logits[i as usize])).unzip();
            assert_eq!(v.sample_row(Row::Sparse { ids: &rid, logits: &rlog }, &params, trial).unwrap(), dense);
        }
        let counts = [2u32, 1];
        let rows = SparseRows { ids: &[5, 6, 0, 7, 0, 0], logits: &[0.0, 1.0, 0.0, 2.0, 0.0, 0.0], counts: &counts, stride: 3 };
        assert_eq!(rows.rows(), 2);
        let tree = DraftTree::chain(1, &[6]).unwrap();
        let out = v.verify(&tree, &rows, &input(SamplingParams::greedy())).unwrap();
        assert_eq!(out.emitted(), &[6, 7]);
    }

    #[test]
    fn the_coupled_drafter_proposes_the_sample_of_the_trunk_it_agrees_with() {
        let mut rng = crate::rng::SplitMix64(11);
        let mut v = Verifier::new(32);
        let mut agree = 0;
        for seed in 0..500u64 {
            let logits: Vec<f32> = (0..32).map(|_| (rng.normal() * 1.5) as f32).collect();
            let params = SamplingParams { draw: Draw::GumbelMax, ..SamplingParams::sampled(0.7, seed) };
            let y = v.sample_row(Row::Dense(&logits), &params, 40).unwrap();
            let mut top = [(0, 0.0); 4];
            assert_eq!(gumbel_top_k(Row::Dense(&logits), 0.7, seed, 40, &mut top), 4);
            assert_eq!(top[0].0, y, "same logits, same noise, same token");
            assert!(top.iter().all(|c| c.1 > 0.0 && c.1 <= 1.0) && top[1..].iter().all(|c| c.0 != y));
            // Another position is other noise.
            let mut other = [(0, 0.0); 1];
            gumbel_top_k(Row::Dense(&logits), 0.7, seed, 41, &mut other);
            agree += (other[0].0 == y) as u32;
        }
        assert!(agree < 250, "{agree} of 500 draws repeat at another position");
        // Temperature 0: the largest logits in order, ties to the lower id.
        let mut top = [(0, 0.0); 3];
        assert_eq!(gumbel_top_k(Row::Dense(&[1.0, 3.0, 3.0, 2.0]), 0.0, 5, 0, &mut top), 3);
        assert_eq!(top.map(|c| c.0), [1, 2, 3]);
        assert_eq!(gumbel_top_k(Row::Dense(&[1.0, 3.0]), 0.0, 5, 0, &mut top), 2);
    }

    #[test]
    fn coupled_drafts_follow_the_truncation_of_the_sampler() {
        let mut rng = crate::rng::SplitMix64(12);
        let mut v = Verifier::new(32);
        let plain = SamplingParams { draw: Draw::GumbelMax, ..SamplingParams::sampled(0.7, 0) };
        let truncations = [
            plain,
            SamplingParams { top_k: 2, ..plain },
            SamplingParams { top_p: 0.9, ..plain },
            SamplingParams { min_p: 0.05, ..plain },
            SamplingParams { top_k: 5, top_p: 0.8, min_p: 0.02, ..plain },
        ];
        let mut whole_row_misses = [0u32; 5];
        for seed in 0..400u64 {
            let logits: Vec<f32> = (0..32).map(|_| (rng.normal() * 1.5) as f32).collect();
            for (t, truncation) in truncations.iter().enumerate() {
                let params = SamplingParams { seed, ..*truncation };
                let y = v.sample_row(Row::Dense(&logits), &params, 40).unwrap();
                let (mut ids, mut probs) = ([0; 32], [0.0; 32]);
                let kept = v.kept_distribution(Row::Dense(&logits), &params, &mut ids, &mut probs).unwrap();
                let mut top = [(0, 0.0); 4];
                let n = v.coupled_drafts(Row::Dense(&logits), &params, 40, &mut top).unwrap();
                assert_eq!(n, kept.min(4));
                assert_eq!(top[0].0, y, "the trunk's own row: its sample, truncation {t}");
                for (i, c) in top[..n].iter().enumerate() {
                    let at = ids[..kept].iter().position(|&id| id == c.0).expect("a coupled draft is a kept candidate");
                    assert!((c.1 as f64 - probs[at]).abs() < 1e-6 && top[..i].iter().all(|o| o.0 != c.0));
                }
                // Ranked over the whole row, the first candidate can be one the sampler does not keep.
                let mut whole = [(0, 0.0); 1];
                gumbel_top_k(Row::Dense(&logits), 0.7, seed, 40, &mut whole);
                whole_row_misses[t] += (whole[0].0 != y) as u32;
            }
        }
        assert_eq!(whole_row_misses[0], 0, "without truncation the two agree");
        assert!(whole_row_misses[1..].iter().all(|&m| m > 0), "{whole_row_misses:?}");
        // Temperature 0: the largest logits, as `gumbel_top_k` gives them.
        let mut top = [(0, 0.0); 3];
        assert_eq!(v.coupled_drafts(Row::Dense(&[1.0, 3.0, 3.0, 2.0]), &SamplingParams::greedy(), 0, &mut top).unwrap(), 3);
        assert_eq!(top.map(|c| c.0), [1, 2, 3]);
        assert_eq!(v.coupled_drafts(Row::Dense(&[1.0, 2.0]), &plain, 0, &mut []).unwrap(), 0);
        assert!(v.coupled_drafts(Row::Dense(&[]), &plain, 0, &mut top).is_err());
    }

    /// Over such a temperature the logits are infinite and their weights not numbers, and a draw by those
    /// ends at the least likely token. The engine's sampler takes the best one.
    #[test]
    fn at_a_vanishing_temperature_the_best_token_is_left() {
        let masked = f32::NEG_INFINITY;
        let mut v = Verifier::new(4);
        for (logits, best) in [([-3.0f32, 9.0, 40.0, 7.0], 2), ([-3.0, -9.0, masked, -7.0], 0), ([1.0, 5.0, 5.0, masked], 1)] {
            let row = Row::Dense(&logits);
            for temperature in [1e-39f32, 1e-45] {
                for (top_k, top_p, min_p) in [(0, 1.0f32, 0.0f32), (3, 1.0, 0.0), (0, 0.9, 0.0), (0, 1.0, 0.05)] {
                    for draw in [Draw::InverseCdf, Draw::GumbelMax] {
                        let params = SamplingParams { temperature, top_k, top_p, min_p, seed: 5, draw };
                        assert_eq!(v.sample_row(row, &params, 6).unwrap(), best, "{logits:?}, {params:?}");
                        let (mut ids, mut probs, mut drafts) = ([9; 4], [9.0; 4], [(9, 9.0); 4]);
                        assert_eq!(v.kept_distribution(row, &params, &mut ids, &mut probs).unwrap(), 1);
                        assert_eq!(v.coupled_drafts(row, &params, 6, &mut drafts).unwrap(), 1);
                        assert_eq!((ids[0], probs[0], drafts[0]), (best, 1.0, (best, 1.0)));
                    }
                }
                // A drafter that ranks its whole row has the best token first, too: it ranks as at temperature 0.
                let (mut cold, mut greedy) = ([(9, 9.0); 4], [(9, 9.0); 4]);
                assert_eq!((gumbel_top_k(row, temperature, 5, 6, &mut cold), gumbel_top_k(row, 0.0, 5, 6, &mut greedy)), (4, 4));
                assert_eq!((cold, cold[0].0), (greedy, best));
            }
        }
    }

    /// The drafter gives the trunk's token all its weight but for a rounding error, and drafts another one:
    /// rejecting that takes all the target had. The draft is still not to be emitted.
    #[test]
    fn a_draft_the_target_has_nothing_for_is_not_emitted_when_the_residual_vanishes() {
        struct Declared([f32; 3]);
        impl DraftDists for Declared {
            fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
                Some((&[0, 1, 2], &self.0))
            }
        }
        let masked = f32::NEG_INFINITY;
        let mut v = Verifier::new(3);
        for (logits, top_k, weights, drafts) in [
            ([masked, 5.0, masked], 0, [0.0, 1.0, 1e-20], &[2][..]),
            // Dropped by a truncation.
            ([4.0, 5.0, 4.0], 1, [0.0, 1.0, 1e-20], &[2]),
            // The first draft, rejected, took the little the target had for the second.
            ([-90.0, 5.0, -90.0], 0, [1.0, 1e-18, 1e-36], &[0, 2]),
        ] {
            let tree = DraftTree::from_parents(9, drafts, &[0, 0][..drafts.len()]).unwrap();
            let data = [logits; 3].concat();
            let params = SamplingParams { top_k, ..SamplingParams::sampled(1.0, 1) };
            let declared = Declared(weights);
            let input = VerifyInput { rule: Rule::Residual(&declared), ..input(params) };
            let out = v.verify(&tree, &DenseRows { data: &data, vocab: 3 }, &input).unwrap();
            assert_eq!((out.emitted(), out.accepted()), (&[1][..], 0), "{logits:?}, top_k {top_k}");
        }
    }

    #[test]
    fn children_are_drawn_without_replacement_and_outside_the_excluded_tokens() {
        let ids = [10, 11, 12, 13];
        let weights = [0.4, 0.3, 0.2, 0.1];
        let mut first = [0u64; 4];
        for seed in 0..20_000u64 {
            let mut out = [0; 3];
            assert_eq!(sample_children(&ids, &weights, &[], seed, 7, &mut out), 3);
            assert!(out[0] != out[1] && out[0] != out[2] && out[1] != out[2]);
            first[(out[0] - 10) as usize] += 1;
        }
        let fit = crate::stats::fit(&first, &[0.4, 0.3, 0.2, 0.1], 5.0);
        assert!(fit.p > 1e-3, "{fit:?}");
        let mut out = [0; 4];
        assert_eq!(sample_children(&ids, &weights, &[10, 12], 3, 7, &mut out), 2, "two tokens are left to draw");
        assert!(out[..2].iter().all(|t| *t == 11 || *t == 13));
        assert_eq!(sample_children(&ids, &[0.0; 4], &[], 3, 7, &mut out), 0);
    }

    #[test]
    fn the_rejection_rule_is_greedy_equality_at_temperature_0() {
        struct Declared;
        impl DraftDists for Declared {
            fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
                Some((&[3, 4], &[0.9, 0.1]))
            }
        }
        let mut tree = DraftTree::new(9);
        tree.push(0, 3, 0.9, Sources::MTP).unwrap();
        tree.push(0, 4, 0.1, Sources::MTP).unwrap();
        let data = rows_with_argmax(&[4, 0, 6], 10);
        let rows = DenseRows { data: &data, vocab: 10 };
        let mut v = Verifier::new(10);
        let residual = v.verify(&tree, &rows, &VerifyInput { rule: Rule::Residual(&Declared), ..input(SamplingParams::greedy()) }).unwrap();
        let equality = v.verify(&tree, &rows, &input(SamplingParams::greedy())).unwrap();
        assert_eq!(residual, equality);
        assert_eq!((residual.emitted(), residual.path()), (&[4, 6][..], &[0, 2][..]));
    }

    /// A grammar leaves a few tokens of a vocabulary, and a cold sampler has no weight for those far behind the
    /// best. Neither is a candidate: the kept list has no room for them, and a draft of one is a row for nothing.
    #[test]
    fn a_candidate_without_a_weight_is_not_kept() {
        let masked = f32::NEG_INFINITY;
        let mut v = Verifier::new(6);
        // At temperature 1 `e^-800` is 0 in double precision, too.
        let logits = [masked, 2.0, masked, 1.0, -800.0, masked];
        let row = Row::Dense(&logits);
        for (top_k, top_p, min_p) in [(0, 1.0f32, 0.0f32), (5, 1.0, 0.0), (0, 1.0 - f32::EPSILON, 0.0), (0, 1.0, 1e-30)] {
            for draw in [Draw::InverseCdf, Draw::GumbelMax] {
                let params = SamplingParams { temperature: 1.0, top_k, top_p, min_p, seed: 5, draw };
                let (mut ids, mut probs, mut drafts) = ([9; 2], [9.0; 2], [(9, 9.0); 4]);
                assert_eq!(v.kept_distribution(row, &params, &mut ids, &mut probs), Ok(2), "{params:?}");
                assert_eq!(ids, [1, 3]);
                assert!((probs[0] - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-12 && (probs[0] + probs[1] - 1.0).abs() < 1e-12, "{probs:?}");
                assert_eq!(v.coupled_drafts(row, &params, 6, &mut drafts), Ok(2), "{params:?}");
                assert!(drafts[..2].iter().all(|&(id, p)| (id == 1 || id == 3) && p > 0.0) && drafts[2] == (9, 9.0), "{drafts:?}");
            }
        }
        // Nor at temperature 0, whose drafts are the largest logits.
        let mut drafts = [(9, 9.0); 6];
        assert_eq!(v.coupled_drafts(row, &SamplingParams::greedy(), 6, &mut drafts), Ok(3));
        assert_eq!(drafts.map(|d| d.0), [1, 3, 4, 9, 9, 9]);
    }

    /// The verifier refuses a row with a logit that is no number or `+∞`, and one that is masked whole. A
    /// drafter's row that is broken is refused where there is an error to return, at every temperature.
    #[test]
    fn a_broken_row_has_no_coupled_drafts() {
        let mut v = Verifier::new(4);
        for (logits, what) in [([0.0, f32::NAN, 1.0, 2.0], "NaN"), ([0.0, f32::INFINITY, 1.0, 2.0], "+∞"), ([f32::NEG_INFINITY; 4], "all masked")] {
            for temperature in [0.0, 1e-39, 0.7] {
                let (params, mut drafts) = (SamplingParams::sampled(temperature, 3), [(9, 9.0); 4]);
                assert!(matches!(v.sample_row(Row::Dense(&logits), &params, 6), Err(SpecError::Rows(_))), "{what}");
                assert!(matches!(v.coupled_drafts(Row::Dense(&logits), &params, 6, &mut drafts), Err(SpecError::Rows(_))), "{what} at {temperature}");
            }
        }
    }

    /// `gumbel_top_k` has no error to return: it leaves out what is no logit and says of all it proposes how
    /// probable it is among the rest.
    #[test]
    fn whatever_a_row_holds_its_perturbed_candidates_have_probabilities() {
        let masked = f32::NEG_INFINITY;
        let of = |logits: &[f32], temperature, position| {
            let mut out = [(9, 9.0); 5];
            let n = gumbel_top_k(Row::Dense(logits), temperature, 3, position, &mut out);
            out[..n].to_vec()
        };
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        for temperature in [0.0, 1e-39, 0.7, 1.0, f32::MAX, inf, nan, -1.0] {
            assert_eq!(of(&[masked; 4], temperature, 6), [], "nothing is left to propose at {temperature}");
            assert_eq!(of(&[nan, inf], temperature, 6), [], "nor of what is no logit");
            for position in 0..50 {
                // Broken candidates do not move the others.
                let sound = of(&[masked, 1.0, masked, 2.0, 0.5], temperature, position);
                assert_eq!(of(&[nan, 1.0, inf, 2.0, 0.5], temperature, position)[..], sound[..3], "at {temperature}");
                let ids: Vec<TokenId> = sound.iter().map(|d| d.0).collect();
                assert!(sound.len() == 5 && ids[..3].iter().all(|id| [1, 3, 4].contains(id)), "a masked token comes last at {temperature}: {sound:?}");
                assert!(sound[..3].iter().all(|d| d.1 > 0.0) && sound[3..].iter().all(|d| d.1 == 0.0), "at {temperature}: {sound:?}");
                assert!((sound.iter().map(|d| d.1).sum::<f32>() - 1.0).abs() < 1e-6, "at {temperature}: {sound:?}");
            }
        }
        // Nor is a candidate without an id, or without a logit, one to propose.
        for (ids, logits) in [(&[5, 6][..], &[0.0][..]), (&[5], &[0.0, 1.0])] {
            assert_eq!(gumbel_top_k(Row::Sparse { ids, logits }, 0.7, 3, 6, &mut [(9, 9.0); 5]), 1);
        }
        // Over an infinite temperature all logits are the same, and every token comes first as often.
        let mut first = [0u64; 5];
        (0..30_000).for_each(|position| first[of(&[masked, 1.0, masked, 2.0, 0.5], inf, position)[0].0 as usize] += 1);
        let fit = crate::stats::fit(&first, &[0.0, 1.0 / 3.0, 0.0, 1.0 / 3.0, 1.0 / 3.0], 5.0);
        assert!(fit.p > 1e-3, "{first:?}: {fit:?}");
    }

    /// More candidates than a row has room for would be those of the next row.
    #[test]
    fn a_row_never_reads_the_candidates_of_the_next_one() {
        let counts = [2u32, 4, 3];
        let rows = SparseRows { ids: &[5, 6, 0, 7, 8, 9, 1, 2, 3], logits: &[0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 9.0, 0.0, 0.0], counts: &counts, stride: 3 };
        assert_eq!([0, 1, 2].map(|r| rows.row(r).len()), [2, 0, 3]);
        let mut v = Verifier::new(8);
        assert!(matches!(v.verify(&DraftTree::chain(1, &[6]).unwrap(), &rows, &input(SamplingParams::greedy())), Err(SpecError::Rows(_))));
        // Nor does a list that ends early hold the rest of its last row, whichever of the two it is.
        for (ids, logits) in [(4, 4), (4, 6), (6, 4), (0, 6), (6, 2)] {
            let short = SparseRows { ids: &[5, 6, 0, 7, 8, 9][..ids], logits: &[0.0; 6][..logits], counts: &[3, 3], stride: 3 };
            assert_eq!([0, 1].map(|r| short.row(r).len()), [if ids.min(logits) < 3 { 0 } else { 3 }, 0], "{ids} ids, {logits} logits");
            assert_eq!(gumbel_top_k(short.row(1), 1.0, 0, 0, &mut [(0, 0.0); 3]), 0);
        }
        // Nor is there a row so far away that no index gets there.
        let far = SparseRows { counts: &[1; 3], stride: usize::MAX, ..rows };
        assert_eq!([0, 1, 2].map(|r| far.row(r).len()), [1, 0, 0]);
    }

    /// The entries of a ring as long as its index goes are still counted right.
    #[test]
    fn the_ring_wraps_at_any_size() {
        let tree = DraftTree::chain(9, &[3, 4, 5]).unwrap();
        let data = rows_with_argmax(&[3, 4, 5, 1], 10);
        let mut v = Verifier::new(10);
        for ring_entries in [5, 8, u32::MAX] {
            let state = StepState { position: 6, ring_base: ring_entries - 1, ring_entries, checkpoint_grid: 2 };
            let out = v.verify(&tree, &DenseRows { data: &data, vocab: 10 }, &VerifyInput { state, ..input(SamplingParams::greedy()) }).unwrap();
            assert_eq!((out.path(), out.rollback.ring_base), (&[0, 1, 2, 3][..], 3), "row r writes entry r of {ring_entries}");
            assert_eq!(out.checkpoints().map(|c| (c.position, c.ring_entry)).collect::<Vec<_>>(), [(8, 1), (10, 3)]);
        }
    }

    /// The position of a step is a number that a device writes. One so large that the tokens behind it have none is
    /// refused, whatever the step would have accepted.
    #[test]
    fn a_window_is_verified_as_long_as_there_are_positions() {
        let tree = DraftTree::chain(9, &[3, 4]).unwrap();
        let data = rows_with_argmax(&[3, 4, 1], 10);
        let (rows, greedy) = (DenseRows { data: &data, vocab: 10 }, SamplingParams::greedy());
        let none = SpecError::Capacity("no positions are left for the tokens of a window");
        let mut v = Verifier::new(10);
        let mut sampled = [0; 3];
        for checkpoint_grid in [0, 1, 64, u32::MAX] {
            let last = u64::MAX - MAX_ROWS as u64 - u64::from(checkpoint_grid);
            let at = |position| VerifyInput { state: StepState { position, checkpoint_grid, ..STATE }, ..input(greedy) };
            let out = v.verify(&tree, &rows, &at(last)).unwrap();
            assert_eq!((out.emitted(), out.rollback.position), (&[3, 4, 1][..], last + 3));
            assert!(out.checkpoints().all(|c| c.position > last && c.position <= last + 3 && c.position % u64::from(checkpoint_grid) == 0));
            for position in [last + 1, u64::MAX] {
                assert_eq!(v.verify(&tree, &rows, &at(position)), Err(none), "at {position}, every {checkpoint_grid}");
                assert_eq!(Verifier::commit(&tree, &[3, 4, 1], &at(position)), Err(none), "at {position}, every {checkpoint_grid}");
            }
        }
        let last = u64::MAX - MAX_ROWS as u64;
        assert_eq!((v.sample_rows(&tree, &rows, &greedy, last, u64::MAX, &mut sampled), sampled), (Ok(()), [3, 4, 1]));
        assert_eq!(v.sample_rows(&tree, &rows, &greedy, last + 1, u64::MAX, &mut sampled), Err(none));
        // It is the room for the tokens that is short here, and not the rows of the trunk.
        assert_eq!(v.sample_rows(&tree, &rows, &greedy, 100, u64::MAX, &mut sampled[..2]), Err(SpecError::Capacity("no room for a token of every row")));
    }
}

//! Stage 2 and the certificate: rescore the candidates exactly, prove that the token is the one
//! the full head would have given, or run the full head (docs/V2_SHORTLIST_QUANT.md §2.4 to §2.6).
//!
//! The screen gives every row an interval that holds its exact logit. The **candidates** are the
//! `M` rows with the highest upper bounds; `θ`, the highest upper bound left out, is above every
//! exact logit left out. After the rescore the candidates have their exact logits, bit for bit
//! those of the full pass. A candidate above `θ` is **safe**: no row left out can be ranked before
//! it, so the safe candidates are the first entries of the order the reference sampler sorts the
//! whole vocabulary into.
//!
//! - Temperature 0: one safe candidate proves the argmax ([`Proof::Top1`]).
//! - Temperature above 0: the sampler's decisions depend on the rows left out only through the
//!   weight `top_p` is measured against, the weight `min_p` and `top_k` keep (K14 as main has it
//!   since 5b86c77). Where neither cuts it is the normalizer `z`, the sum of the weights of the
//!   vocabulary, and the intervals bound it, together with the joint radius of the screen if it has
//!   one ([`crate::tail`]); where their cut lies among the safe candidates the rows left out do not
//!   enter at all. The kept count and the drawn index are monotone in that weight, so evaluating
//!   both ends of its bound brackets them.
//!   If the kept count is one number and lies in the safe prefix, the nucleus itself is proven
//!   ([`Proof::Set`]); if only the drawn token is the same at both ends, that token is proven for
//!   this seed and position ([`Proof::Draw`]).
//!
//! What `M` is does not matter to the proof, only to its price. There are two ways to choose it:
//!
//! - The **ladder**: fixed counts, one after the other until one certifies.
//! - A **probe** in front of it ([`TwoStageHead::with_probe`]), the shape of K13 with a proof for its margin.
//!   The rows with the best scores are rescored before all others, and the best exact logit among them
//!   is a threshold: the rows whose upper bounds reach it are those the argmax needs. A sampler that needs
//!   more goes on up the ladder, but not beyond the rows its own `min_p` and `top_k` can keep. If even the
//!   rows for the argmax do not fit the last rung, the full pass runs at once.
//!
//! When nothing certifies, the full-vocabulary pass decides. Every path returns the token of
//! `sparkplug_core::sampler::sample_logits` on the exact logits: the certificate only decides how
//! many bytes that costs.
use std::borrow::Cow;

use sparkplug_core::ids::{Position, TokenId};
use sparkplug_core::numerics::uniform_at;
use sparkplug_core::sampler::{self, sample_logits};

use crate::fp::{widen, SLACK};
use crate::head::{ExactHead, TILE_ROWS};
use crate::screen::Screen;
use crate::tail::joint_weight;
use crate::ShortlistError;

/// What a step asks of the head: the arguments of the reference sampler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub position: Position,
}

impl Request {
    /// Temperature 0: the argmax, ties to the lower id.
    pub fn greedy() -> Self {
        Request { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0, position: 0 }
    }

    /// Sampling at `temperature` with a nucleus of `top_p`.
    pub fn nucleus(temperature: f32, top_p: f32, seed: u64, position: Position) -> Self {
        Request { temperature, top_k: 0, top_p, min_p: 0.0, seed, position }
    }

    /// The token the full head gives: the reference sampler on the exact logits of every row.
    pub fn reference(&self, logits: &[f32]) -> TokenId {
        sample_logits(logits, self.temperature, self.top_k, self.top_p, self.min_p, self.seed, self.position).token
    }

    fn check(&self) -> Result<(), ShortlistError> {
        let valid = self.temperature.is_finite() && self.temperature >= 0.0 && self.top_p > 0.0 && self.top_p <= 1.0 && (0.0..=1.0).contains(&self.min_p);
        if valid {
            Ok(())
        } else {
            Err(ShortlistError::Request(format!("{self:?}: temperature must be finite and ≥ 0, top_p in (0, 1], min_p in [0, 1]")))
        }
    }
}

/// What a certificate proves equal to the full head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proof {
    /// The argmax.
    Top1,
    /// The set of tokens the sampler keeps, and with it the token drawn from it for any seed.
    Set,
    /// The token drawn for this seed and position; the kept set is known only within bounds.
    Draw,
}

/// The outcome of one step of the two-stage head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    /// The token of the reference sampler on the exact logits, on every path.
    pub token: TokenId,
    /// Bounds of the reference log-probability of the token.
    pub logprob: (f32, f32),
    /// What the certificate proves; `None` when the full-vocabulary pass decided.
    pub proof: Option<Proof>,
    /// Bounds of the number of tokens the sampler keeps; `(1, 1)` at temperature 0.
    pub kept: (usize, usize),
    /// Candidates rescored, whether or not a certificate held.
    pub rescored: usize,
    /// 16-row tiles of the exact head the rescored candidates lie in.
    pub tiles: usize,
    /// Bound of every exact logit that was not rescored; `−∞` when all were.
    pub theta: f32,
    /// The best exact logit among the candidates.
    pub best: f32,
}

impl Decision {
    /// Whether the full-vocabulary pass ran.
    pub fn fallback(&self) -> bool {
        self.proof.is_none()
    }

    /// `best − θ`: positive proves the argmax.
    pub fn margin(&self) -> f32 {
        self.best - self.theta
    }
}

/// The screen's view of one final hidden vector: an interval per vocabulary row.
#[derive(Debug, Clone, PartialEq)]
pub struct Screened {
    /// The digest of the exact head the step was screened for.
    head: u64,
    h: Vec<f64>,
    score: Vec<f64>,
    radius: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
    /// Bound of the Euclidean norm of `S − score` over all rows; infinite when there is none.
    joint: f64,
    /// Every row: the first `ranked` by decreasing upper bound, ties to the lower id; the others are below them.
    order: Vec<u32>,
    ranked: usize,
    needed: usize,
}

impl Screened {
    /// Rows whose upper bound reaches the best lower bound. With that many candidates the argmax
    /// is proven whatever the rescore finds: it is the count a step can choose from the screen
    /// alone, without a ladder. About two radii of slack; see [`Screened::enough`] for one.
    pub fn needed(&self) -> usize {
        self.needed
    }

    /// Rows whose upper bound reaches `top`, the best exact logit of the vocabulary: with that
    /// many candidates the rescore proves the argmax, with fewer it cannot. Never more than
    /// [`Screened::needed`], because the best exact logit is at least the best lower bound; known
    /// only once the top row has been rescored, which is what a ladder or a probe is for.
    pub fn enough(&self, top: f32) -> usize {
        self.upper.iter().filter(|&&u| u as f32 >= top).count()
    }

    /// The screen score of a row.
    pub fn score(&self, row: usize) -> f64 {
        self.score[row]
    }

    /// The interval of a row: its exact logit, before the cast to `f32`, lies in it.
    pub fn interval(&self, row: usize) -> (f64, f64) {
        (self.lower[row], self.upper[row])
    }

    /// The rows in the order candidates are taken, as far as the ladder reaches.
    pub fn ranked(&self) -> &[u32] {
        &self.order[..self.ranked]
    }

    /// The joint radius of the step: the exact logits of all rows, before the cast to `f32`, are no
    /// further from their scores than this in the Euclidean norm. Infinite when the screen has none.
    pub fn joint_radius(&self) -> f64 {
        self.joint
    }

    /// The `n` rows with the best scores, ties to the lower id, and the others. A score that is not a
    /// number is worse than any.
    fn split_by_score(&self, n: usize) -> (Vec<u32>, Vec<u32>) {
        let score = |row: u32| Some(self.score[row as usize]).filter(|s| !s.is_nan()).unwrap_or(f64::NEG_INFINITY);
        let mut best: Vec<u32> = (0..self.score.len() as u32).collect();
        if n < best.len() {
            best.select_nth_unstable_by(n, |&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        }
        let others = best.split_off(n.min(best.len()));
        (best, others)
    }

    /// Bounds of what `rows` weigh together beside a best logit of `best`: every one of them within
    /// its interval, and all of them within the joint radius.
    fn weight_of(&self, rows: &[u32], best: f32, temperature: f32) -> (f64, f64) {
        let weight = |logit: f64| sampler::weight(logit as f32, temperature, best / temperature);
        let (low, high) =
            rows.iter().map(|&row| row as usize).fold((0.0, 0.0), |(low, high), row| (low + weight(self.lower[row]), high + weight(self.upper[row])));
        let errors = rows.iter().map(|&row| (self.score[row as usize], self.radius[row as usize]));
        joint_weight(errors, self.joint, best, temperature).map_or((low, high), |joint| (low.max(joint.0), high.min(joint.1)))
    }
}

/// A screen, the exact head behind it, and the candidate counts to try.
pub struct TwoStageHead<'a> {
    exact: &'a ExactHead,
    /// The digest of all of `exact`.
    digest: u64,
    screen: &'a dyn Screen,
    ladder: Vec<usize>,
    /// Rows rescored before the first rung, by score; 0 for none.
    probe: usize,
}

/// The reference sampler's order: logit descending, ties by id ascending.
fn reference_order(a: &(TokenId, f32), b: &(TokenId, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0))
}

struct Certified {
    index: usize,
    proof: Proof,
    kept: (usize, usize),
    logprob: (f32, f32),
}

/// The certificate. `sorted` holds the rescored candidates in reference order, the first `safe` of
/// them above `theta`; `left_out` are the rows of `screened` that were not rescored; every exact
/// logit outside the safe prefix is at most `theta`.
fn certify(sorted: &[(TokenId, f32)], safe: usize, theta: f32, screened: &Screened, left_out: &[u32], request: &Request) -> Option<Certified> {
    if safe == 0 {
        return None;
    }
    if request.temperature == 0.0 {
        return Some(Certified { index: 0, proof: Proof::Top1, kept: (1, 1), logprob: (0.0, 0.0) });
    }
    let vocab = sorted.len() + left_out.len();
    // The sampler's weights, computed as it computes them (`sampler::weight`, the bits K14 has).
    let top = sorted[0].1 / request.temperature;
    let weight = |logit: f32| sampler::weight(logit, request.temperature, top);
    let weights: Vec<f64> = sorted.iter().map(|c| weight(c.1)).collect();
    // The best logit weighs 1, unless its quotient by the temperature overflows: then no weight is a number.
    if weights[0] != 1.0 {
        return None;
    }
    // prefix[n]: weight of the best n candidates. In the safe prefix they are the first n entries of
    // the sampler's order; beyond it the first n entries weigh as much or more, for no n rows weigh
    // more than the n best of the vocabulary.
    let mut prefix = Vec::with_capacity(weights.len() + 1);
    prefix.push(0.0);
    for &w in &weights {
        prefix.push(prefix[prefix.len() - 1] + w);
    }
    let best_of = |n: usize| prefix[n.min(sorted.len())];
    // No entry outside the safe prefix weighs more than this.
    let beyond = weight(theta) * (1.0 + SLACK);

    // How many entries the sampler keeps, as a range: every cut is taken at its earliest and at its latest.
    let (mut keep_lo, mut keep_hi) = (vocab, vocab);
    if request.min_p > 0.0 {
        let floor = request.min_p as f64;
        // What reaches the floor is kept, wherever it stands in the order.
        let surely = weights.iter().take_while(|&&w| w >= floor * (1.0 + SLACK)).count();
        let maybe = weights[..safe].iter().take_while(|&&w| w >= floor * (1.0 - SLACK)).count();
        keep_lo = keep_lo.min(surely.max(1));
        // The cut is in the safe prefix, or right behind it when nothing beyond reaches the floor.
        if maybe < safe || beyond < floor * (1.0 - SLACK) {
            keep_hi = keep_hi.min(maybe.max(1));
        }
    }
    if request.top_k > 0 {
        keep_lo = keep_lo.min(request.top_k as usize);
        keep_hi = keep_hi.min(request.top_k as usize);
    }
    // The weight `min_p` and `top_k` keep, which `top_p` is measured against (`sampler::draw`): the
    // safe prefix up to the cut when the cut lies in it, so that the rows left out do not enter. When
    // it lies beyond, no more than the best candidates up to it and everything left out, nor than the
    // entries beyond the prefix can weigh one by one; when neither cuts, the normalizer z.
    let (w1_lo, w1_hi) = if keep_hi <= safe {
        (prefix[keep_lo], prefix[keep_hi])
    } else {
        let (tail_lo, tail_hi) = screened.weight_of(left_out, sorted[0].1, request.temperature);
        let least = best_of(keep_lo) + if keep_lo >= vocab { tail_lo } else { 0.0 };
        (least, (best_of(keep_hi) + tail_hi).min(prefix[safe] + (keep_hi - safe) as f64 * beyond))
    };
    let (w1_lo, w1_hi) = (w1_lo * (1.0 - SLACK), w1_hi * (1.0 + SLACK));
    let top_p = request.top_p as f64;
    if request.top_p < 1.0 {
        // The first count of at most `most` whose cumulative weight reaches the mass.
        let reached = |mass: f64, guard: f64, most: usize| (1..=most).find(|&n| prefix[n] * guard >= mass);
        // With the smallest weight the cut comes earliest, and beyond the safe prefix it takes one entry more at least.
        keep_lo = keep_lo.min(reached(top_p * w1_lo, 1.0 + SLACK, safe).unwrap_or(safe + 1));
        // With the largest it comes latest: no later than where the candidates alone reach it.
        keep_hi = keep_hi.min(reached(top_p * w1_hi, 1.0 - SLACK, sorted.len()).unwrap_or(vocab));
    }

    // The draw: the first entry whose cumulative weight exceeds u times the kept weight, which is
    // at least the share of the weight above that `top_p` asks for, all of it when it is 1.
    let u = uniform_at(request.seed, request.position) as f64;
    let kept_lo = best_of(keep_lo).max(top_p * w1_lo) * (1.0 - SLACK);
    let mut kept_hi = if keep_hi <= safe { prefix[keep_hi] } else { w1_hi.min(prefix[safe] + (keep_hi - safe) as f64 * beyond) };
    if keep_hi > safe && request.top_p < 1.0 {
        // A nucleus that ends beyond the safe prefix stops at the first entry that reaches top_p.
        kept_hi = kept_hi.min(prefix[safe].max(top_p * w1_hi + beyond));
    }
    kept_hi *= 1.0 + SLACK;
    let drawn = |kept: f64, guard: f64| (0..safe).find(|&i| u * kept < prefix[i + 1] * guard);
    let (first, last) = (drawn(kept_lo, 1.0 + SLACK)?, drawn(kept_hi, 1.0 - SLACK)?);
    if first != last {
        return None;
    }
    let proof = if keep_lo == keep_hi && keep_hi <= safe { Proof::Set } else { Proof::Draw };
    let logprob = ((weights[first] / kept_hi).ln() as f32, (weights[first] / kept_lo).ln().min(0.0) as f32);
    Some(Certified { index: first, proof, kept: (keep_lo, keep_hi), logprob })
}

/// Stage 2 of one step as far as it has come.
struct Rescored<'s> {
    screened: &'s Screened,
    /// Every row: first the candidates, then the rows left out by decreasing upper bound, as far as `ranked`.
    order: Cow<'s, [u32]>,
    ranked: usize,
    /// The candidates with their exact logits, in reference order.
    candidates: Vec<(TokenId, f32)>,
    /// Bound of every exact logit left out.
    theta: f32,
}

impl<'s> Rescored<'s> {
    /// Nothing is rescored yet. The `probe` rows with the best scores will be the first candidates, then
    /// the others by their upper bounds.
    fn new(screened: &'s Screened, probe: usize) -> Self {
        let (mut order, mut ranked) = (Cow::Borrowed(&screened.order[..]), screened.ranked);
        if probe > 0 {
            let (mut first, _) = screened.split_by_score(probe);
            let mut probed = vec![false; order.len()];
            first.iter().for_each(|&row| probed[row as usize] = true);
            let other = |row: &u32| !probed[*row as usize];
            ranked = first.len() + screened.ranked().iter().copied().filter(other).count();
            first.extend(screened.order.iter().copied().filter(other));
            order = Cow::Owned(first);
        }
        Rescored { screened, order, ranked, candidates: Vec::new(), theta: f32::INFINITY }
    }

    /// Rescores the rows up to the `m`-th.
    fn take(&mut self, m: usize, exact: &ExactHead) {
        let rows = &self.order[self.candidates.len()..m];
        self.candidates.extend(rows.iter().copied().zip(exact.rescore(rows, &self.screened.h)));
        self.candidates.sort_unstable_by(reference_order);
        // Monotone rounding keeps the bound: no exact f32 logit left out is above θ.
        self.theta = self.order.get(m).map_or(f32::NEG_INFINITY, |&row| self.screened.upper[row as usize] as f32);
    }

    /// The best exact logit so far.
    fn best(&self) -> f32 {
        self.candidates[0].1
    }

    /// How many candidates there are with every row left out whose upper bound `counts`, which it does from
    /// some logit on. Past the last rung it says no more than that.
    fn with_all(&self, counts: impl Fn(f32) -> bool) -> usize {
        let done = self.candidates.len();
        done + self.order[done..self.ranked].partition_point(|&row| counts(self.screened.upper[row as usize] as f32))
    }

    /// How many candidates there are with every row that can be as good as the best so far: they prove the argmax.
    fn least(&self) -> usize {
        let best = self.best();
        self.with_all(|upper| upper >= best)
    }

    /// How many candidates there are with every row the sampler can keep. The cut of `min_p` or of `top_k`
    /// is then known, and with it all the sampler looks at: more candidates prove nothing more. Where
    /// neither cuts, every row can be kept.
    fn enough(&self, request: &Request) -> usize {
        if request.temperature == 0.0 {
            return self.least();
        }
        // The k-th best logit so far is no higher than that of the vocabulary.
        let kth = request.top_k.checked_sub(1).and_then(|k| self.candidates.get(k as usize)).map_or(f32::NEG_INFINITY, |c| c.1);
        let (top, floor) = (self.best() / request.temperature, request.min_p as f64 * (1.0 - SLACK));
        self.with_all(|upper| upper >= kth && sampler::weight(upper, request.temperature, top) * (1.0 + SLACK) >= floor)
    }

    /// The decision the candidates prove, if they do.
    fn certified(&self, request: &Request) -> Option<Decision> {
        let left_out = &self.order[self.candidates.len()..];
        // With no row left out every candidate is safe, one at −∞ too.
        let safe = self.candidates.iter().take_while(|c| left_out.is_empty() || c.1 > self.theta).count();
        let found = certify(&self.candidates, safe, self.theta, self.screened, left_out, request)?;
        Some(self.decision(self.candidates[found.index].0, found.logprob, Some(found.proof), found.kept))
    }

    fn decision(&self, token: TokenId, logprob: (f32, f32), proof: Option<Proof>, kept: (usize, usize)) -> Decision {
        let rescored = self.candidates.len();
        Decision { token, logprob, proof, kept, rescored, tiles: tiles(&self.order[..rescored]), theta: self.theta, best: self.best() }
    }
}

impl<'a> TwoStageHead<'a> {
    /// The candidate counts of the mission: 256, then 1,024, then 4,096.
    pub const LADDER: [usize; 3] = [256, 1024, 4096];
    /// A probe of 16 rows, as many as K13 takes whatever their scores.
    pub const PROBE: usize = 16;

    /// The certificate is only as true as the radii of the screen, and those are true of the rows it was
    /// built from: a screen that says `exact` has others ([`Screen::check_source`]) is refused.
    pub fn new(exact: &'a ExactHead, screen: &'a dyn Screen) -> Result<Self, ShortlistError> {
        if screen.vocab() != exact.vocab() || screen.dim() != exact.dim() {
            return Err(ShortlistError::Shape(format!(
                "a screen of [{}, {}] for a head of [{}, {}]",
                screen.vocab(),
                screen.dim(),
                exact.vocab(),
                exact.dim()
            )));
        }
        screen.check_source(exact, 0)?;
        Ok(TwoStageHead { exact, digest: exact.digest(0..exact.vocab()), screen, ladder: Self::LADDER.to_vec(), probe: 0 })
    }

    /// Other candidate counts, strictly increasing.
    pub fn with_ladder(mut self, ladder: &[usize]) -> Result<Self, ShortlistError> {
        if ladder.is_empty() || ladder[0] == 0 || ladder.windows(2).any(|w| w[0] >= w[1]) {
            return Err(ShortlistError::Request(format!("a ladder of {ladder:?}: candidate counts must be positive and increasing")));
        }
        self.ladder = ladder.to_vec();
        Ok(self)
    }

    pub fn ladder(&self) -> &[usize] {
        &self.ladder
    }

    /// Puts a probe of `rows` rows in front of the ladder, [`TwoStageHead::PROBE`] for that of K13 and 0 for
    /// none; it never takes more than the last rung.
    ///
    /// The rows with the best scores are rescored first, then every row whose upper bound reaches the best
    /// exact logit among them. At temperature 0 these prove the argmax. If the top row is in the probe, they
    /// are the [`Screened::enough`] rows that any proof needs, and the rest of the probe. If it is not, the
    /// threshold is lower and they are more than that, but prove as much. If they are more than the last
    /// rung holds, no rung is tried: the full pass runs.
    ///
    /// Above temperature 0 the ladder goes on from there, up to the rows `min_p` and `top_k` can keep.
    pub fn with_probe(mut self, rows: usize) -> Self {
        self.probe = rows;
        self
    }

    /// The most candidates a step takes.
    fn last(&self) -> usize {
        self.ladder[self.ladder.len() - 1].min(self.exact.vocab())
    }

    /// How many rows of a step are ranked: one more than the last rung, because its upper bound is that rung's θ.
    fn ranked(&self) -> usize {
        (self.last() + 1).min(self.exact.vocab())
    }

    /// Bytes the screen streams per step.
    pub fn screen_bytes(&self) -> u64 {
        self.screen.bytes_per_step()
    }

    /// Stage 1: the interval of every row and the order candidates are taken in.
    pub fn screen(&self, h: &[f32]) -> Result<Screened, ShortlistError> {
        if h.len() != self.exact.dim() {
            return Err(ShortlistError::Shape(format!("a hidden vector of {} for a head of dimension {}", h.len(), self.exact.dim())));
        }
        if h.iter().any(|v| !v.is_finite()) {
            return Err(ShortlistError::NonFinite);
        }
        let vocab = self.exact.vocab();
        let h = widen(h);
        let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
        self.screen.bounds(&h, &mut score, &mut radius);
        // A bound that is not a number bounds nothing: such a row is a candidate before any other.
        let interval = |s: f64, r: f64| if s.is_finite() && r.is_finite() && r >= 0.0 { (s - r, s + r) } else { (f64::NEG_INFINITY, f64::INFINITY) };
        let (lower, upper): (Vec<f64>, Vec<f64>) = score.iter().zip(&radius).map(|(&s, &r)| interval(s, r)).unzip();
        // Nor does a joint radius that is not a number, or negative: the step goes without one.
        let joint = Some(self.screen.joint_radius(&h)).filter(|&j| j >= 0.0).unwrap_or(f64::INFINITY);
        let by_upper = |a: &u32, b: &u32| upper[*b as usize].total_cmp(&upper[*a as usize]).then(a.cmp(b));
        let mut order: Vec<u32> = (0..vocab as u32).collect();
        let ranked = self.ranked();
        if ranked < vocab {
            order.select_nth_unstable_by(ranked - 1, by_upper);
        }
        order[..ranked].sort_unstable_by(by_upper);
        // After the cast, as the certificate compares: bounds that round to one logit are a tie, and that proves nothing.
        let floor = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
        let needed = upper.iter().filter(|&&u| u as f32 >= floor).count();
        Ok(Screened { head: self.digest, h, score, radius, upper, lower, joint, order, ranked, needed })
    }

    /// Refuses a step that was screened for another head, whose rows its bounds say nothing about. Another
    /// screen of the same head will do: a bound is a bound.
    fn check_step(&self, screened: &Screened) -> Result<(), ShortlistError> {
        if screened.head == self.digest && screened.order.len() == self.exact.vocab() && screened.h.len() == self.exact.dim() {
            Ok(())
        } else {
            Err(ShortlistError::Shape("the screened step belongs to another head".into()))
        }
    }

    /// Stage 2 for one request. The full-vocabulary pass, if it has to run, is computed here.
    pub fn decide(&self, screened: &Screened, request: &Request) -> Result<Decision, ShortlistError> {
        self.decide_with(screened, request, None)
    }

    /// Stage 2 with the exact logits of the full pass at hand, for callers that have them anyway
    /// (a benchmark that compares every decision with the reference). They are read only when no
    /// rung certifies.
    pub fn decide_with(&self, screened: &Screened, request: &Request, full: Option<&[f32]>) -> Result<Decision, ShortlistError> {
        request.check()?;
        self.check_step(screened)?;
        let vocab = self.exact.vocab();
        if let Some(full) = full.filter(|full| full.len() != vocab) {
            return Err(ShortlistError::Shape(format!("{} full logits for a head of {vocab} rows", full.len())));
        }
        if screened.ranked < self.ranked() {
            return Err(ShortlistError::Shape(format!("the step was screened for a shorter ladder: {} rows ranked", screened.ranked)));
        }
        let mut step = Rescored::new(screened, self.probe.min(self.last()));
        if let Some(decision) = self.prove(&mut step, request) {
            return Ok(decision);
        }
        // Nothing is proven: the full head decides.
        let logits = full.map_or_else(|| Cow::Owned(self.exact.logits_wide(&screened.h)), Cow::Borrowed);
        let sampled = sample_logits(&logits, request.temperature, request.top_k, request.top_p, request.min_p, request.seed, request.position);
        Ok(step.decision(sampled.token, (sampled.logprob, sampled.logprob), None, (1, vocab)))
    }

    /// Rescores rows until they prove a decision, or until it takes the full head.
    fn prove(&self, step: &mut Rescored<'_>, request: &Request) -> Option<Decision> {
        let last = self.last();
        if self.probe > 0 {
            step.take(self.probe.min(last), self.exact);
            let least = step.least();
            if least > last {
                return None;
            }
            step.take(least, self.exact);
            let decision = step.certified(request);
            if decision.is_some() {
                return decision;
            }
        }
        self.ladder.iter().find_map(|&rung| {
            let m = rung.min(if self.probe > 0 { step.enough(request) } else { last }).min(last);
            if m <= step.candidates.len() {
                return None;
            }
            step.take(m, self.exact);
            step.certified(request)
        })
    }

    /// Both stages for one hidden vector and one request.
    pub fn step(&self, h: &[f32], request: &Request) -> Result<Decision, ShortlistError> {
        self.decide(&self.screen(h)?, request)
    }

    /// The rule of `head_q2_screen` and `head_int4_rescore` (K13) on this screen, with no
    /// certificate: the candidates are the `floor` best screen scores and every score within
    /// `margin` of the best; they are rescored exactly and the sampler runs on them alone.
    /// `None` is K13's overflow, more than `cap` candidates, where the full head runs.
    ///
    /// The token can differ from the full head's: the margin is a tuned number, not a bound.
    pub fn margin_rule(
        &self,
        screened: &Screened,
        margin: f64,
        floor: usize,
        cap: usize,
        request: &Request,
    ) -> Result<Option<(TokenId, usize)>, ShortlistError> {
        request.check()?;
        self.check_step(screened)?;
        if margin.is_nan() || margin < 0.0 {
            return Err(ShortlistError::Request(format!("a margin of {margin}")));
        }
        let best = screened.score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut chosen, others) = screened.split_by_score(floor.max(1));
        chosen.extend(others.into_iter().filter(|&row| screened.score[row as usize] >= best - margin));
        if chosen.len() > cap {
            return Ok(None);
        }
        // By their ids, so that the reference sampler breaks ties among them as it does in the whole vocabulary.
        chosen.sort_unstable();
        let token = request.reference(&self.exact.rescore(&chosen, &screened.h));
        Ok(Some((chosen[token as usize], chosen.len())))
    }
}

/// Distinct 16-row tiles among `rows`.
fn tiles(rows: &[u32]) -> usize {
    let mut tiles: Vec<u32> = rows.iter().map(|&row| row / TILE_ROWS as u32).collect();
    tiles.sort_unstable();
    tiles.dedup();
    tiles.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screen::{ExactRows, QuantizedScreen, TieredScreen};
    use crate::synth::{ContextSpec, HeadSpec, SynthHead};
    use sparkplug_exl3::synth::{gaussian, uniform_at as draw};

    /// The kept count of the reference sampler: `sparkplug_core::sampler::kept_candidates`, then
    /// `top_k` and `top_p` as `sampler::draw` cuts them.
    fn reference_kept(logits: &[f32], request: &Request) -> usize {
        let kept = sampler::kept_candidates(logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l)), request.temperature, request.min_p);
        let mut keep = kept.len();
        if request.top_k > 0 {
            keep = keep.min(request.top_k as usize);
        }
        if request.top_p < 1.0 {
            let mut total = 0.0f64;
            for k in &kept[..keep] {
                total += k.2;
            }
            let (mut cum, mut n) = (0.0f64, 0);
            for k in &kept[..keep] {
                n += 1;
                cum += k.2;
                if cum >= request.top_p as f64 * total {
                    break;
                }
            }
            keep = n.max(1);
        }
        keep
    }

    /// A head of unit Gaussian rows and a hidden vector that puts `peaks` rows well above the rest.
    fn context(seed: u64, vocab: usize, dim: usize, peaks: usize, height: f32) -> (ExactHead, Vec<f32>) {
        let head = ExactHead::new(vocab, dim, gaussian(seed, vocab * dim)).unwrap();
        let mut h: Vec<f32> = gaussian(seed + 1, dim).iter().map(|v| v * 0.3).collect();
        for p in 0..peaks {
            let row = (draw(seed, 3, p as u64) * vocab as f32) as usize % vocab;
            let gain = height * (1.0 - 0.6 * p as f32 / peaks as f32) / dim as f32;
            h.iter_mut().zip(head.row(row)).for_each(|(h, &w)| *h += gain * w);
        }
        (head, h)
    }

    fn requests(seed: u64) -> Vec<Request> {
        let mut all = vec![Request::greedy()];
        for (i, &(temperature, top_k, top_p, min_p)) in [
            (1.0, 0, 1.0, 0.0),
            (1.0, 0, 0.9, 0.0),
            (0.7, 0, 0.95, 0.0),
            (1.0, 40, 1.0, 0.0),
            (1.0, 5, 0.5, 0.0),
            (1.0, 0, 1.0, 0.005),
            (0.8, 0, 0.9, 0.05),
            (1.5, 20, 0.99, 0.01),
            (0.3, 1, 1.0, 0.0),
            (1.0, 0, 1.0, 1.0),
        ]
        .iter()
        .enumerate()
        {
            all.push(Request { temperature, top_k, top_p, min_p, seed: seed * 31 + i as u64, position: seed + 1_000 * i as u64 });
        }
        all
    }

    /// Checks what a decision says against the reference sampler on the full logits.
    fn agrees(decision: &Decision, full: &[f32], request: &Request) {
        let reference = sample_logits(full, request.temperature, request.top_k, request.top_p, request.min_p, request.seed, request.position);
        assert_eq!(decision.token, reference.token, "{request:?}: {decision:?}");
        assert_eq!(decision.token, request.reference(full));
        let (low, high) = decision.logprob;
        assert!(low <= reference.logprob && reference.logprob <= high && high <= 0.0, "{request:?}: {reference:?}, {decision:?}");
        if request.temperature > 0.0 {
            let kept = reference_kept(full, request);
            assert!(decision.kept.0 <= kept && kept <= decision.kept.1, "{request:?}: the sampler keeps {kept}, the decision says {:?}", decision.kept);
            if decision.proof == Some(Proof::Set) {
                assert_eq!(decision.kept, (kept, kept));
            }
        } else if !decision.fallback() {
            assert_eq!((decision.proof, decision.kept), (Some(Proof::Top1), (1, 1)));
            assert!(decision.margin() > 0.0);
        }
    }

    /// Checks one decision against the full head and returns it.
    fn check(two: &TwoStageHead<'_>, head: &ExactHead, h: &[f32], request: &Request) -> Decision {
        let full = head.logits(h);
        let decision = two.step(h, request).unwrap();
        agrees(&decision, &full, request);
        // With the full logits handed in, the same decision.
        assert_eq!(two.decide_with(&two.screen(h).unwrap(), request, Some(&full)).unwrap(), decision);
        decision
    }

    #[test]
    fn every_decision_is_the_reference_sampler_on_the_full_logits() {
        let (vocab, dim) = (1_500, 48);
        let mut seen = [0u32; 4]; // Top1, Set, Draw, fallback
        let mut rungs = [0u32; 3];
        for seed in 0..36u64 {
            // From one clear winner to a flat field, with screens from coarse to fine.
            let (peaks, height) = [(1, 60.0), (3, 45.0), (12, 30.0), (40, 18.0)][seed as usize % 4];
            let (head, h) = context(100 + seed, vocab, dim, peaks, height);
            let bits = [2, 4, 6, 8][(seed as usize / 4) % 4];
            let screen = QuantizedScreen::uniform(&head, bits).unwrap();
            let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[16, 64, 256]).unwrap();
            let probed = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[16, 64, 256]).unwrap().with_probe(6);
            for request in requests(seed) {
                assert!(check(&probed, &head, &h, &request).rescored <= 256);
                let decision = check(&two, &head, &h, &request);
                match decision.proof {
                    Some(Proof::Top1) => seen[0] += 1,
                    Some(Proof::Set) => seen[1] += 1,
                    Some(Proof::Draw) => seen[2] += 1,
                    None => seen[3] += 1,
                }
                if !decision.fallback() {
                    rungs[[16, 64, 256].iter().position(|&m| m == decision.rescored).unwrap()] += 1;
                    assert!(decision.tiles <= decision.rescored && decision.tiles >= decision.rescored.div_ceil(16));
                } else {
                    assert_eq!(decision.rescored, 256, "a fallback has tried every rung");
                }
            }
        }
        // Every path was taken, each rung certified something.
        assert!(seen.iter().all(|&n| n >= 8), "Top1, Set, Draw, fallback: {seen:?}");
        assert!(rungs.iter().all(|&n| n >= 4), "certified at 16, 64, 256: {rungs:?}");
    }

    #[test]
    fn an_exact_screen_certifies_every_request_at_the_first_rung_it_can() {
        let (head, h) = context(7, 800, 32, 6, 40.0);
        let screen = ExactRows::new(&head, 0..800, 16.0).unwrap();
        let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[8, 64, 800]).unwrap();
        let screened = two.screen(&h).unwrap();
        assert_eq!(screened.needed(), 1, "radius 0: one row reaches the best lower bound");
        assert_eq!(screened.ranked().len(), 800);
        let full = head.logits(&h);
        let whole = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[800]).unwrap();
        for request in requests(3) {
            // Radius 0: the normalizer is known, so some rung certifies.
            let decision = check(&two, &head, &h, &request);
            assert!(!decision.fallback(), "{request:?} fell back on exact intervals");
            if request.top_k == 0 && request.min_p == 0.0 && request.top_p == 1.0 {
                // Nothing is cut: the draw is from the normalizer, with the rows left out, not from the safe prefix alone.
                assert!(decision.logprob.1 - decision.logprob.0 < 1e-5, "{request:?}: {:?}", decision.logprob);
            }
            // With every row rescored the kept set is proven too.
            let decision = check(&whole, &head, &h, &request);
            let want = if request.temperature == 0.0 { Proof::Top1 } else { Proof::Set };
            assert_eq!(decision.proof, Some(want), "{request:?}: {decision:?}");
            // A probe of one row is the top row, and the argmax needs no other.
            let decision = check(&TwoStageHead::new(&head, &screen).unwrap().with_probe(1), &head, &h, &request);
            assert!(!decision.fallback() && (request.temperature > 0.0 || decision.rescored == 1), "{request:?}: {decision:?}");
        }
        // The intervals are the logits.
        let best = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let row = screened.ranked()[0] as usize;
        assert_eq!((screened.interval(row).0 as f32, screened.interval(row).1 as f32, screened.score(row) as f32), (best, best, best));
    }

    #[test]
    fn a_vocabulary_no_larger_than_a_rung_is_rescored_whole() {
        let (head, h) = context(9, 40, 16, 2, 30.0);
        let screen = QuantizedScreen::uniform(&head, 2).unwrap();
        let two = TwoStageHead::new(&head, &screen).unwrap();
        assert_eq!(two.ladder(), [256, 1024, 4096]);
        for request in requests(5) {
            let decision = check(&two, &head, &h, &request);
            assert_eq!((decision.fallback(), decision.rescored, decision.theta), (false, 40, f32::NEG_INFINITY), "{request:?}");
        }
        // Nor is there a rung or a probe too long for it.
        for (ladder, probe) in [(vec![2, usize::MAX], 0), (vec![usize::MAX], usize::MAX), (vec![usize::MAX - 1, usize::MAX], 3)] {
            let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&ladder).unwrap().with_probe(probe);
            assert_eq!(two.screen(&h).unwrap().ranked().len(), 40);
            for request in requests(5) {
                assert!(!check(&two, &head, &h, &request).fallback(), "{ladder:?}, a probe of {probe}, {request:?}");
            }
        }
    }

    #[test]
    fn ties_go_to_the_lower_id_as_in_the_full_head() {
        // Rows 5, 90 and 300 are one vector: three equal top logits.
        let (vocab, dim) = (400, 24);
        let mut rows = gaussian(55, vocab * dim);
        let shared: Vec<f32> = rows[5 * dim..6 * dim].to_vec();
        for twin in [90, 300] {
            rows[twin * dim..(twin + 1) * dim].copy_from_slice(&shared);
        }
        let head = ExactHead::new(vocab, dim, rows).unwrap();
        let h: Vec<f32> = shared.iter().map(|v| v * 2.0).collect();
        let full = head.logits(&h);
        assert!(full[5] == full[90] && full[5] == full[300] && full.iter().all(|&l| l <= full[5]));
        for bits in [3, 8] {
            let screen = QuantizedScreen::uniform(&head, bits).unwrap();
            for ladder in [vec![1], vec![2], vec![4, 32]] {
                let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&ladder).unwrap();
                let decision = check(&two, &head, &h, &Request::greedy());
                assert_eq!(decision.token, 5);
                // A twin left out has the same logit as the best candidate: no strict margin, no proof.
                if ladder == [1] || ladder == [2] {
                    assert!(decision.fallback(), "{bits} bits, ladder {ladder:?}: {decision:?}");
                }
                for request in requests(8) {
                    check(&two, &head, &h, &request);
                }
                // The upper bound of a twin reaches the logit a probe finds: it takes all three, or leaves the step to the full head.
                let probed = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&ladder).unwrap().with_probe(1);
                let decision = check(&probed, &head, &h, &Request::greedy());
                assert!(decision.fallback() == (ladder.len() == 1) && (decision.fallback() || decision.rescored >= 3), "{decision:?}");
                for request in requests(8) {
                    check(&probed, &head, &h, &request);
                }
            }
        }
        // Without a radius the bound of a twin is the logit of the probe itself, and that is close enough to count.
        let exact = ExactRows::new(&head, 0..vocab, 16.0).unwrap();
        let probed = TwoStageHead::new(&head, &exact).unwrap().with_ladder(&[4, 32]).unwrap().with_probe(1);
        let decision = check(&probed, &head, &h, &Request::greedy());
        assert_eq!((decision.token, decision.proof, decision.rescored), (5, Some(Proof::Top1), 3));
    }

    /// A screen whose radii are too small by a factor: what a wrong bound does.
    struct Overconfident<'s>(&'s QuantizedScreen, f64);

    impl Screen for Overconfident<'_> {
        fn vocab(&self) -> usize {
            self.0.vocab()
        }
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn name(&self) -> String {
            format!("{} with radii × {}", self.0.name(), self.1)
        }
        fn bytes_per_step(&self) -> u64 {
            self.0.bytes_per_step()
        }
        fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
            self.0.bounds(h, score, radius);
            radius.iter_mut().for_each(|r| *r *= self.1);
        }
    }

    #[test]
    fn the_radius_is_what_keeps_a_hidden_winner_among_the_candidates() {
        // A hidden vector along the quantization error of one row and against its codes: the logit
        // of the row is the highest of all, its score is among the lowest.
        let (vocab, dim) = (600, 512);
        let head = ExactHead::new(vocab, dim, gaussian(71, vocab * dim)).unwrap();
        let screen = QuantizedScreen::uniform(&head, 2).unwrap();
        let hidden_row = 417;
        let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
        // The decoded row, read off the screen with unit vectors.
        let decoded: Vec<f32> = (0..dim)
            .map(|k| {
                let mut unit = vec![0.0; dim];
                unit[k] = 1.0;
                screen.bounds(&unit, &mut score, &mut radius);
                score[hidden_row] as f32
            })
            .collect();
        let h: Vec<f32> = decoded.iter().zip(head.row(hidden_row)).map(|(&q, &w)| 80.0 * (w - q) - 2.0 * q).collect();
        let full = head.logits(&h);
        let winner = Request::greedy().reference(&full);
        assert_eq!(winner as usize, hidden_row, "the row is the argmax of the full head");

        let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[8, 32]).unwrap();
        let screened = two.screen(&h).unwrap();
        // By its score the row is nowhere near the top: the screen sees none of its error.
        let better_scores = (0..vocab).filter(|&i| screened.score(i) > screened.score(hidden_row)).count();
        assert!(better_scores > 100, "{better_scores} rows score higher");
        // Its upper bound still reaches its logit, so the two-stage head cannot lose it.
        assert!(screened.interval(hidden_row).1 as f32 >= full[hidden_row]);
        let decision = check(&two, &head, &h, &Request::greedy());
        assert_eq!(decision.token as usize, hidden_row);

        // The margin rule of K13 on the same scores returns another token, and says nothing.
        let (token, candidates) = two.margin_rule(&screened, 10.0, 8, 512, &Request::greedy()).unwrap().unwrap();
        assert!(token != winner && candidates >= 8, "the rule kept {candidates} candidates and chose {token}");
        // So does a certificate built on radii that are too small.
        let lying = Overconfident(&screen, 0.02);
        let wrong = TwoStageHead::new(&head, &lying).unwrap().with_ladder(&[8, 32]).unwrap().step(&h, &Request::greedy()).unwrap();
        assert!(wrong.proof == Some(Proof::Top1) && wrong.token != winner, "a false radius proves a false argmax: {wrong:?}");
    }

    /// A screen that has no bound for some rows: a score that is not a number, an infinite radius, a negative one.
    struct Unbounded<'s>(&'s QuantizedScreen, &'s [usize]);

    impl Screen for Unbounded<'_> {
        fn vocab(&self) -> usize {
            self.0.vocab()
        }
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn name(&self) -> String {
            format!("{} without rows {:?}", self.0.name(), self.1)
        }
        fn bytes_per_step(&self) -> u64 {
            self.0.bytes_per_step()
        }
        fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
            self.0.bounds(h, score, radius);
            for (n, &row) in self.1.iter().enumerate() {
                match n % 3 {
                    0 => score[row] = f64::NAN,
                    1 => radius[row] = f64::INFINITY,
                    _ => radius[row] = -1.0,
                }
            }
        }
    }

    #[test]
    fn a_row_without_a_bound_is_a_candidate_before_any_other() {
        let (vocab, dim) = (500, 32);
        let (head, h) = context(17, vocab, dim, 3, 40.0);
        let screen = QuantizedScreen::uniform(&head, 8).unwrap();
        let winner = Request::greedy().reference(&head.logits(&h)) as usize;
        // The winner and two other rows lose their bounds, each in another way.
        let lost = [winner, (winner + 100) % vocab, (winner + 300) % vocab];
        let unbounded = Unbounded(&screen, &lost);
        let two = TwoStageHead::new(&head, &unbounded).unwrap().with_ladder(&[8, 64]).unwrap();
        let screened = two.screen(&h).unwrap();
        let mut first: Vec<usize> = screened.ranked()[..3].iter().map(|&row| row as usize).collect();
        first.sort_unstable();
        let mut want = lost.to_vec();
        want.sort_unstable();
        assert_eq!(first, want, "the rows without a bound are taken first");
        assert!(lost.iter().all(|&row| screened.interval(row) == (f64::NEG_INFINITY, f64::INFINITY)));
        // They are rescored like any candidate, so the step is still certified, and still right.
        assert_eq!(check(&two, &head, &h, &Request::greedy()).proof, Some(Proof::Top1));
        // A probe goes by the scores, of which one is not a number and another has no radius, and takes the three all the same.
        let probed = TwoStageHead::new(&head, &unbounded).unwrap().with_ladder(&[8, 64]).unwrap().with_probe(2);
        assert_eq!(check(&probed, &head, &h, &Request::greedy()).proof, Some(Proof::Top1));
        for request in requests(4) {
            check(&two, &head, &h, &request);
            check(&probed, &head, &h, &request);
        }
        // More such rows than the last rung holds: θ is +∞, no candidate is safe, the full head decides.
        let many: Vec<usize> = (0..100).collect();
        let unbounded = Unbounded(&screen, &many);
        let two = TwoStageHead::new(&head, &unbounded).unwrap().with_ladder(&[8, 64]).unwrap();
        for request in requests(4) {
            let decision = check(&two, &head, &h, &request);
            assert!(decision.fallback() && decision.theta == f32::INFINITY, "{request:?}: {decision:?}");
        }
        // The first rows a probe finds tell it as much, and it tries no rung.
        let probed = TwoStageHead::new(&head, &unbounded).unwrap().with_ladder(&[8, 64]).unwrap().with_probe(2);
        assert!(requests(4).iter().all(|request| check(&probed, &head, &h, request).rescored == 2));
    }

    #[test]
    fn a_joint_radius_proves_more_and_never_less() {
        // The rows left out have to weigh something, or there is nothing to bound: these are the regimes of
        // the benchmark, their peak lowered by ln 64 because 2,048 rows weigh 64 times less than its 131,072.
        let vocab = 2_048;
        let synth = SynthHead::generate(HeadSpec::new(vocab, 512)).unwrap();
        let head = &synth.head;
        let fewer = (131_072.0 / vocab as f32).ln();
        let regimes = [ContextSpec::peaked(), ContextSpec::typical(), ContextSpec::flat()].map(|spec| ContextSpec { peak: spec.peak - fewer, ..spec });
        let ladder = [16, 64, 256];
        let rung = |d: &Decision| if d.fallback() { ladder.len() } else { ladder.iter().position(|&m| m == d.rescored).unwrap() };
        let (mut alone_fell_back, mut together_fell_back, mut earlier, mut sets) = (0, 0, 0, [0, 0]);
        for bits in [5, 6, 8] {
            let rows_alone = QuantizedScreen::uniform(head, bits).unwrap();
            let with_joint = rows_alone.clone().with_joint_radius(head).unwrap();
            let heads = [&rows_alone, &with_joint].map(|screen| TwoStageHead::new(head, screen).unwrap().with_ladder(&ladder).unwrap());
            for seed in 0..18u64 {
                let regime = seed as usize % 3;
                let h = synth.context(&regimes[regime], seed).unwrap().h;
                let full = head.logits(&h);
                let steps = [0, 1].map(|i| heads[i].screen(&h).unwrap());
                assert!(steps[0].joint_radius() == f64::INFINITY && steps[1].joint_radius().is_finite());
                for request in (0..4).flat_map(|k| requests(50 * seed + k)) {
                    let [alone, together] = [0, 1].map(|i| heads[i].decide_with(&steps[i], &request, Some(&full)).unwrap());
                    agrees(&alone, &full, &request);
                    agrees(&together, &full, &request);
                    assert!(rung(&together) <= rung(&alone), "{request:?}: {together:?} with the joint radius, {alone:?} without");
                    if rung(&together) == rung(&alone) {
                        // The same candidates: every bound is at least as tight.
                        assert!(together.kept.0 >= alone.kept.0 && together.kept.1 <= alone.kept.1, "{together:?} {alone:?}");
                        assert!(together.logprob.0 >= alone.logprob.0 && together.logprob.1 <= alone.logprob.1);
                        assert!(alone.proof != Some(Proof::Set) || together.proof == alone.proof);
                    }
                    if request.temperature == 0.0 {
                        assert_eq!(together, alone, "the argmax does not depend on it");
                    }
                    // What a flat context lacks is the order of its candidates, where one wrong row is enough:
                    // no joint radius helps with that. The other two lack the normalizer.
                    if regime == 2 {
                        continue;
                    }
                    alone_fell_back += alone.fallback() as u32;
                    together_fell_back += together.fallback() as u32;
                    earlier += (rung(&together) < rung(&alone)) as u32;
                    sets[0] += (alone.proof == Some(Proof::Set)) as u32;
                    sets[1] += (together.proof == Some(Proof::Set)) as u32;
                }
            }
        }
        // And it does: fewer steps for the full head, others at an earlier rung, more sets proven.
        assert!(together_fell_back * 3 < alone_fell_back * 2, "{together_fell_back} full passes with the joint radius, {alone_fell_back} without");
        assert!(earlier > 100 && sets[1] > sets[0], "{earlier} steps certified earlier, sets {sets:?}");
    }

    /// A screen that says something else about its joint radius than it knows.
    struct Claims<'s>(&'s QuantizedScreen, fn(f64) -> f64);

    impl Screen for Claims<'_> {
        fn vocab(&self) -> usize {
            self.0.vocab()
        }
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn name(&self) -> String {
            format!("{} with another joint radius", self.0.name())
        }
        fn bytes_per_step(&self) -> u64 {
            self.0.bytes_per_step()
        }
        fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
            self.0.bounds(h, score, radius)
        }
        fn joint_radius(&self, h: &[f64]) -> f64 {
            self.1(self.0.joint_radius(h))
        }
    }

    #[test]
    fn a_false_joint_radius_proves_false_draws() {
        // A screen that is off by the same 1.5 logits on every row: a vocabulary of errors that no
        // rescored candidate tells anything about, and the worst there is for the normalizer.
        let (vocab, dim) = (800, 64);
        let (head, h) = context(91, vocab, dim, 2, 9.0);
        let energy: f32 = h.iter().map(|v| v * v).sum();
        let decoded: Vec<f32> = head.values().chunks_exact(dim).flat_map(|row| row.iter().zip(&h).map(|(w, x)| w - 1.5 * x / energy)).collect();
        let screen = QuantizedScreen::from_decoded(&head, 0..vocab, decoded, 0, "off by 1.5").unwrap().with_joint_radius(&head).unwrap();
        let run = |claim: fn(f64) -> f64| {
            let screen = Claims(&screen, claim);
            let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[32]).unwrap();
            let screened = two.screen(&h).unwrap();
            let full = head.logits(&h);
            let (mut proven, mut wrong) = (0, 0);
            for position in 0..400 {
                let request = Request::nucleus(1.0, 1.0, 5, position);
                let decision = two.decide_with(&screened, &request, Some(&full)).unwrap();
                proven += !decision.fallback() as u32;
                wrong += (decision.token != request.reference(&full)) as u32;
            }
            (proven, wrong)
        };
        // All errors point the same way: the true joint radius is reached, and allows what the radii allow.
        let (honest, alone) = (run(|joint| joint), run(|_| f64::INFINITY));
        assert!(honest.1 == 0 && alone.1 == 0 && honest.0 >= alone.0 && honest.0 > 20, "{honest:?} proven and wrong, {alone:?} without");
        // A hundredth of it proves nearly every draw, and not all of them are right.
        let false_one = run(|joint| joint / 100.0);
        assert!(false_one.0 > honest.0 && false_one.1 > 10, "{false_one:?} proven and wrong");
        // What is no bound is not used as one.
        for claim in [|_| f64::NAN, |_| -1.0, |_| f64::NEG_INFINITY] {
            assert_eq!(run(claim), alone);
        }
    }

    #[test]
    fn temperatures_at_the_ends_of_their_range_and_a_hidden_vector_of_zeros() {
        let (head, h) = context(95, 700, 32, 3, 40.0);
        let screen = QuantizedScreen::uniform(&head, 8).unwrap().with_joint_radius(&head).unwrap();
        let two = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[8, 64]).unwrap();
        let probed = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[8, 64]).unwrap().with_probe(4);
        let zeros = vec![0.0; 32];
        for temperature in [f32::from_bits(1), 1e-38, 1e-30, 1e-6, 0.01, 100.0, 1e30, f32::MAX] {
            for (k, &(top_p, top_k, min_p)) in [(1.0, 0, 0.0), (0.9, 0, 0.0), (1.0, 3, 0.0), (1.0, 0, 0.5)].iter().enumerate() {
                let request = Request { temperature, top_k, top_p, min_p, seed: 3, position: k as u64 };
                check(&two, &head, &h, &request);
                check(&probed, &head, &h, &request);
                // Every logit is 0 and every radius too: no row is above the ones left out.
                assert!(check(&two, &head, &zeros, &request).fallback() && check(&probed, &head, &zeros, &request).fallback(), "{request:?}");
            }
        }
        // A temperature so low that the quotients overflow leaves no weight that is a number, and no proof.
        let request = Request::nucleus(f32::from_bits(1), 1.0, 3, 0);
        assert!(two.step(&h, &request).unwrap().fallback());
        // Just above that range sampling is the argmax, and is proven.
        let cold = two.step(&h, &Request::nucleus(1e-6, 1.0, 3, 0)).unwrap();
        assert_eq!((cold.token, cold.fallback()), (two.step(&h, &Request::greedy()).unwrap().token, false));
    }

    #[test]
    fn the_margin_rule_overflows_and_agrees_when_the_margin_is_wide() {
        let (head, h) = context(13, 900, 40, 4, 35.0);
        let screen = QuantizedScreen::uniform(&head, 4).unwrap();
        let two = TwoStageHead::new(&head, &screen).unwrap();
        let screened = two.screen(&h).unwrap();
        let full = head.logits(&h);
        let request = Request::greedy();
        // A margin that takes every row is the full head, as long as the cap allows it.
        assert_eq!(two.margin_rule(&screened, 1e9, 16, 900, &request).unwrap(), Some((request.reference(&full), 900)));
        assert_eq!(two.margin_rule(&screened, 1e9, 16, 512, &request).unwrap(), None, "more candidates than the cap");
        assert_eq!(two.margin_rule(&screened, f64::INFINITY, 0, usize::MAX, &request).unwrap(), Some((request.reference(&full), 900)));
        // No margin: the floor alone.
        let (token, candidates) = two.margin_rule(&screened, 0.0, 16, 512, &request).unwrap().unwrap();
        assert_eq!((token, candidates), (request.reference(&full), 16));
        for margin in [f64::NAN, -1.0, f64::NEG_INFINITY] {
            assert!(matches!(two.margin_rule(&screened, margin, 16, 512, &request), Err(ShortlistError::Request(_))), "a margin of {margin}");
        }
    }

    #[test]
    fn the_margin_rule_is_the_reference_sampler_on_its_candidates_at_any_temperature() {
        let (head, h) = context(13, 900, 40, 4, 35.0);
        // A logit beyond a single, whose quotient by any temperature is infinite.
        let beyond = ExactHead::new(3, 1, vec![-3e38, 2.0, 3e38]).unwrap();
        for (head, h) in [(&head, &h), (&beyond, &vec![3e38])] {
            let screen = QuantizedScreen::uniform(head, 4).unwrap();
            let two = TwoStageHead::new(head, &screen).unwrap();
            let (screened, full, vocab) = (two.screen(h).unwrap(), head.logits(h), head.vocab());
            let greedy = Request::greedy().reference(&full);
            for temperature in [f32::from_bits(1), 1e-38, 1e-30, 0.7, 1.0, 100.0, f32::MAX] {
                for request in requests(6).into_iter().map(|r| Request { temperature, ..r }) {
                    // Every row is a candidate: the full head.
                    let all = two.margin_rule(&screened, f64::INFINITY, 1, vocab, &request).unwrap();
                    assert_eq!(all, Some((request.reference(&full), vocab)), "{request:?}");
                    // So cold that the quotients overflow, or nearly: nothing but the best candidate is left.
                    if temperature < 1e-29 {
                        assert_eq!(two.margin_rule(&screened, 0.0, vocab.min(16), vocab, &request).unwrap().unwrap().0, greedy, "{request:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn logits_that_are_one_single_are_a_tie_however_far_apart_their_sums_are() {
        // Three rows, a hidden vector, the rows that share the best logit, and that logit. In exact rows the bounds are the sums.
        for (rows, h, ties, best) in [
            ([[1.0, 0.0], [1.0, 1e-10], [0.5, 0.0]], [1.0, 1.0], 2, 1.0),
            ([[2e38, 0.0], [3e38, 0.0], [1.0, 0.0]], [3e38, 0.0], 2, f32::INFINITY),
            ([[-2e38, 0.0], [-3e38, 0.0], [-1e38, 0.0]], [3e38, 0.0], 3, f32::NEG_INFINITY),
            ([[1e-30, 0.0], [2e-30, 0.0], [-1.0, 0.0]], [1e-30, 0.0], 2, 0.0),
        ] {
            let head = ExactHead::new(3, 2, rows.concat()).unwrap();
            let screen = ExactRows::new(&head, 0..3, 16.0).unwrap();
            let of = |ladder: usize| TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[ladder]).unwrap();
            let step = of(ties).screen(&h).unwrap();
            assert_eq!((step.needed(), step.enough(best)), (ties, ties), "{rows:?}");
            // As many candidates prove the argmax, also where they are all rows and every logit is −∞; one fewer leaves a tie out.
            let decision = of(ties).step(&h, &Request::greedy()).unwrap();
            assert_eq!((decision.token, decision.proof, decision.best), (0, Some(Proof::Top1), best), "{rows:?}");
            assert!(check(&of(ties - 1), &head, &h, &Request::greedy()).fallback(), "{rows:?}");
        }
        // A row at −∞ is kept like any other where nothing is cut, and with no row left out the set is proven.
        let head = ExactHead::new(2, 1, vec![1e-38, -3e38]).unwrap();
        let screen = ExactRows::new(&head, 0..2, 16.0).unwrap();
        let decision = check(&TwoStageHead::new(&head, &screen).unwrap(), &head, &[3e38], &Request::nucleus(1.0, 1.0, 1, 1));
        assert_eq!((decision.token, decision.proof, decision.kept), (0, Some(Proof::Set), (2, 2)));
    }

    #[test]
    fn a_probe_takes_the_rows_the_argmax_needs_and_few_others() {
        let vocab = 2_048;
        let synth = SynthHead::generate(HeadSpec::new(vocab, 512)).unwrap();
        let head = &synth.head;
        let codes = |rows: std::ops::Range<usize>, bits: u32| QuantizedScreen::uniform_rows(head, rows, bits).unwrap();
        // In tiers the highest upper bounds are those of the coarsest codes, wherever the best rows are.
        let tiers =
            TieredScreen::new(vec![Box::new(ExactRows::new(head, 0..128, 16.0).unwrap()), Box::new(codes(128..512, 6)), Box::new(codes(512..vocab, 4))])
                .unwrap();
        let (four, five, six) = (codes(0..vocab, 4), codes(0..vocab, 5), codes(0..vocab, 6));
        let (ladder, probe) = ([64, 512], TwoStageHead::PROBE);
        let (mut rows, mut full_passes) = ([0, 0], [0, 0]);
        for screen in [&four as &dyn Screen, &five, &six, &tiers] {
            let alone = TwoStageHead::new(head, screen).unwrap().with_ladder(&ladder).unwrap();
            let probed = TwoStageHead::new(head, screen).unwrap().with_ladder(&ladder).unwrap().with_probe(probe);
            for (spec, index) in [ContextSpec::peaked(), ContextSpec::typical(), ContextSpec::flat()].iter().flat_map(|spec| (0..12u64).map(move |i| (spec, i)))
            {
                let h = synth.context(spec, index).unwrap().h;
                let (full, step) = (head.logits(&h), probed.screen(&h).unwrap());
                let top = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut first: Vec<usize> = (0..vocab).collect();
                first.sort_by(|&a, &b| step.score(b).total_cmp(&step.score(a)));
                first.truncate(probe);
                let found = first.iter().map(|&row| full[row]).fold(f32::NEG_INFINITY, f32::max);
                let least = (0..vocab).filter(|row| first.contains(row) || step.interval(*row).1 as f32 >= found).count();
                let [decision, by_rungs] = [&probed, &alone].map(|two| two.decide_with(&step, &Request::greedy(), Some(&full)).unwrap());
                agrees(&decision, &full, &Request::greedy());
                if least <= ladder[1] {
                    // As many as that, no rung more, and the probe apart no more than any proof needs.
                    assert_eq!((decision.proof, decision.rescored), (Some(Proof::Top1), least), "{}", screen.name());
                    assert!(found < top || least <= step.enough(top) + probe);
                } else {
                    assert_eq!((decision.proof, decision.rescored), (None, probe), "{}: the full head runs at once", screen.name());
                }
                rows = [rows[0] + decision.rescored, rows[1] + by_rungs.rescored];
                full_passes = [full_passes[0] + decision.fallback() as u32, full_passes[1] + by_rungs.fallback() as u32];
            }
        }
        // The rows of the argmax alone where the ladder takes the next rung, and 16 where it takes all of them for nothing.
        assert!(rows[0] * 3 < rows[1], "{} rows behind a probe, {} by the ladder alone", rows[0], rows[1]);
        assert!(full_passes[0] <= full_passes[1] && full_passes[0] > 5, "{full_passes:?} full passes");
    }

    #[test]
    fn behind_a_probe_a_sampler_goes_no_further_than_the_rows_it_can_keep() {
        let vocab = 2_048;
        let synth = SynthHead::generate(HeadSpec::new(vocab, 512)).unwrap();
        let head = &synth.head;
        let (ladder, probe) = ([64, 512], TwoStageHead::PROBE);
        let (mut rows, mut full_passes, mut within) = ([0, 0], [0, 0], 0);
        for bits in [4, 6] {
            let screen = QuantizedScreen::uniform(head, bits).unwrap().with_joint_radius(head).unwrap();
            let alone = TwoStageHead::new(head, &screen).unwrap().with_ladder(&ladder).unwrap();
            let probed = TwoStageHead::new(head, &screen).unwrap().with_ladder(&ladder).unwrap().with_probe(probe);
            for seed in 0..36u64 {
                let spec = [ContextSpec::peaked(), ContextSpec::typical(), ContextSpec::flat()][seed as usize % 3];
                let h = synth.context(&spec, seed).unwrap().h;
                let (full, step) = (head.logits(&h), probed.screen(&h).unwrap());
                let mut sorted = full.clone();
                sorted.sort_unstable_by(|a, b| b.total_cmp(a));
                for request in requests(seed).into_iter().filter(|r| r.temperature > 0.0) {
                    let [decision, by_rungs] = [&probed, &alone].map(|two| two.decide_with(&step, &request, Some(&full)).unwrap());
                    agrees(&decision, &full, &request);
                    // The rows whose upper bounds reach the k-th best logit and, but for a hair, the floor of `min_p`.
                    let least = request.top_k.checked_sub(1).map_or(f32::NEG_INFINITY, |k| sorted[k as usize]);
                    let least = least.max(sorted[0] + request.temperature * request.min_p.ln() - 1e-4);
                    let can = (0..vocab).filter(|&row| step.interval(row).1 as f32 >= least).count();
                    if can + probe <= ladder[1] {
                        assert!(!decision.fallback(), "{bits} bits, {request:?}: {can} rows can be kept, {decision:?}");
                        // A k-th best logit is known from the first rung with k candidates on.
                        let most = if request.top_k > 0 { (can + probe).max(ladder[0]) } else { can + probe };
                        assert!(decision.rescored <= most, "{bits} bits, {request:?}: {can} rows can be kept, {decision:?}");
                        within += 1;
                    }
                    rows = [rows[0] + decision.rescored, rows[1] + by_rungs.rescored];
                    full_passes = [full_passes[0] + decision.fallback() as u32, full_passes[1] + by_rungs.fallback() as u32];
                }
            }
        }
        assert!(within > 200, "{within} requests that the last rung is enough for");
        assert!(rows[0] * 2 < rows[1], "{} rows behind a probe, {} by the ladder alone", rows[0], rows[1]);
        assert!(full_passes[0] <= full_passes[1] && full_passes[0] > 50, "{full_passes:?} full passes");
    }

    #[test]
    fn bounds_of_other_rows_are_refused() {
        // Two heads of one shape, each with a screen of its own.
        let (vocab, dim) = (240, 16);
        let [head, other] = [31, 33].map(|seed| ExactHead::new(vocab, dim, gaussian(seed, vocab * dim)).unwrap());
        let [screen, others] = [&head, &other].map(|head| QuantizedScreen::uniform(head, 8).unwrap());
        assert!(matches!(TwoStageHead::new(&other, &screen), Err(ShortlistError::Screen(_))));
        let tier = |rows: std::ops::Range<usize>| -> Box<dyn Screen> { Box::new(QuantizedScreen::uniform_rows(&head, rows, 8).unwrap()) };
        assert!(TwoStageHead::new(&head, &TieredScreen::new(vec![tier(0..120), tier(120..240)]).unwrap()).is_ok());
        assert!(matches!(TwoStageHead::new(&head, &TieredScreen::new(vec![tier(120..240), tier(0..120)]).unwrap()), Err(ShortlistError::Screen(_))));
        // What for: a screen that does not tell its rows is taken at its word, and proves wrong tokens.
        let silent = Claims(&screen, |joint| joint);
        let misled = TwoStageHead::new(&other, &silent).unwrap().with_ladder(&[120]).unwrap();
        let steps: Vec<Vec<f32>> = (0..60).map(|seed| gaussian(500 + seed, dim)).collect();
        let wrong = steps.iter().filter(|h| {
            let decision = misled.step(h, &Request::greedy()).unwrap();
            !decision.fallback() && decision.token != Request::greedy().reference(&other.logits(h))
        });
        let wrong = wrong.count();
        assert!(wrong > 10, "{wrong} of 60 steps prove a wrong token");
        // The step of another head is refused like its screen, though its shape fits.
        let (two, theirs) = (TwoStageHead::new(&head, &screen).unwrap(), TwoStageHead::new(&other, &others).unwrap());
        let step = theirs.screen(&steps[0]).unwrap();
        assert!(matches!(two.decide(&step, &Request::greedy()), Err(ShortlistError::Shape(_))));
        assert!(matches!(two.margin_rule(&step, 10.0, 16, 512, &Request::greedy()), Err(ShortlistError::Shape(_))));
        // The step of another screen of the same head is not: its bounds are of the same logits.
        let coarse = QuantizedScreen::uniform(&head, 5).unwrap();
        let step = TwoStageHead::new(&head, &coarse).unwrap().screen(&steps[0]).unwrap();
        agrees(&two.decide(&step, &Request::greedy()).unwrap(), &head.logits(&steps[0]), &Request::greedy());
    }

    #[test]
    fn requests_and_shapes_that_make_no_sense_are_refused() {
        let (head, h) = context(21, 300, 16, 2, 30.0);
        let screen = QuantizedScreen::uniform(&head, 4).unwrap();
        let two = TwoStageHead::new(&head, &screen).unwrap();
        let other = ExactHead::new(10, 16, gaussian(1, 160)).unwrap();
        assert!(TwoStageHead::new(&other, &screen).is_err());
        assert!(TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[]).is_err());
        assert!(TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[64, 64]).is_err());
        assert!(TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[0, 4]).is_err());
        assert!(matches!(two.screen(&h[1..]), Err(ShortlistError::Shape(_))));
        let mut broken = h.clone();
        broken[3] = f32::NAN;
        assert!(matches!(two.screen(&broken), Err(ShortlistError::NonFinite)));
        let screened = two.screen(&h).unwrap();
        for bad in [
            Request { temperature: -1.0, ..Request::greedy() },
            Request { temperature: f32::NAN, ..Request::greedy() },
            Request { top_p: 0.0, ..Request::greedy() },
            Request { top_p: 1.5, ..Request::greedy() },
            Request { min_p: -0.1, ..Request::greedy() },
        ] {
            assert!(matches!(two.decide(&screened, &bad), Err(ShortlistError::Request(_))), "{bad:?}");
            assert!(two.margin_rule(&screened, 1.0, 4, 64, &bad).is_err());
        }
        assert!(two.decide_with(&screened, &Request::greedy(), Some(&[0.0; 5])).is_err());
        // A step screened for the ladder 16, 64 has no θ for a rung of 128.
        let short = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[16, 64]).unwrap();
        let long = TwoStageHead::new(&head, &screen).unwrap().with_ladder(&[16, 128]).unwrap();
        assert!(matches!(long.decide(&short.screen(&h).unwrap(), &Request::greedy()), Err(ShortlistError::Shape(_))));
        assert!(short.decide(&long.screen(&h).unwrap(), &Request::greedy()).is_ok());
        assert_eq!(two.screen_bytes(), screen.bytes_per_step());
        assert_eq!(Request::nucleus(0.7, 0.9, 4, 2), Request { temperature: 0.7, top_k: 0, top_p: 0.9, min_p: 0.0, seed: 4, position: 2 });
    }
}

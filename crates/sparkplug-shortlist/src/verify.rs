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
//!   since 9a036e7). Where neither cuts it is the normalizer `z`, the sum of the weights of the
//!   vocabulary, and the intervals bound it; where their cut lies among the safe candidates the
//!   rows left out do not enter at all. The kept count and the drawn index are monotone in that
//!   weight, so evaluating both ends of its bound brackets them.
//!   If the kept count is one number and lies in the safe prefix, the nucleus itself is proven
//!   ([`Proof::Set`]); if only the drawn token is the same at both ends, that token is proven for
//!   this seed and position ([`Proof::Draw`]).
//!
//! When no rung of the ladder certifies, the full-vocabulary pass decides. Every path returns the
//! token of `sparkplug_core::sampler::sample_logits` on the exact logits: the certificate only
//! decides how many bytes that costs.
use sparkplug_core::ids::{Position, TokenId};
use sparkplug_core::numerics::uniform_at;
use sparkplug_core::sampler::{self, sample_candidates, sample_logits};

use crate::fp::{widen, SLACK};
use crate::head::{ExactHead, TILE_ROWS};
use crate::screen::Screen;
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
    /// Bound of every exact logit left out at the last rung; `−∞` when nothing was left out.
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
    h: Vec<f64>,
    score: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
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
    /// only once the top row has been rescored, which is what a ladder is for.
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
}

/// A screen, the exact head behind it, and the candidate counts to try.
pub struct TwoStageHead<'a> {
    exact: &'a ExactHead,
    screen: &'a dyn Screen,
    ladder: Vec<usize>,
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
/// them above `theta`; `left_out` yields the `f32` interval of every row that was not rescored;
/// every exact logit outside the safe prefix is at most `theta`.
fn certify(
    sorted: &[(TokenId, f32)],
    safe: usize,
    theta: f32,
    left_out: impl Iterator<Item = (f32, f32)>,
    vocab: usize,
    request: &Request,
) -> Option<Certified> {
    if safe == 0 {
        return None;
    }
    if request.temperature == 0.0 {
        return Some(Certified { index: 0, proof: Proof::Top1, kept: (1, 1), logprob: (0.0, 0.0) });
    }
    // The sampler's weights, computed as it computes them (`sampler::weight`, the bits K14 has).
    let top = sorted[0].1 / request.temperature;
    let weight = |logit: f32| sampler::weight(logit, request.temperature, top);
    let weights: Vec<f64> = sorted.iter().map(|c| weight(c.1)).collect();
    // prefix[n]: weight of the first n entries of the sampler's order.
    let mut prefix = Vec::with_capacity(safe + 1);
    prefix.push(0.0);
    for &w in &weights[..safe] {
        prefix.push(prefix[prefix.len() - 1] + w);
    }
    let rescored: f64 = prefix[safe] + weights[safe..].iter().sum::<f64>();
    let (tail_lo, tail_hi) = left_out.fold((0.0, 0.0), |acc, (lo, hi)| (acc.0 + weight(lo), acc.1 + weight(hi)));
    let (z_lo, z_hi) = ((rescored + tail_lo) * (1.0 - SLACK), (rescored + tail_hi) * (1.0 + SLACK));
    // No entry outside the safe prefix weighs more than this.
    let beyond = weight(theta) * (1.0 + SLACK);

    // How many entries the sampler keeps, as a range: every cut is taken at its earliest and at its latest.
    let (mut keep_lo, mut keep_hi) = (vocab, vocab);
    if request.min_p > 0.0 {
        let floor = request.min_p as f64;
        let surely = weights[..safe].iter().take_while(|&&w| w >= floor * (1.0 + SLACK)).count();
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
    // The weight `min_p` and `top_k` keep, which `top_p` is measured against (`sampler::draw`):
    // the normalizer z when neither cuts; the safe prefix up to the cut when the cut lies in it, so
    // that the rows left out do not enter; bounded by the entries beyond it otherwise.
    let w1_lo = if keep_lo >= vocab { z_lo } else { prefix[keep_lo.min(safe)] * (1.0 - SLACK) };
    let w1_hi = if keep_hi >= vocab {
        z_hi
    } else if keep_hi <= safe {
        prefix[keep_hi] * (1.0 + SLACK)
    } else {
        z_hi.min((prefix[safe] + (keep_hi - safe) as f64 * beyond) * (1.0 + SLACK))
    };
    if request.top_p < 1.0 {
        // The first count whose cumulative weight reaches the mass; not within the safe prefix: `None`.
        let reached = |mass: f64, guard: f64| (1..=safe).find(|&n| prefix[n] * guard >= mass);
        // With the smallest kept weight the cut comes earliest, and beyond the safe prefix it takes one entry more at least.
        keep_lo = keep_lo.min(reached(request.top_p as f64 * w1_lo, 1.0 + SLACK).unwrap_or(safe + 1));
        // With the largest it comes latest, and beyond the safe prefix nothing is known of it.
        keep_hi = keep_hi.min(reached(request.top_p as f64 * w1_hi, 1.0 - SLACK).unwrap_or(vocab));
    }

    // The draw: the first entry whose cumulative weight exceeds u times the kept weight.
    let u = uniform_at(request.seed, request.position) as f64;
    let kept_lo = prefix[keep_lo.min(safe)] * (1.0 - SLACK);
    let mut kept_hi = if keep_hi <= safe { prefix[keep_hi] } else { w1_hi.min(prefix[safe] + (keep_hi - safe) as f64 * beyond) };
    if keep_hi > safe && request.top_p < 1.0 {
        // A nucleus that ends beyond the safe prefix stops at the first entry that reaches top_p.
        kept_hi = kept_hi.min(prefix[safe].max(request.top_p as f64 * w1_hi + beyond));
    }
    kept_hi *= 1.0 + SLACK;
    let drawn = |kept: f64, guard: f64| (0..safe).find(|&i| u * kept < prefix[i + 1] * guard);
    let (first, last) = (drawn(kept_lo, 1.0 + SLACK)?, drawn(kept_hi, 1.0 - SLACK)?);
    if first != last {
        return None;
    }
    let proof = if keep_lo == keep_hi && keep_hi <= safe { Proof::Set } else { Proof::Draw };
    let logprob = ((weights[first] / kept_hi).ln() as f32, (weights[first] / kept_lo).ln() as f32);
    Some(Certified { index: first, proof, kept: (keep_lo, keep_hi), logprob })
}

impl<'a> TwoStageHead<'a> {
    /// The candidate counts of the mission: 256, then 1,024, then 4,096.
    pub const LADDER: [usize; 3] = [256, 1024, 4096];

    /// `screen` must have been built from `exact`: the certificate is only as true as its radii.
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
        Ok(TwoStageHead { exact, screen, ladder: Self::LADDER.to_vec() })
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
        let by_upper = |a: &u32, b: &u32| upper[*b as usize].total_cmp(&upper[*a as usize]).then(a.cmp(b));
        let mut order: Vec<u32> = (0..vocab as u32).collect();
        // One row more than the last rung: its upper bound is that rung's θ.
        let ranked = vocab.min(self.ladder[self.ladder.len() - 1] + 1);
        if ranked < vocab {
            order.select_nth_unstable_by(ranked - 1, by_upper);
        }
        order[..ranked].sort_unstable_by(by_upper);
        let floor = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let needed = upper.iter().filter(|&&u| u >= floor).count();
        Ok(Screened { h, score, upper, lower, order, ranked, needed })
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
        let vocab = self.exact.vocab();
        if screened.order.len() != vocab || screened.h.len() != self.exact.dim() || full.is_some_and(|f| f.len() != vocab) {
            return Err(ShortlistError::Shape("the screened step or the full logits belong to another head".into()));
        }
        // θ of a rung is read one row behind it: the step must have been ranked that far.
        if screened.ranked < vocab.min(self.ladder[self.ladder.len() - 1] + 1) {
            return Err(ShortlistError::Shape(format!("the step was screened for a shorter ladder: {} rows ranked", screened.ranked)));
        }
        let mut candidates: Vec<(TokenId, f32)> = Vec::new();
        let (mut theta, mut best) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &rung in &self.ladder {
            let (done, m) = (candidates.len(), rung.min(vocab));
            if m <= done {
                continue;
            }
            let rows = &screened.order[done..m];
            candidates.extend(rows.iter().copied().zip(self.exact.rescore(rows, &screened.h)));
            candidates.sort_unstable_by(reference_order);
            // Monotone rounding keeps the bound: no exact f32 logit left out is above θ.
            theta = if m < vocab { screened.upper[screened.order[m] as usize] as f32 } else { f32::NEG_INFINITY };
            best = candidates[0].1;
            let safe = candidates.iter().take_while(|c| c.1 > theta).count();
            let left_out = screened.order[m..].iter().map(|&row| (screened.lower[row as usize] as f32, screened.upper[row as usize] as f32));
            if let Some(found) = certify(&candidates, safe, theta, left_out, vocab, request) {
                return Ok(Decision {
                    token: candidates[found.index].0,
                    logprob: found.logprob,
                    proof: Some(found.proof),
                    kept: found.kept,
                    rescored: m,
                    tiles: tiles(&screened.order[..m]),
                    theta,
                    best,
                });
            }
        }
        // No rung certified: the full head decides.
        let owned;
        let logits = match full {
            Some(logits) => logits,
            None => {
                owned = self.exact.logits_wide(&screened.h);
                &owned
            }
        };
        let sampled = sample_logits(logits, request.temperature, request.top_k, request.top_p, request.min_p, request.seed, request.position);
        Ok(Decision {
            token: sampled.token,
            logprob: (sampled.logprob, sampled.logprob),
            proof: None,
            kept: (1, vocab),
            rescored: candidates.len(),
            tiles: tiles(&screened.order[..candidates.len()]),
            theta,
            best,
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
        let vocab = self.exact.vocab();
        let best = screened.score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let by_score = |a: &u32, b: &u32| screened.score[*b as usize].total_cmp(&screened.score[*a as usize]).then(a.cmp(b));
        let mut rows: Vec<u32> = (0..vocab as u32).collect();
        let floor = floor.clamp(1, vocab);
        if floor < vocab {
            rows.select_nth_unstable_by(floor - 1, by_score);
        }
        let (kept, others) = rows.split_at(floor);
        let mut chosen = kept.to_vec();
        chosen.extend(others.iter().copied().filter(|&row| screened.score[row as usize] >= best - margin));
        if chosen.len() > cap {
            return Ok(None);
        }
        let candidates: Vec<(TokenId, f32)> = chosen.iter().copied().zip(self.exact.rescore(&chosen, &screened.h)).collect();
        let sampled = sample_candidates(&candidates, request.temperature, request.top_k, request.top_p, request.min_p, request.seed, request.position);
        Ok(Some((sampled.token, chosen.len())))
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
    use crate::screen::{ExactRows, QuantizedScreen};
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

    /// Checks one decision against the full head and returns it.
    fn check(two: &TwoStageHead<'_>, head: &ExactHead, h: &[f32], request: &Request) -> Decision {
        let full = head.logits(h);
        let decision = two.step(h, request).unwrap();
        let reference = sample_logits(&full, request.temperature, request.top_k, request.top_p, request.min_p, request.seed, request.position);
        assert_eq!(decision.token, reference.token, "{request:?}: {decision:?}");
        assert_eq!(decision.token, request.reference(&full));
        assert!(
            decision.logprob.0 <= reference.logprob + 1e-5 && reference.logprob <= decision.logprob.1 + 1e-5,
            "{request:?}: log-probability {} outside {:?}",
            reference.logprob,
            decision.logprob
        );
        if request.temperature > 0.0 {
            let kept = reference_kept(&full, request);
            assert!(decision.kept.0 <= kept && kept <= decision.kept.1, "{request:?}: the sampler keeps {kept}, the decision says {:?}", decision.kept);
            if decision.proof == Some(Proof::Set) {
                assert_eq!(decision.kept, (kept, kept));
            }
        } else if !decision.fallback() {
            assert_eq!((decision.proof, decision.kept), (Some(Proof::Top1), (1, 1)));
            assert!(decision.margin() > 0.0);
        }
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
            for request in requests(seed) {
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
            // With every row rescored the kept set is proven too.
            let decision = check(&whole, &head, &h, &request);
            let want = if request.temperature == 0.0 { Proof::Top1 } else { Proof::Set };
            assert_eq!(decision.proof, Some(want), "{request:?}: {decision:?}");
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
            }
        }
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
        for request in requests(4) {
            check(&two, &head, &h, &request);
        }
        // More such rows than the last rung holds: θ is +∞, no candidate is safe, the full head decides.
        let many: Vec<usize> = (0..100).collect();
        let unbounded = Unbounded(&screen, &many);
        let two = TwoStageHead::new(&head, &unbounded).unwrap().with_ladder(&[8, 64]).unwrap();
        for request in requests(4) {
            let decision = check(&two, &head, &h, &request);
            assert!(decision.fallback() && decision.theta == f32::INFINITY, "{request:?}: {decision:?}");
        }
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
        // No margin: the floor alone.
        let (token, candidates) = two.margin_rule(&screened, 0.0, 16, 512, &request).unwrap().unwrap();
        assert_eq!((token, candidates), (request.reference(&full), 16));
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

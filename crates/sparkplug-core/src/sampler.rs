//! Sampling (ARCHITECTURE.md §3.5, CUDA_KERNELS.md K14). One algorithm, used by the in-graph
//! sampler of the reference backend and by `HostSampler`, so both pick the same token from the
//! same distribution and seed.
//!
//! [`kept_candidates`] and [`draw`] say what is sampled: they sort what `min_p` keeps. On the host
//! that can be the whole vocabulary, and sorting 262,144 logits for every row took longer than
//! anything else there. [`RowSampler`] finds the same token, and the same log-probability, without
//! the sort, and so does [`model_logprobs`] for the most likely tokens of a row.
use std::collections::HashMap;

use smallvec::SmallVec;

use crate::backend::{SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, TokenId};
use crate::numerics::{exp64, uniform_at, EXP64_FACTORIALS, EXP64_INV_LN2, EXP64_LN2_HI, EXP64_LN2_LO};

/// The smallest `min_p` with which non-greedy sampling may take its tokens from the Q2 screen's
/// candidates (CUDA_KERNELS.md K13, eligibility): a token `min_p` would keep is then within
/// `ln(1/0.005) = 5.3` logits of the best one, well inside the screen's margin.
pub const SCREEN_MIN_P: f32 = 0.005;

/// Per-request sampling parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    /// Subtracted once from the logit of every token emitted so far (OpenAI).
    pub presence_penalty: f32,
    /// Subtracted from the logit of a token once per time it was emitted so far (OpenAI).
    pub frequency_penalty: f32,
    /// Divides the positive logits (multiplies the others) of every token of the prompt or
    /// emitted so far; 1 is off.
    pub repetition_penalty: f32,
    pub logit_bias: Vec<(TokenId, f32)>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logit_bias: vec![],
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        SamplingParams::default()
    }
    pub fn validate(&self) -> Result<(), String> {
        if !(self.temperature >= 0.0 && self.temperature.is_finite()) {
            return Err("temperature must be finite and ≥ 0".into());
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err("top_p must be in (0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err("min_p must be in [0, 1]".into());
        }
        if !(self.repetition_penalty > 0.0 && self.repetition_penalty.is_finite()) {
            return Err("repetition_penalty must be finite and > 0".into());
        }
        if !(self.presence_penalty.is_finite() && self.frequency_penalty.is_finite()) {
            return Err("presence_penalty and frequency_penalty must be finite".into());
        }
        if self.logit_bias.iter().any(|b| !b.1.is_finite()) {
            return Err("logit_bias values must be finite".into());
        }
        Ok(())
    }
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repetition_penalty != 1.0
    }
    /// What K14 samples in the graph, and what the Q2 screen may serve (the same rule,
    /// CUDA_KERNELS.md K13/K14): temperature 0, or 0 < temperature ≤ 1 with `min_p ≥ 0.005`; no
    /// logprobs, logit bias or penalties. Anything else is the host sampler's, from full logits.
    pub fn in_graph(&self, logprobs: Option<u8>) -> bool {
        logprobs.is_none()
            && self.logit_bias.is_empty()
            && !self.has_penalties()
            && (self.temperature == 0.0 || (self.temperature <= 1.0 && self.min_p >= SCREEN_MIN_P))
    }
}

/// Where sampling happens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerSite {
    InGraph,
    Host,
}

/// The sampled token of one row, with its log-probability under the sampling distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampled {
    pub token: TokenId,
    pub logprob: f32,
}

/// Logits of the rows of one step, read in place.
#[derive(Debug, Clone, Copy)]
pub struct LogitRows<'a> {
    pub data: &'a [f32],
    pub vocab: usize,
}

impl<'a> LogitRows<'a> {
    pub fn rows(&self) -> usize {
        self.data.len() / self.vocab.max(1)
    }
    pub fn row(&self, r: usize) -> &'a [f32] {
        &self.data[r * self.vocab..(r + 1) * self.vocab]
    }
}

/// The tokens before row 0 of the rows being sampled: what the penalties count.
#[derive(Debug, Clone, Copy, Default)]
pub struct History<'a> {
    pub prompt: &'a [TokenId],
    /// The tokens emitted so far (the input token of row 0 is the last one).
    pub emitted: &'a [TokenId],
}

pub trait Sampler: Send {
    fn supports(&self, p: &SamplingParams, logprobs: Option<u8>) -> bool;
    fn site(&self) -> SamplerSite;
    /// Whether a request that only scores supplied token IDs can skip calling this sampler.
    fn can_skip_draws(&self) -> bool {
        false
    }
    /// Writes the per-request fields of the step control block.
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl);
    /// Host site only: one token per row. The rows are consecutive positions of one window, so
    /// row `r` is sampled as if the tokens sampled for the rows before it had been emitted —
    /// which is the case whenever verification keeps row `r` at all.
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>) -> SmallVec<[Sampled; 4]>;
    /// The tokens of [`sample`](Self::sample) without their log-probabilities, which can take less
    /// time: what a step of the engine asks for.
    fn tokens(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>) -> SmallVec<[TokenId; 8]> {
        self.sample(logits, positions, history).iter().map(|s| s.token).collect()
    }
    /// Host site only: a token for one row from those of `mask` alone ([`RowSampler::token_among`]), as
    /// bias and penalties leave their logits. `None` if the mask has none.
    fn token_among(&mut self, logits: &[f32], mask: &[u64], position: Position, history: History<'_>) -> Option<TokenId>;
}

/// The weight of a logit relative to the best one at temperature `t`: `exp(logit/t − best/t)`,
/// in the operations K14 repeats on a device (single-precision quotient and difference, then
/// [`exp64`]), so that every site weighs a logit with the same bits.
#[inline]
pub fn weight(logit: f32, t: f32, best_over_t: f32) -> f64 {
    exp64((logit / t - best_over_t) as f64)
}

/// A candidate `min_p` kept: its id, its logit and its weight.
pub type Kept = (TokenId, f32, f64);

/// The greedy pick of `cands`: the largest logit, ties to the lower id.
pub(crate) fn best_of(cands: impl Iterator<Item = (TokenId, f32)>) -> Option<(TokenId, f32)> {
    cands.reduce(|best, c| if c.1 > best.1 || (c.1 == best.1 && c.0 < best.0) { c } else { best })
}

/// What `min_p` keeps of `cands` at temperature `t > 0`: the candidates of weight
/// `w = exp((logit − logit_max)/t) ≥ min_p` (that is `p ≥ min_p·p_max`; all of them at
/// `min_p = 0`), in order of logit (descending, ties by id), each with its weight. The best
/// candidate always stays, so the list is empty only if `cands` is.
pub fn kept_candidates(cands: impl Iterator<Item = (TokenId, f32)> + Clone, temperature: f32, min_p: f32) -> Vec<Kept> {
    let Some(best) = best_of(cands.clone()) else { return vec![] };
    let m = best.1 / temperature;
    let mut c: Vec<Kept> = cands.map(|(id, l)| (id, l, weight(l, temperature, m))).filter(|x| min_p <= 0.0 || x.2 >= min_p as f64).collect();
    if c.is_empty() {
        c.push((best.0, best.1, weight(best.1, temperature, m)));
    }
    sort_kept(&mut c);
    c
}

/// By logit descending, ties by id ascending: a total order, so the list is the same whatever
/// order the candidates came in.
fn sort_kept(c: &mut [Kept]) {
    c.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
}

/// The draw over what `min_p` kept (in [`kept_candidates`]' order) for the token at `position`:
/// `top_k` keeps the first k, `top_p` the shortest prefix whose share of the kept weight reaches
/// `top_p`, and the token is the inverse-CDF draw over what is left, with the Philox variate of
/// `(seed, position)`. Sums run front to back in double precision; K14 on a device adds the same
/// numbers in the same order.
pub fn draw(kept: &[Kept], top_k: u32, top_p: f32, seed: u64, position: Position) -> Sampled {
    let (pick, z) = walk(kept.len(), |i| kept[i].2, top_k, top_p, uniform_at(seed, position));
    Sampled { token: kept[pick].0, logprob: (kept[pick].2 / z).ln() as f32 }
}

/// The walk of [`draw`] over `n` weights in order, for the variate `u`: which one is drawn, and the
/// sum of those it was drawn from.
fn walk(n: usize, weight: impl Fn(usize) -> f64, top_k: u32, top_p: f32, u: f32) -> (usize, f64) {
    assert!(n > 0);
    /// The first of `n` at which the sum so far passes, or the last.
    fn first(n: usize, weight: &impl Fn(usize) -> f64, passes: impl Fn(f64) -> bool) -> usize {
        let mut cum = 0.0f64;
        for i in 0..n {
            cum += weight(i);
            if passes(cum) {
                return i;
            }
        }
        n - 1
    }
    let sum = |n: usize| (0..n).fold(0.0f64, |z, i| z + weight(i));
    let mut keep = if top_k > 0 { n.min(top_k as usize) } else { n };
    if top_p < 1.0 {
        let bound = top_p as f64 * sum(keep);
        keep = 1 + first(keep, &weight, |cum| cum >= bound);
    }
    let z = sum(keep);
    let u = u as f64 * z;
    (first(keep, &weight, |cum| u < cum), z)
}

/// Samples one token from `(id, logit)` candidates for the token at `position`.
///
/// Temperature 0: argmax, ties to the lower id. Otherwise [`kept_candidates`] (`min_p`), then
/// [`draw`] (`top_k`, `top_p`, the inverse-CDF draw).
///
/// After `min_p`, every quantity is a function of the kept candidates alone. A candidate list
/// that holds every token `min_p` keeps therefore samples exactly what the full vocabulary
/// samples: the Q2 screen's exactness argument (ARCHITECTURE.md §9.3) holds bit for bit.
pub fn sample_candidates(cands: &[(TokenId, f32)], temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64, position: Position) -> Sampled {
    assert!(!cands.is_empty());
    let cands = cands.iter().copied();
    if temperature == 0.0 {
        return Sampled { token: best_of(cands).unwrap().0, logprob: 0.0 };
    }
    draw(&kept_candidates(cands, temperature, min_p), top_k, top_p, seed, position)
}

/// Samples from a full logit row: [`sample_candidates`] with token `i` as candidate `i`, by
/// [`RowSampler`].
pub fn sample_logits(logits: &[f32], temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64, position: Position) -> Sampled {
    RowSampler::default().sample(logits, &SamplingParams { temperature, top_k, top_p, min_p, seed, ..Default::default() }, position)
}

/// K14's sample of the row at `position`, with the parameters of the control block:
/// [`sample_candidates`] unless `min_p` keeps more than `keep_max` tokens at a temperature above
/// 0 (`backend::SPK_SV_KEEP_MAX`, the working set of the device kernel) — then the greedy token,
/// and `false`.
pub fn sample_bounded(cands: impl Iterator<Item = (TokenId, f32)> + Clone, ctl: &SpkStepCtl, position: Position, keep_max: u32) -> (TokenId, bool) {
    let greedy = || best_of(cands.clone()).expect("no candidates to sample from").0;
    if ctl.temperature == 0.0 {
        return (greedy(), true);
    }
    let kept = kept_candidates(cands.clone(), ctl.temperature, ctl.min_p);
    if kept.len() > keep_max as usize {
        return (greedy(), false);
    }
    (draw(&kept, ctl.top_k, ctl.top_p, ctl.request_seed, position).token, true)
}

/// Values taken at a time by the loops a compiler turns into vector instructions.
const LANES: usize = 16;
/// Tokens weighed at a time.
const BLOCK: usize = 256;

/// The largest of `row`.
fn largest(row: &[f32]) -> f32 {
    let larger = |a: f32, b: f32| if b > a { b } else { a };
    let mut most = [f32::NEG_INFINITY; LANES];
    let blocks = row.chunks_exact(LANES);
    let rest = blocks.remainder();
    for block in blocks {
        for (m, &l) in most.iter_mut().zip(block) {
            *m = larger(*m, l);
        }
    }
    most.iter().chain(rest).fold(f32::NEG_INFINITY, |a, &b| larger(a, b))
}

/// Calls `found` with every index of `row` for which `is` holds, in order, until it returns false.
/// Made for rows with few of them.
#[inline(always)]
fn each<T: Copy>(row: &[T], is: impl Fn(T) -> bool, mut found: impl FnMut(usize) -> bool) {
    for (b, block) in row.chunks(4 * LANES).enumerate() {
        if block.iter().fold(false, |any, &x| any | is(x)) {
            for (i, &x) in block.iter().enumerate() {
                if is(x) && !found(b * 4 * LANES + i) {
                    return;
                }
            }
        }
    }
}

/// The tokens of one word of a mask that are among the first `n`, as places in the word.
fn places(word: u64, n: usize) -> impl Iterator<Item = usize> {
    let mut left = if n < 64 { word & ((1 << n) - 1) } else { word };
    std::iter::from_fn(move || {
        let at = (left != 0).then(|| left.trailing_zeros() as usize);
        left &= left.wrapping_sub(1);
        at
    })
}

/// Calls `look` with every word of `mask` that has a token of the vocabulary, with the logits for its bits
/// and the first of these tokens.
#[inline(always)]
fn each_word(row: &[f32], mask: &[u64], mut look: impl FnMut(usize, &[f32; 64], u64)) {
    /// Words looked at together: most masks have few tokens.
    const SOME: usize = 8;
    for (s, (row, words)) in row.chunks(SOME * 64).zip(mask.chunks(SOME)).enumerate() {
        if words.iter().fold(0, |any, word| any | word) == 0 {
            continue;
        }
        for (w, (logits, &word)) in row.chunks(64).zip(words).enumerate().filter(|(_, (_, word))| **word != 0) {
            let first = (s * SOME + w) * 64;
            if let Ok(block) = logits.try_into() {
                look(first, block, word);
            } else {
                let mut block = [f32::NEG_INFINITY; 64];
                block[..logits.len()].copy_from_slice(logits);
                look(first, &block, word & ((1 << logits.len()) - 1));
            }
        }
    }
}

/// Where the logits are for which `is` holds, as bits: the way a mask has its tokens.
#[inline(always)]
fn bits_of(block: &[f32; 64], is: impl Fn(f32) -> bool) -> u64 {
    block.chunks_exact(LANES).enumerate().fold(0, |all, (i, some)| {
        let mut bits = [0u16; LANES];
        for (place, (bit, &l)) in bits.iter_mut().zip(some).enumerate() {
            *bit = if is(l) { 1 << place } else { 0 };
        }
        all | (bits.iter().fold(0, |some, bit| some | bit) as u64) << (i * LANES)
    })
}

/// The `nth` token of a mask.
fn token_of(mask: &[u64], mut nth: usize) -> Option<TokenId> {
    let word = mask.iter().position(|w| {
        let n = w.count_ones() as usize;
        let here = nth < n;
        nth -= if here { 0 } else { n };
        here
    })?;
    places(mask[word], 64).nth(nth).map(|at| (word * 64 + at) as TokenId)
}

/// The `nth` token, by id, whose logit is `l`.
fn token_at(row: &[f32], l: f32, mut nth: usize) -> TokenId {
    let mut at = 0;
    each(
        row,
        |x| x == l,
        |i| {
            at = i;
            nth = nth.wrapping_sub(1);
            nth != usize::MAX
        },
    );
    at as TokenId
}

/// The `n` largest logits of `row` with their tokens, in [`kept_candidates`]' order, into `out`.
fn largest_n(row: &[f32], n: usize, out: &mut Vec<(TokenId, f32)>) {
    out.clear();
    let n = n.min(row.len());
    if n == 0 {
        return;
    }
    out.extend(row[..n].iter().enumerate().map(|(i, &l)| (i as TokenId, l)));
    out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    let mut last = out[n - 1].1;
    for (b, block) in row[n..].chunks(4 * LANES).enumerate() {
        if !block.iter().fold(false, |any, &l| any | (l > last)) {
            continue;
        }
        for (i, &l) in block.iter().enumerate() {
            // One as large as the last of them has a higher id: it stays out.
            if l > last {
                out.pop();
                let at = out.partition_point(|x| x.1 >= l);
                out.insert(at, ((n + b * 4 * LANES + i) as TokenId, l));
                last = out[n - 1].1;
            }
        }
    }
}

/// [`exp64`] of every `x`, bit for bit where `x ≥ −700`; what is below counts as −700, whose
/// `e^x` changes no sum of 1 and more. There is no branch in it, so it runs several at a time.
fn exp64_block(x: &[f32], out: &mut [f64]) {
    /// `1/n!`, highest degree first.
    const C: [f64; 14] = {
        let (mut c, mut i) = ([0.0; 14], 0);
        while i < 14 {
            c[i] = 1.0 / EXP64_FACTORIALS[13 - i];
            i += 1;
        }
        c
    };
    for (o, &x) in out.iter_mut().zip(x) {
        let x = x as f64;
        let x = if x > -700.0 { x } else { -700.0 };
        let k = (x * EXP64_INV_LN2 + 0.5).floor();
        let r = (x - k * EXP64_LN2_HI) - k * EXP64_LN2_LO;
        let mut p = C[0];
        for c in &C[1..] {
            p = p * r + c;
        }
        // One scaling, exact: the power of two and the result are normal numbers.
        *o = p * f64::from_bits(((k as i64 + 1023) as u64) << 52);
    }
}

/// Sums of the same weights in two orders. Adding `n` numbers that are not negative one after the
/// other is off by at most `(n − 1) u / (1 − (n − 1) u)` of the sum, with `u = 2⁻⁵³`, whatever the
/// order; two such sums are apart by at most twice that. A decision that comes out the same at
/// both ends of what this allows is the one the other order comes to.
#[derive(Clone, Copy)]
struct Near(f64);

impl Near {
    /// For `n` weights, each within a few units in the last place of the other sum's: three times
    /// `n u`, for the two sums and what one of them takes to add its parts up.
    fn of(n: usize) -> Near {
        Near(1.5 * n as f64 * f64::EPSILON + 1e-14)
    }
    fn low(self, x: f64) -> f64 {
        x * (1.0 - self.0)
    }
    fn high(self, x: f64) -> f64 {
        x * (1.0 + self.0)
    }
}

/// A list of up to this many tokens is sorted. It takes less time than weighing a vocabulary.
const SHORT: usize = 4_096;
/// The largest `top_k` whose tokens are picked one by one.
const TOP_K_PICKED: usize = 256;
/// A weight below this one changes no sum of 1 and more: it is less than half a unit in the last
/// place. The best token has the weight 1 and comes first.
const NO_WEIGHT: f64 = 1.0 / (1u64 << 54) as f64;
/// Buckets of [`RowSampler::select`]: 1/64 wide in `(best logit − logit) / temperature`. The last
/// one takes all from 32 on, which weigh less than 1.3e-14 each.
const BUCKETS: usize = 2_048;
const BUCKETS_PER_NAT: f32 = 64.0;

/// Samples rows of logits of a whole vocabulary without sorting them, and keeps its memory from
/// one row to the next.
///
/// What it returns is what [`kept_candidates`] and [`draw`] return, bit for bit:
///
/// - tokens that weigh less than [`NO_WEIGHT`] are left out, and a list that is [`SHORT`] then, or
///   the first `top_k`, is sorted as it is there;
/// - otherwise [`token`](Self::token) adds the weights up by buckets and sorts the bucket the draw
///   falls into. The sums run in another order than there, and [`Near`] bounds what that can change:
///   a draw within that of the border between two tokens is made as below. For 262,144 tokens the
///   bound is 9e-11 of a sum, which leaves fewer than one row in 10,000 to that;
/// - a log-probability needs the very sum: [`sample`](Self::sample) adds the weights up in their
///   order, from the logits in the order of a radix sort. Equal logits weigh the same, so it does
///   without the tokens and looks up the one drawn.
#[derive(Debug, Clone, Default)]
pub struct RowSampler {
    kept: Vec<Kept>,
    top: Vec<(TokenId, f32)>,
    /// The bucket of every token, and the weight and the number of the tokens in each bucket.
    bucket: Vec<u16>,
    mass: Vec<f64>,
    count: Vec<u32>,
    /// Logits as numbers whose order is the reverse, and room to sort them.
    keys: Vec<u32>,
    spare: Vec<u32>,
    weights: Vec<f64>,
    /// The logits of the tokens of a mask, one after the other, and the tokens where these are only the
    /// ones near the best.
    allowed: Vec<f32>,
    near: Vec<TokenId>,
}

impl RowSampler {
    /// The token at `position` and its log-probability in the distribution it was drawn from.
    pub fn sample(&mut self, logits: &[f32], p: &SamplingParams, position: Position) -> Sampled {
        match self.few(logits, p) {
            Few::Greedy(token) => Sampled { token, logprob: 0.0 },
            Few::Kept(top_k) => draw(&self.kept, top_k, p.top_p, p.seed, position),
            Few::No(best_over_t) => self.in_order(logits, p, best_over_t, position),
        }
    }

    /// The token at `position`: that of [`sample`](Self::sample), without the sort of the logits.
    pub fn token(&mut self, logits: &[f32], p: &SamplingParams, position: Position) -> TokenId {
        match self.few(logits, p) {
            Few::Greedy(token) => token,
            Few::Kept(top_k) => draw(&self.kept, top_k, p.top_p, p.seed, position).token,
            Few::No(best_over_t) => {
                let selected = self.select(logits, p, best_over_t, position);
                selected.unwrap_or_else(|| self.in_order(logits, p, best_over_t, position).token)
            }
        }
    }

    /// The token at `position` drawn from the tokens of `mask`, as [`token`](Self::token) draws from all
    /// of them: `min_p` and `top_p` are relative to the best one of the mask. Bit `t % 64` of word `t / 64`
    /// is token `t`'s. `None` if there is none.
    pub fn token_among(&mut self, logits: &[f32], mask: &[u64], p: &SamplingParams, position: Position) -> Option<TokenId> {
        let mut allowed = std::mem::take(&mut self.allowed);
        allowed.clear();
        if p.temperature == 0.0 || p.min_p > 0.0 {
            // Inside a string nearly the whole vocabulary is allowed, and few tokens of it are near the best.
            self.near_the_best(logits, mask, p, &mut allowed);
            let nth = (!allowed.is_empty()).then(|| self.token(&allowed, p, position) as usize);
            self.allowed = allowed;
            return Some(self.near[nth?]);
        }
        for (&word, logits) in mask.iter().zip(logits.chunks(64)) {
            match word {
                0 => {}
                u64::MAX => allowed.extend_from_slice(logits),
                _ => allowed.extend(places(word, logits.len()).map(|i| logits[i])),
            }
        }
        // They are in the order of the vocabulary, so equal logits come out in the same order, too.
        let nth = (!allowed.is_empty()).then(|| self.token(&allowed, p, position) as usize);
        self.allowed = allowed;
        token_of(mask, nth?)
    }

    /// The tokens of `mask` that weigh `min_p` or more beside the best of them, or that one alone at a
    /// temperature of 0: into `near`, and their logits into `out`. What a sampler draws from these it draws
    /// from all. None if the mask has none.
    fn near_the_best(&mut self, logits: &[f32], mask: &[u64], p: &SamplingParams, out: &mut Vec<f32>) {
        let (mut best, mut token) = (f32::NEG_INFINITY, None);
        each_word(logits, mask, |first, block, word| {
            // Of tokens that are all ruled out, the first.
            token = token.or((word != 0).then(|| first + word.trailing_zeros() as usize));
            for i in places(word & bits_of(block, |l| l > best), 64) {
                if block[i] > best {
                    (best, token) = (block[i], Some(first + i));
                }
            }
        });
        self.near.clear();
        let best_over_t = best / p.temperature;
        if p.temperature == 0.0 || !best_over_t.is_finite() {
            self.near.extend(token.map(|t| t as TokenId));
            out.extend(token.map(|_| best));
            return;
        }
        let from = floor_logit(best_over_t, p.temperature, NO_WEIGHT.max(p.min_p as f64));
        each_word(logits, mask, |first, block, word| {
            for i in places(word & bits_of(block, |l| l >= from), 64) {
                self.near.push((first + i) as TokenId);
                out.push(block[i]);
            }
        });
    }

    /// The tokens to draw from, if they are few.
    fn few(&mut self, logits: &[f32], p: &SamplingParams) -> Few {
        assert!(!logits.is_empty());
        let (t, best) = (p.temperature, largest(logits));
        let best_over_t = best / t;
        // At a temperature so small that logits overflow, nothing but the best one is left.
        if t == 0.0 || !best_over_t.is_finite() {
            return Few::Greedy(token_at(logits, best, 0));
        }
        let kept = |l: f32| Some(weight(l, t, best_over_t)).filter(|&w| p.min_p <= 0.0 || w >= p.min_p as f64);
        let (from, list) = (floor_logit(best_over_t, t, NO_WEIGHT.max(p.min_p as f64)), &mut self.kept);
        list.clear();
        each(
            logits,
            |l| l >= from,
            |i| {
                list.extend(kept(logits[i]).map(|w| (i as TokenId, logits[i], w)));
                list.len() <= SHORT
            },
        );
        if list.len() <= SHORT {
            sort_kept(list);
            return Few::Kept(p.top_k);
        }
        if p.min_p <= 0.0 && (1..=TOP_K_PICKED as u32).contains(&p.top_k) {
            largest_n(logits, p.top_k as usize, &mut self.top);
            list.clear();
            list.extend(self.top.iter().map(|&(id, l)| (id, l, weight(l, t, best_over_t))));
            return Few::Kept(0);
        }
        Few::No(best_over_t)
    }

    /// What [`kept_candidates`] keeps of all the tokens, but only those near enough to the best one are weighed.
    /// Nothing if the best logit over the temperature overflows.
    pub(crate) fn kept(&mut self, logits: &[f32], p: &SamplingParams) -> &[Kept] {
        let (t, best_over_t) = (p.temperature, largest(logits) / p.temperature);
        let (from, list) = (floor_logit(best_over_t, t, p.min_p as f64), &mut self.kept);
        list.clear();
        each(
            logits,
            |l| l >= from,
            |i| {
                let w = weight(logits[i], t, best_over_t);
                list.extend((w >= p.min_p as f64).then_some((i as TokenId, logits[i], w)));
                true
            },
        );
        sort_kept(list);
        list
    }

    /// The token, from the weights added up by buckets; `None` where the order of a sum may matter.
    fn select(&mut self, logits: &[f32], p: &SamplingParams, best_over_t: f32, position: Position) -> Option<TokenId> {
        self.weigh(logits, p, best_over_t);
        let near = Near::of(logits.len());
        let row = Row { logits, t: p.temperature, best_over_t };
        let kept: usize = self.count.iter().map(|&n| n as usize).sum();
        if p.top_k > 0 && (p.top_k as usize) < kept {
            // The buckets that hold the first k.
            let mut n = 0;
            let last = self.count.iter().position(|&c| {
                n += c as usize;
                n >= p.top_k as usize
            })?;
            self.collect(row, |b| b <= last);
            return Some(draw(&self.kept, p.top_k, p.top_p, p.seed, position).token);
        }
        let mut z: f64 = self.mass.iter().sum();
        if p.top_p < 1.0 {
            let bound = p.top_p as f64 * z;
            let (last, nth, cum) = self.crossing(row, near, bound)?;
            let n = self.count[..last].iter().map(|&n| n as usize).sum::<usize>() + nth + 1;
            if n <= SHORT {
                self.collect(row, |b| b <= last);
                self.kept.truncate(n);
                return Some(draw(&self.kept, 0, 1.0, p.seed, position).token);
            }
            z = cum;
        }
        let (_, nth, _) = self.crossing(row, near, uniform_at(p.seed, position) as f64 * z)?;
        Some(self.kept[nth].0)
    }

    /// Puts every token `min_p` keeps into its bucket.
    fn weigh(&mut self, logits: &[f32], p: &SamplingParams, best_over_t: f32) {
        self.bucket.resize(logits.len(), 0);
        self.mass.clear();
        self.mass.resize(BUCKETS, 0.0);
        self.count.clear();
        self.count.resize(BUCKETS, 0);
        let (t, min_p) = (p.temperature, p.min_p as f64);
        let (mut below, mut weights) = ([0f32; BLOCK], [0f64; BLOCK]);
        for (block, buckets) in logits.chunks(BLOCK).zip(self.bucket.chunks_mut(BLOCK)) {
            for (d, &l) in below.iter_mut().zip(block) {
                *d = l / t - best_over_t;
            }
            let below = &below[..block.len()];
            for (b, &d) in buckets.iter_mut().zip(below) {
                let at = -d * BUCKETS_PER_NAT;
                *b = (if at < (BUCKETS - 1) as f32 { at } else { (BUCKETS - 1) as f32 }) as u32 as u16;
            }
            exp64_block(below, &mut weights);
            for (b, &w) in buckets.iter_mut().zip(&weights) {
                if w < min_p {
                    *b = u16::MAX;
                } else {
                    self.mass[*b as usize] += w;
                    self.count[*b as usize] += 1;
                }
            }
        }
    }

    /// The tokens of the buckets `of`, sorted, into `kept`.
    fn collect(&mut self, row: Row<'_>, of: impl Fn(usize) -> bool) {
        let kept = &mut self.kept;
        kept.clear();
        each(
            &self.bucket,
            |b| b != u16::MAX && of(b as usize),
            |i| {
                let l = row.logits[i];
                kept.push((i as TokenId, l, weight(l, row.t, row.best_over_t)));
                true
            },
        );
        sort_kept(kept);
    }

    /// Where the sum of the weights in order passes `bound`: the bucket, which token of it, and the
    /// sum with that token. The tokens of the bucket are in `kept` then, in order.
    fn crossing(&mut self, row: Row<'_>, near: Near, bound: f64) -> Option<(usize, usize, f64)> {
        let (low, high) = (near.low(bound), near.high(bound));
        let mut before = 0.0;
        let bucket = self.mass.iter().position(|&m| {
            let passes = near.high(before + m) >= low;
            before += if passes { 0.0 } else { m };
            passes
        })?;
        if bucket == BUCKETS - 1 {
            return None;
        }
        self.collect(row, |b| b == bucket);
        let mut cum = before;
        for (nth, k) in self.kept.iter().enumerate() {
            cum += k.2;
            if near.low(cum) > high {
                return Some((bucket, nth, cum));
            }
            if near.high(cum) >= low {
                return None;
            }
        }
        None
    }

    /// [`draw`] over all the weights in their order.
    fn in_order(&mut self, logits: &[f32], p: &SamplingParams, best_over_t: f32, position: Position) -> Sampled {
        let t = p.temperature;
        let from = floor_logit(best_over_t, t, NO_WEIGHT.max(p.min_p as f64));
        self.keys.clear();
        self.keys.extend(logits.iter().filter(|&&l| l >= from).map(|&l| key_of(l)));
        sort_keys(&mut self.keys, &mut self.spare);
        self.weights.clear();
        self.weights.resize(self.keys.len(), 0.0);
        let mut below = [0f32; BLOCK];
        for (keys, weights) in self.keys.chunks(BLOCK).zip(self.weights.chunks_mut(BLOCK)) {
            for (d, &k) in below.iter_mut().zip(keys) {
                *d = logit_of(k) / t - best_over_t;
            }
            exp64_block(&below[..keys.len()], weights);
        }
        if p.min_p > 0.0 {
            let mut n = 0;
            for i in 0..self.keys.len() {
                if self.weights[i] >= p.min_p as f64 {
                    (self.keys[n], self.weights[n]) = (self.keys[i], self.weights[i]);
                    n += 1;
                }
            }
            self.keys.truncate(n);
        }
        let (pick, z) = walk(self.keys.len(), |i| self.weights[i], p.top_k, p.top_p, uniform_at(p.seed, position));
        let key = self.keys[pick];
        let nth = pick - self.keys[..pick].partition_point(|&k| k < key);
        Sampled { token: token_at(logits, logit_of(key), nth), logprob: (self.weights[pick] / z).ln() as f32 }
    }
}

/// What [`RowSampler::few`] found.
enum Few {
    Greedy(TokenId),
    /// The tokens are in `RowSampler::kept`, and this is the `top_k` still to apply.
    Kept(u32),
    /// They are too many. The best logit over the temperature.
    No(f32),
}

/// A row, and what [`weight`] takes besides a logit.
#[derive(Clone, Copy)]
struct Row<'a> {
    logits: &'a [f32],
    t: f32,
    best_over_t: f32,
}

/// A logit below which every weight is less than `least`. Not the largest such: the slack covers
/// the rounding of [`weight`]'s quotient and difference and of this function.
fn floor_logit(best_over_t: f32, t: f32, least: f64) -> f32 {
    let (m, d) = (best_over_t as f64, least.ln());
    let slack = 1e-3 + 1e-6 * (m.abs() + d.abs());
    let l = (m + d - slack) * t as f64;
    (l - 1e-6 * l.abs()) as f32
}

/// A number for a logit whose order is the reverse; −0 and 0 have one.
fn key_of(l: f32) -> u32 {
    let b = (l + 0.0).to_bits();
    // Sign and magnitude to the order of whole numbers, turned round.
    if b >> 31 == 1 {
        b
    } else {
        !(b | 1 << 31)
    }
}

fn logit_of(key: u32) -> f32 {
    f32::from_bits(if key >> 31 == 1 { key } else { !(key | 1 << 31) })
}

/// Sorts `keys`, by 11 bits at a time from the lowest.
fn sort_keys(keys: &mut Vec<u32>, spare: &mut Vec<u32>) {
    const BITS: u32 = 11;
    const DIGITS: usize = 1 << BITS;
    let digit = |k: u32, pass: u32| (k >> (pass * BITS)) as usize & (DIGITS - 1);
    let mut starts = vec![0u32; 3 * DIGITS];
    for &k in keys.iter() {
        for pass in 0..3 {
            starts[pass as usize * DIGITS + digit(k, pass)] += 1;
        }
    }
    spare.resize(keys.len(), 0);
    for (pass, starts) in starts.chunks_exact_mut(DIGITS).enumerate() {
        if starts.iter().any(|&n| n as usize == keys.len()) {
            continue;
        }
        let mut at = 0;
        for s in starts.iter_mut() {
            at += std::mem::replace(s, at);
        }
        for &k in keys.iter() {
            let s = &mut starts[digit(k, pass as u32)];
            spare[*s as usize] = k;
            *s += 1;
        }
        std::mem::swap(keys, spare);
    }
}

/// The log-probabilities of a row in the model's distribution, the softmax of its logits: that of
/// `token`, and the `n` most likely tokens with theirs, in [`kept_candidates`]' order.
///
/// `ln Σ e^l` is the sum's in the order of the tokens, to the last bit of the result: added up in
/// another order, several at a time, and once more in that one where [`Near`] says it may matter.
pub fn model_logprobs(logits: &[f32], token: TokenId, n: usize) -> (f32, Vec<(TokenId, f32)>) {
    let m = largest(logits);
    let mut sums = [0f64; 4];
    let (mut below, mut weights) = ([0f32; BLOCK], [0f64; BLOCK]);
    for block in logits.chunks(BLOCK) {
        for (d, &l) in below.iter_mut().zip(block) {
            *d = l - m;
        }
        exp64_block(&below[..block.len()], &mut weights);
        weights[block.len()..].fill(0.0);
        for w in weights.chunks_exact(4) {
            for (s, w) in sums.iter_mut().zip(w) {
                *s += w;
            }
        }
    }
    let (near, sum) = (Near::of(logits.len()), sums.iter().sum::<f64>());
    let of = |sum: f64| sum.ln() as f32 + m;
    let (low, high) = (of(near.low(sum)), of(near.high(sum)));
    let lz = if low == high { low } else { of(logits.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>()) };
    let mut top = Vec::with_capacity(n.min(logits.len()));
    largest_n(logits, n, &mut top);
    top.iter_mut().for_each(|x| x.1 -= lz);
    (logits[token as usize] - lz, top)
}

/// `verify_commit` (K14) on the host or in the reference backend: with drafts
/// `ctl.window_ids[1..=K]` and samples `y_0…y_K`, accept the leading matches, emit
/// `y_0…y_{n_acc}` truncated at the first stop token, and advance the control block.
///
/// Rollback is what this does not do: rows after the commit row wrote KV rows and ring entries
/// that the two integers written here (`context_len`, `ring_base`) leave unreferenced.
pub fn verify_commit(ctl: &mut SpkStepCtl, sampled: &[TokenId], ring_entries: u32) {
    let k = ctl.k_drafts as usize;
    assert!(sampled.len() > k);
    let mut path: SmallVec<[usize; 8]> = SmallVec::from_slice(&[0]);
    while path.len() <= k && sampled[path.len() - 1] == ctl.window_ids[path.len()] {
        path.push(path.len());
    }
    commit_path(ctl, sampled, ring_entries, &path);
}

/// The control block after a verification that accepted the window rows `path`: row 0, then the row
/// of each accepted draft. In a chain they are rows 0, 1, 2, …; in a draft tree
/// ([`verify_commit_tree`](crate::tree::verify_commit_tree)) any rows, each a child of the last.
pub(crate) fn commit_path(ctl: &mut SpkStepCtl, sampled: &[TokenId], ring_entries: u32, path: &[usize]) {
    let stops = &ctl.stop_ids[..ctl.n_stop_ids as usize];
    let mut n_emit = path.len();
    let mut flags = 0;
    if let Some(i) = path.iter().position(|&r| stops.contains(&sampled[r])) {
        n_emit = i + 1;
        flags |= CTL_STOP_HIT;
    }
    let commit = path[n_emit - 1];
    ctl.n_acc = path.len() as u32 - 1;
    ctl.n_emit = n_emit as u32;
    ctl.emit_ids = [0; 8];
    for (id, &r) in ctl.emit_ids.iter_mut().zip(&path[..n_emit]) {
        *id = sampled[r];
    }
    ctl.commit_row = commit as u32;
    // The head's flags of this step stand: a fault ends the request, an overflow makes the host redo the head.
    ctl.flags_out = flags | (ctl.flags_out & (CTL_NUMERIC_FAULT | CTL_SCREEN_OVERFLOW));
    ctl.prev_position = ctl.position;
    ctl.prev_ring_base = ctl.ring_base;
    ctl.context_len = ctl.position + n_emit as u64;
    ctl.position += n_emit as u64;
    ctl.ring_base = (ctl.ring_base + 1 + commit as u32) % ring_entries.max(1);
    ctl.window_ids[0] = sampled[commit];
    ctl.draft_confidence.fill(0.0);
}

/// The in-graph sampler (K14): greedy, and temperature ≤ 1 sampling with `min_p ≥ 0.005`.
#[derive(Debug, Default)]
pub struct GraphSampler;

impl Sampler for GraphSampler {
    fn supports(&self, p: &SamplingParams, logprobs: Option<u8>) -> bool {
        p.in_graph(logprobs)
    }
    fn site(&self) -> SamplerSite {
        SamplerSite::InGraph
    }
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl) {
        ctl.request_seed = p.seed;
        ctl.temperature = p.temperature;
        ctl.top_p = p.top_p;
        ctl.top_k = p.top_k;
        ctl.min_p = p.min_p;
        ctl.sampler_mode = u32::from(p.temperature > 0.0);
    }
    fn sample(&mut self, _: LogitRows<'_>, _: &[Position], _: History<'_>) -> SmallVec<[Sampled; 4]> {
        unreachable!("the graph sampler samples on the device")
    }
    fn token_among(&mut self, _: &[f32], _: &[u64], _: Position, _: History<'_>) -> Option<TokenId> {
        unreachable!("the graph sampler samples on the device")
    }
}

/// The host sampler: everything, including logit bias, penalties, temperature > 1 and logprobs.
///
/// Order: logit bias; repetition penalty over the prompt's tokens and the emitted ones;
/// frequency and presence penalties over the emitted tokens; then temperature, `min_p`, `top_k`,
/// `top_p` and the draw of [`sample_candidates`]. Log-probabilities are the model's (the raw
/// logits), not those of the distribution these parameters shape.
#[derive(Debug, Default)]
pub struct HostSampler {
    /// How many leading tokens of the emitted history belong to the prompt for penalties.
    pub(crate) dictated: usize,
    /// Vocabulary id for picture marks when the prompt's image token counts for repetition.
    pub(crate) image: Option<TokenId>,
    params: SamplingParams,
    /// Per token: whether repetition counts it in the prompt, and how often it was emitted. Kept across steps
    /// (a request's history only grows) so a step costs its new tokens, not the whole context.
    seen: HashMap<TokenId, Seen>,
    prompt_len: usize,
    emitted_len: usize,
    rows: RowSampler,
    /// A row as bias and penalties leave it.
    shaped: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Seen {
    prompt: u32,
    emitted: u32,
}

impl Seen {
    fn count(&mut self, prompt: bool) -> &mut u32 {
        if prompt {
            &mut self.prompt
        } else {
            &mut self.emitted
        }
    }
}

impl HostSampler {
    fn sync(&mut self, h: History<'_>) {
        if h.prompt.len() != self.prompt_len || h.emitted.len() < self.emitted_len || (self.prompt_len == 0 && self.emitted_len == 0) {
            self.seen.clear();
            // Only repetition applies to the prompt. Presence and frequency count emitted tokens alone.
            if self.params.repetition_penalty != 1.0 {
                for &t in h.prompt {
                    let token = self.image.map_or(t, |image| crate::picture::unmarked(t, image));
                    self.seen.entry(token).or_default().prompt = 1;
                }
            }
            (self.prompt_len, self.emitted_len) = (h.prompt.len(), 0);
        }
        for (i, &t) in h.emitted.iter().enumerate().skip(self.emitted_len) {
            *self.seen.entry(t).or_default().count(i < self.dictated) += 1;
        }
        self.emitted_len = h.emitted.len();
    }

    fn penalise(&self, row: &mut [f32]) {
        let p = &self.params;
        for (&t, s) in &self.seen {
            let Some(v) = row.get_mut(t as usize) else { continue };
            if p.repetition_penalty != 1.0 {
                *v = if *v > 0.0 { *v / p.repetition_penalty } else { *v * p.repetition_penalty };
            }
            if s.emitted > 0 {
                *v -= p.presence_penalty + p.frequency_penalty * s.emitted as f32;
            }
        }
    }

    /// Puts `row` into `shaped`, as bias and penalties leave it. False without either: then it is read
    /// where it is.
    fn shape(&mut self, row: &[f32]) -> bool {
        let penalties = self.params.has_penalties();
        if !penalties && self.params.logit_bias.is_empty() {
            return false;
        }
        let mut shaped = std::mem::take(&mut self.shaped);
        shaped.clear();
        shaped.extend_from_slice(row);
        for &(id, b) in &self.params.logit_bias {
            if let Some(v) = shaped.get_mut(id as usize) {
                *v += b;
            }
        }
        if penalties {
            self.penalise(&mut shaped);
        }
        self.shaped = shaped;
        true
    }

    /// Calls `draw` with every row as bias and penalties leave it, for its token.
    fn each_row(
        &mut self,
        logits: LogitRows<'_>,
        positions: &[Position],
        history: History<'_>,
        mut draw: impl FnMut(&mut RowSampler, &[f32], &SamplingParams, Position) -> TokenId,
    ) {
        let penalties = self.params.has_penalties();
        if penalties {
            self.sync(history);
        }
        let mut drawn: SmallVec<[TokenId; 8]> = SmallVec::new();
        for (r, &at) in positions.iter().enumerate() {
            let row = if self.shape(logits.row(r)) { &self.shaped } else { logits.row(r) };
            let token = draw(&mut self.rows, row, &self.params, at);
            // A window can cross the end of the dictated prompt.
            if penalties {
                *self.seen.entry(token).or_default().count(history.emitted.len() + r < self.dictated) += 1;
                drawn.push(token);
            }
        }
        // Only what the engine commits stays counted: it comes back in the next history.
        for (r, t) in drawn.into_iter().enumerate() {
            if let Some(e) = self.seen.get_mut(&t) {
                *e.count(history.emitted.len() + r < self.dictated) -= 1;
                if e.emitted == 0 && e.prompt == 0 {
                    self.seen.remove(&t);
                }
            }
        }
    }
}

impl Sampler for HostSampler {
    fn supports(&self, _: &SamplingParams, _: Option<u8>) -> bool {
        true
    }
    fn site(&self) -> SamplerSite {
        SamplerSite::Host
    }
    fn can_skip_draws(&self) -> bool {
        true
    }
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl) {
        *self = HostSampler { params: p.clone(), ..Default::default() };
        GraphSampler.configure(p, ctl);
    }
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>) -> SmallVec<[Sampled; 4]> {
        let mut out: SmallVec<[Sampled; 4]> = SmallVec::new();
        self.each_row(logits, positions, history, |rows, row, p, at| {
            let s = rows.sample(row, p, at);
            out.push(s);
            s.token
        });
        out
    }
    fn tokens(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>) -> SmallVec<[TokenId; 8]> {
        let mut out: SmallVec<[TokenId; 8]> = SmallVec::new();
        self.each_row(logits, positions, history, |rows, row, p, at| {
            let token = rows.token(row, p, at);
            out.push(token);
            token
        });
        out
    }
    fn token_among(&mut self, logits: &[f32], mask: &[u64], position: Position, history: History<'_>) -> Option<TokenId> {
        if self.params.has_penalties() {
            self.sync(history);
        }
        let row = if self.shape(logits) { &self.shaped } else { logits };
        self.rows.token_among(row, mask, &self.params, position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_ties_go_to_the_lower_id() {
        let s = sample_logits(&[1.0, 3.0, 3.0, 2.0], 0.0, 0, 1.0, 0.0, 0, 0);
        assert_eq!(s.token, 1);
    }

    #[test]
    fn min_p_and_top_k_restrict_the_support() {
        // With top_k = 1 sampling is greedy whatever the variate.
        for pos in 0..50 {
            assert_eq!(sample_logits(&[0.0, 5.0, 4.9], 1.0, 1, 1.0, 0.0, 7, pos).token, 1);
        }
        // min_p = 0.5 excludes a token with p < 0.5·p_max.
        let logits = [0.0, 0.0, -10.0];
        for pos in 0..200 {
            assert_ne!(sample_logits(&logits, 1.0, 0, 1.0, 0.5, 3, pos).token, 2);
        }
    }

    #[test]
    fn sampling_is_a_function_of_seed_and_position() {
        let logits: Vec<f32> = (0..32).map(|i| (i % 7) as f32 * 0.3).collect();
        let a: Vec<_> = (0..64).map(|p| sample_logits(&logits, 0.8, 0, 0.95, 0.0, 42, p).token).collect();
        let b: Vec<_> = (0..64).map(|p| sample_logits(&logits, 0.8, 0, 0.95, 0.0, 42, p).token).collect();
        assert_eq!(a, b);
        let c: Vec<_> = (0..64).map(|p| sample_logits(&logits, 0.8, 0, 0.95, 0.0, 43, p).token).collect();
        assert_ne!(a, c);
    }

    #[test]
    fn empirical_distribution_follows_softmax() {
        // p = softmax([ln 1, ln 3]) = [0.25, 0.75].
        let logits = [0.0, 3f32.ln()];
        let n = 4000;
        let ones = (0..n).filter(|&p| sample_logits(&logits, 1.0, 0, 1.0, 0.0, 9, p).token == 1).count();
        let frac = ones as f64 / n as f64;
        assert!((frac - 0.75).abs() < 0.03, "{frac}");
    }

    #[test]
    fn verify_commit_at_k0_emits_one_token_and_advances() {
        let mut ctl = SpkStepCtl { position: 10, context_len: 10, ring_base: 3, draft_confidence: [0.8; 7], ..Default::default() };
        verify_commit(&mut ctl, &[77], 4);
        assert_eq!((ctl.n_emit, ctl.n_acc, ctl.emit_ids[0]), (1, 0, 77));
        assert_eq!((ctl.position, ctl.context_len, ctl.ring_base, ctl.prev_ring_base), (11, 11, 0, 3));
        assert_eq!(ctl.window_ids[0], 77);
        assert_eq!(ctl.draft_confidence, [0.0; 7]);
    }

    #[test]
    fn verify_commit_accepts_leading_matches_and_truncates_at_stop() {
        let mut ctl = SpkStepCtl { position: 5, k_drafts: 2, ..Default::default() };
        ctl.window_ids[1] = 8;
        ctl.window_ids[2] = 9;
        verify_commit(&mut ctl, &[8, 9, 4], 4);
        assert_eq!((ctl.n_acc, ctl.n_emit, ctl.position, ctl.ring_base), (2, 3, 8, 3));
        let mut ctl = SpkStepCtl { position: 5, k_drafts: 2, n_stop_ids: 1, ..Default::default() };
        ctl.stop_ids[0] = 9;
        ctl.window_ids[1] = 8;
        ctl.window_ids[2] = 9;
        verify_commit(&mut ctl, &[8, 9, 4], 4);
        assert_eq!((ctl.n_emit, ctl.flags_out & CTL_STOP_HIT, ctl.context_len), (2, CTL_STOP_HIT, 7));
    }

    fn host(p: SamplingParams) -> HostSampler {
        let mut s = HostSampler::default();
        s.configure(&p, &mut SpkStepCtl::default());
        s
    }

    /// The tokens a host sampler picks for rows of `vocab` logits each.
    fn pick(s: &mut HostSampler, data: &[f32], vocab: usize, prompt: &[TokenId], emitted: &[TokenId]) -> Vec<TokenId> {
        let positions: Vec<Position> = (0..(data.len() / vocab) as Position).collect();
        s.sample(LogitRows { data, vocab }, &positions, History { prompt, emitted }).iter().map(|x| x.token).collect()
    }

    /// Logits in [−8, 8), a function of `(seed, i)`.
    fn noise(seed: u64, n: usize) -> Vec<f32> {
        (0..n as u64).map(|i| (uniform_at(seed, i) - 0.5) * 16.0).collect()
    }

    #[test]
    fn validation_rejects_what_no_sampler_can_honour() {
        let ok = SamplingParams {
            temperature: 2.0,
            top_p: 1.0,
            min_p: 1.0,
            presence_penalty: -2.0,
            frequency_penalty: 2.0,
            repetition_penalty: 0.5,
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
        let bad = [
            SamplingParams { temperature: f32::NAN, ..Default::default() },
            SamplingParams { temperature: -0.1, ..Default::default() },
            SamplingParams { temperature: f32::INFINITY, ..Default::default() },
            SamplingParams { top_p: 0.0, ..Default::default() },
            SamplingParams { top_p: 1.5, ..Default::default() },
            SamplingParams { min_p: -0.1, ..Default::default() },
            SamplingParams { min_p: 1.5, ..Default::default() },
            SamplingParams { repetition_penalty: 0.0, ..Default::default() },
            SamplingParams { repetition_penalty: f32::INFINITY, ..Default::default() },
            SamplingParams { presence_penalty: f32::NAN, ..Default::default() },
            SamplingParams { frequency_penalty: f32::NEG_INFINITY, ..Default::default() },
            SamplingParams { logit_bias: vec![(3, f32::NEG_INFINITY)], ..Default::default() },
        ];
        for p in bad {
            assert!(p.validate().is_err(), "{p:?}");
        }
    }

    #[test]
    fn the_graph_samples_greedy_and_low_temperatures_with_min_p_only() {
        let t = |temperature: f32, min_p: f32| SamplingParams { temperature, min_p, ..Default::default() };
        assert!(GraphSampler.supports(&SamplingParams::greedy(), None));
        assert!(GraphSampler.supports(&t(0.7, SCREEN_MIN_P), None));
        assert!(GraphSampler.supports(&t(1.0, 0.05), None));
        // Without min_p a token far below the screen's margin can be sampled; above 1 the
        // temperature widens what min_p keeps past the margin.
        assert!(!GraphSampler.supports(&t(0.7, 0.0), None));
        assert!(!GraphSampler.supports(&t(0.7, 0.004), None));
        assert!(!GraphSampler.supports(&t(1.01, 0.05), None));
        // What needs the logits of the whole vocabulary on the host.
        assert!(!GraphSampler.supports(&SamplingParams::greedy(), Some(0)));
        assert!(!GraphSampler.supports(&SamplingParams { logit_bias: vec![(0, 1.0)], ..Default::default() }, None));
        assert!(!GraphSampler.supports(&SamplingParams { presence_penalty: 0.1, ..Default::default() }, None));
        assert!(!GraphSampler.supports(&SamplingParams { frequency_penalty: -0.1, ..Default::default() }, None));
        assert!(!GraphSampler.supports(&SamplingParams { repetition_penalty: 1.1, ..Default::default() }, None));
        // The host sampler takes everything.
        assert!(HostSampler::default().supports(&SamplingParams { repetition_penalty: 1.1, ..t(1.7, 0.0) }, Some(20)));
        assert_eq!((GraphSampler.site(), HostSampler::default().site()), (SamplerSite::InGraph, SamplerSite::Host));
    }

    #[test]
    fn host_sampler_applies_logit_bias() {
        let logits = [0.0, 1.0, 2.0];
        let greedy = |bias: Vec<(TokenId, f32)>| pick(&mut host(SamplingParams { logit_bias: bias, ..Default::default() }), &logits, 3, &[], &[])[0];
        assert_eq!(greedy(vec![]), 2);
        assert_eq!(greedy(vec![(0, 100.0)]), 0);
        assert_eq!(greedy(vec![(2, -1.5)]), 1);
        assert_eq!(greedy(vec![(2, -100.0), (1, -100.0)]), 0);
        // A token outside the vocabulary is nobody's.
        assert_eq!(greedy(vec![(3, 100.0), (700, 100.0)]), 2);
        // −100 bans a token from sampling as well: its weight is exp(−100) of the best one's.
        let mut s = host(SamplingParams { temperature: 1.5, seed: 4, logit_bias: vec![(2, -100.0)], ..Default::default() });
        let rows = logits.repeat(300);
        let got = pick(&mut s, &rows, 3, &[], &[]);
        assert!(got.contains(&0) && got.contains(&1) && !got.contains(&2));
    }

    #[test]
    fn repetition_penalty_scales_the_logits_of_every_token_seen() {
        let greedy = |rep: f32, logits: &[f32], prompt: &[TokenId], emitted: &[TokenId]| {
            pick(&mut host(SamplingParams { repetition_penalty: rep, ..Default::default() }), logits, logits.len(), prompt, emitted)[0]
        };
        // A positive logit is divided: 2.0 → 1.0, below token 1's 1.5 — a token of the prompt or an emitted one.
        assert_eq!(greedy(1.0, &[2.0, 1.5, -1.0], &[0], &[]), 0);
        assert_eq!(greedy(2.0, &[2.0, 1.5, -1.0], &[0], &[]), 1);
        assert_eq!(greedy(2.0, &[2.0, 1.5, -1.0], &[7], &[0]), 1);
        assert_eq!(greedy(2.0, &[2.0, 1.5, -1.0], &[2], &[2]), 0);
        // A negative one is multiplied: −1.0 → −2.0, below token 1's −1.5.
        assert_eq!(greedy(2.0, &[-1.0, -1.5, -3.0], &[], &[0]), 1);
        // Seen once or many times is the same; both seen tokens are scaled.
        assert_eq!(greedy(2.0, &[2.0, 1.5, 0.9], &[0, 0, 1], &[0, 1, 1]), 0, "1.0 against 0.75 and 0.9");
        // Below 1 the penalty favours what was seen.
        assert_eq!(greedy(0.5, &[1.0, 1.5], &[0], &[]), 0);
    }

    #[test]
    fn picture_marks_in_repetition_history() {
        let p = SamplingParams { repetition_penalty: 2.0, ..Default::default() };
        let mut mask = [0; 8];
        mask[0] = (1 << 10) | (1 << 43);
        for (image, other) in [(6.0, 4.0), (-3.0, -4.0)] {
            let mut logits = [-10.0; 512];
            logits[10] = image;
            logits[43] = other;
            let mut s = host(p.clone());
            s.image = Some(10);
            let prompt = [1, crate::picture::mark(0), 17, 42];
            let plain = [1, 10, 17, 42];
            assert_eq!(pick(&mut host(p.clone()), &logits, 512, &plain, &[]), [43]);
            assert_eq!(pick(&mut s, &logits, 512, &prompt, &[]), [43]);
            assert_eq!(s.token_among(&logits, &mask, 4, History { prompt: &prompt, emitted: &[] }), Some(43));
            let both = [crate::picture::mark(0), crate::picture::mark(1)];
            assert_eq!(pick(&mut s, &logits, 512, &both, &[]), [43]);
            assert_eq!(s.seen.len(), 1);
            s.configure(&p, &mut SpkStepCtl::default());
            assert_eq!(pick(&mut s, &logits, 512, &prompt, &[]), [10]);
        }
    }

    #[test]
    fn emitted_token_penalties_keep_no_prompt_entries() {
        for (presence_penalty, frequency_penalty) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let mut s = host(SamplingParams { presence_penalty, frequency_penalty, ..Default::default() });
            let row = [3.0, 2.5];
            let prompt = [1, crate::picture::mark(0), 17, 42];
            assert_eq!(pick(&mut s, &row, 2, &prompt, &[0]), [1]);
            assert_eq!(s.seen.len(), 1);
            assert_eq!(pick(&mut s, &row, 2, &prompt, &[]), [0]);
            assert!(s.seen.is_empty());
        }
    }

    #[test]
    fn picture_marks_share_one_repetition_penalty_with_emitted_images() {
        let mut s = host(SamplingParams { repetition_penalty: 2.0, presence_penalty: 1.0, frequency_penalty: 0.5, ..Default::default() });
        s.image = Some(10);
        let prompt = [crate::picture::mark(0), crate::picture::mark(1), 10];
        for (emitted, expected) in [(&[][..], 6.0), (&[10, 10][..], 4.0)] {
            s.sync(History { prompt: &prompt, emitted });
            let mut row = [12.0; 11];
            s.penalise(&mut row);
            assert_eq!(row[10], expected);
            assert_eq!(row[9], 12.0);
        }
    }

    #[test]
    fn presence_and_frequency_penalties_count_the_emitted_tokens_only() {
        let greedy = |presence: f32, frequency: f32, logits: &[f32], prompt: &[TokenId], emitted: &[TokenId]| {
            let p = SamplingParams { presence_penalty: presence, frequency_penalty: frequency, ..Default::default() };
            pick(&mut host(p), logits, logits.len(), prompt, emitted)[0]
        };
        let logits = [3.0, 2.5, 0.0];
        // The prompt's tokens are not penalised, however often they occur.
        assert_eq!(greedy(1.0, 1.0, &logits, &[0, 0, 0], &[]), 0);
        // Presence: once, however often the token was emitted.
        assert_eq!(greedy(0.4, 0.0, &logits, &[], &[0, 0, 0]), 0, "3.0 − 0.4");
        assert_eq!(greedy(0.6, 0.0, &logits, &[], &[0]), 1, "3.0 − 0.6");
        // Frequency: once per time.
        assert_eq!(greedy(0.0, 0.2, &logits, &[], &[0, 0]), 0, "3.0 − 0.4");
        assert_eq!(greedy(0.0, 0.2, &logits, &[], &[0, 0, 0]), 1, "3.0 − 0.6");
        // Both add up, per token.
        assert_eq!(greedy(0.3, 0.1, &logits, &[], &[0, 0, 1]), 0, "3.0 − 0.5 against 2.5 − 0.4");
        assert_eq!(greedy(0.3, 0.15, &logits, &[], &[0, 0, 0, 2]), 1, "3.0 − 0.75 against 2.5");
        // Negative penalties favour what was emitted.
        assert_eq!(greedy(-1.0, 0.0, &logits, &[], &[1]), 1);
    }

    #[test]
    fn dictated_prompt_tokens_leave_the_first_free_row_unchanged() {
        let prompt = [1, 1000, 1000, 1000];
        let mut logits = vec![-100.0; 1002];
        logits[1000] = 3.0;
        logits[1001] = 2.0;
        let params = SamplingParams { presence_penalty: 0.5, frequency_penalty: 0.5, ..Default::default() };
        let mut plain = host(params.clone());
        let mut split = host(params);
        split.dictated = prompt.len() - 1;
        let one = pick(&mut plain, &logits, logits.len(), &prompt, &[]);
        let other = pick(&mut split, &logits, logits.len(), &prompt[..1], &prompt[1..]);
        assert_eq!((one, plain.shaped[1000]), (other, split.shaped[1000]));
    }

    #[test]
    fn windows_can_cross_the_last_dictated_token_and_be_redrawn() {
        let prompt = [0, 0, 2, 1];
        let row = [2.0, 3.0, -0.5, 1.0];
        let history = History { prompt: &prompt[..1], emitted: &prompt[1..3] };
        for (presence_penalty, frequency_penalty, repetition_penalty) in [(0.5, 0.5, 1.0), (-0.7, -0.3, 1.3), (0.0, 0.0, 1.2)] {
            let params = SamplingParams { temperature: 0.7, seed: 5, presence_penalty, frequency_penalty, repetition_penalty, ..Default::default() };
            let mut split = host(params.clone());
            split.dictated = 3;
            for k in 0..=3 {
                let data = [&[-100.0, 100.0, -100.0, -100.0][..], &row.repeat(k)].concat();
                let positions: Vec<_> = (3..=3 + k as u64).collect();
                let mut free = vec![];
                split.each_row(LogitRows { data: &data, vocab: 4 }, &positions, history, |rows, shaped, p, pos| {
                    let token = rows.token(shaped, p, pos);
                    if pos == 3 {
                        assert_eq!(token, prompt[3]);
                    } else {
                        let mut plain = host(params.clone());
                        let expected = plain.tokens(LogitRows { data: &row, vocab: 4 }, &[pos], History { prompt: &prompt, emitted: &free });
                        assert_eq!((shaped, token), (plain.shaped.as_slice(), expected[0]));
                        free.push(token);
                    }
                    token
                });
                // Reject the draft. The last tentative prompt token must also disappear.
                assert!(!split.seen.contains_key(&1));
            }
            let mut plain = host(params);
            for n in 3..=5 {
                let emitted = [0, 2, 1, 0, 0];
                let draw = |sampler: &mut HostSampler, prompt: &[u32], emitted: &[u32]| {
                    sampler.token_among(&row, &[0b1011], n as u64 + 1, History { prompt, emitted })
                };
                assert_eq!(draw(&mut split, &prompt[..1], &emitted[..n]), draw(&mut plain, &prompt, &emitted[3..n]));
                assert_eq!(split.shaped, plain.shaped);
            }
        }
    }

    #[test]
    fn a_row_of_a_window_counts_the_tokens_sampled_for_the_rows_before_it() {
        let p = SamplingParams { presence_penalty: 1.0, ..Default::default() };
        let row = [3.0, 2.9, 2.85];
        // Three rows of one window, the same logits: each token sampled is penalised for the rows
        // after it, as it will be once committed.
        let mut s = host(p.clone());
        assert_eq!(pick(&mut s, &row.repeat(3), 3, &[9], &[]), vec![0, 1, 2]);
        assert!(s.seen.is_empty(), "presence keeps neither the prompt nor uncommitted draws");
        // Nothing of a window stays counted: the engine commits what verification keeps, and that
        // comes back in the next history.
        assert_eq!(pick(&mut s, &row.repeat(3), 3, &[9], &[]), vec![0, 1, 2]);
        assert_eq!(pick(&mut s, &row, 3, &[9], &[1]), vec![0], "only row 0's token of some other window was committed");
        // A row inside a window is the row a later step would sample from the committed history.
        let mut k0 = host(p);
        assert_eq!(pick(&mut k0, &row, 3, &[9], &[]), vec![0]);
        assert_eq!(pick(&mut k0, &row, 3, &[9], &[0]), vec![1]);
        assert_eq!(pick(&mut k0, &row, 3, &[9], &[0, 1]), vec![2]);
    }

    #[test]
    fn a_growing_history_is_counted_once() {
        let p = SamplingParams { temperature: 0.9, seed: 5, presence_penalty: 0.7, frequency_penalty: 0.4, repetition_penalty: 1.3, ..Default::default() };
        let prompt: Vec<TokenId> = (0..40).map(|i| (i * 7) % 24).collect();
        let mut kept = host(p.clone());
        let mut emitted: Vec<TokenId> = vec![];
        for step in 0..60u64 {
            // Windows of one to three rows, of which a varying number is committed.
            let rows = 1 + (step % 3) as usize;
            let logits = noise(100 + step, rows * 24);
            let positions: Vec<Position> = (0..rows as Position).map(|r| emitted.len() as Position + r).collect();
            let h = History { prompt: &prompt, emitted: &emitted };
            let a = kept.sample(LogitRows { data: &logits, vocab: 24 }, &positions, h);
            // A sampler that has seen nothing before this step counts the same history.
            let b = host(p.clone()).sample(LogitRows { data: &logits, vocab: 24 }, &positions, h);
            assert_eq!(a, b, "step {step}");
            let commit = 1 + (step as usize * 5) % rows;
            emitted.extend(a[..commit].iter().map(|s| s.token));
        }
        assert!(emitted.len() > 60);
    }

    #[test]
    fn temperature_above_one_flattens_the_distribution() {
        // p ∝ exp(logit / T): [1, 9] at T = 1, [1, 3] at T = 2, [1, √3] at T = 4.
        let logits = [0.0, 9f32.ln()];
        for (t, want) in [(1.0f32, 0.9), (2.0, 0.75), (4.0, 3f64.sqrt() / (1.0 + 3f64.sqrt()))] {
            let mut s = host(SamplingParams { temperature: t, seed: 21, ..Default::default() });
            let n = 6000;
            let got = pick(&mut s, &logits.repeat(n), 2, &[], &[]);
            let frac = got.iter().filter(|&&x| x == 1).count() as f64 / n as f64;
            assert!((frac - want).abs() < 0.025, "T = {t}: {frac} for {want}");
        }
        // The log-probability a sample carries is that of the distribution it was drawn from.
        let s = sample_logits(&logits, 2.0, 0, 1.0, 0.0, 3, 8);
        let want = if s.token == 1 { 0.75f32.ln() } else { 0.25f32.ln() };
        assert!((s.logprob - want).abs() < 1e-6, "{s:?}");
    }

    #[test]
    fn top_p_keeps_the_shortest_prefix_of_the_kept_weight() {
        // p = [0.6, 0.3, 0.1].
        let logits = [6f32.ln(), 3f32.ln(), 0.0];
        let support = |top_k: u32, top_p: f32, min_p: f32| {
            let mut seen = [false; 3];
            for pos in 0..600 {
                seen[sample_logits(&logits, 1.0, top_k, top_p, min_p, 17, pos).token as usize] = true;
            }
            seen
        };
        assert_eq!(support(0, 1.0, 0.0), [true, true, true]);
        assert_eq!(support(0, 0.5, 0.0), [true, false, false]);
        assert_eq!(support(0, 0.59, 0.0), [true, false, false]);
        assert_eq!(support(0, 0.7, 0.0), [true, true, false]);
        assert_eq!(support(0, 0.95, 0.0), [true, true, true]);
        assert_eq!(support(2, 1.0, 0.0), [true, true, false]);
        // min_p = 0.4 keeps p ≥ 0.4 · 0.6: tokens 0 and 1, weights 2 : 1. top_p then measures its
        // share over those two — 0.65 is reached by token 0 alone (2/3), which it would not be
        // over the whole vocabulary (0.6).
        assert_eq!(support(0, 1.0, 0.4), [true, true, false]);
        assert_eq!(support(0, 0.65, 0.4), [true, false, false]);
        assert_eq!(support(0, 0.65, 0.0), [true, true, false]);
        assert_eq!(support(1, 1.0, 0.4), [true, false, false]);
    }

    /// Numbers from a seed: SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        /// In [0, 1).
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
        fn of<T: Copy>(&mut self, from: &[T]) -> T {
            from[self.below(from.len() as u64) as usize]
        }
    }

    /// Rows of every kind a sampler may see: flat, peaked, shifted, with ties, zeros of both signs and
    /// tokens that are ruled out.
    fn random_row(rng: &mut Rng, n: usize) -> Vec<f32> {
        let kind = rng.below(6);
        let (spread, shift) = (rng.of(&[0.01f32, 1.0, 6.0, 40.0]), rng.of(&[0.0f32, 0.0, -30.0, 25.0]));
        let mut row: Vec<f32> = (0..n)
            .map(|_| match kind {
                // Sums of uniform numbers: a bell, as a model's logits have.
                0 | 1 => ((0..4).map(|_| rng.unit()).sum::<f32>() - 2.0) * spread + shift,
                2 => (rng.unit() - 0.5) * spread + shift,
                // Ties.
                3 => ((rng.unit() - 0.5) * 8.0).round() * 0.5 * spread.min(1.0),
                4 => rng.of(&[0.0f32, -0.0, 1.0, -1.0]),
                _ => rng.unit() * spread - 700.0 * (rng.below(3) == 0) as u32 as f32,
            })
            .collect();
        for _ in 0..rng.below(4) {
            row[rng.below(n as u64) as usize] += 12.0 * rng.unit() * spread.max(1.0);
        }
        if rng.below(8) == 0 {
            for _ in 0..n / 2 {
                row[rng.below(n as u64) as usize] = f32::NEG_INFINITY;
            }
            row[rng.below(n as u64) as usize] = 1.5;
        }
        row
    }

    /// P2-1: 100,000 rows sampled without a sort of the row are sampled as `kept_candidates` and
    /// `draw` sample them, token and log-probability, bit for bit; by the way a row takes and by
    /// each of the ways it could take.
    #[test]
    fn a_row_is_sampled_without_a_sort_as_it_is_with_one() {
        let (mut rng, mut rows) = (Rng(1), RowSampler::default());
        let (mut selected, mut refused, mut drawn) = (0, 0, std::collections::HashSet::new());
        for case in 0..100_000u64 {
            let n = 1 + rng.below(if case % 100 == 0 { 9_000 } else { 400 }) as usize;
            let row = random_row(&mut rng, n);
            let p = SamplingParams {
                temperature: rng.of(&[1e-3f32, 0.1, 0.3, 0.7, 1.0, 1.0, 1.2, 2.0, 30.0]),
                top_k: rng.of(&[0u32, 0, 0, 1, 7, 50, 300, 1 << 20]),
                top_p: rng.of(&[1.0f32, 1.0, 0.95, 0.9, 0.5, 1e-6]),
                min_p: rng.of(&[0.0f32, 0.0, 0.0, 1e-7, SCREEN_MIN_P, 0.1, 1.0]),
                seed: rng.next(),
                ..Default::default()
            };
            let at = rng.next();
            let all = kept_candidates(row.iter().enumerate().map(|(i, &l)| (i as TokenId, l)), p.temperature, p.min_p);
            let want = draw(&all, p.top_k, p.top_p, p.seed, at);
            let same = |got: Sampled, how: &str| {
                assert_eq!((got.token, got.logprob.to_bits()), (want.token, want.logprob.to_bits()), "case {case}, {how}: {got:?} for {want:?}, {p:?}")
            };
            same(rows.sample(&row, &p, at), "as it goes");
            assert_eq!(rows.token(&row, &p, at), want.token, "case {case}: {p:?}");
            let best_over_t = largest(&row) / p.temperature;
            same(rows.in_order(&row, &p, best_over_t, at), "in order");
            match rows.select(&row, &p, best_over_t, at) {
                Some(token) => {
                    assert_eq!(token, want.token, "case {case}, by buckets: {p:?}");
                    selected += 1;
                }
                None => refused += 1,
            }
            drawn.insert(want.token);
        }
        // A draw that falls between two tokens whatever the order, and one from the last bucket.
        assert!(selected > 99_000 && refused > 0, "{selected} by buckets, {refused} not");
        assert!(drawn.len() > 1_000, "{} tokens drawn", drawn.len());
    }

    /// 100,000 rows under a mask: the token is the one [`sample_candidates`] draws from the tokens the mask
    /// has, whatever is behind the vocabulary's end in it, and there is none if it has none.
    #[test]
    fn a_row_is_sampled_among_the_tokens_of_a_mask() {
        let (mut rng, mut rows) = (Rng(5), RowSampler::default());
        let (mut none, mut refused) = (0, 0);
        for case in 0..100_000u64 {
            let n = 1 + rng.below(if case % 100 == 0 { 9_000 } else { 300 }) as usize;
            let row = random_row(&mut rng, n);
            let p = SamplingParams {
                temperature: rng.of(&[0.0f32, 1e-3, 0.3, 0.7, 1.0, 1.6]),
                top_k: rng.of(&[0u32, 0, 1, 7, 300]),
                top_p: rng.of(&[1.0f32, 0.95, 0.5]),
                min_p: rng.of(&[0.0f32, 0.0, SCREEN_MIN_P, 0.1]),
                seed: rng.next(),
                ..Default::default()
            };
            let at = rng.next();
            // Words that allow nothing, everything, half of the tokens, or one.
            let share = rng.below(5);
            let mask: Vec<u64> = (0..n.div_ceil(64))
                .map(|_| match if share == 4 { rng.below(4) } else { share } {
                    0 => 0,
                    1 => u64::MAX,
                    2 => rng.next(),
                    _ => 1 << rng.below(64),
                })
                .collect();
            let allowed: Vec<(TokenId, f32)> =
                row.iter().enumerate().filter(|(t, _)| mask[t / 64] >> (t % 64) & 1 == 1).map(|(t, &l)| (t as TokenId, l)).collect();
            // Of tokens that are all ruled out, the first.
            let first = allowed.iter().all(|c| c.1 == f32::NEG_INFINITY).then(|| allowed.first().map(|c| c.0));
            let want = first.unwrap_or_else(|| Some(sample_candidates(&allowed, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, at).token));
            assert_eq!(rows.token_among(&row, &mask, &p, at), want, "case {case}: {} of {n} tokens, {p:?}", allowed.len());
            none += u32::from(want.is_none());
            refused += u32::from(want.is_some_and(|t| t != rows.token(&row, &p, at)));
        }
        assert!(none > 1_000 && refused > 10_000, "{none} without a token, {refused} other than the whole row's");
    }

    #[test]
    fn the_host_sampler_draws_from_a_mask_what_bias_and_penalties_leave() {
        let logits = [3.0, 2.9, 2.0, 1.0];
        let among = |p: SamplingParams, mask: u64, emitted: &[TokenId]| host(p).token_among(&logits, &[mask], 9, History { prompt: &[], emitted });
        assert_eq!([0b1111, 0b1110, 0b1100, 0b1000, 0].map(|mask| among(SamplingParams::greedy(), mask, &[])), [Some(0), Some(1), Some(2), Some(3), None]);
        // The bias decides among them, and never lets another in.
        let biased = |mask| among(SamplingParams { logit_bias: vec![(0, 100.0), (3, 1.5)], ..Default::default() }, mask, &[]);
        assert_eq!([0b1111, 0b1100, 0b0110].map(biased), [Some(0), Some(3), Some(1)]);
        // So does what was emitted.
        let p = SamplingParams { presence_penalty: 1.5, ..Default::default() };
        assert_eq!([&[][..], &[1], &[1, 2]].map(|e| among(p.clone(), 0b1110, e)), [Some(1), Some(2), Some(1)]);
        // It counts as `tokens` does, and leaves nothing behind for it.
        let (mut s, h) = (host(p), |emitted| History { prompt: &[], emitted });
        let row = LogitRows { data: &logits, vocab: 4 };
        assert_eq!(s.tokens(row, &[9], h(&[])), [0].into());
        assert_eq!((s.token_among(&logits, &[0b1110], 9, h(&[])), s.token_among(&logits, &[0b1110], 10, h(&[1]))), (Some(1), Some(2)));
        assert_eq!(s.tokens(row, &[11], h(&[1, 2])), [0].into());
        assert_eq!(s.tokens(row, &[12], h(&[1, 2, 0])), [0].into(), "1.5 against 1.4, 0.5 and 1.0");
    }

    /// The log-probabilities as they were computed before, with a sort of the whole row.
    fn logprobs_by_sorting(logits: &[f32], token: TokenId, n: usize) -> (f32, Vec<(TokenId, f32)>) {
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lz = (logits.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>()).ln() as f32 + m;
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        (logits[token as usize] - lz, idx.iter().take(n).map(|&i| (i as TokenId, logits[i] - lz)).collect())
    }

    /// P2-1: the log-probabilities of 100,000 rows are those a sort of each row gave, bit for bit.
    #[test]
    fn log_probabilities_without_a_sort_are_those_with_one() {
        let mut rng = Rng(2);
        let bits = |(own, top): (f32, Vec<(TokenId, f32)>)| (own.to_bits(), top.into_iter().map(|(t, l)| (t, l.to_bits())).collect::<Vec<_>>());
        for case in 0..100_000u64 {
            let n = 1 + rng.below(if case % 100 == 0 { 6_000 } else { 300 }) as usize;
            let row = random_row(&mut rng, n);
            let (token, top) = (rng.below(n as u64) as TokenId, rng.of(&[0usize, 1, 5, 20, 255]));
            assert_eq!(bits(model_logprobs(&row, token, top)), bits(logprobs_by_sorting(&row, token, top)), "case {case}: {n} tokens, the best {top}");
        }
    }

    #[test]
    fn weights_of_a_block_are_exp64s() {
        let mut rng = Rng(3);
        for _ in 0..2_000 {
            let x: Vec<f32> = (0..BLOCK).map(|_| -rng.unit() * rng.of(&[1e-6f32, 1.0, 37.0, 700.0])).collect();
            let mut got = [0.0; BLOCK];
            exp64_block(&x, &mut got);
            assert!(x.iter().zip(&got).all(|(&x, g)| g.to_bits() == exp64(x as f64).to_bits()));
        }
        let mut far = [1.0; 3];
        exp64_block(&[0.0, -701.0, f32::NEG_INFINITY], &mut far);
        assert!(far[0] == 1.0 && far[1] < 1e-303 && far[1] == far[2]);
    }

    #[test]
    fn keys_sort_as_logits_do_from_the_largest() {
        let mut rng = Rng(4);
        for n in [0usize, 1, 2, 500, 5_000] {
            let mut logits: Vec<f32> = (0..n).map(|_| (rng.unit() - 0.5) * rng.of(&[1e-30f32, 1.0, 1e30])).collect();
            logits.extend([0.0, -0.0, f32::MAX, f32::MIN, f32::NEG_INFINITY]);
            let (mut keys, mut spare) = (logits.iter().map(|&l| key_of(l)).collect::<Vec<_>>(), vec![]);
            sort_keys(&mut keys, &mut spare);
            logits.sort_by(|a, b| b.partial_cmp(a).unwrap());
            assert!(keys.iter().map(|&k| logit_of(k)).eq(logits.iter().copied()));
        }
    }

    /// A temperature that sends the logits to infinity leaves the best token. The weights are not
    /// numbers then, and the draw over the whole row used to end at the least likely one.
    #[test]
    fn at_a_vanishing_temperature_the_best_token_is_left() {
        for t in [1e-39f32, 1e-45, 1e-37] {
            for (min_p, top_p) in [(0.0f32, 1.0f32), (0.0, 0.9), (0.05, 1.0)] {
                let s = sample_logits(&[-3.0, 9.0, 40.0, 7.0], t, 0, top_p, min_p, 5, 6);
                assert_eq!((s.token, s.logprob), (2, 0.0), "T = {t:e}, min_p {min_p}, top_p {top_p}");
            }
        }
    }

    /// The exactness of the Q2 screen for sampling (ARCHITECTURE.md §9.3): candidates that hold
    /// every token `min_p` keeps sample the token, and the log-probability, the whole row samples —
    /// whatever else they hold and in whatever order.
    #[test]
    fn candidates_holding_what_min_p_keeps_sample_what_the_full_row_samples() {
        let mut draws = std::collections::HashSet::new();
        for case in 0..40u64 {
            let logits = noise(case, 300);
            let best = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            for (t, min_p, top_k, top_p) in [(0.3f32, SCREEN_MIN_P, 0u32, 1.0f32), (0.7, 0.05, 0, 0.9), (1.0, SCREEN_MIN_P, 5, 1.0), (1.0, 0.02, 0, 0.8)] {
                // What the screen keeps with an exact margin of ln(1/min_p)·T ≤ 5.3 logits, some
                // tokens beyond it (the 16 the screen always keeps, an approximation's slack), in
                // an order that is not the vocabulary's.
                let reach = (1.0 / min_p).ln() * t;
                let mut cands: Vec<(TokenId, f32)> =
                    logits.iter().enumerate().filter(|(i, &l)| l >= best - reach || i % 19 == 0).map(|(i, &l)| (i as TokenId, l)).collect();
                cands.reverse();
                assert!(cands.len() < 200, "a real subset: {}", cands.len());
                for pos in 0..25 {
                    let full = sample_logits(&logits, t, top_k, top_p, min_p, 77, pos);
                    let screened = sample_candidates(&cands, t, top_k, top_p, min_p, 77, pos);
                    assert_eq!(screened.token, full.token, "case {case}, T = {t}, position {pos}");
                    assert_eq!(screened.logprob.to_bits(), full.logprob.to_bits());
                    draws.insert(full.token);
                }
            }
            // Greedy needs the best token only.
            let top = sample_logits(&logits, 0.0, 0, 1.0, 0.0, 0, 0).token;
            assert_eq!(sample_candidates(&[(top, logits[top as usize]), (0, logits[0])], 0.0, 0, 1.0, 0.0, 0, 0).token, top);
        }
        assert!(draws.len() > 50, "the draws are not all the argmax: {}", draws.len());
    }
}

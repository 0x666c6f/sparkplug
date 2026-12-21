//! Sampling (ARCHITECTURE.md §3.5, CUDA_KERNELS.md K14). One algorithm, used by the in-graph
//! sampler of the reference backend and by `HostSampler`, so both pick the same token from the
//! same distribution and seed.
use std::collections::HashMap;

use smallvec::SmallVec;

use crate::backend::{SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, TokenId};
use crate::numerics::{exp64, uniform_at};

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
    /// Writes the per-request fields of the step control block.
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl);
    /// Host site only: one token per row. The rows are consecutive positions of one window, so
    /// row `r` is sampled as if the tokens sampled for the rows before it had been emitted —
    /// which is the case whenever verification keeps row `r` at all.
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>) -> SmallVec<[Sampled; 4]>;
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
fn best_of(cands: impl Iterator<Item = (TokenId, f32)>) -> Option<(TokenId, f32)> {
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
    // By logit descending, ties by id ascending: a total order, so the list is the same whatever
    // order the candidates came in.
    c.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    c
}

/// The draw over what `min_p` kept (in [`kept_candidates`]' order) for the token at `position`:
/// `top_k` keeps the first k, `top_p` the shortest prefix whose share of the kept weight reaches
/// `top_p`, and the token is the inverse-CDF draw over what is left, with the Philox variate of
/// `(seed, position)`. Sums run front to back in double precision; K14 on a device adds the same
/// numbers in the same order.
pub fn draw(kept: &[Kept], top_k: u32, top_p: f32, seed: u64, position: Position) -> Sampled {
    assert!(!kept.is_empty());
    let sum = |n: usize| {
        let mut z = 0.0f64;
        for k in &kept[..n] {
            z += k.2;
        }
        z
    };
    let mut keep = kept.len();
    if top_k > 0 {
        keep = keep.min(top_k as usize);
    }
    if top_p < 1.0 {
        let bound = top_p as f64 * sum(keep);
        let mut cum = 0.0f64;
        let mut n = 0;
        for k in &kept[..keep] {
            n += 1;
            cum += k.2;
            if cum >= bound {
                break;
            }
        }
        keep = n.max(1);
    }
    let z = sum(keep);
    let u = uniform_at(seed, position) as f64 * z;
    let mut cum = 0.0f64;
    let mut pick = keep - 1;
    for (i, k) in kept[..keep].iter().enumerate() {
        cum += k.2;
        if u < cum {
            pick = i;
            break;
        }
    }
    Sampled { token: kept[pick].0, logprob: (kept[pick].2 / z).ln() as f32 }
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

/// Samples from a full logit row: [`sample_candidates`] with token `i` as candidate `i`. With
/// `min_p`, only the tokens it keeps are sorted, so a 262,144-entry row costs one scan.
pub fn sample_logits(logits: &[f32], temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64, position: Position) -> Sampled {
    assert!(!logits.is_empty());
    let cands = logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l));
    if temperature == 0.0 {
        return Sampled { token: best_of(cands).unwrap().0, logprob: 0.0 };
    }
    draw(&kept_candidates(cands, temperature, min_p), top_k, top_p, seed, position)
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
    // The head's flags of this step stand: a fault is fatal, an overflow makes the host redo the head.
    ctl.flags_out = flags | (ctl.flags_out & (CTL_NUMERIC_FAULT | CTL_SCREEN_OVERFLOW));
    ctl.prev_position = ctl.position;
    ctl.prev_ring_base = ctl.ring_base;
    ctl.context_len = ctl.position + n_emit as u64;
    ctl.position += n_emit as u64;
    ctl.ring_base = (ctl.ring_base + 1 + commit as u32) % ring_entries.max(1);
    ctl.window_ids[0] = sampled[commit];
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
}

/// The host sampler: everything, including logit bias, penalties, temperature > 1 and logprobs.
///
/// Order: logit bias; repetition penalty over the prompt's tokens and the emitted ones;
/// frequency and presence penalties over the emitted tokens; then temperature, `min_p`, `top_k`,
/// `top_p` and the draw of [`sample_candidates`]. Log-probabilities are the model's (the raw
/// logits), not those of the distribution these parameters shape.
#[derive(Debug, Default)]
pub struct HostSampler {
    params: SamplingParams,
    /// Per token: whether it is in the prompt, and how often it was emitted. Kept across steps
    /// (a request's history only grows) so a step costs its new tokens, not the whole context.
    seen: HashMap<TokenId, Seen>,
    prompt_len: usize,
    emitted_len: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct Seen {
    in_prompt: bool,
    emitted: u32,
}

impl HostSampler {
    fn sync(&mut self, h: History<'_>) {
        if h.prompt.len() != self.prompt_len || h.emitted.len() < self.emitted_len || (self.prompt_len == 0 && self.emitted_len == 0) {
            self.seen.clear();
            for &t in h.prompt {
                self.seen.entry(t).or_default().in_prompt = true;
            }
            (self.prompt_len, self.emitted_len) = (h.prompt.len(), 0);
        }
        for &t in &h.emitted[self.emitted_len..] {
            self.seen.entry(t).or_default().emitted += 1;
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
}

impl Sampler for HostSampler {
    fn supports(&self, _: &SamplingParams, _: Option<u8>) -> bool {
        true
    }
    fn site(&self) -> SamplerSite {
        SamplerSite::Host
    }
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl) {
        *self = HostSampler { params: p.clone(), ..Default::default() };
        GraphSampler.configure(p, ctl);
    }
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>) -> SmallVec<[Sampled; 4]> {
        let penalties = self.params.has_penalties();
        if penalties {
            self.sync(history);
        }
        let mut out: SmallVec<[Sampled; 4]> = SmallVec::new();
        for (r, &pos) in positions.iter().enumerate() {
            let p = &self.params;
            let mut row = logits.row(r).to_vec();
            for &(id, b) in &p.logit_bias {
                if let Some(v) = row.get_mut(id as usize) {
                    *v += b;
                }
            }
            if penalties {
                self.penalise(&mut row);
            }
            let s = sample_logits(&row, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, pos);
            out.push(s);
            // The next row of the window sees this token as emitted.
            if penalties {
                self.seen.entry(s.token).or_default().emitted += 1;
            }
        }
        // Only what the engine commits stays counted: it comes back in the next history.
        if penalties {
            for s in &out {
                if let Some(e) = self.seen.get_mut(&s.token) {
                    e.emitted -= 1;
                    if e.emitted == 0 && !e.in_prompt {
                        self.seen.remove(&s.token);
                    }
                }
            }
        }
        out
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
        let mut ctl = SpkStepCtl { position: 10, context_len: 10, ring_base: 3, ..Default::default() };
        verify_commit(&mut ctl, &[77], 4);
        assert_eq!((ctl.n_emit, ctl.n_acc, ctl.emit_ids[0]), (1, 0, 77));
        assert_eq!((ctl.position, ctl.context_len, ctl.ring_base, ctl.prev_ring_base), (11, 11, 0, 3));
        assert_eq!(ctl.window_ids[0], 77);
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
    fn a_row_of_a_window_counts_the_tokens_sampled_for_the_rows_before_it() {
        let p = SamplingParams { presence_penalty: 1.0, ..Default::default() };
        let row = [3.0, 2.9, 2.85];
        // Three rows of one window, the same logits: each token sampled is penalised for the rows
        // after it, as it will be once committed.
        let mut s = host(p.clone());
        assert_eq!(pick(&mut s, &row.repeat(3), 3, &[9], &[]), vec![0, 1, 2]);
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

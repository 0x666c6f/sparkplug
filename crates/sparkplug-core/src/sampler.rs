//! Sampling (ARCHITECTURE.md §3.5, CUDA_KERNELS.md K14). One algorithm, used by the in-graph
//! sampler of the reference backend and by `HostSampler`, so both pick the same token from the
//! same distribution and seed.
use smallvec::SmallVec;

use crate::backend::{SpkStepCtl, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, CTL_STOP_HIT};
use crate::ids::{Position, TokenId};
use crate::numerics::uniform_at;

/// Per-request sampling parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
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
        Ok(())
    }
    fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repetition_penalty != 1.0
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

pub trait Sampler: Send {
    fn supports(&self, p: &SamplingParams, logprobs: Option<u8>) -> bool;
    fn site(&self) -> SamplerSite;
    /// Writes the per-request fields of the step control block.
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl);
    /// Host site only.
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: &[TokenId]) -> SmallVec<[Sampled; 4]>;
}

/// Samples one token from `(id, logit)` candidates for the token at `position`.
///
/// Temperature 0: argmax, ties to the lower id. Otherwise `softmax(logit/T)`, then `min_p`
/// (`p ≥ min_p·p_max`), `top_k`, `top_p`, renormalise, inverse-CDF draw with the Philox variate
/// of `(seed, position)`.
pub fn sample_candidates(cands: &[(TokenId, f32)], temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64, position: Position) -> Sampled {
    assert!(!cands.is_empty());
    if temperature == 0.0 {
        let mut best = cands[0];
        for &c in &cands[1..] {
            if c.1 > best.1 || (c.1 == best.1 && c.0 < best.0) {
                best = c;
            }
        }
        return Sampled { token: best.0, logprob: 0.0 };
    }
    // Sort by logit descending, ties by id ascending: deterministic order for the CDF.
    let mut c: Vec<(TokenId, f32)> = cands.to_vec();
    c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    let m = c[0].1 / temperature;
    let mut p: Vec<f64> = c.iter().map(|x| ((x.1 / temperature - m) as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= z);
    let mut keep = p.len();
    if min_p > 0.0 {
        let thr = min_p as f64 * p[0];
        keep = keep.min(p.iter().take_while(|&&v| v >= thr).count().max(1));
    }
    if top_k > 0 {
        keep = keep.min(top_k as usize);
    }
    if top_p < 1.0 {
        let mut cum = 0.0;
        let mut n = 0;
        for &v in &p[..keep] {
            n += 1;
            cum += v;
            if cum >= top_p as f64 {
                break;
            }
        }
        keep = n.max(1);
    }
    let z2: f64 = p[..keep].iter().sum();
    let u = uniform_at(seed, position) as f64 * z2;
    let mut cum = 0.0;
    let mut pick = keep - 1;
    for (i, &v) in p[..keep].iter().enumerate() {
        cum += v;
        if u < cum {
            pick = i;
            break;
        }
    }
    Sampled { token: c[pick].0, logprob: (p[pick] / z2).ln() as f32 }
}

/// Samples from a full logit row.
pub fn sample_logits(logits: &[f32], temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64, position: Position) -> Sampled {
    let cands: Vec<(TokenId, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l)).collect();
    sample_candidates(&cands, temperature, top_k, top_p, min_p, seed, position)
}

/// `verify_commit` (K14) on the host or in the reference backend: with drafts
/// `ctl.window_ids[1..=K]` and samples `y_0…y_K`, accept the leading matches, emit
/// `y_0…y_{n_acc}` truncated at the first stop token, and advance the control block.
pub fn verify_commit(ctl: &mut SpkStepCtl, sampled: &[TokenId], ring_entries: u32) {
    let k = ctl.k_drafts as usize;
    assert!(sampled.len() > k);
    let mut n_acc = 0;
    while n_acc < k && sampled[n_acc] == ctl.window_ids[n_acc + 1] {
        n_acc += 1;
    }
    let stops = &ctl.stop_ids[..ctl.n_stop_ids as usize];
    let mut n_emit = n_acc + 1;
    let mut flags = 0;
    if let Some(i) = sampled[..n_emit].iter().position(|t| stops.contains(t)) {
        n_emit = i + 1;
        flags |= CTL_STOP_HIT;
    }
    let commit = n_emit - 1;
    ctl.n_acc = n_acc as u32;
    ctl.n_emit = n_emit as u32;
    ctl.emit_ids = [0; 8];
    ctl.emit_ids[..n_emit].copy_from_slice(&sampled[..n_emit]);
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

/// The in-graph sampler (K14): greedy and plain temperature / top-p / top-k / min-p sampling.
#[derive(Debug, Default)]
pub struct GraphSampler;

impl Sampler for GraphSampler {
    fn supports(&self, p: &SamplingParams, logprobs: Option<u8>) -> bool {
        logprobs.is_none() && p.logit_bias.is_empty() && !p.has_penalties() && p.temperature <= 1.0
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
    fn sample(&mut self, _: LogitRows<'_>, _: &[Position], _: &[TokenId]) -> SmallVec<[Sampled; 4]> {
        unreachable!("the graph sampler samples on the device")
    }
}

/// The host sampler: everything, including logit bias, penalties and logprobs.
#[derive(Debug, Default)]
pub struct HostSampler {
    params: SamplingParams,
}

impl Sampler for HostSampler {
    fn supports(&self, _: &SamplingParams, _: Option<u8>) -> bool {
        true
    }
    fn site(&self) -> SamplerSite {
        SamplerSite::Host
    }
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl) {
        self.params = p.clone();
        GraphSampler.configure(p, ctl);
    }
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: &[TokenId]) -> SmallVec<[Sampled; 4]> {
        let p = &self.params;
        let mut out = SmallVec::new();
        for (r, &pos) in positions.iter().enumerate() {
            let mut row = logits.data[r * logits.vocab..(r + 1) * logits.vocab].to_vec();
            for &(id, b) in &p.logit_bias {
                if let Some(v) = row.get_mut(id as usize) {
                    *v += b;
                }
            }
            if p.has_penalties() {
                let mut counts = std::collections::HashMap::<TokenId, u32>::new();
                for &t in history {
                    *counts.entry(t).or_default() += 1;
                }
                for (&t, &n) in &counts {
                    if let Some(v) = row.get_mut(t as usize) {
                        if p.repetition_penalty != 1.0 {
                            *v = if *v > 0.0 { *v / p.repetition_penalty } else { *v * p.repetition_penalty };
                        }
                        *v -= p.presence_penalty + p.frequency_penalty * n as f32;
                    }
                }
            }
            out.push(sample_logits(&row, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, pos));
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

    #[test]
    fn host_sampler_applies_logit_bias() {
        let mut s = HostSampler::default();
        let mut ctl = SpkStepCtl::default();
        s.configure(&SamplingParams { logit_bias: vec![(0, 100.0)], ..Default::default() }, &mut ctl);
        let out = s.sample(LogitRows { data: &[0.0, 1.0, 2.0], vocab: 3 }, &[0], &[]);
        assert_eq!(out[0].token, 0);
        assert!(!GraphSampler.supports(&SamplingParams { logit_bias: vec![(0, 1.0)], ..Default::default() }, None));
        assert!(GraphSampler.supports(&SamplingParams::greedy(), None));
        assert!(!GraphSampler.supports(&SamplingParams::greedy(), Some(2)));
    }
}

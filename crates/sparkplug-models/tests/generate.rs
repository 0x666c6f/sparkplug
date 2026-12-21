//! End-to-end generation on the tiny fixture at K = 0 (seam S1, reference backend).
//!
//! The expected values are equivalences the architecture guarantees independently of this code:
//! decode and prefill compute the same function, so a continuation produced by K09/K03/K06 must be
//! what a fresh prefill (K10/K04/K07) of the same tokens predicts, whatever the pass split.
mod common;

use common::*;
use sparkplug_core::engine::{emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest};
use sparkplug_core::ids::RecipeId;
use sparkplug_core::CachePolicy;

#[test]
fn greedy_generation_runs_to_the_length_limit() {
    let r = rig();
    let prompt = r.prompt("The quick brown fox");
    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 12));
    assert_eq!(finish_reason(&ev), Some(FinishReason::Length), "{ev:?}");
    let out = emitted_tokens(&ev);
    assert_eq!(out.len(), 12);
    assert!(out.iter().all(|&t| t < 512));
    match ev.last() {
        Some(Event::Finished { usage, .. }) => {
            assert_eq!(usage.prompt_tokens as usize, prompt.len());
            assert_eq!(usage.completion_tokens, 12);
        }
        other => panic!("last event {other:?}"),
    }
    assert!(matches!(ev[0], Event::Started { prompt_tokens, .. } if prompt_tokens as usize == prompt.len()));
}

/// The token after `prompt ++ out[..n-1]` predicted by a fresh, uncached prefill.
fn prefill_prediction(r: &Rig, prompt: &[u32], out: &[u32], n: usize) -> u32 {
    let mut p = prompt.to_vec();
    p.extend_from_slice(&out[..n - 1]);
    let mut req = GenerateRequest::greedy(p, 1);
    req.cache = CachePolicy::Bypass;
    emitted_tokens(&r.run(req))[0]
}

fn decode_matches_prefill(recipe: RecipeId) {
    let r = rig_with(RigOptions { recipe, ..Default::default() });
    let prompt = long_prompt(&r, 40);
    let out = r.greedy(&prompt, 24);
    assert_eq!(out.len(), 24);
    // A model stuck on one token would make the comparison vacuous.
    let distinct: std::collections::BTreeSet<_> = out.iter().collect();
    assert!(distinct.len() >= 4, "degenerate continuation {out:?}");
    for n in [2, 7, 24] {
        assert_eq!(prefill_prediction(&r, &prompt, &out, n), out[n - 1], "token {n} of {out:?}");
    }
}

#[test]
fn decode_continues_exactly_as_a_fresh_prefill_predicts_w25() {
    decode_matches_prefill(RecipeId::W25_INT4_MXFP8);
}

#[test]
fn decode_continues_exactly_as_a_fresh_prefill_predicts_mxfp4() {
    decode_matches_prefill(RecipeId::MXFP4);
}

#[test]
fn chunked_prefill_matches_a_single_pass() {
    let one = rig();
    let prompt = long_prompt(&one, 150);
    let want = one.greedy(&prompt, 8);
    let chunked = rig_with(RigOptions { max_prefill_rows: 64, ..Default::default() });
    assert_eq!(chunked.greedy(&prompt, 8), want);
    assert_eq!(chunked.engine.stats().prefill_passes, 3);
}

#[test]
fn host_sampler_agrees_with_the_graph_sampler() {
    let r = rig();
    let prompt = long_prompt(&r, 30);
    let graph = r.greedy(&prompt, 10);
    let mut req = GenerateRequest::greedy(prompt.clone(), 10);
    req.logprobs = Some(3);
    req.cache = CachePolicy::Bypass;
    let ev = r.run(req);
    assert_eq!(emitted_tokens(&ev), graph);
    assert!(r.engine.stats().host_sampler_steps >= 10);
    // Each step's top-1 log-probability is the emitted token's.
    for e in &ev {
        if let Event::Tokens { ids, logprobs: Some(lp) } = e {
            assert_eq!(lp[0].token, ids[0]);
            assert_eq!(lp[0].top[0].0, ids[0]);
            assert!(lp[0].logprob <= 0.0);
        }
    }
}

/// `ignore_eos` runs to the token budget (fixed-budget benchmarks); other stop ids still stop.
#[test]
fn ignore_eos_runs_to_the_budget() {
    use sparkplug_core::engine::{emitted_tokens, finish_reason, FinishReason, GenerateRequest};
    let r = common::rig();
    let p = r.prompt("The quick brown fox");
    let base = r.run(GenerateRequest::greedy(p.clone(), 40));
    let eos_hit = finish_reason(&base) == Some(FinishReason::Stop);
    let ev = r.run(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(p, 40) });
    assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
    assert_eq!(emitted_tokens(&ev).len(), 40);
    let b = emitted_tokens(&base);
    assert_eq!(&emitted_tokens(&ev)[..b.len().min(40)], &b[..b.len().min(40)], "same tokens up to where EOS stopped (eos hit: {eos_hit})");
}

//! H-1…H-8: the host sampler at seam S1 (ARCHITECTURE.md §3.5) — logprobs, logit bias,
//! repetition, presence and frequency penalties, temperature above 1, and the steps it takes
//! over from K14 — on the tiny fixture and the reference backend, alone and under speculation.
//!
//! A request the graph sampler declines runs split steps: the trunk and the full head, the host
//! sampler over the rows' logits, then verification and the drafter. What it emits must not
//! depend on K: the token at a position is a function of the logits at that position, of the
//! tokens before it and of `(seed, position)`.
mod common;

use std::collections::HashSet;

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, TokenLogprobs};
use sparkplug_core::ids::TokenId;
use sparkplug_core::SamplingParams;

const MIXED: &[[Draft; 2]] = &[[Right, Right], [Right, Wrong], [Wrong, Right], [Right, Right], [Wrong, Wrong], [Right, Natural], [Natural, Natural]];
const ALL_RIGHT: &[[Draft; 2]] = &[[Right, Right]];
const ALL_WRONG: &[[Draft; 2]] = &[[Wrong, Wrong]];

fn logprobs_of(ev: &[Event]) -> Vec<TokenLogprobs> {
    let mut out = vec![];
    for e in ev {
        if let Event::Tokens { ids, logprobs } = e {
            let lp = logprobs.as_ref().expect("a request with logprobs carries them on every step");
            assert_eq!(lp.len(), ids.len(), "one entry per emitted token");
            assert!(lp.iter().zip(ids).all(|(l, &t)| l.token == t));
            out.extend(lp.iter().cloned());
        }
    }
    out
}

fn step_sizes(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

fn sampled(prompt: &[TokenId], n: u32, sampling: SamplingParams) -> GenerateRequest {
    GenerateRequest { sampling, ..fixed(prompt, n) }
}

/// H-1: logprobs are the model's distribution over the vocabulary — one entry per emitted token,
/// its top-N in descending order — and asking for them does not change the tokens.
#[test]
fn h1_logprobs_describe_the_distribution_and_leave_the_tokens_alone() {
    let r = rig();
    let prompt = long_prompt(&r, 30);
    let want = emitted_tokens(&r.run(fixed(&prompt, 20)));
    assert_eq!(r.engine.stats().host_sampler_steps, 0);
    let ev = r.run(GenerateRequest { logprobs: Some(5), ..fixed(&prompt, 20) });
    assert_eq!(emitted_tokens(&ev), want, "the host sampler and K14 pick the same greedy token");
    let lp = logprobs_of(&ev);
    assert_eq!(lp.len(), 20);
    for l in &lp {
        assert_eq!(l.top.len(), 5);
        assert!(l.top.windows(2).all(|w| w[0].1 >= w[1].1), "{:?}", l.top);
        // Greedy: the token is the most probable one.
        assert_eq!((l.token, l.logprob), l.top[0]);
        assert!(l.logprob < 0.0 && l.logprob > (1.0f32 / 512.0).ln() - 20.0);
        assert!(l.top.iter().map(|t| (t.1 as f64).exp()).sum::<f64>() <= 1.0 + 1e-5);
    }
    assert_eq!(r.engine.stats().host_sampler_steps, 20);
    assert_eq!(r.engine.telemetry().sampler_steps(true), 20);
    // `logprobs: Some(0)`: the token's own log-probability, no alternatives.
    let ev = r.run(GenerateRequest { logprobs: Some(0), ..fixed(&prompt, 4) });
    assert!(logprobs_of(&ev).iter().zip(&lp).all(|(a, b)| a.top.is_empty() && (a.token, a.logprob) == (b.token, b.logprob)));
}

/// H-2: under speculation a request with logprobs emits the tokens and the log-probabilities of
/// K = 0 — the logits of a window's row are those of the single-row step at its position.
#[test]
fn h2_logprobs_are_the_same_at_every_k() {
    let base = rig();
    let prompt = long_prompt(&base, 45);
    let request = || GenerateRequest { logprobs: Some(3), ..fixed(&prompt, 31) };
    let want = base.run(request());
    let (tokens, lp) = (emitted_tokens(&want), logprobs_of(&want));
    for pattern in [ALL_RIGHT, MIXED, ALL_WRONG] {
        let (r, script) = scripted_rig(2, RigOptions::default());
        script.set(prompt.len(), &tokens, pattern);
        let ev = r.run(request());
        assert_eq!(emitted_tokens(&ev), tokens, "{pattern:?}");
        assert_eq!(logprobs_of(&ev), lp, "{pattern:?}");
        if pattern == ALL_RIGHT {
            assert_eq!(step_sizes(&ev), [vec![1], vec![3; 10]].concat());
        }
        // Every program sampled on the host: the first token and each step.
        assert_eq!(r.engine.telemetry().sampler_steps(true), step_sizes(&ev).len() as u64);
        assert_eq!(r.engine.telemetry().sampler_steps(false), 0);
    }
}

/// H-3: logit bias moves the choice: a banned token gives way to the runner-up, a favoured one
/// is all the request emits.
#[test]
fn h3_logit_bias_bans_and_forces_tokens() {
    let r = rig();
    let prompt = long_prompt(&r, 12);
    let plain = logprobs_of(&r.run(GenerateRequest { logprobs: Some(2), ..fixed(&prompt, 1) }));
    let (best, runner_up) = (plain[0].top[0].0, plain[0].top[1].0);
    let biased = |bias: Vec<(TokenId, f32)>, n| emitted_tokens(&r.run(sampled(&prompt, n, SamplingParams { logit_bias: bias, ..SamplingParams::greedy() })));
    assert_eq!(biased(vec![(best, -100.0)], 1), vec![runner_up]);
    assert_eq!(biased(vec![(best, 0.0)], 1), vec![best]);
    assert_eq!(biased(vec![(300, 100.0)], 12), vec![300; 12]);
    // The same under speculation: the drafter cannot know the bias, verification does.
    let (k2, script) = scripted_rig(2, RigOptions::default());
    script.set(prompt.len(), &[300; 12], MIXED);
    let ev = k2.run(sampled(&prompt, 12, SamplingParams { logit_bias: vec![(300, 100.0)], ..SamplingParams::greedy() }));
    assert_eq!(emitted_tokens(&ev), vec![300; 12]);
    assert!(step_sizes(&ev).contains(&3), "{:?}", step_sizes(&ev));
}

/// H-4: penalties count the tokens before each row — the rows of a window included — so a
/// penalised request emits the same tokens at every K, greedy or seeded.
#[test]
fn h4_penalties_are_the_same_at_every_k() {
    let base = rig();
    let prompt = long_prompt(&base, 60);
    let plain = emitted_tokens(&base.run(fixed(&prompt, 40)));
    let cases = [
        SamplingParams { repetition_penalty: 1.3, ..SamplingParams::greedy() },
        SamplingParams { presence_penalty: 0.6, frequency_penalty: 0.3, ..SamplingParams::greedy() },
        SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            seed: 3,
            repetition_penalty: 1.2,
            presence_penalty: 0.4,
            frequency_penalty: 0.2,
            ..SamplingParams::greedy()
        },
        SamplingParams { temperature: 1.4, top_k: 40, seed: 9, frequency_penalty: 0.5, ..SamplingParams::greedy() },
    ];
    for (i, p) in cases.into_iter().enumerate() {
        let want = emitted_tokens(&rig().run(sampled(&prompt, 40, p.clone())));
        assert_ne!(want, plain, "case {i}: the parameters matter");
        for pattern in [ALL_RIGHT, MIXED, ALL_WRONG] {
            let (r, script) = scripted_rig(2, RigOptions::default());
            script.set(prompt.len(), &want, pattern);
            let ev = r.run(sampled(&prompt, 40, p.clone()));
            assert_eq!(emitted_tokens(&ev), want, "case {i}, {pattern:?}");
            if pattern == ALL_RIGHT {
                assert_eq!(step_sizes(&ev), [vec![1], vec![3; 13]].concat(), "case {i}");
            }
        }
    }
}

/// H-5: a presence penalty larger than any logit difference makes every emitted token new; the
/// prompt's tokens stay free (presence counts the emitted tokens), unless the repetition penalty, which
/// counts the prompt too, is what is asked for.
#[test]
fn h5_a_large_presence_penalty_never_repeats_a_token() {
    let base = rig();
    let prompt = long_prompt(&base, 25);
    let plain = emitted_tokens(&base.run(fixed(&prompt, 60)));
    assert!(plain.iter().collect::<HashSet<_>>().len() < 60, "greedy decoding of the tiny fixture repeats itself");
    let p = SamplingParams { presence_penalty: 100.0, ..SamplingParams::greedy() };
    let want = emitted_tokens(&rig().run(sampled(&prompt, 60, p.clone())));
    assert_eq!(want.iter().collect::<HashSet<_>>().len(), 60);
    // The first token is the unpenalised one: nothing was emitted before it.
    assert_eq!(want[0], plain[0]);
    let (r, script) = scripted_rig(2, RigOptions::default());
    script.set(prompt.len(), &want, ALL_RIGHT);
    let ev = r.run(sampled(&prompt, 60, p));
    assert_eq!(emitted_tokens(&ev), want);
    assert!(step_sizes(&ev)[1..].iter().all(|&n| n == 3 || n == 2), "{:?}", step_sizes(&ev));
    // The repetition penalty reaches the prompt: with a large one the first token changes if the
    // unpenalised choice was a prompt token, and no prompt token is ever emitted.
    let rep = emitted_tokens(&rig().run(sampled(&prompt, 30, SamplingParams { repetition_penalty: 1000.0, ..SamplingParams::greedy() })));
    let in_prompt: HashSet<TokenId> = prompt.iter().copied().collect();
    assert!(rep.iter().all(|t| !in_prompt.contains(t)), "{rep:?}");
    assert_eq!(rep.iter().collect::<HashSet<_>>().len(), 30);
}

/// H-6: temperature above 1 is the host sampler's; it is seeded like every other draw.
#[test]
fn h6_temperature_above_one_samples_on_the_host_by_seed() {
    let r = rig();
    let prompt = long_prompt(&r, 35);
    let run = |seed| emitted_tokens(&r.run(sampled(&prompt, 30, SamplingParams { temperature: 1.6, seed, ..SamplingParams::greedy() })));
    let (a, b, c) = (run(1), run(1), run(2));
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_ne!(a, emitted_tokens(&r.run(fixed(&prompt, 30))));
    assert_eq!(r.engine.telemetry().sampler_steps(true), 90);
    // Hotter is more diverse: at temperature 5 the tiny fixture's 512 tokens are nearly uniform.
    let hot = emitted_tokens(&r.run(sampled(&prompt, 200, SamplingParams { temperature: 5.0, seed: 4, ..SamplingParams::greedy() })));
    let warm = emitted_tokens(&r.run(sampled(&prompt, 200, SamplingParams { temperature: 0.2, seed: 4, ..SamplingParams::greedy() })));
    let distinct = |v: &[TokenId]| v.iter().collect::<HashSet<_>>().len();
    assert!(distinct(&hot) > distinct(&warm), "{} against {}", distinct(&hot), distinct(&warm));
}

/// H-7: where a request is sampled, by its parameters: K14 takes greedy requests and low
/// temperatures with `min_p`, from the screen's candidates or from the full head's logits — the
/// first token included, which comes from the prefill's full head; the host takes the rest.
#[test]
fn h7_the_sampler_site_follows_the_parameters() {
    let prompt = |r: &Rig| long_prompt(r, 20);
    // (screen configured, request) → (programs sampled on the host, tokens, steps the screen served).
    let site = |screen: bool, req: &dyn Fn(&[TokenId]) -> GenerateRequest| {
        let head = sparkplug_core::engine::HeadConfig { screen, ..Default::default() };
        let r = rig_with(RigOptions { head, ..Default::default() });
        let ev = r.run(req(&prompt(&r)));
        let tel = r.engine.telemetry();
        assert_eq!(tel.sampler_steps(true) + tel.sampler_steps(false), 10);
        assert_eq!(r.engine.stats().host_sampler_steps, tel.sampler_steps(true));
        (tel.sampler_steps(true), emitted_tokens(&ev), tel.head_steps(true))
    };
    let greedy = |p: &[TokenId]| fixed(p, 10);
    let warm = |p: &[TokenId]| sampled(p, 10, SamplingParams { temperature: 0.7, min_p: 0.01, seed: 6, ..SamplingParams::greedy() });
    let warm_with_logprobs = |p: &[TokenId]| GenerateRequest { logprobs: Some(1), ..warm(p) };
    let no_min_p = |p: &[TokenId]| sampled(p, 10, SamplingParams { temperature: 0.7, seed: 6, ..SamplingParams::greedy() });
    let hot = |p: &[TokenId]| sampled(p, 10, SamplingParams { temperature: 1.3, min_p: 0.01, seed: 6, ..SamplingParams::greedy() });
    let with_logprobs = |p: &[TokenId]| GenerateRequest { logprobs: Some(1), ..fixed(p, 10) };
    let (host, greedy_full, screened) = site(false, &greedy);
    assert_eq!((host, screened), (0, 0));
    let (host, greedy_screened, screened) = site(true, &greedy);
    assert_eq!((host, screened), (0, 9), "every step but the first token, which the prefill's full head serves");
    assert_eq!(greedy_screened, greedy_full);
    // Non-greedy sampling runs in the graph from either head.
    let (host, warm_full, screened) = site(false, &warm);
    assert_eq!((host, screened), (0, 0), "K14 draws from the full head's logits");
    let (host, warm_graph, screened) = site(true, &warm);
    assert_eq!((host, screened), (0, 9), "K14 draws from the candidates, and the first token from the prefill's logits");
    assert_eq!(warm_graph, warm_full);
    // The same parameters on the host (logprobs put them there): the same tokens.
    let (host, warm_host, screened) = site(true, &warm_with_logprobs);
    assert_eq!((host, screened), (10, 0));
    assert_eq!(warm_graph, warm_host, "the same token from the same distribution and seed on both sites");
    assert_ne!(warm_graph, greedy_full);
    for req in [&no_min_p as &dyn Fn(&[TokenId]) -> GenerateRequest, &hot, &with_logprobs] {
        let (host, _, screened) = site(true, req);
        assert_eq!((host, screened), (10, 0), "the host sampler reads the full head's logits");
    }
}

/// H-8: a draw of K14 that keeps more tokens than its working set holds is the host's for that
/// step — the first token included, with and without drafts — and the tokens are those of a
/// run in which every draw fits; what the redone steps left in the slot is what that run leaves.
#[test]
fn h8_a_draw_that_overflows_k14_is_redone_on_the_host() {
    use sparkplug_core::backend::{SpkSampleArgs, SPK_SV_SAMPLE};
    use sparkplug_core::telemetry::HeadFallback;
    let warm = |p: &[TokenId], n: u32| sampled(p, n, SamplingParams { temperature: 0.9, min_p: 0.005, top_p: 0.97, seed: 11, ..SamplingParams::greedy() });
    let plain = rig();
    let prompt = long_prompt(&plain, 30);
    let want = emitted_tokens(&plain.run(warm(&prompt, 61)));
    assert_eq!(plain.engine.telemetry().sampler_steps(true), 0, "K14 drew every token");
    // A working set of one token overflows whenever `min_p` keeps two: at every draw, or at
    // every third launch that samples.
    let narrow = |every: u32| -> sparkplug_core::testing::SampleRewrite {
        let mut launches = 0;
        Box::new(move |a: SpkSampleArgs| {
            launches += u32::from(a.ops & SPK_SV_SAMPLE != 0);
            if a.ops & SPK_SV_SAMPLE != 0 && launches % every == 0 {
                SpkSampleArgs { cap: 1, ..a }
            } else {
                a
            }
        })
    };
    for every in [1, 3] {
        let r = rig_with(RigOptions { rewrite_sample: Some(narrow(every)), ..Default::default() });
        assert_eq!(emitted_tokens(&r.run(warm(&prompt, 61))), want, "every {every}");
        let tel = r.engine.telemetry();
        let redone = tel.head_fallbacks(HeadFallback::Overflow);
        assert!(if every == 1 { redone > 50 } else { (10..30).contains(&redone) }, "every {every}: {redone} steps redone");
        assert_eq!((tel.sampler_steps(true), tel.sampler_steps(false)), (redone, 61 - redone), "every {every}");
        // A greedy request never overflows: K14 keeps nothing but the best token.
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 20))), emitted_tokens(&plain.run(fixed(&prompt, 20))));
        assert_eq!(tel.head_fallbacks(HeadFallback::Overflow), redone);
    }
    // Under speculation the host's tokens are verified against the drafts and the drafter runs
    // again from them: the tokens and the slot of a run whose draws all fit. (The script hands
    // a redone step the next entry of its pattern, so the windows are compared where every
    // draft is right.)
    let patterns: [&[[Draft; 2]]; 3] = [ALL_RIGHT, MIXED, &[[Natural, Natural]]];
    for pattern in patterns {
        let state = |rewrite: Option<sparkplug_core::testing::SampleRewrite>| {
            let (r, script) = scripted_rig(2, RigOptions { rewrite_sample: rewrite, ..Default::default() });
            script.set(prompt.len(), &want, pattern);
            let ev = r.run(warm(&prompt, 61));
            assert_eq!(emitted_tokens(&ev), want, "{pattern:?}");
            let (ctl, view) = (r.ctl(&script), r.slot_view(&script));
            let n = ctl.context_len;
            assert_eq!(n as usize, prompt.len() + 60);
            let ring = r.backend.read_bytes(view.ring + ctl.ring_base as u64 * r.recurrent_bytes, r.recurrent_bytes as usize);
            ((r.kv(&view, 0, n), r.kv(&view, 1, n), ring), step_sizes(&ev), r.engine.telemetry().head_fallbacks(HeadFallback::Overflow))
        };
        let (reference, windows, redone) = state(None);
        assert_eq!(redone, 0);
        for every in [1, 2] {
            let (got, steps, redone) = state(Some(narrow(every)));
            assert!(redone > 5, "{pattern:?}, every {every}: {redone} steps redone");
            assert!(got == reference, "{pattern:?}, every {every}");
            assert!(pattern != ALL_RIGHT || steps == windows, "every {every}: {steps:?}");
        }
    }
}

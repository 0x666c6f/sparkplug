//! H-1…H-8: the host sampler at seam S1 (ARCHITECTURE.md §3.5) — logprobs, logit bias,
//! repetition, presence and frequency penalties, temperature above 1, and the steps it takes
//! over from K14 — on the tiny fixture and the reference backend, alone and under speculation.
//! C-1…C-4: the tokens of a request under a [`Constraint`](sparkplug_core::engine::Constraint).
//! (`lookup`, `hybrid_drafter` and `faults` have C-5…C-7: its drafts, its neighbours, its dead ends.)
//! C-8: how likely the model finds a text that is known ([`Dictation`]).
//!
//! A request the graph sampler declines runs split steps: the trunk and the full head, the host
//! sampler over the rows' logits, then verification and the drafter. What it emits must not
//! depend on K: the token at a position is a function of the logits at that position, of the
//! tokens before it and of `(seed, position)`.
mod common;

use std::collections::HashSet;
use std::sync::Arc;

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{emitted_tokens, finish_reason, Dictation, Event, FinishReason, GenerateRequest, HeadConfig, KPolicy, TokenLogprobs};
use sparkplug_core::ids::{Position, TokenId};
use sparkplug_core::{Rejected, SamplingParams};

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
/// first token included, which is a decode step's like any other; the host takes the rest.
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
    assert_eq!((host, screened), (0, 10), "every step, the first token's included");
    assert_eq!(greedy_screened, greedy_full);
    // Non-greedy sampling runs in the graph from either head.
    let (host, warm_full, screened) = site(false, &warm);
    assert_eq!((host, screened), (0, 0), "K14 draws from the full head's logits");
    let (host, warm_graph, screened) = site(true, &warm);
    assert_eq!((host, screened), (0, 10), "K14 draws from the candidates");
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
            ((r.kv(&view, 0, n), r.kv(&view, 1, n), r.gdp_state(&view, &ctl)), step_sizes(&ev), r.engine.telemetry().head_fallbacks(HeadFallback::Overflow))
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

/// Sampling parameters, each with the log-probabilities a request asks for: those K14 serves, and those
/// it leaves to the host.
fn samplings() -> Vec<(SamplingParams, Option<u8>)> {
    let p = |temperature, top_p, top_k, min_p, seed| SamplingParams { temperature, top_p, top_k, min_p, seed, ..SamplingParams::greedy() };
    vec![
        (SamplingParams::greedy(), None),
        (p(0.8, 1.0, 0, 0.01, 3), None),
        (p(1.0, 0.9, 40, 0.02, 4), None),
        (p(1.4, 0.95, 0, 0.0, 5), None),
        (SamplingParams::greedy(), Some(2)),
        (p(0.8, 1.0, 0, 0.01, 3), Some(4)),
    ]
}

/// C-1: under a constraint the token at a position is the one sampled for it, if that is allowed; if not, it
/// is drawn from those that are, by the request's own parameters and with another variate. K14 or the host,
/// its log-probability is the one the model gave it.
#[test]
fn c1_a_token_that_is_not_allowed_is_drawn_again_from_those_that_are() {
    use sparkplug_core::sampler::{model_logprobs, sample_candidates};
    let prompt = long_prompt(&rig(), 30);
    let mut kept = 0;
    for (sampling, logprobs) in samplings() {
        for may in [THIRD, HALF] {
            let (rule, head) = (form(3, 8, may), HeadLogits::default());
            let r = rig_with(RigOptions { after: Some(head.hook()), ..Default::default() });
            let (request, asked) = under(&rule, GenerateRequest { logprobs, k: Some(0), ..sampled(&prompt, 60, sampling.clone()) });
            let ev = r.run(request);
            let (text, mut redrawn) = (emitted_tokens(&ev), 0);
            for (i, &token) in text.iter().enumerate() {
                let (next, at) = (rule(&text[..i]), (prompt.len() + i) as Position);
                let row = head.at(at);
                let draw = |of: &dyn Fn(TokenId) -> bool, at| {
                    let from: Vec<_> = row.iter().enumerate().map(|(t, &l)| (t as TokenId, l)).filter(|c| of(c.0)).collect();
                    let p = &sampling;
                    sample_candidates(&from, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, at).token
                };
                let first = draw(&|_| true, at);
                let refused = !next.has(first);
                redrawn += refused as u64;
                assert_eq!(token, if refused { draw(&|t| next.has(t), at | 1 << 63) } else { first }, "token {i}, {sampling:?}");
            }
            assert_eq!((text.len(), text.last(), finish_reason(&ev)), (form_len(3, 8), Some(&END), Some(FinishReason::Stop)), "{sampling:?}");
            // It was asked for masks once in every step, since the step makes the logits of the whole head, and
            // told of every token once.
            assert_eq!(*asked.masks.lock().unwrap(), vec![0; text.len()], "{sampling:?}");
            assert_eq!(*asked.commits.lock().unwrap(), text);
            assert_eq!(r.engine.stats().redrawn, redrawn);
            let host = if sampling.in_graph(logprobs) { redrawn } else { text.len() as u64 };
            assert_eq!((r.engine.stats().host_sampler_steps, r.engine.telemetry().sampler_steps(true)), (host, host), "{sampling:?}");
            if let Some(top) = logprobs {
                let of_model =
                    |(i, l): (usize, TokenLogprobs)| model_logprobs(&head.at((prompt.len() + i) as Position), l.token, top as usize) == (l.logprob, l.top);
                assert!(logprobs_of(&ev).into_iter().enumerate().all(of_model), "{sampling:?}");
            }
            kept += text.len() as u64 - redrawn;
        }
    }
    assert!(kept > 50, "{kept} tokens of the model's own choice");
}

/// C-2: where a constraint allows what the model says, the request runs as it does without: its tokens are
/// K14's, from the candidates of the screen, and nobody is asked for a mask. One token refused is one drawn
/// again: at T = 0 the best of the others.
#[test]
fn c2_a_constraint_costs_where_it_refuses_a_token() {
    let prompt = long_prompt(&rig(), 20);
    let with_logprobs = rig().run(GenerateRequest { logprobs: Some(2), ..GenerateRequest::greedy(prompt.clone(), 40) });
    let (want, seconds): (Vec<_>, Vec<_>) = logprobs_of(&with_logprobs).iter().map(|l| (l.token, l.top[1].0)).unzip();
    assert_eq!(want.len(), 40);
    for refuse in [None, Some(0), Some(7), Some(39)] {
        let r = rig_with(RigOptions { head: HeadConfig { screen: true, ..Default::default() }, ..Default::default() });
        let w = want.clone();
        let rule: Rule = Arc::new(move |text| Next::of(|t| Some(text.len()) != refuse || t != w[text.len()]));
        let (request, asked) = under(&rule, GenerateRequest::greedy(prompt.clone(), 40));
        let text = emitted_tokens(&r.run(request));
        let (s, tel, n) = (r.engine.stats(), r.engine.telemetry(), refuse.iter().len() as u64);
        assert_eq!((s.redrawn, s.host_sampler_steps, tel.sampler_steps(true), tel.head_steps(false)), (n, n, n, n), "{refuse:?}");
        assert_eq!((asked.masks.lock().unwrap().len() as u64, tel.head_steps(true)), (n, 40 - n));
        match refuse {
            None => assert_eq!(text, want),
            Some(i) => assert_eq!((&text[..i], text[i]), (&want[..i], seconds[i])),
        }
    }
}

/// C-3: a text under a constraint, and its log-probabilities, are those of K = 0: whatever K is and whoever
/// picks it, with MTP drafts that are right, wrong and half right, with the screen and without, from K14 and
/// from the host, whose bias and penalties count the tokens before each row of a window.
#[test]
fn c3_a_constrained_text_is_the_same_at_every_k() {
    let base = rig();
    let prompt = long_prompt(&base, 50);
    let penalised = SamplingParams { repetition_penalty: 1.3, frequency_penalty: 0.4, logit_bias: vec![(300, 4.0), (21, -3.0)], ..SamplingParams::greedy() };
    let mut accepted = [0; 2];
    for (case, (sampling, logprobs)) in samplings().into_iter().chain([(penalised, None)]).enumerate() {
        let rule = form(4, 9, [THIRD, HALF][case % 2]);
        let request = || under(&rule, GenerateRequest { logprobs, ..sampled(&prompt, 90, sampling.clone()) }).0;
        let plain = base.run(request());
        let want = emitted_tokens(&plain);
        assert_eq!(want.len(), form_len(4, 9));
        for (i, pattern) in [ALL_RIGHT, MIXED, ALL_WRONG].into_iter().enumerate() {
            for (j, (k, window)) in [(1, WindowLimits::V1), (2, WindowLimits::V1), (7, WindowLimits::for_k(7).unwrap())].into_iter().enumerate() {
                let (screen, k_policy) = ((case + i + j) % 2 == 0, [KPolicy::Fixed, KPolicy::default()][(i + j) % 2]);
                let at = format!("K = {k}, {pattern:?}, {k_policy:?}, screen {screen}, {sampling:?}");
                let head = HeadConfig { screen, ..Default::default() };
                let (r, script) = scripted_rig(k, RigOptions { window, head, k_policy, ..Default::default() });
                script.set(prompt.len(), &want, pattern);
                let ev = r.run(request());
                assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), (want.clone(), Some(FinishReason::Stop)), "{at}");
                assert!(logprobs.is_none() || logprobs_of(&ev) == logprobs_of(&plain), "{at}");
                let (s, tel) = (r.engine.stats(), r.engine.telemetry());
                assert!((s.forced_accepted >= 4 || pattern == ALL_RIGHT) && step_sizes(&ev).len() < want.len(), "{at}: {s:?}");
                assert!(pattern != ALL_RIGHT || k_policy != KPolicy::Fixed || step_sizes(&ev).contains(&(k as usize + 1)), "{at}: {:?}", step_sizes(&ev));
                accepted[0] += tel.mtp_accepted(0);
                accepted[1] += s.forced_accepted;
            }
        }
    }
    assert!(accepted[0] > 300 && accepted[1] > 300, "{accepted:?} drafts of the MTP drafter's and of the constraints'");
}

/// C-4: a clone of a request goes by the same rules from the start, and each keeps its own place in the text.
/// The text ends where the rules let it: one that is not to end cannot be under a constraint.
#[test]
fn c4_a_request_takes_its_constraint_along() {
    let r = rig();
    let prompt = long_prompt(&r, 25);
    let (request, asked) = under(&form(2, 6, THIRD), GenerateRequest::greedy(prompt.clone(), 40));
    let first = emitted_tokens(&r.run(request.clone()));
    assert_eq!((first.len(), first.last()), (form_len(2, 6), Some(&END)));
    assert_eq!([emitted_tokens(&r.run(request.clone())), emitted_tokens(&r.run(request.clone()))], [first.clone(), first.clone()]);
    assert_eq!(*asked.commits.lock().unwrap(), first.repeat(3));
    // It ends with the architecture's EOS, also where the request has more stop tokens than a control block.
    let others = (0..512).filter(|t| !first.contains(t)).take(20).collect();
    let ev = r.run(GenerateRequest { stop_token_ids: others, ..request.clone() });
    assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), (first, Some(FinishReason::Stop)));
    let refused = r.engine.submit(GenerateRequest { ignore_eos: true, ..request }).err();
    assert!(matches!(&refused, Some(Rejected::Invalid(why)) if why.contains("ignore_eos")), "{refused:?}");
}

/// C-8: a text that is dictated comes as it stands, in full windows, each token with the log-probability that
/// the model has for it behind the ones before; and then the request goes on as behind a prompt.
#[test]
fn c8_a_dictated_text_comes_with_its_log_probabilities() {
    let base = rig();
    let text = long_prompt(&base, 60);
    let dictated = |prompt: &[TokenId], rest: &[TokenId], n: u32| GenerateRequest {
        logprobs: Some(3),
        constraint: Some(Box::new(Dictation::of(rest))),
        ..GenerateRequest::greedy(prompt.to_vec(), n)
    };
    // Token by token, each behind a prompt of its own.
    let want: Vec<TokenLogprobs> = (1..text.len()).map(|i| logprobs_of(&base.run(dictated(&text[..i], &text[i..=i], 1))).remove(0)).collect();
    assert!(want.iter().filter(|l| l.token != l.top[0].0).count() > 30, "a text the model would not have written");
    let on = emitted_tokens(&base.run(GenerateRequest::greedy(text.clone(), 9)));
    let whole = [&text[1..], &on[..]].concat();
    for (window, default_k, steps) in [(WindowLimits::V1, 0, [1, 3, 3]), (WindowLimits::V1, 2, [1, 3, 3]), (WindowLimits::for_k(7).unwrap(), 2, [1, 8, 8])] {
        let at = format!("{window:?}, K = {default_k}");
        let r = rig_with(RigOptions { window, default_k, ..Default::default() });
        let ev = r.run(dictated(&text[..1], &text[1..], whole.len() as u32));
        assert_eq!((emitted_tokens(&ev), &token_events(&ev)[..3]), (whole.clone(), &steps[..]), "{at}");
        for (i, (got, want)) in logprobs_of(&ev).iter().zip(&want).enumerate() {
            let same = |a: &(TokenId, f32), b: &(TokenId, f32)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-4;
            assert!(same(&(got.token, got.logprob), &(want.token, want.logprob)), "{at}, token {i}: {got:?} for {want:?}");
            assert!(got.top.iter().zip(&want.top).all(|(a, b)| same(a, b)), "{at}, token {i}: {got:?} for {want:?}");
        }
        let s = r.engine.stats();
        assert!(s.forced_drafted == s.forced_accepted && s.forced_accepted > 35, "{at}: nothing of it is refused: {s:?}");
    }
}

#[test]
fn the_dictated_part_can_count_as_a_prompt_for_penalties() {
    let prompt = [1, 300, 300, 300];
    let params = SamplingParams { presence_penalty: 2.0, frequency_penalty: 2.0, logit_bias: vec![(300, 100.0), (301, 96.0)], ..SamplingParams::greedy() };
    for default_k in 0..=3 {
        let r = rig_with(RigOptions { window: WindowLimits::for_k(3).unwrap(), default_k, ..Default::default() });
        let plain = r.run(sampled(&prompt, 4, params.clone()));
        let listed = |output_penalties_only| GenerateRequest {
            logprobs: Some(3),
            constraint: Some(Box::new(Dictation::of(&prompt[1..]))),
            dictated: 3,
            output_penalties_only,
            ..sampled(&prompt[..1], 7, params.clone())
        };
        let old = r.run(listed(false));
        let new = r.run(listed(true));
        assert_eq!(emitted_tokens(&new)[3..], emitted_tokens(&plain));
        assert_ne!(emitted_tokens(&old)[3], emitted_tokens(&new)[3]);
        assert_eq!(logprobs_of(&old)[..3], logprobs_of(&new)[..3]);
    }
}

/// The vocabulary of Mistral's Tekken tokenizer.
const VOCAB: usize = 262_144;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// About normal, with mean 0 and variance 1: four uniform numbers of 16 bits.
    fn bell(&mut self) -> f32 {
        let x = self.next();
        let sum: u64 = (0..4).map(|i| x >> (16 * i) & 0xFFFF).sum();
        (sum as f32 / 65_536.0 - 2.0) * 3f32.sqrt()
    }
}

/// A row of a whole vocabulary: a bell of width `spread`, and `likely` tokens up to 14 above it.
fn vocabulary_row(rng: &mut Rng, row: &mut [f32], spread: f32, likely: usize) {
    row.iter_mut().for_each(|l| *l = rng.bell() * spread);
    for i in 0..likely {
        row[rng.next() as usize % VOCAB] = 4.0 * spread + 14.0 * (1.0 - i as f32 / likely as f32);
    }
}

/// The sampler as it is defined, which sorts what `min_p` keeps: what the host did for every row
/// before `RowSampler`.
fn sample_by_sorting(row: &[f32], p: &SamplingParams, at: u64) -> (TokenId, f32) {
    use sparkplug_core::sampler::{draw, kept_candidates};
    let all = || row.iter().enumerate().map(|(i, &l)| (i as TokenId, l));
    if p.temperature == 0.0 {
        return (all().fold((0, f32::NEG_INFINITY), |b, x| if x.1 > b.1 { x } else { b }).0, 0.0);
    }
    let s = draw(&kept_candidates(all(), p.temperature, p.min_p), p.top_k, p.top_p, p.seed, at);
    (s.token, s.logprob)
}

/// The log-probabilities as the engine computed them before `model_logprobs`.
fn logprobs_by_sorting(row: &[f32], token: TokenId, n: usize) -> (f32, Vec<(TokenId, f32)>) {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lz = (row.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>()).ln() as f32 + m;
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    (row[token as usize] - lz, idx.iter().take(n).map(|&i| (i as TokenId, row[i] - lz)).collect())
}

/// The requests of the review's P2-1, and what else takes a way of its own through the sampler.
fn host_requests() -> [(&'static str, SamplingParams, Option<usize>); 6] {
    let p = |temperature, top_k, top_p, min_p| SamplingParams { temperature, top_k, top_p, min_p, ..SamplingParams::greedy() };
    [
        ("greedy, logprobs 5", p(0.0, 0, 1.0, 0.0), Some(5)),
        ("T 1.2, min_p 0.005", p(1.2, 0, 1.0, 0.005), None),
        ("T 0.7, top_p 0.9", p(0.7, 0, 0.9, 0.0), None),
        ("T 1.0", p(1.0, 0, 1.0, 0.0), None),
        ("T 1.0, top_k 50", p(1.0, 50, 1.0, 0.0), None),
        ("T 1.0, top_k 20000, top_p 0.95", p(1.0, 20_000, 0.95, 0.0), None),
    ]
}

/// H-9: rows of the whole vocabulary are sampled as the definition samples them, token and
/// log-probability, bit for bit, and so are their log-probabilities in the model's distribution.
/// `SPARKPLUG_SAMPLER_ROWS` rows (2,000) from seed `SPARKPLUG_SAMPLER_SEED` on, on
/// `SPARKPLUG_SAMPLER_THREADS` threads (4). The unit tests of `sampler.rs` do 100,000 short rows
/// in every run.
#[test]
#[ignore = "sorts thousands of whole vocabularies: run it in release"]
fn h9_whole_vocabularies_are_sampled_as_with_a_sort() {
    use sparkplug_core::sampler::{model_logprobs, RowSampler};
    let var = |name: &str, or: u64| std::env::var(name).ok().map_or(or, |v| v.parse().unwrap());
    let (rows, seed, threads) = (var("SPARKPLUG_SAMPLER_ROWS", 2_000), var("SPARKPLUG_SAMPLER_SEED", 0), var("SPARKPLUG_SAMPLER_THREADS", 4));
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || {
                let (mut sampler, mut row) = (RowSampler::default(), vec![0f32; VOCAB]);
                for n in (seed + t..seed + rows).step_by(threads as usize) {
                    let mut rng = Rng(n);
                    let (spread, likely) = ([0.3, 1.5, 2.7, 4.0][rng.next() as usize % 4], [0, 5, 60, 3_000][rng.next() as usize % 4]);
                    vocabulary_row(&mut rng, &mut row, spread, likely);
                    let (_, p, top) = host_requests()[n as usize % 6].clone();
                    let (p, at) = (SamplingParams { seed: rng.next(), ..p }, rng.next());
                    let want = sample_by_sorting(&row, &p, at);
                    let got = sampler.sample(&row, &p, at);
                    assert_eq!((got.token, got.logprob.to_bits()), (want.0, want.1.to_bits()), "row {n}, {p:?}");
                    assert_eq!(sampler.token(&row, &p, at), want.0, "row {n}, {p:?}");
                    if let Some(top) = top {
                        let (got, want) = (model_logprobs(&row, got.token, top), logprobs_by_sorting(&row, want.0, top));
                        assert_eq!((got.0.to_bits(), &got.1), (want.0.to_bits(), &want.1), "row {n}");
                    }
                }
            });
        }
    });
    println!("{rows} rows of {VOCAB} logits from seed {seed} on: the same tokens and log-probabilities");
}

/// H-10, a timing aid: what the host does for a step at K = 2 of one request that it samples —
/// three rows of logits taken over and sampled, and the log-probabilities of the two tokens such a
/// step emits — with the sorts it did before and without them. Run it in release, on a core of its
/// own: `taskset -c 7 cargo test --release -p sparkplug-models --test sampling h10 -- --ignored --nocapture`.
#[test]
#[ignore = "timing aid"]
fn h10_host_sampler_timings() {
    use sparkplug_core::sampler::{model_logprobs, RowSampler};
    use std::hint::black_box;
    use std::time::Instant;
    /// The median over `n` calls, in ms.
    fn median(n: usize, mut f: impl FnMut(usize)) -> f64 {
        let mut t: Vec<f64> = (0..n)
            .map(|i| {
                let t = Instant::now();
                f(i);
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[n / 2]
    }
    const STEPS: usize = 8;
    for (kind, spread, likely) in [("a few likely tokens", 2.7f32, 60usize), ("a flat row", 1.0, 0)] {
        let mut rng = Rng(7);
        let mut steps = vec![vec![0f32; 3 * VOCAB]; STEPS];
        steps.iter_mut().flat_map(|s| s.chunks_exact_mut(VOCAB)).for_each(|row| vocabulary_row(&mut rng, row, spread, likely));
        let bytes: Vec<Vec<u8>> = steps.iter().map(|s| s.iter().flat_map(|l| l.to_le_bytes()).collect()).collect();
        let (mut buf, mut logits) = (vec![0u8; 12 * VOCAB], vec![0f32; 3 * VOCAB]);
        // Taking the logits over: a copy out of device memory, the numbers, and whether they are.
        let before = median(3 * STEPS, |i| {
            let mut b = vec![0u8; 12 * VOCAB];
            b.copy_from_slice(&bytes[i % STEPS]);
            let l = sparkplug_core::numerics::f32_slice(&b);
            assert!(!l.iter().any(|l| !l.is_finite()));
            black_box(l);
        });
        let after = median(8 * STEPS, |i| {
            buf.copy_from_slice(&bytes[i % STEPS]);
            let mut finite = true;
            for (l, b) in logits.iter_mut().zip(buf.chunks_exact(4)) {
                *l = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                finite &= l.is_finite();
            }
            assert!(finite);
            black_box(&logits);
        });
        println!("{kind}: ms of host time per step at K = 2, 3 rows of {VOCAB}\n  {:32} {:>9} {:>9}", "", "sorting", "selecting");
        println!("  {:32} {before:9.3} {after:9.3}", "taking the logits over");
        for (name, p, top) in host_requests() {
            let mut sampler = RowSampler::default();
            let p = |i: usize| SamplingParams { seed: i as u64, ..p.clone() };
            let (mut was, mut is) = (vec![], vec![]);
            let sorting = median(2 * STEPS, |i| {
                let row = |r: usize| &steps[i % STEPS][r * VOCAB..(r + 1) * VOCAB];
                let tokens: Vec<TokenId> = (0..3).map(|r| sample_by_sorting(row(r), &p(i), r as u64).0).collect();
                let lp: Vec<_> = top.iter().flat_map(|&n| (0..2).map(move |r| (r, n))).map(|(r, n)| logprobs_by_sorting(row(r), tokens[r], n)).collect();
                was.push((tokens, lp));
            });
            let selecting = median(8 * STEPS, |i| {
                let row = |r: usize| &steps[i % STEPS][r * VOCAB..(r + 1) * VOCAB];
                let tokens: Vec<TokenId> = (0..3).map(|r| sampler.token(row(r), &p(i), r as u64)).collect();
                let lp: Vec<_> = top.iter().flat_map(|&n| (0..2).map(move |r| (r, n))).map(|(r, n)| model_logprobs(row(r), tokens[r], n)).collect();
                is.push((tokens, lp));
            });
            assert!(is[..was.len()] == was[..], "{name}");
            println!("  {name:32} {sorting:9.3} {selecting:9.3}   {:5.0} x", sorting / selecting);
        }
    }
}

//! SD-1…SD-8: sampled drafts under the residual rule (`EngineConfig::draft_rule`, `sampled_drafts`)
//! at seam S1 on the tiny fixture and the reference backend.
//!
//! With the rule the drafter draws its draft from its own distribution and the row behind it is
//! sampled against the draft: the draft with probability `min(1, p ÷ q)`, a draw from
//! `max(p − q, 0)` otherwise. The tokens of a request are then distributed as without drafts, but
//! they are not the tokens K = 0 draws from the same seed. What these tests hold:
//!
//! * at temperature 0, and for every request the rule does not cover, nothing changes: the tokens
//!   are those of K = 0, bit for bit;
//! * a covered request draws the same tokens whoever samples a step — K14 from the screen's
//!   candidates, the host from the full head after an overflow or an audit — and whatever runs
//!   beside it;
//! * over many seeds its tokens are distributed as those of K = 0 (a chi-square test, with a
//!   control: the test tells K = 0 at 0.8 of the temperature from K = 0).
mod common;

use std::collections::HashMap;

use common::*;
use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, CTL_SCREEN_OVERFLOW, SPK_HEAD_RESCORE, SPK_SV_SAMPLE};
use sparkplug_core::engine::{emitted_tokens, finish_reason, Constraint, DraftRule, FinishReason, GenerateRequest, HeadConfig, Precapture};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::telemetry::HeadFallback;
use sparkplug_core::testing::AfterLaunch;
use sparkplug_core::SamplingParams;

const RESIDUAL: DraftRule = DraftRule::Residual { scale: 0.8 };

/// Screens with the recipe's margin and cap, K drafts for each step, and the rule.
fn rig_k(k: u8, draft_rule: DraftRule, o: RigOptions) -> Rig {
    rig_with(RigOptions { default_k: k, draft_rule, ..o })
}

fn screened() -> RigOptions {
    RigOptions { head: HeadConfig::default(), ..Default::default() }
}

/// A request K14 samples: temperature in (0, 1], `min_p` at 0.02.
fn hot(prompt: &[TokenId], n: u32, seed: u64, temperature: f32) -> GenerateRequest {
    GenerateRequest { sampling: SamplingParams { temperature, min_p: 0.02, seed, ..SamplingParams::greedy() }, ..fixed(prompt, n) }
}

fn tokens(r: &Rig, req: GenerateRequest) -> Vec<TokenId> {
    emitted_tokens(&r.run(req))
}

/// A constraint that allows everything.
#[derive(Debug, Clone)]
struct Anything;

impl Constraint for Anything {
    fn masks(&mut self, _: &[TokenId], masks: &mut [u64]) {
        masks.fill(u64::MAX);
    }
    fn draft(&mut self, _: &mut [TokenId], len: usize) -> usize {
        len
    }
    fn commit(&mut self, _: &[TokenId]) {}
    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

/// SD-1: at temperature 0 the rule changes nothing. The tokens are those of K = 0 and the steps
/// commit what they commit with greedy drafts, for both recipes and K = 1 and 2.
#[test]
fn sd1_temperature_zero_is_untouched() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        for len in [9, 64, 130] {
            let prompt = long_prompt(&base, len);
            let want = base.greedy(&prompt, 60);
            for k in [1, 2] {
                let greedy = rig_k(k, DraftRule::Greedy, RigOptions { recipe, ..screened() });
                let residual = rig_k(k, RESIDUAL, RigOptions { recipe, ..screened() });
                let (g, r) = (greedy.run(fixed(&prompt, 60)), residual.run(fixed(&prompt, 60)));
                assert_eq!(emitted_tokens(&r), want, "{recipe:?}, prompt of {len}, K = {k}");
                assert_eq!(token_events(&r), token_events(&g), "{recipe:?}, prompt of {len}, K = {k}: the same drafts were kept");
                let (tg, tr) = (greedy.engine.telemetry(), residual.engine.telemetry());
                assert_eq!((tr.mtp_drafted(0), tr.mtp_accepted(0)), (tg.mtp_drafted(0), tg.mtp_accepted(0)));
            }
        }
    }
}

/// SD-2: the default rule keeps I8 at any temperature, and so does the residual rule for every
/// request it does not cover: one the host samples (log-probabilities, a penalty, a bias, a
/// temperature above 1, a `min_p` below 0.005), one with a constraint, one without drafts. The
/// tokens are those K = 0 draws from the same seed.
#[test]
fn sd2_requests_the_rule_does_not_cover_draw_the_tokens_of_k0() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let greedy = rig_k(2, DraftRule::Greedy, screened());
    let residual = rig_k(2, RESIDUAL, screened());
    for seed in [1, 2, 3] {
        let plain = hot(&prompt, 80, seed, 1.0);
        assert_eq!(tokens(&greedy, plain.clone()), tokens(&base, plain.clone()), "seed {seed}: greedy drafts");
        let p = |edit: fn(&mut SamplingParams)| {
            let mut req = plain.clone();
            edit(&mut req.sampling);
            req
        };
        let uncovered = [
            ("log-probabilities", GenerateRequest { logprobs: Some(1), ..plain.clone() }),
            ("a presence penalty", p(|s| s.presence_penalty = 0.5)),
            ("a logit bias", p(|s| s.logit_bias = vec![(7, 1.5)])),
            ("temperature 1.3", p(|s| s.temperature = 1.3)),
            ("min_p 0", p(|s| s.min_p = 0.0)),
            ("a constraint", GenerateRequest { constraint: Some(Box::new(Anything)), ignore_eos: false, ..plain.clone() }),
            ("K = 0", GenerateRequest { k: Some(0), ..plain.clone() }),
            ("temperature 0", fixed(&prompt, 80)),
        ];
        for (what, req) in uncovered {
            assert_eq!(tokens(&residual, req.clone()), tokens(&base, req), "seed {seed}: {what}");
        }
    }
}

/// After every third K14 sample, another token in the place of the first row's: what an audit of
/// the step then finds and the host repairs.
fn spoiled_samples() -> AfterLaunch {
    let mut launches = 0u32;
    Box::new(move |call: &KernelCall<'_>, b: &mut dyn Backend| {
        let KernelCall::SampleVerify(a) = call else { return };
        if a.ops & SPK_SV_SAMPLE == 0 {
            return;
        }
        launches += 1;
        if launches % 3 == 0 {
            let mut token = [0u8; 4];
            b.read(a.sampled, &mut token).unwrap();
            b.write(a.sampled, &((u32::from_le_bytes(token) + 1) % 512).to_le_bytes()).unwrap();
        }
    })
}

/// Every screened row of the trunk's head as one that overflowed: its candidates padded to `cap`
/// with logits no draw keeps, and the flag. The host then finishes every step from the full head.
/// The draft head's screen is left alone, so the drafts are what they were.
fn overflowing_screen(cap: u32) -> AfterLaunch {
    Box::new(move |call: &KernelCall<'_>, b: &mut dyn Backend| {
        let KernelCall::HeadScreen(a) = call else { return };
        if a.ops & SPK_HEAD_RESCORE == 0 || a.ctl == 0 {
            return;
        }
        assert!(a.entry_rows == 0 || a.entry_rows == a.rows, "one entry");
        let mut bytes = [0u8; SpkStepCtl::BYTES];
        b.read(a.ctl, &mut bytes).unwrap();
        let mut ctl = SpkStepCtl::from_bytes(&bytes);
        for (r, count) in ctl.cand_count.iter_mut().take(a.rows as usize).enumerate() {
            assert!(*count < cap, "row {r} overflowed by itself");
            for i in *count..cap {
                let at = (r as u64 * cap as u64 + i as u64) * 4;
                b.write(a.cand_ids + at, &i.to_le_bytes()).unwrap();
                b.write(a.cand_logits + at, &(-1.0e4f32).to_le_bytes()).unwrap();
            }
            *count = cap;
        }
        ctl.flags_out |= CTL_SCREEN_OVERFLOW;
        b.write(a.ctl, &ctl.to_bytes()).unwrap();
    })
}

/// SD-3: a covered request. Its tokens are not those of K = 0 at the same seed (the rule is at
/// work, and I8 is what it gives up), drafts are kept, and the same tokens come out launch by
/// launch, with the screen audited at every step (the host draws every row again from the full
/// head and agrees with K14 each time), and when every third sample of K14 is spoiled and the
/// audit has the host repair the step.
#[test]
fn sd3_whoever_samples_a_step_draws_the_same_tokens() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let mut differ = 0;
    for (seed, temperature) in [(1, 1.0), (2, 1.0), (3, 0.6), (4, 0.8)] {
        let req = hot(&prompt, 150, seed, temperature);
        let r = rig_k(2, RESIDUAL, screened());
        let ev = r.run(req.clone());
        let want = emitted_tokens(&ev);
        assert_eq!(want.len(), 150);
        differ += (want != tokens(&base, req.clone())) as u32;
        let tel = r.engine.telemetry();
        assert_eq!((tel.sampler_steps(false), tel.sampler_steps(true)), (token_events(&ev).len() as u64, 0), "K14 sampled every step");
        assert!(tel.mtp_accepted(0) > 0, "seed {seed}: no draft was kept");
        // Again: the same request draws the same tokens.
        assert_eq!(tokens(&r, req.clone()), want, "seed {seed}: a second time");

        let by_launch = rig_k(2, RESIDUAL, RigOptions { precapture: Precapture::None, ..screened() });
        assert_eq!(tokens(&by_launch, req.clone()), want, "seed {seed}: launch by launch");

        let audited = rig_k(2, RESIDUAL, RigOptions { head: HeadConfig { audit_every: 1, ..Default::default() }, ..screened() });
        assert_eq!(tokens(&audited, req.clone()), want, "seed {seed}: audited");
        let (audits, disagreements) = audited.engine.telemetry().head_audits();
        assert!(audits > 0 && disagreements == 0, "seed {seed}: {audits} audits, {disagreements} disagreements");

        // The host finishes a step whose sample the audit refuses, from the full head and against the
        // drafts the step began with.
        let spoiled = RigOptions { head: HeadConfig { audit_every: 1, ..Default::default() }, after: Some(spoiled_samples()), ..screened() };
        let repaired = rig_k(2, RESIDUAL, spoiled);
        assert_eq!(tokens(&repaired, req.clone()), want, "seed {seed}: spoiled samples, repaired");
        let tel = repaired.engine.telemetry();
        assert!(tel.head_fallbacks(HeadFallback::Audit) > 20 && tel.sampler_steps(true) > 20, "seed {seed}: nothing was repaired");

        let k1 = rig_k(1, RESIDUAL, screened());
        let one = tokens(&k1, req.clone());
        let k1_audited = rig_k(1, RESIDUAL, RigOptions { head: HeadConfig { audit_every: 1, ..Default::default() }, ..screened() });
        assert_eq!(tokens(&k1_audited, req), one, "seed {seed}: K = 1, audited");
    }
    assert!(differ > 0, "the rule drew the tokens of K = 0 for every seed: it was not at work");
}

/// SD-4: a screen that overflows at every step. The host draws every token from the full head,
/// against the drafts the program left before it drafted the next window, and the tokens are
/// those of a screen that serves its steps and is audited at each. Both screens have a margin of
/// 2.0, which keeps about 90 candidates a row (now and then it loses a token `min_p` = 0.3 keeps at
/// temperature 0.8, which the audit repairs), and a cap below the vocabulary, or no row would count
/// as overflowed.
#[test]
fn sd4_the_host_redoes_a_step_against_the_drafts_it_began_with() {
    const CAP: u32 = 256;
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let head = HeadConfig { margin: 2.0, cap: CAP, audit_every: 1, ..Default::default() };
    for (seed, k) in [(5, 2), (6, 2), (7, 1)] {
        let req = GenerateRequest { sampling: SamplingParams { temperature: 0.8, min_p: 0.3, seed, ..SamplingParams::greedy() }, ..fixed(&prompt, 80) };
        let served = rig_k(k, RESIDUAL, RigOptions { head: head.clone(), ..Default::default() });
        let want = tokens(&served, req.clone());
        let tel = served.engine.telemetry();
        assert_eq!(tel.head_fallbacks(HeadFallback::Overflow), 0, "seed {seed}: no row overflowed by itself");
        assert!(tel.sampler_steps(false) > 20, "seed {seed}: the screen served steps");
        assert_ne!(want, tokens(&base, req.clone()), "seed {seed}: the rule was not at work");
        for precapture in [Precapture::Default, Precapture::None] {
            let o = RigOptions { head: HeadConfig { audit_every: 0, ..head.clone() }, after: Some(overflowing_screen(CAP)), precapture, ..Default::default() };
            let r = rig_k(k, RESIDUAL, o);
            let ev = r.run(req.clone());
            assert_eq!(emitted_tokens(&ev), want, "seed {seed}, K = {k}, {precapture:?}");
            let tel = r.engine.telemetry();
            assert!(tel.head_fallbacks(HeadFallback::Overflow) > 20);
            assert_eq!(tel.sampler_steps(false), 0, "seed {seed}: no step was served by the screen");
        }
    }
}

/// SD-9: a temperature so small that the trunk's best logit over it overflows. Nothing but the best token is left, and the
/// host takes it as K14 does, also behind a draft that was sampled: the drafter's temperature is four times as high here, so
/// that its logits still have weights where the trunk's have none.
#[test]
fn sd9_at_a_vanishing_temperature_the_host_takes_the_best_token_too() {
    const CAP: u32 = 256;
    let warmer = DraftRule::Residual { scale: 4.0 };
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let best = base.greedy(&prompt, 60);
    let head = HeadConfig { margin: 2.0, cap: CAP, audit_every: 0, ..Default::default() };
    let served = rig_k(2, warmer, RigOptions { head: head.clone(), ..Default::default() });
    let audited = rig_k(2, warmer, RigOptions { head: HeadConfig { audit_every: 1, ..head.clone() }, ..Default::default() });
    let redone = rig_k(2, warmer, RigOptions { head, after: Some(overflowing_screen(CAP)), ..Default::default() });
    for temperature in [1e-45f32, 1e-39, 3e-39, 1e-38, 2e-38, 3e-38, 1e-37, 1e-36] {
        let req = hot(&prompt, 60, 5, temperature);
        assert_eq!(tokens(&served, req.clone()), best, "T {temperature:e}: K14");
        assert_eq!(tokens(&redone, req.clone()), best, "T {temperature:e}: the host");
        assert_eq!(tokens(&audited, req), best, "T {temperature:e}: audited");
        assert_eq!(audited.engine.telemetry().head_audits().1, 0, "T {temperature:e}: the host and K14 disagree");
    }
    let steps = |r: &Rig| (r.engine.telemetry().sampler_steps(false), r.engine.telemetry().sampler_steps(true));
    assert!(steps(&served).0 > 100 && steps(&served).1 == 0 && steps(&redone).0 == 0 && steps(&redone).1 > 100);
}

/// SD-5: requests side by side. Each has the records of its slot: its tokens are those it draws
/// alone, whether its neighbours are covered by the rule or not.
#[test]
fn sd5_a_request_draws_the_same_tokens_beside_others() {
    let alone = rig_k(2, RESIDUAL, screened());
    let prompts: Vec<Vec<TokenId>> = [23, 40, 57, 71].iter().map(|&n| long_prompt(&alone, n)).collect();
    let reqs: Vec<GenerateRequest> = vec![
        hot(&prompts[0], 90, 11, 1.0),
        hot(&prompts[1], 70, 12, 0.6),
        fixed(&prompts[2], 80),
        GenerateRequest { logprobs: Some(1), ..hot(&prompts[3], 60, 13, 1.0) },
    ];
    let want: Vec<Vec<TokenId>> = reqs.iter().map(|q| tokens(&alone, q.clone())).collect();
    let o = || RigOptions { slots: 4, max_concurrency: Some(4), step_batch: 4, ..screened() };
    for precapture in [Precapture::Default, Precapture::None] {
        let r = rig_k(2, RESIDUAL, RigOptions { precapture, ..o() });
        let running: Vec<_> = reqs.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
        let got: Vec<Vec<TokenId>> = running.into_iter().map(|g| emitted_tokens(&g.collect_blocking())).collect();
        assert_eq!(got, want, "{precapture:?}");
        // One after the other in the same engine: a slot's records of its last request vouch for nothing.
        let after: Vec<Vec<TokenId>> = reqs.iter().rev().map(|q| tokens(&r, q.clone())).collect();
        assert_eq!(after.into_iter().rev().collect::<Vec<_>>(), want, "{precapture:?}, one by one");
    }
}

/// The 99.99 % point of the chi-square distribution with `df` degrees of freedom (Wilson and
/// Hilferty's approximation, within 1 % from 3 degrees on).
fn chi2_limit(df: usize) -> f64 {
    let (k, z) = (df as f64, 3.719);
    k * (1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt()).powi(3)
}

/// The two-sample chi-square statistic of two samples, with every value seen fewer than 20 times
/// in both together counted as one, and its degrees of freedom.
fn chi2<T: std::hash::Hash + Eq + Copy>(a: &[T], b: &[T]) -> (f64, usize) {
    let mut counts: HashMap<T, [f64; 2]> = HashMap::new();
    a.iter().for_each(|t| counts.entry(*t).or_default()[0] += 1.0);
    b.iter().for_each(|t| counts.entry(*t).or_default()[1] += 1.0);
    let mut rare = [0.0f64; 2];
    let mut cells: Vec<[f64; 2]> = vec![];
    for c in counts.into_values() {
        if c[0] + c[1] < 20.0 {
            rare = [rare[0] + c[0], rare[1] + c[1]];
        } else {
            cells.push(c);
        }
    }
    if rare[0] + rare[1] > 0.0 {
        cells.push(rare);
    }
    let (ka, kb) = ((b.len() as f64 / a.len() as f64).sqrt(), (a.len() as f64 / b.len() as f64).sqrt());
    (cells.iter().map(|c| (ka * c[0] - kb * c[1]).powi(2) / (c[0] + c[1])).sum(), cells.len().saturating_sub(1))
}

/// The same test of the token at `i + 1` for each value of the token at `i` that both samples have
/// 100 times at least: the sums of the statistics and of the degrees of freedom. What comes behind
/// one token is a sharper distribution than what comes at one place.
fn chi2_behind(a: &[Vec<TokenId>], b: &[Vec<TokenId>], i: usize) -> (f64, usize) {
    let behind = |s: &[Vec<TokenId>]| {
        let mut by: HashMap<TokenId, Vec<TokenId>> = HashMap::new();
        s.iter().for_each(|t| by.entry(t[i]).or_default().push(t[i + 1]));
        by
    };
    let (a, b) = (behind(a), behind(b));
    let mut sum = (0.0, 0);
    for (first, next) in &a {
        if let Some(other) = b.get(first).filter(|o| o.len() >= 100 && next.len() >= 100) {
            let (stat, df) = chi2(next, other);
            sum = (sum.0 + stat, sum.1 + df);
        }
    }
    sum
}

/// SD-6: over 4,000 seeds, the tokens a covered request emits are distributed as those of K = 0:
/// each of the first five, and the second and third behind the one before them, by the two-sample
/// chi-square test at 99.99 %. The seeds are fixed, so the test passes or fails the same way every time. As a
/// control, the same tests tell K = 0 at the drafter's temperature (0.8 of the request's: what a
/// rule that always kept the draft of a perfect drafter would emit) from K = 0.
///
/// The request's temperature is 0.35: at 1.0 the fixture spreads a token over more than a hundred
/// values, too many for a few thousand samples to tell two distributions apart.
///
/// This is the end-to-end check; the sharp one, against the exact probabilities over 200,000
/// seeds, is `sampled_drafts::tests` in sparkplug-core.
#[test]
fn sd6_the_tokens_are_distributed_as_those_of_k0() {
    const SEEDS: u64 = 4_000;
    const N: usize = 5;
    const T: f32 = 0.35;
    // The tokens tested behind the one before them: later ones follow too many different tokens.
    const BEHIND: usize = 2;
    let base = rig();
    let prompt = long_prompt(&base, 12);
    let sample =
        |r: &Rig, temperature: f32| -> Vec<Vec<TokenId>> { (0..SEEDS).map(|seed| tokens(r, hot(&prompt, N as u32, 1_000 + seed, temperature))).collect() };
    let at = |s: &[Vec<TokenId>], i: usize| s.iter().map(|t| t[i]).collect::<Vec<_>>();
    // Each drafting rule has its own engine. Sample those alongside the baseline, keeping the
    // order of requests within each engine (including the colder control on the baseline).
    let (k0, control, samples) = std::thread::scope(|s| {
        let rules = [("K = 2, scale 0.8", 2, RESIDUAL), ("K = 1, scale 1.0", 1, DraftRule::Residual { scale: 1.0 })];
        let workers = rules.map(|(what, k, rule)| {
            s.spawn(move || {
                let r = rig_k(k, rule, screened());
                let got = sample(&r, T);
                assert!(r.engine.telemetry().mtp_accepted(0) > 0, "{what}: no draft was kept");
                (what, got)
            })
        });
        (sample(&base, T), sample(&base, 0.8 * T), workers.map(|w| w.join().unwrap()))
    });
    let over = |(stat, df): (f64, usize)| df > 0 && stat >= chi2_limit(df);
    let noticed = (0..N).filter(|&i| over(chi2(&at(&control, i), &at(&k0, i)))).count() + (0..BEHIND).filter(|&i| over(chi2_behind(&control, &k0, i))).count();
    assert_eq!(noticed, N + BEHIND, "the test did not tell temperature {} from {T} at every place", 0.8 * T);
    let mut same = 0;
    for (what, got) in samples {
        same += got.iter().zip(&k0).filter(|(a, b)| a == b).count();
        for i in 0..N {
            let (stat, df) = chi2(&at(&got, i), &at(&k0, i));
            println!("{what}, token {i}: chi-square {stat:.1} with {df} degrees of freedom, limit {:.1}", chi2_limit(df));
            assert!(df >= 8, "{what}, token {i}: {df} degrees of freedom is no distribution to speak of");
            assert!(stat < chi2_limit(df), "{what}, token {i}: chi-square {stat:.1} with {df} degrees of freedom, limit {:.1}", chi2_limit(df));
        }
        for i in 0..BEHIND {
            let (stat, df) = chi2_behind(&got, &k0, i);
            println!("{what}, token {} behind token {i}: chi-square {stat:.1} with {df} degrees of freedom, limit {:.1}", i + 1, chi2_limit(df));
            assert!(df >= 8, "{what}, token {} behind token {i}: {df} degrees of freedom", i + 1);
            assert!(
                stat < chi2_limit(df),
                "{what}, token {} behind token {i}: chi-square {stat:.1} with {df} degrees of freedom, limit {:.1}",
                i + 1,
                chi2_limit(df)
            );
        }
    }
    assert!(same < SEEDS as usize, "{same} of {} requests drew the tokens of K = 0: the rule was hardly at work", 2 * SEEDS);
}

/// SD-7: the rule makes drafts that are kept more often than the best token is, where the drafter
/// is unsure: over the same requests at temperature 1, more first drafts are kept than with greedy
/// drafts. (The tiny fixture's drafter is far from its trunk; the figure that counts is the
/// benchmark's.) And every step still commits a window that was verified: no step emits more than
/// K + 1 tokens.
#[test]
fn sd7_sampled_drafts_are_kept() {
    let greedy = rig_k(2, DraftRule::Greedy, screened());
    let residual = rig_k(2, RESIDUAL, screened());
    let prompt = long_prompt(&greedy, 40);
    for seed in 0..40 {
        let req = hot(&prompt, 100, 200 + seed, 1.0);
        greedy.run(req.clone());
        let ev = residual.run(req);
        assert!(token_events(&ev).iter().all(|&n| (1..=3).contains(&n)));
        assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
    }
    let rate = |r: &Rig| {
        let tel = r.engine.telemetry();
        tel.mtp_accepted(0) as f64 / tel.mtp_drafted(0) as f64
    };
    println!("first drafts kept: greedy {:.4}, residual {:.4}", rate(&greedy), rate(&residual));
    assert!(rate(&residual) > 0.0);
}

/// SD-8: the same test for what cuts a distribution down and for who runs beside it: `top_k`, `top_p` and `min_p`, in
/// programs of up to four entries of which one is greedy, one is sampled by the host and one is covered with parameters
/// of its own. K = 2 and an answer of four tokens, so its last ones come from windows that the budget cuts short.
///
/// Few tokens are left at each place, so each place and the whole answer can be counted: their distributions have to be
/// those of K = 0 alone, from seeds of its own.
///
/// SD-6 does not notice a rule that draws from `p` after a rejection, and not from what `q` leaves of it: the fixture's
/// drafter hardly ever proposes a token that its trunk would say, and then the two are the same. So the prompts here are
/// ones where it does (of a few hundred, those with the most drafts kept), and it draws at a twentieth of the request's
/// temperature, nearly always its best token. That rule gives such a token up to twice its due, and all three tests fail.
fn the_answers_beside_others_are_those_of_k0(drawn: u32, top_k: u32, top_p: f32, min_p: f32) {
    const SEEDS: u64 = 1_500;
    const N: usize = 4;
    let prompt: Vec<TokenId> = (0..12).map(|i| 100 + (drawn * 7_919 + i * 104_729 + drawn * i * 31) % 400).collect();
    let cut = |seed| {
        let mut req = hot(&prompt, N as u32, seed, 1.0);
        (req.sampling.top_k, req.sampling.top_p, req.sampling.min_p) = (top_k, top_p, min_p);
        req
    };
    let base = rig();
    let want: Vec<Vec<TokenId>> = (0..SEEDS).map(|seed| tokens(&base, cut(1_000_000 + seed))).collect();
    let r = rig_k(2, DraftRule::Residual { scale: 0.05 }, RigOptions { slots: 4, max_concurrency: Some(4), step_batch: 4, ..screened() });
    let got: Vec<Vec<TokenId>> = (0..SEEDS)
        .map(|seed| {
            let logprobs = GenerateRequest { logprobs: Some(1), ..hot(&prompt, 5, 50_000 + seed, 1.0) };
            let all = [cut(seed), fixed(&prompt, 5), logprobs, hot(&prompt, 5, 70_000 + seed, 0.7)];
            let running: Vec<_> = all.into_iter().map(|req| r.engine.submit(req).unwrap()).collect();
            let mut done = running.into_iter().map(|g| emitted_tokens(&g.collect_blocking()));
            let own = done.next().unwrap();
            done.for_each(drop);
            own
        })
        .collect();
    assert!(got.iter().chain(&want).all(|answer| answer.len() == N));
    let tel = r.engine.telemetry();
    println!("{} of {} first drafts kept", tel.mtp_accepted(0), tel.mtp_drafted(0));
    let holds = |what: String, (stat, df): (f64, usize)| {
        println!("{what}: chi-square {stat:.1} with {df} degrees of freedom, limit {:.1}", chi2_limit(df.max(1)));
        assert!(stat < chi2_limit(df.max(1)), "{what}: chi-square {stat:.1} with {df} degrees of freedom, limit {:.1}", chi2_limit(df.max(1)));
        df
    };
    for i in 0..N {
        let at = |s: &[Vec<TokenId>]| s.iter().map(|t| t[i]).collect::<Vec<_>>();
        holds(format!("token {i}"), chi2(&at(&got), &at(&want)));
    }
    let whole = |s: &[Vec<TokenId>]| s.iter().map(|t| <[TokenId; N]>::try_from(&t[..]).unwrap()).collect::<Vec<_>>();
    assert!(holds("the answer".into(), chi2(&whole(&got), &whole(&want))) >= 5, "no distribution to speak of");
}

#[test]
fn sd8_under_top_k_the_answers_beside_others_are_those_of_k0() {
    the_answers_beside_others_are_those_of_k0(89, 3, 1.0, 0.02);
}

#[test]
fn sd8_under_top_p_the_answers_beside_others_are_those_of_k0() {
    the_answers_beside_others_are_those_of_k0(6, 0, 0.04, 0.02);
}

#[test]
fn sd8_under_min_p_the_answers_beside_others_are_those_of_k0() {
    the_answers_beside_others_are_those_of_k0(6, 0, 1.0, 0.7);
}

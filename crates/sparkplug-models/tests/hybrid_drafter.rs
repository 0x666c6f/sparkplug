//! HD-1…HD-6, HD-9 and HD-12…HD-14: a host drafter beside the MTP drafter (docs/V2_SPEC_TREE.md §7.4),
//! at seam S1 on the tiny fixture and the reference backend. The host drafter takes a step with a
//! window of its own, or leaves it to the MTP drafter and says how deep that one drafts; behind a step
//! of its own it may ask for MTP drafts, which a program of their own then makes. (`lookup_alloc` has
//! HD-10; HD-7, HD-8, HD-11, HD-15 and HD-16, in `shipped`, are about the drafter of `sparkplug-spec`.) C-6:
//! requests under constraints beside others.
//!
//! The reference for every test is the same request at K = 0. The host drafter is scripted
//! ([`directed`]) and so are the MTP drafts ([`DraftScript`]), so every order of windows and every
//! outcome is exercised whatever the tiny fixture's weights would have drafted.
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, SPK_HEAD_ARGMAX, SPK_SV_SAMPLE};
use sparkplug_core::engine::{emitted_tokens, finish_reason, CostLine, Event, FinishReason, GenerateRequest, HeadConfig, HostDrafterFactory, KPolicy};
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::telemetry::DraftSource;
use sparkplug_core::testing::AfterLaunch;
use sparkplug_core::{CachePolicy, Health, SamplingParams, StatePool};

/// Windows of both drafters in every order and with every outcome.
const MIXED: &[(usize, usize)] =
    &[(2, 2), (0, 0), (2, 1), (0, 0), (0, 0), (2, 0), (1, 1), (0, 0), (1, 0), (2, 1), (0, 0), (0, 0), (0, 0), (2, 2), (1, 1), (0, 0)];

const fn plan(in_step: &'static [u8], behind: &'static [u8]) -> HostPlan {
    HostPlan { windows: MIXED, in_step, behind, sure: None }
}

const PLANS: &[HostPlan] = &[plan(&[2], &[2]), plan(&[1], &[1]), plan(&[2, 1, 0, 9], &[0, 2, 1, 9]), plan(&[0], &[2])];

/// Both drafters, at two drafts each.
fn both_rig(host: HostDrafterFactory, o: RigOptions) -> Rig {
    rig_with(RigOptions { default_k: 2, host: Some(host), ..o })
}

fn screen(on: bool) -> HeadConfig {
    HeadConfig { screen: on, ..Default::default() }
}

/// HD-1: whatever the windows are and whoever drafted them, a request emits the tokens of K = 0 and
/// leaves its slot as K = 0 does: for both recipes, under the full head and the screen, with MTP drafts
/// that are right, half right, wrong and the fixture's own. The MTP block's KV rows are those one prefill
/// of the conversation writes, after any number of drafts made on demand.
#[test]
fn hd1_windows_of_both_drafters_emit_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let (base, plain) = scripted_rig(0, RigOptions { recipe, ..Default::default() });
        let prompt = long_prompt(&base, 60);
        let want = emitted_tokens(&base.run(fixed(&prompt, 90)));
        let truth = [prompt.clone(), want.clone()].concat();
        let n = truth.len() as Position - 1;
        let state = slot_state(&base, &plain);
        let (prefilled, pscript) = scripted_rig(2, RigOptions { recipe, ..Default::default() });
        prefilled.greedy(&truth, 1);
        let mtp_rows = prefilled.kv(&prefilled.slot_view(&pscript), 1, n);
        for (i, &plan) in PLANS.iter().enumerate() {
            let at = format!("recipe {recipe:?}, {plan:?}");
            let script = DraftScript::default();
            script.set(prompt.len(), &want, &[[Right, Right], [Right, Wrong], [Wrong, Right], [Natural, Natural]]);
            let (host, log) = directed(std::slice::from_ref(&truth), plan);
            let r = both_rig(host, RigOptions { recipe, head: screen(i % 2 == 0), after: Some(script.hook()), ..Default::default() });
            let ev = r.run(fixed(&prompt, 90));
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            // What ran is what was asked for.
            let (s, tel, (programs, drafts)) = (r.engine.stats(), r.engine.telemetry(), log.on_demand());
            assert_eq!(s.mtp_on_demand, programs, "{at}");
            assert!(programs >= 5 && drafts >= programs, "{at}: {programs} programs, {drafts} drafts");
            assert_eq!(log.observed(), (s.host_drafted, s.host_accepted), "{at}");
            let mtp = (tel.mtp_drafted(0) + tel.mtp_drafted(1), tel.mtp_accepted(0) + tel.mtp_accepted(1));
            assert_eq!(log.observed_mtp(), mtp, "{at}");
            assert!(mtp.1 >= if i == 0 { 5 } else { 1 }, "{at}: {} MTP drafts, made in the step or behind it, held", mtp.1);
            // The step series tell the two drafters apart.
            let by = [DraftSource::Lookup, DraftSource::Mtp, DraftSource::Forced].map(|source| drafts_by(&r, source));
            assert_eq!(by, [log.observed(), mtp, (0, 0)], "{at}");
            // The slot.
            let got = slot_state(&r, &script);
            assert_eq!((got.context_len, r.pool.history(0)), (n, truth[..n as usize].to_vec()), "{at}");
            assert!(got.trunk == state.trunk, "{at}: the trunk's rows of positions [0, {n})");
            assert!(got.drafter == mtp_rows, "{at}: the MTP block's rows of positions [0, {n})");
            assert!(got.gdp == state.gdp, "{at}: GDP state");
        }
    }
}

/// The draft head's choices by the position of the token they follow and their depth.
type Drafts = Arc<Mutex<HashMap<(Position, usize), TokenId>>>;

/// Records every draft the draft head chose for a lone slot.
fn recording(drafts: &Drafts) -> AfterLaunch {
    let (drafts, mut ctl_at) = (drafts.clone(), 0);
    Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| match call {
        KernelCall::SampleVerify(a) => ctl_at = a.ctl,
        KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
            let mut b = [0u8; SpkStepCtl::BYTES];
            backend.read(ctl_at, &mut b).unwrap();
            let ctl = SpkStepCtl::from_bytes(&b);
            let j = ((a.argmax_out - ctl_at - SpkStepCtl::window_id_offset(1)) / 4) as usize;
            let before = drafts.lock().unwrap().insert((ctl.position, j), ctl.window_ids[1 + j]);
            assert!(before.is_none_or(|t| t == ctl.window_ids[1 + j]), "two drafts of depth {j} behind position {}", ctl.position);
        }
        _ => {}
    })
}

/// HD-2: drafts made behind a step are those the step's own program would have made. The MTP drafter
/// alone drafts at nearly every position (the fixture's drafts seldom hold); with host windows in the way
/// and its own passes only on demand, it chooses the same tokens at every position both runs draft at.
#[test]
fn hd2_drafts_on_demand_are_the_step_s_own() {
    let base = rig();
    let prompt = long_prompt(&base, 45);
    let want = emitted_tokens(&base.run(fixed(&prompt, 160)));
    let (alone, behind) = (Drafts::default(), Drafts::default());
    let r = rig_with(RigOptions { default_k: 2, after: Some(recording(&alone)), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 160))), want);
    // No draft step inside any program: what is recorded was made on demand.
    let (host, log) = directed(&[[prompt.clone(), want.clone()].concat()], plan(&[0], &[2, 1, 2]));
    let r = both_rig(host, RigOptions { after: Some(recording(&behind)), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 160))), want);
    let (alone, behind) = (alone.lock().unwrap(), behind.lock().unwrap());
    let (programs, drafts) = log.on_demand();
    assert_eq!((r.engine.stats().mtp_on_demand, behind.len() as u64), (programs, drafts));
    let both: Vec<_> = behind.iter().filter(|(at, _)| alone.contains_key(at)).collect();
    assert!(both.len() >= 20 && both.len() * 10 >= behind.len() * 8, "{} of {} positions in both runs", both.len(), behind.len());
    for (at, token) in both {
        assert_eq!(alone[at], *token, "the draft of depth {} behind position {}", at.1, at.0);
    }
}

/// HD-3: the seam, call by call. A step is asked for with the MTP drafts at hand and is told of once, by
/// the drafter whose window ran; the MTP drafter's depth is asked for in a step without host drafts, and
/// behind a step with them once its tokens are given; the drafts it then made are the ones the next step
/// is offered.
#[test]
fn hd3_the_calls_of_the_seam_come_in_order() {
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let want = emitted_tokens(&base.run(fixed(&prompt, 80)));
    let whole = [[prompt.clone(), want.clone()].concat()];
    for plan in PLANS {
        let script = DraftScript::default();
        script.set(prompt.len(), &want, &[[Right, Right], [Wrong, Right]]);
        let (host, log) = directed(&whole, *plan);
        let r = both_rig(host, RigOptions { after: Some(script.hook()), ..Default::default() });
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 80))), want);
        let log = log.of(0);
        let mut calls = log.iter().peekable();
        assert_eq!(calls.next(), Some(&Call::Begin));
        // The program of the first token drafts as a step does.
        let Some(Call::InStep { most: 2, asked }) = calls.next() else { panic!("{log:?}") };
        let mut made = (*asked).min(2) as usize;
        assert_eq!(calls.next(), Some(&Call::Extend(want[..1].to_vec())));
        let mut emitted = 1;
        while want.len() - emitted > 1 {
            let left = want.len() - emitted;
            let Some(Call::Propose { mtp: Some((at_hand, most)), room, proposed }) = calls.next() else { panic!("{left} tokens left: {log:?}") };
            assert_eq!((*room, *most as usize), (2.min(left - 1), 2.min(left - 2)));
            assert_eq!(at_hand.len(), made.min(left - 1), "the drafts of the last program");
            made = 0;
            let mut accepted = 0;
            if *proposed == 0 {
                if let Some(Call::InStep { most: m, asked }) = calls.next_if(|c| matches!(c, Call::InStep { .. })) {
                    assert_eq!(m, most);
                    made = (*asked).min(*m) as usize;
                }
            }
            match calls.next_if(|c| !matches!(c, Call::Extend(_))) {
                Some(Call::Observe { drafted, accepted: a, refused }) => {
                    assert_eq!((*drafted, *refused), (*proposed, a < proposed));
                    accepted = *a;
                }
                Some(Call::ObserveMtp { drafted, accepted: a, refused }) => {
                    assert_eq!((*proposed, *drafted, *refused), (0, at_hand.len(), *a < at_hand.len()));
                    assert_eq!(at_hand[..*a], want[emitted..emitted + a], "the drafts offered are the ones that ran");
                    accepted = *a;
                }
                None => assert_eq!((*proposed, at_hand.len()), (0, 0), "a window of drafts nobody was told of"),
                other => panic!("{other:?} with {left} tokens left"),
            }
            assert_eq!(calls.next(), Some(&Call::Extend(want[emitted..emitted + accepted + 1].to_vec())));
            emitted += accepted + 1;
            if let Some(Call::Behind { most, asked }) = calls.next_if(|c| matches!(c, Call::Behind { .. })) {
                assert!(*proposed > 0, "only behind a step of host drafts");
                assert_eq!(*most as usize, 2.min(want.len() - emitted - 1), "what the next window can verify");
                made = (*asked).min(*most) as usize;
            } else if *proposed > 0 {
                assert!(want.len() - emitted < 2, "asked behind every host window that leaves room for a draft");
            }
        }
        // The last token needs no window: there is no room for a draft to ask about.
        let rest: Vec<_> = calls.collect();
        assert_eq!(rest, want[emitted..].iter().map(|t| Call::Extend(vec![*t])).collect::<Vec<_>>().iter().collect::<Vec<_>>());
    }
    // A request at K = 0 is lent no drafter, and one that runs without the MTP drafter is asked for host
    // drafts alone.
    let (host, log) = directed(&whole, PLANS[0]);
    let r = both_rig(host, RigOptions::default());
    assert_eq!(emitted_tokens(&r.run(GenerateRequest { k: Some(0), ..fixed(&prompt, 80) })), want);
    assert!(log.all().is_empty(), "K = 0 lends no drafter");
    let (host, log) = directed(&whole, PLANS[0]);
    let r = rig_with(RigOptions { host: Some(host), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 80))), want);
    let log = log.of(0);
    assert!(log.iter().all(|c| matches!(c, Call::Begin | Call::Extend(_) | Call::Observe { .. } | Call::Propose { mtp: None, .. })), "{log:?}");
    assert_eq!(r.engine.stats().mtp_on_demand, 0);
}

/// HD-4 (I8): with a seed, tokens and logprobs are those of K = 0 whichever drafter filled the window that
/// computed them — sampled by K14 in the program and, for logprobs, by the host from the window's logits,
/// behind which drafts are made on demand all the same.
#[test]
fn hd4_seeded_sampling_does_not_see_the_drafters() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let logprobs_of =
        |ev: &[Event]| ev.iter().filter_map(|e| if let Event::Tokens { logprobs, .. } = e { logprobs.clone() } else { None }).flatten().collect::<Vec<_>>();
    for (temperature, top_p, top_k, logprobs) in [(0.7, 1.0, 0, None), (1.0, 0.9, 0, None), (1.3, 1.0, 20, None), (0.8, 0.95, 0, Some(3))] {
        let request =
            |seed| GenerateRequest { sampling: SamplingParams { temperature, top_p, top_k, seed, ..SamplingParams::greedy() }, logprobs, ..fixed(&prompt, 50) };
        for seed in [11, 12] {
            let plain = rig().run(request(seed));
            let want = emitted_tokens(&plain);
            for plan in [PLANS[0], PLANS[2]] {
                let at = format!("T = {temperature}, seed {seed}, logprobs {logprobs:?}, {plan:?}");
                let script = DraftScript::default();
                script.set(prompt.len(), &want, &[[Right, Right], [Right, Wrong], [Wrong, Wrong]]);
                let (host, _) = directed(&[[prompt.clone(), want.clone()].concat()], plan);
                let r = both_rig(host, RigOptions { head: screen(seed == 11), after: Some(script.hook()), ..Default::default() });
                let ev = r.run(request(seed));
                assert_eq!(emitted_tokens(&ev), want, "{at}");
                assert_eq!(logprobs_of(&ev), logprobs_of(&plain), "{at}");
                let s = r.engine.stats();
                assert!(s.mtp_on_demand > 0 && r.engine.telemetry().mtp_accepted(0) > 0, "{at}: {s:?}");
                assert!(logprobs.is_none() || s.host_sampler_steps >= s.host_draft_steps, "{at}: logprobs come from the host's sampler");
            }
        }
    }
}

/// HD-5: a stop token, the token budget and the slot's capacity end a request where they end it at K = 0;
/// nothing is drafted behind its last step, and never more than the next one can verify.
#[test]
fn hd5_nothing_is_drafted_for_a_request_that_ends() {
    let base = rig();
    let prompt = long_prompt(&base, 33);
    let truth = base.greedy(&prompt, 40);
    let all = HostPlan { windows: &[(1, 1), (2, 2), (0, 0), (2, 1)], ..PLANS[0] };
    let history = [prompt.clone(), truth.clone()].concat();
    let rig_of = || {
        let script = DraftScript::default();
        script.set(prompt.len(), &truth, &[[Right, Right]]);
        let (host, log) = directed(std::slice::from_ref(&history), all);
        (both_rig(host, RigOptions { after: Some(script.hook()), ..Default::default() }), log)
    };
    for at in [1, 2, 3, 4, 6, 7, 8, 11, 17, 23] {
        let stop = truth[at];
        let first = truth.iter().position(|&t| t == stop).unwrap();
        let (r, log) = rig_of();
        let ev = r.run(GenerateRequest { stop_token_ids: [stop].into_iter().collect(), ..GenerateRequest::greedy(prompt.clone(), 40) });
        assert_eq!(emitted_tokens(&ev), truth[..=first], "stop at token {at}");
        assert_eq!(finish_reason(&ev), Some(FinishReason::Stop));
        assert_eq!(r.pool.history(0), history[..prompt.len() + first], "the stop token is emitted, not fed");
        assert!(matches!(log.of(0).last(), Some(Call::Extend(_))), "stop at token {at}: nothing asked behind it");
    }
    for budget in 1..=24 {
        let (r, log) = rig_of();
        let ev = r.run(fixed(&prompt, budget));
        assert_eq!(emitted_tokens(&ev), truth[..budget as usize], "budget {budget}");
        assert!(!matches!(log.of(0).last(), Some(Call::Behind { .. })), "budget {budget}: a window follows every draft");
    }
    // A slot of 256 positions.
    let small = rig_with(RigOptions { max_context: 256, ..Default::default() });
    let prompt = long_prompt(&small, 200);
    let want = emitted_tokens(&small.run(fixed(&prompt, 200)));
    let script = DraftScript::default();
    script.set(prompt.len(), &want, &[[Right, Right]]);
    let (host, _) = directed(&[[prompt.clone(), want.clone()].concat()], all);
    let r = both_rig(host, RigOptions { max_context: 256, after: Some(script.hook()), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 200))), want);
    assert_eq!(r.pool.history(0), small.pool.history(0));
    assert!(r.engine.stats().mtp_on_demand > 0);
}

/// HD-6: what two requests with both drafters left in their slots serves the next one from the prefix
/// cache; each emits what it emits alone.
#[test]
fn hd6_two_slots_and_the_prefix_cache() {
    let base = rig();
    let (pa, pb) = (long_prompt(&base, 90), base.prompt("a completely different second request about foxes"));
    let (ta, tb) = (emitted_tokens(&rig().run(fixed(&pa, 48))), emitted_tokens(&rig().run(fixed(&pb, 48))));
    let next = [pa.clone(), ta.clone(), long_prompt(&base, 20)].concat();
    let fresh = GenerateRequest { cache: CachePolicy::Bypass, ..fixed(&next, 30) };
    let tn = emitted_tokens(&rig().run(fresh));
    let whole = [(&pa, &ta), (&pb, &tb), (&next, &tn)].map(|(p, t)| [p.clone(), t.clone()].concat());
    let (host, log) = directed(&whole, PLANS[2]);
    let script = DraftScript::default();
    let pattern = [[Right, Right], [Right, Wrong], [Wrong, Wrong]];
    script.set_slot(0, pa.len(), &ta, &pattern);
    script.set_slot(1, pb.len(), &tb, &pattern);
    let on = Arc::new(AtomicBool::new(true));
    let r = both_rig(host, RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), after: Some(script.hook()), ..Default::default() });
    let got: Vec<_> = start_together(&r, &on, &[fixed(&pa, 48), fixed(&pb, 48)]).into_iter().map(|g| emitted_tokens(&g.collect_blocking())).collect();
    assert_eq!(got, [ta, tb]);
    assert_eq!(r.engine.stats().max_active, 2);
    let ev = r.run(fixed(&next, 30));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 128, .. }), "{:?}", ev[0]);
    assert_eq!(emitted_tokens(&ev), tn);
    assert!(log.of(2).len() > 10);
}

/// HD-9: a second verification that comes to another end than the first, whose tokens are committed, is a
/// device error: the request fails, no other token is emitted, the engine stops serving.
#[test]
fn hd9_a_window_that_verifies_differently_the_second_time_fails_the_engine() {
    let base = rig();
    let prompt = long_prompt(&base, 25);
    let want = emitted_tokens(&base.run(fixed(&prompt, 40)));
    let mut trunk_ran = true;
    let after: AfterLaunch = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| match call {
        KernelCall::EmbedGather(a) if a.ids == 0 || a.streams != 0 => trunk_ran = true,
        KernelCall::SampleVerify(a) if a.ops & SPK_SV_SAMPLE == 0 => {
            if !trunk_ran {
                let mut b = [0u8; SpkStepCtl::BYTES];
                backend.read(a.ctl, &mut b).unwrap();
                let mut ctl = SpkStepCtl::from_bytes(&b);
                ctl.emit_ids[0] ^= 1;
                backend.write(a.ctl, &ctl.to_bytes()).unwrap();
            }
            trunk_ran = false;
        }
        _ => {}
    });
    let (host, _) = directed(&[[prompt.clone(), want.clone()].concat()], HostPlan { windows: &[(2, 2)], ..plan(&[2], &[0, 2]) });
    let r = both_rig(host, RigOptions { after: Some(after), ..Default::default() });
    let ev = r.run(fixed(&prompt, 40));
    assert!(matches!(ev.last(), Some(Event::Failed(e)) if e.to_string().contains("differently")), "{:?}", ev.last());
    assert_eq!(emitted_tokens(&ev), want[..4], "the first token and the step before the one it was asked behind");
    assert_eq!(r.engine.health(), Health::Failed);
}

/// Requests whose prompts share nothing, what each emits at K = 0, and both put together.
fn conversations(n: usize, tokens: u32) -> (Vec<GenerateRequest>, Vec<Vec<TokenId>>, Vec<Vec<TokenId>>) {
    let r = rig();
    let requests: Vec<_> = (0..n).map(|i| fixed(&r.prompt(&format!("{i}: conversation number {i}")), tokens)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect();
    let whole = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
    (requests, want, whole)
}

/// Runs `requests` side by side on an engine with both drafters; each has to emit `want`. Returns the rig
/// and its script, from which every slot's state can be read.
fn beside_one_another(requests: &[GenerateRequest], want: &[Vec<TokenId>], host: HostDrafterFactory, mtp: &[[Draft; 2]], o: RigOptions) -> (Rig, DraftScript) {
    let (on, script) = (Arc::new(AtomicBool::new(true)), DraftScript::default());
    for (i, (q, w)) in requests.iter().zip(want).enumerate() {
        script.set_slot(i as u32, q.prompt.len(), w, mtp);
    }
    let r = both_rig(host, RigOptions { slots: 8, pause_on: Some(armed(&on, prefill_start())), after: Some(script.hook()), ..o });
    for (i, g) in start_together(&r, &on, requests).into_iter().enumerate() {
        assert_eq!(emitted_tokens(&g.collect_blocking()), want[i], "request {i}");
    }
    assert!(!on.load(Ordering::SeqCst));
    (r, script)
}

/// Every slot holds the conversation of its request, and the rows that one prefill of it writes: the
/// trunk's, and the MTP block's but for the requests of `k0`, which run without it.
fn assert_slots_hold(r: &Rig, script: &DraftScript, whole: &[Vec<TokenId>], k0: &[usize], at: &str) {
    for (i, conversation) in whole.iter().enumerate() {
        let n = conversation.len() - 1;
        assert_eq!(r.pool.history(i as u32), conversation[..n], "request {i}, {at}");
        let (p, pscript) = scripted_rig(2, RigOptions::default());
        p.run(fixed(conversation, 1));
        let (got, prefilled) = (script.view_of(i as u32), p.slot_view(&pscript));
        for (layer, whose) in [(0, "trunk"), (1, "MTP block")].into_iter().filter(|l| l.0 == 0 || !k0.contains(&i)) {
            assert!(r.kv(&got, layer, n as Position) == p.kv(&prefilled, layer, n as Position), "request {i}, {at}: the {whose}'s rows");
        }
    }
}

/// HD-12: in one program, slots with windows of the host's, of the MTP drafter's and of one row; slots of
/// requests that the host samples, that name a K, and that leave it to the engine. Each emits what it
/// emits alone at K = 0, and its slot holds the MTP rows of its conversation, whoever drafted in the
/// program and for whom.
#[test]
fn hd12_slots_of_every_kind_share_a_program() {
    let (mut requests, _, _) = conversations(8, 40);
    requests[1].k = Some(1);
    requests[2].k = Some(0);
    requests[4].logprobs = Some(2);
    for (i, q) in requests.iter_mut().enumerate().skip(5) {
        q.sampling = SamplingParams { temperature: 0.8, min_p: 0.05, seed: i as u64, ..SamplingParams::greedy() };
    }
    let base = rig();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    let whole: Vec<_> = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
    for (plan, k_policy) in [(PLANS[0], KPolicy::Fixed), (PLANS[2], KPolicy::Fixed), (PLANS[0], KPolicy::default()), (PLANS[3], KPolicy::default())] {
        let (host, log) = directed(&whole, plan);
        let (r, script) =
            beside_one_another(&requests, &want, host, &[[Right, Right], [Right, Wrong]], RigOptions { k_policy: k_policy.clone(), ..Default::default() });
        let s = r.engine.stats();
        assert_eq!(((s.host_drafted, s.host_accepted), log.of(2)), (log.observed(), vec![]), "{plan:?}: {k_policy:?}");
        assert!(s.host_accepted > 0 && r.engine.telemetry().mtp_accepted(0) > 0, "{plan:?}, {k_policy:?}: {s:?}");
        assert_slots_hold(&r, &script, &whole, &[2], &format!("{plan:?}, {k_policy:?}"));
    }
}

/// C-6: requests under constraints share their programs with others and with one another: K14's and the
/// host's, at K = 0, at 1 and at the engine's choice, with windows that begin with drafts of the host's, of
/// the MTP drafter's or of the constraint's own. Each emits what it emits alone at K = 0, and leaves its slot
/// as if nobody had drafted.
#[test]
fn c6_slots_with_and_without_constraints_share_a_program() {
    let (mut requests, _, _) = conversations(8, 46);
    requests[1].k = Some(1);
    requests[2].k = Some(0);
    requests[4].logprobs = Some(2);
    for (i, q) in requests.iter_mut().enumerate().skip(5) {
        q.sampling = SamplingParams { temperature: 0.8, min_p: 0.05, seed: i as u64, ..SamplingParams::greedy() };
    }
    let base = rig();
    let alone = |q: &GenerateRequest| emitted_tokens(&base.run(GenerateRequest { k: Some(0), ..q.clone() }));
    // Two without a constraint. The third form's guesses are often wrong.
    for (i, q) in requests.iter_mut().enumerate().filter(|(i, _)| i % 4 != 3) {
        let rule = form(4 + i % 2, 6, [THIRD, HALF][i % 2]);
        *q = under(&rule, q.clone()).0;
        if i % 3 == 0 {
            *q = under(&guessing(&rule, &alone(q)), q.clone()).0;
        }
    }
    let want: Vec<_> = requests.iter().map(alone).collect();
    assert_eq!(want.iter().filter(|w| w.last() == Some(&END)).count(), 6);
    let whole: Vec<_> = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
    let (short, long) = (WindowLimits::V1, WindowLimits::for_k(7).unwrap());
    let cases = [
        (PLANS[0], KPolicy::Fixed, short, true),
        (PLANS[2], KPolicy::Fixed, long, false),
        (PLANS[0], KPolicy::default(), long, true),
        (PLANS[3], KPolicy::default(), short, false),
    ];
    for (plan, k_policy, window, on) in cases {
        let at = format!("{plan:?}, {k_policy:?}, {window:?}, screen {on}");
        let (host, log) = directed(&whole, plan);
        let o = RigOptions { k_policy, window, head: screen(on), ..Default::default() };
        let (r, script) = beside_one_another(&requests, &want, host, &[[Right, Right], [Right, Wrong]], o);
        let (s, mtp) = (r.engine.stats(), r.engine.telemetry().mtp_accepted(0));
        assert_eq!((s.host_drafted, s.host_accepted), log.observed(), "{at}");
        assert!(s.host_accepted > 0 && s.forced_accepted > 0 && s.redrawn > 0 && mtp > 0, "{at}: {mtp} MTP drafts, {s:?}");
        assert_slots_hold(&r, &script, &whole, &[2], &at);
    }
}

/// HD-13: behind a program of host windows the MTP drafts its slots ask for are made for all of them at
/// once, if they pay there. Every slot's next window then has them.
#[test]
fn hd13_drafts_on_demand_are_made_for_the_slots_of_a_program_together() {
    let (requests, want, whole) = conversations(4, 60);
    // A host window, then one of the MTP drafts that were asked for behind it, and so on.
    let plan = HostPlan { windows: &[(2, 2), (0, 0)], in_step: &[0], behind: &[2], sure: Some(0.9) };
    for k_policy in [KPolicy::Fixed, KPolicy::default()] {
        let (host, log) = directed(&whole, plan);
        let (r, _) = beside_one_another(&requests, &want, host, &[[Right, Right]], RigOptions { k_policy: k_policy.clone(), ..Default::default() });
        // How many slots of each program asked. The first request is a step ahead of the other three.
        let calls = log.all();
        let asked = calls.split(|(_, c)| !matches!(c, Call::Behind { .. })).map(<[_]>::len).filter(|&n| n > 0);
        let (one, most) = asked.fold((0, 0), |(one, most), n| if n >= 3 { (one, most + 1) } else { (one + 1, most) });
        let made = r.engine.stats().mtp_on_demand;
        assert!(most >= 8 && (most..=most + one).contains(&made), "{k_policy:?}: {made} programs, {most} of them for most slots, {one} for one or two");
        assert!(k_policy != KPolicy::Fixed || made == most + one, "a fixed K has its drafts whatever they cost");
        assert!(r.engine.telemetry().mtp_accepted(0) >= 3 * 8, "{k_policy:?}: the drafts were not used");
    }
    // Where no row is worth its time, neither are the drafts it would verify.
    let costs = CostLine { row_ms: 1_000.0, ..Default::default() }.costs().unwrap();
    let (host, log) = directed(&whole, plan);
    let (r, _) = beside_one_another(&requests, &want, host, &[[Right, Right]], RigOptions { k_policy: KPolicy::Priced(costs), ..Default::default() });
    assert_eq!((r.engine.stats().mtp_on_demand, r.engine.stats().host_drafted, log.on_demand().0), (0, 0, 0));
}

/// HD-14: a program that makes MTP drafts for one slot makes them for all of its slots, those with host
/// windows included. They are at hand in the next step, and the host drafter is shown them.
#[test]
fn hd14_drafts_made_for_a_neighbour_are_a_slot_s_to_use() {
    let (requests, want, whole) = conversations(2, 40);
    let hosts = HostPlan { windows: &[(1, 1)], in_step: &[2], behind: &[0], sure: None };
    let mtps = HostPlan { windows: &[(0, 0)], ..hosts };
    // Alone, the slot has MTP drafts only behind its first step, which is not the host's.
    for (n, shown) in [(1, 1..2), (2, 10..20)] {
        let (host, log) = directed_each(vec![(whole[0].clone(), hosts), (whole[1].clone(), mtps)]);
        let (r, _) = beside_one_another(&requests[..n], &want[..n], host, &[[Right, Right]], RigOptions::default());
        let shows = |c: &&Call| matches!(c, Call::Propose { mtp: Some((drafts, _)), .. } if !drafts.is_empty());
        let times = log.of(0).iter().filter(shows).count();
        assert!(shown.contains(&times), "beside {} others: {times} times", n - 1);
        assert_eq!(r.engine.stats().mtp_on_demand, 0);
    }
}

/// HD-7, HD-8, HD-11, HD-15 and HD-16: the drafter that ships, `sparkplug_spec::HybridDrafter`, over
/// windows of up to seven host drafts.
mod shipped {
    use super::*;
    use sparkplug_core::engine::HostDraftConfig;
    use sparkplug_spec::replay::{replay_hybrid, replay_mtp, HybridReport, SimulatedMtp};
    use sparkplug_spec::{HybridConfig, HybridDrafter, LookupConfig, LookupDrafter, StepCosts};

    /// Windows of up to 7 host drafts, the MTP drafter at its two, and `host`.
    fn both_rig(host: HostDrafterFactory, o: RigOptions) -> Rig {
        super::both_rig(host, RigOptions { window: WindowLimits::for_k(7).unwrap(), ..o })
    }

    /// `answer` with a stretch of `new` tokens it does not have behind every `quoted` of its own.
    fn document(answer: &[TokenId], quoted: usize, new: usize) -> Vec<TokenId> {
        answer.iter().enumerate().map(|(i, &t)| if i % (quoted + new) < quoted { t } else { (t + 1 + i as u32 % 7) % 512 }).collect()
    }

    /// HD-7: the drafter that ships. On answers that quote a document of the prompt in stretches it
    /// runs deep lookup windows inside a quote, asks for MTP drafts where the quote ends, leaves new
    /// text to the MTP drafter, and emits the tokens of K = 0: for both recipes, at temperature 0 and
    /// with a seed, with windows of up to 8 rows and of the 4 a device takes today.
    #[test]
    fn hd7_the_hybrid_drafter_emits_the_tokens_of_k0() {
        for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
            for (len, temperature) in [(9, 0.0), (70, 0.0), (130, 0.8)] {
                let sampling = SamplingParams { temperature, top_p: 0.95, seed: 5, ..SamplingParams::greedy() };
                let base = rig_with(RigOptions { recipe, ..Default::default() });
                let prompt = long_prompt(&base, len);
                let request = || GenerateRequest { sampling: sampling.clone(), ..fixed(&prompt, 160) };
                let want = emitted_tokens(&base.run(request()));
                for max_k in [7, 3] {
                    let at = format!("recipe {recipe:?}, prompt of {len}, T = {temperature}, K ≤ {max_k}");
                    let script = DraftScript::default();
                    script.set(prompt.len(), &want, &[[Right, Right], [Right, Wrong], [Wrong, Wrong]]);
                    let host = quoting(document(&want, 30, 10), hybrid());
                    let o = RigOptions { recipe, head: screen(true), host_drafts: HostDraftConfig { max_k }, after: Some(script.hook()), ..Default::default() };
                    let r = both_rig(host, o);
                    let ev = r.run(request());
                    assert_eq!(emitted_tokens(&ev), want, "{at}");
                    let (s, tel) = (r.engine.stats(), r.engine.telemetry());
                    assert!(s.host_accepted > 40 && s.host_accepted * 10 >= s.host_drafted * 6, "{at}: {s:?}");
                    assert!((1..=8).contains(&s.mtp_on_demand), "{at}: four quotes end, {} times drafts were made up for", s.mtp_on_demand);
                    assert!(tel.mtp_accepted(0) >= 8, "{at}: the text between the quotes is the MTP drafter's");
                    assert!(token_events(&ev).contains(&(1 + max_k as usize)), "{at}: windows that commit every row");
                }
            }
        }
        // Nothing to quote, and the factory the engine is given: its own output is all it can match.
        let base = rig();
        let prompt = long_prompt(&base, 25);
        let want = emitted_tokens(&base.run(fixed(&prompt, 60)));
        let r = both_rig(sparkplug_spec::engine::factory(hybrid()), RigOptions::default());
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 60))), want);
    }

    /// HD-8: the MTP drafter's depth follows its acceptance. Second drafts that never hold are soon
    /// not made any more, and are again once they do.
    #[test]
    fn hd8_the_hybrid_drafter_sets_the_mtp_depth() {
        let base = rig();
        let prompt = long_prompt(&base, 25);
        let want = emitted_tokens(&base.run(fixed(&prompt, 700)));
        // Of every three first drafts one holds, and no second one; then, from token 350 on, all do.
        let calls = Arc::new(Mutex::new(vec![]));
        let (c, truth, start) = (calls.clone(), want.clone(), prompt.len());
        let mut ctl_at = 0;
        let after: AfterLaunch = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| match call {
            KernelCall::SampleVerify(a) => ctl_at = a.ctl,
            KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
                let mut b = [0u8; SpkStepCtl::BYTES];
                backend.read(ctl_at, &mut b).unwrap();
                let j = ((a.argmax_out - ctl_at - SpkStepCtl::window_id_offset(1)) / 4) as usize;
                let at = SpkStepCtl::from_bytes(&b).position as usize + 1 + j - start;
                let good = at >= 350 || (j == 0 && at.is_multiple_of(3));
                let Some(&t) = truth.get(at) else { return };
                backend.write(a.argmax_out, &(if good { t } else { (t + 1) % 512 }).to_le_bytes()).unwrap();
                c.lock().unwrap().push((at, j));
            }
            _ => {}
        });
        // A capacity of 16 tokens and orders no suffix of the answer reaches: MTP windows only.
        let lookup = LookupConfig { capacity: 64, orders: [32, 0, 0, 0], ..Default::default() };
        let host = sparkplug_spec::engine::factory(HybridDrafter::new(HybridConfig { lookup, ..Default::default() }).unwrap());
        let r = both_rig(host, RigOptions { after: Some(after), ..Default::default() });
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 700))), want);
        let calls = calls.lock().unwrap();
        let share = |from: usize, to: usize| {
            let of = |j: usize| calls.iter().filter(|c| c.1 == j && (from..to).contains(&(c.0 - j))).count();
            of(1) as f64 / of(0) as f64
        };
        assert!(share(0, 12) > 0.9, "it starts at the published acceptance: two drafts, {}", share(0, 12));
        assert!(share(150, 350) < 0.4, "second drafts that never hold: {}", share(150, 350));
        assert!(share(450, 690) > 0.9, "and that always do: {}", share(450, 690));
    }

    /// Makes every MTP draft right or wrong as `mtp` has it; `truth[p]` is the token of position `p`.
    fn simulated(mtp: SimulatedMtp, truth: Vec<TokenId>) -> AfterLaunch {
        let mut ctl_at = 0;
        Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| match call {
            KernelCall::SampleVerify(a) => ctl_at = a.ctl,
            KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
                let mut b = [0u8; SpkStepCtl::BYTES];
                backend.read(ctl_at, &mut b).unwrap();
                let j = ((a.argmax_out - ctl_at - SpkStepCtl::window_id_offset(1)) / 4) as usize;
                // K14 has advanced the block: the drafts are for the tokens behind `position`.
                let from = SpkStepCtl::from_bytes(&b).position + 1;
                if let Some(t) = truth.get(from as usize + j) {
                    let draft = if mtp.right(from, 2) > j { *t } else { (t + 1) % 512 };
                    backend.write(a.argmax_out, &draft.to_le_bytes()).unwrap();
                }
            }
            _ => {}
        })
    }

    /// HD-11: `replay_hybrid`, which docs/V2_LOOKUP_ACCEPTANCE.md measures with, is the engine's loop.
    /// On the tokens a request emitted, with the same MTP drafts, it counts the steps the engine ran:
    /// those of either drafter, their drafts and what was accepted, and the drafts made on demand. So
    /// does `replay_mtp`, which it is compared with there, for an engine without a host drafter.
    #[test]
    fn hd11_a_replay_counts_the_engine_s_steps() {
        let base = rig();
        let prompt = long_prompt(&base, 30);
        let (mut lookup, mut mtp_steps, mut behind) = (0, 0, 0);
        for (max_tokens, quoted, new) in [(200, 24, 5), (170, 9, 9), (120, 40, 1), (7, 5, 1), (2, 1, 1), (1, 1, 1)] {
            let want = emitted_tokens(&base.run(fixed(&prompt, max_tokens)));
            let (truth, doc) = ([prompt.clone(), want.clone()].concat(), document(&want, quoted, new));
            for mtp in
                [Some(SimulatedMtp::LIVE), Some(SimulatedMtp { acceptance: [0.9, 0.1], seed: 1 }), Some(SimulatedMtp { acceptance: [0.2, 0.5], seed: 2 }), None]
            {
                let at = format!("{max_tokens} tokens, {quoted} of {} quoted, {mtp:?}", quoted + new);
                let host = quoting(doc.clone(), hybrid());
                let r = match mtp {
                    Some(m) => both_rig(host, RigOptions { after: Some(simulated(m, truth.clone())), ..Default::default() }),
                    // The host's drafts alone.
                    None => rig_with(RigOptions { window: WindowLimits::for_k(7).unwrap(), host: Some(host), ..Default::default() }),
                };
                assert_eq!(emitted_tokens(&r.run(fixed(&prompt, max_tokens))), want, "{at}");
                let (mut drafter, mut rep) = (hybrid(), HybridReport::default());
                drafter.begin(&doc);
                drafter.extend(&prompt);
                replay_hybrid(&mut drafter, &truth, prompt.len(), mtp, &mut rep).unwrap();
                let (s, tel) = (r.engine.stats(), r.engine.telemetry());
                assert_eq!(
                    [rep.steps(), rep.lookup.steps, rep.lookup.drafted, rep.lookup.accepted, rep.on_demand],
                    [s.steps, s.host_draft_steps, s.host_drafted, s.host_accepted, s.mtp_on_demand],
                    "{at}"
                );
                assert_eq!([rep.mtp.drafted, rep.mtp.accepted], [tel.mtp_drafted(0) + tel.mtp_drafted(1), tel.mtp_accepted(0) + tel.mtp_accepted(1)], "{at}");
                (lookup, mtp_steps, behind) = (lookup + rep.lookup.steps, mtp_steps + rep.mtp.steps, behind + rep.on_demand);
                // The stock engine: the MTP drafter alone.
                if let Some(m) = mtp {
                    let r = rig_with(RigOptions { default_k: 2, after: Some(simulated(m, truth.clone())), ..Default::default() });
                    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, max_tokens))), want, "{at}");
                    let mut rep = HybridReport::default();
                    replay_mtp(&truth, prompt.len(), m, &StepCosts::default(), &mut rep).unwrap();
                    let (s, tel) = (r.engine.stats(), r.engine.telemetry());
                    assert_eq!([rep.steps(), rep.mtp.steps + rep.plain], [s.steps; 2], "{at}");
                    assert_eq!(
                        [rep.mtp.drafted, rep.mtp.accepted],
                        [tel.mtp_drafted(0) + tel.mtp_drafted(1), tel.mtp_accepted(0) + tel.mtp_accepted(1)],
                        "{at}"
                    );
                }
            }
        }
        assert!(lookup > 100 && mtp_steps > 100 && behind > 20, "{lookup} lookup steps, {mtp_steps} MTP steps, {behind} programs behind one");
    }

    /// HD-15: a request may say what its answer probably is. Beside the MTP drafter the drafters that ship
    /// draft from that text, from its first token on, and no token changes: whether it is the answer, the
    /// answer with a token in thirty changed, or another text, at temperature 0 and with a seed. Without a
    /// host drafter it is left.
    #[test]
    fn hd15_a_prediction_is_drafted_from_and_changes_no_token() {
        let base = rig();
        let prompt = long_prompt(&base, 40);
        let other = base.prompt("a completely different answer about foxes, and dogs that are lazy, and fences");
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        let chains = LookupDrafter::new(lookup, 7).unwrap();
        for temperature in [0.0, 0.8] {
            let sampling = SamplingParams { temperature, seed: 5, ..SamplingParams::greedy() };
            let request = |prediction: &[TokenId]| GenerateRequest { sampling: sampling.clone(), prediction: prediction.to_vec(), ..fixed(&prompt, 121) };
            let want = emitted_tokens(&base.run(request(&[])));
            assert_eq!(emitted_tokens(&base.run(request(&want))), want);
            let edited: Vec<TokenId> = want.iter().enumerate().map(|(i, &t)| if i % 30 == 20 { (t + 1) % 512 } else { t }).collect();
            for host in [sparkplug_spec::engine::factory(hybrid()), sparkplug_spec::engine::factory(chains.clone())] {
                let steps = |prediction: &[TokenId]| {
                    let r = both_rig(host.clone(), RigOptions::default());
                    let ev = r.run(request(prediction));
                    assert_eq!(emitted_tokens(&ev), want, "T = {temperature}, {prediction:?}");
                    (token_events(&ev).len() - 1, r.engine.stats().host_accepted)
                };
                let (none, all, most, wrong) = (steps(&[]), steps(&want), steps(&edited), steps(&other));
                // Fifteen windows of 8 rows, that of the first token too, and one token behind them.
                assert_eq!(all, (15, 105), "T = {temperature}: the answer itself");
                assert!(most.0 <= 30, "T = {temperature}: the answer but for four tokens, in {} steps", most.0);
                assert!(none.0 > 100 && wrong.0 <= none.0 + 2, "T = {temperature}: {} steps, and {} with another text", none.0, wrong.0);
            }
        }
    }

    /// HD-16: the end of a request says what came of its prediction, token by token, and the counters have
    /// the drafts that were copied from one. Nothing of either where nobody drafts from it: for a request at
    /// K = 0, and on an engine without a host drafter.
    #[test]
    fn hd16_a_request_says_what_came_of_its_prediction() {
        let base = rig();
        let prompt = long_prompt(&base, 40);
        let want = emitted_tokens(&base.run(fixed(&prompt, 90)));
        let run = |host: Option<HostDrafterFactory>, k: Option<u8>, prediction: &[TokenId]| {
            let r = rig_with(RigOptions { default_k: 2, host, window: WindowLimits::for_k(7).unwrap(), ..Default::default() });
            let ev = r.run(GenerateRequest { prediction: prediction.to_vec(), k, ..fixed(&prompt, 90) });
            assert_eq!(emitted_tokens(&ev), want, "K = {k:?}");
            let (s, u) = (r.engine.stats(), usage_of(&ev));
            assert!(s.predicted_drafted <= s.host_drafted && s.predicted_accepted <= s.host_accepted, "{s:?}");
            ((u.accepted_prediction_tokens, u.rejected_prediction_tokens), (s.predicted_drafted, s.predicted_accepted))
        };
        let shipped = || Some(sparkplug_spec::engine::factory(hybrid()));
        // Eleven windows of 8 rows and one of 2; and the same of an answer that was to be longer.
        assert_eq!(run(shipped(), None, &want), ((90, 0), (78, 78)));
        assert_eq!(run(shipped(), None, &[&want[..], &[7; 25]].concat()), ((90, 25), (78, 78)));
        // A request that names its K has windows of so many drafts, those of its prediction too.
        assert_eq!(run(shipped(), Some(1), &want), ((90, 0), (45, 45)));
        let edited: Vec<TokenId> = want.iter().enumerate().map(|(i, &t)| if i % 30 == 20 { (t + 1) % 512 } else { t }).collect();
        let (came, (drafted, accepted)) = run(shipped(), None, &edited);
        assert!(came.0 >= 78 && came.0 + came.1 == 90 && accepted >= 50 && drafted > accepted, "{came:?}, {accepted} of {drafted}");
        for (host, k, prediction) in [(shipped(), Some(0), &want[..]), (None, None, &want), (shipped(), None, &[])] {
            assert_eq!(run(host, k, prediction), ((0, 0), (0, 0)), "K = {k:?}");
        }
    }
}

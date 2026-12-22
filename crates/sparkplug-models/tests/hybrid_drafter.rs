//! HD-1…HD-9, HD-11 and HD-12: lookup drafts and the stock MTP drafter in one request (docs/V2_SPEC_TREE.md §7.4),
//! at seam S1 on the tiny fixture and the reference backend: host windows, MTP windows whose depth
//! the host drafter sets, and MTP drafts made on demand behind a step that made none.
//!
//! As in `lookup.rs` the reference is the same request at K = 0: every decision of a host drafter
//! changes how many tokens a step commits, never which. [`Directed`] takes the decisions from a
//! script, so that every combination occurs whatever the fixture's drafter is worth; the hook of
//! [`DraftScript`] makes MTP drafts right or wrong on demand; and the drafter that ships,
//! `sparkplug_spec::HybridDrafter`, runs on answers that quote a document ([`Quoting`]).
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::dense::same_bits;
use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, SPK_HEAD_ARGMAX, SPK_SV_SAMPLE};
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, HeadConfig, Health, HostDraftConfig, HostDrafter, HostDrafterFactory, MtpWindow,
};
use sparkplug_core::ids::{Position, RecipeId, SlotId, TokenId};
use sparkplug_core::testing::AfterLaunch;
use sparkplug_core::{CachePolicy, SamplingParams, StatePool};
use sparkplug_spec::replay::{replay_hybrid, replay_mtp, HybridReport, SimulatedMtp};
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupConfig, StepCosts};

/// A host window of the script: `drafts` drafts, of which the first `right` are K = 0's tokens.
type Window = (usize, usize);

/// Windows of both drafters in every order and with every outcome.
const MIXED: &[Window] = &[(7, 7), (0, 0), (7, 3), (0, 0), (0, 0), (5, 0), (2, 2), (0, 0), (1, 0), (3, 1), (0, 0), (0, 0), (0, 0), (6, 5), (4, 4), (0, 0)];

/// What the decisions are: host windows, and how many drafts the MTP drafter makes in a step
/// without one and behind a step with one, each cycled.
#[derive(Debug, Clone, Copy)]
struct Plan {
    windows: &'static [Window],
    in_step: &'static [u8],
    behind: &'static [u8],
}

/// What the engine asked and told a [`Directed`] drafter, in order.
#[derive(Debug, Clone, PartialEq)]
enum Call {
    Begin,
    Extend(Vec<TokenId>),
    /// Before a step: the MTP window it was offered (its drafts and the most of the next), the
    /// room, and what it proposed.
    Propose {
        mtp: Option<(Vec<TokenId>, u8)>,
        room: usize,
        proposed: usize,
    },
    Observe {
        drafted: usize,
        accepted: usize,
        refused: bool,
    },
    ObserveMtp {
        drafted: usize,
        accepted: usize,
        refused: bool,
    },
    InStep {
        most: u8,
        asked: u8,
    },
    Behind {
        most: u8,
        asked: u8,
    },
}

type Log = Arc<Mutex<Vec<Call>>>;

struct Directed {
    truth: Arc<Vec<TokenId>>,
    plan: Plan,
    at: usize,
    turns: [usize; 3],
    log: Log,
}

impl Directed {
    fn note(&self, c: Call) {
        self.log.lock().unwrap().push(c);
    }

    fn turn<T: Copy>(&mut self, which: usize, of: &[T]) -> T {
        let i = self.turns[which];
        self.turns[which] += 1;
        of[i % of.len()]
    }
}

impl HostDrafter for Directed {
    fn begin(&mut self, prompt: &[TokenId]) {
        assert!(self.truth.starts_with(prompt), "a scripted prompt");
        self.at = prompt.len();
        self.turns = [0; 3];
        self.note(Call::Begin);
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        assert_eq!(self.truth.get(self.at..self.at + emitted.len()), Some(emitted), "not the tokens of K = 0");
        self.at += emitted.len();
        self.note(Call::Extend(emitted.to_vec()));
    }
    fn propose(&mut self, _: &mut [TokenId]) -> usize {
        panic!("the engine asks with the MTP window beside")
    }
    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        let (drafts, right) = self.turn(0, self.plan.windows);
        let n = drafts.min(out.len()).min(self.truth.len() - self.at);
        for (j, o) in out[..n].iter_mut().enumerate() {
            let t = self.truth[self.at + j];
            *o = if j < right { t } else { (t + 1) % 512 };
        }
        self.note(Call::Propose { mtp: mtp.map(|m| (m.drafts.to_vec(), m.most)), room: out.len(), proposed: n });
        n
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.note(Call::Observe { drafted, accepted, refused });
    }
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        // More than `most` now and then: the engine holds it to what the next step can verify.
        let asked = self.turn(1, self.plan.in_step);
        self.note(Call::InStep { most, asked });
        asked
    }
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        let asked = self.turn(2, self.plan.behind);
        self.note(Call::Behind { most, asked });
        asked
    }
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.note(Call::ObserveMtp { drafted, accepted, refused });
    }
}

fn directed(truth: Vec<TokenId>, plan: Plan) -> (HostDrafterFactory, Log) {
    let log = Log::default();
    let (truth, l) = (Arc::new(truth), log.clone());
    (Arc::new(move || Box::new(Directed { truth: truth.clone(), plan, at: 0, turns: [0; 3], log: l.clone() })), log)
}

/// The MTP drafts made behind host windows, as the log has them: `(programs, drafts)`.
fn on_demand(log: &[Call]) -> (u64, u64) {
    log.iter().fold((0, 0), |(p, d), c| match c {
        Call::Behind { most, asked } if *asked > 0 => (p + 1, d + (*asked).min(*most) as u64),
        _ => (p, d),
    })
}

/// The shipped drafter on a request whose answer quotes a document its index has seen: `doc`,
/// indexed before the prompt.
struct Quoting {
    inner: HybridDrafter,
    doc: Arc<Vec<TokenId>>,
}

impl HostDrafter for Quoting {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.inner.begin(&self.doc);
        self.inner.extend(prompt);
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.inner.extend(emitted);
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        HostDrafter::propose(&mut self.inner, out)
    }
    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        self.inner.propose_beside(mtp, out)
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.inner.observe(drafted, accepted, refused);
    }
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        HostDrafter::mtp_drafts(&mut self.inner, most)
    }
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        HostDrafter::mtp_on_demand(&mut self.inner, most)
    }
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        HostDrafter::observe_mtp(&mut self.inner, drafted, accepted, refused);
    }
}

fn hybrid() -> HybridDrafter {
    HybridDrafter::new(HybridConfig { lookup: LookupConfig { capacity: 1 << 12, ..Default::default() }, ..Default::default() }).unwrap()
}

/// `answer` with a stretch of `new` tokens it does not have behind every `quoted` of its own.
fn document(answer: &[TokenId], quoted: usize, new: usize) -> Vec<TokenId> {
    answer.iter().enumerate().map(|(i, &t)| if i % (quoted + new) < quoted { t } else { (t + 1 + i as u32 % 7) % 512 }).collect()
}

fn quoting(doc: Vec<TokenId>) -> HostDrafterFactory {
    let (doc, proto) = (Arc::new(doc), hybrid());
    Arc::new(move || Box::new(Quoting { inner: proto.clone(), doc: doc.clone() }))
}

/// Windows of up to 7 host drafts, the MTP drafter at its two, and `host`.
fn both_rig(host: HostDrafterFactory, o: RigOptions) -> Rig {
    rig_with(RigOptions { window: Some(WindowLimits::for_k(7).unwrap()), default_k: 2, host: Some(host), ..o })
}

fn screen(on: bool) -> HeadConfig {
    HeadConfig { screen: on, ..Default::default() }
}

/// Tokens of each program: the first token, then the steps.
fn token_events(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

const PLANS: &[Plan] = &[
    Plan { windows: MIXED, in_step: &[2], behind: &[2] },
    Plan { windows: MIXED, in_step: &[1], behind: &[1] },
    Plan { windows: MIXED, in_step: &[2, 1, 0, 9], behind: &[0, 2, 1, 9] },
    Plan { windows: MIXED, in_step: &[0], behind: &[2] },
];

/// HD-1: whatever the windows are and whoever drafted them, a request emits the tokens of K = 0
/// and leaves its slot as K = 0 does: for both recipes, under the full head and the screen, with
/// MTP drafts that are right, half right, wrong and the fixture's own. The MTP block's KV rows are
/// those one prefill of the conversation writes, after any number of drafts made on demand.
#[test]
fn hd1_windows_of_both_drafters_emit_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let plain = DraftScript::default();
        let base = rig_with(RigOptions { recipe, after: Some(plain.hook()), ..Default::default() });
        let prompt = long_prompt(&base, 60);
        let want = emitted_tokens(&base.run(fixed(&prompt, 90)));
        let truth = [prompt.clone(), want.clone()].concat();
        let (n, gdp_of) = (truth.len() as Position - 1, |r: &Rig, s: &DraftScript| r.gdp_state(&r.slot_view(s), &r.ctl(s)));
        let (prefilled, pscript) = scripted_rig(2, RigOptions { recipe, ..Default::default() });
        prefilled.greedy(&truth, 1);
        for (i, &plan) in PLANS.iter().enumerate() {
            let at = format!("recipe {recipe:?}, {plan:?}");
            let script = DraftScript::default();
            script.set(prompt.len(), &want, &[[Right, Right], [Right, Wrong], [Wrong, Right], [Natural, Natural]]);
            let (host, log) = directed(truth.clone(), plan);
            let r = both_rig(host, RigOptions { recipe, head: screen(i % 2 == 0), after: Some(script.hook()), ..Default::default() });
            let ev = r.run(fixed(&prompt, 90));
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            // What ran is what was asked for.
            let (log, s) = (log.lock().unwrap(), r.engine.stats());
            let (programs, drafts) = on_demand(&log);
            assert_eq!(s.mtp_on_demand, programs, "{at}");
            assert!(programs >= 5 && drafts >= programs, "{at}: {programs} programs, {drafts} drafts");
            let observed = |mtp: bool| {
                log.iter().fold((0, 0), |(d, acc), c| match c {
                    Call::Observe { drafted, accepted, .. } if !mtp => (d + *drafted as u64, acc + *accepted as u64),
                    Call::ObserveMtp { drafted, accepted, .. } if mtp => (d + *drafted as u64, acc + *accepted as u64),
                    _ => (d, acc),
                })
            };
            assert_eq!(observed(false), (s.host_drafted, s.host_accepted), "{at}");
            let tel = r.engine.telemetry();
            assert_eq!(observed(true), (tel.mtp_drafted(0) + tel.mtp_drafted(1), tel.mtp_accepted(0) + tel.mtp_accepted(1)), "{at}");
            assert!(tel.mtp_accepted(0) >= if i == 0 { 5 } else { 1 }, "{at}: {} MTP drafts, made in the step or behind it, held", tel.mtp_accepted(0));
            // The slot.
            let (ctl, view, pview) = (r.ctl(&script), r.slot_view(&script), prefilled.slot_view(&pscript));
            assert_eq!((ctl.context_len, r.pool.history(0)), (n, truth[..n as usize].to_vec()), "{at}");
            assert!(r.kv(&view, 0, n) == base.kv(&base.slot_view(&plain), 0, n), "{at}: the trunk's rows of positions [0, {n})");
            assert!(r.kv(&view, 1, n) == prefilled.kv(&pview, 1, n), "{at}: the MTP block's rows of positions [0, {n})");
            assert!(same_bits(&gdp_of(&r, &script), &gdp_of(&base, &plain)), "{at}: GDP state");
        }
    }
}

/// What the draft head chose, program by program.
#[derive(Default)]
struct Recorded {
    /// Its choices by slot, the position of the token they follow, and their depth.
    drafts: HashMap<(SlotId, Position, usize), TokenId>,
    /// The entries of every program that drafted.
    entries: Vec<u32>,
}

type Drafts = Arc<Mutex<Recorded>>;

/// Records every draft the draft head chose, for each entry of its program.
fn recording(to: &Drafts) -> AfterLaunch {
    let (to, mut ctl_at) = (to.clone(), 0);
    Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| match call {
        KernelCall::SampleVerify(a) => ctl_at = a.ctl,
        KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 => {
            let (j, mut to) = (((a.argmax_out - ctl_at - SpkStepCtl::window_id_offset(1)) / 4) as usize, to.lock().unwrap());
            if j == 0 {
                to.entries.push(a.rows);
            }
            for e in 0..a.rows as u64 {
                let mut b = [0u8; SpkStepCtl::BYTES];
                backend.read(ctl_at + e * SpkStepCtl::BYTES as u64, &mut b).unwrap();
                let ctl = SpkStepCtl::from_bytes(&b);
                let before = to.drafts.insert((ctl.slot_id, ctl.position, j), ctl.window_ids[1 + j]);
                assert!(before.is_none_or(|t| t == ctl.window_ids[1 + j]), "two drafts of depth {j} behind position {}", ctl.position);
            }
        }
        _ => {}
    })
}

/// HD-2: drafts made behind a step are those the step's own program would have made. The MTP
/// drafter alone drafts at nearly every position (the fixture's drafts seldom hold); with host
/// windows in the way and its own passes only on demand, it chooses the same tokens at every
/// position both runs draft at.
#[test]
fn hd2_drafts_on_demand_are_the_step_s_own() {
    let base = rig();
    let prompt = long_prompt(&base, 45);
    let want = emitted_tokens(&base.run(fixed(&prompt, 160)));
    let truth = [prompt.clone(), want.clone()].concat();
    let (alone, behind) = (Drafts::default(), Drafts::default());
    let r = rig_with(RigOptions { default_k: 2, after: Some(recording(&alone)), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 160))), want);
    // No draft step inside any program: what is recorded was made on demand.
    let (host, log) = directed(truth, Plan { windows: MIXED, in_step: &[0], behind: &[2, 1, 2] });
    let r = both_rig(host, RigOptions { after: Some(recording(&behind)), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 160))), want);
    let (alone, behind) = (alone.lock().unwrap(), behind.lock().unwrap());
    let (programs, drafts) = on_demand(&log.lock().unwrap());
    assert_eq!((r.engine.stats().mtp_on_demand, behind.drafts.len() as u64), (programs, drafts));
    let both: Vec<_> = behind.drafts.iter().filter(|(at, _)| alone.drafts.contains_key(at)).collect();
    assert!(both.len() >= 20 && both.len() * 10 >= behind.drafts.len() * 8, "{} of {} positions in both runs", both.len(), behind.drafts.len());
    for (at, token) in both {
        assert_eq!(alone.drafts[at], *token, "the draft of depth {} behind position {}", at.2, at.1);
    }
}

/// HD-3: the seam, call by call. A step is asked for with the MTP drafts at hand and is told of
/// once, by the drafter whose window ran; the MTP drafter's depth is asked for in a step without
/// host drafts, and behind a step with them once its tokens are given; the drafts it then made are
/// the ones the next step is offered.
#[test]
fn hd3_the_calls_of_the_seam_come_in_order() {
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let want = emitted_tokens(&base.run(fixed(&prompt, 80)));
    for plan in PLANS {
        let script = DraftScript::default();
        script.set(prompt.len(), &want, &[[Right, Right], [Wrong, Right]]);
        let (host, log) = directed([prompt.clone(), want.clone()].concat(), *plan);
        let r = both_rig(host, RigOptions { after: Some(script.hook()), ..Default::default() });
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 80))), want);
        let log = log.lock().unwrap();
        let mut calls = log.iter().peekable();
        assert_eq!(calls.next(), Some(&Call::Begin));
        // The program of the first token drafts as a step does.
        let Some(Call::InStep { most: 2, asked }) = calls.next() else { panic!("{log:?}") };
        let mut made = (*asked).min(2) as usize;
        assert_eq!(calls.next(), Some(&Call::Extend(want[..1].to_vec())));
        let mut emitted = 1;
        while let Some(call) = calls.next() {
            let left = want.len() - emitted;
            let Call::Propose { mtp: Some((at_hand, most)), room, proposed } = call else { panic!("{call:?} with {left} tokens left") };
            assert_eq!((*room, *most as usize), (7.min(left - 1), 2.min(left.saturating_sub(2))));
            assert_eq!(at_hand.len(), made.min(left - 1), "the drafts of the last program");
            made = 0;
            let accepted;
            if *proposed > 0 {
                let Some(Call::Observe { drafted, accepted: a, refused }) = calls.next() else { panic!("{log:?}") };
                assert_eq!((*drafted, *refused), (*proposed, a < proposed));
                accepted = *a;
            } else {
                if let Some(Call::InStep { most: m, asked }) = calls.next_if(|c| matches!(c, Call::InStep { .. })) {
                    assert_eq!(m, most);
                    made = (*asked).min(*m) as usize;
                }
                if at_hand.is_empty() {
                    accepted = 0;
                } else {
                    let Some(Call::ObserveMtp { drafted, accepted: a, refused }) = calls.next() else { panic!("{log:?}") };
                    assert_eq!((*drafted, *refused), (at_hand.len(), *a < at_hand.len()));
                    assert_eq!(at_hand[..*a], want[emitted..emitted + a], "the drafts offered are the ones that ran");
                    accepted = *a;
                }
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
        assert!(want.len() - emitted <= 1, "{emitted} tokens accounted for");
    }
    // A request that runs without the MTP drafter is asked for host drafts alone.
    let (host, log) = directed([prompt.clone(), want.clone()].concat(), PLANS[0]);
    let r = both_rig(host, RigOptions { default_k: 2, ..Default::default() });
    let r0 = GenerateRequest { k: Some(0), ..fixed(&prompt, 80) };
    assert_eq!(emitted_tokens(&r.run(r0)), want);
    assert!(log.lock().unwrap().is_empty(), "K = 0 lends no drafter");
    let (host, log) = directed([prompt.clone(), want.clone()].concat(), PLANS[0]);
    let r = rig_with(RigOptions { window: Some(WindowLimits::for_k(7).unwrap()), host: Some(host), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 80))), want);
    let log = log.lock().unwrap();
    assert!(log.iter().all(|c| matches!(c, Call::Begin | Call::Extend(_) | Call::Observe { .. } | Call::Propose { mtp: None, .. })), "{log:?}");
    assert_eq!(r.engine.stats().mtp_on_demand, 0);
}

/// HD-4 (I8): with a seed, tokens and logprobs are those of K = 0 whichever drafter filled the
/// window that computed them — sampled by K14 in the program and, for logprobs, by the host
/// from the window's logits, behind which drafts are made on demand all the same.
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
                let (host, _) = directed([prompt.clone(), want.clone()].concat(), plan);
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

/// HD-5: a stop token, the token budget and the slot's capacity end a request where they end it
/// at K = 0; nothing is drafted behind its last step, and never more than the next one can verify.
#[test]
fn hd5_nothing_is_drafted_for_a_request_that_ends() {
    let base = rig();
    let prompt = long_prompt(&base, 33);
    let truth = base.greedy(&prompt, 40);
    let all = Plan { windows: &[(3, 3), (7, 7), (0, 0), (5, 2)], in_step: &[2], behind: &[2] };
    let history = [prompt.clone(), truth.clone()].concat();
    let rig_of = |o: RigOptions| {
        let script = DraftScript::default();
        script.set(prompt.len(), &truth, &[[Right, Right]]);
        let (host, log) = directed(history.clone(), all);
        (both_rig(host, RigOptions { after: Some(script.hook()), ..o }), log)
    };
    for at in [1, 2, 4, 6, 7, 8, 11, 17, 23] {
        let stop = truth[at];
        let first = truth.iter().position(|&t| t == stop).unwrap();
        let (r, log) = rig_of(RigOptions::default());
        let ev = r.run(GenerateRequest { stop_token_ids: [stop].into_iter().collect(), ..GenerateRequest::greedy(prompt.clone(), 40) });
        assert_eq!(emitted_tokens(&ev), truth[..=first], "stop at token {at}");
        assert_eq!(finish_reason(&ev), Some(FinishReason::Stop));
        assert_eq!(r.pool.history(0), history[..prompt.len() + first], "the stop token is emitted, not fed");
        assert!(matches!(log.lock().unwrap().last(), Some(Call::Extend(_))), "stop at token {at}: nothing asked behind it");
    }
    for budget in 1..=24 {
        let (r, log) = rig_of(RigOptions::default());
        let ev = r.run(fixed(&prompt, budget));
        assert_eq!(emitted_tokens(&ev), truth[..budget as usize], "budget {budget}");
        assert!(!matches!(log.lock().unwrap().last(), Some(Call::Behind { .. })), "budget {budget}: a window follows every draft");
    }
    // A slot of 256 positions.
    let small = rig_with(RigOptions { max_context: 256, ..Default::default() });
    let prompt = long_prompt(&small, 200);
    let want = emitted_tokens(&small.run(fixed(&prompt, 200)));
    let script = DraftScript::default();
    script.set(prompt.len(), &want, &[[Right, Right]]);
    let (host, _) = directed([prompt.clone(), want.clone()].concat(), all);
    let r = both_rig(host, RigOptions { max_context: 256, after: Some(script.hook()), ..Default::default() });
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 200))), want);
    assert_eq!(r.pool.history(0), small.pool.history(0));
    assert!(r.engine.stats().mtp_on_demand > 0);
}

/// The [`Directed`] drafter of the request whose prompt starts its truth.
struct ByPrompt {
    truths: Arc<Vec<Vec<TokenId>>>,
    plan: Plan,
    inner: Directed,
}

impl HostDrafter for ByPrompt {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.inner.truth = Arc::new(self.truths.iter().find(|t| t.starts_with(prompt)).expect("a scripted prompt").clone());
        self.inner.plan = self.plan;
        self.inner.begin(prompt);
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.inner.extend(emitted);
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        self.inner.propose(out)
    }
    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        self.inner.propose_beside(mtp, out)
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.inner.observe(drafted, accepted, refused);
    }
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        self.inner.mtp_drafts(most)
    }
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        self.inner.mtp_on_demand(most)
    }
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.inner.observe_mtp(drafted, accepted, refused);
    }
}

fn by_prompt(truths: Vec<Vec<TokenId>>, plan: Plan) -> (HostDrafterFactory, Log) {
    let log = Log::default();
    let (truths, l) = (Arc::new(truths), log.clone());
    let f: HostDrafterFactory = Arc::new(move || {
        let inner = Directed { truth: Arc::default(), plan, at: 0, turns: [0; 3], log: l.clone() };
        Box::new(ByPrompt { truths: truths.clone(), plan, inner })
    });
    (f, log)
}

/// HD-6: two requests side by side share the program's scratch: drafts made on demand for one,
/// from what its step left there, are made before the other's step runs. Each emits what it emits
/// alone; and the prefix cache serves the next request from what they left.
#[test]
fn hd6_two_slots_and_the_prefix_cache() {
    let base = rig();
    let (pa, pb) = (long_prompt(&base, 90), base.prompt("a completely different second request about foxes"));
    let (ta, tb) = (emitted_tokens(&rig().run(fixed(&pa, 48))), emitted_tokens(&rig().run(fixed(&pb, 48))));
    let mut next = [pa.clone(), ta.clone()].concat();
    next.extend(long_prompt(&base, 20));
    let fresh = GenerateRequest { cache: CachePolicy::Bypass, ..fixed(&next, 30) };
    let tn = emitted_tokens(&rig().run(fresh));
    let truths = [(&pa, &ta), (&pb, &tb), (&next, &tn)].map(|(p, t)| [p.clone(), t.clone()].concat()).to_vec();
    let (host, log) = by_prompt(truths, PLANS[2]);
    let script = DraftScript::default();
    let pattern = [[Right, Right], [Right, Wrong], [Wrong, Wrong]];
    // Either request may take either slot.
    let on = Arc::new(AtomicBool::new(true));
    let r = both_rig(host, RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), after: Some(script.hook()), ..Default::default() });
    let ga = r.engine.submit(fixed(&pa, 48)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(fixed(&pb, 48)).unwrap();
    script.set_slot(0, pa.len(), &ta, &pattern);
    script.set_slot(1, pb.len(), &tb, &pattern);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    assert_eq!((emitted_tokens(&ea), emitted_tokens(&eb)), (ta, tb));
    assert!(on_demand(&log.lock().unwrap()).0 > 4 && r.engine.stats().max_active == 2);
    let ev = r.run(fixed(&next, 30));
    assert!(matches!(ev[0], Event::Started { cached_tokens, .. } if cached_tokens >= 128), "{:?}", ev[0]);
    assert_eq!(emitted_tokens(&ev), tn);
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
                let host = quoting(document(&want, 30, 10));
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

/// HD-9: a second verification that comes to another end than the first, whose tokens are
/// committed, is a device error: the request fails, no other token is emitted, the engine stops
/// serving.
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
    let (host, _) = directed([prompt.clone(), want.clone()].concat(), Plan { windows: &[(3, 3)], in_step: &[2], behind: &[0, 2] });
    let r = both_rig(host, RigOptions { after: Some(after), ..Default::default() });
    let ev = r.run(fixed(&prompt, 40));
    assert!(matches!(ev.last(), Some(Event::Failed(e)) if e.to_string().contains("differently")), "{:?}", ev.last());
    assert_eq!(emitted_tokens(&ev), want[..5], "the first token and the step before the one it was asked behind");
    assert_eq!(r.engine.health(), Health::Failed);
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
            let host = quoting(doc.clone());
            let r = match mtp {
                Some(m) => both_rig(host, RigOptions { after: Some(simulated(m, truth.clone())), ..Default::default() }),
                // The host's drafts alone.
                None => rig_with(RigOptions { window: Some(WindowLimits::for_k(7).unwrap()), host: Some(host), ..Default::default() }),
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
                assert_eq!([rep.mtp.drafted, rep.mtp.accepted], [tel.mtp_drafted(0) + tel.mtp_drafted(1), tel.mtp_accepted(0) + tel.mtp_accepted(1)], "{at}");
            }
        }
    }
    assert!(lookup > 100 && mtp_steps > 100 && behind > 20, "{lookup} lookup steps, {mtp_steps} MTP steps, {behind} programs behind one");
}

/// HD-12: host windows of two slots share their programs, and so does what makes up for the drafts
/// behind them: as many as the slot that asks for the most, for both. Each slot gets those its own
/// steps would have made (HD-2), and emits the tokens of K = 0.
#[test]
fn hd12_one_program_drafts_on_demand_for_all_its_slots() {
    let base = rig();
    let prompts = [long_prompt(&base, 45), base.prompt("a completely different second request about foxes")];
    let request = |i: usize| fixed(&prompts[i], 160);
    let want = [0, 1].map(|i| emitted_tokens(&base.run(request(i))));
    // The drafts of each request's own steps.
    let alone = [0, 1].map(|i| {
        let drafts = Drafts::default();
        let r = rig_with(RigOptions { default_k: 2, after: Some(recording(&drafts)), ..Default::default() });
        assert_eq!(emitted_tokens(&r.run(request(i))), want[i]);
        drafts
    });
    // Every step has host drafts, and none drafts for the next one.
    let plan = Plan { windows: &[(7, 7), (3, 1), (2, 2), (5, 0), (1, 0)], in_step: &[0], behind: &[2, 1, 0, 2] };
    let truths = [0, 1].map(|i| [prompts[i].clone(), want[i].clone()].concat()).to_vec();
    let ((host, log), behind, on) = (by_prompt(truths, plan), Drafts::default(), Arc::new(AtomicBool::new(true)));
    let o = RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), after: Some(recording(&behind)), ..Default::default() };
    let r = both_rig(host, o);
    let first = r.engine.submit(request(0)).unwrap();
    r.gate.wait_paused();
    let second = r.engine.submit(request(1)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    assert_eq!([first, second].map(|g| emitted_tokens(&g.collect_blocking())), want);
    let behind = behind.lock().unwrap();
    assert_eq!(behind.entries.len() as u64, r.engine.stats().mtp_on_demand);
    let shared = behind.entries.iter().filter(|&&n| n == 2).count();
    assert!(shared >= 20, "{shared} of {} programs drafted for both slots", behind.entries.len());
    // Fewer programs than requests to draft: a program answers both slots.
    assert!(on_demand(&log.lock().unwrap()).0 > behind.entries.len() as u64);
    for (slot, alone) in alone.iter().enumerate() {
        let alone = alone.lock().unwrap();
        let made: Vec<_> = behind.drafts.iter().filter(|(at, _)| at.0 as usize == slot).collect();
        let both: Vec<_> = made.iter().filter_map(|&(&(_, position, j), token)| Some((position, j, token, alone.drafts.get(&(0, position, j))?))).collect();
        assert!(both.len() >= 20 && both.len() * 10 >= made.len() * 8, "slot {slot}: {} of {} positions in both runs", both.len(), made.len());
        for (position, j, behind, own) in both {
            assert_eq!(behind, own, "slot {slot}: the draft of depth {j} behind position {position}");
        }
    }
}

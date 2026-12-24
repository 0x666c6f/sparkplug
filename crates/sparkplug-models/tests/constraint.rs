//! CO-1…CO-7: requests under a [`Constraint`] at seam S1, on the tiny fixture and the reference backend
//! (docs/ADRs/ADR-015-sampling-under-a-grammar.md). The rules are made up from the text itself
//! ([`Rules`]): after some texts everything may come, after others half of the tokens, a few, or one.
//!
//! The reference is the same request at K = 0 with the full head ([`plain`]), whose tokens CO-1 holds
//! against the definition.
mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::engine::{emitted_tokens, finish_reason, Constraint, Event, FinishReason, GenerateRequest, HeadConfig, Precapture};
use sparkplug_core::ids::TokenId;
use sparkplug_core::telemetry::HeadFallback;
use sparkplug_core::testing::AfterLaunch;
use sparkplug_core::SamplingParams;

const VOCAB: usize = 512;

/// What may come after a text follows from the text: from a hash of its last two tokens and its length.
#[derive(Debug, Clone)]
struct Rules {
    said: Vec<TokenId>,
    /// How many of eight texts have everything allowed behind them, half of the tokens, and one in
    /// thirty-two; one token alone is allowed behind the others.
    kinds: [u64; 3],
    /// Behind so many tokens nothing may come.
    ends_at: usize,
    /// The windows it was asked about: the drafts of each.
    asked: Arc<Mutex<Vec<usize>>>,
}

fn hash(x: u64) -> u64 {
    let x = (x ^ x >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ x >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ x >> 31
}

impl Rules {
    fn new(kinds: [u64; 3]) -> Rules {
        Rules { said: vec![], kinds, ends_at: usize::MAX, asked: Default::default() }
    }

    fn boxed(self) -> Option<Box<dyn Constraint>> {
        Some(Box::new(self))
    }

    /// Whether `token` may come after `text`.
    fn allows(&self, text: &[TokenId], token: TokenId) -> bool {
        // The fixture's EOS never comes: these texts are as long as the request lets them be.
        if text.len() >= self.ends_at || token == 2 {
            return false;
        }
        let last = text.iter().rev().take(2).fold(text.len() as u64, |h, t| hash(h << 16 ^ *t as u64));
        let [all, half, few] = self.kinds;
        match hash(last) % 8 {
            kind if kind < all => true,
            kind if kind < all + half => hash(last ^ token as u64) % 2 == 0,
            kind if kind < all + half + few => hash(last ^ token as u64) % 32 == 0,
            _ => 3 + hash(last ^ 1) % (VOCAB as u64 - 3) == token as u64,
        }
    }

    /// The one token that may come after `text`, if there is one alone.
    fn certain(&self, text: &[TokenId]) -> Option<TokenId> {
        let mut allowed = (0..VOCAB as TokenId).filter(|t| self.allows(text, *t));
        allowed.next().filter(|_| allowed.next().is_none())
    }
}

impl Constraint for Rules {
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
        assert_eq!(masks.len(), (drafts.len() + 1) * VOCAB / 64);
        self.asked.lock().unwrap().push(drafts.len());
        masks.fill(0);
        let mut text = self.said.clone();
        for (place, mask) in masks.chunks_exact_mut(VOCAB / 64).enumerate() {
            (0..VOCAB).filter(|t| self.allows(&text, *t as TokenId)).for_each(|t| mask[t / 64] |= 1 << (t % 64));
            text.extend(drafts.get(place));
        }
    }
    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
        let mut text = self.said.clone();
        let mut n = 0;
        while n < len && self.allows(&text, drafts[n]) {
            text.push(drafts[n]);
            n += 1;
        }
        while let Some(token) = self.certain(&text).filter(|_| n < drafts.len()) {
            drafts[n] = token;
            text.push(token);
            n += 1;
        }
        n
    }
    fn commit(&mut self, emitted: &[TokenId]) {
        for token in emitted {
            assert!(self.allows(&self.said, *token), "{token} after {:?}", self.said);
            self.said.push(*token);
        }
    }
    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

const MIXED: [u64; 3] = [3, 2, 1];

fn under(rules: Rules, q: GenerateRequest) -> GenerateRequest {
    GenerateRequest { constraint: rules.boxed(), ignore_eos: false, ..q }
}

/// The request without drafts of any kind.
fn plain(q: GenerateRequest) -> GenerateRequest {
    GenerateRequest { k: Some(0), ..q }
}

fn screen(on: bool) -> HeadConfig {
    HeadConfig { screen: on, ..Default::default() }
}

/// Ways to sample: K14's, and those of the host's sampler.
fn ways() -> Vec<(SamplingParams, Option<u8>)> {
    let greedy = SamplingParams::greedy();
    vec![
        (greedy.clone(), None),
        (SamplingParams { temperature: 0.8, min_p: 0.05, seed: 3, ..greedy.clone() }, None),
        (SamplingParams { temperature: 1.0, min_p: 0.02, top_p: 0.9, seed: 4, ..greedy.clone() }, None),
        (greedy.clone(), Some(2)),
        (SamplingParams { temperature: 1.3, top_k: 40, seed: 5, ..greedy.clone() }, None),
        (SamplingParams { temperature: 0.7, seed: 6, presence_penalty: 1.5, frequency_penalty: 0.5, repetition_penalty: 1.2, ..greedy }, None),
    ]
}

/// CO-1: a token its rules allow stays; one they do not is drawn again. With everything allowed a request
/// says what it says without rules. At temperature 0 every token is the best of those allowed: of the 20
/// best that come with it, the first that is, where that is one of them.
#[test]
fn co1_a_token_that_is_allowed_stays_and_another_is_the_best_allowed() {
    let r = rig();
    let prompt = long_prompt(&r, 40);
    for (sampling, logprobs) in ways() {
        let q = plain(GenerateRequest { sampling, logprobs, ..fixed(&prompt, 60) });
        assert_eq!(emitted_tokens(&r.run(under(Rules::new([8, 0, 0]), q.clone()))), emitted_tokens(&r.run(q)));
    }
    assert_eq!(r.engine.stats().redrawn, 0, "no token was refused");
    let rules = Rules::new(MIXED);
    let ev = r.run(under(rules.clone(), plain(GenerateRequest { logprobs: Some(20), ..fixed(&prompt, 200) })));
    assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
    let said = emitted_tokens(&ev);
    let best = ev.iter().filter_map(|e| if let Event::Tokens { logprobs, .. } = e { logprobs.clone() } else { None }).flatten();
    let (mut first, mut later) = (0, 0);
    for (i, l) in best.enumerate() {
        assert_eq!(l.token, said[i]);
        assert!(rules.allows(&said[..i], said[i]), "token {i}");
        // Two tokens as good as each other come in the order of their ids.
        if let Some(at) = l.top.iter().position(|(t, _)| rules.allows(&said[..i], *t)) {
            assert_eq!(l.top[at].0, said[i], "token {i}");
            (first, later) = (first + (at == 0) as usize, later + (at > 0) as usize);
        }
    }
    assert!(first >= 60 && later >= 20, "{first} tokens were the model's own choice, {later} another");
    assert_eq!(r.engine.stats().redrawn, 200 - first as u64);
}

/// CO-2: what a request says does not depend on K, on whose drafts its windows have and how many of them
/// hold, on the head, or on who samples. The rules allow every token of it, and are asked about the
/// windows that ran.
#[test]
fn co2_a_request_says_the_same_at_every_k() {
    let base = rig();
    let prompt = long_prompt(&base, 50);
    let mut redrawn = 0;
    for (i, (sampling, logprobs)) in ways().into_iter().enumerate() {
        let rules = Rules::new(MIXED);
        let q = GenerateRequest { sampling, logprobs, ..fixed(&prompt, 80) };
        let want = emitted_tokens(&base.run(plain(under(rules.clone(), q.clone()))));
        assert_eq!(want.len(), 80);
        assert!((0..80).all(|i| rules.allows(&want[..i], want[i])));
        assert_ne!(want, emitted_tokens(&base.run(q.clone())), "way {i}: the rules say something else than the model");
        // The K of the engine, and of the request: at 0 nothing is drafted, not even what is certain.
        // Wide enough for every token the request may draw, with more candidates in some rows than it keeps, or
        // in all.
        let (margin, cap) = if q.sampling.temperature == 0.0 { (2.0, 90) } else { (5.0, 200) };
        let overflows = HeadConfig { margin, cap, ..screen(true) };
        let audited = HeadConfig { audit_every: 3, ..screen(true) };
        let heads = [screen(true), screen(false), screen(true), screen(true), screen(false), overflows, audited];
        let ks = [(2, Some(0)), (0, None), (2, Some(1)), (2, None), (2, None), (2, None), (2, None)];
        for ((default_k, k), head) in ks.into_iter().zip(heads) {
            let script = DraftScript::default();
            script.set(prompt.len(), &want, &[vec![Right, Right], vec![Right, Wrong], vec![Natural, Natural], vec![Wrong, Right]]);
            let at = format!("way {i}, K = {default_k}, {k:?}, {head:?}");
            let cap_is_small = head.cap == cap;
            let r = rig_with(RigOptions { default_k, head, after: Some(script.hook()), ..Default::default() });
            let rules = Rules::new(MIXED);
            let asked = rules.asked.clone();
            let ev = r.run(GenerateRequest { k, ..under(rules, q.clone()) });
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            let (s, windows) = (r.engine.stats(), token_events(&ev));
            assert!(asked.lock().unwrap().len() <= windows.len(), "{at}: asked once for a step at most");
            assert_eq!(s.host_sampler_steps, r.engine.telemetry().sampler_steps(true), "{at}");
            let overflows = r.engine.telemetry().head_fallbacks(HeadFallback::Overflow) as usize;
            assert!(i > 0 || cap_is_small == (overflows > 5 && overflows + 5 < windows.len()), "{at}: {overflows} of {} steps overflowed", windows.len());
            assert!(s.redrawn >= 8, "{at}: {} tokens were drawn again", s.redrawn);
            assert_eq!(s.forced_drafted > 0, k != Some(0), "{at}");
            assert!(k == Some(0) || windows.len() <= 70, "{at}: {} steps", windows.len());
            redrawn += s.redrawn;
        }
    }
    assert!(redrawn > 600, "{redrawn}");
}

/// CO-3: text that is certain is drafted, whatever the model would have said, and its windows end where a
/// draft is refused as any window does.
#[test]
fn co3_certain_text_runs_as_drafts() {
    let r = rig();
    let q = fixed(&long_prompt(&r, 30), 60);
    // Everything is certain: a window's drafts always hold.
    let want = emitted_tokens(&r.run(plain(under(Rules::new([0; 3]), q.clone()))));
    let r = rig_with(RigOptions { default_k: 2, ..Default::default() });
    let ev = r.run(under(Rules::new([0; 3]), q));
    assert_eq!(emitted_tokens(&ev), want);
    let s = r.engine.stats();
    // The first token has a window of its own, and the last window is as long as what is left.
    let windows = token_events(&ev);
    assert!(windows[0] == 1 && windows[1..windows.len() - 1].iter().all(|n| *n == 3), "{windows:?}");
    assert_eq!(s.forced_drafted, s.forced_accepted);
    assert_eq!(s.forced_accepted, 60 - windows.len() as u64);
}

/// CO-4: requests with rules and without share their programs, and each says what it says alone.
#[test]
fn co4_requests_with_and_without_rules_share_a_program() {
    let base = rig();
    let requests: Vec<GenerateRequest> = (0..8)
        .map(|i| {
            let (sampling, logprobs) = ways()[i % 3].clone();
            let q = GenerateRequest { sampling, logprobs, ..fixed(&long_prompt(&base, 20 + 9 * i), 40 + i as u32) };
            if i % 3 == 2 {
                q
            } else {
                under(Rules::new([MIXED, [1, 4, 2], [0, 0, 7]][i % 3]), q)
            }
        })
        .collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(plain(q.clone())))).collect();
    for (k, screened) in [(0, false), (2, true), (2, false)] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 8, default_k: k, head: screen(screened), pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
        let running = start_together(&r, &on, &requests);
        for (i, (g, want)) in running.into_iter().zip(&want).enumerate() {
            assert_eq!(&emitted_tokens(&g.collect_blocking()), want, "request {i}, K = {k}, screen {screened}");
        }
        let s = r.engine.stats();
        assert!(s.graph_programs < s.steps && s.redrawn > 0, "{s:?}");
    }
}

/// CO-5: a request that may say nothing any more fails, with what it said before; its neighbours go on,
/// and the next request takes its slot.
#[test]
fn co5_nothing_to_say_ends_the_request_alone() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let q = fixed(&prompt, 40);
    let want = emitted_tokens(&base.run(q.clone()));
    let ruled = emitted_tokens(&base.run(plain(under(Rules::new(MIXED), q.clone()))));
    for (k, screened, logprobs) in [(0, false, None), (2, true, None), (2, false, None), (2, false, Some(1))] {
        for ends_at in [0, 1, 7, 20] {
            let on = Arc::new(AtomicBool::new(true));
            let r = rig_with(RigOptions { slots: 2, default_k: k, head: screen(screened), pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
            let records = r.engine.telemetry().attach_exporter(8).unwrap();
            let stuck = GenerateRequest { logprobs, ..under(Rules { ends_at, ..Rules::new(MIXED) }, q.clone()) };
            let at = format!("K = {k}, screen {screened}, logprobs {logprobs:?}, nothing after {ends_at} tokens");
            let mut running = start_together(&r, &on, &[stuck, q.clone()]).into_iter();
            let ev = running.next().unwrap().collect_blocking();
            assert!(matches!(ev.last(), Some(Event::Failed(e)) if e.to_string().contains("allows no token")), "{at}: {:?}", ev.last());
            assert_eq!(emitted_tokens(&ev), ruled[..ends_at], "{at}");
            assert_eq!(emitted_tokens(&running.next().unwrap().collect_blocking()), want, "{at}");
            assert_eq!(emitted_tokens(&r.run(under(Rules::new(MIXED), q.clone()))), ruled, "{at}: the next one");
            let s = r.engine.stats();
            assert_eq!((s.failed, s.completed, s.active), (1, 2, 0), "{at}");
            // No fault ended it, and the records say so.
            let mut ends: Vec<_> = records.try_iter().map(|r| r.finish).collect();
            ends.sort();
            assert_eq!(ends, ["length", "length", "rejected"], "{at}");
        }
    }
}

/// Everything is allowed until so many tokens were said, and then a stop token alone, behind which there
/// is nothing.
#[derive(Debug, Clone)]
struct Closes {
    left: usize,
    stop: TokenId,
}

impl Closes {
    fn after(&self, drafts: &[TokenId]) -> Option<usize> {
        let free = drafts.iter().take(self.left).all(|t| *t != self.stop);
        let ended = drafts.get(self.left);
        (free && drafts.len() <= self.left + 1 && ended.is_none_or(|t| *t == self.stop)).then(|| (self.left + 1).saturating_sub(drafts.len()))
    }
}

impl Constraint for Closes {
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
        for (place, mask) in masks.chunks_exact_mut(VOCAB / 64).enumerate() {
            mask.fill(0);
            match self.after(&drafts[..place]) {
                Some(0) | None => {}
                Some(1) => mask[self.stop as usize / 64] = 1 << (self.stop % 64),
                Some(_) => {
                    mask.fill(u64::MAX);
                    mask[self.stop as usize / 64] &= !(1 << (self.stop % 64));
                }
            }
        }
    }
    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
        let mut n = (0..=len).rev().find(|n| self.after(&drafts[..*n]).is_some()).unwrap();
        if self.after(&drafts[..n]) == Some(1) && n < drafts.len() {
            drafts[n] = self.stop;
            n += 1;
        }
        n
    }
    fn commit(&mut self, emitted: &[TokenId]) {
        let left = self.after(emitted).expect("allowed");
        self.left = left.saturating_sub(1);
    }
    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

/// CO-6: the stop token that a text ends with may be the last draft of a window; there is nothing behind
/// it to be allowed.
#[test]
fn co6_a_text_ends_with_a_stop_token_that_was_drafted() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let free = emitted_tokens(&base.run(fixed(&prompt, 40)));
    let stop = (0..VOCAB as TokenId).rev().find(|t| !free.contains(t)).unwrap();
    for (sampling, logprobs) in [(SamplingParams::greedy(), None), (SamplingParams::greedy(), Some(1))] {
        for (k, screened) in [(0, false), (1, true), (2, true), (2, false)] {
            let script = DraftScript::default();
            script.set(prompt.len(), &free, &[[Right, Right]]);
            let r = rig_with(RigOptions { default_k: k, head: screen(screened), after: Some(script.hook()), ..Default::default() });
            for left in [0, 1, 2, 3, 11, 12, 13] {
                let q = GenerateRequest {
                    sampling: sampling.clone(),
                    logprobs,
                    stop_token_ids: [stop].into_iter().collect(),
                    constraint: Some(Box::new(Closes { left, stop })),
                    ignore_eos: false,
                    ..fixed(&prompt, 40)
                };
                let ev = r.run(q);
                let at = format!("K = {k}, screen {screened}, {left} tokens before the end");
                assert_eq!(finish_reason(&ev), Some(FinishReason::Stop), "{at}: {:?}", ev.last());
                assert_eq!(emitted_tokens(&ev), [&free[..left], &[stop]].concat(), "{at}");
            }
            assert!(k == 0 || r.engine.stats().forced_accepted > 0);
        }
    }
}

/// CO-7: what may come is found out while the device computes: behind a launch, and before the engine waits
/// for it. That is in every step where the logits of the whole head come with it, whoever samples from them,
/// and behind the screen only where a token is refused, while the whole head follows.
#[test]
fn co7_masks_are_made_while_the_device_computes() {
    /// Rules that write down how often the engine has waited since it launched something.
    #[derive(Debug, Clone)]
    struct Timed {
        rules: Rules,
        waits: Arc<AtomicU64>,
        launched: Arc<AtomicU64>,
        since: Arc<Mutex<Vec<u64>>>,
    }
    impl Constraint for Timed {
        fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
            self.since.lock().unwrap().push(self.waits.load(SeqCst) - self.launched.load(SeqCst));
            self.rules.masks(drafts, masks);
        }
        fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
            self.rules.draft(drafts, len)
        }
        fn commit(&mut self, emitted: &[TokenId]) {
            self.rules.commit(emitted);
        }
        fn boxed(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
    }
    let prompts: Vec<_> = (0..4).map(|i| long_prompt(&rig(), 20 + 7 * i)).collect();
    let greedy = SamplingParams::greedy();
    let penalised = SamplingParams { repetition_penalty: 1.2, ..greedy.clone() };
    for (screened, sampling) in [(true, greedy.clone()), (false, greedy), (false, penalised)] {
        let at = format!("screen {screened}, {sampling:?}");
        let timed = Timed { rules: Rules::new(MIXED), waits: Arc::default(), launched: Arc::default(), since: Arc::default() };
        let (waits, launched) = (timed.waits.clone(), timed.launched.clone());
        let after: AfterLaunch = Box::new(move |_, _| launched.store(waits.load(SeqCst), SeqCst));
        let waits = Some(timed.waits.clone());
        // Launch by launch: of a graph that is replayed nobody hears.
        let (head, precapture) = (screen(screened), Precapture::None);
        let r = rig_with(RigOptions { slots: 4, default_k: 2, head, precapture, after: Some(after), waits, ..Default::default() });
        // Two under the rules, in programs with two that say what they like.
        let request = |(i, prompt): (usize, &Vec<TokenId>)| {
            let q = GenerateRequest { sampling: sampling.clone(), ..fixed(prompt, 60) };
            let constraint = (i % 2 == 0).then(|| timed.boxed());
            r.engine.submit(GenerateRequest { ignore_eos: constraint.is_none(), constraint, ..q }).unwrap()
        };
        let running: Vec<_> = prompts.iter().enumerate().map(request).collect();
        let events: Vec<_> = running.into_iter().map(|g| g.collect_blocking()).collect();
        assert!(events.iter().all(|ev| emitted_tokens(ev).len() == 60), "{at}");
        let (since, s) = (timed.since.lock().unwrap(), r.engine.stats());
        assert!(since.iter().all(|&n| n == 0), "{at}: {since:?}");
        let steps = events.iter().step_by(2).map(|ev| token_events(ev).len() as u64).sum::<u64>();
        // Those that did not end with the screen, or all.
        let asked = if screened { s.host_sampler_steps } else { steps };
        assert!(asked > 20 && since.len() as u64 == asked && asked <= steps, "{at}: asked {} times in {steps} steps, {asked} of them", since.len());
    }
}

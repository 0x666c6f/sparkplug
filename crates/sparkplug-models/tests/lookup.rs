//! H-1…H-13: host windows at seam S1 on the tiny fixture and the reference backend — windows of
//! `1 + K` rows whose drafts the host wrote (`HostDrafter`, docs/V2_SPEC_TREE.md §7.1), run with
//! no draft step, over state rings longer than version 1's.
//!
//! The reference for every test is the same request at K = 0 on version 1's windows: a host
//! drafter changes how many tokens a step commits, never which. The tiny fixture's random weights
//! seldom repeat themselves, so most tests draft from the tokens K = 0 emits ([`Scripted`]): right
//! drafts make windows commit several rows, wrong ones make the trunk run rows it then rolls
//! back. The lookup drafter itself runs as it would on an answer that quotes a document of the
//! prompt ([`Quoting`]).
mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use common::dense::same_bits;
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, HeadConfig, HostDraftConfig, HostDrafter, HostDrafterFactory,
};
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::telemetry::{Mode, SpanKind};
use sparkplug_core::{CachePolicy, SamplingParams, StatePool};
use sparkplug_spec::{LookupConfig, LookupDrafter};

/// One proposal of the script: `drafts` drafts (as many as the window has room for at most), of
/// which the first `right` are the tokens K = 0 emits there and the rest are not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    drafts: usize,
    right: usize,
}

const fn w(drafts: usize, right: usize) -> Window {
    Window { drafts, right }
}

const ALL_RIGHT: &[Window] = &[w(7, 7)];
const ALL_WRONG: &[Window] = &[w(7, 0)];
/// Every outcome of a window, of every length, and steps without a proposal.
const MIXED: &[Window] = &[w(7, 7), w(7, 3), w(5, 0), w(2, 2), w(1, 0), w(3, 1), w(0, 0), w(6, 5), w(4, 4), w(7, 6), w(1, 1), w(0, 0), w(0, 0), w(3, 3)];

/// What the drafters of a rig saw.
#[derive(Debug, Default)]
struct Log {
    built: usize,
    begun: usize,
    proposals: usize,
    drafted: usize,
    accepted: usize,
    refused: usize,
    /// The largest proposal the engine had room for.
    max_room: usize,
    /// A token the engine emitted that K = 0 does not: the parity is already broken.
    diverged: bool,
}

/// Drafts from the tokens a request emits at K = 0, by the windows of `pattern`, cycled.
struct Scripted {
    truth: Arc<Vec<TokenId>>,
    pattern: &'static [Window],
    seq: Vec<TokenId>,
    next: usize,
    log: Arc<Mutex<Log>>,
}

impl HostDrafter for Scripted {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.seq.clear();
        self.seq.extend_from_slice(prompt);
        self.next = 0;
        self.log.lock().unwrap().begun += 1;
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        let at = self.seq.len();
        self.seq.extend_from_slice(emitted);
        if self.truth.get(at..self.seq.len()) != Some(emitted) {
            self.log.lock().unwrap().diverged = true;
        }
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        let win = self.pattern[self.next % self.pattern.len()];
        self.next += 1;
        let at = self.seq.len();
        let n = win.drafts.min(out.len()).min(self.truth.len().saturating_sub(at));
        for (j, o) in out[..n].iter_mut().enumerate() {
            let t = self.truth[at + j];
            *o = if j < win.right { t } else { (t + 1) % 512 };
        }
        let mut log = self.log.lock().unwrap();
        log.proposals += 1;
        log.max_room = log.max_room.max(out.len());
        n
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        let mut log = self.log.lock().unwrap();
        log.drafted += drafted;
        log.accepted += accepted;
        log.refused += refused as usize;
    }
}

fn scripted(truth: Vec<TokenId>, pattern: &'static [Window]) -> (HostDrafterFactory, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let (truth, l) = (Arc::new(truth), log.clone());
    let f: HostDrafterFactory = Arc::new(move || {
        l.lock().unwrap().built += 1;
        Box::new(Scripted { truth: truth.clone(), pattern, seq: vec![], next: 0, log: l.clone() })
    });
    (f, log)
}

/// The lookup drafter on a request whose answer quotes a document the index has seen: `doc`,
/// indexed before the prompt — the answer K = 0 emits with one token in `every` changed.
struct Quoting {
    inner: LookupDrafter,
    doc: Arc<Vec<TokenId>>,
    log: Arc<Mutex<Log>>,
}

impl HostDrafter for Quoting {
    fn begin(&mut self, prompt: &[TokenId]) {
        HostDrafter::begin(&mut self.inner, &self.doc);
        HostDrafter::extend(&mut self.inner, prompt);
        self.log.lock().unwrap().begun += 1;
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        HostDrafter::extend(&mut self.inner, emitted);
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        self.log.lock().unwrap().proposals += 1;
        HostDrafter::propose(&mut self.inner, out)
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        HostDrafter::observe(&mut self.inner, drafted, accepted, refused);
        let mut log = self.log.lock().unwrap();
        log.drafted += drafted;
        log.accepted += accepted;
        log.refused += refused as usize;
    }
}

fn quoting(answer: &[TokenId], every: usize) -> (HostDrafterFactory, Arc<Mutex<Log>>) {
    let doc: Vec<TokenId> = answer.iter().enumerate().map(|(i, &t)| if i % every == every - 1 { (t + 1) % 512 } else { t }).collect();
    let log = Arc::new(Mutex::new(Log::default()));
    let (doc, l) = (Arc::new(doc), log.clone());
    let proto = LookupDrafter::new(LookupConfig { capacity: 1 << 12, ..Default::default() }, 7).unwrap();
    let f: HostDrafterFactory = Arc::new(move || {
        l.lock().unwrap().built += 1;
        Box::new(Quoting { inner: proto.clone(), doc: doc.clone(), log: l.clone() })
    });
    (f, log)
}

fn k0() -> Rig {
    rig()
}

/// A rig with windows of up to `max_k` drafts over `ring` ring entries and the host drafter `host`.
fn host_rig(max_k: u8, ring: u8, host: HostDrafterFactory, o: RigOptions) -> Rig {
    let window = WindowLimits::with_ring(max_k, ring).unwrap();
    rig_with(RigOptions { window, host: Some(host), ..o })
}

/// The steps a finished event list took: one `Tokens` event per program, the first token included.
fn token_events(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

fn mode_of(ev: &[Event]) -> Mode {
    match ev.last() {
        Some(Event::Finished { timings, .. }) => timings.mode,
        other => panic!("{other:?}"),
    }
}

/// H-1: windows of every length up to 7 drafts, over the shortest ring they need, a longer one
/// and a ring of 16, emit the tokens of K = 0 whatever the drafts are, and commit what
/// verification says: all rows of an accepted window, the input row alone after a wrong draft.
#[test]
fn h1_host_windows_of_every_length_emit_the_tokens_of_k0() {
    let base = k0();
    let prompt = long_prompt(&base, 21);
    let want = emitted_tokens(&base.run(fixed(&prompt, 40)));
    let truth = [prompt.clone(), want.clone()].concat();
    for (max_k, ring) in [(1, 4), (2, 4), (3, 5), (5, 8), (7, 9), (7, 16)] {
        for pattern in [ALL_RIGHT, ALL_WRONG, MIXED] {
            let (host, log) = scripted(truth.clone(), pattern);
            let r = host_rig(max_k, ring, host, RigOptions::default());
            assert_eq!(r.engine.info().max_host_k, max_k);
            let ev = r.run(fixed(&prompt, 40));
            let at = format!("K ≤ {max_k} over {ring} entries, {pattern:?}");
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            assert_eq!(r.pool.history(0), truth[..truth.len() - 1], "{at}: the slot holds what K = 0 leaves");
            assert_eq!(mode_of(&ev), Mode::Speculative);
            let (log, s) = (log.lock().unwrap(), r.engine.stats());
            assert!(!log.diverged && log.max_room <= max_k as usize, "{at}: {log:?}");
            assert_eq!((s.host_drafted as usize, s.host_accepted as usize), (log.drafted, log.accepted), "{at}");
            let steps = token_events(&ev);
            if pattern == ALL_RIGHT {
                // The first token, then windows of 1 + K rows that commit every row, as long as
                // the budget leaves room for them.
                let per = 1 + max_k as usize;
                assert_eq!(steps[1..1 + 39 / per], vec![per; 39 / per], "{at}: {steps:?}");
                assert_eq!((log.accepted, log.refused), (log.drafted, 0), "{at}");
            }
            if pattern == ALL_WRONG {
                assert_eq!(steps, vec![1; 40], "{at}");
                assert_eq!(log.accepted, 0);
                assert!(log.refused >= 38, "{at}: every window but the last refused its first draft");
            }
            if pattern == MIXED {
                assert!(log.accepted > 0 && log.refused > 0, "{at}: {log:?}");
            }
        }
    }
}

/// H-2: the lookup drafter, on answers that quote a document of the prompt with one token in
/// nine changed, emits the tokens of K = 0 for both recipes — accepting long chains and
/// refusing the drafts the changes make wrong — and with nothing to quote it still does.
#[test]
fn h2_the_lookup_drafter_emits_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        for len in [9, 70, 130] {
            let prompt = long_prompt(&base, len);
            let want = base.greedy(&prompt, 60);
            let (host, log) = quoting(&want, 9);
            let r = host_rig(7, 9, host, RigOptions { recipe, ..Default::default() });
            let ev = r.run(GenerateRequest::greedy(prompt.clone(), 60));
            assert_eq!(emitted_tokens(&ev), want, "recipe {recipe:?}, prompt of {len}");
            let log = log.lock().unwrap();
            assert!(log.accepted > 25 && log.refused > 3, "recipe {recipe:?}, prompt of {len}: {log:?}");
            assert!(token_events(&ev).iter().any(|&n| n >= 5), "windows that commit several rows");
            // The same drafter with no document: its own output is all it can match.
            let proto = LookupDrafter::new(LookupConfig { capacity: 1 << 12, ..Default::default() }, 7).unwrap();
            let r = host_rig(7, 9, sparkplug_spec::engine::factory(proto), RigOptions { recipe, ..Default::default() });
            assert_eq!(r.greedy(&prompt, 60), want, "recipe {recipe:?}, prompt of {len}, no document");
        }
    }
}

/// What a finished request left in slot 0: the trunk's KV rows and indexer keys of the committed
/// positions, and the GDP state the next step would start from.
struct SlotState {
    context_len: Position,
    trunk: (Vec<u8>, Vec<u8>),
    gdp: Vec<f32>,
}

fn slot_state(r: &Rig, script: &DraftScript) -> SlotState {
    let (ctl, view) = (r.ctl(script), r.slot_view(script));
    SlotState { context_len: ctl.context_len, trunk: r.kv(&view, 0, ctl.context_len), gdp: r.gdp_state(&view, &ctl) }
}

fn checkpoint_bytes(r: &Rig, at: Position) -> Vec<u8> {
    let (_, _, dev) = *r.pool.checkpoints(0).iter().find(|c| c.0 == at).unwrap_or_else(|| panic!("no checkpoint at {at}"));
    r.backend.read_bytes(dev, r.recurrent_bytes as usize)
}

/// H-3 (rollback, I6): after windows of up to 8 rows were rolled back again and again, over a
/// ring of 9 or 16 entries, the committed KV rows, indexer keys and GDP state are byte for byte
/// those K = 0 leaves over version 1's ring of 4, and so is the checkpoint of a window that
/// crossed the grid, whichever of its rows ended at the grid position.
#[test]
fn h3_rolled_back_host_rows_leave_no_trace() {
    let base = k0();
    for len in [100, 103, 125] {
        let prompt = long_prompt(&base, len);
        let want = base.greedy(&prompt, 45);
        let truth = [prompt.clone(), want.clone()].concat();
        let state = |max_k: u8, ring: u8, pattern: &'static [Window]| {
            let script = DraftScript::default();
            let (host, log) = scripted(truth.clone(), pattern);
            let r = host_rig(max_k, ring, host, RigOptions { after: Some(script.hook()), ..Default::default() });
            assert_eq!(r.greedy(&prompt, 45), want, "prompt of {len}, {pattern:?}");
            assert!(log.lock().unwrap().drafted > 0);
            (slot_state(&r, &script), checkpoint_bytes(&r, 128))
        };
        let plain = {
            let script = DraftScript::default();
            let r = rig_with(RigOptions { after: Some(script.hook()), ..Default::default() });
            assert_eq!(r.greedy(&prompt, 45), want);
            (slot_state(&r, &script), checkpoint_bytes(&r, 128))
        };
        assert_eq!(plain.0.context_len, (prompt.len() + want.len() - 1) as Position);
        for (max_k, ring, pattern) in [(7, 9, ALL_RIGHT), (7, 9, ALL_WRONG), (7, 9, MIXED), (7, 16, MIXED), (3, 5, MIXED)] {
            let (got, grid) = state(max_k, ring, pattern);
            let at = format!("prompt of {len}, K ≤ {max_k} over {ring} entries, {pattern:?}");
            assert_eq!(got.context_len, plain.0.context_len, "{at}");
            assert!(got.trunk == plain.0.trunk, "{at}: trunk KV rows and indexer keys");
            assert!(same_bits(&got.gdp, &plain.0.gdp), "{at}: GDP state");
            assert!(grid == plain.1, "{at}: the checkpoint at 128");
        }
        assert!(plain.0.trunk.0.iter().any(|&b| b != 0) && plain.0.gdp.iter().any(|&x| x != 0.0));
    }
}

/// H-4: host windows and the MTP drafter compose. A request that drafts with both runs host
/// windows with the drafter program `Track` and MTP windows in between; it emits the tokens of
/// K = 0, and the MTP block's KV rows are those one prefill of the conversation writes — what
/// the drafter needs to draft again after any number of host windows.
#[test]
fn h4_host_windows_keep_the_mtp_blocks_rows() {
    let base = k0();
    let prompt = long_prompt(&base, 60);
    let want = base.greedy(&prompt, 50);
    let truth = [prompt.clone(), want.clone()].concat();
    let script = DraftScript::default();
    let (host, log) = scripted(truth.clone(), MIXED);
    let r = host_rig(7, 9, host, RigOptions { default_k: 2, after: Some(script.hook()), ..Default::default() });
    let info = r.engine.info();
    assert_eq!((info.max_k, info.max_host_k), (7, 7), "the ring bounds the drafts of both; the MTP drafter makes the default K, two");
    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 50));
    assert_eq!(emitted_tokens(&ev), want);
    let tel = r.engine.telemetry();
    assert!(tel.mtp_drafted(0) > 0, "MTP windows ran between the host's");
    assert!(log.lock().unwrap().accepted > 0);
    let (ctl, view) = (r.ctl(&script), r.slot_view(&script));
    let n = ctl.context_len;
    assert_eq!(n as usize, truth.len() - 1);
    let (p, pscript) = scripted_rig(2, RigOptions::default());
    p.greedy(&truth, 1);
    let pview = p.slot_view(&pscript);
    assert!(r.kv(&view, 1, n) == p.kv(&pview, 1, n), "the MTP block's rows of positions [0, {n})");
    assert!(r.kv(&view, 0, n) == p.kv(&pview, 0, n), "the trunk's rows of positions [0, {n})");
}

/// H-5 (I8, position-keyed randomness): with a seed, the token sampled at a position does not
/// depend on which row of which host window computed it — K14 sampling in the program, and the
/// host sampler (logprobs) from the logits of the window, with the same logprobs as K = 0.
#[test]
fn h5_seeded_sampling_is_the_same_in_host_windows() {
    let base = k0();
    let prompt = long_prompt(&base, 40);
    for (temperature, top_p, top_k, logprobs) in [(0.7, 1.0, 0, None), (1.0, 0.9, 0, None), (1.3, 1.0, 20, None), (0.8, 0.95, 0, Some(3))] {
        let request =
            |seed| GenerateRequest { sampling: SamplingParams { temperature, top_p, top_k, seed, ..SamplingParams::greedy() }, logprobs, ..fixed(&prompt, 25) };
        let plain = k0().run(request(11));
        let want = emitted_tokens(&plain);
        assert_ne!(want, emitted_tokens(&k0().run(request(12))), "the seed matters");
        let truth = [prompt.clone(), want.clone()].concat();
        for pattern in [ALL_RIGHT, MIXED, ALL_WRONG] {
            let (host, log) = scripted(truth.clone(), pattern);
            let r = host_rig(7, 9, host, RigOptions::default());
            let ev = r.run(request(11));
            let at = format!("T = {temperature}, logprobs {logprobs:?}, {pattern:?}");
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert!(log.lock().unwrap().drafted > 0, "{at}");
            if logprobs.is_some() {
                let lp = |ev: &[Event]| {
                    ev.iter().filter_map(|e| if let Event::Tokens { logprobs, .. } = e { logprobs.clone() } else { None }).flatten().collect::<Vec<_>>()
                };
                assert_eq!(lp(&ev), lp(&plain), "{at}: logprobs");
                assert!(r.engine.stats().host_sampler_steps > 0);
            }
        }
    }
}

/// H-6: a stop token ends the request at the row that samples it — the rows after it are not
/// emitted even when their drafts were right — and the slot holds what K = 0 leaves.
#[test]
fn h6_a_stop_token_inside_a_host_window_ends_it_there() {
    let base = k0();
    let prompt = long_prompt(&base, 33);
    let truth = base.greedy(&prompt, 30);
    for at in [1, 2, 4, 6, 7, 8, 11] {
        let stop = truth[at];
        let first = truth.iter().position(|&t| t == stop).unwrap();
        let request = || GenerateRequest { stop_token_ids: [stop].into_iter().collect(), ..GenerateRequest::greedy(prompt.clone(), 30) };
        let plain = k0();
        let want = plain.run(request());
        assert_eq!(emitted_tokens(&want), truth[..=first]);
        for pattern in [ALL_RIGHT, MIXED] {
            let (host, _) = scripted([prompt.clone(), truth.clone()].concat(), pattern);
            let r = host_rig(7, 9, host, RigOptions::default());
            let ev = r.run(request());
            assert_eq!(emitted_tokens(&ev), truth[..=first], "stop at token {at}, {pattern:?}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Stop));
            assert_eq!(r.pool.history(0), plain.pool.history(0), "the stop token is emitted, not fed");
        }
    }
}

/// H-7: a request never emits more than `max_new_tokens`, and no window writes past the slot's
/// capacity: both bound every window, and the request ends as it does at K = 0.
#[test]
fn h7_the_budget_and_the_capacity_bound_every_host_window() {
    let base = k0();
    let prompt = long_prompt(&base, 30);
    let truth = base.greedy(&prompt, 30);
    for budget in [1, 2, 3, 7, 8, 9, 15, 16] {
        let (host, log) = scripted([prompt.clone(), truth.clone()].concat(), ALL_RIGHT);
        let r = host_rig(7, 9, host, RigOptions::default());
        let ev = r.run(fixed(&prompt, budget));
        assert_eq!(emitted_tokens(&ev), truth[..budget as usize], "budget {budget}");
        assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
        assert_eq!(log.lock().unwrap().accepted, budget as usize - token_events(&ev).len(), "budget {budget}: every draft accepted");
    }
    // A slot of 256 positions: the last windows shrink to what is left of it.
    let small = rig_with(RigOptions { max_context: 256, ..Default::default() });
    let prompt = long_prompt(&small, 200);
    let want = emitted_tokens(&small.run(fixed(&prompt, 200)));
    assert_eq!(want.len(), 57, "K = 0 ends at the capacity: the first token and 56 steps");
    for pattern in [ALL_RIGHT, MIXED] {
        let (host, log) = scripted([prompt.clone(), want.clone()].concat(), pattern);
        let r = host_rig(7, 9, host, RigOptions { max_context: 256, ..Default::default() });
        let ev = r.run(fixed(&prompt, 200));
        assert_eq!(emitted_tokens(&ev), want, "{pattern:?}");
        assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
        assert!(log.lock().unwrap().accepted > 0);
        assert_eq!(r.pool.history(0), small.pool.history(0), "{pattern:?}");
        assert_eq!(r.pool.history(0).len(), 256);
    }
}

/// H-8: under the Q2 screen, host windows of up to 8 rows emit the tokens of the full head at
/// K = 0: the screen's candidates are exact for every row of a window.
#[test]
fn h8_host_windows_under_the_q2_screen() {
    let base = k0();
    let prompt = long_prompt(&base, 50);
    let want = base.greedy(&prompt, 40);
    let screen = HeadConfig { screen: true, ..Default::default() };
    for pattern in [ALL_RIGHT, MIXED] {
        let (host, log) = scripted([prompt.clone(), want.clone()].concat(), pattern);
        let r = host_rig(7, 9, host, RigOptions { head: screen.clone(), ..Default::default() });
        assert_eq!(r.greedy(&prompt, 40), want, "{pattern:?}");
        assert!(log.lock().unwrap().drafted > 0);
        assert!(r.engine.telemetry().head_steps(true) > 0, "the screen served the steps");
    }
}

/// H-9: two requests decode side by side in two slots of one program, and each has windows as long
/// as it has alone: a window's 8 rows are its own (the rows of a whole program: W-6). Each request
/// emits what it emits alone at K = 0.
#[test]
fn h9_two_slots_of_a_program_have_windows_of_their_own() {
    let base = k0();
    let (pa, pb) = (long_prompt(&base, 90), base.prompt("a completely different second request about foxes"));
    let (ta, tb) = (emitted_tokens(&k0().run(fixed(&pa, 28))), emitted_tokens(&k0().run(fixed(&pb, 28))));
    // One script per slot: the drafter lent to a request drafts from its truth.
    let log = Arc::new(Mutex::new(Log::default()));
    let truths = Arc::new([[pa.clone(), ta.clone()].concat(), [pb.clone(), tb.clone()].concat()]);
    let l = log.clone();
    let host: HostDrafterFactory = Arc::new(move || Box::new(ByPrompt { truths: truths.clone(), inner: None, log: l.clone() }));
    let on = Arc::new(AtomicBool::new(true));
    let r = host_rig(7, 9, host, RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let ga = r.engine.submit(fixed(&pa, 28)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(fixed(&pb, 28)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    assert_eq!(emitted_tokens(&ea), ta);
    assert_eq!(emitted_tokens(&eb), tb);
    let log = log.lock().unwrap();
    assert!(!log.diverged && log.accepted > 0);
    assert_eq!(log.max_room, 7);
    for ev in [&ea, &eb] {
        assert_eq!(token_events(ev), [1, 8, 8, 8, 3], "the first token, then full windows and what the budget leaves");
    }
    // From the second request's first window to the first one's last, they shared their programs.
    let mut spans = vec![];
    r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
    assert_eq!(spans.iter().filter(|s| s.kind == SpanKind::BatchStep && s.args[1] == 2).count(), 3);
    assert_eq!((r.pool.history(0), r.pool.history(1)), ([pa, ta[..27].to_vec()].concat(), [pb, tb[..27].to_vec()].concat()));
}

/// The scripted drafter of the request whose prompt starts its truth.
struct ByPrompt {
    truths: Arc<[Vec<TokenId>; 2]>,
    inner: Option<Scripted>,
    log: Arc<Mutex<Log>>,
}

impl HostDrafter for ByPrompt {
    fn begin(&mut self, prompt: &[TokenId]) {
        let truth = self.truths.iter().find(|t| t.starts_with(prompt)).expect("a scripted prompt").clone();
        let mut s = Scripted { truth: Arc::new(truth), pattern: ALL_RIGHT, seq: vec![], next: 0, log: self.log.clone() };
        s.begin(prompt);
        self.inner = Some(s);
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.inner.as_mut().unwrap().extend(emitted);
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        self.inner.as_mut().unwrap().propose(out)
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.inner.as_mut().unwrap().observe(drafted, accepted, refused);
    }
}

/// H-10: the prefix cache serves a request with host windows, and what host windows left in a
/// slot serves the next request: both emit what a fresh K = 0 engine emits.
#[test]
fn h10_host_windows_and_the_prefix_cache_compose() {
    let base = k0();
    let prompt = long_prompt(&base, 150);
    let truth = base.greedy(&prompt, 20);
    let mut next = prompt.clone();
    next.extend_from_slice(&truth);
    next.extend(long_prompt(&base, 30));
    let mut fresh = GenerateRequest::greedy(next.clone(), 15);
    fresh.cache = CachePolicy::Bypass;
    let want = emitted_tokens(&k0().run(fresh));
    let truths = Arc::new([[prompt.clone(), truth.clone()].concat(), [next.clone(), want.clone()].concat()]);
    let log = Arc::new(Mutex::new(Log::default()));
    let l = log.clone();
    let host: HostDrafterFactory = Arc::new(move || Box::new(ByPrompt { truths: truths.clone(), inner: None, log: l.clone() }));
    let r = host_rig(7, 9, host, RigOptions { max_prefill_rows: 64, ..Default::default() });
    assert_eq!(r.greedy(&prompt, 20), truth);
    // The same prompt again: restored at its last token, drafting from the second step on.
    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 20));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 149, .. }), "{:?}", ev[0]);
    assert_eq!(emitted_tokens(&ev), truth);
    // The next turn, the conversation so far and more text, goes on from there too.
    let ev = r.run(GenerateRequest::greedy(next, 15));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 149, .. }), "{:?}", ev[0]);
    assert_eq!(emitted_tokens(&ev), want);
    let log = log.lock().unwrap();
    assert!(!log.diverged && log.accepted > 20, "{log:?}");
}

/// H-11: the engine builds one host drafter per request it can hold active, at start-up, and lends
/// them out: requests one after the other reuse them, each from its own prompt.
#[test]
fn h11_one_host_drafter_per_active_request() {
    let base = k0();
    let prompt = long_prompt(&base, 12);
    let want = base.greedy(&prompt, 12);
    let (host, log) = scripted([prompt.clone(), want.clone()].concat(), MIXED);
    let r = host_rig(7, 9, host, RigOptions { slots: 3, ..Default::default() });
    assert_eq!(log.lock().unwrap().built, 3, "built at start-up");
    for _ in 0..5 {
        assert_eq!(r.greedy(&prompt, 12), want);
    }
    let log = log.lock().unwrap();
    assert_eq!((log.built, log.begun), (3, 5));
    assert!(!log.diverged);
}

/// H-12: a request at K = 0 runs no host window and is measured as `lossless_k0`; a request that
/// names a K runs windows of at most that many host drafts.
#[test]
fn h12_the_request_bounds_its_host_windows() {
    let base = k0();
    let prompt = long_prompt(&base, 25);
    let want = base.greedy(&prompt, 30);
    let (host, log) = scripted([prompt.clone(), want.clone()].concat(), ALL_RIGHT);
    let r = host_rig(7, 9, host, RigOptions::default());
    let ev = r.run(GenerateRequest { k: Some(0), ..GenerateRequest::greedy(prompt.clone(), 30) });
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(mode_of(&ev), Mode::LosslessK0);
    assert_eq!((r.engine.stats().host_draft_steps, log.lock().unwrap().begun), (0, 0), "no drafter was lent");
    let ev = r.run(GenerateRequest { k: Some(3), ..GenerateRequest::greedy(prompt.clone(), 30) });
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(token_events(&ev)[1..8], [4; 7]);
    assert_eq!(log.lock().unwrap().max_room, 3);
    // The engine's bound: windows of at most `host_drafts.max_k` drafts.
    let (host, log) = scripted([prompt.clone(), want.clone()].concat(), ALL_RIGHT);
    let r = host_rig(7, 9, host, RigOptions { host_drafts: HostDraftConfig { max_k: 5 }, ..Default::default() });
    assert_eq!(r.engine.info().max_host_k, 5);
    assert_eq!(r.greedy(&prompt, 30), want);
    assert_eq!(log.lock().unwrap().max_room, 5);
}

/// H-13: the architecture's windows bound the host's — version 1's window of 3 rows for an engine
/// that kept the artifact's ring — and a drafter that never proposes leaves every step at row 0.
#[test]
fn h13_the_architecture_bounds_the_host_windows() {
    let base = k0();
    let prompt = long_prompt(&base, 25);
    let want = emitted_tokens(&base.run(fixed(&prompt, 30)));
    let (host, log) = scripted([prompt.clone(), want.clone()].concat(), ALL_RIGHT);
    let r = rig_with(RigOptions { host: Some(host), ..Default::default() });
    assert_eq!(r.engine.info().max_host_k, 2, "version 1's windows: two drafts");
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 30))), want);
    assert_eq!(log.lock().unwrap().max_room, 2);
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let never: HostDrafterFactory = Arc::new(move || Box::new(Never(c.clone())));
    let r = host_rig(7, 9, never, RigOptions::default());
    let ev = r.run(fixed(&prompt, 30));
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(token_events(&ev), vec![1; 30]);
    assert_eq!(calls.load(Ordering::SeqCst), 28, "asked before every step with room for a draft: all but the last");
    assert_eq!(mode_of(&ev), Mode::LosslessK0, "no step ran a draft");
}

struct Never(Arc<AtomicUsize>);

impl HostDrafter for Never {
    fn begin(&mut self, _: &[TokenId]) {}
    fn extend(&mut self, _: &[TokenId]) {}
    fn propose(&mut self, _: &mut [TokenId]) -> usize {
        self.0.fetch_add(1, Ordering::SeqCst);
        0
    }
    fn observe(&mut self, _: usize, _: usize, _: bool) {
        panic!("nothing was proposed");
    }
}

//! B-1…B-17: multi-slot continuous batching at seam S1 (ADR-003 revised): up to
//! `min(max_concurrency, slots)` requests between `Admitted` and `Finalizing`, each in its own
//! slot with its own GDP ring, decoding side by side in shared step programs, with outputs
//! identical to isolated runs.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::{ArchSpec, BoundArch, Limits, ModelArch, ScratchMap, ScratchPlan, StateGeometry, TensorReq};
use sparkplug_core::backend::{KernelCall, SpkStepCtl};
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, HeadConfig, KPolicy, RequestState as S, TokenLogprobs,
    Usage,
};
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::telemetry::{HeadFallback, Mode, SpanKind};
use sparkplug_core::{CachePolicy, Engine, SamplingParams, StatePool, WeightStore};

fn cached(ev: &[Event]) -> u32 {
    match ev[0] {
        Event::Started { cached_tokens, .. } => cached_tokens,
        ref e => panic!("{e:?}"),
    }
}

/// B-1: two requests decode at the same time in two slots; each emits exactly what it emits alone.
#[test]
fn b1_two_requests_interleave_and_match_isolated_runs() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let pa = long_prompt(&r, 90);
    let pb = r.prompt("a completely different second request about foxes");
    let ga = r.engine.submit(GenerateRequest::greedy(pa.clone(), 24)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(pb.clone(), 24)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    let fresh = rig();
    assert_eq!(emitted_tokens(&ea), fresh.greedy(&pa, 24));
    assert_eq!(emitted_tokens(&eb), fresh.greedy(&pb, 24));
    let st = r.engine.stats();
    assert_eq!((st.max_active, st.completed), (2, 2));
    // Both slots hold their own conversation.
    let h: Vec<Vec<u32>> = (0..2).map(|s| r.pool.history(s)).collect();
    assert!(h.iter().any(|x| x.starts_with(&pa)) && h.iter().any(|x| x.starts_with(&pb)), "{h:?}");
}

/// B-2: admission is bounded by the free slots; the excess waits in the FIFO queue.
#[test]
fn b2_requests_beyond_the_slots_wait_queued() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let ga = r.engine.submit(GenerateRequest::greedy(r.prompt("first"), 30)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(r.prompt("second"), 30)).unwrap();
    let gc = r.engine.submit(GenerateRequest::greedy(r.prompt("third"), 30)).unwrap();
    // Let a few steps run so the engine has admitted everything it can.
    for _ in 0..6 {
        r.gate.release();
        r.gate.wait_paused();
    }
    assert_eq!(r.engine.request_log(gb.id).last(), Some(&S::Decoding));
    assert_eq!(r.engine.request_log(gc.id), vec![S::Queued]);
    assert_eq!([ga.id, gb.id, gc.id].map(|id| r.engine.is_queued(id)), [false, false, true]);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for g in [ga, gb, gc] {
        assert_eq!(finish_reason(&g.collect_blocking()), Some(FinishReason::Length));
    }
    assert_eq!(r.engine.stats().max_active, 2);
}

/// B-3: `max_concurrency = 1` is the strict FIFO of the original ADR-003, whatever the slot count.
#[test]
fn b3_max_concurrency_one_runs_one_request_at_a_time() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 4, max_concurrency: Some(1), pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let ga = r.engine.submit(GenerateRequest::greedy(r.prompt("first"), 8)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(r.prompt("second"), 8)).unwrap();
    r.gate.release();
    r.gate.wait_paused();
    assert_eq!(r.engine.request_log(gb.id), vec![S::Queued]);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let _ = (ga.collect_blocking(), gb.collect_blocking());
    assert_eq!(r.engine.stats().max_active, 1);
}

/// B-4: a checkpointed prefix held by a slot that is busy is shared by forking it into a free slot
/// (KV rows copied, GDP checkpoint restored), and the fork generates what an uncached run generates.
#[test]
fn b4_a_busy_slots_prefix_is_shared_by_fork() {
    let on = Arc::new(AtomicBool::new(false));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let base = long_prompt(&r, 140);
    r.greedy(&base, 4);
    // B continues the cached conversation in place and is held in decode.
    let mut pb = base.clone();
    pb.extend(r.prompt("continuation for b"));
    on.store(true, Ordering::SeqCst);
    let gb = r.engine.submit(GenerateRequest::greedy(pb.clone(), 20)).unwrap();
    r.gate.wait_paused();
    // C shares the same prefix while B's slot is leased: it must fork.
    let mut pc = base.clone();
    pc.extend(r.prompt("and a different one for c"));
    let gc = r.engine.submit(GenerateRequest::greedy(pc.clone(), 6)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (eb, ec) = (gb.collect_blocking(), gc.collect_blocking());
    assert_eq!(cached(&eb), 139);
    assert_eq!(cached(&ec), 139, "the fork restores the shared prefix from the checkpoint at the first prompt's end");
    let fresh = rig();
    assert_eq!(emitted_tokens(&eb), fresh.greedy(&pb, 20));
    assert_eq!(emitted_tokens(&ec), fresh.greedy(&pc, 6));
    assert_eq!(r.pool.stats().forks, 1);
}

/// B-5: the step control block names the slot it drives (`slot_id`, `slot_of_row`): never an implicit 0.
#[test]
fn b5_the_control_block_carries_the_slot_id() {
    let ctl_at = Arc::new(Mutex::new(0u64));
    let c2 = ctl_at.clone();
    let watch = Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::SampleVerify(a) = c {
            *c2.lock().unwrap() = a.ctl;
        }
        false
    });
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(watch), ..Default::default() });
    r.greedy(&r.prompt("one conversation"), 3);
    let mut req = GenerateRequest::greedy(r.prompt("another conversation entirely"), 3);
    req.cache = CachePolicy::Bypass;
    r.run(req);
    let ctl = SpkStepCtl::from_bytes(&r.backend.read_bytes(*ctl_at.lock().unwrap(), SpkStepCtl::BYTES));
    assert_eq!(ctl.slot_id, 1);
    assert_eq!(ctl.slot_of_row[0], 1);
    assert_eq!(ctl.batch, 0, "a single decoding slot runs the B = 1 fast path");
}

/// B-6: telemetry records the batch size of every step and keeps M0's K = 0 steps tagged lossless.
#[test]
fn b6_batch_sizes_and_the_mode_are_recorded() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let ga = r.engine.submit(GenerateRequest::greedy(r.prompt("first request"), 12)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(r.prompt("second request"), 12)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for g in [ga, gb] {
        let ev = g.collect_blocking();
        match ev.last() {
            Some(Event::Finished { timings, .. }) => {
                assert_eq!(timings.mode, Mode::LosslessK0);
                assert_eq!(timings.max_batch, 2);
            }
            e => panic!("{e:?}"),
        }
    }
    let t = r.engine.telemetry();
    let b = t.batch_size.snapshot();
    assert!(b.count > 0 && b.max == 2, "{b:?}");
    assert_eq!(t.requests_by_mode(Mode::LosslessK0), 2);
}

/// Eight requests that differ in what a step could confuse: the prompt and its length, the
/// budget, the sampling parameters, and who samples (`logprobs` put a request on the host).
fn mixed(r: &Rig) -> Vec<GenerateRequest> {
    let warm = |seed| SamplingParams { temperature: 0.8, min_p: 0.05, seed, ..SamplingParams::greedy() };
    vec![
        fixed(&long_prompt(r, 90), 40),
        fixed(&r.prompt("a completely different second request about foxes"), 47),
        GenerateRequest { sampling: warm(3), ..fixed(&long_prompt(r, 33), 44) },
        fixed(&long_prompt(r, 1), 52),
        GenerateRequest { logprobs: Some(2), ..fixed(&long_prompt(r, 17), 30) },
        GenerateRequest { sampling: warm(4), ..fixed(&long_prompt(r, 64), 41) },
        GenerateRequest { sampling: warm(5), logprobs: Some(1), ..fixed(&long_prompt(r, 65), 36) },
        fixed(&long_prompt(r, 130), 38),
    ]
}

/// What each request emits alone, at K = 0 with the full head.
fn alone(requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    let r = rig();
    requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect()
}

/// Submits all `requests` at once and collects what each emits.
fn together(r: &Rig, requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    let running: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    running.into_iter().map(|g| emitted_tokens(&g.collect_blocking())).collect()
}

/// Like [`together`], but the first request's prefill waits until all are queued: they decode
/// side by side from the first ticks on. `r` pauses at `prefill_start` while `on` is set.
fn side_by_side(r: &Rig, on: &AtomicBool, requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    start_together(r, on, requests).into_iter().map(|g| emitted_tokens(&g.collect_blocking())).collect()
}

/// B-7: slots that share a step program emit what each emits alone — greedy and sampled, drawn
/// by K14 and by the host, at K = 0, 1 and 2, from the full head and the screened and audited
/// one, launched and replayed as graphs.
#[test]
fn b7_batched_steps_emit_what_each_request_emits_alone() {
    let requests = mixed(&rig());
    let want = alone(&requests);
    let full = HeadConfig { screen: false, ..Default::default() };
    for (k, head) in [
        (0u8, full.clone()),
        (1, full.clone()),
        (2, full),
        (0, HeadConfig::default()),
        (2, HeadConfig::default()),
        (2, HeadConfig { audit_every: 3, ..Default::default() }),
    ] {
        for dual_stream in [true, false] {
            let r = rig_with(RigOptions { slots: 8, default_k: k, head: head.clone(), dual_stream, ..Default::default() });
            let got = together(&r, &requests);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g, w, "K = {k}, {head:?}, request {i}");
            }
            let (s, t) = (r.engine.stats(), r.engine.telemetry());
            assert!(s.graph_programs < s.steps, "K = {k}: {} programs for {} steps", s.graph_programs, s.steps);
            assert_eq!(t.batch_size.snapshot().max, 8, "all eight decode at once for a while");
            assert_eq!(t.head_fallbacks(HeadFallback::Audit), 0);
            // Both slots and rings hold their own conversation: the next turn of each continues it.
            for (i, q) in requests.iter().enumerate() {
                let history = r.pool.history(i as u32);
                assert!(history.starts_with(&q.prompt) && history[q.prompt.len()..] == want[i][..want[i].len() - 1], "slot {i}");
            }
        }
    }
}

#[test]
fn wide_steps_share_the_trunk_and_preserve_every_stream() {
    let base = rig();
    let requests: Vec<_> = (0..16).map(|i| fixed(&base.prompt(&format!("stream {i}")), 10)).collect();
    let want = alone(&requests);
    for slots in [1, 8, 9, 16] {
        let on = Arc::new(AtomicBool::new(true));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let r = rig_with(RigOptions {
            slots,
            max_concurrency: Some(slots),
            queue_capacity: 16,
            default_k: 1,
            program_rows: Some(sparkplug_core::backend::SPK_STEP_ROWS),
            head: HeadConfig { screen: true, ..Default::default() },
            pause_on: Some(armed(&on, prefill_start())),
            after: Some(Box::new(move |c, _| {
                if let (Some(n), KernelCall::EmbedGather(a)) = (step_entries(c), c) {
                    log.lock().unwrap().push((n, a.rows));
                }
            })),
            ..Default::default()
        });
        let n = slots as usize;
        assert_eq!(side_by_side(&r, &on, &requests[..n]), want[..n]);
        let programs = seen.lock().unwrap();
        assert!(programs.contains(&(slots, slots * 2)), "{slots} streams: {programs:?}");
    }
}

/// B-8: a program advances every decoding slot of a kind, up to `step_batch` of them; the tokens
/// do not depend on it. With 1, every slot has its own programs.
#[test]
fn b8_step_batch_bounds_the_entries_of_a_program() {
    let r = rig();
    let requests: Vec<GenerateRequest> = [90, 20, 33, 64, 7].iter().map(|&n| fixed(&long_prompt(&r, n), 24)).collect();
    let want = alone(&requests);
    for (step_batch, k, sizes) in [(8, 2, vec![5]), (8, 0, vec![5]), (3, 2, vec![2, 3]), (1, 2, vec![1]), (2, 0, vec![1, 2])] {
        let on = Arc::new(AtomicBool::new(true));
        let seen = Arc::new(Mutex::new(vec![]));
        let log = seen.clone();
        let r = rig_with(RigOptions {
            slots: 5,
            default_k: k,
            step_batch,
            pause_on: Some(armed(&on, prefill_start())),
            after: Some(Box::new(move |c, _| log.lock().unwrap().extend(step_entries(c)))),
            ..Default::default()
        });
        assert_eq!(side_by_side(&r, &on, &requests), want, "step_batch = {step_batch}, K = {k}");
        // Once all five decode, ticks of these programs: 5, or 3 + 2, or one each.
        let seen = seen.lock().unwrap();
        for n in sizes {
            assert!(seen.contains(&n), "step_batch = {step_batch}: no program of {n} entries in {seen:?}");
        }
        assert_eq!(*seen.iter().max().unwrap(), step_batch.min(5), "step_batch = {step_batch}");
    }
}

/// B-9: the fallbacks of a screened step are an entry's own. A screen whose cap some rows
/// exceed, and one that loses the full head's token now and then under an audit, redo the
/// entries they do not serve from the full head; the others keep what K14 drew. Every request
/// emits the full head's tokens.
#[test]
fn b9_an_entry_falls_back_without_the_others() {
    let r = rig();
    let requests: Vec<GenerateRequest> = [90, 20, 33, 64, 7, 41].iter().map(|&n| fixed(&long_prompt(&r, n), 60)).collect();
    let want = alone(&requests);
    let head = |margin, cap, audit_every| HeadConfig { screen: true, margin, cap, audit_every, ..Default::default() };
    for k in [0, 2] {
        // The number of entries redone, at least: the 16 best approximate logits seldom miss.
        for (reason, head, least) in [(HeadFallback::Overflow, head(2.0, 90, 0), 40), (HeadFallback::Audit, head(0.0, 512, 1), 1)] {
            let r = rig_with(RigOptions { slots: 6, default_k: k, head, ..Default::default() });
            assert_eq!(together(&r, &requests), want, "K = {k}, {reason:?}");
            let t = r.engine.telemetry();
            let (served, redone) = (t.head_steps(true), t.head_steps(false));
            assert_eq!(redone, t.head_fallbacks(reason), "K = {k}");
            assert!(served >= 40 && redone >= least, "K = {k}, {reason:?}: {served} entries served, {redone} redone");
        }
    }
}

/// B-10: a client that goes away leaves its batch; the others' tokens do not change.
#[test]
fn b10_a_cancelled_entry_leaves_the_batch() {
    let requests: Vec<GenerateRequest> = mixed(&rig()).into_iter().take(4).collect();
    let want = alone(&requests);
    for k in [0, 2] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 4, default_k: k, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
        let first = r.engine.submit(requests[0].clone()).unwrap();
        r.gate.wait_paused();
        let mut gone = r.engine.submit(requests[1].clone()).unwrap();
        let rest: Vec<_> = requests[2..].iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        // Its prompt is done and it has decoded with the others for a few steps.
        let mut seen: Vec<TokenId> = vec![];
        while seen.len() < 6 {
            if let Some(Event::Tokens { ids, .. }) = gone.events.blocking_recv() {
                seen.extend_from_slice(&ids);
            }
        }
        assert_eq!(seen[..], want[1][..seen.len()]);
        drop(gone);
        let got: Vec<Vec<TokenId>> = std::iter::once(first).chain(rest).map(|g| emitted_tokens(&g.collect_blocking())).collect();
        assert_eq!(got, [&want[0], &want[2], &want[3]].map(|w| w.clone()), "K = {k}");
    }
}

/// B-11: a round runs one long prefill pass, by turns for the first prompt in line and for the
/// shortest: a decoding slot takes a step between any two passes, and a short prompt behind a long
/// one waits for one pass at most.
#[test]
fn b11_a_round_runs_one_long_prefill_pass_between_two_steps() {
    let on = Arc::new(AtomicBool::new(true));
    // The rows of each prefill pass, 0 for a step program.
    let log = Arc::new(Mutex::new(vec![]));
    let l = log.clone();
    let mut pass = prefill_start();
    let r = rig_with(RigOptions {
        slots: 3,
        max_prefill_rows: 64,
        pause_on: Some(armed(&on, prefill_start())),
        after: Some(Box::new(move |c, _| match c {
            KernelCall::EmbedGather(a) if pass(c) => l.lock().unwrap().push(a.rows),
            _ if step_entries(c).is_some() => l.lock().unwrap().push(0),
            _ => {}
        })),
        ..Default::default()
    });
    let prompts = [r.prompt("a first one"), long_prompt(&r, 400), r.prompt("some short request")];
    let requests = [fixed(&prompts[0], 30), fixed(&prompts[1], 10), fixed(&prompts[2], 10)];
    let want = alone(&requests);
    assert_eq!(side_by_side(&r, &on, &requests), want);
    let log = log.lock().unwrap();
    // The shortest comes next, with the first 64 - short rows of the long one.
    let (first, short) = (prompts[0].len() as u32 - 1, prompts[2].len() as u32 - 1);
    let passes: Vec<u32> = log.iter().copied().filter(|&rows| rows > 0).collect();
    assert_eq!(passes, [first, 64, 64, 64, 64, 64, 64, 15 + short]);
    let mut spans = vec![];
    r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
    let long: Vec<_> = spans.iter().filter(|s| s.kind == SpanKind::PrefillChunk && s.request == 2).map(|s| (s.args[0], s.args[1])).collect();
    let split = 64 - u64::from(short);
    assert_eq!(long[..2], [(0, split), (split, 64)]);
    assert!(long.windows(2).all(|p| p[0].0 + p[0].1 == p[1].0));
    assert_eq!(long.last().map(|(start, rows)| start + rows), Some(399));
    assert!(!log.windows(2).any(|w| w[0] > 0 && w[1] > 0), "two passes without a step between them: {log:?}");
}

/// B-12: an entry with fewer drafts than the program's windows hold — a first step among later
/// ones, a request near its budget, a request that asked for K = 1 — commits what it would alone.
#[test]
fn b12_entries_of_one_program_verify_different_numbers_of_drafts() {
    let base = rig();
    let prompts = [long_prompt(&base, 70), long_prompt(&base, 9), base.prompt("a completely different request about foxes")];
    let ks = [None, Some(1), None];
    let budgets = [31, 24, 11];
    let request = |i: usize| GenerateRequest { k: ks[i], ..fixed(&prompts[i], budgets[i]) };
    let requests: Vec<GenerateRequest> = (0..3).map(request).collect();
    let want = alone(&requests);
    let on = Arc::new(AtomicBool::new(true));
    let (r, script) = scripted_rig(2, RigOptions { slots: 3, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    for i in 0..3 {
        script.set_slot(i as u32, prompts[i].len(), &want[i], &[[Draft::Right, Draft::Right]]);
    }
    let first = r.engine.submit(requests[0].clone()).unwrap();
    r.gate.wait_paused();
    let rest: Vec<_> = requests[1..].iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let events: Vec<Vec<Event>> = std::iter::once(first).chain(rest).map(|g| g.collect_blocking()).collect();
    let sizes = |ev: &[Event]| -> Vec<usize> { ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect() };
    for i in 0..3 {
        assert_eq!(emitted_tokens(&events[i]), want[i], "request {i}");
    }
    assert_eq!(sizes(&events[0]), [vec![1], vec![3; 10]].concat());
    assert_eq!(sizes(&events[1]), [vec![1], vec![2; 11], vec![1]].concat(), "K = 1 in windows of three rows");
    assert_eq!(sizes(&events[2]), [vec![1], vec![3; 3], vec![1]].concat());
}

/// B-13: a program over more than `full_k_batch` slots makes one draft for each, whatever the
/// requests' K; the tokens do not depend on it.
#[test]
fn b13_a_large_batch_makes_one_draft_a_slot() {
    let r = rig();
    let requests: Vec<GenerateRequest> = [90, 20, 33, 64, 7].iter().map(|&n| fixed(&long_prompt(&r, n), 24)).collect();
    let want = alone(&requests);
    for (full_k_batch, most) in [(8, 2), (3, 1), (0, 1)] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 5, default_k: 2, full_k_batch, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
        assert_eq!(side_by_side(&r, &on, &requests), want, "full_k_batch = {full_k_batch}");
        // The short prompts are read in one round, so a program of one is followed by one of five,
        // which verifies what that one drafted, and then what five drafted.
        let mut spans = vec![];
        r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
        let five: Vec<u64> = spans.iter().filter(|s| s.kind == SpanKind::BatchStep && s.args[1] == 5).map(|s| s.args[2]).collect();
        assert!(five.len() > 5, "full_k_batch = {full_k_batch}: {five:?}");
        assert_eq!(five[1..].iter().max(), Some(&most), "full_k_batch = {full_k_batch}: {five:?}");
    }
}

/// The hybrid, but as an architecture that says nothing of several slots in a step.
struct Silent(Arc<dyn ModelArch>);

impl ModelArch for Silent {
    fn id(&self) -> ArchId {
        self.0.id()
    }
    fn spec(&self) -> &ArchSpec {
        self.0.spec()
    }
    fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq> {
        self.0.required_tensors(recipe)
    }
    fn state_geometry(&self) -> StateGeometry {
        self.0.state_geometry()
    }
    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan {
        self.0.scratch_plan(limits)
    }
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        self.0.bind(weights, scratch, recipe)
    }
}

/// B-14: an architecture that does not say how many slots its steps advance gets one at a time,
/// whatever the engine and the backend could do; the requests still decode side by side.
#[test]
fn b14_an_architecture_that_does_not_batch_gets_one_slot_a_step() {
    let r = rig();
    let requests: Vec<GenerateRequest> = [90, 20, 33].iter().map(|&n| fixed(&long_prompt(&r, n), 12)).collect();
    let want = alone(&requests);
    let on = Arc::new(AtomicBool::new(true));
    let seen = Arc::new(Mutex::new(vec![]));
    let log = seen.clone();
    let r = rig_with(RigOptions {
        slots: 3,
        arch: Some(|a| Arc::new(Silent(a))),
        pause_on: Some(armed(&on, prefill_start())),
        after: Some(Box::new(move |c, _| log.lock().unwrap().extend(step_entries(c)))),
        ..Default::default()
    });
    assert_eq!(side_by_side(&r, &on, &requests), want);
    assert_eq!(seen.lock().unwrap().iter().max(), Some(&1));
}

/// What a client gets of a request, but for the times: the tokens, their log-probabilities, why it ended, and
/// what it used.
fn answer(ev: &[Event]) -> (Vec<TokenId>, Vec<TokenLogprobs>, Option<FinishReason>, Usage) {
    let logprobs = |e: &Event| if let Event::Tokens { logprobs, .. } = e { logprobs.clone() } else { None };
    (emitted_tokens(ev), ev.iter().filter_map(logprobs).flatten().collect(), finish_reason(ev), usage_of(ev))
}

/// The rounds in which `n` slots of `r` decoded: how many of them the largest program had.
fn largest_programs(r: &Rig, n: u64) -> Vec<u64> {
    let mut spans = vec![];
    r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
    spans.iter().filter(|s| s.kind == SpanKind::BatchStep && s.args[0] == n).map(|s| s.args[1]).collect()
}

/// B-15: requests that K14 can sample go through the program of one that the host samples: a round of both is one
/// pass over the weights. Each gets what it gets alone — the tokens, how many in a step, their log-probabilities,
/// why it ends, and what it used — for every reason to sample on the host, at any K, with the screen and without.
/// Once the host's request is gone, K14 samples the others again.
#[test]
fn b15_a_request_that_the_host_samples_shares_its_programs_with_the_others() {
    let base = rig();
    let warm = |seed| SamplingParams { temperature: 0.8, min_p: 0.05, seed, ..SamplingParams::greedy() };
    let request = |prompt: &[TokenId], sampling, n| GenerateRequest { sampling, cache: CachePolicy::Bypass, ..fixed(prompt, n) };
    let sampling = |i| if i % 2 == 0 { SamplingParams::greedy() } else { warm(i) };
    let mut seven: Vec<GenerateRequest> = (0..7).map(|i| request(&long_prompt(&base, 5 + 9 * i), sampling(i as u64), 24 + i as u32)).collect();
    // One of them ends before its budget.
    let stop = alone(&seven[5..6])[0][20];
    seven[5].stop_token_ids.push(stop);
    let odd = |sampling| request(&base.prompt("a request that is not like the others"), sampling, 16);
    let screened = HeadConfig::default();
    let full = HeadConfig { screen: false, ..Default::default() };
    for (k, k_policy, head, odd) in [
        (0, KPolicy::Fixed, &full, GenerateRequest { logprobs: Some(2), ..odd(SamplingParams::greedy()) }),
        (2, KPolicy::Fixed, &full, odd(SamplingParams { logit_bias: vec![(300, 4.0), (17, -4.0)], ..warm(11) })),
        (2, KPolicy::default(), &screened, odd(SamplingParams { repetition_penalty: 1.3, presence_penalty: 0.4, frequency_penalty: 0.1, ..warm(12) })),
        (0, KPolicy::Fixed, &screened, odd(SamplingParams { temperature: 1.6, ..warm(13) })),
        (2, KPolicy::Fixed, &screened, GenerateRequest { logprobs: Some(1), ..odd(SamplingParams { min_p: 0.0, ..warm(14) }) }),
    ] {
        let on = Arc::new(AtomicBool::new(true));
        let options = |slots| RigOptions { slots, default_k: k, k_policy, head: head.clone(), ..Default::default() };
        let side_by_side = |requests: &[GenerateRequest]| {
            on.store(true, Ordering::SeqCst);
            let r = rig_with(RigOptions { pause_on: Some(armed(&on, prefill_start())), ..options(8) });
            let events: Vec<Vec<Event>> = start_together(&r, &on, requests).into_iter().map(|g| g.collect_blocking()).collect();
            (r, events)
        };
        let why = format!("K = {k}, {k_policy:?}, {head:?}, {:?}", odd.sampling);
        let mut requests = seven.clone();
        requests.insert(3, odd);
        let by_itself = rig_with(options(1));
        let want: Vec<Vec<Event>> = requests.iter().map(|q| by_itself.run(q.clone())).collect();
        assert_eq!(alone(&requests), want.iter().map(|ev| emitted_tokens(ev)).collect::<Vec<_>>());
        assert_eq!(finish_reason(&want[6]), Some(FinishReason::Stop));

        let (r, got) = side_by_side(&requests);
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(answer(got), answer(want), "{why}, request {i}");
            // The K that the engine picks goes by who else is there.
            assert!(k_policy != KPolicy::Fixed || token_events(got) == token_events(want), "{why}, request {i}");
        }
        let largest = largest_programs(&r, 8);
        assert!(largest.len() > 3 && largest.iter().all(|&n| n == 8), "{why}: {largest:?}");
        // The host sampled all eight in those rounds, and only the others after them.
        let t = r.engine.telemetry();
        assert!(t.sampler_steps(true) >= 8 * largest.len() as u64 && t.sampler_steps(false) > 0, "{why}");
        assert_eq!(t.sampler_steps(true), r.engine.stats().host_sampler_steps, "{why}");

        // Without it they are K14's from the first step to the last.
        requests.remove(3);
        let (r, got) = side_by_side(&requests);
        for (got, want) in got.iter().zip(want[..3].iter().chain(&want[4..])) {
            assert_eq!(answer(got), answer(want), "{why}");
        }
        let largest = largest_programs(&r, 7);
        assert!(largest.len() > 3 && largest.iter().all(|&n| n == 7), "{why}: {largest:?}");
        assert_eq!((r.engine.telemetry().sampler_steps(true), r.engine.stats().host_sampler_steps), (0, 0), "{why}");
    }
}

/// B-16: behind a screen that may miss a token the two kinds keep their own programs. The full head of the host's
/// finds the tokens that such a screen misses, so what a request says would depend on who else is there.
#[test]
fn b16_behind_a_lossy_screen_the_samplers_keep_their_own_programs() {
    let base = rig();
    let mut requests: Vec<GenerateRequest> = [90, 20, 33, 64, 7, 41].iter().map(|&n| fixed(&long_prompt(&base, n), 60)).collect();
    requests[2].logprobs = Some(1);
    let on = Arc::new(AtomicBool::new(true));
    let head = HeadConfig { margin: 0.0, ..Default::default() };
    let lossy = rig_with(RigOptions { head: head.clone(), ..Default::default() });
    let want: Vec<Vec<TokenId>> = requests.iter().map(|q| emitted_tokens(&lossy.run(q.clone()))).collect();
    assert_ne!(want, alone(&requests), "the screen misses no token of these requests");
    let r = rig_with(RigOptions { slots: 6, head, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    assert_eq!(side_by_side(&r, &on, &requests), want);
    let largest = largest_programs(&r, 6);
    assert!(largest.len() > 5 && largest.iter().all(|&n| n == 5), "{largest:?}");
}

/// `max_concurrency` and `step_batch` outside 1..=16 are configuration errors.
#[test]
fn max_concurrency_and_step_batch_are_validated() {
    for (max_concurrency, step_batch) in [(0, 8), (17, 8), (8, 0), (8, 17)] {
        let store = Arc::new(sparkplug_format::MemStore::from_bytes(artifact(sparkplug_core::ids::RecipeId::W25_INT4_MXFP8)).unwrap());
        let arch = sparkplug_models::arch_from_store(store.as_ref(), &Default::default()).unwrap();
        let mut b = sparkplug_core::reference::ReferenceBackend::new();
        let pool = sparkplug_core::HostStatePool::new(
            sparkplug_core::ModelArch::state_geometry(arch.as_ref()),
            sparkplug_core::PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 2 },
            &mut b,
        )
        .unwrap();
        let cfg = EngineConfig { max_context: 1024, max_concurrency, step_batch, ..Default::default() };
        let e = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(b), pool: Box::new(pool) });
        assert!(e.is_err(), "max_concurrency {max_concurrency}, step_batch {step_batch} accepted");
    }
    assert_eq!((EngineConfig::default().max_concurrency, EngineConfig::default().step_batch), (8, 16));
}

/// B-17: what the host finds for a slot does not depend on who draws it. Slots of one program are drawn side by side, by
/// several threads; a slot that is alone is drawn by the engine's. Each gets the same tokens and the same
/// log-probabilities, whatever it asks of the sampler, and as many of its tokens are drawn again.
#[test]
fn b17_slots_that_are_drawn_side_by_side_get_what_they_get_alone() {
    let base = rig();
    let greedy = SamplingParams::greedy;
    let warm = |seed| SamplingParams { temperature: 0.8, min_p: 0.05, seed, ..greedy() };
    let of = |i: usize, sampling, logprobs| GenerateRequest { sampling, logprobs, cache: CachePolicy::Bypass, ..fixed(&long_prompt(&base, 6 + 7 * i), 28) };
    let rule: Rule = Arc::new(|_| Next::of(|t| t % 3 > 0));
    // The first and the last are requests that K14 can sample.
    let requests = [
        of(0, warm(0), None),
        of(1, greedy(), Some(3)),
        of(2, SamplingParams { logit_bias: vec![(300, 4.0), (17, -4.0)], ..warm(2) }, Some(0)),
        of(3, SamplingParams { repetition_penalty: 1.3, presence_penalty: 0.4, frequency_penalty: 0.1, ..warm(3) }, Some(2)),
        of(4, SamplingParams { temperature: 1.6, ..warm(4) }, None),
        of(5, SamplingParams { min_p: 0.0, top_p: 0.9, ..warm(5) }, Some(20)),
        under(&rule, of(6, SamplingParams { min_p: 0.001, ..warm(6) }, Some(1))).0,
        under(&rule, of(7, greedy(), None)).0,
    ];
    for k in [0, 2] {
        let on = Arc::new(AtomicBool::new(true));
        let one_by_one = rig_with(RigOptions { default_k: k, ..Default::default() });
        let want: Vec<_> = requests.iter().map(|q| answer(&one_by_one.run(q.clone()))).collect();
        let r = rig_with(RigOptions { slots: 8, default_k: k, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
        let got: Vec<_> = start_together(&r, &on, &requests).into_iter().map(|g| answer(&g.collect_blocking())).collect();
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "K = {k}, request {i}");
        }
        let largest = largest_programs(&r, 8);
        // One prefill pass brings in the last seven. So in the first round of all eight only the first request has drafts,
        // and K14's two may have a program of their own there: that costs less than windows as long as its own for all.
        let settled = &largest[usize::from(k > 0)..];
        assert!(settled.len() > 5 && settled.iter().all(|&n| n == 8), "K = {k}: {largest:?}");
        let redrawn = |r: &Rig| r.engine.stats().redrawn;
        assert!(redrawn(&r) > 5 && redrawn(&r) == redrawn(&one_by_one), "K = {k}: {} and {}", redrawn(&r), redrawn(&one_by_one));
    }
}

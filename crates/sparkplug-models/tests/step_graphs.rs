//! G-1…G-3: step programs as captured graphs (ARCHITECTURE.md §9.3) at seam S1, on the tiny
//! fixture and the reference backend, whose graphs are recorded launch lists replayed verbatim.
//!
//! The engine captures the program of a step shape — K, head, part, drafter — the first time the
//! shape runs, and replays the capture for every later step of that shape, of any request. That
//! is only right if the program is a function of its shape: a launch argument that followed the
//! position, the slot or the request would be frozen at its captured value. So every test
//! compares long runs with `Precapture::None`, which launches each step afresh.
mod common;

use common::*;
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, HeadConfig, KPolicy, Precapture};
use sparkplug_core::ids::TokenId;
use sparkplug_core::SamplingParams;

fn steps_of(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

fn rig_of(precapture: Precapture, k: u8, head: HeadConfig) -> Rig {
    rig_with(RigOptions { precapture, default_k: k, head, slots: 2, ..Default::default() })
}

fn warm(prompt: &[TokenId], n: u32, seed: u64) -> GenerateRequest {
    GenerateRequest { sampling: SamplingParams { temperature: 0.8, min_p: 0.02, seed, ..SamplingParams::greedy() }, ..fixed(prompt, n) }
}

/// G-1: replayed graphs emit what freshly launched steps emit — greedy and sampled, at K = 0 and
/// in windows of 1 + K rows, with the full head and the screened one, and for the two programs
/// of a host-sampled step — over runs that cross the checkpoint grid, from several prompts in
/// turn so that a later request replays what an earlier one captured.
#[test]
fn g1_replayed_graphs_emit_the_tokens_of_fresh_launches() {
    let full = HeadConfig { screen: false, ..Default::default() };
    for (k, head) in [
        (0u8, full.clone()),
        (2, full.clone()),
        (0, HeadConfig::default()),
        (2, HeadConfig::default()),
        (2, HeadConfig { audit_every: 3, ..Default::default() }),
    ] {
        let eager = rig_of(Precapture::None, k, head.clone());
        let graphs = rig_of(Precapture::Default, k, head.clone());
        let mut programs = 0;
        for (len, seed) in [(5usize, 1u64), (70, 2), (33, 3)] {
            let prompt = long_prompt(&eager, len);
            let requests = [
                fixed(&prompt, 150),
                warm(&prompt, 150, seed),
                GenerateRequest { logprobs: Some(2), ..warm(&prompt, 90, seed) },
                GenerateRequest { logprobs: Some(1), ..fixed(&prompt, 40) },
            ];
            for (i, req) in requests.into_iter().enumerate() {
                let want = eager.run(req.clone());
                let got = graphs.run(req);
                assert_eq!(emitted_tokens(&got), emitted_tokens(&want), "K = {k}, {head:?}, prompt of {len}, request {i}");
                assert_eq!(steps_of(&got), steps_of(&want), "K = {k}, {head:?}, prompt of {len}, request {i}");
                // Every program but the first token's, which belongs to the prefill.
                programs += steps_of(&got).len() as u64 - 1;
            }
        }
        let (e, g) = (eager.engine.stats(), graphs.engine.stats());
        assert_eq!((e.step_graphs, e.graph_programs), (0, 0), "K = {k}: Precapture::None launches every step");
        assert!(g.step_graphs >= 2, "K = {k}, {head:?}: {} shapes captured", g.step_graphs);
        // A host-sampled step with a drafter is two programs, a redone one more: at least one per step.
        assert!(g.graph_programs >= programs, "K = {k}, {head:?}: {} programs replayed over {programs} steps", g.graph_programs);
        assert_eq!(g.steps, e.steps);
    }
}

/// G-2: a shape is captured once. The second request of the same kind adds no graph, and a
/// request of another kind adds only its own shapes.
#[test]
fn g2_a_shape_is_captured_once() {
    let r = rig_of(Precapture::Default, 2, HeadConfig { screen: false, ..Default::default() });
    let prompt = long_prompt(&r, 20);
    r.run(fixed(&prompt, 60));
    let first = r.engine.stats();
    assert!(first.step_graphs >= 1);
    r.run(fixed(&long_prompt(&r, 41), 60));
    r.run(warm(&prompt, 60, 4));
    let again = r.engine.stats();
    assert_eq!(again.step_graphs, first.step_graphs, "greedy and sampled steps of one shape share its graph: K14 reads the parameters from the control block");
    assert!(again.graph_programs > first.graph_programs);
    // The host-sampled step is two other programs.
    r.run(GenerateRequest { logprobs: Some(1), ..fixed(&prompt, 30) });
    assert!(r.engine.stats().step_graphs > again.step_graphs);
}

/// The statistics have the graphs of an engine and the host memory that its backend says they take. Both stand still while
/// the shapes that run have run before.
#[test]
fn the_host_memory_of_the_graphs_is_in_the_statistics() {
    const EACH: u64 = 7 << 20;
    let of = |precapture| rig_with(RigOptions { precapture, default_k: 2, graph_bytes: Some(EACH), ..Default::default() });
    let r = of(Precapture::Default);
    let held = || (r.engine.stats().step_graphs, r.engine.stats().step_graph_host_bytes);
    assert_eq!(held(), (0, 0), "nothing is captured before a step runs");
    let prompt = long_prompt(&r, 20);
    r.run(fixed(&prompt, 60));
    let (graphs, bytes) = held();
    assert!(graphs > 0 && bytes == graphs * EACH, "{graphs} graphs, {bytes} bytes");
    r.run(fixed(&prompt, 60));
    assert_eq!(held(), (graphs, bytes));
    r.run(GenerateRequest { logprobs: Some(1), ..fixed(&prompt, 30) });
    let more = held();
    assert!(more.0 > graphs && more.1 == more.0 * EACH, "{more:?}");
    let eager = of(Precapture::None);
    eager.run(fixed(&prompt, 60));
    assert_eq!((eager.engine.stats().step_graphs, eager.engine.stats().step_graph_host_bytes), (0, 0));
}

/// The most graphs an engine can capture that screens and audits its heads: `[with the trunk, without it]`. By the entries
/// and the drafts a program has rows for, and by what the drafter makes behind it: nothing but its KV rows, or 1 to K drafts.
fn shapes(slots: usize, k: usize, rows: usize) -> [usize; 2] {
    let [mut trunk, mut rest] = [0, 0];
    for entries in 1..=slots {
        let windows = 1 + k.min(rows / entries - 1);
        let drafters = windows;
        // Whole behind the screen and in an audit, and the trunk for the host's samples.
        trunk += 3 * windows * drafters;
        // The head again behind a screen that overflowed, and what follows the host's samples in each of the three.
        rest += 4 * windows * drafters;
        // Requests without drafts, whose steps have no drafter.
        trunk += 3;
        rest += 1;
    }
    [trunk, rest]
}

/// A program is a function of its shape, and there are only so many shapes: however long a server runs, and whatever it is
/// asked, it keeps no more graphs than that. A field of `StepShape` that takes a value for each position, request or prompt
/// would break this, and the host memory of a server would grow without end.
#[test]
fn a_mixed_run_captures_no_more_graphs_than_there_are_shapes() {
    // The defaults of `serve`, and the most that its flags allow.
    assert_eq!((shapes(8, 2, 32), shapes(16, 7, 32)), ([240, 296], [1_221, 1_580]));
    let slots = 3;
    let head = HeadConfig { audit_every: 5, ..Default::default() };
    let r = rig_with(RigOptions { slots, default_k: 2, head, k_policy: KPolicy::default(), full_k_batch: 2, program_rows: Some(32), ..Default::default() });
    let rule = form(2, 6, HALF);
    for round in 0..24usize {
        let requests = (0..1 + round % slots as usize).map(|i| {
            let prompt = long_prompt(&r, 3 + (round * 37 + i * 11) % 200);
            let n = 6 + (round * 13 + i * 29) as u32 % 60;
            match (round / 3 + i) % 6 {
                0 => GenerateRequest { k: None, ..fixed(&prompt, n) },
                1 => GenerateRequest { k: Some((round % 3) as u8), ..fixed(&prompt, n) },
                2 => GenerateRequest { logprobs: Some(1), ..fixed(&prompt, n) },
                3 => under(&rule, fixed(&prompt, n)).0,
                4 => GenerateRequest { logprobs: Some(1), ..warm(&prompt, n, round as u64) },
                _ => warm(&prompt, n, round as u64),
            }
        });
        let running: Vec<_> = requests.map(|q| r.engine.submit(q).unwrap()).collect();
        running.into_iter().for_each(|g| assert!(!g.collect_blocking().is_empty()));
    }
    let s = r.engine.stats();
    let most: usize = shapes(slots as usize, 2, 32).iter().sum();
    eprintln!("{} programs, {} graphs of {most} shapes", s.graph_programs, s.step_graphs);
    assert!(s.graph_programs > 4 * most as u64, "{} programs say little about {most} shapes", s.graph_programs);
    assert!((10..=most as u64).contains(&s.step_graphs), "{} graphs of {most} shapes", s.step_graphs);
}

/// G-3: a backend that does not capture — here one with a hook that has to see every launch —
/// runs the same programs launch by launch.
#[test]
fn g3_a_backend_that_does_not_capture_runs_launch_by_launch() {
    let plain = rig_of(Precapture::Default, 2, HeadConfig { screen: false, ..Default::default() });
    let prompt = long_prompt(&plain, 30);
    let want = emitted_tokens(&plain.run(fixed(&prompt, 50)));
    let launches = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let seen = launches.clone();
    let hooked = rig_with(RigOptions {
        default_k: 2,
        after: Some(Box::new(move |_, _| {
            seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })),
        ..Default::default()
    });
    assert_eq!(emitted_tokens(&hooked.run(fixed(&prompt, 50))), want);
    let s = hooked.engine.stats();
    assert_eq!((s.step_graphs, s.graph_programs), (0, 0));
    assert!(launches.load(std::sync::atomic::Ordering::Relaxed) > 1000, "the hook saw every launch");
}

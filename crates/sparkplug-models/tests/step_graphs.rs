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
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, HeadConfig, Precapture};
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

//! G-1…G-3: step programs as captured graphs (ARCHITECTURE.md §9.3) at seam S1, on the tiny
//! fixture and the reference backend, whose graphs are recorded launch lists replayed verbatim.
//!
//! The engine captures the program of a step shape — K, head, part, drafter — the first time the
//! program runs, and replays the capture for every later step of that shape, of any request, and
//! of the other shapes with the same program (`StepShape::program`). That is only right if the
//! program is a function of its shape: a launch argument that followed the position, the slot or
//! the request would be frozen at its captured value. So the tests of an engine's tokens
//! compare long runs with `Precapture::None`, which launches each step afresh.
mod common;

use std::collections::{HashMap, HashSet};

use common::*;
use sparkplug_core::arch::{BoundArch, Drafter, HeadMode, Limits, ScratchMap, StepPart, StepShape};
use sparkplug_core::backend::{Backend, Buf, GraphId, MemClass};
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, HeadConfig, KPolicy, Precapture, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::testing::{InterposedBackend, LaneLog};
use sparkplug_core::weights::{TensorFormat, WeightStore};
use sparkplug_core::SamplingParams;
use sparkplug_format::fixture::{self, parts::Parts, wide};
use sparkplug_format::MemStore;
use sparkplug_models::model_from_store;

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

/// The hybrid program over scratch that is nowhere, with two lanes; `fused`: its trunk leaves the drafter three taps.
fn on_paper(fused: bool) -> Box<dyn BoundArch> {
    let mut params: serde_json::Value = serde_json::from_str(&fixture::params_json()).unwrap();
    (params["hybrid_layer_pattern"], params["n_layers"]) = ("M-M*E".into(), 5.into());
    let mut parts = Parts::of(&wide::artifact(&params, RecipeId::W25_INT4_MXFP8, 7).unwrap()).unwrap();
    if fused {
        parts = parts.with_three_taps(TensorFormat::Int4G32T16, [0, 1, 2]);
    }
    let store = MemStore::from_bytes(&parts.seal().unwrap()).unwrap();
    let arch = model_from_store(&store, &RouterConfig::default()).unwrap();
    let limits = Limits { max_prefill_rows: 64, max_step_rows: 3, max_step_entries: 3, max_program_rows: 9, max_context: 256 };
    let (mut scratch, mut dev) = (ScratchMap::default(), 1 << 40);
    for (name, bytes) in arch.scratch_plan(&limits).buffers {
        scratch.buffers.insert(name, Buf { dev, bytes, class: MemClass::Scratch });
        dev += bytes.next_multiple_of(256);
    }
    let mut bound = arch.bind(&store, &scratch, store.recipe()).unwrap();
    assert!(bound.enable_screen(10.0, 512) && bound.enable_dual_stream());
    bound
}

/// What the capture of `shape` records: every launch with all its arguments, and the lane that it goes to.
fn recorded(bound: &dyn BoundArch, shape: StepShape) -> (Vec<String>, String) {
    let lanes = LaneLog::default();
    let mut backend = InterposedBackend::new(ReferenceBackend::new()).log_lanes(lanes.clone());
    backend.begin_graph().unwrap();
    bound.emit_step(shape, &mut backend).unwrap();
    let graph = backend.end_graph().unwrap();
    let lanes = format!("{:?}", lanes.lock().unwrap());
    (backend.inner.recorded(graph).unwrap(), lanes)
}

/// Shapes with one [`StepShape::program`] record the same launches, whatever the fields are in which they differ. Each field
/// is changed alone, and each changes some program: whichever is left out of the key, two shapes would share a graph that is
/// wrong for one of them. And a graph is captured twice only where the engine cannot know better: the trunk alone, with and
/// without a drafter, is one program if the drafter takes nothing from it.
#[test]
fn shapes_share_a_graph_if_and_only_if_they_record_the_same_program() {
    let drafters = [Drafter::Off, Drafter::Track, Drafter::Draft(1), Drafter::Draft(2)];
    let heads = [HeadMode::Screen, HeadMode::Full, HeadMode::Audit];
    let parts = [StepPart::Whole, StepPart::TargetOnly, StepPart::DraftOnly, StepPart::HeadOnly];
    let mut shapes = vec![];
    for (entries, k) in (1..=3).flat_map(|entries| (0..=2).map(move |k| (entries, k))) {
        for (head, part) in heads.iter().flat_map(|&head| parts.map(|part| (head, part))) {
            shapes.extend(drafters.map(|drafter| StepShape { entries, k, head, part, drafter }));
        }
    }
    type Set = fn(StepShape, StepShape) -> StepShape;
    let fields: [(&str, Set); 5] = [
        ("entries", |s, o| StepShape { entries: o.entries, ..s }),
        ("k", |s, o| StepShape { k: o.k, ..s }),
        ("head", |s, o| StepShape { head: o.head, ..s }),
        ("part", |s, o| StepShape { part: o.part, ..s }),
        ("drafter", |s, o| StepShape { drafter: o.drafter, ..s }),
    ];
    for fused in [false, true] {
        let bound = on_paper(fused);
        let programs: HashMap<StepShape, _> = shapes.iter().map(|&s| (s, recorded(bound.as_ref(), s))).collect();
        assert_eq!(programs.len(), 3 * 3 * 3 * 4 * 4);
        for (field, set) in fields {
            let mut other_programs = 0;
            for (&a, &b) in shapes.iter().flat_map(|a| shapes.iter().map(move |b| (a, b))).filter(|(a, b)| a != b && set(**a, **b) == **b) {
                let (same, shared) = (programs[&a] == programs[&b], a.program() == b.program());
                let untapped = !fused && field == "drafter" && a.part == StepPart::TargetOnly && [a, b].iter().any(|s| s.drafter == Drafter::Off);
                assert!(same == shared || same && untapped, "fused: {fused}, {field}: {a:?} and {b:?}: one program {same}, one graph {shared}");
                other_programs += !same as usize;
            }
            assert!(other_programs > 0, "fused: {fused}: {field} changes no program, so nothing here would miss it");
        }
    }
}

/// The most graphs an engine can capture that screens and audits its heads: `[with the trunk, without it]`. By the entries
/// and the drafts a program has rows for, and by what the drafter makes behind it: nothing but its KV rows, or 1 to K drafts.
fn programs(slots: usize, k: usize, rows: usize) -> [usize; 2] {
    let [mut trunk, mut rest] = [0, 0];
    for entries in 1..=slots {
        let windows = 1 + k.min(rows / entries - 1);
        let drafters = windows;
        // Whole behind the screen and in an audit, and the trunk for the host's samples.
        trunk += 2 * windows * drafters + windows;
        // The head again behind a screen that overflowed, and what follows the host's samples.
        rest += windows + windows * drafters;
        // Requests without drafts, whose steps have no drafter.
        trunk += 3;
    }
    [trunk, rest]
}

/// A program is a function of its shape, and there are only so many shapes: however long a server runs, and whatever it is
/// asked, it keeps no more graphs than that. A field of `StepShape` that takes a value for each position, request or prompt
/// would break this, and the host memory of a server would grow without end. Nor does it keep one program twice.
#[test]
fn a_mixed_run_captures_each_program_once() {
    // The defaults of `serve`, and the most that its flags allow.
    assert_eq!((programs(8, 2, 32), programs(16, 7, 32)), ([192, 96], [899, 460]));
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
    let most: usize = programs(slots as usize, 2, 32).iter().sum();
    eprintln!("{} steps, {} graphs of {most}", s.graph_programs, s.step_graphs);
    assert!(s.graph_programs > 4 * most as u64, "{} steps say little about {most} programs", s.graph_programs);
    assert!((10..=most as u64).contains(&s.step_graphs), "{} graphs of {most}", s.step_graphs);
    let backend = r.backend.0.lock().unwrap();
    let kept: HashSet<_> = (0..s.step_graphs as u32).map(|g| backend.recorded(GraphId(g)).unwrap()).collect();
    assert_eq!(kept.len() as u64, s.step_graphs, "two graphs of one program");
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

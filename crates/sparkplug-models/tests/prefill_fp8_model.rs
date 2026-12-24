//! `--prefill-fp8` through a whole model at seam S1: prompts that K04's FP8 path reads, and what the engine does with
//! the state it leaves. `tests/prefill_fp8.rs` says which calls ask for the path, on the tiny fixture, where K04 takes
//! none of them for want of rows. The artifact here ([`wide::fp8_edge`]) has the fewest rows that it takes, in a matrix
//! of each of the nine classes, and the reference backend computes such a call by the path's own arithmetic
//! (`reference::fp8`). So these are the numbers of the path but for the order of a device's FP32 sums; the kernels are
//! held to them in sparkplug-cuda (`tests/prefill.rs`).
//!
//! **What has to be equal** (ARCHITECTURE.md §7.2, I8 "within one setting of the switch"), bit for bit: the answer to a
//! prompt and the state that reading it leaves, whatever passes read it, whatever else is in them, whichever tier its
//! beginning comes from, and whatever K is. A row's arithmetic goes by the matrix and by who computes the row, a
//! prefill pass or a step, and by nothing else.
//!
//! **What may differ**, and does: an answer with the switch from the one without it, and a position that a step has
//! computed from the same position in a prefill. The tests say where that is so, for a test of equal bits is worth
//! nothing where the path does not run. How far apart they are is not promised to anyone, and no test here says.
//!
//! The SSD prefix cache, and an engine that finds what one of another setting has saved: `tests/restart.rs` of
//! sparkplug-ssd-cache.
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::{Fp8Class, PrefillFp8};
use sparkplug_core::backend::{Backend, KernelCall, SpkSlotView, SpkStepCtl, SPK_LINEAR_FP8};
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, Generation};
use sparkplug_core::ids::{Position, RecipeId, SlotId, TokenId};
use sparkplug_core::telemetry::Mode;
use sparkplug_core::testing::CallFilter;
use sparkplug_core::StatePool;
use sparkplug_format::fixture::wide;

/// The calls of a pass that K04 takes: a matrix of each class, and the second GDP mixer has two of them once more.
const TAKEN: usize = Fp8Class::ALL.len() + 2;

/// An artifact with `hidden` rows in `mlp.w1`, and as many columns in `mlp.w2`.
fn made(hidden: u32) -> Vec<u8> {
    let mut params = wide::fp8_edge();
    params["hidden_dim"] = hidden.into();
    wide::artifact(&params, RecipeId::W25_INT4_MXFP8, 7).unwrap()
}

/// The artifact of nearly every test, made once.
fn model() -> Vec<u8> {
    static MODEL: OnceLock<Vec<u8>> = OnceLock::new();
    MODEL.get_or_init(|| made(1024)).clone()
}

fn with(prefill_fp8: PrefillFp8) -> RigOptions {
    RigOptions { artifact: Some(model()), prefill_fp8, max_context: 512, ..Default::default() }
}

/// `n` tokens of stream `id`, none of them special: two streams differ from their first token on.
fn stream(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| 16 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 496).collect()
}

/// Greedy, to its token budget, with the log-probability of every token.
fn ask(prompt: &[TokenId], n: u32) -> GenerateRequest {
    GenerateRequest { logprobs: Some(5), ..fixed(prompt, n) }
}

/// What a request's client saw.
#[derive(Debug, Clone, PartialEq)]
struct Answer {
    tokens: Vec<TokenId>,
    /// For every token the bits of its log-probability and of those of the likeliest five. A wrong bit in the state
    /// seldom changes a token of a random model, but it does change these.
    scores: Vec<Vec<u32>>,
}

fn answer(ev: &[Event]) -> Answer {
    let mut scores = vec![];
    for e in ev {
        if let Event::Tokens { logprobs: Some(l), .. } = e {
            scores.extend(l.iter().map(|t| std::iter::once(t.logprob).chain(t.top.iter().map(|&(_, p)| p)).map(f32::to_bits).collect::<Vec<_>>()));
        }
    }
    assert!(matches!(ev.last(), Some(Event::Finished { .. })), "{ev:?}");
    Answer { tokens: emitted_tokens(ev), scores }
}

/// What a slot holds of the first positions of its text.
#[derive(Clone, PartialEq)]
struct State {
    rows: Vec<u8>,
    keys: Vec<u8>,
    /// The recurrent states that are kept, by position.
    checkpoints: Vec<(Position, Vec<u8>)>,
}

/// An engine with an eye on its slots.
struct Model {
    rig: Rig,
    script: DraftScript,
    /// The slot records, as the last step in each slot found them.
    views: Arc<Mutex<HashMap<SlotId, SpkSlotView>>>,
}

impl Model {
    fn open(o: RigOptions) -> Model {
        let (script, views) = (DraftScript::default(), Arc::new(Mutex::new(HashMap::new())));
        let (mut drafts, seen) = (script.hook(), views.clone());
        let after = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
            drafts(call, backend);
            // A step's: a prefill pass has no control blocks.
            if let KernelCall::DsaIndex(a) = call {
                for e in 0..if a.from_ctl == 0 { 0 } else { a.rows.checked_div(a.entry_rows).unwrap_or(1) as u64 } {
                    let (mut ctl, mut view) = ([0u8; SpkStepCtl::BYTES], [0u8; SpkSlotView::BYTES]);
                    backend.read(a.ctl + e * SpkStepCtl::BYTES as u64, &mut ctl).unwrap();
                    backend.read(a.slot + e * SpkSlotView::BYTES as u64, &mut view).unwrap();
                    seen.lock().unwrap().insert(SpkStepCtl::from_bytes(&ctl).slot_id, SpkSlotView::from_bytes(&view));
                }
            }
        });
        Model { rig: rig_with(RigOptions { after: Some(after), ..o }), script, views }
    }

    fn run(&self, prompt: &[TokenId], n: u32) -> (Answer, u64) {
        let ev = self.rig.run(ask(prompt, n));
        (answer(&ev), usage_of(&ev).cached_tokens as u64)
    }

    /// The trunk's rows and keys of positions `[0, upto)` of a slot, and its states up to there.
    fn state_of(&self, slot: SlotId, upto: usize) -> State {
        let (rows, keys) = self.rig.kv(&self.views.lock().unwrap()[&slot], 0, upto as Position);
        let kept = self.rig.pool.checkpoints(slot).into_iter().filter(|c| c.0 <= upto as Position);
        State { rows, keys, checkpoints: kept.map(|(at, _, dev)| (at, self.rig.backend.read_bytes(dev, self.rig.recurrent_bytes as usize))).collect() }
    }

    /// The slot that holds a text which begins like this.
    fn slot_of(&self, text: &[TokenId]) -> SlotId {
        (0..16).find(|&s| self.rig.pool.history(s).starts_with(text)).expect("no slot holds it")
    }
}

/// The states of `a` that `b` has as well are the same, and there is one at `at`.
#[track_caller]
fn same_state(a: &State, b: &State, at: usize, what: &str) {
    assert!(!a.rows.is_empty() && a.rows == b.rows, "{what}: the KV rows");
    assert!(a.keys == b.keys, "{what}: the indexer keys");
    let both: Vec<_> = a.checkpoints.iter().filter_map(|x| b.checkpoints.iter().find(|y| y.0 == x.0).map(|y| (x, y))).collect();
    assert!(both.iter().any(|p| p.0 .0 == at as Position), "{what}: no state at {at} in both");
    for (x, y) in both {
        assert!(x.1 == y.1, "{what}: the recurrent state at {}", x.0);
    }
}

/// A dense call: whether it is a prefill's, its rows, whether it asks for the path, and whether K04 takes it so.
type Dense = (bool, u32, bool, bool);

fn dense_calls() -> (Arc<Mutex<Vec<Dense>>>, CallFilter) {
    let calls = Arc::new(Mutex::new(vec![]));
    let log = calls.clone();
    let watch: CallFilter = Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) = *c {
            let prefill = matches!(c, KernelCall::LinearPrefill(_));
            log.lock().unwrap().push((prefill, a.rows, a.reserved & SPK_LINEAR_FP8 != 0, prefill && a.takes_fp8()));
        }
        false
    });
    (calls, watch)
}

/// The switch reaches K04 in a whole model: in every pass of a prompt every matrix of each of the nine classes goes
/// through the tensor cores' arithmetic, none does in a step, and none of the drafter's does. So the state is another than without
/// the switch, and so are the scores of the first token on; and the request says that its run was lossy.
#[test]
fn every_class_takes_the_path_in_a_prompt_and_none_in_a_step() {
    let prompt = stream(1, 41);
    let run = |classes: PrefillFp8| {
        let (calls, watch) = dense_calls();
        let m = Model::open(RigOptions { default_k: 2, max_prefill_rows: 32, pause_on: Some(watch), ..with(classes) });
        // Sampled in the graph, for the mode of an ordinary request.
        let ev = m.rig.run(fixed(&prompt, 6));
        let state = m.state_of(0, prompt.len() - 1);
        let first = Model::open(with(classes)).run(&prompt, 1).0;
        let calls = calls.lock().unwrap().clone();
        (calls, state, first, mode_of(&ev))
    };
    let (plain, off, off_first, mode) = run(PrefillFp8::NONE);
    assert!(plain.iter().all(|&(_, _, asks, takes)| !asks && !takes));
    assert_eq!(mode, Mode::Speculative);

    let (calls, on, on_first, mode) = run(PrefillFp8::all());
    assert_eq!(calls.len(), plain.len(), "the same launches, but for the bit");
    assert!(calls.iter().any(|c| !c.0) && calls.iter().all(|&(prefill, _, asks, _)| prefill || !asks), "a step asks");
    for rows in [32, 8] {
        let taken = calls.iter().filter(|&&(_, r, _, takes)| r == rows && takes).count();
        assert_eq!(taken, TAKEN, "the pass of {rows} rows");
    }
    assert!(calls.iter().any(|&(prefill, _, asks, _)| prefill && !asks), "the drafter and the two narrow matrices");
    assert_eq!(mode, Mode::Lossy);
    assert!(off.rows != on.rows && off.keys != on.keys, "K04's FP8 path changed nothing");
    assert!(off.checkpoints.iter().zip(&on.checkpoints).all(|(a, b)| a.0 == b.0 && a.1 != b.1) && !off.checkpoints.is_empty());
    assert_ne!(off_first.scores, on_first.scores);

    // Each class for itself is another setting, and none of them does nothing: the last mixer's state has all of them
    // in it.
    let mut seen = vec![off, on];
    for class in Fp8Class::ALL {
        let m = Model::open(with(PrefillFp8::of(&[class])));
        m.run(&prompt, 1);
        let state = m.state_of(0, prompt.len() - 1);
        assert!(seen.iter().all(|s| s.checkpoints != state.checkpoints), "{}", class.name());
        seen.push(state);
    }
}

/// The path is left where its rule says, in a whole model as in a call. 992 rows of `mlp.w1` are too few, and the
/// 992 columns of `mlp.w2` are no multiple of 64: both matrices ask, K04 takes neither, and the run is the one without
/// the switch, bit for bit. At 1,024 it takes both.
#[test]
fn a_model_whose_matrices_are_too_small_is_computed_as_without_the_switch() {
    let (prompt, classes) = (stream(2, 75), PrefillFp8::of(&[Fp8Class::MlpW1, Fp8Class::MlpW2]));
    for (hidden, taken) in [(992, 0), (1024, 2)] {
        let artifact = made(hidden);
        let run = |prefill_fp8: PrefillFp8| {
            let (calls, watch) = dense_calls();
            let m = Model::open(RigOptions { artifact: Some(artifact.clone()), pause_on: Some(watch), ..with(prefill_fp8) });
            let (got, _) = m.run(&prompt, 4);
            let calls = calls.lock().unwrap().clone();
            let count = |f: fn(&Dense) -> bool| calls.iter().filter(|c| f(c)).count();
            (got, m.state_of(0, prompt.len() - 1), (count(|c| c.2), count(|c| c.3)))
        };
        let ((want, off, none), (got, on, calls)) = (run(PrefillFp8::NONE), run(classes));
        assert_eq!((none, calls), ((0, 0), (2, taken)), "{hidden}: calls that ask, and that are taken");
        assert_eq!(got == want, taken == 0, "{hidden}: the answers");
        assert_eq!(on == off, taken == 0, "{hidden}: the states");
    }
}

/// A prompt of one token has no prefill: its one row is a step's. So the switch has nothing to change, and the steps
/// that follow are the ones they were.
#[test]
fn a_prompt_without_a_prefill_is_answered_as_without_the_switch() {
    let run = |classes| {
        let m = Model::open(with(classes));
        let got = m.run(&[1], 20);
        assert_eq!(m.rig.engine.stats().prefill_passes, 0);
        (got, m.state_of(0, 20))
    };
    assert!(run(PrefillFp8::all()) == run(PrefillFp8::NONE));
}

/// I8 within one setting: the rows of a prompt are the same however it is cut into passes. The lengths lie around the
/// checkpoint grid and around the eight rows from which the path once began: a tail of up to eight rows was then
/// computed in full precision, and an answer depended on where its last pass had started.
#[test]
fn a_prompt_has_one_state_however_its_passes_are_cut() {
    // The rows of a prompt, and the longest passes to read them in.
    const CUTS: [(usize, &[u32]); 9] =
        [(1, &[8]), (2, &[1]), (8, &[7, 1]), (9, &[8, 5]), (17, &[16, 9]), (63, &[62]), (64, &[63, 33]), (65, &[64]), (99, &[91, 13])];
    for (rows, cuts) in CUTS {
        // The last token of a prompt is a step's.
        let prompt = stream(3, rows + 1);
        let read = |max_prefill_rows: u32| {
            let m = Model::open(RigOptions { max_prefill_rows, ..with(PrefillFp8::all()) });
            let (got, _) = m.run(&prompt, 3);
            assert_eq!(m.rig.engine.stats().prefill_passes, rows.div_ceil(max_prefill_rows as usize) as u64);
            (got, m.state_of(0, rows))
        };
        let (want, whole) = read(8192);
        for &cut in cuts {
            let (got, state) = read(cut);
            same_state(&state, &whole, rows, &format!("{rows} rows in passes of {cut}"));
            assert_eq!(got, want, "{rows} rows in passes of {cut}");
        }
    }
}

/// K and the drafts change nothing within a setting: a window's rows are a step's, however many there are.
#[test]
fn windows_of_drafts_emit_what_k0_emits() {
    const MIXED: &[[Draft; 2]] = &[[Right, Right], [Right, Wrong], [Wrong, Right], [Wrong, Wrong], [Natural, Natural]];
    let prompt = stream(4, 38);
    let k0 = Model::open(with(PrefillFp8::all()));
    let (want, _) = k0.run(&prompt, 24);
    for scripted in [true, false] {
        let m = Model::open(RigOptions { default_k: 2, ..with(PrefillFp8::all()) });
        if scripted {
            m.script.set(prompt.len(), &want.tokens, MIXED);
        }
        assert_eq!(m.run(&prompt, 24).0, want, "scripted: {scripted}");
        assert_eq!(m.script.rewritten().0 > 0, scripted, "right drafts were kept");
        same_state(&m.state_of(0, 37), &k0.state_of(0, 37), 37, "the prompt's part");
    }
    // The same through captured graphs, which a hook would keep the engine from making.
    let graphs = rig_with(RigOptions { default_k: 2, ..with(PrefillFp8::all()) });
    assert_eq!(emitted_tokens(&graphs.run(fixed(&prompt, 24))), want.tokens);
    assert!(graphs.engine.stats().graph_programs > 0);
}

/// Behind a cached prefix that prefill passes have computed, a prompt gets what it gets cold: the prefix is that of
/// the prompt before, up to its end or up to the grid, and the rest is a few rows long or many.
#[test]
fn a_prompt_behind_a_cached_prefix_is_the_prompt_read_cold() {
    let first = stream(5, 90);
    for (shared, tail, cached) in [(90, 6, 89), (90, 40, 89), (70, 8, 64), (66, 1, 64)] {
        let prompt = [&first[..shared], &stream(6, tail)].concat();
        let warm = Model::open(with(PrefillFp8::all()));
        warm.run(&first, 1);
        let (got, resumed) = warm.run(&prompt, 4);
        assert_eq!(resumed, cached, "{shared} tokens shared, {tail} new");
        let cold = Model::open(with(PrefillFp8::all()));
        let (want, _) = cold.run(&prompt, 4);
        let what = format!("{tail} tokens behind {cached}");
        assert_eq!(got, want, "{what}");
        let end = prompt.len() - 1;
        same_state(&warm.state_of(warm.slot_of(&prompt), end), &cold.state_of(0, end), end, &what);
    }
}

/// Behind an answer the prefix has rows that steps have computed, in K04's own arithmetic, and those stay as they are:
/// the next turn goes on from them. The same text read cold has the path's rows in their place, so there the two may
/// differ, with the switch and only with it.
#[test]
fn the_rows_of_an_answer_stay_a_steps_rows() {
    for classes in [PrefillFp8::NONE, PrefillFp8::all()] {
        let m = Model::open(with(classes));
        let first = stream(7, 50);
        let (said, _) = m.run(&first, 40);
        let read = [&first[..], &said.tokens[..39]].concat();
        let before = m.state_of(0, read.len());

        let next = [&first[..], &said.tokens, &stream(8, 12)].concat();
        let (got, cached) = m.run(&next, 4);
        assert_eq!(cached, 64, "the last grid position within the answer");
        // I6: nothing is written again up to where the turn resumed.
        let after = m.state_of(0, next.len() - 1);
        let width = before.rows.len() / read.len();
        assert!(after.rows[..64 * width] == before.rows[..64 * width], "{classes}");

        let cold = Model::open(with(classes));
        let (fresh, _) = cold.run(&next, 4);
        let fresh_state = cold.state_of(0, next.len() - 1);
        assert!(fresh_state.rows[..49 * width] == before.rows[..49 * width], "{classes}: the prompt's own rows");
        assert_eq!(fresh_state.rows[50 * width..64 * width] == before.rows[50 * width..64 * width], classes.is_empty(), "{classes}: the answer's rows");
        assert_eq!(fresh.scores == got.scores, classes.is_empty(), "{classes}");
    }
}

/// Beside streams that decode, a prompt is read in short passes, and it shares them with another prompt. Every one
/// of the three requests gets the answer and has the state that it has alone, and the stream's steps stay steps.
#[test]
fn a_prompt_beside_streams_is_the_prompt_alone() {
    let on = Arc::new(AtomicBool::new(true));
    let (calls, mut watch) = dense_calls();
    let mut hold = armed(&on, decode_start());
    let m = Model::open(RigOptions {
        slots: 3,
        interleaved_prefill_rows: Some(8),
        pause_on: Some(Box::new(move |c| {
            watch(c);
            hold(c)
        })),
        ..with(PrefillFp8::all())
    });
    let requests = [ask(&stream(9, 12), 30), ask(&stream(10, 45), 4), ask(&stream(11, 30), 4)];
    let submit = |r: &GenerateRequest| m.rig.engine.submit(r.clone()).unwrap();
    let stream = submit(&requests[0]);
    m.rig.gate.wait_paused();
    let mut running: Vec<Generation> = vec![stream];
    running.extend(requests[1..].iter().map(submit));
    on.store(false, Ordering::SeqCst);
    m.rig.gate.release();
    for (r, g) in requests.iter().zip(running) {
        let got = answer(&g.collect_blocking());
        let alone = Model::open(with(PrefillFp8::all()));
        assert_eq!(got, alone.run(&r.prompt, r.max_new_tokens).0);
        let end = r.prompt.len() - 1;
        same_state(&m.state_of(m.slot_of(&r.prompt), end), &alone.state_of(0, end), end, "beside the others");
    }
    let calls = calls.lock().unwrap();
    let taken: Vec<u32> = calls.iter().filter(|c| c.3).map(|c| c.1).collect();
    // The stream's own prompt was read before anything decoded.
    assert_eq!(taken.iter().max(), Some(&11), "a pass between two steps has eight rows at most");
    assert_eq!(taken.iter().sum::<u32>(), TAKEN as u32 * (11 + 44 + 29), "every row of the three prompts went through the path once");
    assert!(calls.iter().all(|&(prefill, _, asks, _)| prefill || !asks), "a step asks");
}

/// A conversation that lost its slot to another one comes back from the RAM tier, and goes on as one that never lost
/// it: behind its prompt alone it is the text read cold as well, behind an answer it is the same history.
#[test]
fn a_conversation_from_the_ram_tier_goes_on_as_one_that_kept_its_slot() {
    let fp8 = || with(PrefillFp8::all());
    let first = stream(12, 90);
    for (n, tail) in [(1u32, 7usize), (45, 7)] {
        let kept = Model::open(fp8());
        let (said, _) = kept.run(&first, n);
        let next = [&first[..], &said.tokens, &stream(13, tail)].concat();
        let (want, cached) = kept.run(&next, 4);
        assert_eq!(cached, if n == 1 { 89 } else { 128 });

        let m = Model::open(RigOptions { ram_tier: 64 << 20, ..fp8() });
        assert_eq!(m.run(&first, n).0, said);
        // The only slot goes to a text that shares nothing with this one.
        m.run(&stream(14, 100), 2);
        assert!(!m.rig.pool.history(0).starts_with(&first[..1]));
        let (got, resumed) = m.run(&next, 4);
        assert_eq!(resumed, cached, "behind an answer of {n}");
        assert_eq!(got, want, "behind an answer of {n}");
        let end = next.len() - 1;
        same_state(&m.state_of(0, end), &kept.state_of(0, end), end, &format!("behind an answer of {n}"));
        // Without the tier it is read again, and every row of it is a prefill's.
        let none = Model::open(fp8());
        none.run(&first, n);
        none.run(&stream(14, 100), 2);
        assert_eq!(none.run(&next, 4).1, 0);
    }
}

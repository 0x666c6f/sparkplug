//! Muse-Glimmer's program against a scalar reference (`common/muse.rs`), bit for bit: a prompt in passes
//! of any length, decoding, windows of drafts, and an engine that serves one request at a time or four.
//!
//! There are two artifacts of it: one in this engine's 4-bit codes, and one in those of Meta's INT4
//! release, whose reference reads the weights that the codes stand for.
//!
//! `tests/muse.rs` holds each part of the block to what it is for, and the whole to a reference in FP64
//! that rounds where the program does, as closely as FP32 lets it.
mod common;

use std::sync::{Arc, OnceLock};

use common::dense::*;
use common::fixed;
use common::muse::Muse;
use common::slots::{apart, Done, Moment, Options, Slots};
use serde_json::Value;
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::{finish_reason, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::sampler::SamplingParams;
use sparkplug_core::StatePool;
use sparkplug_format::fixture::muse::{self as fx, Oracle, Variant};
use sparkplug_format::fixture::muse_packed::{self, Favourites, Form};
use sparkplug_format::fixture::wide;
use sparkplug_format::MemStore;
use sparkplug_models::model_from_store;

const SEED: u64 = 7;

/// An artifact, and the reference of its checkpoint.
struct Fixture {
    artifact: Vec<u8>,
    store: Arc<MemStore>,
    model: Muse,
}

impl Fixture {
    fn new(artifact: Vec<u8>, model: Muse) -> Fixture {
        let store = Arc::new(MemStore::from_bytes(&artifact).unwrap());
        Fixture { artifact, store, model }
    }
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (checkpoint, report) = fx::build_artifact(dir.path(), SEED, Variant::default()).unwrap();
        Fixture::new(std::fs::read(&report.output).unwrap(), Muse::of_checkpoint(&checkpoint, Elem::Bf16))
    })
}

/// That of the INT4 release, four times as wide.
fn release() -> &'static Fixture {
    static RELEASE: OnceLock<Fixture> = OnceLock::new();
    RELEASE.get_or_init(|| {
        let (dir, tokens) = (tempfile::tempdir().unwrap(), Favourites::None);
        let report = muse_packed::build_artifact(dir.path(), SEED, tokens, false).unwrap().1;
        let weights = muse_packed::write_checkpoint(dir.path(), SEED, tokens, Form::Bf16).unwrap();
        Fixture::new(std::fs::read(&report.output).unwrap(), Muse::of_release(&weights, Elem::Bf16))
    })
}

/// The first `n` tokens of a text, of which there is one for each `seed`. No two begin alike.
fn text(seed: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| (seed * 37 + i * (53 + 2 * seed) + 5) % 480).collect()
}

/// The reference is the model. Without rounding on the way it agrees with transformers' own, and with
/// the FP64 pass that was written from it; with rounding, with that pass when it rounds too.
#[test]
fn the_reference_is_transformers_model() {
    let dir = tempfile::tempdir().unwrap();
    let checkpoint = fx::write_checkpoint(dir.path(), SEED, Variant::default()).unwrap();
    let golden: Value = serde_json::from_str(include_str!("../../sparkplug-format/tests/data/muse_glimmer_ref.json")).unwrap();
    let ints = |key: &str| golden[key].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>();
    let tokens: Vec<TokenId> = ints("tokens").iter().map(|&t| t as TokenId).collect();
    let exact = Muse::of_checkpoint(&checkpoint, Elem::F32).read(&tokens).0;
    let mut worst = 0f64;
    for (p, scores) in ints("positions").into_iter().zip(golden["logits"].as_array().unwrap()) {
        for (id, z) in ints("ids").into_iter().zip(scores.as_array().unwrap()) {
            worst = worst.max((exact[p][id] as f64 - z.as_f64().unwrap()).abs());
        }
    }
    eprintln!("the reference against transformers {}: at most {worst:.1e} on scores within ±20", golden["commit"]);
    assert!(worst < 1e-4, "{worst}");

    for (rows, bf16) in [(Elem::F32, false), (Elem::Bf16, true)] {
        let got = if bf16 { fixture().model.read(&tokens).0 } else { exact.clone() };
        let want = Oracle { missing: None, bf16 }.logits(&checkpoint, &tokens).unwrap();
        let far = |(a, b): (&Vec<f32>, &Vec<f64>)| a.iter().zip(b).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        let off: Vec<f64> = got.iter().zip(&want).map(far).collect();
        let worst = |n: usize| off[..n].iter().copied().fold(0.0, f64::max);
        eprintln!("{rows:?} rows against FP64: at most {:.1e} over {} tokens, {:.1e} over the first eight", worst(40), off.len(), worst(8));
        // Sooner or later a sum in FP32 falls on the other side of a rounding to BF16, and every token that
        // sees that row is then as far off as BF16 rows are apart.
        let (early, late) = if bf16 { (1e-4, 1.0) } else { (1e-3, 1e-3) };
        assert!(worst(8) < early && worst(40) < late, "{rows:?}: {off:?}");
    }
}

/// The artifact is the checkpoint: a reference that reads the one says what a reference of the other says.
#[test]
fn the_artifact_holds_the_checkpoints_model() {
    for f in [fixture(), release()] {
        let tokens = text(0, 24);
        let ((a, kept), (b, rows)) = (f.model.read(&tokens), Muse::of_artifact(f.store.as_ref()).read(&tokens));
        assert!(a.iter().zip(&b).all(|(a, b)| same_bits(a, b)));
        assert!(kept.rows(24) == rows.rows(24));
    }
}

/// A prompt of any length and in passes of any length: the scores a pass leaves and the KV rows of the slot.
#[test]
fn a_prompt_is_the_reference_in_whatever_passes() {
    for (f, lengths) in [(fixture(), 1..=60), (release(), 1..=20)] {
        let tokens = text(1, 60);
        let (want, kept) = f.model.read(&tokens);
        for n in lengths {
            let mut s = Seam::new(&f.artifact);
            let got = s.prefill(&tokens[..n]);
            assert!(same_bits(&got, &want[n - 1]), "a prompt of {n}: up to {} off", apart(&got, &want[n - 1]));
            assert!(s.kv_rows(0, n as u64) == kept.rows(n), "a prompt of {n}: the KV rows");
        }
        for pass in [1, 3, 7, 8, 9, 16, 31] {
            let (mut s, mut p) = (Seam::new(&f.artifact), 0);
            for chunk in tokens.chunks(pass) {
                let got = s.prefill_at(p as u64, chunk);
                p += chunk.len();
                assert!(same_bits(&got, &want[p - 1]), "passes of {pass}, up to position {p}: up to {} off", apart(&got, &want[p - 1]));
            }
            assert!(s.kv_rows(0, p as u64) == kept.rows(p), "passes of {pass}: the KV rows");
        }
    }
}

/// Decoding from the second token on, one row a step or in windows of drafts: the scores of every row.
#[test]
fn decoding_is_the_reference_at_every_position() {
    for f in [fixture(), release()] {
        let tokens = text(2, 97);
        let (want, kept) = f.model.read(&tokens);
        for rows in [1, 4, 16] {
            let mut s = Seam::new(&f.artifact);
            s.prefill(&tokens[..1]);
            for (i, window) in tokens[1..].chunks(rows).enumerate() {
                let p = 1 + i * rows;
                for (r, got) in s.window(p as u64, window, None).iter().enumerate() {
                    assert!(same_bits(got, &want[p + r]), "row {r} of {rows} at {p}: up to {} off", apart(got, &want[p + r]));
                }
            }
            assert!(s.kv_rows(0, 97) == kept.rows(97), "windows of {rows}: the KV rows");
        }
    }
}

/// The tokens a slot holds here.
const CAPACITY: usize = 192;

fn slots(max_prefill_rows: u32, concurrency: u32) -> Slots {
    slots_of(fixture().store.clone(), max_prefill_rows, concurrency)
}

fn slots_of(store: Arc<MemStore>, max_prefill_rows: u32, concurrency: u32) -> Slots {
    let arch = model_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    Slots::open(store, arch, Options { concurrency, max_prefill_rows, capacity: CAPACITY as u32, ..Default::default() })
}

/// The reference's greedy answer to `prompt`.
fn greedy(prompt: &[TokenId], n: usize) -> Vec<TokenId> {
    let (model, mut cache) = (&fixture().model, Default::default());
    let mut scores = prompt.iter().map(|&t| model.step(&mut cache, t)).last().unwrap();
    let mut said = vec![argmax(&scores)];
    while said.len() < n {
        scores = model.step(&mut cache, said[said.len() - 1]);
        said.push(argmax(&scores));
    }
    said
}

/// Holds a request to the reference: the program chose each token from the reference's scores, and the
/// slot held the reference's KV rows of everything the request had read.
fn check(model: &Muse, what: &str, request: &GenerateRequest, done: &Done) {
    let read = done.read(request);
    let (scores, kept) = model.read(&read);
    done.check_answer(what, request, CAPACITY, &scores);
    assert!(done.seen.kv == kept.rows(read.len()), "{what}: the KV rows");
}

/// The same for each of `requests` to the fixture.
fn check_all(what: &str, requests: &[GenerateRequest], done: &[Done]) {
    check_all_of(&fixture().model, what, requests, done);
}

fn check_all_of(model: &Muse, what: &str, requests: &[GenerateRequest], done: &[Done]) {
    assert_eq!(requests.len(), done.len());
    for (i, (r, d)) in requests.iter().zip(done).enumerate() {
        check(model, &format!("{what}, request {i} in slot {}", d.seen.slot), r, d);
    }
}

/// Requests of `(prompt, answer)` lengths, each about a text of its own.
fn requests(lengths: &[(usize, u32)]) -> Vec<GenerateRequest> {
    lengths.iter().zip(0..).map(|(&(prompt, answer), seed)| fixed(&text(seed, prompt), answer)).collect()
}

/// Four requests at a time, and the same ones one after another. Their prompts and answers are of all
/// lengths, so slots leave the batch while others go on.
#[test]
fn one_request_at_a_time_or_four_is_the_reference() {
    let requests = requests(&[(3, 60), (17, 24), (41, 33), (90, 12)]);
    for (f, at_a_time) in [(fixture(), 1), (fixture(), 4), (release(), 1), (release(), 4)] {
        let s = slots_of(f.store.clone(), 512, at_a_time);
        let done = s.run_all(requests.clone());
        check_all_of(&f.model, &format!("{at_a_time} at a time"), &requests, &done);
        assert_eq!(s.engine.stats().max_active, at_a_time);
        assert!(done.iter().all(|d| d.batch() == at_a_time), "{:?}", done.iter().map(Done::batch).collect::<Vec<_>>());
    }
}

/// So it is as wide as the released model, in a layer that slides and turns and in one that does neither.
#[test]
fn at_the_released_widths_four_requests_are_the_reference_too() {
    at_the_released_widths(RecipeId::INT4);
}

#[test]
fn at_the_released_widths_the_releases_codes_are_the_reference_too() {
    at_the_released_widths(RecipeId::PACKED_INT4);
}

fn at_the_released_widths(recipe: RecipeId) {
    let store = Arc::new(MemStore::from_bytes(&wide::artifact(&wide::muse(), recipe, SEED).unwrap()).unwrap());
    let (model, requests) = (Muse::of_artifact(store.as_ref()), requests(&[(1, 2), (2, 1), (3, 1), (1, 3)]));
    let s = slots_of(store, 2, 4);
    let done = s.run_all(requests.clone());
    check_all_of(&model, &format!("as wide as the released model, {}", recipe.name()), &requests, &done);
    assert_eq!(s.engine.stats().max_active, 4);
}

/// Prompts are read in passes of 16 tokens, and between two passes every slot that decodes takes a step.
/// Three requests join the first at moments of its answer.
#[test]
fn prompts_are_read_in_passes_beside_slots_that_decode() {
    let (s, requests) = (slots(16, 4), requests(&[(12, 80), (150, 20), (9, 50), (100, 30)]));
    let held = [15, 18, 22].map(|n| s.hold(move |m| m == Moment::Commits(0, n)));
    let mut running = vec![s.submit(requests[0].clone())];
    for (held, r) in held.into_iter().zip(&requests[1..]) {
        held.wait();
        running.push(s.submit(r.clone()));
    }
    let done: Vec<Done> = running.into_iter().map(|r| s.finish(r)).collect();
    check_all("in passes", &requests, &done);

    let commits = s.commits();
    let passes: Vec<usize> = (0..commits.len()).filter(|&i| commits[i].0 == 1 && commits[i].1 <= 150).collect();
    let ends: Vec<_> = passes.iter().map(|&i| commits[i].1).collect();
    assert!(ends[..9] == [16, 32, 48, 64, 80, 96, 112, 128, 144] && ends.ends_with(&[150]), "{ends:?}");
    for between in passes.windows(2) {
        assert!(commits[between[0]..between[1]].iter().any(|c| c.0 == 0), "between two passes the first request takes a step: {commits:?}");
    }
}

/// Ten requests in four slots. Whoever gets a slot finds the rows of another text in it, most of them of a
/// longer one than its own; one text fills its slot to the end, and some end with a stop token.
#[test]
fn a_slot_serves_one_text_after_another_and_none_shows_in_the_next() {
    let mut requests = requests(&[(120, 100), (60, 8), (70, 30), (90, 3), (7, 25), (3, 44), (33, 40), (1, 20), (40, 40), (2, 31)]);
    for i in [2, 6, 8] {
        let answer = greedy(&requests[i].prompt, 12);
        requests[i].stop_token_ids.push(answer[5 + i % 5]);
    }
    let s = slots(512, 4);
    let done = s.run_all(requests.clone());
    check_all("ten in four slots", &requests, &done);
    assert_eq!(done[0].seen.history.len(), CAPACITY);
    assert_eq!(done.iter().filter(|d| finish_reason(&d.events) == Some(FinishReason::Stop)).count(), 3);
    assert!(done.iter().all(|d| d.seen.restored == 0), "no two texts begin alike");
    let shorter = (4..10).filter(|&i| done[..i].iter().any(|d| d.seen.slot == done[i].seen.slot && d.seen.history.len() > done[i].seen.history.len()));
    assert!(shorter.count() >= 4, "{:?}", done.iter().map(|d| (d.seen.slot, d.seen.history.len())).collect::<Vec<_>>());
}

/// What a slot has read of a text is not read again: another request copies it out of the slot while its
/// own request goes on there, and the next turn of a conversation finds it where it was left.
#[test]
fn a_text_goes_on_from_what_any_slot_has_read_of_it() {
    let s = slots(16, 4);
    let system = text(20, 70);
    let ask = |seed: u32, n: usize| [system.as_slice(), &text(seed, n)].concat();
    let first = [fixed(&ask(21, 8), 40), fixed(&ask(22, 5), 12), fixed(&ask(23, 30), 20), fixed(&ask(24, 1), 9)];
    let held = s.hold(|m| m == Moment::Commits(0, 90));
    let mut running = vec![s.submit(first[0].clone())];
    held.wait();
    running.extend(first[1..].iter().map(|r| s.submit(r.clone())));
    drop(held);
    let turns: Vec<Done> = running.into_iter().map(|r| s.finish(r)).collect();
    check_all("the first turn", &first, &turns);
    assert_eq!(turns.iter().map(|d| d.seen.restored).collect::<Vec<_>>(), [0, 70, 70, 70]);
    assert_eq!(s.pool.stats().forks, 3);

    // All but the last token of an answer were read when it ended.
    let next = |(d, r): (&Done, &GenerateRequest)| fixed(&[r.prompt.as_slice(), &d.tokens, &text(30, 11)].concat(), 14);
    let second: Vec<GenerateRequest> = turns.iter().zip(&first).map(next).collect();
    let done = s.run_all(second.clone());
    check_all("the second turn", &second, &done);
    for (before, after) in turns.iter().zip(&done) {
        assert_eq!((after.seen.slot, after.seen.restored as usize), (before.seen.slot, before.seen.history.len()));
    }
    assert_eq!(s.pool.stats().forks, 3);
}

/// A request that is cancelled, while its prompt is read or while it answers, leaves the others alone. Its
/// slot keeps what it had read, and the same request goes on from there.
#[test]
fn a_cancelled_request_leaves_the_batch_and_nothing_else() {
    let (s, requests) = (slots(16, 4), requests(&[(10, 40), (120, 30), (12, 60), (40, 25)]));
    let held = [(1, 48), (2, 30)].map(|(request, n)| (request, s.hold(move |m| m == Moment::Commits(request, n))));
    let running = s.submit_all(requests.clone());
    for (request, held) in held {
        held.wait();
        running[request].generation.cancel();
    }
    let done: Vec<Done> = running.into_iter().map(|r| s.finish(r)).collect();
    for i in [0, 3] {
        check(&fixture().model, &format!("beside cancelled ones, request {i}"), &requests[i], &done[i]);
    }
    for (i, read) in [(1, 48), (2, 30)] {
        let seen = &done[i].seen;
        assert_eq!((finish_reason(&done[i].events), seen.history.len()), (Some(FinishReason::Cancelled), read));
        assert!(seen.kv == fixture().model.read(&seen.history).1.rows(read), "the rows of cancelled request {i}");
    }
    let again = [requests[1].clone(), requests[2].clone()];
    let done = s.run_all(again.to_vec());
    check_all("again", &again, &done);
    // The second prompt is shorter than what was read of its text: its last token is read once more.
    assert_eq!(done.iter().map(|d| d.seen.restored).collect::<Vec<_>>(), [48, 11]);
}

/// A greedy request, one whose tokens K14 draws, and two that want logprobs, for which the host chooses:
/// greedily for one, and hotter than K14 draws for the other.
#[test]
fn each_request_of_a_batch_is_sampled_as_it_asks() {
    let mut requests = requests(&[(30, 40), (12, 40), (25, 40), (8, 40)]);
    let drawn = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.01, seed: 5, ..Default::default() };
    requests[1].sampling = drawn.clone();
    requests[2].logprobs = Some(255);
    requests[3].sampling = SamplingParams { temperature: 1.3, seed: 6, ..drawn };
    requests[3].logprobs = Some(4);
    let s = slots(512, 4);
    let done = s.run_all(requests.clone());
    check_all("sampled", &requests, &done);
    assert!(done.iter().all(|d| d.batch() == 4));
    let other = |i: usize| greedy(&requests[i].prompt, 40) != done[i].tokens;
    assert!(other(1) && other(3) && !other(0) && !other(2), "draws are not all the best token");
}

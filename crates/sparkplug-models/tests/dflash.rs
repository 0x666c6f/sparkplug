//! Meta's DFlash-2 drafter beside Muse-Glimmer (docs/MUSE_W7.md §4): its scalar reference
//! (`common/dflash.rs`) against the code it was released with, the program against the reference, bit for
//! bit, and an engine that says the same with drafts and without.
mod common;

use std::sync::{Arc, OnceLock};

use common::dense::*;
use common::dflash::{kv_rows, Context, Dflash};
use common::fixed;
use common::muse::{Cache, Muse};
use common::slots::{apart, Done, Moment, Options, Slots};
use serde_json::Value;
use sparkplug_core::arch::{BoundArch, Drafter, HeadMode, ModelArch, PrefillRows, StepPart, StepShape};
use sparkplug_core::backend::{MemClass, SpkStepCtl};
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::{Event, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::sampler::SamplingParams;
use sparkplug_core::StatePool;
use sparkplug_format::fixture::muse_packed::{self as fx, Favourites, Form};
use sparkplug_format::fixture::{wide, VOCAB};
use sparkplug_format::MemStore;
use sparkplug_grammar::{Grammar, GrammarOptions, SpecGrammarSession, VocabMaskIndex};
use sparkplug_models::{model_from_store, DenseArch};

const SEED: u64 = 7;
/// Of the drafter: rows of a block, the last token's included.
const BLOCK: usize = fx::drafter::BLOCK;

/// The fixture's artifact, with the drafter, and the references of the checkpoints that it was made from.
struct Fixture {
    artifact: Vec<u8>,
    store: Arc<MemStore>,
    model: Muse,
    drafter: Dflash,
}

fn fixture(favourites: Favourites) -> &'static Fixture {
    static FIXTURES: [OnceLock<Fixture>; 3] = [const { OnceLock::new() }; 3];
    FIXTURES[favourites as usize].get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = fx::build_artifact(dir.path(), SEED, favourites, true).unwrap();
        let artifact = std::fs::read(&report.output).unwrap();
        let store = Arc::new(MemStore::from_bytes(&artifact).unwrap());
        let (model, drafter) = references(dir.path(), favourites, Elem::Bf16);
        Fixture { artifact, store, model, drafter }
    })
}

/// They read the checkpoints with the weights that the codes stand for.
fn references(dir: &std::path::Path, favourites: Favourites, rows: Elem) -> (Muse, Dflash) {
    let model = Muse::of_release(&fx::write_checkpoint(dir, SEED, favourites, Form::Bf16).unwrap(), rows);
    (model, Dflash::of_checkpoint(&fx::write_drafter(dir, SEED, Form::Bf16).unwrap()))
}

/// The first `n` tokens of a text, of which there is one for each `seed`. No two begin alike.
fn text(seed: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| (seed * 37 + i * (53 + 2 * seed) + 5) % 480).collect()
}

/// A text, and what the references make of it.
struct Known {
    tokens: Vec<TokenId>,
    scores: Vec<Vec<f32>>,
    cache: Cache,
    context: Context,
}

fn known(f: &Fixture, tokens: Vec<TokenId>) -> Known {
    let (scores, cache, context) = f.drafter.read_all(&f.model, &tokens);
    Known { tokens, scores, cache, context }
}

/// Without rounding on the way, the reference drafts what the released code drafts, and from the same rows
/// and scores. A loop around it that keeps the drafts which the model says too goes in the same steps.
#[test]
fn the_reference_is_the_released_code() {
    let golden: Value = serde_json::from_str(include_str!("data/dflash2_ref.json")).unwrap();
    let ints = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>();
    let ids = |v: &Value| ints(v).into_iter().map(|t| t as TokenId).collect::<Vec<_>>();
    let dir = tempfile::tempdir().unwrap();
    let (model, drafter) = references(dir.path(), Favourites::Four, Elem::F32);

    let tokens = ids(&golden["tokens"]);
    let context = drafter.read_all(&model, &tokens).2;
    let mut worst = [0f64; 2];
    for block in golden["blocks"].as_array().unwrap() {
        let start = block["start"].as_u64().unwrap() as usize;
        let got = drafter.draft(&model, &context.first(start), tokens[start], BLOCK - 1);
        for (worst, (got, want, at)) in worst.iter_mut().zip([(&got.rows, &block["rows"], &golden["columns"]), (&got.scores, &block["scores"], &golden["ids"])])
        {
            for (got, want) in got.iter().zip(want.as_array().unwrap()) {
                let off = ints(at).into_iter().zip(want.as_array().unwrap()).map(|(i, want)| (got[i] as f64 - want.as_f64().unwrap()).abs());
                *worst = off.fold(*worst, f64::max);
            }
        }
        assert_eq!(got.drafts, ids(&block["drafts"]), "a block at {start}: {:?}", got.leads);
    }
    eprintln!("the reference against the released code {}: at most {:.1e} on a row, {:.1e} on a score", golden["dflash"], worst[0], worst[1]);
    assert!(worst[0] < 1e-4 && worst[1] < 1e-3, "{worst:?}");

    let (text, prompt) = (ids(&golden["text"]), golden["prompt"].as_u64().unwrap() as usize);
    let (_, mut cache, mut context) = drafter.read_all(&model, &text[..prompt - 1]);
    let mut read = |token: TokenId, context: &mut Context| {
        let outputs = model.outputs(&mut cache, token);
        drafter.read(&model, context, &outputs);
        argmax(&model.scores(outputs.last().unwrap()))
    };
    let mut said = text[..prompt].to_vec();
    said.push(read(said[prompt - 1], &mut context));
    let mut emitted = vec![];
    while said.len() < text.len() {
        let start = said.len() - 1;
        let drafts = drafter.draft(&model, &context, said[start], BLOCK.min(text.len() - start) - 1).drafts;
        for n in 0.. {
            said.push(read(said[start + n], &mut context));
            if said.len() == text.len() || drafts.get(n) != Some(&said[start + n + 1]) {
                break;
            }
        }
        emitted.push(said.len() - 1 - start);
    }
    assert_eq!((said, emitted), (text, ints(&golden["emitted"])));
}

/// The artifact is the two checkpoints: references that read the one say what those of the others say.
#[test]
fn the_artifact_holds_the_checkpoints_drafter() {
    let f = fixture(Favourites::None);
    let (model, drafter) = (Muse::of_artifact(f.store.as_ref()), Dflash::of_artifact(f.store.as_ref()));
    let k = known(f, text(0, 20));
    let (scores, cache, context) = drafter.read_all(&model, &k.tokens);
    assert!(scores.iter().zip(&k.scores).all(|(a, b)| same_bits(a, b)));
    let row = row_bytes(f);
    assert!(kv_rows(&cache, &context, 20, row) == kv_rows(&k.cache, &k.context, 20, row));
    let [got, want] = [(&model, &drafter, &context), (&f.model, &f.drafter, &k.context)].map(|(m, d, c)| d.draft(m, c, 99, BLOCK - 1));
    assert!(got.scores.iter().zip(&want.scores).all(|(a, b)| same_bits(a, b)));
    assert_eq!(got.drafts, want.drafts);
}

fn row_bytes(f: &Fixture) -> usize {
    DenseArch::from_store(f.store.as_ref()).unwrap().state_geometry().kv_row_bytes as usize
}

/// What the drafter adds to the architecture: windows of up to seven drafts, and rows for its K and V.
#[test]
fn an_artifact_with_the_drafter_has_windows_and_longer_kv_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (_, alone) = fx::build_artifact(dir.path(), SEED, Favourites::None, false).unwrap();
    let alone = DenseArch::from_store(&MemStore::from_bytes(&std::fs::read(&alone.output).unwrap()).unwrap()).unwrap();
    let both = DenseArch::from_store(fixture(Favourites::None).store.as_ref()).unwrap();
    let of = |a: &DenseArch| (a.spec().max_k, a.spec().max_window_k, a.state_geometry().kv_row_bytes);
    // Five layers of 2 · 2 · 32 elements; one such layer of nothing; two layers of 2 · 4 · 32.
    assert_eq!((of(&alone), of(&both)), ((0, 0, 1280), (7, 7, 1280 + 256 + 1024)));
    let d = both.dims.drafter.as_ref().unwrap();
    assert_eq!((d.max_drafts(), d.kv.model_layers, d.kv.layers, d.kv.first), (7, 10, 5, 3));
}

/// Reads `prompt` as the engine does: all but its last token in passes of `pass` tokens, and the control
/// block is ready for the step that reads the last.
fn read_prompt(s: &mut Seam, prompt: &[TokenId], pass: usize) {
    let (&last, before) = prompt.split_last().unwrap();
    for (start, chunk) in (0..).step_by(pass).zip(before.chunks(pass)) {
        s.pass(start, chunk, true);
    }
    let position = before.len() as u64;
    let mut ctl = SpkStepCtl { position, context_len: position, rows: 1, ..Default::default() };
    ctl.window_ids[0] = last;
    s.set_ctl(&ctl);
}

/// The step over the last token of a prompt, after which the host says `next`. Then `n` drafts.
fn first_token(s: &mut Seam, next: TokenId, n: u8) {
    let step = |part| StepShape { entries: 1, k: 0, head: HeadMode::Full, part, drafter: Drafter::Draft(n) };
    s.bound.emit_step(step(StepPart::TargetOnly), &mut s.b).unwrap();
    s.write_tokens(s.bound.outputs().sampled, &[next]);
    s.bound.emit_step(step(StepPart::DraftOnly), &mut s.b).unwrap();
}

/// Holds what the last program left to the references: the text so far is `start` tokens of `k`, the next
/// is at hand, and behind it `n` drafts, which were chosen from the reference's scores.
fn check(what: &str, f: &Fixture, k: &Known, s: &mut Seam, start: usize, n: usize) {
    let ctl = s.ctl();
    assert_eq!((ctl.position, ctl.window_ids[0]), (start as u64, k.tokens[start]), "{what}");
    let want = f.drafter.draft(&f.model, &k.context.first(start), k.tokens[start], n);
    let at = s.scratch.get("dflash.logits").unwrap();
    for (r, (got, want)) in s.scores_at(at, n).iter().zip(&want.scores).enumerate() {
        assert!(same_bits(got, want), "{what}: draft {r} of {n} at {start}: scores up to {} off", apart(got, want));
    }
    assert_eq!(ctl.window_ids[1..=n], want.drafts, "{what}: {n} drafts at {start}");
    assert!(s.kv_rows(0, start as u64) == kv_rows(&k.cache, &k.context, start, row_bytes(f)), "{what}: the KV rows of {start} tokens");
}

/// Blocks of every length, at every kind of place: before, at and after the edge of the drafter's window of
/// 12 and the model's of 8, and after prompts that were read in passes of any length.
#[test]
fn a_block_is_the_references_wherever_it_starts_and_however_long_it_is() {
    let f = fixture(Favourites::Four);
    let k = known(f, text(3, 48));
    let cases =
        (1..=7).map(|n| (20, 512, n)).chain([(1, 512, 7), (2, 1, 7), (5, 2, 7), (8, 3, 6), (11, 4, 7), (12, 512, 7), (13, 5, 7), (30, 7, 3), (47, 16, 7)]);
    for (start, pass, n) in cases {
        let mut s = Seam::new(&f.artifact);
        read_prompt(&mut s, &k.tokens[..start], pass);
        first_token(&mut s, k.tokens[start], n as u8);
        assert!(same_bits(&s.logits(1)[0], &k.scores[start - 1]), "a prompt of {start} in passes of {pass}");
        check(&format!("a prompt of {start} in passes of {pass}"), f, &k, &mut s, start, n);
    }
}

/// Windows of which all drafts are kept, some, or none, one after the other. The host chooses the tokens, so
/// that the text is the known one, in two ways: after the model's part of a step, as for a request that it
/// samples, and after a whole step whose tokens were others, as when K14 cannot draw one.
#[test]
fn whatever_a_window_keeps_the_next_block_is_the_references() {
    let f = fixture(Favourites::Four);
    let k = known(f, text(4, 60));
    // Drafts in the window, how many of them are kept, drafts of the block after it. The first window is the
    // prompt's last token.
    let windows = [(0, 0, 7), (7, 7, 7), (7, 0, 3), (3, 1, 7), (0, 0, 7), (7, 4, 1), (1, 1, 5), (5, 3, 7), (7, 6, 2), (2, 2, 4)];
    for once_more in [false, true] {
        let mut s = Seam::new(&f.artifact);
        read_prompt(&mut s, &k.tokens[..10], 4);
        let mut at = 9;
        for (drafts, kept, next) in windows {
            let what = format!("{kept} of {drafts} drafts at {at}, {}", if once_more { "sampled once more" } else { "sampled by the host" });
            let mut ctl = s.ctl();
            (ctl.rows, ctl.k_drafts) = (1 + drafts as u32, drafts as u32);
            for i in 1..=drafts {
                ctl.window_ids[i] = if i <= kept { k.tokens[at + i] } else { (k.tokens[at + i] + 1) % 480 };
            }
            s.set_ctl(&ctl);
            let step = |part| StepShape { entries: 1, k: drafts as u8, head: HeadMode::Full, part, drafter: Drafter::Draft(next as u8) };
            s.bound.emit_step(step(if once_more { StepPart::Whole } else { StepPart::TargetOnly }), &mut s.b).unwrap();
            for (r, got) in s.logits(1 + kept).iter().enumerate() {
                assert!(same_bits(got, &k.scores[at + r]), "{what}: row {r}");
            }
            // What the model said is the known text as far as the drafts were right, and then another token.
            let sampled: Vec<TokenId> = (0..=drafts).map(|r| k.tokens[at + r + 1]).collect();
            s.write_tokens(s.bound.outputs().sampled, &sampled);
            s.set_ctl(&ctl);
            s.bound.emit_step(step(StepPart::DraftOnly), &mut s.b).unwrap();
            assert_eq!(s.ctl().n_acc as usize, kept, "{what}");
            at += kept + 1;
            check(&what, f, &k, &mut s, at, next);
        }
        assert_eq!(at, 43);
    }
}

/// Windows that somebody else drafts, along a chain and in a tree: what they keep is moved in whole rows of
/// the longer arena.
#[test]
fn other_windows_are_sequential_decoding_beside_the_drafter() {
    chain_windows_are_decoding(&fixture(Favourites::Four).artifact);
    tree_windows_are_decoding(&fixture(Favourites::Four).artifact);
}

/// The tokens a slot holds here.
const CAPACITY: usize = 192;

fn slots(f: &Fixture, max_prefill_rows: u32, concurrency: u32) -> Slots {
    let arch = model_from_store(f.store.as_ref(), &RouterConfig::default()).unwrap();
    Slots::open(f.store.clone(), arch, Options { concurrency, max_prefill_rows, capacity: CAPACITY as u32, ..Default::default() })
}

/// Tokens that each program of a request said: the first one's, and then a step's.
fn said(done: &Done) -> Vec<usize> {
    done.events.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

/// Holds a request to the references: each token was chosen from the model's scores, and the slot held the
/// KV rows of everything the request had read.
fn check_request(what: &str, f: &Fixture, request: &GenerateRequest, done: &Done) {
    let scores = check_slot(what, f, request, done);
    done.check_answer(what, request, CAPACITY, &scores);
}

/// A request's slot held the references' KV rows, the model's and the drafter's, of everything the request
/// had read. Returns the model's scores behind each of those tokens.
fn check_slot(what: &str, f: &Fixture, request: &GenerateRequest, done: &Done) -> Vec<Vec<f32>> {
    let read = done.read(request);
    let (scores, cache, context) = f.drafter.read_all(&f.model, &read);
    assert!(done.seen.history == read, "{what}: what the slot has read");
    assert!(done.seen.kv == kv_rows(&cache, &context, read.len(), row_bytes(f)), "{what}: the KV rows");
    scores
}

fn sampled(temperature: f32, min_p: f32) -> SamplingParams {
    SamplingParams { temperature, top_k: 64, top_p: 0.95, min_p, seed: 5, ..Default::default() }
}

/// With drafts the text is the same, whoever chooses its tokens and however good the drafts are: from a
/// drafter that never guesses right to one that always does. No step says more than its input's successor
/// and seven drafts.
#[test]
fn a_text_is_the_same_with_drafts_and_without() {
    // Greedy; drawn by K14; drawn by the host, as Muse-Glimmer's own settings are, which have no min-p.
    let choices = [SamplingParams::greedy(), sampled(0.8, 0.01), sampled(0.8, 0.0)];
    for favourites in [Favourites::None, Favourites::Four, Favourites::One] {
        let f = fixture(favourites);
        for (i, sampling) in choices.iter().enumerate() {
            let request = |k: u8| GenerateRequest { k: Some(k), sampling: sampling.clone(), ..fixed(&text(5 + i as u32, 14), 50) };
            let alone = slots(f, 512, 1).run(request(0));
            assert_eq!(said(&alone), vec![1; 50]);
            let mut programs = vec![];
            for k in [1, 3, 7, 12] {
                let done = slots(f, 512, 1).run(request(k));
                let what = format!("{favourites:?}, temperature {}, min-p {}, K = {k}", sampling.temperature, sampling.min_p);
                assert_eq!(done.tokens, alone.tokens, "{what}");
                check_request(&what, f, &request(k), &done);
                assert!(said(&done).iter().all(|&n| n <= 1 + k.min(7) as usize), "{what}: {:?}", said(&done));
                programs.push(said(&done).len());
            }
            eprintln!("{favourites:?}, temperature {}: 50 tokens in {programs:?} programs at K = 1, 3, 7, 12", sampling.temperature);
            assert_eq!(programs[2], programs[3], "seven drafts are the most");
            match favourites {
                Favourites::None => assert!(programs[2] > 40, "{programs:?}"),
                Favourites::Four => assert!(programs[2] < 40, "{programs:?}"),
                // The first token, six steps of eight, and one more.
                Favourites::One => assert!(programs[2] <= 9 && programs[1] <= 15 && programs[0] <= 27, "{programs:?}"),
            }
        }
    }
}

/// Requests of `(prompt, answer)` lengths with `k` drafts, each about a text of its own.
fn requests(lengths: &[(usize, u32)], k: u8) -> Vec<GenerateRequest> {
    lengths.iter().zip(0..).map(|(&(prompt, answer), seed)| GenerateRequest { k: Some(k), ..fixed(&text(seed, prompt), answer) }).collect()
}

/// Four requests at a time and in passes of a few tokens. The more of them decode, the fewer drafts each
/// gets, and the last one alone has seven.
#[test]
fn requests_side_by_side_draft_each_for_itself() {
    let f = fixture(Favourites::Four);
    let requests = requests(&[(3, 90), (30, 12), (17, 25), (50, 40)], 7);
    let s = slots(f, 16, 4);
    let done = s.run_all(requests.clone());
    for (i, (r, d)) in requests.iter().zip(&done).enumerate() {
        check_request(&format!("request {i} of four"), f, r, d);
    }
    assert!(done.iter().all(|d| d.batch() == 4));
    let most = said(&done[0]).into_iter().max();
    assert!(most > Some(2), "{:?}", done.iter().map(said).collect::<Vec<_>>());
}

/// A schema holds the text of an answer, and the drafts change none of it. The engine cuts a block at a
/// draft that the schema has no use for, draws a token again that it does not allow, and writes drafts of
/// its own where only one text can follow. Behind each of these the next block starts from the rows of the
/// text, as behind any other.
#[test]
fn an_answer_held_to_a_schema_is_the_same_with_drafts_and_without() {
    let f = fixture(Favourites::Four);
    // The first 256 tokens are the bytes, but the favourites are what a string is made of, and its end.
    let mut vocab: Vec<Vec<u8>> = (0..VOCAB).map(|t| u8::try_from(t).map_or(vec![], |byte| vec![byte])).collect();
    for (token, byte) in Favourites::TOKENS.into_iter().zip(*b"abc\"") {
        vocab[byte as usize].clear();
        vocab[token as usize] = vec![byte];
    }
    let schema = r#"{"type": "object", "properties": {"text": {"type": "string", "maxLength": 24}, "count": {"type": "integer", "minimum": 0,
        "maximum": 99999}, "sure": {"type": "boolean"}}, "required": ["text", "count", "sure"], "additionalProperties": false}"#;
    let (grammar, index) = (Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap()), Arc::new(VocabMaskIndex::new(&vocab)));
    let choices = [SamplingParams::greedy(), sampled(0.8, 0.01), sampled(0.8, 0.0)];
    let requests = |k: u8| -> Vec<GenerateRequest> {
        let held = || SpecGrammarSession::new(&grammar, &index, &[fx::EOS[0]]);
        let request = |(sampling, seed): (&SamplingParams, u32)| GenerateRequest {
            k: Some(k),
            sampling: sampling.clone(),
            constraint: Some(Box::new(held())),
            ..GenerateRequest::greedy(text(seed, 14), 120)
        };
        choices.iter().zip(9..).map(request).collect()
    };

    let s = slots(f, 512, 1);
    let alone: Vec<Done> = requests(0).into_iter().map(|r| s.run(r)).collect();
    for done in &alone {
        let (end, tokens) = done.tokens.split_last().unwrap();
        let json: Vec<u8> = tokens.iter().flat_map(|&t| vocab[t as usize].clone()).collect();
        let value: Value = serde_json::from_slice(&json).unwrap();
        assert!(*end == fx::EOS[0] && value["text"].is_string() && value["count"].is_u64() && value["sure"].is_boolean(), "{value}");
        eprintln!("{value}");
    }
    let mut programs = vec![];
    for (k, concurrency) in [(1, 1), (3, 1), (7, 1), (7, 3)] {
        let s = slots(f, 512, concurrency);
        let done = s.run_all(requests(k));
        for (i, (request, done)) in requests(k).iter().zip(&done).enumerate() {
            let what = format!("request {i}, K = {k}, {concurrency} at a time");
            assert_eq!(done.tokens, alone[i].tokens, "{what}");
            check_slot(&what, f, request, done);
        }
        let stats = s.engine.stats();
        assert!(stats.redrawn > 0 && stats.forced_accepted > 0, "K = {k}, {concurrency} at a time: {stats:?}");
        programs.push(done.iter().map(|d| said(d).len()).sum::<usize>());
    }
    let tokens: usize = alone.iter().map(|d| d.tokens.len()).sum();
    eprintln!("{tokens} tokens in {programs:?} programs at K = 1, 3, 7, and 7 with three at a time");
    assert!(programs[0] < tokens && programs[1] < programs[0] && programs[2] < programs[1], "{programs:?} for {tokens} tokens");
}

/// Another turn goes on in the slot where the last one ended, and another request copies what it shares with
/// a slot. Both have the drafter's rows with the model's, and the first block after them is the reference's.
#[test]
fn a_prefix_brings_the_drafters_rows_along() {
    let f = fixture(Favourites::Four);
    let s = slots(f, 16, 2);
    let first = requests(&[(70, 30)], 7).remove(0);
    let held = s.hold(|m| m == Moment::Commits(0, 70));
    let running = s.submit(first.clone());
    held.wait();
    let fork = GenerateRequest { prompt: [&first.prompt[..64], &text(9, 9)].concat(), max_new_tokens: 20, ..first.clone() };
    let beside = s.submit(fork.clone());
    drop(held);
    let (done, forked) = (s.finish(running), s.finish(beside));
    check_request("the first turn", f, &first, &done);
    check_request("a request with the same beginning", f, &fork, &forked);
    // The engine reads the last token that both have again: with other drafters its row is made with the token
    // after it. This one's is not, so that costs one row and changes nothing.
    assert_eq!((forked.seen.restored, s.pool.stats().forks), (63, 1));

    let next = GenerateRequest { prompt: [first.prompt.as_slice(), &done.tokens, &text(8, 11)].concat(), ..first };
    let turn = s.run(next.clone());
    check_request("the second turn", f, &next, &turn);
    assert_eq!((turn.seen.slot, turn.seen.restored as usize), (done.seen.slot, done.seen.history.len()));
}

/// A request without drafts leaves nothing for the drafter. One that comes after it in the same text drafts
/// from what there is, and says what it would say anyway.
#[test]
fn a_prefix_that_was_read_without_the_drafter_costs_drafts_and_no_tokens() {
    let f = fixture(Favourites::Four);
    let without = requests(&[(40, 10)], 0).remove(0);
    let with = |prompt| GenerateRequest { prompt, max_new_tokens: 40, k: Some(7), ..without.clone() };
    let s = slots(f, 512, 1);
    let done = s.run(without.clone());
    let next = with([without.prompt.as_slice(), &done.tokens, &text(8, 3)].concat());
    let (after, alone) = (s.run(next.clone()), slots(f, 512, 1).run(next.clone()));
    assert_eq!((after.seen.restored, alone.seen.restored), (49, 0));
    assert_eq!(after.tokens, alone.tokens);
    let read = after.read(&next);
    let (scores, cache, context) = f.drafter.read_all(&f.model, &read);
    after.check_answer("after a request without drafts", &next, CAPACITY, &scores);
    let (row, model) = (row_bytes(f), 1280);
    let want = kv_rows(&cache, &context, read.len(), row);
    for (p, (got, want)) in after.seen.kv.chunks(row).zip(want.chunks(row)).enumerate() {
        assert!(got[..model] == want[..model] && (got[model..] == want[model..]) == (p >= 49), "the KV row of position {p}");
    }
}

/// One layer of the drafter and two of the model, as wide as the released ones.
#[test]
fn at_the_released_widths_the_drafter_is_the_reference_too() {
    let artifact = wide::artifact(&wide::muse_with_drafter(), RecipeId::PACKED_INT4, SEED).unwrap();
    let store = Arc::new(MemStore::from_bytes(&artifact).unwrap());
    let (model, drafter) = (Muse::of_artifact(store.as_ref()), Dflash::of_artifact(store.as_ref()));
    let f = Fixture { artifact, store, model, drafter };
    let k = known(&f, text(1, 5));
    let mut s = Seam::new(&f.artifact);
    read_prompt(&mut s, &k.tokens[..3], 2);
    first_token(&mut s, k.tokens[3], 2);
    assert!(same_bits(&s.logits(1)[0], &k.scores[2]));
    check("as wide as the released drafter", &f, &k, &mut s, 3, 2);
}

/// What the program cannot do is refused before anything is launched.
#[test]
fn what_there_is_no_drafter_or_no_kernel_for_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (_, alone) = fx::build_artifact(dir.path(), SEED, Favourites::None, false).unwrap();
    let mut alone = Seam::new(&std::fs::read(&alone.output).unwrap());
    let step = |k, drafter| StepShape { entries: 1, k, head: HeadMode::Full, part: StepPart::Whole, drafter };
    let rows = PrefillRows { start: 0, len: 1, checkpoints: Default::default(), ring_in: 0, ring_out: 0, mtp: true };
    let nothing = "this dense artifact has no drafter";
    let Seam { b, bound, .. } = &mut alone;
    for refused in [bound.emit_prefill(rows, b), bound.emit_step(step(0, Drafter::Track), b), bound.emit_step(step(0, Drafter::Draft(1)), b)] {
        assert!(refused.unwrap_err().to_string().contains(nothing));
    }

    let mut s = Seam::new(&fixture(Favourites::None).artifact);
    read_prompt(&mut s, &text(0, 3), 512);
    let e = s.bound.emit_step(step(0, Drafter::Draft(8)), &mut s.b).unwrap_err().to_string();
    assert!(e.contains("8 drafts (at most 7)"), "{e}");
    let e = s.bound.emit_step(step(8, Drafter::Off), &mut s.b).unwrap_err().to_string();
    assert!(e.contains("K = 8 (at most 7)"), "{e}");

    // A device without the kernels: with drafts, and without.
    let mut device = AsDevice::new(true);
    use sparkplug_core::backend::Backend;
    device.alloc(64, MemClass::Scratch).unwrap();
    let own = "copy_rows (K19), qkv_append (K15), attend_block (K16), grouped_conv (K19), select_drafts (K19)";
    let release =
        "qk_norm (K15), attend_window (K16), linear_gate (K03), softcap (K13), embed_packed (K01), centered_norm (K02), linear_packed (K03), head_packed (K13)";
    let e = s.bound.emit_step(step(0, Drafter::Draft(7)), &mut device).unwrap_err().to_string();
    assert!(e.contains(&format!("{release}, {own} on a device")), "{e}");
    let e = s.bound.emit_step(step(0, Drafter::Off), &mut device).unwrap_err().to_string();
    assert!(e.contains(&format!("{release} on a device")), "{e}");
}

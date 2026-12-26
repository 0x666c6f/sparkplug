//! Chats with Qwen4-35B-A3B: its tokenizer and its chat format as an artifact has them, against the release's
//! own encoder and parser, and whole conversations through the engine.
#[path = "common/chat.rs"]
mod chat;
mod common;

use chat::*;
use common::dense::same_bits;
use common::qwen4::{fp8, Reference, SEED};
use common::slots::{Options, Seen};
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::ids::RecipeId;
use sparkplug_format::chat::json::Json;
use sparkplug_format::chat::ChatFormat;
use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::fixture::qwen4 as fx;

fn speaker() -> Speaker {
    Speaker::of(fp8().as_ref())
}

/// A conversation is written as `encoding_qwen4.py` writes it, and every message of the assistant is read
/// back as that file's own parser reads it.
#[test]
fn conversations_are_written_and_read_as_the_release_does() {
    conversations_are_the_releases(&speaker(), Which::Mini);
}

#[test]
fn every_special_token_comes_back() {
    special_tokens_come_back(&speaker());
}

/// Four conversations side by side, with thoughts, calls and results: the model reads and writes them turn by
/// turn as the reference reads the whole, and each turn goes on from what its slot has read of the ones before.
#[test]
fn chats_go_through_the_engine() {
    let model = Reference::fp8(Elem::Bf16);
    let slots = model.slots(Options { capacity: 1024, ..Default::default() });
    chats_go_through(&speaker(), &slots, &conversations(ChatFormat::Qwen4)[..4], |text, from| model.scores(text, from), Seen::kept);
}

/// A client can have the thoughts of answered questions left out. The next question then does not go on from
/// what the slot has read: it goes back to before the first of those thoughts, and reads all that came after
/// them again. With the thoughts, it goes on from the last position that is kept.
#[test]
fn a_question_without_the_thoughts_before_it_goes_back_to_before_them() {
    let (s, model) = (speaker(), Reference::fp8(Elem::Bf16));
    // Calls, their results and an answer; then another question.
    let chat = &conversations(ChatFormat::Qwen4)[1];
    let turns = s.turns(chat);
    let without = Json::parse(&chat.request.dump().replacen('{', r#"{"chat_template_kwargs": {"preserve_thinking": false}, "#, 1)).unwrap();
    let forgetful: Vec<Turn> = [1, 4, 6].map(|at| s.turn(&without, at).unwrap()).to_vec();
    assert_eq!(forgetful[..2], turns[..2], "the thoughts since the last question stay");
    for (asked, back) in [(&turns[2], false), (&forgetful[2], true)] {
        let slots = model.slots(Options { capacity: 1024, ..Default::default() });
        let mut before = Seen::default();
        for (i, turn) in [&turns[0], &turns[1], asked].into_iter().enumerate() {
            let request = s.request(&turn.prompt);
            let done = slots.run_all_saying(vec![(request.clone(), turn.answer.clone())]).remove(0);
            // The first prompt ends where the first thought begins.
            let stays = if i == 2 && back { turns[0].prompt.len() } else { before.history.len() };
            assert_eq!((done.seen.slot, done.seen.restored), (0, before.kept_within(stays)), "turn {i}, back: {back}");
            assert!(i == 0 || done.seen.restored >= stays as u64 / 64 * 64);
            let text = done.read(&request);
            let want = model.read(&text);
            assert!(done.seen.logits.iter().zip(&want.scores[turn.prompt.len() - 1..]).all(|(a, b)| same_bits(a, b)), "turn {i}, back: {back}");
            model.check_slot(&format!("turn {i}, back: {back}"), &want, &done);
            before = done.seen;
        }
    }
}

/// The released tokenizer, put into an artifact by the converter: its ids are those of the release's own code,
/// and a model with as many rows takes them in and says them.
#[test]
fn the_released_vocabulary_goes_through_an_artifact_if_present() {
    let Some(release) = release(ChatFormat::Qwen4) else { return };
    let dir = tempfile::tempdir().unwrap();
    let checkpoint = fx::write_checkpoint(dir.path(), SEED, Form::Fp8).unwrap();
    with_the_vocabulary_of(&release, &checkpoint);
    let store = converted(&checkpoint, RecipeId::FP8);
    let s = Speaker::of(store.as_ref());
    assert_eq!(s.ends, [248_046, 248_044]);
    conversations_are_the_releases(&s, Which::Released);
    special_tokens_come_back(&s);
    let model = Reference::of(store, Elem::Bf16);
    let slots = model.slots(Options { slots: 1, concurrency: 1, capacity: 256, ..Default::default() });
    chats_go_through(&s, &slots, &conversations(ChatFormat::Qwen4)[..1], |text, from| model.scores(text, from), Seen::kept);
}

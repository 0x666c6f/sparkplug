//! Chats with Muse-Glimmer-1.5-30B: its tokenizer and its chat format as an artifact has them, against the
//! release's own template and parser, and whole conversations through the engine.
#[path = "common/chat.rs"]
mod chat;
mod common;

use std::sync::{Arc, OnceLock};

use chat::*;
use common::muse::{Cache, Muse};
use common::slots::{Options, Slots};
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::{finish_reason, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::Tokenizer;
use sparkplug_format::chat::json::Json;
use sparkplug_format::chat::ChatFormat;
use sparkplug_format::fixture::muse as fx;
use sparkplug_format::MemStore;
use sparkplug_models::model_from_store;

const SEED: u64 = 7;

struct Fixture {
    store: Arc<MemStore>,
    model: Muse,
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = fx::write_checkpoint(dir.path(), SEED, fx::Variant::default()).unwrap();
        Fixture { store: converted(&checkpoint, RecipeId::INT4), model: Muse::of_checkpoint(&checkpoint, Elem::Bf16) }
    })
}

fn speaker() -> Speaker {
    Speaker::of(fixture().store.as_ref())
}

fn slots(store: &Arc<MemStore>, o: Options) -> Slots {
    Slots::open(store.clone(), model_from_store(store.as_ref(), &RouterConfig::default()).unwrap(), o)
}

/// The scores after each token of a text from the one at `from` on.
fn scores(model: &Muse, text: &[TokenId], from: usize) -> Vec<Vec<f32>> {
    let mut cache = Cache::default();
    text.iter().map(|&t| model.step(&mut cache, t)).enumerate().filter_map(|(i, scores)| (i >= from).then_some(scores)).collect()
}

/// A conversation is written as `chat_template.jinja` writes it, and every message of the assistant is read
/// back as transformers reads it by the release's `response_template`.
#[test]
fn conversations_are_written_and_read_as_the_release_does() {
    conversations_are_the_releases(&speaker(), Which::Mini);
}

#[test]
fn every_special_token_comes_back() {
    special_tokens_come_back(&speaker());
}

/// Four conversations side by side, with thoughts, calls and results: the model reads and writes them turn by
/// turn as the reference reads the whole, and each turn goes on from everything its slot has read.
#[test]
fn chats_go_through_the_engine() {
    let slots = slots(&fixture().store, Options { capacity: 3072, ..Default::default() });
    chats_go_through(
        &speaker(),
        &slots,
        &conversations(ChatFormat::MuseGlimmer)[..4],
        |text, from| scores(&fixture().model, text, from),
        |seen| seen.history.len() as u64,
    );
}

/// The engine knows one token that ends a text, the first of the artifact's: `<|end_of_text|>`. A turn ends with
/// the other, `<|eot|>`, and only if the request says so. A message inside a turn ends with neither.
#[test]
fn a_turn_ends_where_the_request_says_a_turn_ends() {
    let s = speaker();
    // Thoughts, a word to the user, two calls: four messages.
    let turn = &s.turns(&conversations(ChatFormat::MuseGlimmer)[1])[0];
    let special = |name: &str| s.tokenizer.special(name).unwrap();
    let (end, eot, eom) = (special("<|end_of_text|>"), special("<|eot|>"), special("<|eom|>"));
    assert_eq!((s.ends.as_slice(), turn.answer.last(), turn.answer.iter().filter(|t| **t == eom).count()), (&[end, eot][..], Some(&eot), 3));
    let says = [turn.answer.as_slice(), &[5, 6, end, 7]].concat();
    let asked = s.request(&turn.prompt);
    let unasked = GenerateRequest { stop_token_ids: Default::default(), ..asked.clone() };
    let slots = slots(&fixture().store, Options { capacity: 3072, ..Default::default() });
    let done = slots.run_all_saying(vec![(asked, says.clone()), (unasked, says.clone())]);
    assert!(done[0].tokens == turn.answer && done[1].tokens == says[..says.len() - 1]);
    assert!(done.iter().all(|d| finish_reason(&d.events) == Some(FinishReason::Stop)));
}

/// The template names a result after the last call of the whole conversation that has its id. So a server that
/// gives a later call an id it has used before renames the older result: the history is another text from
/// there on, and nothing after that place is cached.
#[test]
fn an_id_that_comes_back_renames_an_older_result() {
    let s = speaker();
    let chat = |id: &str| {
        let call = |id: &str, name: &str| {
            format!(r#"{{"role": "assistant", "tool_calls": [{{"id": "{id}", "function": {{"name": "{name}", "arguments": "{{}}"}}}}]}}"#)
        };
        let (first, then) = (call("call_0", "now"), call(id, "get_weather"));
        let result = r#"{"role": "tool", "tool_call_id": "call_0", "content": "12:30"}"#;
        Json::parse(&format!(r#"{{"messages": [{{"role": "user", "content": "Hi"}}, {first}, {result}, {then}]}}"#)).unwrap()
    };
    let (fresh, again) = (chat("call_1"), chat("call_0"));
    assert!(s.turn(&fresh, 3).is_some() && s.turn(&again, 3).is_none());
    let text = |chat: &Json| s.text(&s.ids(chat, 4, false).unwrap());
    let named = |name: &str| format!(r#"tool {name}<tool_output name="{name}">"#);
    assert!(text(&fresh).contains(&named("now")) && text(&again).contains(&named("get_weather")));
    assert!(!text(&again).contains(&named("now")));
}

/// The released tokenizer, put into an artifact by the converter: its ids are those of the release's own code,
/// and a model with as many rows takes them in and says them.
#[test]
fn the_released_vocabulary_goes_through_an_artifact_if_present() {
    let Some(release) = release(ChatFormat::MuseGlimmer) else { return };
    let dir = tempfile::tempdir().unwrap();
    let checkpoint = fx::write_checkpoint(dir.path(), SEED, fx::Variant::default()).unwrap();
    with_the_vocabulary_of(&release, &checkpoint);
    let (store, model) = (converted(&checkpoint, RecipeId::INT4), Muse::of_checkpoint(&checkpoint, Elem::Bf16));
    let s = Speaker::of(store.as_ref());
    assert_eq!(s.ends, [200_001, 200_008]);
    conversations_are_the_releases(&s, Which::Released);
    special_tokens_come_back(&s);
    let slots = slots(&store, Options { slots: 1, concurrency: 1, ..Default::default() });
    chats_go_through(&s, &slots, &conversations(ChatFormat::MuseGlimmer)[..1], |text, from| scores(&model, text, from), |seen| seen.history.len() as u64);
}

//! `serve` on a model whose chats are not laid out like Mistral's: the tiny Muse-Glimmer artifact, with its
//! prompts from `sparkplug_format::chat` and two tokens that can end an answer.
mod common;

use common::*;
use serde_json::{json, Value};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::chat::{ChatFormat, Request};
use sparkplug_format::fixture::muse;
use sparkplug_format::{MemStore, Tekken};

#[test]
fn a_model_with_a_chat_format_of_its_own_is_served_in_it() {
    let dir = tempfile::tempdir().unwrap();
    let variant = muse::Variant::default();
    muse::build_artifact(dir.path(), 7, variant).unwrap();
    let artifact = dir.path().join(format!("tiny-muse-{}.splug", variant.tag()));
    let mut serve = bin();
    serve.args(["serve", s(&artifact), "--served-model-name", "muse", "--port", "0", "--max-context", "2048", "--checkpoint-budget", "64MiB"]);
    serve.env("SPARKPLUG_LOG_LEVEL", "info");
    let server = Server::try_start(serve).unwrap_or_else(|(code, log)| panic!("{code:?}\n{log}"));
    let post = |path: &str, body: &Value| {
        let (status, text) = http_post(&server.addr, path, &body.to_string());
        assert_eq!(status, 200, "{text}");
        serde_json::from_str::<Value>(&text).unwrap()
    };

    let chat = json!({"model": "muse", "reasoning_effort": "low", "max_tokens": 4, "temperature": 0,
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello, world!"}]});
    let tokenizer = Tekken::from_store(&MemStore::from_bytes(&std::fs::read(&artifact).unwrap()).unwrap()).unwrap();
    let prompt = ChatFormat::MuseGlimmer.render(&Request::from_json(&chat.to_string()).unwrap()).unwrap().tokens(&tokenizer).unwrap();
    assert_eq!(post("/tokenize", &chat)["tokens"], json!(prompt));

    // Left one token to say, the model says it: either end token is an end, any other is not.
    let mut letter = vec![];
    tokenizer.encode("a", &mut letter);
    for (only, finish, tokens) in [(muse::EOS[0], "stop", 1), (muse::EOS[1], "stop", 1), (letter[0], "length", 4)] {
        let mut ask = chat.clone();
        ask["logit_bias"] = json!({only.to_string(): 100});
        let answer = post("/v1/chat/completions", &ask);
        assert_eq!((&answer["choices"][0]["finish_reason"], &answer["usage"]["completion_tokens"]), (&json!(finish), &json!(tokens)), "{only}: {answer}");
        assert_eq!(answer["usage"]["prompt_tokens"], json!(prompt.len()));
    }
}

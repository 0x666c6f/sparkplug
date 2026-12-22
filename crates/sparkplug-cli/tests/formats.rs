//! `serve` on the models whose chats are not laid out like Mistral's: the tiny Muse-Glimmer and the tiny
//! Qwen4 MoE, with their prompts from `sparkplug_format::chat` and the two tokens that can end an answer.
mod common;

use common::*;
use serde_json::{json, Value};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::chat::{ChatFormat, Request};
use sparkplug_format::fixture::{muse, qwen4};
use sparkplug_format::{MemStore, Tekken};

#[test]
fn a_model_with_a_chat_format_of_its_own_is_served_in_it() {
    let models = [(muse_fixture(), ChatFormat::MuseGlimmer, muse::EOS), (qwen4_fixture(), ChatFormat::Qwen4, [qwen4::TURN_END, qwen4::EOS])];
    for (model, format, ends) in models {
        let artifact = &model.artifact;
        let mut serve = bin();
        serve.args(["serve", s(artifact), "--served-model-name", "tiny", "--port", "0", "--max-context", "2048", "--checkpoint-budget", "64MiB"]);
        serve.env("SPARKPLUG_LOG_LEVEL", "info");
        let server = Server::try_start(serve).unwrap_or_else(|(code, log)| panic!("{format:?}: {code:?}\n{log}"));
        let post = |path: &str, body: &Value| {
            let (status, text) = http_post(&server.addr, path, &body.to_string());
            assert_eq!(status, 200, "{format:?}: {text}");
            serde_json::from_str::<Value>(&text).unwrap()
        };

        let chat = json!({"model": "tiny", "reasoning_effort": "low", "max_tokens": 4, "temperature": 0,
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello, world!"}]});
        let tokenizer = Tekken::from_store(&MemStore::from_bytes(&std::fs::read(artifact).unwrap()).unwrap()).unwrap();
        let prompt = format.render(&Request::from_json(&chat.to_string()).unwrap()).unwrap().tokens(&tokenizer).unwrap();
        assert_eq!(post("/tokenize", &chat)["tokens"], json!(prompt), "{format:?}");

        // Left one token to say, the model says it: either end token is an end, any other is not.
        let mut letter = vec![];
        tokenizer.encode("a", &mut letter);
        for (only, finish, tokens) in [(ends[0], "stop", 1), (ends[1], "stop", 1), (letter[0], "length", 4)] {
            let mut ask = chat.clone();
            ask["logit_bias"] = json!({only.to_string(): 100});
            let answer = post("/v1/chat/completions", &ask);
            let got = (&answer["choices"][0]["finish_reason"], &answer["usage"]["completion_tokens"]);
            assert_eq!(got, (&json!(finish), &json!(tokens)), "{format:?}, {only}: {answer}");
            assert_eq!(answer["usage"]["prompt_tokens"], json!(prompt.len()), "{format:?}");
        }
    }
}

//! `--effort-none hold` (API_AND_CLI.md §6.4): an answer to `reasoning_effort: "none"` has no reasoning, and nothing
//! changes for anybody else.
mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{HeaderValue, Request, StatusCode};
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::request::emitted_tokens;
use sparkplug_core::engine::{Engine, GenerateRequest, KPolicy};
use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};
use sparkplug_server::{router, AppState, EffortNone, ReasoningEffort, ServerConfig};

const RESPONSES: &str = "/v1/responses";
const MESSAGES: &str = "/v1/messages";

fn config(effort_none: EffortNone) -> ServerConfig {
    ServerConfig { effort_none, ..server_config() }
}

/// `body` with these fields besides.
fn with(body: &Value, more: &Value) -> Value {
    let mut all = body.clone();
    all.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    all
}

/// How many of these tokens the request's constraint allows, one after the other. Without one there is no limit.
fn allowed(request: &GenerateRequest, tokens: &[TokenId]) -> usize {
    request.constraint.clone().map_or(tokens.len(), |mut c| c.allowed(tokens))
}

/// Everything the engine is asked, but for the constraint, the marks `without` in the prompt, and the seed, which is
/// another one for every request that names none.
fn beside(request: &GenerateRequest, without: &[TokenId]) -> String {
    let mut request = GenerateRequest { constraint: None, ..request.clone() };
    request.prompt.retain(|token| !without.contains(token));
    request.sampling.seed = 0;
    format!("{request:?}")
}

/// A request to any endpoint. That of the Messages API needs its version.
fn ask_for(path: &str, body: &Value) -> Request<Body> {
    let mut request = to(path, &body.to_string());
    request.headers_mut().insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    request
}

fn weather(strict: bool) -> Value {
    let parameters = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false});
    json!([{"type": "function", "function": {"name": "get_weather", "description": "The weather.", "parameters": parameters, "strict": strict}}])
}

/// The requests that ask for no reasoning, and those that do not, on each endpoint.
fn asks() -> Vec<(&'static str, Value, bool)> {
    let chat = json!({"model": "spark", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8});
    let items = json!({"model": "spark", "input": "hi", "max_output_tokens": 8});
    let mut asks = vec![
        (CHAT, json!({}), false),
        (CHAT, json!({"reasoning_effort": null}), false),
        (CHAT, json!({"reasoning_effort": "low"}), false),
        (CHAT, json!({"reasoning_effort": "high"}), false),
        (CHAT, json!({"reasoning_effort": "max"}), false),
        (CHAT, json!({"reasoning_effort": "none"}), true),
        (CHAT, json!({"reasoning_effort": "none", "stream": true}), true),
        (CHAT, json!({"reasoning_effort": "none", "ignore_eos": true}), true),
        (CHAT, json!({"reasoning_effort": "none", "logprobs": true, "n": 2}), true),
        (CHAT, json!({"reasoning_effort": "none", "x_mtp_k": 0}), true),
        (CHAT, json!({"reasoning_effort": "none", "tools": weather(false)}), true),
        (CHAT, json!({"reasoning_effort": "low", "tools": weather(false)}), false),
        (RESPONSES, json!({}), false),
        (RESPONSES, json!({"reasoning": {"effort": "low"}}), false),
        (RESPONSES, json!({"reasoning": {"effort": "none"}}), true),
        // There, whoever does not ask for thinking wants none.
        (MESSAGES, json!({}), true),
        (MESSAGES, json!({"thinking": {"type": "disabled"}}), true),
        (MESSAGES, json!({"thinking": {"type": "adaptive"}}), false),
        (MESSAGES, json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 2048}), false),
    ];
    for (path, body, _) in &mut asks {
        *body = with(if *path == RESPONSES { &items } else { &chat }, body);
    }
    asks
}

/// Only a server that is told to holds an answer to it, and only one that is to have no reasoning. Behind the prompt of
/// such a one there is an empty section; the rest of what the engine is asked is the same with the setting and without.
#[tokio::test]
async fn only_no_reasoning_is_held_and_only_where_the_server_is_told_to() {
    let (ask, hold) = (scripted(config(EffortNone::Ask)), scripted(config(EffortNone::Hold)));
    let marks = [ask.tok_id("[THINK]"), ask.tok_id("[/THINK]")];
    for (path, body, none) in asks() {
        for rig in [&ask, &hold] {
            let (status, _, text) = call(&rig.app, ask_for(path, &body)).await;
            assert_eq!(status, StatusCode::OK, "{path} {body}: {text}");
        }
        let (as_ever, held) = (ask.source.last(), hold.source.last());
        assert!(as_ever.constraint.is_none(), "{path} {body}");
        assert_eq!(held.constraint.is_some(), none, "{path} {body}");
        assert_eq!(beside(&as_ever, &[]), beside(&held, if none { &marks } else { &[] }), "{path} {body}");
        assert_eq!(held.prompt, [&as_ever.prompt[..], if none { &marks } else { &[] }].concat(), "{path} {body}");
        let any = ask.tok_text("Hi there");
        assert_eq!(allowed(&held, &any), any.len());
        for mark in marks {
            let tokens = [&any[..], &[mark]].concat();
            assert_eq!(allowed(&held, &tokens), tokens.len() - usize::from(none), "{path} {body}");
        }
    }
}

/// The default of the server is as good as the request's own word, and a request's word counts before it.
#[tokio::test]
async fn the_servers_default_can_be_no_reasoning() {
    let rig = scripted(ServerConfig { default_reasoning_effort: Some(ReasoningEffort::None), ..config(EffortNone::Hold) });
    for (fields, held) in [(json!({}), true), (json!({"reasoning_effort": "none"}), true), (json!({"reasoning_effort": "low"}), false)] {
        rig.complete(&body(with(&json!({"messages": [{"role": "user", "content": "hi"}]}), &fields))).await;
        assert_eq!(rig.source.last().constraint.is_some(), held, "{fields}");
    }
}

/// Beside a schema, strict tools and a forced call the rules of these stand, and reasoning is none of the ways on.
#[tokio::test]
async fn it_goes_with_a_format_and_with_tools() {
    let (ask, hold) = (scripted(config(EffortNone::Ask)), scripted(config(EffortNone::Hold)));
    let format =
        json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}});
    let named = json!({"type": "function", "function": {"name": "get_weather"}});
    let user = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 64});
    let think = ask.tok_id("[THINK]");
    let marks = [think, ask.tok_id("[/THINK]")];
    let wrong = ask.ids(&["{\"b\": 1}"]);
    let mut refused = 0;
    // What the answer can be, and whether it could begin with reasoning if nobody held it to none.
    for (fields, says, could_think) in [
        (json!({"response_format": format}), &["{\"a\": 1}"][..], true),
        (json!({"response_format": format, "tools": weather(false)}), &["[TOOL_CALLS]", "get_weather", "[ARGS]", "{}"], true),
        (json!({"tools": weather(true)}), &["[TOOL_CALLS]", "get_weather", "[ARGS]", "{\"city\": \"Oslo\"}"], true),
        (json!({"tools": weather(true)}), &["No."], true),
        (json!({"tools": weather(false), "tool_choice": "required"}), &["get_weather", "[ARGS]", "{}"], false),
        (json!({"tools": weather(true), "tool_choice": named}), &["{\"city\": \"Oslo\"}"], false),
    ] {
        let body = body(with(&user, &fields));
        ask.complete(&body).await;
        hold.complete(&body).await;
        let (as_ever, held) = (ask.source.last(), hold.source.last());
        assert_eq!(beside(&as_ever, &[]), beside(&held, &marks), "{fields}");
        assert!(hold.show(&held.prompt).contains("[/INST][THINK][/THINK]"), "in front of a call that is forced, too: {fields}");
        let says = [ask.ids(says), ask.ids(&["</s>"])].concat();
        assert_eq!((allowed(&as_ever, &says), allowed(&held, &says)), (says.len(), says.len()), "{fields}");
        assert_eq!((allowed(&as_ever, &[think]), allowed(&held, &[think])), (usize::from(could_think), 0), "{fields}");
        // What the request's own rules refuse is refused as ever.
        assert_eq!(allowed(&held, &wrong), allowed(&as_ever, &wrong), "{fields}");
        refused += usize::from(allowed(&held, &wrong) < wrong.len());
        // The masks agree with that at every place of the answer.
        let words = (ask.engine.info().vocab_size as usize).div_ceil(64);
        let mut masks = vec![0; says.len() * words];
        held.constraint.unwrap().masks(&says[..says.len() - 1], &mut masks);
        for (place, (mask, token)) in masks.chunks(words).zip(&says).enumerate() {
            let may = |t: TokenId| mask[t as usize / 64] >> (t % 64) & 1 == 1;
            assert!(may(*token) && !may(think), "{fields}: {place}");
        }
    }
    assert!(refused >= 2, "the schemas of a format and of a strict tool: {refused}");
    // What does not go together is still refused.
    let refused = body(with(&user, &json!({"response_format": {"type": "json_object"}, "ignore_eos": true})));
    assert_eq!(hold.refusal(CHAT, &refused).await, (400, "invalid_value".to_owned(), Some("ignore_eos".to_owned())));
}

/// The next turn begins with the whole of this one, prompt and answer, so that it finds both in the prefix cache: after an
/// answer, after a call and its result, and after an answer that the client had begun.
#[tokio::test]
async fn the_next_turn_begins_with_this_one() {
    let rig = scripted(config(EffortNone::Hold));
    let user = json!({"role": "user", "content": "hi"});
    let call = json!({"role": "assistant", "tool_calls": [
        {"id": "abcdefghi", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]});
    let result = json!({"role": "tool", "tool_call_id": "abcdefghi", "content": "snow"});
    let called = ["[TOOL_CALLS]", "get_weather", "[ARGS]", "{\"city\": \"Oslo\"}", "</s>"];
    let begun = |prefix: bool, text: &str| json!({"role": "assistant", "content": text, "prefix": prefix});
    for (one, says, two) in [
        (json!([user]), &["Hi there", "</s>"][..], json!([user, begun(false, "Hi there"), user])),
        (json!([user]), &called, json!([user, call, result])),
        (json!([user, call, result]), &["Snow", "</s>"], json!([user, call, result, begun(false, "Snow"), user])),
        (json!([user, begun(true, "Hi")]), &[" there", "</s>"], json!([user, begun(false, "Hi there"), user])),
    ] {
        let mut prompts = vec![];
        for messages in [&one, &two] {
            rig.complete(&body(json!({"messages": messages, "tools": weather(false), "reasoning_effort": "none"}))).await;
            prompts.push(rig.show(&rig.source.last().prompt));
        }
        let text = rig.show(&rig.ids(says));
        assert!(prompts[1].starts_with(&format!("{}{text}", prompts[0])), "{prompts:?}: {text}");
    }
}

/// Reasoning that the client has begun itself goes on, and so it can come to its end.
#[tokio::test]
async fn reasoning_that_the_client_has_begun_is_not_held() {
    let rig = scripted(config(EffortNone::Hold));
    let chunk = |closed: bool| json!([{"type": "thinking", "closed": closed, "thinking": "So"}]);
    for (closed, held) in [(false, false), (true, true)] {
        let messages = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": chunk(closed), "prefix": true}]);
        rig.complete(&body(json!({"messages": messages, "reasoning_effort": "none"}))).await;
        let request = rig.source.last();
        assert!(rig.show(&request.prompt).ends_with(if closed { "[/INST][THINK]So[/THINK]" } else { "[/INST][THINK]So" }), "one section, the client's");
        assert_eq!(request.constraint.is_some(), held);
    }
}

/// The tokenizer of the fixture, but `[THINK]` is a token that its model says by itself.
struct Thinks {
    of: Arc<dyn Tokenizer>,
    mark: TokenId,
}

impl Tokenizer for Thinks {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        self.of.encode(text, out);
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        if name == "[THINK]" {
            Some(self.mark)
        } else {
            self.of.special(name)
        }
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        self.of.decode_stream()
    }
    fn is_special(&self, id: TokenId) -> bool {
        id == self.mark || self.of.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.of.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.of.token_bytes(id)
    }
}

/// What the engine says to this prompt by itself.
async fn greedy(engine: &Engine, prompt: Vec<TokenId>, n: u32) -> Vec<TokenId> {
    let request = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, n) };
    let generation = engine.submit(request).unwrap();
    emitted_tokens(&tokio::task::spawn_blocking(|| generation.collect_blocking()).await.unwrap())
}

/// The whole way through the real engine: a model that begins to reason, also behind an empty section, does not where
/// it is held, with drafts and without, greedy and sampled, in one piece and as a stream. The answer that takes its
/// place is the same at every K.
#[tokio::test]
async fn a_model_that_would_reason_does_not() {
    let (engine, tok, _) = engine(EngineOptions { k: 2, k_policy: KPolicy::Fixed, ..Default::default() });
    let tok: Arc<dyn Tokenizer> = Arc::new(tok);
    let mut prompt = vec![tok.special("<s>").unwrap(), tok.special("[INST]").unwrap()];
    tok.encode("hi", &mut prompt);
    prompt.push(tok.special("[/INST]").unwrap());
    let close = tok.special("[/THINK]").unwrap();
    // Tokens that the model says by itself, both to the prompt that only names no effort and behind an empty section
    // that they begin.
    let mut says = greedy(&engine, prompt.clone(), 40).await;
    says.sort_unstable();
    says.dedup();
    let mut marks = vec![];
    for mark in says.into_iter().filter(|&t| !tok.is_special(t)) {
        if greedy(&engine, [&prompt[..], &[mark, close]].concat(), 40).await.contains(&mark) {
            marks.push(mark);
        }
    }
    assert!(!marks.is_empty(), "nothing would have to be refused");
    for mark in marks.into_iter().take(2) {
        let app = |effort_none| {
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(Thinks { of: tok.clone(), mark });
            router(AppState::new(engine.clone(), tokenizer, config(effort_none)))
        };
        let (ask, hold) = (app(EffortNone::Ask), app(EffortNone::Hold));
        let mut greedy_answers = vec![];
        for (temperature, k) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)] {
            let fields = json!({"model": "spark", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 40,
                                "ignore_eos": true, "temperature": temperature, "seed": 5, "x_mtp_k": k});
            let says = |app: axum::Router, fields: Value| async move {
                let (status, _, text) = call(&app, to(CHAT, &fields.to_string())).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                text
            };
            let read = |text: String| serde_json::from_str::<Value>(&text).unwrap();
            if temperature == 0 {
                let v = read(says(ask.clone(), fields.clone()).await);
                assert!(v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap() > 0, "it would reason: {v}");
            }
            let v = read(says(hold.clone(), fields.clone()).await);
            let message = &v["choices"][0]["message"];
            assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], json!(0), "{v}");
            assert!(message.get("reasoning").is_none() && !message["content"].as_str().unwrap().is_empty(), "{v}");
            assert_eq!(v["usage"]["completion_tokens"], json!(40), "`ignore_eos` goes with it");
            if temperature == 0 {
                greedy_answers.push(message["content"].clone());
            }
            let streamed = assemble(&chunks_of(&sse_events(&says(hold.clone(), with(&fields, &json!({"stream": true}))).await)));
            assert_eq!((json!(streamed.content), streamed.reasoning.as_str()), (message["content"].clone(), ""));
        }
        assert!(greedy_answers.windows(2).all(|two| two[0] == two[1]), "{greedy_answers:?}");
    }
    assert!(engine.stats().redrawn > 0, "nothing was refused");
    let state = AppState::new(engine.clone(), tok, config(EffortNone::Hold));
    let (_, _, page) = call(&router(state), get("/metrics")).await;
    let drafted = page.lines().filter(|line| line.starts_with("sparkplug_mtp_drafted_total{")).map(|line| line.rsplit(' ').next().unwrap());
    assert!(drafted.map(|n| n.parse::<f64>().unwrap()).sum::<f64>() > 0.0, "no window had drafts:\n{page}");
}

//! `POST /v1/messages` and `POST /v1/messages/count_tokens`: Anthropic's Messages API over the chat. A request is
//! held to the chat it becomes, a stream to the answer in one piece, and every error to the envelope of this API.
//! What the endpoint shares with the chat has its tests there.
mod common;
#[path = "common/models.rs"]
mod models;

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest, Timings, Usage};
use sparkplug_core::{ByteTokenizer, CacheKey, CacheRetention, EngineError, Rejected, RetentionLimits, Tokenizer};
use sparkplug_server::schema::ReasoningEffort;
use sparkplug_server::{Grammar, Outcome, ServerConfig};

const PATH: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const VERSION: (&str, &str) = ("anthropic-version", "2023-06-01");
/// What a thinking block is signed with: nothing is.
const SIGNATURE: &str = "sparkplug-unsigned";

/// A request with these headers and no others.
fn sent(path: &str, headers: &[(&str, &str)], body: &str) -> Request<Body> {
    let mut request = Request::post(path).header("content-type", "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    request.body(Body::from(body.to_owned())).unwrap()
}

/// The body of a request for an answer: the model, a budget unless `fields` have one, and `fields`.
fn message(fields: Value) -> String {
    body(with(&json!({"max_tokens": 64}), fields))
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn weather() -> Value {
    json!({"name": "get_weather", "description": "Weather in a city",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}})
}

/// The same tool as a chat has it.
fn chat_tool(tool: &Value) -> Value {
    let mut function = json!({"name": tool["name"], "parameters": tool["input_schema"]});
    for name in ["description", "strict"] {
        if let Some(value) = tool.get(name) {
            function[name] = value.clone();
        }
    }
    json!({"type": "function", "function": function})
}

async fn post<T: Tokenizer>(rig: &Rig<T>, path: &str, body: &str) -> (StatusCode, Vec<(String, String)>, Value) {
    let (status, headers, text) = call(&rig.app, sent(path, &[VERSION], body)).await;
    (status, headers, serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}")))
}

/// An answer in one piece, to a request that must succeed.
async fn answer<T: Tokenizer>(rig: &Rig<T>, fields: Value) -> Value {
    let (status, _, v) = post(rig, PATH, &message(fields)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    v
}

/// The `error.type` and the message of an error, after a look at its shape.
fn error_of(v: &Value) -> (String, String) {
    assert_eq!(v["type"], "error", "{v}");
    let mut names: Vec<&String> = v.as_object().unwrap().keys().chain(v["error"].as_object().unwrap().keys()).collect();
    names.sort();
    assert_eq!(names, ["error", "message", "type", "type"], "{v}");
    (v["error"]["type"].as_str().unwrap().to_owned(), v["error"]["message"].as_str().unwrap().to_owned())
}

/// What is wrong with a request: the status, `error.type` and the message.
async fn refusal<T: Tokenizer>(rig: &Rig<T>, path: &str, body: &str) -> (u16, String, String) {
    let (status, headers, v) = post(rig, path, body).await;
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"), "{headers:?}");
    let (kind, message) = error_of(&v);
    (status.as_u16(), kind, message)
}

/// The message of a request that is refused as an invalid one.
async fn invalid<T: Tokenizer>(rig: &Rig<T>, path: &str, body: &str) -> String {
    let (status, kind, message) = refusal(rig, path, body).await;
    assert_eq!((status, kind.as_str()), (400, "invalid_request_error"), "{message}");
    message
}

/// The events of a stream. Each has a name, which its data repeats, and nothing ends with `[DONE]`.
fn events_of(stream: &str) -> Vec<Value> {
    assert!(stream.ends_with("\n\n") && !stream.contains("[DONE]"), "{stream:?}");
    stream
        .split_terminator("\n\n")
        .map(|frame| {
            let (event, data) = frame.split_once('\n').unwrap_or_else(|| panic!("two lines per event: {frame:?}"));
            let name = event.strip_prefix("event: ").unwrap_or_else(|| panic!("no name: {frame:?}"));
            let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap_or_else(|| panic!("no data: {frame:?}"))).unwrap();
            assert_eq!(data["type"], name, "{frame}");
            data
        })
        .collect()
}

/// The message that the events of a stream add up to, as a client puts it together. The events are held to their
/// order on the way: a block begins, goes on and ends before the next one, and the message ends after the last.
fn assembled(events: &[Value]) -> Value {
    let mut message = events[0]["message"].clone();
    assert_eq!(events[0]["type"], "message_start");
    assert_eq!((&message["content"], message.get("stop_reason"), message.get("stop_sequence")), (&json!([]), Some(&Value::Null), Some(&Value::Null)));
    assert_eq!(message["usage"]["output_tokens"], 0);
    let (mut blocks, mut open, mut partial) = (Vec::<Value>::new(), false, String::new());
    let [ending, end] = [&events[events.len() - 2], &events[events.len() - 1]];
    for event in &events[1..events.len() - 2] {
        let last = blocks.len().saturating_sub(1);
        match event["type"].as_str().unwrap() {
            "content_block_start" => {
                assert!(!open && event["index"] == blocks.len(), "{event}");
                blocks.push(event["content_block"].clone());
                (open, partial) = (true, String::new());
            }
            "content_block_delta" => {
                assert!(open && event["index"] == last, "{event}");
                let (block, delta) = (&mut blocks[last], &event["delta"]);
                let (kind, field) = match delta["type"].as_str().unwrap() {
                    "text_delta" => ("text", "text"),
                    "thinking_delta" => ("thinking", "thinking"),
                    "signature_delta" => {
                        assert_eq!(block["type"], "thinking");
                        block["signature"] = delta["signature"].clone();
                        continue;
                    }
                    "input_json_delta" => {
                        assert_eq!(block["type"], "tool_use");
                        partial.push_str(delta["partial_json"].as_str().unwrap());
                        continue;
                    }
                    other => panic!("no such delta: {other}"),
                };
                assert!(block["type"] == kind && block.get("signature").is_none(), "{event} in {block}");
                block[field] = json!(format!("{}{}", block[field].as_str().unwrap(), delta[field].as_str().unwrap()));
            }
            "content_block_stop" => {
                assert!(open && event["index"] == last, "{event}");
                if blocks[last]["type"] == "tool_use" && !partial.is_empty() {
                    blocks[last]["input"] = serde_json::from_str(&partial).unwrap_or_else(|_| json!({"_invalid_json": partial}));
                }
                open = false;
            }
            other => panic!("{other} inside a message"),
        }
    }
    assert!(!open, "the last block is open");
    assert_eq!((&ending["type"], end), (&json!("message_delta"), &json!({"type": "message_stop"})));
    assert_eq!(ending.as_object().unwrap().len(), 3, "{ending}");
    assert_eq!(ending["usage"].as_object().unwrap().len(), 1, "{ending}");
    message["content"] = json!(blocks);
    assert!(ending["delta"]["stop_reason"].is_string(), "{ending}");
    for name in ["stop_reason", "stop_sequence"] {
        message[name] = ending["delta"].get(name).unwrap_or_else(|| panic!("missing {name} in {ending}")).clone();
    }
    message["usage"]["output_tokens"] = ending["usage"]["output_tokens"].clone();
    message
}

/// The events of a stream that ends as it should.
async fn stream<T: Tokenizer>(rig: &Rig<T>, fields: Value) -> Vec<Value> {
    let (status, headers, text) = call(&rig.app, sent(PATH, &[VERSION], &message(with(&fields, json!({"stream": true}))))).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "text/event-stream; charset=utf-8"), "{headers:?}");
    events_of(&text)
}

/// A message without what differs from one to the next: ids, by how long they are.
fn comparable(message: &Value) -> Value {
    let mut m = message.clone();
    m["id"] = json!(m["id"].as_str().unwrap().len());
    for block in m["content"].as_array_mut().unwrap() {
        if let Some(id) = block.get_mut("id") {
            *id = json!(id.as_str().unwrap().len());
        }
    }
    m
}

/// What the engine was asked, all of it, without the number that every constraint has for itself, and without what
/// is worth keeping of it: `cache_control` and `user_id` say that here, and nothing says it in the chat they are held to.
fn asked(r: &GenerateRequest) -> String {
    let text = format!("{:?}", GenerateRequest { retention: CacheRetention::default(), ..r.clone() });
    let mut parts = text.split(", id: ");
    let first = parts.next().unwrap().to_owned();
    parts.fold(first, |all, part| all + part.trim_start_matches(|c: char| c.is_ascii_digit()))
}

/// The request becomes the engine's request that the chat becomes.
async fn as_the_chat(rig: &Rig, own: Value, chat: Value) {
    let common = json!({"seed": 7, "max_tokens": 64});
    answer(rig, with(&common, own.clone())).await;
    let sent = rig.source.last();
    rig.complete(&body(with(&common, chat))).await;
    assert_eq!(asked(&sent), asked(&rig.source.last()), "{own}\n{}", rig.show(&sent.prompt));
}

fn usage(input: usize, written: usize, read: usize, output: usize) -> Value {
    json!({"input_tokens": input, "cache_creation_input_tokens": written, "cache_read_input_tokens": read, "output_tokens": output})
}

// ---------------------------------------------------------------------------------------------
// The answer.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn the_answer_is_a_message() {
    let rig = scripted(server_config());
    rig.say(&[&["It is"], &[" four.", "</s>"]]);
    let (status, headers, text) = call(&rig.app, sent(PATH, &[VERSION], &message(json!({"messages": user("What is two plus two?")})))).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"), "{headers:?}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let id = v["id"].as_str().unwrap();
    assert!(id.starts_with("msg_") && id.len() > 12, "{id}");
    let request = rig.source.last();
    let completion = rig.tok_text("It is").len() + rig.tok_text(" four.").len() + 1;
    assert_eq!(
        v,
        json!({"id": id, "type": "message", "role": "assistant", "model": "spark", "content": [{"type": "text", "text": "It is four."}],
               "stop_reason": "end_turn", "stop_sequence": null, "usage": usage(request.prompt.len(), 0, 0, completion)})
    );
    // In the order of the API's own.
    let order = ["\"id\"", "\"type\"", "\"role\"", "\"model\"", "\"content\"", "\"stop_reason\"", "\"stop_sequence\"", "\"usage\""];
    let places: Vec<usize> = order.iter().map(|name| text.find(name).unwrap()).collect();
    assert!(places.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
    assert_eq!((request.max_new_tokens, request.stream), (64, false));
    assert_eq!(rig.show(&request.prompt), "<s>[INST]What is two plus two?[/INST]");

    // A model that has nothing to say has no block to say it in.
    let v = answer(&rig, json!({"messages": user("?")})).await;
    assert_eq!((&v["content"], &v["stop_reason"], &v["usage"]["output_tokens"]), (&json!([]), &json!("end_turn"), &json!(1)));
    // The model is one of the server's, under any of its names.
    let v = answer(&rig, json!({"model": "nemochonk-nano", "messages": user("?")})).await;
    assert_eq!(v["model"], "nemochonk-nano");
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"stop\"} 3\n"), "{m}");
}

#[tokio::test]
async fn the_thinking_beta_breaks_down_only_the_final_output_count() {
    let rig = scripted(server_config());
    let headers = [VERSION, ("anthropic-beta", "other"), ("anthropic-beta", "a, thinking-token-count-2026-05-13 ,b")];
    let tool = json!({"name": "now", "input_schema": {"type": "object"}});
    let fields = json!({"messages": user("Check the time."), "tools": [tool], "thinking": {"type": "adaptive"}, "cache_control": {"type": "ephemeral"}});
    for script in [
        &["[THINK]", "Let me think.", "[/THINK]", "The answer.", "</s>"][..],
        &["[THINK]", "half"],
        &["[THINK]", "go", "[/THINK]", "[TOOL_CALLS]", "now", "[ARGS]", "{}", "</s>"],
        &["ok", "</s>"],
    ] {
        rig.say(&[script]);
        let chat = rig.complete(&body(json!({"messages": user("Check the time."), "tools": [chat_tool(&tool)]}))).await;
        let output = &chat["usage"]["completion_tokens"];
        let thinking = &chat["usage"]["completion_tokens_details"]["reasoning_tokens"];

        rig.source.script_cached(rig.steps(&[script]), 2);
        let (status, _, text) = call(&rig.app, sent(PATH, &headers, &message(fields.clone()))).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let whole: Value = serde_json::from_str(&text).unwrap();
        let start = usage(0, rig.source.last().prompt.len() - 2, 2, 0);
        let end = json!({"output_tokens": output, "output_tokens_details": {"thinking_tokens": thinking}});
        assert_eq!(whole["usage"], with(&start, end.clone()));

        rig.source.script_cached(rig.steps(&[script]), 2);
        let (_, _, text) = call(&rig.app, sent(PATH, &headers, &message(with(&fields, json!({"stream": true}))))).await;
        let events = events_of(&text);
        assert_eq!(events[0]["message"]["usage"], start);
        let delta = &events[events.len() - 2];
        assert_eq!(delta["type"], "message_delta");
        assert_eq!(delta["usage"], end);
        assert_eq!(delta["delta"]["stop_reason"], whole["stop_reason"]);
    }

    let other = [VERSION, ("anthropic-beta", "thinking-token-count-2026-05-13-extra")];
    let (status, _, text) = call(&rig.app, sent(PATH, &other, &message(fields))).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let answer: Value = serde_json::from_str(&text).unwrap();
    assert!(answer["usage"].get("output_tokens_details").is_none());
}

#[tokio::test]
async fn reasoning_text_and_calls_are_blocks_in_the_order_they_were_written() {
    let rig = scripted(server_config());
    let now = json!({"name": "now", "input_schema": {"type": "object"}});
    let fields = json!({"messages": user("Weather in Paris?"), "tools": [weather(), now], "thinking": {"type": "adaptive"}});
    let steps: &[&[&str]] = &[
        &["[THINK]", "Hm", "[/THINK]", "Let"],
        &[" me see."],
        &["[TOOL_CALLS]", "get_weather", "[ARGS]"],
        &["{\"city\":"],
        &[" \"Paris\"}", "[TOOL_CALLS]", "now", "[ARGS]", "{}", "</s>"],
    ];
    rig.say(steps);
    let v = answer(&rig, fields.clone()).await;
    let ids = [2, 3].map(|i| v["content"][i]["id"].as_str().unwrap().to_owned());
    assert!(ids.iter().all(|id| id.len() == 9) && ids[0] != ids[1], "{ids:?}");
    assert_eq!(
        v["content"],
        json!([{"type": "thinking", "thinking": "Hm", "signature": SIGNATURE}, {"type": "text", "text": "Let me see."},
               {"type": "tool_use", "id": ids[0], "name": "get_weather", "input": {"city": "Paris"}},
               {"type": "tool_use", "id": ids[1], "name": "now", "input": {}}])
    );
    assert_eq!((&v["stop_reason"], &v["stop_sequence"]), (&json!("tool_use"), &Value::Null));
    assert_eq!(v["usage"]["output_tokens"], rig.steps(steps).concat().len());

    // The stream says the same, event by event.
    rig.say(steps);
    let events = stream(&rig, fields).await;
    let start = &events[0]["message"];
    let ids = [9, 13].map(|i| events[i]["content_block"]["id"].clone());
    let block = |index: usize, content: Value| json!({"type": "content_block_start", "index": index, "content_block": content});
    let delta =
        |index: usize, kind: &str, field: &str, text: &str| json!({"type": "content_block_delta", "index": index, "delta": {"type": kind, field: text}});
    let stop = |index: usize| json!({"type": "content_block_stop", "index": index});
    let want = [
        json!({"type": "message_start", "message": {"id": start["id"], "type": "message", "role": "assistant", "model": "spark", "content": [],
               "stop_reason": null, "stop_sequence": null, "usage": usage(rig.source.last().prompt.len(), 0, 0, 0)}}),
        block(0, json!({"type": "thinking", "thinking": ""})),
        delta(0, "thinking_delta", "thinking", "Hm"),
        delta(0, "signature_delta", "signature", SIGNATURE),
        stop(0),
        block(1, json!({"type": "text", "text": ""})),
        delta(1, "text_delta", "text", "Let"),
        delta(1, "text_delta", "text", " me see."),
        stop(1),
        block(2, json!({"type": "tool_use", "id": ids[0], "name": "get_weather", "input": {}})),
        delta(2, "input_json_delta", "partial_json", "{\"city\":"),
        delta(2, "input_json_delta", "partial_json", " \"Paris\"}"),
        stop(2),
        block(3, json!({"type": "tool_use", "id": ids[1], "name": "now", "input": {}})),
        delta(3, "input_json_delta", "partial_json", "{}"),
        stop(3),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, "usage": {"output_tokens": rig.steps(steps).concat().len()}}),
        json!({"type": "message_stop"}),
    ];
    assert_eq!(events, want);
    assert!(start["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(comparable(&assembled(&events)), comparable(&v));
    assert!(rig.source.last().stream);
}

/// The stream as it is written, byte for byte.
#[tokio::test]
async fn a_stream_is_named_events_without_a_last_word() {
    let rig = scripted(server_config());
    rig.say(&[&["Hi", "</s>"]]);
    let (_, _, text) = call(&rig.app, sent(PATH, &[VERSION], &message(json!({"messages": user("Hello"), "stream": true})))).await;
    let id = events_of(&text)[0]["message"]["id"].as_str().unwrap().to_owned();
    let prompt = rig.source.last().prompt.len();
    let want = [
        format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"spark\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt},\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0}}}}}}\n\n"
        ),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n".to_owned(),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n".to_owned(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n".to_owned(),
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":3}}\n\n".to_owned(),
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_owned(),
    ];
    assert_eq!(text, want.concat());
}

#[tokio::test]
async fn a_stream_adds_up_to_the_answer_in_one_piece() {
    let rig = scripted(server_config());
    let tools = json!([weather(), {"name": "f", "input_schema": {"type": "object"}}]);
    let scripts: [&[&[&str]]; 12] = [
        &[&["Yes.", "</s>"]],
        &[&["</s>"]],
        &[&["[THINK]", "Hm.", "[/THINK]", "</s>"]],
        &[&["[THINK]", "Hm."], &[" Well.", "[/THINK]", "It", " is"], &[" so.", "</s>"]],
        &[&["[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": 1}", "[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"]],
        // Arguments that are not JSON, and none at all.
        &[&["[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": ", "</s>"]],
        &[&["A"], &["[TOOL_CALLS]", "f", "[ARGS]", "</s>"]],
        // Python would read the first of these, and JSON has no such number. The others are JSON.
        &[&["[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": NaN}", "</s>"]],
        &[&["[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": 12345678901234567890123, \"y\": \"\\u00e9\"}", "</s>"]],
        &[&["[TOOL_CALLS]", "f", "[ARGS]", " {\"x\":\n[1.50, null]}", "</s>"]],
        // Blanks alone, which are no JSON to a client that reads `partial_json`, and blanks before some.
        &[&["[TOOL_CALLS]", "f", "[ARGS]", " "], &["\n", "</s>"]],
        &[&["[TOOL_CALLS]", "f", "[ARGS]", " "], &["\n", "{\"x\": 1}", "</s>"]],
    ];
    for steps in scripts {
        let fields = json!({"messages": user("q"), "tools": tools, "thinking": {"type": "adaptive"}});
        rig.say(steps);
        let whole = answer(&rig, fields.clone()).await;
        rig.say(steps);
        let events = stream(&rig, fields).await;
        assert_eq!(comparable(&assembled(&events)), comparable(&whole), "{steps:?}");
        let blocks = whole["content"].as_array().unwrap().len();
        assert_eq!(events.iter().filter(|e| e["type"] == "content_block_start").count(), blocks, "{steps:?}");
    }
    // What is no JSON object is said to be none, as it was written: a client that ran `{}` would run something else.
    rig.say(scripts[5]);
    let v = answer(&rig, json!({"messages": user("q"), "tools": tools})).await;
    assert_eq!(v["content"], json!([{"type": "tool_use", "id": v["content"][0]["id"], "name": "f", "input": {"_invalid_json": "{\"x\": "}}]));
    rig.say(scripts[6]);
    let v = answer(&rig, json!({"messages": user("q"), "tools": tools})).await;
    assert_eq!(v["content"][1]["input"], json!({}));
    rig.say(scripts[7]);
    let v = answer(&rig, json!({"messages": user("q"), "tools": tools})).await;
    assert_eq!(v["content"][0]["input"], json!({"_invalid_json": "{\"x\": NaN}"}), "and not {{\"x\": null}}");
}

#[tokio::test]
async fn an_answer_ends_for_one_of_four_reasons() {
    let rig = scripted(server_config());
    let ask = |more: Value| with(&json!({"messages": user("q"), "tools": [weather()]}), more);
    let ended = |v: &Value| (v["stop_reason"].as_str().unwrap().to_owned(), v["stop_sequence"].clone());
    let call: &[&str] = &["[TOOL_CALLS]", "get_weather", "[ARGS]", "{\"city\": \"Paris\"}", "</s>"];
    let two = rig.ids(&["It is so.", " And more"]).len();
    let cases: [(&[&str], Value, &str, Value, Value); 7] = [
        (&["It is so.", "</s>"], json!({}), "end_turn", Value::Null, json!("It is so.")),
        // The budget is spent, or the context.
        (&["It is so.", " And more", " and more", "</s>"], json!({"max_tokens": two}), "max_tokens", Value::Null, json!("It is so. And more")),
        (&["It is"], json!({}), "max_tokens", Value::Null, json!("It is")),
        // The text has one of the request's stop sequences, which is not part of the answer; the first one that it has.
        (&["One. ", "Two. STOP", " Three.", "</s>"], json!({"stop_sequences": ["END", "STOP", "Three"]}), "stop_sequence", json!("STOP"), json!("One. Two. ")),
        (&["One. Tw", "o. Three.", "</s>"], json!({"stop_sequences": ["Three", "Two"]}), "stop_sequence", json!("Two"), json!("One. ")),
        (&["One.", "</s>"], json!({"stop_sequences": ["Two"]}), "end_turn", Value::Null, json!("One.")),
        (call, json!({}), "tool_use", Value::Null, Value::Null),
    ];
    for (steps, more, reason, sequence, text) in cases {
        rig.say(&[steps]);
        let v = answer(&rig, ask(more.clone())).await;
        assert_eq!(ended(&v), (reason.to_owned(), sequence.clone()), "{steps:?}: {v}");
        if !text.is_null() {
            assert_eq!(v["content"], json!([{"type": "text", "text": text}]), "{steps:?}");
        }
        rig.say(&[steps]);
        let events = stream(&rig, ask(more)).await;
        assert_eq!(events[events.len() - 2]["delta"], json!({"stop_reason": reason, "stop_sequence": sequence}), "{steps:?}");
        assert_eq!(comparable(&assembled(&events)), comparable(&v), "{steps:?}");
    }
    // A call that the budget cut short is no call to run: the answer says that it is not whole.
    let cut = &call[..4];
    rig.say(&[cut]);
    let v = answer(&rig, ask(json!({"max_tokens": rig.steps(&[cut]).concat().len()}))).await;
    assert_eq!((ended(&v), &v["content"][0]["type"]), (("max_tokens".to_owned(), Value::Null), &json!("tool_use")));
    // A stop sequence is looked for in the text, not in what the model thinks or calls.
    rig.say(&[&["[THINK]", "STOP", "[/THINK]", "Go.", "</s>"]]);
    let v = answer(&rig, ask(json!({"stop_sequences": ["STOP"], "thinking": {"type": "adaptive"}}))).await;
    assert_eq!(ended(&v), ("end_turn".to_owned(), Value::Null), "{v}");
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"length\"}"), "{m}");
}

/// Three template tokens and 221 bytes that the fixture never merges. Ask for one byte per token.
fn page_request(rig: &Rig, budget: usize) -> Value {
    let a = rig.byte(b'a').to_string();
    json!({
        "messages": user(&"~".repeat(221)), "max_tokens": budget, "x_cache": "bypass",
        "x_mtp_k": 0, "ignore_eos": true, "temperature": 0, "logit_bias": { (a): 100 }
    })
}

/// The full quantum is exercised in engine::toy::pages. Here each slot gets just the page its
/// prompt needs. With 224 input tokens, the first sample reads row 223 and the 33rd reads row 255.
/// Both requests fit the context. Only one can get a second page and spend the whole budget.
async fn page_pair(streaming: bool) {
    let options = EngineOptions { kv_pool: 512, quantum: 0, pause_on: Some(decode_start()), ..Default::default() };
    let rig = real(ServerConfig { keep_alive: Duration::ZERO, ..server_config() }, options);
    let fields = with(&page_request(&rig, 34), json!({"stream": streaming}));
    let (status, _, count) = post(&rig, COUNT, &body(fields.clone())).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], 224);
    assert_eq!(rig.engine.info().max_context, 512);
    let ask = || {
        let (app, request) = (rig.app.clone(), sent(PATH, &[VERSION], &message(fields.clone())));
        tokio::spawn(async move { call(&app, request).await })
    };
    let first = ask();
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let second = ask();
    until("the second message is queued", || rig.engine.stats().queued == 1).await;
    rig.gate.open();

    let mut replies = vec![];
    for task in [first, second] {
        let (status, _, text) = task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{text}");
        replies.push(if streaming { assembled(&events_of(&text)) } else { serde_json::from_str(&text).unwrap() });
    }
    let s = rig.engine.stats();
    assert_eq!((s.max_active, s.waited_for_pages, s.ended_for_pages, s.completed, s.failed, s.generated_tokens), (2, 0, 1, 2, 0, 67));
    replies.sort_by_key(|v| v["usage"]["output_tokens"].as_u64().unwrap());
    for (v, (n, reason)) in replies.iter().zip([(33, "model_context_window_exceeded"), (34, "max_tokens")]) {
        assert_eq!(v["usage"], usage(224, 0, 0, n));
        assert_eq!(v["content"], json!([{"type": "text", "text": "a".repeat(n)}]));
        assert_eq!(v["stop_reason"], reason);
        assert_eq!(v["stop_sequence"], Value::Null);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn messages_distinguish_the_last_page_from_the_last_token() {
    page_pair(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn messages_distinguish_the_last_page_from_the_last_token_in_a_stream() {
    page_pair(true).await;
}

/// With one reader the last 32 tokens all fit. Only a strictly larger budget outlasts the context.
#[tokio::test]
async fn messages_keep_the_budget_on_a_tie_with_the_context() {
    let rig = real(server_config(), EngineOptions { max_context: 256, kv_pool: 512, ..Default::default() });
    for (budget, reason) in [(32, "max_tokens"), (33, "model_context_window_exceeded")] {
        let fields = page_request(&rig, budget);
        let whole = answer(&rig, fields.clone()).await;
        assert_eq!(whole["stop_reason"], reason);
        assert_eq!(whole["usage"], usage(224, 0, 0, 32));
        assert_eq!(comparable(&assembled(&stream(&rig, fields).await)), comparable(&whole));
    }
    assert_eq!(rig.engine.stats().ended_for_pages, 0);
}

#[tokio::test]
async fn messages_keep_stop_and_tool_precedence_with_shared_pages() {
    let rig = scripted_over(server_config(), EngineOptions { kv_pool: 1024, ..Default::default() });
    let call: &[&str] = &["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city":"#, r#""Paris"}"#, "</s>"];
    let cut = &call[..4];
    let n = rig.ids(cut).len();
    for (tokens, budget, reason, stop) in [
        (cut, n + 1, "model_context_window_exceeded", Value::Null),
        (cut, n, "max_tokens", Value::Null),
        (call, 64, "tool_use", Value::Null),
        (&["Yes.", "</s>"][..], 64, "end_turn", Value::Null),
        (&["Yes.STOP"][..], 64, "stop_sequence", json!("STOP")),
    ] {
        let fields = json!({"messages": user("q"), "tools": [weather()], "max_tokens": budget, "stop_sequences": ["STOP"]});
        rig.say(&[tokens]);
        let whole = answer(&rig, fields.clone()).await;
        assert_eq!(whole["stop_reason"], reason, "{whole}");
        assert_eq!(whole["stop_sequence"], stop);
        if tokens == cut {
            assert_eq!(whole["content"][0]["type"], "tool_use");
            assert_eq!(whole["usage"]["output_tokens"], n);
        }
        rig.say(&[tokens]);
        assert_eq!(comparable(&assembled(&stream(&rig, fields).await)), comparable(&whole));
    }
}

// ---------------------------------------------------------------------------------------------
// The request.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn the_system_prompt_is_a_text_or_blocks_of_text() {
    let rig = scripted(server_config());
    let none = json!({"reasoning_effort": "none"});
    let chat = |system: Value| with(&none, json!({"messages": [{"role": "system", "content": system}, {"role": "user", "content": "q"}]}));
    as_the_chat(&rig, json!({"system": "Be brief.", "messages": user("q")}), chat(json!("Be brief."))).await;
    assert!(rig.show(&rig.source.last().prompt).contains("[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"));
    let blocks = json!([{"type": "text", "text": "Be brief."}, {"type": "text", "text": " Be kind.", "cache_control": {"type": "ephemeral"}}]);
    as_the_chat(
        &rig,
        json!({"system": blocks, "messages": user("q")}),
        chat(json!([{"type": "text", "text": "Be brief."}, {"type": "text", "text": " Be kind."}])),
    )
    .await;
    assert!(rig.show(&rig.source.last().prompt).contains("[SYSTEM_PROMPT]Be brief. Be kind.[/SYSTEM_PROMPT]"));
    // None at all.
    for system in [json!(""), json!([]), Value::Null] {
        as_the_chat(&rig, json!({"system": system, "messages": user("q")}), with(&none, json!({"messages": user("q")}))).await;
    }
    for (system, says) in [
        (json!(7), "`system` must be a string or an array of text blocks, not a number"),
        (json!(["Be brief."]), "`system[0]` must be an object, not a string"),
        (json!([{"text": "x"}]), "`system[0].type` is required"),
        (json!([{"type": "text"}]), "`system[0].text` is required"),
        (json!([{"type": "text", "text": 3}]), "`system[0].text` must be a string, not a number"),
        (json!([{"type": "tool_use", "id": "a", "name": "f", "input": {}}]), "`system[0]` is of type \"tool_use\": the system prompt is text"),
        (json!([{"type": "image", "source": {}}]), "`system[0]` is of type \"image\": the model is served for text only"),
    ] {
        assert_eq!(invalid(&rig, PATH, &message(json!({"system": system, "messages": user("q")}))).await, says, "{system}");
    }
}

#[tokio::test]
async fn a_conversation_of_many_turns_is_the_chat_it_would_be() {
    let rig = scripted(server_config());
    let own = json!([
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Two calls.", "signature": SIGNATURE},
            {"type": "text", "text": "Let me look."},
            {"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {"city": "Paris"}},
            {"type": "tool_use", "id": "f5G6h7I8j", "name": "get_weather", "input": {"city": "Rome"}, "cache_control": {"type": "ephemeral"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": "18 degrees"},
            {"type": "tool_result", "tool_use_id": "f5G6h7I8j", "is_error": true,
             "content": [{"type": "text", "text": "no "}, {"type": "text", "text": "such city", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]},
            {"type": "text", "text": "And "}, {"type": "text", "text": "Madrid?"}]},
        {"role": "assistant", "content": "I cannot say."},
        {"role": "user", "content": [{"type": "text", "text": "Why?"}]},
    ]);
    let call =
        |id: &str, city: &str| json!({"id": id, "type": "function", "function": {"name": "get_weather", "arguments": json!({"city": city}).to_string()}});
    let chat = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "assistant", "reasoning_content": "Two calls.", "content": "Let me look.", "tool_calls": [call("a1B2c3D4e", "Paris"), call("f5G6h7I8j", "Rome")]},
        {"role": "tool", "tool_call_id": "a1B2c3D4e", "content": "18 degrees"},
        {"role": "tool", "tool_call_id": "f5G6h7I8j", "content": "Error: no such city"},
        {"role": "user", "content": "And Madrid?"},
        {"role": "assistant", "content": "I cannot say."},
        {"role": "user", "content": "Why?"},
    ]);
    let tools = json!([weather()]);
    as_the_chat(
        &rig,
        json!({"system": "Be brief.", "messages": own, "tools": tools, "thinking": {"type": "enabled", "budget_tokens": 2000}, "max_tokens": 4000}),
        json!({"messages": chat, "tools": [chat_tool(&weather())], "reasoning_effort": "low", "max_tokens": 4000}),
    )
    .await;
    let prompt = rig.show(&rig.source.last().prompt);
    for part in ["[THINK]Two calls.[/THINK]Let me look.", "{\"city\": \"Paris\"}", "18 degrees", "Error: no such city", "And Madrid?", "I cannot say."] {
        assert!(prompt.contains(part), "{part}: {prompt}");
    }
    assert!(prompt.ends_with("[INST]Why?[/INST]"), "{prompt}");
}

/// An instruction in the middle of the conversation, as Claude Code sends them: behind the first question, and behind
/// the results of tools.
#[tokio::test]
async fn a_system_message_in_the_middle_reaches_the_model_where_it_stands() {
    let messages = |blocks: Value| {
        json!([
            {"role": "user", "content": "q"},
            {"role": "system", "content": blocks},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {"city": "Paris"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": "18"}]},
            {"role": "system", "content": "Be quick."},
        ])
    };
    let blocks = json!([{"type": "text", "text": "Linux", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": ", bash"}]);
    let rig = scripted(server_config());
    let v = answer(&rig, json!({"messages": messages(blocks.clone()), "tools": [weather()]})).await;
    let prompt = rig.show(&rig.source.last().prompt);
    let told = |text: &str| format!("<system-reminder>\n{text}\n</system-reminder>");
    assert!(prompt.contains(&format!("[INST]q\n\n{}[/INST][TOOL_CALLS]", told("Linux, bash"))), "{prompt}");
    assert!(prompt.ends_with(&format!("[TOOL_RESULTS]18[/TOOL_RESULTS][INST]{}[/INST]", told("Be quick."))), "{prompt}");
    assert_eq!(
        (&v["usage"]["input_tokens"], &v["usage"]["cache_creation_input_tokens"]),
        (&json!(0), &json!(rig.source.last().prompt.len())),
        "its `cache_control` counts"
    );
    let rig = native(Grammar::Qwen4, server_config());
    answer(&rig, json!({"messages": messages(blocks), "tools": [weather()]})).await;
    let prompt = rig.show(&rig.source.last().prompt);
    assert!(
        prompt.contains("<|im_start|>system\nLinux, bash<|im_end|>") && prompt.contains("<|im_start|>system\nBe quick.<|im_end|><|im_start|>assistant"),
        "{prompt}"
    );
    for (content, says) in [
        (json!(7), "`messages[1].content` must be a string or an array of text blocks, not a number"),
        (json!([{"type": "image", "source": {}}]), "`messages[1].content[0]` is of type \"image\": the model is served for text only"),
        (json!([{"type": "tool_result", "tool_use_id": "x"}]), "`messages[1].content[0]` is of type \"tool_result\": an instruction is text"),
    ] {
        assert_eq!(invalid(&rig, PATH, &message(json!({"messages": messages(content)}))).await, says);
    }
}

/// A request in the shape of those that Claude Code sends, with all that it has besides the conversation.
#[tokio::test]
async fn a_request_of_claude_code_is_taken_as_it_is() {
    let rig = scripted(server_config());
    let bash = json!({"name": "Bash", "description": "Runs a command", "input_schema": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}, "required": ["command"], "additionalProperties": false}});
    let ask = json!({
        "model": "spark", "max_tokens": 32000, "stream": true, "metadata": {"user_id": "{\"device_id\":\"d\",\"session_id\":\"s\"}"},
        "thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "high"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "system": [{"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}}],
        "tools": [bash, {"name": "Placeholder", "description": "", "input_schema": {"type": "object", "properties": {}}, "defer_loading": true}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nx\n</system-reminder>\n"}, {"type": "text", "text": "Read note.txt"}]},
            {"role": "system", "content": [{"type": "text", "text": "# Environment", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm", "signature": SIGNATURE}, {"type": "tool_use", "id": "a1B2c3D4e", "name": "Bash", "input": {"command": "cat note.txt"}},
                {"type": "tool_use", "id": "f5G6h7I8j", "name": "Bash", "input": {"command": "exit 3"}}]},
            {"role": "user", "content": [{"tool_use_id": "a1B2c3D4e", "type": "tool_result", "content": "hello", "is_error": false},
                {"type": "tool_result", "content": "Exit code 3", "is_error": true, "tool_use_id": "f5G6h7I8j", "cache_control": {"type": "ephemeral"}}]},
        ],
    });
    let headers = [VERSION, ("anthropic-beta", "claude-code-20250219,effort-2025-11-24"), ("x-app", "cli"), ("x-api-key", "local-test-key")];
    rig.say(&[&["It says hello.", "</s>"]]);
    let (status, _, text) = call(&rig.app, sent("/v1/messages?beta=true", &headers, &ask.to_string())).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(assembled(&events_of(&text))["content"], json!([{"type": "text", "text": "It says hello."}]));
    let prompt = rig.show(&rig.source.last().prompt);
    assert!(prompt.contains("Read note.txt") && prompt.ends_with("hello[/TOOL_RESULTS][TOOL_RESULTS]Error: Exit code 3[/TOOL_RESULTS]"), "{prompt}");
}

/// What the server answered comes back as it was, and is the same prompt again.
#[tokio::test]
async fn an_answer_can_be_sent_back() {
    let rig = scripted(server_config());
    let tools = json!([{"name": "f", "input_schema": {"type": "object"}}]);
    let scripts: [&[&str]; 3] = [
        &["[THINK]", "Hm.", "[/THINK]", "Let me see.", "[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": 1}", "[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"],
        &["[THINK]", "Hm.", "[/THINK]", "Yes.", "</s>"],
        &["Yes.", "</s>"],
    ];
    for steps in scripts {
        rig.say(&[steps]);
        let said = answer(&rig, json!({"messages": user("q"), "tools": tools, "thinking": {"type": "adaptive"}})).await;
        let results: Vec<Value> = said["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|b| b["type"] == "tool_use")
            .map(|b| json!({"type": "tool_result", "tool_use_id": b["id"], "content": "ok"}))
            .collect();
        let next = [results, vec![json!({"type": "text", "text": "go on"})]].concat();
        let messages = json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": said["content"]}, {"role": "user", "content": next}]);
        answer(&rig, json!({"messages": messages, "tools": tools, "thinking": {"type": "adaptive"}})).await;
        let prompt = rig.show(&rig.source.last().prompt);
        let written: String = steps[..steps.len() - 1].concat();
        assert!(prompt.contains(&format!("[INST]q[/INST]{written}</s>")), "{written}: {prompt}");
        assert!(prompt.ends_with("[INST]go on[/INST]"), "{prompt}");
    }
}

#[tokio::test]
async fn a_last_message_of_the_assistant_is_gone_on_with() {
    let rig = scripted(server_config());
    rig.say(&[&[" four.", "</s>"]]);
    let messages = json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "It is"}]);
    let v = answer(&rig, json!({"messages": messages})).await;
    assert_eq!(v["content"], json!([{"type": "text", "text": " four."}]));
    let prompt = rig.show(&rig.source.last().prompt);
    assert!(prompt.ends_with("[INST]q[/INST]It is"), "{prompt}");
    // In its own chat format a model has no message that it continues.
    let rig = native(Grammar::Qwen4, server_config());
    let (status, kind, says) = refusal(&rig, PATH, &message(json!({"messages": messages}))).await;
    assert_eq!((status, kind.as_str()), (400, "invalid_request_error"));
    assert!(says.contains("ends with a message of the assistant"), "{says}");
}

const CHANGES: (&str, &str) = ("x-sparkplug-tool-changes", "true");
const PLACEHOLDER: &str = "__pi_deferred_placeholder__";

fn addition(name: &str) -> Value {
    let definition = json!({"name": name, "input_schema": {"type": "object"}, "eager_input_streaming": true});
    json!({"type": "tool_addition", "tool": {"type": "tool_definition", "definition": definition}})
}

fn removal(name: &str) -> Value {
    json!({"type": "tool_removal", "tool": {"type": "tool_reference", "name": name}})
}

async fn changed(rig: &Rig, fields: &Value, want: StatusCode) {
    changed_with_error(rig, fields, want, "").await;
}

async fn changed_with_error(rig: &Rig, fields: &Value, want: StatusCode, error: &str) {
    for path in [PATH, COUNT] {
        let before = rig.source.requests.lock().unwrap().len();
        let (status, _, reply) = call(&rig.app, sent(path, &[VERSION, CHANGES], &message(fields.clone()))).await;
        assert_eq!(status, want, "{path} {fields} {reply}");
        assert_eq!(rig.source.requests.lock().unwrap().len(), before + usize::from(status == StatusCode::OK && path == PATH), "{path}");
        if status == StatusCode::OK && path == COUNT {
            assert_eq!(serde_json::from_str::<Value>(&reply).unwrap()["input_tokens"], rig.source.last().prompt.len());
        } else if status == StatusCode::BAD_REQUEST {
            assert!(reply.contains(error), "{path} {reply}");
        }
    }
}

/// Pi keeps the initial tools and sends a patch to its instructions in the same block list as each change.
#[tokio::test]
async fn pi_changes_tools_after_a_read_without_changing_the_prefix() {
    let rig = scripted_over(server_config(), EngineOptions { max_context: 4096, ..Default::default() });
    let mut fields = json!({
        "tools": [{"name": "read", "input_schema": {}}, {"name": PLACEHOLDER, "input_schema": {}, "defer_loading": true}],
        "messages": [
            {"role": "user", "content": "Read the file."},
            {"role": "assistant", "content": [{"type": "tool_use", "name": "read", "id": "r", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r", "content": "contents"}]}
        ]
    });
    answer(&rig, fields.clone()).await;
    let read = rig.source.last().prompt;
    changed(&rig, &fields, StatusCode::OK).await;
    assert_eq!(rig.source.last().prompt, read);

    fields["messages"].as_array_mut().unwrap().extend([
        json!({"role": "assistant", "content": "ok"}),
        json!({"role": "user", "content": "Edit it."}),
        json!({"role": "system", "content": [{"type": "text", "text": "Updated tools"}, addition("edit")]}),
    ]);
    for path in [PATH, COUNT] {
        for flags in [&[][..], &[("anthropic-beta", "inline-tools-2026-09-15")], &[("x-sparkplug-tool-changes", "false")], &[CHANGES, CHANGES]] {
            let headers = [VERSION].into_iter().chain(flags.iter().copied()).collect::<Vec<_>>();
            let (status, _, reply) = call(&rig.app, sent(path, &headers, &message(fields.clone()))).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert!(reply.contains("tool_addition"), "{reply}");
        }
    }
    changed(&rig, &fields, StatusCode::OK).await;
    let added = rig.source.last().prompt;
    assert!(added.starts_with(&read));
    let prompt = rig.show(&added);
    assert!(!prompt.contains(PLACEHOLDER));
    assert!(
        prompt.ends_with(concat!(
            "<system-reminder>\nUpdated tools\n",
            r#"Tool added: {"type": "function", "function": {"name": "edit", "description": "", "parameters": {"type": "object"}}}"#,
            "\n</system-reminder>[/INST]"
        )),
        "{prompt}"
    );
    let force = |name| json!({"tool_choice": {"type": "tool", "name": name}});
    changed(&rig, &with(&fields, force("edit")), StatusCode::OK).await;
    assert!(rig.show(&rig.source.last().prompt).ends_with("[TOOL_CALLS]edit[ARGS]"));
    changed(&rig, &with(&fields, force(PLACEHOLDER)), StatusCode::BAD_REQUEST).await;
    changed(&rig, &with(&fields, json!({"tool_choice": {"type": "none"}})), StatusCode::BAD_REQUEST).await;

    fields["messages"].as_array_mut().unwrap().extend([
        json!({"role": "assistant", "content": [{"type": "tool_use", "name": "edit", "id": "e", "input": {}}]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "e", "content": "done"}]}),
        json!({"role": "system", "content": [removal("edit")]}),
    ]);
    changed(&rig, &fields, StatusCode::OK).await;
    let removed = rig.source.last().prompt;
    assert!(removed.starts_with(&added));
    assert!(rig.show(&removed).contains("Tool removed: edit"));
    changed(&rig, &with(&fields, force("edit")), StatusCode::BAD_REQUEST).await;
    changed(&rig, &with(&fields, force("read")), StatusCode::OK).await;
}

#[tokio::test]
async fn pi_tool_changes_keep_only_active_names_and_schemas_in_the_grammar() {
    let rig = scripted(ServerConfig { cache_grammars: true, ..server_config() });
    let old = json!({"type": "object", "additionalProperties": false});
    let new = json!({
        "type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false
    });
    let mut add = addition("edit");
    let definition = &mut add["tool"]["definition"];
    definition["strict"] = json!(true);
    definition["input_schema"] = old.clone();
    let mut fields = json!({
        "prompt_cache_key": "pi-schema-revision",
        "tools": [{"name": "read", "input_schema": old, "strict": true}, {"name": PLACEHOLDER, "input_schema": {}, "defer_loading": true}],
        "messages": [{"role": "user", "content": "q"}],
        "tool_choice": {"type": "any"}
    });
    let update = |blocks| json!({"role": "system", "content": blocks});
    let accepts = |name: &str, args: &str| {
        let ids = rig.ids(&[name, "[ARGS]", args, "</s>"]);
        rig.source.last().constraint.unwrap().allowed(&ids) == ids.len()
    };
    changed(&rig, &fields, StatusCode::OK).await;
    assert!(accepts("read", "{}") && !accepts("read", r#"{"x": 1}"#));
    fields["messages"].as_array_mut().unwrap().push(update(json!([removal("read"), add])));
    changed(&rig, &fields, StatusCode::OK).await;
    let prompt = rig.show(&rig.source.last().prompt);
    assert!(prompt.contains(r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read""#), "{prompt}");
    assert!(prompt.contains("Tool removed: read\nTool added: "), "{prompt}");
    assert!(!accepts("read", "{}") && !accepts(PLACEHOLDER, "{}"));
    assert!(accepts("edit", "{}") && !accepts("edit", r#"{"x": 1}"#));

    fields["messages"].as_array_mut().unwrap().push(update(json!([removal("edit")])));
    changed(&rig, &fields, StatusCode::BAD_REQUEST).await;
    let automatic = with(&fields, json!({"tool_choice": {"type": "auto"}}));
    changed(&rig, &automatic, StatusCode::OK).await;
    assert!(rig.source.last().constraint.is_none());
    // A name can return with new parameters. Its first definition remains in the header.
    let mut readd = addition("read");
    readd["tool"]["definition"]["strict"] = json!(true);
    readd["tool"]["definition"]["input_schema"] = new;
    fields["messages"].as_array_mut().unwrap().push(update(json!([readd])));
    changed(&rig, &fields, StatusCode::OK).await;
    let revised = rig.source.last().prompt;
    assert!(accepts("read", r#"{"x": 1}"#) && !accepts("read", "{}") && !accepts("edit", "{}"));
    assert_eq!(rig.show(&revised).matches(r#""name": "read""#).count(), 2);
    changed(&rig, &fields, StatusCode::OK).await;
    assert_eq!(rig.source.last().prompt, revised);
    assert!(accepts("read", r#"{"x": 1}"#) && !accepts("read", "{}"));
}

#[tokio::test]
async fn pi_refuses_ambiguous_or_misplaced_changes_on_both_routes() {
    let rig = scripted(server_config());
    let tools = json!([{"name": "read", "input_schema": {}}, {"name": "hidden", "defer_loading": true, "input_schema": {}}]);
    let mut deferred = addition("edit");
    deferred["tool"]["definition"]["defer_loading"] = json!(true);
    let mut invalid = addition("edit");
    invalid["tool"]["definition"]["input_schema"]["type"] = json!("invalid");
    let mut server = addition("edit");
    server["tool"]["definition"]["type"] = json!("web_search");
    let mut bad_mark = removal("read");
    bad_mark["cache_control"] = json!({"type": "ephemeral", "ttl": "invalid"});
    let add = addition("edit");
    for blocks in [
        json!([addition("read")]),
        json!([addition("hidden")]),
        json!([add, add]),
        json!([deferred]),
        json!([addition(PLACEHOLDER)]),
        json!([removal("hidden")]),
        json!([removal("edit")]),
        json!([removal("read"), removal("read")]),
        json!([invalid, removal("edit")]),
        json!([server]),
        json!([bad_mark]),
        json!([{"type": "tool_addition", "tool": {"type": "tool_reference", "name": "hidden"}}]),
        json!([{"type": "tool_removal", "tool": {"type": "tool_reference", "tool_name": "read"}}]),
    ] {
        let fields = json!({"tools": tools, "messages": [{"role": "user", "content": "q"}, {"role": "system", "content": blocks}]});
        changed(&rig, &fields, StatusCode::BAD_REQUEST).await;
    }
    let update = json!({"role": "system", "content": [add]});
    let user = json!({"role": "user", "content": "q"});
    let call = |id| json!({"type": "tool_use", "name": "read", "id": id, "input": {}});
    let calls = json!({"role": "assistant", "content": [call("a"), call("b")]});
    let result = |id| json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": "ok"}]});
    for messages in [
        json!([update, user]),
        json!([{"role": "user", "content": [add]}]),
        json!([user, calls, result("a"), update, result("b")]),
        json!([user, calls, result("a"), result("a"), update]),
    ] {
        changed(&rig, &json!({"tools": tools, "messages": messages}), StatusCode::BAD_REQUEST).await;
    }
    changed(&rig, &json!({"system": [add], "messages": [user]}), StatusCode::BAD_REQUEST).await;
}

#[tokio::test]
async fn pi_tool_changes_require_exact_results_from_call_time_revisions() {
    let rig = scripted(server_config());
    let tools = json!([
        {"name": "read", "input_schema": {}},
        {"name": "hidden", "input_schema": {}, "defer_loading": true},
        {"name": PLACEHOLDER, "input_schema": {}, "defer_loading": true}
    ]);
    let user = json!({"role": "user", "content": "q"});
    let assistant = |calls: &[(&str, &str)]| {
        let blocks = calls.iter().map(|(id, name)| json!({"type": "tool_use", "name": name, "id": id, "input": {}})).collect::<Vec<_>>();
        json!({"role": "assistant", "content": blocks})
    };
    let result = |id, is_error, content| json!({"type": "tool_result", "tool_use_id": id, "content": content, "is_error": is_error});
    let results = |blocks| json!({"role": "user", "content": blocks});
    let update = |block| json!({"role": "system", "content": [block]});
    let request = |messages| json!({"tools": tools, "messages": messages});
    let lookup = json!([{"type": "tool_reference", "tool_name": "hidden"}]);

    // Reversed results still render in call order. An active revision can load a deferred tool.
    let pair = assistant(&[("a", "read"), ("b", "read")]);
    let first = result("a", false, lookup.clone());
    let second = result("b", false, json!("SECOND_RESULT"));
    let force_hidden = |messages| with(&request(messages), json!({"tool_choice": {"type": "tool", "name": "hidden"}}));
    let forward = force_hidden(json!([user, pair, results(json!([first, second])), update(removal("read"))]));
    changed(&rig, &forward, StatusCode::OK).await;
    let tokens = rig.source.last().prompt;
    let reverse = force_hidden(json!([user, pair, results(json!([second])), results(json!([first])), update(removal("read"))]));
    changed(&rig, &reverse, StatusCode::OK).await;
    assert_eq!(rig.source.last().prompt, tokens);

    for (messages, error) in [
        (json!([user, pair, results(json!([first])), update(removal("read")), results(json!([second]))]), "calls await results"),
        (json!([user, pair, results(json!([first, first, second]))]), "duplicates a result"),
        (json!([user, pair, results(json!([result("wrong", false, lookup.clone()), first, second]))]), "does not match a pending tool call"),
        (json!([user, assistant(&[("a", "read"), ("b", "hidden")]), results(json!([first, second]))]), "inactive when called"),
        (json!([user, pair, results(json!([result("a", true, lookup.clone()), second]))]), "a failed tool result"),
        (
            json!([user, pair, results(json!([first, second])), update(removal("read")), update(addition("read")), assistant(&[("a", "read")])]),
            "duplicates a tool call ID",
        ),
    ] {
        changed_with_error(&rig, &request(messages), StatusCode::BAD_REQUEST, error).await;
    }
    for unavailable in ["read", PLACEHOLDER, "hidden"] {
        let calls = assistant(&[("retired", unavailable)]);
        let history = |reply, after| request(json!([user, update(removal("read")), calls, results(json!([reply])), after]));
        let readd = update(addition("read"));
        let invalid = history(result("retired", false, lookup.clone()), readd.clone());
        changed_with_error(&rig, &invalid, StatusCode::BAD_REQUEST, "inactive when called").await;
        let invalid = history(result("retired", true, lookup.clone()), readd.clone());
        changed_with_error(&rig, &invalid, StatusCode::BAD_REQUEST, "a failed tool result").await;
        let recovered = history(result("retired", true, json!("unavailable")), readd);
        changed(&rig, &recovered, StatusCode::OK).await;
        assert!(rig.show(&rig.source.last().prompt).contains("Error: unavailable"));
    }

    let reused = force_hidden(json!([
        user,
        pair,
        results(json!([first, second])),
        update(removal("read")),
        update(addition("read")),
        assistant(&[("new", "read")]),
        results(json!([result("new", false, lookup.clone())]))
    ]));
    changed(&rig, &reused, StatusCode::OK).await;

    // Ordinary requests retain the legacy ability to replay a result from an undeclared name.
    let legacy = force_hidden(json!([user, assistant(&[("legacy", "unknown")]), results(json!([result("legacy", true, lookup)]))]));
    let legacy_body = message(legacy);
    for path in [PATH, COUNT] {
        let (status, _, reply) = call(&rig.app, sent(path, &[VERSION], &legacy_body)).await;
        assert_eq!(status, StatusCode::OK, "{path} {reply}");
    }
}

#[tokio::test]
async fn pi_tool_changes_allow_null_opposite_fields_and_require_a_real_initial_tool() {
    let rig = scripted(server_config());
    let read = json!({"name": "read", "input_schema": {}});
    let mut add = addition("edit");
    let mut remove = removal("read");
    let request = |tools, block| {
        json!({"tools": tools, "messages": [
            {"role": "user", "content": "q"}, {"role": "system", "content": [block]}
        ]})
    };
    add["tool"]["note"] = json!(true);
    remove["tool"]["note"] = json!(true);
    for (mut block, field, mixed) in [(add, "name", json!("edit")), (remove, "definition", read.clone())] {
        block["tool"][field] = mixed;
        changed_with_error(&rig, &request(json!([read]), block.clone()), StatusCode::BAD_REQUEST, "must add a tool_definition").await;
        block["tool"][field] = Value::Null;
        changed(&rig, &request(json!([read]), block), StatusCode::OK).await;
    }
    for (tools, error) in [
        (json!([{"name": PLACEHOLDER, "input_schema": {}, "defer_loading": true}]), "placeholder needs an initial active tool"),
        (json!([{"name": "read", "input_schema": {}, "defer_loading": true}]), "all tools cannot be deferred"),
        (json!([]), "tool changes require an initial active tool"),
    ] {
        changed_with_error(&rig, &request(tools, addition("edit")), StatusCode::BAD_REQUEST, error).await;
    }
}

#[tokio::test]
async fn tools_and_the_choice_among_them_are_those_of_the_chat() {
    let rig = scripted(server_config());
    let now = json!({"type": "custom", "name": "now", "input_schema": {"type": "object", "properties": {}}, "strict": true,
                     "cache_control": {"type": "ephemeral"}, "eager_input_streaming": true});
    let tools = json!([weather(), now]);
    let chat_tools = json!([chat_tool(&weather()), chat_tool(&now)]);
    let none = json!({"reasoning_effort": "none"});
    let chat = |more: Value| with(&with(&none, json!({"messages": user("q"), "tools": chat_tools})), more);
    let own = |more: Value| with(&json!({"messages": user("q"), "tools": tools}), more);
    let function = json!({"type": "function", "function": {"name": "get_weather"}});
    let cases = [
        (json!({}), json!({})),
        (json!({"tool_choice": {"type": "auto"}}), json!({"tool_choice": "auto"})),
        (json!({"tool_choice": {"type": "any"}}), json!({"tool_choice": "required"})),
        (json!({"tool_choice": {"type": "tool", "name": "get_weather"}}), json!({"tool_choice": function})),
        (json!({"tool_choice": {"type": "none"}}), json!({"tool_choice": "none"})),
        (json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}), json!({"tool_choice": "auto", "parallel_tool_calls": false})),
        (json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": true}}), json!({"tool_choice": "required", "parallel_tool_calls": false})),
        (
            json!({"tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}}),
            json!({"tool_choice": function, "parallel_tool_calls": false}),
        ),
        (json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": false}}), json!({"tool_choice": "auto", "parallel_tool_calls": true})),
    ];
    for (mine, theirs) in cases {
        as_the_chat(&rig, own(mine), chat(theirs)).await;
    }
    // A choice that leaves the model none is in the prompt, and holds the answer to it.
    answer(&rig, own(json!({"tool_choice": {"type": "tool", "name": "get_weather"}}))).await;
    let forced = rig.source.last();
    assert!(rig.show(&forced.prompt).ends_with("[TOOL_CALLS]get_weather[ARGS]") && forced.constraint.is_some(), "{}", rig.show(&forced.prompt));
    answer(&rig, own(json!({"tool_choice": {"type": "any"}}))).await;
    assert!(rig.show(&rig.source.last().prompt).ends_with("[TOOL_CALLS]"));

    // Without parallel calls an answer has one call, and ends with it.
    let two: &[&str] = &["[TOOL_CALLS]", "get_weather", "[ARGS]", "{\"city\": \"Paris\"}", "[TOOL_CALLS]", "now", "[ARGS]", "{}", "</s>"];
    rig.say(&[two]);
    let v = answer(&rig, own(json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}))).await;
    let calls = |v: &Value| v["content"].as_array().unwrap().iter().filter(|b| b["type"] == "tool_use").count();
    assert_eq!((calls(&v), &v["stop_reason"]), (1, &json!("tool_use")), "{v}");
    rig.say(&[two]);
    assert_eq!(calls(&answer(&rig, own(json!({}))).await), 2);

    for (fields, says) in [
        (json!({"tool_choice": "auto"}), "`tool_choice` must be an object, not a string"),
        (json!({"tool_choice": {}}), "`tool_choice.type` is required"),
        (json!({"tool_choice": {"type": "required"}}), "`tool_choice.type` must be \"auto\", \"any\", \"tool\" or \"none\""),
        (json!({"tool_choice": {"type": "tool"}}), "`tool_choice.name` is required"),
        (
            json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": "yes"}}),
            "`tool_choice.disable_parallel_tool_use` must be a boolean, not a string",
        ),
        (json!({"tools": {}}), "`tools` must be an array, not an object"),
        (json!({"tools": ["now"]}), "`tools[0]` must be an object, not a string"),
        (json!({"tools": [{"input_schema": {}}]}), "`tools[0].name` is required"),
        (json!({"tools": [{"name": " ", "input_schema": {}}]}), "`tools[0].name` must not be empty"),
        (json!({"tools": [{"name": "f"}]}), "`tools[0].input_schema` is required"),
        (json!({"tools": [{"name": "f", "input_schema": "{}"}]}), "`tools[0].input_schema` must be an object, not a string"),
        (json!({"tools": [{"name": "f", "input_schema": {}, "strict": 1}]}), "`tools[0].strict` must be a boolean, not a number"),
        (json!({"tools": [{"name": "f", "input_schema": {}, "description": 1}]}), "`tools[0].description` must be a string, not a number"),
    ] {
        assert_eq!(invalid(&rig, PATH, &message(own(fields.clone()))).await, says, "{fields}");
    }
    // What the chat finds wrong is wrong here, in the words of this API where they differ.
    let says = invalid(&rig, PATH, &message(own(json!({"tool_choice": {"type": "tool", "name": "nope"}})))).await;
    assert!(says.contains("nope"), "{says}");
    let says = invalid(&rig, PATH, &message(json!({"messages": user("q"), "tool_choice": {"type": "any"}}))).await;
    assert!(says.contains("a `tool_choice` of type \"any\"") && !says.contains("required\"`"), "{says}");
}

/// Over the real engine, whose model knows nothing: what it calls is a tool because it was held to that. None of
/// the tools is strict, so nothing else holds it.
#[tokio::test]
async fn a_call_that_has_to_be_is_of_a_tool_there_is() {
    let rig = real(server_config(), EngineOptions::default());
    let tools = json!([weather(), {"name": "get_water", "input_schema": {"type": "object"}}, {"name": "now", "input_schema": {"type": "object"}}]);
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..24 {
        let fields = json!({"messages": user("q"), "tools": tools, "tool_choice": {"type": "any"}, "max_tokens": 40, "temperature": 1, "seed": seed});
        let v = answer(&rig, fields).await;
        let calls: Vec<_> = v["content"].as_array().unwrap().iter().filter(|block| block["type"] == "tool_use").collect();
        assert!(!calls.is_empty(), "{v}");
        for call in calls {
            let name = call["name"].as_str().unwrap();
            assert!(["get_weather", "get_water", "now"].contains(&name), "{v}");
            seen.insert(name.to_owned());
        }
    }
    assert!(seen.len() > 1, "the model chooses which: {seen:?}");
}

/// A tool that Anthropic defines, or runs, is no tool of the client: it is refused by its type.
#[tokio::test]
async fn the_tools_of_anthropic_are_refused_by_their_type() {
    let rig = scripted(server_config());
    for kind in [
        "web_search_20250305",
        "web_search_20260318",
        "web_fetch_20260318",
        "bash_20250124",
        "text_editor_20250728",
        "code_execution_20250825",
        "computer_20251124",
        "memory_20250818",
    ] {
        let tools = json!([weather(), {"type": kind, "name": kind.split('_').next().unwrap()}]);
        let says = invalid(&rig, PATH, &message(json!({"messages": user("q"), "tools": tools}))).await;
        assert!(says.starts_with(&format!("`tools[1]` is of type {kind:?}: the server runs no tools itself")), "{says}");
        assert!(invalid(&rig, COUNT, &body(json!({"messages": user("q"), "tools": tools}))).await.contains(kind));
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 0);
}

#[tokio::test]
async fn thinking_is_an_effort_and_none_unless_it_is_asked_for() {
    let rig = scripted(server_config());
    let cases = [
        (json!({}), json!({"reasoning_effort": "none"})),
        (json!({"thinking": {"type": "disabled"}}), json!({"reasoning_effort": "none"})),
        (json!({"thinking": null}), json!({"reasoning_effort": "none"})),
        // The server's default.
        (json!({"thinking": {"type": "adaptive"}}), json!({})),
        (json!({"thinking": {"type": "adaptive", "display": "omitted"}}), json!({"reasoning_effort": "high"})),
        (json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}), json!({"reasoning_effort": "low"})),
        (json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}}), json!({"reasoning_effort": "max"})),
        (json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 1025}), json!({"reasoning_effort": "low", "max_tokens": 1025})),
        (json!({"thinking": {"type": "enabled", "budget_tokens": 10000}, "max_tokens": 20000}), json!({"reasoning_effort": "high", "max_tokens": 20000})),
        (json!({"thinking": {"type": "enabled", "budget_tokens": 40000}, "max_tokens": 64000}), json!({"reasoning_effort": "max", "max_tokens": 64000})),
        (
            json!({"thinking": {"type": "enabled", "budget_tokens": 40000}, "max_tokens": 64000, "output_config": {"effort": "low"}}),
            json!({"reasoning_effort": "low", "max_tokens": 64000}),
        ),
        (json!({"output_config": {"effort": "max"}}), json!({"reasoning_effort": "none"})),
    ];
    for (mine, theirs) in cases {
        as_the_chat(&rig, with(&json!({"messages": user("q")}), mine), with(&json!({"messages": user("q")}), theirs)).await;
    }
    for (fields, says) in [
        (json!({"thinking": {"type": "enabled", "budget_tokens": 1023}, "max_tokens": 4000}), "`thinking.budget_tokens` must be at least 1024"),
        (json!({"thinking": {"type": "enabled", "budget_tokens": 4000}, "max_tokens": 4000}), "`thinking.budget_tokens` must be less than `max_tokens`"),
        (json!({"thinking": {"type": "enabled"}}), "`thinking.budget_tokens` is required with the type \"enabled\""),
        (json!({"thinking": {"type": "enabled", "budget_tokens": 2000.5}, "max_tokens": 4000}), "`thinking.budget_tokens` must be an integer"),
        (json!({"thinking": {"type": "on"}}), "`thinking.type` must be \"enabled\", \"adaptive\" or \"disabled\""),
        (json!({"thinking": true}), "`thinking` must be an object, not a boolean"),
        (json!({"output_config": {"effort": "extreme"}}), "`output_config.effort` must be \"low\", \"medium\", \"high\", \"xhigh\" or \"max\""),
    ] {
        assert_eq!(invalid(&rig, PATH, &message(with(&json!({"messages": user("q")}), fields.clone()))).await, says, "{fields}");
    }
    // A count has no budget of the answer for the one to think with to be smaller than.
    let (status, _, v) = post(&rig, COUNT, &body(json!({"messages": user("q"), "thinking": {"type": "enabled", "budget_tokens": 5000}}))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(
        invalid(&rig, COUNT, &body(json!({"messages": user("q"), "thinking": {"type": "enabled", "budget_tokens": 5}}))).await,
        "`thinking.budget_tokens` must be at least 1024"
    );

    // What the model thought before is in the prompt again, and only as a thought.
    let messages = json!([{"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm.", "signature": "anything"}, {"type": "thinking", "thinking": "", "signature": ""}, {"type": "text", "text": "Yes."}]},
        {"role": "user", "content": "Sure?"}]);
    rig.say(&[&["[THINK]", "Let me think.", "[/THINK]", "Yes.", "</s>"]]);
    let v = answer(&rig, json!({"messages": messages, "thinking": {"type": "enabled", "budget_tokens": 2048}, "max_tokens": 4096})).await;
    assert_eq!(v["content"], json!([{"type": "thinking", "thinking": "Let me think.", "signature": SIGNATURE}, {"type": "text", "text": "Yes."}]));
    let prompt = rig.show(&rig.source.last().prompt);
    assert!(prompt.contains("[INST]q[/INST][THINK]Hm.[/THINK]Yes.</s>[INST]Sure?[/INST]"), "{prompt}");
    for (block, says) in [
        (json!({"type": "thinking"}), "`messages[1].content[0].thinking` is required"),
        (json!({"type": "thinking", "thinking": "x", "signature": 1}), "`messages[1].content[0].signature` must be a string, not a number"),
    ] {
        let messages = json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": [block]}, {"role": "user", "content": "?"}]);
        assert_eq!(invalid(&rig, PATH, &message(json!({"messages": messages}))).await, says);
    }
}

#[tokio::test]
async fn per_turn_effort_starts_with_new_user_input() {
    // The usual tiny tokenizer lacks the model settings tokens.
    const NAMES: &[&str] =
        &["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"];
    let tok = ByteTokenizer { n_special: NAMES.len() as u32, specials: NAMES.iter().map(|name| name.to_string()).collect() };
    let (engine, _, gate) = engine(EngineOptions::default());
    let rig = with_script(server_config(), engine, tok, gate, NAMES);
    let opt = ("x-sparkplug-turn-effort", "true");
    let beta = ("anthropic-beta", "other, mid-conversation-output-config-2026-07-01");
    let both = &[VERSION, opt, beta][..];
    let both_with_count = &[VERSION, opt, beta, ("anthropic-beta", "thinking-token-count-2026-05-13")][..];
    let level = |effort: &str| json!({"role": "system", "content": [], "output_config": {"effort": effort}});
    let question = json!({"role": "user", "content": "Read the note."});
    let read = json!({"role": "assistant", "content": [{"type": "tool_use", "name": "read", "input": {}, "id": "a"}]});
    let result = json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "OK"}]});
    let done = json!({"role": "assistant", "content": "Done."});
    let fresh = json!([question, level("high")]);
    let tools = json!([question, level("high"), read, result, level("max")]);
    let mut again = tools.clone();
    again.as_array_mut().unwrap().extend([done.clone(), question.clone()]);
    let mut mixed = tools.clone();
    mixed[3]["content"].as_array_mut().unwrap().push(json!({"type": "text", "text": "Explain it."}));

    for (messages, headers, expected) in [
        (fresh.clone(), &[VERSION, beta][..], "low"),
        (fresh.clone(), &[VERSION, opt][..], "low"),
        (fresh.clone(), &[VERSION, opt, opt, beta][..], "low"),
        (fresh.clone(), both_with_count, "high"),
        (fresh, both, "high"),
        (tools, both, "high"),
        (again, both, "max"),
        (mixed, both, "max"),
        (json!([question, done, level("high"), question]), both, "high"),
        (json!([question, done, level("high")]), both, "low"),
    ] {
        let fields = json!({"messages": messages, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}});
        let mut control = fields.clone();
        control["output_config"]["effort"] = json!(expected);
        control["messages"].as_array_mut().unwrap().retain(|m| m["role"] != "system");
        answer(&rig, control).await;
        let want = rig.source.last().prompt;
        assert!(rig.show(&want).contains(&format!(r#""reasoning_effort": "{expected}""#)));
        let (status, _, text) = call(&rig.app, sent(PATH, headers, &message(fields.clone()))).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(rig.source.last().prompt, want, "{fields}");
        if headers == both_with_count {
            let reply: Value = serde_json::from_str(&text).unwrap();
            assert!(reply["usage"]["output_tokens_details"]["thinking_tokens"].is_u64(), "{text}");
        }
        let (status, _, text) = call(&rig.app, sent(COUNT, headers, &body(fields))).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), json!({"input_tokens": want.len()}));
    }

    let disabled = message(json!({"messages": [question, level("high")], "thinking": {"type": "disabled"}}));
    let (status, _, text) = call(&rig.app, sent(PATH, both, &disabled)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(!rig.show(&rig.source.last().prompt).contains("[MODEL_SETTINGS]"));

    for marker in [
        level("unknown"),
        with(&level("high"), json!({"content": "also text"})),
        with(&level("high"), json!({"output_config": {"effort": "high", "format": {}}})),
        with(&question, json!({"output_config": {"effort": "high"}})),
    ] {
        let request = message(json!({"messages": [question, marker], "thinking": {"type": "adaptive"}}));
        for path in [PATH, COUNT] {
            let (status, _, text) = call(&rig.app, sent(path, both, &request)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
            assert!(text.contains("messages[1].output_config"), "{text}");
        }
    }
}

/// What each model is told of it, in the prompts of the real formats: the nearest effort that it knows.
#[tokio::test]
async fn every_chat_format_is_told_an_effort_that_it_knows() {
    const MISTRAL: &[&str] = &[
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
    ];
    const QWEN4: &[&str] = &["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"];
    const MUSE: &[&str] = &["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|start|>", "<|message|>", "<|eom|>"];
    let on = |effort: &str| json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}});
    let budget = |tokens: u32| json!({"thinking": {"type": "enabled", "budget_tokens": tokens}, "max_tokens": 100_000});
    let asks = [
        json!({}),
        json!({"thinking": {"type": "disabled"}}),
        json!({"thinking": {"type": "adaptive"}}),
        on("low"),
        on("medium"),
        on("high"),
        on("xhigh"),
        on("max"),
        budget(1024),
        budget(4096),
        budget(32_768),
    ];
    let settings = |effort: &str| format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]");
    // The effort of every one of them, in the words of the format; Mistral's says nothing where there is none.
    let formats = [
        (None, MISTRAL, ["", "", "max", "low", "low", "high", "max", "max", "low", "high", "max"]),
        (Some(Grammar::Qwen4), QWEN4, ["off", "off", "high", "low", "low", "high", "xhigh", "xhigh", "low", "high", "xhigh"]),
        (Some(Grammar::MuseGlimmer), MUSE, ["8", "8", "512", "8", "32", "256", "512", "512", "8", "256", "512"]),
    ];
    for (grammar, names, efforts) in formats {
        let tok = ByteTokenizer { n_special: names.len() as u32, specials: names.iter().map(|name| name.to_string()).collect() };
        let (engine, _, gate) = engine(EngineOptions::default());
        // The default of the server is Mistral's; the others have their own.
        let cfg = ServerConfig { format: grammar.map(models::renderer), default_reasoning_effort: Some(ReasoningEffort::Max), ..server_config() };
        let rig = with_script(cfg, engine, tok, gate, names);
        for (fields, effort) in asks.iter().zip(efforts) {
            answer(&rig, with(&json!({"messages": user("q")}), fields.clone())).await;
            let prompt = rig.show(&rig.source.last().prompt);
            let told = match grammar {
                None if effort.is_empty() => !prompt.contains("[MODEL_SETTINGS]"),
                None => prompt.contains(&settings(effort)),
                Some(Grammar::Qwen4) => prompt.contains(&format!("Reasoning effort is set to {effort}.")) && prompt.contains("</think>") == (effort == "off"),
                Some(Grammar::MuseGlimmer) => prompt.contains(&format!("Reasoning strength: {effort}.")),
            };
            assert!(told, "{grammar:?} {fields}: {effort} in {prompt}");
        }
    }
}

#[tokio::test]
async fn the_sampling_and_the_stop_sequences_reach_the_engine() {
    let rig = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let fields = json!({"messages": user("q"), "temperature": 0.5, "top_p": 0.9, "top_k": 40, "stop_sequences": ["A", "B", "C", "D", "E"],
                        "metadata": {"user_id": "u-1"}, "max_tokens": 9});
    as_the_chat(&rig, fields.clone(), json!({"messages": user("q"), "temperature": 0.5, "top_p": 0.9, "top_k": 40, "stop": ["A", "B", "C", "D"], "max_tokens": 9, "reasoning_effort": "none"})).await;
    let request = rig.source.last();
    assert_eq!((request.max_new_tokens, request.sampling.top_k), (9, 40));
    // Whatever the version says of them: the server answers both in the same way.
    for version in ["2023-06-01", "2026-10-21"] {
        let (status, _, text) = call(&rig.app, sent(PATH, &[("anthropic-version", version)], &message(fields.clone()))).await;
        assert_eq!(status, StatusCode::OK, "{version}: {text}");
    }
    // More stop sequences than a chat may have.
    rig.say(&[&["a b c d E f", "</s>"]]);
    let v = answer(&rig, fields.clone()).await;
    assert_eq!((&v["stop_reason"], &v["stop_sequence"], &v["content"][0]["text"]), (&json!("stop_sequence"), &json!("E"), &json!("a b c d ")));
    for (more, says) in [
        (json!({"max_tokens": 0}), "`max_tokens` must be at least 1"),
        (json!({"max_tokens": "many"}), "`max_tokens` must be an integer, not a string"),
        (json!({"max_tokens": null}), "`max_tokens` is required"),
        (json!({"stop_sequences": "A"}), "`stop_sequences` must be an array of strings, none of them empty"),
        (json!({"stop_sequences": ["A", ""]}), "`stop_sequences` must be an array of strings, none of them empty"),
        (json!({"stop_sequences": [1]}), "`stop_sequences` must be an array of strings, none of them empty"),
        (json!({"stop_sequences": vec!["~"; 1_025]}), "`stop_sequences` must have at most 1024 strings, not 1025"),
        (json!({"stop": ["A"]}), "`stop` is not supported: this endpoint has `stop_sequences`"),
        (json!({"metadata": {"user_id": 7}}), "`metadata.user_id` must be a string, not a number"),
        (json!({"metadata": "me"}), "`metadata` must be an object, not a string"),
        (
            json!({"mcp_servers": [{"type": "url", "url": "https://example.com", "name": "x"}]}),
            "`mcp_servers` is not supported: the server connects to no MCP servers; their tools can be tools of the client",
        ),
        (json!({"container": "c"}), "`container` is not supported: the server runs no code and has no containers"),
        (json!({"thread": {"id": "t"}}), "`thread` is not supported: conversations are not kept; send all of it as `messages`"),
    ] {
        assert_eq!(invalid(&rig, PATH, &message(with(&fields, more.clone()))).await, says, "{more}");
    }
    assert!(invalid(&rig, PATH, &message(with(&fields, json!({"temperature": 3})))).await.contains("temperature"));
    // Nothing to connect to is nothing to refuse.
    answer(&rig, with(&fields, json!({"mcp_servers": []}))).await;
    // As the first versions of this API's structured outputs had it: nobody would hold the answer to it.
    let lenient = scripted(server_config());
    let early = json!({"output_format": {"type": "json_schema", "schema": {"type": "object"}}});
    let (status, _, says) = refusal(&lenient, PATH, &message(with(&fields, early))).await;
    assert!(status == 400 && says.contains("`output_format`") && says.contains("`output_config.format`"), "{status}: {says}");
    // A field that nobody knows is one that a server which looks at every field refuses.
    let says = invalid(&rig, PATH, &message(with(&fields, json!({"speed": "fast"})))).await;
    assert!(says.contains("speed"), "{says}");
    answer(&lenient, with(&fields, json!({"speed": "fast", "service_tier": "auto", "context_management": {}}))).await;
}

/// The answer is held to a schema as the chat's is.
#[tokio::test]
async fn an_output_format_is_the_response_format_of_the_chat() {
    let rig = scripted(server_config());
    let schema = json!({"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"], "additionalProperties": false});
    rig.say(&[&["{\"answer\": 4}", "</s>"]]);
    let v = answer(&rig, json!({"messages": user("q"), "output_config": {"format": {"type": "json_schema", "schema": schema}}})).await;
    assert_eq!(v["content"], json!([{"type": "text", "text": "{\"answer\": 4}"}]));
    assert!(rig.source.last().constraint.is_some());
    answer(&rig, json!({"messages": user("q")})).await;
    assert!(rig.source.last().constraint.is_none());
    for (format, says) in [
        (json!({"type": "json_object"}), "`output_config.format.type` must be \"json_schema\""),
        (json!({"type": "json_schema"}), "`output_config.format.schema` is required"),
        (json!("json"), "`output_config.format` must be an object, not a string"),
    ] {
        assert_eq!(invalid(&rig, PATH, &message(json!({"messages": user("q"), "output_config": {"format": format}}))).await, says);
    }
    let bad = json!({"type": "json_schema", "schema": {"type": "nothing"}});
    let says = invalid(&rig, PATH, &message(json!({"messages": user("q"), "output_config": {"format": bad}}))).await;
    assert!(!says.contains("response_format"), "{says}");
}

// ---------------------------------------------------------------------------------------------
// What is refused.
// ---------------------------------------------------------------------------------------------

/// A block that nothing can be done with is refused by its type and its place, never left out.
#[tokio::test]
async fn content_that_is_not_served_is_refused_by_its_type() {
    let rig = scripted(server_config());
    let text_only = "the model is served for text only";
    let anthropics = "it belongs to a tool that Anthropic's servers run, and this server runs no tools";
    let by_the_user = [
        (json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}), "image", text_only),
        (json!({"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "x"}}), "document", text_only),
        (json!({"type": "container_upload", "file_id": "f"}), "container_upload", text_only),
        (json!({"type": "search_result", "source": "s", "title": "t", "content": []}), "search_result", anthropics),
    ];
    for (block, kind, why) in by_the_user {
        let messages = json!([{"role": "user", "content": [{"type": "text", "text": "See:"}, block]}]);
        for (path, body) in [(PATH, message(json!({"messages": messages}))), (COUNT, body(json!({"messages": messages})))] {
            assert_eq!(invalid(&rig, path, &body).await, format!("`messages[0].content[1]` is of type {kind:?}: {why}"), "{path}");
        }
    }
    let by_the_assistant = [
        (
            json!({"type": "redacted_thinking", "data": "AAAA"}),
            "redacted_thinking",
            "reasoning that only its author can read is nothing this model can go on from; leave the block out",
        ),
        (json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}}), "server_tool_use", anthropics),
        (json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}), "web_search_tool_result", anthropics),
        (json!({"type": "code_execution_tool_result", "tool_use_id": "srvtoolu_1", "content": {}}), "code_execution_tool_result", anthropics),
        (json!({"type": "mcp_tool_use", "id": "m", "name": "n", "server_name": "s", "input": {}}), "mcp_tool_use", anthropics),
        (json!({"type": "document", "source": {}}), "document", text_only),
    ];
    for (block, kind, why) in by_the_assistant {
        let messages = json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": [block]}, {"role": "user", "content": "?"}]);
        assert_eq!(invalid(&rig, PATH, &message(json!({"messages": messages}))).await, format!("`messages[1].content[0]` is of type {kind:?}: {why}"));
    }
    // Citations, where there are some.
    let cited = |citations: Value| json!([{"role": "user", "content": [{"type": "text", "text": "x", "citations": citations}]}]);
    let says = invalid(&rig, PATH, &message(json!({"messages": cited(json!([{"type": "char_location", "cited_text": "x"}]))}))).await;
    assert_eq!(says, "`messages[0].content[0].citations`: citations are not supported; send the text without them");
    for none in [json!([]), Value::Null] {
        answer(&rig, json!({"messages": cited(none)})).await;
    }
    // In what a tool gave back.
    let result = |content: Value| {
        json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": content}]}])
    };
    let image = json!([{"type": "text", "text": "See:"}, {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]);
    let says = invalid(&rig, PATH, &message(json!({"messages": result(image), "tools": [weather()]}))).await;
    assert_eq!(says, format!("`messages[2].content[0].content[1]` is of type \"image\": {text_only}"));
    let says = invalid(&rig, PATH, &message(json!({"messages": result(json!([{"type": "tool_reference", "tool_name": "x"}])), "tools": [weather()]}))).await;
    assert_eq!(says, "`messages[2].content[0].content[0]`: Tool reference 'x' not found in available tools");
    // A block of the other one, and one that nobody has.
    let says =
        invalid(&rig, PATH, &message(json!({"messages": [{"role": "user", "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {}}]}]}))).await;
    assert_eq!(says, "`messages[0].content[0]` is of type \"tool_use\", which the user cannot have");
    let says = invalid(&rig, PATH, &message(json!({"messages": [{"role": "user", "content": [{"type": "hologram"}]}]}))).await;
    assert_eq!(says, "`messages[0].content[0]` is of type \"hologram\", which is no content block that this server knows");
    assert_eq!(rig.source.requests.lock().unwrap().len(), 2, "only the two without citations were answered");
}

#[tokio::test]
async fn a_request_that_is_not_one_is_refused_in_the_words_of_the_api() {
    let rig = scripted(server_config());
    let call = json!({"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {"city": "Paris"}});
    let after = |blocks: Value| json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": [call]}, {"role": "user", "content": blocks}]);
    let assistant = |blocks: Value| json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": blocks}, {"role": "user", "content": "?"}]);
    let cases = [
        (json!({}), "`messages` is required"),
        (json!({"messages": []}), "`messages` must not be empty"),
        (json!({"messages": "q"}), "`messages` must be an array, not a string"),
        (json!({"messages": ["q"]}), "`messages[0]` must be an object, not a string"),
        (json!({"messages": [{"content": "q"}]}), "`messages[0].role` must be \"user\" or \"assistant\""),
        (json!({"messages": [{"role": "tool", "content": "q"}]}), "`messages[0].role` must be \"user\" or \"assistant\""),
        (
            json!({"messages": [{"role": "system", "content": "q"}]}),
            "`messages[0].role` is \"system\": what a conversation begins with is the `system` of the request",
        ),
        (json!({"messages": [{"role": "user"}]}), "`messages[0].content` is required"),
        (json!({"messages": [{"role": "user", "content": 7}]}), "`messages[0].content` must be a string or an array of content blocks, not a number"),
        (json!({"messages": [{"role": "user", "content": []}]}), "`messages[0].content` must not be empty"),
        (json!({"messages": [{"role": "user", "content": ["q"]}]}), "`messages[0].content[0]` must be an object, not a string"),
        (json!({"messages": [{"role": "user", "content": [{"text": "q"}]}]}), "`messages[0].content[0].type` is required"),
        (json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]}), "`messages[0].content[0].text` is required"),
        (json!({"messages": after(json!([{"type": "tool_result"}]))}), "`messages[2].content[0].tool_use_id` is required"),
        (
            json!({"messages": after(json!([{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": 7}]))}),
            "`messages[2].content[0].content` must be a string or an array of text blocks, not a number",
        ),
        (
            json!({"messages": after(json!([{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "is_error": "no"}]))}),
            "`messages[2].content[0].is_error` must be a boolean, not a string",
        ),
        (
            json!({"messages": after(json!([{"type": "text", "text": "Here:"}, {"type": "tool_result", "tool_use_id": "a1B2c3D4e"}]))}),
            "`messages[2].content[1]` comes after a text: the results of tools are the first blocks of a message",
        ),
        (json!({"messages": assistant(json!([{"type": "tool_use", "name": "f", "input": {}}]))}), "`messages[1].content[0].id` is required"),
        (json!({"messages": assistant(json!([{"type": "tool_use", "id": "a", "input": {}}]))}), "`messages[1].content[0].name` is required"),
        (json!({"messages": assistant(json!([{"type": "tool_use", "id": "a", "name": "f"}]))}), "`messages[1].content[0].input` is required"),
        (
            json!({"messages": assistant(json!([{"type": "tool_use", "id": "a", "name": "f", "input": "{}"}]))}),
            "`messages[1].content[0].input` must be an object, not a string",
        ),
        (
            json!({"messages": assistant(json!([{"type": "tool_result", "tool_use_id": "a"}]))}),
            "`messages[1].content[0]` is of type \"tool_result\", which the assistant cannot have",
        ),
        (
            json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [call]}]}),
            "`messages[1].content` ends the conversation with a `tool_use`: what the model answers is its `tool_result`",
        ),
    ];
    for (fields, says) in cases {
        let tools = json!({"tools": [weather()]});
        assert_eq!(invalid(&rig, PATH, &message(with(&tools, fields.clone()))).await, says, "{fields}");
        if fields.get("messages").is_some() {
            assert_eq!(invalid(&rig, COUNT, &body(with(&tools, fields.clone()))).await, says, "{fields}");
        }
    }
    // A result for a call that was not made: the chat's rule, in Anthropic's words.
    let result = |id: &str| json!({"type": "tool_result", "tool_use_id": id, "content": "x"});
    let messages = after(json!([result("a1B2c3D4e"), result("zzzzzzzzz")]));
    let says = invalid(&rig, PATH, &message(json!({"messages": messages, "tools": [weather()]}))).await;
    assert!(says.starts_with("unexpected `tool_use_id` found in `tool_result` blocks: "), "{says}");
    // A call without a result, and behind it a text to be gone on with. The template makes a turn of the two, whose
    // prompt ends in the call: the answer would be a call that the model never made, or an error of the server.
    let old = json!({"type": "tool_use", "id": "a1B2c3D4e", "name": "old", "input": {"x": 1}});
    let text = json!({"type": "text", "text": "So"});
    let thought = json!({"type": "thinking", "thinking": "Hm.", "signature": SIGNATURE});
    for turns in [
        json!([{"role": "assistant", "content": [old, thought, text]}]),
        json!([{"role": "assistant", "content": [old]}, {"role": "assistant", "content": "So"}]),
        json!([{"role": "assistant", "content": [call]}, {"role": "assistant", "content": [text]}]),
    ] {
        let messages: Vec<Value> = user("q").as_array().unwrap().iter().chain(turns.as_array().unwrap()).cloned().collect();
        for tools in [json!({}), json!({"tools": [weather()]})] {
            rig.say(&[&["</s>"]]);
            let says = invalid(&rig, PATH, &message(with(&tools, json!({"messages": messages})))).await;
            assert!(says.contains("tool call") && says.contains("no result"), "{turns}: {says}");
        }
    }
    // No JSON, no object, no model, not this server's model.
    let (status, kind, _) = refusal(&rig, PATH, "{\"model\": ").await;
    assert_eq!((status, kind.as_str()), (400, "invalid_request_error"));
    let (status, kind, _) = refusal(&rig, PATH, "[]").await;
    assert_eq!((status, kind.as_str()), (400, "invalid_request_error"));
    assert_eq!(invalid(&rig, PATH, &json!({"max_tokens": 5, "messages": user("q")}).to_string()).await, "`model` is required");
    for path in [PATH, COUNT] {
        let (status, kind, says) = refusal(&rig, path, &json!({"model": "claude-opus-5-6", "max_tokens": 5, "messages": user("q")}).to_string()).await;
        assert_eq!((status, kind.as_str()), (404, "not_found_error"), "{says}");
        assert!(says.contains("claude-opus-5-6") && says.contains("spark"), "{says}");
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 0, "nothing of it reached the engine");
}

// ---------------------------------------------------------------------------------------------
// The way in.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_request_names_the_version_of_the_api_it_speaks() {
    let rig = scripted(server_config());
    let speaks = "this server speaks 2023-06-01 and 2026-10-21";
    for (path, body) in [(PATH, message(json!({"messages": user("q")}))), (COUNT, body(json!({"messages": user("q")})))] {
        for version in ["2023-06-01", "2026-10-21"] {
            let (status, _, text) = call(&rig.app, sent(path, &[("anthropic-version", version)], &body)).await;
            assert_eq!(status, StatusCode::OK, "{path} {version}: {text}");
        }
        let refused = |headers: Vec<(&'static str, &'static str)>| {
            let (app, body) = (rig.app.clone(), body.clone());
            async move {
                let (status, _, text) = call(&app, sent(path, &headers, &body)).await;
                (status.as_u16(), error_of(&serde_json::from_str(&text).unwrap()))
            }
        };
        let invalid = |says: String| (400, ("invalid_request_error".to_owned(), says));
        assert_eq!(refused(vec![]).await, invalid(format!("the `anthropic-version` header is required; {speaks}")), "{path}");
        for version in ["2024-01-01", "2023-06-1", "latest", "", "2023-06-01 ", "2023-06-01, 2026-10-21"] {
            let says = format!("`anthropic-version: {version}` is no version of the API; {speaks}");
            assert_eq!(refused(vec![("anthropic-version", version)]).await, invalid(says), "{path} {version:?}");
        }
        // Other headers of the API's clients are theirs to send.
        let (status, _, text) = call(&rig.app, sent(path, &[VERSION, ("anthropic-beta", "interleaved-thinking-2025-05-14"), ("x-app", "cli")], &body)).await;
        assert_eq!(status, StatusCode::OK, "{text}");
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 3, "an answer per version, and one more");
}

#[tokio::test]
async fn the_key_comes_in_either_header_and_without_it_nothing_is_said() {
    let rig = scripted(ServerConfig { api_key: Some("local-test-key".into()), ..server_config() });
    for (path, body) in [(PATH, message(json!({"messages": user("q")}))), (COUNT, body(json!({"messages": user("q")})))] {
        let status_of = |headers: Vec<(&'static str, &'static str)>| {
            let (app, body) = (rig.app.clone(), body.clone());
            async move { call(&app, sent(path, &headers, &body)).await }
        };
        for right in [
            vec![VERSION, ("x-api-key", "local-test-key")],
            vec![VERSION, ("authorization", "Bearer local-test-key")],
            // One right one is enough.
            vec![VERSION, ("x-api-key", "wrong"), ("authorization", "Bearer local-test-key")],
            vec![VERSION, ("x-api-key", "local-test-key"), ("authorization", "Bearer wrong")],
        ] {
            let (status, _, text) = status_of(right.clone()).await;
            assert_eq!(status, StatusCode::OK, "{path} {right:?}: {text}");
        }
        for wrong in [
            vec![VERSION],
            vec![VERSION, ("x-api-key", "wrong")],
            vec![VERSION, ("x-api-key", "local-test-key ")],
            vec![VERSION, ("x-api-key", "local-test-ke")],
            vec![VERSION, ("x-api-key", "")],
            vec![VERSION, ("authorization", "Bearer wrong")],
            vec![VERSION, ("authorization", "local-test-key")],
            vec![VERSION, ("authorization", "Basic local-test-key")],
            vec![VERSION, ("x-api-key", "Bearer local-test-key")],
            // The key before the version: whoever has none is told nothing else.
            vec![],
            vec![("anthropic-version", "1999-01-01")],
        ] {
            let (status, headers, text) = status_of(wrong.clone()).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} {wrong:?}");
            let message = "missing or invalid API key: it goes into the `x-api-key` header, or into `Authorization` as a bearer token";
            assert_eq!(text, format!("{{\"type\":\"error\",\"error\":{{\"type\":\"authentication_error\",\"message\":\"{message}\"}}}}"), "{path} {wrong:?}");
            assert!(headers.iter().any(|(k, v)| k == "www-authenticate" && v == "Bearer realm=\"sparkplug\""), "{headers:?}");
            assert!(!text.contains("local-test-key"));
        }
        // With the key, the version is asked for.
        let (status, _, text) = status_of(vec![("x-api-key", "local-test-key")]).await;
        assert_eq!((status.as_u16(), error_of(&serde_json::from_str(&text).unwrap()).0.as_str()), (400, "invalid_request_error"));
        // Whoever has no key learns nothing of the method either.
        let (status, _, text) = call(&rig.app, Request::get(path).header("anthropic-version", "2023-06-01").body(Body::empty()).unwrap()).await;
        assert_eq!((status.as_u16(), error_of(&serde_json::from_str(&text).unwrap()).0.as_str()), (401, "authentication_error"), "{path}");
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 4, "the engine saw the four that had the key");

    // A server without a key asks for none, and looks at none.
    let open = scripted(server_config());
    for headers in [vec![VERSION], vec![VERSION, ("x-api-key", "whatever")], vec![VERSION, ("authorization", "Bearer whatever")]] {
        let (status, _, text) = call(&open.app, sent(PATH, &headers, &message(json!({"messages": user("q")})))).await;
        assert_eq!(status, StatusCode::OK, "{headers:?}: {text}");
    }
}

/// Whoever in the server refuses a request of this API says so in its envelope.
#[tokio::test]
async fn every_error_is_in_the_envelope_of_the_api() {
    let rig = scripted(ServerConfig { max_body_bytes: 4096, ..server_config() });
    let ask = message(json!({"messages": user("a")}));
    // The engine: a full queue asks to come again, and so does a server that takes nothing more.
    rig.source.reject_next(Rejected::QueueFull);
    let (status, headers, v) = post(&rig, PATH, &ask).await;
    assert_eq!((status.as_u16(), error_of(&v).0.as_str()), (429, "rate_limit_error"));
    assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "1"), "{headers:?}");
    rig.source.reject_next(Rejected::NotAccepting);
    let (status, kind, says) = refusal(&rig, PATH, &ask).await;
    assert_eq!((status, kind.as_str(), says.as_str()), (529, "overloaded_error", "the server is shutting down"));
    rig.source.reject_next(Rejected::TooLong { prompt: 9_000, max_context: 1_024 });
    let (status, kind, says) = refusal(&rig, PATH, &ask).await;
    assert_eq!((status, kind.as_str(), says.as_str()), (400, "invalid_request_error", "prompt is too long: 9000 tokens > 1024 maximum"));
    // The method, for both paths.
    for path in [PATH, COUNT] {
        for method in ["GET", "PUT", "DELETE"] {
            let request = Request::builder().method(method).uri(path).header("anthropic-version", "2023-06-01").body(Body::empty()).unwrap();
            let (status, headers, text) = call(&rig.app, request).await;
            let (kind, says) = error_of(&serde_json::from_str(&text).unwrap());
            assert_eq!((status.as_u16(), kind.as_str()), (405, "invalid_request_error"), "{method} {path}: {says}");
            assert!(says.contains(method) && says.contains(path), "{says}");
            assert!(headers.iter().any(|(k, v)| k == "allow" && v.contains("POST")), "{headers:?}");
        }
    }
    // A body that is too large.
    let large = message(json!({"messages": user(&"a".repeat(5000))}));
    for path in [PATH, COUNT] {
        let (status, headers, v) = post(&rig, path, &large).await;
        assert_eq!((status.as_u16(), error_of(&v).0.as_str()), (413, "request_too_large"), "{path}");
        assert!(headers.iter().any(|(k, v)| k == "connection" && v == "close"), "{headers:?}");
    }

    // An engine that fails: before the stream a status, in it an event, and nothing after that.
    rig.source.manual();
    let start = |stream: bool| {
        let (app, ask) = (rig.app.clone(), message(json!({"messages": user("a"), "stream": stream})));
        tokio::spawn(async move { call(&app, sent(PATH, &[VERSION], &ask)).await })
    };
    let begun = Event::Started { prompt_tokens: 7, cached_tokens: 0, queue_wait: MS };
    let says = |items: &[&str]| Event::Tokens { ids: rig.ids(items).into_iter().collect(), logprobs: None };
    let lost = || Event::Failed(EngineError::Device("lost".into()));
    let request = start(true);
    let feed = rig.source.feed(0).await;
    for event in [begun.clone(), says(&["It"]), says(&[" is"]), lost()] {
        feed.send(event).await.unwrap();
    }
    let (status, _, text) = request.await.unwrap();
    let events = events_of(&text);
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        events.iter().map(|e| e["type"].as_str().unwrap()).collect::<Vec<_>>(),
        ["message_start", "content_block_start", "content_block_delta", "content_block_delta", "error"]
    );
    assert_eq!(events[4], json!({"type": "error", "error": {"type": "api_error", "message": "lost"}}));
    assert!(text.ends_with("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"lost\"}}\n\n"), "{text}");
    // Before the first token there is nothing but the error.
    let request = start(true);
    rig.source.feed(1).await.send(Event::Failed(EngineError::Stopped)).await.unwrap();
    let events = events_of(&request.await.unwrap().2);
    assert_eq!(events, [json!({"type": "error", "error": {"type": "overloaded_error", "message": "the server is shutting down"}})]);
    // An answer in one piece fails with a status.
    let request = start(false);
    let feed = rig.source.feed(2).await;
    for event in [begun, says(&["It"]), lost()] {
        feed.send(event).await.unwrap();
    }
    let (status, _, text) = request.await.unwrap();
    assert_eq!((status.as_u16(), error_of(&serde_json::from_str(&text).unwrap())), (500, ("api_error".to_owned(), "lost".to_owned())));
    // A request for whose state the device has no memory (`--on-demand-kv`) is told to come again, like one that finds
    // the queue full, and it counts as refused.
    let full = || Event::Failed(EngineError::OutOfMemory("no memory for 4096 positions".into()));
    let refused = rig.state.metrics().outcome(Outcome::Rejected);
    let request = start(false);
    rig.source.feed(3).await.send(full()).await.unwrap();
    let (status, headers, text) = request.await.unwrap();
    let (kind, why) = error_of(&serde_json::from_str(&text).unwrap());
    assert_eq!((status.as_u16(), kind.as_str(), why.contains("no memory for 4096 positions")), (429, "rate_limit_error", true), "{text}");
    assert!(headers.iter().any(|(name, seconds)| name == "retry-after" && seconds == "5"), "{headers:?}");
    let request = start(true);
    rig.source.feed(4).await.send(full()).await.unwrap();
    let events = events_of(&request.await.unwrap().2);
    assert_eq!((events.len(), &events[0]["type"], &events[0]["error"]["type"]), (1, &json!("error"), &json!("rate_limit_error")), "{events:?}");
    assert_eq!(rig.state.metrics().outcome(Outcome::Rejected), refused + 2);
}

/// A client that waits is told that the server is there, in a way that the API has for it. By a clock that goes on only
/// when nobody has anything to do: how busy the machine is makes no difference.
#[tokio::test(start_paused = true)]
async fn pings_flow_while_the_request_waits_for_its_first_token() {
    let rig = scripted(ServerConfig { keep_alive: Duration::from_millis(20), ..server_config() });
    rig.source.manual();
    let app = rig.app.clone();
    let ask = message(json!({"messages": user("q"), "stream": true}));
    let response = tokio::spawn(async move { call(&app, sent(PATH, &[VERSION], &ask)).await });
    let feed = rig.source.feed(0).await;
    tokio::time::sleep(Duration::from_millis(110)).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::from_millis(100) }).await.unwrap();
    feed.send(Event::Tokens { ids: rig.ids(&["Hi"]).into_iter().collect(), logprobs: None }).await.unwrap();
    tokio::time::sleep(Duration::from_millis(70)).await;
    feed.send(Event::Tokens { ids: rig.ids(&["</s>"]).into_iter().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    let (status, _, text) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert!(text.starts_with("event: ping\ndata: {\"type\":\"ping\"}\n\nevent: ping\n"), "{text}");
    let events = events_of(&text);
    let first = events.iter().position(|e| e["type"] != "ping").unwrap();
    assert!(first >= 2, "at least two pings in 110 ms at 20 ms: {events:?}");
    assert!(events[..first].iter().all(|e| *e == json!({"type": "ping"})), "{events:?}");
    assert!(events[first..].iter().all(|e| e["type"] != "ping"), "none once tokens flow: {events:?}");
    assert_eq!(assembled(&events[first..])["content"], json!([{"type": "text", "text": "Hi"}]));
    // The chat's stream waits as it did: with a comment.
    let app = rig.app.clone();
    let response = tokio::spawn(async move { call(&app, chat(&body(json!({"messages": user("q"), "stream": true})))).await });
    let feed = rig.source.feed(1).await;
    tokio::time::sleep(Duration::from_millis(70)).await;
    feed.send(Event::Failed(EngineError::Stopped)).await.unwrap();
    let text = response.await.unwrap().2;
    assert!(text.starts_with(": keep-alive\n\n") && !text.contains("ping"), "{text}");
}

// ---------------------------------------------------------------------------------------------
// The prompt cache.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn the_usage_says_what_came_from_the_cache_and_counts_nothing_twice() {
    let rig = scripted(server_config());
    let steps: &[&[&str]] = &[&["It is"], &[" so.", "</s>"]];
    let output = rig.steps(steps).concat().len();
    let system = "You answer questions about the weather. ".repeat(20);
    let marked = json!([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]);
    let prompt_of = |rig: &Rig| rig.source.last().prompt.len();
    let cases = [
        // Nothing asked: what the cache had is read from it all the same, and the rest is input.
        (json!({"system": system}), 64, false),
        (json!({"system": system}), 0, false),
        // Asked, anywhere: the rest is written.
        (json!({"system": marked}), 64, true),
        (json!({"system": marked}), 0, true),
        (json!({"system": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}), 64, true),
        (json!({"system": system, "tools": [with(&weather(), json!({"cache_control": {"type": "ephemeral", "ttl": "5m"}}))]}), 64, true),
        // Asked, by a request that leaves nothing in the cache.
        (json!({"system": marked, "x_cache": "use_only"}), 64, false),
        (json!({"system": marked, "x_cache": "bypass"}), 0, false),
    ];
    for (fields, cached, writes) in cases {
        let fields = with(&fields, json!({"messages": user("Rain?")}));
        rig.source.script_cached(rig.steps(steps), cached);
        let v = answer(&rig, fields.clone()).await;
        let (prompt, cached) = (prompt_of(&rig), cached as usize);
        let rest = prompt - cached;
        let want = if writes { usage(0, rest, cached, output) } else { usage(rest, 0, cached, output) };
        assert_eq!(v["usage"], want, "{fields}");
        let sum: u64 = ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"].iter().map(|name| v["usage"][name].as_u64().unwrap()).sum();
        assert_eq!(sum as usize, prompt, "{fields}");
        // The stream knows it when it begins.
        rig.source.script_cached(rig.steps(steps), cached as u32);
        let events = stream(&rig, fields.clone()).await;
        assert_eq!(events[0]["message"]["usage"], with(&want, json!({"output_tokens": 0})), "{fields}");
        assert_eq!(assembled(&events)["usage"], want, "{fields}");
    }
}

/// Over the real engine, whose cache it is.
#[tokio::test]
async fn a_prompt_that_comes_again_is_read_from_the_real_cache() {
    let rig = real(server_config(), EngineOptions::default());
    let system = json!([{"type": "text", "text": "The quick brown fox jumps over the lazy dog. ".repeat(12), "cache_control": {"type": "ephemeral"}}]);
    let ask = |question: &str, more: Value| with(&json!({"system": system, "messages": user(question), "max_tokens": 4, "temperature": 0}), more);
    let counted = |fields: Value| {
        let (app, body) = (rig.app.clone(), body(fields));
        async move {
            let (status, _, text) = call(&app, sent(COUNT, &[VERSION], &body)).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            serde_json::from_str::<Value>(&text).unwrap()["input_tokens"].as_u64().unwrap()
        }
    };
    let parts = |v: &Value| ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"].map(|name| v["usage"][name].as_u64().unwrap());
    let prompt = counted(ask("Why?", json!({}))).await;
    assert!(prompt > 100, "{prompt}");

    // Nothing is there yet: all of the prompt is written.
    let first = answer(&rig, ask("Why?", json!({}))).await;
    assert_eq!(parts(&first), [0, prompt, 0], "{first}");
    // The same again: read, but for what the engine computes anew of any prompt.
    let second = answer(&rig, ask("Why?", json!({}))).await;
    let [input, written, read] = parts(&second);
    assert!(read >= 64 && read >= prompt - 8, "{second}");
    assert_eq!((input, written + read), (0, prompt), "{second}");
    assert_eq!(second["content"], first["content"], "a greedy answer does not depend on where its prompt came from");
    // The conversation goes on: what it was is read, the new turn written.
    let messages =
        json!([{"role": "user", "content": "Why?"}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "And since when?"}]);
    let next = counted(ask("", json!({"messages": messages}))).await;
    let third = answer(&rig, ask("", json!({"messages": messages}))).await;
    let [input, written, read] = parts(&third);
    assert!(read >= prompt - 8 && read < next && written > 0, "{third}");
    assert_eq!((input, written + read), (0, next), "{third}");
    // A stream says so in its first event, and a request that marks nothing reads as well.
    let events = stream(&rig, json!({"system": system[0]["text"], "messages": user("Why?"), "max_tokens": 4, "temperature": 0})).await;
    let [input, written, read] = parts(&events[0]["message"]);
    assert!(read >= 64 && input > 0, "{events:?}");
    assert_eq!((written, input + read), (0, prompt));
    assert_eq!(assembled(&events)["content"], first["content"]);
    // A request that passes the cache by reads nothing and writes nothing.
    let aside = answer(&rig, ask("Why?", json!({"x_cache": "bypass"}))).await;
    assert_eq!(parts(&aside), [prompt, 0, 0], "{aside}");
}

/// The header of a sub-agent of Claude Code.
const SUB_AGENT: (&str, &str) = ("x-claude-code-agent-id", "a93c23542b6d94548");

/// What a request asks to be kept, as the engine is told it: from the marks, the header and the server's own fields.
#[tokio::test]
async fn a_mark_reaches_the_engine_as_a_lifetime() {
    let rig = scripted(server_config());
    let block = |control: Value| json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": control}]}]});
    let (five, hour) = (json!({"type": "ephemeral"}), json!({"type": "ephemeral", "ttl": "1h"}));
    let kept = |secs| CacheRetention { ttl: Some(Duration::from_secs(secs)), ..Default::default() };
    let none = CacheRetention::default();
    // Claude Code's own `user_id`, a text that happens to be JSON.
    let id = r#"{"device_id":"d","account_uuid":"","session_id":"s"}"#;
    let key = Some(CacheKey::of(id.as_bytes()));
    let cases = [
        (json!({"messages": user("q")}), none, none),
        (block(five.clone()), kept(300), none),
        (block(json!({"type": "ephemeral", "ttl": "5m"})), kept(300), none),
        (block(hour.clone()), kept(3_600), none),
        (with(&block(five.clone()), json!({"cache_control": hour})), kept(3_600), none),
        (with(&block(five.clone()), json!({"metadata": {"user_id": id}})), CacheRetention { key, ..kept(300) }, CacheRetention { key, ..none }),
        (json!({"messages": user("q"), "metadata": {"user_id": id}}), CacheRetention { key, ..none }, CacheRetention { key, ..none }),
        (with(&block(hour.clone()), json!({"x_cache_ttl_s": 60})), kept(60), kept(60)),
    ];
    for (fields, main, sub) in cases {
        for (headers, want) in [(&[VERSION][..], main), (&[VERSION, SUB_AGENT][..], sub)] {
            let (status, _, text) = call(&rig.app, sent(PATH, headers, &message(fields.clone()))).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            assert_eq!(rig.source.last().retention, want, "{fields} {headers:?}");
        }
    }
    // A large body is read on another thread, and the header goes along.
    let large = with(&block(five.clone()), json!({"metadata": {"user_id": "u".repeat(20_000)}}));
    for (headers, ttl) in [(&[VERSION][..], Some(Duration::from_secs(300))), (&[VERSION, SUB_AGENT][..], None)] {
        let (status, _, text) = call(&rig.app, sent(PATH, headers, &message(large.clone()))).await;
        assert_eq!((status, rig.source.last().retention.ttl), (StatusCode::OK, ttl), "{text}");
    }
    // The header counts by its name: one sent empty still names a sub-agent.
    let (status, _, text) = call(&rig.app, sent(PATH, &[VERSION, (SUB_AGENT.0, "")], &message(block(five.clone())))).await;
    assert_eq!((status, rig.source.last().retention), (StatusCode::OK, none), "{text}");
    // A count is that of the prompt, whatever is marked and whoever asks, and the engine hears nothing of it.
    let before = rig.source.requests.lock().unwrap().len();
    let mut counts = vec![];
    for fields in [json!({"messages": user("q")}), block(five), large] {
        for headers in [&[VERSION][..], &[VERSION, SUB_AGENT][..]] {
            let (status, _, text) = call(&rig.app, sent(COUNT, headers, &message(fields.clone()))).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            counts.push(text);
        }
    }
    assert!(counts.iter().all(|count| *count == counts[0]), "{counts:?}");
    assert_eq!(rig.source.requests.lock().unwrap().len(), before);
}

/// An agent on `/v1/messages`, over the real engine: a conversation that starts sub-agents, waits for them and
/// goes on, turn after turn. Returns the prompt tokens of its later turns, those read from the cache, and its texts.
async fn an_agent(retention: RetentionLimits, marks: bool, named: bool) -> (u64, u64, Vec<Value>) {
    let rig = real(server_config(), EngineOptions { slots: 4, retention, ..Default::default() });
    let ask = |messages: Value, headers: Vec<(&'static str, &'static str)>| {
        // As Claude Code marks them: the system prompt and the last block of the conversation, sub-agents or not.
        let mut messages = messages;
        let mut system = json!([{"type": "text", "text": "You are an agent. Use your tools."}]);
        if marks {
            let mark = json!({"type": "ephemeral"});
            system[0]["cache_control"] = mark.clone();
            messages.as_array_mut().unwrap().last_mut().unwrap()["content"][0]["cache_control"] = mark;
        }
        let fields = json!({"system": system, "messages": messages, "max_tokens": 4, "temperature": 0, "metadata": {"user_id": "session"}});
        let request = sent(PATH, &headers, &message(fields));
        let app = rig.app.clone();
        async move {
            let (status, _, text) = call(&app, request).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            serde_json::from_str::<Value>(&text).unwrap()
        }
    };
    let says = |role: &str, text: &str| json!({"role": role, "content": [{"type": "text", "text": text}]});
    let of_a_sub_agent = if named { vec![VERSION, SUB_AGENT] } else { vec![VERSION] };
    let mut messages = vec![says("user", &"The quick brown fox jumps over the lazy dog. ".repeat(8))];
    let (mut prompt, mut read, mut texts) = (0, 0, vec![]);
    for turn in 0..4 {
        let v = ask(json!(messages), vec![VERSION]).await;
        if turn > 0 {
            let usage = |name: &str| v["usage"][name].as_u64().unwrap();
            read += usage("cache_read_input_tokens");
            prompt += usage("cache_read_input_tokens") + usage("cache_creation_input_tokens") + usage("input_tokens");
        }
        texts.push(v["content"].clone());
        messages.push(says("assistant", "I start six sub-agents."));
        for sub in 0..6 {
            let mut own = vec![says("user", &format!("Part {turn}.{sub}. ").repeat(20))];
            ask(json!(own), of_a_sub_agent.clone()).await;
            own.extend([says("assistant", "I read a file."), says("user", "It is empty.")]);
            ask(json!(own), of_a_sub_agent.clone()).await;
        }
        messages.push(says("user", "They are done. Go on."));
    }
    (prompt, read, texts)
}

/// Every request is marked, as Claude Code does it. If all marks counted alike the waiting conversation would be the
/// first to go, as it is without marks, until it has lost its slot once; the header of the sub-agents tells whose marks
/// are worth something. Run it with `--nocapture` for the table.
#[tokio::test]
async fn an_agent_that_marks_every_request_keeps_its_conversation_if_its_sub_agents_are_named() {
    let limits = RetentionLimits::default();
    let off = RetentionLimits { max_ttl: Duration::ZERO, ..limits };
    let cases = [
        ("nothing marked", limits, false, true, false),
        ("all marked, no header on the sub-agents", limits, true, false, false),
        ("all marked, the sub-agents named", limits, true, true, true),
        ("the same with --cache-retention-max 0", off, true, true, false),
    ];
    let mut all = vec![];
    for (name, limits, marks, named, kept) in cases {
        let (prompt, read, texts) = an_agent(limits, marks, named).await;
        println!("{name:<42} {read:>5} of {prompt} prompt tokens read from the cache");
        // What the sub-agents share with it is its system prompt, which is short.
        assert!(if kept { read * 10 > prompt * 8 } else { read * 2 < prompt }, "{name}: {read} of {prompt}");
        all.push((prompt, texts));
    }
    assert!(all.windows(2).all(|pair| pair[0] == pair[1]), "the same prompts and answers, wherever they came from");
}

#[tokio::test]
async fn cache_control_is_checked_wherever_it_stands() {
    let rig = scripted(server_config());
    let tool = |control: Value| json!([with(&weather(), json!({"cache_control": control}))]);
    let call = json!({"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {}});
    /// A place that a `cache_control` can have, and a request that has one there.
    type Place = (&'static str, Box<dyn Fn(Value) -> Value>);
    let places: [Place; 7] = [
        ("cache_control", Box::new(|c| json!({"messages": user("q"), "cache_control": c}))),
        ("system[0].cache_control", Box::new(|c| json!({"messages": user("q"), "system": [{"type": "text", "text": "s", "cache_control": c}]}))),
        ("tools[0].cache_control", Box::new(move |c| json!({"messages": user("q"), "tools": tool(c)}))),
        (
            "messages[0].content[0].cache_control",
            Box::new(|c| json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": c}]}]})),
        ),
        (
            "messages[1].content[0].cache_control",
            Box::new({
                let call = call.clone();
                move |c| {
                    json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [with(&call, json!({"cache_control": c}))]},
                                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e"}]}], "tools": [weather()]})
                }
            }),
        ),
        (
            "messages[2].content[0].cache_control",
            Box::new({
                let call = call.clone();
                move |c| {
                    json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [call]},
                                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "cache_control": c}]}], "tools": [weather()]})
                }
            }),
        ),
        (
            "messages[2].content[0].content[0].cache_control",
            Box::new(move |c| {
                json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [call]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": [{"type": "text", "text": "r", "cache_control": c}]}]}], "tools": [weather()]})
            }),
        ),
    ];
    for (place, fields) in &places {
        for valid in [json!({"type": "ephemeral"}), json!({"type": "ephemeral", "ttl": "5m"}), json!({"type": "ephemeral", "ttl": "1h"}), Value::Null] {
            for (path, body) in [(PATH, message(fields(valid.clone()))), (COUNT, body(fields(valid.clone())))] {
                let (status, _, v) = post(&rig, path, &body).await;
                assert_eq!(status, StatusCode::OK, "{path} {place} {valid}: {v}");
            }
        }
        for (wrong, says) in [
            (json!({"type": "persistent"}), format!("`{place}.type` must be \"ephemeral\"")),
            (json!({}), format!("`{place}.type` must be \"ephemeral\"")),
            (json!({"ttl": "5m"}), format!("`{place}.type` must be \"ephemeral\"")),
            (json!({"type": "ephemeral", "ttl": "24h"}), format!("`{place}.ttl` must be \"5m\" or \"1h\"")),
            (json!({"type": "ephemeral", "ttl": "5 m"}), format!("`{place}.ttl` must be \"5m\" or \"1h\"")),
            (json!({"type": "ephemeral", "ttl": 3600}), format!("`{place}.ttl` must be \"5m\" or \"1h\"")),
            (json!("ephemeral"), format!("`{place}` must be an object, not a string")),
            (json!(true), format!("`{place}` must be an object, not a boolean")),
        ] {
            for (path, body) in [(PATH, message(fields(wrong.clone()))), (COUNT, body(fields(wrong.clone())))] {
                assert_eq!(invalid(&rig, path, &body).await, says, "{path} {wrong}");
            }
        }
    }
    // Asking for the cache changes what is said of the prompt and how long it is kept, never the prompt.
    answer(&rig, json!({"seed": 1, "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]}], "cache_control": {"type": "ephemeral"}})).await;
    let marked = asked(&rig.source.last());
    answer(&rig, json!({"seed": 1, "messages": user("q")})).await;
    assert_eq!(marked, asked(&rig.source.last()));
}

// ---------------------------------------------------------------------------------------------
// Counting.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_count_is_the_length_of_the_prompt_and_asks_the_engine_for_nothing() {
    let rig = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let count = |fields: Value| {
        let (app, body) = (rig.app.clone(), body(fields));
        async move {
            let (status, headers, text) = call(&app, sent(COUNT, &[VERSION], &body)).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"), "{headers:?}");
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(v.as_object().unwrap().len(), 1, "{v}");
            v["input_tokens"].as_u64().unwrap() as usize
        }
    };
    let history = json!([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "A call.", "signature": SIGNATURE}, {"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": "18 degrees"}, {"type": "text", "text": "So?"}]},
    ]);
    let requests = [
        json!({"messages": user("Hello")}),
        json!({"messages": user("Hello"), "system": "Be brief."}),
        json!({"messages": user("Hello"), "system": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": " Be kind.", "cache_control": {"type": "ephemeral"}}]}),
        json!({"messages": user("Hello"), "system": "Be brief.", "tools": [weather()]}),
        json!({"messages": user("Hello"), "tools": [weather()], "tool_choice": {"type": "tool", "name": "get_weather"}}),
        json!({"messages": history, "tools": [weather()], "thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 2048}),
        json!({"messages": history, "tools": [weather()], "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}),
    ];
    let mut counts = vec![];
    for fields in requests {
        let counted = count(fields.clone()).await;
        let before = rig.source.requests.lock().unwrap().len();
        assert_eq!(before, counts.len(), "a count is no request to the engine");
        // The prompt of the request itself has as many tokens.
        answer(&rig, fields.clone()).await;
        assert_eq!(counted, rig.source.last().prompt.len(), "{fields}");
        counts.push(counted);
    }
    assert!(counts[0] < counts[1] && counts[1] < counts[2] && counts[1] < counts[3], "{counts:?}");
    // A request for an answer may be sent as it is.
    let whole = json!({"messages": user("Hello"), "max_tokens": 5, "stream": true, "temperature": 0.2, "top_p": 0.5, "top_k": 3, "stop_sequences": ["x"],
                       "metadata": {"user_id": "u"}, "cache_control": {"type": "ephemeral"}});
    assert_eq!(count(whole).await, counts[0]);
    // However long: a prompt that no request could send is counted, and the request for an answer says why it is none.
    let long = json!({"messages": user(&"word ".repeat(6000))});
    let counted = count(long.clone()).await;
    assert!(counted > 4096, "{counted}");
    let (status, kind, says) = refusal(&rig, PATH, &message(long)).await;
    assert_eq!((status, kind.as_str()), (400, "invalid_request_error"), "{says}");
    // It stops counting once the prompt is too long, so it names no more than there are.
    let named: usize = says.split(' ').find_map(|word| word.parse().ok()).unwrap();
    assert!(says.starts_with("prompt is too long: ") && says.ends_with(" tokens > 1024 maximum"), "{says}");
    assert!((1_025..=counted).contains(&named), "{says}");
    // What is wrong with the request is wrong with its count.
    assert_eq!(invalid(&rig, COUNT, &body(json!({}))).await, "`messages` is required");
    assert_eq!(invalid(&rig, COUNT, &json!({"messages": user("q")}).to_string()).await, "`model` is required");
    assert!(invalid(&rig, COUNT, &body(json!({"messages": user("q"), "speed": "fast"}))).await.contains("speed"));
    assert_eq!(invalid(&rig, COUNT, &body(json!({"messages": user("q"), "stop": ["x"]}))).await, "`stop` is not supported: this endpoint has `stop_sequences`");
    assert_eq!(rig.source.requests.lock().unwrap().len(), counts.len());
    let m = rig.metrics().await;
    let ended = |outcome: &str| {
        let row = format!("sparkplug_requests_total{{outcome=\"{outcome}\"}} ");
        m.lines().find_map(|line| line.strip_prefix(&row)).unwrap().parse::<usize>().unwrap()
    };
    assert_eq!(ended("stop") + ended("tool_calls"), counts.len(), "no count is a request to generate");
}

// ---------------------------------------------------------------------------------------------
// The other chat formats, and the other endpoints.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_model_with_a_chat_format_of_its_own_answers_in_blocks_too() {
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        let tools = json!([{"name": "edit", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}}},
                           {"name": "now", "input_schema": {"type": "object"}}]);
        let fields = json!({"system": "Be brief.", "messages": user("q"), "tools": tools, "thinking": {"type": "adaptive"}, "max_tokens": 600});
        let [plain, calls] = answers(grammar);
        rig.say(&script(&plain));
        let v = answer(&rig, fields.clone()).await;
        assert_eq!(
            v["content"],
            json!([{"type": "thinking", "thinking": "Two plus two.", "signature": SIGNATURE}, {"type": "text", "text": "It is four."}]),
            "{grammar:?}"
        );
        assert_eq!(v["stop_reason"], "end_turn");
        rig.say(&script(&calls));
        let v = answer(&rig, fields.clone()).await;
        let blocks = v["content"].as_array().unwrap();
        assert_eq!(blocks.iter().map(|b| b["type"].as_str().unwrap()).collect::<Vec<_>>(), ["thinking", "text", "tool_use", "tool_use"], "{grammar:?}: {v}");
        assert_eq!((&blocks[2]["name"], &blocks[3]["name"], &blocks[3]["input"]), (&json!("edit"), &json!("now"), &json!({})), "{grammar:?}: {v}");
        assert!(blocks[2]["input"].is_object() && blocks[2]["input"].get("_invalid_json").is_none(), "{grammar:?}: {v}");
        assert_eq!(v["stop_reason"], "tool_use");
        rig.say(&script(&calls));
        let events = stream(&rig, fields.clone()).await;
        assert_eq!(comparable(&assembled(&events)), comparable(&v), "{grammar:?}");
        // The answer goes back, with what its tools gave.
        let results: Vec<Value> = blocks[2..].iter().map(|b| json!({"type": "tool_result", "tool_use_id": b["id"], "content": "done"})).collect();
        let messages = json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": blocks}, {"role": "user", "content": results}]);
        answer(&rig, with(&fields, json!({"messages": messages}))).await;
        let prompt = rig.show(&rig.source.last().prompt);
        assert!(prompt.contains("(I need it.)Let me see.") && prompt.contains("done for "), "{grammar:?}: {prompt}");
        let (status, _, counted) = post(&rig, COUNT, &body(with(&fields, json!({"messages": messages})))).await;
        assert_eq!((status, &counted["input_tokens"]), (StatusCode::OK, &json!(rig.source.last().prompt.len())), "{grammar:?}");
    }
}

/// The endpoints that were there are as they were: their key, their errors, their streams.
#[tokio::test]
async fn the_other_endpoints_are_as_they_were() {
    let rig = scripted(ServerConfig { api_key: Some("local-test-key".into()), ..server_config() });
    let bearer = ("authorization", "Bearer local-test-key");
    let chat_body = body(json!({"messages": user("q")}));
    let unauthorized =
        json!({"error": {"message": "missing or invalid bearer token", "type": "authentication_error", "param": null, "code": "invalid_api_key"}});
    // `x-api-key` is the key of the Messages API only, and its version header means nothing to the others.
    for (path, body) in [
        (CHAT, chat_body.clone()),
        ("/v1/responses", body(json!({"input": "q"}))),
        ("/v1/completions", body(json!({"prompt": "q"}))),
        ("/tokenize", body(json!({"prompt": "q"}))),
    ] {
        for headers in [vec![], vec![("x-api-key", "local-test-key")], vec![VERSION, ("x-api-key", "local-test-key")], vec![("authorization", "Bearer wrong")]]
        {
            let (status, _, text) = call(&rig.app, sent(path, &headers, &body)).await;
            assert_eq!((status, serde_json::from_str::<Value>(&text).unwrap()), (StatusCode::UNAUTHORIZED, unauthorized.clone()), "{path} {headers:?}");
        }
        let (status, _, text) = call(&rig.app, sent(path, &[bearer], &body)).await;
        assert_eq!(status, StatusCode::OK, "{path}: {text}");
    }
    for path in ["/v1/models", "/v1/models/spark"] {
        let get = |headers: Vec<(&'static str, &'static str)>| {
            let mut request = Request::get(path);
            for (name, value) in headers {
                request = request.header(name, value);
            }
            call(&rig.app, request.body(Body::empty()).unwrap())
        };
        let (status, _, text) = get(vec![("x-api-key", "local-test-key")]).await;
        assert_eq!((status, serde_json::from_str::<Value>(&text).unwrap()), (StatusCode::UNAUTHORIZED, unauthorized.clone()), "{path}");
        let (status, _, text) = get(vec![bearer]).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        let model = if path == "/v1/models" { &v["data"][0] } else { &v };
        assert_eq!((&model["id"], &model["object"]), (&json!("spark"), &json!("model")), "{v}");
    }

    // Their errors have the shape they had, whatever went wrong.
    let (status, _, text) = call(&rig.app, sent(CHAT, &[bearer], &body(json!({"messages": []})))).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((status, error_code(&v).as_str(), &v["error"]["type"]), (StatusCode::BAD_REQUEST, "invalid_value", &json!("invalid_request_error")));
    let (status, _, text) = call(&rig.app, sent(CHAT, &[bearer], &json!({"model": "claude", "messages": user("q")}).to_string())).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((status, error_code(&v).as_str(), &v["error"]["type"]), (StatusCode::NOT_FOUND, "model_not_found", &json!("invalid_request_error")));
    rig.source.reject_next(Rejected::NotAccepting);
    let (status, _, text) = call(&rig.app, sent(CHAT, &[bearer], &chat_body)).await;
    assert_eq!((status, error_code(&serde_json::from_str(&text).unwrap()).as_str()), (StatusCode::SERVICE_UNAVAILABLE, "shutting_down"));
    let (status, _, text) = call(&rig.app, Request::get(CHAT).header("authorization", "Bearer local-test-key").body(Body::empty()).unwrap()).await;
    assert_eq!((status, error_code(&serde_json::from_str(&text).unwrap()).as_str()), (StatusCode::METHOD_NOT_ALLOWED, "method_not_supported"));
    let (status, _, text) =
        call(&rig.app, Request::get("/v1/messages/batches").header("authorization", "Bearer local-test-key").body(Body::empty()).unwrap()).await;
    assert_eq!((status, error_code(&serde_json::from_str(&text).unwrap()).as_str()), (StatusCode::NOT_FOUND, "not_found"));

    // The chat's answer, its stream and its stop strings.
    let steps: &[&[&str]] = &[&["[THINK]", "Hm", "[/THINK]", "It is"], &[" four. END", " more", "</s>"]];
    rig.say(steps);
    let (_, _, text) = call(&rig.app, sent(CHAT, &[bearer], &body(json!({"messages": user("q"), "stop": ["END", "four"]})))).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    let choice = &v["choices"][0];
    assert_eq!((&v["object"], &choice["finish_reason"], &choice["message"]["content"]), (&json!("chat.completion"), &json!("stop"), &json!("It is ")));
    assert_eq!(choice["message"]["reasoning"], "Hm");
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-") && choice.get("stop_sequence").is_none() && v.get("type").is_none(), "{v}");
    rig.say(steps);
    let (_, headers, text) = call(&rig.app, sent(CHAT, &[bearer], &body(json!({"messages": user("q"), "stream": true})))).await;
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "text/event-stream; charset=utf-8"));
    assert!(text.ends_with("data: [DONE]\n\n") && !text.contains("event:"), "{text}");
    assert_eq!(assemble(&chunks_of(&sse_events(&text))).content, "It is four. END more");
    rig.say(steps);
    let (_, _, text) = call(&rig.app, sent("/v1/responses", &[bearer], &body(json!({"input": "q", "stream": true})))).await;
    let events = response_events(&text);
    assert_eq!(events.last().unwrap()["type"], "response.completed");
    assert!(!text.contains("message_start") && !text.contains("event: ping"), "{text}");
    // What the server describes of itself is what it described.
    let (status, _, text) = call(&rig.app, Request::get("/openapi.json").header("authorization", "Bearer local-test-key").body(Body::empty()).unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(serde_json::from_str::<Value>(&text).unwrap()["paths"].get(CHAT).is_some());
}

#[tokio::test]
async fn a_full_history_sub_agent_only_requests_a_fork_when_enabled() {
    for enabled in [false, true] {
        let rig = scripted(ServerConfig { fork_sub_agents: enabled, ..server_config() });
        let mut messages = user(&"Check the changes in this file. ".repeat(20));
        let body = |messages: &Value| message(json!({"messages":messages, "cache_control":{"type":"ephemeral"}, "metadata":{"user_id":"session"}}));
        let (status, _, text) = call(&rig.app, sent(PATH, &[VERSION], &body(&messages))).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let parent = rig.source.last();
        assert!(!parent.fork_parent && parent.retention.asks());
        messages.as_array_mut().unwrap().extend([json!({"role":"assistant","content":"I will check."}), json!({"role":"user","content":"Review the tests."})]);
        let (status, _, text) = call(&rig.app, sent(PATH, &[VERSION, SUB_AGENT], &body(&messages))).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let child = rig.source.last();
        assert!(child.prompt.starts_with(&parent.prompt));
        assert_eq!(child.fork_parent, enabled);
        assert_eq!(child.retention.key, parent.retention.key);
        assert!(!child.retention.asks());
    }
}

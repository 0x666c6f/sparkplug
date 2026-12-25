//! `POST /v1/responses`: the conversation of a chat as a list of items, and its answer as one. What the two
//! endpoints share has its tests with the chat; here a request is held to the same chat, and a stream to
//! the answer in one piece.
mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest, Timings, Usage};
use sparkplug_core::ids::TokenId;
use sparkplug_core::{EngineError, Rejected, Tokenizer};
use sparkplug_server::{Grammar, Outcome, ServerConfig, StreamGranularity};

const PATH: &str = "/v1/responses";
const LOGPROBS: &str = "message.output_text.logprobs";

fn weather() -> Value {
    json!({"type": "function", "name": "get_weather", "description": "Weather in a city", "strict": null,
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}})
}

/// A response without what differs from one to the next: ids by their kind, no times.
fn comparable(response: &Value) -> Value {
    let mut r = response.clone();
    for name in ["id", "created_at", "completed_at"] {
        r[name] = Value::Null;
    }
    for item in r["output"].as_array_mut().unwrap() {
        for name in ["id", "call_id"] {
            if let Some(id) = item.get_mut(name) {
                *id = json!(id.as_str().unwrap().split('_').next().unwrap().len());
            }
        }
    }
    r
}

/// A stream that ends as it should: its events, and the response they end with, which is held to them.
async fn streamed<T: Tokenizer>(rig: &Rig<T>, fields: &Value) -> (Vec<Value>, Value) {
    let events = response_events(&rig.stream_of(PATH, &body(with(fields, json!({"stream": true})))).await);
    let last = events.last().unwrap();
    let response = &last["response"];
    assert_eq!(last["type"], json!(format!("response.{}", response["status"].as_str().unwrap())));
    assert_eq!(json!(assembled_items(&events)), response["output"]);
    // What the first two say is what the last one says, as far as it was known.
    for e in &events[..2] {
        let known = json!({"status": "in_progress", "completed_at": null, "incomplete_details": null, "output": [], "usage": null});
        assert_eq!(e["response"], with(response, known));
    }
    (events.clone(), response.clone())
}

/// What the engine is asked for, but for the numbers that sessions of a constraint have of their own.
fn asked(r: &GenerateRequest) -> String {
    let text = format!("{r:?}");
    let mut parts = text.split(", id: ");
    let first = parts.next().unwrap().to_owned();
    parts.fold(first, |all, part| all + part.trim_start_matches(|c: char| c.is_ascii_digit()))
}

#[tokio::test]
async fn the_answer_has_the_shape_of_a_response() {
    let rig = scripted(server_config());
    rig.source.script_cached(rig.steps(&[&["It is"], &[" four.", "</s>"]]), 2);
    let v = rig.answer(PATH, &body(json!({"input": "What is two plus two?"}))).await;
    let (id, item) = (v["id"].as_str().unwrap(), v["output"][0]["id"].as_str().unwrap());
    assert!(id.starts_with("resp_") && id.len() == 27, "{id}");
    assert!(item.starts_with("msg_") && item.len() == 26, "{item}");
    let (created, completed) = (v["created_at"].as_u64().unwrap(), v["completed_at"].as_u64().unwrap());
    assert!(created > 1_700_000_000 && completed >= created);
    let prompt = rig.source.last().prompt.len();
    let completion = rig.tok_text("It is").len() + rig.tok_text(" four.").len() + 1;
    assert_eq!(
        v,
        json!({
            "id": id, "object": "response", "created_at": created, "completed_at": completed, "status": "completed", "error": null,
            "incomplete_details": null, "model": "spark",
            "output": [{"id": item, "type": "message", "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": "It is four.", "annotations": [], "logprobs": []}]}],
            "usage": {"input_tokens": prompt, "input_tokens_details": {"cached_tokens": 2}, "output_tokens": completion,
                      "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": prompt + completion},
            "instructions": null, "max_output_tokens": null, "max_tool_calls": null, "reasoning": {"effort": null, "summary": null},
            "text": {"format": {"type": "text"}}, "parallel_tool_calls": true, "top_logprobs": 0, "truncation": "disabled",
            "previous_response_id": null, "background": false, "store": false, "service_tier": "default", "metadata": {}, "user": null,
            "safety_identifier": null, "prompt_cache_key": null, "tools": [], "tool_choice": "auto",
            "temperature": 1.0, "top_p": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
        })
    );
    // A model that has nothing to say has no item to say it in.
    let v = rig.answer(PATH, &body(json!({"input": "?"}))).await;
    assert_eq!((&v["output"], &v["status"], &v["usage"]["output_tokens"]), (&json!([]), &json!("completed"), &json!(1)));
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"stop\"} 2\n"), "{m}");
}

/// The fields that decide something say what was decided; the others, what was sent.
#[tokio::test]
async fn a_response_repeats_the_request() {
    let rig = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let said = json!({
        "instructions": "Be brief.", "max_output_tokens": 40, "max_tool_calls": 3, "reasoning": {"effort": "low", "summary": "auto"},
        "parallel_tool_calls": false, "top_logprobs": 4, "truncation": "disabled", "metadata": {"z": "1", "a": "2"}, "user": "u",
        "safety_identifier": "s", "prompt_cache_key": "k", "background": false, "previous_response_id": null,
        "tool_choice": {"type": "function", "name": "get_weather"},
        // Not as the nearest `f32` is written out.
        "temperature": 0.7, "top_p": 0.95, "presence_penalty": 0.1, "frequency_penalty": -0.3,
    });
    // Accepted without a trace, or with another value than was asked for.
    let more = json!({"input": "hi", "tools": [weather(), {"type": "function", "name": "now", "strict": true}], "text": {"verbosity": "low"},
        "store": true, "service_tier": "flex", "prompt_cache_retention": "24h", "stream_options": {"include_obfuscation": false},
        "include": ["reasoning.encrypted_content"], "conversation": null, "prompt": null, "seed": 1, "top_k": 5, "x_cache": "use_only"});
    let v = rig.answer(PATH, &body(with(&said, more))).await;
    for (name, value) in said.as_object().unwrap() {
        assert_eq!(v[name], *value, "{name}");
    }
    let now = json!({"type": "function", "name": "now", "description": null, "parameters": null, "strict": true});
    assert_eq!(v["tools"], json!([weather(), now]));
    assert_eq!((&v["store"], &v["service_tier"]), (&json!(false), &json!("default")), "nothing is kept, and nobody comes first");
    assert_eq!(v["text"], json!({"format": {"type": "text"}, "verbosity": "low"}));
    // The server's defaults, where the request leaves it to them.
    let rig = scripted(ServerConfig { default_temperature: 0.3, default_top_p: 0.8, ..server_config() });
    let v = rig.answer(PATH, &body(json!({"input": "hi", "tool_choice": "none"}))).await;
    assert_eq!((&v["temperature"], &v["top_p"], &v["tool_choice"]), (&json!(0.3), &json!(0.8), &json!("none")));
}

/// Every event of a stream, with a step that ends one item and begins the next.
#[tokio::test]
async fn a_stream_says_of_each_item_when_it_begins_how_it_goes_on_and_what_it_became() {
    let rig = scripted(server_config());
    rig.say(&[&["[THINK]", "Hm", "[/THINK]", "Let"], &[" me see."], &["[TOOL_CALLS]", "get_weather", "[ARGS]"], &["{\"city\":"], &[" \"Paris\"}", "</s>"]]);
    let (events, response) = streamed(&rig, &json!({"input": "Weather in Paris?", "tools": [weather()]})).await;
    let [thought, text, call] = [0, 1, 2].map(|i| response["output"][i]["id"].clone());
    assert!(thought.as_str().unwrap().starts_with("rs_") && text.as_str().unwrap().starts_with("msg_") && call.as_str().unwrap().starts_with("fc_"));
    let call_id = &response["output"][2]["call_id"];
    let reasoning = |text: &str| json!({"type": "reasoning_text", "text": text});
    let output = |text: &str| json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []});
    let thought_as = |status: &str, content: Value| json!({"id": thought, "type": "reasoning", "status": status, "summary": [], "content": content});
    let text_as = |status: &str, content: Value| json!({"id": text, "type": "message", "status": status, "role": "assistant", "content": content});
    let call_as = |status: &str, arguments: &str| json!({"id": call, "type": "function_call", "status": status, "call_id": call_id, "name": "get_weather", "arguments": arguments});
    let arguments = "{\"city\": \"Paris\"}";
    let want = [
        json!({"type": "response.output_item.added", "output_index": 0, "item": thought_as("in_progress", json!([]))}),
        json!({"type": "response.content_part.added", "item_id": thought, "output_index": 0, "content_index": 0, "part": reasoning("")}),
        json!({"type": "response.reasoning_text.delta", "item_id": thought, "output_index": 0, "content_index": 0, "delta": "Hm"}),
        json!({"type": "response.reasoning_text.done", "item_id": thought, "output_index": 0, "content_index": 0, "text": "Hm"}),
        json!({"type": "response.content_part.done", "item_id": thought, "output_index": 0, "content_index": 0, "part": reasoning("Hm")}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": thought_as("completed", json!([reasoning("Hm")]))}),
        json!({"type": "response.output_item.added", "output_index": 1, "item": text_as("in_progress", json!([]))}),
        json!({"type": "response.content_part.added", "item_id": text, "output_index": 1, "content_index": 0, "part": output("")}),
        json!({"type": "response.output_text.delta", "item_id": text, "output_index": 1, "content_index": 0, "delta": "Let", "logprobs": []}),
        json!({"type": "response.output_text.delta", "item_id": text, "output_index": 1, "content_index": 0, "delta": " me see.", "logprobs": []}),
        json!({"type": "response.output_text.done", "item_id": text, "output_index": 1, "content_index": 0, "text": "Let me see.", "logprobs": []}),
        json!({"type": "response.content_part.done", "item_id": text, "output_index": 1, "content_index": 0, "part": output("Let me see.")}),
        json!({"type": "response.output_item.done", "output_index": 1, "item": text_as("completed", json!([output("Let me see.")]))}),
        json!({"type": "response.output_item.added", "output_index": 2, "item": call_as("in_progress", "")}),
        json!({"type": "response.function_call_arguments.delta", "item_id": call, "output_index": 2, "delta": "{\"city\":"}),
        json!({"type": "response.function_call_arguments.delta", "item_id": call, "output_index": 2, "delta": " \"Paris\"}"}),
        json!({"type": "response.function_call_arguments.done", "item_id": call, "output_index": 2, "name": "get_weather", "arguments": arguments}),
        json!({"type": "response.output_item.done", "output_index": 2, "item": call_as("completed", arguments)}),
    ];
    let numbered = want.iter().enumerate().map(|(i, e)| with(e, json!({"sequence_number": i + 2}))).collect::<Vec<_>>();
    assert_eq!(events[2..events.len() - 1], numbered);
    assert_eq!(events.last().unwrap()["type"], "response.completed");
    assert_eq!(
        response["output"],
        json!([thought_as("completed", json!([reasoning("Hm")])), text_as("completed", json!([output("Let me see.")])), call_as("completed", arguments)])
    );
}

/// The first two events are there before the model is.
#[tokio::test]
async fn a_stream_begins_before_the_answer_does() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let rig = scripted(server_config());
    rig.source.manual();
    let r = rig.app.clone().oneshot(to(PATH, &body(json!({"input": "a", "stream": true})))).await.unwrap();
    let mut frames = r.into_body();
    let mut text = String::new();
    for _ in 0..2 {
        text.push_str(std::str::from_utf8(&frames.frame().await.unwrap().unwrap().into_data().unwrap()).unwrap());
    }
    let begun = response_events(&text);
    assert_eq!(begun[0]["response"], begun[1]["response"]);
    assert_eq!((&begun[1]["type"], &begun[1]["response"]["status"]), (&json!("response.in_progress"), &json!("in_progress")));
    // Whoever leaves takes the answer along.
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 2, cached_tokens: 0, queue_wait: MS }).await.unwrap();
    drop(frames);
    assert!(rig.source.cancelled(0).await);
    until("it is counted", || rig.state.metrics().outcome(Outcome::Cancelled) == 1).await;
}

/// The items of a conversation, and the messages of the same chat.
fn conversations() -> Vec<(Value, Value)> {
    let call = |id: &str, name: &str, arguments: &str| json!({"type": "function_call", "id": "fc_1", "call_id": id, "name": name, "arguments": arguments, "status": "completed"});
    let called = |id: &str, name: &str, arguments: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
    let output = |id: &str, output: Value| json!({"type": "function_call_output", "call_id": id, "output": output});
    let thought = |text: &str| json!({"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": text}]});
    let said = |text: &str| {
        json!({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]})
    };
    let user = |text: &str| json!({"role": "user", "content": text});
    let text = |text: &str| json!({"type": "text", "text": text});
    let input_text = |text: &str| json!({"type": "input_text", "text": text});
    vec![
        (json!({"input": "Hi"}), json!([user("Hi")])),
        (json!({"input": [user("Hi")]}), json!([user("Hi")])),
        (json!({"input": "Hi", "instructions": "Be brief."}), json!([{"role": "system", "content": "Be brief."}, user("Hi")])),
        (json!({"input": "Hi", "instructions": ""}), json!([user("Hi")])),
        // Every role, with a type and without, as a text and in parts.
        (
            json!({"instructions": "A", "input": [
                {"type": "message", "role": "system", "content": "B"},
                {"role": "developer", "content": [input_text("C"), input_text("D")]},
                {"type": "message", "role": "user", "content": [input_text("a "), input_text("b")]},
                {"role": "assistant", "content": "c"},
                user("d"),
            ]}),
            json!([{"role": "system", "content": "A"}, {"role": "system", "content": "B"}, {"role": "developer", "content": [text("C"), text("D")]},
                   {"role": "user", "content": [text("a "), text("b")]}, {"role": "assistant", "content": "c"}, user("d")]),
        ),
        // One go of the assistant is one message.
        (
            json!({"input": [user("a"), thought("t"), said("b"), call("c1", "f", "{\"x\": 1}"), call("c2", "g", "{}"), output("c1", json!("r")),
                             output("c2", json!([input_text("s")])), said("d"), user("e")]}),
            json!([user("a"),
                   {"role": "assistant", "reasoning_content": "t", "content": [text("b")], "tool_calls": [called("c1", "f", "{\"x\": 1}"), called("c2", "g", "{}")]},
                   {"role": "tool", "tool_call_id": "c1", "content": "r"}, {"role": "tool", "tool_call_id": "c2", "content": [text("s")]},
                   {"role": "assistant", "content": [text("d")]}, user("e")]),
        ),
        // What cannot be part of the same go begins the next one.
        (
            json!({"input": [user("a"), said("b"), said("c"), thought("t"), thought("u"), said("d"), thought("v"), call("c1", "f", "{}"), output("c1", json!("r"))]}),
            json!([user("a"), {"role": "assistant", "content": [text("b")]}, {"role": "assistant", "content": [text("c")]},
                   {"role": "assistant", "reasoning_content": "t"}, {"role": "assistant", "reasoning_content": "u", "content": [text("d")]},
                   {"role": "assistant", "reasoning_content": "v", "tool_calls": [called("c1", "f", "{}")]},
                   {"role": "tool", "tool_call_id": "c1", "content": "r"}]),
        ),
        // So does what was said or thought after a call, as Muse-Glimmer does: nothing moves before what it came after.
        (
            json!({"input": [user("a"), call("c1", "f", "{}"), said("b"), call("c2", "g", "{}"), thought("t"), said("c"), output("c1", json!("r")),
                             output("c2", json!("s"))]}),
            json!([user("a"), {"role": "assistant", "tool_calls": [called("c1", "f", "{}")]},
                   {"role": "assistant", "content": [text("b")], "tool_calls": [called("c2", "g", "{}")]},
                   {"role": "assistant", "reasoning_content": "t", "content": [text("c")]},
                   {"role": "tool", "tool_call_id": "c1", "content": "r"}, {"role": "tool", "tool_call_id": "c2", "content": "s"}]),
        ),
        // What others send for reasoning: a summary of it, or nothing that can be read.
        (
            json!({"input": [user("a"), {"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}, {"type": "summary_text", "text": "t"}],
                                         "content": null, "encrypted_content": "gAAA"}, said("b"), user("c"),
                             {"type": "reasoning", "summary": [], "encrypted_content": "gAAA"}, said("d"), user("e")]}),
            json!([user("a"), {"role": "assistant", "reasoning_content": "s\n\nt", "content": [text("b")]}, user("c"),
                   {"role": "assistant", "content": [text("d")]}, user("e")]),
        ),
        (
            json!({"input": [user("a"), {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}, user("b")]}),
            json!([user("a"), {"role": "assistant", "content": [text("No.")]}, user("b")]),
        ),
        // An item the budget cut is over when others come after it.
        (
            json!({"input": [user("a"), with(&said("b"), json!({"status": "incomplete"})), user("c")]}),
            json!([user("a"), {"role": "assistant", "content": [text("b")]}, user("c")]),
        ),
    ]
}

/// A request asks the engine for exactly what the same chat does, for every model.
#[tokio::test]
async fn a_request_is_that_of_the_same_chat() {
    async fn same<T: Tokenizer>(rig: &Rig<T>, own: Value, chat: Value) {
        let shared = json!({"seed": 7, "temperature": 0.5, "stop": ["x"], "x_mtp_k": 1, "x_cache": "use_only", "logit_bias": {"17": 1}, "top_k": 3});
        rig.answer(PATH, &body(with(&own, shared.clone()))).await;
        let sent = rig.source.last();
        rig.complete(&body(with(&chat, shared))).await;
        assert_eq!(asked(&sent), asked(&rig.source.last()), "{own}\n{}", rig.show(&sent.prompt));
    }
    async fn every<T: Tokenizer>(rig: &Rig<T>) {
        for (own, messages) in conversations() {
            same(rig, own, json!({"messages": messages})).await;
        }
        let functions = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city", "parameters": weather()["parameters"]}},
                               {"type": "function", "function": {"name": "now"}}]);
        let (own, chat) = (json!({"input": "Hi"}), json!({"messages": [{"role": "user", "content": "Hi"}]}));
        let tools = json!({"tools": [weather(), {"type": "function", "name": "now", "description": null, "parameters": null, "strict": false}]});
        let forced = json!({"type": "function", "function": {"name": "now"}});
        for (more, of_a_chat) in [
            (json!({}), json!({})),
            (json!({"tool_choice": "auto"}), json!({"tool_choice": "auto"})),
            (json!({"tool_choice": "none"}), json!({"tool_choice": "none"})),
            (json!({"tool_choice": {"type": "function", "name": "now"}}), json!({"tool_choice": forced})),
        ] {
            same(rig, with(&with(&own, tools.clone()), more), with(&with(&chat, json!({"tools": functions})), of_a_chat)).await;
        }
        for (more, of_a_chat) in [
            (json!({"max_output_tokens": 9}), json!({"max_completion_tokens": 9})),
            (json!({"max_output_tokens": 5_000}), json!({})),
            (json!({"ignore_eos": true}), json!({"ignore_eos": true})),
            (json!({"reasoning": {"effort": "low"}}), json!({"reasoning_effort": "low"})),
            (json!({"reasoning": {"effort": null, "summary": "detailed"}, "tools": []}), json!({"tools": []})),
            (json!({"include": [LOGPROBS], "top_logprobs": 3}), json!({"logprobs": true, "top_logprobs": 3})),
            (json!({"include": [LOGPROBS]}), json!({"logprobs": true})),
            // How many, without the word that asks for any.
            (json!({"include": [], "top_logprobs": 3}), json!({})),
        ] {
            same(rig, with(&own, more), with(&chat, of_a_chat)).await;
        }
    }
    let rig = scripted(server_config());
    every(&rig).await;
    let needed = json!({"tool_choice": "required"});
    let function = json!({"tools": [{"type": "function", "function": {"name": "now"}}]});
    let own = json!({"input": "Hi", "tools": [{"type": "function", "name": "now"}]});
    same(&rig, with(&own, needed.clone()), with(&json!({"messages": [{"role": "user", "content": "Hi"}]}), with(&function, needed))).await;
    for grammar in FORMATS {
        let rig = native(grammar, ServerConfig { strict_requests: true, ..server_config() });
        every(&rig).await;
        let more = json!({"chat_template_kwargs": {"current_date": "2026-12-22"}, "reasoning": {"effort": "low"}});
        let of_a_chat = json!({"chat_template_kwargs": {"current_date": "2026-12-22"}, "reasoning_effort": "low"});
        same(&rig, with(&json!({"input": "Hi"}), more), with(&json!({"messages": [{"role": "user", "content": "Hi"}]}), of_a_chat)).await;
    }
}

/// What a client gets it can send back as it is: the next prompt is that of the chat whose answer was sent
/// back as a message.
#[tokio::test]
async fn an_answer_is_the_history_of_the_next_request() {
    async fn back<T: Tokenizer>(rig: &Rig<T>, tools: [Value; 2], steps: &[&[&str]]) {
        let [own_tools, chat_tools] = tools;
        let user = json!({"role": "user", "content": "q"});
        rig.say(steps);
        let v = rig.answer(PATH, &body(json!({"input": [user], "tools": own_tools}))).await;
        rig.say(steps);
        let chat = rig.complete(&body(json!({"messages": [user], "tools": chat_tools}))).await;
        let mut input = vec![user.clone()];
        input.extend(v["output"].as_array().unwrap().clone());
        let mut messages = vec![user.clone(), chat["choices"][0]["message"].clone()];
        // The stand-in for a renderer knows one of the two names.
        if let Some(reasoning) = messages[1].as_object_mut().unwrap().remove("reasoning") {
            messages[1]["reasoning_content"] = reasoning;
        }
        // The ids are made up anew for every answer.
        let calls: Vec<Value> = v["output"].as_array().unwrap().iter().filter(|item| item["type"] == "function_call").cloned().collect();
        for (i, call) in calls.iter().enumerate() {
            messages[1]["tool_calls"][i]["id"] = call["call_id"].clone();
            input.push(json!({"type": "function_call_output", "call_id": call["call_id"], "output": "22"}));
            messages.push(json!({"role": "tool", "tool_call_id": call["call_id"], "content": "22"}));
        }
        input.push(json!({"role": "user", "content": "go on"}));
        messages.push(json!({"role": "user", "content": "go on"}));
        rig.answer(PATH, &body(json!({"input": input, "tools": own_tools}))).await;
        let sent = rig.show(&rig.source.last().prompt);
        rig.complete(&body(json!({"messages": messages, "tools": chat_tools}))).await;
        assert_eq!(sent, rig.show(&rig.source.last().prompt), "{input:?}");
    }
    let tools = |name: &str| [json!([{"type": "function", "name": name}]), json!([{"type": "function", "function": {"name": name}}])];
    let rig = scripted(server_config());
    for steps in [
        &["[THINK]", "Hm.", "[/THINK]", "Let me see.", "[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": 1}", "[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"][..],
        &["Yes.", "</s>"],
        &["[TOOL_CALLS]", "f", "[ARGS]", "{\"x\": ", "</s>"],
        &["[THINK]", "Hm.", "[/THINK]", "</s>"],
    ] {
        back(&rig, tools("f"), &[steps]).await;
    }
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        for steps in answers(grammar) {
            back(&rig, tools("edit"), &script(&steps)).await;
        }
    }
}

#[tokio::test]
async fn an_answer_that_was_cut_short_is_incomplete_and_can_be_gone_on_with() {
    let rig = scripted(server_config());
    let user = json!({"role": "user", "content": "q"});
    let prompt = |rig: &Rig| rig.show(&rig.source.last().prompt);
    let go_on = |v: &Value| {
        let mut input = vec![user.clone()];
        input.extend(v["output"].as_array().unwrap().clone());
        json!({"input": input})
    };
    let statuses = |v: &Value| v["output"].as_array().unwrap().iter().map(|item| item["status"].as_str().unwrap().to_owned()).collect::<Vec<_>>();

    // In the text. The usage is that of any answer.
    let cut = [&["[THINK]", "Hm", "[/THINK]", "It is"][..]];
    rig.say(&cut);
    let budget = rig.steps(&cut).concat().len();
    let v = rig.answer(PATH, &body(json!({"input": "q", "max_output_tokens": budget}))).await;
    assert_eq!((&v["status"], &v["incomplete_details"]), (&json!("incomplete"), &json!({"reason": "max_output_tokens"})));
    assert_eq!((v.get("completed_at"), v.get("error"), &v["usage"]["output_tokens"]), (Some(&Value::Null), Some(&Value::Null), &json!(budget)));
    assert_eq!(statuses(&v), ["completed", "incomplete"]);
    rig.say(&[&[" four.", "</s>"]]);
    let rest = rig.answer(PATH, &body(go_on(&v))).await;
    assert_eq!(prompt(&rig), "<s>[INST]q[/INST][THINK]Hm[/THINK]It is", "the message is open");
    assert_eq!(rest["output"][0]["content"][0]["text"], " four.");
    assert_eq!((statuses(&rest), rest.get("incomplete_details")), (vec!["completed".to_owned()], Some(&Value::Null)));

    // In the reasoning: what comes next is reasoning too.
    rig.say(&[&["[THINK]", "Hm"]]);
    let v = rig.answer(PATH, &body(json!({"input": "q"}))).await;
    assert_eq!((statuses(&v), &v["status"]), (vec!["incomplete".to_owned()], &json!("incomplete")), "the end of the context is one too");
    rig.say(&[&[", yes", "[/THINK]", "Four.", "</s>"]]);
    let rest = rig.answer(PATH, &body(go_on(&v))).await;
    assert_eq!(prompt(&rig), "<s>[INST]q[/INST][THINK]Hm");
    assert_eq!((&rest["output"][0]["content"][0]["text"], &rest["output"][1]["content"][0]["text"]), (&json!(", yes"), &json!("Four.")));
    // Whoever sends it as an item that is in progress means the same.
    let mut begun = go_on(&v);
    begun["input"][1]["status"] = json!("in_progress");
    rig.answer(PATH, &body(begun)).await;
    assert_eq!(prompt(&rig), "<s>[INST]q[/INST][THINK]Hm");

    // In a call, whose arguments are then what there is of them; it is a call for everybody else.
    rig.say(&[&["[TOOL_CALLS]", "get_weather", "[ARGS]", "{\"city\": "]]);
    let (events, v) = streamed(&rig, &json!({"input": "q", "tools": [weather()]})).await;
    assert_eq!((statuses(&v), &v["output"][0]["arguments"]), (vec!["incomplete".to_owned()], &json!("{\"city\": ")));
    assert_eq!((&events.last().unwrap()["type"], &v["status"]), (&json!("response.incomplete"), &json!("incomplete")));
    assert_eq!(rig.state.metrics().outcome(Outcome::ToolCalls), 1);

    // Before anything was said.
    let v = rig.answer(PATH, &body(json!({"input": "q", "max_output_tokens": 1}))).await;
    assert_eq!((&v["output"], &v["status"]), (&json!([]), &json!("completed")), "an end token is an end, whatever is left of the budget");
    rig.say(&[&["[THINK]", "Hm"]]);
    let v = rig.answer(PATH, &body(json!({"input": "q", "max_output_tokens": 1}))).await;
    assert_eq!((&v["output"], &v["status"]), (&json!([]), &json!("incomplete")));

    // A model whose format has no open messages says so.
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        for item in [
            json!({"type": "message", "role": "assistant", "status": "incomplete", "content": [{"type": "output_text", "text": "It"}]}),
            json!({"type": "reasoning", "status": "in_progress", "summary": [], "content": [{"type": "reasoning_text", "text": "Hm"}]}),
        ] {
            let (status, v) = rig.post_to(PATH, &body(json!({"input": [user, item]}))).await;
            let error = &v["error"];
            assert_eq!((status.as_u16(), &error["code"], &error["param"]), (400, &json!("unsupported_parameter"), &json!("input")), "{grammar:?}");
            assert!(error["message"].as_str().unwrap().starts_with("the last item is not complete"), "{grammar:?}: {error}");
        }
    }
}

#[tokio::test]
async fn a_choice_of_tools_holds_for_the_answer_too() {
    let rig = scripted(server_config());
    let ask = json!({"input": "Weather?", "tools": [weather()]});
    let calls = [&["[TOOL_CALLS]", "get_weather", "[ARGS]", "{}", "[TOOL_CALLS]", "get_weather", "[ARGS]", "{}", "</s>"][..]];
    let kinds = |v: &Value| v["output"].as_array().unwrap().iter().map(|item| item["type"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
    rig.say(&calls);
    let v = rig.answer(PATH, &body(ask.clone())).await;
    assert_eq!(kinds(&v), ["function_call", "function_call"]);
    assert_ne!(v["output"][0]["call_id"], v["output"][1]["call_id"]);
    assert_ne!(v["output"][0]["id"], v["output"][1]["id"]);
    // One is enough; what the model goes on to say is none of the client's business. That is an end, not a cut.
    rig.say(&calls);
    let v = rig.answer(PATH, &body(with(&ask, json!({"parallel_tool_calls": false})))).await;
    assert_eq!((kinds(&v), &v["status"], &v["output"][0]["status"]), (vec!["function_call".to_owned()], &json!("completed"), &json!("completed")));
    rig.say(&calls);
    let v = rig.answer(PATH, &body(with(&ask, json!({"tool_choice": "none"})))).await;
    assert_eq!((kinds(&v), &v["status"]), (vec![], &json!("completed")));
    // A function that is named is called before the model has said anything.
    let forced = with(&ask, json!({"tool_choice": {"type": "function", "name": "get_weather"}}));
    rig.say(&[&["{\"city\""], &[": \"Oslo\"}", "</s>"]]);
    let (events, v) = streamed(&rig, &forced).await;
    assert_eq!((&events[2]["item"]["name"], &v["output"][0]["arguments"]), (&json!("get_weather"), &json!("{\"city\": \"Oslo\"}")));
    assert!(rig.show(&rig.source.last().prompt).ends_with("[TOOL_CALLS]get_weather[ARGS]"));
}

/// Log-probabilities belong to the text of their tokens, each text has its own, and nothing but text has any.
#[tokio::test]
async fn log_probabilities_are_part_of_a_text() {
    let rig = scripted(server_config());
    let [a, c3, a9, b, c, d] = [b'a', 0xC3, 0xA9, b'b', b'c', b'd'].map(|byte| rig.byte(byte));
    let [think, end_think, end] = ["[THINK]", "[/THINK]", "</s>"].map(|name| rig.tok_id(name));
    // "aé", some reasoning, "bcd": of which one step has the end of the first text and the beginning of the second.
    let steps = vec![vec![a], vec![c3], vec![a9, think, a, end_think, b], vec![c, d], vec![end]];
    let ask = json!({"input": "x", "include": [LOGPROBS], "top_logprobs": 2});
    rig.source.script(steps.clone());
    let v = rig.answer(PATH, &body(ask.clone())).await;
    let of = |item: &Value| {
        item["content"][0]["logprobs"].as_array().unwrap().iter().map(|e| (e["bytes"].clone(), e["logprob"].as_f64().unwrap())).collect::<Vec<_>>()
    };
    let at = |index: u32| f64::from(Scripted::logprob(index));
    assert_eq!(of(&v["output"][0]), [(json!([b'a']), at(0)), (json!([0xC3]), at(1)), (json!([0xA9]), at(2))]);
    assert_eq!(of(&v["output"][2]), [(json!([b'b']), at(6)), (json!([b'c']), at(7)), (json!([b'd']), at(8))]);
    assert!(v["output"][1]["content"][0].get("logprobs").is_none(), "{}", v["output"][1]);
    let first = &v["output"][0]["content"][0]["logprobs"][0];
    assert_eq!((&first["token"], first["top_logprobs"].as_array().unwrap().len()), (&json!("a"), 2));
    assert_eq!(first["top_logprobs"][0], json!({"token": "a", "bytes": [b'a'], "logprob": at(0)}));
    // Each comes with the text it brought; that of half a character with the whole.
    rig.source.script(steps);
    let (events, streamed_answer) = streamed(&rig, &ask).await;
    assert_eq!(comparable(&streamed_answer), comparable(&v));
    let deltas: Vec<(&str, usize)> = events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .map(|e| (e["delta"].as_str().unwrap(), e["logprobs"].as_array().unwrap().len()))
        .collect();
    assert_eq!(deltas, [("a", 1), ("\u{e9}", 2), ("b", 1), ("cd", 2)]);
    // A control token among the alternatives has no bytes, which is a list all the same.
    let last = rig.engine.info().vocab_size - 1;
    rig.source.script(vec![vec![last], vec![end]]);
    let v = rig.answer(PATH, &body(ask)).await;
    let top = &v["output"][0]["content"][0]["logprobs"][0]["top_logprobs"][1];
    assert_eq!((&top["token"], &top["bytes"]), (&json!(rig.show(&[0])), &json!([])), "{v}");
}

/// The shortest generator there is (splitmix64).
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Whatever a model says and however the steps cut it, the events of a stream come in order and add up to
/// the answer in one piece.
#[tokio::test]
async fn a_stream_adds_up_to_the_answer_whatever_the_model_says() {
    async fn hold<T: Tokenizer>(rig: &Rig<T>, name: &str, phrases: &[&[&str]], seed: u64) -> [usize; 4] {
        let mut state = seed;
        let mut seen = [0; 4];
        for case in 0..150 {
            let ids: Vec<TokenId> = (0..1 + random(&mut state) % 14).flat_map(|_| rig.ids(phrases[random(&mut state) as usize % phrases.len()])).collect();
            let mut steps = vec![];
            let mut rest = &ids[..];
            while !rest.is_empty() {
                let (step, more) = rest.split_at(rest.len().min(1 + random(&mut state) as usize % 9));
                steps.push(step.to_vec());
                rest = more;
            }
            let mut ask = json!({"input": "x"});
            if random(&mut state) % 3 == 0 {
                ask["max_output_tokens"] = json!(1 + random(&mut state) as usize % ids.len());
            }
            if random(&mut state) % 4 > 0 {
                ask["tools"] = json!([{"type": "function", "name": "edit"}]);
                ask["parallel_tool_calls"] = json!(random(&mut state) % 3 > 0);
            }
            if random(&mut state) % 2 == 0 {
                ask["stop"] = json!(["STOP", "}\n"]);
            }
            if random(&mut state) % 2 == 0 {
                ask = with(&ask, json!({"include": [LOGPROBS], "top_logprobs": 1}));
            }
            rig.source.script(steps.clone());
            let whole = rig.answer(PATH, &body(ask.clone())).await;
            rig.source.script(steps);
            let (_, response) = streamed(rig, &ask).await;
            assert_eq!(comparable(&response), comparable(&whole), "{name} {seed} {case}: {ask} {}", rig.show(&ids));
            // And the text is that of the same chat.
            let kind = |kind: &str| whole["output"].as_array().unwrap().iter().filter(|item| item["type"] == kind).count();
            for (n, kind) in seen.iter_mut().zip([kind("message"), kind("reasoning"), kind("function_call"), usize::from(whole["status"] == "incomplete")]) {
                *n += kind;
            }
        }
        seen
    }
    // Loose marks, and whole phrases, without which the marks would hardly ever make a call.
    let texts: [&[&str]; 8] = [&["a"], &[" and so on"], &["caf\u{e9} 😀"], &["ST"], &["OP"], &["\n"], &["{\"x\": 1"], &["}\n"]];
    let mistral: [&[&str]; 8] = [
        &["[THINK]"],
        &["[/THINK]"],
        &["[TOOL_CALLS]"],
        &["[ARGS]"],
        &["[INST]"],
        &["[TOOL_CALLS]", "edit", "[ARGS]"],
        &["[TOOL_CALLS]", "edit", "[ARGS]", "{\"x\": 1}"],
        &["</s>"],
    ];
    let qwen4: [&[&str]; 9] = [
        &["<think>"],
        &["</think>"],
        &["<tool_call>"],
        &["</tool_call>"],
        &["<tool_call>", "\n<function=edit>\n<parameter=path>\n"],
        &["\n</parameter>\n</function>\n", "</tool_call>"],
        &["</think>", "\n\n"],
        &["</think>", "<tool_call>", "\n<function=edit>\n<parameter=path>\nx\n</parameter>\n</function>\n", "</tool_call>"],
        &["<|im_end|>"],
    ];
    let call = "<atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:parameter name=\"path\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let muse: [&[&str]; 9] = [
        &["<|message|>"],
        &["<|eom|>"],
        &["<|start|>"],
        &[" to=self", "<|message|>"],
        &["<|eom|>", "<|start|>", "assistant to=user", "<|message|>"],
        &["<|eom|>", "<|start|>", "assistant to=self", "<|message|>"],
        &["<|eom|>", "<|start|>", "assistant to=edit", "<|message|>"],
        &["<|eom|>", "<|start|>", "assistant to=edit", "<|message|>", call],
        &["<|eot|>"],
    ];
    for (i, granularity) in [StreamGranularity::Step, StreamGranularity::Token].into_iter().enumerate() {
        let cfg = ServerConfig { stream_granularity: granularity, ..server_config() };
        let seed = i as u64;
        let seen = [
            hold(&scripted(cfg.clone()), "mistral", &[&mistral[..], &texts].concat(), 10 + seed).await,
            hold(&native(Grammar::Qwen4, cfg.clone()), "qwen4", &[&qwen4[..], &texts].concat(), 20 + seed).await,
            hold(&native(Grammar::MuseGlimmer, cfg), "muse", &[&muse[..], &texts].concat(), 30 + seed).await,
        ];
        // A test in which the models say nothing would hold as well.
        assert!(seen.iter().flatten().all(|&n| n >= 10), "{seen:?}");
    }
}

/// The scripts of the two formats, in steps of every size.
#[tokio::test]
async fn a_model_with_a_format_of_its_own_answers_in_items() {
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        let edit = json!([{"type": "function", "name": "edit", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}}}]);
        let ask = json!({"input": "hi", "tools": edit});
        let [_, calls] = answers(grammar);
        rig.say(&script(&calls));
        let v = rig.answer(PATH, &body(ask.clone())).await;
        let texts: Vec<&Value> = v["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| if item["type"] == "function_call" { &item["arguments"] } else { &item["content"][0]["text"] })
            .collect();
        assert_eq!(texts, ["I need it.", "Let me see.", r#"{"path": "75001", "line": 12}"#, "{}"], "{grammar:?}");
        let ids: Vec<TokenId> = rig.steps(&script(&calls)).concat();
        for size in [1, 3, 40, ids.len()] {
            rig.source.script(ids.chunks(size).map(<[TokenId]>::to_vec).collect());
            let (_, response) = streamed(&rig, &ask).await;
            assert_eq!(comparable(&response), comparable(&v), "{grammar:?} in steps of {size}");
        }
    }
}

#[tokio::test]
async fn a_request_that_is_wrong_says_what_is() {
    let rig = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let user = json!({"role": "user", "content": "q"});
    let part = |part: Value| json!([{"role": "user", "content": [part]}]);
    let after = |item: Value| json!([user, item]);
    let picture = json!({"type": "input_image", "image_url": "data:"});
    for (fields, code, param, says) in [
        // The conversation. The message says where in it.
        (json!({}), "invalid_value", "input", "`input` is required"),
        (json!({"input": []}), "invalid_value", "input", "must not be empty"),
        (json!({"input": 7}), "invalid_value", "input", "a number"),
        (json!({"input": ["a"]}), "invalid_value", "input", "`input[0]`"),
        (json!({"input": after(json!({"content": "a"}))}), "invalid_value", "input", "`input[1]`: an item needs a `type`"),
        (json!({"input": after(json!({"type": 1}))}), "invalid_value", "input", "`input[1]`: `type` must be a string"),
        (json!({"input": after(json!({"type": "message", "content": "a"}))}), "invalid_value", "input", "`role`"),
        (json!({"input": after(json!({"role": "tool", "content": "a"}))}), "invalid_value", "input", "`role`"),
        (json!({"input": [{"role": "user"}]}), "invalid_value", "input", "`input[0]`: `content` is required"),
        (json!({"input": [{"role": "user", "content": 1}]}), "invalid_value", "input", "`content` must be a string or an array of parts"),
        (json!({"input": part(json!("a"))}), "invalid_value", "input", "`input[0]`: `content[0]` must be an object"),
        (json!({"input": part(json!({"text": "a"}))}), "invalid_value", "input", "`content[0]` needs a `type`"),
        (json!({"input": part(json!({"type": "input_text"}))}), "invalid_value", "input", "`content[0].text` must be a string"),
        (json!({"input": part(json!({"type": "poem", "text": "a"}))}), "invalid_value", "input", "\"poem\""),
        (json!({"input": part(picture.clone())}), "unsupported_content", "input", "`input[0]`: `content[0]` is of type \"input_image\""),
        (json!({"input": part(json!({"type": "input_file", "file_id": "f"}))}), "unsupported_content", "input", "input_file"),
        (json!({"input": part(json!({"type": "input_audio"}))}), "unsupported_content", "input", "input_audio"),
        (json!({"input": after(json!({"type": "function_call", "name": "f", "arguments": "{}"}))}), "invalid_value", "input", "`call_id` is required"),
        (
            json!({"input": after(json!({"type": "function_call", "call_id": "c", "name": "f", "arguments": {}}))}),
            "invalid_value",
            "input",
            "`arguments` must be a string",
        ),
        (json!({"input": after(json!({"type": "function_call_output", "call_id": "c"}))}), "invalid_value", "input", "`output` is required"),
        (json!({"input": after(json!({"type": "function_call_output", "call_id": "c", "output": [picture]}))}), "unsupported_content", "input", "`output[0]`"),
        (json!({"input": after(json!({"type": "reasoning", "summary": "s"}))}), "invalid_value", "input", "`summary` must be an array"),
        (json!({"input": after(json!({"type": "item_reference", "id": "msg_1"}))}), "unsupported_parameter", "input", "`input[1]`: an `item_reference`"),
        (json!({"input": after(json!({"type": "web_search_call", "id": "ws_1"}))}), "unsupported_parameter", "input", "web_search_call"),
        // What the template says of the chat, in the words of this endpoint.
        (json!({"input": "x ".repeat(2_000)}), "context_length_exceeded", "input", "the context limit is 1024"),
        (json!({"input": "q", "reasoning": {"effort": "medium"}}), "invalid_value", "reasoning.effort", "`reasoning.effort` must be"),
        // The rest.
        (json!({"input": "q", "instructions": ["a"]}), "invalid_value", "instructions", "an array"),
        (json!({"input": "q", "max_output_tokens": 0}), "invalid_value", "max_output_tokens", "at least 1"),
        (json!({"input": "q", "max_tool_calls": "many"}), "invalid_value", "max_tool_calls", "an integer"),
        (json!({"input": "q", "parallel_tool_calls": 1}), "invalid_value", "parallel_tool_calls", "a boolean"),
        (json!({"input": "q", "reasoning": "low"}), "invalid_value", "reasoning", "an object"),
        (json!({"input": "q", "reasoning": {"summary": "long"}}), "invalid_value", "reasoning.summary", "detailed"),
        (json!({"input": "q", "reasoning": {"generate_summary": 1}}), "invalid_value", "reasoning.generate_summary", "detailed"),
        (json!({"input": "q", "text": []}), "invalid_value", "text", "an object"),
        (json!({"input": "q", "text": {"verbosity": "very"}}), "invalid_value", "text.verbosity", "medium"),
        (json!({"input": "q", "text": {"format": "text"}}), "invalid_value", "text.format", "an object"),
        (json!({"input": "q", "text": {"format": {"type": "yaml"}}}), "invalid_value", "text.format", "text.format.type must be"),
        (json!({"input": "q", "text": {"format": {"type": "json_schema", "schema": {}}}}), "invalid_value", "text.format", "text.format.name must be"),
        (json!({"input": "q", "text": {"format": {"type": "json_schema", "name": "n"}}}), "invalid_value", "text.format", "text.format.schema must be"),
        (json!({"input": "q", "include": LOGPROBS}), "invalid_value", "include", "an array"),
        (json!({"input": "q", "include": ["everything"]}), "invalid_value", "include", LOGPROBS),
        (json!({"input": "q", "top_logprobs": 21}), "invalid_value", "top_logprobs", "[0, 20]"),
        (json!({"input": "q", "truncation": "auto"}), "unsupported_parameter", "truncation", "is refused"),
        (json!({"input": "q", "truncation": "middle"}), "invalid_value", "truncation", "disabled"),
        (json!({"input": "q", "previous_response_id": "resp_1"}), "unsupported_parameter", "previous_response_id", "the whole conversation as `input`"),
        (json!({"input": "q", "conversation": "conv_1"}), "unsupported_parameter", "conversation", "not kept"),
        (json!({"input": "q", "prompt": {"id": "pmpt_1"}}), "unsupported_parameter", "prompt", "not supported"),
        (json!({"input": "q", "background": true}), "unsupported_parameter", "background", "not supported"),
        (json!({"input": "q", "background": "no"}), "invalid_value", "background", "a boolean"),
        (json!({"input": "q", "metadata": "m"}), "invalid_value", "metadata", "an object"),
        (json!({"input": "q", "service_tier": 1}), "invalid_value", "service_tier", "a string"),
        (json!({"input": "q", "stream_options": true}), "invalid_value", "stream_options", "an object"),
        (json!({"input": "q", "temperature": 3}), "invalid_value", "temperature", "[0, 2]"),
        (json!({"input": "q", "messages": []}), "unsupported_parameter", "messages", "unknown field"),
        (json!({"input": "q", "chat_template_kwargs": {}}), "unsupported_parameter", "chat_template_kwargs", "unknown field"),
        // Tools.
        (json!({"input": "q", "tools": {}}), "invalid_value", "tools", "an array"),
        (json!({"input": "q", "tools": [weather(), "f"]}), "invalid_value", "tools", "`tools[1]`"),
        (json!({"input": "q", "tools": [{"type": "web_search"}]}), "unsupported_parameter", "tools", "`tools[0]` is of type \"web_search\""),
        (json!({"input": "q", "tools": [{"type": "function", "function": {"name": "f"}}]}), "invalid_value", "tools", "`tools[0].name`"),
        (json!({"input": "q", "tools": [{"type": "function", "name": "f", "strict": "yes"}]}), "invalid_value", "tools", "`tools[0].strict`"),
        (json!({"input": "q", "tools": [{"type": "function", "name": "f", "parameters": "x"}]}), "invalid_value", "tools", "parameters"),
        (json!({"input": "q", "tool_choice": "required"}), "invalid_value", "tool_choice", "needs `tools`"),
        (json!({"input": "q", "tool_choice": "sometimes"}), "invalid_value", "tool_choice", "sometimes"),
        (json!({"input": "q", "tool_choice": 1}), "invalid_value", "tool_choice", "tool_choice"),
        (json!({"input": "q", "tool_choice": {"name": "f"}}), "invalid_value", "tool_choice", "a `type`"),
        (json!({"input": "q", "tool_choice": {"type": "function"}}), "invalid_value", "tool_choice", "`tool_choice.name`"),
        (json!({"input": "q", "tool_choice": {"type": "function", "name": "f"}}), "invalid_value", "tool_choice", "\"f\""),
        (json!({"input": "q", "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": []}}), "unsupported_parameter", "tool_choice", "allowed_tools"),
    ] {
        let (status, v) = rig.post_to(PATH, &body(fields.clone())).await;
        let shown = fields.to_string().chars().take(200).collect::<String>();
        assert_eq!((status, error_code(&v).as_str(), v["error"]["param"].as_str()), (StatusCode::BAD_REQUEST, code, Some(param)), "{shown}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(says), "{shown}: {v}");
    }
    assert_eq!(rig.refusal(PATH, r#"{"model": "gpt-4", "input": "a"}"#).await, (404, "model_not_found".into(), Some("model".into())));
    assert_eq!(rig.refusal(PATH, r#"{"input": "a"}"#).await, (400, "invalid_value".into(), Some("model".into())));
    assert_eq!(rig.refusal(PATH, "[").await, (400, "invalid_json".into(), None));
    assert!(rig.source.requests.lock().unwrap().is_empty(), "none of them went to the engine");
    let m = rig.metrics().await;
    assert!(!m.contains("sparkplug_requests_total{outcome=\"stop\"} 1"), "{m}");
    // Without --strict-requests, what the endpoint does not know is nothing to it, wherever it is.
    let rig = scripted(server_config());
    rig.answer(PATH, &body(json!({"input": [with(&user, json!({"colour": 1}))], "messages": [], "client_metadata": {"a": "b"}, "n": 0}))).await;
    // What the renderer of another format refuses is about the field the client sent.
    let rig = native(Grammar::Qwen4, server_config());
    let refused = |param: &str| (400, "invalid_value".to_owned(), Some(param.to_owned()));
    assert_eq!(rig.refusal(PATH, &body(json!({"input": "q", "reasoning": {"effort": "extreme"}}))).await, refused("reasoning.effort"));
    assert_eq!(rig.refusal(PATH, &body(json!({"input": "q", "reasoning": {"effort": 3}}))).await, refused("reasoning.effort"));
    assert_eq!(rig.refusal(PATH, &body(json!({"input": "q", "chat_template_kwargs": {"flavour": 1}}))).await, refused("chat_template_kwargs"));
    assert_eq!(rig.refusal(PATH, &body(json!({"input": "q", "tools": [{"type": "function", "name": "unspeakable"}]}))).await, refused("tools"));
}

/// Before the stream an error is a status, in it an event with all that there was until then.
#[tokio::test]
async fn the_engine_can_refuse_and_fail() {
    let rig = scripted(server_config());
    let ask = body(json!({"input": "a", "stream": true}));
    rig.source.reject_next(Rejected::QueueFull);
    assert_eq!(rig.refusal(PATH, &ask).await, (429, "queue_full".into(), None));
    rig.source.reject_next(Rejected::TooLong { prompt: 9_000, max_context: 1_024 });
    assert_eq!(rig.refusal(PATH, &ask).await, (400, "context_length_exceeded".into(), Some("input".into())));
    rig.source.manual();
    let start = |stream: bool| {
        let (app, ask) = (rig.app.clone(), body(json!({"input": "a", "stream": stream})));
        tokio::spawn(async move { call(&app, to(PATH, &ask)).await })
    };
    let begun = Event::Started { prompt_tokens: 2, cached_tokens: 0, queue_wait: MS };
    let says = |items: &[&str]| Event::Tokens { ids: rig.ids(items).into_iter().collect(), logprobs: None };
    let lost = || Event::Failed(EngineError::Device("lost".into()));
    let error = |v: &Value| v["error"].clone();

    let request = start(true);
    let feed = rig.source.feed(0).await;
    for event in [begun.clone(), says(&["[THINK]", "Hm", "[/THINK]", "It"]), says(&[" is"]), lost()] {
        feed.send(event).await.unwrap();
    }
    let got = response_events(&request.await.unwrap().2);
    let last = got.last().unwrap();
    let response = &last["response"];
    assert_eq!((&last["type"], &response["status"]), (&json!("response.failed"), &json!("failed")));
    assert_eq!(error(response), json!({"code": "server_error", "message": "lost"}));
    for key in ["usage", "completed_at", "incomplete_details"] {
        assert_eq!(response.get(key), Some(&Value::Null), "{key}");
    }
    let mut items = assembled_items(&got);
    assert_eq!(items[1]["status"], "in_progress", "nothing said that it was over");
    items[1]["status"] = json!("incomplete");
    assert_eq!((&response["output"], &items[1]["content"][0]["text"]), (&json!(items), &json!("It is")));
    assert_eq!(rig.state.metrics().outcome(Outcome::Failed), 1);

    // Before the first token there is nothing to show, also of a call that was forced.
    let forced = body(json!({"input": "a", "stream": true, "tools": [weather()], "tool_choice": {"type": "function", "name": "get_weather"}}));
    let app = rig.app.clone();
    let request = tokio::spawn(async move { call(&app, to(PATH, &forced)).await });
    rig.source.feed(1).await.send(Event::Failed(EngineError::Stopped)).await.unwrap();
    let got = response_events(&request.await.unwrap().2);
    assert_eq!((got.len(), &got[2]["response"]["output"], assembled_items(&got).len()), (3, &json!([]), 0));
    assert_eq!(error(&got[2]["response"])["message"], "the server is shutting down");

    // An answer in one piece fails with a status.
    let request = start(false);
    let feed = rig.source.feed(2).await;
    for event in [begun, says(&["It"]), lost()] {
        feed.send(event).await.unwrap();
    }
    let (status, _, text) = request.await.unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"));
}

/// The end of a stream repeats the answer several times over. A client that has kept up is not given up
/// for that, however little a stream may hold.
#[tokio::test]
async fn the_last_events_are_not_a_client_that_falls_behind() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let rig = scripted(ServerConfig { max_stream_backlog_bytes: 6_000, client_timeout: None, ..server_config() });
    rig.source.manual();
    let r = rig.app.clone().oneshot(to(PATH, &body(json!({"input": "a", "stream": true})))).await.unwrap();
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 2, cached_tokens: 0, queue_wait: MS }).await.unwrap();
    let text = "All work and no play. ".repeat(100);
    let send = |text: &str| feed.send(Event::Tokens { ids: rig.tok_text(text).into_iter().collect(), logprobs: None });
    send(&text).await.unwrap();
    // Nobody reads: these fill what the connection takes at once, and then some of what a stream may hold.
    for _ in 0..16 {
        send(".").await.unwrap();
    }
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    until("the answer is complete", || rig.state.metrics().outcome(Outcome::Stop) == 1).await;
    let stream = String::from_utf8(r.into_body().collect().await.expect("not broken off").to_bytes().to_vec()).unwrap();
    let got = response_events(&stream);
    assert_eq!(got.last().unwrap()["type"], "response.completed");
    assert_eq!(assembled_items(&got)[0]["content"][0]["text"], json!(text + &".".repeat(16)));
    assert!(stream.len() > 5 * 2_200, "the text is there five times over");
}

/// The whole way, with a model: the same answer as in a chat, and the next turn finds its prompt read.
#[tokio::test]
async fn the_engine_answers_as_in_a_chat() {
    let rig = real(server_config(), EngineOptions::default());
    let question = "The quick brown fox jumps over the lazy dog. ".repeat(12);
    let greedy = json!({"temperature": 0, "seed": 1});
    let ask = with(&json!({"input": question, "max_output_tokens": 24}), greedy.clone());
    let chat = with(&json!({"messages": [{"role": "user", "content": question}], "max_tokens": 24}), greedy.clone());
    let chat = rig.complete(&body(chat)).await;
    let v = rig.answer(PATH, &body(ask.clone())).await;
    let text = |kind: &str| -> String {
        let of_kind = v["output"].as_array().unwrap().iter().filter(|item| item["type"] == kind);
        of_kind.map(|item| item["content"][0]["text"].as_str().unwrap()).collect()
    };
    let message = &chat["choices"][0]["message"];
    assert_eq!(
        (text("message").as_str(), text("reasoning").as_str()),
        (message["content"].as_str().unwrap(), message["reasoning"].as_str().unwrap_or_default())
    );
    assert_eq!((&v["usage"]["input_tokens"], &v["usage"]["output_tokens"]), (&chat["usage"]["prompt_tokens"], &chat["usage"]["completion_tokens"]));
    assert!(v["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() >= 64, "the chat has read the prompt: {v}");
    let (_, response) = streamed(&rig, &ask).await;
    assert_eq!(comparable(&response)["output"], comparable(&v)["output"]);
    // The next turn, with the answer sent back as it is.
    let mut input = vec![json!({"role": "user", "content": question})];
    input.extend(v["output"].as_array().unwrap().clone());
    input.push(json!({"role": "user", "content": "Go on."}));
    let next = rig.answer(PATH, &body(with(&json!({"input": input, "max_output_tokens": 4}), greedy))).await;
    let (cached, before) = (next["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap(), v["usage"]["input_tokens"].as_u64().unwrap());
    assert!(cached >= 64 && next["usage"]["input_tokens"].as_u64().unwrap() > before, "{next}");
}

#[tokio::test]
async fn unfinished_text_items_continue_one_json_string() {
    let rig = scripted(server_config());
    let ask = |parts: &[&str]| {
        let mut input = vec![json!({"role": "user", "content": "q"})];
        for part in parts {
            input.push(json!({"type": "message", "role": "assistant", "status": "incomplete", "content": [{"type": "output_text", "text": part}]}));
        }
        json!({"input": input, "text": {"format": {"type": "json_object"}}, "x_resume_items": true})
    };
    let prefix = r#"{"s": "abcd"#;
    let suffix = r#""}"#;
    rig.say(&[&[suffix, "</s>"]]);
    rig.answer(PATH, &body(ask(&[prefix]))).await;
    let control = rig.source.last().prompt;
    for i in 1..prefix.len() {
        for j in i + 1..=prefix.len() {
            let parts = [&prefix[..i], &prefix[i..j], &prefix[j..]];
            let fields = ask(&parts[..if j == prefix.len() { 2 } else { 3 }]);
            for stream in [false, true] {
                rig.say(&[&[suffix, "</s>"]]);
                let v = if stream { streamed(&rig, &fields).await.1 } else { rig.answer(PATH, &body(fields.clone())).await };
                assert_eq!(rig.source.last().prompt, control, "{parts:?}");
                assert_eq!(v["output"][0]["content"][0]["text"], suffix);
            }
        }
    }
}

#[tokio::test]
async fn a_length_cut_preserves_the_end_of_reasoning() {
    let rig = scripted(server_config());
    for (budget, status, tail) in [(2, "incomplete", "[THINK]x"), (3, "completed", "[THINK]x[/THINK]"), (4, "completed", "[THINK]x[/THINK]a")] {
        for stream in [false, true] {
            let fields = json!({"input": "q", "max_output_tokens": budget, "x_resume_items": true});
            rig.say(&[&["[THINK]", "x", "[/THINK]", "a"]]);
            let v = if stream { streamed(&rig, &fields).await.1 } else { rig.answer(PATH, &body(fields)).await };
            assert_eq!(v["status"], "incomplete");
            assert_eq!(v["output"][0]["status"], status, "{v}");
            let mut input = vec![json!({"role": "user", "content": "q"})];
            input.extend(v["output"].as_array().unwrap().clone());
            rig.say(&[&["42", "</s>"]]);
            let rest = rig.answer(PATH, &body(json!({"input": input, "x_resume_items": true}))).await;
            assert_eq!(rig.show(&rig.source.last().prompt), format!("<s>[INST]q[/INST]{tail}"));
            assert_eq!(rest["output"][0]["type"], if budget == 2 { "reasoning" } else { "message" });
            assert_eq!(rest["output"][0]["content"][0]["text"], "42");
        }
    }
}

#[tokio::test]
async fn only_an_explicitly_unfinished_item_joins_the_next() {
    let rig = scripted(server_config());
    let thought = |text| json!({"type":"reasoning","status":"incomplete","content":[{"type":"reasoning_text","text":text}]});
    let text = |s, status| json!({"role":"assistant","content":s,"status":status});
    for (first, second, want) in [
        (thought("a"), thought("b"), "[THINK]ab"),
        (text("a", "completed"), text("b", "incomplete"), "a\n\nb"),
        (text("a", "in_progress"), text("b", "completed"), "ab"),
        (thought("a"), text("b", "incomplete"), "[THINK]a[/THINK]b"),
    ] {
        let fields = json!({"input":[{"role":"user","content":"q"},first,second],"x_resume_items":true});
        rig.answer(PATH, &body(fields)).await;
        assert_eq!(rig.show(&rig.source.last().prompt), format!("<s>[INST]q[/INST]{want}"));
    }
}

#[tokio::test]
async fn the_efforts_of_openai_clients() {
    use sparkplug_format::toktab::TokTab;
    use sparkplug_format::Tekken;

    for enabled in [false, true] {
        let cfg = ServerConfig { openai_effort_aliases: enabled, ..server_config() };
        let mini = include_bytes!("../../../tests/golden/ttok/tekken_mini.json");
        let tokenizer = Tekken::from_toktab(TokTab::from_tekken_json(mini).unwrap()).unwrap();
        let (engine, _, gate) = engine(EngineOptions::default());
        let rig = with_script(cfg, engine, tokenizer, gate, &[]);
        let chat = |effort: &str| json!({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":effort});
        for (requested, native) in
            [("none", "none"), ("low", "low"), ("high", "high"), ("max", "max"), ("minimal", "low"), ("medium", "high"), ("xhigh", "max")]
        {
            let expected = rig.answer("/tokenize", &body(chat(native))).await;
            let ids = &expected["tokens"];
            assert_eq!(ids.as_array().unwrap().contains(&json!(rig.tok_id("[MODEL_SETTINGS]"))), native != "none");
            let accepted = enabled || requested == native;
            let req = body(chat(requested));
            if accepted {
                assert_eq!(&rig.answer("/tokenize", &req).await["tokens"], ids);
            } else {
                assert_eq!(rig.refusal("/tokenize", &req).await.0, 400);
            }
            for stream in [false, true] {
                for (path, param, fields) in [
                    (CHAT, "reasoning_effort", chat(requested)),
                    (PATH, "reasoning.effort", json!({"input":"Hi","reasoning":{"effort":requested},"store":false})),
                ] {
                    let request = body(with(&fields, json!({"stream":stream})));
                    if !accepted {
                        assert_eq!(rig.refusal(path, &request).await, (400, "invalid_value".into(), Some(param.into())));
                        continue;
                    }
                    if path == PATH {
                        let response = if stream { streamed(&rig, &fields).await.1 } else { rig.answer(PATH, &request).await };
                        assert_eq!(response["reasoning"]["effort"], requested);
                    } else if stream {
                        rig.stream(&request).await;
                    } else {
                        rig.complete(&request).await;
                    }
                    assert_eq!(&json!(rig.source.last().prompt), ids, "{path} {requested}");
                }
            }
        }
        for bad in [json!("extreme"), json!(42)] {
            for (path, param, fields) in [
                (CHAT, "reasoning_effort", json!({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":bad})),
                (PATH, "reasoning.effort", json!({"input":"Hi","reasoning":{"effort":bad}})),
            ] {
                assert_eq!(rig.refusal(path, &body(fields)).await, (400, "invalid_value".into(), Some(param.into())));
            }
        }
    }
}

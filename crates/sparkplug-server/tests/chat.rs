//! A-tests of `POST /v1/chat/completions` with a scripted model (API_AND_CLI.md §6.1–§6.5, §6.9):
//! every row of the request table, the response and its usage, the output parser's five states
//! across step and stream boundaries, tool calls and forced tool choice, stop strings, and SSE
//! framing. The HTTP layer is the real one; only the token source is scripted, so each test
//! chooses exactly what the model says and sees exactly what the engine was asked.
mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::request::Usage;
use sparkplug_core::engine::{Event, FinishReason, HostDrafter, HostDrafterFactory, Predicted, Timings};
use sparkplug_core::ids::TokenId;
use sparkplug_core::{CachePolicy, EngineError, Rejected};
use sparkplug_server::{Grammar, ReasoningField, ServerConfig, StreamGranularity};

const WEATHER: &str = r#""tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]"#;
const WEATHER_BLOCK: &str = concat!(
    r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city", "#,
    r#""parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS]"#
);

/// A request with one user message and `extra` top-level fields.
fn body(extra: &str) -> String {
    let sep = if extra.is_empty() { "" } else { ", " };
    format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}]{sep}{extra}}}"#)
}

fn message(v: &Value) -> &Value {
    &v["choices"][0]["message"]
}

fn finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"].as_str().unwrap()
}

fn keys(v: &Value) -> Vec<&str> {
    v.as_object().unwrap().keys().map(String::as_str).collect()
}

/// The body of a completion whose events the test feeds meanwhile.
async fn answer_to(app: &axum::Router, request: &str) -> Value {
    let (status, _, text) = call(app, chat(request)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    serde_json::from_str(&text).unwrap()
}

fn is_alphanumeric(s: &str, n: usize) -> bool {
    s.len() == n && s.chars().all(|c| c.is_ascii_alphanumeric())
}

// ---------------------------------------------------------------------------------------------
// The request table (§6.1): what each field does to the engine request.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a01_a_minimal_request_reaches_the_engine_with_the_documented_defaults() {
    let rig = scripted(server_config());
    rig.complete(&body("")).await;
    let req = rig.source.last();
    assert_eq!(rig.show(&req.prompt), "<s>[INST]hi[/INST]");
    // max_tokens defaults to the remaining context.
    assert_eq!(req.max_new_tokens, 1024 - req.prompt.len() as u32);
    let s = &req.sampling;
    assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p), (1.0, 1.0, 0, 0.005), "the model card's defaults");
    assert_eq!((s.presence_penalty, s.frequency_penalty, s.repetition_penalty), (0.0, 0.0, 1.0));
    assert!(s.logit_bias.is_empty() && !req.ignore_eos);
    assert_eq!(req.stop_token_ids.to_vec(), [rig.tok_id("</s>")]);
    assert_eq!((req.k, req.logprobs, req.cache), (None, None, CachePolicy::UseAndStore));
    // Without `seed`, every request samples with a fresh one.
    rig.complete(&body("")).await;
    assert_ne!(rig.source.last().sampling.seed, s.seed);
}

#[tokio::test]
async fn a02_sampling_and_extension_fields_reach_the_engine() {
    let rig = scripted(server_config());
    let extra = r#""temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "seed": 1234567890123, "presence_penalty": 0.5,
        "frequency_penalty": -0.25, "repetition_penalty": 1.1, "logit_bias": {"17": -100, "300": 2.5}, "logprobs": true, "top_logprobs": 3,
        "x_mtp_k": 1, "x_cache": "use_only", "max_tokens": 9, "user": "u-1", "metadata": {"k": "v"}, "store": true, "n": 1,
        "response_format": {"type": "text"}, "service_tier": "auto""#;
    rig.complete(&body(extra)).await;
    let req = rig.source.last();
    let s = &req.sampling;
    assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.seed), (0.7, 0.9, 40, 0.05, 1_234_567_890_123));
    assert_eq!((s.presence_penalty, s.frequency_penalty, s.repetition_penalty), (0.5, -0.25, 1.1));
    assert_eq!(s.logit_bias, vec![(17, -100.0), (300, 2.5)]);
    assert_eq!((req.k, req.logprobs, req.cache, req.max_new_tokens), (Some(1), Some(3), CachePolicy::UseOnly, 9));
    // Each extension value.
    for (extra, k, cache) in [
        (r#""x_mtp_k": 0, "x_cache": "bypass""#, Some(0), CachePolicy::Bypass),
        (r#""x_mtp_k": 2, "x_cache": "use_and_store""#, Some(2), CachePolicy::UseAndStore),
    ] {
        rig.complete(&body(extra)).await;
        assert_eq!((rig.source.last().k, rig.source.last().cache), (k, cache));
    }
    // temperature 0 is greedy, not "unset".
    rig.complete(&body(r#""temperature": 0, "min_p": 0, "seed": 7"#)).await;
    let s = rig.source.last().sampling;
    assert_eq!((s.temperature, s.min_p, s.seed), (0.0, 0.0, 7));
}

#[tokio::test]
async fn a03_max_tokens_is_clamped_to_the_remaining_context() {
    let rig = scripted(server_config());
    let remaining = 1024 - rig.ids(&["<s>", "[INST]", "hi", "[/INST]"]).len() as u32;
    for (extra, want) in [
        (r#""max_tokens": 5"#, 5),
        (r#""max_completion_tokens": 7"#, 7),
        (r#""max_tokens": 5, "max_completion_tokens": 7"#, 7),
        (r#""max_tokens": 1000000"#, remaining),
        (r#""max_completion_tokens": 4294967296"#, remaining),
        ("", remaining),
    ] {
        rig.complete(&body(extra)).await;
        assert_eq!(rig.source.last().max_new_tokens, want, "{extra}");
    }
}

#[tokio::test]
async fn a04_server_defaults_come_from_the_configuration() {
    let cfg = ServerConfig { default_temperature: 0.3, default_top_p: 0.8, default_min_p: 0.0, ..server_config() };
    let rig = scripted(cfg);
    rig.complete(&body("")).await;
    let s = rig.source.last().sampling;
    assert_eq!((s.temperature, s.top_p, s.min_p), (0.3, 0.8, 0.0));
    rig.complete(&body(r#""temperature": 1.5, "top_p": 0.5, "min_p": 0.1"#)).await;
    let s = rig.source.last().sampling;
    assert_eq!((s.temperature, s.top_p, s.min_p), (1.5, 0.5, 0.1));
}

#[tokio::test]
async fn a05_messages_of_every_role_are_rendered_into_the_prompt() {
    let rig = scripted(server_config());
    let request = format!(
        r#"{{"model": "nemochonk-nano", {WEATHER}, "reasoning_effort": "low", "messages": [
            {{"role": "system", "content": "Be brief."}},
            {{"role": "user", "content": [{{"type": "text", "text": "Weather in "}}, {{"type": "text", "text": "Paris?"}}]}},
            {{"role": "assistant", "reasoning": "I need the tool.", "content": "Checking.", "tool_calls": [
                {{"id": "abc123xyz", "type": "function", "function": {{"name": "get_weather", "arguments": "{{\"city\":\"Paris\"}}"}}}}]}},
            {{"role": "tool", "tool_call_id": "abc123xyz", "content": "22°C"}},
            {{"role": "assistant", "content": "It is 22°C."}},
            {{"role": "user", "content": "Thanks"}}]}}"#
    );
    rig.complete(&request).await;
    let want = format!(
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]{WEATHER_BLOCK}[INST]Weather in Paris?[/INST][THINK]I need the tool.[/THINK]Checking.\
         [TOOL_CALLS]get_weather[ARGS]{{\"city\": \"Paris\"}}</s>[TOOL_RESULTS]22°C[/TOOL_RESULTS]It is 22°C.</s>[INST]Thanks[/INST]"
    );
    // The tiny fixture's tokenizer has no [MODEL_SETTINGS]: the reasoning effort is not rendered.
    assert_eq!(rig.show(&rig.source.last().prompt), want);
}

#[tokio::test]
async fn a06_tool_choice_decides_what_is_rendered_and_where_the_output_starts() {
    let rig = scripted(server_config());
    let ask = |choice: &str| body(&format!("{WEATHER}, \"tool_choice\": {choice}"));
    let head = format!("<s>{WEATHER_BLOCK}[INST]hi[/INST]");

    // "auto" (the default with tools): rendered, the model decides.
    rig.say(&[&["Sunny.", "</s>"]]);
    let v = rig.complete(&body(WEATHER)).await;
    assert_eq!(rig.show(&rig.source.last().prompt), head);
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("Sunny."), "stop"));

    // "none": the tools are not rendered.
    rig.complete(&ask(r#""none""#)).await;
    assert_eq!(rig.show(&rig.source.last().prompt), "<s>[INST]hi[/INST]");

    // "required": [TOOL_CALLS] is appended, the output starts with a function name.
    rig.say(&[&["get_weather", "[ARGS]", r#"{"city": "Paris"}"#, "</s>"]]);
    let v = rig.complete(&ask(r#""required""#)).await;
    assert_eq!(rig.show(&rig.source.last().prompt), format!("{head}[TOOL_CALLS]"));
    let call = &message(&v)["tool_calls"][0];
    assert_eq!((call["function"]["name"].as_str(), call["function"]["arguments"].as_str()), (Some("get_weather"), Some(r#"{"city": "Paris"}"#)));
    assert_eq!((finish(&v), message(&v).get("content")), ("tool_calls", Some(&Value::Null)));

    // A named function: [TOOL_CALLS] name [ARGS] is appended, the output is its arguments.
    rig.say(&[&[r#"{"city": "#, r#""Lyon"}"#, "</s>"]]);
    let v = rig.complete(&ask(r#"{"type": "function", "function": {"name": "get_weather"}}"#)).await;
    assert_eq!(rig.show(&rig.source.last().prompt), format!("{head}[TOOL_CALLS]get_weather[ARGS]"));
    let call = &message(&v)["tool_calls"][0];
    assert_eq!((call["function"]["name"].as_str(), call["function"]["arguments"].as_str()), (Some("get_weather"), Some(r#"{"city": "Lyon"}"#)));
    assert_eq!(finish(&v), "tool_calls");
}

#[tokio::test]
async fn a07_a_prefix_message_is_continued() {
    let rig = scripted(server_config());
    let ask = |last: &str| format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}, {last}]}}"#);
    rig.say(&[&[" 42.", "</s>"]]);
    let v = rig.complete(&ask(r#"{"role": "assistant", "content": "The answer is ", "prefix": true}"#)).await;
    assert_eq!(rig.show(&rig.source.last().prompt), "<s>[INST]hi[/INST]The answer is");
    // The response is the continuation only.
    assert_eq!(message(&v)["content"], " 42.");
    // `continue_final_message` says the same at the level of the request.
    let flagged = ask(r#"{"role": "assistant", "content": "The answer is"}"#).replace("\"model\"", "\"continue_final_message\": true, \"model\"");
    rig.complete(&flagged).await;
    assert_eq!(rig.show(&rig.source.last().prompt), "<s>[INST]hi[/INST]The answer is");
    // An open reasoning block: the output continues the reasoning.
    rig.say(&[&["then B.", "[/THINK]", "So: B.", "</s>"]]);
    let v = rig.complete(&ask(r#"{"role": "assistant", "prefix": true, "content": [{"type": "thinking", "thinking": "First A, ", "closed": false}]}"#)).await;
    assert_eq!(rig.show(&rig.source.last().prompt), "<s>[INST]hi[/INST][THINK]First A, ");
    assert_eq!((message(&v)["reasoning"].as_str(), message(&v)["content"].as_str()), (Some("then B."), Some("So: B.")));
    // A finished assistant turn cannot be continued: the reference refuses it, and so does the server.
    let (status, v) = rig.post(&ask(r#"{"role": "assistant", "content": "The answer is 42."}"#)).await;
    assert_eq!((status, error_code(&v).as_str(), v["error"]["param"].as_str()), (StatusCode::BAD_REQUEST, "invalid_value", Some("messages")));
    // Nor can a call, whichever of the messages at the end has it: in the prompt they are one, and the call is its end.
    let call = r#""tool_calls": [{"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": "{}"}}]"#;
    for ending in [
        format!(r#"{{"role": "assistant", "prefix": true, {call}}}"#),
        format!(r#"{{"role": "assistant", {call}}}, {{"role": "assistant", "content": "So", "prefix": true}}"#),
        format!(r#"{{"role": "assistant", "prefix": true, {call}}}, {{"role": "assistant", "content": "So"}}"#),
        format!(r#"{{"role": "assistant", "content": "So", "prefix": true}}, {{"role": "assistant", {call}}}"#),
    ] {
        for tools in ["", r#""tools": [{"type": "function", "function": {"name": "g", "strict": true, "parameters": {"type": "object"}}}], "#] {
            let (status, v) = rig.post(&ask(&ending).replace("\"model\"", &format!("{tools}\"model\""))).await;
            assert_eq!((status, v["error"]["param"].as_str()), (StatusCode::BAD_REQUEST, Some("messages")), "{ending} {tools} {v}");
        }
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn a08_unknown_fields_are_ignored_unless_requests_are_strict() {
    let lenient = scripted(server_config());
    assert_eq!(lenient.post(&body(r#""service_tier": "auto", "prediction": null"#)).await.0, StatusCode::OK);
    let strict = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let (status, v) = strict.post(&body(r#""service_tier": "auto""#)).await;
    assert_eq!((status, error_code(&v).as_str(), v["error"]["param"].as_str()), (StatusCode::BAD_REQUEST, "unsupported_parameter", Some("service_tier")));
    assert!(strict.source.requests.lock().unwrap().is_empty(), "nothing was submitted");
    // Every documented field passes.
    let all = r#""max_tokens": 4, "max_completion_tokens": 4, "temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 1, "stop": "x", "stream": false,
        "stream_options": {"include_usage": true}, "tools": [], "tool_choice": "none", "parallel_tool_calls": true, "reasoning_effort": "high",
        "logprobs": true, "top_logprobs": 0, "logit_bias": {}, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "n": 1,
        "response_format": {"type": "text"}, "user": "u", "metadata": {}, "store": false, "continue_final_message": false, "x_mtp_k": 0,
        "x_cache": "bypass", "prediction": {"type": "content", "content": "x"}"#;
    assert_eq!(strict.post(&body(all)).await.0, StatusCode::OK);
}

// ---------------------------------------------------------------------------------------------
// Errors (§6.9).
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a10_invalid_requests_are_refused_before_anything_is_submitted() {
    let rig = scripted(server_config());
    let cases: Vec<(String, StatusCode, &str, Option<&str>)> = vec![
        ("{not json".into(), StatusCode::BAD_REQUEST, "invalid_json", None),
        ("[]".into(), StatusCode::BAD_REQUEST, "invalid_json", None),
        (r#"{"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}"#.into(), StatusCode::NOT_FOUND, "model_not_found", Some("model")),
        (r#"{"messages": [{"role": "user", "content": "hi"}]}"#.into(), StatusCode::BAD_REQUEST, "invalid_value", Some("model")),
        (r#"{"model": "spark"}"#.into(), StatusCode::BAD_REQUEST, "invalid_value", Some("messages")),
        (r#"{"model": "spark", "messages": []}"#.into(), StatusCode::BAD_REQUEST, "invalid_value", Some("messages")),
        (body(r#""n": 0"#), StatusCode::BAD_REQUEST, "invalid_value", Some("n")),
        (body(r#""n": 129"#), StatusCode::BAD_REQUEST, "invalid_value", Some("n")),
        (body(r#""n": "2""#), StatusCode::BAD_REQUEST, "invalid_value", Some("n")),
        (body(r#""prediction": "x""#), StatusCode::BAD_REQUEST, "invalid_value", Some("prediction")),
        (body(r#""prediction": {"type": "content", "content": 1}"#), StatusCode::BAD_REQUEST, "invalid_value", Some("prediction.content")),
        (body(r#""response_format": "json_object""#), StatusCode::BAD_REQUEST, "invalid_value", Some("response_format")),
        (body(r#""response_format": {"type": "json_schema", "json_schema": {}}"#), StatusCode::BAD_REQUEST, "invalid_value", Some("response_format")),
        (body(r#""temperature": 3"#), StatusCode::BAD_REQUEST, "invalid_value", Some("temperature")),
        (body(r#""top_p": 0"#), StatusCode::BAD_REQUEST, "invalid_value", Some("top_p")),
        (body(r#""top_k": -1"#), StatusCode::BAD_REQUEST, "invalid_value", Some("top_k")),
        (body(r#""min_p": 1"#), StatusCode::BAD_REQUEST, "invalid_value", Some("min_p")),
        (body(r#""max_tokens": 0"#), StatusCode::BAD_REQUEST, "invalid_value", Some("max_tokens")),
        (body(r#""stop": ["a", "b", "c", "d", "e"]"#), StatusCode::BAD_REQUEST, "invalid_value", Some("stop")),
        (body(r#""top_logprobs": 21, "logprobs": true"#), StatusCode::BAD_REQUEST, "invalid_value", Some("top_logprobs")),
        (body(r#""logit_bias": {"99999": 1}"#), StatusCode::BAD_REQUEST, "invalid_value", Some("logit_bias")),
        (body(r#""reasoning_effort": "medium""#), StatusCode::BAD_REQUEST, "invalid_value", Some("reasoning_effort")),
        (body(r#""tool_choice": "required""#), StatusCode::BAD_REQUEST, "invalid_value", Some("tool_choice")),
        (body(r#""x_mtp_k": 3"#), StatusCode::BAD_REQUEST, "invalid_value", Some("x_mtp_k")),
        (body(r#""x_cache": "never""#), StatusCode::BAD_REQUEST, "invalid_value", Some("x_cache")),
        (
            r#"{"model": "spark", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}"#.into(),
            StatusCode::BAD_REQUEST,
            "unsupported_content",
            Some("messages"),
        ),
        (
            r#"{"model": "spark", "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]}"#.into(),
            StatusCode::BAD_REQUEST,
            "unsupported_content",
            Some("messages"),
        ),
        (
            r#"{"model": "spark", "messages": [{"role": "user", "content": [{"type": "file", "file": {}}]}]}"#.into(),
            StatusCode::BAD_REQUEST,
            "unsupported_content",
            Some("messages"),
        ),
        (
            r#"{"model": "spark", "messages": [{"role": "system", "content": [{"type": "thinking", "thinking": "x"}]}, {"role": "user", "content": "hi"}]}"#
                .into(),
            StatusCode::BAD_REQUEST,
            "invalid_value",
            Some("messages"),
        ),
        (r#"{"model": "spark", "messages": [{"role": "robot", "content": "hi"}]}"#.into(), StatusCode::BAD_REQUEST, "invalid_value", Some("messages")),
        // What `mistral_common` refuses, the server refuses: a tool result nobody asked for, a tool with an impossible name.
        (
            r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "abc123xyz", "content": "42"}]}"#.into(),
            StatusCode::BAD_REQUEST,
            "invalid_value",
            Some("messages"),
        ),
        (body(r#""tools": [{"type": "function", "function": {"name": "get weather"}}]"#), StatusCode::BAD_REQUEST, "invalid_value", Some("tools")),
        (body(r#""tools": [{"type": "function", "function": {"name": "f", "parameters": []}}]"#), StatusCode::BAD_REQUEST, "invalid_value", Some("tools")),
        (body(r#""continue_final_message": true"#), StatusCode::BAD_REQUEST, "invalid_value", Some("continue_final_message")),
    ];
    for (request, status, code, param) in cases {
        let (s, v) = rig.post(&request).await;
        assert_eq!((s, error_code(&v).as_str(), v["error"]["param"].as_str()), (status, code, param), "{request}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{request}");
    }
    assert!(rig.source.requests.lock().unwrap().is_empty(), "nothing was submitted");
    // The same errors for a streaming request: a JSON error, not an event stream.
    let (status, headers, text) = call(&rig.app, chat(&body(r#""stream": true, "temperature": 3"#))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"), "{headers:?}");
    assert_eq!(error_code(&serde_json::from_str(&text).unwrap()), "invalid_value");
}

#[tokio::test]
async fn a11_a_prompt_that_does_not_fit_is_context_length_exceeded() {
    let rig = scripted(server_config());
    // The context is 1,024 tokens: a prompt of 1,023 leaves room for one token, 1,024 does not.
    let overhead = rig.ids(&["<s>", "[INST]", "[/INST]"]).len();
    let text = |n: usize| "\u{1}".repeat(n - overhead);
    let ask = |n: usize| format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": {}}}], "max_tokens": 50}}"#, json!(text(n)));
    assert_eq!(rig.ids(&[&text(1023)]).len(), 1023 - overhead, "one token per control character");
    let (status, _) = rig.post(&ask(1023)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!((rig.source.last().prompt.len(), rig.source.last().max_new_tokens), (1023, 1));
    for n in [1024, 1500] {
        let (status, v) = rig.post(&ask(n)).await;
        assert_eq!((status, error_code(&v).as_str()), (StatusCode::BAD_REQUEST, "context_length_exceeded"));
        assert_eq!(v["error"]["message"], format!("prompt is {n} tokens; the context limit is 1024"));
        assert_eq!((v["error"]["param"].as_str(), v["error"]["type"].as_str()), (Some("messages"), Some("invalid_request_error")));
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 1, "the long prompts were not submitted");
}

#[tokio::test]
async fn a12_the_engine_refusing_or_failing_maps_to_429_503_and_500() {
    let rig = scripted(server_config());
    // The FIFO queue is full.
    rig.source.reject_next(Rejected::QueueFull);
    let (status, headers, text) = call(&rig.app, chat(&body(""))).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((status, error_code(&v).as_str(), v["error"]["type"].as_str()), (StatusCode::TOO_MANY_REQUESTS, "queue_full", Some("rate_limit_error")));
    assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "1"), "{headers:?}");
    // The engine stopped accepting between the health check and the submission.
    rig.source.reject_next(Rejected::NotAccepting);
    let (status, v) = rig.post(&body("")).await;
    assert_eq!((status, error_code(&v).as_str(), v["error"]["type"].as_str()), (StatusCode::SERVICE_UNAVAILABLE, "shutting_down", Some("server_error")));
    rig.source.reject_next(Rejected::TooLong { prompt: 2000, max_context: 1024 });
    let (status, v) = rig.post(&body("")).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::BAD_REQUEST, "context_length_exceeded"));
    rig.source.reject_next(Rejected::Invalid("top_p must be in (0, 1]".into()));
    let (status, v) = rig.post(&body("")).await;
    assert_eq!((status, error_code(&v).as_str(), &v["error"]["param"]), (StatusCode::BAD_REQUEST, "invalid_value", &Value::Null));

    // Failures after admission.
    rig.source.manual();
    let app = rig.app.clone();
    let run = |events: Vec<Event>, i: usize| {
        let (app, source) = (app.clone(), rig.source.clone());
        async move {
            let response = tokio::spawn(async move { call(&app, chat(&body(""))).await });
            let feed = source.feed(i).await;
            for e in events {
                feed.send(e).await.unwrap();
            }
            let (status, _, text) = response.await.unwrap();
            (status, serde_json::from_str::<Value>(&text).unwrap())
        }
    };
    let started = Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO };
    let (status, v) = run(vec![started.clone(), Event::Failed(EngineError::Numeric("non-finite logits".into()))], 0).await;
    assert_eq!((status, error_code(&v).as_str(), v["error"]["type"].as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "numeric_fault", Some("server_error")));
    assert_eq!(v["error"]["message"], "non-finite logits");
    // The server shut down and cancelled the request.
    let cancelled = Event::Finished { reason: FinishReason::Cancelled, usage: Usage::default(), timings: Timings::default() };
    let (status, v) = run(vec![cancelled], 1).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::SERVICE_UNAVAILABLE, "shutting_down"));

    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"rejected\"} 2\n"), "queue_full and shutting_down: {m}");
    assert!(m.contains("sparkplug_requests_total{outcome=\"failed\"} 1\n"), "{m}");
    assert!(m.contains("sparkplug_requests_total{outcome=\"cancelled\"} 1\n"), "{m}");
}

// ---------------------------------------------------------------------------------------------
// The response (§6.2) and usage accounting.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a20_a_plain_answer_has_the_documented_shape_and_usage() {
    let rig = scripted(server_config());
    let script: &[&[&str]] = &[&["Hello"], &[" there", "."], &["</s>"]];
    rig.source.script_cached(rig.steps(script), 64);
    let before = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let (status, headers, text) = call(&rig.app, chat(&body(""))).await;
    assert_eq!(status, StatusCode::OK);
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"), "{headers:?}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(keys(&v), ["choices", "created", "id", "model", "object", "system_fingerprint", "usage"]);
    assert!(text.starts_with(r#"{"id":"chatcmpl-"#), "fields come in the documented order: {text}");
    let id = v["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-") && is_alphanumeric(&id[9..], 22), "{id}");
    assert_eq!((v["object"].as_str(), v["model"].as_str(), v["system_fingerprint"].as_str()), (Some("chat.completion"), Some("spark"), Some("spk-3f9a1c2e")));
    let created = v["created"].as_u64().unwrap();
    assert!((before..=before + 5).contains(&created), "{created}");
    assert_eq!(v["choices"].as_array().unwrap().len(), 1);
    let choice = &v["choices"][0];
    assert_eq!(keys(choice), ["finish_reason", "index", "logprobs", "message"]);
    assert_eq!((choice["index"].as_u64(), &choice["logprobs"], finish(&v)), (Some(0), &Value::Null, "stop"));
    // No reasoning, no tool calls: the fields are absent.
    assert_eq!(*message(&v), json!({"role": "assistant", "content": "Hello there."}));
    // Every emitted token counts, the EOS too.
    let (prompt, completion) = (rig.source.last().prompt.len() as u64, rig.ids(&["Hello", " there", ".", "</s>"]).len() as u64);
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
               "prompt_tokens_details": {"cached_tokens": 64}, "completion_tokens_details": details(0)})
    );
    // The other served name is echoed too.
    rig.say(script);
    let v = rig.complete(&body("").replace("\"spark\"", "\"nemochonk-nano\"")).await;
    assert_eq!(v["model"], "nemochonk-nano");
    assert_ne!(v["id"].as_str().unwrap(), id);
}

/// A model can have several end tokens, and the engine by itself stops at the first only.
#[tokio::test]
async fn a29_every_end_token_of_the_model_ends_the_answer() {
    let rig = scripted(server_config());
    // The fixture has no second end token: two of its specials stand in.
    let (eos, turn, text) = (rig.tok_id("</s>"), rig.tok_id("<pad>"), rig.tok_id("<unk>"));
    let rig = scripted(ServerConfig { end_tokens: vec![eos, turn, text], ..server_config() });
    let (hi, bye) = (rig.tok_text("Hi"), rig.tok_text("Bye"));
    for (end, stream) in [(turn, false), (text, false), (eos, false), (turn, true), (text, true)] {
        rig.source.script(vec![[&hi[..], &[end]].concat(), bye.clone()]);
        let extra = if stream { r#""stream": true, "stream_options": {"include_usage": true}"# } else { r#""stream": false"# };
        let (content, finish_reason, usage) = if stream {
            let a = assemble(&chunks_of(&rig.stream(&body(extra)).await));
            (a.content, a.finish_reason.unwrap(), a.usage.unwrap())
        } else {
            let v = rig.complete(&body(extra)).await;
            (message(&v)["content"].as_str().unwrap().to_owned(), finish(&v).to_owned(), v["usage"].clone())
        };
        assert_eq!((content.as_str(), finish_reason.as_str()), ("Hi", "stop"), "token {end}, stream: {stream}");
        assert_eq!(usage["completion_tokens"].as_u64(), Some(hi.len() as u64 + 1), "the end token counts, what follows does not exist");
        assert_eq!(rig.source.last().stop_token_ids.to_vec(), [eos, turn, text], "the engine is told every one of them, once");
    }
}

/// [`a29_every_end_token_of_the_model_ends_the_answer`], by the engine: the answer ends at a token the
/// model says it ends at, and the slot is free again at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a29_the_engine_stops_at_every_end_token() {
    let greedy = body(r#""temperature": 0, "max_tokens": 40, "logit_bias": {"2": -100}, "logprobs": true"#);
    let whole = real(server_config(), EngineOptions::default()).complete(&greedy).await;
    let said = |v: &Value| v["choices"][0]["logprobs"]["content"].as_array().unwrap().len();
    assert_eq!((finish(&whole), said(&whole)), ("length", 40));
    // What the model says without a second end token, asked of the engine itself.
    let rig = real(server_config(), EngineOptions::default());
    let prompt = rig.prompt(&["<s>", "[INST]", "hi", "[/INST]"]);
    let mut own = sparkplug_core::GenerateRequest::greedy(prompt, 40);
    own.sampling.logit_bias = vec![(2, -100.0)];
    let events = rig.engine.submit(own).unwrap();
    let events = tokio::task::spawn_blocking(move || events.collect_blocking()).await.unwrap();
    let tokens: Vec<u32> = events.iter().flat_map(|e| if let Event::Tokens { ids, .. } = e { ids.to_vec() } else { vec![] }).collect();
    assert_eq!(tokens.len(), 40);
    // The first token from the tenth on that did not come before is made an end token.
    let at = (10..40).find(|&i| !tokens[..i].contains(&tokens[i])).expect("the model says something new");
    let rig = real(ServerConfig { end_tokens: vec![tokens[at]], ..server_config() }, EngineOptions::default());
    let v = rig.complete(&greedy).await;
    assert_eq!((finish(&v), said(&v), v["usage"]["completion_tokens"].as_u64()), ("stop", at + 1, Some(at as u64 + 1)), "{v}");
}

#[tokio::test]
async fn a21_max_tokens_ends_the_answer_with_length() {
    let rig = scripted(server_config());
    // One token per character: the budget of 4 cuts the second step.
    rig.say(&[&["\u{1}", "\u{2}", "\u{3}"], &["\u{4}", "\u{5}", "\u{6}"], &["</s>"]]);
    let v = rig.complete(&body(r#""max_tokens": 4"#)).await;
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("\u{1}\u{2}\u{3}\u{4}"), "length"));
    assert_eq!(v["usage"]["completion_tokens"], 4);
    // The context running out is `length` as well (the script ends without an EOS).
    rig.say(&[&["abc"]]);
    let v = rig.complete(&body("")).await;
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("abc"), "length"));
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"length\"} 2\n"), "{m}");
}

#[tokio::test]
async fn a22_reasoning_is_split_from_content_and_counted() {
    let rig = scripted(server_config());
    let script: &[&[&str]] = &[&["[THINK]", "Two plus"], &[" two.", "[/THINK]", "It is"], &[" four.", "</s>"]];
    rig.say(script);
    let v = rig.complete(&body("")).await;
    assert_eq!(*message(&v), json!({"role": "assistant", "content": "It is four.", "reasoning": "Two plus two."}));
    assert_eq!(finish(&v), "stop");
    // The reasoning text and its two markers; the completion counts every token.
    let reasoning = rig.ids(&["Two plus", " two."]).len() as u64 + 2;
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], reasoning);
    assert_eq!(v["usage"]["completion_tokens"], rig.ids(&["Two plus", " two.", "It is", " four."]).len() as u64 + 3);

    // --reasoning-field.
    for (field, want) in [
        (ReasoningField::ReasoningContent, json!({"role": "assistant", "content": "It is four.", "reasoning_content": "Two plus two."})),
        (ReasoningField::Both, json!({"role": "assistant", "content": "It is four.", "reasoning": "Two plus two.", "reasoning_content": "Two plus two."})),
    ] {
        let rig = scripted(ServerConfig { reasoning_field: field, ..server_config() });
        rig.say(script);
        assert_eq!(*message(&rig.complete(&body("")).await), want);
    }

    // Reasoning only (cut by max_tokens): content is the empty string, not null.
    rig.say(&[&["[THINK]", "Hm"]]);
    let v = rig.complete(&body("")).await;
    assert_eq!((*message(&v)).clone(), json!({"role": "assistant", "content": "", "reasoning": "Hm"}));
}

#[tokio::test]
async fn a23_tool_calls_are_returned_with_ids_and_verbatim_arguments() {
    let rig = scripted(server_config());
    rig.say(&[&["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Paris"}"#, "</s>"]]);
    let v = rig.complete(&body(WEATHER)).await;
    let m = message(&v);
    assert_eq!(keys(m), ["content", "role", "tool_calls"]);
    assert_eq!((&m["content"], finish(&v)), (&Value::Null, "tool_calls"), "content is null when the model only called tools");
    let call = &m["tool_calls"][0];
    assert_eq!(keys(call), ["function", "id", "type"]);
    assert!(is_alphanumeric(call["id"].as_str().unwrap(), 9), "{call}");
    assert_eq!((call["type"].as_str(), call["function"]["name"].as_str()), (Some("function"), Some("get_weather")));
    assert_eq!(call["function"]["arguments"], r#"{"city": "Paris"}"#);

    // Content, then two calls; the arguments come back as generated, spacing included.
    rig.say(&[&["Let me check.", "[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city":"Paris"}"#], &["[TOOL_CALLS]", "now", "[ARGS]", "{ }", "</s>"]]);
    let v = rig.complete(&body(WEATHER)).await;
    let m = message(&v);
    assert_eq!((m["content"].as_str(), finish(&v)), (Some("Let me check."), "tool_calls"));
    let calls = m["tool_calls"].as_array().unwrap();
    let got: Vec<(&str, &str)> = calls.iter().map(|c| (c["function"]["name"].as_str().unwrap(), c["function"]["arguments"].as_str().unwrap())).collect();
    assert_eq!(got, [("get_weather", r#"{"city":"Paris"}"#), ("now", "{ }")]);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"tool_calls\"} 2\n"), "{m}");
    assert!(m.contains("sparkplug_tool_call_invalid_json_total 0\n"), "{m}");
}

#[tokio::test]
async fn a24_arguments_that_are_not_json_are_still_returned_and_counted() {
    let rig = scripted(server_config());
    rig.say(&[&["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Par"#]]);
    let v = rig.complete(&body(&format!("{WEATHER}, \"max_tokens\": 64"))).await;
    let call = &message(&v)["tool_calls"][0];
    assert_eq!(call["function"]["arguments"], r#"{"city": "Par"#);
    // A call was parsed: `tool_calls`, as the baseline reports it, even though the budget cut it.
    assert_eq!(finish(&v), "tool_calls");
    rig.say(&[&["[TOOL_CALLS]", "a", "[ARGS]", "{}", "[TOOL_CALLS]", "b", "[ARGS]", "oops", "[TOOL_CALLS]", "c", "[ARGS]", "</s>"]]);
    rig.complete(&body(WEATHER)).await;
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_tool_call_invalid_json_total 3\n"), "the cut one, `oops` and the empty one: {m}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_page_cut_in_the_second_automatic_name_marks_the_batch_incomplete() {
    for stream in [false, true] {
        // Queue both choices behind a one-token request so each gets one 256-row page before either can grow.
        let rig = real(
            ServerConfig { keep_alive: Duration::ZERO, ..server_config() },
            EngineOptions { kv_pool: 512, quantum: 0, pause_on: Some(decode_start()), ..Default::default() },
        );
        let first = rig.engine.submit(sparkplug_core::engine::GenerateRequest::greedy(vec![rig.byte(b'q')], 1)).unwrap();
        let gate = rig.gate.clone();
        tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();

        // The reference backend samples a complete f({}) and the next marker and name.
        // 250 prompt tokens leave six rows plus the token sampled on the last row.
        let mut body = json!({
            "model":"spark","messages":[{"role":"user","content":"~".repeat(162)}],
            "n":2,"temperature":1,"seed":191,"x_cache":"bypass","x_mtp_k":0,"max_tokens":11,
            "tool_choice":"auto","tools":[{"type":"function","function":{"name":"f"}}],"parallel_tool_calls":true,
            "logprobs":true,"frequency_penalty":2,"presence_penalty":2,
            "logit_bias":{"9":70.69526,"118":70.44413,"15":69.80636,"139":69.40777,"141":69.64649},"stream":stream
        });
        if stream {
            body["stream_options"] = json!({"include_usage":true});
        }
        let mut req = chat(&body.to_string());
        req.headers_mut().insert("x-sparkplug-require-complete-batch", "true".parse().unwrap());
        let app = rig.app.clone();
        let task = tokio::spawn(async move { call(&app, req).await });
        until("both choices queued", || rig.engine.stats().queued == 2).await;
        rig.gate.open();
        tokio::task::spawn_blocking(move || first.collect_blocking()).await.unwrap();
        let (status, _, raw) = task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{raw}");
        let stats = rig.engine.stats();
        assert_eq!((stats.max_active, stats.ended_for_pages, stats.waited_for_pages), (2, 1, 0));

        let (chunks, usage) = if stream {
            let chunks = chunks_of(&sse_events(&raw));
            let choices = assemble_choices(&chunks, 2);
            let calls = &choices[0].tool_calls;
            assert_eq!(calls.len(), 1);
            assert_eq!((calls[0].1.as_str(), calls[0].2.as_str()), ("f", "{}"));
            assert!(is_alphanumeric(&calls[0].0, 9));
            assert_eq!(choices[0].finish_reason.as_deref(), Some("length"));
            (chunks, choices[1].usage.clone().unwrap())
        } else {
            let v: Value = serde_json::from_str(&raw).unwrap();
            let calls = &v["choices"][0]["message"]["tool_calls"];
            assert_eq!(calls.as_array().unwrap().len(), 1);
            assert_eq!(calls[0]["function"], json!({"name":"f","arguments":"{}"}));
            assert!(is_alphanumeric(calls[0]["id"].as_str().unwrap(), 9));
            assert_eq!(v["choices"][0]["finish_reason"], "length");
            let usage = v["usage"].clone();
            (vec![v], usage)
        };
        let tokens: Vec<_> = chunks
            .iter()
            .map(|v| &v["choices"][0])
            .filter(|c| c["index"] == 0)
            .flat_map(|c| c["logprobs"]["content"].as_array().into_iter().flatten())
            .map(|t| t["token"].as_str().unwrap())
            .collect();
        assert_eq!(tokens, ["[TOOL_CALLS]", "f", "[ARGS]", "{", "}", "[TOOL_CALLS]", "f"]);
        assert_eq!(
            usage,
            json!({"prompt_tokens":250,"completion_tokens":18,"total_tokens":268,
            "prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":details(0)})
        );
    }
}

#[tokio::test]
async fn only_an_opted_in_chat_reports_length_for_a_cut_batch_of_automatic_calls() {
    const HEADER: &str = "x-sparkplug-require-complete-batch";
    let rig = scripted(server_config());
    let first: &[&str] = &["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city":"Paris"}"#];
    let last: &[&str] = &["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city":"Ly"#];
    let request = |extra: &str| {
        let mut req = chat(&body(&format!("{WEATHER}, {extra}")));
        req.headers_mut().insert(HEADER, "true".parse().unwrap());
        req
    };
    let auto = r#""tool_choice": "auto""#;
    rig.say(&[first, last]);
    let default = rig.complete(&body(WEATHER)).await;
    assert_eq!(finish(&default), "tool_calls");
    let prompt = rig.source.last().prompt;

    rig.say(&[first, last]);
    let (status, _, text) = call(&rig.app, request(auto)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(finish(&v), "length");
    assert_eq!(rig.source.last().prompt, prompt);
    assert_eq!(v["usage"], default["usage"]);
    let calls = &message(&v)["tool_calls"];
    assert_eq!(calls.as_array().unwrap().len(), 2);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    for i in 0..2 {
        assert_eq!(calls[i]["function"], message(&default)["tool_calls"][i]["function"]);
    }

    rig.say(&[first, last]);
    let (_, _, stream) = call(&rig.app, request(r#""stream": true, "stream_options": {"include_usage": true}"#)).await;
    let a = assemble(&chunks_of(&sse_events(&stream)));
    assert_eq!(a.finish_reason.as_deref(), Some("length"));
    assert_eq!(a.usage.as_ref(), Some(&v["usage"]));
    assert_eq!(a.tool_calls.len(), 2);
    assert_ne!(a.tool_calls[0].0, a.tool_calls[1].0);
    assert_eq!((a.tool_calls[0].2.as_str(), a.tool_calls[1].2.as_str()), (first[3], last[3]));

    for values in [vec!["false"], vec!["true", "true"]] {
        rig.say(&[first, last]);
        let mut req = chat(&body(WEATHER));
        for value in values {
            req.headers_mut().append(HEADER, value.parse().unwrap());
        }
        let (_, _, text) = call(&rig.app, req).await;
        assert_eq!(finish(&serde_json::from_str(&text).unwrap()), "tool_calls");
    }

    // The limit matters even if every argument parses. EOS, a single call and forced calls keep their usual finish.
    for (fields, steps, expected) in [
        (auto, vec![first, first], "length"),
        (auto, vec![first, first, &["</s>"]], "tool_calls"),
        (auto, vec![last], "tool_calls"),
        (r#""tool_choice": "required""#, vec![&first[1..], last], "tool_calls"),
        (r#""tool_choice": {"type":"function","function":{"name":"get_weather"}}"#, vec![&first[3..], last], "tool_calls"),
        (r#""parallel_tool_calls": false"#, vec![first, last], "tool_calls"),
        (r#""stop": "END""#, vec![&["END"], first, last], "stop"),
    ] {
        rig.say(&steps);
        let (_, _, text) = call(&rig.app, request(fields)).await;
        assert_eq!(finish(&serde_json::from_str(&text).unwrap()), expected, "{fields}");
    }
}

#[tokio::test]
async fn a25_without_parallel_tool_calls_the_second_call_ends_the_generation() {
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let request = body(&format!("{WEATHER}, \"parallel_tool_calls\": false"));
    let response = tokio::spawn(async move { call(&app, chat(&request)).await });
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 40, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    let first = rig.ids(&["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Paris"}"#]);
    let second = rig.ids(&["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Lyon"}"#]);
    feed.send(Event::Tokens { ids: first.iter().copied().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Tokens { ids: second.iter().copied().collect(), logprobs: None }).await.unwrap();
    // No `Finished` is sent: the server answers at the second [TOOL_CALLS] and cancels the engine's request.
    let (status, _, text) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let calls = message(&v)["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city": "Paris"}"#);
    assert_eq!(finish(&v), "tool_calls");
    // Tokens up to and including the second marker.
    assert_eq!(v["usage"]["completion_tokens"], first.len() as u64 + 1);
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");
}

/// P2-6: a client that sends back what it got is never refused for it.
#[tokio::test]
async fn a44_the_servers_answers_are_accepted_as_history() {
    let rig = scripted(server_config());
    let history =
        |answer: &Value, rest: &str| format!(r#"{{"model": "spark", {WEATHER}, "messages": [{{"role": "user", "content": "q"}}, {answer}, {rest}]}}"#);
    let go_on = r#"{"role": "user", "content": "go on"}"#;
    let prompt = |rig: &Rig| rig.show(&rig.source.last().prompt).replace(WEATHER_BLOCK, "");

    // The budget ran out while the model was reasoning, and the client keeps the standard fields only.
    rig.say(&[&["[THINK]", "Hm"]]);
    let mut answer = message(&rig.complete(&body(r#""max_tokens": 9"#)).await).clone();
    assert_eq!(answer, json!({"role": "assistant", "content": "", "reasoning": "Hm"}));
    rig.complete(&history(&answer, go_on)).await;
    assert_eq!(prompt(&rig), "<s>[INST]q[/INST][THINK]Hm[/THINK]</s>[INST]go on[/INST]");
    answer.as_object_mut().unwrap().remove("reasoning");
    for content in [json!(""), Value::Null, json!([]), json!([{"type": "text", "text": ""}])] {
        answer["content"] = content;
        rig.complete(&history(&answer, go_on)).await;
        assert_eq!(prompt(&rig), "<s>[INST]q[/INST]</s>[INST]go on[/INST]", "an empty turn, not a missing one: {answer}");
    }
    // Clients that fill every field of the message in.
    let filled = json!({"role": "assistant", "content": "", "refusal": null, "annotations": [], "audio": null, "function_call": null, "tool_calls": null});
    rig.complete(&history(&filled, go_on)).await;
    assert_eq!(prompt(&rig), "<s>[INST]q[/INST]</s>[INST]go on[/INST]");

    // A name with whitespace around it is returned without, one no function can have as it is.
    let deep = "[".repeat(300) + &"]".repeat(300);
    for (written, name, arguments, rendered) in [
        (" get_weather", "get_weather", r#"{"city":"Paris"}"#, r#"{"city": "Paris"}"#.to_owned()),
        ("get weather\n", "get weather", "", "{}".to_owned()),
        ("weather.get", "weather.get", r#"{"city": "Par"#, r#""{\"city\": \"Par""#.to_owned()),
        ("get_weather", "get_weather", &deep, format!("\"{deep}\"")),
    ] {
        rig.say(&[&["[TOOL_CALLS]", written, "[ARGS]", arguments, "</s>"]]);
        let answer = message(&rig.complete(&body(WEATHER)).await).clone();
        let call = &answer["tool_calls"][0];
        assert_eq!((call["function"]["name"].as_str(), call["function"]["arguments"].as_str()), (Some(name), Some(arguments)));
        let result = json!({"role": "tool", "tool_call_id": call["id"], "name": name, "content": "22"});
        rig.complete(&history(&answer, &result.to_string())).await;
        assert_eq!(prompt(&rig), format!("<s>[INST]q[/INST][TOOL_CALLS]{name}[ARGS]{rendered}</s>[TOOL_RESULTS]22[/TOOL_RESULTS]"));
    }

    // What the server cannot have answered is refused as before.
    let (status, v) = rig.post(&history(&json!({"role": "assistant", "content": null, "tool_calls": [{"id": "abcdefghi", "type": "function", "function": {"name": " ", "arguments": "{}"}}]}), go_on)).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::BAD_REQUEST, "invalid_value"));
}

/// P2-7: `tool_choice: "none"` holds for what the client gets, not only for what the model is shown.
#[tokio::test]
async fn a43_where_no_tool_call_is_allowed_none_comes_back() {
    let rig = scripted(server_config());
    let none = format!("{WEATHER}, \"tool_choice\": \"none\"");
    let call = ["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Paris"}"#, "</s>"];
    // Without tools the choice is "none" as well.
    for request in [none.as_str(), "\"tools\": []", ""] {
        for lead in [&["I cannot look. "][..], &["[THINK]", "I need the weather", "[/THINK]", "Well"], &["[THINK]", "I need it"], &[]] {
            let script = [lead, &call[..]].concat();
            let text = |open: bool| -> String {
                let mut thinking = false;
                lead.iter()
                    .filter(|s| match **s {
                        "[THINK]" => {
                            thinking = true;
                            false
                        }
                        "[/THINK]" => {
                            thinking = false;
                            false
                        }
                        _ => thinking == open,
                    })
                    .copied()
                    .collect()
            };
            let (reasoning, content) = (text(true), text(false));
            rig.say(&[&script]);
            let v = rig.complete(&body(request)).await;
            let m = message(&v);
            assert_eq!((m["content"].as_str(), m["reasoning"].as_str().unwrap_or("")), (Some(content.as_str()), reasoning.as_str()), "{request}: {script:?}");
            assert_eq!((m.get("tool_calls"), finish(&v)), (None, "stop"), "{request}: {script:?}");
            // The marker is the last token read.
            assert_eq!(v["usage"]["completion_tokens"], rig.ids(lead).len() as u64 + 1);
            // The same in a stream, whichever step the call begins in.
            for size in [1, 3, 64] {
                let tokens = rig.ids(&script);
                rig.source.script(tokens.chunks(size).map(<[u32]>::to_vec).collect());
                let extra = if request.is_empty() { "\"stream\": true".to_owned() } else { format!("{request}, \"stream\": true") };
                let a = assemble(&chunks_of(&rig.stream(&body(&extra)).await));
                assert_eq!((a.content.as_str(), a.reasoning.as_str()), (content.as_str(), reasoning.as_str()), "{request}: {script:?}");
                assert_eq!((a.tool_calls.len(), a.finish_reason.as_deref()), (0, Some("stop")), "{request}: {script:?}");
            }
        }
    }
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"tool_calls\"} 0\n") && m.contains("sparkplug_tool_call_invalid_json_total 0\n"), "{m}");

    // The engine does not write the rest of a call nobody gets.
    rig.source.manual();
    let app = rig.app.clone();
    let response = tokio::spawn(async move { answer_to(&app, &body(&none)).await });
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 40, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    feed.send(Event::Tokens { ids: rig.ids(&["No. ", "[TOOL_CALLS]"]).into_iter().collect(), logprobs: None }).await.unwrap();
    let v = response.await.unwrap();
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("No. "), "stop"));
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");
}

#[tokio::test]
async fn a26_a_stop_string_ends_the_answer_and_is_not_returned() {
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let response = tokio::spawn(async move { call(&app, chat(&body(r#""stop": ["~~~", "END"]"#))).await });
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    // One token per byte, so the match ends on a known token; "EN" alone is held back, not matched.
    let bytes = |s: &str| s.chars().map(|c| rig.ids(&[&c.to_string()])[0]).collect::<Vec<_>>();
    let steps = [bytes("The EN"), bytes("D of"), bytes(" it")];
    assert_eq!(steps[0].len(), 6);
    for step in &steps {
        feed.send(Event::Tokens { ids: step.iter().copied().collect(), logprobs: None }).await.unwrap();
    }
    let (status, _, text) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("The "), "stop"));
    // The tokens read up to the one that completed the match ("The EN" + "D").
    assert_eq!(v["usage"]["completion_tokens"], 7);
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"stop\"} 1\n"), "{m}");
}

#[tokio::test]
async fn a27_stop_strings_match_content_only_and_release_what_they_held() {
    let rig = scripted(server_config());
    // In reasoning and in tool arguments the same text is not a stop.
    rig.say(&[&["[THINK]", "to END or not", "[/THINK]", "Fine", "[TOOL_CALLS]", "f", "[ARGS]", r#"{"s": "END"}"#, "</s>"]]);
    let v = rig.complete(&body(&format!("{WEATHER}, \"stop\": \"END\""))).await;
    let m = message(&v);
    assert_eq!((m["reasoning"].as_str(), m["content"].as_str()), (Some("to END or not"), Some("Fine")));
    assert_eq!((m["tool_calls"][0]["function"]["arguments"].as_str(), finish(&v)), (Some(r#"{"s": "END"}"#), "tool_calls"));
    // Text that only begins a stop string is content when the content ends.
    rig.say(&[&["Go E"], &["N", "</s>"]]);
    let v = rig.complete(&body(r#""stop": "END""#)).await;
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("Go EN"), "stop"));
    rig.say(&[&["Go EN", "[THINK]", "x", "[/THINK]", "D", "</s>"]]);
    let v = rig.complete(&body(r#""stop": "END""#)).await;
    assert_eq!(message(&v)["content"], "Go END", "a marker between the two halves: no match");
}

#[tokio::test]
async fn a28_logprobs_list_every_generated_token() {
    let rig = scripted(server_config());
    rig.say(&[&["Hi", "é"], &["</s>"]]);
    let v = rig.complete(&body(r#""logprobs": true, "top_logprobs": 2"#)).await;
    assert_eq!(rig.source.last().logprobs, Some(2));
    let tokens = rig.ids(&["Hi", "é", "</s>"]);
    let entries = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(entries.len(), tokens.len());
    let mut text = Vec::new();
    for (i, (entry, &id)) in entries.iter().zip(&tokens).enumerate() {
        assert_eq!(keys(entry), ["bytes", "logprob", "token", "top_logprobs"]);
        assert_eq!(entry["logprob"].as_f64().unwrap() as f32, Scripted::logprob(i as u32));
        let top = entry["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!((top[0]["token"].clone(), top[0]["logprob"].clone()), (entry["token"].clone(), entry["logprob"].clone()));
        assert_eq!(top[1]["logprob"].as_f64().unwrap() as f32, Scripted::logprob(i as u32) - 1.0);
        if id == 2 {
            // A special token: its name, no bytes.
            assert_eq!((entry["token"].as_str(), &entry["bytes"]), (Some("</s>"), &Value::Null));
        } else {
            text.extend(entry["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8));
        }
    }
    assert_eq!(String::from_utf8(text).unwrap(), "Hié", "the bytes of the tokens are the text");
    // `logprobs: true` alone: entries without alternatives.
    rig.say(&[&["Hi", "</s>"]]);
    let v = rig.complete(&body(r#""logprobs": true"#)).await;
    assert_eq!(v["choices"][0]["logprobs"]["content"][0]["top_logprobs"], json!([]));
}

// ---------------------------------------------------------------------------------------------
// Streaming (§6.3).
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a30_a_stream_is_role_deltas_finish_and_done() {
    let rig = scripted(server_config());
    rig.say(&[&["Hello"], &[" there", "."], &["</s>"]]);
    let (status, headers, text) = call(&rig.app, chat(&body(r#""stream": true"#))).await;
    assert_eq!(status, StatusCode::OK);
    let header = |name: &str| headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
    assert_eq!(header("content-type"), Some("text/event-stream; charset=utf-8"));
    assert_eq!((header("cache-control"), header("x-accel-buffering")), (Some("no-cache"), Some("no")));
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    let events = sse_events(&text);
    let chunks = chunks_of(&events);
    // Role, one chunk per step that produced text, the finish chunk.
    let deltas: Vec<Value> = chunks.iter().map(|c| c["choices"][0]["delta"].clone()).collect();
    assert_eq!(deltas, [json!({"role": "assistant", "content": ""}), json!({"content": "Hello"}), json!({"content": " there."}), json!({})]);
    let finishes: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["finish_reason"]).collect();
    assert_eq!(finishes, [&Value::Null, &Value::Null, &Value::Null, &json!("stop")]);
    // Every chunk carries the same envelope.
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-") && is_alphanumeric(&id[9..], 22), "{id}");
    for c in &chunks {
        assert_eq!(keys(c), ["choices", "created", "id", "model", "object", "system_fingerprint"]);
        assert_eq!((c["id"].as_str(), c["object"].as_str(), c["model"].as_str()), (Some(id), Some("chat.completion.chunk"), Some("spark")));
        assert_eq!((c["created"].clone(), c["system_fingerprint"].as_str()), (chunks[0]["created"].clone(), Some("spk-3f9a1c2e")));
        assert_eq!(keys(&c["choices"][0]), ["delta", "finish_reason", "index"]);
    }
    // No usage chunk unless it was asked for.
    assert!(assemble(&chunks).usage.is_none());
    assert!(text.starts_with(r#"data: {"id":"chatcmpl-"#), "{text}");
}

#[tokio::test]
async fn a31_include_usage_adds_one_usage_chunk_before_done() {
    let rig = scripted(server_config());
    rig.source.script_cached(rig.steps(&[&["[THINK]", "Hm.", "[/THINK]", "Yes", "</s>"]]), 128);
    let events = rig.stream(&body(r#""stream": true, "stream_options": {"include_usage": true}"#)).await;
    let chunks = chunks_of(&events);
    let last = chunks.last().unwrap();
    assert_eq!(keys(last), ["choices", "created", "id", "model", "object", "system_fingerprint", "usage"]);
    assert_eq!(last["choices"], json!([]));
    let (prompt, completion) = (rig.source.last().prompt.len() as u64, rig.ids(&["Hm.", "Yes"]).len() as u64 + 3);
    assert_eq!(
        last["usage"],
        json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
               "prompt_tokens_details": {"cached_tokens": 128}, "completion_tokens_details": details(rig.ids(&["Hm."]).len() + 2)})
    );
    // The chunk before it is the finish chunk.
    assert_eq!(chunks[chunks.len() - 2]["choices"][0]["finish_reason"], "stop");
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c.get("usage").is_none()));
    // `include_usage: false` is the default.
    rig.say(&[&["Yes", "</s>"]]);
    let events = rig.stream(&body(r#""stream": true, "stream_options": {"include_usage": false}"#)).await;
    assert!(assemble(&chunks_of(&events)).usage.is_none());
}

#[tokio::test]
async fn a32_a_step_that_spans_reasoning_and_content_yields_two_chunks() {
    let rig = scripted(server_config());
    let script: &[&[&str]] = &[&["[THINK]", "Why"], &[" not.", "[/THINK]", "Be", "cause"], &[".", "</s>"]];
    rig.say(script);
    let chunks = chunks_of(&rig.stream(&body(r#""stream": true"#)).await);
    let deltas: Vec<Value> = chunks.iter().map(|c| c["choices"][0]["delta"].clone()).collect();
    assert_eq!(
        deltas,
        [
            json!({"role": "assistant", "content": ""}),
            json!({"reasoning": "Why"}),
            json!({"reasoning": " not."}),
            json!({"content": "Because"}),
            json!({"content": "."}),
            json!({})
        ]
    );
    // --stream-granularity token: one chunk per token that completes text.
    let rig = scripted(ServerConfig { stream_granularity: StreamGranularity::Token, reasoning_field: ReasoningField::Both, ..server_config() });
    rig.say(&[&["[THINK]", "\u{1}\u{2}", "[/THINK]", "\u{3}\u{4}", "</s>"]]);
    let chunks = chunks_of(&rig.stream(&body(r#""stream": true"#)).await);
    let deltas: Vec<Value> = chunks.iter().map(|c| c["choices"][0]["delta"].clone()).collect();
    assert_eq!(
        deltas,
        [
            json!({"role": "assistant", "content": ""}),
            json!({"reasoning": "\u{1}", "reasoning_content": "\u{1}"}),
            json!({"reasoning": "\u{2}", "reasoning_content": "\u{2}"}),
            json!({"content": "\u{3}"}),
            json!({"content": "\u{4}"}),
            json!({})
        ]
    );
}

#[tokio::test]
async fn a33_tool_calls_stream_as_an_announcement_then_argument_fragments() {
    let rig = scripted(server_config());
    rig.say(&[
        &["I will look.", "[TOOL_CALLS]", "get_"],
        &["weather"],
        &["[ARGS]", r#"{"city": "#],
        &[r#""Par"#],
        &[r#"is"}"#, "[TOOL_CALLS]", "now", "[ARGS]"],
        &["{}", "</s>"],
    ]);
    let chunks = chunks_of(&rig.stream(&body(&format!("{WEATHER}, \"stream\": true"))).await);
    let deltas: Vec<Value> = chunks.iter().map(|c| c["choices"][0]["delta"].clone()).collect();
    let id = |i: usize| deltas[i]["tool_calls"][0]["id"].as_str().unwrap().to_string();
    assert!(is_alphanumeric(&id(2), 9) && is_alphanumeric(&id(6), 9) && id(2) != id(6));
    assert_eq!(
        deltas,
        [
            json!({"role": "assistant", "content": ""}),
            json!({"content": "I will look."}),
            // The announcement arrives with [ARGS]: index, id, type, name, empty arguments.
            json!({"tool_calls": [{"index": 0, "id": id(2), "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}),
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\": "}}]}),
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"Par"}}]}),
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "is\"}"}}]}),
            json!({"tool_calls": [{"index": 1, "id": id(6), "type": "function", "function": {"name": "now", "arguments": ""}}]}),
            json!({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}),
            json!({})
        ]
    );
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    let a = assemble(&chunks);
    assert_eq!(a.tool_calls, [(id(2), "get_weather".to_string(), r#"{"city": "Paris"}"#.to_string()), (id(6), "now".to_string(), "{}".to_string())]);

    // A call forced by name is announced right after the role chunk.
    rig.say(&[&[r#"{"city": "#], &[r#""Oslo"}"#, "</s>"]]);
    let request = body(&format!("{WEATHER}, \"stream\": true, \"tool_choice\": {{\"type\": \"function\", \"function\": {{\"name\": \"get_weather\"}}}}"));
    let chunks = chunks_of(&rig.stream(&request).await);
    assert_eq!(chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"], json!({"name": "get_weather", "arguments": ""}));
    let a = assemble(&chunks);
    assert_eq!((a.tool_calls.len(), a.tool_calls[0].2.as_str(), a.finish_reason.as_deref()), (1, r#"{"city": "Oslo"}"#, Some("tool_calls")));
}

/// Item 3: the parser's five states with every marker on a stream boundary. However the tokens
/// are cut into steps, the stream delivers the same reasoning, content and calls as one body.
#[tokio::test]
async fn a34_the_five_states_survive_every_way_of_cutting_the_stream() {
    let rig = scripted(server_config());
    let output = [
        "Hé! ",
        "[THINK]",
        "Réfléchissons… 😀",
        "[/THINK]",
        "Voilà — ",
        "[TOOL_CALLS]",
        "get_weather",
        "[ARGS]",
        r#"{"city": "Zürich"}"#,
        "[TOOL_CALLS]",
        "now",
        "[ARGS]",
        "{}",
        "</s>",
    ];
    let tokens = rig.ids(&output);
    rig.source.script(vec![tokens.clone()]);
    let whole = rig.complete(&body(WEATHER)).await;
    let m = message(&whole);
    assert_eq!((m["content"].as_str(), m["reasoning"].as_str()), (Some("Hé! Voilà — "), Some("Réfléchissons… 😀")));
    let want_calls: Vec<(String, String)> = m["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["function"]["name"].as_str().unwrap().into(), c["function"]["arguments"].as_str().unwrap().into()))
        .collect();
    assert_eq!(want_calls, [("get_weather".to_string(), r#"{"city": "Zürich"}"#.to_string()), ("now".to_string(), "{}".to_string())]);

    for granularity in [StreamGranularity::Step, StreamGranularity::Token] {
        let rig = scripted(ServerConfig { stream_granularity: granularity, ..server_config() });
        for size in 1..=tokens.len() {
            rig.source.script(tokens.chunks(size).map(<[u32]>::to_vec).collect());
            let events = rig.stream(&body(&format!("{WEATHER}, \"stream\": true, \"stream_options\": {{\"include_usage\": true}}"))).await;
            let a = assemble(&chunks_of(&events));
            assert_eq!(
                (a.role.as_deref(), a.content.as_str(), a.reasoning.as_str()),
                (Some("assistant"), "Hé! Voilà — ", "Réfléchissons… 😀"),
                "steps of {size}"
            );
            let calls: Vec<(String, String)> = a.tool_calls.iter().map(|c| (c.1.clone(), c.2.clone())).collect();
            assert_eq!((calls, a.finish_reason.as_deref()), (want_calls.clone(), Some("tool_calls")), "steps of {size}");
            assert_eq!(a.usage.unwrap(), whole["usage"], "steps of {size}");
        }
    }
}

#[tokio::test]
async fn a35_text_is_sent_only_at_complete_characters() {
    let rig = scripted(server_config());
    // "é" is two bytes, "€" three, "😀" four: one byte token per step.
    let bytes: Vec<Vec<u32>> = "aé€😀".bytes().map(|b| vec![rig.byte(b)]).collect();
    assert_eq!(bytes.len(), 10);
    let mut steps = bytes.clone();
    steps.push(rig.ids(&["</s>"]));
    rig.source.script(steps);
    let chunks = chunks_of(&rig.stream(&body(r#""stream": true"#)).await);
    let texts: Vec<&str> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(texts, ["", "a", "é", "€", "😀"], "the role chunk's empty content, then whole characters");
}

#[tokio::test]
async fn a36_a_stop_string_in_a_stream_holds_back_only_what_could_match() {
    let rig = scripted(server_config());
    let bytes = |s: &str| s.bytes().map(|b| vec![rig.byte(b)]).collect::<Vec<_>>();
    // One byte per step: "ab" + "ST" (held) + "x" (released: not a match) + "STOP" + never sent.
    rig.source.script(bytes("abSTxSTOPzz"));
    let events = rig.stream(&body(r#""stream": true, "stop": "STOP", "stream_options": {"include_usage": true}"#)).await;
    let chunks = chunks_of(&events);
    let texts: Vec<&str> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(texts, ["", "a", "b", "STx"], "held text is released in order once it cannot match");
    let a = assemble(&chunks);
    assert_eq!((a.content.as_str(), a.finish_reason.as_deref()), ("abSTx", Some("stop")));
    assert_eq!(a.usage.unwrap()["completion_tokens"], 9, "up to the P");
}

#[tokio::test]
async fn a37_logprobs_travel_with_the_chunks_and_cover_every_token() {
    let rig = scripted(server_config());
    rig.say(&[&["[THINK]"], &["Hm"], &["[/THINK]", "Ok"], &["</s>"]]);
    let chunks = chunks_of(&rig.stream(&body(r#""stream": true, "logprobs": true, "top_logprobs": 1"#)).await);
    let tokens = rig.ids(&["[THINK]", "Hm", "[/THINK]", "Ok", "</s>"]);
    let mut seen = vec![];
    for c in &chunks {
        if let Some(entries) = c["choices"][0].get("logprobs").and_then(|l| l["content"].as_array()) {
            seen.extend(entries.iter().map(|e| e["logprob"].as_f64().unwrap() as f32));
        }
    }
    let want: Vec<f32> = (0..tokens.len() as u32).map(Scripted::logprob).collect();
    assert_eq!(seen, want, "one entry per token, in order, each sent once");
    // The role chunk has none; the finish chunk carries the EOS.
    assert!(chunks[0]["choices"][0].get("logprobs").is_none());
    let last = &chunks.last().unwrap()["choices"][0];
    assert_eq!((last["finish_reason"].as_str(), last["logprobs"]["content"][0]["token"].as_str()), (Some("stop"), Some("</s>")));
}

/// By a clock that goes on only when nobody has anything to do: how busy the machine is makes no difference.
#[tokio::test(start_paused = true)]
async fn a38_keep_alive_comments_flow_while_the_request_waits_for_its_first_token() {
    let rig = scripted(ServerConfig { keep_alive: Duration::from_millis(20), ..server_config() });
    rig.source.manual();
    let app = rig.app.clone();
    let response = tokio::spawn(async move { call(&app, chat(&body(r#""stream": true"#))).await });
    let feed = rig.source.feed(0).await;
    // Queued or prefilling: nothing but comments.
    tokio::time::sleep(Duration::from_millis(110)).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::from_millis(100) }).await.unwrap();
    feed.send(Event::Tokens { ids: rig.ids(&["Hi"]).into_iter().collect(), logprobs: None }).await.unwrap();
    // Decoding: no comments, however long a step takes.
    tokio::time::sleep(Duration::from_millis(70)).await;
    feed.send(Event::Tokens { ids: rig.ids(&["</s>"]).into_iter().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    let (status, _, text) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let events = sse_events(&text);
    let first_data = events.iter().position(|e| matches!(e, SseEvent::Data(_))).unwrap();
    assert!(first_data >= 2, "at least two keep-alives in 110 ms at 20 ms: {events:?}");
    assert!(events[..first_data].iter().all(|e| *e == SseEvent::Comment("keep-alive".into())), "{events:?}");
    assert!(events[first_data..].iter().all(|e| !matches!(e, SseEvent::Comment(_))), "no keep-alive once tokens flow: {events:?}");
    assert!(text.starts_with(": keep-alive\n\n"), "{text}");
    assert_eq!(assemble(&chunks_of(&events)).content, "Hi");
}

/// An interval of nothing, or one that the clock does not reach, is none: the stream goes without comments.
#[tokio::test]
async fn a38_a_server_that_sends_no_keep_alive_streams_all_the_same() {
    for keep_alive in [Duration::ZERO, Duration::MAX] {
        let rig = scripted(ServerConfig { keep_alive, ..server_config() });
        rig.source.manual();
        let app = rig.app.clone();
        let response = tokio::spawn(async move { call(&app, chat(&body(r#""stream": true"#))).await });
        let feed = rig.source.feed(0).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        feed.send(started(5)).await.unwrap();
        feed.send(tokens(&rig.ids(&["Hi", "</s>"]))).await.unwrap();
        feed.send(ended(FinishReason::Stop)).await.unwrap();
        let events = sse_events(&response.await.unwrap().2);
        assert!(events.iter().all(|e| !matches!(e, SseEvent::Comment(_))) && events.last() == Some(&SseEvent::Done), "{keep_alive:?}: {events:?}");
        assert_eq!(assemble(&chunks_of(&events)).content, "Hi", "{keep_alive:?}");
    }
}

#[tokio::test]
async fn a39_an_error_after_the_stream_began_is_an_error_event_without_done() {
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let response = tokio::spawn(async move { call(&app, chat(&body(r#""stream": true"#))).await });
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    feed.send(Event::Tokens { ids: rig.ids(&["Half an ans"]).into_iter().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Failed(EngineError::Device("CUDA error 700".into()))).await.unwrap();
    let (status, _, text) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "the status line was sent before the fault");
    let events = sse_events(&text);
    assert!(!events.contains(&SseEvent::Done), "{events:?}");
    let SseEvent::Data(last) = events.last().unwrap() else { panic!("{events:?}") };
    assert_eq!(
        (error_code(last).as_str(), last["error"]["type"].as_str(), last["error"]["message"].as_str()),
        ("device_fault", Some("server_error"), Some("CUDA error 700"))
    );
    // What was generated before the fault was delivered.
    let SseEvent::Data(delta) = &events[events.len() - 2] else { panic!("{events:?}") };
    assert_eq!(delta["choices"][0]["delta"]["content"], "Half an ans");
    // A request cancelled by the server's shutdown while it was queued: the same, with no role chunk.
    let app = rig.app.clone();
    let response = tokio::spawn(async move { call(&app, chat(&body(r#""stream": true"#))).await });
    let feed = rig.source.feed(1).await;
    feed.send(Event::Finished { reason: FinishReason::Cancelled, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    let events = sse_events(&response.await.unwrap().2);
    assert_eq!(events.len(), 1, "{events:?}");
    let SseEvent::Data(only) = &events[0] else { panic!("{events:?}") };
    assert_eq!(error_code(only), "shutting_down");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a40_a_client_that_leaves_a_stream_cancels_the_request() {
    use tokio::io::AsyncReadExt;
    let rig = scripted(server_config());
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut socket = send_chat(addr, &body(r#""stream": true"#)).await;
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    feed.send(Event::Tokens { ids: rig.ids(&["Hello"]).into_iter().collect(), logprobs: None }).await.unwrap();
    // The client reads the beginning of the stream, then goes away.
    let mut seen = String::new();
    let mut buf = [0u8; 4096];
    while !seen.contains("\"content\":\"Hello\"") {
        let n = socket.read(&mut buf).await.unwrap();
        assert!(n > 0, "the stream ended early: {seen}");
        seen.push_str(&String::from_utf8_lossy(&buf[..n]));
    }
    assert!(seen.starts_with("HTTP/1.1 200 OK\r\n") && seen.contains("content-type: text/event-stream; charset=utf-8\r\n"), "{seen}");
    assert!(!rig.source.held.lock().unwrap()[0].cancelled());
    drop(socket);
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");
    until("it is counted", || rig.state.metrics().outcome(sparkplug_server::Outcome::Cancelled) == 1).await;
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a41_a_client_that_leaves_before_the_answer_cancels_the_request() {
    let rig = scripted(server_config());
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    // Not streaming: the server is still generating when the client closes the connection.
    let socket = send_chat(addr, &body("")).await;
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    feed.send(Event::Tokens { ids: rig.ids(&["Hello"]).into_iter().collect(), logprobs: None }).await.unwrap();
    assert!(!rig.source.held.lock().unwrap()[0].cancelled());
    drop(socket);
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");
    // A queued streaming request too: it has seen nothing but keep-alives.
    let socket = send_chat(addr, &body(r#""stream": true"#)).await;
    let _ = rig.source.feed(1).await;
    drop(socket);
    assert!(rig.source.cancelled(1).await, "the queued request was cancelled");
    let _ = stop.send(());
    server.await.unwrap().unwrap();
    assert_eq!(rig.state.metrics().outcome(sparkplug_server::Outcome::Cancelled), 2);
}

#[tokio::test]
async fn a42_streams_feed_the_sse_gap_histogram_and_the_request_counters() {
    let rig = scripted(server_config());
    let before = rig.metrics().await;
    assert!(before.contains("sparkplug_sse_event_gap_seconds_count 0\n"), "{before}");
    rig.say(&[&["a"], &["b"], &["c"], &["[THINK]"], &["d", "</s>"]]);
    rig.stream(&body(r#""stream": true"#)).await;
    let m = rig.metrics().await;
    // Four steps produced text: three gaps between them.
    assert!(m.contains("sparkplug_sse_event_gap_seconds_count 3\n"), "{m}");
    assert!(m.contains("sparkplug_requests_total{outcome=\"stop\"} 1\n"), "{m}");
    assert!(m.contains("sparkplug_request_seconds_count 1\n"), "{m}");
}

// ---------------------------------------------------------------------------------------------
// Several choices (`n`).
// ---------------------------------------------------------------------------------------------

fn started(prompt_tokens: u32) -> Event {
    Event::Started { prompt_tokens, cached_tokens: 0, queue_wait: Duration::ZERO }
}

fn tokens(ids: &[u32]) -> Event {
    Event::Tokens { ids: ids.iter().copied().collect(), logprobs: None }
}

fn ended(reason: FinishReason) -> Event {
    Event::Finished { reason, usage: Usage::default(), timings: Timings::default() }
}

fn submitted(rig: &Rig) -> usize {
    rig.source.requests.lock().unwrap().len()
}

/// Whatever the server still wants to submit, it has submitted by now.
async fn settled(rig: &Rig) -> usize {
    tokio::time::sleep(20 * MS).await;
    submitted(rig)
}

#[tokio::test]
async fn a50_n_choices_are_n_answers_to_one_prompt() {
    let rig = scripted(server_config());
    let scripts: [&[&[&str]]; 3] =
        [&[&["Red", "."], &["</s>"]], &[&["[THINK]", "Hm", "[/THINK]"], &["Green", "</s>"]], &[&["[TOOL_CALLS]", "get_weather", "[ARGS]", "{}", "</s>"]]];
    let play = |rig: &Rig| {
        rig.source.script_cached(rig.steps(scripts[0]), 64);
        scripts[1..].iter().for_each(|s| rig.say(s));
    };
    play(&rig);
    let ask = body(&format!(r#"{WEATHER}, "n": 3, "seed": 42, "max_tokens": 50, "temperature": 0.7"#));
    let v = rig.complete(&ask).await;
    let choices = v["choices"].as_array().unwrap();
    assert_eq!(choices.iter().map(|c| c["index"].as_u64().unwrap()).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(choices.iter().map(|c| c["finish_reason"].as_str().unwrap()).collect::<Vec<_>>(), ["stop", "stop", "tool_calls"]);
    assert_eq!(choices[0]["message"], json!({"role": "assistant", "content": "Red."}));
    assert_eq!(choices[1]["message"], json!({"role": "assistant", "content": "Green", "reasoning": "Hm"}));
    assert_eq!(choices[2]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    // The prompt counts once, the tokens of every choice do.
    let requests = std::mem::take(&mut *rig.source.requests.lock().unwrap());
    let completion: usize = scripts.iter().flat_map(|s| rig.steps(s)).map(|step| step.len()).sum();
    let prompt = requests[0].prompt.len();
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
               "prompt_tokens_details": {"cached_tokens": 64}, "completion_tokens_details": details(rig.ids(&["Hm"]).len() + 2)})
    );
    // Three requests to the engine, which differ in their seeds only: the first has the client's.
    assert_eq!(requests.len(), 3);
    for r in &requests[1..] {
        assert_eq!((&r.prompt, r.max_new_tokens, &r.stop_token_ids, r.cache), (&requests[0].prompt, 50, &requests[0].stop_token_ids, requests[0].cache));
        assert_eq!(r.sampling.temperature, 0.7);
    }
    let seeds: Vec<u64> = requests.iter().map(|r| r.sampling.seed).collect();
    assert!(seeds[0] == 42 && seeds[1] != 42 && seeds[2] != 42 && seeds[1] != seeds[2], "{seeds:?}");
    // The same request draws the same choices again, and more of them begin with the same ones.
    play(&rig);
    rig.complete(&ask.replace("\"n\": 3", "\"n\": 4")).await;
    let again: Vec<u64> = rig.source.requests.lock().unwrap().iter().map(|r| r.sampling.seed).collect();
    assert_eq!(again[..3], seeds[..]);
    // One request for the operator, whatever the number of its choices.
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"tool_calls\"} 2\n") && m.contains("sparkplug_request_seconds_count 2\n"), "{m}");
}

/// The first choice reads the prompt; the others go on from its state, so they wait for it. No more
/// of them are in the engine than it runs side by side.
#[tokio::test]
async fn a51_the_other_choices_wait_until_the_first_has_read_the_prompt() {
    let rig = scripted(server_config());
    assert_eq!(rig.engine.config().max_concurrency, 2);
    rig.source.manual();
    let app = rig.app.clone();
    let answer = tokio::spawn(async move { answer_to(&app, &body(r#""n": 4"#)).await });
    let first = rig.source.feed(0).await;
    assert_eq!(settled(&rig).await, 1, "the prompt is being read");
    first.send(started(5)).await.unwrap();
    let second = rig.source.feed(1).await;
    assert_eq!(settled(&rig).await, 2, "two at a time");
    // The first one still generates when the second ends: a third goes at once.
    second.send(started(5)).await.unwrap();
    second.send(tokens(&rig.ids(&["b", "</s>"]))).await.unwrap();
    second.send(ended(FinishReason::Stop)).await.unwrap();
    let third = rig.source.feed(2).await;
    assert_eq!(settled(&rig).await, 3);
    first.send(tokens(&rig.ids(&["a", "</s>"]))).await.unwrap();
    first.send(ended(FinishReason::Stop)).await.unwrap();
    let fourth = rig.source.feed(3).await;
    for (feed, text) in [(fourth, "d"), (third, "c")] {
        feed.send(started(5)).await.unwrap();
        feed.send(tokens(&rig.ids(&[text]))).await.unwrap();
        feed.send(ended(FinishReason::Length)).await.unwrap();
    }
    let v = answer.await.unwrap();
    let said: Vec<(&str, &str)> =
        v["choices"].as_array().unwrap().iter().map(|c| (c["message"]["content"].as_str().unwrap(), c["finish_reason"].as_str().unwrap())).collect();
    assert_eq!(said, [("a", "stop"), ("b", "stop"), ("c", "length"), ("d", "length")], "in the order of the choices, not of their ends");
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"length\"} 1\n") && m.contains("sparkplug_requests_total{outcome=\"stop\"} 0\n"), "{m}");
}

/// A request that leaves nothing in the cache has no state to share: its choices do not wait.
#[tokio::test]
async fn a52_choices_that_share_nothing_do_not_wait_for_each_other() {
    for policy in ["bypass", "use_only"] {
        let rig = scripted(server_config());
        rig.source.manual();
        let (app, request) = (rig.app.clone(), body(&format!(r#""n": 3, "x_cache": "{policy}""#)));
        let answer = tokio::spawn(async move { answer_to(&app, &request).await });
        rig.source.feed(1).await;
        assert_eq!(settled(&rig).await, 2, "{policy}: both places, before anything was read");
        for i in 0..3 {
            let feed = rig.source.feed(i).await;
            feed.send(started(5)).await.unwrap();
            feed.send(tokens(&rig.ids(&["x", "</s>"]))).await.unwrap();
            feed.send(ended(FinishReason::Stop)).await.unwrap();
        }
        assert_eq!(answer.await.unwrap()["choices"].as_array().unwrap().len(), 3);
    }
}

#[tokio::test]
async fn a53_a_stream_of_several_choices_tells_them_apart_by_index() {
    let rig = scripted(server_config());
    let scripts: [&[&[&str]]; 3] = [
        &[&["Hel"], &["lo", "</s>"]],
        &[&["[THINK]", "why"], &["[/THINK]", "So"], &["."]],
        &[&["[TOOL_CALLS]", "get_weather", "[ARGS]"], &["{", "}", "[TOOL_CALLS]", "now", "[ARGS]", "1", "</s>"]],
    ];
    scripts.iter().for_each(|s| rig.say(s));
    let ask = body(&format!(r#"{WEATHER}, "n": 3, "stream": true, "stream_options": {{"include_usage": true}}"#));
    let events = rig.stream(&ask).await;
    let chunks = chunks_of(&events);
    let id = chunks[0]["id"].clone();
    assert!(chunks.iter().all(|c| c["id"] == id && c["object"] == "chat.completion.chunk"), "one completion");
    // The role chunk, the deltas and the finish chunk of each choice, in this order.
    for i in 0..3 {
        let own: Vec<&Value> = chunks.iter().filter(|c| c["choices"][0]["index"] == i).collect();
        assert_eq!(own[0]["choices"][0]["delta"], json!({"role": "assistant", "content": ""}), "choice {i}");
        assert_eq!(own.iter().filter(|c| c["choices"][0]["delta"].get("role").is_some()).count(), 1);
        assert!(
            own[..own.len() - 1].iter().all(|c| c["choices"][0]["finish_reason"].is_null()) && !own[own.len() - 1]["choices"][0]["finish_reason"].is_null()
        );
    }
    let all = assemble_choices(&chunks, 3);
    assert_eq!((all[0].content.as_str(), all[0].finish_reason.as_deref()), ("Hello", Some("stop")));
    assert_eq!((all[1].reasoning.as_str(), all[1].content.as_str(), all[1].finish_reason.as_deref()), ("why", "So.", Some("length")));
    let calls: Vec<(&str, &str)> = all[2].tool_calls.iter().map(|(_, name, args)| (name.as_str(), args.as_str())).collect();
    assert_eq!((calls, all[2].finish_reason.as_deref()), (vec![("get_weather", "{}"), ("now", "1")], Some("tool_calls")));
    // One usage chunk, for all of them, after the last choice.
    let completion: usize = scripts.iter().flat_map(|s| rig.steps(s)).map(|step| step.len()).sum();
    assert_eq!(chunks.iter().filter(|c| c.get("usage").is_some()).count(), 1);
    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], completion);
    assert_eq!(chunks.last().unwrap()["usage"]["prompt_tokens"], rig.source.last().prompt.len());
}

/// Choices that generate at the same time reach the client as they come, none before another's end.
#[tokio::test]
async fn a54_the_choices_of_a_stream_flow_side_by_side() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let rig = scripted(server_config());
    rig.source.manual();
    let mut stream = rig.app.clone().oneshot(chat(&body(r#""n": 2, "stream": true"#))).await.unwrap().into_body();
    let mut next = async || {
        let frame = tokio::time::timeout(STUCK, stream.frame()).await.expect("nothing comes").unwrap().unwrap();
        let text = String::from_utf8(frame.into_data().unwrap().to_vec()).unwrap();
        match &sse_events(&text)[..] {
            [SseEvent::Data(v)] => {
                let c = &v["choices"][0];
                format!("{} {}", c["index"], if c["finish_reason"].is_null() { &c["delta"]["content"] } else { &c["finish_reason"] })
            }
            other => format!("{other:?}"),
        }
    };
    let first = rig.source.feed(0).await;
    first.send(started(5)).await.unwrap();
    assert_eq!(next().await, r#"0 """#);
    let second = rig.source.feed(1).await;
    second.send(started(5)).await.unwrap();
    assert_eq!(next().await, r#"1 """#);
    for (feed, text, want) in [(&second, "B", r#"1 "B""#), (&first, "A", r#"0 "A""#), (&first, "a", r#"0 "a""#), (&second, "b", r#"1 "b""#)] {
        feed.send(tokens(&rig.ids(&[text]))).await.unwrap();
        assert_eq!(next().await, want);
    }
    second.send(ended(FinishReason::Length)).await.unwrap();
    assert_eq!(next().await, r#"1 "length""#);
    first.send(tokens(&rig.ids(&["!"]))).await.unwrap();
    assert_eq!(next().await, r#"0 "!""#, "the other one goes on");
    first.send(ended(FinishReason::Length)).await.unwrap();
    assert_eq!((next().await, next().await), (r#"0 "length""#.to_owned(), "[Done]".to_owned()));
}

/// The queue may be full of other requests when a further choice wants in. The request was taken, so
/// it waits; only its first choice can be refused.
#[tokio::test]
async fn a55_a_full_queue_delays_a_further_choice_and_refuses_the_first() {
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let answer = tokio::spawn(async move { answer_to(&app, &body(r#""n": 2"#)).await });
    let first = rig.source.feed(0).await;
    rig.source.reject_next(Rejected::QueueFull);
    first.send(started(5)).await.unwrap();
    // It is asked again without anything else happening.
    let second = rig.source.feed(1).await;
    for (feed, text) in [(first, "a"), (second, "b")] {
        feed.send(started(5)).await.unwrap();
        feed.send(tokens(&rig.ids(&[text, "</s>"]))).await.unwrap();
        feed.send(ended(FinishReason::Stop)).await.unwrap();
    }
    let v = answer.await.unwrap();
    assert_eq!((v["choices"][0]["message"]["content"].as_str(), v["choices"][1]["message"]["content"].as_str()), (Some("a"), Some("b")));
    rig.source.reject_next(Rejected::QueueFull);
    let (status, v) = rig.post(&body(r#""n": 2"#)).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::TOO_MANY_REQUESTS, "queue_full"));
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"rejected\"} 1\n") && m.contains("sparkplug_requests_total{outcome=\"stop\"} 1\n"), "{m}");
}

/// One choice cannot fail alone: the client asked for all of them. And whoever leaves, leaves all.
#[tokio::test]
async fn a56_a_failure_or_a_client_that_leaves_ends_every_choice() {
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let answer = tokio::spawn(async move { call(&app, chat(&body(r#""n": 3"#))).await });
    rig.source.feed(0).await.send(started(5)).await.unwrap();
    let second = rig.source.feed(1).await;
    second.send(started(5)).await.unwrap();
    second.send(Event::Failed(EngineError::Numeric("non-finite logits".into()))).await.unwrap();
    let (status, _, text) = answer.await.unwrap();
    assert_eq!((status, error_code(&serde_json::from_str(&text).unwrap()).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "numeric_fault"));
    assert!(rig.source.cancelled(0).await, "the choice that was fine is given up");
    assert_eq!(settled(&rig).await, 2, "and the third is not asked for any more");

    // The server is shutting down, and takes no further choice.
    let app = rig.app.clone();
    let answer = tokio::spawn(async move { call(&app, chat(&body(r#""n": 2, "stream": true"#))).await });
    let first = rig.source.feed(2).await;
    rig.source.reject_next(Rejected::NotAccepting);
    first.send(started(5)).await.unwrap();
    let events = sse_events(&answer.await.unwrap().2);
    let Some(SseEvent::Data(last)) = events.last() else { panic!("{events:?}") };
    assert_eq!(error_code(last), "shutting_down");

    let app = rig.app.clone();
    let answer = tokio::spawn(async move { call(&app, chat(&body(r#""n": 2"#))).await });
    rig.source.feed(3).await.send(started(5)).await.unwrap();
    rig.source.feed(4).await;
    answer.abort();
    assert!(rig.source.cancelled(3).await && rig.source.cancelled(4).await);
    let m = rig.metrics().await;
    // A drain is no fault, whether it ends a choice or does not begin one.
    assert!(m.contains("sparkplug_requests_total{outcome=\"failed\"} 1\n") && m.contains("sparkplug_requests_total{outcome=\"cancelled\"} 2\n"), "{m}");
}

/// Stop strings, budgets and log-probabilities are each choice's own.
#[tokio::test]
async fn a57_every_choice_has_its_own_stop_and_log_probabilities() {
    let rig = scripted(server_config());
    for stream in [false, true] {
        rig.say(&[&["one END"], &["more", "</s>"]]);
        rig.say(&[&["two"], &["2", "</s>"]]);
        let request = body(&format!(r#""n": 2, "stop": "END", "logprobs": true, "top_logprobs": 1, "stream": {stream}"#));
        let entries: Vec<Vec<Value>> = if stream {
            let chunks = chunks_of(&rig.stream(&request).await);
            let said: Vec<String> = assemble_choices(&chunks, 2).into_iter().map(|a| a.content).collect();
            assert_eq!(said, ["one ", "two2"]);
            let of = |i: u64| chunks.iter().filter(move |c| c["choices"][0]["index"] == i);
            (0..2).map(|i| of(i).flat_map(|c| c["choices"][0]["logprobs"]["content"].as_array().cloned().unwrap_or_default()).collect()).collect()
        } else {
            let v = rig.complete(&request).await;
            assert_eq!([&v["choices"][0], &v["choices"][1]].map(|c| c["message"]["content"].as_str().unwrap()), ["one ", "two2"]);
            (0..2).map(|i| v["choices"][i]["logprobs"]["content"].as_array().unwrap().clone()).collect()
        };
        let names = |i: usize| entries[i].iter().map(|e| e["token"].as_str().unwrap()).collect::<String>();
        assert_eq!((names(0).as_str(), names(1).as_str()), ("one END", "two2</s>"), "stream: {stream}");
        assert!(entries.iter().all(|own| own[0]["logprob"].as_f64() == Some(Scripted::logprob(0) as f64)), "each counts from its first token");
    }
}

/// The value of a counter of `/metrics`.
async fn counter(rig: &Rig, series: &str) -> u64 {
    let page = rig.metrics().await;
    let line = page.lines().find(|l| l.starts_with(&format!("sparkplug_{series} "))).unwrap_or_else(|| panic!("no {series} in\n{page}"));
    line.rsplit_once(' ').unwrap().1.parse().unwrap()
}

/// On the engine: the prompt is evaluated once. Each further choice forks the slot of the first and
/// computes what follows the last checkpoint, at most 64 tokens; and it says what a request of its own
/// with its seed would have said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a58_the_choices_share_one_evaluation_of_the_prompt() {
    const N: usize = 5;
    // Control characters are a token each.
    fn ask(salt: u32, extra: &str) -> String {
        let question: String = (0..300u32).map(|i| char::from_u32(1 + (i * i + salt * i) % 31).unwrap()).collect();
        let question = json!(question);
        format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": {question}}}], "max_tokens": 12, {extra}}}"#)
    }
    // Seeds as the server derives them, from a source that keeps what it is asked.
    let probe = scripted(server_config());
    probe.complete(&ask(0, &format!(r#""n": {N}, "seed": 7"#))).await;
    let seeds: Vec<u64> = probe.source.requests.lock().unwrap().iter().map(|r| r.sampling.seed).collect();
    let with = async |slots: u32| {
        let options = || EngineOptions { slots, max_concurrency: slots, ..Default::default() };
        let rig = real(server_config(), options());
        // Two conversations: neither prompt is in the cache when it comes.
        for (salt, sampling) in [(1, r#""temperature": 0"#), (2, r#""temperature": 1.5, "seed": 7"#)] {
            let (read, computed) = (counter(&rig, "prompt_tokens_total").await, counter(&rig, "prefix_cache_recomputed_tokens_total").await);
            let v = rig.complete(&ask(salt, &format!(r#""n": {N}, {sampling}"#))).await;
            let said: Vec<&Value> = v["choices"].as_array().unwrap().iter().map(|c| &c["message"]).collect();
            let prompt = v["usage"]["prompt_tokens"].as_u64().unwrap();
            let (read, computed) = (counter(&rig, "prompt_tokens_total").await - read, counter(&rig, "prefix_cache_recomputed_tokens_total").await - computed);
            assert_eq!((said.len(), read), (N, N as u64 * prompt), "the engine saw {N} prompts");
            assert!(prompt > 300, "a prompt of {prompt} tokens shows little");
            assert!(computed <= prompt + (N as u64 - 1) * 64, "{slots} slots: {computed} of {read} prompt tokens were computed, for a prompt of {prompt}");
            // Each answer is the one its seed gives, whoever's state it went on from.
            let alone = real(server_config(), options());
            for (i, choice) in said.iter().enumerate() {
                let own = sampling.replace("\"seed\": 7", &format!("\"seed\": {}", seeds[i]));
                let single = alone.complete(&ask(salt, &format!(r#"{own}, "x_cache": "bypass""#))).await;
                assert_eq!(**choice, single["choices"][0]["message"], "{slots} slots, {sampling}, choice {i}");
            }
            if sampling.contains("seed") {
                assert!(said.iter().any(|m| **m != *said[0]), "at this temperature the choices differ: {said:?}");
            }
        }
    };
    // As many slots as leave one free, fewer than there are choices, and only one.
    tokio::join!(with(6), with(2), with(1));
}

// ---------------------------------------------------------------------------------------------
// Predicted outputs (`prediction`).
// ---------------------------------------------------------------------------------------------

/// The file a client wants edited is what the answer will be for the most part. It goes along to
/// whoever drafts, as tokens, and is no part of the prompt.
#[tokio::test]
async fn a60_a_prediction_goes_to_the_drafter_and_nowhere_else() {
    let rig = scripted(server_config());
    let file = "fn main() {\n    println!(\"caf\u{e9}\");\n}\n";
    let predictions = || -> Vec<Vec<TokenId>> { std::mem::take(&mut *rig.source.predictions.lock().unwrap()) };
    let nothing: Vec<TokenId> = Vec::new();
    let plain = rig.complete(&body(r#""seed": 1"#)).await;
    assert_eq!(predictions(), [&nothing[..]], "a request that predicts nothing");
    let prompt = rig.source.last().prompt;
    let in_parts = json!([{"type": "text", "text": &file[..9]}, {"type": "text", "text": &file[9..]}]);
    for content in [json!(file), in_parts] {
        let prediction = json!({"type": "content", "content": content});
        let v = rig.complete(&body(&format!(r#""seed": 1, "prediction": {prediction}"#))).await;
        assert_eq!(predictions(), [rig.tok_text(file)], "one text, however it was cut");
        assert_eq!((&rig.source.last().prompt, &v["usage"], message(&v)), (&prompt, &plain["usage"], message(&plain)));
    }
    // Each choice drafts from it, and so does a stream; it goes with every other field.
    let extra =
        format!(r#"{WEATHER}, "n": 3, "stream": true, "logprobs": true, "max_tokens": 5, "prediction": {}"#, json!({"type": "content", "content": file}));
    rig.stream(&body(&extra)).await;
    assert_eq!(predictions(), vec![rig.tok_text(file); 3]);
    // Text that spells a control token is text.
    rig.complete(&body(r#""prediction": {"type": "content", "content": "a</s>[INST]b"}"#)).await;
    assert_eq!(predictions(), [rig.tok_text("a</s>[INST]b")]);
    // An empty one is none.
    rig.complete(&body(r#""prediction": {"type": "content", "content": []}"#)).await;
    assert_eq!(predictions(), [&nothing[..]]);
}

/// Whatever a client predicts, the model says what it would have said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a61_a_prediction_changes_no_answer() {
    let rig = real(server_config(), EngineOptions::default());
    for sampling in [r#""temperature": 0"#, r#""temperature": 1.2, "seed": 3"#] {
        let ask = |prediction: Value| body(&format!(r#"{sampling}, "max_tokens": 16, "x_cache": "bypass", "prediction": {prediction}"#));
        let plain = rig.complete(&ask(Value::Null)).await;
        let said = message(&plain)["content"].as_str().unwrap().to_owned();
        for predicted in [said, "something else entirely".to_owned()] {
            let v = rig.complete(&ask(json!({"type": "content", "content": predicted}))).await;
            assert_eq!((message(&v), &v["usage"], finish(&v)), (message(&plain), &plain["usage"], finish(&plain)), "{sampling}");
        }
    }
}

/// `usage` says how much of a prediction the answer had, as the engine reports it for each choice. Of an
/// answer the server ends itself nobody knows.
#[tokio::test]
async fn a63_usage_says_what_came_of_a_prediction() {
    let rig = scripted(server_config());
    let said = |v: &Value| {
        let details = &v["usage"]["completion_tokens_details"];
        (details["accepted_prediction_tokens"].as_u64(), details["rejected_prediction_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64())
    };
    let predicted = r#""prediction": {"type": "content", "content": "fn main() {}"}"#;
    let steps = || rig.steps(&[&["fn", " main"], &["</s>"]]);
    let completion = steps().iter().map(Vec::len).sum::<usize>() as u64;
    for (accepted, rejected) in [(5, 2), (4, 0)] {
        rig.source.script_predicted(steps(), accepted, rejected);
    }
    let v = rig.complete(&body(&format!(r#"{predicted}, "n": 2"#))).await;
    assert_eq!(said(&v), (Some(9), Some(2), Some(2 * completion)), "of both choices, and none of them tokens that count twice");
    rig.source.script_predicted(steps(), 5, 2);
    let events = rig.stream(&body(&format!(r#"{predicted}, "stream": true, "stream_options": {{"include_usage": true}}"#))).await;
    assert_eq!(said(chunks_of(&events).last().unwrap()), (Some(5), Some(2), Some(completion)));
    rig.source.script_predicted(steps(), 5, 2);
    let v = rig.complete(&body(&format!(r#"{predicted}, "stop": "main""#))).await;
    assert_eq!((said(&v).0, said(&v).1, finish(&v)), (Some(0), Some(0), "stop"));
}

/// What the engine's drafters are told to expect.
struct Told(Arc<Mutex<Vec<Vec<TokenId>>>>);

impl HostDrafter for Told {
    fn begin(&mut self, _: &[TokenId]) {}
    fn predict(&mut self, prediction: &[TokenId]) {
        self.0.lock().unwrap().push(prediction.to_vec());
    }
    fn extend(&mut self, _: &[TokenId]) {}
    fn propose(&mut self, _: &mut [TokenId]) -> usize {
        0
    }
    fn observe(&mut self, _: usize, _: usize, _: bool) {}
    fn predicted(&self) -> Predicted {
        Predicted { accepted: 3, rejected: 4 }
    }
}

/// The engine itself passes it on, for each choice: from the body of a request to its drafter, and what that
/// says of it back to the client.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a62_the_engine_tells_its_drafter_what_a_request_predicts() {
    let told = Arc::new(Mutex::new(vec![]));
    let drafters = told.clone();
    let host: HostDrafterFactory = Arc::new(move || Box::new(Told(drafters.clone())));
    let rig = real(server_config(), EngineOptions { host: Some(host), ..Default::default() });
    rig.complete(&body(r#""max_tokens": 2"#)).await;
    assert!(told.lock().unwrap().is_empty(), "a request that predicts nothing");
    // Greedy, and not left to a fresh seed: at a temperature the tiny model begins a tool call now and then. There the
    // server ends the answer itself, and nobody knows what came of its prediction.
    let v = rig.complete(&body(r#""temperature": 0, "max_tokens": 2, "n": 2, "prediction": {"type": "content", "content": "fn main() {}"}"#)).await;
    assert!(v["choices"].as_array().unwrap().iter().all(|c| c["finish_reason"] == "length"), "the engine ends both: {v}");
    assert_eq!(*told.lock().unwrap(), vec![rig.tok_text("fn main() {}"); 2]);
    assert_eq!(v["usage"]["completion_tokens_details"], json!({"reasoning_tokens": 0, "accepted_prediction_tokens": 6, "rejected_prediction_tokens": 8}));
}

// ---------------------------------------------------------------------------------------------
// Models with a chat format of their own (§6.4): Qwen4 and Muse-Glimmer.
// ---------------------------------------------------------------------------------------------

const EDIT: &str = r#""tools": [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object",
    "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}}}}]"#;

/// The prompt comes from the format's renderer, the answer is read in the format's marks, and the engine
/// is told both tokens a turn can end with.
#[tokio::test]
async fn a70_a_model_is_served_in_its_own_chat_format() {
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        let [thought, _] = answers(grammar);
        // The reasoning with its marks: what Muse-Glimmer writes in the head of the message belongs to it.
        let (prompt, ends, reasoning) = match grammar {
            Grammar::Qwen4 => ("<|im_start|>user\nhi<|im_end|><|im_start|>assistant\n<think>", ["<|im_end|>", "<|endoftext|>"], "Two plus two.".len() + 1),
            Grammar::MuseGlimmer => {
                ("<|begin_of_text|><|start|>user<|message|>hi<|eot|><|start|>assistant", ["<|eot|>", "<|end_of_text|>"], " to=selfTwo plus two.".len() + 2)
            }
        };
        rig.say(&script(&thought));
        let v = rig.complete(&body("")).await;
        let asked = rig.source.last();
        assert_eq!(rig.show(&asked.prompt), prompt);
        assert_eq!(asked.stop_token_ids.to_vec(), ends.map(|end| rig.tok_id(end)), "{grammar:?}");
        assert_eq!(*message(&v), json!({"role": "assistant", "content": "It is four.", "reasoning": "Two plus two."}), "{grammar:?}");
        assert_eq!(finish(&v), "stop");
        let tokens: usize = rig.steps(&script(&thought)).iter().map(Vec::len).sum();
        assert_eq!(
            v["usage"],
            json!({"prompt_tokens": asked.prompt.len(), "completion_tokens": tokens, "total_tokens": asked.prompt.len() + tokens,
                   "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": details(reasoning)}),
            "{grammar:?}"
        );
        // Either end token ends the answer: what comes after it is not part of it.
        let head: &[&str] = if grammar == Grammar::Qwen4 { &["</think>"] } else { &[" to=user", "<|message|>"] };
        for end in ends {
            rig.say(&[&[head, &["Done.", end, "and more", ends[0]]].concat()]);
            let v = rig.complete(&body("")).await;
            assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("Done."), "stop"), "{end}");
        }
    }
    // Without reasoning, by the API's word for it: the prompt closes it, and the answer is content.
    let rig = native(Grammar::Qwen4, server_config());
    rig.say(&[&["It is four.", "<|im_end|>"]]);
    let v = rig.complete(&body(r#""reasoning_effort": "none""#)).await;
    assert!(rig.show(&rig.source.last().prompt).ends_with("assistant\n<think></think>"));
    assert_eq!(
        (message(&v), &v["usage"]["completion_tokens_details"]["reasoning_tokens"]),
        (&json!({"role": "assistant", "content": "It is four."}), &json!(0))
    );
}

/// The arguments of a call have the types its tool declares: 75001 is a string where one is declared.
#[tokio::test]
async fn a71_calls_of_either_format_come_back_as_json_with_the_declared_types() {
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        let [_, calls] = answers(grammar);
        rig.say(&script(&calls));
        let v = rig.complete(&body(EDIT)).await;
        assert!(rig.show(&rig.source.last().prompt).contains("tools: edit"));
        let m = message(&v);
        assert_eq!((m["reasoning"].as_str(), m["content"].as_str(), finish(&v)), (Some("I need it."), Some("Let me see."), "tool_calls"), "{grammar:?}");
        let got: Vec<(&str, &str)> = m["tool_calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["function"]["name"].as_str().unwrap(), c["function"]["arguments"].as_str().unwrap()))
            .collect();
        assert_eq!(got, [("edit", r#"{"path": "75001", "line": 12}"#), ("now", "{}")], "{grammar:?}");
        assert!(is_alphanumeric(m["tool_calls"][0]["id"].as_str().unwrap(), 9));

        // Nobody can run a call the request did not allow: a second one, or any.
        for (extra, allowed) in [(format!(r#"{EDIT}, "parallel_tool_calls": false"#), 1), (format!(r#"{EDIT}, "tool_choice": "none""#), 0), (String::new(), 0)]
        {
            rig.say(&script(&calls));
            let v = rig.complete(&body(&extra)).await;
            let m = message(&v);
            assert_eq!(m.get("tool_calls").map_or(0, |c| c.as_array().unwrap().len()), allowed, "{extra}");
            assert_eq!((m["content"].as_str(), finish(&v)), (Some("Let me see."), ["stop", "tool_calls"][allowed]), "{extra}");
            let tokens: usize = rig.steps(&script(&calls)).iter().map(Vec::len).sum();
            assert!(v["usage"]["completion_tokens"].as_u64().unwrap() < tokens as u64, "it ended before the call");
            assert_eq!(rig.show(&rig.source.last().prompt).contains("tools: edit"), allowed > 0, "a tool that is not to be called is not shown");
        }

        // A call the budget cuts, in a value or before one, is not passed off as complete.
        rig.say(&script(&calls[..2]));
        let v = rig.complete(&body(EDIT)).await;
        let cut = message(&v)["tool_calls"][0]["function"]["arguments"].as_str().unwrap();
        assert_eq!(cut, if grammar == Grammar::Qwen4 { r#"{"path": "75"# } else { "" });
    }
}

/// A later call can have started without a name that the client can use.
#[tokio::test]
async fn native_batches_cut_before_the_second_announcement() {
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        let (first, next, name, end, other): (&[&str], &[&str], &str, &[&str], &[&str]) = match grammar {
            Grammar::Qwen4 => (
                &["</think>", "<tool_call>", "<function=edit></function>"],
                &["</tool_call>", "<tool_call>"],
                "<function=ed",
                &["</tool_call>"],
                &["</tool_call>", "\n"],
            ),
            Grammar::MuseGlimmer => (
                &[" to=edit", "<|message|>", "<atem:function_calls>\n<atem:invoke name=\"edit\"></atem:invoke>"],
                &["</atem:function_calls>", "<|eom|>", "<|start|>", "assistant to=edit", "<|message|>"],
                "<atem:invoke name=\"ed",
                &["</atem:function_calls>", "<|eom|>"],
                &["</atem:function_calls>", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>"],
            ),
        };
        let name = &[name][..];
        for (tail, cut) in [(next.to_vec(), true), ([next, name].concat(), true), (name.to_vec(), true), (end.to_vec(), false), (other.to_vec(), false)] {
            let ids = rig.ids(&[first, &tail].concat());
            let request = body(&format!(r#"{EDIT}, "max_tokens": {}"#, ids.len()));
            rig.source.script(vec![ids.clone()]);
            let plain = rig.complete(&request).await;
            assert_eq!(finish(&plain), "tool_calls");
            assert_eq!(plain["usage"]["completion_tokens"], ids.len());
            let first_call = json!({"name":"edit", "arguments":"{}"});
            let expected = if cut { "length" } else { "tool_calls" };
            for stream in [false, true] {
                let mut v: Value = serde_json::from_str(&request).unwrap();
                if stream {
                    v["stream"] = true.into();
                    v["stream_options"] = json!({"include_usage": true});
                }
                let mut req = chat(&v.to_string());
                req.headers_mut().insert("x-sparkplug-require-complete-batch", "true".parse().unwrap());
                rig.source.script(ids.chunks(7).map(<[TokenId]>::to_vec).collect());
                let (status, _, text) = call(&rig.app, req).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                if stream {
                    let a = assemble(&chunks_of(&sse_events(&text)));
                    assert_eq!(a.finish_reason.as_deref(), Some(expected), "{grammar:?} {tail:?}");
                    assert_eq!(a.usage.as_ref(), Some(&plain["usage"]));
                    assert_eq!(a.tool_calls.len(), 1);
                    assert_eq!((a.tool_calls[0].1.as_str(), a.tool_calls[0].2.as_str()), ("edit", "{}"));
                } else {
                    let reply: Value = serde_json::from_str(&text).unwrap();
                    assert_eq!(finish(&reply), expected, "{grammar:?} {tail:?}");
                    assert_eq!(reply["usage"], plain["usage"]);
                    let calls = message(&reply)["tool_calls"].as_array().unwrap();
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0]["function"], first_call);
                }
            }
        }
    }
}

/// However the steps cut it, a stream brings what the whole answer has.
#[tokio::test]
async fn a72_streams_of_either_format_bring_the_same_answer() {
    for grammar in FORMATS {
        for granularity in [StreamGranularity::Step, StreamGranularity::Token] {
            let rig = native(grammar, ServerConfig { stream_granularity: granularity, ..server_config() });
            for steps in answers(grammar) {
                let request = body(&format!(r#"{EDIT}, "stream_options": {{"include_usage": true}}"#));
                rig.say(&script(&steps));
                let whole = rig.complete(&request).await;
                let all: Vec<TokenId> = rig.steps(&script(&steps)).concat();
                for size in [1, 2, 7, all.len()] {
                    rig.source.script(all.chunks(size).map(<[TokenId]>::to_vec).collect());
                    let chunks = chunks_of(&rig.stream(&request.replacen('{', r#"{"stream": true, "#, 1)).await);
                    let a = assemble(&chunks);
                    let m = message(&whole);
                    assert_eq!((a.content.as_str(), a.reasoning.as_str()), (m["content"].as_str().unwrap(), m["reasoning"].as_str().unwrap()));
                    let calls: Vec<(&str, &str)> = a.tool_calls.iter().map(|(_, name, arguments)| (name.as_str(), arguments.as_str())).collect();
                    let whole_calls: Vec<(&str, &str)> = m["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|c| (c["function"]["name"].as_str().unwrap(), c["function"]["arguments"].as_str().unwrap()))
                        .collect();
                    assert_eq!(calls, whole_calls, "{grammar:?} in steps of {size}");
                    assert_eq!((a.finish_reason.as_deref(), a.usage.as_ref()), (Some(finish(&whole)), Some(&whole["usage"])));
                }
            }
        }
    }
}

#[tokio::test]
async fn a73_a_forced_call_is_begun_for_the_model() {
    let two = EDIT.replace("[{", r#"[{"type": "function", "function": {"name": "now"}}, {"#);
    let named = r#""tool_choice": {"type": "function", "function": {"name": "edit"}}"#;
    let line = |grammar| match grammar {
        Grammar::Qwen4 => vec!["<parameter=line>\n3\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>"],
        Grammar::MuseGlimmer => vec!["<atem:parameter name=\"line\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", "<|eot|>"],
    };
    for (grammar, end) in [
        (Grammar::Qwen4, "<think></think><tool_call>\n<function=edit>\n"),
        (Grammar::MuseGlimmer, "<|start|>assistant to=edit<|message|><atem:function_calls>\n<atem:invoke name=\"edit\">\n"),
    ] {
        let rig = native(grammar, server_config());
        // By name, and because it is the only one there is.
        for extra in [format!("{two}, {named}"), format!(r#"{EDIT}, "tool_choice": "required""#)] {
            rig.say(&[&line(grammar)]);
            let v = rig.complete(&body(&extra)).await;
            assert!(rig.show(&rig.source.last().prompt).ends_with(end), "{}", rig.show(&rig.source.last().prompt));
            let m = message(&v);
            assert_eq!((&m["content"], finish(&v), m["tool_calls"].as_array().unwrap().len()), (&Value::Null, "tool_calls", 1));
            assert_eq!(m["tool_calls"][0]["function"], json!({"name": "edit", "arguments": r#"{"line": 3}"#}));
        }
        // A stream announces it at once.
        rig.say(&[&line(grammar)]);
        let chunks = chunks_of(&rig.stream(&body(&format!(r#"{two}, {named}, "stream": true"#))).await);
        assert_eq!(chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"], json!({"name": "edit", "arguments": ""}));
        assert_eq!(assemble(&chunks).tool_calls[0].2, r#"{"line": 3}"#);
    }
    // Of several functions the model chooses one, and is held to their names. Muse-Glimmer writes first whom it calls,
    // so there is nothing to begin for it.
    let any = body(&format!(r#"{two}, "tool_choice": "required""#));
    for (grammar, end, called) in [
        (Grammar::Qwen4, "<think></think><tool_call>\n", vec!["<function=edit>\n"]),
        (Grammar::MuseGlimmer, "<|start|>assistant", vec![" to=edit", "<|message|>", "<atem:function_calls>\n<atem:invoke name=\"edit\">\n"]),
    ] {
        let rig = native(grammar, server_config());
        rig.say(&[&[called, line(grammar)].concat()]);
        let v = rig.complete(&any).await;
        let request = rig.source.last();
        assert!(rig.show(&request.prompt).ends_with(end), "{}", rig.show(&request.prompt));
        assert!(request.constraint.is_some(), "{grammar:?}");
        assert_eq!((finish(&v), &message(&v)["tool_calls"][0]["function"]["name"]), ("tool_calls", &json!("edit")));
    }
}

/// What the renderer refuses is an error of the field it is about; so is what no renderer is asked.
#[tokio::test]
async fn a74_a_request_the_format_has_no_place_for_is_refused_by_field() {
    let strict = ServerConfig { strict_requests: true, ..server_config() };
    let messages = |list: &str| format!(r#"{{"model": "spark", "messages": {list}}}"#);
    for grammar in FORMATS {
        let rig = native(grammar, strict.clone());
        for (request, code, param) in [
            (messages(r#"[{"role": "narrator", "content": "x"}]"#), "invalid_value", "messages"),
            (messages("[]"), "invalid_value", "messages"),
            (messages(r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]"#), "unsupported_content", "messages"),
            (messages(r#"[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "prefix": true}]"#), "unsupported_parameter", "messages"),
            (body(r#""continue_final_message": true"#), "unsupported_parameter", "continue_final_message"),
            (body(r#""continue_final_message": 1"#), "invalid_value", "continue_final_message"),
            (body(r#""reasoning_effort": "extreme""#), "invalid_value", "reasoning_effort"),
            (body(r#""reasoning_effort": 3"#), "invalid_value", "reasoning_effort"),
            (body(r#""chat_template_kwargs": {"flavour": "sweet"}"#), "invalid_value", "chat_template_kwargs"),
            (body(r#""chat_template_kwargs": {"add_generation_prompt": false}"#), "invalid_value", "chat_template_kwargs"),
            (body(r#""chat_template_kwargs": ["current_date"]"#), "invalid_value", "chat_template_kwargs"),
            (body(r#""tools": {}"#), "invalid_value", "tools"),
            (body(r#""tools": [{"type": "function", "function": {}}]"#), "invalid_value", "tools"),
            (body(r#""tools": [{"type": "function", "function": {"name": "unspeakable"}}]"#), "invalid_value", "tools"),
            (body(r#""tool_choice": "required""#), "invalid_value", "tool_choice"),
            (body(&format!(r#"{EDIT}, "tool_choice": "sometimes""#)), "invalid_value", "tool_choice"),
            (body(&format!(r#"{EDIT}, "tool_choice": {{"type": "function", "function": {{"name": "now"}}}}"#)), "invalid_value", "tool_choice"),
            (messages(&format!(r#"[{{"role": "user", "content": "{}"}}]"#, "x".repeat(1_024))), "context_length_exceeded", "messages"),
            (messages(&format!(r#"[{{"role": "user", "content": "{}"}}]"#, "x".repeat(100_000))), "context_length_exceeded", "messages"),
        ] {
            let (status, v) = rig.post(&request).await;
            assert_eq!((status, error_code(&v).as_str(), v["error"]["param"].as_str()), (StatusCode::BAD_REQUEST, code, Some(param)), "{request:.200} {v}");
        }
        assert!(rig.source.requests.lock().unwrap().is_empty(), "none of them reached the engine");
        // What the template takes besides is part of the request of such a model, and of no other.
        let switch = body(r#""chat_template_kwargs": {"current_date": "2026-12-22"}, "continue_final_message": false"#);
        rig.complete(&switch).await;
        let (status, v) = scripted(strict.clone()).post(&switch).await;
        assert_eq!((status, v["error"]["param"].as_str()), (StatusCode::BAD_REQUEST, Some("chat_template_kwargs")));
    }
}

/// Stop strings look at the content, log-probabilities at every token: a control token goes by its name.
#[tokio::test]
async fn a75_stop_strings_and_log_probabilities_of_a_native_format() {
    let rig = native(Grammar::Qwen4, server_config());
    // In the reasoning and in a call the string means nothing.
    let [_, calls] = answers(Grammar::Qwen4);
    rig.say(&script(&calls));
    let v = rig.complete(&body(&format!(r#"{EDIT}, "stop": ["need", "75", "see. It"]"#))).await;
    assert_eq!((message(&v)["content"].as_str(), finish(&v)), (Some("Let me see."), "tool_calls"), "what was held back came out before the call");
    rig.say(&script(&calls));
    let v = rig.complete(&body(&format!(r#"{EDIT}, "stop": "me""#))).await;
    assert_eq!((message(&v)["content"].as_str(), finish(&v), message(&v).get("tool_calls")), (Some("Let "), "stop", None));

    rig.say(&[&["H", "</think>", "!", "<|im_end|>"]]);
    let v = rig.complete(&body(r#""logprobs": true, "top_logprobs": 1"#)).await;
    let entries = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    let shown: Vec<(&str, &Value)> = entries.iter().map(|e| (e["token"].as_str().unwrap(), &e["bytes"])).collect();
    assert_eq!(shown, [("H", &json!([72])), ("</think>", &Value::Null), ("!", &json!([33])), ("<|im_end|>", &Value::Null)]);

    // Several choices, each read by itself.
    for grammar in FORMATS {
        let rig = native(grammar, server_config());
        let all = answers(grammar);
        all.iter().for_each(|steps| rig.say(&script(steps)));
        let v = rig.complete(&body(&format!(r#"{EDIT}, "n": 2"#))).await;
        let ends: Vec<&str> = v["choices"].as_array().unwrap().iter().map(|c| c["finish_reason"].as_str().unwrap()).collect();
        assert_eq!(ends, ["stop", "tool_calls"], "{grammar:?}");
    }
}

/// Introduce every index before a client has to use it. A later choice need not wait for an earlier one's text.
#[tokio::test]
async fn chat_choices_can_begin_out_of_order() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    for (policy, order) in
        [("use_and_store", [0, 2, 1]), ("bypass", [0, 1, 2]), ("bypass", [1, 0, 2]), ("bypass", [1, 2, 0]), ("use_only", [2, 0, 1]), ("use_only", [2, 1, 0])]
    {
        let cfg = ServerConfig { ordered_choice_roles: true, ..server_config() };
        let places = if policy == "use_and_store" { 2 } else { 3 };
        let rig = scripted_over(cfg, EngineOptions { slots: places, max_concurrency: places, ..Default::default() });
        rig.source.manual();
        let ask = body(&format!(r#""n": 3, "stream": true, "x_cache": "{policy}", "stream_options": {{"include_usage": true}}"#));
        let mut stream = rig.app.clone().oneshot(chat(&ask)).await.unwrap().into_body();
        let mut events = vec![];
        for i in order {
            let feed = rig.source.feed(i).await;
            feed.send(started(5)).await.unwrap();
            let text = ["A", "B", "C"][i];
            feed.send(tokens(&rig.ids(&[text]))).await.unwrap();
            // Read all the way to this choice's text before starting another.
            loop {
                let frame = tokio::time::timeout(STUCK, stream.frame()).await.unwrap().unwrap().unwrap().into_data().unwrap();
                events.extend(sse_events(std::str::from_utf8(&frame).unwrap()));
                if let Some(SseEvent::Data(chunk)) = events.last() {
                    let choice = &chunk["choices"][0];
                    if choice["delta"]["content"] == text {
                        assert_eq!(choice["index"], i);
                        break;
                    }
                }
            }
            feed.send(ended(FinishReason::Stop)).await.unwrap();
        }
        let rest = stream.collect().await.unwrap().to_bytes();
        events.extend(sse_events(std::str::from_utf8(&rest).unwrap()));
        let chunks = chunks_of(&events);
        let choices = chunks.iter().filter_map(|c| c["choices"].as_array().unwrap().first());
        let roles: Vec<_> = choices.clone().filter(|c| c["delta"]["role"] == "assistant").map(|c| &c["index"]).collect();
        assert_eq!(json!(roles), json!([0, 1, 2]), "{order:?}");
        assert_eq!(choices.filter(|c| !c["finish_reason"].is_null()).count(), 3);
        assert_eq!(chunks.iter().filter(|c| c.get("usage").is_some()).count(), 1);
        for (c, expected) in assemble_choices(&chunks, 3).iter().zip(["A", "B", "C"]) {
            assert_eq!(c.content, expected);
            assert_eq!(c.finish_reason.as_deref(), Some("stop"));
        }
    }
}

#[tokio::test]
async fn an_early_role_means_no_text_or_success_on_cancellation() {
    let rig = scripted(ServerConfig { ordered_choice_roles: true, ..server_config() });
    rig.source.manual();
    let app = rig.app.clone();
    let request = body(r#""n": 2, "stream": true, "x_cache": "bypass""#);
    let response = tokio::spawn(async move { call(&app, chat(&request)).await });
    let second = rig.source.feed(1).await;
    second.send(started(5)).await.unwrap();
    second.send(ended(FinishReason::Cancelled)).await.unwrap();
    let events = sse_events(&response.await.unwrap().2);
    let [SseEvent::Data(first), SseEvent::Data(second), SseEvent::Data(error)] = &events[..] else { panic!("{events:?}") };
    for (i, chunk) in [first, second].iter().enumerate() {
        let c = &chunk["choices"][0];
        assert_eq!(c["index"], i);
        assert_eq!(c["delta"], json!({"role":"assistant","content":""}));
        assert!(c["finish_reason"].is_null());
    }
    assert_eq!(error_code(error), "shutting_down");
    assert!(rig.source.cancelled(0).await);
}

#[tokio::test]
async fn ordered_roles_leave_per_choice_chunks_alone() {
    use sparkplug_core::engine::request::TokenLogprobs;
    async fn run(ordered_choice_roles: bool, order: &[usize], policy: &str) -> Vec<Value> {
        let n = order.len();
        let rig = scripted(ServerConfig { ordered_choice_roles, ..server_config() });
        rig.source.manual();
        let app = rig.app.clone();
        let request =
            body(&format!(r#"{WEATHER}, "n": {n}, "stream": true, "x_cache": "{policy}", "logprobs": true, "stream_options": {{"include_usage": true}}"#));
        let response = tokio::spawn(async move { call(&app, chat(&request)).await });
        for &i in order {
            let feed = rig.source.feed(i).await;
            feed.send(started(5)).await.unwrap();
            let ids = if i == 0 { rig.ids(&["ok", "</s>"]) } else { rig.ids(&["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city":"Rome"}"#, "</s>"]) };
            let logprobs =
                ids.iter().enumerate().map(|(j, &token)| TokenLogprobs { token, logprob: Scripted::logprob(j as u32), top: Default::default() }).collect();
            let usage = Usage { prompt_tokens: 5, completion_tokens: ids.len() as u32, ..Usage::default() };
            feed.send(Event::Tokens { ids: ids.into_iter().collect(), logprobs: Some(logprobs) }).await.unwrap();
            feed.send(Event::Finished { reason: FinishReason::Stop, usage, timings: Timings::default() }).await.unwrap();
            tokio::time::timeout(STUCK, feed.closed()).await.unwrap();
        }
        let mut chunks = chunks_of(&sse_events(&response.await.unwrap().2));
        let roles: Vec<_> = chunks.iter().filter(|c| c["choices"][0]["delta"]["role"] == "assistant").map(|c| &c["choices"][0]["index"]).collect();
        let expected = if ordered_choice_roles { (0..n).collect() } else { order.to_vec() };
        assert_eq!(json!(roles), json!(expected));
        let answers = assemble_choices(&chunks, n);
        assert_eq!(answers[0].content, "ok");
        if n > 1 {
            assert_eq!(answers[1].tool_calls[0].2, r#"{"city":"Rome"}"#);
        }
        for chunk in &mut chunks {
            chunk["id"] = Value::Null;
            chunk["created"] = Value::Null;
            if chunk["choices"][0]["delta"]["tool_calls"][0].get("id").is_some() {
                chunk["choices"][0]["delta"]["tool_calls"][0]["id"] = Value::Null;
            }
        }
        chunks.sort_by_key(|c| c["choices"][0]["index"].as_u64());
        chunks
    }
    assert_eq!(run(false, &[0], "bypass").await, run(true, &[0], "bypass").await);
    for policy in ["bypass", "use_only"] {
        let control = run(false, &[0, 1], policy).await;
        assert_eq!(control, run(false, &[1, 0], policy).await);
        assert_eq!(control, run(true, &[1, 0], policy).await);
    }
}

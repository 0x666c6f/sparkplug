//! A-tests of `POST /v1/chat/completions` with a scripted model (API_AND_CLI.md §6.1–§6.5, §6.9):
//! every row of the request table, the response and its usage, the output parser's five states
//! across step and stream boundaries, tool calls and forced tool choice, stop strings, and SSE
//! framing. The HTTP layer is the real one; only the token source is scripted, so each test
//! chooses exactly what the model says and sees exactly what the engine was asked.
mod common;

use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::request::Usage;
use sparkplug_core::engine::{Event, FinishReason, Timings};
use sparkplug_core::{CachePolicy, EngineError, Rejected};
use sparkplug_server::{ReasoningField, ServerConfig, StreamGranularity};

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
    assert_eq!((finish(&v), &message(&v)["content"]), ("tool_calls", &Value::Null));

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
        "x_cache": "bypass""#;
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
        (body(r#""n": 2"#), StatusCode::BAD_REQUEST, "n_not_supported", Some("n")),
        (body(r#""response_format": {"type": "json_object"}"#), StatusCode::BAD_REQUEST, "unsupported_parameter", Some("response_format")),
        (body(r#""response_format": {"type": "json_schema", "json_schema": {}}"#), StatusCode::BAD_REQUEST, "unsupported_parameter", Some("response_format")),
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
    let (status, v) = run(vec![started.clone(), Event::Failed(EngineError::Device("non-finite logits".into()))], 0).await;
    assert_eq!((status, error_code(&v).as_str(), v["error"]["type"].as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault", Some("server_error")));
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
               "prompt_tokens_details": {"cached_tokens": 64}, "completion_tokens_details": {"reasoning_tokens": 0}})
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
               "prompt_tokens_details": {"cached_tokens": 128}, "completion_tokens_details": {"reasoning_tokens": rig.ids(&["Hm."]).len() as u64 + 2}})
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

#[tokio::test]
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
    for _ in 0..200 {
        if rig.state.metrics().outcome(sparkplug_server::Outcome::Cancelled) == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rig.state.metrics().outcome(sparkplug_server::Outcome::Cancelled), 1);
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

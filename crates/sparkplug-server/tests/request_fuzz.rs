//! Bodies that no client sends on purpose: `/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
//! `count_tokens` with random requests, most of them with something wrong — a value of another type, a number without
//! end, a key that is there twice, half a character, a thousand brackets, a body that stops in the middle.
//!
//! A request gets an answer or an error that says what is wrong with it, never a 5xx: the engine behind these servers
//! says what a script says, so nothing but the request can be at fault. An answer in one piece and as a stream are the
//! same, and `count_tokens` counts what `/v1/messages` reads. What a body costs grows with its length and not faster.
//!
//! `REQUEST_FUZZ=n` sends n times as many, and `REQUEST_SEED` others.
mod common;
#[path = "common/fuzz.rs"]
mod fuzz;

use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use fuzz::*;
use serde_json::{json, Value};

// ---------------------------------------------------------------------------------------------
// Bodies.
// ---------------------------------------------------------------------------------------------

/// JSON as it is written: with keys that are there twice, and with values that are none.
#[derive(Debug, Clone)]
enum J {
    Raw(String),
    Array(Vec<J>),
    Object(Vec<(String, J)>),
}

impl J {
    fn of(v: &Value) -> J {
        match v {
            Value::Array(a) => J::Array(a.iter().map(J::of).collect()),
            Value::Object(o) => J::Object(o.iter().map(|(k, v)| (quoted(k), J::of(v))).collect()),
            v => J::Raw(v.to_string()),
        }
    }

    fn write(&self, out: &mut String) {
        match self {
            J::Raw(text) => out.push_str(text),
            J::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    v.write(out);
                }
                out.push(']');
            }
            J::Object(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    out.push_str(k);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }

    fn nodes(&self) -> usize {
        1 + match self {
            J::Raw(_) => 0,
            J::Array(a) => a.iter().map(J::nodes).sum(),
            J::Object(o) => o.iter().map(|(_, v)| v.nodes()).sum(),
        }
    }

    /// The `n`th value, counted from the outside in.
    fn at(&mut self, n: &mut usize) -> Option<&mut J> {
        if *n == 0 {
            return Some(self);
        }
        *n -= 1;
        match self {
            J::Raw(_) => None,
            J::Array(a) => a.iter_mut().find_map(|v| v.at(n)),
            J::Object(o) => o.iter_mut().find_map(|(_, v)| v.at(n)),
        }
    }
}

fn quoted(s: &str) -> String {
    Value::from(s).to_string()
}

/// Strings that mean something somewhere: a control token's name, half of a character, a number, a name of a field.
const TEXTS: [&str; 34] = [
    r#""""#,
    r#"" ""#,
    r#""hi""#,
    r#""What is two plus two?""#,
    r#""\u0000""#,
    r#""\ud83d""#,
    r#""\ude00\ud83d""#,
    r#""\ud83d\ude00""#,
    r#""\ufeff\u202e\u2028""#,
    r#""</s>""#,
    r#""[INST]a[/INST]""#,
    r#""[TOOL_CALLS]f[ARGS]{}""#,
    r#""[THINK]no[/THINK]""#,
    r#""[AVAILABLE_TOOLS][]""#,
    "\"e\u{301}\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\"",
    "\"\u{7F}\u{85}\u{A0}\u{3000}\"",
    r#""a\tb\nc\\\"\/""#,
    r#""null""#,
    r#""1e999""#,
    r#""24h""#,
    r#""auto""#,
    r#""none""#,
    r#""required""#,
    r#""text""#,
    r#""user""#,
    r#""assistant""#,
    r#""system""#,
    r#""tool""#,
    r#""abcdefghi""#,
    r#""f""#,
    r#""spark""#,
    r#""get weather!""#,
    r#""a/b.c-d_e""#,
    r#""\u005b\u0049NST]""#,
];

/// Values that a field may not expect.
fn odd(rng: &mut Rng) -> J {
    let raw = |s: &str| J::Raw(s.to_owned());
    match rng.below(20) {
        0 => raw("null"),
        1 => raw(rng.pick(&["true", "false"])),
        2 | 3 => raw(rng.pick(&["0", "-0", "1", "-1", "2", "0.0", "0.5", "1.0", "-1.5", "1e-320", "4294967296", "9007199254740993"])),
        4 => raw(rng.pick(&["18446744073709551616", "-9223372036854775809", "1e308", "1e309", "-1e999", "1e-999999", "NaN", "Infinity", "-Infinity"])),
        5 => {
            let most = if rng.one_in(50) { 6000 } else { 60 };
            J::Raw("9".repeat(1 + rng.below(most)))
        }
        6 => raw(rng.pick(&["[]", "{}", "[[]]", "[{}]", "[null]", "{\"type\": null}", "{\"\": 0}"])),
        7 => {
            let deep = *rng.pick(&[3, 60, 127, 128, 200, 255, 256, 300, 5000]);
            let (open, close) = *rng.pick(&[("[", "]"), ("{\"a\":", "}"), ("[{\"type\":\"text\",\"text\":", "}]")]);
            J::Raw(format!("{}{}{}", open.repeat(deep), rng.pick(&["0", "\"x\"", "[]"]), close.repeat(deep)))
        }
        8 => J::Raw(quoted(&"long word ".chars().nth(rng.below(10)).unwrap().to_string().repeat(1 + rng.below(3000)))),
        // No JSON at all.
        9 if rng.one_in(3) => raw(rng.pick(&["", "'a'", "01", "+1", ".5", "1.", "\"a", "\"\\x\"", "\"\t\"", "[1,]", "{\"a\":1,}", "nul", "//", "\"\\u12\""])),
        _ => raw(rng.pick(&TEXTS)),
    }
}

/// One thing changed, somewhere.
fn spoil(rng: &mut Rng, body: &mut J) {
    let other = {
        let mut n = rng.below(body.nodes());
        body.at(&mut n).unwrap().clone()
    };
    let mut n = rng.below(body.nodes());
    // Rather a value inside than all of it.
    if n == 0 {
        n = rng.below(body.nodes());
    }
    let node = body.at(&mut n).unwrap();
    match (rng.below(8), node) {
        (0, J::Array(a)) if !a.is_empty() => drop(a.remove(rng.below(a.len()))),
        (0, J::Object(o)) if !o.is_empty() => drop(o.remove(rng.below(o.len()))),
        (1, J::Array(a)) => a.insert(rng.below(a.len() + 1), if rng.one_in(2) { other } else { odd(rng) }),
        (1, J::Object(o)) if !o.is_empty() => {
            // A key that is there already, before it or after it.
            let key = o[rng.below(o.len())].0.clone();
            o.insert(rng.below(o.len() + 1), (key, odd(rng)));
        }
        (2, J::Object(o)) => o.insert(rng.below(o.len() + 1), (rng.pick(&TEXTS).to_string(), odd(rng))),
        (3, node) => *node = other,
        (_, node) => *node = odd(rng),
    }
}

/// A text that a tokenizer has to take apart.
fn text(rng: &mut Rng) -> J {
    J::Raw(rng.pick(&TEXTS).to_string())
}

fn schema(rng: &mut Rng) -> Value {
    rng.pick(&[
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}),
        json!({"type": "object", "properties": {"n": {"type": "integer", "minimum": -3, "maximum": 1e6}, "of": {"enum": ["a", 1, null]}}}),
        json!({"type": "object", "properties": {}}),
        json!({"type": "object", "properties": {"next": {"$ref": "#"}}}),
        json!({"type": "array", "items": {"anyOf": [{"type": "string", "maxLength": 9}, {"type": "null"}]}, "maxItems": 4}),
        json!({"type": "string", "pattern": "^a+$"}),
        json!({}),
        json!(true),
    ])
    .clone()
}

const TOOL_NAMES: [&str; 5] = ["f", "get_weather", "a-b", "x.y", "get weather!"];

/// Some of these members, in any order.
fn some_of<'a>(rng: &mut Rng, mut always: Vec<(&'a str, J)>, mut maybe: Vec<(&'a str, J)>) -> J {
    for _ in 0..rng.below(5) {
        if !maybe.is_empty() {
            let i = rng.below(maybe.len());
            always.push(maybe.swap_remove(i));
        }
    }
    for i in (1..always.len()).rev() {
        always.swap(i, rng.below(i + 1));
    }
    J::Object(always.into_iter().map(|(k, v)| (quoted(k), v)).collect())
}

/// What all endpoints take.
fn sampling(rng: &mut Rng) -> Vec<(&'static str, J)> {
    [
        ("temperature", json!(rng.below(3))),
        ("top_p", json!(0.5)),
        ("top_k", json!(rng.below(50))),
        ("seed", json!(rng.next())),
        ("stream", json!(rng.one_in(2))),
        ("logit_bias", json!({"5": 1, "17": -100})),
        ("x_mtp_k", json!(rng.below(3))),
        ("x_cache", json!("bypass")),
        ("x_cache_ttl_s", json!(60)),
        ("prompt_cache_retention", json!("24h")),
        ("presence_penalty", json!(0.5)),
        ("user", json!("u")),
        ("ignore_eos", json!(rng.one_in(2))),
        ("min_p", json!(0.1)),
        ("repetition_penalty", json!(1.1)),
    ]
    .into_iter()
    .map(|(name, v)| (name, J::of(&v)))
    .collect()
}

fn object(members: Vec<(&str, J)>) -> J {
    J::Object(members.into_iter().map(|(k, v)| (quoted(k), v)).collect())
}

fn raw(v: Value) -> J {
    J::of(&v)
}

fn chat_body(rng: &mut Rng) -> J {
    let part = |rng: &mut Rng| object(vec![("type", raw(json!("text"))), ("text", text(rng))]);
    let content = |rng: &mut Rng| match rng.below(4) {
        0 => J::Array((0..rng.below(4)).map(|_| part(rng)).collect()),
        _ => text(rng),
    };
    let name = |rng: &mut Rng| raw(json!(rng.pick(&TOOL_NAMES)));
    let mut messages = vec![];
    if rng.one_in(3) {
        messages.push(object(vec![("role", raw(json!("system"))), ("content", content(rng))]));
    }
    for turn in 0..1 + rng.below(3) {
        messages.push(object(vec![("role", raw(json!("user"))), ("content", content(rng))]));
        match rng.below(4) {
            0 => {}
            1 => messages.push(object(vec![("role", raw(json!("assistant"))), ("content", content(rng))])),
            2 => messages.push(object(vec![("role", raw(json!("assistant"))), ("content", text(rng)), ("reasoning_content", text(rng))])),
            _ => {
                let ids: Vec<Value> = (0..1 + rng.below(2)).map(|i| json!(format!("abcdefg{turn}{i}"))).collect();
                let calls = ids.iter().map(|id| {
                    let arguments = rng.pick(&[r#""{}""#, r#""{\"city\": \"Kyiv\"}""#, r#""not JSON""#, r#""""#, r#""[1e999]""#]).to_string();
                    let function = object(vec![("name", name(rng)), ("arguments", J::Raw(arguments))]);
                    object(vec![("id", raw(id.clone())), ("type", raw(json!("function"))), ("function", function)])
                });
                let calls = calls.collect();
                messages.push(object(vec![("role", raw(json!("assistant"))), ("content", raw(Value::Null)), ("tool_calls", J::Array(calls))]));
                // Calls that got no results, and what the assistant said behind them.
                if rng.one_in(5) {
                    messages.push(object(vec![("role", raw(json!("assistant"))), ("content", content(rng))]));
                    continue;
                }
                for id in ids {
                    messages.push(object(vec![("role", raw(json!("tool"))), ("tool_call_id", raw(id)), ("content", content(rng))]));
                }
            }
        }
    }
    // An answer that is to go on is for `continue_final_message` alone.
    if !rng.one_in(6) {
        messages.push(object(vec![("role", raw(json!("user"))), ("content", text(rng))]));
    }
    let tools: Vec<J> = (0..1 + rng.below(3))
        .map(|_| {
            let mut function = vec![("name", name(rng)), ("description", text(rng)), ("parameters", raw(schema(rng)))];
            if rng.one_in(3) {
                function.push(("strict", raw(json!(true))));
            }
            object(vec![("type", raw(json!("function"))), ("function", object(function))])
        })
        .collect();
    let choice = [json!("auto"), json!("none"), json!("required"), json!({"type": "function", "function": {"name": rng.pick(&TOOL_NAMES)}})];
    let format = [
        json!({"type": "text"}),
        json!({"type": "json_object"}),
        json!({"type": "json_schema", "json_schema": {"name": "answer", "strict": rng.one_in(2), "schema": schema(rng)}}),
    ];
    let mut maybe = sampling(rng);
    maybe.extend([
        ("tools", J::Array(tools.clone())),
        ("tools", J::Array(tools)),
        ("tool_choice", raw(rng.pick(&choice).clone())),
        ("response_format", raw(rng.pick(&format).clone())),
        ("max_tokens", raw(json!(1 + rng.below(40)))),
        ("max_completion_tokens", raw(json!(1 + rng.below(40)))),
        ("n", raw(json!(1 + rng.below(3)))),
        ("stop", J::Array(vec![text(rng), text(rng)])),
        ("logprobs", raw(json!(true))),
        ("reasoning_effort", raw(json!(rng.pick(&["none", "high"])))),
        ("parallel_tool_calls", raw(json!(rng.one_in(2)))),
        ("x_named_tool_only", raw(json!(rng.one_in(2)))),
        ("stream_options", raw(json!({"include_usage": true}))),
        ("prediction", object(vec![("type", raw(json!("content"))), ("content", text(rng))])),
        ("continue_final_message", raw(json!(rng.one_in(2)))),
        ("chat_template_kwargs", raw(json!({"thinking": true}))),
    ]);
    some_of(rng, vec![("model", raw(json!("spark"))), ("messages", J::Array(messages))], maybe)
}

fn completion_body(rng: &mut Rng) -> J {
    let ids = |rng: &mut Rng| J::Array((0..1 + rng.below(6)).map(|_| raw(json!(rng.below(512)))).collect());
    let prompt = match rng.below(4) {
        0 => J::Array((0..1 + rng.below(3)).map(|_| text(rng)).collect()),
        1 => ids(rng),
        2 => J::Array((0..1 + rng.below(3)).map(|_| ids(rng)).collect()),
        _ => text(rng),
    };
    let mut maybe = sampling(rng);
    maybe.extend([
        ("max_tokens", raw(json!(rng.below(40)))),
        ("n", raw(json!(1 + rng.below(3)))),
        ("best_of", raw(json!(1 + rng.below(4)))),
        ("echo", raw(json!(rng.one_in(2)))),
        ("logprobs", raw(json!(rng.below(6)))),
        ("suffix", raw(Value::Null)),
        ("stop", text(rng)),
        ("add_special_tokens", raw(json!(rng.one_in(2)))),
        ("x_require_prompt_scores", raw(json!(rng.one_in(2)))),
        ("stream_options", raw(json!({"include_usage": true}))),
    ]);
    some_of(rng, vec![("model", raw(json!("spark"))), ("prompt", prompt)], maybe)
}

fn message_body(rng: &mut Rng) -> J {
    let block = |rng: &mut Rng| {
        let mut b = vec![("type", raw(json!("text"))), ("text", text(rng))];
        if rng.one_in(4) {
            b.push(("cache_control", raw(json!({"type": "ephemeral", "ttl": rng.pick(&["5m", "1h"])}))));
        }
        object(b)
    };
    let blocks = |rng: &mut Rng, least: usize| J::Array((0..least + rng.below(3)).map(|_| block(rng)).collect());
    let mut messages = vec![];
    for turn in 0..1 + rng.below(3) {
        let content = if rng.one_in(2) { text(rng) } else { blocks(rng, 1) };
        messages.push(object(vec![("role", raw(json!("user"))), ("content", content)]));
        match rng.below(3) {
            0 => {}
            1 => {
                let thought = object(vec![("type", raw(json!("thinking"))), ("thinking", text(rng)), ("signature", raw(json!("s")))]);
                let content = if rng.one_in(2) { text(rng) } else { J::Array(vec![thought, block(rng)]) };
                messages.push(object(vec![("role", raw(json!("assistant"))), ("content", content)]));
            }
            _ => {
                let id = raw(json!(format!("toolu_{turn}")));
                let input = raw(rng.pick(&[json!({}), json!({"city": "Kyiv"}), json!({"n": [1.5, null, {"a": "é"}]})]).clone());
                let call = object(vec![("type", raw(json!("tool_use"))), ("id", id.clone()), ("name", raw(json!(rng.pick(&TOOL_NAMES)))), ("input", input)]);
                // A call that got no result, and what the assistant said behind it: in the same message, or in one more.
                if rng.one_in(5) {
                    let thought = object(vec![("type", raw(json!("thinking"))), ("thinking", text(rng)), ("signature", raw(json!("s")))]);
                    let parts = if rng.one_in(2) { vec![vec![call, thought, block(rng)]] } else { vec![vec![call], vec![block(rng)]] };
                    messages.extend(parts.into_iter().map(|blocks| object(vec![("role", raw(json!("assistant"))), ("content", J::Array(blocks))])));
                    continue;
                }
                messages.push(object(vec![("role", raw(json!("assistant"))), ("content", J::Array(vec![call]))]));
                let mut result = vec![("type", raw(json!("tool_result"))), ("tool_use_id", id)];
                match rng.below(4) {
                    0 => {}
                    1 => result.push(("content", text(rng))),
                    // What a search for tools finds: some that the request has, and some that it does not.
                    2 => {
                        let found = |rng: &mut Rng| raw(json!({"type": "tool_reference", "tool_name": rng.pick(&TOOL_NAMES)}));
                        let found = (0..1 + rng.below(2)).map(|_| if rng.one_in(4) { block(rng) } else { found(rng) });
                        result.push(("content", J::Array(found.collect())));
                    }
                    _ => result.extend([("content", blocks(rng, 0)), ("is_error", raw(json!(rng.one_in(2))))]),
                }
                messages.push(object(vec![("role", raw(json!("user"))), ("content", J::Array(vec![object(result)]))]));
            }
        }
    }
    let tools = (0..1 + rng.below(3)).map(|_| {
        object(vec![
            ("name", raw(json!(rng.pick(&TOOL_NAMES)))),
            ("description", text(rng)),
            ("input_schema", raw(schema(rng))),
            ("strict", raw(json!(false))),
            ("defer_loading", raw(json!(rng.one_in(4)))),
        ])
    });
    let tools: Vec<J> = tools.collect();
    let choice = [json!({"type": "auto"}), json!({"type": "any"}), json!({"type": "none"}), json!({"type": "tool", "name": rng.pick(&TOOL_NAMES)})];
    let thinking = [json!({"type": "enabled", "budget_tokens": 1024}), json!({"type": "disabled"}), json!({"type": "adaptive"})];
    let mut maybe = sampling(rng);
    maybe.extend([
        ("system", if rng.one_in(2) { text(rng) } else { blocks(rng, 0) }),
        ("tools", J::Array(tools.clone())),
        ("tools", J::Array(tools)),
        ("tool_choice", raw(rng.pick(&choice).clone())),
        ("stop_sequences", J::Array((0..rng.below(4)).map(|_| text(rng)).collect())),
        ("thinking", raw(rng.pick(&thinking).clone())),
        ("metadata", raw(json!({"user_id": "u"}))),
        ("service_tier", raw(json!("auto"))),
        ("x_named_tool_only", raw(json!(rng.one_in(2)))),
        ("output_config", raw(json!({"effort": rng.pick(&["low", "high", "max"])}))),
    ]);
    let most = 1 + rng.below(4000);
    some_of(rng, vec![("model", raw(json!("spark"))), ("max_tokens", raw(json!(most))), ("messages", J::Array(messages))], maybe)
}

/// The bytes of a body: as it is, or cut, or with a byte that belongs elsewhere.
fn bytes(rng: &mut Rng, body: &J) -> Vec<u8> {
    let mut text = String::new();
    body.write(&mut text);
    let mut bytes = text.into_bytes();
    if !bytes.is_empty() && rng.one_in(12) {
        let at = rng.below(bytes.len());
        match rng.below(4) {
            0 => bytes.truncate(at),
            1 => bytes[at] = rng.next() as u8,
            2 => bytes.insert(at, *rng.pick(b"\x00\xff\xed\xa0\"\\{}[],:")),
            _ => drop(bytes.remove(at)),
        }
    }
    bytes
}

// ---------------------------------------------------------------------------------------------
// Answers.
// ---------------------------------------------------------------------------------------------

/// The time that the threads of this process have run.
fn work() -> Duration {
    let threads = std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten();
    let ns = threads.filter_map(|t| std::fs::read_to_string(t.path().join("schedstat")).ok()?.split(' ').next()?.parse::<u64>().ok());
    Duration::from_nanos(ns.sum())
}

/// What a request got: its status and its text, with everything checked that holds for all of them.
async fn answered(rig: &Rig, path: &str, body: &[u8]) -> (StatusCode, String) {
    let shown = || String::from_utf8_lossy(&body[..body.len().min(3000)]).into_owned();
    let before = work();
    let (status, headers, text) = tokio::time::timeout(STUCK, call(&rig.app, sent(path, body))).await.unwrap_or_else(|_| panic!("no end: {path} {}", shown()));
    let took = work().saturating_sub(before);
    assert!(took < Duration::from_secs(10), "{took:?} of work for {} bytes: {path} {}", body.len(), shown());
    if status == StatusCode::OK {
        assert!(!text.contains("server_error") && !text.contains("api_error"), "{path} {}\n{text}", shown());
        return (status, text);
    }
    assert!(matches!(status.as_u16(), 400 | 404 | 413), "{status}: {path} {}\n{text}", shown());
    assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"), "{headers:?}");
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"));
    let message = v["error"]["message"].as_str().unwrap_or_default();
    // It says something, and not all of the body again and again.
    assert!(!message.is_empty() && message.len() < 6 * body.len() + 1000, "{path} {}\n{text}", shown());
    if path.starts_with(MESSAGES) {
        assert_eq!(v["type"], "error", "{v}");
    } else {
        assert!(!error_code(&v).is_empty());
    }
    (status, text)
}

/// The body with one more member at its end, which counts if the name is there before: `None` if it is no object.
fn with(body: &J, name: &str, value: &str) -> Option<Vec<u8>> {
    let J::Object(members) = body else { return None };
    let mut members = members.clone();
    members.push((quoted(name), J::Raw(value.to_owned())));
    let mut text = String::new();
    J::Object(members).write(&mut text);
    Some(text.into_bytes())
}

/// Sends `count` bodies of `make` with up to three things wrong, and everything that must hold is checked.
async fn storm(path: &'static str, salt: u64, count: u64, make: fn(&mut Rng) -> J) {
    let rig = scripted(server_config());
    let answers: [&[&[&str]]; 5] = [
        &[&["It is"], &[" four.", "</s>"]],
        &[&["[THINK]", "Two"], &[" plus two", "[/THINK]", "It is"], &[" four", "</s>"]],
        &[&["[TOOL_CALLS]", "get_wea"], &["ther", "[ARGS]", "{\"city\": \"Ky"], &["iv\"}", "[TOOL_CALLS]", "f", "[ARGS]"], &["{}", "</s>"]],
        &[&["Let me see.", "[TOOL_CALLS]", "f"], &["[ARGS]", "{\"n\": [1, "]],
        &[&[]],
    ];
    let mut rng = Rng(setting("REQUEST_SEED", 1) ^ salt);
    let (mut served, mut refused, mut pairs, mut counted) = (0u64, 0u64, 0u64, 0u64);
    for i in 0..count * setting("REQUEST_FUZZ", 1) {
        let mut body = make(&mut rng);
        for _ in 0..rng.below(4) {
            spoil(&mut rng, &mut body);
        }
        // A model that is not served is found before most of the rest.
        if let (J::Object(members), false) = (&mut body, rng.one_in(10)) {
            members.push((quoted("model"), raw(json!("spark"))));
        }
        rig.source.usually(rig.steps(answers[i as usize % answers.len()]));
        let sent = bytes(&mut rng, &body);
        let (status, reply) = answered(&rig, path, &sent).await;
        if status == StatusCode::OK {
            served += 1;
        } else {
            refused += 1;
            if std::env::var_os("REQUEST_SHOW").is_some() {
                println!("{reply}");
            }
        }
        // Its two forms, whatever it said of `stream` itself.
        let (Some(whole), Some(stream)) = (with(&body, "stream", "false"), with(&body, "stream", "true")) else { continue };
        let shown = || String::from_utf8_lossy(&whole).into_owned();
        let ((a, whole_text), (b, stream_text)) = (answered(&rig, path, &whole).await, answered(&rig, path, &stream).await);
        if a == StatusCode::OK && b == StatusCode::OK {
            assert_eq!(said(path, false, &whole_text), said(path, true, &stream_text), "{path} {}\n{whole_text}\n{stream_text}", shown());
            pairs += 1;
        } else if a != b {
            // What one of the two forms does not have: options of a stream, and the best of several.
            assert!(
                [&whole_text, &stream_text].iter().any(|t| t.contains("stream_options") || t.contains("best_of")),
                "{}\n{whole_text}\n{stream_text}",
                shown()
            );
        }
        if path == MESSAGES && a == StatusCode::OK {
            let (status, count) = answered(&rig, COUNT, &whole).await;
            assert_eq!(status, StatusCode::OK, "answered and not counted: {}\n{count}", shown());
            let (count, answer): (Value, Value) = (serde_json::from_str(&count).unwrap(), serde_json::from_str(&whole_text).unwrap());
            // With a `cache_control` the prompt counts as written to the cache.
            let read: u64 = ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"].iter().filter_map(|k| answer["usage"][k].as_u64()).sum();
            assert_eq!(count["input_tokens"], read, "{}", shown());
            counted += 1;
        }
    }
    println!("{path}: {served} served, {refused} refused, {pairs} in both forms, {counted} counted");
    assert!(served * 8 > count && refused * 5 > count && pairs * 8 > count, "{path}: {served} served, {refused} refused, {pairs} in both forms");
}

#[tokio::test]
async fn no_body_of_a_chat_is_more_than_an_error() {
    storm(CHAT, 1, 1500, chat_body).await;
}

#[tokio::test]
async fn no_body_of_a_completion_is_more_than_an_error() {
    storm(COMPLETIONS, 2, 1500, completion_body).await;
}

#[tokio::test]
async fn no_body_of_a_message_is_more_than_an_error() {
    storm(MESSAGES, 3, 1500, message_body).await;
}

/// `count_tokens` with bodies of its own: a request that is refused as a message may be fine here.
#[tokio::test]
async fn no_body_is_more_than_an_error_to_a_count() {
    let rig = scripted(server_config());
    let mut rng = Rng(setting("REQUEST_SEED", 1) ^ 4);
    let (mut counted, mut refused) = (0u64, 0u64);
    for _ in 0..2500 * setting("REQUEST_FUZZ", 1) {
        let mut body = message_body(&mut rng);
        for _ in 0..rng.below(4) {
            spoil(&mut rng, &mut body);
        }
        let sent = bytes(&mut rng, &body);
        let (status, text) = answered(&rig, COUNT, &sent).await;
        if status == StatusCode::OK {
            let v: Value = serde_json::from_str(&text).unwrap();
            assert!(v["input_tokens"].as_u64().unwrap() > 0 && v.as_object().unwrap().len() == 1, "{v}");
            counted += 1;
        } else {
            refused += 1;
        }
    }
    println!("{COUNT}: {counted} counted, {refused} refused");
    assert!(counted > 500 && refused > 500, "{counted} counted, {refused} refused");
}

/// There is no grammar for a regular expression, so nobody gets an answer that may not match the one they sent:
/// every way to ask for one is refused by its name, whatever the expression is.
#[tokio::test]
async fn an_answer_that_a_regular_expression_should_hold_is_refused_everywhere() {
    let rig = scripted(server_config());
    let ways: [(&[&str], &str, &str); 10] = [
        (&[CHAT, COMPLETIONS, MESSAGES], r#""guided_regex": R"#, "guided_regex"),
        (&[CHAT, COMPLETIONS, MESSAGES], r#""regex": R"#, "regex"),
        (&[CHAT, COMPLETIONS, MESSAGES], r#""guided_grammar": R"#, "guided_grammar"),
        (&[CHAT, COMPLETIONS, MESSAGES], r#""ebnf": R"#, "ebnf"),
        (&[CHAT, COMPLETIONS, MESSAGES], r#""structured_outputs": {"regex": R}"#, "structured_outputs"),
        (&[CHAT, COMPLETIONS, MESSAGES], r#""response_format": {"type": "regex", "pattern": R}"#, "response_format"),
        (&[CHAT], r#""response_format": {"type": "json_schema", "json_schema": {"name": "a", "strict": true, "schema": {"pattern": R}}}"#, "pattern"),
        (
            &[CHAT],
            r#""tools": [{"type": "function", "function": {"name": "f", "strict": true, "parameters": {"type": "object", "properties": {"a": {"pattern": R}}, "required": ["a"], "additionalProperties": false}}}]"#,
            "pattern",
        ),
        (&[MESSAGES], r#""output_config": {"format": {"type": "json_schema", "schema": {"pattern": R}}}"#, "pattern"),
        (
            &[MESSAGES],
            r#""tools": [{"name": "f", "strict": true, "input_schema": {"type": "object", "properties": {"a": {"pattern": R}}, "required": ["a"], "additionalProperties": false}}]"#,
            "pattern",
        ),
    ];
    let long = "(a*)*".repeat(40);
    for expression in ["", "a", "[a-z]+", "(a*)*b", "(", "\\", "(?=a)", "\u{0}", &long] {
        for (paths, way, name) in ways {
            for path in paths {
                let prompt = if *path == COMPLETIONS { r#""prompt": "hi""# } else { r#""messages": [{"role": "user", "content": "hi"}]"# };
                let body = format!(r#"{{"model": "spark", "max_tokens": 9, {prompt}, {}}}"#, way.replace('R', &quoted(expression)));
                let (status, reply) = answered(&rig, path, body.as_bytes()).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {way}: {reply}");
                assert!(reply.contains(name), "{path} {way}: {reply}");
            }
        }
    }
}

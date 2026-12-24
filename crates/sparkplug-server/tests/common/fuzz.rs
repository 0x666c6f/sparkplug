//! What the tests with random requests and random answers have in common.
#![allow(dead_code)]
use axum::body::Body;
use axum::http::Request;
use serde_json::{json, Value};
use sparkplug_server::json::Json;
use sparkplug_server::template::pyjson;

use crate::common::{assemble_choices, chunks_of, sse_events, CHAT};

pub const COMPLETIONS: &str = "/v1/completions";
pub const MESSAGES: &str = "/v1/messages";
pub const COUNT: &str = "/v1/messages/count_tokens";

/// SplitMix64: a small seeded generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
    // Not `of: &'a [T]`: where a `&str` is wanted, rustc 1.85 then looks for a `[str]`.
    pub fn pick<'a, T>(&mut self, of: &'a (impl AsRef<[T]> + ?Sized)) -> &'a T {
        let of = of.as_ref();
        &of[self.below(of.len())]
    }
}

pub fn setting(name: &str, otherwise: u64) -> u64 {
    std::env::var(name).ok().map_or(otherwise, |v| v.parse().unwrap_or_else(|_| panic!("{name} is a number")))
}

pub fn sent(path: &str, body: &[u8]) -> Request<Body> {
    let request = Request::post(path).header("content-type", "application/json").header("anthropic-version", "2023-06-01");
    request.body(Body::from(body.to_vec())).unwrap()
}

/// What JSON says. `serde_json` refuses `1e999` and half a surrogate pair, which are JSON and which other readers take:
/// these become `null` and U+FFFD. `NaN` is none.
pub fn read_json(text: &str) -> Option<Value> {
    serde_json::from_str::<serde::de::IgnoredAny>(text).ok()?;
    let lenient = || serde_json::from_str(&Json::from(&pyjson::parse(text).ok()?).compact()).ok();
    serde_json::from_str(text).ok().or_else(lenient)
}

/// The text of every choice, whole or streamed, with what else has to agree.
pub fn said(path: &str, streamed: bool, text: &str) -> Value {
    if !streamed {
        let v = read_json(text).unwrap_or_else(|| panic!("no JSON: {text}"));
        return match path {
            MESSAGES => {
                let blocks: Vec<Value> = v["content"].as_array().unwrap().iter().map(plain_block).collect();
                json!({"content": blocks, "stop": [v["stop_reason"], v["stop_sequence"]], "out": v["usage"]["output_tokens"]})
            }
            CHAT => {
                let choices = v["choices"].as_array().unwrap().iter().map(|c| {
                    let m = &c["message"];
                    let calls: Vec<Value> = m["tool_calls"].as_array().into_iter().flatten().map(|c| c["function"].clone()).collect();
                    let string = |v: &Value| v.as_str().unwrap_or_default().to_owned();
                    json!([string(&m["content"]), string(&m["reasoning"]), calls, c["finish_reason"]])
                });
                json!(choices.collect::<Vec<_>>())
            }
            _ => json!(v["choices"].as_array().unwrap().iter().map(|c| json!([c["text"], c["finish_reason"]])).collect::<Vec<_>>()),
        };
    }
    if path == MESSAGES {
        let mut blocks: Vec<Value> = vec![];
        let (mut stop, mut out) = (Value::Null, Value::Null);
        for frame in text.split_terminator("\n\n") {
            let e: Value = serde_json::from_str(frame.split_once("\ndata: ").unwrap_or_else(|| panic!("{frame:?}")).1).unwrap();
            match e["type"].as_str().unwrap() {
                "content_block_start" => {
                    let mut b = e["content_block"].clone();
                    b["partial"] = json!("");
                    blocks.push(b);
                }
                "content_block_delta" => {
                    let (b, d) = (blocks.last_mut().unwrap(), &e["delta"]);
                    for (from, to) in [("text", "text"), ("thinking", "thinking"), ("partial_json", "partial")] {
                        if let Some(more) = d[from].as_str() {
                            b[to] = json!(format!("{}{more}", b[to].as_str().unwrap()));
                        }
                    }
                }
                "message_delta" => (stop, out) = (json!([e["delta"]["stop_reason"], e["delta"]["stop_sequence"]]), e["usage"]["output_tokens"].clone()),
                _ => {}
            }
        }
        for b in &mut blocks {
            let partial = b["partial"].as_str().unwrap().to_owned();
            if b["type"] == "tool_use" && !partial.is_empty() {
                // What is no JSON, or JSON and no object, the answer in one piece calls invalid.
                b["input"] = read_json(&partial).filter(Value::is_object).unwrap_or_else(|| json!({"_invalid_json": partial}));
            }
        }
        return json!({"content": blocks.iter().map(plain_block).collect::<Vec<_>>(), "stop": stop, "out": out});
    }
    let chunks = chunks_of(&sse_events(text));
    let n = chunks.iter().filter_map(|c| c["choices"][0]["index"].as_u64()).max().unwrap_or(0) as usize + 1;
    if path == CHAT {
        let choices = assemble_choices(&chunks, n).into_iter().map(|a| {
            let calls: Vec<Value> = a.tool_calls.iter().map(|(_, name, arguments)| json!({"name": name, "arguments": arguments})).collect();
            json!([a.content, a.reasoning, calls, a.finish_reason])
        });
        return json!(choices.collect::<Vec<_>>());
    }
    let choices = (0..n).map(|i| {
        let own = || chunks.iter().map(|c| &c["choices"][0]).filter(|c| c["index"] == i);
        let text: String = own().filter_map(|c| c["text"].as_str()).collect();
        json!([text, own().next_back().unwrap()["finish_reason"]])
    });
    json!(choices.collect::<Vec<_>>())
}

/// A block without what is new in every answer.
pub fn plain_block(b: &Value) -> Value {
    match b["type"].as_str().unwrap() {
        "text" => json!({"text": b["text"]}),
        "thinking" => json!({"thinking": b["thinking"]}),
        "tool_use" => json!({"name": b["name"], "input": b["input"]}),
        other => panic!("no such block: {other}"),
    }
}

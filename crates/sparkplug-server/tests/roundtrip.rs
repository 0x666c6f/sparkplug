//! P2-6 for any answer: whatever the model writes, the message the client gets, streamed or not,
//! whole or without the fields it does not know, is accepted as history. The model here writes text
//! and markers at random.
mod common;

use common::*;
use serde_json::{json, Value};
use sparkplug_server::parser::next_random;
use sparkplug_server::{ReasoningField, ServerConfig, StreamGranularity};

const MARKERS: [&str; 12] =
    ["[TOOL_CALLS]", "[TOOL_CALLS]", "[TOOL_CALLS]", "[ARGS]", "[ARGS]", "[ARGS]", "[THINK]", "[/THINK]", "[INST]", "[TOOL_RESULTS]", "<s>", "</s>"];

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        (next_random(&mut self.0) % n as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<'a, T: ?Sized>(&mut self, of: &[&'a T]) -> &'a T {
        of[self.below(of.len())]
    }

    fn text(&mut self) -> String {
        let deep = "[".repeat(300) + &"]".repeat(300);
        let long = "n".repeat(80);
        let texts = [
            "Hi",
            " ",
            "\n",
            "\t",
            "é",
            "😀",
            "get_weather",
            " get_weather",
            "get_weather\n",
            "get weather",
            "ns.tool",
            "{",
            "}",
            "\"",
            "\\",
            "{}",
            r#"{"city": "Paris"}"#,
            r#"{"city":"Par"#,
            "[1, 2",
            "null",
            "1e999",
            r#""\ud800""#,
            "\u{0}",
            "\u{a0}",
            "\u{2028}",
            "[TOOL_CALLS]",
            "</s>",
            &deep,
            &long,
        ];
        (0..1 + self.below(3)).map(|_| self.pick(&texts)).collect()
    }

    /// What the model writes in one turn: mostly text and the markers the parser knows, in any order,
    /// or a call that makes sense, and now and then a byte that is no text by itself.
    fn output(&mut self, rig: &Rig) -> Vec<u32> {
        let mut out = vec![];
        for _ in 0..self.below(9) {
            match self.below(10) {
                0..=3 => out.push(rig.tok_id(self.pick(&MARKERS))),
                4 => {
                    let call = ["[TOOL_CALLS]", self.pick(&["get_weather", " now", "a b"]), "[ARGS]", self.pick(&["{}", r#"{"a": [1, "x"]}"#, ""])];
                    out.extend(rig.ids(&call));
                }
                5 => out.push(rig.byte(self.pick(&[&0xC3u8, &0xF0, &0x9F, &b' ']).to_owned())),
                _ => {
                    let text = self.text();
                    out.extend(rig.tok_text(&text));
                }
            }
        }
        if self.chance(70) {
            out.push(rig.tok_id("</s>"));
        }
        out
    }
}

const TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
                         {"type": "function", "function": {"name": "now", "parameters": {}}}]"#;

/// The message a client keeps of an answer: as it came, or as clients rebuild it.
fn kept(dice: &mut Dice, mut message: Value) -> Value {
    let m = message.as_object_mut().unwrap();
    if dice.chance(50) {
        // The standard fields only.
        m.remove("reasoning");
        m.remove("reasoning_content");
    }
    if m["content"].is_null() {
        match dice.below(3) {
            0 => drop(m.insert("content".into(), json!(""))),
            1 => drop(m.remove("content")),
            _ => {}
        }
    } else if dice.chance(20) {
        let text = m["content"].take();
        m.insert("content".into(), if text == "" { Value::Null } else { json!([{"type": "text", "text": text}]) });
    }
    if dice.chance(30) {
        for name in ["refusal", "audio", "function_call", "tool_calls"] {
            m.entry(name).or_insert(Value::Null);
        }
    } else if dice.chance(20) {
        m.entry("tool_calls").or_insert(json!([]));
    }
    message
}

/// One conversation of a few turns; the number of tool calls the model made in it.
async fn conversation(rig: &Rig, seed: u64) -> usize {
    let mut dice = Dice(seed);
    let mut messages = vec![json!({"role": "user", "content": "q"})];
    let (mut calls_made, mut said) = (0, vec![]);
    for turn in 0..4 {
        let mut request = json!({"model": "spark", "messages": messages, "max_tokens": 1 + dice.below(2_000)});
        let r = request.as_object_mut().unwrap();
        if dice.chance(80) {
            r.insert("tools".into(), serde_json::from_str(TOOLS).unwrap());
            let named = json!({"type": "function", "function": {"name": "now"}});
            if let Some(choice) = [None, Some(json!("auto")), Some(json!("none")), Some(json!("required")), Some(named)][dice.below(5)].take() {
                r.insert("tool_choice".into(), choice);
            }
        }
        if dice.chance(20) {
            r.insert("parallel_tool_calls".into(), json!(false));
        }
        if dice.chance(20) {
            r.insert("stop".into(), json!(["Hi", "}"]));
        }
        let output = dice.output(rig);
        said.push(rig.show(&output));
        let steps = 1 + dice.below(4);
        rig.source.script(output.chunks(steps).map(<[u32]>::to_vec).collect());
        let shown = format!("seed {seed}, turn {turn}: {request}\nafter {said:#?}");
        let message = if dice.chance(50) {
            let (status, v) = rig.post(&request.to_string()).await;
            assert_eq!(status, 200, "{v}\n{shown}");
            v["choices"][0]["message"].clone()
        } else {
            request["stream"] = json!(true);
            let (status, _, text) = call(&rig.app, chat(&request.to_string())).await;
            assert_eq!(status, 200, "{text}\n{shown}");
            let a = assemble(&chunks_of(&sse_events(&text)));
            let mut m = json!({"role": "assistant", "content": a.content});
            if !a.reasoning.is_empty() {
                m["reasoning"] = json!(a.reasoning);
            }
            if !a.tool_calls.is_empty() {
                let call = |(id, name, arguments): &(String, String, String)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
                m["tool_calls"] = a.tool_calls.iter().map(call).collect();
            }
            m
        };
        // A client that runs the calls answers each of them, in any order.
        let mut results: Vec<Value> = message["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|c| {
                let mut result = json!({"role": "tool", "tool_call_id": c["id"], "content": "22"});
                if dice.chance(50) {
                    result["name"] = c["function"]["name"].clone();
                }
                result
            })
            .collect();
        calls_made += results.len();
        if results.len() > 1 && dice.chance(50) {
            results.reverse();
        }
        messages.push(kept(&mut dice, message));
        let answered = !results.is_empty();
        messages.append(&mut results);
        if !answered || dice.chance(50) {
            messages.push(json!({"role": "user", "content": "go on"}));
        }
    }
    calls_made
}

#[tokio::test]
async fn whatever_the_model_writes_can_be_sent_back() {
    let conversations: u64 = std::env::var("SPARKPLUG_ROUNDTRIPS").ok().map_or(1_500, |n| n.parse().expect("a number of conversations"));
    let context = || EngineOptions { max_context: 1 << 16, ..Default::default() };
    let mut calls = 0;
    for (i, reasoning_field) in [ReasoningField::Reasoning, ReasoningField::Both].into_iter().enumerate() {
        let stream_granularity = [StreamGranularity::Step, StreamGranularity::Token][i];
        let rig = scripted_over(ServerConfig { reasoning_field, stream_granularity, ..server_config() }, context());
        for seed in (i as u64..conversations).step_by(2) {
            calls += conversation(&rig, seed).await;
        }
    }
    println!("{conversations} conversations, {calls} tool calls");
    assert!(calls as u64 > conversations, "{calls} tool calls in {conversations} conversations show little");
}

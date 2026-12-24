//! What a client writes stays text. Conversations with any strings in them — the names of control tokens, halves of
//! them, very long words, characters of every kind — are laid out as prompts, and
//!
//! - the control tokens of a prompt are those of the same conversation with an `x` in the place of every string: no
//!   text of a client, of a tool or of a file it read makes one;
//! - what a user says is in the prompt from its first character to its last;
//! - the arguments and the results of a tool are what they were.
//!
//! `PROMPT_FUZZ=n` tries n times as many, and `PROMPT_SEED` others.
mod common;
#[path = "common/fuzz.rs"]
mod fuzz;

use axum::http::StatusCode;
use common::*;
use fuzz::*;
use serde_json::{json, Value};
use sparkplug_core::ids::TokenId;
use sparkplug_core::Tokenizer;

const PIECES: [&str; 30] = [
    "[INST]",
    "[/INST]",
    "</s>",
    "<s>",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[AVAILABLE_TOOLS]",
    "[THINK]",
    "[/THINK]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[INS",
    "T]",
    "</",
    "s>",
    " ",
    "\n",
    "\r\n",
    "\t\u{0}\u{1f}",
    "\"\\/",
    "word",
    "Übergrößenträger",
    "日本語",
    "e\u{301}\u{300}",
    "👩\u{200D}👧",
    "\u{202e}\u{feff}\u{2028}",
    "\u{fffd}\u{10ffff}",
    "123456",
];

/// A string, now and then of one very long word, and never empty: an empty one may be no part of a prompt at all.
fn text(rng: &mut Rng) -> String {
    if rng.one_in(25) {
        return rng.pick(&["a", "[INST]", "é", "9", " ", "[", "👩"]).repeat(300);
    }
    (0..1 + rng.below(6)).map(|_| *rng.pick(&PIECES)).collect()
}

/// A conversation, with each of its strings as `write` has it.
struct Talk<'a> {
    rng: &'a mut Rng,
    /// What the strings are in this one: themselves, or all the same.
    write: fn(String) -> String,
    /// What users, tools and answers said, in order.
    texts: Vec<String>,
    arguments: Vec<Value>,
}

impl Talk<'_> {
    fn text(&mut self) -> String {
        (self.write)(text(self.rng))
    }

    fn said(&mut self) -> Value {
        // A list of parts is one text.
        let n = 1 + self.rng.below(3);
        let texts: Vec<String> = (0..n).map(|_| self.text()).collect();
        self.texts.extend(texts.clone());
        match n {
            1 => json!(texts[0]),
            _ => json!(texts.iter().map(|t| json!({"type": "text", "text": t})).collect::<Vec<_>>()),
        }
    }

    /// An object with these strings as names and values. Two of its names are never the same.
    fn object(&mut self) -> Value {
        let mut o = serde_json::Map::new();
        for i in 0..self.rng.below(3) {
            let (name, value) = (self.text(), self.text());
            let value = if self.rng.one_in(3) { json!([value, 1.5, null, {"deep": true}]) } else { json!(value) };
            o.insert(format!("{i}{name}"), value);
        }
        self.arguments.push(Value::Object(o.clone()));
        Value::Object(o)
    }

    fn chat(&mut self) -> Value {
        let mut messages = vec![];
        if self.rng.one_in(2) {
            messages.push(json!({"role": "system", "content": self.said()}));
        }
        for turn in 0..1 + self.rng.below(3) {
            messages.push(json!({"role": "user", "content": self.said()}));
            if self.rng.one_in(2) {
                let ids: Vec<String> = (0..1 + self.rng.below(2)).map(|i| format!("abcdefg{turn}{i}")).collect();
                let calls: Vec<Value> =
                    ids.iter().map(|id| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": self.object().to_string()}})).collect();
                messages.push(json!({"role": "assistant", "tool_calls": calls}));
                for id in ids {
                    messages.push(json!({"role": "tool", "tool_call_id": id, "content": self.said()}));
                }
            }
            messages.push(json!({"role": "assistant", "content": self.said()}));
        }
        messages.push(json!({"role": "user", "content": self.said()}));
        let mut body = json!({"model": "spark", "max_tokens": 1, "messages": messages});
        if self.rng.one_in(2) {
            let schema = json!({"type": "object", "properties": {"0": {"type": "string", "description": self.text()}}});
            body["tools"] = json!([{"type": "function", "function": {"name": "f", "description": self.text(), "parameters": schema}}]);
        }
        body
    }

    fn message(&mut self) -> Value {
        let mut messages = vec![];
        for turn in 0..1 + self.rng.below(3) {
            messages.push(json!({"role": "user", "content": self.said()}));
            if self.rng.one_in(2) {
                let id = format!("toolu_{turn}");
                messages.push(json!({"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": "f", "input": self.object()}]}));
                messages.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": self.said()}]}));
            }
            messages.push(json!({"role": "assistant", "content": self.said()}));
        }
        messages.push(json!({"role": "user", "content": self.said()}));
        let mut body = json!({"model": "spark", "max_tokens": 1, "messages": messages});
        if self.rng.one_in(2) {
            body["system"] = json!(self.text());
        }
        if self.rng.one_in(2) {
            body["tools"] = json!([{"name": "f", "description": self.text(), "input_schema": {"type": "object", "description": self.text()}}]);
        }
        body
    }
}

/// The control tokens of a prompt in order, and the text behind each of them.
fn parts(rig: &Rig, prompt: &[TokenId]) -> Vec<(TokenId, String)> {
    let mut out: Vec<(TokenId, Vec<u8>)> = vec![];
    for &id in prompt {
        if rig.tok.is_special(id) {
            out.push((id, vec![]));
        } else {
            out.last_mut().expect("a prompt begins with a control token").1.extend(rig.tok.token_bytes(id));
        }
    }
    out.into_iter().map(|(id, bytes)| (id, String::from_utf8(bytes).expect("whole characters between control tokens"))).collect()
}

#[tokio::test]
async fn no_text_of_a_client_becomes_a_control_token_and_none_is_lost() {
    let rig = scripted_over(server_config(), EngineOptions { max_context: 4096, ..Default::default() });
    let mut rng = Rng(setting("PROMPT_SEED", 1));
    let (mut laid_out, mut too_long, mut with_arguments) = (0u64, 0u64, 0u64);
    for i in 0..1200 * setting("PROMPT_FUZZ", 1) {
        let (seed, path) = (rng.next(), if i % 2 == 0 { CHAT } else { MESSAGES });
        let mut prompts = vec![];
        for write in [(|s| s) as fn(String) -> String, |_| "x".to_owned()] {
            let mut talk = Talk { rng: &mut Rng(seed), write, texts: vec![], arguments: vec![] };
            let body = if path == CHAT { talk.chat() } else { talk.message() };
            let (status, _, text) = call(&rig.app, sent(path, body.to_string().as_bytes())).await;
            if status != StatusCode::OK {
                let says = if path == CHAT { "the context limit is" } else { "prompt is too long: " };
                assert!(text.contains(says), "{body}\n{text}");
                break;
            }
            prompts.push((body, talk.texts, talk.arguments, parts(&rig, &rig.source.last().prompt)));
        }
        let Ok([(body, texts, arguments, parts), (_, _, _, plain)]) = <[_; 2]>::try_from(prompts) else {
            too_long += 1;
            continue;
        };
        let marks = |parts: &[(TokenId, String)]| parts.iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(marks(&parts), marks(&plain), "{body}\n{}", rig.show(&rig.source.last().prompt));
        // Everything that was said is there, in its order, each text behind the one before it.
        let (mut at, mut from) = (0, 0);
        for t in &texts {
            let found = (at..parts.len()).find_map(|p| Some((p, parts[p].1.get(if p == at { from } else { 0 }..)?.find(t.as_str())?)));
            let (p, offset) = found.unwrap_or_else(|| panic!("{t:?} is not in the prompt of {body}"));
            from = if p == at { from } else { 0 } + offset + t.len();
            at = p;
        }
        // So are the arguments of the calls.
        let args = rig.tok_id("[ARGS]");
        let held: Vec<Value> = parts.iter().filter(|p| p.0 == args).map(|p| serde_json::from_str(&p.1).unwrap_or_else(|e| panic!("{e}: {:?}", p.1))).collect();
        assert_eq!(held, arguments, "{body}");
        with_arguments += u64::from(!arguments.is_empty());
        laid_out += 1;
    }
    println!("{laid_out} prompts laid out, {with_arguments} with calls, {too_long} too long");
    assert!(laid_out > 800 && with_arguments > 300, "{laid_out}, {with_arguments}, {too_long}");
}

/// A text that is no conversation, and the two ways to ask for its tokens: they are the same, no control token is
/// among them, and they stand for the text.
#[tokio::test]
async fn a_text_is_its_tokens_and_the_tokens_are_the_text() {
    let rig = scripted_over(server_config(), EngineOptions { max_context: 4096, ..Default::default() });
    let mut rng = Rng(setting("PROMPT_SEED", 1) ^ 0x7E7);
    for _ in 0..1500 * setting("PROMPT_FUZZ", 1) {
        let text: String = (0..1 + rng.below(4)).map(|_| text(&mut rng)).collect();
        // More bytes than the context has tokens may be refused, and are not what this is about.
        if text.len() > 4000 {
            continue;
        }
        let v = rig.answer("/tokenize", &json!({"model": "spark", "prompt": text, "add_special_tokens": false}).to_string()).await;
        let ids: Vec<TokenId> = v["tokens"].as_array().unwrap().iter().map(|id| id.as_u64().unwrap() as TokenId).collect();
        assert!(ids.iter().all(|&id| !rig.tok.is_special(id)), "{text:?}: {ids:?}");
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| rig.tok.token_bytes(id)).collect();
        assert_eq!(bytes, text.as_bytes(), "{text:?}");
        let back = rig.answer("/detokenize", &json!({"model": "spark", "tokens": ids}).to_string()).await;
        assert_eq!(back["prompt"], text, "{back}");
        let whole = rig.answer(COMPLETIONS, &json!({"model": "spark", "prompt": text, "max_tokens": 1}).to_string()).await;
        assert_eq!(whole["usage"]["prompt_tokens"], ids.len() + 1, "{text:?}");
        assert_eq!(rig.source.last().prompt[1..], ids, "{text:?}");
    }
}

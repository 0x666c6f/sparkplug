//! What a model says must not depend on the steps it says it in. Random answers — control tokens in any order, names
//! and arguments that end anywhere, bytes that are no character — are played in one step, token by token, byte by
//! byte and cut at random, to every endpoint, in one piece and as a stream. All of them have to say the same.
//!
//! What that is, a second reader of the test's own decides, written from the diagram in `parser.rs`. No text is lost,
//! none comes twice, and no control token comes back as text.
//!
//! `STREAM_FUZZ=n` plays n times as many answers, and `STREAM_SEED` others.
mod common;
#[path = "common/fuzz.rs"]
mod fuzz;

use axum::http::StatusCode;
use common::*;
use fuzz::*;
use serde_json::{json, Value};
use sparkplug_core::ids::TokenId;
use sparkplug_core::Tokenizer;

/// What the control tokens of an answer are, and pieces of text that look like them.
const TEXTS: [&str; 16] = [
    "It is four.",
    " ",
    "\n\n",
    "f",
    "get_weather",
    " f\n",
    "{\"city\": \"Kyiv\"}",
    "{\"a\": [1, 2",
    "}",
    "[TOOL_CALLS]",
    "[ARGS]",
    "</s>",
    "STOP",
    "STO",
    "é😀",
    "e\u{301}",
];
/// Objects, what is none, and what one reader of JSON takes for an object and another does not.
const ARGUMENTS: [&str; 15] = [
    "{}",
    "{\"city\": \"Kyiv\"}",
    "{\"city\": \"Kyiv\"}",
    "",
    " \n",
    "\n{\"a\": 1} ",
    "{\"a\": ",
    "[1]",
    "no",
    "{\"a\": NaN}",
    "{\"a\": -Infinity}",
    "{\"a\": 1e999}",
    "{\"a\": \"\\ud83d\"}",
    "{\"a\": 1, \"a\": 2}",
    "{\"a\": 123456789012345678901234567890}",
];
/// Characters in pieces, and bytes that are in no character.
const BYTES: [&[u8]; 9] = [b"\xc3", b"\xa9", b"\xf0\x9f", b"\x98\x80", b"\xf0", b"\xff", b"\xed\xa0\x80", b"\xe2\x82", b"\xc0\xaf"];
const MARKS: [&str; 6] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_CALLS]", "</s>"];
/// Control tokens that no answer has: they are nothing.
const STRAYS: [&str; 5] = ["[INST]", "<s>", "<pad>", "[/TOOL_RESULTS]", "<unk>"];

/// The tokens of an answer.
fn answer(rig: &Rig, rng: &mut Rng) -> Vec<TokenId> {
    let mut ids = vec![];
    if rng.one_in(3) {
        ids.push(rig.tok_id("[THINK]"));
    }
    // Often a call as a model makes one: at random they would be rare.
    for _ in 0..rng.below(9) {
        match rng.below(10) {
            0..=2 => ids.extend(rig.tok_text(rng.pick(&TEXTS))),
            3 | 4 => rng.pick(&BYTES).iter().for_each(|b| ids.push(rig.byte(*b))),
            5 | 6 => ids.push(rig.tok_id(rng.pick(&MARKS[..5]))),
            7 => ids.push(rig.tok_id(rng.pick(&STRAYS))),
            _ => {
                ids.push(rig.tok_id("[TOOL_CALLS]"));
                ids.extend(rig.tok_text(rng.pick(&["f", "get_weather", " f ", "", "\n", "é"])));
                ids.push(rig.tok_id("[ARGS]"));
                ids.extend(rig.tok_text(rng.pick(&ARGUMENTS)));
            }
        }
    }
    if !rng.one_in(3) {
        ids.push(rig.tok_id("</s>"));
    }
    if ids.is_empty() || rng.one_in(8) {
        // What follows the end is not said any more.
        ids.extend(rig.tok_text("late"));
    }
    ids
}

/// `ids` in steps, cut by chance.
fn cut(rng: &mut Rng, ids: &[TokenId]) -> Vec<Vec<TokenId>> {
    let mut steps = vec![vec![]];
    for &id in ids {
        steps.last_mut().unwrap().push(id);
        if rng.one_in(2) {
            steps.push(vec![]);
        }
    }
    steps.retain(|s| !s.is_empty());
    steps
}

/// What a chat makes of an answer.
#[derive(Debug, Default, PartialEq)]
struct Read {
    content: String,
    reasoning: String,
    calls: Vec<(String, String)>,
    finish: String,
}

/// The second reader. It collects the bytes between two control tokens that count and decodes them at once.
fn read(rig: &Rig, ids: &[TokenId]) -> Read {
    #[derive(Clone, Copy, PartialEq)]
    enum In {
        Content,
        Reasoning,
        Name,
        Arguments,
        /// The arguments of a call that has no name.
        Nothing,
    }
    let mark = |name: &str| rig.tok_id(name);
    let end = ids.iter().position(|&id| id == mark("</s>"));
    let (mut r, mut state, mut bytes) = (Read::default(), In::Content, Vec::<u8>::new());
    // Each token that counts and the state it leads to, and the end, which is in no state.
    let said = &ids[..end.unwrap_or(ids.len())];
    for id in said.iter().map(|id| Some(*id)).chain([None]) {
        let next = match (state, id) {
            (_, Some(id)) if id == mark("[TOOL_CALLS]") => Some(In::Name),
            (In::Content, Some(id)) if id == mark("[THINK]") => Some(In::Reasoning),
            (In::Reasoning, Some(id)) if id == mark("[/THINK]") => Some(In::Content),
            (In::Name, Some(id)) if id == mark("[ARGS]") => Some(In::Arguments),
            (_, Some(id)) => {
                bytes.extend(rig.tok.token_bytes(id));
                continue;
            }
            (_, None) => None,
        };
        let text = String::from_utf8_lossy(&std::mem::take(&mut bytes)).into_owned();
        let mut to = next;
        match state {
            In::Content => r.content += &text,
            In::Reasoning => r.reasoning += &text,
            In::Arguments => r.calls.last_mut().unwrap().1 += &text,
            In::Nothing => {}
            In::Name => {
                let name = text.trim();
                // Half a name, where the answer was cut, is no call.
                let whole = id.is_some() || end.is_some();
                if name.is_empty() {
                    to = to.map(|to| if to == In::Arguments { In::Nothing } else { to });
                } else if whole {
                    r.calls.push((name.into(), if next == Some(In::Arguments) { "" } else { "{}" }.into()));
                }
            }
        }
        state = to.unwrap_or(state);
    }
    // A call counts also where the budget cut it (API_AND_CLI.md §6.5).
    r.finish = match end {
        _ if !r.calls.is_empty() => "tool_calls",
        None => "length",
        Some(_) => "stop",
    }
    .into();
    r
}

fn tools() -> Value {
    let function = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}});
    json!([function("f"), function("get_weather")])
}

/// What `/v1/responses` says, from its items.
fn items(output: &[Value]) -> Value {
    json!(output
        .iter()
        .map(|item| match item["type"].as_str().unwrap() {
            "function_call" => json!([item["name"], item["arguments"], item["status"]]),
            kind => json!([kind, item["content"][0]["text"], item["status"]]),
        })
        .collect::<Vec<_>>())
}

/// The answer to `body`, played in these steps, in one piece and as a stream.
async fn both(rig: &Rig, path: &str, body: &Value, steps: &[Vec<TokenId>]) -> Value {
    let mut forms = vec![];
    for streamed in [false, true] {
        rig.source.script(steps.to_vec());
        let mut body = body.clone();
        body["stream"] = json!(streamed);
        let (status, _, text) = call(&rig.app, sent(path, body.to_string().as_bytes())).await;
        assert_eq!(status, StatusCode::OK, "{body}\n{text}");
        forms.push(match (path, streamed) {
            ("/v1/responses", false) => {
                let v: Value = serde_json::from_str(&text).unwrap();
                json!([items(v["output"].as_array().unwrap()), v["status"], v["usage"]])
            }
            ("/v1/responses", true) => {
                let events = response_events(&text);
                let last = &events.last().unwrap()["response"];
                json!([items(&assembled_items(&events)), last["status"], last["usage"]])
            }
            _ => said(path, streamed, &text),
        });
    }
    let [whole, stream] = <[Value; 2]>::try_from(forms).unwrap();
    assert_eq!(whole, stream, "{path}, whole and streamed: {}", rig.show(&steps.concat()));
    whole
}

async fn everywhere(rig: &Rig, bodies: &[(&str, Value); 4], steps: &[Vec<TokenId>]) -> [Value; 4] {
    let mut said = [const { Value::Null }; 4];
    for (said, (path, body)) in said.iter_mut().zip(bodies) {
        *said = both(rig, path, body, steps).await;
    }
    said
}

/// Every way to cut one answer: all at once, token by token, and twice by chance.
fn cuts(rng: &mut Rng, ids: &[TokenId]) -> [Vec<Vec<TokenId>>; 4] {
    [vec![ids.to_vec()], ids.iter().map(|id| vec![*id]).collect(), cut(rng, ids), cut(rng, ids)]
}

#[tokio::test]
async fn an_answer_is_the_same_in_whatever_steps_it_comes() {
    let rig = scripted(server_config());
    let mut rng = Rng(setting("STREAM_SEED", 1));
    let chat = json!({"model": "spark", "max_tokens": 1000, "tools": tools(), "messages": [{"role": "user", "content": "hi"}]});
    let own = tools().as_array().unwrap().iter().map(|t| json!({"name": t["function"]["name"], "input_schema": {"type": "object"}})).collect::<Vec<_>>();
    let message = json!({"model": "spark", "max_tokens": 1000, "tools": own, "messages": [{"role": "user", "content": "hi"}]});
    let flat = tools().as_array().unwrap().iter().map(|t| json!({"type": "function", "name": t["function"]["name"], "parameters": {}})).collect::<Vec<_>>();
    let response = json!({"model": "spark", "max_output_tokens": 1000, "tools": flat, "input": "hi"});
    let completion = json!({"model": "spark", "max_tokens": 1000, "prompt": "hi"});
    let bodies = [(CHAT, chat), (MESSAGES, message), ("/v1/responses", response), (COMPLETIONS, completion)];
    let (mut answers, mut calls, mut reasoned, mut broken) = (0u64, 0usize, 0u64, 0u64);
    for _ in 0..900 * setting("STREAM_FUZZ", 1) {
        let ids = answer(&rig, &mut rng);
        let want = read(&rig, &ids);
        let shown = rig.show(&ids);
        let mut first: Option<[Value; 4]> = None;
        for steps in cuts(&mut rng, &ids) {
            let got = everywhere(&rig, &bodies, &steps).await;
            let functions: Vec<Value> = want.calls.iter().map(|(name, arguments)| json!({"name": name, "arguments": arguments})).collect();
            assert_eq!(got[0], json!([[want.content, want.reasoning, functions, want.finish]]), "{shown}, in {steps:?}");
            assert_eq!(&got, first.get_or_insert_with(|| got.clone()), "{shown}, in {steps:?}");
        }
        // The same text in other tokens, a byte in each, so that a piece may end anywhere. Only the counts differ.
        let bytes = |id: TokenId| match rig.tok.is_special(id) {
            true => vec![vec![id]],
            false => rig.tok.token_bytes(id).iter().map(|b| vec![rig.byte(*b)]).collect(),
        };
        let steps: Vec<Vec<TokenId>> = ids.iter().flat_map(|id| bytes(*id)).collect();
        let [mut first, mut got] = [first.unwrap(), everywhere(&rig, &bodies, &steps).await];
        for form in [&mut first, &mut got] {
            (form[1]["out"], form[2][2]) = (Value::Null, Value::Null);
        }
        assert_eq!(got, first, "{shown}, byte by byte");
        // The texts of the others are the same ones.
        let [_, message, response, completion] = first;
        let blocks = |name: &str| message["content"].as_array().unwrap().iter().filter_map(|b| b[name].as_str()).collect::<String>();
        assert_eq!((blocks("text"), blocks("thinking")), (want.content.clone(), want.reasoning.clone()), "{shown}");
        let of = |kind: &str| response[0].as_array().unwrap().iter().filter(|i| i[0] == kind).filter_map(|i| i[1].as_str()).collect::<String>();
        assert_eq!((of("message"), of("reasoning")), (want.content.clone(), want.reasoning.clone()), "{shown}");
        let end = ids.iter().position(|id| *id == rig.tok_id("</s>")).unwrap_or(ids.len());
        let all: Vec<u8> = ids[..end].iter().flat_map(|id| rig.tok.token_bytes(*id)).collect();
        assert_eq!(completion[0][0], *String::from_utf8_lossy(&all), "a text without markup: {shown}");
        answers += 1;
        calls += want.calls.len();
        reasoned += u64::from(!want.reasoning.is_empty());
        broken += u64::from(std::str::from_utf8(&all).is_err());
    }
    println!("{answers} answers in 5 cuts on 4 endpoints in 2 forms: {calls} calls, {reasoned} with reasoning, {broken} with broken characters");
    assert!(calls > 300 && reasoned > 50 && broken > 100, "{calls}, {reasoned}, {broken}");
}

/// Stop strings end the content of an answer at the first of them, wherever the steps are cut. Behind reasoning and
/// in the arguments of a call they are text.
#[tokio::test]
async fn a_stop_string_ends_an_answer_at_the_same_place_in_whatever_steps_it_comes() {
    let rig = scripted(server_config());
    let mut rng = Rng(setting("STREAM_SEED", 1) ^ 0x5709);
    let (mut stopped, mut went_on) = (0u64, 0u64);
    for _ in 0..450 * setting("STREAM_FUZZ", 1) {
        // Few letters, so that beginnings of a stop string abound.
        let word = |rng: &mut Rng, most: usize| (0..1 + rng.below(most)).map(|_| *rng.pick(&["a", "a", "b", "é", "😀", " "])).collect::<String>();
        let stops: Vec<String> = (0..1 + rng.below(4)).map(|_| word(&mut rng, 5)).collect();
        let text = word(&mut rng, 24);
        let mut ids = if rng.one_in(3) { rig.ids(&["[THINK]", &word(&mut rng, 6), "[/THINK]"]) } else { vec![] };
        // Every character as its bytes, or as the tokens of the text.
        match rng.below(2) {
            0 => ids.extend(rig.tok_text(&text)),
            _ => text.bytes().for_each(|b| ids.push(rig.byte(b))),
        }
        ids.push(rig.tok_id("</s>"));
        // The answer ends with the token that completes one of them. If it completes several, the one that begins
        // first counts, and of those the one that is named first.
        let own = ids.iter().rposition(|id| *id == rig.tok_id("[/THINK]")).map_or(0, |i| i + 1);
        let mut so_far = vec![];
        let hit = ids[own..].iter().find_map(|id| {
            so_far.extend(rig.tok.token_bytes(*id));
            let said = String::from_utf8_lossy(&so_far);
            stops.iter().enumerate().filter_map(|(i, s)| Some((said.find(s.as_str())?, i))).min()
        });
        let content = &text[..hit.map_or(text.len(), |(at, _)| at)];
        let which = hit.map_or(Value::Null, |(_, i)| json!(stops[i]));
        let base = json!({"model": "spark", "max_tokens": 1000, "messages": [{"role": "user", "content": "hi"}]});
        let with = |name: &str| {
            let mut b = base.clone();
            b[name] = json!(stops);
            b
        };
        let prompt = json!({"model": "spark", "max_tokens": 1000, "prompt": "hi", "stop": stops});
        for steps in cuts(&mut rng, &ids) {
            let chat = both(&rig, CHAT, &with("stop"), &steps).await;
            assert_eq!((&chat[0][0], &chat[0][3]), (&json!(content), &json!("stop")), "{stops:?} in {text:?}, in {steps:?}");
            let mut m = both(&rig, MESSAGES, &with("stop_sequences"), &steps).await;
            let texts: String = m["content"].as_array().unwrap().iter().filter_map(|b| b["text"].as_str()).collect();
            let reason = if hit.is_some() { "stop_sequence" } else { "end_turn" };
            assert_eq!((texts.as_str(), m["stop"].take()), (content, json!([reason, which])), "{stops:?} in {text:?}, in {steps:?}");
            both(&rig, COMPLETIONS, &prompt, &steps).await;
        }
        *(if hit.is_some() { &mut stopped } else { &mut went_on }) += 1;
    }
    println!("{stopped} answers stopped, {went_on} went on");
    assert!(stopped > 100 && went_on > 50, "{stopped}, {went_on}");
}

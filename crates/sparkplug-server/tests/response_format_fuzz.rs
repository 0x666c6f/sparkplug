//! Structured output with random schemas and samplings, over HTTP and the real engine, in the chat format of each
//! of the three models: whatever is asked for, an answer that ends conforms, an answer that is cut has begun
//! like one that conforms, and a schema that cannot be kept is refused with the reason. Neither the requests
//! beside it nor drafts change an answer, and an answer that is held to something changes none beside it.
//!
//! The model is random as well: it likes to say something that is not allowed in nearly every step. Whether a
//! text conforms is judged by the validator of the grammar's tests, which shares no code with the grammar.
//!
//! `STRUCTURED_FUZZ=n` asks for n times as many, and `STRUCTURED_SEED` for others.
mod common;
#[path = "common/judge.rs"]
mod judge;
#[path = "common/models.rs"]
mod models;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::*;
use judge::common::{document, should_accept, Rng};
use judge::tagged::parameters;
use models::*;
use serde_json::{json, Map, Value};
use sparkplug_core::Tokenizer;
use sparkplug_grammar as rules;
use sparkplug_server::{Grammar, ServerConfig};

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

/// What an answer is held to.
#[derive(Debug, Clone)]
enum Held {
    /// Nothing: it is there to be left alone.
    Free,
    Text(Value),
    /// The arguments of tools that are all strict, by name.
    Calls(Vec<(String, Value)>),
}

struct Case {
    held: Held,
    body: Value,
}

/// Gives the strings of a schema a length at most. A random model does not come to the end of others: between
/// tags it would have to spell a whole tag by chance.
fn bound(schema: &mut Value) {
    match schema {
        Value::Array(items) => items.iter_mut().for_each(bound),
        Value::Object(members) => {
            let is_string = |kind: &Value| kind == "string" || kind.as_array().is_some_and(|kinds| kinds.iter().any(|kind| kind == "string"));
            if members.get("type").is_some_and(is_string) && !members.contains_key("maxLength") {
                let least = members.get("minLength").and_then(Value::as_u64).unwrap_or(0);
                members.insert("maxLength".into(), json!(least + 6));
            }
            members.iter_mut().filter(|(name, _)| !["const", "enum", "required"].contains(&name.as_str())).for_each(|(_, schema)| bound(schema));
        }
        _ => {}
    }
}

/// An empty list of `items` is no Draft 7, and Mistral's template refuses a tool with parameters that are none.
/// The grammar has no such scruples.
fn by_the_book(schema: &mut Value) {
    match schema {
        Value::Array(items) => items.iter_mut().for_each(by_the_book),
        Value::Object(members) => {
            if let Some(items) = members.get_mut("items").filter(|items| **items == json!([])) {
                *items = json!([{}]);
            }
            members.values_mut().for_each(by_the_book);
        }
        _ => {}
    }
}

/// Parameters of a sampler, sensible ones and others.
fn sampling(rng: &mut Rng, model: &Model, body: &mut Map<String, Value>) {
    let mut set = |name: &str, value: Value| drop(body.insert(name.into(), value));
    set("temperature", json!(rng.pick(&[0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.5, 2.0])));
    for (name, one_in, values) in [
        ("top_k", 3, &[1.0, 2.0, 5.0, 40.0, 300.0][..]),
        ("top_p", 3, &[0.05, 0.5, 0.9, 1.0]),
        ("min_p", 3, &[0.0, 0.01, 0.1, 0.6]),
        ("repetition_penalty", 4, &[0.8, 1.1, 1.5]),
        ("presence_penalty", 5, &[-1.0, 0.5, 2.0]),
        ("frequency_penalty", 5, &[-0.5, 0.5, 2.0]),
    ] {
        if rng.one_in(one_in) {
            let value = *rng.pick(values);
            set(name, if name == "top_k" { json!(value as u32) } else { json!(value) });
        }
    }
    let mut bias = Map::new();
    // It has to come to an end some time: of its reasoning, of a call, of a string and what is around it.
    if !rng.one_in(8) {
        let marks = model.marks().into_iter().zip([6, 2, 6, 6]).filter_map(|(mark, by)| Some((mark?, by)));
        let ends = ["\"", "]", "}"].map(|end| (model.token(end), 4));
        bias.extend(marks.chain(ends).map(|(id, by)| (id.to_string(), json!(by))));
    }
    // What it insists on, or will not hear of, is what has to come as well as anything else.
    if rng.one_in(3) {
        for _ in 0..1 + rng.below(20) {
            let by = *rng.pick(&[-100, -10, -3, 3, 10, 100]);
            bias.insert(rng.below(model.tok.vocab_size() as usize).to_string(), json!(by));
        }
    }
    set("logit_bias", Value::Object(bias));
}

fn case(rng: &mut Rng, model: &Model) -> Case {
    let words: Vec<&str> = (0..1 + rng.below(4)).map(|_| *rng.pick(&["the", "a queue", "Hello", "12", "slots", "is", "?"])).collect();
    let mut body = Map::new();
    body.insert("model".into(), json!("spark"));
    body.insert("messages".into(), json!([{"role": "user", "content": words.join(" ")}]));
    body.insert("seed".into(), json!(rng.next() >> 12));
    // Between tags the same call takes more tokens.
    body.insert("max_tokens".into(), json!(20 + rng.below(if model.grammar.is_some() { 440 } else { 220 })));
    sampling(rng, model, &mut body);
    let schema = |rng: &mut Rng, of: fn(&mut Rng) -> Value| loop {
        let mut schema = of(rng);
        by_the_book(&mut schema);
        if !rng.one_in(5) {
            bound(&mut schema);
        }
        // The prompt has it as well, and up to three of them.
        if schema.to_string().len() < 1000 {
            return schema;
        }
    };
    let held = match rng.below(12) {
        0 | 1 => {
            match rng.below(4) {
                0 => drop(body.insert("ignore_eos".into(), json!(true))),
                1 => {
                    let parameters = schema(rng, document);
                    body.insert("tools".into(), json!([{"type": "function", "function": {"name": "f", "parameters": parameters}}]));
                }
                _ => {}
            }
            Held::Free
        }
        2 => {
            body.insert("response_format".into(), json!({"type": "json_object"}));
            Held::Text(json!({"type": "object"}))
        }
        3..=6 => {
            let schema = schema(rng, document);
            let strict = rng.pick(&[json!(true), json!(false), json!(null)]).clone();
            body.insert("response_format".into(), json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": strict}}));
            Held::Text(schema)
        }
        _ => {
            let names = ["get", "get_all", "now", "ns.tool-7"];
            let tools: Vec<(String, Value)> = names[..1 + rng.below(3)].iter().map(|name| (name.to_string(), schema(rng, parameters))).collect();
            let list = tools.iter().map(|(name, schema)| json!({"type": "function", "function": {"name": name, "strict": true, "parameters": schema}}));
            body.insert("tools".into(), list.collect());
            let choice = match rng.below(3) {
                0 => json!("auto"),
                1 => json!("required"),
                _ => json!({"type": "function", "function": {"name": rng.pick(&tools).0}}),
            };
            body.insert("tool_choice".into(), choice);
            body.insert("parallel_tool_calls".into(), json!(rng.one_in(2)));
            Held::Calls(tools)
        }
    };
    Case { held, body: Value::Object(body) }
}

/// Why this cannot be kept, in the words of the crate.
fn obstacle(held: &Held, grammar: Option<Grammar>) -> Option<String> {
    let options = rules::GrammarOptions::canonical();
    let refused = |grammar: Result<rules::Grammar, rules::SchemaError>| grammar.map_or_else(Some, |grammar| grammar.obstacle().cloned()).map(|e| e.to_string());
    match held {
        Held::Free => None,
        Held::Text(schema) => refused(rules::Grammar::json_schema(&schema.to_string(), &options)),
        Held::Calls(tools) => tools.iter().find_map(|(_, schema)| {
            let schema = schema.to_string();
            refused(match grammar {
                None => rules::Grammar::tool_arguments(&schema, &options),
                Some(Grammar::Qwen4) => rules::Grammar::tagged_arguments(&schema, &options, rules::Tags::Qwen4),
                Some(Grammar::MuseGlimmer) => rules::Grammar::tagged_arguments(&schema, &options, rules::Tags::Muse),
            })
        }),
    }
}

/// What came of a request, however it came.
#[derive(Debug, Clone, Default, PartialEq)]
struct Said {
    error: Option<Value>,
    content: String,
    reasoning: String,
    /// Names and arguments.
    calls: Vec<(String, String)>,
    finish: String,
    tokens: u64,
}

impl Said {
    fn read(status: u16, body: &str, stream: bool) -> Said {
        if status != 200 {
            return Said { error: Some(serde_json::from_str(body).unwrap()), ..Default::default() };
        }
        let tokens = |usage: &Value| usage["completion_tokens"].as_u64().unwrap();
        if stream {
            let a = assemble(&chunks_of(&sse_events(body)));
            let calls = a.tool_calls.into_iter().map(|(_, name, arguments)| (name, arguments)).collect();
            return Said {
                error: None,
                content: a.content,
                reasoning: a.reasoning,
                calls,
                finish: a.finish_reason.unwrap(),
                tokens: tokens(&a.usage.unwrap()),
            };
        }
        let v: Value = serde_json::from_str(body).unwrap();
        let (message, text) = (&v["choices"][0]["message"], |v: &Value| v.as_str().unwrap_or("").to_owned());
        let calls = message["tool_calls"].as_array().into_iter().flatten();
        Said {
            error: None,
            content: text(&message["content"]),
            reasoning: text(&message["reasoning"]),
            calls: calls.map(|call| (text(&call["function"]["name"]), text(&call["function"]["arguments"]))).collect(),
            finish: text(&v["choices"][0]["finish_reason"]),
            tokens: tokens(&v["usage"]),
        }
    }
}

/// Every body, `streams` at a time.
async fn ask_all(app: &axum::Router, bodies: Vec<(String, bool)>, streams: usize) -> Vec<Said> {
    let (bodies, next) = (Arc::new(bodies), Arc::new(AtomicUsize::new(0)));
    let client = |app: axum::Router, bodies: Arc<Vec<(String, bool)>>, next: Arc<AtomicUsize>| async move {
        let mut answers = vec![];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some((body, stream)) = bodies.get(i) else { return answers };
            let (status, _, text) = call(&app, chat(body)).await;
            answers.push((i, Said::read(status.as_u16(), &text, *stream)));
        }
    };
    let clients: Vec<_> = (0..streams).map(|_| tokio::spawn(client(app.clone(), bodies.clone(), next.clone()))).collect();
    let mut answers = vec![];
    for client in clients {
        answers.extend(client.await.unwrap());
    }
    answers.sort_by_key(|(i, _)| *i);
    answers.into_iter().map(|(_, said)| said).collect()
}

/// What there was to see, over all requests.
#[derive(Debug, Default)]
struct Seen {
    schemas: usize,
    refused: usize,
    /// Answers in JSON, and calls, that were complete, and answers whose budget was over before.
    texts: usize,
    calls: usize,
    cut: usize,
    /// Texts of which Draft 7 does not say whether they conform.
    unsure: usize,
    free: usize,
    tokens: u64,
}

/// Holds an answer against what was asked for.
fn judge(case: &Case, said: &Said, grammar: Option<Grammar>, seen: &mut Seen) {
    let what = || format!("{grammar:?}: {said:#?}\nto {}", case.body);
    seen.tokens += said.tokens;
    if let Held::Free = case.held {
        seen.free += 1;
        assert!(said.error.is_none(), "{}", what());
        return;
    }
    seen.schemas += if let Held::Calls(tools) = &case.held { tools.len() } else { 1 };
    if let Some(why) = obstacle(&case.held, grammar) {
        let error = &said.error.as_ref().unwrap_or_else(|| panic!("it cannot be kept: {why}\n{}", what()))["error"];
        let param = if matches!(case.held, Held::Text(_)) { "response_format" } else { "tools" };
        assert!(error["param"] == param && ["invalid_value", "unsupported_parameter"].contains(&error["code"].as_str().unwrap()), "{}", what());
        assert!(error["message"].as_str().unwrap().contains(&format!("cannot be enforced: {why}")) && why.contains("(at #"), "{why}\n{}", what());
        seen.refused += 1;
        return;
    }
    assert!(said.error.is_none(), "{}", what());
    let mut conforms = |schema: &Value, text: &str| match should_accept(schema, text.as_bytes()) {
        Some(conforms) => assert!(conforms, "{text} does not conform to {schema}\n{}", what()),
        None => seen.unsure += 1,
    };
    match &case.held {
        Held::Free => unreachable!(),
        Held::Text(schema) if said.finish == "stop" => {
            conforms(schema, &said.content);
            seen.texts += 1;
        }
        Held::Text(schema) => {
            assert!(said.finish == "length" && said.calls.is_empty(), "{}", what());
            // A character may be cut as well.
            let text = said.content.trim_end_matches('\u{fffd}');
            let grammar = rules::Grammar::json_schema(&schema.to_string(), &rules::GrammarOptions::canonical()).unwrap();
            assert!(rules::GrammarState::new(&Arc::new(grammar)).advance(text.as_bytes()), "it does not begin like that\n{}", what());
            seen.cut += 1;
        }
        Held::Calls(tools) => {
            assert!(said.finish != "tool_calls" || !said.calls.is_empty(), "{}", what());
            assert!(case.body["tool_choice"] == "auto" || said.finish != "stop", "it had to call something\n{}", what());
            let complete = said.calls.len() - usize::from(said.finish == "length" && !said.calls.is_empty());
            for (name, arguments) in &said.calls[..complete] {
                let (_, schema) = tools.iter().find(|(tool, _)| tool == name).unwrap_or_else(|| panic!("no such tool\n{}", what()));
                conforms(schema, arguments);
                seen.calls += 1;
            }
            seen.cut += usize::from(said.finish == "length");
        }
    }
}

/// `count` requests, one after the other without drafts, and again four and eight at a time with them.
async fn try_all(grammar: Option<Grammar>, seed: u64, count: usize) {
    let mut rng = Rng(seed + 1_000 * setting("STRUCTURED_SEED", 0) as u64);
    let options = EngineOptions { slots: 8, max_context: 4096, max_concurrency: 8, queue_capacity: 16, ..Default::default() };
    let (engine, tokenizer, _) = engine(options);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let model = Model::new(&engine, tokenizer, grammar, ServerConfig { max_concurrency: 8, ..server_config() });
    let cases: Vec<Case> = (0..count * setting("STRUCTURED_FUZZ", 1)).map(|_| case(&mut rng, &model)).collect();
    let bodies = |rng: &mut Rng, depths: &[u8], streams: bool| -> Vec<(String, bool)> {
        let body = |case: &Case| {
            let (mut body, stream) = (case.body.clone(), streams && rng.one_in(2));
            body["x_mtp_k"] = json!(rng.pick(depths));
            if stream {
                body["stream"] = json!(true);
                body["stream_options"] = json!({"include_usage": true});
            }
            (body.to_string(), stream)
        };
        cases.iter().map(body).collect()
    };
    let alone = ask_all(&model.app, bodies(&mut rng, &[0], false), 1).await;
    let mut seen = Seen::default();
    cases.iter().zip(&alone).for_each(|(case, said)| judge(case, said, grammar, &mut seen));
    let before = engine.stats();
    for (streams, depths) in [(4, &[1, 2][..]), (8, &[0, 1, 2])] {
        let together = ask_all(&model.app, bodies(&mut rng, depths, true), streams).await;
        for ((case, alone), together) in cases.iter().zip(&alone).zip(&together) {
            assert_eq!(together, alone, "{grammar:?}, {streams} at a time: {}", case.body);
        }
    }
    let after = engine.stats();
    println!("{grammar:?}: {seen:?}; {} drawn again, {} certain drafts of which {} kept", after.redrawn, after.forced_drafted, after.forced_accepted);
    assert_eq!((after.failed, before.redrawn > 0, after.forced_accepted > before.forced_accepted), (0, true, true));
    let held = seen.texts + seen.calls;
    assert!(held > count / 4 && seen.refused > 0 && seen.free > 0 && seen.unsure < held / 10, "this shows little: {seen:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mistral_keeps_to_any_schema() {
    try_all(ALL[0], 1, 40).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen4_keeps_to_any_schema() {
    try_all(ALL[1], 2, 40).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn muse_keeps_to_any_schema() {
    try_all(ALL[2], 3, 40).await;
}

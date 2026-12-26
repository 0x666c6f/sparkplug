//! Structured output (API_AND_CLI.md §6.5) over HTTP, with the real engine and the chat format of each of the
//! three models. The model of the fixture knows nothing: what it says is as good as random, so an answer that
//! conforms does so because it was held to it.
mod common;
#[path = "common/models.rs"]
mod models;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use common::*;
use models::*;
use serde_json::{json, Value};
use sparkplug_core::ids::TokenId;
use sparkplug_core::{ChatDialect, StreamDecoder, Tokenizer};
use sparkplug_server::template::pyjson;
use sparkplug_server::{Grammar, Outcome, ServerConfig};

/// Every kind of value, and none that a random model would never come to the end of. As text, since the
/// members are to come in this order.
const REPORT: &str = r##"{"type": "object", "properties": {
    "kind": {"enum": ["sun", "rain", "snow and \"ice\"", null, 7]},
    "degrees": {"type": "integer", "minimum": -40, "maximum": 50},
    "city": {"type": "string", "minLength": 1, "maxLength": 9},
    "sure": {"type": "boolean"},
    "hours": {"type": "array", "maxItems": 3, "items": {"$ref": "#/definitions/hour"}},
    "note": {"type": "string", "maxLength": 5}
}, "required": ["kind", "degrees", "city", "sure", "hours"], "additionalProperties": false, "definitions": {
    "hour": {"type": "object", "properties": {"wet": {"type": "boolean"}, "at": {"type": "integer", "minimum": 0, "maximum": 23}}, "required": ["at"], "additionalProperties": false}
}}"##;

fn is_report(v: &Value) -> bool {
    // Ten can be written as `1.0e1`.
    let within = |v: &Value, least: i32, most: i32| v.as_f64().is_some_and(|n| n.fract() == 0.0 && (least.into()..=most.into()).contains(&n));
    let characters = |v: &Value| v.as_str().map(|s| s.chars().count());
    let only = |v: &Value, names: &[&str]| v.as_object().is_some_and(|o| o.keys().all(|name| names.contains(&name.as_str())));
    let hour = |h: &Value| only(h, &["wet", "at"]) && within(&h["at"], 0, 23) && h.get("wet").is_none_or(Value::is_boolean);
    only(v, &["kind", "degrees", "city", "sure", "hours", "note"])
        && v.get("kind").is_some_and(|kind| kind.is_null() || within(kind, 7, 7) || ["sun", "rain", "snow and \"ice\""].iter().any(|k| kind == k))
        && within(&v["degrees"], -40, 50)
        && characters(&v["city"]).is_some_and(|n| (1..=9).contains(&n))
        && v["sure"].is_boolean()
        && v["hours"].as_array().is_some_and(|hours| hours.len() <= 3 && hours.iter().all(hour))
        && v.get("note").is_none_or(|note| characters(note).is_some_and(|n| n <= 5))
}

/// The `response_format` of a schema.
fn format_of(schema: &str) -> String {
    format!(r#"{{"type": "json_schema", "json_schema": {{"name": "answer", "strict": true, "schema": {schema}}}}}"#)
}

/// A chat with these fields, as a client writes them. It samples: a greedy answer would always be the same.
fn ask(fields: &str) -> String {
    format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], "temperature": 1, {fields}}}"#)
}

/// The same with a seed, and with a question of its own: what a model is inclined to say depends on that.
fn ask_with(seed: u32, fields: &str) -> String {
    let question = format!("{} what is {seed}?", ["So", "And", "The", "Hello,", "In order:"][seed as usize % 5]);
    format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "{question}"}}], "temperature": 1, "seed": {seed}, {fields}}}"#)
}

/// The fixture as each of the models, all over one engine.
fn models_over(o: EngineOptions) -> Vec<Model> {
    let cfg = || ServerConfig { max_concurrency: o.max_concurrency, ..server_config() };
    let cfgs = ALL.map(|grammar| (grammar, cfg()));
    let (engine, tokenizer, _) = engine(o);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    cfgs.into_iter().map(|(grammar, cfg)| Model::new(&engine, tokenizer.clone(), grammar, cfg)).collect()
}

fn models() -> Vec<Model> {
    models_over(EngineOptions::default())
}

/// A `logit_bias` for the marks of the format ([`Model::marks`]), each of which is one token of hundreds: for
/// the end of the reasoning, for a call and its end, and for the end of the answer.
fn inclined(model: &Model, by: [i32; 4]) -> String {
    let bias = model.marks().into_iter().zip(by).filter_map(|(mark, by)| Some(format!("\"{}\": {by}", mark?)));
    format!(r#""logit_bias": {{{}}}"#, bias.collect::<Vec<_>>().join(", "))
}

/// So that the model stops to think at some time.
fn briefly(model: &Model) -> String {
    inclined(model, [6, 0, 0, 0])
}

/// Whether a text is as the templates write JSON, but for the escapes in a free text.
fn spaced(text: &str) -> bool {
    text.contains('\\') || pyjson::dumps(&pyjson::parse(text).unwrap()) == text
}

fn message(v: &Value) -> (&Value, &str) {
    (&v["choices"][0]["message"], v["choices"][0]["finish_reason"].as_str().unwrap())
}

#[tokio::test]
async fn an_answer_conforms_to_its_schema_whatever_the_model_would_say() {
    let format = format_of(REPORT);
    for model in models() {
        let briefly = briefly(&model);
        let (mut thought, mut texts) = (0, HashSet::new());
        for seed in 0..40 {
            let v = model.complete(&ask_with(seed, &format!(r#""max_tokens": 600, "response_format": {format}, {briefly}"#))).await;
            let (message, reason) = message(&v);
            thought += usize::from(message["reasoning"].is_string());
            assert_eq!(reason, "stop", "{v}");
            let text = message["content"].as_str().unwrap();
            assert!(is_report(&serde_json::from_str(text).unwrap()), "{text}");
            assert!(spaced(text), "{text}");
            // In the order of the schema.
            let places: Vec<usize> = ["kind", "degrees", "city", "sure", "hours"].iter().map(|name| text.find(&format!("\"{name}\": ")).unwrap()).collect();
            assert!(places.is_sorted(), "{text}");
            assert!(message["tool_calls"].is_null());
            texts.insert(text.to_owned());
        }
        assert!(texts.len() > 30, "the schema leaves a choice, and the model makes it");
        assert!((1..40).contains(&thought), "a model may think before it answers: {thought}, {:?}", model.grammar);
    }
}

/// The same with the prompts that the models are really given: with the schema or the tools in them, a turn that
/// has called a tool, and each way in which they leave off for the answer.
#[tokio::test]
async fn the_prompts_of_the_models_lead_to_answers_that_conform() {
    let (engine, tokenizer, _) = engine(EngineOptions { max_context: 8192, ..Default::default() });
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let format = format!(r#""response_format": {}"#, format_of(REPORT));
    for (grammar, efforts) in [(Grammar::Qwen4, ["none", "low"]), (Grammar::MuseGlimmer, ["low", "high"])] {
        let model = Model::with_prompts(&engine, tokenizer.clone(), Some(renderer(grammar)), server_config());
        for effort in efforts {
            // It thinks for a while, and then calls something or says what is wanted.
            let eager = inclined(&model, [8, 8, 8, 8]);
            let with = |messages: &Value, seed: u32, fields: &str| {
                let fields = format!(r#""temperature": 1, "seed": {seed}, "max_tokens": 600, "reasoning_effort": "{effort}", {eager}, {fields}"#);
                format!(r#"{{"model": "spark", "messages": {messages}, {fields}}}"#)
            };
            let mut messages = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "How is the weather?"}]);
            for (choice, names) in [(r#""required""#, None), (r#"{"type": "function", "function": {"name": "get_weather"}}"#, Some("get_weather"))] {
                let fields = format!(r#""tools": {TOOLS}, "tool_choice": {choice}, "parallel_tool_calls": false"#);
                let v = model.complete(&with(&messages, 1, &fields)).await;
                let (message, reason) = message(&v);
                assert_eq!(reason, "tool_calls", "{grammar:?}, {effort}: {v}");
                let name = called(&message["tool_calls"][0]);
                assert!(names.is_none_or(|only| only == name), "{v}");
                // The conversation goes on with what it has called.
                let list = messages.as_array_mut().unwrap();
                list.push(message.clone());
                list.push(json!({"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "Fine."}));
            }
            for seed in 0..3 {
                let v = model.complete(&with(&messages, seed, &format)).await;
                let (message, reason) = message(&v);
                assert_eq!(reason, "stop", "{grammar:?}, {effort}: {v}");
                assert!(is_report(&serde_json::from_str(message["content"].as_str().unwrap()).unwrap()), "{v}");
                assert!(effort != "none" || message["reasoning"].is_null(), "{v}");
            }
        }
    }
}

/// Drafts, the certain text of a format among them, change how fast an answer comes, and nothing else does.
#[tokio::test]
async fn an_answer_is_the_same_in_a_stream_and_at_every_depth_of_speculation() {
    let format = format_of(REPORT);
    for model in models() {
        let briefly = briefly(&model);
        for seed in 0..8 {
            let with = |more: &str| ask_with(seed, &format!(r#""max_tokens": 600, "response_format": {format}, {briefly}{more}"#));
            let whole = model.complete(&with(r#", "x_mtp_k": 0"#)).await;
            let (message, _) = message(&whole);
            let text = message["content"].as_str().unwrap();
            // What the client says of the answer, true or not, is no more than another draft.
            let predicted = |text: &str, k: u8| format!(r#", "x_mtp_k": {k}, "prediction": {}"#, json!({"type": "content", "content": text}));
            let more = ["".into(), r#", "x_mtp_k": 1"#.into(), r#", "x_mtp_k": 2"#.into(), predicted(text, 2), predicted(REPORT, 1)];
            let before = model.engine.stats();
            for more in &more {
                let v = model.complete(&with(more)).await;
                assert_eq!((&v["choices"], &v["usage"]["completion_tokens"]), (&whole["choices"], &whole["usage"]["completion_tokens"]), "{more}");
            }
            let after = model.engine.stats();
            assert!(after.forced_accepted > before.forced_accepted, "nothing was drafted of what is certain");
            assert!(after.steps - before.steps < after.generated_tokens - before.generated_tokens);
            let a = assemble(&model.stream(&with(r#", "stream": true"#)).await);
            assert_eq!((a.content.as_str(), a.reasoning.as_str()), (text, message["reasoning"].as_str().unwrap_or("")));
            assert_eq!(a.finish_reason.as_deref(), Some("stop"));
            // The probabilities are the model's own: of what it may not say as well.
            let v = model.complete(&with(r#", "logprobs": true, "top_logprobs": 2"#)).await;
            assert_eq!(v["choices"][0]["message"], *message);
            assert!(v["choices"][0]["logprobs"]["content"].as_array().unwrap().iter().all(|t| t["logprob"].as_f64().unwrap() <= 0.0));
        }
    }
}

/// Two whose names begin alike, and one that takes nothing. The last is free to take anything.
const TOOLS: &str = r#"[
    {"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {
        "days": {"type": "integer", "minimum": 1, "maximum": 9}, "unit": {"enum": ["C", "F"]}}, "required": ["days", "unit"], "additionalProperties": false}}},
    {"type": "function", "function": {"name": "get_water", "strict": true, "parameters": {"properties": {"deep": {"type": "boolean"}, "at": {"type": ["integer", "string"], "maxLength": 3}}, "required": ["deep"]}}},
    {"type": "function", "function": {"name": "now", "strict": true}},
    {"type": "function", "function": {"name": "guess", "strict": false, "parameters": {"properties": {"n": {"type": "integer"}}, "required": ["n"]}}}]"#;

/// What was called, after a look at the arguments.
fn called(call: &Value) -> String {
    let (name, arguments) = (call["function"]["name"].as_str().unwrap(), call["function"]["arguments"].as_str().unwrap());
    let conforms = |v: Value| match name {
        "get_weather" => (1..=9).contains(&v["days"].as_i64().unwrap()) && (v["unit"] == "C" || v["unit"] == "F") && v.as_object().unwrap().len() == 2,
        "get_water" => {
            let at = v.get("at").is_none_or(|at| at.is_number() || at.as_str().unwrap().chars().count() <= 3);
            v["deep"].is_boolean() && at && v.as_object().unwrap().len() == 1 + usize::from(v.get("at").is_some())
        }
        "now" => v == json!({}),
        _ => false,
    };
    assert!(name == "guess" || conforms(serde_json::from_str(arguments).unwrap()) && spaced(arguments), "{name}: {arguments}");
    name.to_owned()
}

#[tokio::test]
async fn a_strict_tool_is_called_with_arguments_that_conform() {
    let named = |name: &str| format!(r#"{{"type": "function", "function": {{"name": "{name}"}}}}"#);
    let choices = [r#""auto""#.to_owned(), r#""required""#.to_owned(), named("get_weather"), named("get_water"), named("now")];
    for model in models() {
        // A model that likes to call tools, and to come to an end. Muse says with one token that more is to come,
        // whatever it was at, and its calls are long.
        let (by, budget) = if model.grammar == Some(Grammar::MuseGlimmer) { ([14, 0, 0, 0], 400) } else { ([6, 8, 8, 8], 200) };
        let eager = inclined(&model, by);
        let mut seen = HashMap::<String, usize>::new();
        let (mut none, mut several) = (0, 0);
        for (choice, parallel) in choices.iter().flat_map(|choice| [(choice, true), (choice, false)]) {
            // Where the name is given there is less to try.
            for seed in 0..if choice.contains("function") { 8 } else { 24 } {
                let fields = format!(r#""max_tokens": {budget}, "tools": {TOOLS}, "tool_choice": {choice}, "parallel_tool_calls": {parallel}, {eager}"#);
                let v = model.complete(&ask_with(seed, &fields)).await;
                let (message, reason) = message(&v);
                let mut calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
                match reason {
                    "tool_calls" => assert!(!calls.is_empty()),
                    "stop" => assert!(calls.is_empty() && choice.contains("auto"), "{choice}: {v}"),
                    // What is not strict has no end that is certain: the last call may be cut.
                    "length" => drop(calls.pop()),
                    other => panic!("{other}"),
                }
                assert!(parallel || calls.len() <= 1, "{v}");
                (none, several) = (none + usize::from(calls.is_empty()), several + usize::from(calls.len() > 1));
                for (i, name) in calls.iter().map(called).enumerate() {
                    assert!(i > 0 || !choice.contains("function") || choice.contains(&name), "{choice}: {v}");
                    *seen.entry(name).or_default() += 1;
                }
            }
        }
        let of = |name: &str| seen.get(name).copied().unwrap_or(0);
        assert!(["get_weather", "get_water", "now", "guess"].iter().all(|name| of(name) > 5), "{:?}: {seen:?}", model.grammar);
        assert!(none > 3 && several > 5, "{:?}: {none} answers without calls, {several} with several", model.grammar);
    }
}

/// `tool_calls` says of strict tools that every call is complete. A budget that ran out before is `length`; of
/// tools that nobody is held to it is not (M3_SERVER_NOTES.md, item 10).
#[tokio::test]
async fn a_strict_call_that_is_cut_says_so() {
    async fn ends<T: Tokenizer>(rig: &Rig<T>, call: &[&str], end: &str) {
        for (strict, cut) in [(true, "length"), (false, "tool_calls")] {
            let tool = format!(
                r#"{{"type": "function", "function": {{"name": "f", "strict": {strict}, "parameters": {{"properties": {{"n": {{"type": "string"}}}}}}}}}}"#
            );
            for stream in [false, true] {
                let body = ask(&format!(r#""max_tokens": 90, "tools": [{tool}], "stream": {stream}"#));
                let mut finish = vec![];
                for says in [call.to_vec(), [call, &[end]].concat()] {
                    rig.say(&[&says]);
                    finish.push(if stream {
                        assemble(&chunks_of(&rig.stream(&body).await)).finish_reason.unwrap()
                    } else {
                        message(&rig.complete(&body).await).1.to_owned()
                    });
                }
                assert_eq!(finish, [cut, "tool_calls"], "strict: {strict}");
            }
        }
    }
    ends(&scripted(server_config()), &["[TOOL_CALLS]", "f", "[ARGS]", r#"{"n": "a"#], "</s>").await;
    ends(&native(Grammar::Qwen4, server_config()), &["<tool_call>", "\n<function=f>\n<parameter=n>\na"], "<|im_end|>").await;
    let muse = [" to=f", "<|message|>", "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"n\">a"];
    ends(&native(Grammar::MuseGlimmer, server_config()), &muse, "<|eot|>").await;
}

/// The same where a call is asked for by its name. What follows it is held to the names of the tools then, and that says
/// nothing of the arguments of one that is not strict.
#[tokio::test]
async fn a_call_asked_for_by_name_that_is_cut_says_so() {
    let rig = scripted(server_config());
    for (strict, cut) in [(true, "length"), (false, "tool_calls")] {
        let tool = json!([{"type": "function", "function": {"name": "f", "strict": strict, "parameters": {"properties": {"n": {"type": "string"}}}}}]);
        for (stream, parallel) in [(false, true), (true, true), (false, false)] {
            let named = r#"{"type": "function", "function": {"name": "f"}}"#;
            let body = ask(&format!(r#""max_tokens": 90, "tools": {tool}, "tool_choice": {named}, "parallel_tool_calls": {parallel}, "stream": {stream}"#));
            rig.say(&[&[r#"{"n": "a"#]]);
            let finish =
                if stream { assemble(&chunks_of(&rig.stream(&body).await)).finish_reason.unwrap() } else { message(&rig.complete(&body).await).1.to_owned() };
            assert_eq!(finish, cut, "strict: {strict}, parallel: {parallel}, stream: {stream}");
        }
    }
}

/// A call that is required is made, and it is one of the tools, whether or not one of them is strict.
#[tokio::test]
async fn a_call_that_is_required_is_made() {
    for model in models() {
        for strict in [true, false] {
            let tools = format!(
                r#"[{{"type": "function", "function": {{"name": "one", "strict": {strict}}}}}, {{"type": "function", "function": {{"name": "another"}}}}]"#
            );
            let mut names = HashMap::<String, usize>::new();
            for seed in 0..24 {
                let eager = inclined(&model, [6, 0, 8, 8]);
                let fields = format!(r#""max_tokens": 80, "tools": {tools}, "tool_choice": "required", "parallel_tool_calls": false, {eager}"#);
                let v = model.complete(&ask_with(seed, &fields)).await;
                let (message, reason) = message(&v);
                assert!(message["content"].is_null() && ["tool_calls", "length"].contains(&reason), "{v}");
                let calls = message["tool_calls"].as_array().map_or(&[][..], Vec::as_slice);
                // It may have been thinking to its end.
                assert!(calls.len() == 1 || reason == "length", "{v}");
                calls.iter().for_each(|call| *names.entry(call["function"]["name"].as_str().unwrap().to_owned()).or_default() += 1);
            }
            assert!(names.len() == 2 && names["one"] > 0 && names["another"] > 0 && names["one"] + names["another"] > 16, "{:?}: {names:?}", model.grammar);
        }
    }
}

/// Names of which one is the beginning of another, and two that part late. `strict` says which of them are.
fn alike(strict: [bool; 4]) -> (Value, [&'static str; 4]) {
    let names = ["get", "get_weather", "get_weather_now", "get_wealth"];
    let tool = |(name, strict)| json!({"type": "function", "function": {"name": name, "strict": strict, "parameters": {"type": "object", "properties": {}}}});
    (names.into_iter().zip(strict).map(tool).collect(), names)
}

/// The choices of a request with [`alike`] tools, and whether the answer has to be a call.
fn choices() -> [(Value, bool); 3] {
    [(json!("auto"), false), (json!("required"), true), (json!({"type": "function", "function": {"name": "get_weather"}}), true)]
}

/// §6.5: where a call is asked for, every call is of a tool of the request, strict or not, the second and the
/// third as well, and in a stream. The model of the fixture would make names up.
#[tokio::test]
async fn a_call_that_was_asked_for_has_the_name_of_a_tool() {
    for model in models() {
        // It ends what it calls, and calls again. Muse's calls are long.
        let (by, budget) = if model.grammar == Some(Grammar::MuseGlimmer) { ([14, 0, 0, 0], 400) } else { ([6, 8, 8, 6], 120) };
        let eager = inclined(&model, by);
        for strict in [[false; 4], [false, true, false, false], [true; 4]] {
            let (tools, names) = alike(strict);
            let (mut seen, mut several) = (HashSet::new(), 0);
            for ((choice, _), parallel) in choices().iter().filter(|(_, must)| *must).flat_map(|choice| [(choice, true), (choice, false)]) {
                for seed in 0..6 {
                    let fields = format!(r#""max_tokens": {budget}, "tools": {tools}, "tool_choice": {choice}, "parallel_tool_calls": {parallel}, {eager}"#);
                    let v = model.complete(&ask_with(seed, &fields)).await;
                    let calls = message(&v).0["tool_calls"].as_array().cloned().unwrap_or_default();
                    let called: Vec<&str> = calls.iter().map(|call| call["function"]["name"].as_str().unwrap()).collect();
                    let context = format!("{:?}, strict {strict:?}, {choice}, parallel {parallel}: {called:?}", model.grammar);
                    assert!(called.iter().all(|name| names.contains(name)), "{context}");
                    assert!(called.len() <= 1 || parallel, "{context}");
                    // Muse may think until its budget is gone, but where the prompt has begun the call.
                    assert!(!called.is_empty() || model.grammar == Some(Grammar::MuseGlimmer) && choice.is_string(), "{context}");
                    assert!(choice.is_string() || called[0] == "get_weather", "{context}");
                    several += usize::from(called.len() > 1);
                    seen.extend(called.iter().map(|name| name.to_string()));
                    let a = assemble(&model.stream(&ask_with(seed, &format!(r#"{fields}, "stream": true"#))).await);
                    assert_eq!(a.tool_calls.iter().map(|(_, name, _)| name.as_str()).collect::<Vec<_>>(), called, "{context}");
                }
            }
            // Between Muse's tags free arguments go on for as long as the budget does.
            let endless = model.grammar == Some(Grammar::MuseGlimmer) && strict.contains(&false);
            assert!(seen.len() > 2 && (several > 0 || endless), "{:?}, strict {strict:?}: {seen:?}, {several} answers with several", model.grammar);
        }
    }
}

/// Who is held to the tools, and who is not: nothing is asked of an answer that may be a text, and nothing is left
/// to ask where the prompt has the name of the only call there can be.
#[tokio::test]
async fn only_an_answer_that_has_to_be_a_call_is_held_for_its_names() {
    async fn held<T: Tokenizer>(rig: &Rig<T>, end: &str, body: String, path: &str) -> bool {
        rig.say(&[&[end]]);
        rig.answer(path, &body).await;
        rig.source.last().constraint.is_some()
    }
    async fn look<T: Tokenizer>(rig: &Rig<T>, end: &str, muse: bool) {
        for strict in [[false; 4], [false, true, false, false], [true; 4]] {
            let any = strict.contains(&true);
            let (tools, _) = alike(strict);
            let flat = |tool: &Value| json!({"type": "function", "name": tool["function"]["name"], "strict": tool["function"]["strict"], "parameters": {"type": "object"}});
            let of_a_response: Value = tools.as_array().unwrap().iter().map(flat).collect();
            for ((choice, must), parallel) in choices().iter().flat_map(|choice| [(choice, true), (choice, false)]) {
                let own = if choice.is_string() { choice.clone() } else { json!({"type": "function", "name": "get_weather"}) };
                let rest = format!(r#""parallel_tool_calls": {parallel}"#);
                let asked = ask(&format!(r#""tools": {tools}, "tool_choice": {choice}, {rest}"#));
                let response = format!(r#"{{"model": "spark", "input": "hi", "tools": {of_a_response}, "tool_choice": {own}, {rest}}}"#);
                let expected = any || *must && (choice.is_string() || parallel);
                for (path, body) in [(CHAT, asked), ("/v1/responses", response)] {
                    assert_eq!(held(rig, end, body, path).await, expected, "{path}, strict {strict:?}, {choice}, parallel {parallel}, Muse {muse}");
                }
            }
            // The tools of a choice of none are not there.
            assert!(!held(rig, end, ask(&format!(r#""tools": {tools}, "tool_choice": "none""#)), CHAT).await);
        }
    }
    look(&scripted(server_config()), "</s>", false).await;
    look(&native(Grammar::Qwen4, server_config()), "<|im_end|>", false).await;
    look(&native(Grammar::MuseGlimmer, server_config()), "<|eot|>", true).await;
}

/// The model may call a tool in place of the JSON that it is asked for, as it may think before it.
#[tokio::test]
async fn an_answer_with_a_format_and_tools_is_a_text_or_calls() {
    let format = format_of(REPORT);
    // Without the one that is free.
    let mut tools: Value = serde_json::from_str(TOOLS).unwrap();
    tools.as_array_mut().unwrap().pop();
    for model in models() {
        let bias = inclined(&model, [6, -2, 0, 0]);
        let (mut texts, mut calls) = (0, 0);
        for seed in 0..40 {
            let v = model.complete(&ask_with(seed, &format!(r#""max_tokens": 900, "tools": {tools}, "response_format": {format}, {bias}"#))).await;
            let (message, reason) = message(&v);
            match (reason, message["content"].as_str()) {
                ("stop", Some(text)) => {
                    assert!(is_report(&serde_json::from_str(text).unwrap()), "{text}");
                    texts += 1;
                }
                ("tool_calls", None) => calls += message["tool_calls"].as_array().unwrap().iter().map(called).count(),
                _ => panic!("{v}"),
            }
        }
        assert!(texts > 5 && calls > 5, "{:?}: {texts} texts, {calls} calls", model.grammar);
    }
}

#[tokio::test]
async fn every_choice_conforms_and_so_does_every_answer_to_a_crowd() {
    let format = format_of(REPORT);
    for model in models_over(EngineOptions { slots: 4, max_concurrency: 4, queue_capacity: 16, ..Default::default() }) {
        let briefly = briefly(&model);
        let v = model.complete(&ask(&format!(r#""seed": 3, "n": 4, "max_tokens": 600, "response_format": {format}, {briefly}"#))).await;
        let texts: Vec<&str> = v["choices"].as_array().unwrap().iter().map(|c| c["message"]["content"].as_str().unwrap()).collect();
        assert!(texts.iter().all(|text| is_report(&serde_json::from_str(text).unwrap())), "{texts:?}");
        assert!(texts.len() == 4 && texts.iter().any(|text| *text != texts[0]), "{texts:?}");

        // Next to requests that are free, and as each would be alone.
        let body = |seed: usize| {
            let format = if seed % 3 == 0 { r#"{"type": "text"}"# } else { &format };
            ask(&format!(r#""seed": {seed}, "max_tokens": 40, "response_format": {format}, {briefly}"#))
        };
        let answer = |app: axum::Router, body: String| async move {
            let (status, _, text) = call(&app, chat(&body)).await;
            let v: Value = serde_json::from_str(&text).unwrap();
            assert!(status.is_success(), "{v}");
            v["choices"][0].clone()
        };
        let crowd: Vec<_> = (0..9).map(|seed| tokio::spawn(answer(model.app.clone(), body(seed)))).collect();
        for (seed, together) in crowd.into_iter().enumerate() {
            assert_eq!(together.await.unwrap(), answer(model.app.clone(), body(seed)).await, "seed {seed}");
        }
    }
}

#[tokio::test]
async fn a_json_object_is_an_object() {
    for model in models() {
        // A model that comes to the end of what it has begun: the reasoning, a string, an object.
        let ends = [model.marks()[0].unwrap(), model.token("\""), model.token("}")];
        let bias = json!(HashMap::from(ends.map(|id| (id.to_string(), 6))));
        let mut ended = 0;
        for seed in 0..20 {
            let fields = r#""max_tokens": 60, "response_format": {"type": "json_object"}, "reasoning_effort": "none""#;
            let v = model.complete(&ask_with(seed, &format!(r#"{fields}, "logit_bias": {bias}"#))).await;
            let (message, reason) = message(&v);
            let text = message["content"].as_str().unwrap_or("");
            assert!(text.starts_with('{') || message["reasoning"].is_string() && text.is_empty(), "{v}");
            // Qwen4 is told in the prompt that there is no reasoning.
            assert!(model.grammar != Some(Grammar::Qwen4) || message["reasoning"].is_null(), "{v}");
            if reason == "stop" {
                assert!(serde_json::from_str::<Value>(text).unwrap().is_object(), "{text}");
                ended += 1;
            }
        }
        assert!(ended > 3, "{:?}: {ended}", model.grammar);
    }
}

/// A text that the client has begun is a part of the answer, though not of what comes back. No format but
/// Mistral's has it, and a model without one.
#[tokio::test]
async fn a_message_that_was_begun_goes_on_as_the_format_has_it() {
    let format = format_of(REPORT);
    for dialect in [ChatDialect::MistralV15, ChatDialect::Raw] {
        let rig = real(ServerConfig { dialect, ..server_config() }, EngineOptions::default());
        let briefly = format!(r#""logit_bias": {{"{}": 6}}"#, rig.tok_id("[/THINK]"));
        let begun = |text: &str, seed: u32| {
            let messages = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": text}]);
            format!(
                r#"{{"model": "spark", "messages": {messages}, "continue_final_message": true, "temperature": 1, "seed": {seed}, "max_tokens": 600, "response_format": {format}, {briefly}}}"#
            )
        };
        for seed in 0..8 {
            for text in [
                "{",
                r#"{"kind": "ra"#,
                r#"{"kind": null, "degrees": -3"#,
                // Not as the model would write it, or in another order.
                r#"{"kind":"sun","degrees":1"#,
                "{\n  \"sure\": true,\n  \"city\": \"Ro",
            ] {
                let v = rig.complete(&begun(text, seed)).await;
                let (message, reason) = message(&v);
                assert_eq!(reason, "stop", "{v}");
                let whole = format!("{text}{}", message["content"].as_str().unwrap());
                assert!(is_report(&serde_json::from_str(&whole).unwrap()), "{whole}");
            }
        }
        for text in ["Sure! {", r#"{"kind": "hail"#, r#"{"degrees": 51"#, r#"{"colour""#] {
            let expected = (400, "invalid_value".to_owned(), Some("messages".to_owned()));
            assert_eq!(rig.refusal(CHAT, &begun(text, 0)).await, expected, "{text}");
        }
        if dialect == ChatDialect::Raw {
            continue;
        }
        // Reasoning may have been begun with anything, and the answer comes after it.
        let thinking = json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "Is it {", "closed": false}], "prefix": true});
        let mut thought = 0;
        for seed in 0..8 {
            let body = format!(
                r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}, {thinking}], "temperature": 1, "seed": {seed}, "max_tokens": 600, "response_format": {format}, {briefly}}}"#
            );
            let v = rig.complete(&body).await;
            let (message, _) = message(&v);
            assert!(is_report(&serde_json::from_str(message["content"].as_str().unwrap()).unwrap()), "{v}");
            thought += message["reasoning"].is_string() as u32;
        }
        assert!(thought > 0, "it went on thinking");
    }
}

/// `format!(r#"{{"type": "object", …` with one property.
fn property(schema: &str) -> String {
    format!(r#"{{"type": "object", "properties": {{"code": {schema}}}}}"#)
}

/// An answer is never less than what was asked for: a schema that cannot be enforced is refused, with the
/// keyword, its place and the reason, whether or not it is said to be strict.
async fn refuses_what_cannot_be_enforced<T: Tokenizer>(rig: &Rig<T>) {
    let one_of = r#"{"oneOf": [{"type": "object", "properties": {"a": {"type": "integer"}}}, {"type": "object", "properties": {"b": {"type": "integer"}}}]}"#;
    // Whether a text of three characters conforms shows when it ends, and then it is too late.
    let too_late = r#"{"oneOf": [{"type": "string", "maxLength": 5}, {"type": "string", "minLength": 3}]}"#;
    let cases = [
        (property(r#"{"type": "string", "pattern": "^[A-Z]{3}$"}"#), "unsupported_parameter", vec!["`pattern`", "/properties/code"]),
        (property(r#"{"type": "integer", "multipleOf": 5}"#), "unsupported_parameter", vec!["`multipleOf`", "/properties/code"]),
        (property(r#"{"not": {"type": "null"}}"#), "unsupported_parameter", vec!["`not`", "/properties/code"]),
        (property(r#"{"$ref": "https://example.com/schema.json"}"#), "unsupported_parameter", vec!["https://example.com/schema.json", "/properties/code"]),
        (one_of.to_owned(), "unsupported_parameter", vec!["`oneOf`", "`anyOf`"]),
        (property(too_late), "unsupported_parameter", vec!["`oneOf`", "/properties/code"]),
        (r##"{"$ref": "#"}"##.to_owned(), "invalid_value", vec!["cannot be enforced"]),
        (
            r#"{"type": "object", "properties": {"n": {"type": "integer", "minimum": 5, "maximum": 4}}, "required": ["n"]}"#.to_owned(),
            "invalid_value",
            vec!["cannot be enforced"],
        ),
    ];
    for (schema, code, said) in &cases {
        for strict in ["true", "false", "null"] {
            let body =
                ask(&format!(r#""response_format": {{"type": "json_schema", "json_schema": {{"name": "answer", "strict": {strict}, "schema": {schema}}}}}"#));
            let (status, v) = rig.post(&body).await;
            let (error, message) = (&v["error"], v["error"]["message"].as_str().unwrap());
            assert_eq!((status.as_u16(), &error["code"], &error["param"]), (400, &json!(code), &json!("response_format")), "{v}");
            assert!(said.iter().all(|part| message.contains(part)) && message.contains("the schema of `response_format`"), "{message}");
        }
        // Also where the answer has to be a call, and there is no text to hold to it.
        let call = r#""tool_choice": "required", "tools": [{"type": "function", "function": {"name": "f"}}, {"type": "function", "function": {"name": "g"}}]"#;
        let (status, v) = rig.post(&ask(&format!(r#""response_format": {}, {call}"#, format_of(schema)))).await;
        assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!(code), &json!("response_format")), "{v}");
        // A tool that is not strict is shown as it is, and so is one that the model is not to call.
        let tools = |strict: bool| format!(r#""tools": [{{"type": "function", "function": {{"name": "f", "strict": {strict}, "parameters": {schema}}}}}]"#);
        let (status, v) = rig.post(&ask(&tools(true))).await;
        assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!(code), &json!("tools")), "{v}");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(message.contains("the strict tool \"f\"") && said.iter().all(|part| message.contains(part)), "{v}");
        for free in [tools(false), format!(r#"{}, "tool_choice": "none""#, tools(true))] {
            rig.complete(&ask(&free)).await;
            assert!(rig.source.last().constraint.is_none());
        }
    }
    // What is no schema at all is refused by whoever sees it first, who says as much.
    for (schema, said) in [
        (property(r#"{"type": "string", "minLength": "3"}"#), ["`minLength`", "#/properties/code"]),
        (property(r#"{"type": "text"}"#), ["`type`", "#/properties/code"]),
        (r#"{"type": "object", "required": ["a", 1]}"#.to_owned(), ["`required`", "(at #)"]),
    ] {
        let tool = format!(r#""tools": [{{"type": "function", "function": {{"name": "f", "strict": true, "parameters": {schema}}}}}]"#);
        for (fields, param) in [(format!(r#""response_format": {}"#, format_of(&schema)), "response_format"), (tool, "tools")] {
            let (status, v) = rig.post(&ask(&fields)).await;
            assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!("invalid_value"), &json!(param)), "{v}");
            let message = v["error"]["message"].as_str().unwrap();
            assert!(said.iter().all(|part| message.contains(part)), "{message}");
        }
    }
    // Words that hold nobody to anything. `strict` says that there are none.
    for (word, name) in [(r#""format": "email""#, "`format`"), (r#""maxlength": 3"#, "`maxlength`")] {
        let schema = property(&format!(r#"{{"type": "string", {word}}}"#));
        let format = |strict: bool| {
            ask(&format!(r#""response_format": {{"type": "json_schema", "json_schema": {{"name": "answer", "strict": {strict}, "schema": {schema}}}}}"#))
        };
        let tool = ask(&format!(r#""tools": [{{"type": "function", "function": {{"name": "f", "strict": true, "parameters": {schema}}}}}]"#));
        for (body, param) in [(format(true), "response_format"), (tool, "tools")] {
            let (status, v) = rig.post(&body).await;
            assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!("unsupported_parameter"), &json!(param)), "{v}");
            let message = v["error"]["message"].as_str().unwrap();
            assert!([name, "#/properties/code", "`strict`"].iter().all(|part| message.contains(part)), "{message}");
        }
        rig.complete(&format(false)).await;
        assert!(rig.source.last().constraint.is_some(), "it is held to all the rest");
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 2 * cases.len() + 2, "nothing else was submitted");
}

#[tokio::test]
async fn what_cannot_be_enforced_is_refused_with_the_reason() {
    refuses_what_cannot_be_enforced(&scripted(server_config())).await;
    for grammar in FORMATS {
        refuses_what_cannot_be_enforced(&native(grammar, server_config())).await;
    }
}

/// What a request cannot have together with an answer that is held to something.
async fn refuses_what_does_not_go_together<T: Tokenizer>(rig: &Rig<T>) {
    let tool = |name: &str, strict: bool| format!(r#"{{"type": "function", "function": {{"name": "{name}", "strict": {strict}}}}}"#);
    let object = r#""response_format": {"type": "json_object"}"#;
    let (strict, free) = (format!(r#""tools": [{}]"#, tool("f", true)), format!(r#""tools": [{}]"#, tool("f", false)));
    let refused = |fields: String, param: &'static str, said: &'static str| async move {
        let (status, v) = rig.post(&ask(&fields)).await;
        assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!("invalid_value"), &json!(param)), "{fields}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(said), "{v}");
    };
    // An answer that is held to something ends when that is complete.
    for held in [object, &strict] {
        refused(format!(r#""ignore_eos": true, {held}"#), "ignore_eos", "`response_format`").await;
    }
    refused(format!(r#""stop": ["}}"], {object}"#), "stop", "`response_format`").await;
    // Two tools of a name: which of them is it?
    for tools in [[tool("f", true), tool("f", false)], [tool("f", false), tool("f", true)], [tool("f", true), tool("f", true)]] {
        refused(format!(r#""tools": [{}]"#, tools.join(", ")), "tools", "\"f\"").await;
    }
    // What would do nothing where it stands, though somebody counts on it.
    for (format, said) in [
        (r#"{"type": "json_object", "schema": {"type": "object"}}"#, "has no `schema`"),
        (r#"{"type": "text", "json_schema": {"name": "answer", "schema": {}}}"#, "has no `json_schema`"),
        (r#"{"type": "json_schema", "strict": true, "json_schema": {"name": "answer", "schema": {}}}"#, "has no `strict`"),
        // As TGI has it, and as a response has it.
        (r#"{"type": "json_object", "value": {"type": "object"}}"#, "has no `value`"),
        (r#"{"type": "json_schema", "name": "answer", "schema": {}}"#, "has no `name`"),
        // Somebody wanted it strict.
        (r#"{"type": "json_schema", "json_schema": {"name": "answer", "schema": {}, "strcit": true}}"#, "has no `strcit`"),
    ] {
        refused(format!(r#""response_format": {format}"#), "response_format", said).await;
    }
    refused(r#""tools": [{"type": "function", "strict": true, "function": {"name": "f"}}]"#.to_owned(), "tools", "`strict`").await;
    let submitted = || rig.source.requests.lock().unwrap().len();
    assert_eq!(submitted(), 0);
    // All of these do go together.
    for fields in [
        format!(r#""ignore_eos": false, {object}, {strict}"#),
        format!(r#""ignore_eos": true, {free}"#),
        format!(r#""ignore_eos": true, "tool_choice": {{"type": "function", "function": {{"name": "f"}}}}, "parallel_tool_calls": false, {free}"#),
        format!(r#""ignore_eos": true, "tool_choice": "none", {strict}"#),
        format!(r#""stop": ["END"], {strict}"#),
        format!(r#""tools": [{}, {}]"#, tool("f", false), tool("f", false)),
        format!(r#""tool_choice": "required", "tools": [{}, {}]"#, tool("f", false), tool("f", false)),
    ] {
        rig.complete(&ask(&fields)).await;
    }
    assert_eq!(submitted(), 7);
    // An answer that has to be a call of one of the tools is held to that, strict or not.
    let two = format!(r#""tools": [{}, {}]"#, tool("f", false), tool("g", false));
    for choice in [r#""required""#, r#"{"type": "function", "function": {"name": "f"}}"#] {
        refused(format!(r#""ignore_eos": true, "tool_choice": {choice}, {two}"#), "ignore_eos", "a call that is required").await;
    }
}

#[tokio::test]
async fn what_does_not_go_with_a_constraint_is_refused() {
    refuses_what_does_not_go_together(&scripted(server_config())).await;
    for grammar in FORMATS {
        refuses_what_does_not_go_together(&native(grammar, server_config())).await;
    }
}

/// An endpoint ignores the fields that it does not know, but not a format: that has another name there, or none.
#[tokio::test]
async fn a_format_is_refused_where_nobody_would_keep_it() {
    let rig = scripted(server_config());
    let texts = r#""messages": [{"role": "user", "content": "hi"}]"#;
    for (path, input, name) in [
        ("/v1/completions", r#""prompt": "hi""#, "response_format"),
        ("/v1/completions", r#""prompt": "hi""#, "text.format"),
        ("/v1/responses", r#""input": "hi""#, "response_format"),
        ("/v1/chat/completions", texts, "text.format"),
    ] {
        let with = |format: &str| match name {
            "text.format" => format!(r#"{{"model": "spark", {input}, "text": {{"format": {format}}}}}"#),
            _ => format!(r#"{{"model": "spark", {input}, "{name}": {format}}}"#),
        };
        for format in [r#"{"type": "json_object"}"#, &format_of(r#"{"type": "object"}"#), r#""json_object""#] {
            let (status, v) = rig.post_to(path, &with(format)).await;
            assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!("unsupported_parameter"), &json!(name)), "{path}: {v}");
        }
        for text in ["null", r#"{"type": "text"}"#] {
            rig.answer(path, &with(text)).await;
        }
    }
    // §6.10 has `response_format` as a field of a completion, which a text is the one value of. So it is no
    // unknown field to a server that refuses those, and what it refuses of it, it refuses as every server does.
    let strict = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let with = |format: &str| format!(r#"{{"model": "spark", "prompt": "hi", "response_format": {format}}}"#);
    for text in ["null", r#"{"type": "text"}"#] {
        strict.answer("/v1/completions", &with(text)).await;
    }
    for format in [r#"{"type": "json_object"}"#, &format_of(r#"{"type": "object"}"#), r#""json_object""#] {
        let (said, says) = (rig.post_to("/v1/completions", &with(format)).await, strict.post_to("/v1/completions", &with(format)).await);
        assert_eq!(said, says, "{format}");
        assert_eq!((says.0.as_u16(), &says.1["error"]["code"], &says.1["error"]["param"]), (400, &json!("unsupported_parameter"), &json!("response_format")));
        assert!(says.1["error"]["message"].as_str().unwrap().contains("a chat has `response_format`"), "{}", says.1);
    }
    // The other endpoints have it under another name, or hold answers to it.
    let (status, v) = strict.post_to("/v1/responses", r#"{"model": "spark", "input": "hi", "response_format": {"type": "text"}}"#).await;
    assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!("unsupported_parameter"), &json!("response_format")), "{v}");
    // As vLLM, SGLang and llama.cpp have it.
    for (name, value) in [
        ("guided_json", r#"{"type": "object"}"#),
        ("structured_outputs", r#"{"json": {}}"#),
        ("regex", r#""[a-z]+""#),
        ("json_schema", r#"{"type": "object"}"#),
    ] {
        let (status, v) = rig.post(&ask(&format!(r#""{name}": {value}"#))).await;
        assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!("unsupported_parameter"), &json!(name)), "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("a chat has `response_format`"), "{v}");
    }
}

/// Whoever asks for nothing gets what there was before, to the last bit: no rules, no checks.
async fn makes_rules_for_what_is_asked<T: Tokenizer>(rig: &Rig<T>) {
    let tool = |strict: &str| format!(r#""tools": [{{"type": "function", "function": {{"name": "f", "parameters": {{}}{strict}}}}}]"#);
    for (fields, held) in [
        (r#""seed": 1"#.to_owned(), false),
        (r#""response_format": {"type": "text"}"#.to_owned(), false),
        (r#""response_format": null"#.to_owned(), false),
        (tool(""), false),
        (tool(r#", "strict": null"#), false),
        (tool(r#", "strict": true"#), true),
        (format!(r#"{}, "tool_choice": "required""#, tool("")), true),
        (format!(r#"{}, "response_format": {{"type": "json_object"}}"#, tool("")), true),
        (r#""response_format": {"type": "json_schema", "json_schema": {"name": "anything", "schema": {}}}"#.to_owned(), true),
    ] {
        rig.complete(&ask(&fields)).await;
        assert_eq!(rig.source.last().constraint.is_some(), held, "{fields}");
    }
}

#[tokio::test]
async fn only_a_format_a_strict_tool_or_a_required_call_makes_rules() {
    makes_rules_for_what_is_asked(&scripted(server_config())).await;
    for grammar in FORMATS {
        makes_rules_for_what_is_asked(&native(grammar, server_config())).await;
    }
}

/// A tokenizer without a token for a byte.
struct Without(Arc<dyn Tokenizer>, u8);

impl Tokenizer for Without {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        self.0.encode(text, out);
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.0.special(name)
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        self.0.decode_stream()
    }
    fn is_special(&self, id: TokenId) -> bool {
        self.0.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.0.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        let bytes = self.0.token_bytes(id);
        if bytes.contains(&self.1) {
            vec![]
        } else {
            bytes
        }
    }
}

/// An answer that cannot go on is refused, and nobody else hears of it: the engine goes on, and so does
/// whoever is served beside it.
#[tokio::test]
async fn an_answer_that_cannot_go_on_is_an_error_of_its_request_alone() {
    let (engine, tokenizer, _) = engine(EngineOptions::default());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    for grammar in ALL {
        // It can say nothing that has a `7` in it.
        let model = Model::new(&engine, Arc::new(Without(tokenizer.clone(), b'7')), grammar, server_config());
        let beside = ask(r#""seed": 5, "max_tokens": 60, "ignore_eos": true"#);
        let alone = model.complete(&beside).await;
        let before = model.engine.stats();
        let schema = r#"{"type": "object", "properties": {"n": {"const": 1234567}}, "required": ["n"]}"#;
        let tool =
            format!(r#""tool_choice": "required", "tools": [{{"type": "function", "function": {{"name": "f", "strict": true, "parameters": {schema}}}}}]"#);
        let format = format!(r#""response_format": {}"#, format_of(schema));
        for held in [&format, &tool] {
            let held = |more: &str| ask(&format!(r#""seed": 1, "max_tokens": 300, {held}, {}{more}"#, briefly(&model)));
            let body = held("");
            let ((status, v), other) = tokio::join!(model.post(&body), model.complete(&beside));
            assert_eq!((status.as_u16(), &v["error"]["code"], v["error"].get("param")), (400, &json!("invalid_value"), Some(&Value::Null)), "{v}");
            assert!(v["error"]["message"].as_str().unwrap().contains("the model has no token for"), "{v}");
            assert_eq!(other["choices"], alone["choices"]);
            // In a stream that has begun it is the last event.
            let events = model.events(&held(r#", "stream": true"#)).await;
            let Some(SseEvent::Data(last)) = events.last() else { panic!("{events:?}") };
            assert_eq!((error_code(last).as_str(), last["error"]["type"].as_str()), ("invalid_value", Some("invalid_request_error")));
        }
        let after = model.engine.stats();
        assert_eq!((after.failed - before.failed, after.completed - before.completed), (4, 2));
        assert!(call(&model.app, get("/metrics")).await.2.contains("sparkplug_device_errors_total 0\n"), "nothing is wrong with the device");
        assert_eq!(model.complete(&beside).await["choices"], alone["choices"], "the engine goes on");
        assert_eq!((model.state.metrics().outcome(Outcome::Rejected), model.state.metrics().outcome(Outcome::Failed)), (4, 0));
        // It can be said without that byte, so another answer is found.
        let or_not = r#"{"type": "object", "properties": {"n": {"enum": [7, 17, 8]}}, "required": ["n"]}"#;
        let v = model.complete(&ask(&format!(r#""seed": 1, "max_tokens": 300, "response_format": {}, {}"#, format_of(or_not), briefly(&model)))).await;
        assert_eq!(serde_json::from_str::<Value>(message(&v).0["content"].as_str().unwrap()).unwrap(), json!({"n": 8}));
    }
}

/// What the rules cost is counted: a mask for each token of an answer that is held, and the time it took, whether the
/// engine's thread drew it or one of its workers beside others.
#[tokio::test]
async fn the_masks_of_a_held_answer_are_counted() {
    let model = &models_over(EngineOptions { slots: 4, max_concurrency: 4, ..Default::default() })[0];
    let counted = || async {
        let text = call(&model.app, get("/metrics")).await.2;
        let of = |name: &str| text.lines().find_map(|l| l.strip_prefix(name)?.trim().parse::<f64>().ok()).unwrap_or_else(|| panic!("no {name} in\n{text}"));
        (of("sparkplug_constraint_masks_total"), of("sparkplug_constraint_mask_seconds_total"))
    };
    model.complete(&ask(r#""seed": 1, "max_tokens": 20"#)).await;
    assert_eq!(counted().await, (0.0, 0.0), "nobody was held to anything");
    let held = |seed: u32| ask(&format!(r#""seed": {seed}, "max_tokens": 60, "response_format": {}, {}"#, format_of(REPORT), briefly(model)));
    let tokens = |v: &Value| v["usage"]["completion_tokens"].as_u64().unwrap() as f64;
    let said = tokens(&model.complete(&held(1)).await);
    let alone = counted().await;
    assert!(alone.0 >= said - 1.0 && alone.1 > 0.0, "{alone:?} for {said} tokens");
    let bodies = [2, 3, 4, 5].map(held);
    let (a, b, c, d) = tokio::join!(model.complete(&bodies[0]), model.complete(&bodies[1]), model.complete(&bodies[2]), model.complete(&bodies[3]));
    let said: f64 = [a, b, c, d].iter().map(tokens).sum();
    let beside = counted().await;
    assert!(beside.0 - alone.0 >= said - 4.0 && beside.1 > alone.1, "{alone:?}, {beside:?} for {said} tokens");
}

/// For measurements an answer is as long as it may be, whatever the model says.
#[tokio::test]
async fn an_answer_goes_on_past_its_end_if_that_is_to_be_ignored() {
    for model in models() {
        let eager = inclined(&model, [0, 0, 0, 12]);
        for (more, k) in [("", 0), ("", 2), (r#", "stream": true, "stream_options": {"include_usage": true}"#, 1)] {
            let fields = |ignore: bool| ask(&format!(r#""seed": 1, "max_tokens": 50, "ignore_eos": {ignore}, "x_mtp_k": {k}, {eager}{more}"#));
            let mut ends = vec![];
            for ignore in [true, false] {
                ends.push(if more.is_empty() {
                    let v = model.complete(&fields(ignore)).await;
                    (message(&v).1.to_owned(), v["usage"]["completion_tokens"].as_u64().unwrap())
                } else {
                    let a = assemble(&model.stream(&fields(ignore)).await);
                    (a.finish_reason.unwrap(), a.usage.unwrap()["completion_tokens"].as_u64().unwrap())
                });
            }
            assert_eq!(ends[0], ("length".to_owned(), 50), "{:?}", model.grammar);
            assert!(ends[1].0 == "stop" && ends[1].1 < 50, "{:?}: {ends:?}", model.grammar);
        }
    }
}

#[tokio::test]
async fn schema_decimals_reach_the_answer_grammar() {
    use sparkplug_grammar::{Grammar, GrammarOptions, GrammarState};

    let rig = scripted(server_config());
    for (schema, probes) in [
        (r#"{"type":"integer","minimum":1.0000000000000001,"maximum":2}"#, ["1", "2"]),
        (r#"{"const":9007199254740993.0}"#, ["9007199254740992", "9007199254740993"]),
        (r#"{"const":9007199254740993}"#, ["9007199254740992", "9007199254740993"]),
        (r#"{"const":0.1}"#, ["0", "0.1"]),
        (r#"{"const":1e3}"#, ["1", "1000"]),
    ] {
        let direct = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
        let format = format_of(schema);
        let fields = format!(r#""response_format": {format}"#);
        rig.complete(&ask(&fields)).await;
        let old = rig.source.last();
        let fields = format!(r#""x_exact_schema_numbers": true, {fields}"#);
        rig.complete(&ask(&fields)).await;
        let request = rig.source.last();
        assert_eq!(request.prompt, old.prompt);
        for text in probes {
            let mut state = GrammarState::new(&direct);
            let accepted = state.advance(text.as_bytes()) && state.end();
            let tokens = rig.ids(&[text, "</s>"]);
            let mut answer = request.constraint.clone().unwrap();
            assert_eq!(answer.allowed(&tokens) == tokens.len(), accepted, "{schema} with {text}");
        }
    }
}

#[tokio::test]
async fn exact_bounds_survive_schema_aliases_and_strict_tools() {
    let rig = scripted(server_config());
    let bound = r#"{"type":"integer","minimum":0,"minim\u0075m":1.0000000000000001,"maximum":2}"#;
    let params = format!(r#"{{"type":"object","properties":{{"n":{bound}}},"required":["n"],"additionalProperties":false}}"#);
    let chat = json!({"model":"spark","messages":[{"role":"user","content":"q"}],"x_exact_schema_numbers":true});
    let what = |mut v: Value, key: &str, value: Value| {
        v[key] = value;
        v.to_string().replace("\"BOUND\"", bound).replace("\"PARAMS\"", &params)
    };
    let messages = "/v1/messages";
    let responses = "/v1/responses";
    let input = json!({"model":"spark","input":"q","x_exact_schema_numbers":true});
    let format = json!({"type":"json_schema","name":"n","schema":"BOUND","strict":true});
    let mut m = chat.clone();
    m["max_tokens"] = json!(32);
    let alias = json!({"type":"json_schema","json_schema":{"name":"n","custom_schema":"BOUND","strict":true}});
    let function = json!({"name":"check","strict":true,"parameters":"PARAMS"});
    for (path, body, tool) in [
        (CHAT, what(chat.clone(), "response_format", alias), false),
        (responses, what(input.clone(), "text", json!({"format":format})), false),
        (messages, what(m.clone(), "output_config", json!({"format":{"type":"json_schema","schema":"BOUND"}})), false),
        (CHAT, what(chat, "tools", json!([{"type":"function","function":function}])), true),
        (responses, what(input, "tools", json!([{"type":"function","name":"check","strict":true,"parameters":"PARAMS"}])), true),
        (messages, what(m, "tools", json!([{"name":"check","strict":true,"input_schema":"PARAMS"}])), true),
    ] {
        let mut request = to(path, &body);
        if path == messages {
            request.headers_mut().insert("anthropic-version", "2023-06-01".parse().unwrap());
        }
        let (status, _, reply) = call(&rig.app, request).await;
        assert_eq!(status.as_u16(), 200, "{path}: {reply}");
        let mut answer = rig.source.last().constraint.unwrap();
        for (n, allowed) in [("1", false), ("2", true)] {
            let ids = if tool { rig.ids(&["[TOOL_CALLS]", "check", "[ARGS]", &format!(r#"{{"n": {n}}}"#), "</s>"]) } else { rig.ids(&[n, "</s>"]) };
            assert_eq!(answer.allowed(&ids) == ids.len(), allowed, "{body} with {n}");
        }
    }
}

#[tokio::test]
async fn a_named_tool_can_hold_for_every_call() {
    let rig = scripted(server_config());
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    for strict in [[false, false], [true, true], [true, false], [false, true]] {
        let tool = |name, strict| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}, "strict": strict}});
        let tools = [tool("lookup", strict[0]), tool("modify", strict[1]), tool("lookup_all", strict[1])];
        let mut fields = json!({"messages": [{"role": "user", "content": "q"}], "tool_choice": named, "tools": tools, "parallel_tool_calls": true});
        rig.complete(&body(fields.clone())).await;
        let plain = rig.source.last();
        fields["x_named_tool_only"] = json!(true);
        rig.complete(&body(fields)).await;
        let held = rig.source.last();
        assert_eq!(held.prompt, plain.prompt);
        let first = rig.ids(&["{}", "[TOOL_CALLS]"]);
        for (request, only) in [(plain, false), (held, true)] {
            let mut answer = request.constraint.unwrap();
            assert_eq!(answer.allowed(&first), first.len());
            answer.commit(&first);
            let mut mask = vec![0; (rig.engine.info().vocab_size as usize).div_ceil(64)];
            answer.masks(&[], &mut mask);
            let allows = |b| {
                let t = rig.byte(b) as usize;
                mask[t / 64] & (1 << (t % 64)) != 0
            };
            assert!(allows(b'l'));
            let mut names = vec![];
            for name in ["lookup", "modify", "lookup_all"] {
                let ids = rig.ids(&[name, "[ARGS]", "{}", "</s>"]);
                let mut fork = answer.clone();
                if fork.allowed(&ids) == ids.len() {
                    fork.commit(&ids);
                    names.push(name);
                }
            }
            assert_eq!((allows(b'm'), names), if only { (false, vec!["lookup"]) } else { (true, vec!["lookup", "modify", "lookup_all"]) });
        }
    }
}

#[tokio::test]
async fn named_calls_keep_the_selected_function_across_endpoints() {
    let rig = scripted(server_config());
    let function = |name| json!({"type":"function","name":name,"parameters":{"type":"object"}});
    let namespace = json!({"type":"namespace","name":"files","tools":[function("read"),function("write")]});
    let selected = json!({"type":"function","name":"files__read"});
    let tool = |name| json!({"name":name,"input_schema":{"type":"object"}});
    for (path, fields, name, other) in [
        ("/v1/responses", json!({"input":"q","tools":[namespace],"tool_choice":selected}), "files__read", "files__write"),
        (
            "/v1/messages",
            json!({"messages":[{"role":"user","content":"q"}],"tools":[tool("read"),tool("write")],"tool_choice":{"type":"tool","name":"read"},"max_tokens":64}),
            "read",
            "write",
        ),
    ] {
        for stream in [false, true] {
            let mut fields = fields.clone();
            fields["stream"] = json!(stream);
            fields["x_named_tool_only"] = json!(true);
            let mut req = to(path, &body(fields));
            req.headers_mut().insert("anthropic-version", "2023-06-01".parse().unwrap());
            let script = |name: &str| rig.ids(&["{}", "[TOOL_CALLS]", name, "[ARGS]", "{}", "</s>"]);
            rig.source.script(vec![script(name)]);
            let (status, _, reply) = call(&rig.app, req).await;
            assert_eq!(status.as_u16(), 200, "{reply}");
            let mut held = rig.source.last().constraint.unwrap();
            assert_eq!(held.allowed(&script(name)), script(name).len());
            assert!(held.allowed(&script(other)) < script(other).len());
            assert!(reply.matches(r#""name":"read""#).count() >= 2, "{reply}");
        }
    }
}

#[tokio::test]
async fn parallel_repeats_keep_distinct_call_ids_and_the_chosen_name() {
    let (engine, tokenizer, _) = engine(EngineOptions::default());
    let model = Model::new(&engine, Arc::new(tokenizer), None, server_config());
    let eager = inclined(&model, [6, 14, 0, 0]);
    let (tools, _) = alike([true; 4]);
    let choice = &choices()[2].0;
    for parallel in [false, true] {
        let fields = format!(r#""tools":{tools},"tool_choice":{choice},"parallel_tool_calls":{parallel},"x_named_tool_only":true,"max_tokens":96,{eager}"#);
        let v = model.complete(&ask_with(1, &fields)).await;
        let calls = message(&v).0["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len() > 1, parallel, "{v}");
        assert!(calls.iter().all(|c| c["function"]["name"] == "get_weather"));
        assert_eq!(calls.iter().map(|c| c["id"].as_str().unwrap()).collect::<HashSet<_>>().len(), calls.len());
        let stream = assemble(&model.stream(&ask_with(1, &format!(r#"{fields}, "stream":true"#))).await);
        assert_eq!(stream.tool_calls.len(), calls.len());
        assert!(stream.tool_calls.iter().all(|(_, name, _)| name == "get_weather"));
    }
    let mut invalid = tools;
    invalid[0]["function"]["parameters"] = json!({"type": "string", "pattern": "x"});
    let fields = format!(r#""tools":{invalid},"tool_choice":{choice},"x_named_tool_only":true"#);
    let (status, _, reply) = call(&model.app, to(CHAT, &ask(&fields))).await;
    assert_eq!(status.as_u16(), 400, "{reply}");
}

#[tokio::test]
async fn cached_grammars_give_the_same_masks_as_fresh_ones() {
    let uncached = scripted(server_config());
    let rig = scripted(ServerConfig { cache_grammars: true, ..server_config() });
    let words = (rig.engine.info().vocab_size as usize).div_ceil(64);
    let response = |schema: &str| format!(r#""response_format": {}"#, format_of(schema));
    let ab = r#"{"type":"object","properties":{"a":{"const":1},"b":{"const":2}},"required":["a","b"]}"#;
    let ba = r#"{"type":"object","properties":{"b":{"const":2},"a":{"const":1}},"required":["a","b"]}"#;
    let bound = |min| response(&format!(r#"{{"type":"integer","minimum":{min},"maximum":2}}"#));
    let tool = |name| {
        let tools = format!(r#"[{{"type":"function","function":{{"name":"{name}","strict":true,"parameters":{ab}}}}}]"#);
        format!(r#""tools":{tools},"tool_choice":{{"type":"function","function":{{"name":"{name}"}}}},"x_named_tool_only":true"#)
    };
    let prefix = r#",{"role":"assistant","content":"{\"b\":2,"}"#;
    for (tail, fields, pieces) in [
        ("", r#""response_format":{"type":"json_object"}"#.to_owned(), vec!["{}"]),
        ("", response(ab), vec![r#"{"a": 1, "b": 2}"#]),
        ("", response(ba), vec![r#"{"b": 2, "a": 1}"#]),
        (prefix, format!(r#""continue_final_message":true, {}"#, response(ab)), vec![r#""a":1}"#]),
        ("", bound("1.0000000000000001"), vec!["2"]),
        ("", bound("1.0"), vec!["1"]),
        ("", tool("read"), vec![r#"{"a": 1, "b": 2}"#]),
        ("", tool("again"), vec![r#"{"a": 1, "b": 2}"#, "[TOOL_CALLS]", "again", "[ARGS]", r#"{"a": 1, "b": 2}"#]),
    ] {
        let body = format!(r#"{{"model":"spark","messages":[{{"role":"user","content":"hi"}}{tail}],"x_exact_schema_numbers":true,{fields}}}"#);
        rig.complete(&body).await;
        rig.complete(&body).await;
        let warm = rig.source.last();
        uncached.complete(&body).await;
        let fresh = uncached.source.last();
        assert_eq!(warm.prompt, fresh.prompt);
        let (mut warm, mut fresh) = (warm.constraint.unwrap(), fresh.constraint.unwrap());
        let mut ids = rig.ids(&pieces);
        ids.push(rig.tok_id("</s>"));
        for (i, &id) in ids.iter().enumerate() {
            let drafts = &ids[i..ids.len().min(i + 2)];
            let mut a = vec![0; words * (1 + drafts.len())];
            let mut b = a.clone();
            warm.masks(drafts, &mut a);
            fresh.masks(drafts, &mut b);
            assert_eq!(a, b, "{fields}, token {i}");
            assert!(sparkplug_grammar::mask_has(&a, id));
            warm.commit(&[id]);
            fresh.commit(&[id]);
        }
    }
    let strict = response(r#"{"type":"string","format":"email"}"#);
    rig.complete(&ask(&strict.replace("true", "false"))).await;
    let refusal = uncached.post(&ask(&strict)).await;
    assert_eq!(refusal.0.as_u16(), 400);
    assert_eq!(rig.post(&ask(&strict)).await, refusal);
}

//! `text.format` and strict tools of `POST /v1/responses`: the model, the prompt and the rules of a chat, and so
//! the answer of a chat. What the rules are worth is tested in `response_format.rs`.
mod common;
#[path = "common/models.rs"]
mod models;

use std::sync::Arc;

use common::*;
use models::*;
use serde_json::{json, Value};
use sparkplug_core::Tokenizer;

const PATH: &str = "/v1/responses";
const SCHEMA: &str = r#"{"type": "object", "properties": {"city": {"type": "string", "maxLength": 9}, "degrees": {"type": "integer", "minimum": -40, "maximum": 50}}, "required": ["city", "degrees"], "additionalProperties": false}"#;

fn conforms(text: &str) -> bool {
    let v: Value = serde_json::from_str(text).unwrap();
    let (city, degrees) = (v["city"].as_str().unwrap(), v["degrees"].as_i64().unwrap());
    city.chars().count() <= 9 && (-40..=50).contains(&degrees) && v.as_object().unwrap().len() == 2
}

fn models() -> Vec<Model> {
    let (engine, tokenizer, _) = engine(EngineOptions::default());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    ALL.map(|grammar| Model::new(&engine, tokenizer.clone(), grammar, server_config())).into()
}

/// A body with the fields of both, so that the model does the same in either endpoint: it comes to an end of
/// its thoughts, its calls and its answer.
fn body(model: &Model, seed: u32, own: Value) -> String {
    let bias: Value = model.marks().into_iter().flatten().map(|mark| (mark.to_string(), json!(8))).collect::<serde_json::Map<_, _>>().into();
    let mut body = json!({"model": "spark", "temperature": 1, "seed": seed, "logit_bias": bias});
    body.as_object_mut().unwrap().extend(own.as_object().unwrap().clone());
    body.to_string()
}

async fn answer(model: &Model, body: &str) -> Value {
    let (status, _, text) = call(&model.app, to(PATH, body)).await;
    assert_eq!(status.as_u16(), 200, "{:?}: {text}", model.grammar);
    serde_json::from_str(&text).unwrap()
}

/// What an answer says and calls, by either endpoint.
#[derive(Debug, Default, PartialEq)]
struct Said {
    text: String,
    calls: Vec<(String, String)>,
}

fn of_a_chat(v: &Value) -> Said {
    let message = &v["choices"][0]["message"];
    let calls = message["tool_calls"].as_array().into_iter().flatten();
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    Said { text: text(&message["content"]), calls: calls.map(|c| (text(&c["function"]["name"]), text(&c["function"]["arguments"]))).collect() }
}

fn of_a_response(v: &Value) -> Said {
    let mut said = Said::default();
    let text = |v: &Value| v.as_str().unwrap().to_owned();
    for item in v["output"].as_array().unwrap() {
        match item["type"].as_str().unwrap() {
            "message" => said.text += item["content"][0]["text"].as_str().unwrap(),
            "function_call" => said.calls.push((text(&item["name"]), text(&item["arguments"]))),
            _ => {}
        }
    }
    said
}

#[tokio::test]
async fn a_response_is_held_to_its_format_as_a_chat_is() {
    let schema: Value = serde_json::from_str(SCHEMA).unwrap();
    // As the client writes it: what belongs to the schema stands beside the type.
    let format = json!({"type": "json_schema", "name": "weather", "strict": true, "schema": schema});
    let of_the_chat = json!({"type": "json_schema", "json_schema": {"name": "weather", "strict": true, "schema": schema}});
    for model in models() {
        for seed in 0..8 {
            let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 600, "response_format": of_the_chat});
            let own = json!({"input": "hi", "max_output_tokens": 600, "text": {"format": format, "verbosity": "low"}});
            let v = answer(&model, &body(&model, seed, own.clone())).await;
            assert_eq!((&v["status"], &v["text"]), (&json!("completed"), &json!({"format": format, "verbosity": "low"})), "{v}");
            let said = of_a_response(&v);
            assert!(conforms(&said.text) && said.calls.is_empty(), "{v}");
            assert_eq!(said, of_a_chat(&model.complete(&body(&model, seed, chat)).await), "{:?}", model.grammar);
            let mut streamed = own;
            streamed["stream"] = json!(true);
            let (_, _, text) = call(&model.app, to(PATH, &body(&model, seed, streamed))).await;
            let events: Vec<Value> = text.lines().filter_map(|line| line.strip_prefix("data: ")).map(|data| serde_json::from_str(data).unwrap()).collect();
            let deltas = events.iter().filter(|e| e["type"] == "response.output_text.delta").map(|e| e["delta"].as_str().unwrap());
            assert_eq!(deltas.collect::<String>(), said.text);
            assert_eq!(events.last().unwrap()["response"]["text"]["format"], format);
        }
        let v = answer(&model, &body(&model, 1, json!({"input": "hi", "max_output_tokens": 90, "text": {"format": {"type": "json_object"}}}))).await;
        assert!(v["text"]["format"] == json!({"type": "json_object"}) && of_a_response(&v).text.starts_with('{'), "{v}");
        // What says nothing, it does not repeat.
        let v = answer(&model, &body(&model, 1, json!({"input": "hi", "max_output_tokens": 9, "text": {"format": {"type": "text", "of": null}}}))).await;
        assert_eq!(v["text"]["format"], json!({"type": "text"}));
    }
}

#[tokio::test]
async fn a_strict_tool_of_a_response_is_called_as_a_chat_calls_it() {
    let schema: Value = serde_json::from_str(SCHEMA).unwrap();
    let function = |name: &str| json!({"name": name, "description": "It does.", "strict": true, "parameters": schema});
    let flat = |name: &str| {
        let mut tool = function(name);
        tool["type"] = json!("function");
        tool
    };
    for model in models() {
        for (seed, choice) in (0..8).flat_map(|seed| [(seed, "required"), (seed, "auto")]) {
            let own =
                json!({"input": "hi", "max_output_tokens": 600, "parallel_tool_calls": false, "tool_choice": choice, "tools": [flat("one"), flat("two")]});
            let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 600, "parallel_tool_calls": false, "tool_choice": choice,
                "tools": [{"type": "function", "function": function("one")}, {"type": "function", "function": function("two")}]});
            let v = answer(&model, &body(&model, seed, own)).await;
            assert_eq!((&v["status"], &v["tools"][0]["strict"]), (&json!("completed"), &json!(true)), "{v}");
            let said = of_a_response(&v);
            assert!(said.calls.len() == 1 || said.calls.is_empty() && choice == "auto", "{v}");
            assert!(said.calls.iter().all(|(name, arguments)| ["one", "two"].contains(&name.as_str()) && conforms(arguments)), "{v}");
            assert_eq!(said, of_a_chat(&model.complete(&body(&model, seed, chat)).await), "{:?}", model.grammar);
        }
    }
}

/// In the words of the request, which has other names for the fields of a chat.
#[tokio::test]
async fn what_cannot_be_enforced_is_refused_by_the_name_it_has_here() {
    let pattern = json!({"type": "object", "properties": {"code": {"type": "string", "pattern": "^a"}}});
    let schema = |schema: &Value, strict: bool| json!({"text": {"format": {"type": "json_schema", "name": "n", "strict": strict, "schema": schema}}});
    let tool = json!({"tools": [{"type": "function", "name": "f", "strict": true, "parameters": pattern}]});
    let object = json!({"format": {"type": "json_object"}});
    let of_no_use = json!({"text": {"format": {"type": "json_object", "schema": {"type": "object"}}}});
    let mistyped = json!({"text": {"format": {"type": "json_schema", "name": "n", "strcit": true, "schema": {"type": "object"}}}});
    for model in models() {
        for (fields, code, param, says) in [
            (schema(&pattern, true), "unsupported_parameter", "text.format", vec!["the schema of `text.format`", "`pattern`", "#/properties/code"]),
            (schema(&pattern, false), "unsupported_parameter", "text.format", vec!["`pattern`", "#/properties/code"]),
            (schema(&json!({"type": "text"}), true), "invalid_value", "text.format", vec!["`type`"]),
            (tool.clone(), "unsupported_parameter", "tools", vec!["the strict tool \"f\"", "`pattern`"]),
            (of_no_use.clone(), "invalid_value", "text.format", vec!["`text.format`", "has no `schema`"]),
            (mistyped.clone(), "invalid_value", "text.format", vec!["`text.format`", "has no `strcit`"]),
            (json!({"text": object, "ignore_eos": true}), "invalid_value", "ignore_eos", vec!["`text.format`"]),
            (json!({"text": object, "stop": ["}"]}), "invalid_value", "stop", vec!["`text.format`"]),
        ] {
            let mut own = fields;
            own["input"] = json!("hi");
            let (status, _, text) = call(&model.app, to(PATH, &body(&model, 0, own))).await;
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!((status.as_u16(), &v["error"]["code"], &v["error"]["param"]), (400, &json!(code), &json!(param)), "{v}");
            let message = v["error"]["message"].as_str().unwrap();
            assert!(says.iter().all(|part| message.contains(part)) && !message.contains("response_format"), "{message}");
        }
    }
}

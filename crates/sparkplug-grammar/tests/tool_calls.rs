//! Calls of tools: whose arguments they are, one call or several, and tools that take nothing.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/model.rs"]
mod model;

use common::*;
use model::{model, outputs, END};
use serde_json::Value as Schema;
use sparkplug_grammar::*;
use std::sync::Arc;

/// Tools by name, with parameters and arguments for them. Some of the names begin alike.
const TOOLS: [(&str, &str, &str); 5] = [
    ("get", r#"{"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"], "additionalProperties": false}"#, r#"{"key": "a"}"#),
    (
        "get_weather",
        r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 14}}, "required": ["city"], "additionalProperties": false}"#,
        r#"{"city": "Orléans", "days": 14}"#,
    ),
    (
        "get_weather_v2",
        r#"{"type": "object", "properties": {"at": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}}, "required": ["at"], "additionalProperties": false}"#,
        r#"{"at": [47.9, -1.9]}"#,
    ),
    (
        "set",
        r#"{"type": "object", "properties": {"key": {"type": "string"}, "value": {}}, "required": ["key", "value"], "additionalProperties": false}"#,
        r#"{"key": "a", "value": {"b": [null]}}"#,
    ),
    ("now", r#"{"type": "object", "properties": {}, "additionalProperties": false}"#, "{}"),
];

/// Any of the tools, as models write a call that have no control token for its parts.
fn any_call() -> String {
    let calls = TOOLS.map(|(name, parameters, _)| {
        format!(r#"{{"type": "object", "properties": {{"name": {{"const": "{name}"}}, "arguments": {parameters}}}, "required": ["name", "arguments"], "additionalProperties": false}}"#)
    });
    format!(r#"{{"anyOf": [{}]}}"#, calls.join(", "))
}

#[test]
fn arguments_are_those_of_the_tool_that_is_named() {
    let schema = any_call();
    let parsed: Schema = serde_json::from_str(&schema).unwrap();
    let with = |options| Arc::new(Grammar::json_schema(&schema, &options).unwrap());
    let (canonical, complete) = (with(GrammarOptions::canonical()), with(GrammarOptions::complete()));
    assert!(canonical.is_free_of_dead_ends() && complete.is_free_of_dead_ends());
    for (i, (name, ..)) in TOOLS.iter().enumerate() {
        for (j, (.., arguments)) in TOOLS.iter().enumerate() {
            let call = format!(r#"{{"name": "{name}", "arguments": {arguments}}}"#);
            let turned = format!(r#"{{"arguments": {arguments}, "name": "{name}"}}"#);
            for text in [&call, &turned] {
                assert_eq!(should_accept(&parsed, text.as_bytes()), Some(i == j), "{text}");
                assert_eq!(takes(&complete, text.as_bytes()), i == j, "{text}");
            }
            if i == j {
                model().check(&canonical, &[&call], &[(r#"{""#, &turned[2..])]);
            } else {
                assert!(!takes(&canonical, call.as_bytes()), "{call}");
            }
        }
        // The turn is over when the call is, and nothing can come before or after.
        let call = |arguments: &str| model().tokenizer.encode(format!(r#"{{"name": "{name}", "arguments": {arguments}}}"#).as_bytes());
        let tokens = call(TOOLS[i].2);
        let mut session = model().session(&canonical);
        let mut mask = vec![0; model().index.words()];
        for token in &tokens {
            assert!(!session.commit(&[END]) && !session.commit(&[*token, END, END]) && session.commit(&[*token]));
        }
        assert_eq!(session.mask(&mut mask), Allowed { tokens: 1, end: true });
        assert!(mask_tokens(&mask).eq([END]) && session.commit(&[END]) && session.is_ended());
    }
}

#[test]
fn a_name_that_goes_on_may_still_be_another_tool() {
    let grammar = Arc::new(Grammar::json_schema(&any_call(), &GrammarOptions::canonical()).unwrap());
    let mut forced = [0; 100];
    // What is certain after each beginning: up to the place where two tools part.
    for (beginning, want) in [
        ("", r#"{"name": ""#),
        (r#"{"name": "g"#, "et"),
        (r#"{"name": "get_"#, "weather"),
        (r#"{"name": "get_weather_"#, r#"v2", "arguments": {"at": ["#),
        (r#"{"name": "get""#, r#", "arguments": {"key": ""#),
        (r#"{"name": "get_weather""#, r#", "arguments": {"city": ""#),
        (r#"{"name": "n"#, r#"ow", "arguments": {}}"#),
        (r#"{"name": "set", "arguments": {"key": "x""#, r#", "value": "#),
    ] {
        let mut s = GrammarState::new(&grammar);
        assert!(s.advance(beginning.as_bytes()));
        let n = s.forced(&mut forced);
        assert_eq!(std::str::from_utf8(&forced[..n]), Ok(want), "after {beginning}");
    }
    model().check(
        &grammar,
        &[],
        &[
            (r#"{"name": ""#, r#"delete", "arguments": {}}"#),
            (r#"{"name": "get_weather"#, r#"s", "arguments": {"city": "x"}}"#),
            (r#"{"name": "get"#, r#"Weather", "arguments": {"city": "x"}}"#),
            (r#"{"name": "get_weather", "arguments": {""#, r#"key": "a"}}"#),
            (r#"{"name": "get_weather", "arguments": {"city": "x", "days": 1"#, "5}}"),
            // As a string, the way the API shows arguments to a client.
            (r#"{"name": "get", "arguments": "#, r#""{\"key\": \"a\"}"}"#),
            (r#"{"name": "now", "arguments": {}"#, ""),
        ],
    );
}

#[test]
fn calls_come_one_after_another_as_many_as_allowed() {
    let call = |i: usize| format!(r#"{{"name": "{}", "arguments": {}}}"#, TOOLS[i].0, TOOLS[i].2);
    let calls = |of: &[usize]| format!("[{}]", of.iter().map(|i| call(*i)).collect::<Vec<_>>().join(", "));
    let schema = |most: usize| format!(r#"{{"type": "array", "items": {}, "minItems": 1, "maxItems": {most}}}"#, any_call());
    let (one, two, three) = (calls(&[4]), calls(&[1, 1]), calls(&[0, 3, 2]));
    let open = |text: &str| text[..text.len() - 1].to_string();
    outputs(
        &schema(3),
        &[&one, &two, &three],
        &[
            ("[", "]"),
            (&format!("{}, ", open(&one)), "]"),
            (&open(&three), &format!(", {}]", call(4))),
            // A call that is over, and then the arguments of another.
            (&format!("{}, {{\"", open(&two)), r#"key": "a"}]"#),
            (&open(&two), ""),
            (&two, &two),
        ],
    );
    // Without parallel calls there is one.
    outputs(&schema(1), &[&one], &[(&open(&one), &format!(", {}]", call(0)))]);
}

#[test]
fn a_tool_that_takes_nothing_is_called_with_an_object() {
    let with = |parameters: &str, options| Grammar::tool_arguments(parameters, &options).map(Arc::new);
    // As clients leave parameters away: these say that there are none …
    for parameters in [
        r#"{"type": "object", "properties": {}}"#,
        r#"{"type": "object", "properties": {}, "required": []}"#,
        r#"{"properties": {}}"#,
        r#"{"type": "object", "additionalProperties": false}"#,
        r#"{"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "properties": {}, "additionalProperties": false}"#,
    ] {
        let grammar = with(parameters, GrammarOptions::canonical()).unwrap();
        model().check(&grammar, &["{}"], &[("{", r#""a": 1}"#), ("", "null"), ("", r#""""#), ("{}", " "), ("{", "")]);
    }
    // … these say nothing about them, so that any object is right …
    for parameters in ["{}", "true", r#"{"type": "object"}"#, r#"{"type": "object", "required": []}"#, r#"{"description": "Takes nothing."}"#] {
        let grammar = with(parameters, GrammarOptions::canonical()).unwrap();
        model().check(&grammar, &["{}", r#"{"a": [1, {"b": null}]}"#], &[("", "null"), ("", "[]"), ("{}", "\n"), (r#"{"a": 1"#, "")]);
    }
    // … and these are no schema, or none of an object.
    for (parameters, message) in [
        ("null", "`schema` must be an object or a boolean (at #)"),
        ("", "the schema is not JSON: no value at byte 0"),
        ("[]", "`schema` must be an object or a boolean (at #)"),
        ("false", "no JSON value conforms to the schema (at #)"),
        (r#"{"type": "string"}"#, "no JSON value conforms to the schema (at #)"),
        (r#"{"type": "null"}"#, "no JSON value conforms to the schema (at #)"),
        (r#"{"type": "object", "required": ["a"], "additionalProperties": false}"#, "no JSON value conforms to the schema (at #)"),
    ] {
        assert_eq!(with(parameters, GrammarOptions::canonical()).unwrap_err().to_string(), message, "{parameters}");
    }
}

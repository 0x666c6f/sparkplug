//! Schemas as clients of the OpenAI API send them, in `response_format` and as the parameters of
//! tools, with outputs that a model might write for them, right and wrong.
//!
//! The options are those a server should use. Every output is cut into tokens by the tokenizer of a
//! made-up vocabulary; the mask must have every token of a right one, and of a wrong one every
//! token up to the one where it goes wrong.
#[path = "common/bpe.rs"]
mod bpe;
mod common;

use bpe::Tokenizer;
use common::*;
use sparkplug_grammar::*;
use std::sync::Arc;

struct Case {
    name: &'static str,
    schema: &'static str,
    right: &'static [&'static str],
    /// Up to where the grammar lets it through, and how it goes on.
    wrong: &'static [(&'static str, &'static str)],
}

const RESPONSES: [Case; 7] = [
    Case {
        name: "calendar_event",
        schema: r#"{"type": "object", "properties": {"name": {"type": "string"}, "date": {"type": "string"}, "participants": {"type": "array", "items": {"type": "string"}}},
            "required": ["name", "date", "participants"], "additionalProperties": false}"#,
        right: &[
            r#"{"name": "Science Fair", "date": "Friday", "participants": ["Alice", "Bob"]}"#,
            r#"{"name": "", "date": "2026-12-22", "participants": []}"#,
        ],
        wrong: &[
            (r#"{"name": "Science Fair", "date": "Friday""#, "}"),
            (r#"{"name": "Science Fair", "date": "#, "null, \"participants\": []}"),
            (r#"{"name": "Science Fair", ""#, r#"participants": ["Alice"], "date": "Friday"}"#),
            (r#"{"name": "Science Fair", "date": "Friday", "participants": ["Alice", "Bob"]"#, r#", "place": "Paris"}"#),
            (r#"{"name": "Science Fair", "date": "Friday", "participants": ["Alice", "Bob"]}"#, "\n\nI hope this helps!"),
            ("", "```json\n{\"name\": \"Science Fair\"}\n```"),
            ("", "Here is the event: {}"),
        ],
    },
    Case {
        name: "math_reasoning",
        schema: r#"{"type": "object", "properties": {
                "steps": {"type": "array", "items": {"type": "object", "properties": {"explanation": {"type": "string"}, "output": {"type": "string"}},
                    "required": ["explanation", "output"], "additionalProperties": false}},
                "final_answer": {"type": "string"}},
            "required": ["steps", "final_answer"], "additionalProperties": false}"#,
        right: &[
            r#"{"steps": [{"explanation": "Subtract 7 from both sides of 8x + 7 = -23.", "output": "8x = -30"}, {"explanation": "Divide by 8: \"x\" stands alone.", "output": "x = -\\frac{30}{8}"}], "final_answer": "x = -3.75"}"#,
        ],
        wrong: &[
            (r#"{"steps": [{"explanation": "Subtract 7.", "output": "8x = -30"}"#, r#"}, {"final_answer": "x"}"#),
            (r#"{"steps": [{"explanation": "Subtract 7."#, "\n\"}]}"),
            // `\f` is an escape of JSON, `\s` is none.
            (r#"{"steps": [{"explanation": "Write \frac as \"#, r#"sfrac."}]}"#),
            (r#"{"steps": ["#, r#""Subtract 7."]}"#),
        ],
    },
    // It contains itself, by a reference to the root.
    Case {
        name: "ui",
        schema: r##"{"type": "object", "properties": {
                "type": {"type": "string", "description": "The type of the UI component", "enum": ["div", "button", "header", "section", "field", "form"]},
                "label": {"type": "string", "description": "The label of the UI component, used for buttons or form fields"},
                "children": {"type": "array", "description": "Nested UI components", "items": {"$ref": "#"}},
                "attributes": {"type": "array", "description": "Arbitrary attributes for the UI component, suitable for any element",
                    "items": {"type": "object", "properties": {"name": {"type": "string"}, "value": {"type": "string"}}, "additionalProperties": false, "required": ["name", "value"]}}},
            "required": ["type", "label", "children", "attributes"], "additionalProperties": false}"##,
        right: &[
            r#"{"type": "form", "label": "User Profile", "children": [{"type": "div", "label": "", "children": [{"type": "field", "label": "First Name", "children": [], "attributes": [{"name": "type", "value": "text"}]}], "attributes": []}, {"type": "button", "label": "Submit", "children": [], "attributes": []}], "attributes": [{"name": "method", "value": "post"}]}"#,
        ],
        wrong: &[
            (r#"{"type": ""#, r#"nav", "label": ""}"#),
            (r#"{"type": "form", "label": "", "children": [{"type": "field", "label": "", "children": []"#, "}]}"),
            (r#"{"type": "form", "label": "", "children": [{"type": "header"#, r#"s", "label": ""}]}"#),
        ],
    },
    // A definition that contains itself, or null.
    Case {
        name: "linked_list",
        schema: r##"{"type": "object", "properties": {"linked_list": {"$ref": "#/$defs/linked_list_node"}},
            "$defs": {"linked_list_node": {"type": "object", "properties": {"value": {"type": "number"},
                "next": {"anyOf": [{"$ref": "#/$defs/linked_list_node"}, {"type": "null"}]}}, "additionalProperties": false, "required": ["next", "value"]}},
            "additionalProperties": false, "required": ["linked_list"]}"##,
        right: &[r#"{"linked_list": {"value": 1, "next": {"value": -2.5, "next": {"value": 0.001, "next": null}}}}"#],
        wrong: &[
            (r#"{"linked_list": "#, "null}"),
            (r#"{"linked_list": {"value": 1, "next": {"value": 0"#, r#"12, "next": null}}}"#),
            (r#"{"linked_list": {"value": 1, "next": n"#, "il}}"),
            (r#"{"linked_list": {"value": 1, "next": null}"#, r#", "next": null}"#),
        ],
    },
    // One of two objects.
    Case {
        name: "insert",
        schema: r#"{"type": "object", "properties": {"item": {"anyOf": [
                {"type": "object", "description": "The user object to insert into the database", "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
                    "additionalProperties": false, "required": ["name", "age"]},
                {"type": "object", "description": "The address object to insert into the database", "properties": {"number": {"type": "string"}, "street": {"type": "string"}, "city": {"type": "string"}},
                    "additionalProperties": false, "required": ["number", "street", "city"]}]}},
            "additionalProperties": false, "required": ["item"]}"#,
        right: &[r#"{"item": {"name": "John Doe", "age": 42}}"#, r#"{"item": {"number": "123", "street": "Main St", "city": "Zürich"}}"#],
        wrong: &[
            (r#"{"item": {"n"#, r#"ick": "John"}}"#),
            (r#"{"item": {"name": "John", ""#, r#"street": "Main St"}}"#),
            (r#"{"item": {"number": ""#, "\u{7}1\"}}"),
        ],
    },
    // As Pydantic writes a union with a discriminator, optional fields and bounds.
    Case {
        name: "pydantic",
        schema: r##"{"$defs": {
                "Cat": {"properties": {"kind": {"const": "cat", "default": "cat", "title": "Kind", "type": "string"}, "lives": {"exclusiveMinimum": 0, "maximum": 9, "title": "Lives", "type": "integer"}}, "required": ["kind", "lives"], "title": "Cat", "type": "object"},
                "Dog": {"properties": {"kind": {"const": "dog", "default": "dog", "title": "Kind", "type": "string"}, "tag": {"anyOf": [{"type": "string", "minLength": 2, "maxLength": 4}, {"type": "null"}], "default": null, "title": "Tag"}}, "required": ["kind"], "title": "Dog", "type": "object"}},
            "properties": {"pet": {"discriminator": {"mapping": {"cat": "#/$defs/Cat", "dog": "#/$defs/Dog"}, "propertyName": "kind"}, "oneOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}], "title": "Pet"},
                "score": {"anyOf": [{"type": "number", "minimum": 0.0, "maximum": 1.0}, {"type": "null"}], "default": null, "title": "Score"}},
            "required": ["pet"], "title": "Answer", "type": "object"}"##,
        right: &[
            r#"{"pet": {"kind": "cat", "lives": 9}, "score": 0.75}"#,
            r#"{"pet": {"kind": "dog", "tag": "Rexé"}, "score": null}"#,
            r#"{"pet": {"kind": "dog"}}"#,
        ],
        wrong: &[
            (r#"{"pet": {"kind": "cat", "lives": "#, "0}}"),
            (r#"{"pet": {"kind": "cat", "lives": 9"#, "9}}"),
            (r#"{"pet": {"kind": "cat", ""#, r#"tag": null}}"#),
            (r#"{"pet": {"kind": "dog", "tag": "R"#, "\"}}"),
            (r#"{"pet": {"kind": "dog", "tag": "Rexé"#, "s\"}}"),
            (r#"{"pet": {"kind": "dog"}, "score": 1"#, "1}"),
            (r#"{"pet": {"kind": "dog"}, "score": 1.0"#, "1}"),
        ],
    },
    // A list at the root, which OpenAI refuses and other clients send.
    Case {
        name: "list",
        schema: r#"{"type": "array", "minItems": 1, "maxItems": 2, "items": {"enum": ["positive", "negative", "neutral", null]}}"#,
        right: &[r#"["positive"]"#, r#"["neutral", null]"#],
        wrong: &[("[", "]"), (r#"["ne"#, "w\"]"), (r#"["positive", "negative""#, ", \"neutral\"]")],
    },
];

const TOOLS: [Case; 5] = [
    Case {
        name: "get_weather",
        schema: r#"{"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogotá, Colombia"},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Units the temperature will be returned in."}},
            "required": ["location", "units"], "additionalProperties": false}"#,
        right: &[r#"{"location": "Bogotá, Colombia", "units": "celsius"}"#, r#"{"location": "東京", "units": "fahrenheit"}"#],
        wrong: &[
            (r#"{"location": "Paris", "units": ""#, r#"kelvin"}"#),
            (r#"{"location": "Paris", "units": "celsius"#, r#" degrees"}"#),
            (r#"{"location": "Paris""#, "}"),
            (r#"{""#, r#"city": "Paris"}"#),
            (r#"{"location": "#, r#"{"city": "Paris"}}"#),
            ("", r#"[{"location": "Paris"}]"#),
        ],
    },
    Case {
        name: "search_knowledge_base",
        schema: r#"{"type": "object", "properties": {"query": {"type": "string"}, "options": {"type": "object", "properties": {
                "num_results": {"type": "number"}, "domain_filter": {"type": ["string", "null"]}, "sort_by": {"type": ["string", "null"], "enum": ["relevance", "date", null]}},
            "required": ["num_results", "domain_filter", "sort_by"], "additionalProperties": false}}, "required": ["query", "options"], "additionalProperties": false}"#,
        right: &[
            r#"{"query": "What is \"ChatGPT\"?", "options": {"num_results": 3, "domain_filter": null, "sort_by": "relevance"}}"#,
            r#"{"query": "a\\b\tc", "options": {"num_results": 10.5, "domain_filter": "x.org", "sort_by": null}}"#,
        ],
        wrong: &[
            (r#"{"query": "What", "options": {"num_results": 3, "domain_filter": n"#, "one}}"),
            (r#"{"query": "What", "options": {"num_results": -"#, "null}}"),
        ],
    },
    // As Zod writes it: an optional array of objects, a record, a tuple.
    Case {
        name: "create_order",
        schema: r##"{"type": "object", "properties": {
                "items": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string", "minLength": 3, "maxLength": 3}, "quantity": {"type": "integer", "exclusiveMinimum": 0, "maximum": 100}}, "required": ["sku", "quantity"], "additionalProperties": false}, "minItems": 1},
                "notes": {"type": "object", "additionalProperties": {"type": "string"}},
                "at": {"type": "array", "minItems": 2, "maxItems": 2, "items": [{"type": "number"}, {"type": "number"}]}},
            "required": ["items"], "additionalProperties": false, "$schema": "http://json-schema.org/draft-07/schema#"}"##,
        right: &[
            r#"{"items": [{"sku": "A-1", "quantity": 100}, {"sku": "é€😀", "quantity": 1}], "notes": {"gift": "yes", "Gift": "no"}, "at": [48.85, 2.35]}"#,
            r#"{"items": [{"sku": "A-1", "quantity": 7}]}"#,
        ],
        wrong: &[
            (r#"{"items": ["#, "]}"),
            (r#"{"items": [{"sku": "A-1"#, r#"2", "quantity": 7}]}"#),
            (r#"{"items": [{"sku": "A-1", "quantity": 10"#, "1}]}"),
            (r#"{"items": [{"sku": "A-1", "quantity": 7"#, ".5}]}"),
            (r#"{"items": [{"sku": "A-1", "quantity": 7}], "notes": {"gift": "yes", "gift"#, r#"": "no"}}"#),
            (r#"{"items": [{"sku": "A-1", "quantity": 7}], "at": [1"#, "]}"),
            (r#"{"items": [{"sku": "A-1", "quantity": 7}], "at": [1, 2"#, ", 3]}"),
        ],
    },
    // Tools without parameters: the object says so, or says nothing.
    Case {
        name: "now",
        schema: r#"{"type": "object", "properties": {}}"#,
        right: &["{}"],
        wrong: &[("{", r#""timezone": "UTC"}"#), ("", "null"), ("{}", "{}")],
    },
    Case { name: "ping", schema: "{}", right: &["{}", r#"{"anything": [1, {"at": "all"}]}"#], wrong: &[("", "[]"), ("{", "ping}")] },
];

/// How many bytes of a text the grammar lets through.
fn length_let_through(grammar: &Arc<Grammar>, text: &str) -> usize {
    let mut s = GrammarState::new(grammar);
    text.bytes().position(|b| !s.advance(&[b])).unwrap_or(text.len())
}

/// Follows the tokens of a text with masks and returns how many of them are allowed.
fn allowed_tokens(grammar: &Arc<Grammar>, index: &VocabMaskIndex, tokens: &[u32]) -> (usize, bool) {
    let mut s = GrammarState::new(grammar);
    let mut mask = vec![0; index.words()];
    for (i, token) in tokens.iter().enumerate() {
        let allowed = index.mask(&mut s, &mut mask);
        assert!(!allowed.is_dead_end());
        let taken = s.advance(index.bytes(*token));
        assert_eq!(taken, mask_has(&mask, *token), "token {i}, {}", index.bytes(*token).escape_ascii());
        if !taken {
            return (i, false);
        }
    }
    let end = index.mask(&mut s, &mut mask).end;
    assert_eq!(end, s.end());
    (tokens.len(), end)
}

#[test]
fn right_outputs_pass_and_wrong_ones_stop_where_they_go_wrong() {
    let vocab = bpe::vocabulary(20_000);
    let (index, tokenizer) = (VocabMaskIndex::new(&vocab), Tokenizer::new(&vocab));
    let mut rng = Rng(1);
    let (canonical, complete) = (GrammarOptions::canonical(), GrammarOptions::complete());
    let grammars = |case: &Case, options: &GrammarOptions| {
        let compiled =
            if TOOLS.iter().any(|t| t.name == case.name) { Grammar::tool_arguments(case.schema, options) } else { Grammar::json_schema(case.schema, options) };
        Arc::new(compiled.unwrap_or_else(|e| panic!("{}: {e}", case.name)))
    };
    let mut elsewhere = vec![];
    for case in RESPONSES.iter().chain(&TOOLS) {
        let grammar = grammars(case, &canonical);
        assert!(grammar.is_free_of_dead_ends(), "{}", case.name);
        for text in case.right {
            assert!(takes(&grammar, text.as_bytes()) && takes(&grammars(case, &complete), text.as_bytes()), "{}: {text}", case.name);
            let tokens = tokenizer.encode(text.as_bytes());
            assert_eq!(allowed_tokens(&grammar, &index, &tokens), (tokens.len(), true), "{}: {text}", case.name);
            // The text of a model is not always cut where a tokenizer would cut it.
            for _ in 0..20 {
                let mut s = GrammarState::new(&grammar);
                assert!(cut(&mut rng, text.as_bytes()).iter().all(|piece| s.advance(piece)) && s.end(), "{}: {text}", case.name);
            }
        }
        for (good, bad) in case.wrong {
            let text = format!("{good}{bad}");
            let through = length_let_through(&grammar, &text);
            if through != good.len() {
                elsewhere.push(format!("{}: after {}\n    and not {good}", case.name, &text[..through]));
                continue;
            }
            let tokens = tokenizer.encode(text.as_bytes());
            let (allowed, _) = allowed_tokens(&grammar, &index, &tokens);
            let bytes = |n: usize| tokens[..n].iter().map(|t| vocab[*t as usize].len()).sum::<usize>();
            assert!(allowed < tokens.len() && bytes(allowed) <= good.len() && good.len() < bytes(allowed + 1), "{}: {text}", case.name);
        }
    }
    assert!(elsewhere.is_empty(), "stopped\n{}", elsewhere.join("\n"));
}

#[test]
fn the_same_outputs_are_wrong_for_the_draft_itself() {
    // Where the canonical form alone was at fault the complete grammar takes the text; where the
    // schema was, neither does, and the validator says so.
    let mut only_form = vec![];
    for case in RESPONSES.iter().chain(&TOOLS) {
        let schema: serde_json::Value = serde_json::from_str(case.schema).unwrap();
        let grammar = Arc::new(Grammar::json_schema(case.schema, &GrammarOptions::complete()).unwrap());
        for text in case.right.iter().map(|t| t.to_string()).chain(case.wrong.iter().map(|(good, bad)| format!("{good}{bad}"))) {
            let taken = takes(&grammar, text.as_bytes());
            assert_eq!(Some(taken), should_accept(&schema, text.as_bytes()), "{}: {text}", case.name);
            if taken && !case.right.contains(&&text[..]) {
                only_form.push(text);
            }
        }
    }
    let expected = [
        // Another order of members; a member that the schema does not forbid; no object at all.
        r#"{"name": "Science Fair", "participants": ["Alice"], "date": "Friday"}"#,
        r#"{"pet": {"kind": "cat", "tag": null}}"#,
        r#"{"timezone": "UTC"}"#,
        "[]",
    ];
    only_form.retain(|text| !expected.contains(&&text[..]));
    assert!(only_form.is_empty(), "{only_form:?}");
}

#[test]
fn a_call_with_its_name_is_forced_wherever_it_can_be() {
    // As models write a call that have no control token for it: any of the tools, by name.
    let call = |t: &Case| {
        format!(
            r#"{{"type": "object", "properties": {{"name": {{"const": "{}"}}, "arguments": {}}}, "required": ["name", "arguments"], "additionalProperties": false}}"#,
            t.name, t.schema
        )
    };
    let schema = format!(r#"{{"anyOf": [{}]}}"#, TOOLS[..3].iter().map(call).collect::<Vec<_>>().join(", "));
    let grammar = Arc::new(Grammar::json_schema(&schema, &GrammarOptions::canonical()).unwrap());
    let mut s = GrammarState::new(&grammar);
    let mut forced = [0; 100];
    let mut text = String::new();
    // What the model chooses, and what follows from it.
    for (chosen, want) in [("", r#"{"name": ""#), ("g", r#"et_weather", "arguments": {"location": ""#), ("Oslo\"", r#", "units": ""#), ("c", r#"elsius"}}"#)] {
        assert!(s.advance(chosen.as_bytes()));
        let n = s.forced(&mut forced);
        assert_eq!(std::str::from_utf8(&forced[..n]), Ok(want));
        assert!(s.advance(&forced[..n]));
        text = text + chosen + want;
    }
    assert!(s.end());
    assert_eq!(text, r#"{"name": "get_weather", "arguments": {"location": "Oslo", "units": "celsius"}}"#);
}

//! The edges of what clients of the OpenAI API send: nesting, constants, names and strings of every
//! kind, members that may be left out, and values that are empty.
//!
//! Where a question has few enough answers all of them are tried. Elsewhere there are outputs that
//! conform, and others cut in two where they go wrong; they pass through the validator, the
//! grammar and the masks of a vocabulary (`common/model.rs`).
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/model.rs"]
mod model;

use common::*;
use model::{model, outputs};
use serde_json::{json, Value as Schema};
use sparkplug_grammar::*;
use std::collections::HashSet;
use std::sync::Arc;

fn start(schema: &str, options: GrammarOptions) -> GrammarState {
    GrammarState::new(&Arc::new(Grammar::json_schema(schema, &options).unwrap_or_else(|e| panic!("{e}: {schema}"))))
}

/// The deepest nesting that the options can ask for is a limit like any other: the bracket behind its last level is
/// refused, and not counted as one more.
#[test]
fn the_largest_depth_that_can_be_asked_for_is_a_limit_too() {
    let deepest = u16::MAX as usize;
    let mut state = start("{}", GrammarOptions { max_depth: u16::MAX, ..GrammarOptions::canonical() });
    assert!(state.advance(&vec![b'['; deepest]));
    for more in [&b"["[..], b"{", b"[]", b"1,["] {
        assert!(!state.fork().advance(more), "{}", more.escape_ascii());
    }
    assert!(state.advance(b"1") && state.advance(&vec![b']'; deepest]) && state.end());
}

/// The tokens that may follow, as text.
fn following(index: &VocabMaskIndex, state: &mut GrammarState) -> HashSet<Vec<u8>> {
    let mut mask = vec![0; index.words()];
    index.mask(state, &mut mask);
    mask_tokens(&mask).map(|t| index.bytes(t).to_vec()).collect()
}

fn list(items: impl IntoIterator<Item = impl ToString>) -> String {
    items.into_iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")
}

// Nested objects.

#[test]
fn a_run_of_brackets_closes_what_is_open_and_no_more() {
    // A vocabulary of all runs of one to eleven brackets.
    let run = |n: usize, bits: usize| (0..n).map(|i| if bits >> i & 1 == 0 { b']' } else { b'}' }).collect::<Vec<u8>>();
    let runs: Vec<Vec<u8>> = (1..=11).flat_map(|n| (0..1 << n).map(move |bits| run(n, bits))).collect();
    let index = VocabMaskIndex::new(&runs);
    let mut rng = Rng(3);
    let mut held_up = 0;
    for _ in 0..500 {
        // Arrays and objects from the inside out. One of the objects may still lack a member.
        let depth = 1 + rng.below(12);
        let lacking = rng.below(3 * depth);
        let (mut schema, mut text) = (json!({"type": "integer"}), String::from("17"));
        let (mut closing, mut complete) = (vec![], true);
        for level in 0..depth {
            let object = rng.one_in(2);
            if object {
                let required = if level == lacking { json!(["in", "late"]) } else { json!(["in"]) };
                complete &= level != lacking;
                schema = json!({"type": "object", "properties": {"in": schema, "late": {}, "never": {}}, "required": required});
                text = format!("{{\"in\": {text}");
            } else {
                schema = json!({"type": "array", "items": schema});
                text = format!("[{text}");
            }
            if complete {
                closing.push(if object { b'}' } else { b']' });
            }
        }
        held_up += !complete as usize;
        let want: HashSet<Vec<u8>> = (1..=closing.len().min(11)).map(|n| closing[..n].to_vec()).collect();
        for options in [GrammarOptions::canonical(), GrammarOptions::complete()] {
            let mut state = state(&schema, &options);
            assert!(state.advance(text.as_bytes()));
            assert_eq!(following(&index, &mut state), want, "{text} for {schema}");
            assert!(state.advance(&closing) && state.can_end() == complete);
        }
    }
    assert!((50..250).contains(&held_up), "{held_up} of 500 lacked a member");
}

#[test]
fn a_name_means_what_its_own_object_says() {
    // The same names on three levels, each time for something else.
    outputs(
        r#"{"type": "object", "properties": {
            "a": {"type": "object", "properties": {
                "a": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "null"}}, "required": ["a"], "additionalProperties": false},
                "b": {"type": "boolean"}}, "required": ["a", "b"], "additionalProperties": false},
            "b": {"type": "string"}}, "required": ["a"], "additionalProperties": false}"#,
        &[r#"{"a": {"a": {"a": 1, "b": null}, "b": true}, "b": "x"}"#, r#"{"a": {"a": {"a": 1}, "b": false}}"#],
        &[
            (r#"{"a": {"a": {"a": 1, "b": "#, "true}, \"b\": true}}"),
            (r#"{"a": {"a": {"a": 1}"#, "}, \"b\": \"x\"}"),
            (r#"{"a": {"a": {"a": 1}, "b": true}, "b": "#, "true}"),
            (r#"{"a": {"a": {""#, r#"b": null, "a": 1}, "b": true}}"#),
            (r#"{"a": {"a": {"a": "#, r#"{"a": 1}}, "b": true}}"#),
            (r#"{"a": "#, "1}"),
            (r#"{"a": {"a": {"a": 1}, "b": true}"#, ""),
        ],
    );
}

#[test]
fn every_level_counts_its_own_items() {
    outputs(
        r#"{"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "array", "minItems": 2, "maxItems": 3, "items": {
            "type": "object", "properties": {"x": {"type": "array", "maxItems": 1, "items": {"type": "array", "maxItems": 0}}}, "additionalProperties": false}}}"#,
        &["[[{}, {}]]", r#"[[{"x": []}, {"x": [[]]}, {}], [{}, {}]]"#],
        &[
            ("[", "]"),
            ("[[", "]]"),
            ("[[{}", "]]"),
            ("[[{}, {}, {}", ", {}]]"),
            ("[[{}, {}], [{}, {}]", ", [{}, {}]]"),
            (r#"[[{"x": [[]"#, r#", []]}, {}]]"#),
            (r#"[[{"x": [["#, "[]]]}, {}]]"),
            ("[[{}, {}]", ""),
        ],
    );
}

#[test]
fn a_record_of_records_has_any_names_and_one_kind_of_value() {
    outputs(
        r#"{"type": "object", "additionalProperties": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "integer"}, "minItems": 1}}}"#,
        &["{}", r#"{"": {}}"#, r#"{"a": {"b": [1], "a": [2, 3]}, "b": {"a": [4]}, "c": {}}"#],
        &[
            (r#"{"a": "#, "[1]}"),
            (r#"{"a": {"b": "#, "{}}}"),
            (r#"{"a": {"b": ["#, "]}}"),
            (r#"{"a": {"b": [1], "b"#, r#"": [2]}}"#),
            (r#"{"a": {"b": [1]}, "a"#, r#"": {}}"#),
        ],
    );
}

#[test]
fn a_choice_deep_inside_shows_when_it_is_made() {
    // Two kinds of event, told apart two levels down, and both let the same names through before.
    outputs(
        r#"{"type": "object", "properties": {"event": {"anyOf": [
            {"type": "object", "properties": {"at": {"type": "object", "properties": {"zone": {"const": "utc"}, "hour": {"type": "integer", "maximum": 23}}, "required": ["zone", "hour"], "additionalProperties": false},
                "note": {"type": "null"}}, "required": ["at", "note"], "additionalProperties": false},
            {"type": "object", "properties": {"at": {"type": "object", "properties": {"zone": {"const": "ut1"}, "hour": {"type": "string"}}, "required": ["zone", "hour"], "additionalProperties": false},
                "note": {"type": "string"}}, "required": ["at", "note"], "additionalProperties": false}]}},
            "required": ["event"], "additionalProperties": false}"#,
        &[r#"{"event": {"at": {"zone": "utc", "hour": 23}, "note": null}}"#, r#"{"event": {"at": {"zone": "ut1", "hour": "23h"}, "note": "é"}}"#],
        &[
            (r#"{"event": {"at": {"zone": "ut"#, r#"2", "hour": 1}, "note": null}}"#),
            (r#"{"event": {"at": {"zone": "utc", "hour": "#, r#""23h"}, "note": null}}"#),
            (r#"{"event": {"at": {"zone": "utc", "hour": 23}, "note": "#, r#""x"}}"#),
            (r#"{"event": {"at": {"zone": "ut1", "hour": "23h"}, "note": "#, "null}}"),
        ],
    );
}

#[test]
fn a_model_that_only_goes_deeper_comes_to_an_end() {
    let schema = r##"{"type": "object", "properties": {"kind": {"enum": ["a", "b"]}, "children": {"type": "array", "items": {"$ref": "#"}, "maxItems": 1}},
        "required": ["kind", "children"], "additionalProperties": false}"##;
    let parsed: Schema = serde_json::from_str(schema).unwrap();
    let mut mask = vec![0; model().index.words()];
    for max_depth in (2..40).chain([126, 127]) {
        let options = GrammarOptions { max_depth, ..GrammarOptions::canonical() };
        let mut session = model().session(&Arc::new(Grammar::json_schema(schema, &options).unwrap()));
        let mut tokens = vec![];
        while !session.is_ended() {
            session.mask(&mut mask);
            // The one that opens most, and of these the longest.
            let opens = |t: &u32| {
                let count = |brackets: &[u8]| model().index.bytes(*t).iter().filter(|b| brackets.contains(b)).count() as i32;
                (count(b"{[") - count(b"}]"), model().index.bytes(*t).len(), *t)
            };
            let token = mask_tokens(&mask).max_by_key(opens).expect("something can follow");
            assert!(session.commit(&[token]));
            tokens.push(token);
        }
        let text = model().text(&tokens);
        assert_eq!(should_accept(&parsed, &text), Some(true), "{}", text.escape_ascii());
        // As deep as it goes: an object and an array for each, and the last array is empty.
        assert_eq!(read(&text).unwrap().depth(), (max_depth / 2 * 2) as usize, "{max_depth}");
    }
}

#[test]
fn a_choice_that_needs_more_levels_than_are_left_is_not_offered() {
    // The same place takes objects that need three levels, two and one.
    let schema = r#"{"type": "array", "items": {"anyOf": [
        {"type": "object", "properties": {"deep": {"type": "array", "items": {"type": "array"}, "minItems": 1}}, "required": ["deep"], "additionalProperties": false},
        {"type": "object", "properties": {"less": {"type": "array"}}, "required": ["less"], "additionalProperties": false},
        {"type": "object", "properties": {"none": {"type": "null"}}, "required": ["none"], "additionalProperties": false}]}}"#;
    let texts = [r#"[{"deep": [[]]}]"#, r#"[{"less": []}]"#, r#"[{"none": null}]"#];
    for (max_depth, levels) in [(4, 3), (3, 2), (2, 1), (1, 0)] {
        let options = GrammarOptions { max_depth, ..GrammarOptions::canonical() };
        let grammar = start(schema, options).grammar().clone();
        let (too_deep, fit) = texts.split_at(3 - levels);
        // Refused at the first letter of the name, or at the brace if there is no level left. An
        // object that has no room for its member does not pass without it.
        let mut wrong: Vec<(&str, &str)> = too_deep.iter().map(|text| text.split_at(if levels == 0 { 1 } else { 3 })).collect();
        wrong.push("[{}]".split_at(if levels == 0 { 1 } else { 2 }));
        model().check(&grammar, &[&["[]"], fit].concat(), &wrong);
    }
}

// Constants.

#[test]
fn an_enum_has_its_values_and_nothing_between_them() {
    // Values that begin alike, that need escapes, and that look like patterns.
    let values = ["", "a", "ab", "a\"", "a\\", "a\\\\", "\\\"", "b\n", "é", "bé", "^a*$", "(a|b)", ".*"];
    let schema = json!({ "enum": values });
    let (complete, canonical) = (state(&schema, &GrammarOptions::complete()), state(&schema, &GrammarOptions::canonical()));
    let forms: HashSet<Vec<u8>> = values.iter().map(|v| json!(v).to_string().into_bytes()).collect();
    let parts = ["a", "b", "é", r#"\""#, r"\\", r"\n", r"\u00e9", "^", "*", "\""].map(str::as_bytes);
    let (mut good, mut plain) = (0, 0);
    for len in 0..=4 {
        every_list(&parts, len, &mut |list| {
            let text = [b"\"", &list.concat()[..], b"\""].concat();
            let conforms = should_accept(&schema, &text).unwrap();
            assert_eq!(accepts(&complete, &text), conforms, "{}", text.escape_ascii());
            assert_eq!(accepts(&canonical, &text), forms.contains(&text), "{}", text.escape_ascii());
            good += conforms as usize;
            plain += forms.contains(&text) as usize;
        });
    }
    // "é" and "bé" have two spellings of these parts, and the last two values none.
    assert_eq!((good, plain), (12, 10));
}

#[test]
fn constants_that_look_alike_are_not_mixed_up() {
    let all = [
        "1",
        r#""1""#,
        "10",
        "-1",
        "1.5",
        "0",
        "true",
        r#""true""#,
        "false",
        "null",
        r#""null""#,
        r#""""#,
        "[]",
        "{}",
        "[1]",
        r#"["1"]"#,
        "[[1]]",
        "[null]",
        r#"{"1": 1}"#,
        r#"{"1": "1"}"#,
        r#"{"": 1}"#,
    ];
    for left_out in all {
        let others: Vec<&str> = all.into_iter().filter(|t| *t != left_out).collect();
        check(&format!(r#"{{"enum": [{}]}}"#, others.join(", ")), &others, &[left_out]);
    }
}

#[test]
fn constants_with_members_keep_their_order() {
    outputs(
        r#"{"enum": [{"b": 1, "a": [2, {"c": null}]}, {"b": 1, "a": []}, [{"b": 1}, "b"]]}"#,
        &[r#"{"b": 1, "a": [2, {"c": null}]}"#, r#"{"b": 1, "a": []}"#, r#"[{"b": 1}, "b"]"#],
        &[
            (r#"{"b": 1"#, "}"),
            (r#"{"b": 1, "a": [2"#, "]}"),
            (r#"[{"b": 1"#, r#", "a": []}, "b"]"#),
            // This one conforms, and is not how the schema writes it.
            (r#"{""#, r#"a": [], "b": 1}"#),
        ],
    );
}

#[test]
fn what_only_one_value_begins_with_is_completed() {
    // A thousand values, many of which begin alike.
    let values: Vec<String> = (0..1000).map(|i| format!("{}{}", ["order", "ordinary", "user", "user_id"][i % 4], i * 37 % 1009)).collect();
    let grammar = start(&json!({ "enum": values }).to_string(), GrammarOptions::canonical());
    // With the quote, which tells a value from a longer one.
    let mut sorted: Vec<Vec<u8>> = values.iter().map(|v| format!("{v}\"").into_bytes()).collect();
    sorted.sort();
    let alike = |a: &[u8], b: &[u8]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
    let mut forced = [0; 40];
    let mut certain = 0;
    for (i, value) in sorted.iter().enumerate() {
        let before = i.checked_sub(1).map_or(0, |i| alike(&sorted[i], value));
        let choice = before.max(sorted.get(i + 1).map_or(0, |next| alike(next, value)));
        let mut s = grammar.fork();
        // Where the last of the others parts from it there is a choice, and none after that.
        assert!(s.advance(b"\"") && s.advance(&value[..choice]) && s.forced(&mut forced) == 0, "{}", value.escape_ascii());
        assert!(s.advance(&value[choice..=choice]));
        let n = s.forced(&mut forced);
        assert_eq!(forced[..n], value[choice + 1..], "{}", value.escape_ascii());
        assert!(s.advance(&forced[..n]) && s.end());
        certain += n;
    }
    assert!(certain > 500, "{certain} bytes were certain");
}

// Names.

#[test]
fn a_name_that_is_a_keyword_is_only_a_name() {
    outputs(
        r#"{"type": "object", "properties": {
            "type": {"enum": ["object", "string"]}, "pattern": {"type": "string"}, "$ref": {"type": "string"}, "format": {"type": "string"},
            "properties": {"type": "object", "properties": {"not": {"type": "null"}, "if": {"type": "boolean"}}, "required": ["not"], "additionalProperties": false},
            "required": {"type": "boolean"}, "enum": {"type": "array", "items": {"type": "integer"}}, "additionalProperties": {"type": "integer"}},
            "required": ["type", "$ref", "properties", "required", "enum", "additionalProperties"], "additionalProperties": false}"#,
        &[
            r##"{"type": "string", "pattern": "^a", "$ref": "#/nowhere", "format": "date", "properties": {"not": null, "if": true}, "required": true, "enum": [1], "additionalProperties": 0}"##,
            r#"{"type": "object", "$ref": "", "properties": {"not": null}, "required": false, "enum": [], "additionalProperties": -1}"#,
        ],
        &[
            (r#"{"type": "#, r#"["string"], "$ref": ""}"#),
            (r#"{"type": "string", "$ref": "", "properties": {""#, r#"if": true}}"#),
            (r#"{"type": "string", "p"#, r#"roperties": {"not": null}}"#),
        ],
    );
    // And what a constant, a default or an example contains is no schema.
    outputs(
        r##"{"type": "object", "properties": {"a": {"const": {"$ref": "#/nowhere", "pattern": "(", "type": "text"}}, "b": {"type": "string", "default": {"pattern": 1}, "examples": [{"not": {}}]}},
            "required": ["a", "b"], "additionalProperties": false}"##,
        &[r##"{"a": {"$ref": "#/nowhere", "pattern": "(", "type": "text"}, "b": ""}"##],
        &[(r##"{"a": {"$ref": "#/nowhere", "pattern": "("##, r#")", "type": "text"}, "b": ""}"#)],
    );
}

#[test]
fn names_that_look_alike_are_not_the_same() {
    // An accent in one character and in two, other alphabets, what cannot be seen, and case.
    let names = ["é", "e\u{301}", "e", "E", "\u{435}", "\u{ff45}", "e\u{200b}", "\u{feff}e", " e", "e ", "e\u{0}", "", "\u{2028}", "👩‍💻", "👩", "\u{ffff}"];
    let properties = list(names.iter().enumerate().map(|(i, name)| format!(r#"{}: {{"const": {i}}}"#, json!(name))));
    let schema = format!(r#"{{"type": "object", "properties": {{{properties}}}, "additionalProperties": false}}"#);
    let (complete, canonical) = (start(&schema, GrammarOptions::complete()), start(&schema, GrammarOptions::canonical()));
    let escaped = |name: &str| name.encode_utf16().map(|unit| format!("\\u{unit:04X}")).collect::<String>();
    for (i, name) in names.iter().enumerate() {
        for j in 0..names.len() {
            let plain = format!("{{{}: {j}}}", json!(name));
            assert_eq!((accepts(&complete, plain.as_bytes()), accepts(&canonical, plain.as_bytes())), (i == j, i == j), "{plain}");
            let spelled = format!("{{\"{}\": {j}}}", escaped(name));
            assert_eq!(accepts(&complete, spelled.as_bytes()), i == j, "{spelled}");
        }
        // Twice the same one, whatever it is written with.
        let twice = format!("{{{}: {i}, \"{}\": {i}}}", json!(name), escaped(name));
        assert!(!accepts(&complete, twice.as_bytes()), "{twice}");
    }
    let every = format!("{{{}}}", list(names.iter().enumerate().map(|(i, name)| format!("{}: {i}", json!(name)))));
    assert!(accepts(&complete, every.as_bytes()) && accepts(&canonical, every.as_bytes()));
    let tokens = model().tokenizer.encode(every.as_bytes());
    assert_eq!(model().follow(canonical.grammar(), &tokens), (tokens.len(), true));
}

// Strings.

#[test]
fn a_string_may_look_like_the_text_around_it() {
    outputs(
        r#"{"type": "object", "properties": {"code": {"type": "string"}, "path": {"type": "string"}}, "required": ["code", "path"], "additionalProperties": false}"#,
        &[
            r#"{"code": "{\"code\": \"\", \"path\": [1, {}]}", "path": "C:\\dir\\"}"#,
            r#"{"code": "\", \"path\": \"", "path": "\\\""}"#,
            r#"{"code": "}]}\"}", "path": "\/\b\f\n\r\t\u0000\u2028\ud83d\ude00"}"#,
            "{\"code\": \"</s> \u{7f}\u{2028}\u{feff}\", \"path\": \"é€😀e\u{301}👩‍💻\"}",
        ],
        &[
            // After two backslashes a quote ends the string.
            (r#"{"code": "a\\", ""#, r#"code": "", "path": ""}"#),
            (r#"{"code": "a\\""#, r#"", "path": ""}"#),
            // Real line ends and control characters, in the place of escapes.
            (r#"{"code": "fn main() {"#, "\n}\", \"path\": \"\"}"),
            (r#"{"code": "\t"#, "\t\", \"path\": \"\"}"),
            (r#"{"code": ""#, "\0\", \"path\": \"\"}"),
            // Escapes of other languages.
            (r#"{"code": "\"#, r#"x41", "path": ""}"#),
            (r#"{"code": "\"#, r#"'", "path": ""}"#),
            (r#"{"code": "\u"#, r#"{41}", "path": ""}"#),
            // Half a character, and what does not go with it.
            (r#"{"code": "\ud83d"#, r#"", "path": ""}"#),
            (r#"{"code": "\ud83d\ud"#, r#"83d\ude00", "path": ""}"#),
            (r#"{"code": "\ud"#, r#"e00", "path": ""}"#),
        ],
    );
}

#[test]
fn a_cut_character_is_followed_by_the_rest_of_it() {
    let index = VocabMaskIndex::new(&(0..=255).map(|b| vec![b]).collect::<Vec<_>>());
    let start = start(r#"{"type": "string"}"#, GrammarOptions::complete());
    // Every beginning of a character, and the bytes that go on from it.
    let mut open: std::collections::HashMap<Vec<u8>, HashSet<Vec<u8>>> = Default::default();
    for c in '\u{80}'..=char::MAX {
        let mut buffer = [0; 4];
        let bytes = c.encode_utf8(&mut buffer).as_bytes();
        for cut in 1..bytes.len() {
            open.entry(bytes[..cut].to_vec()).or_default().insert(vec![bytes[cut]]);
        }
    }
    assert!(open.len() > 17_000);
    for (beginning, want) in &open {
        let mut s = start.fork();
        assert!(s.advance(b"\"") && s.advance(beginning));
        assert_eq!(following(&index, &mut s), *want, "after {}", beginning.escape_ascii());
    }
    // The same for escapes, where a character beyond U+FFFF takes two of them.
    let digits = |s: &str| s.chars().flat_map(|c| [c.to_ascii_lowercase(), c.to_ascii_uppercase()]).map(|c| vec![c as u8]).collect::<HashSet<_>>();
    let hex = "0123456789abcdef";
    for (beginning, want) in [
        (r"\", r#""\/bfnrtu"#.bytes().map(|b| vec![b]).collect()),
        (r"\u", digits(hex)),
        (r"\u0", digits(hex)),
        (r"\uD", digits("0123456789ab")),
        (r"\ud8", digits(hex)),
        (r"\uDbF", digits(hex)),
        (r"\ud83d", HashSet::from([b"\\".to_vec()])),
        (r"\ud83d\", HashSet::from([b"u".to_vec()])),
        (r"\ud83d\u", digits("d")),
        (r"\ud83d\uD", digits("cdef")),
        (r"\ud83d\ude", digits(hex)),
        (r"\ud83d\ude0", digits(hex)),
    ] {
        let mut s = start.fork();
        assert!(s.advance(b"\"") && s.advance(beginning.as_bytes()));
        assert_eq!(following(&index, &mut s), want, "after {beginning}");
    }
}

#[test]
fn a_token_has_no_more_characters_than_there_is_room_for() {
    // Tokens of 1 to 80 characters of one byte and of two, with and without the end of the string.
    let tokens: Vec<Vec<u8>> = (0..=80).flat_map(|n| ["a", "é"].map(|c| c.repeat(n))).flat_map(|t| [format!("{t}\""), t]).map(String::into_bytes).collect();
    let index = VocabMaskIndex::new(&tokens);
    for (least, most) in [(0, 0), (0, 1), (1, 1), (2, 5), (0, 61), (61, 62), (3, 63), (64, 64), (0, 65), (70, 140), (100, 1000)] {
        let start = start(&format!(r#"{{"type": "string", "minLength": {least}, "maxLength": {most}}}"#), GrammarOptions::canonical());
        for before in (0..=most.min(75)).chain([most]) {
            let mut s = start.fork();
            assert!(s.advance(b"\"") && (0..before).all(|i| s.advance(if i % 2 == 0 { "é".as_bytes() } else { b"x" })));
            let mut want = HashSet::new();
            for n in 0..=80 {
                for c in ["a", "é"].map(|c| c.repeat(n)) {
                    if before + n >= least && before + n <= most {
                        want.insert(format!("{c}\"").into_bytes());
                    }
                    if n > 0 && before + n <= most {
                        want.insert(c.into_bytes());
                    }
                }
            }
            assert_eq!(following(&index, &mut s), want, "{before} of {least} to {most}");
        }
    }
}

// Members that may be left out, and values that are empty.

#[test]
fn members_are_left_out_in_every_way() {
    // Every order of every choice of four members, whichever of them are required.
    let names = ["a", "ab", "b", ""];
    let mut orders: Vec<Vec<usize>> = vec![vec![]];
    let mut done = 0;
    while done < orders.len() {
        let longer: Vec<Vec<usize>> = (0..4).filter(|n| !orders[done].contains(n)).map(|n| [&orders[done][..], &[n]].concat()).collect();
        orders.extend(longer);
        done += 1;
    }
    assert_eq!(orders.len(), 1 + 4 + 12 + 24 + 24);
    let properties = list(names.map(|n| format!(r#""{n}": {{"type": "integer"}}"#)));
    for bits in 0..16 {
        let needed = |n: usize| bits >> n & 1 == 1;
        let required = list(names.iter().enumerate().filter(|(n, _)| needed(*n)).map(|(_, name)| json!(name)));
        let schema = format!(r#"{{"type": "object", "properties": {{{properties}}}, "required": [{required}], "additionalProperties": false}}"#);
        let (complete, canonical) = (start(&schema, GrammarOptions::complete()), start(&schema, GrammarOptions::canonical()));
        for order in &orders {
            let members: Vec<String> = order.iter().map(|n| format!("\"{}\": {n}", names[*n])).collect();
            let has_all = (0..4).all(|n| order.contains(&n) || !needed(n));
            let text = format!("{{{}}}", members.join(", "));
            assert_eq!(accepts(&complete, text.as_bytes()), has_all, "{text} for {schema}");
            assert_eq!(accepts(&canonical, text.as_bytes()), has_all && order.is_sorted(), "{text} for {schema}");
            // A comma too many, or one too few.
            let members = members.join(", ");
            for wrong in [format!("{{, {members}}}"), format!("{{{members}, }}"), text.replacen(", ", ", , ", 1), text.replacen(", ", " ", 1)] {
                assert!(wrong == text || !accepts(&complete, wrong.as_bytes()), "{wrong}");
            }
            if !order.is_sorted() {
                continue;
            }
            // In the order of the schema: which names can come next, and whether the object can end.
            let mut s = canonical.fork();
            let next = order.last().map_or(0, |last| last + 1);
            let skips = |to: usize| (next..to).all(|n| !needed(n));
            let on_the_way = s.advance(format!("{{{members}").as_bytes());
            assert_eq!(on_the_way, (0..next).all(|n| order.contains(&n) || !needed(n)), "{{{members} for {schema}");
            if !on_the_way {
                continue;
            }
            assert_eq!(s.fork().advance(b"}"), skips(4), "{{{members} for {schema}");
            let more = s.advance(if order.is_empty() { b"\"" } else { b", \"" });
            assert_eq!(more, next < 4, "{{{members} for {schema}");
            for name in (0..4).filter(|_| more) {
                let taken = s.fork().advance(format!("{}\": 1", names[name]).as_bytes());
                assert_eq!(taken, name >= next && skips(name), "{:?} after {{{members} for {schema}", names[name]);
            }
        }
    }
}

#[test]
fn an_object_of_no_members_is_two_braces() {
    for schema in [
        r#"{"type": "object", "properties": {}, "additionalProperties": false}"#,
        r#"{"type": "object", "additionalProperties": false}"#,
        r#"{"type": "object", "properties": {}, "required": [], "additionalProperties": false}"#,
        r#"{"type": "object", "additionalProperties": {"enum": []}}"#,
        r#"{"const": {}}"#,
    ] {
        outputs(schema, &["{}"], &[("{", r#""a": 1}"#), ("{", r#""": {}}"#), ("{", " }"), ("", "[]"), ("", "null"), ("{}", "{}"), ("{", "")]);
        let mut all = [0; 8];
        assert_eq!(start(schema, GrammarOptions::canonical()).forced(&mut all), 2, "{schema}");
    }
}

#[test]
fn an_empty_value_is_there_all_the_same() {
    outputs(
        r#"{"type": "object", "properties": {
            "s": {"type": "string"}, "a": {"type": "array"}, "o": {"type": "object"}, "n": {"type": "null"},
            "s0": {"type": "string", "maxLength": 0}, "a0": {"type": "array", "maxItems": 0}, "e0": {"enum": [""]}},
            "required": ["s", "a", "o", "n", "s0", "a0", "e0"], "additionalProperties": false}"#,
        &[
            r#"{"s": "", "a": [], "o": {}, "n": null, "s0": "", "a0": [], "e0": ""}"#,
            r#"{"s": " ", "a": [[]], "o": {"": ""}, "n": null, "s0": "", "a0": [], "e0": ""}"#,
        ],
        &[
            (r#"{"s": "#, "}"),
            (r#"{"s": "", "a": "#, ", \"o\": {}}"),
            (r#"{"s": "", "a": [], "o": {}, "n": "#, r#""", "s0": ""}"#),
            (r#"{"s": "", "a": [], "o": {}, "n": null, "s0": ""#, r#" ", "a0": []}"#),
            (r#"{"s": "", "a": [], "o": {}, "n": null, "s0": "", "a0": ["#, r#"null], "e0": ""}"#),
            (r#"{"s": "", "a": [], "o": {}, "n": null, "s0": "", "a0": []"#, "}"),
        ],
    );
    // And one that must not be empty is not.
    outputs(
        r#"{"type": "object", "properties": {"s": {"type": "string", "minLength": 1}, "a": {"type": "array", "minItems": 1}}, "required": ["s", "a"], "additionalProperties": false}"#,
        &[r#"{"s": " ", "a": [null]}"#],
        &[(r#"{"s": ""#, r#"", "a": [1]}"#), (r#"{"s": "x", "a": ["#, "]}")],
    );
}

#[test]
fn a_value_that_may_be_null_is_written_in_many_ways() {
    // In OpenAI's strict mode all members are required, and one that may be missing is null.
    for or_null in [
        r#"{"type": ["string", "null"]}"#,
        r#"{"type": ["null", "string"], "default": null}"#,
        r#"{"anyOf": [{"type": "string"}, {"type": "null"}]}"#,
        r#"{"oneOf": [{"type": "null"}, {"type": "string"}]}"#,
        r##"{"anyOf": [{"$ref": "#/$defs/text"}, {"type": "null"}]}"##,
        r#"{"anyOf": [{"type": "string"}, {"const": null}, {"enum": [null]}]}"#,
    ] {
        let schema = format!(
            r#"{{"type": "object", "properties": {{"x": {or_null}, "y": {or_null}}}, "required": ["x", "y"], "additionalProperties": false, "$defs": {{"text": {{"type": "string"}}}}}}"#
        );
        outputs(
            &schema,
            &[r#"{"x": null, "y": "null"}"#, r#"{"x": "", "y": null}"#],
            &[
                (r#"{"x": "#, "0, \"y\": null}"),
                (r#"{"x": n"#, "one, \"y\": null}"),
                (r#"{"x": null"#, "}"),
                (r#"{"x": null, "y": "#, "}"),
                (r#"{"x": null, "y": null"#, "ary}"),
            ],
        );
    }
    // `nullable` is a word of OpenAPI. JSON Schema does not know it, so it changes nothing.
    let schema = r#"{"type": "string", "nullable": true}"#;
    outputs(schema, &[r#""""#], &[("", "null")]);
    let grammar = Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap();
    assert_eq!(grammar.ignored(), [Ignored { pointer: "#".into(), keyword: "nullable".into() }]);
}

#[test]
fn a_member_without_a_name_is_a_member() {
    outputs(
        r#"{"type": "object", "properties": {"": {"type": "object", "properties": {"": {"type": "integer"}}, "required": [""]}, " ": {"type": "null"}}, "required": [""], "additionalProperties": false}"#,
        &[r#"{"": {"": 1}}"#, r#"{"": {"": -1}, " ": null}"#],
        &[("{", "}"), (r#"{"": {"#, "}}"), (r#"{""#, r#" ": null}"#), (r#"{"": {"": 1}, ""#, r#"": {"": 1}}"#), (r#"{"": "#, "1}")],
    );
}

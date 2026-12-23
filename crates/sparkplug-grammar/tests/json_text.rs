//! The texts of JSON as RFC 8259 defines them, and the forms that the options leave.
//!
//! Where a question has few enough answers all of them are tried, and the reader of the tests,
//! which shares no code with the crate, says what is JSON.
mod common;

use common::*;
use sparkplug_grammar::*;
use std::sync::Arc;

fn grammar(schema: &str, options: &GrammarOptions) -> Arc<Grammar> {
    Arc::new(Grammar::json_schema(schema, options).unwrap())
}

/// Asks the grammar and the reader whether a text is JSON, and returns the answer of both.
#[track_caller]
fn agreed(start: &GrammarState, text: &[u8]) -> bool {
    let is_json = should_accept(&true.into(), text).unwrap();
    assert_eq!(accepts(start, text), is_json, "{}", text.escape_ascii());
    is_json
}

#[test]
fn every_text_of_a_few_tokens() {
    let parts: [&[u8]; 9] = [b"{", b"}", b"[", b"]", b",", b":", b"\"a\"", b"1", b" "];
    let start = GrammarState::new(&grammar("{}", &GrammarOptions::complete()));
    let (mut tried, mut good) = (0, 0);
    for len in 0..=5 {
        every_list(&parts, len, &mut |list| {
            tried += 1;
            good += agreed(&start, &list.concat()) as usize;
        });
    }
    assert!(tried > 60_000 && good > 100, "{good} of {tried}");
    // Longer ones as far as the beginning is one: those that go on from a text that may go on.
    let mut open: Vec<Vec<u8>> = vec![vec![]];
    for _ in 0..12 {
        let mut next = vec![];
        for text in &open {
            for part in parts.iter().filter(|p| **p != b" ") {
                let longer = [text, *part].concat();
                good += agreed(&start, &longer) as usize;
                if start.fork().advance(&longer) {
                    next.push(longer);
                }
            }
        }
        open = next;
    }
    assert!(good > 5000, "{good}");
}

#[test]
fn every_short_number() {
    let parts: [&[u8]; 8] = [b"0", b"1", b"9", b".", b"e", b"E", b"-", b"+"];
    let start = GrammarState::new(&grammar(r#"{"type": "number"}"#, &GrammarOptions::complete()));
    let mut good = 0;
    for len in 1..=5 {
        every_list(&parts, len, &mut |list| good += agreed(&start, &list.concat()) as usize);
    }
    assert!(good > 1000, "{good}");
}

#[test]
fn a_word_is_written_one_way() {
    let grammar = grammar("{}", &GrammarOptions::complete());
    for word in ["null", "true", "false"] {
        assert!(takes(&grammar, word.as_bytes()) && takes(&grammar, format!("[{word}]").as_bytes()));
        for bad in [word.to_uppercase(), word[1..].into(), word[..word.len() - 1].into(), format!("{word}{word}"), format!("{word}s"), format!("n{word}")] {
            assert!(!takes(&grammar, bad.as_bytes()), "{bad}");
        }
    }
    for bad in ["NaN", "Infinity", "-Infinity", "undefined", "None", "nil", "'a'", "0x10", "1_000", "1,000", "١", "½", "//", "/**/1", "\u{feff}1", "1;", "1\0"]
    {
        assert!(!takes(&grammar, bad.as_bytes()), "{bad}");
    }
}

/// A string and a name with these bytes, among others that are plain.
fn around(bytes: &[u8]) -> [Vec<u8>; 3] {
    [[b"\"", bytes, b"\""].concat(), [b"[\"a", bytes, b"z\"]"].concat(), [b"{\"", bytes, b"\":1}"].concat()]
}

#[test]
fn every_byte_and_every_pair_of_bytes_in_a_string() {
    let start = GrammarState::new(&grammar("{}", &GrammarOptions::complete()));
    let mut good = 0;
    for a in 0..=255 {
        for text in around(&[a]) {
            good += agreed(&start, &text) as usize;
        }
        for b in 0..=255 {
            good += agreed(&start, &[b'"', a, b, b'"']) as usize;
        }
    }
    // One byte: ASCII without control characters, the quote and the backslash. Two: a pair of
    // those, a character of two bytes, or an escape, of which there are eight.
    let one = 0x80 - 0x20 - 2;
    assert_eq!(good, 3 * one + one * one + (0xe0 - 0xc2) * 0x40 + 8);
}

#[test]
fn the_bounds_of_utf_8() {
    // The first and the last byte of every class of bytes there is, and what else is special.
    let edges = b"\x00\x22\x5c\x75\x7f\x80\x8f\x90\x9f\xa0\xbf\xc0\xc1\xc2\xdf\xe0\xe1\xec\xed\xee\xef\xf0\xf1\xf3\xf4\xf5\xff";
    let parts: Vec<&[u8]> = edges.iter().map(std::slice::from_ref).collect();
    let start = GrammarState::new(&grammar(r#"{"type": "string"}"#, &GrammarOptions::complete()));
    let mut good = 0;
    every_list(&parts, 3, &mut |list| good += agreed(&start, &[b"\"", &list.concat()[..], b"\""].concat()) as usize);
    // Of four bytes, those that begin like a character of four.
    every_list(&parts, 3, &mut |list| {
        for first in [0xe0, 0xed, 0xf0, 0xf1, 0xf3, 0xf4, 0xf5] {
            good += agreed(&start, &[&[b'"', first], &list.concat()[..], b"\""].concat()) as usize;
        }
    });
    assert!(good > 500, "{good}");
    // Every character there is, and none that is cut short.
    let mut s = start.fork();
    assert!(s.advance(b"\""));
    let inside = s.checkpoint();
    for c in ('\u{20}'..=char::MAX).filter(|c| !matches!(c, '"' | '\\')) {
        let mut buffer = [0; 4];
        let bytes = c.encode_utf8(&mut buffer).as_bytes();
        assert!(s.advance(bytes), "{c:?}");
        if bytes.len() > 1 {
            s.rollback(&inside);
            assert!(s.advance(&bytes[..bytes.len() - 1]) && !s.advance(b"\"") && !s.advance(b"a") && !s.advance(b"\\"), "{c:?}");
        }
        s.rollback(&inside);
    }
}

#[test]
fn escapes_are_those_of_json() {
    let start = GrammarState::new(&grammar("{}", &GrammarOptions::complete()));
    for (escaped, good) in [
        (r"\u0000", true),
        (r"\u001F\uffff\uABCD\uabcd", true),
        (r"\u12", false),
        (r"\u123", false),
        (r"\u123g", false),
        (r"\u 123", false),
        (r"\u+123", false),
        (r"\U0041", false),
        (r"\u{41}", false),
        (r"\x41", false),
        (r"\0", false),
        (r"\'", false),
        ("\\\n", false),
        (r"\\\", false),
        // Halves of a character beyond U+FFFF, with and without the other half.
        (r"\ud83d\ude00", true),
        (r"\uD83D\uDE00", true),
        (r"\ud800\udc00\udbff\udfff", true),
        (r"\ud83d", false),
        (r"\ude00", false),
        (r"\ud83da", false),
        (r"\ud83d\n", false),
        (r"\ud83d\u0041", false),
        (r"\ud83d\ud83d\ude00", false),
        (r"\ude00\ud83d", false),
        (r"\ud7ff\ue000", true),
    ] {
        for text in around(escaped.as_bytes()) {
            assert_eq!(agreed(&start, &text), good, "{}", text.escape_ascii());
            assert_eq!(takes(start.grammar(), &text), good);
        }
    }
    // Each of the four digits, whatever the byte.
    for b in 0..=255 {
        for place in 0..4 {
            let mut digits = *b"00e9";
            digits[place] = b;
            agreed(&start, &[b"\"\\u", &digits[..], b"\""].concat());
        }
    }
}

#[test]
fn a_character_may_be_cut_anywhere() {
    let schema = r#"{"properties": {"né€😀": {"enum": ["ü€😀", "ü€😁"]}}, "required": ["né€😀"], "additionalProperties": false}"#;
    let grammar = grammar(schema, &GrammarOptions::complete());
    for good in ["{\"né€😀\":\"ü€😀\"}", r#"{"n\u00e9\u20AC\ud83d\ude00":"\u00fc\u20ac\uD83D\uDE01"}"#, "{\"n\\u00e9€\\ud83d\\ude00\":\"ü\\u20ac😁\"}"]
    {
        assert!(takes(&grammar, good.as_bytes()), "{good}");
    }
    // The last byte, or the last digit, tells one emoji from the next.
    for bad in ["{\"né€😁\":\"ü€😀\"}", "{\"né€😀\":\"ü€😂\"}", r#"{"n\u00e9\u20AC\ud83d\ude01":"ü€😀"}"#, "{\"né€😀\":\"ü€\"}"]
    {
        assert!(!takes(&grammar, bad.as_bytes()), "{bad}");
    }
    let mut s = GrammarState::new(&grammar);
    assert!(s.advance("{\"né€".as_bytes()) && s.advance(&[0xf0, 0x9f]) && !s.advance(&[0x98, 0x81]) && !s.advance(&[0x99]) && s.advance(&[0x98]));
    assert!(!s.advance(&[0x81]) && s.advance(&[0x80]) && s.advance(b"\""));
}

#[test]
fn whitespace_is_what_the_options_say() {
    let with = |whitespace| GrammarOptions { whitespace, ..GrammarOptions::complete() };
    let (compact, spaced) = (r#"{"a":[1,2],"b":{}}"#, r#"{"a": [1, 2], "b": {}}"#);
    let two = "{ \"a\" :\t[1 ,\r2],\n\"b\":{ } } ";
    let much = "  {\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {}\n}\n";
    for (whitespace, good, bad) in [
        (Whitespace::Any, vec![compact, spaced, two, much], vec!["{\"a\u{a0}\":\u{a0}1}", "{\"a\":\u{c}1}", "\u{b}1"]),
        (Whitespace::AtMost(1), vec![compact, spaced, two], vec![much, "[1,  2]"]),
        (Whitespace::AtMost(0), vec![compact], vec![spaced, two, much]),
        (Whitespace::Compact, vec![compact], vec![spaced, two, " 1", "1 ", "[ ]"]),
        (Whitespace::Spaced, vec![spaced, "[]", "{}", "[1]"], vec![compact, two, much, " 1", "1 ", "[ ]", "[ 1]", "[1 ]", "[1,\t2]", "[1,  2]", "{\"a\" : 1}"]),
    ] {
        check_with(&with(whitespace), "{}", &good, &bad);
    }
    // After a number that has ended, more digits are another number.
    check_with(&with(Whitespace::Any), "{}", &["1 ", "[1 ]"], &["1 2", "[1 2]", "- 1", "1. 5", "1 e5"]);
}

#[test]
fn members_come_in_the_order_the_options_say() {
    let schema = r#"{"properties": {"c": {}, "a": {}, "b": {}}, "required": ["a"]}"#;
    let ordered = [r#"{"a":1}"#, r#"{"c":1,"a":2}"#, r#"{"a":1,"b":2}"#, r#"{"c":1,"a":2,"b":3}"#, r#"{"c":1,"a":2,"b":3,"x":4,"0":5}"#, r#"{"a":1,"x":2}"#];
    let others = [r#"{"a":1,"c":2}"#, r#"{"b":1,"a":2}"#, r#"{"x":1,"a":2}"#, r#"{"a":1,"x":2,"b":3}"#];
    let incomplete = ["{}", r#"{"c":1}"#, r#"{"c":1,"b":2}"#];
    check(schema, &[&ordered[..], &others[..]].concat(), &incomplete);
    let options = GrammarOptions { order: MemberOrder::Declared, ..GrammarOptions::complete() };
    check_with(&options, schema, &ordered, &[&others[..], &incomplete[..]].concat());
    // The order of the schema's text, not of the alphabet, and also of what a reference declares.
    let schema = r##"{"$ref": "#/$defs/z", "$defs": {"z": {"properties": {"z": {}, "y": {}, "10": {}, "9": {}}, "additionalProperties": false}}}"##;
    check_with(&options, schema, &[r#"{"z":1,"y":2,"10":3,"9":4}"#, r#"{"y":2,"9":4}"#], &[r#"{"y":2,"z":1}"#, r#"{"9":4,"10":3}"#]);
    // A list of names is no order: whoever has written the last of a record may still want the first.
    let record = r#"{"propertyNames": {"enum": ["a", "b", "c"]}, "required": ["b"]}"#;
    let any = [r#"{"a":1,"b":2}"#, r#"{"b":1}"#, r#"{"c":1,"b":2,"a":3}"#, r#"{"b":1,"c":2}"#];
    check_with(&options, record, &any, &["{}", r#"{"c":1,"a":2}"#, r#"{"b":1,"c":2,"b":3}"#, r#"{"b":1,"d":2}"#]);
    // With `properties` there is one, and what only the list has comes last.
    let both = r#"{"properties": {"c": {}, "a": {}}, "propertyNames": {"enum": ["a", "b", "c"]}}"#;
    let (right, wrong) = ([r#"{"c":1,"a":2,"b":3}"#, r#"{"a":1}"#, r#"{"b":1}"#], [r#"{"a":1,"c":2}"#, r#"{"b":1,"a":2}"#, r#"{"d":1}"#]);
    check_with(&options, both, &right, &wrong);
    let list_first = r#"{"allOf": [{"propertyNames": {"enum": ["a", "b", "c"]}}, {"allOf": [{"properties": {"c": {}, "a": {}}}]}]}"#;
    check_with(&options, list_first, &right, &wrong);
}

#[test]
fn numbers_have_the_form_the_options_say() {
    let plain = GrammarOptions { numbers: NumberForm::Plain, ..GrammarOptions::complete() };
    check_with(&plain, r#"{"type": "integer"}"#, &["0", "-1", "120"], &["-0", "1.0", "1e2", "0.0", "01"]);
    check_with(&plain, r#"{"type": "number"}"#, &["0", "-1.5", "0.50", "2.0"], &["1e2", "-0", "-0.0", "1E-2"]);
    check_with(&plain, r#"{"enum": [1.50, 1e3, -0.0, 0.001]}"#, &["1.5", "1000", "0", "0.001"], &["1.50", "1000.0", "1e3", "-0", "1e-3", "0.0010"]);
    check(r#"{"enum": [1.50, 1e3, -0.0, 0.001]}"#, &["1.5", "1.50", "1000.0", "1e3", "-0", "1e-3", "0.0010"], &["1.05", "100", "0.01"]);
}

#[test]
fn escapes_are_as_free_as_the_options_say() {
    let schema = r#"{"properties": {"a\"é\n": {"const": "b/\u0001"}}, "additionalProperties": false}"#;
    let needed = r#"{"a\"é\n":"b/\u0001"}"#;
    let others = [
        r#"{"\u0061\"é\n":"b/\u0001"}"#,
        r#"{"a\u0022é\n":"b/\u0001"}"#,
        r#"{"a\"\u00e9\n":"b/\u0001"}"#,
        r#"{"a\"é\u000a":"b/\u0001"}"#,
        r#"{"a\"é\n":"b\/\u0001"}"#,
    ];
    check(schema, &[&[needed][..], &others[..]].concat(), &["{\"a\"é\\n\":\"b/\\u0001\"}"]);
    check_with(&GrammarOptions { escapes: Escapes::Needed, ..GrammarOptions::complete() }, schema, &[needed], &others);
    // Free text keeps its freedom.
    let options = GrammarOptions { escapes: Escapes::Needed, ..GrammarOptions::complete() };
    check_with(&options, r#"{"type": "string"}"#, &[r#""\u0061\/""#], &[]);
}

#[test]
fn undeclared_names_are_as_the_options_say() {
    let options = GrammarOptions { undeclared: Undeclared::Forbidden, ..GrammarOptions::complete() };
    check_with(&options, r#"{"properties": {"a": {}}}"#, &["{}", r#"{"a":1}"#], &[r#"{"b":1}"#, r#"{"a":1,"b":1}"#]);
    // A schema that says what other members are is taken at its word.
    check_with(&options, r#"{"properties": {"a": {}}, "additionalProperties": true}"#, &[r#"{"b":1}"#], &[]);
    check_with(&options, r#"{"properties": {"a": {}}, "additionalProperties": {"type": "null"}}"#, &[r#"{"b":null}"#], &[r#"{"b":1}"#]);
    // One that declares no names at all is for an object of any.
    check_with(&options, r#"{"type": "object"}"#, &["{}", r#"{"b":1}"#], &["[]"]);
    check_with(&options, r#"{"type": "object", "properties": {}}"#, &["{}"], &[r#"{"b":1}"#]);
}

#[test]
fn the_canonical_text_is_the_only_one() {
    let schema = r#"{"type": "object", "properties": {"name": {"enum": ["é/\n"]}, "n": {"const": 10}, "list": {"type": "array", "items": {"const": null}, "minItems": 2, "maxItems": 2}, "done": {"const": true}},
        "required": ["name", "n", "list", "done"]}"#;
    let text = r#"{"name": "é/\n", "n": 10, "list": [null, null], "done": true}"#;
    check_with(
        &GrammarOptions::canonical(),
        schema,
        &[text],
        &[
            r#"{"name":"é/\n","n":10,"list":[null,null],"done":true}"#,
            r#"{"n": 10, "name": "é/\n", "list": [null, null], "done": true}"#,
            r#"{"name": "\u00e9/\n", "n": 10, "list": [null, null], "done": true}"#,
            r#"{"name": "é/\n", "n": 10.0, "list": [null, null], "done": true}"#,
            r#"{"name": "é/\n", "n": 1e1, "list": [null, null], "done": true}"#,
            r#"{"name": "é/\n", "n": 10, "list": [null, null], "done": true, "more": 1}"#,
        ],
    );
    let mut forced = [0; 200];
    let n = GrammarState::new(&grammar(schema, &GrammarOptions::canonical())).forced(&mut forced);
    assert_eq!(std::str::from_utf8(&forced[..n]), Ok(text));
    // And it is what `json.dumps` writes.
    let options = GrammarOptions { whitespace: Whitespace::Spaced, ..GrammarOptions::complete() };
    let mut state = GrammarState::new(&grammar(schema, &options));
    assert!(state.advance(text.as_bytes()) && state.end());
}

//! The index over the vocabulary against the automaton, which is asked about every token.
mod common;
#[path = "common/wide.rs"]
mod wide;

use common::*;
use serde_json::{json, Value as Schema};
use sparkplug_grammar::*;
use wide::wide;

/// `GRAMMAR_FUZZ=n` tries n times as many schemas, and `GRAMMAR_SEED` others.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

/// Every way to end what a token does after a quote.
const AFTER_QUOTE: [&str; 24] = [
    "",
    ":",
    ": ",
    ":\"",
    ": \"",
    ",",
    ", ",
    ",\"",
    ", \"",
    "}",
    "]",
    "}}",
    "}]",
    "},",
    "]}",
    "\n",
    " ",
    " :",
    " ,\"",
    ":{\"",
    ":[",
    ":1,\"",
    ": \"a\", \"a\"",
    ":\"\",\"n",
];

/// A vocabulary that is hard on the grammar of a schema: pieces of texts that conform, the ends of
/// known names and what may stand after them, characters and escapes in parts, and long tokens.
fn vocabulary(rng: &mut Rng, schema: &Schema) -> Vec<Vec<u8>> {
    let mut vocab: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
    for _ in 0..12 {
        let doc = value(rng, schema, schema, 5);
        let mut text = vec![];
        if rng.one_in(2) {
            write(rng, &doc, &mut text);
        } else {
            text = canonical_text(&doc).into_bytes();
        }
        vocab.extend(cut(rng, &text).into_iter().map(<[u8]>::to_vec));
        let from = rng.below(text.len());
        vocab.push(text[from..text.len().min(from + 5 + rng.below(40))].to_vec());
    }
    for _ in 0..60 {
        let mut text = vec![];
        write_string(rng, rng.clone().pick::<&str>(&WORDS), &mut text);
        rng.next();
        let from = rng.below(text.len());
        vocab.push([&text[from..], rng.pick(&AFTER_QUOTE).as_bytes()].concat());
        let name = String::from_utf8_lossy(&text).into_owned();
        // The same name twice in one token.
        vocab.push(format!("{}:0,{name}{}", &name[1..], rng.pick(&AFTER_QUOTE)).into_bytes());
    }
    for (c, n) in [("x", 61), ("x", 62), ("x", 63), ("x", 64), ("é", 62), ("é", 63), ("\\n", 62), ("a", 300)] {
        vocab.push(format!("{}\"{}", c.repeat(n), rng.pick(&AFTER_QUOTE)).into_bytes());
        vocab.push(c.repeat(n).into_bytes());
    }
    let parts: [&[u8]; 24] = [
        b"\xc3",
        b"\xa9",
        b"\xa9\"",
        b"\xf0\x9f",
        b"\x98\x80",
        b"\x98\x80\"",
        b"\x98\x81x\":",
        b"\xe2\x82",
        b"\xac\"",
        b"\xacx",
        b"\xed\xa0",
        b"\\\"",
        b"\\\\\"",
        b"\\u",
        b"\\u00",
        b"\\u00e9",
        b"u00E9\"",
        b"e9\"",
        b"\\ud83d",
        b"\\uDE00\":",
        b"d83d\\ude00",
        b"n\"",
        b"\\n\",",
        b"/\"",
    ];
    vocab.extend(parts.iter().map(|p| p.to_vec()));
    vocab.extend(
        ["    ", "\n\n", " \t ", "  \"", "\n  }", "true,", "alse]", "null}", "12", "100", "0.", "e5", "-1", "00", "1,", "1]"].map(|s| s.as_bytes().to_vec()),
    );
    // Control tokens, and two tokens with the same bytes.
    vocab.extend([vec![], vec![], b"a".to_vec()]);
    rng.shuffle(&mut vocab);
    vocab
}

/// The text that `json.dumps` writes, which the canonical grammars accept where the members come in
/// the order of the schema.
fn canonical_text(doc: &Doc) -> String {
    match doc {
        Doc::Null => "null".into(),
        Doc::Bool(b) => b.to_string(),
        Doc::Number(n) => n.clone(),
        Doc::String(s) => json!(s).to_string(),
        Doc::Array(items) => format!("[{}]", items.iter().map(canonical_text).collect::<Vec<_>>().join(", ")),
        Doc::Object(members) => {
            format!("{{{}}}", members.iter().map(|(n, v)| format!("{}: {}", json!(n), canonical_text(v))).collect::<Vec<_>>().join(", "))
        }
    }
}

fn show(token: &[u8]) -> String {
    token.escape_ascii().to_string()
}

#[test]
fn a_mask_has_exactly_the_tokens_that_can_follow() {
    let mut rng = Rng(7 + 1000 * setting("GRAMMAR_SEED", 0) as u64);
    let (mut states, mut free, mut limited) = (0, 0, 0);
    for round in 0..3000 * setting("GRAMMAR_FUZZ", 1) {
        let schema = if rng.one_in(12) { wide(&mut rng) } else { document(&mut rng) };
        let options = match round % 3 {
            0 => GrammarOptions::complete(),
            1 => GrammarOptions { max_depth: 3 + rng.below(3) as u16, ..GrammarOptions::canonical() },
            _ => GrammarOptions { whitespace: Whitespace::AtMost(2), escapes: Escapes::Needed, ..GrammarOptions::complete() },
        };
        let Ok(grammar) = Grammar::json_schema(&schema.to_string(), &options) else { continue };
        let mut state = GrammarState::new(&std::sync::Arc::new(grammar));
        let vocab = vocabulary(&mut rng, &schema);
        let index = VocabMaskIndex::new(&vocab);
        let mut mask = vec![0; index.words()];
        let start = state.checkpoint();
        for _ in 0..3 {
            state.rollback(&start);
            let mut text = vec![];
            for _ in 0..10 {
                let allowed = index.mask(&mut state, &mut mask);
                let here = state.checkpoint();
                let mut following = vec![];
                for (id, token) in vocab.iter().enumerate() {
                    let follows = !token.is_empty() && state.advance(token);
                    state.rollback(&here);
                    assert_eq!(mask_has(&mask, id as u32), follows, "{:?} after {}\nfor {schema}\n{options:?}", show(token), show(&text));
                    if follows {
                        following.push(id as u32);
                    }
                }
                assert!(mask_tokens(&mask).eq(following.iter().copied()));
                assert_eq!(allowed, Allowed { tokens: following.len(), end: state.can_end() });
                states += 1;
                // Only inside a string that is not a declared one.
                let has = |text: &str| following.iter().any(|t| vocab[*t as usize] == text.as_bytes());
                free += has("x") as usize;
                limited += (has("x") && !has(&"x".repeat(64))) as usize;
                if following.is_empty() {
                    break;
                }
                // Rather a token that leads somewhere, and best into a string.
                let telling = |t: &u32| vocab[*t as usize].iter().any(|b| b"\"{}[],:".contains(b));
                let opening = |t: &u32| vocab[*t as usize].iter().filter(|b| **b == b'"').count() % 2 == 1;
                let telling: Vec<u32> = match following.iter().copied().filter(opening).collect::<Vec<_>>() {
                    opening if !opening.is_empty() && rng.one_in(2) => opening,
                    _ => following.iter().copied().filter(telling).collect(),
                };
                let next = if telling.is_empty() || rng.one_in(3) { *rng.pick(&following) } else { *rng.pick(&telling) };
                assert!(state.advance(&vocab[next as usize]));
                text.extend(&vocab[next as usize]);
            }
        }
    }
    println!("{states} states, {free} in free text, {limited} of limited length");
    assert!(states > 50_000 && free > 4000 && limited > 300, "{states} states, {free} in free text, {limited} of limited length");
}

/// Objects with many names, and tokens that end another in as many ways.
#[test]
fn a_name_that_an_object_has_does_not_come_again() {
    const LETTERS: [&str; 5] = ["a", "b", "é", "\\n", "😀"];
    let mut rng = Rng(23 + 1000 * setting("GRAMMAR_SEED", 0) as u64);
    // Every text of up to three letters, alone and with what may follow a name.
    let mut texts = vec![String::new()];
    for from in 0..31 {
        LETTERS.iter().for_each(|letter| texts.push(format!("{}{letter}", texts[from])));
    }
    let after = ["", "\"", "\":", "\": 0", "\": 0, \"a", "\": 0, \"ab\": 0", "\"}", "\", "];
    let vocab: Vec<Vec<u8>> = texts.iter().flat_map(|text| after.map(|after| format!("{text}{after}").into_bytes())).collect();
    let index = VocabMaskIndex::new(&vocab);
    let mut mask = vec![0; index.words()];
    let (declared, any) = (json!({"properties": {"ab": {}, "ba": {}}}), json!({}));
    let mut refused = 0;
    for round in 0..300 * setting("GRAMMAR_FUZZ", 1) {
        let mut state = state(if round % 2 == 0 { &declared } else { &any }, &GrammarOptions::complete());
        // Names in one object, some more in another within it, and a third time in the first.
        let mut object = |state: &mut GrammarState, most: usize| {
            for _ in 0..rng.below(most) {
                let here = state.checkpoint();
                let name: String = (0..rng.below(5)).map(|_| *rng.pick(&LETTERS)).collect();
                if !state.advance(format!("\"{name}\": 0, ").as_bytes()) {
                    state.rollback(&here);
                }
            }
            rng.pick(&texts).clone()
        };
        assert!(state.advance(b"{"));
        let mut names = vec![object(&mut state, 250)];
        assert!(state.advance(b"\"outer\": {"));
        names.push(object(&mut state, 80));
        for (level, text) in names.iter().enumerate().rev() {
            for opening in ["\"", "\"within\": \""] {
                let here = state.checkpoint();
                assert!(state.advance(opening.as_bytes()) && state.advance(text.as_bytes()));
                index.mask(&mut state, &mut mask);
                let within = state.checkpoint();
                for (id, token) in vocab.iter().enumerate() {
                    let follows = !token.is_empty() && state.advance(token);
                    state.rollback(&within);
                    assert_eq!(mask_has(&mask, id as u32), follows, "{} after {opening}{text} in object {level}", show(token));
                    refused += (!follows && token.ends_with(b"\":")) as usize;
                }
                state.rollback(&here);
            }
            assert!(level == 0 || state.advance(b"\"last\": 0}, "));
        }
    }
    println!("{refused} names were refused");
    assert!(refused > 5000, "{refused} names were refused");
}

/// The bytes that may follow, by asking about each.
fn following(state: &mut GrammarState) -> Vec<u8> {
    let here = state.checkpoint();
    (0..=255)
        .filter(|b| {
            let follows = state.advance(&[*b]);
            state.rollback(&here);
            follows
        })
        .collect()
}

#[test]
fn forced_text_is_the_only_text_there_is() {
    let mut rng = Rng(11 + 1000 * setting("GRAMMAR_SEED", 0) as u64);
    let mut forced = 0;
    for round in 0..4000 * setting("GRAMMAR_FUZZ", 1) {
        let schema = if rng.one_in(12) { wide(&mut rng) } else { document(&mut rng) };
        let options = if round % 4 == 0 { GrammarOptions::complete() } else { GrammarOptions::canonical() };
        let Ok(grammar) = Grammar::json_schema(&schema.to_string(), &options) else { continue };
        let mut state = GrammarState::new(&std::sync::Arc::new(grammar));
        for _ in 0..20 {
            let mut text = [0; 40];
            let n = state.forced(&mut text);
            for b in &text[..n] {
                assert!(!state.can_end());
                assert_eq!(following(&mut state), [*b], "for {schema}");
                assert!(state.advance(&[*b]));
            }
            forced += n;
            // It stops at a choice, at an end, or because there is no more room for it.
            let next = following(&mut state);
            assert!(n == text.len() || next.len() != 1 || state.can_end(), "{:?} for {schema}", show(&next));
            if next.is_empty() {
                break;
            }
            assert!(state.advance(&[*rng.pick(&next)]));
        }
    }
    println!("{forced} bytes were forced");
    assert!(forced > 10_000, "{forced} bytes were forced");
}

#[test]
fn a_tool_call_is_mostly_forced() {
    let schema = json!({
        "type": "object",
        "properties": {
            "location": {"type": "string", "description": "City and state, e.g. San Francisco, CA"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
        },
        "required": ["location", "unit"]
    });
    let grammar = Grammar::tool_arguments(&schema.to_string(), &GrammarOptions::canonical()).unwrap();
    let mut state = GrammarState::new(&std::sync::Arc::new(grammar));
    let mut forced = |after: &str| {
        assert!(state.advance(after.as_bytes()), "{after}");
        let mut text = [0; 64];
        let n = state.forced(&mut text);
        assert!(state.advance(&text[..n]));
        String::from_utf8(text[..n].to_vec()).unwrap()
    };
    assert_eq!(forced(""), r#"{"location": ""#);
    assert_eq!(forced("Paris"), "");
    assert_eq!(forced("\""), r#", "unit": ""#);
    assert_eq!(forced("f"), "ahrenheit\"}");
    assert!(state.end());
}

#[test]
fn fast_forward_cuts_forced_text_into_the_longest_tokens() {
    let words = ["{\"", "{", "\"", "location", "loc", "\":", "\": ", "\": \"", ":", " ", " \"", "un", "it", "unit", ", \"", ",", "a", "e"];
    let vocab: Vec<Vec<u8>> = words.iter().map(|w| w.as_bytes().to_vec()).collect();
    let index = VocabMaskIndex::new(&vocab);
    let schema = json!({"properties": {"location": {"type": "string"}, "unit": {"const": "ø"}}, "required": ["location", "unit"], "type": "object"});
    let mut state = state(&schema, &GrammarOptions::canonical());
    let mut drafts = [0; 8];
    let mut ahead = |state: &mut GrammarState, most: usize| {
        let n = index.fast_forward(state, &mut drafts[..most]);
        drafts[..n].iter().map(|t| words[*t as usize]).collect::<Vec<_>>()
    };
    assert_eq!(ahead(&mut state, 8), ["{\"", "location", "\": \""]);
    assert_eq!(ahead(&mut state, 2), ["{\"", "location"]);
    assert!(state.advance(b"{\"location\": \"x"));
    assert!(ahead(&mut state, 8).is_empty());
    assert!(state.advance(b"\""));
    // No token begins with the character that comes then.
    assert_eq!(ahead(&mut state, 8), [", \"", "unit", "\": \""]);
}

#[test]
fn an_index_takes_any_vocabulary() {
    let mut state = state(&json!({}), &GrammarOptions::complete());
    let empty = VocabMaskIndex::new(&[]);
    assert_eq!((empty.tokens(), empty.words()), (0, 0));
    assert!(empty.mask(&mut state, &mut []).is_dead_end());
    let control = VocabMaskIndex::new(&vec![vec![]; 65]);
    let mut mask = [u64::MAX; 2];
    assert!(control.mask(&mut state, &mut mask).is_dead_end());
    assert_eq!(mask, [0, 0]);
    assert_eq!(control.fast_forward(&mut state, &mut [0; 4]), 0);
    // Tokens that are the same, and one that is no token.
    let twins = VocabMaskIndex::new(&[b"1".to_vec(), b"x".to_vec(), b"1".to_vec()]);
    let mut mask = [u64::MAX];
    assert_eq!(twins.mask(&mut state, &mut mask), Allowed { tokens: 2, end: false });
    assert_eq!((mask, twins.bytes(1), twins.bytes(3), twins.bytes(u32::MAX)), ([0b101], &b"x"[..], &b""[..], &b""[..]));
    let tokens = mask_tokens(&mask);
    assert!(tokens.clone().eq([0, 2]) && tokens.eq([0, 2]));
}

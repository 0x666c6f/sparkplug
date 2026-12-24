//! What a schema costs as it gets longer: neither the compiler nor the first mask may take more than its length
//! accounts for, whatever it repeats. Every family below is one way to write a long schema out of a short one.
//!
//! `GRAMMAR_FUZZ=n` lets them get n times as long.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/hostile.rs"]
mod hostile;

use common::Rng;
use hostile::processor_time;
use sparkplug_grammar::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

/// The system's allocator. It knows what each thread holds, and the most that it has held.
struct Noting;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static MOST: Cell<isize> = const { Cell::new(0) };
}

fn note(bytes: isize) {
    let _ = HELD.try_with(|held| {
        held.set(held.get() + bytes);
        MOST.try_with(|most| most.set(most.get().max(held.get())))
    });
}

// SAFETY: every call goes on to `System` as it came.
unsafe impl GlobalAlloc for Noting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size() as isize);
        // SAFETY: the caller's contract is that of `System.alloc`.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(-(l.size() as isize));
        // SAFETY: `p` came from `System` with this layout.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Noting = Noting;

fn list(n: usize, item: impl Fn(usize) -> String) -> String {
    (0..n).map(item).collect::<Vec<_>>().join(",")
}

/// `n` definitions, each made of the next one, and the last of `last`.
fn chain(n: usize, last: &str, of: impl Fn(&str) -> String) -> String {
    let link = |i: usize| format!(r##""d{i}":{}"##, if i + 1 == n { last.into() } else { of(&format!(r##"{{"$ref":"#/$defs/d{}"}}"##, i + 1)) });
    format!(r##"{{"$ref":"#/$defs/d0","$defs":{{{}}}}}"##, list(n, link))
}

fn nested(n: usize, open: &str, inside: &str, close: &str) -> String {
    format!("{}{inside}{}", open.repeat(n), close.repeat(n))
}

type Family = (&'static str, fn(usize) -> String);

/// Schemas of about 30 bytes times `n`.
const FAMILIES: [Family; 34] = [
    ("properties", |n| format!(r#"{{"type":"object","properties":{{{}}}}}"#, list(n, |i| format!(r#""name_{i}":{{"type":"string"}}"#)))),
    ("required properties", |n| {
        let (names, own) = (list(n, |i| format!(r#""m{i}""#)), list(n, |i| format!(r#""m{i}":{{"type":"null"}}"#)));
        format!(r#"{{"type":"object","properties":{{{own}}},"required":[{names}],"additionalProperties":false}}"#)
    }),
    ("required names that no property declares", |n| format!(r#"{{"type":"object","required":[{}]}}"#, list(n, |i| format!(r#""an_undeclared_name_{i}""#)))),
    ("one property with many names for a prefix", |n| format!(r#"{{"properties":{{{}}}}}"#, list(n / 8 + 1, |i| format!(r#""{}{i}":true"#, "x".repeat(200))))),
    ("one property over and over", |n| format!(r#"{{"properties":{{{}}}}}"#, list(n, |_| r#""a":{"type":"string"}"#.into()))),
    ("one keyword over and over", |n| format!("{{{}}}", list(n, |i| format!(r#""minLength":{i}"#)))),
    ("an enum of strings", |n| format!(r#"{{"enum":[{}]}}"#, list(n, |i| format!(r#""one of many constants {i}""#)))),
    ("an enum of numbers", |n| format!(r#"{{"enum":[{}]}}"#, list(n, |i| format!("{i}.{i}e-3")))),
    ("an enum of objects", |n| format!(r#"{{"enum":[{}]}}"#, list(n, |i| format!(r#"{{"a":{i},"b":[{i}]}}"#)))),
    ("an enum of one value", |n| format!(r#"{{"enum":[{}]}}"#, list(n, |_| r#""the same constant again""#.into()))),
    ("a long constant", |n| format!(r#"{{"const":"{}"}}"#, "a long constant, \\u00e9".repeat(n))),
    ("a constant of many items", |n| format!(r#"{{"const":[{}]}}"#, list(n, |i| format!(r#"[{i},"x"]"#)))),
    ("a constant of many members", |n| format!(r#"{{"const":{{{}}}}}"#, list(n, |i| format!(r#""k{i}":{i}"#)))),
    ("anyOf of kinds", |n| format!(r#"{{"anyOf":[{}]}}"#, list(n, |i| format!(r#"{{"type":"string","minLength":{i}}}"#)))),
    ("anyOf of one kind", |n| format!(r#"{{"anyOf":[{}]}}"#, list(n, |_| r#"{"type":"string"}"#.into()))),
    ("anyOf of ranges", |n| format!(r#"{{"anyOf":[{}]}}"#, list(n, |i| format!(r#"{{"minimum":{},"maximum":{}}}"#, 2 * i, 2 * i + 1)))),
    ("oneOf with tags", |n| {
        let tagged = |i: usize| format!(r#"{{"type":"object","properties":{{"kind":{{"const":"k{i}"}}}},"required":["kind"]}}"#);
        format!(r#"{{"oneOf":[{}]}}"#, list(n / 3 + 1, tagged))
    }),
    ("oneOf of constants", |n| format!(r#"{{"oneOf":[{}]}}"#, list(n, |i| format!(r#"{{"const":"c{i}"}}"#)))),
    ("allOf of lengths", |n| format!(r#"{{"allOf":[{}]}}"#, list(n, |i| format!(r#"{{"type":"string","minLength":{i}}}"#)))),
    ("allOf of properties", |n| format!(r#"{{"allOf":[{}]}}"#, list(n, |i| format!(r#"{{"properties":{{"p{i}":true}}}}"#)))),
    ("allOf of enums", |n| format!(r#"{{"allOf":[{}]}}"#, list(n / 8 + 1, |i| format!(r#"{{"enum":[{}]}}"#, list(40, |j| (i + j).to_string()))))),
    ("allOf of anyOf", |n| {
        let two = |i: usize| format!(r#"{{"anyOf":[{{"properties":{{"a{i}":true}}}},{{"properties":{{"b{i}":true}}}}]}}"#);
        format!(r#"{{"allOf":[{}]}}"#, list(n / 3 + 1, two))
    }),
    ("a chain of references", |n| chain(n, r#"{"type":"null"}"#, |next| next.into())),
    ("a chain of objects", |n| chain(n, "true", |next| format!(r#"{{"properties":{{"a":{next}}}}}"#))),
    ("a chain with two ways at each link", |n| chain(n, r#"{"type":"null"}"#, |next| format!(r#"{{"anyOf":[{next},{next}]}}"#))),
    ("a chain where all of two hold at each link", |n| chain(n, r#"{"type":"null"}"#, |next| format!(r#"{{"allOf":[{next},{next}]}}"#))),
    ("a chain of pairs", |n| chain(n, r#"{"type":"null"}"#, |next| format!(r#"{{"items":[{next},{next}],"minItems":2}}"#))),
    ("references to one place", |n| {
        format!(r##"{{"$defs":{{"a":{{"enum":["x","y"]}}}},"properties":{{{}}}}}"##, list(n, |i| format!(r##""p{i}":{{"$ref":"#/$defs/a"}}"##)))
    }),
    ("a long pointer", |n| format!(r##"{{"$ref":"#/$defs/{0}","$defs":{{"{0}":{{"type":"null"}}}}}}"##, "a long name".repeat(n))),
    ("a pointer of many steps", |n| format!(r##"{{"$ref":"#{}"}}"##, "/properties/a".repeat(n))),
    ("numbers with many digits", |n| format!(r#"{{"type":"number","minimum":{0},"maximum":{0}.5}}"#, "9".repeat(8 * n))),
    ("a tuple", |n| format!(r#"{{"type":"array","items":[{}]}}"#, list(n, |i| format!(r#"{{"type":"integer","minimum":{i}}}"#)))),
    ("a record", |n| {
        format!(r#"{{"type":"object","propertyNames":{{"enum":[{}]}},"additionalProperties":{{"type":"null"}}}}"#, list(n, |i| format!(r#""name {i}""#)))
    }),
    ("brackets", |n| nested(15 * n, r#"["#, "", r#"]"#)),
];

struct Cost {
    bytes: usize,
    time: Duration,
    memory: usize,
    mask: Duration,
    compiled: bool,
}

/// The least of three runs, as a machine with other work on it takes longer for the same.
fn cost(schema: &str, options: &GrammarOptions, index: &VocabMaskIndex) -> Cost {
    let mut runs = [(); 3].map(|()| one_run(schema, options, index));
    runs.sort_by_key(|c| c.mask);
    let mask = runs[0].mask;
    runs.sort_by_key(|c| c.time);
    let [first, ..] = runs;
    Cost { mask, ..first }
}

fn one_run(schema: &str, options: &GrammarOptions, index: &VocabMaskIndex) -> Cost {
    MOST.set(HELD.get());
    let (held, before) = (HELD.get(), processor_time());
    let grammar = Grammar::json_schema(schema, options);
    let time = processor_time() - before;
    let memory = (MOST.get() - held).max(0) as usize;
    let compiled = grammar.is_ok();
    let mut mask = Duration::ZERO;
    if let Ok(grammar) = grammar {
        let mut state = GrammarState::new(&Arc::new(grammar));
        let mut words = vec![0; index.words()];
        // The first places of whatever there is, one token at a time: always the longest one that can follow.
        for _ in 0..24 {
            let before = processor_time();
            index.mask(&mut state, &mut words);
            mask = mask.max(processor_time() - before);
            let Some(token) = mask_tokens(&words).max_by_key(|t| index.bytes(*t).len()) else { break };
            assert!(state.advance(index.bytes(token)));
        }
    }
    Cost { bytes: schema.len(), time, memory, mask, compiled }
}

/// The clock of a thread moves in steps of a few milliseconds.
const STEP: Duration = Duration::from_millis(20);

#[test]
fn a_longer_schema_costs_no_more_than_its_length_accounts_for() {
    let n = 1024 * std::env::var("GRAMMAR_FUZZ").map_or(1, |v| v.parse::<usize>().expect("a number"));
    let index = VocabMaskIndex::new(&bpe::vocabulary(3000));
    let mut compiled = 0;
    for (name, family) in FAMILIES {
        for (kind, options) in [("canonical", GrammarOptions::canonical()), ("complete", GrammarOptions::complete())] {
            let [short, long] = [n, 4 * n].map(|n| cost(&family(n), &options, &index));
            println!(
                "{name:45} {kind:9} {:9} B {:9.1} ms {:10.1} KiB {:7.1} ms a mask {}",
                long.bytes,
                long.time.as_secs_f64() * 1e3,
                long.memory as f64 / 1024.0,
                long.mask.as_secs_f64() * 1e3,
                if long.compiled { "" } else { "refused" }
            );
            compiled += u32::from(long.compiled);
            // Four times the length: four times the cost, where a square is sixteen times. A refusal may come at any
            // point of the way, so one length can be read to its end and the other not.
            assert!(long.memory <= 6 * short.memory + (64 << 10) || !long.compiled, "{name}, {kind}: {} bytes, then {}", short.memory, long.memory);
            assert!(long.memory <= 1024 * long.bytes, "{name}, {kind}: {} bytes for {} of the schema", long.memory, long.bytes);
            assert!(long.time <= 8 * short.time + STEP || !long.compiled, "{name}, {kind}: {:?}, then {:?}", short.time, long.time);
            assert!(long.time <= Duration::from_micros(20) * long.bytes as u32, "{name}, {kind}: {:?} for {} bytes", long.time, long.bytes);
            assert!(long.mask <= 8 * short.mask + STEP, "{name}, {kind}, a mask: {:?}, then {:?}", short.mask, long.mask);
        }
    }
    assert!(compiled >= 50, "{compiled} of {} were compiled", 2 * FAMILIES.len());
}

/// A name, a schema, how an answer to it begins, and its parts.
type Answers = (&'static str, &'static str, &'static str, fn(usize) -> String);

/// Answers of `n` parts to a schema that sets no end to them, in the pieces that a model may write.
const ANSWERS: [Answers; 7] = [
    ("names that no property declares", r#"{"type":"object"}"#, "{", |i| format!(r#""n{i}":0,"#)),
    ("items", r#"{"type":"array"}"#, "[", |i| format!("{i},")),
    ("objects in an array", r#"{"type":"array","items":{"properties":{"a":{"type":"integer"}},"required":["a"]}}"#, "[", |i| format!(r#"{{"a":{i}}},"#)),
    ("a string", r#"{"type":"string"}"#, "\"", |i| if i % 3 == 0 { "\\n".into() } else { "word é".into() }),
    ("a string of a least length", r#"{"type":"string","minLength":1000000000}"#, "\"", |_| "word ".into()),
    ("a number", r#"{"type":"number","minimum":0.5}"#, "0.", |i| (i % 10).to_string()),
    (
        "one of many shapes",
        r#"{"items":{"anyOf":[{"properties":{"a":{"const":1}},"required":["a"]},{"properties":{"b":{"type":"string"}},"required":["b"]},{"type":"null"}]}}"#,
        "[",
        |i| [r#"{"a":1},"#, r#"{"b":"x"},"#, "null,"][i % 3].into(),
    ),
];

/// What the last steps of a long answer cost: a token, a mask, and a draft that is taken back.
#[test]
fn a_step_of_a_long_answer_costs_no_more_than_the_answer_accounts_for() {
    let n = 4096 * std::env::var("GRAMMAR_FUZZ").map_or(1, |v| v.parse::<usize>().expect("a number"));
    let index = VocabMaskIndex::new(&bpe::vocabulary(3000));
    let mut words = vec![0; index.words()];
    for (name, schema, begin, part) in ANSWERS {
        let grammar = match Grammar::json_schema(schema, &GrammarOptions::complete()) {
            Ok(grammar) => Arc::new(grammar),
            Err(e) => panic!("{name}: {e}"),
        };
        let mut costs = vec![];
        for n in [n, 4 * n] {
            let mut state = GrammarState::new(&grammar);
            assert!(state.advance(begin.as_bytes()), "{name}");
            let before = processor_time();
            for i in 0..n {
                assert!(state.advance(part(i).as_bytes()), "{name}, part {i}");
                state.commit();
            }
            let all = processor_time() - before;
            // 32 more parts, byte by byte, with everything that an engine asks for at each of them.
            let (before, mut steps) = (processor_time(), 0);
            for i in n..n + 32 {
                for b in part(i).bytes() {
                    index.mask(&mut state, &mut words);
                    let back = state.checkpoint();
                    assert!(state.advance(&[b]));
                    state.rollback(&back);
                    assert!(state.advance(&[b]));
                    state.commit();
                    steps += 1;
                }
            }
            costs.push((all, (processor_time() - before) / steps));
        }
        let [(short, short_step), (long, long_step)] = costs[..] else { unreachable!() };
        println!("{name:34} {short:?}, then {long:?}; a step {short_step:?}, then {long_step:?}");
        assert!(long_step <= 8 * short_step + Duration::from_millis(1), "{name}, a step: {short_step:?}, then {long_step:?}");
        // A new name is held against all that the object has, a nanosecond or two for each: the one cost here that is a
        // square. A context has room for some ten thousands of them, which is a few seconds of its many thousand steps.
        let names = if name == ANSWERS[0].0 { Duration::from_nanos(8 * n as u64 * 4 * n as u64) } else { Duration::ZERO };
        let bound = Duration::from_micros(40) * 4 * n as u32 + names;
        assert!(long <= bound, "{name}: {long:?} for {} parts", 4 * n);
    }
}

//! A `oneOf` of objects, as clients write them. Draft 7 often leaves open which branch an object conforms
//! to until it is complete, and then no answer can be promised. The form that the options give to objects
//! says it before: by a tag, or by the names that are there.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/finisher.rs"]
mod finisher;
#[path = "common/model.rs"]
mod model;
#[path = "common/unions.rs"]
mod unions;

use common::*;
use finisher::*;
use model::outputs;
use serde_json::{json, Value as Schema};
use sparkplug_grammar::*;
use std::sync::Arc;
use unions::*;

/// Whatever JSON allows, but for names that are not declared.
const CLOSED: GrammarOptions = GrammarOptions { undeclared: Undeclared::Forbidden, ..GrammarOptions::complete() };

/// `GRAMMAR_FUZZ=n` tries n times as many schemas, and `GRAMMAR_SEED` others.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

/// The place of the `oneOf` that stays undecided, if there is one.
fn undecided(schema: &str, options: &GrammarOptions) -> Option<String> {
    let grammar = Grammar::json_schema(schema, options).unwrap_or_else(|e| panic!("{e}: {schema}"));
    assert!(grammar.obstacle().is_none_or(|e| e.reason == Reason::Undecided), "{schema}");
    grammar.obstacle().map(|e| e.pointer.clone())
}

/// Checks that the form decides the `oneOf` at `place`, which Draft 7 leaves open, and what comes of it.
#[track_caller]
fn told_apart(place: &str, schema: &str, right: &[&str], wrong: &[(&str, &str)]) {
    assert_eq!(undecided(schema, &GrammarOptions::complete()).as_deref(), Some(place), "{schema}");
    for options in [GrammarOptions::canonical(), CLOSED] {
        assert_eq!(undecided(schema, &options), None, "{schema}");
    }
    outputs(schema, right, wrong);
}

/// As Pydantic writes a union with a discriminator. A tag that has a default is not required.
const PETS: &str = r##"{"$defs": {
        "Cat": {"properties": {"kind": {"const": "cat", "default": "cat", "title": "Kind", "type": "string"}, "lives": {"title": "Lives", "type": "integer"}}, "required": ["lives"], "title": "Cat", "type": "object"},
        "Dog": {"properties": {"kind": {"const": "dog", "default": "dog", "title": "Kind", "type": "string"}, "name": {"default": "Rex", "title": "Name", "type": "string"}}, "title": "Dog", "type": "object"}},
    "properties": {"pet": {"discriminator": {"mapping": {"cat": "#/$defs/Cat", "dog": "#/$defs/Dog"}, "propertyName": "kind"}, "oneOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}], "title": "Pet"}},
    "required": ["pet"], "title": "Answer", "type": "object"}"##;

#[test]
fn a_tag_that_is_not_required_is_always_there() {
    told_apart(
        "#/properties/pet",
        PETS,
        &[r#"{"pet": {"kind": "cat", "lives": 9}}"#, r#"{"pet": {"kind": "dog"}}"#, r#"{"pet": {"kind": "dog", "name": "Rexé"}}"#],
        &[
            // A dog without a name and a tag conforms, and so does one with a member that nobody knows.
            (r#"{"pet": {"#, "}}"),
            (r#"{"pet": {"kind": "dog", ""#, r#"lives": 9}}"#),
            // Cat and dog in one, and neither of them.
            (r#"{"pet": {""#, r#"lives": 9}}"#),
            (r#"{"pet": {"kind": "cat""#, "}}"),
            (r#"{"pet": {"kind": "c"#, r#"ow", "lives": 9}}"#),
        ],
    );
    // So its name is certain, and what it is as soon as there is no choice.
    let mut state = GrammarState::new(&Arc::new(Grammar::json_schema(PETS, &GrammarOptions::canonical()).unwrap()));
    let mut forced = [0; 60];
    for (chosen, want) in [("", r#"{"pet": {"kind": ""#), ("c", r#"at", "lives": "#)] {
        assert!(state.advance(chosen.as_bytes()));
        let n = state.forced(&mut forced);
        assert_eq!(std::str::from_utf8(&forced[..n]), Ok(want));
        assert!(state.advance(&forced[..n]));
    }
}

#[test]
fn tags_are_found_wherever_they_are_said() {
    let tag = |schema: &str| format!(r#"{{"type": "object", "properties": {{"t": {schema}, "v": {{"type": "integer"}}}}}}"#);
    // By a list of one, with a type beside it, as a number.
    for (a, b, right) in [
        (r#"{"enum": ["a"]}"#, r#"{"const": "b"}"#, [r#"{"t": "a", "v": 1}"#, r#"{"t": "b"}"#]),
        (r#"{"type": "string", "enum": ["a", 1]}"#, r#"{"const": null}"#, [r#"{"t": "a", "v": 1}"#, r#"{"t": null}"#]),
        (r#"{"const": 1}"#, r#"{"allOf": [{"type": "integer"}, {"enum": [2.0, 2.5]}]}"#, [r#"{"t": 1}"#, r#"{"t": 2, "v": 7}"#]),
    ] {
        let schema = format!(r#"{{"oneOf": [{}, {}]}}"#, tag(a), tag(b));
        told_apart("#", &schema, &right, &[(r#"{"t": "#, "3}"), (r#"{""#, r#"v": 1}"#), ("{", "}")]);
    }
    // One branch requires it, and then it may be one of several there.
    let required = r#"{"type": "object", "properties": {"t": {"enum": ["c", "d"]}, "v": {"type": "integer"}}, "required": ["t"]}"#;
    let schema = format!(r#"{{"oneOf": [{}, {required}, {}]}}"#, tag(r#"{"const": "a"}"#), tag(r#"{"const": "b"}"#));
    told_apart("#", &schema, &[r#"{"t": "a", "v": 1}"#, r#"{"t": "d"}"#, r#"{"t": "b"}"#], &[(r#"{"t": ""#, r#"e"}"#), (r#"{""#, r#"v": 1}"#)]);
    // Two of them: a reader may go by either, so both are there.
    let both = |a: &str, b: &str| format!(r#"{{"properties": {{"t": {{"const": "{a}"}}, "v": {{"const": {b}}}, "x": {{}}}}}}"#);
    let schema = format!(r#"{{"type": "object", "oneOf": [{}, {}]}}"#, both("a", "1"), both("b", "2"));
    told_apart("#", &schema, &[r#"{"t": "a", "v": 1}"#, r#"{"t": "b", "v": 2, "x": []}"#], &[(r#"{"t": "a""#, "}"), (r#"{"t": "a", "v": "#, "2}")]);
    // Elsewhere in the document an object must not have a member of that name, or it may.
    let either = r#"{"type": "object", "properties": {"t": {}, "u": {}}, "oneOf": [{"required": ["t"]}, {"required": ["u"]}]}"#;
    let schema = format!(
        r#"{{"type": "object", "properties": {{"a": {either}, "b": {{"oneOf": [{}, {}]}}, "c": {either}}}}}"#,
        tag(r#"{"const": "a"}"#),
        tag(r#"{"const": "b"}"#)
    );
    told_apart(
        "#/properties/b",
        &schema,
        &[r#"{"a": {"u": 1}, "b": {"t": "a"}, "c": {"u": 2}}"#, r#"{"a": {"t": 1}, "b": {"t": "b", "v": 1}}"#],
        &[(r#"{"b": {"#, "}}"), (r#"{"a": {"t": true"#, r#", "u": 1}}"#), (r#"{"c": {"t": true"#, r#", "u": 1}}"#)],
    );
}

#[test]
fn a_name_that_another_branch_requires_tells_them_apart() {
    let source = r#"{"oneOf": [
        {"type": "object", "properties": {"url": {"type": "string"}, "depth": {"type": "integer"}}, "required": ["url"]},
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}]}"#;
    told_apart(
        "#",
        source,
        &[r#"{"url": "x", "depth": 1}"#, r#"{"url": ""}"#, r#"{"path": "/"}"#],
        // Both of them, and a name that only the other has: Draft 7 would let that pass.
        &[(r#"{"url": "x", ""#, r#"path": "/"}"#), (r#"{"path": "/""#, r#", "depth": 1}"#), ("{", "}")],
    );
    // Names that all have say nothing, and those around the choice belong to all.
    let shapes = r#"{"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "oneOf": [
        {"properties": {"name": {"type": "string"}, "radius": {"type": "number"}}, "required": ["name", "radius"]},
        {"properties": {"name": {"type": "string"}, "side": {"type": "number"}}, "required": ["name", "side"]},
        {"properties": {"name": {"type": "string"}, "a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}]}"#;
    told_apart(
        "#",
        shapes,
        &[r#"{"id": 1, "name": "x", "radius": 2.5}"#, r#"{"id": 1, "name": "x", "side": 2}"#, r#"{"id": 1, "a": 3, "b": 4}"#],
        &[(r#"{"id": 1, "name": "x", "radius": 2.5"#, r#", "side": 2}"#), (r#"{"id": 1, "name": "x", "a": 3"#, "}"), (r#"{"id": 1, "name": "x""#, "}")],
    );
    // There is no object of the second branch, so all of them conform to the third. That is not a reason to
    // refuse a string.
    let empty = r#"{"oneOf": [
        {"type": "string"},
        {"type": "object", "properties": {"a": false}, "required": ["a"]},
        {"type": "object", "required": ["a"]},
        {"type": "object", "properties": {"a": false, "url": {"type": "string"}}, "required": ["url"]},
        {"type": "object", "properties": {"a": false, "path": {"type": "string"}}, "required": ["path"]}]}"#;
    told_apart("#", empty, &[r#""x""#, r#"{"a": null}"#, r#"{"url": "x"}"#, r#"{"path": "x"}"#], &[(r#"{"url": "x""#, r#", "path": "x"}"#), ("{", "}")]);
}

#[test]
fn unions_within_unions_are_told_apart_level_by_level() {
    let cat = |color: &str| format!(r#"{{"properties": {{"pet": {{"const": "cat"}}, "color": {{"const": "{color}"}}, "n": {{"type": "integer"}}}}}}"#);
    let schema = format!(
        r#"{{"type": "object", "properties": {{"it": {{"type": "object", "oneOf": [{{"oneOf": [{}, {}]}}, {{"properties": {{"pet": {{"const": "dog"}}}}}}]}}}}}}"#,
        cat("black"),
        cat("white")
    );
    told_apart(
        "#/properties/it",
        &schema,
        &["{}", r#"{"it": {"pet": "cat", "color": "white", "n": 1}}"#, r#"{"it": {"pet": "dog"}}"#],
        &[(r#"{"it": {"pet": "cat""#, "}}"), (r#"{"it": {"pet": "dog""#, r#", "color": "white"}}"#), (r#"{"it": {""#, r#"n": 1}}"#)],
    );
    // Many levels, in a thread with less stack than those of a server have.
    let kind = |of: &str| format!(r#"{{"type": "object", "properties": {{"kind": {{"const": "{of}"}}}}}}"#);
    let deep = (0..60).fold(kind("innermost"), |inner, i| format!(r#"{{"oneOf": [{}, {inner}]}}"#, kind(&format!("k{i}"))));
    let right = [r#"{"kind": "innermost"}"#, r#"{"kind": "k0"}"#, r#"{"kind": "k59"}"#];
    let thread = std::thread::Builder::new().stack_size(1 << 20);
    thread.spawn(move || told_apart("#", &deep, &right, &[("{", "}"), (r#"{"kind": "k6"#, r#"0"}"#)])).unwrap().join().unwrap();
}

#[test]
fn what_the_form_does_not_tell_apart_is_refused_as_before() {
    let object = |rest: &str| format!(r#"{{"type": "object", {rest}}}"#);
    let (a, b) = (r#""properties": {"a": {"type": "integer"}}"#, r#""properties": {"b": {"type": "integer"}}"#);
    let (kind, ab) = (|of: &str| format!(r#""properties": {{"kind": {of}}}"#), r#""properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}"#);
    for branches in [
        // Without a member the object is of both, and nothing says that there must be one.
        vec![object(a), object(b)],
        // An object of the second is also one of the first, whatever it looks like.
        vec![object(&format!(r#"{a}, "required": ["a"]"#)), object(&format!(r#"{ab}, "required": ["a", "b"]"#))],
        // Either may have the name that the other requires.
        vec![object(&format!(r#"{ab}, "required": ["a"]"#)), object(&format!(r#"{ab}, "required": ["b"]"#))],
        // The schema says itself that other names may come.
        vec![
            object(&format!(r#"{a}, "required": ["a"], "additionalProperties": true"#)),
            object(&format!(r#"{b}, "required": ["b"], "additionalProperties": true"#)),
        ],
        // To leave out a tag that may be one of two things says something. To share one says nothing.
        vec![object(&kind(r#"{"enum": ["x", "y"]}"#)), object(&kind(r#"{"const": "z"}"#))],
        vec![object(&kind(r#"{"const": "x"}"#)), object(&kind(r#"{"const": "x"}"#))],
        vec![object(&kind(r#"{"const": "x"}"#)), object(&kind(r#"{"type": "string"}"#))],
        vec![object(&kind(r#"{"const": "x"}"#)), object(a)],
        // Objects that are constants have all their names, declared or not: this one is of both. Nor can they be
        // given a tag that they do not have.
        vec![format!(r#"{{"enum": [{{"a": 1, "b": 2}}], {a}, "required": ["a"]}}"#), object(&format!(r#"{b}, "required": ["b"]"#))],
        vec![format!(r#"{{"enum": [{{"a": 1}}, {{"kind": "x"}}], {}}}"#, kind(r#"{"const": "x"}"#)), object(&kind(r#"{"const": "y"}"#))],
        // It is about objects.
        vec![r#"{"type": "array", "items": {"type": "integer"}}"#.into(), r#"{"type": "array", "items": {"type": "string"}}"#.into()],
        vec![r#"{"type": "string", "maxLength": 5}"#.into(), r#"{"type": "string", "minLength": 3}"#.into()],
    ] {
        let schema = format!(r#"{{"properties": {{"x": {{"oneOf": [{}]}}}}}}"#, branches.join(", "));
        for options in [GrammarOptions::complete(), GrammarOptions::canonical(), CLOSED] {
            assert_eq!(undecided(&schema, &options).as_deref(), Some("#/properties/x"), "{schema}");
        }
    }
    // Where other names may come the options give no form that would tell.
    let open = GrammarOptions { undeclared: Undeclared::Allowed, ..GrammarOptions::canonical() };
    assert_eq!(undecided(PETS, &open).as_deref(), Some("#/properties/pet"));
}

/// What is written for a branch is less than what conforms to it, and only the latter counts for the others.
#[test]
fn an_object_that_is_not_written_for_a_branch_still_conforms_to_it() {
    // The tag of the inner union is always written, but an object without one is a cat all the same. So it
    // is of two branches here.
    let cat = r#"{"properties": {"kind": {"const": "cat"}, "lives": {"type": "integer"}}, "required": ["lives"]}"#;
    let dog = r#"{"properties": {"kind": {"const": "dog"}}, "required": ["kind"]}"#;
    let other = r#"{"properties": {"lives": {"type": "integer"}}, "required": ["lives"], "additionalProperties": false}"#;
    let within = format!(r#"{{"type": "object", "oneOf": [{{"oneOf": [{cat}, {dog}]}}, {other}]}}"#);
    // The outer union stays open here, so all that is in its branches has to be judged as the schema has it:
    // with `url` and `path` it is none of the first, which counts for the second.
    let either = r#"{"type": "object", "oneOf": [{"properties": {"url": {}}, "required": ["url"]}, {"properties": {"path": {}}, "required": ["path"]}]}"#;
    let around = format!(r#"{{"type": "object", "oneOf": [{{"properties": {{"it": {either}}}}}, {{"properties": {{"n": {{}}}}, "required": ["n"]}}]}}"#);
    // Here it is the inner one. So its objects may have a name that they do not declare, and `u` says nothing.
    let inner = r#"{"oneOf": [{"properties": {"a": {}}, "required": ["a"]}, {"properties": {"a": {}, "b": {"type": "integer"}}, "required": ["a"]}]}"#;
    let open = format!(r#"{{"type": "object", "oneOf": [{inner}, {{"properties": {{"u": {{}}}}, "required": ["u"]}}]}}"#);
    for (schema, texts) in [
        (within, vec![(r#"{"lives":1}"#, false), (r#"{"kind":"cat","lives":1}"#, true), (r#"{"kind":"dog"}"#, true), (r#"{"kind":"cat"}"#, false)]),
        (
            around,
            vec![
                (r#"{"it":{"url":1}}"#, true),
                (r#"{"it":{"url":1,"path":2}}"#, false),
                (r#"{"it":{"url":1},"n":3}"#, false),
                (r#"{"it":{"url":1,"path":2},"n":3}"#, true),
            ],
        ),
        (
            open,
            vec![(r#"{"a":1,"b":"x"}"#, true), (r#"{"a":1}"#, false), (r#"{"a":1,"b":"x","u":2}"#, false), (r#"{"a":1,"u":2}"#, true), (r#"{"u":2}"#, true)],
        ),
    ] {
        let parsed: Schema = serde_json::from_str(&schema).unwrap();
        for options in [GrammarOptions::complete(), CLOSED, GrammarOptions { whitespace: Whitespace::Compact, ..GrammarOptions::canonical() }] {
            assert!(undecided(&schema, &options).is_some());
            let grammar = Arc::new(Grammar::json_schema(&schema, &options).unwrap());
            for (text, conforms) in &texts {
                assert_eq!(should_accept(&parsed, text.as_bytes()), Some(*conforms), "{text}");
                assert_eq!(takes(&grammar, text.as_bytes()), *conforms, "{text}");
            }
        }
    }
}

#[test]
fn a_thousand_types_are_told_apart_by_a_tag_that_is_not_required() {
    let list = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
    let kind =
        |i: usize| format!(r##"{{"type": "object", "properties": {{"parts": {{"type": "array", "items": {{"$ref": "#"}}}}, "kind": {{"const": "k{i}"}}}}}}"##);
    let schema = format!(r#"{{"oneOf": [{}]}}"#, list(3000, &kind));
    let grammar = Arc::new(Grammar::json_schema(&schema, &GrammarOptions::canonical()).unwrap());
    assert!(grammar.is_free_of_dead_ends());
    let state = GrammarState::new(&grammar);
    assert!(accepts(&state, br#"{"parts": [{"kind": "k0"}, {"parts": [], "kind": "k2999"}], "kind": "k7"}"#));
    assert!(!accepts(&state, br#"{"parts": [{"parts": []}], "kind": "k7"}"#) && !accepts(&state, br#"{"kind": "k3000"}"#));
}

/// To look for a tag costs something, and mostly for nothing. It must not cost a document its grammar.
#[test]
fn many_unions_of_large_objects_are_not_too_complex() {
    let list = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
    let large = |members: usize, of: &str, required: &str| {
        let members = list(members, &|i| format!(r#""m{i}": {of}"#));
        format!(r#""large": {{"type": "object", "properties": {{{members}}}, "required": [{required}]}}"#)
    };
    // Unions of the large object and a small one each.
    let schema = |definitions: &str, unions: usize, small: &dyn Fn(usize) -> String| {
        let union = |i: usize| format!(r##""p{i}": {{"oneOf": [{{"$ref": "#/definitions/large"}}, {{"type": "object", {}}}]}}"##, small(i));
        format!(r#"{{"definitions": {{{definitions}}}, "type": "object", "properties": {{{}}}}}"#, list(unions, &union))
    };
    // None of the names has to be there, so nothing tells the two apart. There are many members to look at, or
    // each of them may be many things.
    let small = |i: usize| format!(r#""properties": {{"n{i}": {{}}}}"#);
    let many = list(1000, &|i| format!(r#"{{"type": "integer", "minimum": {i}}}"#));
    let of_many = format!(r#"{}, "many": {{"anyOf": [{many}]}}"#, large(100, r##"{"$ref": "#/definitions/many"}"##, ""));
    for open in [schema(&large(1000, r#"{"type": "integer"}"#, ""), 500, &small), schema(&of_many, 50, &small)] {
        for options in [GrammarOptions::complete(), GrammarOptions::canonical(), CLOSED] {
            assert_eq!(undecided(&open, &options).as_deref(), Some("#/properties/p0"));
        }
    }
    // A few of them are told apart, though names are only looked at when there is no tag.
    let named = |i: usize| format!(r#""properties": {{"n{i}": {{}}}}, "required": ["n{i}"]"#);
    told_apart(
        "#/properties/p0",
        &schema(&large(1000, r#"{"type": "integer"}"#, r#""m7""#), 20, &named),
        &[r#"{"p3": {"m7": 1, "m8": 2}, "p19": {"n19": null}}"#],
        &[(r#"{"p3": {"m7": 1, ""#, r#"n3": 1}}"#), (r#"{"p3": {"#, "}}")],
    );
}

/// A random union that Draft 7 leaves open, with the grammar for some options that close objects.
fn open_union(rng: &mut Rng) -> (Schema, GrammarOptions, Arc<Grammar>) {
    loop {
        let schema = with_union(rng);
        let text = schema.to_string();
        let narrow = GrammarOptions { max_depth: 5, ..GrammarOptions::canonical() };
        let options = *rng.pick(&[narrow, GrammarOptions { max_depth: 5, ..CLOSED }, GrammarOptions { order: MemberOrder::Any, ..narrow }]);
        if Grammar::json_schema(&text, &GrammarOptions::complete()).is_ok_and(|grammar| grammar.obstacle().is_some()) {
            if let Ok(grammar) = Grammar::json_schema(&text, &options) {
                return (schema, options, Arc::new(grammar));
            }
        }
    }
}

#[test]
fn whatever_is_taken_for_a_union_conforms_and_what_is_told_apart_can_be_ended() {
    let mut rng = seed(41);
    let (mut told, mut taken, mut walks) = (0, 0, 0);
    let count = 6000 * setting("GRAMMAR_FUZZ", 1);
    for _ in 0..count {
        let (schema, options, grammar) = open_union(&mut rng);
        let start = GrammarState::new(&grammar);
        for round in 0..12 {
            let mut doc = value_of(&mut rng, &schema);
            if round % 3 == 2 {
                mutate(&mut rng, &mut doc);
            }
            let mut text = vec![];
            if options.whitespace == Whitespace::Any {
                write(&mut rng, &doc, &mut text);
            } else {
                write_spaced(&doc, &mut text);
            }
            if accepts(&start, &text) {
                assert_ne!(should_accept(&schema, &text), Some(false), "{}\nfor {schema}", String::from_utf8_lossy(&text));
                taken += 1;
            }
        }
        if !grammar.is_free_of_dead_ends() {
            continue;
        }
        told += 1;
        // Anything that may be written, and then what ends it.
        for _ in 0..3 {
            let (mut state, mut text) = (start.fork(), vec![]);
            for _ in 0..rng.below(50) {
                let next = following(&mut state);
                let telling: Vec<u8> = next.iter().copied().filter(|b| b"\"{}[],:0123456789-.eutfn".contains(b)).collect();
                if next.is_empty() {
                    break;
                }
                text.push(if telling.is_empty() || rng.one_in(4) { *rng.pick(&next) } else { *rng.pick(&telling) });
                assert!(state.advance(&text[text.len() - 1..]));
            }
            let text = Finisher::new(&schema, &mut state, text, b"").finish();
            let text = text.unwrap_or_else(|text| panic!("stuck after {}\nfor {schema}", String::from_utf8_lossy(&text)));
            assert_ne!(should_accept(&schema, &text), Some(false), "{}\nfor {schema}", String::from_utf8_lossy(&text));
            walks += 1;
        }
    }
    println!("{told} of {count} unions told apart, {taken} texts taken, {walks} written");
    assert!(told > count / 15 && taken > count, "{told} of {count} unions told apart, {taken} texts taken, {walks} written");
}

/// The names that an object of a schema is known to have, or that it may have.
fn names(schema: &Schema) -> Vec<String> {
    let declared = schema.get("properties").and_then(Schema::as_object).into_iter().flat_map(|p| p.keys().cloned());
    let required = schema.get("required").and_then(Schema::as_array).into_iter().flatten().map(|n| n.as_str().unwrap().to_owned());
    declared.chain(required).collect()
}

/// The constant that a member is by all that the schemas say of it, if it can only be one.
fn constant_of(schemas: [&Schema; 2], name: &str) -> Option<Doc> {
    let of = |s: &&Schema| s.get("properties").and_then(|p| p.get(name)).or(s.get("additionalProperties")).cloned();
    let says: Vec<Schema> = schemas.iter().filter_map(of).collect();
    let constants = |s: &Schema| s.get("const").map(|c| vec![c.clone()]).or(s.get("enum").and_then(Schema::as_array).cloned());
    let constants = says.iter().find_map(constants)?.iter().map(Doc::from_schema).collect::<Vec<_>>();
    let mut left = constants.into_iter().filter(|c| says.iter().all(|s| Validator::new(s).judge(s, c) == Some(true)));
    left.next().filter(|_| left.next().is_none())
}

/// The form costs a model nothing that it could say: an object that conforms can be written if it has all
/// its constants, and no names that its branch does not have.
#[test]
fn whatever_a_branch_can_say_can_be_written() {
    let mut rng = seed(43);
    let (mut told, mut written) = (0, 0);
    let count = 20_000 * setting("GRAMMAR_FUZZ", 1);
    for _ in 0..count {
        let schema = union(&mut rng, 0);
        let Some(branches) = schema.get("oneOf").and_then(Schema::as_array) else { continue };
        let grammar = |options: &GrammarOptions| Grammar::json_schema(&schema.to_string(), options).ok();
        if grammar(&GrammarOptions::complete()).is_none_or(|grammar| grammar.is_free_of_dead_ends()) {
            continue;
        }
        let Some(grammar) = grammar(&CLOSED).filter(Grammar::is_free_of_dead_ends) else { continue };
        told += 1;
        let start = GrammarState::new(&Arc::new(grammar));
        for branch in branches {
            let own = [names(branch), names(&schema)].concat();
            for _ in 0..6 {
                let Doc::Object(mut members) = value(&mut rng, &schema, branch, 4) else { continue };
                // What stands around the choice speaks of the same object.
                if let Some(around) = schema.get("properties") {
                    if let Doc::Object(around) = value(&mut rng, &schema, &json!({"type": "object", "properties": around}), 4) {
                        members.extend(around);
                    }
                }
                let mut seen = vec![];
                members.retain(|(name, _)| {
                    own.contains(name) && !seen.contains(name) && {
                        seen.push(name.clone());
                        true
                    }
                });
                for (name, constant) in own.iter().filter_map(|name| Some((name, constant_of([branch, &schema], name)?))) {
                    members.retain(|(other, _)| other != name);
                    members.push((name.clone(), constant));
                }
                let (doc, mut text) = (Doc::Object(members), vec![]);
                write(&mut rng, &doc, &mut text);
                // Without a name that it had it may be of another branch now, and lack the constants of that.
                if Validator::new(&schema).judge(branch, &doc) == Some(true) && should_accept(&schema, &text) == Some(true) {
                    assert!(accepts(&start, &text), "{}\nfor {schema}", String::from_utf8_lossy(&text));
                    written += 1;
                }
            }
        }
    }
    println!("{told} of {count} unions told apart, {written} objects written");
    assert!(told > count / 25 && written > count / 4, "{told} of {count} unions told apart, {written} objects written");
}

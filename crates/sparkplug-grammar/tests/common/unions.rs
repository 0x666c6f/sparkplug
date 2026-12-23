//! Random unions of objects: with tags and without, with names of their own and shared ones, closed, open,
//! and open to some. Many are such that a value may conform to two of the branches.
#![allow(dead_code)]

use super::common::*;
use serde_json::{json, Map, Value as Schema};

const NAMES: [&str; 6] = ["kind", "a", "ab", "b", "é", "n\""];
const TAGS: [&str; 5] = ["cat", "catfish", "dog", "ü", "1"];

/// What a member may be, in few words, so that two branches often mean the same by a name.
fn member(rng: &mut Rng) -> Schema {
    match rng.below(9) {
        0 => json!({}),
        1 | 2 => json!({"type": "integer"}),
        3 => json!({"type": "number", "minimum": 1}),
        4 => json!({"type": "string", "maxLength": 3}),
        5 => json!({"type": ["string", "null"]}),
        6 => json!({"const": rng.pick(&TAGS)}),
        7 => json!({"enum": [1, rng.pick(&TAGS), null]}),
        _ => json!({"type": "array", "items": {"type": "integer"}, "maxItems": 2}),
    }
}

/// One branch. `tag`: the constant of `kind` that is its own, if the union has them. `depth`: of the unions
/// that its members may be.
fn object(rng: &mut Rng, tag: Option<&str>, depth: usize) -> Schema {
    let mut properties = Map::new();
    for _ in 0..rng.below(4) {
        let member = if depth > 0 && rng.one_in(8) { union(rng, depth - 1) } else { member(rng) };
        properties.insert(rng.pick(&NAMES).to_string(), member);
    }
    if let Some(tag) = tag.filter(|_| !rng.one_in(12)) {
        // Now and then it is shared, or one of two.
        let kind = match rng.below(12) {
            0 => json!({"const": TAGS[0]}),
            1 => json!({"enum": [tag, rng.pick(&TAGS)]}),
            2 => json!({"type": "string", "enum": [tag]}),
            _ => json!({"const": tag, "default": tag}),
        };
        properties.insert("kind".into(), kind);
    }
    let mut required: Vec<&str> = properties.keys().map(String::as_str).filter(|name| rng.one_in(if *name == "kind" { 4 } else { 2 })).collect();
    if rng.one_in(8) {
        required.push(rng.pick::<&str>(&NAMES));
    }
    required.sort_unstable();
    required.dedup();
    let mut s = json!({"properties": properties, "required": required});
    if !rng.one_in(4) {
        s["type"] = json!("object");
    }
    match rng.below(10) {
        0 | 1 => s["additionalProperties"] = json!(false),
        2 => s["additionalProperties"] = json!(true),
        3 => s["additionalProperties"] = member(rng),
        _ => {}
    }
    s
}

/// A `oneOf`, or seldom an `anyOf`, whose branches are mostly objects, with something around it or not.
pub fn union(rng: &mut Rng, depth: usize) -> Schema {
    let tagged = rng.one_in(2);
    let mut tags = TAGS;
    rng.shuffle(&mut tags);
    let branch = |rng: &mut Rng, tag: &str| match rng.below(14) {
        0 if depth > 0 => union(rng, depth - 1),
        1 => {
            let properties = if rng.one_in(2) { json!({"a": {}}) } else { json!({"kind": {"const": tag}}) };
            let required = if rng.one_in(3) { json!(["a"]) } else { json!([]) };
            json!({"enum": [{"kind": tag}, {"a": 1, "b": 2}, {*rng.pick(&NAMES): 1}], "properties": properties, "required": required})
        }
        2 => json!({"type": "null"}),
        3 => json!({"required": [rng.pick::<&str>(&NAMES)]}),
        _ => object(rng, tagged.then_some(tag), depth),
    };
    let branches: Vec<Schema> = tags[..2 + rng.below(3)].iter().map(|tag| branch(rng, tag)).collect();
    let mut s = json!({if depth == 0 && rng.one_in(3) { "anyOf" } else { "oneOf" }: branches});
    if rng.one_in(3) {
        if let Schema::Object(around) = object(rng, None, 0) {
            around.into_iter().for_each(|(keyword, value)| s[keyword] = value);
        }
    }
    s
}

/// A document with a union: at the root, or in a member, an item or a definition.
pub fn with_union(rng: &mut Rng) -> Schema {
    let union = union(rng, 2);
    match rng.below(5) {
        0 => json!({"type": "object", "properties": {"pet": union, "a": member(rng)}, "required": ["pet"], "additionalProperties": false}),
        1 => json!({"type": "array", "items": union, "minItems": 1, "maxItems": 2}),
        2 => json!({"properties": {"a": {"$ref": "#/definitions/u"}, "b": {"$ref": "#/definitions/u"}}, "definitions": {"u": union}}),
        _ => union,
    }
}

/// A value for it. Now and then it has members of two branches.
pub fn value_of(rng: &mut Rng, schema: &Schema) -> Doc {
    let mut doc = value(rng, schema, schema, 6);
    if rng.one_in(4) {
        if let (Doc::Object(members), Doc::Object(others)) = (&mut doc, value(rng, schema, schema, 6)) {
            let others: Vec<_> = others.into_iter().filter(|(name, _)| members.iter().all(|(other, _)| other != name)).collect();
            members.extend(others);
        }
    }
    doc
}

/// The text that `json.dumps` writes.
pub fn write_spaced(doc: &Doc, out: &mut Vec<u8>) {
    let text = |s: &str| serde_json::to_vec(s).unwrap();
    let mut before = &b""[..];
    match doc {
        Doc::Null => out.extend(b"null"),
        Doc::Bool(b) => out.extend(b.to_string().bytes()),
        Doc::Number(n) => out.extend(n.bytes()),
        Doc::String(s) => out.extend(text(s)),
        Doc::Array(items) => {
            out.push(b'[');
            for item in items {
                out.extend(std::mem::replace(&mut before, b", "));
                write_spaced(item, out);
            }
            out.push(b']');
        }
        Doc::Object(members) => {
            out.push(b'{');
            for (name, value) in members {
                out.extend(std::mem::replace(&mut before, b", "));
                out.extend(text(name));
                out.extend(b": ");
                write_spaced(value, out);
            }
            out.push(b'}');
        }
    }
}

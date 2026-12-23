//! Unions of more types than other generators make. How a level of the automaton is written depends on how
//! many types an open container may still be, and on how often what they expect of a member changes from one
//! to the next.
#![allow(dead_code)]

use super::common::*;
use serde_json::{json, Map, Value as Schema};

/// A document with a union of up to 48 types, whose members and items are of a few definitions by turns.
pub fn wide(rng: &mut Rng) -> Schema {
    let n = 2 + rng.below(5);
    let definitions: Map<String, Schema> = (0..n).map(|i| (format!("d{i}"), schema(rng, 2, n))).collect();
    let mut names = WORDS;
    rng.shuffle(&mut names);
    let names = &names[..1 + rng.below(3)];
    let types: Vec<Schema> = (0..9 + rng.below(40)).map(|_| one(rng, names, n)).collect();
    let mut root = json!({if rng.one_in(5) { "oneOf" } else { "anyOf" }: types});
    root = match rng.below(4) {
        0 => json!({"type": "array", "items": root, "maxItems": 3}),
        1 => json!({"type": "object", "properties": {names[0]: root}, "required": [names[0]]}),
        _ => root,
    };
    root["definitions"] = definitions.into();
    root
}

fn one(rng: &mut Rng, names: &[&str], definitions: usize) -> Schema {
    let some = |rng: &mut Rng| json!({"$ref": format!("#/definitions/d{}", rng.below(definitions))});
    if rng.one_in(4) {
        let mut s = json!({"type": "array", "minItems": rng.below(3)});
        if rng.one_in(2) {
            s["prefixItems"] = json!([some(rng), some(rng)]);
        }
        if !rng.one_in(4) {
            s["items"] = if rng.one_in(6) { json!(false) } else { some(rng) };
        }
        return s;
    }
    let mut properties = Map::new();
    for name in names {
        if !rng.one_in(8) {
            properties.insert(name.to_string(), some(rng));
        }
    }
    let required: Vec<&str> = names.iter().copied().filter(|_| rng.one_in(2)).collect();
    let mut s = json!({"type": "object", "properties": properties, "required": required});
    match rng.below(4) {
        0 | 1 => s["additionalProperties"] = json!(false),
        2 => s["additionalProperties"] = some(rng),
        _ => {}
    }
    s
}

//! Unions of more types than other generators make. How a level of the automaton is written depends on how
//! many types an open container may still be, and on how often what they expect of a member changes from one
//! to the next.
#![allow(dead_code)]

use super::common::*;
use serde_json::{json, Map, Value as Schema};

/// A document with a union of up to 48 types. Their members and items are of a few definitions by turns, or each
/// type has names and constants of its own.
pub fn wide(rng: &mut Rng) -> Schema {
    let n = 2 + rng.below(5);
    let definitions: Map<String, Schema> = (0..n).map(|i| (format!("d{i}"), schema(rng, 2, n))).collect();
    let mut names = WORDS;
    rng.shuffle(&mut names);
    let names = &names[..1 + rng.below(3)];
    let own = rng.one_in(3);
    let types: Vec<Schema> = (0..9 + rng.below(40)).map(|_| if own { of_its_own(rng, names[0]) } else { one(rng, names, n) }).collect();
    let mut root = json!({if rng.one_in(5) { "oneOf" } else { "anyOf" }: types});
    root = match rng.below(4) {
        0 => json!({"type": "array", "items": root, "maxItems": 3}),
        1 => json!({"type": "object", "properties": {names[0]: root}, "required": [names[0]]}),
        _ => root,
    };
    root["definitions"] = definitions.into();
    root
}

/// An object with a member that all types have and others that few have, for which it knows a few strings.
fn of_its_own(rng: &mut Rng, common: &str) -> Schema {
    if rng.one_in(10) {
        // Judged by what the schema says, and by no narrower option as the others are.
        return json!({"oneOf": [of_its_own(rng, common), of_its_own(rng, common)]});
    }
    // Often one word goes on where another ends.
    let word = |rng: &mut Rng| match rng.below(3) {
        0 => rng.pick(&WORDS).to_string(),
        1 => format!("{}{}", rng.pick(&WORDS), rng.below(50)),
        _ => format!("{}{}", rng.pick(&WORDS), rng.pick(&WORDS)),
    };
    let strings = |rng: &mut Rng| {
        let known: Vec<String> = (0..1 + rng.below(4)).map(|_| word(rng)).collect();
        match rng.below(12) {
            0 => json!({"type": "string", "maxLength": rng.below(4)}),
            1 => json!({"anyOf": [{"enum": known}, {"type": "string", "maxLength": rng.below(4)}]}),
            2 => json!({"oneOf": [{"enum": known}, {"type": "string", "maxLength": rng.below(4)}]}),
            3 => json!({"enum": [known[0], 1, null, 12.5]}),
            _ => json!({"enum": known}),
        }
    };
    let mut properties: Map<String, Schema> = (0..rng.below(4)).map(|_| (word(rng), strings(rng))).collect();
    if !rng.one_in(6) {
        properties.insert(common.into(), strings(rng));
    }
    let required: Vec<&String> = properties.keys().filter(|_| rng.one_in(3)).collect();
    let mut s = json!({"type": "object", "properties": properties, "required": required});
    if !rng.one_in(12) {
        s["additionalProperties"] = json!(false);
    }
    s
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

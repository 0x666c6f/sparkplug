//! Words that Draft 7 does not have, or that few schemas of it do, written into a random schema: what
//! Pydantic and Zod write for a tuple, for a record, for a union that has tags, and for nothing at all.
#![allow(dead_code)]

use super::common::*;
use serde_json::{json, Map, Value as Schema};

/// The document with some of these words. What conforms to it conforms to `document` as well, but for the
/// items that a `prefixItems` takes out of `items`.
pub fn later(rng: &mut Rng, document: &Schema) -> Schema {
    let mut later = within(rng, document);
    if let Schema::Object(root) = &mut later {
        let definitions = root.entry("definitions").or_insert(json!({}));
        definitions["names"] = json!({"title": "Names", "type": "string", "enum": words(rng, 12)});
        definitions["none"] = json!({"not": {}});
    }
    later
}

fn words(rng: &mut Rng, most: usize) -> Vec<&'static str> {
    (0..rng.below(most + 1)).map(|_| *rng.pick(&WORDS)).collect()
}

fn within(rng: &mut Rng, document: &Schema) -> Schema {
    let Schema::Object(members) = document else { return document.clone() };
    let mut s = Map::new();
    for (keyword, value) in members {
        let value = match (keyword.as_str(), value) {
            ("properties" | "definitions", Schema::Object(all)) => all.iter().map(|(name, s)| (name.clone(), within(rng, s))).collect(),
            ("items" | "anyOf" | "allOf" | "oneOf", Schema::Array(all)) => all.iter().map(|s| within(rng, s)).collect(),
            ("items" | "additionalItems" | "additionalProperties", s) => within(rng, s),
            _ => value.clone(),
        };
        s.insert(keyword.clone(), value);
    }
    match s.get("items") {
        Some(Schema::Array(_)) if !rng.one_in(4) => {
            let (first, others) = (s.remove("items"), s.remove("additionalItems"));
            s.extend(first.map(|first| ("prefixItems".into(), first)));
            let others_are = if rng.one_in(3) { "additionalItems" } else { "items" };
            s.extend(others.map(|others| (others_are.into(), others)));
        }
        Some(Schema::Object(_)) if rng.one_in(3) => {
            let first = (0..rng.below(3)).map(|_| schema(rng, 0, 0)).collect();
            s.insert("prefixItems".into(), first);
        }
        _ => {}
    }
    if s.get("type") == Some(&json!("object")) && rng.one_in(2) || s.contains_key("properties") && rng.one_in(3) {
        let names = names(rng, &s);
        s.insert("propertyNames".into(), names);
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(Schema::Array(branches)) = s.get_mut(union) {
            if rng.one_in(3) {
                branches.insert(0, if rng.one_in(2) { json!({"not": {}}) } else { json!({"$ref": "#/definitions/none"}) });
            }
            if rng.one_in(3) {
                s.insert("discriminator".into(), json!({"propertyName": "name", "mapping": {}}));
            }
        }
    }
    match rng.below(60) {
        0 => drop(s.insert("not".into(), json!(true))),
        1..=5 => drop(s.insert("not".into(), json!(false))),
        _ => {}
    }
    Schema::Object(s)
}

/// What the names of an object may be: any, any but the empty one, or those of a list, however that is
/// written. Most lists have the names that the object declares.
fn names(rng: &mut Rng, object: &Map<String, Schema>) -> Schema {
    let declared = object.get("properties").and_then(Schema::as_object).into_iter().flat_map(|all| all.keys().map(String::as_str));
    let required = object.get("required").and_then(Schema::as_array).into_iter().flatten().filter_map(Schema::as_str);
    let mut list: Vec<&str> = declared.chain(required).filter(|_| !rng.one_in(8)).collect();
    list.extend(words(rng, 6));
    rng.shuffle(&mut list);
    let middle = list.len() / 2;
    match rng.below(14) {
        0 => json!({"type": "string"}),
        1 => json!({"type": "string", "minLength": rng.below(2)}),
        2 => rng.pick(&[json!({}), json!(true), json!({"anyOf": [{"const": "a"}, {"type": "string"}]}), json!({"$ref": "#"})]).clone(),
        10 => json!({"anyOf": [{"type": "string", "minLength": rng.below(3)}, {"const": rng.pick(&WORDS)}, {"maxLength": rng.below(2)}]}),
        3 => rng.pick(&[json!(false), json!({"type": "integer"}), json!({"$ref": "#/definitions/none"})]).clone(),
        4 => json!({"$ref": "#/definitions/names"}),
        5 => json!({"enum": list, "maxLength": 3}),
        6 => json!({"anyOf": [{"enum": list[..middle]}, {"enum": list[middle..]}]}),
        7 => json!({"oneOf": list.iter().map(|name| json!({"const": name})).chain([json!({"const": 1})]).collect::<Vec<_>>()}),
        8 => json!({"allOf": [{"minLength": 1}, {"enum": list}]}),
        9 => json!({"enum": list.iter().map(|name| json!(name)).chain([json!(null), json!({"a": "b"})]).collect::<Vec<_>>()}),
        _ => json!({"type": "string", "enum": list}),
    }
}

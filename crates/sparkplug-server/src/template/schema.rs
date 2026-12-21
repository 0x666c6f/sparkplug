//! Is this JSON value a JSON Schema of Draft 7?
//!
//! `mistral_common` refuses a tool whose `parameters`, and a `json_schema` response format whose
//! schema, fail `jsonschema.Draft7Validator.check_schema`. That call validates the value against
//! the Draft 7 meta-schema; this module transcribes the meta-schema
//! (`http://json-schema.org/draft-07/schema#`) keyword by keyword.
//!
//! Not checked: the `format` assertions of the meta-schema (`regex` for `pattern` and the keys of
//! `patternProperties`, `uri` and `uri-reference` for `$schema`, `$id` and `$ref`). The reference
//! checks them with Python's `re` module and with optional URI packages, so a schema whose only
//! fault is a pattern that Python's regex compiler refuses passes here.
use super::pyjson::Value;

/// `Draft7Validator.check_schema(value)` succeeds (formats aside).
pub fn is_draft7_schema(value: &Value) -> bool {
    match value {
        Value::Bool(_) => true,
        Value::Object(members) => members.iter().all(|(keyword, v)| keyword_ok(keyword, v)),
        _ => false,
    }
}

fn keyword_ok(keyword: &str, v: &Value) -> bool {
    match keyword {
        "$id" | "$schema" | "$ref" | "$comment" | "title" | "description" | "pattern" | "format" | "contentMediaType" | "contentEncoding" => {
            matches!(v, Value::Str(_))
        }
        "readOnly" | "uniqueItems" => matches!(v, Value::Bool(_)),
        "examples" | "enum" => matches!(v, Value::Array(_)),
        "multipleOf" => number(v).is_some_and(|n| n > 0.0),
        "maximum" | "exclusiveMaximum" | "minimum" | "exclusiveMinimum" => number(v).is_some(),
        "maxLength" | "minLength" | "maxItems" | "minItems" | "maxProperties" | "minProperties" => non_negative_integer(v),
        "additionalItems" | "contains" | "additionalProperties" | "propertyNames" | "if" | "then" | "else" | "not" => is_draft7_schema(v),
        "items" => is_draft7_schema(v) || schema_array(v),
        "allOf" | "anyOf" | "oneOf" => schema_array(v),
        "required" => string_array(v),
        "definitions" | "properties" | "patternProperties" => matches!(v, Value::Object(m) if m.iter().all(|(_, s)| is_draft7_schema(s))),
        "dependencies" => matches!(v, Value::Object(m) if m.iter().all(|(_, d)| is_draft7_schema(d) || string_array(d))),
        "type" => simple_type(v) || matches!(v, Value::Array(names) if !names.is_empty() && names.iter().all(simple_type) && unique(names)),
        // `default` and `const` take any value; unknown keywords are allowed.
        _ => true,
    }
}

/// JSON Schema's `number`: an integer or a float, never a boolean. NaN compares false with everything.
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(digits) => Some(digits.parse().unwrap_or(if digits.starts_with('-') { f64::NEG_INFINITY } else { f64::INFINITY })),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

/// `{"type": "integer", "minimum": 0}`: Draft 4 and later count a float without fraction as an integer.
fn non_negative_integer(v: &Value) -> bool {
    match v {
        Value::Int(digits) => !digits.starts_with('-'),
        Value::Float(f) => f.is_finite() && f.fract() == 0.0 && *f >= 0.0,
        _ => false,
    }
}

/// `{"type": "array", "minItems": 1, "items": {"$ref": "#"}}`.
fn schema_array(v: &Value) -> bool {
    matches!(v, Value::Array(items) if !items.is_empty() && items.iter().all(is_draft7_schema))
}

/// `{"type": "array", "items": {"type": "string"}, "uniqueItems": true}`.
fn string_array(v: &Value) -> bool {
    matches!(v, Value::Array(items) if items.iter().all(|i| matches!(i, Value::Str(_))) && unique(items))
}

fn simple_type(v: &Value) -> bool {
    matches!(v.as_str(), Some("array" | "boolean" | "integer" | "null" | "number" | "object" | "string"))
}

/// Uniqueness of a list of strings (the only lists the meta-schema requires to be unique).
fn unique(items: &[Value]) -> bool {
    let mut seen = std::collections::HashSet::new();
    items.iter().all(|i| seen.insert(i.as_str()))
}

#[cfg(test)]
mod tests {
    use super::super::pyjson::parse;
    use super::*;

    fn ok(text: &str) -> bool {
        is_draft7_schema(&parse(text).unwrap())
    }

    #[test]
    fn ordinary_tool_schemas_pass() {
        assert!(ok("{}"));
        assert!(ok(
            r#"{"type": "object", "properties": {"city": {"type": "string", "description": "x"}, "n": {"type": ["integer", "null"], "minimum": 0, "default": null}}, "required": ["city"], "additionalProperties": false}"#
        ));
        assert!(ok(r#"{"type": "array", "items": [{"type": "number"}, true], "minItems": 1.0, "uniqueItems": true}"#));
        assert!(ok(r#"{"anyOf": [{"type": "object"}, {"type": "array"}], "enum": [], "const": null, "x-vendor": 12}"#));
        assert!(ok(r#"{"dependencies": {"a": ["b"], "c": {"type": "string"}}, "if": true, "then": {}, "else": false}"#));
    }

    #[test]
    fn what_the_meta_schema_forbids_fails() {
        for bad in [
            r#"{"type": 12}"#,
            r#"{"type": "nope"}"#,
            r#"{"type": []}"#,
            r#"{"type": ["string", "string"]}"#,
            r#"{"properties": []}"#,
            r#"{"properties": {"a": 1}}"#,
            r#"{"required": "a"}"#,
            r#"{"required": ["a", "a"]}"#,
            r#"{"required": [1]}"#,
            r#"{"items": []}"#,
            r#"{"allOf": []}"#,
            r#"{"anyOf": {}}"#,
            r#"{"minLength": -1}"#,
            r#"{"maxItems": 1.5}"#,
            r#"{"multipleOf": 0}"#,
            r#"{"maximum": "1"}"#,
            r#"{"minimum": true}"#,
            r#"{"enum": "a"}"#,
            r#"{"description": 1}"#,
            r#"{"uniqueItems": 1}"#,
            r#"{"additionalProperties": "no"}"#,
            r#"{"properties": {"a": {"type": "object", "properties": {"b": {"type": 3}}}}}"#,
            r#"{"definitions": {"a": []}}"#,
            r#"{"dependencies": {"a": [1]}}"#,
        ] {
            assert!(!ok(bad), "{bad} must fail");
        }
        assert!(!is_draft7_schema(&parse("[]").unwrap()));
    }
}

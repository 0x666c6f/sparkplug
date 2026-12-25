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
use std::fmt;

/// The first thing in a value that keeps it from being a schema, and the schema that has it.
#[derive(Debug, PartialEq, Eq)]
pub struct Fault {
    what: String,
    /// The JSON pointer of the schema, without the `#`.
    at: String,
}

impl Fault {
    fn within(self, part: &str) -> Fault {
        Fault { at: format!("/{}{}", part.replace('~', "~0").replace('/', "~1"), self.at), ..self }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at #{})", self.what, self.at)
    }
}

/// `Draft7Validator.check_schema(value)` (formats aside).
pub fn check(value: &Value) -> Result<(), Fault> {
    match value {
        Value::Bool(_) => Ok(()),
        Value::Object(members) => members.iter().try_for_each(|(keyword, v)| check_keyword(keyword, v)),
        _ => Err(Fault { what: "a schema must be an object, true or false".into(), at: String::new() }),
    }
}

fn check_keyword(keyword: &str, v: &Value) -> Result<(), Fault> {
    let below = |name: &str, schema: &Value| check(schema).map_err(|fault| fault.within(name).within(keyword));
    let (fits, wanted) = match (keyword, v) {
        ("additionalItems" | "contains" | "additionalProperties" | "propertyNames" | "if" | "then" | "else" | "not", _) => {
            return check(v).map_err(|fault| fault.within(keyword))
        }
        ("items" | "allOf" | "anyOf" | "oneOf", Value::Array(schemas)) if !schemas.is_empty() => {
            return schemas.iter().enumerate().try_for_each(|(i, schema)| below(&i.to_string(), schema))
        }
        ("items", Value::Bool(_) | Value::Object(_)) => return check(v).map_err(|fault| fault.within(keyword)),
        ("items", _) => (false, "a schema or a non-empty array of schemas"),
        ("allOf" | "anyOf" | "oneOf", _) => (false, "a non-empty array of schemas"),
        ("definitions" | "properties" | "patternProperties", Value::Object(schemas)) => {
            return schemas.iter().try_for_each(|(name, schema)| below(name, schema))
        }
        ("dependencies", Value::Object(all)) => return all.iter().filter(|(_, d)| !string_array(d)).try_for_each(|(name, schema)| below(name, schema)),
        ("definitions" | "properties" | "patternProperties" | "dependencies", _) => (false, "an object of schemas"),
        ("$id" | "$schema" | "$ref" | "$comment" | "title" | "description", _) => (matches!(v, Value::Str(_)), "a string"),
        ("pattern" | "format" | "contentMediaType" | "contentEncoding", _) => (matches!(v, Value::Str(_)), "a string"),
        ("readOnly" | "uniqueItems", _) => (matches!(v, Value::Bool(_)), "true or false"),
        ("examples" | "enum", _) => (matches!(v, Value::Array(_)), "an array"),
        ("multipleOf", _) => (number(v).is_some_and(|n| n > 0.0), "a number greater than 0"),
        ("maximum" | "exclusiveMaximum" | "minimum" | "exclusiveMinimum", _) => (number(v).is_some(), "a number"),
        ("maxLength" | "minLength" | "maxItems" | "minItems" | "maxProperties" | "minProperties", _) => {
            (non_negative_integer(v), "an integer that is not negative")
        }
        ("required", _) => (string_array(v), "an array of names, each once"),
        ("type", Value::Array(names)) => (!names.is_empty() && names.iter().all(simple_type) && unique(names), "types, each once"),
        ("type", _) => (simple_type(v), "a type of JSON"),
        // `default` and `const` take any value; unknown keywords are allowed.
        _ => (true, ""),
    };
    if fits {
        return Ok(());
    }
    Err(Fault { what: format!("`{keyword}` must be {wanted}"), at: String::new() })
}

/// JSON Schema's `number`: an integer or a float, never a boolean. NaN compares false with everything.
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(digits) => Some(digits.parse().unwrap_or(if digits.starts_with('-') { f64::NEG_INFINITY } else { f64::INFINITY })),
        Value::Float(f) | Value::Decimal(f, _) => Some(*f),
        _ => None,
    }
}

/// `{"type": "integer", "minimum": 0}`: Draft 4 and later count a float without fraction as an integer.
fn non_negative_integer(v: &Value) -> bool {
    match v {
        Value::Int(digits) => !digits.starts_with('-'),
        Value::Float(f) | Value::Decimal(f, _) => f.is_finite() && f.fract() == 0.0 && *f >= 0.0,
        _ => false,
    }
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
        check(&parse(text).unwrap()).is_ok()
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
        assert!(!ok("[]"));
    }

    #[test]
    fn a_fault_says_what_is_wrong_and_where() {
        for (schema, says) in [
            ("[]", "a schema must be an object, true or false (at #)"),
            (r#"{"required": ["a", "a"]}"#, "`required` must be an array of names, each once (at #)"),
            (r#"{"properties": {"a/b": {"minLength": "5"}}}"#, "`minLength` must be an integer that is not negative (at #/properties/a~1b)"),
            (r#"{"type": "object", "anyOf": [{}, {"items": {"type": "text"}}]}"#, "`type` must be a type of JSON (at #/anyOf/1/items)"),
            (r#"{"additionalProperties": {"properties": {"a": 1}}}"#, "a schema must be an object, true or false (at #/additionalProperties/properties/a)"),
            (r#"{"dependencies": {"a": ["b", 1]}}"#, "a schema must be an object, true or false (at #/dependencies/a)"),
            (r#"{"items": []}"#, "`items` must be a schema or a non-empty array of schemas (at #)"),
        ] {
            assert_eq!(check(&parse(schema).unwrap()).map_err(|fault| fault.to_string()), Err(says.to_owned()), "{schema}");
        }
    }
}

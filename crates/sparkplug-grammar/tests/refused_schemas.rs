//! Schemas that have no grammar, and what is said about them; and schemas that were made to take
//! all the time or memory there is.
mod common;

use common::*;
use sparkplug_grammar::*;
use std::sync::Arc;

fn compile(schema: &str) -> Result<Grammar, SchemaError> {
    Grammar::json_schema(schema, &GrammarOptions::complete())
}

fn refusal(schema: &str) -> String {
    match compile(schema) {
        Ok(_) => panic!("compiled: {schema}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_refusal_says_what_and_where() {
    for (schema, message) in [
        ("", "the schema is not JSON: no value at byte 0"),
        (r#"{"type": "string""#, "the schema is not JSON: no comma or brace after a member at byte 17"),
        (r#"{"type": "string"} x"#, "the schema is not JSON: text after the value at byte 19"),
        ("3", "`schema` must be an object or a boolean (at #)"),
        (r#"{"items": {"properties": {"a/b~": 3}}}"#, "`schema` must be an object or a boolean (at #/items/properties/a~1b~0)"),
        (r#"{"type": "text"}"#, "`type` must be a type of JSON Schema (at #)"),
        (r#"{"properties": {"a": {"minLength": -1}}}"#, "`minLength` must be a non-negative integer (at #/properties/a)"),
        (r#"{"anyOf": [{}, {"maxItems": 0.5}]}"#, "`maxItems` must be a non-negative integer (at #/anyOf/1)"),
        (r#"{"items": [{}, {"minimum": "1"}]}"#, "`minimum` must be a number (at #/items/1)"),
        (r#"{"additionalProperties": {"required": [1]}}"#, "`required` must be an array of names (at #/additionalProperties)"),
        (r#"{"additionalProperties": {"oneOf": []}}"#, "`oneOf` must be a non-empty array of schemas (at #/additionalProperties)"),
        (r#"{"type": "string", "pattern": "^a"}"#, "`pattern` is not supported in a constrained output (at #)"),
        (r#"{"properties": {"n": {"multipleOf": 5}}}"#, "`multipleOf` is not supported in a constrained output (at #/properties/n)"),
        (r##"{"$ref": "#/$defs/a", "$defs": {"a": {"items": {"not": {"const": 1}}}}}"##, "`not` is not supported in a constrained output (at #/$defs/a/items)"),
        // Only a list of names can be enforced, and what allows any.
        (r#"{"items": {"propertyNames": {"maxLength": 3}}}"#, "`propertyNames` is not supported in a constrained output (at #/items)"),
        (r#"{"items": {"propertyNames": {"pattern": "^a"}}}"#, "`pattern` is not supported in a constrained output (at #/items/propertyNames)"),
        (r#"{"items": {"prefixItems": {}}}"#, "`prefixItems` must be an array of schemas (at #/items)"),
        (r#"{"items": {"items": [{}], "prefixItems": [{}]}}"#, "`items` must be a schema next to `prefixItems` (at #/items)"),
        (r#"{"uniqueItems": true}"#, "`uniqueItems` is not supported in a constrained output (at #)"),
        (r##"{"items": {"$ref": "#/$defs/b"}, "$defs": {"a": 1}}"##, r##"`$ref` to "#/$defs/b" is not a place in this schema (at #/items)"##),
        (r#"{"$ref": "https://example.com/x.json"}"#, r#"`$ref` to "https://example.com/x.json" is not a place in this schema (at #)"#),
        (r##"{"properties": {"a": {"$ref": "#/properties/a"}}}"##, "the schema refers to itself for the same value (at #/properties/a)"),
        (r##"{"anyOf": [{"type": "null"}, {"$ref": "#"}]}"##, "the schema refers to itself for the same value (at #)"),
        (r##"{"propertyNames": {"allOf": [{"$ref": "#/propertyNames"}]}}"##, "the schema refers to itself for the same value (at #/propertyNames)"),
        ("false", "no JSON value conforms to the schema (at #)"),
    ] {
        assert_eq!(refusal(schema), message, "{schema}");
    }
}

/// Schemas around `within`, and where it stands in each.
fn everywhere(within: &str) -> Vec<(String, &'static str)> {
    [
        ("@", "#"),
        (r#"{"properties": {"a/b": @}}"#, "#/properties/a~1b"),
        (r#"{"type": "object", "properties": {"a": {}, "b": @}, "required": ["a"]}"#, "#/properties/b"),
        (r#"{"additionalProperties": @}"#, "#/additionalProperties"),
        (r#"{"items": @}"#, "#/items"),
        (r#"{"items": [{}, @]}"#, "#/items/1"),
        (r#"{"items": [], "additionalItems": @}"#, "#/additionalItems"),
        (r#"{"prefixItems": [{}, @], "items": false}"#, "#/prefixItems/1"),
        (r#"{"prefixItems": [{}], "items": @}"#, "#/items"),
        (r#"{"allOf": [{}, @]}"#, "#/allOf/1"),
        (r#"{"anyOf": [{"type": "null"}, @]}"#, "#/anyOf/1"),
        (r#"{"oneOf": [@, {"type": "null"}]}"#, "#/oneOf/0"),
        (r##"{"$ref": "#/$defs/x", "$defs": {"x": @}}"##, "#/$defs/x"),
        (r##"{"items": {"$ref": "#/definitions/x"}, "definitions": {"x": {"allOf": [@]}}}"##, "#/definitions/x/allOf/0"),
        (r#"{"type": "object", "properties": {"in": {"type": "array", "items": {"anyOf": [{"type": "null"}, @]}}}}"#, "#/properties/in/items/anyOf/1"),
    ]
    .map(|(schema, pointer)| (schema.replace('@', within), pointer))
    .into()
}

#[test]
fn a_pattern_is_refused_by_name_wherever_it_stands() {
    // Never read, and so never "not a regular expression". What is let through would not be what
    // the schema promises, so it is not enough to ignore it.
    for pattern in [r#""^[a-z]+$""#, r#""""#, r#"".*""#, r#""(""#, "1"] {
        for (schema, pointer) in everywhere(&format!(r#"{{"type": "string", "pattern": {pattern}}}"#)) {
            assert_eq!(refusal(&schema), format!("`pattern` is not supported in a constrained output (at {pointer})"), "{schema}");
        }
    }
    let names = r#"{"type": "object", "patternProperties": {"^x-": {"type": "string"}}, "additionalProperties": false}"#;
    for (schema, pointer) in everywhere(names) {
        assert_eq!(refusal(&schema), format!("`patternProperties` is not supported in a constrained output (at {pointer})"), "{schema}");
    }
    // In the parameters of a tool as well.
    let tool = |schema: &str| Grammar::tool_arguments(schema, &GrammarOptions::canonical()).map(|_| ()).map_err(|e| e.to_string());
    let zip = r#"{"type": "object", "properties": {"zip": {"type": "string", "pattern": "^\\d{5}$"}}, "required": ["zip"], "additionalProperties": false}"#;
    assert_eq!(tool(zip), Err("`pattern` is not supported in a constrained output (at #/properties/zip)".into()));
    assert_eq!(tool(&zip.replace("pattern", "title")), Ok(()));
}

#[test]
fn what_cannot_be_enforced_is_named_wherever_it_stands() {
    for (keyword, value) in [
        ("multipleOf", "0.01"),
        ("uniqueItems", "true"),
        ("contains", "{}"),
        ("minContains", "1"),
        ("maxContains", "1"),
        ("unevaluatedItems", "false"),
        ("minProperties", "1"),
        ("maxProperties", "2"),
        ("propertyNames", r#"{"maxLength": 3}"#),
        ("propertyNames", r#"{"anyOf": [{"const": "a"}, {"minLength": 2}]}"#),
        ("propertyNames", r#"{"oneOf": [{"type": "string"}, {"const": "a"}]}"#),
        ("dependencies", r#"{"a": ["b"]}"#),
        ("dependentRequired", r#"{"a": ["b"]}"#),
        ("dependentSchemas", r#"{"a": {}}"#),
        ("unevaluatedProperties", "false"),
        ("not", r#"{"type": "null"}"#),
        ("not", r#"{"not": {}}"#),
        ("if", "{}"),
        ("$dynamicRef", r##""#a""##),
        ("$recursiveRef", r##""#""##),
    ] {
        for (schema, pointer) in everywhere(&format!(r#"{{"title": "x", "{keyword}": {value}}}"#)) {
            assert_eq!(refusal(&schema), format!("`{keyword}` is not supported in a constrained output (at {pointer})"), "{schema}");
        }
    }
}

#[test]
fn a_keyword_has_values_of_its_own_kind_and_no_others() {
    let values = [
        "null",
        "true",
        "false",
        "0",
        "1",
        "2e1",
        "-1",
        "1.5",
        r#""a""#,
        r#""string""#,
        "[]",
        "[1]",
        r#"["a"]"#,
        r#"["string"]"#,
        "[{}]",
        "[[]]",
        "{}",
        r#"{"a": 1}"#,
        r#"{"a": {}}"#,
    ];
    let schema = &["true", "false", "{}", r#"{"a": 1}"#, r#"{"a": {}}"#][..];
    let (number, count) = (&["0", "1", "2e1", "-1", "1.5"][..], &["0", "1", "2e1"][..]);
    for (keyword, right) in [
        ("type", &[r#""string""#, r#"["string"]"#][..]),
        ("enum", &["[]", "[1]", r#"["a"]"#, r#"["string"]"#, "[{}]", "[[]]"]),
        ("const", &values),
        ("minimum", number),
        ("maximum", number),
        ("exclusiveMinimum", number),
        ("exclusiveMaximum", number),
        ("minLength", count),
        ("maxLength", count),
        ("minItems", count),
        ("maxItems", count),
        ("items", &[schema, &["[]", "[{}]"]].concat()),
        ("prefixItems", &["[]", "[{}]"]),
        ("properties", &["{}", r#"{"a": {}}"#]),
        ("required", &["[]", r#"["a"]"#, r#"["string"]"#]),
        ("additionalProperties", schema),
        ("propertyNames", schema),
        ("allOf", &["[{}]"]),
        ("anyOf", &["[{}]"]),
        ("oneOf", &["[{}]"]),
        ("$ref", &[]),
        // The only values that restrict nothing.
        ("uniqueItems", &["false"]),
        ("minProperties", &["0"]),
        ("patternProperties", &["{}"]),
        ("dependencies", &["{}"]),
        // These, and those that leave nothing.
        ("not", &["false", "true", "{}"]),
        // Never looked at.
        ("title", &values),
        ("default", &values),
        ("examples", &values),
        ("discriminator", &values),
        ("$defs", &values),
    ] {
        for value in values {
            let schema = format!(r#"{{"{keyword}": {value}}}"#);
            // An empty list of values is a schema, if one that nothing conforms to.
            let refused = compile(&schema).err().filter(|e| e.reason != Reason::Unsatisfiable).map(|e| e.to_string());
            assert_eq!(refused.is_none(), right.contains(&value), "{schema}: {refused:?}");
            if let Some(message) = refused {
                // It names the keyword, or a place below it.
                assert!(message.contains(&format!("`{keyword}`")) || message.contains(&format!("(at #/{keyword}")), "{schema}: {message}");
            }
        }
    }
}

#[test]
fn what_is_no_schema_does_not_pass_for_one() {
    for (text, message) in [
        // As Python prints a dictionary, and as people write JSON.
        ("{'type': 'object'}", "the schema is not JSON: no name at byte 1"),
        (r#"{"additionalProperties": False}"#, "the schema is not JSON: no value at byte 25"),
        (r#"{"type": "object",}"#, "the schema is not JSON: no name at byte 18"),
        (r#"{"enum": ["a", "b",]}"#, "the schema is not JSON: no value at byte 19"),
        (r#"{"type": "object" /* any */}"#, "the schema is not JSON: no comma or brace after a member at byte 18"),
        (r#"{"minimum": NaN}"#, "the schema is not JSON: no value at byte 12"),
        ("\u{feff}{}", "the schema is not JSON: no value at byte 0"),
        // The schema as a string, one level too many.
        (r#""{\"type\": \"object\"}""#, "`schema` must be an object or a boolean (at #)"),
        ("null", "`schema` must be an object or a boolean (at #)"),
        ("[]", "`schema` must be an object or a boolean (at #)"),
        // What `response_format` holds around the schema.
        (r#"{"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}"#, "`type` must be a type of JSON Schema (at #)"),
        (r#"{"type": "json_object"}"#, "`type` must be a type of JSON Schema (at #)"),
    ] {
        assert_eq!(refusal(text), message, "{text}");
    }
    let deep = |n: usize| format!("{}{{}}{}", r#"{"items": "#.repeat(n), "}".repeat(n));
    assert!(refusal(&deep(100_000)).starts_with("the schema is not JSON: nested too deeply at byte "));
    // What is inside `json_schema`, instead of the schema in it: words that a schema does not
    // know, so any value conforms. Only `ignored` shows it.
    let wrapped = compile(r#"{"name": "event", "strict": true, "schema": {"type": "object"}}"#).unwrap();
    let ignored: Vec<(&str, &str)> = wrapped.ignored().iter().map(|i| (&i.pointer[..], &i.keyword[..])).collect();
    assert_eq!(ignored, [("#", "name"), ("#", "strict"), ("#", "schema")]);
    assert!(takes(&Arc::new(wrapped), b"1"));
}

#[test]
fn formats_and_unknown_words_are_reported_and_not_enforced() {
    let formats = ["date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid", "no-such-format"];
    for format in formats {
        let grammar = compile(&format!(r#"{{"type": "array", "items": {{"type": "string", "format": "{format}"}}}}"#)).unwrap();
        assert_eq!(grammar.ignored(), [Ignored { pointer: "#/items".into(), keyword: "format".into() }]);
        assert!(takes(&Arc::new(grammar), br#"["anything"]"#));
    }
    // `then` and `else` mean something only next to an `if`.
    let words = r#"{"type": "string", "contentEncoding": "base64", "contentMediaType": "image/png", "then": false, "else": false, "x-order": 1, "propertyOrdering": []}"#;
    let grammar = compile(words).unwrap();
    let ignored: Vec<&str> = grammar.ignored().iter().map(|i| &i.keyword[..]).collect();
    assert_eq!(ignored, ["contentEncoding", "contentMediaType", "then", "else", "x-order", "propertyOrdering"]);
    assert!(takes(&Arc::new(grammar), br#""~""#));
}

#[test]
fn a_schema_that_no_value_conforms_to_is_refused() {
    for schema in [
        r#"{"enum": []}"#,
        r#"{"type": "string", "const": 1}"#,
        r#"{"type": "number", "minimum": 2, "maximum": 1}"#,
        r#"{"type": "number", "minimum": 1, "exclusiveMaximum": 1}"#,
        r#"{"type": "integer", "minimum": 1.1, "maximum": 1.9}"#,
        // No double can hold it.
        r#"{"const": 1e400}"#,
        r#"{"enum": [[-1e309], {"a": 1e309}]}"#,
        r#"{"type": "string", "minLength": 3, "maxLength": 2}"#,
        r#"{"type": "array", "minItems": 3, "maxItems": 2}"#,
        r#"{"type": "array", "items": false, "minItems": 1}"#,
        r#"{"type": "array", "items": [{}], "additionalItems": false, "minItems": 2}"#,
        r#"{"type": "object", "properties": {"a": false}, "required": ["a"]}"#,
        r#"{"type": "object", "additionalProperties": false, "required": ["a"]}"#,
        r#"{"type": "object", "propertyNames": {"enum": ["b", "c"]}, "required": ["a"]}"#,
        r#"{"type": "object", "propertyNames": {"minLength": 1}, "required": [""]}"#,
        r#"{"not": {}}"#,
        r#"{"type": "array", "prefixItems": [{}, {"not": true}], "minItems": 2}"#,
        r#"{"allOf": [{"type": "string"}, {"type": "null"}]}"#,
        r#"{"anyOf": [false, {"enum": []}]}"#,
        r#"{"oneOf": [true, true]}"#,
        r#"{"oneOf": [{"type": "null"}, {"const": null}]}"#,
        // It would have to go on for ever.
        r##"{"type": "object", "properties": {"next": {"$ref": "#"}}, "required": ["next"]}"##,
        r##"{"type": "array", "items": {"$ref": "#"}, "minItems": 1}"##,
    ] {
        assert_eq!(compile(schema).map_err(|e| e.reason).err(), Some(Reason::Unsatisfiable), "{schema}");
    }
    // Nor one that would only fit with more nesting than the options allow.
    let deep = r#"{"type": "array", "minItems": 1, "items": {"type": "array"}}"#;
    let with = |max_depth| Grammar::json_schema(deep, &GrammarOptions { max_depth, ..GrammarOptions::complete() });
    assert!(with(2).is_ok() && with(1).is_err_and(|e| e.reason == Reason::Unsatisfiable));
}

#[test]
fn arguments_are_an_object_whatever_the_schema_says() {
    let arguments = |schema: &str| Grammar::tool_arguments(schema, &GrammarOptions::complete());
    // A tool without parameters.
    let grammar = Arc::new(arguments("{}").unwrap());
    assert!(takes(&grammar, b"{}") && takes(&grammar, br#"{"a": [1]}"#) && !takes(&grammar, b"[]") && !takes(&grammar, b"null"));
    let grammar = Arc::new(arguments(r#"{"type": ["object", "null"], "properties": {}, "additionalProperties": false}"#).unwrap());
    assert!(takes(&grammar, b"{}") && !takes(&grammar, br#"{"a": 1}"#) && !takes(&grammar, b"null"));
    assert_eq!(arguments(r#"{"type": "array"}"#).map_err(|e| e.reason).err(), Some(Reason::Unsatisfiable));
    let any = Arc::new(Grammar::json_object(&GrammarOptions::complete()));
    assert!(takes(&any, br#" {"a": {"b": [null, -1.5e3, "x"]}} "#) && !takes(&any, b"[]") && !takes(&any, b"\"{}\""));
}

#[test]
fn what_cannot_matter_is_not_looked_at() {
    // A definition nothing refers to, and the members of what is no object.
    for schema in [
        r#"{"type": "null", "$defs": {"a": {"pattern": "x"}, "b": 3}}"#,
        r#"{"type": "null", "properties": {"a": {"pattern": "x"}}}"#,
        r#"{"propertyNames": {"pattern": "x"}, "type": "null"}"#,
    ] {
        assert!(takes(&Arc::new(compile(schema).unwrap()), b"null"));
    }
    // Members of objects that there are none of, because all of them are of two branches, and those that an object
    // which is a constant does not have. How a `oneOf` is told apart is no reason to look at them either.
    for member in [r#"{"pattern": "x"}"#, r##"{"$ref": "#/definitions/loop"}"##, r##"{"anyOf": [{"$ref": "#/definitions/none"}]}"##, r#"{"format": "x"}"#] {
        let empty = format!(r#"{{"type": "string"}}, {{"type": "object", "properties": {{"a": {member}}}}}, {{"type": "object"}}, {{"type": "object"}}"#);
        let constant = format!(
            r#"{{"enum": [{{"b": 1}}], "type": "object", "properties": {{"a": {member}}}}}, {{"type": "object", "properties": {{"a": {{"const": 2}}, "b": {{}}}}}}"#
        );
        for (branches, obstacle, right, wrong) in [(empty, None, r#""x""#, "{}"), (constant, Some(Reason::Undecided), r#"{"a": 2}"#, r#"{"b": 1}"#)] {
            let schema = format!(r##"{{"definitions": {{"loop": {{"allOf": [{{"$ref": "#/definitions/loop"}}]}}}}, "oneOf": [{branches}]}}"##);
            for options in [GrammarOptions::complete(), GrammarOptions::canonical()] {
                let grammar = Grammar::json_schema(&schema, &options).unwrap_or_else(|e| panic!("{e}: {schema}"));
                assert_eq!((grammar.obstacle().map(|e| &e.reason), grammar.ignored()), (obstacle.as_ref(), &[][..]), "{schema}");
                let grammar = Arc::new(grammar);
                assert!(takes(&grammar, right.as_bytes()) && !takes(&grammar, wrong.as_bytes()), "{schema}");
            }
        }
    }
}

/// Compiles in a thread with less stack than those of a server have, and hands on what `f` makes
/// of it.
fn with_little_stack<T: Send + 'static>(schema: String, f: impl FnOnce(Result<Grammar, SchemaError>) -> T + Send + 'static) -> T {
    let thread = std::thread::Builder::new().stack_size(1 << 20);
    thread.spawn(move || f(compile(&schema))).unwrap().join().unwrap()
}

fn list(n: usize, item: impl Fn(usize) -> String) -> String {
    (0..n).map(item).collect::<Vec<_>>().join(", ")
}

/// Definitions `d0` to `dn`, each made of the one before it.
fn links(d: char, n: usize, first: &str, next: impl Fn(&str) -> String) -> String {
    let next = |i: usize| format!(r#""{d}{}": {}"#, i + 1, next(&format!(r##"{{"$ref": "#/definitions/{d}{i}"}}"##)));
    format!(r#""{d}0": {first}, {}"#, list(n, next))
}

/// These, and a reference to the last.
fn chain(n: usize, first: &str, next: impl Fn(&str) -> String) -> String {
    format!(r##"{{"$ref": "#/definitions/d{n}", "definitions": {{{}}}}}"##, links('d', n, first, next))
}

#[test]
fn alternatives_do_not_multiply_without_end() {
    let too_complex = |schema: String| {
        let reason = with_little_stack(schema.clone(), |r| r.map(|_| ()).map_err(|e| e.reason));
        assert_eq!(reason, Err(Reason::TooComplex), "{}", &schema[..schema.len().min(300)]);
    };
    let one_of_ten =
        |i: usize| format!(r#"{{"anyOf": [{}]}}"#, list(10, |j| format!(r#"{{"properties": {{"p{i}": {{"const": {j}}}}}, "required": ["p{i}"]}}"#)));
    too_complex(format!(r#"{{"type": "object", "allOf": [{}]}}"#, list(20, one_of_ten)));
    for keyword in ["anyOf", "oneOf"] {
        too_complex(chain(60, r#"{"type": "object"}"#, |d| format!(r#"{{"{keyword}": [{d}, {d}]}}"#)));
        too_complex(format!(r#"{{"{keyword}": [{}]}}"#, list(20_000, |i| format!(r#"{{"type": "array", "minItems": {i}}}"#))));
    }
    for keyword in ["anyOf", "oneOf", "allOf"] {
        // Deeper than any that is meant to be read, and than the stack.
        too_complex(chain(20_000, r#"{"type": "object"}"#, |d| format!(r#"{{"{keyword}": [{d}]}}"#)));
    }
    // Thousands of alternatives for objects of thousands of names.
    let names = |prefix: &str| list(5000, |i| format!(r#""{prefix}{i}": {{}}"#));
    too_complex(format!(r#"{{"anyOf": [{{"properties": {{{}}}}}, {}]}}"#, names("n"), list(2000, |i| format!(r#"{{"required": ["r{i}"]}}"#))));
    // Types that each cut thousands of ranges of numbers in a way of their own.
    let ranges = list(1000, |i| format!(r#"{{"minimum": {i}.25, "maximum": {i}.5}}"#));
    let of_ranges = |i: usize| format!(r##"{{"type": "object", "properties": {{"v": {{"$ref": "#/definitions/ranges", "minimum": {i}}}}}}}"##);
    too_complex(format!(r#"{{"anyOf": [{}], "definitions": {{"ranges": {{"type": "number", "anyOf": [{ranges}]}}}}}}"#, list(10, of_ranges)));
    // A long name is part of all the pointers below it.
    too_complex(format!(r#"{{"properties": {{"{}": {{"properties": {{{}}}}}}}}}"#, "x".repeat(20_000), names("n")));
}

#[test]
fn what_a_reference_leads_to_counts_every_time() {
    let compiled = |schema: String| with_little_stack(schema, |r| r.map(|_| ()).map_err(|e| e.reason));
    let places = |n: usize, long: &str| {
        let members = list(n, |i| format!(r##""m{i}": {{"$ref": "#/definitions/long", "maxItems": {i}}}"##));
        format!(r#"{{"type": "object", "properties": {{{members}}}, "definitions": {{"long": {long}}}}}"#)
    };
    let (text, numbers) = ("a".repeat(1_000_000), list(10_000, |i| i.to_string()));
    for long in [
        format!(r#"{{"const": "{text}"}}"#),
        format!(r#"{{"const": [[{numbers}]]}}"#),
        format!(r#"{{"const": {{"{text}": 1}}}}"#),
        format!(r#"{{"enum": [{numbers}]}}"#),
        format!(r#"{{"type": "object", "properties": {{"{text}": {{}}}}}}"#),
        format!(r#"{{"type": "object", "required": ["{text}"]}}"#),
        format!(r#"{{"type": "object", "propertyNames": {{"enum": ["{text}"]}}}}"#),
    ] {
        let shown = &long[..long.len().min(60)];
        // A few of them are fine.
        assert_eq!(compiled(places(10, &long)), Ok(()), "{shown}");
        assert_eq!(compiled(places(2000, &long)), Err(Reason::TooComplex), "{shown}");
    }
    // Each member has another set of assertions, and all of them come down to the same thousands of constants.
    let of = |name: &str, i: usize| format!(r##""m{i}": {{"$ref": "#/definitions/{name}"}}"##);
    let some = |bit: usize| (0..1024).filter(|i| i >> bit & 1 != 0).map(|i| of(&format!("b{bit}"), i)).collect::<Vec<_>>().join(", ");
    let schema = format!(
        r#"{{"type": "object", "allOf": [{{"properties": {{{}}}}}, {}], "definitions": {{{}, "a": {{"enum": [{numbers}], "allOf": [{}]}}}}}}"#,
        list(1024, |i| of("a", i)),
        list(10, |bit| format!(r#"{{"properties": {{{}}}}}"#, some(bit))),
        list(10, |bit| format!(r#""b{bit}": {{}}"#)),
        list(10, |bit| format!(r##"{{"$ref": "#/definitions/b{bit}"}}"##)),
    );
    assert_eq!(compiled(schema), Err(Reason::TooComplex));
    // A list of names is joined again for each of the unions around it.
    let names = |n: usize| {
        let names = format!(r#"{{"enum": [{}]}}"#, list(n, |i| i.to_string()));
        let unions = links('n', 150, &names, |names| format!(r#"{{"anyOf": [{names}]}}"#));
        format!(r##"{{"propertyNames": {{"$ref": "#/definitions/n150"}}, "definitions": {{{unions}}}}}"##)
    };
    assert_eq!([names(10_000), names(20_000)].map(compiled), [Ok(()), Err(Reason::TooComplex)]);
    // To tell branches apart is not worth any effort. Without it a `oneOf` stays undecided, which is no error.
    let branch = |last: char| format!(r#"{{"type": "object", "properties": {{"k": {{"const": "{}{last}"}}}}, "required": ["k"]}}"#, &text[..100_000]);
    let union = format!(r#"{{"oneOf": [{}, {}]}}"#, branch('x'), branch('y'));
    assert_eq!(compile(&union).unwrap().obstacle(), None);
    let unions = format!(
        r##"{{"properties": {{{}}}, "definitions": {{"long": {union}}}}}"##,
        list(1000, |i| format!(r##""m{i}": {{"allOf": [{{"$ref": "#/definitions/long"}}], "maxItems": {i}}}"##))
    );
    let obstacle = with_little_stack(unions, |r| r.map(|g| g.obstacle().map(|e| e.reason.clone())));
    assert_eq!(obstacle, Ok(Some(Reason::Undecided)));
}

#[test]
fn a_constant_is_followed_no_further_than_the_stack_goes() {
    // Through so many places to an object, and through the unions around the names of that.
    let followed = |places: usize, unions: usize| {
        let object = format!(r##"{{"propertyNames": {{"$ref": "#/definitions/n{unions}"}}}}"##);
        let places_to_it = links('d', places, &object, |d| format!(r#"{{"allOf": [{d}], "minItems": 0}}"#));
        let names = links('n', unions, r#"{"enum": ["a"]}"#, |names| format!(r#"{{"anyOf": [{names}]}}"#));
        let items = format!(r##"{{"$ref": "#/definitions/d{places}"}}"##);
        let schema = format!(r#"{{"const": [{{"a": 1}}], "items": {items}, "definitions": {{{places_to_it}, {names}}}}}"#);
        with_little_stack(schema, |r| r.map(|_| ()).map_err(|e| e.reason))
    };
    assert_eq!(followed(990, 190), Ok(()));
    assert_eq!([followed(1010, 1), followed(1, 210)], [Err(Reason::Circular), Err(Reason::Circular)]);
    // Where that ends at a schema that is only `false`, which has no place of its own, the refusal still names one.
    let names = links('n', 201, "false", |names| format!(r#"{{"anyOf": [{names}]}}"#));
    let ends_at_false = format!(r##"{{"type": "object", "propertyNames": {{"$ref": "#/definitions/n201"}}, "definitions": {{{names}}}}}"##);
    let refused = with_little_stack(ends_at_false, |r| r.map(|_| ()).map_err(|e| e.to_string()));
    assert_eq!(refused, Err("the schema refers to itself for the same value (at #)".to_string()));
}

#[test]
fn what_is_only_large_is_compiled() {
    let compiles = |schema: String, good: String, bad: String| {
        let shown = schema[..schema.len().min(300)].to_string();
        with_little_stack(schema, move |grammar| {
            let start = GrammarState::new(&Arc::new(grammar.unwrap_or_else(|e| panic!("{e}: {shown}"))));
            assert!(accepts(&start, good.as_bytes()) && !accepts(&start, bad.as_bytes()), "{shown}");
            assert!(start.grammar().is_free_of_dead_ends(), "{shown}");
        })
    };
    let few = |s: &str| s.to_string();
    compiles(format!(r#"{{"enum": [{}]}}"#, list(50_000, |i| format!("\"value-{i}\""))), few("\"value-49999\""), few("\"value-50000\""));
    compiles(format!(r#"{{"enum": [{}]}}"#, list(50_000, |i| format!("{}", i * 7919))), few("395942081"), few("395942082"));
    let strings = list(20_000, |i| format!("\"v{i}\""));
    let others = list(20_000, |i| format!("\"v{}\"", i + 19_999));
    compiles(format!(r#"{{"allOf": [{{"enum": [{strings}]}}, {{"enum": [{others}]}}]}}"#), few("\"v19999\""), few("\"v19998\""));
    // References to references, and more of them than a stack holds.
    compiles(chain(50_000, r#"{"type": "null"}"#, |d| d.to_string()), few("null"), few("1"));
    compiles(chain(150, r#"{"type": "null"}"#, |d| format!(r#"{{"anyOf": [{d}, {{"type": "integer"}}]}}"#)), few("null"), few("1.5"));
    compiles(chain(150, r#"{"minimum": 1}"#, |d| format!(r#"{{"allOf": [{d}]}}"#)), few("1"), few("0"));
    compiles(chain(40, r#"{"minimum": 1}"#, |d| format!(r#"{{"allOf": [{d}, {d}]}}"#)), few("1"), few("0"));
    compiles(
        format!(r#"{}{{"type": "null"}}{}"#, r#"{"items": "#.repeat(120), "}".repeat(120)),
        format!("{}null{}", "[".repeat(120), "]".repeat(120)),
        "[".repeat(121),
    );
    // Many members, all of them needed.
    let members = |last: usize| format!("{{{}}}", list(last, |i| format!("\"n{i}\":{i}")));
    let properties = list(5000, |i| format!(r#""n{i}": {{"minimum": {i}}}"#));
    let schema = format!(r#"{{"type": "object", "properties": {{{properties}}}, "required": [{}]}}"#, list(5000, |i| format!("\"n{i}\"")));
    compiles(schema, members(5000), members(4999));
    // As many ranges of numbers as a node can have alternatives.
    let ranges = list(5000, |i| format!(r#"{{"minimum": {i}.25, "maximum": {i}.5}}"#));
    compiles(format!(r#"{{"type": "number", "anyOf": [{ranges}]}}"#), few("4999.3"), few("4999.51"));
    // Many types told apart by one member. Comparing each with each would take too long.
    let tagged = |i: usize| format!(r#"{{"type": "object", "properties": {{"kind": {{"const": "k{i}"}}, "v": {{"const": {i}}}}}, "required": ["kind", "v"]}}"#);
    compiles(format!(r#"{{"oneOf": [{}]}}"#, list(3000, tagged)), few(r#"{"v":2999,"kind":"k2999"}"#), few(r#"{"v":2999,"kind":"k2998"}"#));
}

#[test]
fn a_level_without_room_for_all_alternatives_is_not_begun() {
    // Thirty objects that may each contain one of thirty others, or an object of so many names that
    // every alternative beside it takes much room. Each union has room by itself, all of the inner
    // ones together have not.
    let inner = |i: usize| list(30, |j| format!(r#"{{"type": "object", "properties": {{"p{i}": {{"const": {j}}}}}}}"#));
    let any = |i: usize| format!(r##"{{"anyOf": [{}, {{"$ref": "#/definitions/large"}}]}}"##, inner(i));
    let outer = list(30, |i| format!(r#"{{"type": "object", "properties": {{"t": {{"const": {i}}}, "v": {}}}, "required": ["t"]}}"#, any(i)));
    let large = list(3200, |i| format!(r#""n{i}": {{}}"#));
    let large = format!(r#"{{"type": "object", "properties": {{{large}}}, "additionalProperties": false}}"#);
    let schema = format!(r#"{{"anyOf": [{outer}], "definitions": {{"large": {large}}}}}"#);
    let grammar = Arc::new(compile(&schema).unwrap());
    // It is known before that this may happen, and why.
    assert!(!grammar.is_free_of_dead_ends());
    assert_eq!(grammar.obstacle().map(|e| &e.reason), Some(&Reason::TooComplex));
    assert!(!takes(&grammar, br#"{"v":{"p7":3},"t":7}"#));
    // Nothing else is lost, and nothing wrong is let in.
    assert!(takes(&grammar, br#"{"t":7,"v":{"p7":3}}"#) && !takes(&grammar, br#"{"t":7,"v":{"p7":30}}"#));
    assert!(takes(&grammar, br#"{"t":7,"v":{"n1":[{"n1":2}]}}"#));
}

#[test]
fn a_one_of_that_can_get_stuck_is_named_with_its_place() {
    // A text of three to five characters passes both branches, and whether more come is not known.
    let late = r#"{"oneOf": [{"type": "string", "maxLength": 5}, {"type": "string", "minLength": 3}]}"#;
    for (schema, place) in [
        (late.to_string(), "#"),
        (format!(r#"{{"properties": {{"a": {late}}}}}"#), "#/properties/a"),
        (format!(r##"{{"items": {{"$ref": "#/$defs/late"}}, "$defs": {{"late": {late}}}}}"##), "#/$defs/late"),
        (format!(r#"{{"anyOf": [{{"type": "null"}}, {late}]}}"#), "#/anyOf/1"),
    ] {
        let grammar = compile(&schema).unwrap();
        let obstacle = grammar.obstacle().expect("it may get stuck");
        assert_eq!((obstacle.pointer.as_str(), &obstacle.reason), (place, &Reason::Undecided), "{schema}");
        assert!(obstacle.to_string().contains("`oneOf`") && !grammar.is_free_of_dead_ends());
    }
    // These are told apart: by the kind of value, by a tag, by the length.
    for schema in [
        r#"{"oneOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}"#,
        r#"{"oneOf": [{"properties": {"k": {"const": 1}}, "required": ["k"], "type": "object"}, {"properties": {"k": {"const": 2}}, "required": ["k"], "type": "object"}]}"#,
        r#"{"oneOf": [{"type": "string", "maxLength": 2}, {"type": "string", "minLength": 3}]}"#,
    ] {
        assert_eq!(compile(schema).unwrap().obstacle(), None, "{schema}");
    }
}

#[test]
fn what_conforms_to_two_equal_branches_is_not_begun() {
    for (equal, other, begun) in [(r#"{"type": "string", "maxLength": 5}"#, r#""abcdefgh""#, r#""x"#), (r#"{"type": "integer", "maximum": 5}"#, "778", "1")] {
        let schema = format!(r#"{{"oneOf": [{equal}, {equal}, {{"const": {other}}}]}}"#);
        let grammar = Arc::new(compile(&schema).unwrap());
        // It could only be refused at its end.
        assert!(takes(&grammar, other.as_bytes()) && !GrammarState::new(&grammar).advance(begun.as_bytes()), "{schema}");
    }
}

#[test]
fn a_one_of_that_stays_undecided_is_still_exact() {
    // Nested so that every value conforms or not by counting, level after level.
    let nested = |n: usize| format!(r#"{}{{"type": "string"}}{}"#, r#"{"oneOf": [{"minLength": 2}, {"maxItems": 3}, "#.repeat(n), "]}".repeat(n));
    for n in [1, 2, 5, 60] {
        let schema: serde_json::Value = serde_json::from_str(&nested(n)).unwrap();
        for text in ["\"\"", "\"ab\"", "1", "[]", "[1,2,3,4]"] {
            let want = should_accept(&schema, text.as_bytes()).unwrap();
            let taken = with_little_stack(nested(n), move |grammar| accepts(&GrammarState::new(&Arc::new(grammar.unwrap())), text.as_bytes()));
            assert_eq!(taken, want, "{text}, {n} deep");
        }
    }
    // Nearly as deep as it may be. A string of two characters passes the first branch of every
    // level, so it conforms if their number is odd, and an array does by the second.
    for (n, want) in [(110, [true, false, false, false]), (111, [true, true, true, false])] {
        let deep =
            chain(n, r#"{"type": "null"}"#, |d| format!(r#"{{"oneOf": [{{"type": "string", "minLength": 2}}, {{"type": "array", "maxItems": 3}}, {d}]}}"#));
        let answers = with_little_stack(deep, |grammar| {
            let start = GrammarState::new(&Arc::new(grammar.unwrap()));
            ["null", "\"ab\"", "[]", "1"].map(|text| accepts(&start, text.as_bytes()))
        });
        assert_eq!(answers, want, "{n} deep");
    }
    // One required name each, and more of them than are multiplied out.
    let schema = format!(r#"{{"type": "object", "oneOf": [{}]}}"#, list(200, |i| format!(r#"{{"required": ["a{i}"]}}"#)));
    let grammar = Arc::new(compile(&schema).unwrap());
    assert!(takes(&grammar, br#"{"a7":1,"b":2}"#) && !takes(&grammar, br#"{"a7":1,"a8":2}"#) && !takes(&grammar, b"{}"));
    // The same with branches that require many names each.
    let required = |name: char, n: usize| format!(r#"{{"required": [{}]}}"#, list(n, |i| format!(r#""{name}{i}""#)));
    let schema = format!(r#"{{"type": "object", "oneOf": [{}, {}, {}]}}"#, required('a', 1), required('b', 64), required('c', 100));
    let grammar = Arc::new(compile(&schema).unwrap());
    assert_eq!(grammar.obstacle().map(|e| &e.reason), Some(&Reason::Undecided));
    let all_of_b = list(64, |i| format!(r#""b{i}":0"#));
    let (one, two) = (format!("{{{all_of_b}}}"), format!(r#"{{"a0":0, {all_of_b}}}"#));
    assert!(takes(&grammar, br#"{"a0":0,"b1":0,"c99":0}"#) && takes(&grammar, one.as_bytes()) && !takes(&grammar, two.as_bytes()));
}

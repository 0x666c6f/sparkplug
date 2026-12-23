//! Every keyword by itself, with the texts it lets through and some it does not. All are written
//! out here; `soundness.rs` makes up its own.
mod common;

use common::*;
use sparkplug_grammar::*;
use std::sync::Arc;

#[test]
fn a_type_is_a_kind_of_value() {
    let texts = ["null", "true", "false", "0", "-1.5e3", r#""""#, r#""a""#, "[]", "[1]", "{}", r#"{"a":1}"#];
    for (kind, good) in [
        (r#""null""#, &texts[..1]),
        (r#""boolean""#, &texts[1..3]),
        (r#""number""#, &texts[3..5]),
        (r#""string""#, &texts[5..7]),
        (r#""array""#, &texts[7..9]),
        (r#""object""#, &texts[9..]),
        (r#"["null", "boolean"]"#, &texts[..3]),
        (r#"["object", "array"]"#, &texts[7..]),
    ] {
        let bad: Vec<&str> = texts.iter().copied().filter(|t| !good.contains(t)).collect();
        check(&format!(r#"{{"type": {kind}}}"#), good, &bad);
    }
    for anything in ["true", "{}", r#"{"title": "x", "description": "y", "default": 1, "examples": [2]}"#] {
        check(anything, &texts, &["", " ", "x"]);
    }
}

#[test]
fn an_integer_has_no_fraction_however_it_is_written() {
    check(
        r#"{"type": "integer"}"#,
        &["0", "-0", "7", "-12", "1.0", "1.50e1", "1e2", "100E-2", "-0.0", "0e9", "123456789012345678901234567890"],
        &["1.5", "1e-1", "0.1", "15e-1", "1.05e1", "\"1\"", "true", "null"],
    );
    check(r#"{"type": ["integer", "string"]}"#, &["1", "\"1.5\""], &["1.5"]);
    check(r#"{"type": ["integer", "number"]}"#, &["1", "1.5"], &["\"1\""]);
}

#[test]
fn properties_are_for_the_members_that_are_there() {
    check(
        r#"{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}}"#,
        &["{}", r#"{"a":1}"#, r#"{"b":"x","a":1}"#, r#"{"a":1,"c":[null],"b":"x"}"#, r#"{"ab":null,"":0}"#],
        &["[]", r#"{"a":"1"}"#, r#"{"b":1}"#, r#"{"c":0,"b":1}"#],
    );
    // Values of other kinds have no members.
    check(r#"{"properties": {"a": false}}"#, &["1", "[]", "{}", r#"{"b":1}"#], &[r#"{"a":1}"#, r#"{"b":1,"a":1}"#]);
}

#[test]
fn a_required_member_cannot_be_left_out() {
    check(
        r#"{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}, "c": {}}, "required": ["b", "a"]}"#,
        &[r#"{"a":1,"b":2}"#, r#"{"b":2,"a":1}"#, r#"{"c":3,"b":2,"d":4,"a":1}"#],
        &["{}", r#"{"a":1}"#, r#"{"b":2}"#, r#"{"a":1,"c":3}"#, r#"{"a":1,"b":null}"#],
    );
    // It need not be declared.
    check(r#"{"required": ["x"]}"#, &["1", r#"{"x":null}"#, r#"{"y":1,"x":2}"#], &["{}", r#"{"y":1}"#, r#"{"X":1}"#, r#"{"xx":1}"#]);
}

#[test]
fn additional_properties_are_the_members_that_are_not_declared() {
    check(
        r#"{"type": "object", "properties": {"a": {}}, "additionalProperties": false}"#,
        &["{}", r#"{"a":1}"#],
        &[r#"{"b":1}"#, r#"{"a":1,"b":1}"#, r#"{"":1}"#, r#"{"aa":1}"#],
    );
    check(
        r#"{"properties": {"a": {"type": "string"}}, "additionalProperties": {"type": "integer"}}"#,
        &["0", "{}", r#"{"a":"x","b":1}"#, r#"{"b":1,"c":2,"a":"x"}"#],
        &[r#"{"b":"x"}"#, r#"{"a":1}"#, r#"{"b":1,"c":"x"}"#],
    );
    check(r#"{"properties": {"a": {"type": "string"}}, "additionalProperties": true}"#, &[r#"{"b":[]}"#], &[r#"{"a":1}"#]);
    check(r#"{"additionalProperties": false}"#, &["{}", "0"], &[r#"{"a":1}"#]);
    check(r#"{"additionalProperties": {"type": "boolean"}}"#, &["{}", r#"{"a":true,"b":false}"#], &[r#"{"a":0}"#]);
}

#[test]
fn an_object_has_each_name_once() {
    for schema in ["{}", r#"{"properties": {"a": {}}}"#, r#"{"properties": {"a": {}, "b": {}}, "additionalProperties": {"type": "integer"}}"#] {
        check(
            schema,
            &[r#"{"a":1,"b":2,"c":3}"#, r#"{"b":1,"B":2,"bb":3,"":4}"#],
            &[r#"{"a":1,"a":1}"#, r#"{"a":1,"b":2,"a":3}"#, r#"{"c":1,"c":2}"#, r#"{"c":1,"d":2,"c":3}"#, r#"{"c":1,"\u0063":2}"#, r#"{"":1,"":2}"#],
        );
    }
    // Only within one object.
    check("{}", &[r#"{"a":{"a":{"a":1}},"b":{"a":1}}"#, r#"[{"a":1},{"a":1}]"#], &[r#"{"a":{"b":1,"b":2}}"#, r#"[{},{"a":{},"a":{}}]"#]);
}

#[test]
fn names_are_what_they_say_and_not_how_they_are_written() {
    check(
        r#"{"properties": {"\u00e9\n\"x\"": {"type": "integer"}, "a/b": {"type": "null"}}, "additionalProperties": false}"#,
        &["{\"é\\n\\\"x\\\"\":1}", r#"{"\u00E9\u000a\u0022x\u0022":1}"#, r#"{"a/b":null}"#, r#"{"a\/b":null,"\u00e9\n\"x\"":0}"#, r#"{"\u0061\u002Fb":null}"#],
        &["{\"é\\n\\\"x\\\"\":null}", "{\"é\\n\\\"x\":1}", r#"{"a\\/b":null}"#, r#"{"a/b":null,"a\/b":null}"#, "{\"é\n\\\"x\\\"\":1}"],
    );
    // One name is the beginning of another.
    check(
        r#"{"properties": {"": {"const": 0}, "a": {"const": 1}, "ab": {"const": 2}, "abc": {"const": 3}}, "additionalProperties": {"const": 4}}"#,
        &[r#"{"":0,"a":1,"ab":2,"abc":3,"abcd":4,"b":4}"#, r#"{"abcd":4,"abc":3,"ab":2,"a":1,"":0}"#],
        &[r#"{"":4}"#, r#"{"a":2}"#, r#"{"ab":1}"#, r#"{"abc":4}"#, r#"{"abcd":3}"#, r#"{"b":1}"#],
    );
}

#[test]
fn items_are_all_alike_or_the_first_ones_each_by_itself() {
    check(
        r#"{"type": "array", "items": {"type": "integer"}}"#,
        &["[]", "[1]", "[1,2,3]", "[ 1 , 2 ]"],
        &["[null]", "[1,\"a\"]", "[1,]", "[,1]", "[1 2]", "{}"],
    );
    let two = r#""items": [{"type": "integer"}, {"type": "string"}]"#;
    let (some, wrong) = (["[]", "[1]", r#"[1,"a"]"#], [r#"["a"]"#, "[1,2]", r#"[null,"a"]"#]);
    let more = [r#"[1,"a",null]"#, r#"[1,"a",{}]"#];
    check(&format!("{{{two}}}"), &[&some[..], &more[..], &["1"]].concat(), &wrong);
    check(&format!(r#"{{{two}, "additionalItems": false}}"#), &some, &[&wrong[..], &more[..]].concat());
    check(&format!(r#"{{{two}, "additionalItems": {{"type": "null"}}}}"#), &[&some[..], &more[..1]].concat(), &[&wrong[..], &more[1..]].concat());
    // `additionalItems` are those after an array of schemas, and there is none here.
    check(r#"{"items": {"type": "integer"}, "additionalItems": false}"#, &["[1,2]"], &["[\"a\"]"]);
    check(r#"{"additionalItems": false}"#, &["[1,2]"], &["[1,2"]);
    check(r#"{"items": false}"#, &["[]", "1"], &["[1]"]);
    check(r#"{"items": [{"type": "integer"}, false, true]}"#, &["[]", "[1]"], &["[1,1]", "[1,1,1]"]);
}

#[test]
fn the_first_items_have_a_later_word_as_well() {
    let two = r#""prefixItems": [{"type": "integer"}, {"type": "string"}]"#;
    let (some, wrong) = (["[]", "[1]", r#"[1,"a"]"#], [r#"["a"]"#, "[1,2]", r#"[null,"a"]"#]);
    let more = [r#"[1,"a",null]"#, r#"[1,"a",null,null]"#, r#"[1,"a",{}]"#];
    check(&format!("{{{two}}}"), &[&some[..], &more[..], &["1"]].concat(), &wrong);
    // `items` are then the others, or `additionalItems` if nobody says `items`.
    for none in [r#""items": false"#, r#""additionalItems": false"#, r#""additionalItems": true, "items": false"#, r#""maxItems": 2"#] {
        check(&format!("{{{two}, {none}}}"), &some, &[&wrong[..], &more[..]].concat());
    }
    check(
        &format!(r#"{{"items": {{"type": "null"}}, {two}, "additionalItems": {{}}}}"#),
        &[&some[..], &more[..2]].concat(),
        &[&wrong[..], &more[2..]].concat(),
    );
    check(r#"{"prefixItems": [{"type": "integer"}, false, true], "items": {}}"#, &["[]", "[1]"], &["[1,1]", "[1,1,1]"]);
    check(r#"{"prefixItems": [], "items": {"type": "integer"}}"#, &["[]", "[1]", "[1,2]"], &["[null]", "[1,null]"]);
    // A tuple is as long as its items are many.
    check(
        r#"{"type": "array", "prefixItems": [{"type": "integer"}, {"type": "array", "prefixItems": [{}], "minItems": 1, "maxItems": 1}], "minItems": 2, "maxItems": 2}"#,
        &["[1,[null]]"],
        &["[]", "[1]", "[1,[]]", "[1,[1,2]]", "[1,[1],1]", "1"],
    );
    // With other assertions on the same array.
    check(
        r#"{"prefixItems": [{"type": "integer"}], "items": false, "allOf": [{"items": {"minimum": 3}}, {"items": [{"maximum": 5}, {}]}]}"#,
        &["[]", "[3]", "[5]"],
        &["[2]", "[6]", "[3.5]", "[3,3]"],
    );
}

#[test]
fn what_is_not_anything_is_nothing() {
    check(r#"{"anyOf": [{"not": {}}, {"type": "integer"}, {"not": true}]}"#, &["1"], &["null", "\"a\"", "{}", "[]"]);
    check(r#"{"properties": {"a": {"not": {}}, "b": {"not": false}}}"#, &["1", "{}", r#"{"b":1}"#, r#"{"c":1}"#], &[r#"{"a":1}"#, r#"{"b":1,"a":null}"#]);
    check(r#"{"items": {"not": {}, "type": "integer"}}"#, &["[]", "{}"], &["[1]", "[null]"]);
    check(r#"{"additionalProperties": {"not": {}}, "properties": {"a": {}}}"#, &["{}", r#"{"a":1}"#], &[r#"{"b":1}"#]);
    check(r#"{"oneOf": [{"not": {}}, {"type": "string", "not": false}]}"#, &["\"a\""], &["1"]);
}

#[test]
fn the_names_of_an_object_may_be_those_of_a_list() {
    let definitions = r#""definitions": {"Letters": {"title": "Letters", "type": "string", "enum": ["a", "bc"]}}"#;
    for list in [
        r#"{"enum": ["a", "bc"]}"#,
        r#"{"type": "string", "enum": ["bc", "a", "bc"]}"#,
        r##"{"$ref": "#/definitions/Letters"}"##,
        r##"{"allOf": [{"type": "string"}, {"$ref": "#/definitions/Letters"}]}"##,
        r#"{"anyOf": [{"const": "a"}, {"enum": ["bc", "a"]}, false]}"#,
        // What is no string is no name, and what conforms to two branches to no `oneOf`.
        r#"{"enum": ["a", 1, null, "bc", ["d"], {"d": "d"}]}"#,
        r#"{"oneOf": [{"const": "a"}, {"enum": ["bc", "d"]}, {"const": "d"}]}"#,
        r#"{"enum": ["a", "bc", "defg"], "maxLength": 2, "minLength": 1}"#,
    ] {
        check(
            &format!(r#"{{"type": "object", "propertyNames": {list}, "additionalProperties": {{"type": "integer"}}, {definitions}}}"#),
            &["{}", r#"{"a":1}"#, r#"{"bc":2,"a":1}"#, r#"{"\u0061":1,"b\u0063":2}"#],
            &[r#"{"b":1}"#, r#"{"d":1}"#, r#"{"defg":1}"#, r#"{"":1}"#, r#"{"a":null}"#, r#"{"a":1,"a":2}"#, r#"{"a":1,"bcd":2}"#, "1"],
        );
    }
    // Next to names that are declared, and to such as must be there.
    check(
        r#"{"properties": {"a": {"type": "integer"}, "z": {}}, "propertyNames": {"enum": ["a", "b", "c"]}, "required": ["b"]}"#,
        &["1", r#"{"b":null}"#, r#"{"a":1,"b":[],"c":{}}"#],
        &["{}", r#"{"a":1}"#, r#"{"a":null,"b":1}"#, r#"{"b":1,"z":1}"#, r#"{"b":1,"d":1}"#],
    );
    check(r#"{"propertyNames": {"const": "a"}, "allOf": [{"propertyNames": {"enum": ["b", "a"]}}]}"#, &["{}", r#"{"a":1}"#], &[r#"{"b":1}"#]);
    // There may be no name at all.
    for none in ["false", r#"{"type": "integer"}"#, r#"{"enum": []}"#, r#"{"enum": [1]}"#, r#"{"not": {}}"#, r#"{"const": "a", "maxLength": 0}"#] {
        check(&format!(r#"{{"propertyNames": {none}}}"#), &["{}", "1", "\"a\"", "[{}]"], &[r#"{"a":1}"#, r#"{"":1}"#]);
    }
    // Constants have their names as well.
    check(
        r#"{"enum": [{"a": 1}, {"b": 1}, {"a": 1, "b": 1}, {}, "b", 7], "propertyNames": {"enum": ["a"]}}"#,
        &[r#"{"a":1}"#, "{}", "\"b\"", "7"],
        &[r#"{"b":1}"#, r#"{"a":1,"b":1}"#],
    );
}

#[test]
fn the_names_of_an_object_may_be_any() {
    for any in [
        "{}",
        "true",
        r#"{"type": "string"}"#,
        r#"{"type": ["string", "integer"], "minLength": 0, "minimum": 3, "title": "Key"}"#,
        r#"{"anyOf": [{"const": "a"}, {"type": "string"}]}"#,
        r##"{"$ref": "#"}"##,
        r##"{"allOf": [{"$ref": "#"}, {"$ref": "#/propertyNames/allOf/0"}]}"##,
        // Any but the empty one, and the empty one.
        r#"{"anyOf": [{"minLength": 1}, {"const": ""}]}"#,
        r#"{"anyOf": [{"maxLength": 0}, {"type": "string", "minLength": 1}], "allOf": [{"minLength": 0}]}"#,
    ] {
        let schema = format!(r#"{{"additionalProperties": {{"type": ["integer", "string"]}}, "propertyNames": {any}}}"#);
        check(&schema, &["{}", r#"{"a":1,"":2,"😀":"x"}"#, "1", "\"a\""], &[r#"{"a":null}"#, r#"{"a":1,"a":1}"#]);
    }
    for but_none in [
        r#"{"minLength": 1}"#,
        r#"{"allOf": [{"type": "string"}, {"minLength": 1}]}"#,
        r#"{"anyOf": [{"minLength": 1}, {"minLength": 2}]}"#,
        r#"{"anyOf": [{"minLength": 1}, {"const": ""}], "minLength": 1}"#,
    ] {
        let schema = format!(r#"{{"propertyNames": {but_none}, "properties": {{"a": {{"type": "integer"}}}}}}"#);
        check(&schema, &["{}", r#"{"a":1," ":2}"#, r#"{"b":null}"#, "1"], &[r#"{"":1}"#, r#"{"a":1,"":1}"#, r#"{"a":null}"#]);
    }
}

#[test]
fn an_array_has_neither_too_few_nor_too_many_items() {
    check(r#"{"type": "array", "minItems": 2, "maxItems": 3}"#, &["[1,2]", "[1,2,3]"], &["[]", "[1]", "[1,2,3,4]"]);
    check(r#"{"minItems": 1}"#, &["0", "[0]", "[0,0,0,0,0]"], &["[]", "[ ]"]);
    check(r#"{"maxItems": 0}"#, &["0", "[]", "[ ]"], &["[0]"]);
    check(r#"{"items": [{"const": 1}, {"const": 2}], "additionalItems": false, "minItems": 2}"#, &["[1,2]"], &["[]", "[1]", "[1,2,3]"]);
    check(r#"{"minItems": 2, "items": {"maxItems": 1}}"#, &["[[],[1]]"], &["[[]]", "[[],[1,2]]"]);
}

#[test]
fn constants_are_equal_by_value() {
    check(
        r#"{"enum": ["a", "ab", "é\n", 1, -2.50, 1e3, null, true, [1, "x"], {"a": 1, "b": [null]}]}"#,
        &[
            r#""a""#,
            r#""\u0061""#,
            r#""ab""#,
            r#""é\n""#,
            r#""\u00e9\u000A""#,
            "1",
            "1.0",
            "10e-1",
            "-2.5",
            "-25E-1",
            "1000",
            "1e3",
            "0.1E+4",
            "null",
            "true",
            r#"[1,"x"]"#,
            r#"[1.0,"\u0078"]"#,
            r#"{"b":[null],"a":1}"#,
        ],
        &[
            r#""""#,
            r#""b""#,
            r#""abc""#,
            r#""A""#,
            "10",
            "-2",
            "2.5",
            "100",
            "1e4",
            "0",
            "false",
            "[]",
            "[1]",
            r#"["x",1]"#,
            r#"[1,"x",1]"#,
            r#"{"a":1}"#,
            r#"{"a":1,"b":[]}"#,
            r#"{"a":1,"b":[null],"c":1}"#,
        ],
    );
    let all = ["null", "false", "0", r#""""#, "[]", "{}", r#"" ""#, "[[]]", r#"{"":{}}"#];
    for constant in all {
        let others: Vec<&str> = all.into_iter().filter(|t| *t != constant).collect();
        check(&format!(r#"{{"const": {constant}}}"#), &[constant], &others);
        check(&format!(r#"{{"enum": [{constant}]}}"#), &[constant], &others);
    }
}

#[test]
fn constants_that_the_rest_of_the_schema_refuses_do_not_count() {
    check(r#"{"type": "string", "enum": ["a", 1, null]}"#, &["\"a\""], &["1", "null"]);
    check(r#"{"enum": [1, 2, 3], "const": 2.0}"#, &["2"], &["1", "3"]);
    check(r#"{"enum": ["a", "abc", [1]], "minLength": 2}"#, &["\"abc\"", "[1]"], &["\"a\""]);
    check(r#"{"enum": [1, 5, 9, "x"], "exclusiveMinimum": 1, "maximum": 5}"#, &["5", "\"x\""], &["1", "9"]);
    check(
        r#"{"enum": [{"a": 1}, {"a": "x"}, {}], "properties": {"a": {"type": "string"}}, "required": ["a"]}"#,
        &[r#"{"a":"x"}"#],
        &[r#"{"a":1}"#, "{}", r#"{"a":"y"}"#],
    );
    check(r#"{"enum": [1, 2, 3], "anyOf": [{"maximum": 1}, {"minimum": 3}]}"#, &["1", "3"], &["2"]);
}

#[test]
fn any_of_takes_what_one_of_its_branches_takes() {
    check(r#"{"anyOf": [{"type": "integer"}, {"type": "string", "maxLength": 1}]}"#, &["1", "\"a\""], &["1.5", "\"ab\"", "null"]);
    // What stands around it holds too, whatever the branch.
    check(
        r#"{"type": "object", "required": ["x"], "anyOf": [
            {"properties": {"x": {"type": "integer"}}, "required": ["a"]},
            {"properties": {"x": {"type": "string"}}, "required": ["b"]}]}"#,
        &[r#"{"x":1,"a":0}"#, r#"{"b":0,"x":"s"}"#, r#"{"x":1,"a":0,"b":0}"#, r#"{"a":0,"b":0,"x":"s"}"#],
        &[r#"{"x":1}"#, r#"{"x":1,"b":0}"#, r#"{"a":0,"x":"s"}"#, r#"{"a":0,"b":0}"#, r#"{"x":null,"a":0,"b":0}"#],
    );
    // Which branch it is may show late.
    check(
        r#"{"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "array", "items": {"type": ["integer", "null"]}, "maxItems": 2}]}"#,
        &["[]", "[1,2,3]", "[1,null]", "[null,null]"],
        &["[1,null,2]", "[null,1,1]", "[1,2,null]", "[\"a\"]"],
    );
    check(r#"{"anyOf": [false, {"const": 1}, {"anyOf": [{"const": 2}, {"const": 3}]}]}"#, &["1", "2", "3"], &["0", "4"]);
}

#[test]
fn one_of_takes_what_exactly_one_of_its_branches_takes() {
    // Branches that exclude each other: by type, by a constant.
    check(r#"{"oneOf": [{"type": "integer"}, {"type": "string"}]}"#, &["1", "\"a\""], &["null", "1.5"]);
    check(
        r#"{"oneOf": [
            {"type": "object", "properties": {"kind": {"const": "circle"}, "r": {"type": "number"}}, "required": ["kind", "r"]},
            {"type": "object", "properties": {"kind": {"const": "square"}, "side": {"type": "number"}}, "required": ["kind", "side"]}]}"#,
        &[r#"{"kind":"circle","r":1}"#, r#"{"side":2,"kind":"square"}"#, r#"{"side":"x","kind":"circle","r":1}"#],
        &[r#"{"kind":"circle","side":1}"#, r#"{"side":"x","kind":"square"}"#, r#"{"kind":"line"}"#, r#"{"r":1,"side":1}"#],
    );
    // Branches that share values, which are then refused.
    check(r#"{"oneOf": [{"type": "integer"}, {"minimum": 5}]}"#, &["1", "4.0", "5.5", "\"a\"", "[]"], &["5", "7", "50e-1", "4.5"]);
    check(
        r#"{"oneOf": [{"type": "string", "maxLength": 3}, {"type": "string", "minLength": 3}]}"#,
        &["\"\"", "\"ab\"", "\"abcd\""],
        &["\"abc\"", "\"é€😀\"", "0"],
    );
    check(r#"{"oneOf": [{"type": "integer"}, {"type": "integer"}, {"type": "null"}]}"#, &["null"], &["1"]);
    check(r#"{"oneOf": [{"enum": [1, 2]}, {"enum": [2, 3]}, {"enum": [3, 4]}]}"#, &["1", "4"], &["2", "3", "5"]);
    // One member or the other, and not both.
    check(
        r#"{"oneOf": [{"required": ["a"]}, {"required": ["b"]}]}"#,
        &[r#"{"a":1}"#, r#"{"b":1,"c":2}"#],
        &["1", "{}", r#"{"c":2}"#, r#"{"a":1,"b":1}"#, r#"{"b":1,"c":2,"a":1}"#],
    );
    check(
        r#"{"oneOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "array", "items": {"type": "number", "minimum": 0}}]}"#,
        &["[-1]", "[0.5]", "[3,-1]", "[3,0.5]"],
        &["[]", "[1]", "[1,2]", "[-1,0.5]", "[null]"],
    );
}

#[test]
fn all_of_joins_what_its_branches_say() {
    check(
        r#"{"allOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"properties": {"a": {"minimum": 3}, "b": {"type": "null"}}, "required": ["b"]}]}"#,
        &[r#"{"a":3,"b":null}"#, r#"{"b":null,"c":1,"a":4}"#],
        &["{}", r#"{"a":3}"#, r#"{"a":2,"b":null}"#, r#"{"a":3.5,"b":null}"#, r#"{"a":3,"b":1}"#],
    );
    // `additionalProperties` knows only the `properties` next to it.
    check(
        r#"{"allOf": [{"properties": {"a": {}}}, {"properties": {"b": {}}, "additionalProperties": false}]}"#,
        &["{}", r#"{"b":1}"#],
        &[r#"{"a":1}"#, r#"{"b":1,"a":1}"#],
    );
    check(r#"{"allOf": [{"type": "number", "minimum": 2}, {"maximum": 4}, {"type": "integer"}]}"#, &["2", "3", "4.0"], &["1", "5", "2.5"]);
    check(r#"{"allOf": [{"minLength": 1}, {"maxLength": 2, "type": "string"}, {"minLength": 2}]}"#, &["\"ab\""], &["\"\"", "\"a\"", "\"abc\""]);
    check(r#"{"allOf": [{"items": {"minimum": 1}}, {"items": [{"maximum": 5}], "minItems": 1}]}"#, &["[1]", "[5,9]"], &["[]", "[0]", "[6]", "[5,0]"]);
    check(r#"{"allOf": [{"anyOf": [{"const": 1}, {"const": 2}]}, {"anyOf": [{"const": 2}, {"const": 3}]}]}"#, &["2"], &["1", "3"]);
}

#[test]
fn a_reference_goes_to_any_place_in_the_document() {
    let schema = r##"{
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {
            "a": {"$ref": "#/definitions/small"},
            "b": {"$ref": "#/$defs/x~1y~0z%20%22"},
            "c": {"$ref": "#/properties/a"},
            "d": {"$ref": "#/$defs/list/1"}
        },
        "additionalProperties": false,
        "definitions": {"small": {"type": "integer", "maximum": 9}},
        "$defs": {"x/y~z \"": {"type": "null"}, "list": [{"type": "string"}, {"type": "boolean"}]}
    }"##;
    // The validator of the tests knows no percent signs.
    check_with(
        &GrammarOptions::complete(),
        schema,
        &["{}", r#"{"a":9,"b":null,"c":1,"d":true}"#],
        &[r#"{"a":10}"#, r#"{"b":1}"#, r#"{"c":10}"#, r#"{"c":null}"#, r#"{"d":"x"}"#],
    );
}

#[test]
fn a_schema_may_contain_itself() {
    let list = r##"{"type": "object", "properties": {"value": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}},
        "required": ["value", "next"], "additionalProperties": false}"##;
    check(
        list,
        &[r#"{"value":1,"next":null}"#, r#"{"value":1,"next":{"next":{"value":3,"next":null},"value":2}}"#],
        &[r#"{"value":1}"#, r#"{"value":1,"next":{"value":2}}"#, r#"{"value":1,"next":{"value":2,"next":1}}"#, r#"{"value":1,"next":[]}"#],
    );
    let tree = r##"{"$ref": "#/$defs/node", "$defs": {"node": {"type": "array", "items": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "integer"}]}, "maxItems": 2}}}"##;
    check(tree, &["[]", "[1,2]", "[[[],[1]],2]", "[[[[[[[1]]]]]]]"], &["1", "[1,2,3]", "[[1,2,3]]", "[[[null]]]"]);
    // Two that refer to each other: arrays nested an odd number of times.
    let odd = r##"{"$ref": "#/definitions/odd", "definitions": {
        "odd": {"type": "array", "items": {"$ref": "#/definitions/even"}, "maxItems": 1},
        "even": {"type": "array", "items": {"$ref": "#/definitions/odd"}, "minItems": 1, "maxItems": 1}}}"##;
    check(odd, &["[]", "[[[]]]", "[[[[[]]]]]"], &["[[]]", "[[[[]]]]", "[[[],[]]]"]);
}

#[test]
fn what_has_no_force_is_reported() {
    let schema = r##"{
        "type": "object",
        "title": "Event",
        "properties": {
            "at": {"type": "string", "format": "date-time"},
            "by": {"$ref": "#/$defs/person", "description": "who", "minLength": 3},
            "x-order": {"x-order": 1}
        },
        "$defs": {"person": {"type": "string"}, "unused": {"format": "uri"}}
    }"##;
    let grammar = Grammar::json_schema(schema, &GrammarOptions::complete()).unwrap();
    let ignored: Vec<String> = grammar.ignored().iter().map(|i| format!("{} {}", i.pointer, i.keyword)).collect();
    assert_eq!(ignored, ["#/properties/at format", "#/properties/x-order x-order"]);
    assert!(takes(&Arc::new(grammar), br#"{"at":"noon","by":"Eve"}"#));
}

#[test]
fn what_stands_next_to_a_reference_holds_as_well() {
    check(
        r##"{
            "type": "object",
            "properties": {
                "by": {"$ref": "#/$defs/person", "description": "who", "minLength": 3},
                "at": {"$ref": "#/$defs/person", "type": ["string", "null"], "enum": ["home", "", null]}
            },
            "$defs": {"person": {"type": "string", "maxLength": 4, "minLength": 1}}
        }"##,
        &[r#"{"by":"Eve"}"#, r#"{"by":"Adam","at":"home"}"#, "{}"],
        &[r#"{"by":"X"}"#, r#"{"by":"Maria"}"#, r#"{"at":""}"#, r#"{"at":null}"#, r#"{"at":"hom"}"#],
    );
    // Also around the whole, where the definitions stand next to the reference themselves.
    check(
        r##"{"$ref": "#/$defs/a", "required": ["n"], "$defs": {"a": {"type": "object", "properties": {"n": {"type": "integer"}}}}}"##,
        &[r#"{"n":1}"#, r#"{"n":1,"m":""}"#],
        &["{}", r#"{"n":""}"#, "1"],
    );
    check(r##"{"items": {"$ref": "#", "maxItems": 1}, "type": "array"}"##, &["[]", "[[],[[]]]"], &["[[[],[]]]", "[1]"]);
}

#[test]
fn a_length_is_a_number_of_characters() {
    check(
        r#"{"type": "string", "minLength": 2, "maxLength": 3}"#,
        &["\"ab\"", "\"abc\"", "\"é€😀\"", r#""\ud83d\ude00\n""#, r#""\u0061bc""#, r#""\\\"""#],
        &["\"\"", "\"a\"", "\"😀\"", r#""\ud83d\ude00""#, r#""\u0061""#, "\"abcd\"", r#""\u0061bcd""#, "\"ééé😀\"", "0"],
    );
    check(r#"{"maxLength": 0}"#, &["\"\"", "1"], &["\"a\"", r#""\n""#]);
    check(r#"{"type": "string", "minLength": 1.0, "maxLength": 1e0}"#, &["\"€\""], &["\"\"", "\"€€\""]);
    let long = |n: usize| format!("\"{}\"", "x€".repeat(n / 2));
    check(r#"{"type": "string", "minLength": 300, "maxLength": 302}"#, &[&long(300), &long(302)], &[&long(298), &long(304)]);
    // A constant is as long as it is, whatever the lengths of other strings.
    check(r#"{"anyOf": [{"type": "string", "maxLength": 1}, {"const": "abc"}]}"#, &["\"a\"", "\"b\"", "\"abc\""], &["\"ab\"", "\"abcd\"", "\"bc\""]);
}

#[test]
fn bounds_are_exact() {
    check(
        r#"{"type": "number", "minimum": 0.1, "maximum": 0.3}"#,
        &["0.1", "0.10", "1e-1", "0.3", "3E-1", "0.29999999999999999999999999", "0.10000000000000000000000001"],
        &["0.09999999999999999999999999", "0.30000000000000000000000001", "0", "1", "-0.2", "0.4", "2e-2"],
    );
    check(
        r#"{"exclusiveMinimum": 0, "exclusiveMaximum": 10}"#,
        &["0.0001", "9.9999", "1e-300", "\"x\""],
        &["0", "-0", "0.0", "0e5", "10", "10.0", "1e1", "11", "-1"],
    );
    check(r#"{"type": "number", "minimum": -5, "maximum": -2.5}"#, &["-5", "-2.5", "-3.7", "-25e-1"], &["-5.1", "-2.4", "0", "3", "-50", "-0.3"]);
    check(r#"{"type": "integer", "minimum": 1.5, "exclusiveMaximum": 4}"#, &["2", "3", "3.0", "30e-1"], &["1", "4", "2.5", "20", "33"]);
    check(
        r#"{"type": "integer", "minimum": -12, "maximum": 105}"#,
        &["-12", "-9", "0", "-0", "9", "99", "100", "105"],
        &["-13", "-20", "106", "110", "200", "1000"],
    );
    check(r#"{"minimum": 3, "maximum": 3}"#, &["3", "3.00", "300e-2"], &["2", "4", "3.1", "33"]);
    // The draft knows no contradiction between the closed bound and the open one: both hold.
    check(r#"{"minimum": 3, "exclusiveMinimum": 3, "maximum": 5, "exclusiveMaximum": 9}"#, &["3.1", "5"], &["3", "5.1"]);
    let huge = r#"{"type": "integer", "minimum": 10000000000000000000000000001, "maximum": 1e40}"#;
    let (least, less) = ("10000000000000000000000000001", "10000000000000000000000000000");
    check_with(&GrammarOptions::complete(), huge, &[least, "1e40", "1e30"], &[less, "1e41", "0"]);
}

#[test]
fn a_number_is_one_that_a_double_can_hold() {
    let written_out = |power: usize| format!("17976931348623157{}", "0".repeat(power));
    check(
        "{}",
        &["1e308", "-1.7976931348623157e308", &written_out(292), "1e-400", "0e99999"],
        &["1.7976931348623158e308", "1e309", "-2e308", &written_out(293), "1e99999"],
    );
    // One that a schema spells out as well, also within a container.
    let listed = r#"{"enum": [1e400, 1, [1e309], [2], {"a": -1e309}, 1.7976931348623157e308]}"#;
    let refused = ["1e400", "10e399", "[1e309]", r#"{"a":-1e309}"#, "-1", "[1]"];
    check_with(&GrammarOptions::complete(), listed, &["1", "[2]", "1.7976931348623157e308"], &refused);
}

#[test]
fn a_boolean_is_a_schema_everywhere() {
    check(r#"{"properties": {"a": true, "b": false}, "required": ["a"]}"#, &["0", r#"{"a":[]}"#], &["{}", r#"{"a":1,"b":1}"#, r#"{"b":1}"#]);
    check(r#"{"anyOf": [false, {"type": "null"}]}"#, &["null"], &["1"]);
    check(r#"{"allOf": [true, {"type": "null"}]}"#, &["null"], &["1"]);
}

#[test]
fn nothing_is_nested_deeper_than_the_options_allow() {
    let with = |max_depth| GrammarOptions { max_depth, ..GrammarOptions::complete() };
    check_with(&with(2), "{}", &["1", "[]", "[[]]", r#"[{"a":1}]"#, r#"{"a":[1],"b":{}}"#], &["[[[]]]", r#"{"a":[{}]}"#]);
    check_with(&with(0), "{}", &["1", "\"a\"", "null"], &["[]", "{}"]);
    // What needs more than there is left is not begun: here a member that is an array of arrays.
    let deep = r#"{"type": "object", "properties": {"a": {"type": "array", "items": {"type": "array"}, "minItems": 1}, "b": {"type": "array", "items": {"type": "array"}}}, "additionalProperties": false}"#;
    check_with(&with(3), deep, &["{}", r#"{"a":[[]]}"#, r#"{"b":[[]]}"#], &[r#"{"a":[[[]]]}"#]);
    check_with(&with(2), deep, &["{}", r#"{"b":[]}"#], &[r#"{"a":[[]]}"#, r#"{"b":[[]]}"#]);
    let mut state = GrammarState::new(&Arc::new(Grammar::json_schema(deep, &with(2)).unwrap()));
    assert!(state.advance(b"{\"") && !state.advance(b"a") && state.advance(b"b"));
    let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
    let grammar = Arc::new(Grammar::json_schema("{}", &GrammarOptions::complete()).unwrap());
    let start = GrammarState::new(&grammar);
    assert!(accepts(&start, nested(127).as_bytes()) && !accepts(&start, nested(128).as_bytes()));
}

#[test]
fn a_union_of_many_types_is_judged_like_a_small_one() {
    // Every type may contain any of them, and the member that names the type may come last: until
    // then all of them are possible.
    let kinds: Vec<String> = (0..80)
        .map(|i| {
            let own = format!(r#""p{}": {{"type": "integer", "minimum": {i}}}"#, i % 7);
            let parts = r##""parts": {"type": "array", "items": {"$ref": "#"}}"##;
            format!(
                r#"{{"type": "object", "properties": {{{own}, {parts}, "kind": {{"const": "k{i}"}}}}, "required": ["kind"], "additionalProperties": false}}"#
            )
        })
        .collect();
    for union in ["anyOf", "oneOf"] {
        let schema = format!(r#"{{"{union}": [{}]}}"#, kinds.join(", "));
        let grammar = Arc::new(Grammar::json_schema(&schema, &GrammarOptions::complete()).unwrap());
        assert!(grammar.is_free_of_dead_ends());
        let parsed: serde_json::Value = serde_json::from_str(&schema).unwrap();
        let (mut rng, mut taken) = (Rng(7), 0);
        for _ in 0..400 {
            let mut doc = value(&mut rng, &parsed, &parsed, 7);
            if rng.one_in(3) {
                mutate(&mut rng, &mut doc);
            }
            let mut text = vec![];
            write(&mut rng, &doc, &mut text);
            let accepted = accepts(&GrammarState::new(&grammar), &text);
            assert_eq!(Some(accepted), should_accept(&parsed, &text), "{union}: {}", text.escape_ascii());
            taken += accepted as usize;
        }
        assert!((50..350).contains(&taken), "{taken} of 400 accepted");

        // A type is one alternative of a level, however many of those around it may contain it.
        let deep = [r#"{"parts": ["#.repeat(60), r#"{"kind": "k3"}"#.into(), r#"], "kind": "k79"}"#.repeat(60)].concat();
        assert!(accepts(&GrammarState::new(&grammar), deep.as_bytes()));
        assert!(!accepts(&GrammarState::new(&grammar), deep.replacen("k3", "k80", 1).as_bytes()));
    }
}

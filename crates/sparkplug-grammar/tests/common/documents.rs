//! Schemas as requests have them, and a document for each.
#![allow(dead_code)]

pub const WEATHER: &str = r#"{"location": "San Francisco, CA", "unit": "celsius"}"#;
pub const SEARCH: &str = r#"{"query": "wireless headphones with \"noise cancelling\"", "filters": {"category": "electronics", "price_min": 49.99, "price_max": 350, "brands": ["Sony", "Bose"]}, "sort": "price_asc", "limit": 25, "in_stock": true}"#;
pub const REPORT: &str = r#"{"title": "Quarterly revenue report", "sections": [{"heading": "Summary", "body": "Revenue increased by 12% compared to the previous quarter, driven by strong demand for cloud services.", "score": 0.875, "children": [{"heading": "Costs", "body": "Costs remained stable.\nMargins improved.", "score": 0.5, "children": []}]}, {"heading": "Outlook", "body": "The outlook for the next year remains positive.", "score": 1, "children": []}], "author": {"id": 1042, "email": null}, "tags": ["finance", "q3", "cloud"]}"#;

/// The arguments of the search between tags, as two chat formats write them.
pub const SEARCH_QWEN4: &str = "<parameter=query>\nwireless headphones with \"noise cancelling\"\n</parameter>\n<parameter=filters>\n{\"category\": \"electronics\", \"price_min\": 49.99, \"price_max\": 350, \"brands\": [\"Sony\", \"Bose\"]}\n</parameter>\n<parameter=sort>\nprice_asc\n</parameter>\n<parameter=limit>\n25\n</parameter>\n<parameter=in_stock>\ntrue\n</parameter>\n</function>\n";
pub const SEARCH_MUSE: &str = "<atem:parameter name=\"query\">wireless headphones with \"noise cancelling\"</atem:parameter>\n<atem:parameter name=\"filters\">{\"category\": \"electronics\", \"price_min\": 49.99, \"price_max\": 350, \"brands\": [\"Sony\", \"Bose\"]}</atem:parameter>\n<atem:parameter name=\"sort\">price_asc</atem:parameter>\n<atem:parameter name=\"limit\">25</atem:parameter>\n<atem:parameter name=\"in_stock\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

/// As text, because the order of the members in a schema is the order they are written in, and
/// `serde_json` would sort them.
pub const WEATHER_TOOL: &str = r#"{
    "type": "object",
    "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["location", "unit"]
}"#;
pub const SEARCH_TOOL: &str = r#"{
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 200},
        "filters": {
            "type": "object",
            "properties": {
                "category": {"enum": ["electronics", "books", "clothing", "garden", "toys"]},
                "price_min": {"type": "number", "minimum": 0},
                "price_max": {"type": "number", "minimum": 0, "maximum": 100000},
                "brands": {"type": "array", "items": {"type": "string"}, "maxItems": 10}
            }
        },
        "sort": {"enum": ["relevance", "price_asc", "price_desc", "rating"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        "in_stock": {"type": "boolean"}
    },
    "required": ["query"],
    "additionalProperties": false
}"#;
pub const REPORT_SCHEMA: &str = r##"{
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "sections": {"type": "array", "items": {"$ref": "#/$defs/section"}},
        "author": {"$ref": "#/$defs/author"},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 20}}
    },
    "required": ["title", "sections", "author", "tags"],
    "additionalProperties": false,
    "$defs": {
        "section": {
            "type": "object",
            "properties": {
                "heading": {"type": "string"},
                "body": {"type": "string"},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "children": {"type": "array", "items": {"$ref": "#/$defs/section"}}
            },
            "required": ["heading", "body", "score", "children"],
            "additionalProperties": false
        },
        "author": {
            "anyOf": [
                {"type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": ["string", "null"]}}, "required": ["id", "email"]},
                {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                {"type": "string"}
            ]
        }
    }
}"##;

/// A hard one: so many types that contain each other, each named by its last member. Until that is
/// written, a value may be of any of them.
pub fn union(types: usize) -> String {
    let kind = |i: usize| {
        let parts = r##""parts": {"type": "array", "items": {"$ref": "#"}}"##;
        format!(r#"{{"type": "object", "properties": {{{parts}, "kind": {{"const": "k{i}"}}}}, "required": ["kind"]}}"#)
    };
    format!(r#"{{"oneOf": [{}]}}"#, (0..types).map(kind).collect::<Vec<_>>().join(", "))
}
pub const NESTED: &str = r#"{"parts": [{"parts": [{"kind": "k101"}, {"parts": [], "kind": "k7"}], "kind": "k149"}, {"kind": "k0"}], "kind": "k33"}"#;

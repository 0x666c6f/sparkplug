//! The request of `POST /v1/chat/completions` (API_AND_CLI.md §6.1): every field of the table,
//! parsed and range-checked into a [`ChatRequest`], or the §6.9 error that names the field.
//!
//! The body is read once, by the template's own JSON reader (Python's rules: key order kept,
//! integers exact). The fields that decide the prompt — `messages`, `tools`, `tool_choice` — are
//! converted by the template's request reader, which follows `mistral_common` and is held to the
//! T-TOK golden corpus; everything else is the server's and is checked here.
use sparkplug_core::ids::TokenId;
use sparkplug_core::CachePolicy;

use crate::errors::ApiError;
use crate::template::pyjson::{self, ParseError, Value};
use crate::template::{self, ErrorKind, Message, ResponseFormat, TemplateError, ToolChoice};

/// What validation needs to know about the server.
#[derive(Debug, Clone, Copy)]
pub struct Limits<'a> {
    /// `--served-model-name`.
    pub served: &'a [String],
    /// `--strict-requests`: unknown fields are errors.
    pub strict: bool,
    pub vocab_size: u32,
}

/// Every field of the request table, and `continue_final_message`, which the template's reader
/// honours as `mistral_common` does (it marks the last message as a prefix). Anything else is
/// ignored, or rejected with `--strict-requests`.
const FIELDS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "n",
    "response_format",
    "user",
    "metadata",
    "store",
    "continue_final_message",
    "x_mtp_k",
    "x_cache",
];

/// `reasoning_effort` as the API takes it (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// No effort in the model settings.
    None,
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Option<ReasoningEffort> {
        Some(match s {
            "none" => ReasoningEffort::None,
            "low" => ReasoningEffort::Low,
            "high" => ReasoningEffort::High,
            "max" => ReasoningEffort::Max,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    /// What decides the prompt: the conversation, the tools and the tool choice. Its
    /// `reasoning_effort` is left unset here: [`crate::prompt`] fills it from
    /// [`ChatRequest::reasoning_effort`] and the server's default.
    pub prompt: template::ChatRequest,
    /// `max_completion_tokens`, else `max_tokens`.
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub parallel_tool_calls: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// `Some(n)`: return log-probabilities with the `n` most likely alternatives per token.
    pub logprobs: Option<u8>,
    pub logit_bias: Vec<(TokenId, f32)>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    /// `x_mtp_k`.
    pub mtp_k: Option<u8>,
    /// `x_cache`.
    pub cache: CachePolicy,
}

/// The values a sampling field can have, in a request or as the server's default for it.
pub(crate) struct Range {
    pub says: &'static str,
    pub holds: fn(f64) -> bool,
}

pub(crate) const TEMPERATURE: Range = Range { says: "in [0, 2]", holds: |t| (0.0..=2.0).contains(&t) };
pub(crate) const TOP_P: Range = Range { says: "in (0, 1]", holds: |p| p > 0.0 && p <= 1.0 };
pub(crate) const MIN_P: Range = Range { says: "in [0, 1)", holds: |p| (0.0..1.0).contains(&p) };
const PENALTY: Range = Range { says: "in [-2, 2]", holds: |p| (-2.0..=2.0).contains(&p) };
const REPETITION_PENALTY: Range = Range { says: "greater than 0", holds: |p| p > 0.0 && p.is_finite() };

/// A refusal of the template's reader or renderer as the API says it: a media part is
/// `unsupported_content`, a control token the served tokenizer lacks is `unsupported_parameter`,
/// anything else is an `invalid_value` of `param`.
pub(crate) fn template_error(param: &str, e: TemplateError) -> ApiError {
    match e.kind {
        ErrorKind::Unsupported => ApiError::unsupported_content(param, e.message),
        ErrorKind::Tokenizer => {
            ApiError { param: None, ..ApiError::unsupported_parameter(param, format!("the served model cannot render this request: {}", e.message)) }
        }
        _ => ApiError::invalid_value(param, e.message),
    }
}

impl ChatRequest {
    /// Parses and validates a request body.
    pub fn parse(body: &[u8], limits: &Limits<'_>) -> Result<ChatRequest, ApiError> {
        let text = std::str::from_utf8(body).map_err(|e| ApiError::invalid_json(format!("body is not UTF-8: {e}")))?;
        let v = match pyjson::parse(text) {
            Ok(v) => v,
            Err(e @ ParseError::Syntax { .. }) => return Err(ApiError::invalid_json(format!("body is not JSON: {e}"))),
            Err(e @ ParseError::TooDeep) => return Err(ApiError::invalid_json(format!("body is {e}"))),
        };
        let Value::Object(mut fields) = v else {
            return Err(ApiError::invalid_json(format!("body must be a JSON object, not {}", article(&v))));
        };
        // JSON null is an unset field.
        let get = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, value)| value).filter(|value| !value.is_null());

        let model = match get("model") {
            Some(Value::Str(m)) => m.clone(),
            Some(other) => return Err(ApiError::invalid_value("model", format!("`model` must be a string, not {}", article(other)))),
            None => return Err(ApiError::invalid_value("model", "`model` is required")),
        };
        if !limits.served.contains(&model) {
            return Err(ApiError::model_not_found(&model, limits.served));
        }
        if limits.strict {
            if let Some((unknown, _)) = fields.iter().find(|(k, _)| !FIELDS.contains(&k.as_str())) {
                return Err(ApiError::unsupported_parameter(unknown, format!("unknown field `{unknown}` (the server runs with --strict-requests)")));
            }
        }
        match get("n") {
            None => {}
            Some(n) => match integer(n) {
                Some(1) => {}
                Some(_) => return Err(ApiError::n_not_supported()),
                None => return Err(ApiError::invalid_value("n", format!("`n` must be an integer, not {}", article(n)))),
            },
        }
        if let Some(format) = get("response_format") {
            match format.get("type").and_then(Value::as_str) {
                Some("text") => {}
                Some(t @ ("json_object" | "json_schema")) => {
                    return Err(ApiError::unsupported_parameter("response_format", format!("response_format type {t:?} is not supported; only \"text\" is")))
                }
                _ => {
                    return Err(ApiError::invalid_value(
                        "response_format",
                        "`response_format` must be an object with a `type`; only {\"type\": \"text\"} is supported",
                    ))
                }
            }
        }
        let int = |key: &'static str| match get(key) {
            None => Ok(None),
            Some(x) => integer(x).map(Some).ok_or_else(|| ApiError::invalid_value(key, format!("`{key}` must be an integer, not {}", article(x)))),
        };
        let boolean = |key: &'static str| match get(key) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(x) => Err(ApiError::invalid_value(key, format!("`{key}` must be a boolean, not {}", article(x)))),
        };
        let ranged = |key: &'static str, range: &Range| match get(key) {
            None => Ok(None),
            Some(x) => match number(x) {
                Some(f) if (range.holds)(f) => Ok(Some(f as f32)),
                _ => Err(ApiError::invalid_value(key, format!("`{key}` must be a number {}", range.says))),
            },
        };

        let max_tokens = match (int("max_completion_tokens")?, int("max_tokens")?) {
            (Some(n), _) => Some(("max_completion_tokens", n)),
            (None, Some(n)) => Some(("max_tokens", n)),
            (None, None) => None,
        };
        let max_tokens = match max_tokens {
            Some((_, n)) if n >= 1 => Some(n.min(u32::MAX as i128) as u32),
            Some((name, _)) => return Err(ApiError::invalid_value(name, format!("`{name}` must be at least 1"))),
            None => None,
        };
        let temperature = ranged("temperature", &TEMPERATURE)?;
        let top_p = ranged("top_p", &TOP_P)?;
        let min_p = ranged("min_p", &MIN_P)?;
        let top_k = match int("top_k")? {
            Some(k) if k >= 0 => Some(k.min(u32::MAX as i128) as u32),
            Some(_) => return Err(ApiError::invalid_value("top_k", "`top_k` must be an integer ≥ 0 (0 turns it off)")),
            None => None,
        };
        // Any integer is a seed: it is taken modulo 2^64.
        let seed = int("seed")?.map(|s| s as u64);
        let stop = stop(get("stop"))?;
        let stream = boolean("stream")?.unwrap_or(false);
        let include_usage = match get("stream_options") {
            None => false,
            Some(options @ Value::Object(_)) => match options.get("include_usage") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(x) => {
                    return Err(ApiError::invalid_value(
                        "stream_options.include_usage",
                        format!("`stream_options.include_usage` must be a boolean, not {}", article(x)),
                    ))
                }
            },
            Some(other) => return Err(ApiError::invalid_value("stream_options", format!("`stream_options` must be an object, not {}", article(other)))),
        };
        let parallel_tool_calls = boolean("parallel_tool_calls")?.unwrap_or(true);
        let reasoning_effort = match get("reasoning_effort") {
            None => None,
            Some(e) => Some(
                e.as_str()
                    .and_then(ReasoningEffort::parse)
                    .ok_or_else(|| ApiError::invalid_value("reasoning_effort", "`reasoning_effort` must be \"none\", \"low\", \"high\" or \"max\""))?,
            ),
        };
        let top_logprobs = match int("top_logprobs")? {
            Some(n) if (0..=20).contains(&n) => Some(n as u8),
            Some(_) => return Err(ApiError::invalid_value("top_logprobs", "`top_logprobs` must be an integer in [0, 20]")),
            None => None,
        };
        let logprobs = match (boolean("logprobs")?.unwrap_or(false), top_logprobs) {
            (true, n) => Some(n.unwrap_or(0)),
            (false, Some(_)) => return Err(ApiError::invalid_value("top_logprobs", "`top_logprobs` needs `logprobs: true`")),
            (false, None) => None,
        };
        let logit_bias = logit_bias(get("logit_bias"), limits.vocab_size)?;
        let presence_penalty = ranged("presence_penalty", &PENALTY)?.unwrap_or(0.0);
        let frequency_penalty = ranged("frequency_penalty", &PENALTY)?.unwrap_or(0.0);
        let repetition_penalty = ranged("repetition_penalty", &REPETITION_PENALTY)?.unwrap_or(1.0);
        let mtp_k = match get("x_mtp_k") {
            None => None,
            Some(k) => match integer(k) {
                Some(k @ 0..=2) => Some(k as u8),
                _ => return Err(ApiError::invalid_value("x_mtp_k", "`x_mtp_k` must be 0, 1 or 2")),
            },
        };
        let cache = match get("x_cache") {
            None => CachePolicy::UseAndStore,
            Some(c) => match c.as_str() {
                Some("use_and_store") => CachePolicy::UseAndStore,
                Some("use_only") => CachePolicy::UseOnly,
                Some("bypass") => CachePolicy::Bypass,
                _ => return Err(ApiError::invalid_value("x_cache", "`x_cache` must be \"use_and_store\", \"use_only\" or \"bypass\"")),
            },
        };
        let prompt = conversation(&mut fields)?;
        Ok(ChatRequest {
            model,
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            seed,
            stop,
            stream,
            include_usage,
            parallel_tool_calls,
            reasoning_effort,
            logprobs,
            logit_bias,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            mtp_k,
            cache,
        })
    }
}

/// "a string", "an object": the type of a value in an error message.
fn article(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Int(_) | Value::Float(_) => "a number",
        Value::Str(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(digits) => digits.parse().ok(),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

/// An integer, or a float without a fractional part (`16.0`). An integer too long for 128 bits
/// keeps its sign and is as large as can be: every field clamps or wraps anyway.
fn integer(v: &Value) -> Option<i128> {
    match v {
        Value::Int(digits) => Some(digits.parse().unwrap_or(if digits.starts_with('-') { i128::MIN } else { i128::MAX })),
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 1e30 => Some(*f as i128),
        _ => None,
    }
}

fn stop(v: Option<&Value>) -> Result<Vec<String>, ApiError> {
    let invalid = || ApiError::invalid_value("stop", "`stop` must be a non-empty string or an array of at most 4 non-empty strings");
    let list = match v {
        None => vec![],
        Some(Value::Str(s)) => vec![s.clone()],
        Some(Value::Array(a)) if a.len() <= 4 => a.iter().map(|s| s.as_str().map(str::to_owned).ok_or_else(invalid)).collect::<Result<_, _>>()?,
        Some(_) => return Err(invalid()),
    };
    if list.iter().any(String::is_empty) {
        return Err(invalid());
    }
    Ok(list)
}

fn logit_bias(v: Option<&Value>, vocab_size: u32) -> Result<Vec<(TokenId, f32)>, ApiError> {
    let Some(v) = v else { return Ok(vec![]) };
    let Some(entries) = v.as_object() else {
        return Err(ApiError::invalid_value("logit_bias", "`logit_bias` must be an object mapping token ids to biases in [-100, 100]"));
    };
    let mut out = Vec::with_capacity(entries.len());
    for (k, bias) in entries {
        let id = k.parse::<u32>().ok().filter(|&id| id < vocab_size);
        let bias = number(bias).filter(|b| (-100.0..=100.0).contains(b));
        match (id, bias) {
            (Some(id), Some(bias)) => out.push((id, bias as f32)),
            (None, _) => return Err(ApiError::invalid_value("logit_bias", format!("`logit_bias` key {k:?} is not a token id below {vocab_size}"))),
            (_, None) => return Err(ApiError::invalid_value("logit_bias", format!("`logit_bias[{k}]` must be a number in [-100, 100]"))),
        }
    }
    Ok(out)
}

/// The fields that decide the prompt, read by the template's request reader. It is given one
/// field at a time, so that a refusal names its field; the values are moved out of the body, not
/// copied.
fn conversation(fields: &mut Vec<(String, Value)>) -> Result<template::ChatRequest, ApiError> {
    let mut take = |key: &str| fields.iter().position(|(k, _)| k == key).map(|at| fields.swap_remove(at).1).filter(|value| !value.is_null());
    let read = |members: Vec<(String, Value)>| template::ChatRequest::from_value(&Value::Object(members));
    let no_messages = || ("messages".to_owned(), Value::Array(Vec::new()));

    let messages = match take("messages") {
        Some(Value::Array(list)) if !list.is_empty() => Value::Array(list),
        Some(Value::Array(_)) => return Err(ApiError::invalid_value("messages", "`messages` must not be empty")),
        Some(other) => return Err(ApiError::invalid_value("messages", format!("`messages` must be an array, not {}", article(&other)))),
        None => return Err(ApiError::invalid_value("messages", "`messages` is required")),
    };
    let mut members = vec![("messages".to_owned(), messages)];
    match take("continue_final_message") {
        None => {}
        Some(flag @ Value::Bool(_)) => members.push(("continue_final_message".to_owned(), flag)),
        Some(other) => {
            return Err(ApiError::invalid_value("continue_final_message", format!("`continue_final_message` must be a boolean, not {}", article(&other))))
        }
    }
    // Of the messages alone, only `continue_final_message` can be refused for their structure.
    let messages = read(members)
        .map_err(|e| template_error(if e.kind == ErrorKind::InvalidMessageStructure { "continue_final_message" } else { "messages" }, e))?
        .messages;

    let tools = match take("tools") {
        None => None,
        Some(list @ Value::Array(_)) => read(vec![no_messages(), ("tools".to_owned(), list)]).map_err(|e| template_error("tools", e))?.tools,
        Some(other) => return Err(ApiError::invalid_value("tools", format!("`tools` must be an array, not {}", article(&other)))),
    };
    let tool_choice = match take("tool_choice") {
        None => ToolChoice::Auto,
        Some(choice) => read(vec![no_messages(), ("tool_choice".to_owned(), choice)]).map_err(|e| template_error("tool_choice", e))?.tool_choice,
    };
    // §6.5: a forced call needs the tool it forces.
    let declared = tools.as_deref().unwrap_or(&[]);
    match &tool_choice {
        ToolChoice::Required if declared.is_empty() => return Err(ApiError::invalid_value("tool_choice", "`tool_choice: \"required\"` needs `tools`")),
        ToolChoice::Named(name) if !declared.iter().any(|t| t.name == *name) => {
            return Err(ApiError::invalid_value("tool_choice", format!("`tool_choice` names the function {name:?}, which is not in `tools`")))
        }
        _ => {}
    }
    // What a response cannot be the continuation of: the parser would have no call to attach the
    // arguments to.
    if let Some(Message::Assistant { tool_calls: Some(calls), prefix: true, .. }) = messages.last() {
        if !calls.is_empty() {
            return Err(ApiError::invalid_value("messages", "a prefix message cannot have `tool_calls`"));
        }
    }
    Ok(template::ChatRequest { messages, tools, tool_choice, reasoning_effort: None, response_format: ResponseFormat::Text })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::{Chunk, Content, Tool};

    fn served() -> Vec<String> {
        vec!["spark".into(), "nemochonk-nano".into()]
    }

    fn parse_with(body: &str, strict: bool) -> Result<ChatRequest, ApiError> {
        let served = served();
        ChatRequest::parse(body.as_bytes(), &Limits { served: &served, strict, vocab_size: 512 })
    }

    fn parse(body: &str) -> Result<ChatRequest, ApiError> {
        parse_with(body, false)
    }

    /// A minimal valid request with extra top-level fields spliced in.
    fn with(extra: &str) -> Result<ChatRequest, ApiError> {
        parse(&format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], {extra}}}"#))
    }

    fn rejected(r: Result<ChatRequest, ApiError>) -> (u16, &'static str, Option<String>) {
        let e = r.expect_err("the request should be rejected");
        (e.status.as_u16(), e.code, e.param)
    }

    fn invalid(param: &str) -> (u16, &'static str, Option<String>) {
        (400, "invalid_value", Some(param.to_owned()))
    }

    fn text(s: &str) -> Content {
        Content::Text(s.to_owned())
    }

    #[test]
    fn a_minimal_request_gets_the_documented_defaults() {
        let r = parse(r#"{"model": "nemochonk-nano", "messages": [{"role": "user", "content": "hi"}]}"#).unwrap();
        assert_eq!(r.prompt.messages, vec![Message::User { content: text("hi") }]);
        assert_eq!((r.prompt.tools.clone(), r.prompt.tool_choice.clone(), r.prompt.reasoning_effort.clone()), (None, ToolChoice::Auto, None));
        assert_eq!(r.prompt.response_format, ResponseFormat::Text);
        assert_eq!((r.max_tokens, r.temperature, r.top_p, r.top_k, r.min_p, r.seed), (None, None, None, None, None, None));
        assert!(r.stop.is_empty() && !r.stream && !r.include_usage && r.logit_bias.is_empty());
        assert_eq!((r.parallel_tool_calls, r.reasoning_effort, r.logprobs), (true, None, None));
        assert_eq!((r.presence_penalty, r.frequency_penalty, r.repetition_penalty), (0.0, 0.0, 1.0));
        assert_eq!((r.mtp_k, r.cache), (None, CachePolicy::UseAndStore));
        // JSON null is an unset field.
        let nulls = r#""max_tokens": null, "temperature": null, "stop": null, "tools": null, "tool_choice": null, "seed": null, "stream": null,
                       "stream_options": null, "logit_bias": null, "reasoning_effort": null, "n": null, "response_format": null,
                       "continue_final_message": null, "x_cache": null"#;
        assert_eq!(with(nulls).unwrap(), with(r#""user": "u""#).unwrap());
    }

    #[test]
    fn body_and_model_errors() {
        assert_eq!(rejected(parse("{not json")), (400, "invalid_json", None));
        assert_eq!(rejected(parse("[1, 2]")), (400, "invalid_json", None));
        assert_eq!(rejected(parse("")), (400, "invalid_json", None));
        let served = served();
        let limits = Limits { served: &served, strict: false, vocab_size: 512 };
        assert_eq!(rejected(ChatRequest::parse(b"{\"model\": \"\xff\"}", &limits)), (400, "invalid_json", None));
        let deep = format!(r#"{{"model": "spark", "messages": {}{}}}"#, "[".repeat(300), "]".repeat(300));
        assert_eq!(rejected(parse(&deep)), (400, "invalid_json", None));
        assert_eq!(rejected(parse(r#"{"messages": []}"#)), invalid("model"));
        assert_eq!(rejected(parse(r#"{"model": 3, "messages": []}"#)), invalid("model"));
        assert_eq!(rejected(parse(r#"{"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}"#)), (404, "model_not_found", Some("model".into())));
    }

    #[test]
    fn every_scalar_field_is_parsed_and_range_checked() {
        let r = with(
            r#""max_tokens": 9, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "seed": 42, "stream": true,
               "stream_options": {"include_usage": true}, "parallel_tool_calls": false, "reasoning_effort": "low", "logprobs": true, "top_logprobs": 5,
               "logit_bias": {"17": -100, "300": 2.5}, "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1,
               "n": 1, "response_format": {"type": "text"}, "user": "u", "metadata": {"a": "b"}, "store": false, "x_mtp_k": 1, "x_cache": "use_only""#,
        )
        .unwrap();
        assert_eq!((r.max_tokens, r.temperature, r.top_p, r.top_k, r.min_p, r.seed), (Some(9), Some(0.7), Some(0.9), Some(40), Some(0.05), Some(42)));
        assert!(r.stream && r.include_usage && !r.parallel_tool_calls);
        assert_eq!((r.reasoning_effort, r.logprobs, r.logit_bias.clone()), (Some(ReasoningEffort::Low), Some(5), vec![(17, -100.0), (300, 2.5)]));
        assert_eq!((r.presence_penalty, r.frequency_penalty, r.repetition_penalty, r.mtp_k, r.cache), (0.5, -0.5, 1.1, Some(1), CachePolicy::UseOnly));
        // The effort reaches the prompt through the server's default, not here.
        assert_eq!(r.prompt.reasoning_effort, None);
        // `max_completion_tokens` wins over the deprecated `max_tokens`.
        assert_eq!(with(r#""max_tokens": 9, "max_completion_tokens": 4"#).unwrap().max_tokens, Some(4));
        // `logprobs` alone asks for no alternatives; integral floats are integers.
        assert_eq!(with(r#""logprobs": true"#).unwrap().logprobs, Some(0));
        assert_eq!(with(r#""max_tokens": 16.0, "seed": -1"#).map(|r| (r.max_tokens, r.seed)).unwrap(), (Some(16), Some(u64::MAX)));
        // Integers of any length: the count is clamped, the seed wraps.
        let huge =
            with(r#""max_tokens": 123456789012345678901234567890123456789012345678901234567890, "seed": 18446744073709551617, "top_k": 99999999999"#).unwrap();
        assert_eq!((huge.max_tokens, huge.seed, huge.top_k), (Some(u32::MAX), Some(1), Some(u32::MAX)));
        // The ends of every range.
        for ok in [
            r#""temperature": 0"#,
            r#""temperature": 2"#,
            r#""top_p": 1"#,
            r#""top_p": 0.0001"#,
            r#""top_k": 0"#,
            r#""min_p": 0"#,
            r#""min_p": 0.999"#,
            r#""top_logprobs": 20, "logprobs": true"#,
            r#""presence_penalty": -2, "frequency_penalty": 2"#,
            r#""x_mtp_k": 0"#,
            r#""x_mtp_k": 2"#,
            r#""x_cache": "bypass""#,
            r#""x_cache": "use_and_store""#,
            r#""reasoning_effort": "none""#,
            r#""reasoning_effort": "max""#,
            r#""reasoning_effort": "high""#,
        ] {
            assert!(with(ok).is_ok(), "{ok}");
        }
        for (bad, param) in [
            (r#""max_tokens": 0"#, "max_tokens"),
            (r#""max_tokens": "many""#, "max_tokens"),
            (r#""max_tokens": 1.5"#, "max_tokens"),
            (r#""max_completion_tokens": -3"#, "max_completion_tokens"),
            (r#""temperature": 2.01"#, "temperature"),
            (r#""temperature": -0.1"#, "temperature"),
            (r#""temperature": "hot""#, "temperature"),
            (r#""temperature": NaN"#, "temperature"),
            (r#""top_p": 0"#, "top_p"),
            (r#""top_p": 1.5"#, "top_p"),
            (r#""top_k": -1"#, "top_k"),
            (r#""top_k": 2.5"#, "top_k"),
            (r#""min_p": 1"#, "min_p"),
            (r#""min_p": -0.1"#, "min_p"),
            (r#""seed": "abc""#, "seed"),
            (r#""seed": 1.5"#, "seed"),
            (r#""stream": "yes""#, "stream"),
            (r#""stream_options": true"#, "stream_options"),
            (r#""stream_options": {"include_usage": 1}"#, "stream_options.include_usage"),
            (r#""parallel_tool_calls": 1"#, "parallel_tool_calls"),
            (r#""reasoning_effort": "medium""#, "reasoning_effort"),
            (r#""reasoning_effort": 3"#, "reasoning_effort"),
            (r#""logprobs": 1"#, "logprobs"),
            (r#""top_logprobs": 21, "logprobs": true"#, "top_logprobs"),
            (r#""top_logprobs": 3"#, "top_logprobs"),
            (r#""logit_bias": [1]"#, "logit_bias"),
            (r#""logit_bias": {"abc": 1}"#, "logit_bias"),
            (r#""logit_bias": {"512": 1}"#, "logit_bias"),
            (r#""logit_bias": {"5": 101}"#, "logit_bias"),
            (r#""logit_bias": {"5": "x"}"#, "logit_bias"),
            (r#""presence_penalty": 2.5"#, "presence_penalty"),
            (r#""frequency_penalty": -3"#, "frequency_penalty"),
            (r#""repetition_penalty": 0"#, "repetition_penalty"),
            (r#""repetition_penalty": Infinity"#, "repetition_penalty"),
            (r#""n": "two""#, "n"),
            (r#""response_format": "text""#, "response_format"),
            (r#""response_format": {"type": "yaml"}"#, "response_format"),
            (r#""continue_final_message": "yes""#, "continue_final_message"),
            (r#""x_mtp_k": 3"#, "x_mtp_k"),
            (r#""x_mtp_k": "2""#, "x_mtp_k"),
            (r#""x_cache": "off""#, "x_cache"),
        ] {
            assert_eq!(rejected(with(bad)), invalid(param), "{bad}");
        }
        assert_eq!(rejected(with(r#""n": 2"#)), (400, "n_not_supported", Some("n".into())));
        assert_eq!(rejected(with(r#""n": 0"#)), (400, "n_not_supported", Some("n".into())));
        for unsupported in ["json_object", "json_schema"] {
            let r = with(&format!(r#""response_format": {{"type": "{unsupported}"}}"#));
            assert_eq!(rejected(r), (400, "unsupported_parameter", Some("response_format".into())));
        }
    }

    #[test]
    fn stop_is_a_string_or_up_to_four_strings() {
        assert_eq!(with(r#""stop": "END""#).unwrap().stop, vec!["END"]);
        assert_eq!(with(r#""stop": ["a", "bc", "d", "\n\n"]"#).unwrap().stop, vec!["a", "bc", "d", "\n\n"]);
        assert!(with(r#""stop": []"#).unwrap().stop.is_empty());
        for bad in [r#""stop": ["a", "b", "c", "d", "e"]"#, r#""stop": [1]"#, r#""stop": 7"#, r#""stop": """#, r#""stop": ["a", ""]"#] {
            assert_eq!(rejected(with(bad)), invalid("stop"), "{bad}");
        }
    }

    #[test]
    fn unknown_fields_are_ignored_unless_requests_are_strict() {
        let body = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "service_tier": "auto", "user": "u"}"#;
        assert!(parse_with(body, false).is_ok());
        assert_eq!(rejected(parse_with(body, true)), (400, "unsupported_parameter", Some("service_tier".into())));
        // Every documented field passes strict mode.
        let all = FIELDS.iter().filter(|f| !matches!(**f, "model" | "messages")).map(|f| format!("\"{f}\": null")).collect::<Vec<_>>().join(", ");
        assert!(parse_with(&format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], {all}}}"#), true).is_ok());
    }

    fn messages(list: &str) -> Result<ChatRequest, ApiError> {
        parse(&format!(r#"{{"model": "spark", "messages": {list}}}"#))
    }

    #[test]
    fn the_conversation_is_read_by_the_template() {
        let r = messages(
            r#"[{"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                {"role": "assistant", "content": "c", "reasoning": "why", "tool_calls": [
                    {"id": "abc123xyz", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}}]},
                {"role": "tool", "tool_call_id": "abc123xyz", "name": "f", "content": "42"},
                {"role": "assistant", "content": "The answer", "prefix": true}]"#,
        )
        .unwrap();
        let m = &r.prompt.messages;
        assert_eq!(m.len(), 5);
        assert_eq!(m[0], Message::System { content: text("be brief") });
        assert_eq!(m[1], Message::User { content: Content::Chunks(vec![Chunk::Text("a".into()), Chunk::Text("b".into())]) });
        let Message::Assistant { content, tool_calls, prefix } = &m[2] else { panic!("{:?}", m[2]) };
        assert_eq!(content, &Some(Content::Chunks(vec![Chunk::Think { thinking: "why".into(), closed: true }, Chunk::Text("c".into())])));
        assert_eq!(tool_calls.as_ref().map(|c| (c.len(), c[0].name.as_str(), c[0].arguments.as_str())), Some((1, "f", "{\"x\":1}")));
        assert!(!prefix);
        assert_eq!(m[3], Message::Tool { content: text("42"), tool_call_id: Some("abc123xyz".into()), name: Some("f".into()) });
        assert!(matches!(&m[4], Message::Assistant { prefix: true, .. }));
        // `continue_final_message` is the request-level spelling of the same thing.
        let flagged = parse(
            r#"{"model": "spark", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The"}], "continue_final_message": true}"#,
        );
        assert!(matches!(flagged.unwrap().prompt.messages[1], Message::Assistant { prefix: true, .. }));
    }

    #[test]
    fn conversation_errors_name_their_field() {
        for (list, want) in [
            ("{}", invalid("messages")),
            ("[]", invalid("messages")),
            (r#"["hi"]"#, invalid("messages")),
            (r#"[{"content": "hi"}]"#, invalid("messages")),
            (r#"[{"role": "narrator", "content": "hi"}]"#, invalid("messages")),
            (r#"[{"role": "user"}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": null}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": 5}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": [{"text": "a"}]}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": [{"type": "text"}]}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": "a"}, {"role": "assistant", "content": "a", "reasoning": 5}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": "a"}, {"role": "assistant", "content": "a", "prefix": "yes"}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": "a"}, {"role": "assistant", "tool_calls": {}}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": "a"}, {"role": "assistant", "tool_calls": [{"function": {}}]}]"#, invalid("messages")),
            (r#"[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "thinking", "thinking": "x"}]}]"#, invalid("messages")),
            // The continuation of a tool call would have no call to belong to.
            (
                r#"[{"role": "user", "content": "a"}, {"role": "assistant", "prefix": true, "tool_calls": [{"id": "abc123xyz", "function": {"name": "f", "arguments": "{}"}}]}]"#,
                invalid("messages"),
            ),
        ] {
            assert_eq!(rejected(messages(list)), want, "{list}");
        }
        // Image, audio and file parts.
        for kind in ["image_url", "input_audio", "file", "image", "audio"] {
            let list = format!(r#"[{{"role": "user", "content": [{{"type": "text", "text": "a"}}, {{"type": "{kind}", "{kind}": {{}}}}]}}]"#);
            assert_eq!(rejected(messages(&list)), (400, "unsupported_content", Some("messages".into())), "{kind}");
        }
        let unfinished = r#"{"model": "spark", "messages": [{"role": "user", "content": "q"}], "continue_final_message": true}"#;
        assert_eq!(rejected(parse(unfinished)), invalid("continue_final_message"));
    }

    #[test]
    fn tools_and_tool_choice() {
        let tools = r#""tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "strict": true,
                          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
                        {"type": "function", "function": {"name": "now"}}]"#;
        let r = with(tools).unwrap();
        assert_eq!(r.prompt.tool_choice, ToolChoice::Auto);
        let declared = r.prompt.tools.as_deref().unwrap();
        assert_eq!((declared[0].name.as_str(), declared[0].description.as_str()), ("get_weather", "Weather"));
        assert_eq!(pyjson::dumps(&declared[0].parameters), r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}"#);
        assert_eq!(declared[1], Tool { name: "now".into(), description: String::new(), parameters: Value::Object(vec![]) });
        for (choice, want) in [
            (r#""auto""#, ToolChoice::Auto),
            (r#""none""#, ToolChoice::None),
            (r#""required""#, ToolChoice::Required),
            (r#""any""#, ToolChoice::Required),
            (r#"{"type": "function", "function": {"name": "now"}}"#, ToolChoice::Named("now".into())),
        ] {
            assert_eq!(with(&format!("{tools}, \"tool_choice\": {choice}")).unwrap().prompt.tool_choice, want, "{choice}");
        }
        // Without tools there is nothing to choose, and nothing wrong with saying so.
        assert!(with(r#""tool_choice": "auto""#).is_ok() && with(r#""tool_choice": "none""#).is_ok());
        assert_eq!(with(r#""tools": [], "tool_choice": "auto""#).unwrap().prompt.tools, Some(vec![]));
        for (bad, param) in [
            (r#""tools": {}"#, "tools"),
            (r#""tools": ["f"]"#, "tools"),
            (r#""tools": [{"type": "retrieval", "function": {"name": "f"}}]"#, "tools"),
            (r#""tools": [{"type": "function"}]"#, "tools"),
            (r#""tools": [{"type": "function", "function": {"description": "x"}}]"#, "tools"),
            (r#""tools": [{"type": "function", "function": {"name": "f", "description": 1}}]"#, "tools"),
            (r#""tools": [{"type": "function", "function": {"name": "f", "parameters": "x"}}]"#, "tools"),
            (r#""tool_choice": "required""#, "tool_choice"),
            (r#""tools": [], "tool_choice": "required""#, "tool_choice"),
            (r#""tool_choice": "sometimes""#, "tool_choice"),
            (r#""tool_choice": 1"#, "tool_choice"),
            (r#""tool_choice": {"type": "function"}"#, "tool_choice"),
            (r#""tool_choice": {"type": "tool", "function": {"name": "now"}}"#, "tool_choice"),
        ] {
            assert_eq!(rejected(with(bad)), invalid(param), "{bad}");
        }
        let unknown = format!(r#"{tools}, "tool_choice": {{"type": "function", "function": {{"name": "missing"}}}}"#);
        assert_eq!(rejected(with(&unknown)), invalid("tool_choice"));
    }
}

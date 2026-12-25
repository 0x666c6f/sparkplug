//! The requests of the generating endpoints (API_AND_CLI.md §6.1): every field parsed and
//! range-checked, or the §6.9 error that names the field.
//!
//! The body is read by the template's own JSON reader (Python's rules: key order kept,
//! integers exact), into [`Fields`]. What the endpoints have in common is [`Common`]; the request of
//! `POST /v1/chat/completions` is [`ChatRequest`]. The fields that decide its prompt — `messages`,
//! `tools`, `tool_choice` — are converted by the template's request reader, which follows
//! `mistral_common` and is held to the T-TOK golden corpus, or go to the renderer of the model's own
//! chat format; everything else is the server's and is checked here.
use std::collections::HashSet;
use std::time::Duration;

use sparkplug_core::ids::TokenId;
use sparkplug_core::{CacheKey, CachePolicy, CachePriority, CacheRetention, SamplingParams};

use crate::chat::fresh_seed;
use crate::errors::ApiError;
use crate::pictures::Pictures;
use crate::prompt::Conversation;
use crate::response_format;
use crate::template::pyjson::{self, ParseError, Value};
use crate::template::{self, ErrorKind, Grammar, Message, NativeRequest, ResponseFormat, TemplateError, ToolChoice};
use crate::ServerConfig;

/// What validation needs to know about the server.
#[derive(Debug, Clone, Copy)]
pub struct Limits<'a> {
    /// `--served-model-name`.
    pub served: &'a [String],
    /// `--strict-requests`: unknown fields are errors.
    pub strict: bool,
    pub openai_effort_aliases: bool,
    pub vocab_size: u32,
    /// The model's chat format, if it has one of its own.
    pub grammar: Option<Grammar>,
    /// Reads the pictures of messages, if the engine takes any.
    pub(crate) pictures: Option<&'a Pictures>,
}

/// The fields every generating endpoint has. `user`, `metadata` and `store` are accepted and have no
/// effect.
pub(crate) const COMMON_FIELDS: &[&str] = &[
    "model",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "ignore_eos",
    "stream",
    "stream_options",
    "logit_bias",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "user",
    "metadata",
    "store",
    "prompt_cache_key",
    "prompt_cache_retention",
    "x_mtp_k",
    "x_cache",
    "x_cache_priority",
    "x_cache_ttl_s",
];

/// The rest of the chat request table, and `continue_final_message`, which the template's reader
/// honours as `mistral_common` does (it marks the last message as a prefix). Anything else is
/// ignored, or rejected with `--strict-requests`.
pub(crate) const CHAT_FIELDS: &[&str] = &[
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "x_named_tool_only",
    "reasoning_effort",
    "logprobs",
    "top_logprobs",
    "n",
    "response_format",
    "x_exact_schema_numbers",
    "prediction",
    "continue_final_message",
];

/// What a chat format of a model's own has besides: the switches of its template, as vLLM takes them.
pub(crate) const NATIVE_FIELDS: &[&str] = &["chat_template_kwargs"];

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

/// The values a sampling field can have, in a request or as the server's default for it.
pub(crate) struct Range {
    pub says: &'static str,
    pub holds: fn(f64) -> bool,
}

impl Range {
    /// A number of this range for the engine. What an `f32` cannot tell from zero is zero only if that is in the
    /// range, and what is beyond the largest one is not infinite.
    fn narrow(&self, f: f64) -> f32 {
        let near = f as f32;
        if (self.holds)(near.into()) {
            near
        } else {
            near.clamp(f32::MIN_POSITIVE, f32::MAX)
        }
    }
}

pub(crate) const TEMPERATURE: Range = Range { says: "in [0, 2]", holds: |t| (0.0..=2.0).contains(&t) };
pub(crate) const TOP_P: Range = Range { says: "in (0, 1]", holds: |p| p > 0.0 && p <= 1.0 };
pub(crate) const MIN_P: Range = Range { says: "in [0, 1)", holds: |p| (0.0..1.0).contains(&p) };
const PENALTY: Range = Range { says: "in [-2, 2]", holds: |p| (-2.0..=2.0).contains(&p) };
const REPETITION_PENALTY: Range = Range { says: "greater than 0", holds: |p| p > 0.0 && p.is_finite() };

/// A refusal of the template's reader or renderer as the API says it: a media part is
/// `unsupported_content`, a control token the served tokenizer lacks and a thing the model's format has
/// no place for are `unsupported_parameter`, anything else is an `invalid_value` of `param`.
pub(crate) fn template_error(param: &str, e: TemplateError) -> ApiError {
    match e.kind {
        ErrorKind::Unsupported => ApiError::unsupported_content(param, e.message),
        ErrorKind::Busy => ApiError::memory_full(e.message),
        ErrorKind::Unserved => ApiError::unsupported_parameter(param, e.message),
        ErrorKind::Tokenizer => {
            ApiError { param: None, ..ApiError::unsupported_parameter(param, format!("the served model cannot render this request: {}", e.message)) }
        }
        _ => ApiError::invalid_value(param, e.message),
    }
}

/// The fields of a request body. JSON null is an unset field.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Fields(Vec<(String, Value)>);

impl Fields {
    /// The members of an object that is not the whole body.
    pub fn of(members: Vec<(String, Value)>) -> Fields {
        Fields(members)
    }

    pub fn read(body: &[u8]) -> Result<Fields, ApiError> {
        Self::parse(body, false)
    }

    /// Keep decimal literals only on request. The flag itself follows the same last-key-wins rule.
    pub fn read_with_schema(body: &[u8]) -> Result<Fields, ApiError> {
        let fields = Self::read(body)?;
        if fields.boolean("x_exact_schema_numbers")?.unwrap_or(false) {
            drop(fields);
            Self::parse(body, true)
        } else {
            Ok(fields)
        }
    }

    fn parse(body: &[u8], decimals: bool) -> Result<Fields, ApiError> {
        let text = std::str::from_utf8(body).map_err(|e| ApiError::invalid_json(format!("body is not UTF-8: {e}")))?;
        match pyjson::parse_with_decimals(text, decimals) {
            Ok(Value::Object(fields)) => Ok(Fields(fields)),
            Ok(v) => Err(ApiError::invalid_json(format!("body must be a JSON object, not {}", article(&v)))),
            Err(e @ ParseError::Syntax { .. }) => Err(ApiError::invalid_json(format!("body is not JSON: {e}"))),
            Err(e @ ParseError::TooDeep) => Err(ApiError::invalid_json(format!("body is {e}"))),
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, value)| value).filter(|value| !value.is_null())
    }

    /// Moves a value out: a conversation is not copied.
    pub fn take(&mut self, key: &str) -> Option<Value> {
        self.0.iter().position(|(k, _)| k == key).map(|at| self.0.swap_remove(at).1).filter(|value| !value.is_null())
    }

    /// `model`, if it is there: one of the served names.
    pub fn model(&self, limits: &Limits<'_>) -> Result<Option<String>, ApiError> {
        match self.string("model")? {
            Some(model) if !limits.served.iter().any(|served| served == model) => Err(ApiError::model_not_found(model, limits.served)),
            model => Ok(model.map(str::to_owned)),
        }
    }

    /// A field that is in none of the lists is ignored, or an error with `--strict-requests`. One that asks for an
    /// answer of a certain form is always an error: that has another name in this endpoint, or none, and nobody
    /// would keep it.
    pub fn only(&self, limits: &Limits<'_>, known: &[&[&str]]) -> Result<(), ApiError> {
        let mut unknown = self.0.iter().filter(|(k, _)| !known.iter().any(|list| list.contains(&k.as_str())));
        if limits.strict {
            return unknown.next().map_or(Ok(()), |(unknown, _)| {
                Err(ApiError::unsupported_parameter(unknown, format!("unknown field `{unknown}` (the server runs with --strict-requests)")))
            });
        }
        let form = unknown.find_map(|(name, value)| match name.as_str() {
            "response_format" => is_json(value).then_some("response_format"),
            "text" => value.get("format").is_some_and(is_json).then_some("text.format"),
            // As Anthropic's API had it before `output_config.format`.
            "output_format" => is_json(value).then_some("output_format"),
            // As vLLM, SGLang and llama.cpp have it.
            "guided_json" | "guided_regex" | "guided_choice" | "guided_grammar" | "structured_outputs" | "regex" | "ebnf" | "grammar" | "json_schema" => {
                (!value.is_null()).then_some(name.as_str())
            }
            _ => None,
        });
        form.map_or(Ok(()), |name| Err(no_such_form(name)))
    }

    pub fn string(&self, key: &str) -> Result<Option<&str>, ApiError> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Str(s)) => Ok(Some(s)),
            Some(x) => Err(ApiError::invalid_value(key, format!("`{key}` must be a string, not {}", article(x)))),
        }
    }

    pub fn int(&self, key: &str) -> Result<Option<i128>, ApiError> {
        match self.get(key) {
            None => Ok(None),
            Some(x) => integer(x).map(Some).ok_or_else(|| ApiError::invalid_value(key, format!("`{key}` must be an integer, not {}", article(x)))),
        }
    }

    pub fn boolean(&self, key: &str) -> Result<Option<bool>, ApiError> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(x) => Err(ApiError::invalid_value(key, format!("`{key}` must be a boolean, not {}", article(x)))),
        }
    }

    fn ranged(&self, key: &str, range: &Range) -> Result<Option<f32>, ApiError> {
        match self.get(key) {
            None => Ok(None),
            Some(x) => match number(x) {
                Some(f) if (range.holds)(f) => Ok(Some(range.narrow(f))),
                _ => Err(ApiError::invalid_value(key, format!("`{key}` must be a number {}", range.says))),
            },
        }
    }

    /// A budget of tokens: at least one, and as large as anybody likes.
    pub fn budget(&self, key: &str) -> Result<Option<u32>, ApiError> {
        match self.int(key)? {
            None => Ok(None),
            Some(n) if n >= 1 => Ok(Some(n.min(u32::MAX as i128) as u32)),
            Some(_) => Err(ApiError::invalid_value(key, format!("`{key}` must be at least 1"))),
        }
    }

    /// How many alternatives per token: up to 20.
    pub fn alternatives(&self, key: &str) -> Result<Option<u8>, ApiError> {
        match self.int(key)? {
            None => Ok(None),
            Some(n) if (0..=20).contains(&n) => Ok(Some(n as u8)),
            Some(_) => Err(ApiError::invalid_value(key, format!("`{key}` must be an integer in [0, 20]"))),
        }
    }

    /// `stream_options.include_usage`.
    pub fn include_usage(&self) -> Result<bool, ApiError> {
        match self.get("stream_options") {
            None => Ok(false),
            Some(options @ Value::Object(_)) => match options.get("include_usage") {
                None | Some(Value::Null) => Ok(false),
                Some(Value::Bool(b)) => Ok(*b),
                Some(x) => Err(ApiError::invalid_value(
                    "stream_options.include_usage",
                    format!("`stream_options.include_usage` must be a boolean, not {}", article(x)),
                )),
            },
            Some(other) => Err(ApiError::invalid_value("stream_options", format!("`stream_options` must be an object, not {}", article(other)))),
        }
    }
}

/// Whether a format asks for more than a text.
pub(crate) fn is_json(format: &Value) -> bool {
    !format.is_null() && format.get("type").and_then(Value::as_str) != Some("text")
}

/// The refusal of a field that asks for an answer of a certain form, in an endpoint that holds none to one.
pub(crate) fn no_such_form(name: &str) -> ApiError {
    let message =
        format!("this endpoint has no `{name}`: a chat has `response_format`, a response has `text.format`, and a message has `output_config.format`");
    ApiError::unsupported_parameter(name, message)
}

/// What every generating endpoint asks for, whatever its prompt and its answer look like.
#[derive(Debug, Clone, PartialEq)]
pub struct Common {
    pub model: String,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    /// The answer has as many tokens as its budget allows, whatever the model says: for measurements.
    pub ignore_eos: bool,
    pub stream: bool,
    pub logit_bias: Vec<(TokenId, f32)>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    /// `x_mtp_k`.
    pub mtp_k: Option<u8>,
    /// `x_cache`.
    pub cache: CachePolicy,
    /// `prompt_cache_key`, `prompt_cache_retention`, `x_cache_priority` and `x_cache_ttl_s`: for how long and
    /// beside whom the state of the request is worth keeping. The pool bounds what it grants.
    pub retention: CacheRetention,
}

impl Common {
    /// Reads the fields the endpoints share, after a look at the names of all of them: `fields` are
    /// the endpoint's own.
    pub(crate) fn read(body: &Fields, limits: &Limits<'_>, fields: &[&[&str]]) -> Result<Common, ApiError> {
        let model = body.model(limits)?.ok_or_else(|| ApiError::invalid_value("model", "`model` is required"))?;
        body.only(limits, &[&[COMMON_FIELDS][..], fields].concat())?;
        let top_k = match body.int("top_k")? {
            Some(k) if k >= 0 => Some(k.min(u32::MAX as i128) as u32),
            Some(_) => return Err(ApiError::invalid_value("top_k", "`top_k` must be an integer ≥ 0 (0 turns it off)")),
            None => None,
        };
        let mtp_k = match body.get("x_mtp_k") {
            None => None,
            Some(k) => match integer(k) {
                Some(k @ 0..=2) => Some(k as u8),
                _ => return Err(ApiError::invalid_value("x_mtp_k", "`x_mtp_k` must be 0, 1 or 2")),
            },
        };
        let cache = match body.get("x_cache") {
            None => CachePolicy::UseAndStore,
            Some(c) => match c.as_str() {
                Some("use_and_store") => CachePolicy::UseAndStore,
                Some("use_only") => CachePolicy::UseOnly,
                Some("bypass") => CachePolicy::Bypass,
                _ => return Err(ApiError::invalid_value("x_cache", "`x_cache` must be \"use_and_store\", \"use_only\" or \"bypass\"")),
            },
        };
        Ok(Common {
            model,
            temperature: body.ranged("temperature", &TEMPERATURE)?,
            top_p: body.ranged("top_p", &TOP_P)?,
            top_k,
            min_p: body.ranged("min_p", &MIN_P)?,
            // Any integer is a seed: it is taken modulo 2^64.
            seed: body.int("seed")?.map(|s| s as u64),
            stop: stop(body.get("stop"))?,
            ignore_eos: body.boolean("ignore_eos")?.unwrap_or(false),
            stream: body.boolean("stream")?.unwrap_or(false),
            logit_bias: logit_bias(body.get("logit_bias"), limits.vocab_size)?,
            presence_penalty: body.ranged("presence_penalty", &PENALTY)?.unwrap_or(0.0),
            frequency_penalty: body.ranged("frequency_penalty", &PENALTY)?.unwrap_or(0.0),
            repetition_penalty: body.ranged("repetition_penalty", &REPETITION_PENALTY)?.unwrap_or(1.0),
            mtp_k,
            cache,
            retention: retention(body)?,
        })
    }

    /// How the tokens are drawn: the request's values, else the server's defaults, and a fresh seed for
    /// a request that names none. Without the `logit_bias`, which is not copied for every prompt.
    pub(crate) fn sampling(&self, cfg: &ServerConfig) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature.unwrap_or(cfg.default_temperature),
            top_p: self.top_p.unwrap_or(cfg.default_top_p),
            top_k: self.top_k.unwrap_or(0),
            min_p: self.min_p.unwrap_or(cfg.default_min_p),
            seed: self.seed.unwrap_or_else(fresh_seed),
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            logit_bias: vec![],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub common: Common,
    /// What decides the prompt: the conversation, the tools, the tool choice and the reasoning effort.
    pub prompt: Conversation,
    /// How many answers to the conversation: 1 to [`MOST_CHOICES`].
    pub n: usize,
    /// `max_completion_tokens`, else `max_tokens`: the budget of each answer.
    pub max_tokens: Option<u32>,
    pub include_usage: bool,
    pub parallel_tool_calls: bool,
    /// `x_named_tool_only`: every call is of the function that `tool_choice` names, not just the first.
    pub named_tool_only: bool,
    /// `Some(n)`: return log-probabilities with the `n` most likely alternatives per token.
    pub logprobs: Option<u8>,
    /// `prediction`: what the answer probably is, for the most part. A hint for the drafter, which
    /// changes no answer. Empty: none.
    pub prediction: String,
}

impl ChatRequest {
    /// Parses and validates a request body.
    pub fn parse(body: &[u8], limits: &Limits<'_>) -> Result<ChatRequest, ApiError> {
        let mut body = Fields::read_with_schema(body)?;
        let common = Common::read(&body, limits, &[CHAT_FIELDS, limits.grammar.map_or(&[], |_| NATIVE_FIELDS)])?;
        let n = choices(&body)?;
        let max_tokens = match body.budget("max_completion_tokens")? {
            None => body.budget("max_tokens")?,
            // The deprecated name counts for nothing then, but is an integer still.
            Some(n) => body.int("max_tokens").map(|_| Some(n))?,
        };
        let logprobs = match (body.boolean("logprobs")?.unwrap_or(false), body.alternatives("top_logprobs")?) {
            (true, n) => Some(n.unwrap_or(0)),
            (false, Some(_)) => return Err(ApiError::invalid_value("top_logprobs", "`top_logprobs` needs `logprobs: true`")),
            (false, None) => None,
        };
        let include_usage = body.include_usage()?;
        let parallel_tool_calls = body.boolean("parallel_tool_calls")?.unwrap_or(true);
        let named_tool_only = body.boolean("x_named_tool_only")?.unwrap_or(false);
        let mut prediction = prediction(body.take("prediction"))?;
        // A decoded file can have spare capacity. Keep only the text while rendering the prompt.
        prediction.shrink_to_fit();
        if limits.grammar.is_none() {
            answered(body.get("messages").and_then(Value::as_array).unwrap_or_default())?;
        }
        let prompt = conversation(&mut body, limits)?;
        Ok(ChatRequest { common, prompt, n, max_tokens, include_usage, parallel_tool_calls, named_tool_only, logprobs, prediction })
    }
}

/// How long OpenAI keeps a prompt "in memory" after its last use: five to ten minutes. Here, the shorter.
const IN_MEMORY: Duration = Duration::from_secs(300);

/// What the request says about keeping its state in the prefix cache. `x_cache_ttl_s` is the more exact one and
/// wins over `prompt_cache_retention`, which is checked all the same.
fn retention(body: &Fields) -> Result<CacheRetention, ApiError> {
    let key = body.string("prompt_cache_key")?.map(|name| CacheKey::of(name.as_bytes()));
    let kept = match body.string("prompt_cache_retention")? {
        None => None,
        Some("in_memory" | "in-memory") => Some(IN_MEMORY),
        Some(said) => Some(lifetime(said).ok_or_else(|| {
            let message = "`prompt_cache_retention` must be \"in_memory\" or a time such as \"24h\", \"30m\" or \"90s\"";
            ApiError::invalid_value("prompt_cache_retention", message)
        })?),
    };
    let priority = match body.string("x_cache_priority")? {
        None | Some("normal") => CachePriority::Normal,
        Some("low") => CachePriority::Low,
        Some("high") => CachePriority::High,
        Some(_) => return Err(ApiError::invalid_value("x_cache_priority", "`x_cache_priority` must be \"low\", \"normal\" or \"high\"")),
    };
    let ttl = match body.int("x_cache_ttl_s")? {
        None => kept,
        Some(s) if s >= 0 => Some(Duration::from_secs(s.min(u32::MAX as i128) as u64)),
        Some(_) => return Err(ApiError::invalid_value("x_cache_ttl_s", "`x_cache_ttl_s` must be an integer ≥ 0, in seconds")),
    };
    Ok(CacheRetention { key, priority, ttl })
}

/// "24h", "30m", "90s", "1d": a whole number and a unit. The pool cuts what is too long, so no number is.
fn lifetime(said: &str) -> Option<Duration> {
    let (digits, unit) = [('s', 1), ('m', 60), ('h', 3_600), ('d', 86_400)].into_iter().find_map(|(u, secs)| Some((said.strip_suffix(u)?, secs)))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Digits only, so what does not parse is too large.
    Some(Duration::from_secs(digits.parse::<u32>().unwrap_or(u32::MAX) as u64 * unit))
}

/// The most choices a prompt can be given, as at OpenAI.
pub const MOST_CHOICES: usize = 128;

/// `n`: how many choices per prompt.
pub(crate) fn choices(body: &Fields) -> Result<usize, ApiError> {
    match body.int("n")? {
        None => Ok(1),
        Some(n) if (1..=MOST_CHOICES as i128).contains(&n) => Ok(n as usize),
        Some(_) => Err(ApiError::invalid_value("n", format!("`n` must be an integer in [1, {MOST_CHOICES}]"))),
    }
}

/// A list of token ids, each one of the vocabulary.
pub(crate) fn token_ids(param: &str, v: &Value, limits: &Limits<'_>) -> Result<Vec<TokenId>, ApiError> {
    let Some(list) = v.as_array() else {
        return Err(ApiError::invalid_value(param, format!("`{param}` must be an array of token ids, not {}", article(v))));
    };
    let id = |v: &Value| integer(v).filter(|id| (0..limits.vocab_size as i128).contains(id)).map(|id| id as TokenId);
    list.iter()
        .enumerate()
        .map(|(i, v)| id(v).ok_or_else(|| ApiError::invalid_value(param, format!("`{param}[{i}]` is not a token id below {}", limits.vocab_size))))
        .collect()
}

/// "a string", "an object": the type of a value in an error message.
pub(crate) fn article(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Int(_) | Value::Float(_) | Value::Decimal(..) => "a number",
        Value::Str(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(digits) => digits.parse().ok(),
        Value::Float(f) | Value::Decimal(f, _) => Some(*f),
        _ => None,
    }
}

/// An integer, or a float without a fractional part (`16.0`). An integer too long for 128 bits
/// keeps its sign and is as large as can be: every field clamps or wraps anyway.
fn integer(v: &Value) -> Option<i128> {
    match v {
        Value::Int(digits) => Some(digits.parse().unwrap_or(if digits.starts_with('-') { i128::MIN } else { i128::MAX })),
        Value::Float(f) | Value::Decimal(f, _) if f.fract() == 0.0 && f.abs() < 1e30 => Some(*f as i128),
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
    // Whether a key has zeros in front: only then can two keys be one token.
    let mut spelled = false;
    for (k, bias) in entries {
        // Digits and nothing else: `+5` is no id, though it parses as one.
        let id = k.parse::<u32>().ok().filter(|&id| id < vocab_size && k.bytes().all(|b| b.is_ascii_digit()));
        let bias = number(bias).filter(|b| (-100.0..=100.0).contains(b));
        match (id, bias) {
            (Some(id), Some(bias)) => out.push((id, bias as f32)),
            (None, _) => return Err(ApiError::invalid_value("logit_bias", format!("`logit_bias` key {k:?} is not a token id below {vocab_size}"))),
            (_, None) => return Err(ApiError::invalid_value("logit_bias", format!("`logit_bias[{k}]` must be a number in [-100, 100]"))),
        }
        spelled |= k.len() > 1 && k.starts_with('0');
    }
    // The sampler adds up the biases of a token, so what the spellings of one id add up to is held to the range of one.
    if spelled {
        let mut by_token = out.clone();
        by_token.sort_unstable_by_key(|&(id, _)| id);
        for of_one in by_token.chunk_by(|a, b| a.0 == b.0) {
            let sum: f64 = of_one.iter().map(|&(_, bias)| f64::from(bias)).sum();
            if !(-100.0..=100.0).contains(&sum) {
                let message = format!("the keys of `logit_bias` for token {} add up to {sum}: a token is biased by a number in [-100, 100]", of_one[0].0);
                return Err(ApiError::invalid_value("logit_bias", message));
            }
        }
    }
    Ok(out)
}

/// `prediction` (OpenAI's Predicted Outputs): `{"type": "content", "content": …}`, the content a
/// string or a list of text parts, which are one text.
fn prediction(v: Option<Value>) -> Result<String, ApiError> {
    let invalid = |param: &str, message: &str| Err(ApiError::invalid_value(param, message));
    let Some(v) = v else { return Ok(String::new()) };
    let Value::Object(members) = v else {
        return invalid("prediction", "`prediction` must be an object: {\"type\": \"content\", \"content\": …}");
    };
    let mut v = Fields::of(members);
    if v.get("type").and_then(Value::as_str) != Some("content") {
        return invalid("prediction.type", "`prediction.type` must be \"content\"");
    }
    match v.take("content") {
        Some(Value::Str(text)) => Ok(text),
        Some(Value::Array(parts)) => {
            let text = |part| {
                let Value::Object(members) = part else { return None };
                let mut part = Fields::of(members);
                if part.get("type")?.as_str()? != "text" {
                    return None;
                }
                let Value::Str(text) = part.take("text")? else { return None };
                Some(text)
            };
            match parts.into_iter().map(text).collect::<Option<String>>() {
                Some(text) => Ok(text),
                None => invalid("prediction.content", "every part of `prediction.content` must be {\"type\": \"text\", \"text\": …}"),
            }
        }
        _ => invalid("prediction.content", "`prediction.content` must be a string or an array of text parts"),
    }
}

/// The fields that decide the prompt: of a chat, and of whatever is turned into one.
pub(crate) fn conversation(body: &mut Fields, limits: &Limits<'_>) -> Result<Conversation, ApiError> {
    // It belongs to the prompt: a model that is to answer in JSON is told so there.
    let format = response_format::parse(body.get("response_format"))?;
    let messages = match body.take("messages") {
        Some(Value::Array(list)) if !list.is_empty() => Value::Array(list),
        Some(Value::Array(_)) => return Err(ApiError::invalid_value("messages", "`messages` must not be empty")),
        Some(other) => return Err(ApiError::invalid_value("messages", format!("`messages` must be an array, not {}", article(&other)))),
        None => return Err(ApiError::invalid_value("messages", "`messages` is required")),
    };
    match limits.grammar {
        None => mistral(messages, format, body, limits),
        Some(grammar) => native(grammar, messages, format, body),
    }
}

/// The calls in the messages of a chat that have no result: the ids of the first turn that has such calls. A turn is all
/// that the assistant says in a row, and its results are what comes before it speaks again.
///
/// The template lets them be missing for as long as the assistant has not spoken again. A server that did the same would
/// answer such a conversation once and refuse it from then on, with nothing that its client could still do about it.
pub(crate) fn unanswered(messages: &[Value]) -> Vec<&str> {
    let (mut open, mut spoken): (Vec<&str>, bool) = (vec![], false);
    let mut remaining: Option<HashSet<&str>> = None;
    for (i, message) in messages.iter().enumerate() {
        let role = message.get("role").and_then(Value::as_str);
        if role == Some("assistant") {
            if spoken && !open.is_empty() {
                break;
            }
            spoken = false;
            let calls = message.get("tool_calls").and_then(Value::as_array).unwrap_or_default();
            open.extend(calls.iter().filter_map(|call| call.get("id")?.as_str()));
            continue;
        }
        spoken = true;
        if role == Some("tool") {
            let Some(of) = message.get("tool_call_id").and_then(Value::as_str) else { continue };
            // Only a large group needs an index. Keep the list for the order and repetitions in an error.
            if open.len() <= 32 || remaining.is_none() && messages.len() - i <= 32 {
                open.retain(|id| of != *id);
            } else {
                let ids = remaining.get_or_insert_with(|| open.iter().copied().collect());
                ids.remove(of);
                if ids.is_empty() {
                    open.clear();
                    remaining = None;
                }
            }
        }
    }
    if let Some(ids) = remaining {
        open.retain(|id| ids.contains(id));
    }
    open
}

/// Refuses a chat with such calls, as OpenAI does and in the words of its error. One that ends with the assistant is told
/// something else. `/tokenize` answers nothing, and lays out whatever the template takes.
fn answered(messages: &[Value]) -> Result<(), ApiError> {
    let missing = unanswered(messages);
    let last = messages.last().and_then(|message| message.get("role")?.as_str());
    if missing.is_empty() || last == Some("assistant") {
        return Ok(());
    }
    let rule = "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.";
    let message = format!("{rule} The following tool_call_ids did not have response messages: {}", missing.join(", "));
    Err(ApiError::invalid_value("messages", message))
}

/// `tools`, if there are any to speak of.
fn tools(body: &mut Fields) -> Result<Option<Value>, ApiError> {
    match body.take("tools") {
        // It would do nothing there.
        Some(Value::Array(tools)) if tools.iter().any(|tool| tool.get("strict") == Some(&Value::Bool(true))) => {
            Err(ApiError::invalid_value("tools", "`strict` goes into the `function` of a tool"))
        }
        Some(other) if other.as_array().is_none() => Err(ApiError::invalid_value("tools", format!("`tools` must be an array, not {}", article(&other)))),
        tools => Ok(tools),
    }
}

fn no_messages() -> (String, Value) {
    ("messages".to_owned(), Value::Array(Vec::new()))
}

/// `tool_choice`. A forced call needs the tool it forces (§6.5): `declared` has its name.
fn tool_choice(body: &mut Fields, declared: &[&str]) -> Result<ToolChoice, ApiError> {
    let choice = match body.take("tool_choice") {
        None => ToolChoice::Auto,
        Some(choice) => {
            let request = Value::Object(vec![no_messages(), ("tool_choice".to_owned(), choice)]);
            template::ChatRequest::from_value(&request).map_err(|e| template_error("tool_choice", e))?.tool_choice
        }
    };
    match &choice {
        ToolChoice::Required if declared.is_empty() => Err(ApiError::invalid_value("tool_choice", "`tool_choice: \"required\"` needs `tools`")),
        ToolChoice::Named(name) if !declared.contains(&name.as_str()) => {
            Err(ApiError::invalid_value("tool_choice", format!("`tool_choice` names the function {name:?}, which is not in `tools`")))
        }
        _ => Ok(choice),
    }
}

/// A conversation for the template of this crate, read by its request reader. That is given one field
/// at a time, so that a refusal names its field; the values are moved out of the body, not copied.
fn mistral(messages: Value, response_format: ResponseFormat, body: &mut Fields, limits: &Limits<'_>) -> Result<Conversation, ApiError> {
    let read = |members: Vec<(String, Value)>| template::ChatRequest::with_pictures(&Value::Object(members), limits.pictures);
    let effort = match body.get("reasoning_effort") {
        None => None,
        Some(e) => {
            let (effort, choices) = if limits.openai_effort_aliases {
                let effort = match e.as_str() {
                    Some("minimal") => Some("low"),
                    Some("medium") => Some("high"),
                    Some("xhigh") => Some("max"),
                    other => other,
                };
                (effort, r#""none", "minimal", "low", "medium", "high", "xhigh" or "max""#)
            } else {
                (e.as_str(), r#""none", "low", "high" or "max""#)
            };
            let invalid = || ApiError::invalid_value("reasoning_effort", format!("`reasoning_effort` must be {choices}"));
            Some(effort.and_then(ReasoningEffort::parse).ok_or_else(invalid)?)
        }
    };
    let mut members = vec![("messages".to_owned(), messages)];
    if let Some(goes_on) = body.boolean("continue_final_message")? {
        members.push(("continue_final_message".to_owned(), Value::Bool(goes_on)));
    }
    // Of the messages alone, only `continue_final_message` can be refused for their structure.
    let messages = read(members)
        .map_err(|e| template_error(if e.kind == ErrorKind::InvalidMessageStructure { "continue_final_message" } else { "messages" }, e))?
        .messages;
    let tools = match tools(body)? {
        None => None,
        Some(list) => read(vec![no_messages(), ("tools".to_owned(), list)]).map_err(|e| template_error("tools", e))?.tools,
    };
    let declared: Vec<&str> = tools.iter().flatten().map(|t| t.name.as_str()).collect();
    let tool_choice = tool_choice(body, &declared)?;
    // What a response cannot be the continuation of: the parser would have no call to attach the
    // arguments to. The template makes one turn of what the assistant says in a row, with the calls at its end, and
    // leaves it open if any of these messages is a prefix.
    let turn = || messages.iter().rev().map_while(|m| if let Message::Assistant { tool_calls, prefix, .. } = m { Some((tool_calls, *prefix)) } else { None });
    if turn().any(|(_, prefix)| prefix) {
        let calls = |(calls, _): (&Option<Vec<_>>, bool)| calls.as_ref().is_some_and(|calls| !calls.is_empty());
        if turn().next().is_some_and(calls) {
            return Err(ApiError::invalid_value("messages", "a prefix message cannot have `tool_calls`"));
        }
        if turn().any(calls) {
            let message = "the answer cannot go on with the last message: right before it the assistant has made a tool call that has no result";
            return Err(ApiError::invalid_value("messages", message));
        }
    }
    let request = template::ChatRequest { messages, tools, tool_choice, reasoning_effort: None, response_format };
    Ok(Conversation::Mistral { request, effort })
}

/// A conversation for the renderer of the model's own format, which gets the fields as they are.
fn native(grammar: Grammar, messages: Value, response_format: ResponseFormat, body: &mut Fields) -> Result<Conversation, ApiError> {
    if body.boolean("continue_final_message")? == Some(true) {
        let message = "the chat format of this model has no message that the model continues";
        return Err(ApiError::unsupported_parameter("continue_final_message", message));
    }
    body.string("reasoning_effort")?;
    match body.get("chat_template_kwargs") {
        None => {}
        // An answer needs a place to begin.
        Some(kwargs @ Value::Object(_)) if kwargs.get("add_generation_prompt") == Some(&Value::Bool(false)) => {
            return Err(ApiError::invalid_value("chat_template_kwargs", "`add_generation_prompt` cannot be false: an answer needs a place to begin"));
        }
        Some(Value::Object(_)) => {}
        Some(other) => {
            return Err(ApiError::invalid_value("chat_template_kwargs", format!("`chat_template_kwargs` must be an object, not {}", article(other))))
        }
    }
    let mut fields = vec![("messages".to_owned(), messages)];
    fields.extend(tools(body)?.map(|list| ("tools".to_owned(), list)));
    for name in ["reasoning_effort", "chat_template_kwargs", "response_format"] {
        fields.extend(body.take(name).map(|value| (name.to_owned(), value)));
    }
    // The names are checked together with what is made of them, so the choice is read before them.
    let declared: Vec<String> = fields[1..]
        .iter()
        .filter(|(name, _)| name == "tools")
        .flat_map(|(_, list)| list.as_array().unwrap_or_default())
        .filter_map(|tool| tool.get("function")?.get("name")?.as_str().map(str::to_owned))
        .collect();
    let tool_choice = tool_choice(body, &declared.iter().map(String::as_str).collect::<Vec<_>>());
    // A tool that is wrong is the reason why it cannot be chosen.
    let request =
        NativeRequest::new(grammar, fields, tool_choice.clone().unwrap_or_default(), response_format).map_err(|(field, e)| template_error(field, e))?;
    tool_choice.map(|_| Conversation::Native(request))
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
        ChatRequest::parse(body.as_bytes(), &Limits { served: &served, strict, vocab_size: 512, grammar: None, pictures: None, openai_effort_aliases: false })
    }

    /// What the template of this crate is given.
    fn asked(r: &ChatRequest) -> &template::ChatRequest {
        let Conversation::Mistral { request, .. } = &r.prompt else { panic!("{:?}", r.prompt) };
        request
    }

    fn effort(r: &ChatRequest) -> Option<ReasoningEffort> {
        let Conversation::Mistral { effort, .. } = &r.prompt else { panic!("{:?}", r.prompt) };
        *effort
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
        let p = asked(&r);
        assert_eq!(p.messages, vec![Message::User { content: text("hi") }]);
        assert_eq!((p.tools.clone(), p.tool_choice.clone(), p.reasoning_effort.clone()), (None, ToolChoice::Auto, None));
        assert_eq!(p.response_format, ResponseFormat::Text);
        assert_eq!((r.n, r.max_tokens, r.include_usage, r.parallel_tool_calls, effort(&r), r.logprobs), (1, None, false, true, None, None));
        let c = &r.common;
        assert_eq!((c.temperature, c.top_p, c.top_k, c.min_p, c.seed), (None, None, None, None, None));
        assert!(c.stop.is_empty() && !c.stream && c.logit_bias.is_empty());
        assert_eq!((c.presence_penalty, c.frequency_penalty, c.repetition_penalty), (0.0, 0.0, 1.0));
        assert_eq!((c.mtp_k, c.cache, r.prediction.as_str()), (None, CachePolicy::UseAndStore, ""));
        assert_eq!(c.retention, CacheRetention::default());
        // JSON null is an unset field.
        let nulls = r#""max_tokens": null, "temperature": null, "stop": null, "tools": null, "tool_choice": null, "seed": null, "stream": null,
                       "stream_options": null, "logit_bias": null, "reasoning_effort": null, "n": null, "response_format": null,
                       "continue_final_message": null, "x_cache": null, "prediction": null, "prompt_cache_key": null,
                       "prompt_cache_retention": null, "x_cache_priority": null, "x_cache_ttl_s": null"#;
        assert_eq!(with(nulls).unwrap(), with(r#""user": "u""#).unwrap());
    }

    #[test]
    fn what_a_request_says_about_keeping_its_state() {
        let said = |fields: &str| with(fields).unwrap().common.retention;
        let ttl = |fields: &str| said(fields).ttl.map(|t| t.as_secs());
        let key = said(r#""prompt_cache_key": "agent-1""#);
        assert_eq!(key, CacheRetention { key: Some(CacheKey::of(b"agent-1")), ..Default::default() });
        assert!(!key.asks(), "a key alone names a group and asks for nothing");
        // OpenAI's two values, and other times. What the server grants of them is the pool's to say.
        assert_eq!(ttl(r#""prompt_cache_retention": "in_memory""#), Some(300));
        assert_eq!(ttl(r#""prompt_cache_retention": "in-memory""#), Some(300));
        let times = ["90s", "30m", "24h", "1d", "0s"].map(|t| ttl(&format!(r#""prompt_cache_retention": "{t}""#)));
        assert_eq!(times, [Some(90), Some(1_800), Some(86_400), Some(86_400), Some(0)]);
        assert_eq!(ttl(r#""prompt_cache_retention": "99999999999999999999d""#), Some(u32::MAX as u64 * 86_400), "no number is too long");
        assert_eq!(ttl(r#""x_cache_ttl_s": 99999999999999999999999999"#), Some(u32::MAX as u64));
        // The server's own field is the more exact one.
        assert_eq!(ttl(r#""prompt_cache_retention": "24h", "x_cache_ttl_s": 60"#), Some(60));
        let priority = |p: &str| said(&format!(r#""x_cache_priority": "{p}""#)).priority;
        assert_eq!(["low", "normal", "high"].map(priority), [CachePriority::Low, CachePriority::Normal, CachePriority::High]);
        assert!(!said(r#""x_cache_priority": "normal""#).asks() && said(r#""x_cache_priority": "low""#).asks());
        assert!(!said(r#""x_cache_ttl_s": 0"#).asks());
    }

    #[test]
    fn body_and_model_errors() {
        assert_eq!(rejected(parse("{not json")), (400, "invalid_json", None));
        assert_eq!(rejected(parse("[1, 2]")), (400, "invalid_json", None));
        assert_eq!(rejected(parse("")), (400, "invalid_json", None));
        let served = served();
        let limits = Limits { served: &served, strict: false, vocab_size: 512, grammar: None, pictures: None, openai_effort_aliases: false };
        assert_eq!(rejected(ChatRequest::parse(b"{\"model\": \"\xff\"}", &limits)), (400, "invalid_json", None));
        let deep = format!(r#"{{"model": "spark", "messages": {}{}}}"#, "[".repeat(300), "]".repeat(300));
        assert_eq!(rejected(parse(&deep)), (400, "invalid_json", None));
        assert_eq!(rejected(parse(r#"{"messages": []}"#)), invalid("model"));
        assert_eq!(rejected(parse(r#"{"model": 3, "messages": []}"#)), invalid("model"));
        assert_eq!(rejected(parse(r#"{"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}"#)), (404, "model_not_found", Some("model".into())));
    }

    /// The sampler adds up what it is given for a token. A key is digits (`sdk/openapi.json`), so `5` and `05` are one
    /// token: what they add up to is in the range of one bias.
    #[test]
    fn the_keys_of_a_token_add_up_to_one_bias() {
        let biases = |fields: &str| with(&format!(r#""logit_bias": {fields}"#)).map(|r| r.common.logit_bias);
        assert_eq!(biases(r#"{"05": 2, "7": -1, "0": 100}"#).unwrap(), vec![(5, 2.0), (7, -1.0), (0, 100.0)]);
        assert_eq!(biases(r#"{"5": 100, "5": 3}"#).unwrap(), vec![(5, 3.0)], "JSON's own rule: the last one counts");
        assert_eq!(biases(r#"{"5": 60, "7": 100, "05": 40}"#).unwrap(), vec![(5, 60.0), (7, 100.0), (5, 40.0)]);
        assert_eq!(biases(r#"{"5": 100, "05": -100, "005": 100, "0005": -100}"#).unwrap().len(), 4);
        for (beyond, says) in [
            (r#"{"5": 100, "05": 100}"#, "token 5 add up to 200"),
            (r#"{"005": 60, "7": 1, "05": 60}"#, "token 5 add up to 120"),
            (r#"{"00": -100, "9": 100, "0": -0.5}"#, "token 0 add up to -100.5"),
        ] {
            let e = biases(beyond).expect_err(beyond);
            assert_eq!((e.status.as_u16(), e.code, e.param.as_deref()), (400, "invalid_value", Some("logit_bias")), "{beyond}");
            assert!(e.message.contains(says), "{}", e.message);
        }
        for signed in [r#"{"+5": 100}"#, r#"{"5": 100, "+5": 100}"#] {
            let e = biases(signed).expect_err(signed);
            assert_eq!((e.code, e.param.as_deref()), ("invalid_value", Some("logit_bias")), "{signed}");
            assert!(e.message.contains("\"+5\" is not a token id"), "{}", e.message);
        }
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
        let c = &r.common;
        assert_eq!((c.temperature, c.top_p, c.top_k, c.min_p, c.seed), (Some(0.7), Some(0.9), Some(40), Some(0.05), Some(42)));
        assert_eq!((r.max_tokens, effort(&r), r.logprobs), (Some(9), Some(ReasoningEffort::Low), Some(5)));
        assert!(c.stream && r.include_usage && !r.parallel_tool_calls);
        assert_eq!(c.logit_bias, vec![(17, -100.0), (300, 2.5)]);
        assert_eq!((c.presence_penalty, c.frequency_penalty, c.repetition_penalty, c.mtp_k, c.cache), (0.5, -0.5, 1.1, Some(1), CachePolicy::UseOnly));
        // The effort reaches the prompt through the server's default, not here.
        assert_eq!(asked(&r).reasoning_effort, None);
        // `max_completion_tokens` wins over the deprecated `max_tokens`.
        assert_eq!(with(r#""max_tokens": 9, "max_completion_tokens": 4"#).unwrap().max_tokens, Some(4));
        // `logprobs` alone asks for no alternatives; integral floats are integers.
        assert_eq!(with(r#""logprobs": true"#).unwrap().logprobs, Some(0));
        assert_eq!(with(r#""max_tokens": 16.0, "seed": -1"#).map(|r| (r.max_tokens, r.common.seed)).unwrap(), (Some(16), Some(u64::MAX)));
        // Integers of any length: the count is clamped, the seed wraps.
        let huge =
            with(r#""max_tokens": 123456789012345678901234567890123456789012345678901234567890, "seed": 18446744073709551617, "top_k": 99999999999"#).unwrap();
        assert_eq!((huge.max_tokens, huge.common.seed, huge.common.top_k), (Some(u32::MAX), Some(1), Some(u32::MAX)));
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
        // What is in a range is not refused by the engine either, however small or large it is.
        for ok in [
            r#""top_p": 1e-46"#,
            r#""min_p": 0.99999999999"#,
            r#""repetition_penalty": 1e-320"#,
            r#""repetition_penalty": 1e308"#,
            r#""temperature": 1e-320, "presence_penalty": -1e-320"#,
        ] {
            assert_eq!(with(ok).unwrap().common.sampling(&ServerConfig::default()).validate(), Ok(()), "{ok}");
        }
        assert_eq!(with(r#""temperature": 1e-320"#).unwrap().common.temperature, Some(0.0), "the most probable token");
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
            (r#""x_named_tool_only": "yes""#, "x_named_tool_only"),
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
            (r#""prompt_cache_key": 7"#, "prompt_cache_key"),
            (r#""prompt_cache_retention": 24"#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": """#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": "h""#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": "for ever""#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": "-1h""#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": "1.5h""#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": "24é""#, "prompt_cache_retention"),
            (r#""prompt_cache_retention": "24H", "x_cache_ttl_s": 5"#, "prompt_cache_retention"),
            (r#""x_cache_priority": "urgent""#, "x_cache_priority"),
            (r#""x_cache_priority": 1"#, "x_cache_priority"),
            (r#""x_cache_ttl_s": -1"#, "x_cache_ttl_s"),
            (r#""x_cache_ttl_s": 0.5"#, "x_cache_ttl_s"),
            (r#""x_cache_ttl_s": "60""#, "x_cache_ttl_s"),
        ] {
            assert_eq!(rejected(with(bad)), invalid(param), "{bad}");
        }
        assert_eq!([r#""n": 1"#, r#""n": 2"#, r#""n": 128"#, r#""n": 3.0"#].map(|n| with(n).unwrap().n), [1, 2, 128, 3]);
        for bad in [r#""n": 0"#, r#""n": -1"#, r#""n": 129"#, r#""n": 1.5"#, r#""n": 99999999999999999999999999"#] {
            assert_eq!(rejected(with(bad)), invalid("n"), "{bad}");
        }
        // Only the name that counts has to be in range.
        assert_eq!(with(r#""max_tokens": 0, "max_completion_tokens": 4"#).unwrap().max_tokens, Some(4));
        assert_eq!(rejected(with(r#""max_tokens": "x", "max_completion_tokens": 4"#)), invalid("max_tokens"));
    }

    #[test]
    fn a_response_format_is_a_type_and_maybe_a_schema() {
        let format = |format: &str| with(&format!(r#""response_format": {format}"#)).map(|r| asked(&r).response_format.clone());
        assert_eq!(format(r#"{"type": "text"}"#), Ok(ResponseFormat::Text));
        assert_eq!(format("null"), Ok(ResponseFormat::Text));
        assert_eq!(format(r#"{"type": "json_object"}"#), Ok(ResponseFormat::JsonObject));
        assert_eq!(format(r#"{"type": "json_object", "json_schema": null}"#), Ok(ResponseFormat::JsonObject));
        // In the order the client wrote it in, which is that of the answer.
        let schema = r#"{"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "required": ["b", "a"]}"#;
        let of_schema = |rest: &str| format!(r#"{{"type": "json_schema", "json_schema": {{"name": "answer", "schema": {schema}{rest}}}}}"#);
        for (rest, said) in
            [("", false), (r#", "strict": true"#, true), (r#", "strict": false, "description": "d""#, false), (r#", "strict": null, "version": null"#, false)]
        {
            let Ok(ResponseFormat::JsonSchema { schema: read, strict }) = format(&of_schema(rest)) else { panic!("{rest}") };
            assert_eq!((pyjson::dumps(&read).as_str(), strict), (schema, said));
        }
        // In a format of the model's own the renderer gets it as it is, unless it is nothing to speak of.
        let served = served();
        let limits = Limits { served: &served, strict: true, vocab_size: 512, grammar: Some(Grammar::Qwen4), pictures: None, openai_effort_aliases: false };
        let native = |format: &str| {
            let body = format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], "response_format": {format}}}"#);
            ChatRequest::parse(body.as_bytes(), &limits)
        };
        let native_request = |format: &str| match native(format).map(|r| r.prompt) {
            Ok(Conversation::Native(request)) => request,
            other => panic!("{format}: {other:?}"),
        };
        let request = native_request(&of_schema(r#", "strict": true"#));
        let ResponseFormat::JsonSchema { strict: true, .. } = request.response_format else { panic!("{request:?}") };
        assert_eq!(pyjson::dumps(request.field("response_format").unwrap()), of_schema(r#", "strict": true"#));
        let request = native_request(r#"{"type": "text"}"#);
        assert_eq!((&request.response_format, request.field("response_format")), (&ResponseFormat::Text, None));
        for wrong in [
            "{}",
            r#""json_object""#,
            r#"{"type": null}"#,
            r#"{"type": "yaml"}"#,
            r#"{"type": "json_schema"}"#,
            r#"{"type": "json_schema", "json_schema": {}}"#,
            r#"{"type": "json_schema", "json_schema": {"schema": {}}}"#,
            r#"{"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "strnig"}}}"#,
            &of_schema(r#", "strict": "yes""#),
            &of_schema(r#", "strcit": true"#),
            // A schema that nobody would hold the answer to, and a `strict` that nobody would read.
            r#"{"type": "json_object", "schema": {"type": "object"}}"#,
            r#"{"type": "json_object", "value": {"type": "object"}}"#,
            r#"{"type": "json_schema", "name": "answer", "schema": {}}"#,
            &of_schema("").replace(r#""json_schema", "#, r#""json_object", "#),
            &of_schema("").replace(r#""json_schema", "#, r#""text", "#),
            &of_schema("").replace(r#""json_schema", "#, r#""json_schema", "strict": true, "#),
        ] {
            assert_eq!(rejected(with(&format!(r#""response_format": {wrong}"#))), invalid("response_format"), "{wrong}");
            assert_eq!(rejected(native(wrong)), invalid("response_format"), "{wrong}");
        }
    }

    #[test]
    fn the_end_of_an_answer_can_be_ignored() {
        assert!(!with("\"seed\": 1").unwrap().common.ignore_eos);
        assert!(!with("\"ignore_eos\": null").unwrap().common.ignore_eos);
        assert!(with("\"ignore_eos\": true").unwrap().common.ignore_eos);
        assert_eq!(rejected(with("\"ignore_eos\": 1")), invalid("ignore_eos"));
    }

    #[test]
    fn a_prediction_is_a_text_in_one_piece_or_in_parts() {
        let read = |v: &str| with(&format!(r#""prediction": {v}"#)).map(|r| r.prediction);
        assert_eq!(read(r#"{"type": "content", "content": "fn main() {}\n"}"#).unwrap(), "fn main() {}\n");
        let parts = r#"{"type": "content", "content": [{"type": "text", "text": "fn main"}, {"type": "text", "text": "() {}"}]}"#;
        assert_eq!(read(parts).unwrap(), "fn main() {}");
        // Nothing predicted is nothing to complain about.
        for nothing in [r#"{"type": "content", "content": ""}"#, r#"{"type": "content", "content": []}"#] {
            assert_eq!(read(nothing).unwrap(), "", "{nothing}");
        }
        for (bad, param) in [
            (r#""fn main() {}""#, "prediction"),
            (r#"["fn main() {}"]"#, "prediction"),
            (r#"{}"#, "prediction.type"),
            (r#"{"content": "x"}"#, "prediction.type"),
            (r#"{"type": "text", "content": "x"}"#, "prediction.type"),
            (r#"{"type": 1, "content": "x"}"#, "prediction.type"),
            (r#"{"type": "content"}"#, "prediction.content"),
            (r#"{"type": "content", "content": null}"#, "prediction.content"),
            (r#"{"type": "content", "content": 5}"#, "prediction.content"),
            (r#"{"type": "content", "content": {"type": "text", "text": "x"}}"#, "prediction.content"),
            (r#"{"type": "content", "content": ["x"]}"#, "prediction.content"),
            (r#"{"type": "content", "content": [{"type": "text"}]}"#, "prediction.content"),
            (r#"{"type": "content", "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {}}]}"#, "prediction.content"),
        ] {
            assert_eq!(rejected(with(&format!(r#""prediction": {bad}"#))), invalid(param), "{bad}");
        }
    }

    #[test]
    fn stop_is_a_string_or_up_to_four_strings() {
        assert_eq!(with(r#""stop": "END""#).unwrap().common.stop, vec!["END"]);
        assert_eq!(with(r#""stop": ["a", "bc", "d", "\n\n"]"#).unwrap().common.stop, vec!["a", "bc", "d", "\n\n"]);
        assert!(with(r#""stop": []"#).unwrap().common.stop.is_empty());
        for bad in [r#""stop": ["a", "b", "c", "d", "e"]"#, r#""stop": [1]"#, r#""stop": 7"#, r#""stop": """#, r#""stop": ["a", ""]"#] {
            assert_eq!(rejected(with(bad)), invalid("stop"), "{bad}");
        }
    }

    #[test]
    fn unknown_fields_are_ignored_unless_requests_are_strict() {
        let body = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "service_tier": "auto", "user": "u"}"#;
        assert!(parse_with(body, false).is_ok());
        assert_eq!(rejected(parse_with(body, true)), (400, "unsupported_parameter", Some("service_tier".into())));
        // Whoever has the format of a response in a chat does not get it. That is no field to ignore.
        let response = |format: &str| body.replace(r#""service_tier": "auto""#, &format!(r#""text": {{"verbosity": "low", "format": {format}}}"#));
        assert_eq!(rejected(parse_with(&response(r#"{"type": "json_object"}"#), false)), (400, "unsupported_parameter", Some("text.format".into())));
        assert!(parse_with(&response(r#"{"type": "text"}"#), false).is_ok() && parse_with(&response("null"), false).is_ok());
        let guided = |schema: &str| body.replace(r#""service_tier": "auto""#, &format!(r#""guided_json": {schema}"#));
        assert_eq!(rejected(parse_with(&guided(r#"{"type": "object"}"#), false)), (400, "unsupported_parameter", Some("guided_json".into())));
        assert!(parse_with(&guided("null"), false).is_ok());
        // Every documented field passes strict mode.
        let all = [COMMON_FIELDS, CHAT_FIELDS]
            .concat()
            .iter()
            .filter(|f| !matches!(**f, "model" | "messages"))
            .map(|f| format!("\"{f}\": null"))
            .collect::<Vec<_>>()
            .join(", ");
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
        let m = &asked(&r).messages;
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
        assert!(matches!(asked(&flagged.unwrap()).messages[1], Message::Assistant { prefix: true, .. }));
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
            // Nor would that of a text right behind one: the template makes a turn of the two.
            (
                r#"[{"role": "user", "content": "a"}, {"role": "assistant", "tool_calls": [{"id": "abc123xyz", "function": {"name": "f", "arguments": "{}"}}]}, {"role": "assistant", "content": "So", "prefix": true}]"#,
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
    fn a_large_turn_reports_the_first_unanswered_calls_in_order() {
        let calls = |start, end| {
            let list = (start..end).map(|id| format!(r#"{{"id":"{id}"}}"#)).collect::<Vec<_>>().join(",");
            pyjson::parse(&format!(r#"{{"role":"assistant","tool_calls":[{list}]}}"#)).unwrap()
        };
        let result = |id| pyjson::parse(&format!(r#"{{"role":"tool","tool_call_id":"{id}"}}"#)).unwrap();
        let mut history = vec![calls(0, 40)];
        history.extend((0..40).rev().map(result));
        assert!(unanswered(&history).is_empty());
        history.extend([calls(0, 20), calls(20, 40), calls(9, 10)]);
        history.extend((0..40).filter(|&id| id != 9 && id != 25).map(result));
        history.extend([result(3), result(99), calls(40, 41), result(9)]);
        assert_eq!(unanswered(&history), ["9", "25", "9"]);
    }

    #[test]
    fn tools_and_tool_choice() {
        let tools = r#""tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "strict": true,
                          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
                        {"type": "function", "function": {"name": "now"}}]"#;
        let r = with(tools).unwrap();
        assert_eq!(asked(&r).tool_choice, ToolChoice::Auto);
        let declared = asked(&r).tools.as_deref().unwrap();
        assert_eq!((declared[0].name.as_str(), declared[0].description.as_str()), ("get_weather", "Weather"));
        assert_eq!(pyjson::dumps(&declared[0].parameters), r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}"#);
        assert_eq!(declared[1], Tool { name: "now".into(), description: String::new(), parameters: Value::Object(vec![]), strict: false, deferred: false });
        for (choice, want) in [
            (r#""auto""#, ToolChoice::Auto),
            (r#""none""#, ToolChoice::None),
            (r#""required""#, ToolChoice::Required),
            (r#""any""#, ToolChoice::Required),
            (r#"{"type": "function", "function": {"name": "now"}}"#, ToolChoice::Named("now".into())),
        ] {
            assert_eq!(asked(&with(&format!("{tools}, \"tool_choice\": {choice}")).unwrap()).tool_choice, want, "{choice}");
        }
        // Without tools there is nothing to choose, and nothing wrong with saying so.
        assert!(with(r#""tool_choice": "auto""#).is_ok() && with(r#""tool_choice": "none""#).is_ok());
        assert_eq!(asked(&with(r#""tools": [], "tool_choice": "auto""#).unwrap()).tools, Some(vec![]));
        for (bad, param) in [
            (r#""tools": {}"#, "tools"),
            (r#""tools": ["f"]"#, "tools"),
            (r#""tools": [{"type": "retrieval", "function": {"name": "f"}}]"#, "tools"),
            (r#""tools": [{"type": "function"}]"#, "tools"),
            (r#""tools": [{"type": "function", "function": {"description": "x"}}]"#, "tools"),
            (r#""tools": [{"type": "function", "function": {"name": "f", "description": 1}}]"#, "tools"),
            (r#""tools": [{"type": "function", "function": {"name": "f", "parameters": "x"}}]"#, "tools"),
            (r#""tools": [{"type": "function", "strict": true, "function": {"name": "f"}}]"#, "tools"),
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

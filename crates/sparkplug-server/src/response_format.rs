//! Structured output (API_AND_CLI.md §6.5): the format a request wants its answer in. Text is the only one so
//! far. What holds an answer to JSON or to a schema has its place here: `sparkplug-grammar` has the rules, the
//! engine follows them as the constraint of a request (docs/V2_GRAMMAR_CONSTRAINED.md §7).
use sparkplug_core::ids::TokenId;
use sparkplug_core::Tokenizer;
use sparkplug_grammar::VocabMaskIndex;

use crate::errors::ApiError;
use crate::prompt::Specials;
use crate::template::{pyjson::Value, ResponseFormat};
use crate::AppState;

/// Reads the format that `param` asks for: `response_format` of a chat, `text.format` of a response.
pub(crate) fn parse(format: Option<&Value>, param: &str) -> Result<ResponseFormat, ApiError> {
    match format.map(|format| format.get("type").and_then(Value::as_str)) {
        None | Some(Some("text")) => Ok(ResponseFormat::Text),
        Some(Some(kind @ ("json_object" | "json_schema"))) => {
            let what = if param == "response_format" { format!("response_format type {kind:?}") } else { format!("a `{param}` of type {kind:?}") };
            Err(ApiError::unsupported_parameter(param, format!("{what} is not supported; only \"text\" is")))
        }
        Some(_) => Err(ApiError::invalid_value(param, format!("`{param}` must be an object with a `type`; only {{\"type\": \"text\"}} is supported"))),
    }
}

/// Called once, as the server starts: the place to have [`AppState::vocabulary`] made ahead of the first request
/// that needs it, on a thread of its own. No request does yet, and it takes a tenth of a second and 27 MB.
pub(crate) fn prepare(_: &AppState) {}

/// The index of a vocabulary of `size` tokens, which holds for every request. It has no bytes for what is never a
/// part of a JSON text: control tokens, tokens that end the answer, and numbers without a token.
pub(crate) fn index(t: &dyn Tokenizer, specials: &Specials, size: u32) -> VocabMaskIndex {
    let is_text = |id: &TokenId| *id < t.vocab_size() && !t.is_special(*id) && !specials.ends.contains(id);
    VocabMaskIndex::new(&(0..size).map(|id| Some(id).filter(is_text).map_or_else(Vec::new, |id| t.token_bytes(id))).collect::<Vec<_>>())
}

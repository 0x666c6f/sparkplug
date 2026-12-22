//! `POST /tokenize` and `POST /detokenize`: what a text or a conversation is in tokens, and back. The
//! shapes are those of vLLM's endpoints of these names.
//!
//! A conversation is laid out as `/v1/chat/completions` lays it out, by the same code: the body of a chat
//! request, sent here as it is, says how long its prompt will be. Neither endpoint asks the engine for
//! anything; they answer while it is busy, and count as no request.
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use sparkplug_core::ids::TokenId;

use crate::chat::{body_of, json_response, read};
use crate::errors::ApiError;
use crate::json::Json;
use crate::prompt::token_text;
use crate::schema::{article, conversation, token_ids, Fields, CHAT_FIELDS, COMMON_FIELDS, NATIVE_FIELDS};
use crate::template::pyjson::Value;
use crate::AppState;

/// What `/tokenize` has of its own. A chat request may bring all it has.
const TOKENIZE_FIELDS: &[&str] = &["prompt", "add_special_tokens", "return_token_strs", "add_generation_prompt"];

async fn answer(s: &AppState, body: Result<Bytes, BytesRejection>, ask: fn(&AppState, &[u8]) -> Result<Json, ApiError>) -> Response {
    let answer = match body_of(s, body) {
        Ok(body) => read(s, body, ask).await,
        Err(e) => Err(e),
    };
    answer.map_or_else(IntoResponse::into_response, |body| json_response(&body))
}

pub(crate) async fn tokenize(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    answer(&s, body, |s, body| {
        let mut body = Fields::read(body)?;
        body.model(&s.limits())?;
        body.only(&s.limits(), &[TOKENIZE_FIELDS, COMMON_FIELDS, CHAT_FIELDS, NATIVE_FIELDS])?;
        let with_strings = body.boolean("return_token_strs")?.unwrap_or(false);
        let ids = tokens(s, &mut body)?;
        let info = s.engine().info();
        let t = s.tokenizer().as_ref();
        let strings = with_strings.then(|| Json::Array(ids.iter().map(|&id| token_text(t, id).into()).collect()));
        Ok(Json::object([("count", ids.len().into()), ("max_model_len", info.max_context.into()), ("tokens", list(&ids)), ("token_strs", strings.into())]))
    })
    .await
}

/// The tokens of `prompt`, or of the prompt that `messages` make, however many they are.
fn tokens(s: &AppState, body: &mut Fields) -> Result<Vec<TokenId>, ApiError> {
    let (renderer, t) = (s.renderer(), s.tokenizer().as_ref());
    let special = body.boolean("add_special_tokens")?;
    match (body.get("prompt"), body.get("messages")) {
        (Some(_), Some(_)) => Err(ApiError::invalid_value("prompt", "a request has a `prompt` or `messages`, not both")),
        (None, None) => Err(ApiError::invalid_value("prompt", "`prompt` or `messages` is required")),
        (Some(Value::Str(text)), None) => renderer.text(t, text, special.unwrap_or(true), u32::MAX),
        (Some(other), None) => Err(ApiError::invalid_value("prompt", format!("`prompt` must be a string, not {}", article(other)))),
        (None, Some(_)) => {
            // A prompt has the special tokens of the model's format, and ends where the answer begins.
            if special == Some(true) {
                return Err(ApiError::unsupported_parameter("add_special_tokens", "the prompt of a chat has its special tokens already"));
            }
            if body.boolean("add_generation_prompt")? == Some(false) {
                return Err(ApiError::unsupported_parameter("add_generation_prompt", "a prompt is laid out up to where the answer begins"));
            }
            Ok(renderer.render(t, &mut conversation(body, &s.limits())?, u32::MAX)?.tokens)
        }
    }
}

/// A list of ids, written at once: a [`Json`] each would take twenty times the memory.
fn list(ids: &[TokenId]) -> Json {
    let mut out = String::with_capacity(2 + 7 * ids.len());
    for id in ids {
        out.push(if out.is_empty() { '[' } else { ',' });
        out.push_str(&id.to_string());
    }
    out.push_str(if ids.is_empty() { "[]" } else { "]" });
    Json::Written(out)
}

pub(crate) async fn detokenize(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    answer(&s, body, |s, body| {
        let body = Fields::read(body)?;
        body.model(&s.limits())?;
        body.only(&s.limits(), &[&["model", "tokens"]])?;
        let ids = token_ids("tokens", body.get("tokens").ok_or_else(|| ApiError::invalid_value("tokens", "`tokens` is required"))?, &s.limits())?;
        let t = s.tokenizer().as_ref();
        // Control tokens by name; between them, characters can go over several tokens.
        let (mut text, mut decoder) = (String::new(), t.decode_stream());
        for id in ids {
            if t.is_special(id) {
                text.push_str(&decoder.finish());
                text.push_str(&token_text(t, id));
            } else {
                text.push_str(&decoder.push(id));
            }
        }
        text.push_str(&decoder.finish());
        Ok(Json::object([("prompt", text.into())]))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_of_ids_is_written_as_json() {
        for ids in [&[][..], &[7], &[0, 131_071, 4_294_967_295]] {
            assert_eq!(list(ids).compact(), Json::Array(ids.iter().map(|&id| id.into()).collect()).compact());
        }
    }
}

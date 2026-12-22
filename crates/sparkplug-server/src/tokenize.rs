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
use crate::prompt::{text_of, token_text};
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
        let strings = with_strings.then(|| list(ids.iter().map(|&id| token_text(t, id))));
        let tokens = list(ids.iter().copied());
        Ok(Json::object([("count", ids.len().into()), ("max_model_len", info.max_context.into()), ("tokens", tokens), ("token_strs", strings.into())]))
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

/// A list with something for every token, written as that is made: a [`Json`] each would take many times
/// the memory.
fn list<T: Into<Json>>(items: impl ExactSizeIterator<Item = T>) -> Json {
    let mut out = String::with_capacity(2 + 7 * items.len());
    out.push('[');
    for (i, item) in items.enumerate() {
        if i > 0 {
            out.push(',');
        }
        item.into().write(&mut out);
    }
    out.push(']');
    Json::Written(out)
}

pub(crate) async fn detokenize(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    answer(&s, body, |s, body| {
        let body = Fields::read(body)?;
        body.model(&s.limits())?;
        body.only(&s.limits(), &[&["model", "tokens"]])?;
        let ids = token_ids("tokens", body.get("tokens").ok_or_else(|| ApiError::invalid_value("tokens", "`tokens` is required"))?, &s.limits())?;
        Ok(Json::object([("prompt", text_of(s.tokenizer().as_ref(), &ids).into())]))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_written_as_json() {
        for ids in [&[][..], &[7u32], &[0, 131_071, 4_294_967_295]] {
            assert_eq!(list(ids.iter().copied()).compact(), Json::Array(ids.iter().map(|&id| id.into()).collect()).compact());
        }
        assert_eq!(list(["a", "", "\"\n\u{1}\u{e9}"].into_iter()).compact(), r#"["a","","\"\n\u0001é"]"#);
    }
}

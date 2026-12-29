//! `POST /tokenize` and `POST /detokenize`: what a text or a conversation is in tokens, and back. The
//! shapes are those of vLLM's endpoints of these names.
//!
//! A conversation is laid out as `/v1/chat/completions` lays it out, by the same code: the body of a chat
//! request, sent here as it is, says how long its prompt will be. Neither endpoint asks the engine for
//! anything; they answer while it is busy, and count as no request.
use axum::response::Response;
use sparkplug_core::ids::TokenId;

use crate::chat::{json_response, read, unless_left, Received};
use crate::errors::ApiError;
use crate::json::Json;
use crate::prompt::{text_of, token_text};
use crate::schema::{article, conversation, token_ids, Fields, CHAT_FIELDS, COMMON_FIELDS, NATIVE_FIELDS};
use crate::template::pyjson::Value;
use crate::AppState;

/// What `/tokenize` has of its own. A chat request may bring all it has.
const TOKENIZE_FIELDS: &[&str] = &["prompt", "x_prompt_parts", "add_special_tokens", "return_token_strs", "add_generation_prompt"];

async fn answer(Received { s, conn, body }: Received, ask: fn(&AppState, &[u8]) -> Result<Json, ApiError>) -> Response {
    unless_left(conn.as_ref(), async { Ok(json_response(&read(&s, body, || Ok(()), ask).await?)) }).await
}

pub(crate) async fn tokenize(received: Received) -> Response {
    answer(received, |s, body| {
        let mut body = Fields::read(body)?;
        body.model(&s.limits())?;
        body.only(&s.limits(), &[TOKENIZE_FIELDS, COMMON_FIELDS, CHAT_FIELDS, NATIVE_FIELDS])?;
        let with_strings = body.boolean("return_token_strs")?.unwrap_or(false);
        let mut lengths = Vec::new();
        let ids = if let Some(parts) = body.get("x_prompt_parts") {
            if body.get("prompt").is_some() || body.get("messages").is_some() || body.boolean("add_special_tokens")? == Some(true) {
                return Err(ApiError::invalid_value("x_prompt_parts", "parts take no prompt, messages or added special tokens"));
            }
            let Some(parts) = parts.as_array().filter(|v| (1..=256).contains(&v.len())) else {
                return Err(ApiError::invalid_value("x_prompt_parts", "expected 1 to 256 strings"));
            };
            // Each part has its own token boundaries, just as in separate text requests.
            let mut ids = Vec::new();
            for part in parts {
                let Value::Str(text) = part else {
                    return Err(ApiError::invalid_value("x_prompt_parts", "each part must be a string"));
                };
                let part = s.renderer().text(s.tokenizer().as_ref(), text, false, u32::MAX)?;
                lengths.push(part.len());
                ids.extend(part);
            }
            ids
        } else {
            tokens(s, &mut body)?
        };
        let info = s.engine().info();
        let t = s.tokenizer().as_ref();
        let strings = with_strings.then(|| list(ids.iter().map(|&id| token_text(t, id))));
        let tokens = list(ids.iter().copied());
        let mut reply =
            Json::object([("count", ids.len().into()), ("max_model_len", info.max_context.into()), ("tokens", tokens), ("token_strs", strings.into())]);
        if !lengths.is_empty() {
            reply.insert("x_part_lengths", list(lengths.into_iter()));
        }
        Ok(reply)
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
            Ok(renderer.render_with_updates(t, &mut conversation(body, &s.limits())?, u32::MAX, s.config().instruction_updates)?.tokens)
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

pub(crate) async fn detokenize(received: Received) -> Response {
    answer(received, |s, body| {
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

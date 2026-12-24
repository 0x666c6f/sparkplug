//! Errors in the format of API_AND_CLI.md §6.9.
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::guard;

/// What `/healthz` and every later request say of an engine that has failed; the reason is in the log.
pub(crate) const ENGINE_FAILED: &str = "the engine failed; see the server log";

/// The code of [`ApiError::memory_full`].
const MEMORY_FULL: &str = "memory_full";

/// One row of the error table: HTTP status, `type`, `code`, and the offending field.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub code: &'static str,
    pub message: String,
    pub param: Option<String>,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, code: &'static str, message: impl Into<String>) -> ApiError {
        ApiError { status, kind, code, message: message.into(), param: None }
    }

    fn bad_request(code: &'static str, param: Option<&str>, message: impl Into<String>) -> ApiError {
        ApiError { param: param.map(str::to_owned), ..ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", code, message) }
    }

    /// 400: the body is not JSON.
    pub fn invalid_json(message: impl Into<String>) -> ApiError {
        ApiError::bad_request("invalid_json", None, message)
    }

    /// 400: a field has the wrong type or range.
    pub fn invalid_value(param: &str, message: impl Into<String>) -> ApiError {
        ApiError::bad_request("invalid_value", Some(param), message)
    }

    /// 400: a field or a value this server does not implement.
    pub fn unsupported_parameter(param: &str, message: impl Into<String>) -> ApiError {
        ApiError::bad_request("unsupported_parameter", Some(param), message)
    }

    /// 400: an image, audio or file content part.
    pub fn unsupported_content(param: &str, message: impl Into<String>) -> ApiError {
        ApiError::bad_request("unsupported_content", Some(param), message)
    }

    /// 400: the rendered prompt does not leave room for one generated token. `param` is the field it
    /// comes from: `messages`, `prompt` or `input`.
    pub fn context_length_exceeded(param: &str, prompt_tokens: usize, max_context: u32) -> ApiError {
        ApiError::bad_request("context_length_exceeded", Some(param), format!("prompt is {prompt_tokens} tokens; the context limit is {max_context}"))
    }

    /// [`ApiError::context_length_exceeded`] for a prompt so long that nobody counted its tokens.
    pub fn context_length_exceeded_by_far(param: &str, at_least: usize, max_context: u32) -> ApiError {
        ApiError {
            message: format!("prompt is at least {at_least} tokens; the context limit is {max_context}"),
            ..ApiError::context_length_exceeded(param, at_least, max_context)
        }
    }

    /// 401.
    pub fn invalid_api_key() -> ApiError {
        ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid_api_key", "missing or invalid bearer token")
    }

    /// 404: `model` is not a served name.
    pub fn model_not_found(model: &str, served: &[String]) -> ApiError {
        ApiError {
            param: Some("model".into()),
            ..ApiError::new(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                format!("model {model:?} is not served; served: {}", served.join(", ")),
            )
        }
    }

    /// 404: unknown path.
    pub fn not_found() -> ApiError {
        ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", "not_found", "unknown path")
    }

    /// 404: `POST /selfcheck` of a server that knows no answers.
    pub fn no_self_check() -> ApiError {
        let message = "this server has no known answers to check itself with (sparkplug serve --self-check)";
        ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", "no_self_check", message)
    }

    /// 405: the path is known, the method is not one it has. The answer's `Allow` header names those.
    pub fn method_not_allowed(method: &str, path: &str) -> ApiError {
        let message = format!("Not allowed to {method} on {path}");
        ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "invalid_request_error", "method_not_supported", message)
    }

    /// 408: the client stopped in the middle of its request.
    pub fn request_timeout() -> ApiError {
        ApiError::new(StatusCode::REQUEST_TIMEOUT, "invalid_request_error", "request_timeout", "the rest of the request did not come in time")
    }

    /// 413.
    pub fn request_too_large(limit: usize) -> ApiError {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "request_too_large",
            format!("the body exceeds {limit} bytes: `--max-body-bytes` sets that"),
        )
    }

    /// 429, with `Retry-After: 1`. While a request is refused for want of memory, that instead.
    pub fn queue_full() -> ApiError {
        match guard::no_place() {
            Some(short) => ApiError::memory_full(short.to_string()),
            None => ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "queue_full", "the request queue is full; retry shortly"),
        }
    }

    /// 429, with `Retry-After: 5`: the machine has not the memory for the state of this request now.
    pub fn memory_full(why: impl std::fmt::Display) -> ApiError {
        let message = format!("not enough free memory for this request; retry later, or with a shorter prompt ({why})");
        ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", MEMORY_FULL, message)
    }

    /// 503, with `Retry-After: 5` as the other two: no slot was free for as long as the request may wait for one.
    pub fn queue_timeout() -> ApiError {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "queue_timeout", "the request waited too long for its turn; retry later")
    }

    /// 500: a bug.
    pub fn internal(message: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "internal_error", message)
    }

    /// 500: a CUDA fault, or numeric faults that keep coming. The server ends itself.
    pub fn device_fault(message: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "device_fault", message)
    }

    /// 500: the logits of this request were not numbers. The server goes on.
    pub fn numeric_fault(message: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "numeric_fault", message)
    }

    /// 500: the engine gives wrong answers. The server ends itself.
    pub fn self_check_failed(how: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "self_check_failed", how)
    }

    /// The `device_fault` of a request that finds the engine already failed, by another's fault.
    pub fn engine_failed() -> ApiError {
        ApiError::device_fault(ENGINE_FAILED)
    }

    /// 503: the engine is starting.
    pub fn not_ready() -> ApiError {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "not_ready", "the engine is starting")
    }

    /// 503: the engine is draining.
    pub fn shutting_down() -> ApiError {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "shutting_down", "the server is shutting down")
    }

    /// The `{"error": …}` body (also the payload of an SSE error event).
    pub fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut r = (self.status, Json(self.body())).into_response();
        // For an endpoint that says the same in the form of another API (`crate::messages`).
        r.extensions_mut().insert(self.clone());
        let (name, value) = match self.status {
            // Whoever is not let in is told how to ask (RFC 9110 §15.5.2).
            StatusCode::UNAUTHORIZED => (header::WWW_AUTHENTICATE, "Bearer realm=\"sparkplug\""),
            // Memory comes back with the end of an answer, or when somebody else lets go of it.
            StatusCode::TOO_MANY_REQUESTS if self.code == MEMORY_FULL => (header::RETRY_AFTER, "5"),
            StatusCode::TOO_MANY_REQUESTS => (header::RETRY_AFTER, "1"),
            // Codex asks again in either case, but only for some seconds if nobody says when: too few for a restart.
            StatusCode::SERVICE_UNAVAILABLE => (header::RETRY_AFTER, "5"),
            // What is left of the request is not read, so the connection is of no use for another.
            StatusCode::REQUEST_TIMEOUT | StatusCode::PAYLOAD_TOO_LARGE => (header::CONNECTION, "close"),
            _ => return r,
        };
        r.headers_mut().insert(name, HeaderValue::from_static(value));
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_of_the_error_table_has_its_status_type_and_code() {
        let rows: [(ApiError, u16, &str, &str); 20] = [
            (ApiError::invalid_json("x"), 400, "invalid_request_error", "invalid_json"),
            (ApiError::invalid_value("temperature", "x"), 400, "invalid_request_error", "invalid_value"),
            (ApiError::unsupported_parameter("response_format", "x"), 400, "invalid_request_error", "unsupported_parameter"),
            (ApiError::unsupported_content("messages[0].content[1]", "x"), 400, "invalid_request_error", "unsupported_content"),
            (ApiError::context_length_exceeded("messages", 140_213, 131_072), 400, "invalid_request_error", "context_length_exceeded"),
            (ApiError::invalid_api_key(), 401, "authentication_error", "invalid_api_key"),
            (ApiError::model_not_found("gpt", &["a".into()]), 404, "invalid_request_error", "model_not_found"),
            (ApiError::not_found(), 404, "invalid_request_error", "not_found"),
            (ApiError::no_self_check(), 404, "invalid_request_error", "no_self_check"),
            (ApiError::method_not_allowed("GET", "/v1/completions"), 405, "invalid_request_error", "method_not_supported"),
            (ApiError::request_timeout(), 408, "invalid_request_error", "request_timeout"),
            (ApiError::request_too_large(10), 413, "invalid_request_error", "request_too_large"),
            (ApiError::queue_full(), 429, "rate_limit_error", "queue_full"),
            (ApiError::memory_full("x"), 429, "rate_limit_error", "memory_full"),
            (ApiError::internal("x"), 500, "server_error", "internal_error"),
            (ApiError::device_fault("x"), 500, "server_error", "device_fault"),
            (ApiError::numeric_fault("x"), 500, "server_error", "numeric_fault"),
            (ApiError::self_check_failed("x"), 500, "server_error", "self_check_failed"),
            (ApiError::not_ready(), 503, "server_error", "not_ready"),
            (ApiError::queue_timeout(), 503, "server_error", "queue_timeout"),
        ];
        for (e, status, kind, code) in rows {
            assert_eq!((e.status.as_u16(), e.kind, e.code), (status, kind, code));
            assert_eq!(e.body()["error"]["code"], code);
        }
        assert_eq!(ApiError::shutting_down().status.as_u16(), 503);
        for param in ["messages", "prompt", "input"] {
            let e = ApiError::context_length_exceeded(param, 140_213, 131_072);
            assert_eq!(e.body()["error"]["message"], "prompt is 140213 tokens; the context limit is 131072");
            assert_eq!(e.body()["error"]["param"], param);
            assert_eq!(ApiError::context_length_exceeded_by_far(param, 200_000, 131_072).body()["error"]["param"], param);
        }
        let header = |e: ApiError, name| e.into_response().headers().get(name).map(|v| v.to_str().unwrap().to_owned());
        assert_eq!(header(ApiError::queue_full(), header::RETRY_AFTER).as_deref(), Some("1"));
        assert_eq!(header(ApiError::memory_full("x"), header::RETRY_AFTER).as_deref(), Some("5"));
        for later in [ApiError::not_ready(), ApiError::queue_timeout(), ApiError::shutting_down()] {
            assert_eq!(header(later, header::RETRY_AFTER).as_deref(), Some("5"));
        }
        assert_eq!(header(ApiError::internal("x"), header::RETRY_AFTER), None);
        assert_eq!(header(ApiError::invalid_api_key(), header::WWW_AUTHENTICATE).as_deref(), Some("Bearer realm=\"sparkplug\""));
        assert_eq!(header(ApiError::not_found(), header::WWW_AUTHENTICATE), None);
        for (e, close) in [(ApiError::request_timeout(), Some("close")), (ApiError::request_too_large(1), Some("close")), (ApiError::queue_full(), None)] {
            assert_eq!(header(e, header::CONNECTION).as_deref(), close);
        }
    }
}

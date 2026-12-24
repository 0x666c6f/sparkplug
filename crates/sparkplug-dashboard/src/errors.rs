//! Errors in the format of the server's other routes (API_AND_CLI.md §6.9).
use std::borrow::Cow;

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::json;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    message: Cow<'static, str>,
    param: Option<&'static str>,
    /// In seconds.
    retry_after: Option<HeaderValue>,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, code: &'static str, message: impl Into<Cow<'static, str>>) -> ApiError {
        ApiError { status, kind, code, message: message.into(), param: None, retry_after: None }
    }

    fn after(self, seconds: u16) -> ApiError {
        ApiError { retry_after: Some(seconds.into()), ..self }
    }

    /// 400: a parameter has the wrong form or range.
    pub fn invalid_value(param: Option<&'static str>, message: &'static str) -> ApiError {
        ApiError { param, ..ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_value", message) }
    }

    /// 401, word for word as the API has it.
    pub fn invalid_api_key() -> ApiError {
        ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid_api_key", "missing or invalid bearer token")
    }

    /// 403: the browser says that another website sent this request.
    pub fn cross_site() -> ApiError {
        let message = "another website sent this request; to see the page, type its address into the address bar";
        ApiError::new(StatusCode::FORBIDDEN, "permission_error", "cross_site_request", message)
    }

    /// 403: nobody has said that other machines may ask.
    pub fn other_machine() -> ApiError {
        let message = "the dashboard answers only to the machine it runs on, and not through a proxy; to see it from another one, forward the port with \
                       ssh -L, or start the server with --dashboard-allow-other-machines";
        ApiError::new(StatusCode::FORBIDDEN, "permission_error", "other_machine", message)
    }

    /// 403: without a key, a name could be one that somebody else has pointed at this machine.
    pub fn foreign_host() -> ApiError {
        let message =
            "without an API key the dashboard answers only at an IP address or at localhost; to use it under another name, start the server with --api-key";
        ApiError::new(StatusCode::FORBIDDEN, "permission_error", "host_not_allowed", message)
    }

    /// 404.
    pub fn not_found(message: impl Into<Cow<'static, str>>) -> ApiError {
        ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", "not_found", message)
    }

    /// 405, word for word as the API has it.
    pub fn method_not_allowed(method: &str, path: &str) -> ApiError {
        ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "invalid_request_error", "method_not_supported", format!("Not allowed to {method} on {path}"))
    }

    /// 429.
    pub fn bundle_in_progress() -> ApiError {
        let message = "a bundle is being made or fetched already; retry shortly";
        ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "bundle_in_progress", message).after(2)
    }

    /// 500.
    pub fn internal(message: &'static str) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "internal_error", message)
    }

    /// 503: so many answers are on their way already that there is no room for another.
    pub fn too_many_answers(places: usize) -> ApiError {
        let message = format!("{places} answers of the dashboard are on their way already; retry shortly");
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "too_many_answers", message).after(2)
    }

    /// 503: every place for a viewer is taken.
    pub fn too_many_viewers(places: usize) -> ApiError {
        let message = format!("{places} viewers are watching already; close one, or read /v1/telemetry/snapshot");
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "too_many_viewers", message).after(5)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}});
        let mut r = super::json(self.status, body.to_string());
        if let Some(seconds) = self.retry_after {
            r.headers_mut().insert(header::RETRY_AFTER, seconds);
        }
        r
    }
}

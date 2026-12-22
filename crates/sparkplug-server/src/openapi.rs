//! `GET /openapi.json`: the description of this API, `sdk/openapi.json`. The tests of the SDK hold it against the server.
use axum::http::header;
use axum::routing::{get, MethodRouter};

use crate::AppState;

pub(crate) fn route() -> MethodRouter<AppState> {
    get(|| async { ([(header::CONTENT_TYPE, "application/json")], include_str!("../../../sdk/openapi.json")) })
}

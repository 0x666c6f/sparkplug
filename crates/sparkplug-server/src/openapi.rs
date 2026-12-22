//! `GET /openapi.json`: the description of this API, `sdk/openapi.json`. The file is not served yet: the path
//! answers as one that does not exist, whatever the method.
use axum::routing::{any, MethodRouter};

use crate::errors::ApiError;
use crate::AppState;

pub(crate) fn route() -> MethodRouter<AppState> {
    any(|| async { ApiError::not_found() })
}

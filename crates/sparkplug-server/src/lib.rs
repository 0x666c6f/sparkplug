//! sparkplug-server: the OpenAI-compatible HTTP surface of API_AND_CLI.md §6.
//!
//! M0 skeleton: routing, bearer authentication, `/healthz` (alias `/health`), `/v1/models`,
//! `/metrics` (engine counters plus the default-on telemetry of ADR-007), the error format of
//! §6.9, and request validation for `/v1/chat/completions`. Every accepted socket gets
//! `TCP_NODELAY` (on by default) so SSE token events leave as soon as they are written.
//! Generation over HTTP (Tekken v15 rendering §6.4, output parsing §6.5, SSE §6.3) arrives in M1;
//! until then a valid chat request is answered with 501 `not_implemented`.
pub mod template;

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use axum::{Json, Router};
use serde_json::{json, Value};
use sparkplug_core::engine::Engine;
use sparkplug_core::Health;

/// What the server says about the artifact it serves.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Names accepted in `model` and listed by `/v1/models` (`--served-model-name`).
    pub served_model_names: Vec<String>,
    /// `--api-key`: if set, every endpoint but health and metrics needs `Authorization: Bearer KEY`.
    pub api_key: Option<String>,
    /// `--max-body-bytes`.
    pub max_body_bytes: usize,
    /// Hex of the artifact UUID (`system_fingerprint`, `/v1/models`).
    pub artifact_uuid: String,
    pub residency: String,
    pub mtp_k: u8,
    /// `TCP_NODELAY` on every accepted connection (default on; `--no-tcp-nodelay` turns it off).
    pub tcp_nodelay: bool,
    /// `--max-concurrency` as configured (reported by `/healthz` and `/v1/models`).
    pub max_concurrency: u32,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            served_model_names: vec!["nemochonk-nano".into()],
            api_key: None,
            max_body_bytes: 32 << 20,
            artifact_uuid: String::new(),
            residency: "host".into(),
            mtp_k: 0,
            tcp_nodelay: true,
            max_concurrency: sparkplug_core::engine::DEFAULT_MAX_CONCURRENCY,
        }
    }
}

struct Inner {
    engine: Arc<Engine>,
    cfg: ServerConfig,
    started: Instant,
    conn: Arc<ConnCounters>,
}

/// Accepted connections, and how many got `TCP_NODELAY`.
#[derive(Debug, Default)]
pub struct ConnCounters {
    pub accepted: AtomicU64,
    pub nodelay: AtomicU64,
}

/// Applies the socket options of `cfg` to an accepted connection.
pub fn configure_socket(tcp: &tokio::net::TcpStream, cfg: &ServerConfig, counters: &ConnCounters) {
    counters.accepted.fetch_add(1, Ordering::Relaxed);
    if cfg.tcp_nodelay {
        match tcp.set_nodelay(true).and_then(|_| tcp.nodelay()) {
            Ok(true) => {
                counters.nodelay.fetch_add(1, Ordering::Relaxed);
            }
            Ok(false) => tracing::warn!("TCP_NODELAY did not stick on an accepted connection"),
            Err(e) => tracing::warn!("cannot set TCP_NODELAY: {e}"),
        }
    }
}

/// Shared server state.
#[derive(Clone)]
pub struct AppState(Arc<Inner>);

impl AppState {
    pub fn new(engine: Arc<Engine>, cfg: ServerConfig) -> AppState {
        AppState(Arc::new(Inner { engine, cfg, started: Instant::now(), conn: Arc::default() }))
    }

    pub fn connections(&self) -> &ConnCounters {
        &self.0.conn
    }
}

/// An error in the format of API_AND_CLI.md §6.9.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub code: &'static str,
    pub message: String,
    pub param: Option<&'static str>,
}

impl ApiError {
    fn invalid(code: &'static str, param: Option<&'static str>, message: impl Into<String>) -> ApiError {
        ApiError { status: StatusCode::BAD_REQUEST, kind: "invalid_request_error", code, message: message.into(), param }
    }
    fn new(status: StatusCode, kind: &'static str, code: &'static str, message: impl Into<String>) -> ApiError {
        ApiError { status, kind, code, message: message.into(), param: None }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}});
        let mut r = (self.status, Json(body)).into_response();
        if self.code == "queue_full" {
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        r
    }
}

/// The HTTP application.
pub fn router(state: AppState) -> Router {
    let limit = state.0.cfg.max_body_bytes;
    let api = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(middleware::from_fn_with_state(state.clone(), authenticate));
    Router::new()
        .route("/healthz", get(healthz))
        .route("/health", get(healthz))
        .route("/metrics", get(metrics))
        .merge(api)
        .fallback(|| async { ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", "not_found", "unknown path") })
        .layer(axum::extract::DefaultBodyLimit::max(limit))
        .with_state(state)
}

/// Serves `router(state)` on `listener` until `shutdown` resolves. Accepted sockets get the
/// options of [`configure_socket`] (`TCP_NODELAY` by default).
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: AppState,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let (cfg, counters) = (state.0.cfg.clone(), state.0.conn.clone());
    let listener = listener.tap_io(move |tcp| configure_socket(tcp, &cfg, &counters));
    axum::serve(listener, router(state)).with_graceful_shutdown(shutdown).await
}

async fn authenticate(State(s): State<AppState>, headers: HeaderMap, req: Request, next: Next) -> Response {
    if let Some(key) = &s.0.cfg.api_key {
        let ok = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|t| constant_time_eq(t.as_bytes(), key.as_bytes()));
        if !ok {
            return ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid_api_key", "missing or invalid bearer token").into_response();
        }
    }
    next.run(req).await
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn healthz(State(s): State<AppState>) -> Response {
    let e = &s.0.engine;
    let (code, body) = match e.health() {
        Health::Starting => (StatusCode::SERVICE_UNAVAILABLE, json!({"status": "starting"})),
        h @ (Health::Ready | Health::Busy) => (
            StatusCode::OK,
            json!({"status": "ready", "state": format!("{h:?}"), "queue_depth": e.stats().queued, "active": e.stats().active,
                   "max_concurrency": s.0.cfg.max_concurrency, "uptime_s": s.0.started.elapsed().as_secs_f64()}),
        ),
        Health::Draining | Health::Stopped => (StatusCode::SERVICE_UNAVAILABLE, json!({"status": "draining"})),
        Health::Failed => (StatusCode::SERVICE_UNAVAILABLE, json!({"status": "failed", "error": "the engine failed; see the server log"})),
    };
    (code, Json(body)).into_response()
}

fn created_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

async fn models(State(s): State<AppState>) -> Json<Value> {
    let info = s.0.engine.info();
    let cfg = &s.0.cfg;
    let data: Vec<Value> = cfg
        .served_model_names
        .iter()
        .map(|name| {
            json!({
                "id": name, "object": "model", "created": created_unix(), "owned_by": "sparkplug",
                "max_model_len": info.max_context,
                "x_sparkplug": {"arch": info.arch.name(), "recipe": info.recipe.name(), "artifact_uuid": cfg.artifact_uuid,
                                "mtp_k": cfg.mtp_k, "residency": cfg.residency, "max_concurrency": cfg.max_concurrency}
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn metrics(State(s): State<AppState>) -> Response {
    let e = &s.0.engine;
    let st = e.stats();
    let info = e.info();
    let mut m = String::new();
    let mut series = |name: &str, kind: &str, lines: &[(String, f64)]| {
        let _ = writeln!(m, "# TYPE sparkplug_{name} {kind}");
        for (labels, v) in lines {
            let _ = writeln!(m, "sparkplug_{name}{labels} {v}");
        }
    };
    series(
        "build_info",
        "gauge",
        &[(
            format!(
                "{{version=\"{}\",arch=\"{}\",recipe=\"{}\",artifact_uuid=\"{}\"}}",
                env!("CARGO_PKG_VERSION"),
                info.arch.name(),
                info.recipe.name(),
                s.0.cfg.artifact_uuid
            ),
            1.0,
        )],
    );
    let h = e.health();
    let states = [
        ("starting", Health::Starting),
        ("ready", Health::Ready),
        ("busy", Health::Busy),
        ("draining", Health::Draining),
        ("stopped", Health::Stopped),
        ("failed", Health::Failed),
    ];
    series("engine_state", "gauge", &states.map(|(n, x)| (format!("{{state=\"{n}\"}}"), (h == x) as u8 as f64)));
    let outcome = |o: &str, v: u64| (format!("{{outcome=\"{o}\"}}"), v as f64);
    series(
        "requests_total",
        "counter",
        &[outcome("completed", st.completed), outcome("cancelled", st.cancelled), outcome("rejected", st.rejected_queue_full), outcome("failed", st.failed)],
    );
    series("queue_depth", "gauge", &[(String::new(), st.queued as f64)]);
    series("prompt_tokens_total", "counter", &[(String::new(), st.prompt_tokens as f64)]);
    series("prompt_tokens_cached_total", "counter", &[(String::new(), st.cached_tokens as f64)]);
    series("generation_tokens_total", "counter", &[(String::new(), st.generated_tokens as f64)]);
    let graph = st.steps.saturating_sub(st.host_sampler_steps);
    series("sampler_steps_total", "counter", &[("{site=\"graph\"}".into(), graph as f64), ("{site=\"host\"}".into(), st.host_sampler_steps as f64)]);
    series("active_requests", "gauge", &[(String::new(), st.active as f64)]);
    series("max_concurrency", "gauge", &[(String::new(), s.0.cfg.max_concurrency as f64)]);
    let c = &s.0.conn;
    series("http_connections_total", "counter", &[(String::new(), c.accepted.load(Ordering::Relaxed) as f64)]);
    series("http_connections_nodelay_total", "counter", &[(String::new(), c.nodelay.load(Ordering::Relaxed) as f64)]);
    e.telemetry().render_prometheus(&mut m);
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], m).into_response()
}

/// Validates a chat request (API_AND_CLI.md §6.1) as far as M0 can without rendering it.
pub fn validate_chat(body: &[u8], served: &[String]) -> Result<Value, ApiError> {
    let v: Value = serde_json::from_slice(body).map_err(|e| ApiError::invalid("invalid_json", None, format!("body is not JSON: {e}")))?;
    let obj = v.as_object().ok_or_else(|| ApiError::invalid("invalid_json", None, "body must be a JSON object"))?;
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid("invalid_value", Some("model"), "`model` is required and must be a string"))?;
    if !served.iter().any(|m| m == model) {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            format!("model {model:?} is not served; served: {}", served.join(", ")),
        ));
    }
    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::invalid("invalid_value", Some("messages"), "`messages` is required and must be an array"))?;
    if messages.is_empty() {
        return Err(ApiError::invalid("invalid_value", Some("messages"), "`messages` must not be empty"));
    }
    for m in messages {
        match m.get("role").and_then(Value::as_str) {
            Some("system" | "user" | "assistant" | "tool") => {}
            _ => return Err(ApiError::invalid("invalid_value", Some("messages"), "each message needs a role of system, user, assistant or tool")),
        }
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {}
                    Some(t) => return Err(ApiError::invalid("unsupported_content", Some("messages"), format!("content part type {t:?} is not supported"))),
                    None => return Err(ApiError::invalid("invalid_value", Some("messages"), "content parts need a type")),
                }
            }
        }
    }
    if let Some(n) = obj.get("n") {
        if n.as_u64() != Some(1) {
            return Err(ApiError::invalid("n_not_supported", Some("n"), "only n = 1 is supported"));
        }
    }
    if let Some(rf) = obj.get("response_format") {
        if rf.get("type").and_then(Value::as_str) != Some("text") {
            return Err(ApiError::invalid("unsupported_parameter", Some("response_format"), "only response_format {\"type\":\"text\"} is supported"));
        }
    }
    if let Some(t) = obj.get("temperature") {
        if !t.as_f64().is_some_and(|t| (0.0..=2.0).contains(&t)) {
            return Err(ApiError::invalid("invalid_value", Some("temperature"), "temperature must be a number in [0, 2]"));
        }
    }
    if let Some(p) = obj.get("top_p") {
        if !p.as_f64().is_some_and(|p| p > 0.0 && p <= 1.0) {
            return Err(ApiError::invalid("invalid_value", Some("top_p"), "top_p must be a number in (0, 1]"));
        }
    }
    Ok(v)
}

async fn chat_completions(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    let body = match body {
        Ok(b) => b,
        Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                "request_too_large",
                format!("the body exceeds {} bytes", s.0.cfg.max_body_bytes),
            )
            .into_response()
        }
        Err(e) => return ApiError::invalid("invalid_json", None, e.body_text()).into_response(),
    };
    match s.0.engine.health() {
        Health::Ready | Health::Busy => {}
        Health::Starting => return ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "not_ready", "the engine is starting").into_response(),
        Health::Draining | Health::Stopped => {
            return ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", "shutting_down", "the server is shutting down").into_response()
        }
        Health::Failed => return ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "device_fault", "the engine failed").into_response(),
    }
    if let Err(e) = validate_chat(&body, &s.0.cfg.served_model_names) {
        return e.into_response();
    }
    ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "server_error",
        "not_implemented",
        "chat generation over HTTP arrives in M1 (Tekken v15 rendering and output parsing); use `sparkplug run`",
    )
    .into_response()
}

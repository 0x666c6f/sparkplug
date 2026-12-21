//! The HTTP surface (API_AND_CLI.md §6) against a real engine on the tiny fixture.
use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, RouterConfig};
use sparkplug_core::ids::RecipeId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_format::MemStore;
use sparkplug_server::{router, AppState, ServerConfig};
use tower::ServiceExt;

fn artifact() -> &'static [u8] {
    static A: OnceLock<Vec<u8>> = OnceLock::new();
    A.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, r) = sparkplug_format::fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
        std::fs::read(r.output).unwrap()
    })
}

fn app(api_key: Option<&str>) -> axum::Router {
    let store = Arc::new(MemStore::from_bytes(artifact()).unwrap());
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut backend = ReferenceBackend::new();
    let pool =
        HostStatePool::new(arch.state_geometry(), PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 4 }, &mut backend)
            .unwrap();
    let cfg = EngineConfig { max_context: 1024, ..Default::default() };
    let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap();
    let sc = ServerConfig {
        served_model_names: vec!["spark".into(), "nemochonk-nano".into()],
        api_key: api_key.map(Into::into),
        artifact_uuid: "3f9a1c2e".into(),
        max_body_bytes: 4096,
        ..Default::default()
    };
    router(AppState::new(Arc::new(engine), sc))
}

async fn call(app: &axum::Router, req: Request<Body>) -> (StatusCode, Vec<(String, String)>, String) {
    let r = app.clone().oneshot(req).await.unwrap();
    let status = r.status();
    let headers = r.headers().iter().map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string())).collect();
    let body = String::from_utf8(r.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    (status, headers, body)
}

fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

fn chat(body: &str) -> Request<Body> {
    Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

fn error_code(body: &str) -> String {
    let v: Value = serde_json::from_str(body).unwrap();
    assert!(v["error"]["message"].is_string() && v["error"]["type"].is_string(), "{body}");
    v["error"]["code"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn healthz_reports_ready_with_queue_depth() {
    let app = app(None);
    for path in ["/healthz", "/health"] {
        let (s, _, body) = call(&app, get(path)).await;
        assert_eq!(s, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "ready");
        assert_eq!(v["state"], "Ready");
        assert_eq!(v["queue_depth"], 0);
        assert!(v["uptime_s"].as_f64().unwrap() >= 0.0);
    }
}

#[tokio::test]
async fn models_lists_every_served_name_for_the_same_artifact() {
    let (s, _, body) = call(&app(None), get("/v1/models")).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["spark", "nemochonk-nano"]);
    let m = &v["data"][0];
    assert_eq!((m["object"].as_str(), m["owned_by"].as_str(), m["max_model_len"].as_u64()), (Some("model"), Some("sparkplug"), Some(1024)));
    assert_eq!(m["x_sparkplug"]["arch"], "tiny_fixture");
    assert_eq!(m["x_sparkplug"]["recipe"], "w25-int4-mxfp8");
    assert_eq!(m["x_sparkplug"]["artifact_uuid"], "3f9a1c2e");
}

#[tokio::test]
async fn metrics_are_prometheus_text_with_the_sparkplug_prefix() {
    let (s, h, body) = call(&app(None), get("/metrics")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(h.iter().any(|(k, v)| k == "content-type" && v.starts_with("text/plain; version=0.0.4")));
    assert!(body.contains("sparkplug_engine_state{state=\"ready\"} 1\n"), "{body}");
    assert!(body.contains("sparkplug_engine_state{state=\"failed\"} 0\n"));
    assert!(body.contains("sparkplug_queue_depth 0\n"));
    assert!(body.contains("# TYPE sparkplug_requests_total counter\n"));
    for line in body.lines().filter(|l| !l.starts_with('#')) {
        assert!(line.starts_with("sparkplug_"), "{line}");
    }
}

#[tokio::test]
async fn api_key_guards_the_api_but_not_health_or_metrics() {
    let app = app(Some("s3cret"));
    let (s, _, body) = call(&app, get("/v1/models")).await;
    assert_eq!((s, error_code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"));
    let wrong = Request::get("/v1/models").header("authorization", "Bearer nope").body(Body::empty()).unwrap();
    assert_eq!(call(&app, wrong).await.0, StatusCode::UNAUTHORIZED);
    let right = Request::get("/v1/models").header("authorization", "Bearer s3cret").body(Body::empty()).unwrap();
    assert_eq!(call(&app, right).await.0, StatusCode::OK);
    assert_eq!(call(&app, get("/healthz")).await.0, StatusCode::OK);
    assert_eq!(call(&app, get("/metrics")).await.0, StatusCode::OK);
}

#[tokio::test]
async fn chat_requests_are_validated_with_openai_error_codes() {
    let app = app(None);
    let cases = [
        ("{not json", StatusCode::BAD_REQUEST, "invalid_json"),
        (r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}"#, StatusCode::NOT_FOUND, "model_not_found"),
        (r#"{"model":"spark","messages":[{"role":"user","content":"hi"}],"n":2}"#, StatusCode::BAD_REQUEST, "n_not_supported"),
        (
            r#"{"model":"spark","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#,
            StatusCode::BAD_REQUEST,
            "unsupported_content",
        ),
        (
            r#"{"model":"spark","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#,
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (r#"{"model":"spark","messages":[{"role":"user","content":"hi"}],"temperature":3}"#, StatusCode::BAD_REQUEST, "invalid_value"),
        (r#"{"model":"spark"}"#, StatusCode::BAD_REQUEST, "invalid_value"),
        (r#"{"model":"spark","messages":[{"role":"user","content":"hi"}]}"#, StatusCode::NOT_IMPLEMENTED, "not_implemented"),
    ];
    for (body, status, code) in cases {
        let (s, _, out) = call(&app, chat(body)).await;
        assert_eq!((s, error_code(&out)), (status, code.to_string()), "{body}");
    }
}

#[tokio::test]
async fn unknown_paths_and_oversized_bodies_use_the_error_format() {
    let app = app(None);
    let (s, _, body) = call(&app, get("/v1/completions")).await;
    assert_eq!((s, error_code(&body).as_str()), (StatusCode::NOT_FOUND, "not_found"));
    let big = format!(r#"{{"model":"spark","messages":[{{"role":"user","content":"{}"}}]}}"#, "x".repeat(8192));
    let (s, _, body) = call(&app, chat(&big)).await;
    assert_eq!((s, error_code(&body).as_str()), (StatusCode::PAYLOAD_TOO_LARGE, "request_too_large"));
}

#[tokio::test]
async fn metrics_include_default_on_telemetry_with_sub_ms_buckets() {
    let (_, _, body) = call(&app(None), get("/metrics")).await;
    for needle in [
        "sparkplug_telemetry_enabled 1\n",
        "# TYPE sparkplug_itl_seconds histogram\n",
        "sparkplug_itl_seconds_bucket{le=\"0.0005\"} 0\n",
        "sparkplug_decode_step_seconds_bucket{le=\"0.0001\"} 0\n",
        "# TYPE sparkplug_sse_event_gap_seconds histogram\n",
        "sparkplug_requests_by_mode_total{mode=\"lossless_k0\"} 0\n",
        "sparkplug_requests_by_mode_total{mode=\"speculative\"} 0\n",
        "sparkplug_requests_by_mode_total{mode=\"lossy\"} 0\n",
        "sparkplug_http_connections_total",
    ] {
        assert!(body.contains(needle), "missing {needle:?} in\n{body}");
    }
    for line in body.lines().filter(|l| !l.starts_with('#')) {
        assert!(line.starts_with("sparkplug_"), "{line}");
    }
}

#[test]
fn tcp_nodelay_is_on_by_default() {
    assert!(ServerConfig::default().tcp_nodelay);
}

/// Every accepted socket gets TCP_NODELAY (SSE token events must not wait for Nagle's algorithm).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn accepted_sockets_get_tcp_nodelay() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let store = Arc::new(MemStore::from_bytes(artifact()).unwrap());
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut backend = ReferenceBackend::new();
    let pool =
        HostStatePool::new(arch.state_geometry(), PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 4 }, &mut backend)
            .unwrap();
    let engine = Engine::open(
        EngineConfig { max_context: 1024, ..Default::default() },
        EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) },
    )
    .unwrap();
    let state = AppState::new(Arc::new(engine), ServerConfig::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(sparkplug_server::serve(listener, state, async move {
        let _ = rx.await;
    }));
    let mut last = String::new();
    for _ in 0..2 {
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();
        last.clear();
        s.read_to_string(&mut last).await.unwrap();
    }
    let _ = tx.send(());
    server.await.unwrap().unwrap();
    assert!(last.contains("sparkplug_http_connections_total 2\n"), "{last}");
    assert!(last.contains("sparkplug_http_connections_nodelay_total 2\n"), "{last}");
}

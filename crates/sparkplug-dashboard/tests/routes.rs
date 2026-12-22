//! What each route answers, and how it fits into a server that has routes of its own.
mod common;

use std::sync::Arc;

use axum::routing::get as route;
use axum::Router;
use common::*;
use sparkplug_dashboard::{router, router_counted, Access, Counters, ExpertQuery};
use tokio::sync::Notify;

fn text(body: &[u8]) -> &str {
    std::str::from_utf8(body).unwrap()
}

#[tokio::test]
async fn the_data_is_the_sources_json_and_nobody_keeps_it() {
    let app: Router = router(Script::new(), Access::default());
    for (uri, starts) in [
        ("/v1/telemetry/snapshot", r#"{"schema":1,"build""#),
        ("/v1/telemetry/history", r#"{"schema":1,"res_s":1}"#),
        ("/v1/telemetry/history?res=1s", r#"{"schema":1,"res_s":1}"#),
        ("/v1/telemetry/history?res=1m", r#"{"schema":1,"res_s":60}"#),
        ("/debug/requests", r#"{"page":"Requests"}"#),
        ("/debug/requests/812", r#"{"page":"Request(812)"}"#),
        ("/debug/memory", r#"{"page":"Memory"}"#),
        ("/debug/config", r#"{"page":"Config"}"#),
        ("/debug/anomalies", r#"{"page":"Anomalies"}"#),
    ] {
        let (status, headers, body) = get(&app, uri).await;
        assert!(status.is_success() && text(&body).starts_with(starts), "{uri}: {}", text(&body));
        assert_eq!((&headers["content-type"], &headers["cache-control"]), (&"application/json".parse().unwrap(), &"no-store".parse().unwrap()), "{uri}");
    }
}

#[tokio::test]
async fn a_slash_too_many_leads_to_the_page() {
    let app: Router = router(Script::new(), Access::default());
    let (status, headers, _) = get(&app, "/dashboard/").await;
    // Relative, for a server behind a proxy that puts something in front of its paths.
    assert_eq!((status.as_u16(), &headers["location"]), (307, &"../dashboard".parse().unwrap()));
}

#[tokio::test]
async fn the_counts_of_the_experts_are_asked_for_by_phase_and_time() {
    let script = Script::new();
    let app: Router = router(script.clone(), Access::default());
    for (query, prefill, window_s) in
        [("", false, None), ("?phase=decode&window=60s", false, Some(60)), ("?phase=prefill", true, None), ("?window=3600s&phase=prefill", true, Some(3600))]
    {
        assert_eq!(get(&app, &format!("/v1/telemetry/experts{query}")).await.0.as_u16(), 200);
        assert_eq!(*script.counted.lock().unwrap(), Some(ExpertQuery { prefill, window_s }), "{query}");
    }
    for (query, param) in [("?phase=both", "phase"), ("?window=60", "window"), ("?window=0s", "window"), ("?window=1m", "window"), ("?window=-1s", "window")] {
        let (status, _, body) = get(&app, &format!("/v1/telemetry/experts{query}")).await;
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!((status.as_u16(), v["error"]["param"].as_str()), (400, Some(param)), "{query}");
    }
    let (status, _, body) = get(&app, "/v1/telemetry/history?res=5s").await;
    assert_eq!((status.as_u16(), error(&body).0.as_str()), (400, "invalid_value"));
    // Nobody counts them.
    *script.broken.lock().unwrap() = true;
    let (status, _, body) = get(&app, "/v1/telemetry/experts").await;
    assert_eq!((status.as_u16(), error(&body).0.as_str()), (404, "not_found"));
    assert!(error(&body).1.contains("--profile-experts"));
}

#[tokio::test]
async fn a_request_nobody_knows_is_not_found() {
    let app: Router = router(Script::new(), Access::default());
    for id in ["404", "abc", "-1", "1.5", "18446744073709551616"] {
        let (status, _, body) = get(&app, &format!("/debug/requests/{id}")).await;
        assert_eq!((status.as_u16(), error(&body).0.as_str()), (404, "not_found"), "{id}");
    }
}

#[tokio::test]
async fn readyz_says_why_a_server_is_not_ready() {
    let script = Script::new();
    let app: Router = router(script.clone(), Access::default());
    let (status, _, body) = get(&app, "/readyz").await;
    assert_eq!((status.as_u16(), text(&body)), (200, r#"{"ready":true,"reasons":[],"queued":2,"active":1}"#));
    let not = sparkplug_dashboard::Readiness { ready: false, reasons: vec!["weights_damaged".into()], queued: 0, active: 1 };
    *script.ready.lock().unwrap() = not;
    let (status, _, body) = get(&app, "/readyz").await;
    assert_eq!((status.as_u16(), text(&body)), (503, r#"{"ready":false,"reasons":["weights_damaged"],"queued":0,"active":1}"#));
}

#[tokio::test]
async fn one_bundle_is_made_at_a_time() {
    let script = Script::new();
    let app: Router = router(script.clone(), Access::default());
    let gate = Arc::new(Notify::new());
    *script.gate.lock().unwrap() = Some(gate.clone());
    let first = tokio::spawn({
        let app = app.clone();
        async move { get(&app, "/debug/bundle").await }
    });
    // Until the first has begun, the second would be the first.
    while Arc::strong_count(&gate) < 3 {
        tokio::task::yield_now().await;
    }
    let (status, headers, body) = get(&app, "/debug/bundle").await;
    assert_eq!((status.as_u16(), error(&body).0.as_str()), (429, "bundle_in_progress"));
    assert_eq!(headers["retry-after"], "2");
    gate.notify_one();
    let (status, headers, body) = first.await.unwrap();
    assert_eq!((status.as_u16(), &body[..]), (200, &b"\x1f\x8bbundle"[..]));
    assert_eq!((&headers["content-type"], &headers["cache-control"]), (&"application/gzip".parse().unwrap(), &"no-store".parse().unwrap()));
    let name = headers["content-disposition"].to_str().unwrap();
    assert!(name.starts_with("attachment; filename=\"sparkplug-bundle-20") && name.ends_with("Z-6d795e7.tar.gz\""), "{name}");
    // One that is given up makes room as well.
    let given_up = tokio::time::timeout(20 * MS, get(&app, "/debug/bundle")).await;
    assert!(given_up.is_err());
    *script.gate.lock().unwrap() = None;
    assert_eq!(get(&app, "/debug/bundle").await.0.as_u16(), 200);
    // What went wrong is for the log: it can name a directory.
    *script.broken.lock().unwrap() = true;
    let (status, _, body) = get(&app, "/debug/bundle").await;
    assert_eq!((status.as_u16(), error(&body).0.as_str()), (500, "internal_error"));
    assert!(!text(&body).contains("somebody"), "{}", text(&body));
}

#[tokio::test]
async fn the_routes_fit_into_a_server_with_a_state_and_a_fallback_of_its_own() {
    #[derive(Clone)]
    struct State(&'static str);
    let counters = Arc::new(Counters::default());
    let extra: Router<State> = router_counted(Script::new(), Access::default(), counters.clone());
    let app: Router = Router::new()
        .route("/healthz", route(|axum::extract::State(s): axum::extract::State<State>| async move { s.0 }))
        .merge(extra)
        .fallback(|| async { (axum::http::StatusCode::NOT_FOUND, "the server's own") })
        .with_state(State("ready"));
    assert_eq!(get(&app, "/healthz").await.2, "ready");
    assert_eq!(get(&app, "/readyz").await.0.as_u16(), 200);
    for unknown in ["/", "/dashboard/app.map", "/debug", "/v1/telemetry"] {
        assert_eq!(get(&app, unknown).await.2, "the server's own", "{unknown}");
    }
    assert_eq!((counters.viewers(), counters.frames_skipped()), (0, 0));
}

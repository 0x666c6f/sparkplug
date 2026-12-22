//! Four, eight and sixteen clients at once, on all three endpoints that generate.
mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_format::fixture::N_SPECIAL;
use sparkplug_server::Outcome;

fn hi() -> Value {
    json!([{"role": "user", "content": "hi"}])
}

/// The tiny model says `a`, over and over.
fn only_a() -> Value {
    json!({ (N_SPECIAL + b'a' as usize).to_string(): 100 })
}

// ---------------------------------------------------------------------------------------------
// Places in the engine.
// ---------------------------------------------------------------------------------------------

/// The defaults of `serve`, eight slots and a queue of eight, are enough for sixteen clients with one
/// request each at a time, also if it is the server that ends their answers: the place of the last answer
/// may still be on its way back from the engine when its client comes with the next request.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sixteen_clients_fit_the_defaults_whoever_ends_their_answers() {
    const EACH: usize = 40;
    let rig = real(server_config(), EngineOptions { slots: 8, max_concurrency: 8, queue_capacity: 8, ..Default::default() });
    let ends = [json!({"stop": "aaa"}), json!({"stop": ["b", "aa"], "stream": true}), json!({"max_tokens": 4}), json!({"stop": "aaaa", "stream": true})];
    let clients: Vec<_> = (0..16)
        .map(|i| {
            let mut ask = json!({"messages": hi(), "temperature": 0, "max_tokens": 12, "logit_bias": only_a()});
            ask.as_object_mut().unwrap().extend(ends[i % ends.len()].as_object().unwrap().clone());
            let (app, body) = (rig.app.clone(), body(ask));
            tokio::spawn(async move {
                for turn in 0..EACH {
                    let (status, _, text) = call(&app, chat(&body)).await;
                    assert_eq!(status, StatusCode::OK, "client {i}, request {turn}: {text}");
                }
            })
        })
        .collect();
    for client in clients {
        client.await.unwrap();
    }
    let m = rig.state.metrics();
    assert_eq!((m.outcome(Outcome::Stop), m.outcome(Outcome::Length), m.outcome(Outcome::Rejected)), (12 * EACH as u64, 4 * EACH as u64, 0));
    until("every slot is free", || rig.engine.stats().active == 0).await;
}

/// The same step by step. A place on its way back is as good as free, for one request: that waits for it,
/// and the next is told that the queue is full. Whoever leaves while it waits leaves the place to others.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_place_on_its_way_back_is_free_for_one_request() {
    let rig = real(server_config(), EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 1, pause_on: Some(decode_start()), ..Default::default() });
    let ask = || {
        let (app, body) = (rig.app.clone(), body(json!({"messages": hi(), "temperature": 0, "max_tokens": 12, "logit_bias": only_a()})));
        tokio::spawn(async move { call(&app, chat(&body)).await.0 })
    };
    let first = ask();
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let queued = ask();
    until("the queue is full", || rig.engine.stats().queued == 1).await;
    assert_eq!(ask().await.unwrap(), StatusCode::TOO_MANY_REQUESTS, "nothing is on its way back");

    // The first client leaves. The engine is in the middle of a step, and does not know.
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    let leaves = ask();
    tokio::time::sleep(50 * MS).await;
    assert!(!leaves.is_finished(), "refused, for a place that is as good as free");
    assert_eq!(ask().await.unwrap(), StatusCode::TOO_MANY_REQUESTS, "there is no second one");
    leaves.abort();
    assert!(leaves.await.unwrap_err().is_cancelled());
    let waits = ask();
    tokio::time::sleep(50 * MS).await;
    assert!(!waits.is_finished(), "refused, although nobody waits for the place any more");
    rig.gate.open();
    assert_eq!((queued.await.unwrap(), waits.await.unwrap()), (StatusCode::OK, StatusCode::OK));

    // The one that left while it waited was never the engine's.
    let (m, st) = (rig.state.metrics(), rig.engine.stats());
    assert_eq!([Outcome::Length, Outcome::Rejected, Outcome::Cancelled].map(|o| m.outcome(o)), [2, 3, 1]);
    assert_eq!((st.completed, st.cancelled), (2, 1));
}

/// Two requests for many choices, which would take every slot and every place in the queue, on the defaults
/// of `serve`. Their choices can wait; the requests of others are not refused for them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_choices_of_a_few_leave_room_for_the_requests_of_others() {
    let o = EngineOptions { slots: 8, max_concurrency: 8, queue_capacity: 8, max_context: 4096, ..Default::default() };
    let rig = real(server_config(), o);
    let ask = |n: usize, tokens: usize| {
        let body = body(json!({"messages": hi(), "temperature": 0, "max_tokens": tokens, "n": n, "logit_bias": only_a()}));
        let app = rig.app.clone();
        tokio::spawn(async move { call(&app, chat(&body)).await })
    };
    let many = [ask(24, 100), ask(24, 100)];
    until("every slot is taken", || rig.engine.stats().active == 8).await;
    tokio::time::sleep(100 * MS).await;
    let others: Vec<_> = (0..3).map(|_| ask(1, 4)).collect();
    for other in others {
        let (status, _, text) = other.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{text}; {:?}", rig.engine.stats());
    }
    for one in many {
        let (status, _, text) = one.await.unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((status, v["choices"].as_array().map(Vec::len), &v["usage"]["completion_tokens"]), (StatusCode::OK, Some(24), &json!(2_400)));
    }
}

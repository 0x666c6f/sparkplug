//! The structured request log (ROADMAP M3 item 6): every chat request that reaches the engine
//! leaves exactly one event of target `sparkplug::request`, whatever the outcome, carrying the
//! fields an operator needs to explain it without the metrics page. `--log-format json` turns
//! these fields into JSON keys (`tracing-subscriber`'s formatter), so the field set is the format.
mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::Rejected;
use tracing::field::{Field, Visit};
use tracing::Level;
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

/// One captured event: its level and its fields, rendered as text.
#[derive(Debug, Clone)]
struct Logged {
    level: Level,
    fields: BTreeMap<String, String>,
}

impl Logged {
    fn get(&self, name: &str) -> &str {
        self.fields.get(name).map(String::as_str).unwrap_or_else(|| panic!("no field {name} in {self:?}"))
    }
}

/// Collects the `sparkplug::request` events.
#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<Logged>>>);

impl Capture {
    fn take(&self) -> Vec<Logged> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

struct Fields<'a>(&'a mut BTreeMap<String, String>);

impl Visit for Fields<'_> {
    fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
        self.0.insert(f.name().into(), format!("{v:?}"));
    }
    fn record_str(&mut self, f: &Field, v: &str) {
        self.0.insert(f.name().into(), v.into());
    }
}

impl<S: tracing::Subscriber> Layer<S> for Capture {
    fn on_event(&self, e: &tracing::Event<'_>, _: Context<'_, S>) {
        if e.metadata().target() != "sparkplug::request" {
            return;
        }
        let mut fields = BTreeMap::new();
        e.record(&mut Fields(&mut fields));
        self.0.lock().unwrap().push(Logged { level: *e.metadata().level(), fields });
    }
}

const WEATHER: &str = r#""tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]"#;

fn body(extra: &str) -> String {
    format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], {extra}}}"#)
}

// Current-thread runtime: the default subscriber of this thread also sees the stream's task.
#[tokio::test]
async fn every_request_leaves_one_structured_event_whatever_its_outcome() {
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(capture.clone()));
    let rig = scripted(server_config());

    // An answer with reasoning and a tool call, part of the prompt restored from the cache.
    let steps = rig.steps(&[&["[THINK]", "Hm", "[/THINK]"], &["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Paris"}"#, "</s>"]]);
    let completion = steps.iter().map(Vec::len).sum::<usize>();
    rig.source.script_cached(steps, 64);
    let v = rig.complete(&body(WEATHER)).await;
    let logged = capture.take();
    assert_eq!(logged.len(), 1, "{logged:?}");
    let e = &logged[0];
    assert_eq!(e.level, Level::INFO);
    assert_eq!(e.get("id"), v["id"].as_str().unwrap(), "the log names the response's id");
    assert_eq!(e.get("model"), "spark");
    assert_eq!(e.get("stream"), "false");
    assert_eq!(e.get("finish_reason"), "tool_calls");
    assert_eq!(e.get("prompt_tokens"), v["usage"]["prompt_tokens"].to_string());
    assert_eq!(e.get("cached_tokens"), "64");
    assert_eq!(e.get("completion_tokens"), completion.to_string());
    assert_eq!(e.get("reasoning_tokens"), v["usage"]["completion_tokens_details"]["reasoning_tokens"].to_string());
    assert_eq!((e.get("tool_calls"), e.get("tool_calls_invalid_json")), ("1", "0"));
    for timing in ["queue_wait_ms", "ttft_ms", "total_ms"] {
        assert!(e.get(timing).parse::<f64>().is_ok_and(|t| t >= 0.0), "{timing}: {e:?}");
    }

    // A stream that ends at the EOS.
    rig.say(&[&["abc", "</s>"]]);
    rig.stream(&body(r#""stream": true"#)).await;
    let logged = capture.take();
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert_eq!((logged[0].get("stream"), logged[0].get("finish_reason")), ("true", "stop"));

    // An answer the server ended says what ended it: a stop string, or a call that was not allowed.
    rig.say(&[&["abcEND"], &["d", "</s>"]]);
    rig.complete(&body(r#""stop": "END""#)).await;
    rig.say(&[&["No", "[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"]]);
    rig.complete(&body(r#""max_tokens": 9"#)).await;
    let logged = capture.take();
    assert_eq!(logged.len(), 2, "{logged:?}");
    assert_eq!((logged[0].get("finish_reason"), logged[0].get("cut")), ("stop", "stop_string"));
    assert_eq!((logged[1].get("finish_reason"), logged[1].get("cut"), logged[1].get("tool_calls")), ("stop", "tool_call", "0"));

    // Refused at admission: a warning with the error code.
    rig.source.reject_next(Rejected::QueueFull);
    let (status, _) = rig.post(&body(r#""max_tokens": 4"#)).await;
    assert_eq!(status.as_u16(), 429);
    let logged = capture.take();
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert_eq!(logged[0].level, Level::WARN);
    assert_eq!((logged[0].get("outcome"), logged[0].get("code")), ("rejected", "queue_full"));

    // Invalid before anything was submitted: the 400 is the client's answer, not a request event.
    let (status, _) = rig.post(r#"{"model": "spark", "messages": [], "n": 2}"#).await;
    assert_eq!(status.as_u16(), 400);
    assert!(capture.take().is_empty());
}

#[tokio::test]
async fn a_request_the_client_abandons_is_logged_as_cancelled() {
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(capture.clone()));
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let request = body(r#""max_tokens": 4"#);
    let response = tokio::spawn(async move { call(&app, chat(&request)).await });
    rig.source.feed(0).await;
    // The client goes away before any answer: the handler's future is dropped.
    response.abort();
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");
    let logged = capture.take();
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert_eq!((logged[0].level, logged[0].get("outcome")), (Level::INFO, "cancelled"));
    assert_eq!(logged[0].get("completion_tokens"), "0");
}

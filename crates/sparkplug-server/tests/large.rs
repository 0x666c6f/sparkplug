//! P2-10: large request bodies. Reading one is a second's work at the size limit: it must not hold up
//! the runtime that serves everybody else, nor be done for a prompt that cannot fit.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::json;
use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};
use sparkplug_format::Tekken;
use sparkplug_server::{router, AppState};

/// The rig's tokenizer, which notes the long texts it is given, and on which threads, and can be made
/// to take its time over them.
struct Watched {
    inner: Tekken,
    seen: Mutex<Vec<(usize, ThreadId)>>,
    reading: AtomicUsize,
    held: Mutex<bool>,
    go: Condvar,
}

/// Texts from this length on are noted. The prompts here have none in between.
const LONG: usize = 1_000;

impl Watched {
    fn hold(&self, held: bool) {
        *self.held.lock().unwrap() = held;
        self.go.notify_all();
    }

    fn reading(&self) -> usize {
        self.reading.load(Ordering::SeqCst)
    }

    fn seen(&self) -> Vec<(usize, ThreadId)> {
        std::mem::take(&mut self.seen.lock().unwrap())
    }
}

impl Tokenizer for Watched {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        if text.len() >= LONG {
            self.seen.lock().unwrap().push((text.len(), std::thread::current().id()));
            self.reading.fetch_add(1, Ordering::SeqCst);
            let held = self.go.wait_while(self.held.lock().unwrap(), |held| *held).unwrap();
            drop(held);
            self.reading.fetch_sub(1, Ordering::SeqCst);
        }
        self.inner.encode(text, out)
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.inner.special(name)
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        self.inner.decode_stream()
    }
    fn is_special(&self, id: TokenId) -> bool {
        self.inner.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.inner.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.inner.token_bytes(id)
    }
}

/// A scripted server with `max_context` tokens over a watched tokenizer.
fn watched(max_context: u32) -> (Rig, Arc<Watched>) {
    let mut rig = scripted_over(server_config(), EngineOptions { max_context, ..Default::default() });
    let tok = Watched { inner: rig.tok.clone(), seen: Mutex::default(), reading: AtomicUsize::new(0), held: Mutex::new(false), go: Condvar::new() };
    let tok = Arc::new(tok);
    rig.state = AppState::with_source(rig.engine.clone(), rig.source.clone(), tok.clone(), server_config());
    rig.app = router(rig.state.clone());
    (rig, tok)
}

fn ask(text: &str) -> String {
    json!({"model": "spark", "messages": [{"role": "user", "content": text}]}).to_string()
}

/// A body of more than 20 KiB around a prompt that fits the fixture's 4,096 tokens.
fn ask_at_length(text: &str) -> String {
    json!({"model": "spark", "messages": [{"role": "user", "content": text}], "user": "x".repeat(20 << 10)}).to_string()
}

/// Lets go of the held readers when a test ends early: the runtime waits for them.
struct Release(Arc<Watched>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.hold(false);
    }
}

// The runtime of these tests has one thread, the test's own.
#[tokio::test]
async fn a_large_body_is_read_away_from_the_runtime() {
    let (rig, tok) = watched(4096);
    let here = std::thread::current().id();
    // A short one is not worth the detour.
    let (status, _) = rig.post(&ask(&"a ".repeat(LONG))).await;
    assert_eq!((status, tok.seen()), (StatusCode::OK, vec![(2 * LONG, here)]));
    let text = "a b ".repeat(LONG / 2);
    let (status, _) = rig.post(&ask_at_length(&text)).await;
    let seen = tok.seen();
    assert_eq!((status, seen.len(), seen[0].0), (StatusCode::OK, 1, text.len()));
    assert_ne!(seen[0].1, here, "tokenised by the runtime's only worker");
    assert_eq!(rig.source.last().prompt, rig.ids(&["<s>", "[INST]", &text, "[/INST]"]), "the same prompt either way");
    // What it says about a bad request does not depend on who read it.
    let fill = "x".repeat(20 << 10);
    for (body, code) in [
        (format!(r#"{{"model": "spark", "messages": [], "user": "{fill}"}}"#), "invalid_value"),
        (format!(r#"{{"model": "other", "messages": [], "user": "{fill}"}}"#), "model_not_found"),
        (format!(r#"{{"model": "spark", "user": "{fill}"#), "invalid_json"),
    ] {
        assert_eq!(error_code(&rig.post(&body).await.1), code);
    }
}

#[tokio::test]
async fn a_prompt_that_cannot_fit_is_refused_without_tokenising_it() {
    let (rig, tok) = watched(1024);
    let longest = (0..rig.tok.vocab_size()).map(|id| rig.tok.token_bytes(id).len()).max().unwrap();
    assert!(longest > 1);
    let message = |v: &serde_json::Value| v["error"]["message"].as_str().unwrap().to_owned();
    // <s>[INST] and [/INST]: three of the 1,023 tokens that fit.
    let most = 1020 * longest;
    for (text, at_least) in [("x".repeat(most + 1), 1024), ("x y ".repeat(1 << 20), (4usize << 20).div_ceil(longest) + 3)] {
        let (status, v) = rig.post(&ask(&text)).await;
        assert_eq!((status, error_code(&v).as_str()), (StatusCode::BAD_REQUEST, "context_length_exceeded"));
        assert_eq!(message(&v), format!("prompt is at least {at_least} tokens; the context limit is 1024"));
        assert_eq!(tok.seen(), vec![], "{} bytes were tokenised for nothing", text.len());
    }
    // One that might fit is counted, and the answer is exact.
    let text = "x y ".repeat(most / 4);
    let (status, v) = rig.post(&ask(&text)).await;
    assert_eq!((status, tok.seen().len()), (StatusCode::BAD_REQUEST, 1));
    assert_eq!(message(&v), format!("prompt is {} tokens; the context limit is 1024", rig.ids(&[&text]).len() + 3));
    assert!(rig.source.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_few_large_bodies_are_read_at_a_time_and_everybody_else_is_served_meanwhile() {
    let (rig, tok) = watched(4096);
    let _release = Release(tok.clone());
    tok.hold(true);
    let post = || {
        let (app, body) = (rig.app.clone(), ask_at_length(&"a b ".repeat(LONG / 2)));
        tokio::spawn(async move { call(&app, chat(&body)).await.0 })
    };
    let mut large: Vec<_> = (0..10).map(|_| post()).collect();
    let until = |n: usize| {
        let tok = tok.clone();
        async move {
            for _ in 0..5_000 {
                if tok.reading() == n {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            panic!("{} bodies are being read, not {n}", tok.reading());
        }
    };
    until(4).await;
    // The others wait their turn; a small request, a probe and a scrape do not.
    for _ in 0..20 {
        let (status, _) = rig.post(&ask("hi")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(call(&rig.app, get("/healthz")).await.0, StatusCode::OK);
        assert!(rig.metrics().await.contains("sparkplug_requests_total"));
        assert_eq!(tok.reading(), 4);
    }
    // Clients that leave while their body is read, or waits to be: neither gets a slot.
    let submitted = || rig.source.requests.lock().unwrap().len();
    let before = submitted();
    for gone in [large.remove(9), large.remove(0)] {
        gone.abort();
        assert!(gone.await.unwrap_err().is_cancelled());
    }
    tok.hold(false);
    for answer in large {
        assert_eq!(answer.await.unwrap(), StatusCode::OK);
    }
    until(0).await;
    assert_eq!(submitted() - before, 8, "the ones whose clients stayed");
    // Nobody kept a turn that was given up.
    tok.hold(true);
    let large: Vec<_> = (0..4).map(|_| post()).collect();
    until(4).await;
    tok.hold(false);
    for answer in large {
        assert_eq!(answer.await.unwrap(), StatusCode::OK);
    }
}

/// A prediction is a hint: one that is longer than any answer is cut, not refused, and what nobody
/// can use of it is not tokenised.
#[tokio::test]
async fn of_a_prediction_no_more_is_read_than_an_answer_can_have() {
    const CONTEXT: usize = 1024;
    let (rig, tok) = watched(CONTEXT as u32);
    let longest = (0..rig.tok.vocab_size()).map(|id| rig.tok.token_bytes(id).len()).max().unwrap();
    let predicted = async |text: &str| {
        let body = json!({"model": "spark", "messages": [{"role": "user", "content": "hi"}], "prediction": {"type": "content", "content": text}});
        assert_eq!(rig.post(&body.to_string()).await.0, StatusCode::OK);
        (rig.source.predictions.lock().unwrap().pop().unwrap(), tok.seen().into_iter().map(|(len, _)| len).collect::<Vec<_>>())
    };
    // Four megabytes, of which the tokenizer sees what 1,024 of the longest tokens can stand for; the
    // two-byte characters are not cut in half.
    for unit in ["x y ", "\u{e9}t\u{e9} "] {
        let text = unit.repeat(1 << 20);
        let (tokens, seen) = predicted(&text).await;
        assert_eq!(tokens, rig.tok_text(&text[..8 * CONTEXT])[..CONTEXT], "{unit:?}");
        assert!(seen.len() == 1 && (CONTEXT * longest - 1..=CONTEXT * longest).contains(&seen[0]), "{seen:?} bytes were tokenised, {longest} a token");
    }
    // One that fits is taken whole.
    let text = "x y ".repeat(LONG / 4);
    let (tokens, seen) = predicted(&text).await;
    assert_eq!((tokens, seen), (rig.tok_text(&text)[..CONTEXT.min(rig.tok_text(&text).len())].to_vec(), vec![text.len()]));
}

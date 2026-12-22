//! What a request keeps while it runs (P2-4), and the most it takes: the bytes allocated and not freed,
//! by the whole process, so the tests of this file take turns.
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::Duration;

use common::*;
use http_body_util::BodyExt;
use serde_json::json;
use sparkplug_core::engine::request::{TokenLogprobs, Usage};
use sparkplug_core::engine::{Event, FinishReason, Timings};
use sparkplug_core::ids::TokenId;
use tokio::sync::mpsc::Sender;
use tower::ServiceExt;

static LIVE: AtomicIsize = AtomicIsize::new(0);
/// The most there was since it was last set.
static PEAK: AtomicIsize = AtomicIsize::new(0);
static TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Counting;

impl Counting {
    fn add(bytes: isize) {
        let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

// SAFETY: every request goes to the system allocator unchanged; counting is two atomic operations.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Counting::add(layout.size() as isize);
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Counting::add(new_size as isize - layout.size() as isize);
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// A token with 20 alternatives, as `top_logprobs: 20` gets them.
fn token(id: TokenId) -> Event {
    let lp = TokenLogprobs { token: id, logprob: -0.123_456, top: (0..20).map(|j| (300 + j, -0.123_456 * (j + 1) as f32)).collect() };
    Event::Tokens { ids: [id].into_iter().collect(), logprobs: Some(vec![lp]) }
}

async fn begin(feed: &Sender<Event>) {
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
}

async fn end(feed: &Sender<Event>) {
    feed.send(Event::Finished { reason: FinishReason::Length, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
}

fn request(stream: bool) -> String {
    let tools = r#"[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]"#;
    format!(
        r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], "tools": {tools}, "stream": {stream}, "logprobs": true, "top_logprobs": 20}}"#
    )
}

/// A stream of tokens `ids(i)`, read as it comes; `live()` after each `every` tokens, once the
/// client has all of their log-probabilities or, where they are sent in bundles, all but one.
async fn stream(rig: &Rig, generation: usize, n: usize, every: usize, bundle: usize, ids: impl Fn(usize) -> TokenId) -> Vec<isize> {
    let request = tokio::spawn(rig.app.clone().oneshot(chat(&request(true))));
    let feed = rig.source.feed(generation).await;
    let mut body = request.await.unwrap().unwrap().into_body();
    begin(&feed).await;
    let (mut seen, mut at) = (0, vec![]);
    for i in 0..n {
        feed.send(token(ids(i))).await.unwrap();
        while seen + bundle <= i {
            let frame = tokio::time::timeout(STUCK, body.frame()).await.expect("the entries do not come").unwrap().unwrap();
            seen += frame.data_ref().unwrap().windows(16).filter(|w| w == b"\"top_logprobs\":[").count();
        }
        if (i + 1) % every == 0 {
            at.push(live());
        }
    }
    end(&feed).await;
    let rest = body.collect().await.unwrap().to_bytes();
    seen += rest.windows(16).filter(|w| w == b"\"top_logprobs\":[").count();
    assert_eq!(seen, n, "one entry per token");
    at
}

#[tokio::test]
async fn a_request_keeps_no_log_probability_it_has_sent() {
    let _turn = TURN.lock().await;
    const N: usize = 12_000;
    const KIB: isize = 1 << 10;
    let rig = scripted(server_config());
    rig.source.manual();
    let x = rig.byte(b'x');

    // Text: every token's entry leaves with it. What stays is the text itself.
    let at = stream(&rig, 0, N, 2_000, 1, |_| x).await;
    let grown = at.last().unwrap() - at[0];
    println!("{} bytes kept per token of a stream", grown as f64 / (N - 2_000) as f64);
    assert!(grown < 64 * KIB, "{} bytes more after {} tokens more: {at:?}", grown, N - 2_000);

    // The name of a tool call that does not end: nothing to send but the entries.
    let calls = rig.tok_id("[TOOL_CALLS]");
    let at = stream(&rig, 1, N, 2_000, 64, |i| if i == 0 { calls } else { x }).await;
    let grown = at.last().unwrap() - at[0];
    assert!(grown < 128 * KIB, "{} bytes more after {} tokens more: {at:?}", grown, N - 2_000);

    // Without a stream they have to stay until the end, as the text they will be.
    let answer = tokio::spawn(rig.app.clone().oneshot(chat(&request(false))));
    let feed = rig.source.feed(2).await;
    begin(&feed).await;
    let before = live();
    for _ in 0..N {
        feed.send(token(x)).await.unwrap();
    }
    while feed.capacity() < feed.max_capacity() {
        tokio::task::yield_now().await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    let kept = (live() - before) / N as isize;
    end(&feed).await;
    let body = answer.await.unwrap().unwrap().into_body().collect().await.unwrap().to_bytes();
    let written = (body.len() / N) as isize;
    println!("{kept} bytes kept per token of an answer in one piece, for {written} in its body");
    assert!(kept <= 2 * written + 64, "{kept} bytes kept per token, for {written} in the answer");
}

/// A request of a megabyte can ask for two thousand answers. What it says once is there once, not once
/// for each of them.
#[tokio::test]
async fn what_the_answers_of_a_request_share_is_not_copied_for_each() {
    let _turn = TURN.lock().await;
    const MIB: isize = 1 << 20;
    let rig = scripted_over(server_config(), EngineOptions { max_context: 4096, ..Default::default() });
    rig.source.manual();
    let vocab = rig.engine.info().vocab_size;
    let stop = "s".repeat(1 << 20);
    // Keys can be written with zeros in front, so there is no end to them.
    let biases: serde_json::Map<_, _> = (0..50_000).map(|i| (format!("{}{}", "0".repeat(1 + (i / vocab) as usize), i % vocab), json!(1))).collect();
    let hi = json!([{"role": "user", "content": "hi"}]);
    for (what, path, fields, most) in [
        ("a stop string for one answer", CHAT, json!({"messages": hi, "stop": stop}), 16),
        ("a stop string for 128 answers", CHAT, json!({"messages": hi, "stop": stop, "n": 128}), 16),
        ("a stop string for 1,024 prompts", "/v1/completions", json!({"prompt": vec!["hi"; 1024], "stop": stop}), 16),
        ("biases for one prompt", "/v1/completions", json!({"prompt": "hi", "logit_bias": biases}), 32),
        ("biases for 1,024 prompts", "/v1/completions", json!({"prompt": vec!["hi"; 1024], "logit_bias": biases}), 32),
    ] {
        let (app, body) = (rig.app.clone(), body(fields));
        let before = live();
        PEAK.store(before, Ordering::Relaxed);
        let submitted = || rig.source.requests.lock().unwrap().len();
        let earlier = submitted();
        let asked = tokio::spawn(async move { call(&app, to(path, &body)).await });
        until("the request is in the engine", || submitted() > earlier).await;
        let took = PEAK.load(Ordering::Relaxed) - before;
        println!("{what}: {:.1} MiB", took as f64 / MIB as f64);
        assert!(took < most * MIB, "{what}: {took} bytes");
        asked.abort();
        assert!(asked.await.unwrap_err().is_cancelled());
    }
}

/// `/tokenize` answers with two lists as long as the text. Written as they are made they take what they
/// are; as a value for each token they took fifty times the text.
#[tokio::test]
async fn the_lists_of_tokenize_take_little_more_than_their_text() {
    let _turn = TURN.lock().await;
    const LEN: usize = 1 << 20;
    let rig = scripted(server_config());
    // One token a byte, some of which JSON has to escape.
    let text = "\u{1}\u{2}x\"".repeat(LEN / 4);
    for (strings, most) in [(false, 24), (true, 40)] {
        let body = json!({"prompt": text, "return_token_strs": strings, "add_special_tokens": false}).to_string();
        let before = live();
        PEAK.store(before, Ordering::Relaxed);
        let (status, _, answer) = call(&rig.app, to("/tokenize", &body)).await;
        let took = (PEAK.load(Ordering::Relaxed) - before) as usize;
        println!(
            "a text of a megabyte, strings: {strings}: {} times its length, for an answer of {}",
            took as f64 / LEN as f64,
            answer.len() as f64 / LEN as f64
        );
        let v: serde_json::Value = serde_json::from_str(&answer).unwrap();
        assert_eq!((status.as_u16(), v["count"].as_u64()), (200, Some(LEN as u64)));
        if strings {
            assert_eq!(v["token_strs"].as_array().unwrap()[..5], ["\u{1}", "\u{2}", "x", "\"", "\u{1}"]);
        }
        assert!(took < most * LEN, "strings: {strings}: {} times the text", took / LEN);
    }
}

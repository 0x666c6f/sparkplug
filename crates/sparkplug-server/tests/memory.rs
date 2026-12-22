//! What a request keeps while it runs (P2-4): the bytes allocated and not freed, by the whole
//! process, so this file holds one test.
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::Duration;

use common::*;
use http_body_util::BodyExt;
use sparkplug_core::engine::request::{TokenLogprobs, Usage};
use sparkplug_core::engine::{Event, FinishReason, Timings};
use sparkplug_core::ids::TokenId;
use tokio::sync::mpsc::Sender;
use tower::ServiceExt;

static LIVE: AtomicIsize = AtomicIsize::new(0);

struct Counting;

// SAFETY: every request goes to the system allocator unchanged; counting is one atomic addition.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as isize - layout.size() as isize, Ordering::Relaxed);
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
            let frame = tokio::time::timeout(Duration::from_secs(5), body.frame()).await.expect("the entries do not come").unwrap().unwrap();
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

//! Pictures in requests (API_AND_CLI.md §6.16), of a model that is served with its image encoder: what they are in the
//! prompt in each API, what is refused, and that the answer is about the picture that was sent. The files themselves
//! have their tests in `src/pictures.rs`.
mod common;

use axum::http::StatusCode;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::ids::TokenId;
use sparkplug_core::reference::vision_preprocess::{preprocess_rgb, VisionPreprocessConfig};
use sparkplug_format::fixture::vision::{BREAK, END, IMG};

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
/// All that the fixture's encoder can take: 16 by 16 patches of 4 pixels, 8 by 8 tokens.
const WHOLE: usize = 256;

fn seeing(max_patches: usize) -> EngineOptions {
    EngineOptions { pictures: Some(max_patches), ..Default::default() }
}

/// The pixels of picture `id`, each with a colour of its own.
fn pixels(id: u32, width: u32, height: u32) -> Vec<u8> {
    (0..width * height * 3).map(|i| ((i * 37 + id * 101 + (i % 113).pow(2) % 113 * (id + 3)) % 256) as u8).collect()
}

/// They, as a PNG file in base64.
fn file(id: u32, width: u32, height: u32) -> String {
    let mut out = vec![];
    let mut e = png::Encoder::new(&mut out, width, height);
    e.set_color(png::ColorType::Rgb);
    let mut w = e.write_header().unwrap();
    w.write_image_data(&pixels(id, width, height)).unwrap();
    w.finish().unwrap();
    STANDARD.encode(out)
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// A picture as OpenAI's API has it.
fn url(file: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{file}")}})
}

/// A picture as Anthropic's API has it.
fn block(file: &str) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": file}})
}

fn user(content: Value) -> Value {
    json!([{"role": "user", "content": content}])
}

/// A request to any of the APIs, with the header that Anthropic's needs.
async fn post(rig: &Rig, path: &str, body: &str) -> (StatusCode, Value) {
    let mut request = to(path, body);
    request.headers_mut().insert("anthropic-version", "2023-06-01".parse().unwrap());
    let (status, _, text) = call(&rig.app, request).await;
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}")))
}

/// The run of a picture of `columns` by `rows` tokens.
fn run(columns: usize, rows: usize) -> Vec<TokenId> {
    let mut ids = vec![[vec![IMG; columns], vec![BREAK]].concat(); rows].concat();
    *ids.last_mut().unwrap() = END;
    ids
}

/// What a prompt is, a picture by its columns and rows.
enum Item {
    Is(&'static str),
    Pic(usize, usize),
}
use Item::{Is, Pic};

fn ids(rig: &Rig, items: &[Item]) -> Vec<TokenId> {
    let of = |item: &Item| match item {
        Is(text) => rig.ids(&[text]),
        Pic(columns, rows) => run(*columns, *rows),
    };
    items.iter().flat_map(of).collect()
}

/// The part of the prompt of the last request from its first `[INST]` on, and where in it the pictures begin.
fn asked(rig: &Rig) -> (Vec<TokenId>, Vec<usize>) {
    let request = rig.source.last();
    let from = request.prompt.iter().position(|&id| id == rig.tok_id("[INST]")).unwrap();
    (request.prompt[from..].to_vec(), request.pictures.iter().map(|p| p.at - from).collect())
}

#[tokio::test]
async fn a_picture_is_a_run_of_tokens_where_the_template_has_it() {
    let rig = scripted_over(server_config(), seeing(WHOLE));
    let (a, b) = (file(1, 24, 16), file(2, 8, 8));
    let cases: [(Value, Vec<Item>, &[usize]); 7] = [
        (user(json!([url(&a), text("hi")])), vec![Is("[INST]"), Pic(3, 2), Is("hi"), Is("[/INST]")], &[1]),
        // The one exception to the order of the parts: a picture behind nothing but text goes first.
        (user(json!([text("hi"), url(&a)])), vec![Is("[INST]"), Pic(3, 2), Is("hi"), Is("[/INST]")], &[1]),
        (user(json!([text("hi"), text("ho"), url(&a)])), vec![Is("[INST]"), Pic(3, 2), Is("hiho"), Is("[/INST]")], &[1]),
        (user(json!([text("hi"), url(&a), text("ho")])), vec![Is("[INST]"), Is("hi"), Pic(3, 2), Is("ho"), Is("[/INST]")], &[3]),
        (user(json!([url(&a), url(&b), text("hi")])), vec![Is("[INST]"), Pic(3, 2), Pic(1, 1), Is("hi"), Is("[/INST]")], &[1, 9]),
        (user(json!([text("hi"), url(&b), url(&a)])), vec![Is("[INST]"), Is("hi"), Pic(1, 1), Pic(3, 2), Is("[/INST]")], &[3, 5]),
        // In every message of a conversation, not only in the last.
        (
            json!([
                {"role": "user", "content": [text("hi"), url(&a)]},
                {"role": "assistant", "content": "ho"},
                {"role": "user", "content": [url(&b)]}
            ]),
            vec![Is("[INST]"), Pic(3, 2), Is("hi"), Is("[/INST]"), Is("ho"), Is("</s>"), Is("[INST]"), Pic(1, 1), Is("[/INST]")],
            &[1, 16],
        ),
    ];
    for (n, (messages, want, places)) in cases.into_iter().enumerate() {
        // The fixture's text has a token for a byte.
        assert_eq!(rig.ids(&["hi"]).len(), 2);
        let v = rig.complete(&body(json!({"messages": messages}))).await;
        let (prompt, at) = asked(&rig);
        let want = ids(&rig, &want);
        assert_eq!(prompt, want, "case {n}: {}", rig.show(&prompt));
        assert_eq!(at, places, "case {n}");
        let tokens = want.iter().filter(|id| [IMG, BREAK, END].contains(id)).count();
        assert_eq!(v["usage"]["prompt_tokens_details"], json!({"cached_tokens": 0, "image_tokens": tokens}), "case {n}");
    }
}

/// The encoder gets what the published preprocessing makes of the pixels, whichever way they came.
#[tokio::test]
async fn every_api_brings_the_same_picture_to_the_same_place() {
    let rig = scripted_over(server_config(), seeing(WHOLE));
    // 21 pixels are scaled to 24, and 16 stay.
    let (a, wide) = (file(1, 21, 16), file(2, 200, 100));
    let config = VisionPreprocessConfig { patch_size: 4, spatial_merge_size: 2, max_image_size: 64, ..VisionPreprocessConfig::nemochonk_nano() };
    let want = [(1, 21, 16), (2, 200, 100)].map(|(id, w, h)| preprocess_rgb(&config, &pixels(id, w, h), w as usize, h as usize).unwrap());

    let chat = |a: Value, wide: Value| (CHAT, json!({"messages": user(json!([text("One:"), a, text("Two:"), wide, text("?")]))}));
    let mistral = |file: &str| json!({"type": "image", "image": file});
    let detailed = json!({"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{a}"), "detail": "low"}});
    let bare = json!({"type": "image_url", "image_url": format!("data:;base64,{wide}")});
    let mut prompts = vec![];
    for (path, fields) in [
        chat(url(&a), url(&wide)),
        chat(detailed, bare),
        chat(mistral(&a), mistral(&wide)),
        (MESSAGES, json!({"max_tokens": 9, "messages": user(json!([text("One:"), block(&a), text("Two:"), block(&wide), text("?")]))})),
    ] {
        let (status, v) = post(&rig, path, &body(fields.clone())).await;
        assert_eq!(status, 200, "{v}");
        let request = rig.source.last();
        assert_eq!(request.pictures.len(), 2);
        for (p, want) in request.pictures.iter().zip(&want) {
            assert_eq!((p.image.width() as usize, p.image.height() as usize), (want.width, want.height));
            assert!(p.image.chw() == want.chw, "the values of the encoder's input");
        }
        // The same count where nothing is answered.
        let n = request.prompt.len();
        if path == CHAT {
            let v = rig.answer("/tokenize", &body(fields)).await;
            assert_eq!(v["count"], n, "{v}");
            assert_eq!(v["tokens"], json!(request.prompt));
        } else {
            let counted = body(json!({"messages": fields["messages"]}));
            assert_eq!(post(&rig, COUNT, &counted).await, (StatusCode::OK, json!({"input_tokens": n})));
        }
        prompts.push(request.prompt.clone());
    }
    assert!(prompts.iter().all(|p| *p == prompts[0]));
    // The second is twice as wide as high: 8 by 4 tokens.
    let run = run(8, 4);
    assert!(prompts[0].windows(run.len()).any(|w| w == run));
}

/// A picture that is larger than the encoder is open for is scaled down further.
#[tokio::test]
async fn the_most_patches_of_a_picture_are_an_option() {
    for (max_patches, want) in [(WHOLE, (8, 8)), (100, (5, 5)), (64, (4, 4)), (4, (1, 1))] {
        let rig = scripted_over(server_config(), seeing(max_patches));
        rig.complete(&body(json!({"messages": user(json!([url(&file(1, 300, 300))]))}))).await;
        assert_eq!(asked(&rig).0, ids(&rig, &[Is("[INST]"), Pic(want.0, want.1), Is("[/INST]")]), "{max_patches} patches");
    }
}

#[tokio::test]
async fn what_cannot_be_read_is_refused_and_says_why() {
    let rig = scripted_over(server_config(), seeing(WHOLE));
    let good = file(1, 8, 8);
    let part = |part: Value| user(json!([text("What?"), part]));
    let link = |to: &str| part(json!({"type": "image_url", "image_url": {"url": to}}));
    let fetches_nothing = "this server fetches nothing";
    let mut animal = STANDARD.decode(&good).unwrap();
    animal.truncate(50);
    for (messages, code, says) in [
        (link("https://example.com/a.png"), "unsupported_content", fetches_nothing),
        (link("http://127.0.0.1:9/a.png"), "unsupported_content", fetches_nothing),
        (link("file:///etc/hostname"), "unsupported_content", fetches_nothing),
        (link("data:image/png,AAAA"), "invalid_value", "not base64"),
        (link("data:image/png;base64,A!"), "invalid_value", "not base64"),
        (link(&format!("data:image/png;base64,{}", STANDARD.encode("GIF89a, and more"))), "unsupported_content", "neither a PNG nor a JPEG"),
        (link(&format!("data:image/png;base64,{}", STANDARD.encode(&animal))), "invalid_value", "cannot be read"),
        (part(json!({"type": "image_url"})), "invalid_value", "needs an `image_url`"),
        (part(json!({"type": "input_audio", "input_audio": {}})), "unsupported_content", "not served"),
        (user(Value::Array(vec![url(&good); 9])), "invalid_value", "9 pictures in one request: 8 are the most"),
        // The published template has pictures in the messages of the user, and nowhere else.
        (json!([{"role": "system", "content": [url(&good)]}, {"role": "user", "content": "hi"}]), "unsupported_content", "not served"),
        (
            json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": [url(&good)]}, {"role": "user", "content": "hi"}]),
            "unsupported_content",
            "not served",
        ),
    ] {
        let (status, v) = post(&rig, CHAT, &body(json!({"messages": messages}))).await;
        assert_eq!((status.as_u16(), error_code(&v).as_str(), v["error"]["param"].as_str()), (400, code, Some("messages")), "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(says), "{says}: {v}");
    }

    let tool = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [block(&good)]}]}
    ]);
    let from = |source: Value| user(json!([text("What?"), {"type": "image", "source": source}]));
    for (messages, says) in [
        (from(json!({"type": "url", "url": "https://example.com/a.png"})), "`messages[0].content[1].source` is of type \"url\""),
        (from(json!({"type": "file", "file_id": "file_1"})), "`messages[0].content[1].source` is of type \"file\""),
        (from(json!({"type": "base64", "media_type": "image/png"})), "`messages[0].content[1].source.data`"),
        (from(json!({"type": "base64", "media_type": "image/webp", "data": STANDARD.encode("RIFF")})), "neither a PNG nor a JPEG"),
        (from(Value::Null), "`messages[0].content[1].source`"),
        (tool, "`messages[2].content[0].content[0]` is of type \"image\""),
    ] {
        for path in [MESSAGES, COUNT] {
            let mut fields = json!({"messages": messages, "tools": [{"name": "look", "input_schema": {"type": "object"}}]});
            if path == MESSAGES {
                fields["max_tokens"] = json!(9);
            }
            let (status, v) = post(&rig, path, &body(fields)).await;
            assert_eq!((status.as_u16(), v["error"]["type"].as_str()), (400, Some("invalid_request_error")), "{v}");
            assert!(v["error"]["message"].as_str().unwrap().contains(says), "{says}: {v}");
        }
    }
    // The other endpoints have texts only.
    let part = json!([{"role": "user", "content": [{"type": "input_image", "image_url": format!("data:image/png;base64,{good}")}]}]);
    assert_eq!(rig.refusal("/v1/responses", &body(json!({"input": part}))).await.1, "unsupported_content");
    assert!(rig.source.requests.lock().unwrap().is_empty(), "nothing of this reached the engine");
}

/// A picture counts in full against the context, before the encoder has seen it.
#[tokio::test]
async fn a_picture_that_does_not_fit_the_context_is_refused() {
    let rig = scripted_over(server_config(), EngineOptions { max_context: 512, ..seeing(WHOLE) });
    let of = |n: usize| body(json!({"messages": user(Value::Array(vec![url(&file(1, 64, 64)); n]))}));
    // 72 tokens each.
    rig.complete(&of(6)).await;
    let (status, v) = post(&rig, CHAT, &of(8)).await;
    assert_eq!((status.as_u16(), error_code(&v).as_str()), (400, "context_length_exceeded"), "{v}");
}

/// Without the option nothing has changed: the same refusal as ever, whatever the picture is.
#[tokio::test]
async fn a_server_without_the_encoder_refuses_pictures() {
    let rig = scripted(server_config());
    let good = file(1, 8, 8);
    for part in [url(&good), json!({"type": "image_url", "image_url": {"url": "x"}}), json!({"type": "image", "image": good.clone()})] {
        let kind = part["type"].as_str().unwrap().to_owned();
        let (status, v) = post(&rig, CHAT, &body(json!({"messages": user(json!([part]))}))).await;
        assert_eq!((status.as_u16(), error_code(&v).as_str()), (400, "unsupported_content"), "{v}");
        assert_eq!(v["error"]["message"], json!(format!("{kind} content parts are not served: text only")));
    }
    let (status, v) = post(&rig, MESSAGES, &body(json!({"max_tokens": 9, "messages": user(json!([block(&good)]))}))).await;
    assert_eq!(status, 400);
    assert_eq!(v["error"]["message"], "`messages[0].content[0]` is of type \"image\": the model is served for text only");
    // An answer to a text does not speak of pictures either.
    let v = rig.complete(&body(json!({"messages": user(json!("hi"))}))).await;
    assert_eq!(v["usage"]["prompt_tokens_details"], json!({"cached_tokens": 0}));
    assert!(!rig.metrics().await.contains("picture"));
}

/// The real engine, through the server: the answer is about the picture, also right after another in the same place,
/// and a second turn finds the first one's prompt, picture included.
#[tokio::test]
async fn the_answer_is_about_the_picture_that_was_sent() {
    let ask = |id: u32, more: &[Value]| {
        let first = json!({"role": "user", "content": [url(&file(id, 40, 32)), text("What is this?")]});
        let messages: Vec<Value> = std::iter::once(first).chain(more.iter().cloned()).collect();
        body(json!({"messages": messages, "max_tokens": 12, "temperature": 0, "logprobs": true, "top_logprobs": 3}))
    };
    let answer = |v: &Value| v["choices"][0].clone();
    let alone = |body: String| async move {
        let rig = real(server_config(), EngineOptions { slots: 1, max_concurrency: 1, ..seeing(WHOLE) });
        rig.complete(&body).await
    };
    let fresh = [alone(ask(1, &[])).await, alone(ask(2, &[])).await];
    assert_ne!(answer(&fresh[0]), answer(&fresh[1]), "two pictures of one size");

    let rig = real(server_config(), EngineOptions { slots: 1, max_concurrency: 1, ..seeing(WHOLE) });
    for round in 0..2 {
        for (i, want) in fresh.iter().enumerate() {
            let v = rig.complete(&ask(i as u32 + 1, &[])).await;
            assert_eq!(answer(&v), answer(want), "round {round}, picture {}", i + 1);
        }
    }
    let second = [json!({"role": "assistant", "content": "A cat."}), json!({"role": "user", "content": "And now?"})];
    let v = rig.complete(&ask(2, &second)).await;
    assert_eq!(answer(&v), answer(&alone(ask(2, &second)).await));
    let usage = &v["usage"]["prompt_tokens_details"];
    assert_eq!(usage["image_tokens"], 24);
    assert!(usage["cached_tokens"].as_u64().unwrap() > 24, "behind the picture: {usage}");
    let metrics = rig.metrics().await;
    // Once in each round and place, but not for the second turn.
    assert!(metrics.contains("\nsparkplug_pictures_encoded_total 4\n"), "{metrics}");
}

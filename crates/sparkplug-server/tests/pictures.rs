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
const RESPONSES: &str = "/v1/responses";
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

/// A picture as the Responses API has it.
fn input(file: &str) -> Value {
    json!({"type": "input_image", "image_url": format!("data:image/png;base64,{file}"), "detail": "high"})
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

/// What `/metrics` says of a series.
fn metric(page: &str, series: &str) -> Option<f64> {
    page.lines().find_map(|line| line.strip_prefix(series)?.strip_prefix(' ')?.parse().ok())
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
    let said = |text: &str| json!({"type": "input_text", "text": text});
    let detailed = json!({"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{a}"), "detail": "low"}});
    let bare = json!({"type": "image_url", "image_url": format!("data:;base64,{wide}")});
    let mut prompts = vec![];
    for (path, fields) in [
        chat(url(&a), url(&wide)),
        chat(detailed, bare),
        chat(mistral(&a), mistral(&wide)),
        (MESSAGES, json!({"max_tokens": 9, "messages": user(json!([text("One:"), block(&a), text("Two:"), block(&wide), text("?")]))})),
        (RESPONSES, json!({"input": user(json!([said("One:"), input(&a), said("Two:"), input(&wide), said("?")]))})),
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
        } else if path == MESSAGES {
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

/// What a tool gives back can have pictures too: that is how Claude Code and Codex show one that the model has asked for.
/// In all three APIs it is the same prompt, the one that the published template makes of it.
#[tokio::test]
async fn the_result_of_a_tool_has_its_pictures_where_the_template_has_them() {
    let rig = scripted_over(server_config(), seeing(WHOLE));
    let (a, b) = (file(1, 24, 16), file(2, 8, 8));
    /// A part of a result.
    enum Part<'a> {
        Says(&'static str),
        Shows(&'a str),
    }
    use Part::{Says, Shows};
    // The results of one message, the first call's last.
    type Results<'a> = Vec<(&'static str, Vec<Part<'a>>)>;
    let head = || vec![Is("[INST]"), Is("hi"), Is("[/INST]")];
    let calls = |n: usize| (0..n).flat_map(|_| [Is("[TOOL_CALLS]"), Is("look"), Is("[ARGS]"), Is("{}")]).chain([Is("</s>")]);
    // They, what they are in the prompt, and the sizes of the pictures by their places in it.
    type Case<'a> = (Results<'a>, Vec<Item>, &'a [(u32, u32)]);
    let cases: [Case; 7] = [
        (vec![("call00001", vec![Shows(&a)])], vec![Is("[TOOL_RESULTS]"), Pic(3, 2), Is("[/TOOL_RESULTS]")], &[(24, 16)]),
        // As in a message of the user: one behind nothing but text goes first.
        (vec![("call00001", vec![Says("ho"), Shows(&a)])], vec![Is("[TOOL_RESULTS]"), Pic(3, 2), Is("ho"), Is("[/TOOL_RESULTS]")], &[(24, 16)]),
        (
            vec![("call00001", vec![Says("ho"), Shows(&a), Says("hu")])],
            vec![Is("[TOOL_RESULTS]"), Is("ho"), Pic(3, 2), Is("hu"), Is("[/TOOL_RESULTS]")],
            &[(24, 16)],
        ),
        (
            vec![("call00001", vec![Says("ho"), Shows(&b), Shows(&a)])],
            vec![Is("[TOOL_RESULTS]"), Is("ho"), Pic(1, 1), Pic(3, 2), Is("[/TOOL_RESULTS]")],
            &[(8, 8), (24, 16)],
        ),
        (vec![("call00001", vec![Says("ho"), Says("hu")])], vec![Is("[TOOL_RESULTS]"), Is("hohu"), Is("[/TOOL_RESULTS]")], &[]),
        // The template has the results in the order of the calls, and their pictures go with them.
        (
            vec![("call00002", vec![Shows(&b)]), ("call00001", vec![Shows(&a)])],
            vec![Is("[TOOL_RESULTS]"), Pic(3, 2), Is("[/TOOL_RESULTS]"), Is("[TOOL_RESULTS]"), Pic(1, 1), Is("[/TOOL_RESULTS]")],
            &[(24, 16), (8, 8)],
        ),
        (
            vec![("call00002", vec![Says("ho")]), ("call00001", vec![Says("hu"), Shows(&b)])],
            vec![Is("[TOOL_RESULTS]"), Pic(1, 1), Is("hu"), Is("[/TOOL_RESULTS]"), Is("[TOOL_RESULTS]"), Is("ho"), Is("[/TOOL_RESULTS]")],
            &[(8, 8)],
        ),
    ];
    for (n, (results, want, sizes)) in cases.into_iter().enumerate() {
        let ids_of_calls = &["call00001", "call00002"][..results.len()];
        let of = |parts: &[Part], says: fn(&str) -> Value, shows: fn(&str) -> Value| -> Vec<Value> {
            parts
                .iter()
                .map(|part| match part {
                    Says(t) => says(t),
                    Shows(file) => shows(file),
                })
                .collect()
        };
        let chat: Vec<Value> = std::iter::once(json!({"role": "user", "content": "hi"}))
            .chain([json!({"role": "assistant", "tool_calls": ids_of_calls.iter().map(|id| {
                json!({"id": id, "type": "function", "function": {"name": "look", "arguments": "{}"}})
            }).collect::<Vec<_>>()})])
            .chain(results.iter().map(|(id, parts)| json!({"role": "tool", "tool_call_id": id, "content": of(parts, text, url)})))
            .collect();
        let messages = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ids_of_calls.iter().map(|id| json!({"type": "tool_use", "id": id, "name": "look", "input": {}})).collect::<Vec<_>>()},
            {"role": "user", "content": results.iter().map(|(id, parts)| {
                json!({"type": "tool_result", "tool_use_id": id, "content": of(parts, text, block)})
            }).collect::<Vec<_>>()}
        ]);
        let items: Vec<Value> = std::iter::once(json!({"role": "user", "content": "hi"}))
            .chain(ids_of_calls.iter().map(|id| json!({"type": "function_call", "call_id": id, "name": "look", "arguments": "{}"})))
            .chain(results.iter().map(|(id, parts)| {
                let output = of(parts, |text| json!({"type": "input_text", "text": text}), input);
                json!({"type": "function_call_output", "call_id": id, "output": output})
            }))
            .collect();
        let want = ids(&rig, &head().into_iter().chain(calls(results.len())).chain(want).collect::<Vec<_>>());
        for (path, fields) in
            [(CHAT, json!({"messages": chat})), (MESSAGES, json!({"max_tokens": 9, "messages": messages})), (RESPONSES, json!({"input": items}))]
        {
            let (status, v) = post(&rig, path, &body(fields)).await;
            assert_eq!(status, 200, "case {n} of {path}: {v}");
            let (prompt, places) = asked(&rig);
            assert_eq!(prompt, want, "case {n} of {path}: {}", rig.show(&prompt));
            let request = rig.source.last();
            assert_eq!(request.pictures.iter().map(|p| (p.image.width(), p.image.height())).collect::<Vec<_>>(), sizes, "case {n} of {path}");
            assert!(places.iter().all(|&at| prompt[at] == IMG), "case {n} of {path}: {places:?}");
        }
        let counted = post(&rig, COUNT, &body(json!({"messages": messages}))).await;
        assert_eq!(counted, (StatusCode::OK, json!({"input_tokens": rig.source.last().prompt.len()})), "case {n}");
    }
}

/// A result that is an error says so in front of what it has, as one that is text alone does.
#[tokio::test]
async fn a_picture_of_a_tool_that_failed_comes_with_the_error() {
    let rig = scripted_over(server_config(), seeing(WHOLE));
    let a = file(1, 24, 16);
    for (content, want) in [
        (json!([block(&a)]), vec![Pic(3, 2), Is("Error")]),
        (json!([text("late"), block(&a)]), vec![Pic(3, 2), Is("Error: late")]),
        (json!([text("Error, late"), block(&a)]), vec![Pic(3, 2), Is("Error, late")]),
        (json!([block(&a), text("late")]), vec![Is("Error: "), Pic(3, 2), Is("late")]),
    ] {
        let messages = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": content}]}
        ]);
        let (status, v) = post(&rig, MESSAGES, &body(json!({"max_tokens": 9, "messages": messages}))).await;
        assert_eq!(status, 200, "{v}");
        let (prompt, _) = asked(&rig);
        let from = prompt.iter().position(|&id| id == rig.tok_id("[TOOL_RESULTS]")).unwrap();
        let want = [vec![Is("[TOOL_RESULTS]")], want, vec![Is("[/TOOL_RESULTS]")]].into_iter().flatten().collect::<Vec<_>>();
        assert_eq!(prompt[from..], ids(&rig, &want), "{}", rig.show(&prompt));
    }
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
        // The published template has pictures in the messages of the user and the results of tools, and nowhere else.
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

    let tool = |image: Value| {
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [text("It:"), image]}]}
        ])
    };
    let from = |source: Value| user(json!([text("What?"), {"type": "image", "source": source}]));
    for (messages, says) in [
        (from(json!({"type": "url", "url": "https://example.com/a.png"})), "`messages[0].content[1].source` is of type \"url\""),
        (from(json!({"type": "file", "file_id": "file_1"})), "`messages[0].content[1].source` is of type \"file\""),
        (from(json!({"type": "base64", "media_type": "image/png"})), "`messages[0].content[1].source.data`"),
        (from(json!({"type": "base64", "media_type": "image/webp", "data": STANDARD.encode("RIFF")})), "neither a PNG nor a JPEG"),
        (from(Value::Null), "`messages[0].content[1].source`"),
        (tool(json!({"type": "image", "source": {"type": "url", "url": "x"}})), "`messages[2].content[0].content[1].source` is of type \"url\""),
        (tool(json!({"type": "document", "source": {}})), "`messages[2].content[0].content[1]` is of type \"document\""),
        (tool(json!({"type": "image", "source": {"type": "base64", "data": "A!"}})), "not base64"),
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

    let said = |role: &str, part: Value| json!([{"role": role, "content": [part]}, {"role": "user", "content": "hi"}]);
    let out = |part: Value| json!([{"type": "function_call", "call_id": "c", "name": "look", "arguments": "{}"}, {"type": "function_call_output", "call_id": "c", "output": [part]}]);
    let link = |to: &str| json!({"type": "input_image", "image_url": to});
    for (items, code, says) in [
        (said("user", link("https://example.com/a.png")), "unsupported_content", fetches_nothing),
        (out(link("https://example.com/a.png")), "unsupported_content", fetches_nothing),
        (out(link("data:image/png;base64,A!")), "invalid_value", "not base64"),
        (out(json!({"type": "input_image", "file_id": "file_1"})), "unsupported_content", "`input[1]`: `output[0]` has a `file_id`"),
        (out(json!({"type": "input_image"})), "invalid_value", "`output[0].image_url` must be a string"),
        (out(json!({"type": "input_image", "image_url": {"url": "x"}})), "invalid_value", "`output[0].image_url` must be a string"),
        (out(json!({"type": "input_file", "file_id": "file_1"})), "unsupported_content", "`output[0]` is of type \"input_file\""),
        (said("system", input(&good)), "unsupported_content", "`content[0]` is of type \"input_image\""),
        (said("assistant", input(&good)), "unsupported_content", "`content[0]` is of type \"input_image\""),
        (json!([{"role": "user", "content": vec![input(&good); 9]}]), "invalid_value", "9 pictures in one request: 8 are the most"),
    ] {
        let (status, v) = post(&rig, RESPONSES, &body(json!({"input": items}))).await;
        assert_eq!((status.as_u16(), error_code(&v).as_str(), v["error"]["param"].as_str()), (400, code, Some("input")), "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(says), "{says}: {v}");
    }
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
    // Nor in the result of a tool.
    let result = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [block(&good)]}]}
    ]);
    let (status, v) = post(&rig, MESSAGES, &body(json!({"max_tokens": 9, "messages": result}))).await;
    assert_eq!(status, 400);
    assert_eq!(v["error"]["message"], "`messages[2].content[0].content[0]` is of type \"image\": the model is served for text only");
    let (status, v) = post(&rig, RESPONSES, &body(json!({"input": user(json!([input(&good)]))}))).await;
    assert_eq!((status.as_u16(), error_code(&v).as_str()), (400, "unsupported_content"));
    assert_eq!(v["error"]["message"], "`input[0]`: `content[0]` is of type \"input_image\": the model is served for text only");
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
    // Each once. In the second round, and nowhere else, somebody waited for one that was there: 5 by 4 tokens of 2 bytes
    // for each of the model's numbers.
    let of = |name: &str| metric(&metrics, &format!("sparkplug_{name}"));
    let counted = ["pictures_encoded_total", "picture_cache_misses_total", "picture_cache_hits_total", "picture_cache_bytes"].map(of);
    assert_eq!(counted, [2.0, 2.0, 2.0, (2 * 20 * 2 * sparkplug_format::fixture::D) as f64].map(Some), "{metrics}");
}

//! The server together with the renderers of `sparkplug_format::chat`. That crate holds them to the models'
//! own code, on the requests of `tests/data/chat/golden.json`; here the same requests come in as clients send
//! them, and the ids have to be the same after everything the server does on the way.
mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use common::*;
use serde_json::Value;
use sparkplug_core::ids::TokenId;
use sparkplug_format::chat::json::Json;
use sparkplug_format::chat::{self, ChatFormat};
use sparkplug_format::{tokenizer_json, Tekken};
use sparkplug_server::template::{Rendered, Segment};
use sparkplug_server::{router, AppState, Grammar, ServerConfig};

fn data(name: &str) -> String {
    std::fs::read_to_string(format!("{}/../sparkplug-format/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// As `sparkplug serve` puts the two together (`chat_format.rs` there).
fn for_server(format: ChatFormat) -> sparkplug_server::ChatFormat {
    let grammar = match format {
        ChatFormat::MuseGlimmer => Grammar::MuseGlimmer,
        ChatFormat::Qwen4 => Grammar::Qwen4,
    };
    sparkplug_server::ChatFormat::new(grammar, move |request| {
        let prompt = chat::Request::from_json(request).and_then(|request| format.render(&request)).map_err(|e| e.0)?;
        let segment = |segment| match segment {
            chat::Segment::Control(name) => Segment::Special(name),
            chat::Segment::Text(text) => Segment::Text(text),
        };
        Ok(Rendered { segments: prompt.segments.into_iter().map(segment).collect() })
    })
}

/// FNV-1a over the ids, as the golden file has it.
fn fold(ids: &[TokenId]) -> String {
    let h = ids.iter().flat_map(|i| i.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    format!("{h:016x}")
}

#[tokio::test]
async fn a_request_keeps_its_prompt_on_its_way_through_the_server() {
    let golden = Json::parse(&data("chat/golden.json")).unwrap();
    let Some(Json::List(cases)) = golden.get("cases") else { panic!("no cases") };
    // What the server does not take from a client, or takes under another name. `none` is OpenAI's word for
    // Qwen4's `off`; its other refusals are about fields that the renderer would lay out.
    let (unwrapped, unanswered) = ("tools without a wrapper, a schema or a description", "no generation");
    let muse = vec![(unanswered, 400), (unwrapped, 400), ("a schema for the answer", 400), ("an answer that is any JSON", 400)];
    let qwen4 = vec![(unanswered, 400), ("effort unknown", 200), (unwrapped, 400)];
    for (format, kind, prompts, refusals, otherwise) in [(ChatFormat::MuseGlimmer, "muse", 34, 6, muse), (ChatFormat::Qwen4, "qwen4", 41, 6, qwen4)] {
        let rig = scripted(server_config());
        let tokenizer = Tekken::from_toktab(tokenizer_json::read(data(&format!("tokenizer_json/{kind}_mini.json")).as_bytes()).unwrap()).unwrap();
        let cfg = ServerConfig { format: Some(for_server(format)), ..server_config() };
        let app = router(AppState::with_source(rig.engine.clone(), rig.source.clone(), Arc::new(tokenizer), cfg));
        let (mut rendered, mut refused, mut own) = (0, 0, vec![]);
        for case in cases {
            let Some(want) = case.get(kind) else { continue };
            let name = case.get("name").unwrap().text();
            // Keys in their order, and numbers with their digits.
            let body = case.get("request").unwrap().dump();
            let (status, _, text) = call(&app, Request::post("/tokenize").body(Body::from(body)).unwrap()).await;
            let answer: Value = serde_json::from_str(&text).unwrap();
            match (status.as_u16(), want.get("error"), want.get("mini")) {
                (200, None, Some(Json::List(mini))) => {
                    let ids: Vec<TokenId> = answer["tokens"].as_array().unwrap().iter().map(|id| id.as_u64().unwrap() as TokenId).collect();
                    assert_eq!((ids.len().to_string(), fold(&ids)), (mini[0].text(), mini[1].text()), "{kind}, {name}");
                    rendered += 1;
                }
                (400, Some(_), _) => refused += 1,
                (status, _, _) => own.push((name, status)),
            }
        }
        assert_eq!(own.iter().map(|(name, status)| (name.as_str(), *status)).collect::<Vec<_>>(), otherwise, "{kind}");
        assert_eq!((rendered, refused), (prompts, refusals), "{kind}");
    }
}

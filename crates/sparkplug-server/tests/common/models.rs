//! The real engine of the fixture as each of the three models: behind Mistral's chat format, Qwen4's and
//! Muse-Glimmer's. What the fixture says makes no sense in any of them, so all it takes is a tokenizer that
//! has their control tokens.
#![allow(dead_code)]

use std::sync::Arc;

use super::common::{call, chunks_of, sse_events, to, SseEvent, CHAT};
use axum::http::StatusCode;
use serde_json::Value;
use sparkplug_core::engine::Engine;
use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};
use sparkplug_format::chat;
use sparkplug_server::template::{Rendered, Segment};
use sparkplug_server::{router, AppState, ChatFormat, Grammar, ServerConfig};

/// The chat formats, Mistral's first.
pub const ALL: [Option<Grammar>; 3] = [None, Some(Grammar::Qwen4), Some(Grammar::MuseGlimmer)];

/// A tokenizer whose control tokens have other names: `(here, there)`. It has no others.
pub struct Renamed {
    of: Arc<dyn Tokenizer>,
    names: &'static [(&'static str, &'static str)],
}

const QWEN4: &[(&str, &str)] = &[
    ("<|endoftext|>", "<pad>"),
    ("<|im_start|>", "[INST]"),
    // The token at which the engine ends an answer by itself.
    ("<|im_end|>", "</s>"),
    ("<think>", "[THINK]"),
    ("</think>", "[/THINK]"),
    ("<tool_call>", "[TOOL_CALLS]"),
    ("</tool_call>", "[ARGS]"),
];
const MUSE: &[(&str, &str)] = &[
    ("<|begin_of_text|>", "<s>"),
    ("<|end_of_text|>", "<pad>"),
    ("<|eot|>", "</s>"),
    ("<|start|>", "[INST]"),
    ("<|message|>", "[/INST]"),
    ("<|eom|>", "[TOOL_RESULTS]"),
];

impl Tokenizer for Renamed {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        self.of.encode(text, out);
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.names.iter().find(|(here, _)| *here == name).and_then(|(_, there)| self.of.special(there))
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        self.of.decode_stream()
    }
    fn is_special(&self, id: TokenId) -> bool {
        self.of.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.of.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.of.token_bytes(id)
    }
}

/// The renderer of the model itself, as `sparkplug serve` hands it over (`chat_format.rs` there).
pub fn renderer(grammar: Grammar) -> ChatFormat {
    let format = match grammar {
        Grammar::MuseGlimmer => chat::ChatFormat::MuseGlimmer,
        Grammar::Qwen4 => chat::ChatFormat::Qwen4,
    };
    ChatFormat::new(grammar, move |request| {
        let prompt = chat::Request::from_json(request).and_then(|request| format.render(&request)).map_err(|e| e.0)?;
        let segment = |segment| match segment {
            chat::Segment::Control(name) => Segment::Special(name),
            chat::Segment::Text(text) => Segment::Text(text),
        };
        Ok(Rendered { segments: prompt.segments.into_iter().map(segment).collect() })
    })
}

/// How the prompts of a format end, which is what an answer depends on: `messages` are there without their
/// roles, and the rest of a request is not. It is short, which [`renderer`] is not.
fn brief(grammar: Grammar) -> ChatFormat {
    ChatFormat::new(grammar, move |request| {
        let request: Value = serde_json::from_str(request).map_err(|e| e.to_string())?;
        let text = |text: &str| Segment::Text(text.to_owned());
        let mut segments = vec![];
        let (before, between, after) = match grammar {
            Grammar::Qwen4 => ("<|im_start|>", text("\n"), "<|im_end|>"),
            Grammar::MuseGlimmer => ("<|start|>", Segment::Special("<|message|>"), "<|eot|>"),
        };
        if grammar == Grammar::MuseGlimmer {
            segments.push(Segment::Special("<|begin_of_text|>"));
        }
        for message in request["messages"].as_array().ok_or("no messages")? {
            let said = message["content"].as_str().ok_or("not a text")?;
            segments.extend([Segment::Special(before), text("user"), between.clone(), text(said), Segment::Special(after)]);
        }
        segments.extend([Segment::Special(before), text("assistant")]);
        if grammar == Grammar::Qwen4 {
            segments.extend([text("\n"), Segment::Special("<think>")]);
            if request["reasoning_effort"] == "off" {
                segments.push(Segment::Special("</think>"));
            }
        }
        Ok(Rendered { segments })
    })
}

/// A server for one of the models.
pub struct Model {
    pub app: axum::Router,
    pub state: AppState,
    pub engine: Arc<Engine>,
    pub tok: Arc<dyn Tokenizer>,
    pub grammar: Option<Grammar>,
}

impl Model {
    /// `tokenizer` is the engine's, with the control tokens of Mistral's format.
    pub fn new(engine: &Arc<Engine>, tokenizer: Arc<dyn Tokenizer>, grammar: Option<Grammar>, cfg: ServerConfig) -> Model {
        Model::with_prompts(engine, tokenizer, grammar.map(brief), cfg)
    }

    /// The same with other prompts than these.
    pub fn with_prompts(engine: &Arc<Engine>, tokenizer: Arc<dyn Tokenizer>, format: Option<ChatFormat>, cfg: ServerConfig) -> Model {
        let grammar = format.as_ref().map(|format| format.grammar);
        let names = grammar.map(|grammar| if grammar == Grammar::Qwen4 { QWEN4 } else { MUSE });
        let tok = names.map_or(tokenizer.clone(), |names| Arc::new(Renamed { of: tokenizer, names }));
        let state = AppState::new(engine.clone(), tok.clone(), ServerConfig { format, ..cfg });
        Model { app: router(state.clone()), state, engine: engine.clone(), tok, grammar }
    }

    /// The control token that this format has for the end of the reasoning, for a call and its end, and for the
    /// end of an answer. In Muse's a call has none: whom a message is to is a text, and all end alike.
    pub fn marks(&self) -> [Option<TokenId>; 4] {
        let names = match self.grammar {
            None => ["[/THINK]", "[TOOL_CALLS]", "", "</s>"],
            Some(Grammar::Qwen4) => ["</think>", "<tool_call>", "</tool_call>", "<|im_end|>"],
            Some(Grammar::MuseGlimmer) => ["<|eom|>", "", "", "<|eot|>"],
        };
        names.map(|name| self.tok.special(name))
    }

    /// The token that is exactly this text.
    pub fn token(&self, text: &str) -> TokenId {
        (0..self.tok.vocab_size()).find(|id| self.tok.token_bytes(*id) == text.as_bytes()).unwrap_or_else(|| panic!("no token for {text:?}"))
    }

    pub async fn post(&self, body: &str) -> (StatusCode, Value) {
        let (status, _, text) = call(&self.app, to(CHAT, body)).await;
        (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}")))
    }

    /// The answer to a request that must succeed.
    pub async fn complete(&self, body: &str) -> Value {
        let (status, v) = self.post(body).await;
        assert_eq!(status, StatusCode::OK, "{:?}: {v}", self.grammar);
        v
    }

    /// The events of a stream that must succeed.
    pub async fn stream(&self, body: &str) -> Vec<Value> {
        chunks_of(&self.events(body).await)
    }

    /// The events of a stream, however it ends.
    pub async fn events(&self, body: &str) -> Vec<SseEvent> {
        let (status, _, text) = call(&self.app, to(CHAT, body)).await;
        assert_eq!(status, StatusCode::OK, "{:?}: {text}", self.grammar);
        sse_events(&text)
    }
}

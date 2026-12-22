//! What the server has to know about a model whose chats are not laid out like Mistral's: the renderer
//! of its prompts (`sparkplug_format::chat`), and every token an answer can end with. How such an answer
//! is read is the server's own (`sparkplug_server::Grammar`).
use serde_json::Value;
use sparkplug_core::ids::TokenId;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_format::chat::{ChatFormat, Request, Segment};
use sparkplug_server::template::{self, Rendered};
use sparkplug_server::Grammar;

/// The chat format of the artifact's model, if it has one of its own.
pub fn of(store: &dyn WeightStore) -> Option<sparkplug_server::ChatFormat> {
    ChatFormat::of(store).map(for_server)
}

fn for_server(format: ChatFormat) -> sparkplug_server::ChatFormat {
    let grammar = match format {
        ChatFormat::MuseGlimmer => Grammar::MuseGlimmer,
        ChatFormat::Qwen4 => Grammar::Qwen4,
    };
    sparkplug_server::ChatFormat::new(grammar, move |request| {
        let prompt = Request::from_json(request).and_then(|request| format.render(&request)).map_err(|e| e.0)?;
        let segment = |segment| match segment {
            Segment::Control(name) => template::Segment::Special(name),
            Segment::Text(text) => template::Segment::Text(text),
        };
        Ok(Rendered { segments: prompt.segments.into_iter().map(segment).collect() })
    })
}

/// `eos_token_ids` of the artifact. The engine stops at the first of them by itself.
pub fn end_tokens(store: &dyn WeightStore) -> Vec<TokenId> {
    let params: Option<Value> = store.metadata(MetaKind::Params).and_then(|text| serde_json::from_slice(text).ok());
    let ids = params.as_ref().and_then(|params| params["eos_token_ids"].as_array());
    ids.into_iter().flatten().filter_map(|id| id.as_u64()?.try_into().ok()).collect()
}

//! What the server has to know about a model whose chats are not laid out like Mistral's: the renderer
//! of its prompts (`sparkplug_format::chat`), and every token an answer can end with. How such an answer
//! is read is the server's own (`sparkplug_server::Grammar`).
use serde_json::Value;
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_format::chat::{ChatFormat, Request, Segment};
use sparkplug_server::prompt::Specials;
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

/// The markers in the answers of a model, for `run`, with every token that ends one, as the server has them: `eos`, the
/// architecture's own, comes first. The engine has to be given the others.
pub fn specials(eos: TokenId, store: &dyn WeightStore, t: &dyn Tokenizer) -> Specials {
    let ends: Vec<TokenId> = std::iter::once(eos).chain(end_tokens(store)).collect();
    Specials::of(t, &ends)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::ByteTokenizer;
    use sparkplug_format::{fixture::muse, MemStore};

    /// The artifact has numbers for them and the tokenizer names: neither has to know all that the other does.
    #[test]
    fn an_answer_ends_at_what_the_artifact_or_the_tokenizer_calls_an_end() {
        let dir = tempfile::tempdir().unwrap();
        let (_, made) = muse::build_artifact(dir.path(), 7, muse::Variant::default()).unwrap();
        let store = MemStore::from_bytes(&std::fs::read(made.output).unwrap()).unwrap();
        let named = ByteTokenizer { n_special: 3, specials: ["<unk>", "<s>", "</s>"].map(String::from).into() };
        let [text, turn] = muse::EOS;
        assert_eq!(specials(text, &store, &named).ends, [text, turn, 2]);
        assert_eq!(specials(7, &store, &named).ends, [7, text, turn, 2], "the architecture's own is the first");
    }
}

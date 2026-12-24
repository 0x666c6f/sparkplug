//! The single-turn prompt of `run` and `bench`: an optional system prompt, the model settings and
//! one user message, laid out by the Tekken v15 template of `sparkplug-server`
//! (API_AND_CLI.md §6.4) that the `mistral_common` golden corpus defines (T-TOK).
//!
//! Tokenizers of test artifacts lack some control tokens (the tiny fixture has no
//! `[MODEL_SETTINGS]`): a block whose markers are missing is left out, and a user message without
//! `[INST]` markers is encoded bare.
use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::{Picture, PictureSpec};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_server::template::{ChatRequest, Chunk, Content, EffortBuilder, Message, MistralV15, PicturePart, Segment, SettingsBuilder};

/// Blocks that are dropped whole when the tokenizer lacks one of their markers.
const BLOCKS: [(&str, &str); 2] = [("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"), ("[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")];

pub fn render(t: &dyn Tokenizer, system: Option<&str>, user: &str, reasoning_effort: Option<&str>) -> Vec<TokenId> {
    lay_out(t, ChatRequest::single_turn(system, user), reasoning_effort, None).0
}

/// [`render`] with these pictures in front of the text, and where they are in the prompt.
pub fn render_seen(
    t: &dyn Tokenizer,
    system: Option<&str>,
    user: &str,
    reasoning_effort: Option<&str>,
    (pictures, spec): (Vec<PicturePart>, &PictureSpec),
) -> (Vec<TokenId>, Vec<Picture>) {
    let mut request = ChatRequest::single_turn(system, user);
    if let Some(Message::User { content }) = request.messages.last_mut() {
        *content = Content::Chunks(pictures.into_iter().map(Chunk::Picture).chain([Chunk::Text(user.to_owned())]).collect());
    }
    lay_out(t, request, reasoning_effort, Some(spec))
}

fn lay_out(t: &dyn Tokenizer, request: ChatRequest, reasoning_effort: Option<&str>, spec: Option<&PictureSpec>) -> (Vec<TokenId>, Vec<Picture>) {
    // The effort is the caller's choice (`--reasoning-effort`, where `none` arrives as `None` and
    // means no settings block): it is rendered as given. A server checks a request's effort against
    // the settings builder of the model instead.
    let effort = reasoning_effort.map(|e| EffortBuilder { default: e.to_owned(), values: vec![e.to_owned()] });
    let template = MistralV15::reference(SettingsBuilder { reasoning_effort: effort, json_schema: false });
    let rendered = template.render(&request).expect("a system prompt and a user message always render");

    let has = |name: &str| t.special(name).is_some();
    let inst = has("[INST]") && has("[/INST]");
    let (mut ids, mut pictures) = (Vec::new(), Vec::new());
    let mut dropped_until: Option<&str> = None;
    for segment in &rendered.segments {
        match segment {
            Segment::Special(name) => {
                if let Some(close) = dropped_until {
                    if *name == close {
                        dropped_until = None;
                    }
                } else if *name == "<s>" {
                    ids.push(start(t));
                } else if let Some((_, close)) = BLOCKS.iter().find(|(open, close)| open == name && !(has(open) && has(close))) {
                    dropped_until = Some(close);
                } else if inst || !matches!(*name, "[INST]" | "[/INST]") {
                    ids.extend(t.special(name));
                }
            }
            Segment::Picture(p) => {
                if let Some(spec) = spec {
                    pictures.push(Picture { at: ids.len(), image: p.image.clone() });
                    ids.extend(p.run([spec.image, spec.image_break, spec.image_end]));
                }
            }
            Segment::Text(text) => {
                if dropped_until.is_none() {
                    t.encode(text, &mut ids);
                }
            }
        }
    }
    (ids, pictures)
}

/// A later message of the user, for `run -i`: what the template adds for it to the conversation so far.
/// The system prompt and the settings stand before the first message only.
pub fn turn(t: &dyn Tokenizer, user: &str) -> Vec<TokenId> {
    let inst = t.special("[INST]").zip(t.special("[/INST]"));
    let mut ids = Vec::from_iter(inst.map(|(open, _)| open));
    t.encode(user, &mut ids);
    ids.extend(inst.map(|(_, close)| close));
    ids
}

/// The token a text starts with: `<s>`, or what Muse-Glimmer's and Qwen4's tokenizers have for it.
fn start(t: &dyn Tokenizer) -> TokenId {
    ["<s>", "<|begin_of_text|>", "<|endoftext|>"].iter().find_map(|name| t.special(name)).unwrap_or(1)
}

/// `--raw`: the token a text starts with, followed by the tokenised text.
pub fn raw(t: &dyn Tokenizer, text: &str) -> Vec<TokenId> {
    let mut ids = vec![start(t)];
    t.encode(text, &mut ids);
    ids
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::Value;
    use sparkplug_core::ByteTokenizer;
    use sparkplug_format::tekken::Tekken;

    /// A case of the T-TOK corpus made of plain messages, and at most an effort.
    pub struct Golden {
        pub id: String,
        pub system: Option<String>,
        /// What the user and the assistant say by turns, and the reasoning before it; the user begins.
        pub turns: Vec<(Option<String>, String)>,
        /// The model's default effort where the request has none.
        pub effort: String,
        pub tokens: Vec<TokenId>,
    }

    /// The corpus's own small tokenizer, which has every marker, and those cases.
    pub fn golden() -> (Tekken, Vec<Golden>) {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ttok");
        let mini = std::fs::read(format!("{dir}/tekken_mini.json")).expect("tekken_mini.json");
        let mini = Tekken::from_toktab(sparkplug_format::toktab::TokTab::from_tekken_json(&mini).unwrap()).unwrap();
        let corpus = std::fs::read_to_string(format!("{dir}/corpus.jsonl")).expect("corpus.jsonl");
        let plain = |case: Value| {
            let request = case["request"].as_object()?;
            if request.keys().any(|k| k != "messages" && k != "reasoning_effort") {
                return None;
            }
            let (mut system, mut turns) = (None, vec![]);
            for (i, m) in request["messages"].as_array()?.iter().enumerate() {
                if m.as_object()?.keys().any(|k| !matches!(k.as_str(), "role" | "content" | "reasoning")) {
                    return None;
                }
                // An empty one is none.
                let reasoning = m["reasoning"].as_str().filter(|r| !r.is_empty()).map(str::to_owned);
                let content = if m["content"].is_null() && reasoning.is_some() { "" } else { m["content"].as_str()? }.to_owned();
                match (m["role"].as_str()?, reasoning) {
                    ("system", None) if i == 0 => system = Some(content),
                    ("user", None) if turns.len() % 2 == 0 => turns.push((None, content)),
                    ("assistant", reasoning) if turns.len() % 2 == 1 => turns.push((reasoning, content)),
                    _ => return None,
                }
            }
            let tokens = case.get("tokens")?["mini"].as_array()?.iter().map(|t| t.as_u64().unwrap() as TokenId).collect();
            let effort = request.get("reasoning_effort").and_then(|e| e.as_str()).unwrap_or("high").into();
            Some(Golden { id: case["id"].to_string(), system, turns, effort, tokens })
        };
        (mini, corpus.lines().filter_map(|line| plain(serde_json::from_str(line).unwrap())).collect())
    }

    fn tok() -> ByteTokenizer {
        let names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"];
        ByteTokenizer { n_special: 7, specials: names.iter().map(|s| s.to_string()).collect() }
    }

    #[test]
    fn system_then_user_in_v15_order() {
        let b = |c: u8| 7 + c as u32;
        assert_eq!(render(&tok(), Some("S"), "hi", Some("high")), vec![1, 5, b(b'S'), 6, 3, b(b'h'), b(b'i'), 4]);
        assert_eq!(render(&tok(), None, "hi", None), vec![1, 3, b(b'h'), b(b'i'), 4]);
        assert_eq!(raw(&tok(), "hi"), vec![1, b(b'h'), b(b'i')]);
    }

    #[test]
    fn missing_markers_leave_their_block_or_themselves_out() {
        let b = |c: u8| 3 + c as u32;
        // No control token beyond <s>: the system prompt goes, the user text stays, bare.
        assert_eq!(render(&ByteTokenizer::default(), Some("S"), "hi", Some("high")), vec![1, b(b'h'), b(b'i')]);
        // Only the closing marker of the system block is missing: the block still goes as a whole.
        let names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]"];
        let half = ByteTokenizer { n_special: 6, specials: names.iter().map(|s| s.to_string()).collect() };
        assert_eq!(render(&half, Some("S"), "hi", None), vec![1, 3, 6 + u32::from(b'h'), 6 + u32::from(b'i'), 4]);
    }

    /// With a tokenizer that has every marker, the prompt is `mistral_common`'s, id for id: every
    /// single-turn case of the T-TOK corpus, under the corpus's own small tokenizer.
    #[test]
    fn single_turns_equal_the_golden_corpus() {
        let (mini, cases) = golden();
        let mut checked = 0;
        for case in &cases {
            if let [(_, user)] = case.turns.as_slice() {
                assert_eq!(render(&mini, case.system.as_deref(), user, Some(&case.effort)), case.tokens, "{}", case.id);
                checked += 1;
            }
        }
        assert!(checked > 150, "{checked} single-turn cases");
    }
}

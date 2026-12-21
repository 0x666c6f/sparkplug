//! The single-turn prompt of `run` and `bench`: an optional system prompt, the model settings and
//! one user message, laid out by the Tekken v15 template of `sparkplug-server`
//! (API_AND_CLI.md §6.4) that the `mistral_common` golden corpus defines (T-TOK).
//!
//! Tokenizers of test artifacts lack some control tokens (the tiny fixture has no
//! `[MODEL_SETTINGS]`): a block whose markers are missing is left out, and a user message without
//! `[INST]` markers is encoded bare.
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_server::template::{ChatRequest, EffortBuilder, MistralV15, Segment, SettingsBuilder};

/// Blocks that are dropped whole when the tokenizer lacks one of their markers.
const BLOCKS: [(&str, &str); 2] = [("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"), ("[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")];

pub fn render(t: &dyn Tokenizer, system: Option<&str>, user: &str, reasoning_effort: Option<&str>) -> Vec<TokenId> {
    // The effort is the caller's choice (`--reasoning-effort`, where `none` arrives as `None` and
    // means no settings block): it is rendered as given. A server checks a request's effort against
    // the settings builder of the model instead.
    let effort = reasoning_effort.map(|e| EffortBuilder { default: e.to_owned(), values: vec![e.to_owned()] });
    let template = MistralV15::reference(SettingsBuilder { reasoning_effort: effort, json_schema: false });
    let rendered = template.render(&ChatRequest::single_turn(system, user)).expect("a system prompt and a user message always render");

    let has = |name: &str| t.special(name).is_some();
    let inst = has("[INST]") && has("[/INST]");
    let mut ids = Vec::new();
    let mut dropped_until: Option<&str> = None;
    for segment in &rendered.segments {
        match segment {
            Segment::Special(name) => {
                if let Some(close) = dropped_until {
                    if *name == close {
                        dropped_until = None;
                    }
                } else if *name == "<s>" {
                    ids.push(t.special(name).unwrap_or(1));
                } else if let Some((_, close)) = BLOCKS.iter().find(|(open, close)| open == name && !(has(open) && has(close))) {
                    dropped_until = Some(close);
                } else if inst || !matches!(*name, "[INST]" | "[/INST]") {
                    ids.extend(t.special(name));
                }
            }
            Segment::Text(text) => {
                if dropped_until.is_none() {
                    t.encode(text, &mut ids);
                }
            }
        }
    }
    ids
}

/// `--raw`: `<s>` followed by the tokenised text.
pub fn raw(t: &dyn Tokenizer, text: &str) -> Vec<TokenId> {
    let mut ids = vec![t.special("<s>").unwrap_or(1)];
    t.encode(text, &mut ids);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::ByteTokenizer;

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
        use sparkplug_format::tekken::Tekken;
        use sparkplug_format::toktab::TokTab;

        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ttok");
        let mini = std::fs::read(format!("{dir}/tekken_mini.json")).expect("tekken_mini.json");
        let mini = Tekken::from_toktab(TokTab::from_tekken_json(&mini).unwrap()).unwrap();
        let corpus = std::fs::read_to_string(format!("{dir}/corpus.jsonl")).expect("corpus.jsonl");
        let mut checked = 0;
        for line in corpus.lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let request = case["request"].as_object().unwrap();
            let messages = request["messages"].as_array().unwrap();
            // A system prompt (optional) and one user message, both plain strings, and at most an effort.
            let turn = match messages.as_slice() {
                [user] if user["role"] == "user" => user["content"].as_str().map(|u| (None, u)),
                [system, user] if system["role"] == "system" && user["role"] == "user" => {
                    system["content"].as_str().zip(user["content"].as_str()).map(|(s, u)| (Some(s), u))
                }
                _ => None,
            };
            let (Some((system, user)), Some(tokens)) = (turn, case.get("tokens")) else { continue };
            if request.keys().any(|k| k != "messages" && k != "reasoning_effort") {
                continue;
            }
            // A request without an effort gets the model's default one.
            let effort = request.get("reasoning_effort").and_then(|e| e.as_str()).unwrap_or("high");
            let want: Vec<u32> = tokens["mini"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
            assert_eq!(render(&mini, system, user, Some(effort)), want, "{}", case["id"]);
            checked += 1;
        }
        assert!(checked > 150, "{checked} single-turn cases");
    }
}

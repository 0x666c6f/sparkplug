//! The single-turn subset of Tekken v15 rendering (API_AND_CLI.md §6.4) that `run` needs:
//! `<s> [SYSTEM_PROMPT] T(system) [/SYSTEM_PROMPT]? settings? [INST] T(user) [/INST]`.
//!
//! The binding definition is the `mistral_common` golden corpus (T-TOK), which M0 does not have
//! yet; markers the tokenizer lacks (the tiny fixture has no `[MODEL_SETTINGS]`) are left out.
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;

pub fn render(t: &dyn Tokenizer, system: Option<&str>, user: &str, reasoning_effort: Option<&str>) -> Vec<TokenId> {
    let mut ids = vec![t.special("<s>").unwrap_or(1)];
    let wrapped = |open: &str, text: &str, close: &str, ids: &mut Vec<TokenId>| {
        if let (Some(o), Some(c)) = (t.special(open), t.special(close)) {
            ids.push(o);
            t.encode(text, ids);
            ids.push(c);
        }
    };
    if let Some(s) = system {
        wrapped("[SYSTEM_PROMPT]", s, "[/SYSTEM_PROMPT]", &mut ids);
    }
    if let Some(effort) = reasoning_effort {
        wrapped("[MODEL_SETTINGS]", &format!("{{\"reasoning_effort\": \"{effort}\"}}"), "[/MODEL_SETTINGS]", &mut ids);
    }
    match (t.special("[INST]"), t.special("[/INST]")) {
        (Some(o), Some(c)) => {
            ids.push(o);
            t.encode(user, &mut ids);
            ids.push(c);
        }
        _ => t.encode(user, &mut ids),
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
}

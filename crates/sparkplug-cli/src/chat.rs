//! The prompts `run` and `bench` send: one turn, an optional system message and a user message,
//! rendered by `ChatDialect::render` (API_AND_CLI.md §6.4; `sparkplug_core::chat`).
//!
//! With no reasoning effort the tokenizer's default applies, as for a chat request that sets none.
use sparkplug_core::chat::{ChatMessage, Conversation, RenderError};
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::ChatDialect;

use crate::fail::{Fail, USAGE};

pub fn render(t: &dyn Tokenizer, system: Option<&str>, user: &str, reasoning_effort: Option<&str>) -> Result<Vec<TokenId>, Fail> {
    let messages = system.map(ChatMessage::system).into_iter().chain([ChatMessage::user(user)]).collect();
    let c = Conversation { messages, reasoning_effort: reasoning_effort.map(str::to_string) };
    ChatDialect::MistralV15.render(t, &c).map_err(usage)
}

/// `--raw`: `<s>` followed by the tokenised text.
pub fn raw(t: &dyn Tokenizer, text: &str) -> Result<Vec<TokenId>, Fail> {
    ChatDialect::Raw.render(t, &Conversation { messages: vec![ChatMessage::user(text)], reasoning_effort: None }).map_err(usage)
}

fn usage(e: RenderError) -> Fail {
    Fail::new(USAGE, format!("prompt: {e}"))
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
        // This tokenizer has no [MODEL_SETTINGS]: no settings block.
        let b = |c: u8| 7 + c as u32;
        assert_eq!(render(&tok(), Some("S"), "hi", Some("high")).unwrap(), vec![1, 5, b(b'S'), 6, 3, b(b'h'), b(b'i'), 4]);
        assert_eq!(render(&tok(), None, "hi", None).unwrap(), vec![1, 3, b(b'h'), b(b'i'), 4]);
        assert_eq!(raw(&tok(), "hi").unwrap(), vec![1, b(b'h'), b(b'i')]);
        assert_eq!(render(&tok(), None, "hi", Some("none")).unwrap_err().code, USAGE, "the tokenizer accepts low, high and max");
    }
}

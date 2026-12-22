//! A model as far as a grammar sees it: a vocabulary with its index, its tokenizer and the token
//! that ends a turn. Outputs are checked with it as an engine would run into them.
#![allow(dead_code)]

use crate::bpe::{self, Tokenizer, CONTROL};
use crate::common::*;
use sparkplug_grammar::*;
use std::sync::{Arc, OnceLock};

/// The control token that ends a turn.
pub const END: u32 = 2;

pub struct Model {
    pub vocab: Vec<Vec<u8>>,
    pub index: Arc<VocabMaskIndex>,
    pub tokenizer: Tokenizer,
}

/// A small one, for all tests of a program.
pub fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| Model::new(20_000))
}

impl Model {
    pub fn new(tokens: usize) -> Model {
        let vocab = bpe::vocabulary(tokens);
        let (index, tokenizer) = (Arc::new(VocabMaskIndex::new(&vocab)), Tokenizer::new(&vocab));
        Model { vocab, index, tokenizer }
    }

    pub fn session(&self, grammar: &Arc<Grammar>) -> SpecGrammarSession {
        SpecGrammarSession::new(grammar, &self.index, &[END])
    }

    pub fn text(&self, tokens: &[u32]) -> Vec<u8> {
        tokens.iter().flat_map(|t| self.index.bytes(*t)).copied().collect()
    }

    /// Follows tokens with a mask for each: one is in the mask if and only if the session takes it,
    /// the end if and only if the text is complete, and no other control token ever. Returns how
    /// many tokens were taken, and whether the text is complete after them.
    #[track_caller]
    pub fn follow(&self, grammar: &Arc<Grammar>, tokens: &[u32]) -> (usize, bool) {
        let mut session = self.session(grammar);
        let mut mask = vec![0; self.index.words()];
        for i in 0..=tokens.len() {
            let allowed = session.mask(&mut mask);
            let so_far = || self.text(&tokens[..i]).escape_ascii().to_string();
            assert!(!allowed.is_dead_end(), "nothing can follow {}", so_far());
            assert_eq!(allowed.tokens, mask_tokens(&mask).count(), "after {}", so_far());
            let control: Vec<u32> = mask_tokens(&mask).take_while(|t| (*t as usize) < CONTROL).collect();
            assert_eq!(control, if allowed.end { vec![END] } else { vec![] }, "after {}", so_far());
            assert_eq!(session.fork().commit(&[END]), allowed.end, "the end after {}", so_far());
            let Some(token) = tokens.get(i) else { return (i, allowed.end) };
            let taken = session.commit(&[*token]);
            assert_eq!(taken, mask_has(&mask, *token), "{} after {}", self.index.bytes(*token).escape_ascii(), so_far());
            if !taken {
                return (i, allowed.end);
            }
        }
        unreachable!()
    }

    /// Checks that a grammar takes the outputs in `right`, and lets each of those in `wrong`
    /// through to the end of its first part and no further, however they are cut; a second part
    /// that is empty means that the output is not complete. The masks must say the same.
    #[track_caller]
    pub fn check(&self, grammar: &Arc<Grammar>, right: &[&str], wrong: &[(&str, &str)]) {
        let mut elsewhere = vec![];
        for text in right {
            let tokens = self.tokenizer.encode(text.as_bytes());
            let through = through(grammar, text.as_bytes());
            if through < text.len() {
                elsewhere.push(format!("after {}\n    of the right output {text}", text.as_bytes()[..through].escape_ascii()));
                continue;
            }
            assert!(takes(grammar, text.as_bytes()), "{text}");
            assert_eq!(self.follow(grammar, &tokens), (tokens.len(), true), "{text}");
        }
        for (good, bad) in wrong {
            let text = format!("{good}{bad}");
            let through = through(grammar, text.as_bytes());
            if through != good.len() {
                elsewhere.push(format!("after {}\n    and not {good}", text.as_bytes()[..through].escape_ascii()));
                continue;
            }
            assert!(!takes(grammar, text.as_bytes()), "{text}");
            let tokens = self.tokenizer.encode(text.as_bytes());
            let (taken, complete) = self.follow(grammar, &tokens);
            let bytes = |n: usize| self.text(&tokens[..n]).len();
            if bad.is_empty() {
                assert!(taken == tokens.len() && !complete, "{text}");
            } else {
                assert!(bytes(taken) <= good.len() && good.len() < bytes(taken + 1), "{text}");
            }
        }
        assert!(elsewhere.is_empty(), "stopped\n{}", elsewhere.join("\n"));
    }
}

/// How many bytes of a text the grammar lets through.
pub fn through(grammar: &Arc<Grammar>, text: &[u8]) -> usize {
    let mut s = GrammarState::new(grammar);
    text.iter().position(|b| !s.advance(&[*b])).unwrap_or(text.len())
}

/// Checks outputs in the form that a server lets through, [`GrammarOptions::canonical`], with
/// [`Model::check`]; and that the complete grammar and the validator agree on each of them. Some of
/// those in `wrong` are only wrong in their form, and conform.
#[track_caller]
pub fn outputs(schema: &str, right: &[&str], wrong: &[(&str, &str)]) {
    let parsed: serde_json::Value = serde_json::from_str(schema).unwrap_or_else(|e| panic!("{e}: {schema}"));
    let with = |options| Arc::new(Grammar::json_schema(schema, &options).unwrap_or_else(|e| panic!("{e}: {schema}")));
    let (canonical, complete) = (with(GrammarOptions::canonical()), with(GrammarOptions::complete()));
    for text in right {
        assert_eq!(should_accept(&parsed, text.as_bytes()), Some(true), "the validator on {text} for {schema}");
        assert!(takes(&complete, text.as_bytes()), "{text} for {schema}");
    }
    for (good, bad) in wrong {
        let text = format!("{good}{bad}");
        assert_eq!(Some(takes(&complete, text.as_bytes())), should_accept(&parsed, text.as_bytes()), "{text} for {schema}");
    }
    model().check(&canonical, right, wrong);
}

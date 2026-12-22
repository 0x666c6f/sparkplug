//! Constrained decoding for structured output: which tokens may follow, so that what a model
//! writes is a JSON text of a value that conforms to a schema.
//!
//! A [`Grammar`] is compiled from a schema, once per request; a [`VocabMaskIndex`] is made from the
//! vocabulary, once per model. A [`SpecGrammarSession`] follows one text through both: before a
//! step it gives the masks for all rows of a window of drafts, and after it takes the tokens that
//! were kept. Where JSON is only a part of what a model says, next to reasoning and calls of tools, an
//! [`AnswerSession`] does the same for the whole answer.
//!
//! ```
//! use sparkplug_grammar::{mask_tokens, Grammar, GrammarOptions, SpecGrammarSession, VocabMaskIndex};
//! use std::sync::Arc;
//!
//! // The bytes of every token, by its number. One without bytes is a control token.
//! let vocab = ["</s>", "{\"", "city", "\": \"", "Par", "is", "\"}", "}", "\""];
//! let vocab: Vec<Vec<u8>> = vocab.iter().map(|t| if *t == "</s>" { vec![] } else { t.as_bytes().to_vec() }).collect();
//! let index = Arc::new(VocabMaskIndex::new(&vocab));
//!
//! let schema = r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}"#;
//! let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical())?);
//!
//! // Token 0 may come when the text is complete, and only then.
//! let mut session = SpecGrammarSession::new(&grammar, &index, &[0]);
//!
//! // Nothing is left to choose up to the first letter of the name: `{"city": "`.
//! let mut drafts = [0; 7];
//! let forced = session.fast_forward(&mut drafts, 0);
//! assert_eq!(drafts[..forced], [1, 2, 3]);
//! assert!(session.commit(&drafts[..forced]));
//!
//! // A window: the last token and the drafts `Par`, `is`, `"}`, with a mask for each of its rows.
//! let mut masks = vec![0; 4 * index.words()];
//! assert_eq!(session.mask_chain(&[4, 5, 6], &mut masks), 3);
//! let at_row = |row: usize| mask_tokens(&masks[row * index.words()..][..index.words()]).collect::<Vec<_>>();
//! // In the string all may follow but `": "`, which would close it and go on with a colon.
//! assert_eq!(at_row(0), [1, 2, 4, 5, 6, 7, 8]);
//! // After the last draft the text is complete.
//! assert_eq!(at_row(3), [0]);
//!
//! // The model agrees with all of them and ends its turn.
//! assert!(session.commit(&[4, 5, 6, 0]) && session.is_ended());
//! # Ok::<(), sparkplug_grammar::SchemaError>(())
//! ```
//!
//! With feature `engine` both sessions are constraints of the engine (`sparkplug_core::constraint::Constraint`).
//!
//! See `docs/V2_GRAMMAR_CONSTRAINED.md`.
#![forbid(unsafe_code)]

mod answer;
mod automaton;
mod candidates;
mod compile;
mod decimal;
#[cfg(feature = "engine")]
mod engine;
mod error;
mod grammar;
mod json;
mod number;
mod options;
mod schema;
mod spec;
mod state;
mod step;
mod tags;
mod text;
mod vocab;

pub use answer::{AnswerRules, AnswerSession, AnswerStart, Layout, Marks};
pub use candidates::Candidates;
pub use error::{Reason, SchemaError};
pub use grammar::Grammar;
pub use json::JsonError;
pub use options::{Escapes, GrammarOptions, MemberOrder, NumberForm, Undeclared, Whitespace, DEFAULT_MAX_DEPTH};
pub use schema::Ignored;
pub use spec::{SpecGrammarSession, MAX_ROWS};
pub use state::{Checkpoint, GrammarState};
pub use step::{Follower, StepMasks, StepWindow, MAX_STREAMS};
pub use tags::{Kinds, Tags};
pub use vocab::{mask_has, mask_tokens, Allowed, VocabMaskIndex};

/// No index: no node, no leaf, no string.
pub(crate) const NONE: u32 = u32::MAX;

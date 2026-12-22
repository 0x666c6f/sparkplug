//! The sessions as constraints of the engine (feature `engine`).
#![cfg(feature = "engine")]

use sparkplug_core::constraint::Constraint;
use sparkplug_grammar::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

/// The bytes, and an end.
const END: u32 = 256;
const WORDS: usize = 257usize.div_ceil(64);

/// Both kinds of session, for a text of this schema.
fn constraints(schema: &str) -> [Box<dyn Constraint>; 2] {
    let vocabulary: Vec<Vec<u8>> = (0..=END).map(|t| u8::try_from(t).map_or(vec![], |b| vec![b])).collect();
    let index = Arc::new(VocabMaskIndex::new(&vocabulary));
    let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
    let rules = AnswerRules::new(&index, Marks { ends: vec![END], layout: Layout::Mistral { think: None, call: None } });
    let answer = Arc::new(rules.text(grammar.clone())).begin(AnswerStart::Text).unwrap();
    [Box::new(SpecGrammarSession::new(&grammar, &index, &[END])), Box::new(answer)]
}

/// What may come, and after each of the drafts.
fn allowed(c: &mut dyn Constraint, drafts: &[u32]) -> Vec<Vec<u32>> {
    let mut masks = vec![0; (drafts.len() + 1) * WORDS];
    c.masks(drafts, &mut masks);
    masks.chunks(WORDS).map(|mask| (0..=END).filter(|t| mask[*t as usize / 64] >> (t % 64) & 1 != 0).collect()).collect()
}

fn tokens(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

#[test]
fn a_session_says_what_the_engine_asks() {
    for mut c in constraints(r#"{"enum": ["ab", "ac", 7]}"#) {
        assert_eq!(allowed(c.as_mut(), &tokens("\"a")), [tokens("\"7"), tokens("a"), tokens("bc")]);
        // Of the drafts it keeps those that can come, and goes on with what is certain.
        let mut drafts = [&tokens("\"x")[..], &[0; 6]].concat();
        assert_eq!((c.draft(&mut drafts, 2), &drafts[..2]), (2, &tokens("\"a")[..]));
        c.commit(&tokens("\"ab"));
        let mut other = c.boxed();
        let mut drafts = [0; 8];
        assert!(c.draft(&mut drafts, 0) > 0 && drafts[0] == u32::from(b'"'));
        c.commit(&[u32::from(b'"'), END]);
        assert_eq!((allowed(c.as_mut(), &[]), c.draft(&mut drafts, 0)), (vec![vec![]], 0));
        assert_eq!(allowed(other.as_mut(), &[]), [tokens("\"")], "it goes on by itself");
    }
}

/// An engine that emits what was not allowed has a bug. The answer is not what was promised any more, so it is
/// not to go on; and it is the only one that ends.
#[test]
fn behind_what_was_not_allowed_nothing_comes() {
    for mut c in constraints(r#"{"type": "integer"}"#) {
        c.commit(&tokens("1"));
        let told = catch_unwind(AssertUnwindSafe(|| c.commit(&tokens("2x"))));
        assert_eq!(told.is_err(), cfg!(debug_assertions), "a test is to hear of it");
        let mut drafts = tokens("345");
        assert_eq!((allowed(c.as_mut(), &tokens("3")), c.draft(&mut drafts, 1)), (vec![vec![], vec![]], 0));
    }
}

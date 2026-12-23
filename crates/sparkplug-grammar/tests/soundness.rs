//! Random schemas and random texts: the grammar accepts exactly the JSON texts of the values that
//! conform, however they are written and however they are cut into tokens, and never leads into a
//! dead end.
mod common;
#[path = "common/finisher.rs"]
mod finisher;
#[path = "common/later.rs"]
mod later;
#[path = "common/wide.rs"]
mod wide;

use common::*;
use finisher::*;
use later::later;
use serde_json::Value as Schema;
use sparkplug_grammar::*;
use std::sync::Arc;
use wide::wide;

/// What the schemas are made of.
#[derive(Clone, Copy, PartialEq)]
enum Words {
    Draft7,
    /// [`later`] ones as well.
    Later,
    /// Unions of [many types](wide).
    Wide,
}

struct Case {
    schema: Schema,
    /// Another one, whose values have a fair chance to conform to the first.
    like: Schema,
    grammar: Arc<Grammar>,
    rng: Rng,
}

/// Random schemas that have a grammar. Some have none: no value conforms, or a reference goes in circles.
/// `GRAMMAR_FUZZ=n` tries n times as many, and `GRAMMAR_SEED` others.
fn schemas(seed: u64, count: usize, words: Words) -> impl Iterator<Item = Case> {
    let number = |name: &str| std::env::var(name).ok().map(|v| v.parse::<u64>().expect("a number"));
    let count = count * number("GRAMMAR_FUZZ").unwrap_or(1) as usize;
    let mut rng = Rng(seed + 1000 * number("GRAMMAR_SEED").unwrap_or(0));
    let mut refused = 0;
    std::iter::from_fn(move || loop {
        let like = if words == Words::Wide { wide(&mut rng) } else { document(&mut rng) };
        let schema = if words == Words::Later { later(&mut rng, &like) } else { like.clone() };
        match Grammar::json_schema(&schema.to_string(), &GrammarOptions::complete()) {
            Ok(grammar) => return Some(Case { schema, like, grammar: Arc::new(grammar), rng: Rng(rng.next()) }),
            Err(SchemaError { reason: Reason::Unsatisfiable | Reason::Circular | Reason::TooComplex, .. }) => refused += 1,
            // Names may have to conform to the root, which can be a text of some length.
            Err(SchemaError { reason: Reason::Unsupported(word), .. }) if words == Words::Later && word == "propertyNames" => refused += 1,
            Err(e) => panic!("{e}: {schema}"),
        }
        assert!(refused < 20 * count + 1000);
    })
    .take(count)
}

/// Some of the texts are accepted and some are not, at least so many of each.
fn are_accepted_if_and_only_if_their_values_conform(cases: impl Iterator<Item = Case>, least: usize) {
    let (mut accepted, mut refused) = (0, 0);
    for Case { schema, like, grammar, mut rng } in cases {
        let start = GrammarState::new(&grammar);
        for round in 0..24 {
            let mut doc = value(&mut rng, &like, &like, 6);
            for _ in 0..round % 3 {
                mutate(&mut rng, &mut doc);
            }
            let mut text = vec![];
            write(&mut rng, &doc, &mut text);
            // Now and then the text itself is damaged.
            if round % 8 == 7 {
                let at = rng.below(text.len());
                match rng.below(3) {
                    0 => drop(text.remove(at)),
                    1 => text.insert(at, *rng.pick(b"\"\\{}[],:0 e-.\x80a")),
                    _ => text[at] = *rng.pick(b"\"\\{}[],:0 e-.\x80a"),
                }
            }
            let Some(want) = should_accept(&schema, &text) else { continue };
            let mut state = start.fork();
            let got = cut(&mut rng, &text).into_iter().all(|piece| state.advance(piece)) && state.end();
            assert_eq!(got, want, "{}\nfor {schema}", String::from_utf8_lossy(&text));
            if want {
                accepted += 1;
                serde_json::from_slice::<Schema>(&text).expect("what is accepted is JSON");
            } else {
                refused += 1;
            }
        }
    }
    println!("{accepted} texts accepted, {refused} refused");
    assert!(accepted > least && refused > least, "accepted {accepted}, refused {refused}");
}

#[test]
fn a_text_is_accepted_if_and_only_if_its_value_conforms() {
    are_accepted_if_and_only_if_their_values_conform(schemas(1, 3000, Words::Draft7), 20_000);
}

#[test]
fn a_text_is_accepted_if_and_only_if_its_value_conforms_to_later_words() {
    are_accepted_if_and_only_if_their_values_conform(schemas(3, 3000, Words::Later), 20_000);
}

#[test]
fn a_text_is_accepted_if_and_only_if_its_value_conforms_to_one_of_many_types() {
    are_accepted_if_and_only_if_their_values_conform(schemas(5, 800, Words::Wide), 4000);
}

/// Writes at random what the grammar allows, and then what ends the text. The error is a text
/// that could not be ended.
fn walk(schema: &Schema, state: &mut GrammarState, rng: &mut Rng, freely: usize) -> Result<Vec<u8>, Vec<u8>> {
    let mut text = vec![];
    for _ in 0..freely {
        let next = following(state);
        let ends = state.can_end();
        if next.is_empty() && !ends {
            return Err(text);
        }
        if ends && (next.is_empty() || rng.one_in(8)) {
            assert!(state.end());
            return Ok(text);
        }
        // Uniform choices would be mostly letters.
        let telling: Vec<u8> = next.iter().copied().filter(|b| b"\"{}[],:\\0123456789-.eutfn".contains(b)).collect();
        let byte = if telling.is_empty() || rng.one_in(3) { *rng.pick(&next) } else { *rng.pick(&telling) };
        assert!(state.advance(&[byte]));
        text.push(byte);
    }
    Finisher::new(schema, state, text, b"").finish()
}

/// At least so many texts are written, and of so many at most one cannot be ended.
fn end_in_conforming_values(cases: impl Iterator<Item = Case>, least: usize, stuck_one_in: usize) {
    let (mut walks, mut stuck) = (0, 0);
    for (i, Case { schema, mut rng, .. }) in cases.enumerate() {
        let max_depth = 3 + rng.below(3) as u16;
        let mut narrow = GrammarOptions { max_depth, ..GrammarOptions::canonical() };
        if i % 3 == 1 {
            narrow = GrammarOptions { whitespace: Whitespace::AtMost(1), order: MemberOrder::Any, ..narrow };
        }
        for options in [GrammarOptions { max_depth, ..GrammarOptions::complete() }, narrow] {
            // There may be no value so shallow, or none without a member that is not declared.
            let Ok(grammar) = Grammar::json_schema(&schema.to_string(), &options) else { continue };
            let grammar = Arc::new(grammar);
            for _ in 0..3 {
                let mut state = GrammarState::new(&grammar);
                let freely = rng.below(60);
                match walk(&schema, &mut state, &mut rng, freely) {
                    Ok(text) => {
                        assert_ne!(should_accept(&schema, &text), Some(false), "{}\nfor {schema}", String::from_utf8_lossy(&text));
                        serde_json::from_slice::<Schema>(&text).expect("what is accepted is JSON");
                        walks += 1;
                    }
                    Err(text) => {
                        assert!(!grammar.is_free_of_dead_ends(), "stuck after {}\nfor {schema}", String::from_utf8_lossy(&text));
                        stuck += 1;
                    }
                }
            }
        }
    }
    println!("{walks} texts written by the grammar, {stuck} that could not be ended");
    assert!(walks > least && stuck < walks / stuck_one_in, "{walks} walks, {stuck} stuck");
}

#[test]
fn whatever_the_grammar_allows_ends_in_a_conforming_value() {
    end_in_conforming_values(schemas(2, 1500, Words::Draft7), 8000, 50);
}

#[test]
fn whatever_the_grammar_allows_ends_in_a_value_that_conforms_to_later_words() {
    end_in_conforming_values(schemas(4, 1500, Words::Later), 8000, 50);
}

#[test]
fn whatever_the_grammar_allows_ends_in_a_value_that_conforms_to_one_of_many_types() {
    // Of a `oneOf` with so many branches it is often not known which one it is.
    end_in_conforming_values(schemas(6, 300, Words::Wide), 1000, 10);
}

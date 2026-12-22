//! Sessions of `sparkplug-grammar` as constraints of the engine (that crate's feature `engine`), on the
//! tiny fixture and the reference backend: a schema holds at every K and beside other requests, for either
//! kind of session. The fixture's weights are random, so by itself it never writes JSON.
mod common;

use std::sync::Arc;

use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{emitted_tokens, finish_reason, FinishReason, GenerateRequest, HeadConfig, KPolicy};
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::SamplingParams;
use sparkplug_grammar::{AnswerRules, AnswerStart, Grammar, GrammarOptions, Layout, Marks, SpecGrammarSession, VocabMaskIndex};

/// Objects with members in order, an array of objects, constants, and a string with an end.
const SCHEMAS: [&str; 4] = [
    r#"{"type": "object", "properties": {"city": {"enum": ["Paris", "Oslo", "Lima"]}, "population": {"type": "integer", "minimum": 0, "maximum": 9999},
        "capital": {"type": "boolean"}}, "required": ["city", "population", "capital"], "additionalProperties": false}"#,
    r#"{"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer", "minimum": 1, "maximum": 99}, "ok": {"type": "boolean"}},
        "required": ["id", "ok"], "additionalProperties": false}, "minItems": 3, "maxItems": 3}"#,
    r#"{"type": "object", "properties": {"kind": {"const": "measurement"}, "unit": {"enum": ["ms", "tok/s"]},
        "values": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 999}, "minItems": 4, "maxItems": 4}},
        "required": ["kind", "unit", "values"], "additionalProperties": false}"#,
    r#"{"type": "object", "properties": {"answer": {"type": "string", "maxLength": 12}, "sure": {"type": "boolean"}},
        "required": ["answer", "sure"], "additionalProperties": false}"#,
];

#[test]
fn a_schema_holds_at_every_k_and_beside_other_requests() {
    let base = rig();
    let bytes = |t: TokenId| if base.tokenizer.is_special(t) || t == END { vec![] } else { base.tokenizer.token_bytes(t) };
    let vocab: Vec<Vec<u8>> = (0..512).map(bytes).collect();
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let warm = |seed| SamplingParams { temperature: 0.8, min_p: 0.02, seed, ..SamplingParams::greedy() };
    let penal = |seed| SamplingParams { repetition_penalty: 1.2, ..warm(seed) };

    // The same requests held by a session for a JSON text, and by one for an answer that is such a text.
    let (mut texts, mut answers) = (vec![], vec![]);
    for (i, schema) in SCHEMAS.iter().enumerate() {
        let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
        let marks = Marks { ends: vec![END], layout: Layout::Mistral { think: None, call: None } };
        let rules = Arc::new(AnswerRules::new(&index, marks).text(grammar.clone()));
        let prompt = base.prompt(&format!("{i}: a value of the schema, please"));
        for sampling in [SamplingParams::greedy(), warm(i as u64), penal(i as u64)] {
            let request = GenerateRequest { sampling, ..GenerateRequest::greedy(prompt.clone(), 160) };
            let text = SpecGrammarSession::new(&grammar, &index, &[END]);
            texts.push(GenerateRequest { k: Some(0), constraint: Some(Box::new(text)), ..request.clone() });
            answers.push(GenerateRequest { constraint: Some(Box::new(rules.begin(AnswerStart::Text).unwrap())), ..request });
        }
    }

    // One at a time and without drafts.
    let alone = |q: &GenerateRequest| {
        let events = base.run(q.clone());
        assert_eq!(finish_reason(&events), Some(FinishReason::Stop), "{events:?}");
        emitted_tokens(&events)
    };
    let truth: Vec<Vec<TokenId>> = texts.iter().map(alone).collect();
    for (i, tokens) in truth.iter().enumerate() {
        let (end, text) = tokens.split_last().unwrap();
        let json: Vec<u8> = text.iter().flat_map(|&t| vocab[t as usize].clone()).collect();
        let value: serde_json::Value = serde_json::from_slice(&json).unwrap();
        let (is_object, length) = (value.is_object(), value.as_array().map(Vec::len));
        assert_eq!((*end, is_object, length), if i / 3 == 1 { (END, false, Some(3)) } else { (END, true, None) }, "{value}");
    }

    let shapes = [(1, WindowLimits::V1, 1), (2, WindowLimits::V1, 4), (7, WindowLimits::for_k(7).unwrap(), 1), (2, WindowLimits::with_ring(2, 9).unwrap(), 8)];
    for (k, window, slots) in shapes {
        for k_policy in [KPolicy::Fixed, KPolicy::default()] {
            let r = rig_with(RigOptions { default_k: k, window, slots, k_policy, queue_capacity: 16, head: HeadConfig::default(), ..Default::default() });
            let running: Vec<_> = answers.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
            for (i, generation) in running.into_iter().enumerate() {
                assert_eq!(emitted_tokens(&generation.collect_blocking()), truth[i], "K = {k}, {slots} slots, {k_policy:?}, request {i}");
            }
            let stats = r.engine.stats();
            assert!(stats.redrawn > 0 && stats.forced_accepted > 0, "K = {k}, {slots} slots, {k_policy:?}: {stats:?}");
        }
    }
}

//! Nothing that happens per token asks for memory.
#[path = "common/bpe.rs"]
mod bpe;
#[path = "common/counting.rs"]
mod counting;
#[path = "common/documents.rs"]
mod documents;
#[path = "common/logits.rs"]
mod logits;
#[path = "common/rng.rs"]
mod rng;

use counting::{measured, Counting};
use documents::*;
use rng::Rng;
use sparkplug_grammar::*;
use std::sync::Arc;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_step_of_a_decoder_allocates_nothing() {
    let vocab = bpe::vocabulary(20_000);
    let tokenizer = bpe::Tokenizer::new(&vocab);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let words = index.words();
    let canonical = GrammarOptions::canonical();
    let object = |options| Grammar::json_object(options);
    let schema = |text| Grammar::json_schema(text, &canonical).unwrap();
    let tagged = |tags| {
        // What a vocabulary knows of the tags is made once, and a server does it before the first request.
        index.prepare(tags);
        Grammar::tagged_arguments(SEARCH_TOOL, &canonical, tags).unwrap()
    };
    for (grammar, document) in [
        (object(&canonical), REPORT),
        (object(&GrammarOptions::complete()), SEARCH),
        (schema(WEATHER_TOOL), WEATHER),
        (schema(SEARCH_TOOL), SEARCH),
        (schema(REPORT_SCHEMA), REPORT),
        (tagged(Tags::Qwen4), SEARCH_QWEN4),
        (tagged(Tags::Muse), SEARCH_MUSE),
    ] {
        let grammar = Arc::new(grammar);
        let tokens = tokenizer.encode(document.as_bytes());
        let mut session = SpecGrammarSession::new(&grammar, &index, &[2]);
        let mut masks = vec![0; 16 * words];
        let mut drafts = [0; 8];
        let ((), counted) = measured(|| {
            for (i, token) in tokens.iter().enumerate() {
                let allowed = session.mask(&mut masks[..words]);
                assert!(allowed.tokens > 0 && mask_has(&masks, *token));
                // A chain of what comes, and one that breaks off.
                let ahead = tokens.len().min(i + 7);
                assert_eq!(session.mask_chain(&tokens[i..ahead], &mut masks[..(ahead - i + 1) * words]), ahead - i);
                assert!(session.mask_chain(&[*token, 0, 1], &mut masks[..4 * words]) < 3);
                let tree = [0, *token, *token, tokens[(i + 1) % tokens.len()], 0, 300, 400];
                assert!(session.mask_tree(&tree, &[u32::MAX, 0, 0, 1, 2, 0, 3], &mut masks[..7 * words]) & 0b111 == 0b111);
                session.fast_forward(&mut drafts, 0);
                assert!(session.commit(&[*token]));
            }
            assert!(session.commit(&[2]) && session.is_ended());
        });
        assert_eq!(counted.allocations, 0, "{document}");
    }
}

#[test]
fn a_step_of_sixteen_streams_allocates_nothing() {
    let vocab = bpe::vocabulary(20_000);
    let tokenizer = bpe::Tokenizer::new(&vocab);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let schemas = [(WEATHER_TOOL, WEATHER), (SEARCH_TOOL, SEARCH), (REPORT_SCHEMA, REPORT)];
    let grammars = schemas.map(|(s, _)| Arc::new(Grammar::json_schema(s, &GrammarOptions::canonical()).unwrap()));
    let mut streams: Vec<_> = (0..MAX_STREAMS)
        .map(|i| {
            let mut tokens = tokenizer.encode(schemas[i % 3].1.as_bytes());
            tokens.push(2);
            (SpecGrammarSession::new(&grammars[i % 3], &index, &[2]), tokens, 0)
        })
        .collect();
    let mut masks = StepMasks::new(&index, MAX_STREAMS, 8);
    let long = Duration::from_secs(3600);
    while streams.iter().any(|(_, tokens, at)| *at < tokens.len()) {
        let ((), counted) = measured(|| {
            // More than once: what a mask needs is given back.
            for _ in 0..40 {
                let windows = streams.iter_mut().enumerate();
                let windows = windows.map(|(stream, (session, tokens, at))| StepWindow { stream, session, drafts: &tokens[*at..tokens.len().min(*at + 7)] });
                assert!(masks.prepare(windows, long));
            }
            for (i, (session, tokens, at)) in streams.iter_mut().enumerate() {
                let next = tokens.len().min(*at + 7);
                for row in *at..next {
                    let (mask, _) = masks.row(i, session, &tokens[*at..row]).expect("a row");
                    assert!(mask_has(mask, tokens[row]));
                }
                assert!(session.commit(&tokens[*at..next]));
                *at = next;
            }
        });
        assert_eq!(counted.allocations, 0);
    }
    assert_eq!(masks.late(), 0);
}

#[test]
fn an_answer_allocates_nothing_within_its_parts() {
    let vocab = bpe::vocabulary(20_000);
    let tokenizer = bpe::Tokenizer::new(&vocab);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let words = index.words();
    let grammar = |schema| Some(Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap()));
    let marks = Marks { ends: vec![2], layout: Layout::Mistral { think: Some((34, 35)), call: Some((9, 32)) } };
    let rules = AnswerRules::new(&index, marks).text(grammar(REPORT_SCHEMA).unwrap());
    let rules = Arc::new(rules.tool("search", grammar(SEARCH_TOOL)).unwrap().tool("get_weather", grammar(WEATHER_TOOL)).unwrap());
    let encode = |text: &str| tokenizer.encode(text.as_bytes());
    // Every part with the mark before it: a copy of the JSON is made at its beginning and its end.
    let calls = [(9, encode("search")), (32, encode(SEARCH)), (9, encode("get_weather")), (32, encode(WEATHER))];
    for parts in [&[(34, encode("Let me think about that for a moment.")), (35, encode(REPORT))][..], &calls] {
        let mut answer = rules.begin(AnswerStart::Text).unwrap();
        let mut masks = vec![0; 8 * words];
        let mut step = StepMasks::new(&index, 1, 8);
        for (mark, tokens) in parts {
            assert!(answer.commit(&[*mark]) && answer.commit(&tokens[..1]));
            let ((), counted) = measured(|| {
                for (i, token) in tokens.iter().enumerate().skip(1) {
                    let ahead = &tokens[i..tokens.len().min(i + 7)];
                    assert!(answer.mask(&mut masks[..words]).tokens > 0 && mask_has(&masks, *token));
                    assert_eq!(answer.check_chain(ahead), ahead.len());
                    assert_eq!(answer.mask_chain(ahead, &mut masks[..(ahead.len() + 1) * words]), ahead.len());
                    assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: ahead }], Duration::from_secs(3600)));
                    assert!(step.row(0, &mut answer, &ahead[..1]).is_some());
                    if i + 8 < tokens.len() {
                        assert!(answer.fast_forward(&mut [0; 8], 0) <= 8);
                    }
                    assert!(answer.commit(&[*token]));
                }
            });
            assert_eq!(counted.allocations, 0, "after {mark}");
        }
        assert!(answer.commit(&[2]) && answer.is_ended());
    }
}

#[test]
fn candidates_are_found_without_allocating() {
    let mut rng = Rng(2);
    let (mut row, mask) = (vec![0.0; 20_000], vec![u64::MAX; 313]);
    let mut found = Candidates::new();
    // The first row makes room for all that come.
    assert!(found.find(&row, &mask, 1.0, 0.0) && found.len() == row.len());
    for sure_of in [None, Some(700)] {
        logits::fill(&mut row, &mut rng, sure_of);
        for (temperature, min_p) in [(0.0, 0.0), (1.0, 0.01), (1.0, 0.0)] {
            let (any, counted) = measured(|| found.find(&row, &mask, temperature, min_p));
            assert!(any && counted.allocations == 0);
        }
    }
}

#[test]
fn an_object_of_many_names_takes_no_room_in_others() {
    let list = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
    let large = format!(r#""large": {{"type": "object", "properties": {{{}}}}}"#, list(20_000, &|i| format!(r#""n{i}": true"#)));
    let small = list(5000, &|i| format!(r#""m{i}": {{"type": "object", "properties": {{"n{i}": {{"const": {i}}}}}}}"#));
    let small = format!(r#""small": {{"type": "object", "properties": {{{small}}}}}"#);
    let compiled = |members: &str| {
        let schema = format!(r#"{{"type": "object", "properties": {{{members}}}}}"#);
        measured(|| Grammar::json_schema(&schema, &GrammarOptions::canonical()).unwrap())
    };
    let ((_, alone), (few, beside), (both, together)) = (compiled(&large), compiled(&small), compiled(&format!("{small}, {large}")));
    assert!(together.held < alone.held + beside.held, "{} bytes, and {} and {} for each by itself", together.held, alone.held, beside.held);
    // Nor in a state, which each token may have to copy.
    let state = |grammar| {
        let mut state = GrammarState::new(&Arc::new(grammar));
        assert!(state.advance(br#"{"small": {"m7": {"n7": "#));
        state.commit();
        let (copy, counted) = measured(|| state.fork());
        drop(copy);
        counted.held
    };
    assert_eq!(state(both), state(few));
}

#[test]
fn a_level_without_room_takes_none() {
    // One member may be an object of many names, or one of many objects of few. Each has room by itself, but with
    // the first beside them all the others would take as many words as it does.
    let list = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
    let small = list(2000, &|i| format!(r#"{{"type": "object", "properties": {{"n{i}": {{}}}}, "required": ["n{i}"]}}"#));
    let large = format!(r#"{{"type": "object", "properties": {{{}}}}}"#, list(32_000, &|i| format!(r#""n{i}": {{}}"#)));
    let one = |name: &str, member: &str| format!(r#"{{"type": "object", "properties": {{"v": {member}}}, "required": ["{name}"]}}"#);
    let schema = format!(r#"{{"anyOf": [{}, {}]}}"#, one("a", &format!(r#"{{"anyOf": [{small}]}}"#)), one("b", &large));
    let grammar = Grammar::json_schema(&schema, &GrammarOptions::complete()).unwrap();
    assert_eq!(grammar.obstacle().map(|e| &e.reason), Some(&Reason::TooComplex));
    let mut state = GrammarState::new(&Arc::new(grammar));
    assert!(state.advance(br#"{"v": "#));
    let (begun, counted) = measured(|| state.advance(b"{"));
    assert!(!begun && counted.held < 1 << 20, "{begun}, {} bytes", counted.held);
}

#[test]
fn going_back_and_forth_does_not_pile_up() {
    let mut state = GrammarState::new(&Arc::new(Grammar::json_schema(REPORT_SCHEMA, &GrammarOptions::canonical()).unwrap()));
    let document = REPORT.as_bytes();
    let mut rng = Rng(1);
    let mut spare = state.fork();
    let mut there_and_back = |at: usize| {
        let ((), counted) = measured(|| {
            let start = state.checkpoint();
            assert!(state.advance(&document[..at]));
            let middle = state.checkpoint();
            assert!(state.advance(&document[at..]) && state.can_end());
            state.rollback(&middle);
            assert!(!state.advance(b"\0"));
            state.fork_into(&mut spare);
            assert!(spare.advance(&document[at..]) && spare.end());
            state.rollback(&start);
        });
        counted.allocations
    };
    // Without a commit the states keep a whole document, which the first time makes room for.
    assert!(there_and_back(0) < 10);
    assert_eq!((0..2000).map(|_| there_and_back(rng.below(document.len()))).sum::<usize>(), 0);
}

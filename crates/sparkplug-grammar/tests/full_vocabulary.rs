//! A vocabulary as large as that of NemoChonk-Nano, 262,144 tokens: the masks are still exact, and
//! making them takes next to nothing of a step, with cold caches too.
//!
//! What it takes is for the benchmarks to say (`examples/`). The limits here are ten times that and
//! more, and are held by the median, because these tests run on machines that are busy, and without
//! all optimisations. They are for a change that makes something look at every token: that takes
//! ten milliseconds a mask, and no test with a small vocabulary would notice.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/documents.rs"]
mod documents;
#[path = "common/logits.rs"]
mod logits;
#[path = "common/model.rs"]
mod model;

use common::*;
use documents::*;
use model::Model;
use sparkplug_core::sampler::{draw, kept_candidates};
use sparkplug_grammar::*;
use std::hint::black_box;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

const TOKENS: usize = 262_144;
const MILLISECOND: Duration = Duration::from_millis(1);

/// The vocabulary, for one test at a time: they would take each other's caches.
fn alone() -> (&'static Model, MutexGuard<'static, ()>) {
    static MODEL: OnceLock<Model> = OnceLock::new();
    static ALONE: Mutex<()> = Mutex::new(());
    let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    (MODEL.get_or_init(|| Model::new(TOKENS)), alone)
}

/// The sample documents as tokens, each with the grammar of its schema as a server compiles it.
/// The last schema is a union of so many types.
fn texts(model: &Model, types: usize) -> Vec<(Arc<Grammar>, Vec<u32>)> {
    let texts = [(WEATHER_TOOL, WEATHER), (SEARCH_TOOL, SEARCH), (REPORT_SCHEMA, REPORT), (&union(types), NESTED)];
    let compile = |schema| Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
    texts.map(|(schema, text)| (compile(schema), model.tokenizer.encode(text.as_bytes()))).into()
}

/// Memory that is written to, so that the caches hold nothing else: a step of a model does that.
struct Others(Vec<u64>);

impl Others {
    fn new() -> Others {
        Others(vec![0; 8 << 20])
    }

    fn disturb(&mut self) {
        self.0.iter_mut().for_each(|w| *w = w.wrapping_add(1));
        black_box(&mut self.0);
    }
}

/// Asks the automaton about each token, one by one, and calls `f` with the answers.
fn one_by_one(model: &Model, state: &mut GrammarState, mut f: impl FnMut(u32, bool)) {
    let here = state.checkpoint();
    for (id, token) in model.vocab.iter().enumerate() {
        let follows = !token.is_empty() && state.advance(token);
        state.rollback(&here);
        f(id as u32, follows);
    }
}

fn timed<T>(f: impl FnOnce() -> T) -> (Duration, T) {
    let start = Instant::now();
    let result = f();
    (start.elapsed(), result)
}

/// The time that half of them, and that nineteen of twenty, did not take.
fn typical(mut times: Vec<Duration>) -> (Duration, Duration) {
    times.sort();
    (times[times.len() / 2], times[times.len() * 19 / 20])
}

#[test]
fn a_mask_has_exactly_the_tokens_that_can_follow() {
    const THREADS: usize = 4;
    let (model, _alone) = alone();
    // Before every token of the documents, in the middle of some, and at the end.
    let mut places = vec![];
    for (grammar, tokens) in texts(model, 150) {
        let (text, mut at) = (model.text(&tokens), 0);
        for (i, token) in tokens.iter().enumerate() {
            let len = model.index.bytes(*token).len();
            places.push((grammar.clone(), text[..at].to_vec()));
            if i % 4 == 0 && len > 1 {
                places.push((grammar.clone(), text[..at + len / 2].to_vec()));
            }
            at += len;
        }
        places.push((grammar, text));
    }
    let compare = |some: usize| {
        let (mut mask, mut in_all) = (vec![0; model.index.words()], 0);
        for (grammar, text) in places.iter().skip(some).step_by(THREADS) {
            let mut state = GrammarState::new(grammar);
            assert!(state.advance(text));
            let allowed = model.index.mask(&mut state, &mut mask);
            let mut following = 0;
            one_by_one(model, &mut state, |token, follows| {
                assert_eq!(mask_has(&mask, token), follows, "{} after {}", model.index.bytes(token).escape_ascii(), text.escape_ascii());
                following += follows as usize;
            });
            assert_eq!(allowed, Allowed { tokens: following, end: state.can_end() });
            in_all += following;
        }
        in_all
    };
    let in_all: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS).map(|some| scope.spawn(move || compare(some))).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).sum()
    });
    println!("{} places, {in_all} tokens allowed", places.len());
    assert!(places.len() > 300 && in_all > 10_000_000, "{} places, {in_all} tokens allowed", places.len());
}

#[test]
fn a_mask_takes_a_small_part_of_a_millisecond() {
    let (model, _alone) = alone();
    let mut others = Others::new();
    let mut mask = vec![0; model.index.words()];
    let (mut warm, mut cold, mut each) = (vec![], vec![], vec![]);
    for (grammar, tokens) in texts(model, 1000) {
        let mut session = model.session(&grammar);
        for (i, token) in tokens.iter().enumerate() {
            others.disturb();
            cold.push(timed(|| session.mask(&mut mask)).0);
            warm.push(timed(|| session.mask(&mut mask)).0);
            if i % 16 == 0 {
                let mut state = session.state().fork();
                each.push(timed(|| one_by_one(model, &mut state, |_, follows| _ = black_box(follows))).0);
            }
            assert!(session.commit(&[*token]));
        }
    }
    let (warm, cold, each) = (typical(warm), typical(cold), typical(each));
    println!("a mask {warm:?}, with cold caches {cold:?}, one by one {each:?}");
    assert!(warm.0 < MILLISECOND / 5 && warm.1 < 4 * MILLISECOND, "{warm:?}");
    assert!(cold.0 < MILLISECOND / 2 && cold.1 < 8 * MILLISECOND, "{cold:?}");
    assert!(20 * cold.0 < each.0, "{cold:?}, and one by one {each:?}");
}

#[test]
fn the_masks_of_sixteen_streams_take_a_small_part_of_a_step() {
    let (model, _alone) = alone();
    let mut others = Others::new();
    let texts = texts(model, 1000);
    // Two drafts for each, somewhere in their texts, and every fourth of them in the hard one.
    const DRAFTS: usize = 2;
    let mut masks = StepMasks::new(&model.index, MAX_STREAMS, DRAFTS + 1);
    let mut plain = vec![0; model.index.words()];
    let mut times = vec![];
    for round in 0..40 {
        let mut streams: Vec<(SpecGrammarSession, &[u32])> = (0..MAX_STREAMS)
            .map(|stream| {
                let (grammar, tokens) = &texts[stream % texts.len()];
                let at = (stream * 7 + round * 5) % (tokens.len() - DRAFTS);
                let mut session = model.session(grammar);
                assert!(session.commit(&tokens[..at]));
                (session, &tokens[at..][..DRAFTS])
            })
            .collect();
        others.disturb();
        let windows = streams.iter_mut().enumerate().map(|(stream, (session, drafts))| StepWindow { stream, session, drafts });
        let (time, all) = timed(|| masks.prepare(windows, 1000 * MILLISECOND));
        assert!(all);
        times.push(time);
        for (stream, (session, drafts)) in streams.iter_mut().enumerate() {
            for row in 0..=DRAFTS {
                let want = session.mask_after(&drafts[..row], &mut plain).unwrap();
                assert_eq!(masks.row(stream, session, &drafts[..row]), Some((&plain[..], want)));
            }
        }
    }
    assert_eq!(masks.late(), 0);
    let times = typical(times);
    println!("the masks of a step {times:?}");
    // A step of sixteen streams takes a hundred, and looking at every token would take five hundred.
    assert!(times.0 < 15 * MILLISECOND && times.1 < 50 * MILLISECOND, "{times:?}");
}

#[test]
fn a_row_is_sampled_in_less_time_from_its_candidates() {
    let (model, _alone) = alone();
    let mut rng = Rng(1);
    let mut row = vec![0.0; TOKENS];
    let (grammar, _) = &texts(model, 1)[0];
    let mut session = model.session(grammar);
    assert!(session.commit(&model.tokenizer.encode(br#"{"location": "San"#)));
    let mut mask = vec![0; model.index.words()];
    assert!(session.mask(&mut mask).tokens > 200_000);
    let (mut found, mut from_them, mut from_all) = (Candidates::new(), vec![], vec![]);
    for round in 0..15 {
        let token = model.tokenizer.encode(b" Francisco")[0];
        logits::fill(&mut row, &mut rng, Some(token));
        from_them.push(timed(|| {
            assert!(found.find(&row, &mask, 0.7, 0.01));
            draw(&kept_candidates(found.iter(), 0.7, 0.01), 0, 1.0, 7, round)
        }));
        from_all.push(timed(|| {
            let allowed = mask_tokens(&mask).map(|token| (token, row[token as usize]));
            draw(&kept_candidates(allowed, 0.7, 0.01), 0, 1.0, 7, round)
        }));
    }
    let drawn = |of: &[(Duration, _)]| of.iter().map(|(_, sampled)| format!("{sampled:?}")).collect::<Vec<_>>();
    assert_eq!(drawn(&from_them), drawn(&from_all));
    let times = |of: Vec<(Duration, _)>| typical(of.into_iter().map(|(time, _)| time).collect());
    let (from_them, from_all) = (times(from_them), times(from_all));
    println!("a token from its candidates {from_them:?}, from all allowed ones {from_all:?}");
    // Fifty times as fast if the comparisons become vector instructions, and still six if not.
    let faster = if cfg!(debug_assertions) { 2 } else { 10 };
    assert!(from_them.0 < 2 * MILLISECOND && faster * from_them.0 < from_all.0, "{from_them:?}, and from all {from_all:?}");
}

/// Types with a member that is one of two large unions. A mask looks at each of the unions once, also where
/// types with the one and with the other take turns.
#[test]
fn types_that_take_turns_cost_no_more_than_those_that_stand_together() {
    const TYPES: usize = 400;
    let (model, _alone) = alone();
    let list = |item: &dyn Fn(usize) -> String| (0..TYPES).map(item).collect::<Vec<_>>().join(", ");
    let grammar = |union_of: &dyn Fn(usize) -> usize| {
        let types = list(&|i| {
            let member = format!(r##"{{"$ref": "#/definitions/u{}"}}"##, union_of(i));
            format!(r#"{{"type": "object", "properties": {{"v": {member}, "t{i}": {{}}}}, "required": ["v"]}}"#)
        });
        let union = |first: usize| list(&|i| format!(r#"{{"type": "array", "minItems": {}}}"#, 2 * i + first));
        let schema = format!(r#"{{"anyOf": [{types}], "definitions": {{"u0": {{"anyOf": [{}]}}, "u1": {{"anyOf": [{}]}}}}}}"#, union(1), union(2));
        Arc::new(Grammar::json_schema(&schema, &GrammarOptions::complete()).unwrap())
    };
    let grammars = [grammar(&|i| i % 2), grammar(&|i| 2 * i / TYPES)];
    let mut mask = vec![0; model.index.words()];
    // Before the member, and where an array that is too short for all of them could end.
    for text in [r#"{"v": "#, r#"{"v": ["#] {
        let mut times = [vec![], vec![]];
        for _ in 0..9 {
            for (grammar, times) in grammars.iter().zip(&mut times) {
                let mut state = GrammarState::new(grammar);
                assert!(state.advance(text.as_bytes()));
                times.push(timed(|| model.index.mask(&mut state, &mut mask)).0);
            }
        }
        let [by_turns, together] = times.map(|times| typical(times).0);
        println!("after {text}: {by_turns:?} by turns, {together:?} together");
        assert!(by_turns < 5 * together, "after {text}: {by_turns:?} by turns, {together:?} together");
    }
}

/// Inside a name, a mask asks of hundreds of texts whether the object has a name like that already. It does not go
/// through all of the names for each.
#[test]
fn a_mask_goes_through_the_names_of_an_object_a_few_times() {
    let (model, _alone) = alone();
    let mut state = GrammarState::new(&Arc::new(Grammar::json_object(&GrammarOptions::complete())));
    let names: String = (0..4000).map(|i| format!(r#""name{i}": 0, "#)).collect();
    assert!(state.advance(format!("{{{names}").as_bytes()));
    let before = state.checkpoint();
    let mut mask = vec![0; model.index.words()];
    // The first may become one of them with any token that ends it, and the second is longer than they are.
    let [short, long] = [r#""nam"#, r#""a longer name"#].map(|name| {
        state.rollback(&before);
        assert!(state.advance(name.as_bytes()));
        typical((0..9).map(|_| timed(|| model.index.mask(&mut state, &mut mask)).0).collect()).0
    });
    println!("{short:?} in a name that they may have, {long:?} in one that they have not");
    assert!(short < 25 * long, "{short:?} in a name that they may have, {long:?} in one that they have not");
}

/// Types that each know a few constants or names, and one that knows them all. A mask finds out once which of these
/// may come. It does not ask every type about every token.
#[test]
fn the_strings_of_many_types_cost_little_more_than_those_of_one() {
    const TYPES: usize = 400;
    let (model, _alone) = alone();
    // Texts that are tokens, so that a mask follows thousands of tokens into them.
    let words = model.vocab.iter().filter(|t| t.len() > 1 && t.iter().all(u8::is_ascii_alphabetic));
    let strings: Vec<&str> = words.step_by(10).take(10 * TYPES).map(|t| std::str::from_utf8(t).unwrap()).collect();
    assert_eq!(strings.len(), 10 * TYPES);
    let list = |strings: &[&str], after: &str| strings.iter().map(|s| format!("\"{s}\"{after}")).collect::<Vec<_>>().join(", ");
    let constants = |i: usize, own: &[&str]| {
        let member = format!(r#"{{"enum": [{}]}}"#, list(own, ""));
        format!(r#"{{"type": "object", "properties": {{"v": {member}, "t{i}": {{}}}}, "required": ["v"]}}"#)
    };
    let names = |_: usize, own: &[&str]| format!(r#"{{"type": "object", "properties": {{{}}}, "additionalProperties": false}}"#, list(own, ": {}"));
    let mut mask = vec![0; model.index.words()];
    let mut compare = |of: &dyn Fn(usize, &[&str]) -> String, tags: Option<Tags>, texts: &[&str]| {
        let grammars = [TYPES, 1].map(|types| {
            let types: Vec<String> = strings.chunks(strings.len() / types).enumerate().map(|(i, own)| of(i, own)).collect();
            let (schema, options) = (format!(r#"{{"anyOf": [{}]}}"#, types.join(", ")), GrammarOptions::complete());
            Arc::new(tags.map_or_else(|| Grammar::json_schema(&schema, &options), |tags| Grammar::tagged_arguments(&schema, &options, tags)).unwrap())
        });
        for text in texts {
            let mut times = [vec![], vec![]];
            for _ in 0..9 {
                for (grammar, times) in grammars.iter().zip(&mut times) {
                    let mut state = GrammarState::new(grammar);
                    assert!(state.advance(text.as_bytes()));
                    times.push(timed(|| model.index.mask(&mut state, &mut mask)).0);
                }
            }
            let [many, one] = times.map(|times| typical(times).0);
            let text = text.trim_end();
            println!("after {text}: {many:?} with many types, {one:?} with one");
            assert!(many < 8 * one, "after {text}: {many:?} with many types, {one:?} with one");
        }
    };
    // Before the quote too: a token can be a quote and a part of the string.
    compare(&constants, None, &[r#"{"v": ""#, r#"{"v": "#]);
    compare(&names, None, &[r#"{""#, "{"]);
    // Between the tags of a chat format a constant has no quotes, and a name is within a tag.
    compare(&constants, Some(Tags::Qwen4), &["<parameter=v>\n"]);
    compare(&names, Some(Tags::Qwen4), &["<parameter="]);
    // Where a name may be any, tokens end it by the hundred. Few of them make one that some type declares.
    let any_name = |_: usize, own: &[&str]| format!(r#"{{"type": "object", "properties": {{{}}}}}"#, list(own, ": {}"));
    let declared = format!("<parameter={}", strings[0]);
    compare(&any_name, Some(Tags::Qwen4), &["<parameter=", "<parameter=x", &declared]);
    compare(&any_name, Some(Tags::Muse), &["<atem:parameter name=\"", "<atem:parameter name=\"x"]);
}

/// Types that all know the same two long strings, beside one that has a string for every other letter wherever these
/// have one. To find what must follow, every such letter is tried. That does not ask every type about each.
#[test]
fn what_must_follow_is_found_without_asking_every_type_about_every_letter() {
    const TYPES: usize = 2000;
    const LETTERS: usize = 40;
    let (model, _alone) = alone();
    let long = "z".repeat(LETTERS);
    let known = |i: usize| format!(r#"{{"type": "object", "properties": {{"v": {{"enum": ["{long}y", "{long}z"]}}, "t{i}": {{}}}}, "required": ["v"]}}"#);
    let types = (0..TYPES).map(known).collect::<Vec<_>>().join(", ");
    let others = (0..=LETTERS).flat_map(|n| (b'0'..b'z').filter(u8::is_ascii_alphanumeric).map(move |b| format!("\"{}{}\"", "z".repeat(n), b as char)));
    let others = others.collect::<Vec<_>>().join(", ");
    let other = format!(r#"{{"type": "object", "properties": {{"w": {{"enum": [{others}]}}}}, "additionalProperties": false}}"#);
    let grammar = Arc::new(Grammar::json_schema(&format!(r#"{{"anyOf": [{types}, {other}]}}"#), &GrammarOptions::canonical()).unwrap());

    // One look at all types: at a letter that none of them has there.
    let mut state = GrammarState::new(&grammar);
    assert!(state.advance(br#"{"v": "z"#));
    let look = typical((0..9).map(|_| timed(|| assert!(!state.advance(b"0"))).0).collect()).0;

    let marks = Marks { ends: vec![model::END], layout: Layout::Mistral { think: None, call: None } };
    let answer = Arc::new(AnswerRules::new(&model.index, marks).text(grammar)).begin(AnswerStart::Text).unwrap();
    // Where a letter must follow, and where it may be one of two.
    for (text, certain) in [(r#"{"v": ""#.to_string(), true), (format!(r#"{{"v": "{long}"#), false)] {
        let mut answer = answer.fork();
        assert!(answer.commit(&model.tokenizer.encode(text.as_bytes())));
        let mut drafts = [0; 2 * LETTERS];
        let times = (0..9).map(|_| {
            let (time, n) = timed(|| answer.fast_forward(&mut drafts, 0));
            // The letters that all of them have, as far as tokens end within them.
            let certain_text = model.text(&drafts[..n]);
            assert!(certain_text.is_empty() != certain && long.as_bytes().starts_with(&certain_text), "{} after {text}", certain_text.escape_ascii());
            time
        });
        let time = typical(times.collect()).0;
        println!("after {text}: {time:?}, and {look:?} for a look");
        assert!(time < 25 * look, "after {text}: {time:?}, and {look:?} for a look");
    }
}

#[test]
fn setting_up_takes_no_time_that_a_request_would_notice() {
    let (model, _alone) = alone();
    let (index, _) = timed(|| black_box(VocabMaskIndex::new(&model.vocab)));
    let compile =
        |schema: &str| typical((0..9).map(|_| timed(|| black_box(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap())).0).collect()).0;
    let usual = [WEATHER_TOOL, SEARCH_TOOL, REPORT_SCHEMA].map(compile);
    let hard = compile(&union(1000));
    println!("the index {index:?}, a grammar {usual:?}, a hard one {hard:?}");
    assert!(index < 3000 * MILLISECOND && usual.iter().all(|time| *time < 20 * MILLISECOND) && hard < 200 * MILLISECOND, "{index:?}, {usual:?}, {hard:?}");
}

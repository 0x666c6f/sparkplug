//! Whether tokens may come (feature `engine`). The engine asks it of every token and every draft, and the
//! answer takes no longer than the tokens do.
//!
//! It used to come with drafts: a session wrote out the text that is certain behind the tokens, up to 256
//! bytes of it, and the engine threw that away. Each of these bytes is asked of every alternative of the
//! schema, of which there can be thousands. The old way is kept here, and the new one has to say the same.
#![cfg(feature = "engine")]
#[path = "common/bpe.rs"]
mod bpe;
mod common;

use common::*;
use sparkplug_core::constraint::Constraint;
use sparkplug_grammar::*;
use std::cmp::Reverse;
use std::hint::black_box;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

/// The control token that ends a text.
const END: u32 = 2;
/// The drafts that the engine has room for in a window.
const ROOM: usize = 7;

fn index() -> &'static Arc<VocabMaskIndex> {
    static INDEX: OnceLock<Arc<VocabMaskIndex>> = OnceLock::new();
    INDEX.get_or_init(|| Arc::new(VocabMaskIndex::new(&bpe::vocabulary(6000))))
}

/// The engine's question as it was: of the drafts that come back, those that are the tokens still.
fn by_drafts(tokens: &[u32], draft: impl FnOnce(&mut [u32], usize) -> usize) -> usize {
    let mut drafts = tokens.to_vec();
    let n = draft(&mut drafts, tokens.len()).min(tokens.len());
    tokens.iter().zip(&drafts[..n]).take_while(|(token, draft)| token == draft).count()
}

/// The drafts of a session as they were: all the certain text first, up to 256 bytes, and then its tokens.
fn draft_as_it_was(session: &mut SpecGrammarSession, drafts: &mut [u32], len: usize) -> usize {
    let mut n = session.check_chain(&drafts[..len]);
    let (index, mut state) = (session.index(), session.state().fork());
    for token in &drafts[..n] {
        assert!(if *token == END { state.end() } else { state.advance(index.bytes(*token)) });
    }
    let mut forced = [0; 256];
    let certain = state.forced(&mut forced);
    let mut text = &forced[..certain];
    while n < drafts.len() {
        // The longest that fits, and of those that are alike the first.
        let fits = |t: &u32| !index.bytes(*t).is_empty() && text.starts_with(index.bytes(*t));
        let longest = (0..index.tokens() as u32).filter(fits).max_by_key(|t| (index.bytes(*t).len(), Reverse(*t)));
        let Some(token) = longest else { break };
        drafts[n] = token;
        text = &text[index.bytes(token).len()..];
        n += 1;
    }
    n
}

fn options(rng: &mut Rng) -> GrammarOptions {
    let any = if rng.one_in(3) { GrammarOptions::complete() } else { GrammarOptions::canonical() };
    GrammarOptions { max_depth: 5, ..any }
}

fn grammar(rng: &mut Rng, tags: Option<Tags>) -> Arc<Grammar> {
    loop {
        let (schema, options) = (document(rng).to_string(), options(rng));
        let grammar = tags.map_or_else(|| Grammar::json_schema(&schema, &options), |tags| Grammar::tagged_arguments(&schema, &options, tags));
        if let Ok(grammar) = grammar {
            return Arc::new(grammar);
        }
    }
}

/// A session of each kind and for each format, before its first token.
fn sessions(rng: &mut Rng) -> [Box<dyn Constraint>; 4] {
    let (think, call) = (Some((34, 35)), |after| Some((9, after)));
    let layouts = [Layout::Mistral { think, call: call(32) }, Layout::Qwen4 { think, call: call(36) }, Layout::Muse { start: 5, message: 6, end: 7 }];
    let [mistral, qwen4, muse] = layouts.map(|layout| -> Box<dyn Constraint> {
        let rules = AnswerRules::new(index(), Marks { ends: vec![END, 4], layout });
        let rules = if rng.one_in(3) { rules } else { rules.text(grammar(rng, None)) };
        let rules = rules.tool("get", Some(grammar(rng, layout.tags()))).unwrap().tool("get_weather", None).unwrap();
        Box::new(Arc::new(rules).begin(AnswerStart::Text).unwrap())
    });
    [Box::new(SpecGrammarSession::new(&grammar(rng, None), index(), &[END])), mistral, qwen4, muse]
}

/// Tokens for the next places. Most of them may come there, and rather those that bring a text to its end.
fn window(rng: &mut Rng, c: &dyn Constraint) -> Vec<u32> {
    let (mut here, mut mask) = (c.boxed(), vec![0; index().words()]);
    let mut next = |rng: &mut Rng| {
        here.masks(&[], &mut mask);
        let (mut can, mut certain): (Vec<u32>, _) = (mask_tokens(&mask).collect(), [0]);
        let telling = |t: &u32| index().bytes(*t).last().is_none_or(|b| b"\"}]>\n".contains(b));
        if !rng.one_in(4) && can.iter().any(telling) {
            can.retain(telling);
        }
        let token = match rng.below(8) {
            0 => rng.below(index().tokens()) as u32,
            1 => *rng.pick(&[END, 4, 5, 6, 7, 9, 32, 34, 35, 36]),
            2..=4 if here.draft(&mut certain, 0) == 1 => certain[0],
            _ if can.is_empty() => END,
            _ => *rng.pick(&can),
        };
        if mask_has(&mask, token) {
            here.commit(&[token]);
        }
        token
    };
    (0..rng.below(ROOM + 1)).map(|_| next(rng)).collect()
}

fn show(tokens: &[u32]) -> String {
    tokens.iter().map(|t| format!("{t}:{}", index().bytes(*t).escape_ascii())).collect::<Vec<_>>().join("|")
}

#[test]
fn as_many_tokens_may_come_as_the_drafts_used_to_say() {
    let mut rng = seed(81);
    let words = index().words();
    let (mut all, mut some, mut replaced) = ([0; 4], [0; 4], [0; 4]);
    for _ in 0..200 * setting("GRAMMAR_FUZZ", 1) {
        for (kind, mut c) in sessions(&mut rng).into_iter().enumerate() {
            let mut so_far = vec![];
            for _ in 0..12 {
                let tokens = window(&mut rng, c.as_ref());
                let of = || format!("{} after {} of {c:?}", show(&tokens), show(&so_far));
                let was = by_drafts(&tokens, |drafts, len| c.boxed().draft(drafts, len));
                assert_eq!(c.boxed().allowed(&tokens), was, "{}", of());
                // The masks say so too, which are what the engine draws from if one is refused.
                let mut masks = vec![0; (tokens.len() + 1) * words];
                c.boxed().masks(&tokens, &mut masks);
                assert_eq!(tokens.iter().zip(masks.chunks(words)).take_while(|(t, mask)| mask_has(mask, **t)).count(), was, "{}", of());

                let mut drafts = tokens.clone();
                let n = c.draft(&mut drafts, tokens.len());
                *(if was == tokens.len() { &mut all } else { &mut some }).get_mut(kind).unwrap() += 1;
                replaced[kind] += (n > was) as usize;
                // Asked again and again it says the same, and then the text goes on.
                assert_eq!(c.allowed(&tokens), was);
                let taken = &tokens[..rng.below(was + 1)];
                c.commit(taken);
                so_far.extend(taken);
            }
        }
    }
    println!("all of the tokens could come {all:?} times, some {some:?}, with a certain one in the place of the next {replaced:?}");
    assert!(all.iter().chain(&some).all(|n| *n > 500) && replaced.iter().all(|n| *n > 50), "{all:?} {some:?} {replaced:?}");
}

#[test]
fn drafts_are_cut_as_if_all_the_certain_text_were_there() {
    let mut rng = seed(82);
    let (mut windows, mut written, mut full) = (0, 0, 0);
    let mut check = |session: &mut SpecGrammarSession, tokens: &[u32]| {
        for room in 0..=ROOM + 1 - tokens.len() {
            let mut was = [tokens, &[u32::MAX; ROOM + 1][..room]].concat();
            let mut now = was.clone();
            let n = draft_as_it_was(session, &mut was, tokens.len());
            assert_eq!((session.draft(&mut now, tokens.len()), show(&now)), (n, show(&was)), "room for {room} after {}", show(tokens));
            windows += 1;
            written += n.saturating_sub(tokens.len());
            full += (room > 0 && n == now.len()) as usize;
        }
    };
    for round in 0..300 * setting("GRAMMAR_FUZZ", 1) {
        let tags = [None, None, Some(Tags::Qwen4), Some(Tags::Muse)][round % 4];
        let mut session = SpecGrammarSession::new(&grammar(&mut rng, tags), index(), &[END]);
        for _ in 0..8 {
            let tokens = window(&mut rng, &session);
            check(&mut session, &tokens);
            let taken = rng.below(session.check_chain(&tokens) + 1);
            assert!(session.commit(&tokens[..taken]));
        }
    }
    // A text that is longer than what is looked at ends there, in the middle of what would be a longer token.
    let spaces = Grammar::json_schema(&format!(r#"{{"const": "{}"}}"#, " ".repeat(300)), &GrammarOptions::canonical()).unwrap();
    let mut session = SpecGrammarSession::new(&Arc::new(spaces), index(), &[END]);
    check(&mut session, &[]);
    let mut drafts = [0; ROOM];
    let n = session.fast_forward(&mut drafts, 0);
    assert_eq!(drafts[..n].iter().map(|t| index().bytes(*t).len()).collect::<Vec<_>>(), [1, 128, 96, 31]);
    println!("{written} drafts were written in {windows} windows, of which {full} had no room for more");
    assert!(windows > 5000 && written > 5000 && full > 1000, "{windows} {written} {full}");
}

/// The masks have a terminator only where the text is complete, whatever bytes it has, and `commit` takes it only
/// there. The drafts did not know that where its bytes were certain. No request has such a terminator:
/// [`AnswerRules::new`] does not take one.
#[test]
fn a_terminator_with_bytes_may_come_where_the_masks_have_it() {
    let index = Arc::new(VocabMaskIndex::new(&[b"nu".to_vec(), b"ll".to_vec(), b"l".to_vec()]));
    let grammar = Arc::new(Grammar::json_schema(r#"{"type": "null"}"#, &GrammarOptions::canonical()).unwrap());
    let mut session = SpecGrammarSession::new(&grammar, &index, &[1]);
    for (tokens, may_come, masks) in
        [([0, 1, 1], 1, [0b001, 0b100, 0, 0]), ([0, 2, 1], 2, [0b001, 0b100, 0b100, 0]), ([0, 2, 2], 3, [0b001, 0b100, 0b100, 0b010])]
    {
        let mut made = [0; 4];
        session.masks(&tokens, &mut made);
        assert_eq!((session.allowed(&tokens), made), (may_come, masks), "{tokens:?}");
    }
}

/// 3 KB under which 4,913 alternatives are alive, of 5,000 that a schema may have: three groups of 17 kinds of object
/// multiply. None of them says anything about the one member that has to be there, so all of them go through its long
/// name. Returns the text up to its value as well.
fn hard(kinds: usize) -> (String, String) {
    let name: String = "a_rather_long_name_of_a_member_".chars().cycle().take(250).collect();
    let kind = |group: &str, i: usize| format!(r#"{{"properties": {{"{group}_{i}": {{"type": "null"}}}}}}"#);
    let group = |group: &str| format!(r#"{{"anyOf": [{}]}}"#, (0..kinds).map(|i| kind(group, i)).collect::<Vec<_>>().join(", "));
    let groups = ["first", "second", "third"].map(group).join(", ");
    let schema = format!(r#"{{"type": "object", "properties": {{"{name}": {{"type": "string"}}}}, "required": ["{name}"], "allOf": [{groups}]}}"#);
    (schema, format!("{{\"{name}\": \""))
}

/// The time that half of so many did not take.
fn median(times: usize, mut f: impl FnMut()) -> Duration {
    let time = |_| {
        let start = Instant::now();
        f();
        start.elapsed()
    };
    let mut times: Vec<Duration> = (0..times).map(time).collect();
    times.sort();
    times[times.len() / 2]
}

/// In every step the engine asks at least three times for each stream that is held to a schema, on the thread that all
/// streams share: whether the tokens that were sampled may come, whether the next drafts may, and what is certain
/// behind these. A release build on one fast core of the machine says `[MEASURED-CPU]`:
///
/// | | as it was | now |
/// |---|---|---|
/// | may three tokens come | 0.48 ms | 26 µs |
/// | two drafts of what is certain | 0.65 ms | 149 µs |
/// | the three questions of a step | 1.61 ms | 0.2 ms |
///
/// As it was, they took 9.2 ms, 9.4 ms and 27.8 ms while every letter of the certain text asked each of the 4,913
/// combinations of kinds for its names: these are put together once now, which also took a quarter off the drafts.
///
/// The test compares the two ways, so neither a busy machine nor a build without optimisations decides it.
#[test]
fn a_check_takes_no_longer_than_its_tokens() {
    let (schema, text) = hard(17);
    assert!(Grammar::json_schema(&hard(18).0, &GrammarOptions::canonical()).is_err(), "18 kinds are more than a schema may have");
    let grammar = Arc::new(Grammar::json_schema(&schema, &GrammarOptions::canonical()).unwrap());
    let vocab = bpe::vocabulary(20_000);
    let (index, tokens) = (Arc::new(VocabMaskIndex::new(&vocab)), bpe::Tokenizer::new(&vocab).encode(text.as_bytes()));
    let mut session = SpecGrammarSession::new(&grammar, &index, &[END]);

    // Where the object opens, all alternatives are looked at for the tokens too.
    let sampled = &tokens[..3];
    let check_was = median(5, || assert_eq!(by_drafts(black_box(sampled), |drafts, len| draft_as_it_was(&mut session, drafts, len)), 3));
    let check = median(101, || assert_eq!(session.allowed(black_box(sampled)), 3));
    // Room for two drafts behind them, as at K = 2 if the model has none.
    let mut drafts = [sampled, &[0; 2]].concat();
    let certain_was = median(5, || assert_eq!(draft_as_it_was(&mut session, black_box(&mut drafts), 3), 5));
    assert_eq!(drafts, tokens[..5]);
    drafts[3..].fill(0);
    let certain = median(101, || assert_eq!(session.draft(black_box(&mut drafts), 3), 5));
    assert_eq!(drafts, tokens[..5]);

    println!("[MEASURED-CPU] a schema of {} bytes: may three tokens come {check:?}, as it was {check_was:?};", schema.len());
    println!("two drafts of what is certain {certain:?}, as it was {certain_was:?};");
    println!("the three questions of a step {:?}, as it was {:?}", 2 * check + certain, 2 * check_was + certain_was);
    assert!(5 * check < check_was, "{check:?}, as it was {check_was:?}");
    assert!(2 * certain < certain_was, "{certain:?}, as it was {certain_was:?}");
}

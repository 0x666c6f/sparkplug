//! Whole answers: reasoning, a text under a grammar and calls of tools, with control tokens between
//! them. What is right is said a second time here, by cutting an answer at its marks and judging
//! every part by itself.
#[path = "common/bpe.rs"]
mod bpe;
mod common;

use bpe::Tokenizer;
use common::*;
use sparkplug_core::sampler::sample_candidates;
use sparkplug_grammar::*;
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

const END: u32 = 2;
const CALL: u32 = 9;
const ARGS: u32 = 32;
const THINK: u32 = 34;
const THOUGHT: u32 = 35;
/// A control token that divides nothing.
const OTHER: u32 = 4;
const MARKS: [u32; 6] = [END, CALL, ARGS, THINK, THOUGHT, OTHER];
/// As they are written here.
const WRITTEN: [&str; 6] = ["[END]", "[CALL]", "[ARGS]", "[THINK]", "[/THINK]", "[OTHER]"];

fn marks() -> Marks {
    Marks { ends: vec![END], think: Some((THINK, THOUGHT)), call: Some((CALL, ARGS)) }
}

fn vocabulary() -> &'static (Arc<VocabMaskIndex>, Tokenizer) {
    static VOCABULARY: OnceLock<(Arc<VocabMaskIndex>, Tokenizer)> = OnceLock::new();
    VOCABULARY.get_or_init(|| {
        let vocab = bpe::vocabulary(4000);
        (Arc::new(VocabMaskIndex::new(&vocab)), Tokenizer::new(&vocab))
    })
}

fn index() -> &'static Arc<VocabMaskIndex> {
    &vocabulary().0
}

fn text(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| index().bytes(*t)).copied().collect()
}

/// Cuts a text into tokens, each any of those that fit.
fn tokens(rng: &mut Rng, mut text: &[u8]) -> Vec<u32> {
    let mut out = vec![];
    while !text.is_empty() {
        let fits = |t: &u32| !index().bytes(*t).is_empty() && text.starts_with(index().bytes(*t));
        let fitting: Vec<u32> = (0..index().tokens() as u32).filter(fits).collect();
        out.push(*rng.pick(&fitting));
        text = &text[index().bytes(out[out.len() - 1]).len()..];
    }
    out
}

/// The tokens of an answer with its marks, and between these the longest tokens that fit.
fn encode(mut answer: &str) -> Vec<u32> {
    let mut out = vec![];
    while !answer.is_empty() {
        if let Some(mark) = WRITTEN.iter().position(|mark| answer.starts_with(mark)) {
            out.push(MARKS[mark]);
            answer = &answer[WRITTEN[mark].len()..];
        } else {
            let end = WRITTEN.iter().filter_map(|mark| answer.find(mark)).min().unwrap_or(answer.len());
            out.extend(vocabulary().1.encode(&answer.as_bytes()[..end]));
            answer = &answer[end..];
        }
    }
    out
}

fn show(tokens: &[u32]) -> String {
    let show = |t: &u32| match MARKS.iter().position(|mark| mark == t) {
        Some(mark) => WRITTEN[mark].to_string(),
        None if index().bytes(*t).is_empty() => format!("[{t}]"),
        None => index().bytes(*t).escape_ascii().to_string(),
    };
    tokens.iter().map(show).collect::<Vec<_>>().join("|")
}

#[derive(Clone)]
struct Json {
    schema: String,
    grammar: Arc<Grammar>,
    /// Some that it lets through.
    texts: Vec<Vec<u8>>,
}

impl fmt::Debug for Json {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.schema)
    }
}

/// What a request asks for.
struct Request {
    text: Option<Json>,
    tools: Vec<(&'static str, Option<Json>)>,
    calls: usize,
    rules: Arc<AnswerRules>,
}

impl fmt::Debug for Request {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "text {:?}, {} calls of {:?}", self.text, self.calls, self.tools)
    }
}

/// Schemas with short texts, so that an answer comes to its end.
const SCHEMAS: [&str; 7] = [
    r#"{"type": "object", "properties": {}, "additionalProperties": false}"#,
    r#"{"type": "object", "properties": {"city": {"type": "string", "maxLength": 3}}, "required": ["city"], "additionalProperties": false}"#,
    r#"{"type": "object", "properties": {"kind": {"const": "get"}, "n": {"type": "integer"}}, "required": ["kind"], "additionalProperties": false}"#,
    r#"{"enum": [1, 12, "a", null]}"#,
    r#"{"type": "integer", "minimum": 0, "maximum": 20}"#,
    r#"{"type": "array", "items": {"type": "boolean"}, "maxItems": 3}"#,
    r#"{"type": "string", "maxLength": 4}"#,
];
/// Names of tools that begin alike.
const NAMES: [&str; 9] = ["get", "get_weather", "get_weather_v2", "getter", "set", "s", "now", "name", "Weather"];

impl Request {
    fn new(text: Option<Json>, tools: Vec<(&'static str, Option<Json>)>, calls: usize) -> Request {
        let rules = AnswerRules::new(index(), marks()).calls(calls);
        let rules = match &text {
            Some(json) => rules.text(json.grammar.clone()),
            None => rules,
        };
        let rules = tools.iter().fold(rules, |rules, (name, json)| rules.tool(name, json.as_ref().map(|j| j.grammar.clone())));
        Request { text, tools, calls, rules: Arc::new(rules) }
    }

    fn any(rng: &mut Rng) -> Request {
        let text = rng.one_in(2).then(|| json(rng));
        let mut names = NAMES;
        rng.shuffle(&mut names);
        let tools = names[..rng.below(5)].iter().map(|name| (*name, (!rng.one_in(3)).then(|| json(rng)))).collect();
        Request::new(text, tools, *rng.pick(&[0, 1, 2, 3, usize::MAX]))
    }

    /// Any place where an answer can begin.
    fn start(&self, rng: &mut Rng) -> AnswerStart<'static> {
        let can_call = !self.tools.is_empty() && self.calls > 0;
        match rng.below(6) {
            0 => AnswerStart::Reasoning,
            1 if can_call => AnswerStart::Name,
            2 if can_call => AnswerStart::Arguments(rng.pick(&self.tools).0),
            _ => AnswerStart::Text,
        }
    }

    /// Whether some tokens are a whole answer.
    fn is_right(&self, start: AnswerStart, tokens: &[u32]) -> bool {
        let Some((&END, tokens)) = tokens.split_last() else { return false };
        if tokens.iter().any(|t| *t == END || *t as usize >= index().tokens()) {
            return false;
        }
        let most = if self.tools.is_empty() { 0 } else { self.calls };
        let mut parts = tokens.split(|t| *t == CALL).peekable();
        let first = parts.next().unwrap();
        let (mut calls, judged) = match start {
            AnswerStart::Name => (1, self.call(first)),
            AnswerStart::Arguments(name) => (1, self.arguments(name.as_bytes(), first)),
            _ => (0, self.opening(start == AnswerStart::Reasoning, first, parts.peek().is_some())),
        };
        let Some(mut is_free) = judged else { return false };
        for part in parts {
            if calls == most {
                // Where every token may come so may this one, and nobody reads on.
                return is_free;
            }
            calls += 1;
            is_free = match self.call(part) {
                Some(is_free) => is_free,
                None => return false,
            };
        }
        true
    }

    /// Whether every token may come in this part, or `None` if it is not right.
    fn opening(&self, thinks: bool, part: &[u32], calls: bool) -> Option<bool> {
        let Some(json) = &self.text else { return Some(true) };
        let part = match part {
            [THINK, thoughts @ ..] if !thinks => Some(thoughts),
            _ => thinks.then_some(part),
        }
        .map_or(Some(part), |thoughts| thoughts.iter().position(|t| *t == THOUGHT).map(|end| &thoughts[end + 1..]));
        match part {
            None | Some([]) => calls.then_some(false),
            Some(part) => (!calls && is_json(json, part)).then_some(false),
        }
    }

    fn call(&self, part: &[u32]) -> Option<bool> {
        let name = part.iter().position(|t| *t == ARGS)?;
        let is_text = part[..name].iter().all(|t| !index().bytes(*t).is_empty());
        self.arguments(&text(&part[..name]), &part[name + 1..]).filter(|_| is_text)
    }

    fn arguments(&self, name: &[u8], part: &[u32]) -> Option<bool> {
        match &self.tools.iter().find(|(tool, _)| tool.as_bytes() == name)?.1 {
            Some(json) => is_json(json, part).then_some(false),
            None => Some(true),
        }
    }

    /// An answer as a model may write it, and which is right.
    fn compose(&self, rng: &mut Rng, start: AnswerStart) -> Vec<u32> {
        let anything = |rng: &mut Rng| (0..rng.below(5)).map(|_| *rng.pick(&[OTHER, 1500, 1600, 3000, 20, 1123, 1034])).collect::<Vec<_>>();
        let json = |rng: &mut Rng, json: &Json| {
            let text = rng.pick(&json.texts);
            tokens(rng, text)
        };
        let arguments = |rng: &mut Rng, name: &str| match &self.tools.iter().find(|t| t.0 == name).unwrap().1 {
            Some(arguments) => json(rng, arguments),
            None => anything(rng),
        };
        let call = |rng: &mut Rng| {
            let name = rng.pick(&self.tools).0;
            [tokens(rng, name.as_bytes()), vec![ARGS], arguments(rng, name)].concat()
        };
        let most = if self.tools.is_empty() { 0 } else { self.calls };
        let mut calls = rng.below(4).min(most);
        let mut answer = match start {
            AnswerStart::Name => call(rng),
            AnswerStart::Arguments(name) => arguments(rng, name),
            _ => {
                let mut answer = vec![];
                if start == AnswerStart::Reasoning {
                    answer.append(&mut anything(rng));
                    answer.push(THOUGHT);
                } else if rng.one_in(2) {
                    answer.push(THINK);
                    answer.append(&mut anything(rng));
                    answer.push(THOUGHT);
                }
                match &self.text {
                    None => answer.append(&mut anything(rng)),
                    Some(text) if calls == 0 => answer.append(&mut json(rng, text)),
                    // Reasoning may also end with the call.
                    Some(_) if answer.last() == Some(&THOUGHT) && rng.one_in(3) => drop(answer.pop()),
                    Some(_) => {}
                }
                answer
            }
        };
        if matches!(start, AnswerStart::Name | AnswerStart::Arguments(_)) {
            calls = calls.saturating_sub(1);
        }
        for _ in 0..calls {
            answer.push(CALL);
            answer.append(&mut call(rng));
        }
        answer.push(END);
        answer
    }
}

fn is_json(json: &Json, part: &[u32]) -> bool {
    part.iter().all(|t| !index().bytes(*t).is_empty()) && takes(&json.grammar, &text(part))
}

fn json(rng: &mut Rng) -> Json {
    loop {
        let schema = if rng.one_in(3) { document(rng).to_string() } else { rng.pick(&SCHEMAS).to_string() };
        let options = if rng.one_in(3) { GrammarOptions::complete() } else { GrammarOptions::canonical() };
        let Ok(grammar) = Grammar::json_schema(&schema, &GrammarOptions { max_depth: 5, ..options }) else { continue };
        let grammar = Arc::new(grammar);
        if !grammar.is_free_of_dead_ends() {
            continue;
        }
        let texts: Vec<Vec<u8>> = (0..5).filter_map(|_| written(rng, &grammar)).collect();
        if !texts.is_empty() {
            return Json { schema, grammar, texts };
        }
    }
}

/// Any text that a grammar lets through, if there is a short one that is easy to find.
fn written(rng: &mut Rng, grammar: &Arc<Grammar>) -> Option<Vec<u8>> {
    let (mut state, mut text) = (GrammarState::new(grammar), vec![]);
    while text.len() < 80 {
        let here = state.checkpoint();
        let mut can_follow = |b: &u8| {
            let taken = state.advance(&[*b]);
            state.rollback(&here);
            taken
        };
        let bytes: Vec<u8> = (0..=255).filter(&mut can_follow).collect();
        if state.can_end() && (rng.one_in(2) || text.len() > 20 || bytes.is_empty()) {
            return Some(text);
        }
        let ending: Vec<u8> = bytes.iter().filter(|b| b"\"}]".contains(b)).copied().collect();
        let next = if ending.is_empty() || rng.one_in(6) { *rng.pick(&bytes) } else { *rng.pick(&ending) };
        assert!(state.advance(&[next]));
        text.push(next);
    }
    None
}

/// Any token that can come, and rather one that goes on with the answer than one that makes it long.
fn next(rng: &mut Rng, mask: &[u64]) -> u32 {
    let marks: Vec<u32> = MARKS.into_iter().filter(|t| mask_has(mask, *t)).collect();
    if !marks.is_empty() && rng.one_in(3) {
        return *rng.pick(&marks);
    }
    let all: Vec<u32> = mask_tokens(mask).collect();
    let ending: Vec<u32> = all.iter().filter(|t| matches!(index().bytes(**t).last(), Some(b'"' | b'}' | b']'))).copied().collect();
    let anything = ending.is_empty() || rng.one_in(4);
    *rng.pick(if anything { &all } else { &ending })
}

/// Places on the way of random answers to random requests.
fn places(rng: &mut Rng, answers: usize, mut visit: impl FnMut(&mut Rng, &Request, AnswerStart, &mut AnswerSession, &[u32])) -> usize {
    let mut ended = 0;
    let mut mask = vec![0; index().words()];
    for _ in 0..answers * setting("GRAMMAR_FUZZ", 1) {
        let request = Request::any(rng);
        let start = request.start(rng);
        let mut answer = request.rules.begin(start).unwrap();
        let mut so_far = vec![];
        while !answer.is_ended() && so_far.len() < 60 {
            visit(rng, &request, start, &mut answer, &so_far);
            answer.mask(&mut mask);
            let token = next(rng, &mask);
            assert!(answer.commit(&[token]), "{} after {}", show(&[token]), show(&so_far));
            so_far.push(token);
        }
        if answer.is_ended() {
            assert!(request.is_right(start, &so_far), "{} for {request:?}", show(&so_far));
            ended += 1;
        }
    }
    ended
}

#[test]
fn an_answer_is_right_if_every_part_of_it_is() {
    let mut rng = seed(61);
    let (mut right, mut wrong, mut unread) = (0, 0, 0);
    for _ in 0..2000 * setting("GRAMMAR_FUZZ", 1) {
        let request = Request::any(&mut rng);
        let start = request.start(&mut rng);
        let composed = request.compose(&mut rng, start);
        assert!(request.is_right(start, &composed), "{} for {request:?}", show(&composed));
        for changes in [0, 1, 1, 1, 1, 2, 3] {
            let mut tokens = composed.clone();
            for _ in 0..changes {
                let (at, to) = (rng.below(tokens.len()), rng.below(tokens.len()));
                match rng.below(5) {
                    0 if tokens.len() > 1 => drop(tokens.remove(at)),
                    1 => tokens.insert(at, *rng.pick(&MARKS)),
                    2 => tokens.insert(at, rng.below(index().tokens() + 1) as u32),
                    3 => tokens.swap(at, to),
                    _ => tokens.insert(to, tokens[at]),
                }
            }
            let mut answer = request.rules.begin(start).unwrap();
            let taken = tokens.iter().take_while(|t| answer.commit(&[**t])).count();
            let is_right = request.is_right(start, &tokens);
            assert_eq!(taken == tokens.len() && answer.is_ended(), is_right, "{} ({taken} taken) for {start:?} of {request:?}", show(&tokens));
            // All at once or one by one is the same.
            let mut at_once = request.rules.begin(start).unwrap();
            assert_eq!(at_once.check_chain(&tokens), taken);
            assert_eq!(at_once.commit(&tokens), taken == tokens.len());
            *(if is_right { &mut right } else { &mut wrong }) += 1;
            unread += (is_right && tokens.iter().filter(|t| **t == CALL).count() > request.calls) as usize;
        }
    }
    println!("{right} answers were right and {wrong} wrong; {unread} had a call too many that nobody reads");
    assert!(right > 4000 && wrong > 6000 && unread > 25, "{right} {wrong} {unread}");
}

#[test]
fn a_mask_has_the_tokens_that_can_come_and_no_other() {
    let mut rng = seed(62);
    let mut mask = vec![0; index().words()];
    let mut seen = 0;
    let ended = places(&mut rng, 400, |rng, request, _, answer, so_far| {
        let allowed = answer.mask(&mut mask);
        let of = || format!("after {} for {request:?}", show(so_far));
        assert!(!allowed.is_dead_end(), "{}", of());
        assert_eq!(allowed.tokens, mask_tokens(&mask).count(), "{}", of());
        assert_eq!(allowed.end, mask_has(&mask, END), "{}", of());
        assert!(mask_tokens(&mask).all(|t| (t as usize) < index().tokens()), "{}", of());
        // All of the tokens now and then, and otherwise the marks, some that are in the mask and some
        // others.
        let mut tokens = if rng.one_in(20) { (0..index().tokens() as u32 + 2).collect() } else { MARKS.to_vec() };
        let can: Vec<u32> = mask_tokens(&mask).collect();
        (0..20).for_each(|_| tokens.extend([*rng.pick(&can), rng.below(index().tokens()) as u32]));
        for token in tokens {
            let is_in = (token as usize) < index().tokens() && mask_has(&mask, token);
            assert_eq!(answer.fork().commit(&[token]), is_in, "{} {}", show(&[token]), of());
        }
        seen += 1;
    });
    println!("{seen} places, {ended} of 400 answers came to an end");
    assert!(seen > 5000 && ended > 300, "{seen} places, {ended} of 400 answers came to an end");
}

#[test]
fn the_rows_of_a_window_are_what_a_decoder_sees_that_goes_there() {
    let mut rng = seed(63);
    let words = index().words();
    let mut step = StepMasks::new(index(), 2, 6);
    let (mut there, mut not_there) = (0, 0);
    places(&mut rng, 300, |rng, request, _, answer, so_far| {
        // Drafts of which most can come.
        let mut here = answer.fork();
        let mut mask = vec![0; words];
        let drafts: Vec<u32> = (0..rng.below(6))
            .map(|_| {
                let allowed = here.mask(&mut mask);
                let token = if rng.one_in(8) || allowed.is_dead_end() { rng.below(index().tokens()) as u32 } else { next(rng, &mask) };
                let _ = here.commit(&[token]);
                token
            })
            .collect();
        // One after the other.
        let mut rows = vec![];
        let mut here = Some(answer.fork());
        for row in 0..=drafts.len() {
            if row > 0 {
                here = here.and_then(|mut here| here.commit(&[drafts[row - 1]]).then_some(here));
            }
            let mut mask = vec![0; words];
            rows.push(here.as_mut().map(|here| (here.mask(&mut mask), mask, here.is_ended())));
        }
        let of = || format!("{} after {} for {request:?}", show(&drafts), show(so_far));

        let mut masks = vec![u64::MAX; (drafts.len() + 1) * words];
        let n = answer.mask_chain(&drafts, &mut masks);
        assert_eq!(n + 1, rows.iter().take_while(|r| r.is_some()).count(), "{}", of());
        assert_eq!(answer.check_chain(&drafts), n, "{}", of());
        // The same made ahead, or late.
        let stream = rng.below(2);
        let budget = *rng.pick(&[Duration::ZERO, Duration::from_secs(3600)]);
        step.prepare([StepWindow { stream, session: answer, drafts: &drafts }], budget);
        let late = step.late();
        for (row, expected) in rows.iter().enumerate() {
            let mask = &masks[row * words..][..words];
            assert_eq!(mask, expected.as_ref().map_or(&vec![0; words], |(_, mask, _)| mask), "row {row}, {}", of());
            let expected = expected.as_ref().filter(|(.., is_ended)| !is_ended).map(|(allowed, mask, _)| (&mask[..], *allowed));
            assert_eq!(step.row(stream, answer, &drafts[..row]), expected, "row {row}, {}", of());
            let mut mask = vec![7; words];
            let allowed = answer.mask_after(&drafts[..row], &mut mask);
            assert_eq!(allowed.map(|a| (&mask[..], a)), expected, "row {row}, {}", of());
            assert!(expected.is_some() || mask == vec![7; words], "a mask of no row is left as it was");
            *(if expected.is_some() { &mut there } else { &mut not_there }) += 1;
        }
        assert_eq!(step.late() - late, if budget.is_zero() { rows.len() as u64 } else { 0 });
    });
    println!("{there} rows with a mask, {not_there} without");
    assert!(there > 12_000 && not_there > 2000, "{there} rows with a mask, {not_there} without");
}

#[test]
fn drafts_are_written_where_only_one_text_can_come() {
    let mut rng = seed(64);
    let words = index().words();
    let (mut certain, mut control, mut stops) = (0, 0, 0);
    places(&mut rng, 500, |rng, request, _, answer, so_far| {
        let mut mask = vec![0; words];
        answer.mask(&mut mask);
        // Behind the tokens that are there, or behind a draft.
        let mut drafts = [u32::MAX; 12];
        let len = rng.below(2);
        drafts[0] = if len > 0 { next(rng, &mask) } else { drafts[0] };
        let n = answer.fast_forward(&mut drafts, len);
        let of = || format!("{} drafts for {} after {} for {request:?}", n, show(&drafts[..n]), show(so_far));
        assert!(drafts[n..].iter().all(|t| *t == u32::MAX) && n >= len, "{}", of());
        let mut here = answer.fork();
        assert!(here.commit(&drafts[..len]));
        for i in len..=n {
            here.mask(&mut mask);
            let can: Vec<u32> = mask_tokens(&mask).collect();
            // What the drafts say from here on, up to the next mark.
            let is_text = |t: &&u32| !index().bytes(**t).is_empty();
            let rest = text(&drafts[i..n].iter().take_while(is_text).copied().collect::<Vec<_>>());
            if i == n {
                // The end of the room or of the answer, or a choice: two texts, or a text and a mark.
                let agree = |a: &[u8], b: &[u8]| !a.is_empty() && !b.is_empty() && (a.starts_with(b) || b.starts_with(a));
                let choice = can.iter().any(|t| !agree(index().bytes(can[0]), index().bytes(*t)) && *t != can[0]);
                assert!(n == drafts.len() || here.is_ended() || choice, "{}", of());
                stops += (n < drafts.len()) as usize;
            } else if rest.is_empty() {
                assert_eq!(can, [drafts[i]], "{}", of());
                control += 1;
            } else {
                // Every token that can come says the same, as far as it goes.
                let says_so = |t: &u32| rest.starts_with(index().bytes(*t)) || index().bytes(*t).starts_with(&rest);
                assert!(can.contains(&drafts[i]) && can.iter().all(|t| is_text(&t) && says_so(t)), "{} at {i}", of());
                certain += 1;
            }
            assert!(i == n || here.commit(&[drafts[i]]));
        }
    });
    println!("{certain} drafts of text and {control} of marks were certain, {stops} times there was a choice");
    assert!(certain > 5000 && control > 900 && stops > 6000, "{certain} {control} {stops}");
}

const PLACE: &str = r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}"#;

fn of(schema: &str) -> Option<Json> {
    let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
    Some(Json { schema: schema.into(), grammar, texts: vec![] })
}

/// Checks that a request lets the answers in `right` through, and each of those in `wrong` to the end
/// of its first part and no further.
#[track_caller]
fn check(request: &Request, start: AnswerStart, right: &[&str], wrong: &[(&str, &str)]) {
    for answer in right {
        let tokens = encode(answer);
        let mut session = request.rules.begin(start).unwrap();
        assert_eq!((session.check_chain(&tokens), tokens.len()), (tokens.len(), tokens.len()), "{answer}");
        assert!(session.commit(&tokens) && session.is_ended() && request.is_right(start, &tokens), "{answer}");
    }
    for (good, bad) in wrong {
        let tokens = [encode(good), encode(bad)].concat();
        assert_eq!(request.rules.begin(start).unwrap().check_chain(&tokens), encode(good).len(), "{good} and then {bad}");
    }
}

#[test]
fn an_answer_under_a_format_is_json_or_a_call() {
    let request = Request::new(of(PLACE), vec![("get_weather", of(PLACE)), ("get", None)], 1);
    check(
        &request,
        AnswerStart::Text,
        &[
            r#"{"city": "Oslo"}[END]"#,
            r#"[THINK]Which one? {"city": "Rome"} or[OTHER][THINK] Oslo.[/THINK]{"city": "Oslo"}[END]"#,
            r#"[THINK][/THINK]{"city": ""}[END]"#,
            r#"[CALL]get_weather[ARGS]{"city": "Oslo"}[END]"#,
            r#"[THINK]Let me see.[/THINK][CALL]get[ARGS]no JSON[END]"#,
            // Models forget to close their reasoning, and a call ends it as well.
            r#"[THINK]Let me see.[CALL]get[ARGS][END]"#,
        ],
        &[
            ("", "Oslo"),
            ("", "[END]"),
            ("", "[/THINK]"),
            ("", "[ARGS]"),
            ("", "[OTHER]"),
            (r#"{"city": "Oslo"#, "[END]"),
            (r#"{"city": "Oslo"#, "[THINK]"),
            (r#"{"city": "Oslo"#, "[CALL]"),
            (r#"{"city": "Oslo"}"#, "[CALL]"),
            (r#"{"city": "Oslo"}"#, "."),
            (r#"{"city": "Oslo"}[END]"#, "[END]"),
            ("[THINK]It is Oslo.", "[END]"),
            ("[THINK]It is Oslo.[/THINK]", "[END]"),
            ("[THINK]It is Oslo.[/THINK]", "It"),
            ("[THINK]It is Oslo.[/THINK]", "[THINK]"),
            ("[CALL]", "set"),
            ("[CALL]", "[ARGS]"),
            ("[CALL]", "[END]"),
            ("[CALL]get_", "[ARGS]"),
            ("[CALL]get_weather", "{"),
            ("[CALL]get_weather[ARGS]", "[END]"),
            (r#"[CALL]get_weather[ARGS]{""#, "place"),
            (r#"[CALL]get_weather[ARGS]{"city": "Oslo"}"#, "[CALL]"),
        ],
    );
    // What the prompt has already written.
    check(
        &request,
        AnswerStart::Reasoning,
        &[r#"Oslo.[/THINK]{"city": "Oslo"}[END]"#, "Hm.[CALL]get[ARGS]{}[END]"],
        &[("Oslo.", "[END]"), ("[/THINK]", "[THINK]")],
    );
    check(&request, AnswerStart::Name, &["get[ARGS]{}[END]"], &[("", "{"), ("", "[CALL]"), ("", "[THINK]")]);
    let (weather, get) = (AnswerStart::Arguments("get_weather"), AnswerStart::Arguments("get"));
    check(&request, weather, &[r#"{"city": "Oslo"}[END]"#], &[("", "[THINK]"), ("", "[END]"), (r#"{"city": "Oslo"}"#, "[CALL]")]);
    check(&request, get, &["[THINK]{}[END]", "[END]", "[CALL]get[ARGS]and what nobody reads[CALL][END]"], &[]);
}

#[test]
fn an_answer_of_any_text_is_held_where_it_calls_a_strict_tool() {
    let request = Request::new(None, vec![("get_weather", of(PLACE)), ("get", None)], 2);
    check(
        &request,
        AnswerStart::Text,
        &[
            "[END]",
            "It is {Oslo[/THINK].[OTHER][ARGS][END]",
            "[THINK]Oslo.[/THINK]It is Oslo.[THINK]Is it?[END]",
            r#"I will look.[CALL]get_weather[ARGS]{"city": "Oslo"}[END]"#,
            r#"[CALL]get_weather[ARGS]{"city": "Oslo"}[CALL]get[ARGS]Oslo[END]"#,
            // Behind the calls that are read.
            r#"[CALL]get_weather[ARGS]{"city": "Oslo"}[CALL]get[ARGS]Oslo[CALL]put[THINK]anything[END]"#,
        ],
        &[
            ("[CALL]", "put"),
            ("I will look.[CALL]get_weather[ARGS]", "Oslo"),
            (r#"[CALL]get[ARGS]Oslo[CALL]get_weather[ARGS]{"city": "Oslo"}"#, "[CALL]"),
            (r#"[CALL]get_weather[ARGS]{"city": "Oslo"}"#, "[THINK]"),
        ],
    );
    // With neither tools nor a format there is nothing to hold.
    let request = Request::new(None, vec![], usize::MAX);
    check(&request, AnswerStart::Text, &["[END]", "[CALL]anything[ARGS]{[CALL][THINK][END]"], &[("[END]", "[END]")]);
}

#[test]
fn a_call_names_one_of_the_tools() {
    let names = ["get", "get_weather", "get_weather_v2", "set", "s", "now", "élan"];
    let request = Request::new(None, names.iter().map(|name| (*name, None)).collect(), 1);
    let mut mask = vec![0; index().words()];
    let mut seen = 0;
    for name in names.map(str::as_bytes) {
        // However the beginning is cut into tokens.
        for len in 0..=name.len() {
            let mut answer = request.rules.begin(AnswerStart::Name).unwrap();
            assert!(answer.commit(&tokens(&mut Rng(len as u64), &name[..len])));
            let allowed = answer.mask(&mut mask);
            let goes_on = |t: &u32| {
                let token = index().bytes(*t);
                let longer = [&name[..len], token].concat();
                if *t == ARGS {
                    names.iter().any(|n| n.as_bytes() == longer)
                } else {
                    !token.is_empty() && names.iter().any(|n| n.as_bytes().starts_with(&longer))
                }
            };
            let expected: Vec<u32> = (0..index().tokens() as u32).filter(goes_on).collect();
            assert_eq!(mask_tokens(&mask).collect::<Vec<_>>(), expected, "after {}", name[..len].escape_ascii());
            assert_eq!(allowed, Allowed { tokens: expected.len(), end: false });
            seen += expected.len();
        }
    }
    assert!(seen > 60, "{seen} tokens");
}

#[test]
fn tokens_with_the_same_bytes_are_as_good_as_each_other() {
    // As many tokens as a word has bits, and no unused bits at the end.
    let words = ["", "", "", "g", "e", "t", "ge", "ge", "get", "get", "geta", " get", "", "et", "e"];
    let vocab: Vec<Vec<u8>> = (0..64).map(|i| words.get(i).map_or(vec![], |w| w.as_bytes().to_vec())).collect();
    let small = Arc::new(VocabMaskIndex::new(&vocab));
    let marks = Marks { ends: vec![0], think: None, call: Some((1, 2)) };
    let rules = Arc::new(AnswerRules::new(&small, marks).tool("get", None));
    let mut mask = [0];
    let mut answer = rules.begin(AnswerStart::Text).unwrap();
    assert_eq!((answer.mask(&mut mask), mask[0]), (Allowed { tokens: 64, end: true }, u64::MAX));
    for (before, can) in [(&[1][..], &[3, 6, 7, 8, 9][..]), (&[1, 3], &[4, 13, 14]), (&[1, 7], &[5]), (&[1, 9], &[2])] {
        let mut answer = answer.fork();
        assert!(answer.commit(before));
        answer.mask(&mut mask);
        assert!(mask_tokens(&mask).eq(can.iter().copied()), "{:?} after {before:?}", mask_tokens(&mask).collect::<Vec<_>>());
    }
}

#[test]
fn nothing_is_certain_where_an_answer_cannot_go_on() {
    // An object that needs more room for its first member than there is.
    let list = |n: usize, of: &dyn Fn(usize) -> String| (0..n).map(of).collect::<Vec<_>>().join(", ");
    let inner = |i: usize| list(30, &|j| format!(r#"{{"type": "object", "properties": {{"p{i}": {{"const": {j}}}}}}}"#));
    let outer = |i: usize| format!(r#"{{"type": "object", "properties": {{"v": {{"anyOf": [{}]}}, "t": {{"const": {i}}}}}, "required": ["t"]}}"#, inner(i));
    let large = list(3200, &|i| format!(r#""n{i}": {{}}"#));
    let schema = format!(r#"{{"anyOf": [{}, {{"type": "array", "items": {{"properties": {{{large}}}}}}}]}}"#, list(30, &outer));
    let format = of(&schema);
    assert!(!format.as_ref().unwrap().grammar.is_free_of_dead_ends());
    let request = Request::new(format, vec![], 0);
    let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
    assert!(answer.commit(&encode(r#"{"v": "#)));
    assert!(answer.mask(&mut vec![0; index().words()]).is_dead_end());
    assert_eq!(answer.fast_forward(&mut [0; 4], 0), 0);
}

#[test]
fn a_call_is_certain_as_soon_as_the_tool_is() {
    let now = of(r#"{"properties": {}, "additionalProperties": false, "type": "object"}"#);
    let request = |tools, calls| Request::new(of(PLACE), tools, calls);
    let certain = |request: &Request, before: &str| {
        let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
        assert!(answer.commit(&encode(before)), "{before}");
        let mut drafts = [0; 40];
        let n = answer.fast_forward(&mut drafts, 0);
        assert!(answer.fork().commit(&drafts[..n]));
        show(&drafts[..n]).replace('|', "").replace("\\\"", "\"")
    };
    let one = request(vec![("get_weather", of(PLACE))], 1);
    assert_eq!(certain(&one, ""), "", "it may think or call");
    assert_eq!(certain(&one, "[CALL]"), r#"get_weather[ARGS]{"city": ""#);
    assert_eq!(certain(&one, r#"[CALL]get_weather[ARGS]{"city": "Oslo""#), "}[END]");
    assert_eq!(certain(&one, "[THINK]"), "");

    let two = request(vec![("get_weather", of(PLACE)), ("get_time", now.clone()), ("get", None)], 2);
    assert_eq!(certain(&two, "[CALL]"), "get", "and then a choice of three");
    assert_eq!(certain(&two, "[CALL]get"), "");
    assert_eq!(certain(&two, "[CALL]get_"), "");
    assert_eq!(certain(&two, "[CALL]get_t"), "ime[ARGS]{}", "and then another call or the end");
    assert_eq!(certain(&two, "[CALL]get_time[ARGS]{}[CALL]get_t"), "ime[ARGS]{}[END]");
    assert_eq!(certain(&two, "[CALL]get[ARGS]"), "", "any arguments");

    // Without tools the JSON is all there is, as soon as there is no more reasoning.
    let none = request(vec![], 1);
    assert_eq!(certain(&none, ""), "");
    assert_eq!(certain(&none, "[THINK][/THINK]"), r#"{"city": ""#);
    let rules = Arc::new(AnswerRules::new(index(), Marks { ends: vec![END], ..Marks::default() }).text(now.unwrap().grammar));
    let mut drafts = [0; 4];
    assert_eq!(rules.begin(AnswerStart::Text).unwrap().fast_forward(&mut drafts, 0), 2);
    assert_eq!(show(&drafts[..2]), "{}|[END]");
    // An answer that may end in two ways has no certain end.
    let rules = AnswerRules::new(index(), Marks { ends: vec![END, OTHER], ..Marks::default() }).text(of(r#"{"const": 1}"#).unwrap().grammar);
    assert_eq!(Arc::new(rules).begin(AnswerStart::Text).unwrap().fast_forward(&mut drafts, 0), 1);
}

#[test]
fn an_answer_goes_on_with_what_the_prompt_has_of_it() {
    let request = Request::new(of(PLACE), vec![("get", None)], 1);
    let begin = |start| request.rules.begin(start).unwrap();
    let mut mask = vec![0; index().words()];

    let mut answer = begin(AnswerStart::Text);
    assert!(!answer.resume("Oslo") && !answer.resume(r#"{"city":"#.replace(':', "!").as_str()));
    answer.mask(&mut mask);
    assert!(mask_has(&mask, THINK) && mask_has(&mask, CALL), "it has not begun");
    assert!(answer.resume("") && answer.fork().commit(&[THINK]));

    // It has begun: neither reasoning nor a call can come any more.
    assert!(answer.resume(r#"{"city": "Os"#));
    assert!(!answer.fork().commit(&[THINK]) && !answer.fork().commit(&[CALL]));
    assert!(answer.commit(&encode(r#"lo"}[END]"#)) && answer.is_ended());
    let mut answer = begin(AnswerStart::Text);
    assert!(answer.resume(r#"{"city": "Oslo"}"#));
    assert_eq!(answer.mask(&mut mask), Allowed { tokens: 1, end: true });

    // What was made ahead is of another place.
    let mut answer = begin(AnswerStart::Text);
    let mut step = StepMasks::new(index(), 1, 1);
    assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &[] }], Duration::from_secs(3600)));
    assert!(answer.resume(r#"{"city": ""#));
    let (row, _) = step.row(0, &mut answer, &[]).unwrap();
    assert!(!mask_has(row, THINK));

    // The same after a commit, and for a fork, which may stay where the session was.
    for tokens in [&[THINK][..], &[OTHER, THOUGHT], &encode(r#"{"city": "a"#), &encode("b")] {
        let mut answer = begin(AnswerStart::Text);
        assert!(tokens[0] != OTHER || answer.commit(&[THINK]));
        assert!(index().bytes(tokens[0]) != b"b" || answer.resume(r#"{"city": "a"#));
        assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &[] }], Duration::from_secs(3600)));
        let mut fork = answer.fork();
        assert!(fork.commit(tokens));
        let late = step.late();
        assert!(step.row(0, &mut answer, &[]).is_some() && step.late() == late, "nothing has happened to it");
        fork.mask(&mut mask);
        let (row, _) = step.row(0, &mut fork, &[]).unwrap();
        assert!(row == mask && step.late() == late + 1, "after {}", show(tokens));
        assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &[] }], Duration::from_secs(3600)));
        assert!(answer.commit(tokens));
        let (row, _) = step.row(0, &mut answer, &[]).unwrap();
        assert!(row == mask && step.late() == late + 2, "after {}", show(tokens));
    }

    // Any text goes on with any text, reasoning too, and the beginning of a text is none of a call.
    let free = Request::new(None, vec![("get", None)], 1);
    assert!(free.rules.begin(AnswerStart::Text).unwrap().resume("Oslo is"));
    let mut answer = begin(AnswerStart::Reasoning);
    assert!(answer.resume("Oslo is") && answer.commit(&encode(r#"cold.[/THINK]{"city": "Oslo"}[END]"#)) && answer.is_ended());
    for start in [AnswerStart::Name, AnswerStart::Arguments("get")] {
        assert!(!begin(start).resume("Oslo") && begin(start).resume(""));
    }
}

#[test]
fn a_session_can_be_written_to_a_log() {
    // As part of a request, say: with the way it has come, and without the vocabulary.
    let request = Request::new(of(PLACE), vec![("get", of(PLACE))], 1);
    let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
    assert!(answer.commit(&encode(r#"{"city": "Os"#)));
    let written = format!("{answer:?}");
    assert!(written.contains(&format!("VocabMaskIndex {{ tokens: {}, .. }}", index().tokens())), "{written}");
    assert!(written.len() < 10_000, "{} bytes", written.len());
}

#[test]
fn a_commit_takes_all_or_nothing_and_a_fork_goes_its_own_way() {
    let request = Request::new(of(PLACE), vec![("get", of(PLACE))], 1);
    let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
    let (mut before, mut after) = (vec![0; index().words()], vec![0; index().words()]);
    // What comes, and what is wrong there at its last token.
    for (tokens, wrong) in [
        ("[THINK]", r#"{"city": "Oslo"}[CALL]"#),
        ("Hm.[/THINK]", "Hm.[/THINK][THINK]"),
        ("[CALL]ge", "[CALL]get[ARGS][ARGS]"),
        ("t[ARGS]{", "t[ARGS]{}"),
        (r#""city": "#, r#""city": "Oslo"}[CALL]"#),
        (r#""Oslo"}"#, r#""Oslo"}[END][END]"#),
    ] {
        answer.mask(&mut before);
        let wrong = encode(wrong);
        assert_eq!(answer.check_chain(&wrong), wrong.len() - 1, "{}", show(&wrong));
        assert!(!answer.commit(&wrong), "{}", show(&wrong));
        answer.mask(&mut after);
        assert!(before == after, "a commit that is refused changes nothing");
        let mut fork = answer.fork();
        assert!(fork.commit(&encode(tokens)));
        answer.mask(&mut after);
        assert!(before == after, "and neither does what a fork does");
        assert!(answer.commit(&encode(tokens)));
    }
    assert!(answer.commit(&[]) && !answer.is_ended() && answer.commit(&[END]) && answer.is_ended());
    assert!(!answer.commit(&[END]) && answer.commit(&[]));
    assert_eq!(answer.mask(&mut after), Allowed { tokens: 0, end: false });
    assert!(answer.mask_after(&[], &mut after).is_none());
}

#[test]
fn an_answer_that_cannot_begin_is_refused() {
    let begin = |rules: AnswerRules, start: AnswerStart| Arc::new(rules).begin(start).is_some();
    let rules = |marks: Marks| AnswerRules::new(index(), marks);
    let calls = [AnswerStart::Name, AnswerStart::Arguments("get")];
    for start in calls {
        assert!(begin(rules(marks()).tool("get", None), start));
        assert!(!begin(rules(marks()), start), "no tools");
        assert!(!begin(rules(marks()).tool("get", None).calls(0), start), "no calls");
        assert!(!begin(rules(Marks { call: None, ..marks() }).tool("get", None), start), "no marks");
        assert!(begin(rules(marks()), AnswerStart::Text));
    }
    assert!(!begin(rules(marks()).tool("get", None), AnswerStart::Arguments("set")), "no such tool");
    for bad in [1300, index().tokens() as u32] {
        let refused = std::panic::catch_unwind(|| rules(Marks { ends: vec![END, bad], ..marks() }));
        assert!(refused.is_err(), "{bad} is not a control token");
    }
}

/// A model that says one thing or another, by what it has said before, and which likes to come to an
/// end.
fn logits(before: &[u32]) -> Vec<f32> {
    static LIKES: OnceLock<Vec<f32>> = OnceLock::new();
    let likes = LIKES.get_or_init(|| {
        let like = |t: u32| match index().bytes(t) {
            [] if MARKS.contains(&t) => 9.0,
            [.., b'"' | b'}' | b']'] => 6.0,
            bytes if bytes.iter().any(|b| b"[{ \t\n\r".contains(b)) => -4.0,
            _ => 0.0,
        };
        (0..index().tokens() as u32).map(like).collect()
    });
    let mut rng = Rng(before.iter().fold(1, |h, t| Rng(h ^ *t as u64).next()));
    likes.iter().map(|like| like + (rng.next() >> 40) as f32 * (12.0 / (1u32 << 24) as f32)).collect()
}

#[test]
fn an_engine_writes_the_same_answer_with_and_without_drafts() {
    let mut rng = seed(65);
    let (mut ended, mut written, mut steps) = (0, 0, 0);
    for _ in 0..150 * setting("GRAMMAR_FUZZ", 1) {
        let request = Request::any(&mut rng);
        let start = request.start(&mut rng);
        let seed = rng.next();
        let sample = |mask: &[u64], text: &[u32]| {
            let logits = logits(text);
            let of: Vec<(u32, f32)> = mask_tokens(mask).map(|t| (t, logits[t as usize])).collect();
            sample_candidates(&of, 0.8, 0, 0.95, 0.0, seed, text.len() as u64).token
        };

        // One token per step.
        let mut answer = request.rules.begin(start).unwrap();
        let mut truth: Vec<u32> = vec![];
        let mut mask = vec![0; index().words()];
        while !answer.is_ended() && truth.len() < 50 {
            answer.mask(&mut mask);
            let token = sample(&mask, &truth);
            assert!(answer.commit(&[token]));
            truth.push(token);
        }
        assert!(!answer.is_ended() || request.is_right(start, &truth), "{} for {request:?}", show(&truth));
        ended += answer.is_ended() as usize;

        // Windows of up to eight rows: drafts of the model, of which some are wrong, up to the first
        // that cannot come, and then what is certain.
        let rows = 1 + rng.below(8);
        let mut step = StepMasks::new(index(), 1, rows);
        let mut answer = request.rules.begin(start).unwrap();
        let mut text: Vec<u32> = vec![];
        while text.len() < truth.len() {
            let mut drafts = vec![0; rows - 1];
            let guessed = rng.below(rows);
            for (i, draft) in drafts[..guessed].iter_mut().enumerate() {
                *draft = truth.get(text.len() + i).copied().filter(|_| !rng.one_in(6)).unwrap_or(rng.below(index().tokens()) as u32);
            }
            let can_come = answer.check_chain(&drafts[..guessed]);
            let n = answer.fast_forward(&mut drafts, can_come);
            drafts.truncate(n);
            let budget = *rng.pick(&[Duration::ZERO, Duration::from_secs(3600)]);
            step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &drafts }], budget);
            let at = text.len();
            for row in 0..=drafts.len() {
                let Some((mask, _)) = step.row(0, &mut answer, &drafts[..row]) else { break };
                let token = sample(mask, &text);
                text.push(token);
                if text.len() == truth.len() || drafts.get(row) != Some(&token) {
                    break;
                }
            }
            assert!(answer.commit(&text[at..]));
            steps += 1;
        }
        assert_eq!(text, truth, "for {request:?}");
        written += text.len();
    }
    println!("{ended} of 150 answers ended, {written} tokens in {steps} steps");
    assert!(ended > 100 && written > steps * 3 / 2, "{ended} of 150 answers ended, {written} tokens in {steps} steps");
}

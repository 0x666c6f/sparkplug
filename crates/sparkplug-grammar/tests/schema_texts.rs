//! Schemas as text, from a client that nobody knows: none makes the compiler panic or takes it long, each
//! gets a grammar or a reason that holds, and the grammar is of one mind with an independent judge.
//!
//! `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
mod common;
#[path = "common/hostile.rs"]
mod hostile;

use common::*;
use hostile::*;
use sparkplug_grammar::*;
use std::sync::Arc;
use std::time::Duration;

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn rng(seed: u64) -> Rng {
    Rng(seed + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

fn spelled(rng: &mut Rng, doc: &Doc) -> String {
    let mut text = vec![];
    write(rng, doc, &mut text);
    String::from_utf8(text).expect("UTF-8")
}

/// What a schema of a few hundred bytes may take, in a build for tests and on a machine with other work.
const MOST: Duration = Duration::from_secs(5);

fn compiled(text: &str, options: &GrammarOptions) -> Result<Grammar, SchemaError> {
    let before = processor_time();
    let grammar = Grammar::json_schema(text, options);
    let took = processor_time() - before;
    assert!(took < MOST, "{took:?} for {} bytes: {text}", text.len());
    if let Err(e) = &grammar {
        assert!(!e.to_string().is_empty());
    }
    grammar
}

/// Every form of number and order and space that the options have a word for.
fn some_options(rng: &mut Rng) -> GrammarOptions {
    GrammarOptions {
        whitespace: *rng.pick(&[Whitespace::Any, Whitespace::AtMost(0), Whitespace::AtMost(2), Whitespace::Compact, Whitespace::Spaced]),
        order: *rng.pick(&[MemberOrder::Any, MemberOrder::Declared]),
        numbers: *rng.pick(&[NumberForm::Json, NumberForm::Plain]),
        escapes: *rng.pick(&[Escapes::Any, Escapes::Needed]),
        undeclared: *rng.pick(&[Undeclared::Allowed, Undeclared::Forbidden]),
        max_depth: *rng.pick(&[0, 1, 2, 5, DEFAULT_MAX_DEPTH, u16::MAX]),
    }
}

/// The one text of a value that the narrow forms leave, with the members in the order they have.
fn plain(doc: &Doc) -> Option<String> {
    let mut out = String::new();
    write_plain(doc, &mut out)?;
    Some(out)
}

fn write_plain(doc: &Doc, out: &mut String) -> Option<()> {
    let list = |items: &mut dyn Iterator<Item = (Option<&str>, &Doc)>, out: &mut String| {
        for (i, (name, item)) in items.enumerate() {
            out.push_str(if i > 0 { ", " } else { "" });
            if let Some(name) = name {
                write_plain(&Doc::String(name.into()), out)?;
                out.push_str(": ");
            }
            write_plain(item, out)?;
        }
        Some(())
    };
    match doc {
        Doc::Null => out.push_str("null"),
        Doc::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Doc::Number(n) => {
            let (negative, digits, power) = parts(n);
            let point = digits.len() as i64 + power;
            // Nobody writes a number with hundreds of zeros.
            if power.abs() > 60 {
                return None;
            }
            out.push_str(if negative { "-" } else { "" });
            match () {
                _ if digits.is_empty() => out.push('0'),
                _ if power >= 0 => *out += &format!("{digits}{}", "0".repeat(power as usize)),
                _ if point > 0 => *out += &format!("{}.{}", &digits[..point as usize], &digits[point as usize..]),
                _ => *out += &format!("0.{}{digits}", "0".repeat(-point as usize)),
            }
        }
        Doc::String(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if c < ' ' => *out += &format!("\\u{:04x}", c as u32),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Doc::Array(items) => {
            out.push('[');
            list(&mut items.iter().map(|item| (None, item)), out)?;
            out.push(']');
        }
        Doc::Object(members) => {
            out.push('{');
            list(&mut members.iter().map(|(name, member)| (Some(name.as_str()), member)), out)?;
            out.push('}');
        }
    }
    Some(())
}

/// What there is to say about one schema.
struct Tally {
    compiled: usize,
    refused: usize,
    accepted: usize,
    rejected: usize,
    plain: usize,
}

fn judge(rng: &mut Rng, doc: &Doc, bad: bool, tally: &mut Tally) {
    let text = spelled(rng, doc);
    let narrow = GrammarOptions { undeclared: Undeclared::Allowed, order: MemberOrder::Any, ..GrammarOptions::canonical() };
    let other = some_options(rng);
    // Whatever the options are, no schema takes the compiler down.
    let _ = compiled(&text, &other).map(|g| GrammarState::new(&Arc::new(g)).advance(b"{"));
    let grammars = [GrammarOptions::complete(), narrow].map(|options| compiled(&text, &options).map(Arc::new));
    if bad && grammars[0].is_err() {
        tally.refused += 1;
        return;
    }
    // One that was spoiled may be a schema all the same, with a word that this judge does not know.
    if bad {
        tally.compiled += 1;
        return;
    }
    if let Err(e) = &grammars[0] {
        match &e.reason {
            Reason::Unsatisfiable => {
                for _ in 0..40 {
                    let value = sample(rng, doc, doc, 6);
                    let good = conforms(doc, doc, &value, 0) == Some(true) && is_finite_throughout(&value) && value.depth() < 100;
                    assert!(!good, "{value:?} conforms to what is refused as unsatisfiable: {text}");
                }
            }
            Reason::Circular => assert!(text.contains("ref") || text.contains("\\u"), "no reference: {text}"),
            Reason::TooComplex => {}
            // A number may be beyond what a schema can have.
            _ => panic!("{e}: {text}"),
        }
        tally.refused += 1;
        return;
    }
    tally.compiled += 1;
    let grammars = grammars.map(|g| g.map(|g| GrammarState::new(&g)));
    for round in 0..16 {
        let mut value = sample(rng, doc, doc, 6);
        for _ in 0..round % 3 {
            mutate(rng, &mut value);
        }
        let Some(good) = conforms(doc, doc, &value, 0) else { continue };
        let good = good && is_finite_throughout(&value) && value.names_are_unique();
        let of_value = spelled(rng, &value);
        assert_eq!(accepts(grammars[0].as_ref().unwrap(), of_value.as_bytes()), good, "{of_value}\nfor {text}");
        if good {
            tally.accepted += 1;
            // What conforms may be written in the one narrow form as well.
            if let Some(one) = plain(&value) {
                let narrow = grammars[1].as_ref().unwrap_or_else(|e| panic!("{e}, and {one} conforms to {text}"));
                assert!(accepts(narrow, one.as_bytes()), "{one}\nin the narrow form, for {text}");
                tally.plain += 1;
            }
        } else {
            tally.rejected += 1;
            if let (Some(one), Ok(narrow)) = (plain(&value), &grammars[1]) {
                assert!(!accepts(narrow, one.as_bytes()), "{one}\nin the narrow form, for {text}");
            }
        }
    }
}

#[test]
fn a_schema_as_text_is_refused_for_a_reason_or_held_exactly() {
    let mut maker = Maker::new(rng(71), 6);
    let mut tally = Tally { compiled: 0, refused: 0, accepted: 0, rejected: 0, plain: 0 };
    for _ in 0..2500 * setting("GRAMMAR_FUZZ", 1) {
        let doc = maker.document();
        let mut rng = Rng(maker.rng.next());
        judge(&mut rng, &doc, maker.bad, &mut tally);
    }
    let Tally { compiled, refused, accepted, rejected, plain } = tally;
    println!("{compiled} schemas compiled, {refused} refused; {accepted} texts accepted, {rejected} not; {plain} in the narrow form");
    assert!(compiled > 1000 && refused > 200 && accepted > 4000 && rejected > 4000 && plain > 3000, "too few of something");
}

/// Tokens that say something under this schema, and some that no vocabulary has: any bytes, long runs of one of them,
/// and texts that are longer than every value.
fn odd_vocabulary(rng: &mut Rng, doc: &Doc) -> Vec<Vec<u8>> {
    let mut vocab: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
    for i in 0..10 {
        let value = sample(rng, doc, doc, 5);
        let text = plain(&value).filter(|_| i % 2 == 0).unwrap_or_else(|| spelled(rng, &value)).into_bytes();
        vocab.extend(cut(rng, &text).into_iter().map(<[u8]>::to_vec));
        let from = rng.below(text.len());
        vocab.push(text[from..text.len().min(from + 1 + rng.below(60))].to_vec());
        vocab.push([&text[from..], text.as_slice()].concat());
    }
    for _ in 0..40 {
        let len = 1 + rng.below(6);
        vocab.push((0..len).map(|_| if rng.one_in(3) { rng.next() as u8 } else { *rng.pick(b"\"\\{}[],: u0e-.tfn1\x80\xc3") }).collect());
        let n = 1 + rng.below(300);
        vocab.push([*rng.pick(b"\"\\{}[], 0a\n")].repeat(n));
    }
    vocab.push(vec![]);
    // The index says that it takes none that are longer.
    vocab.retain(|t| t.len() < 1 << 16);
    rng.shuffle(&mut vocab);
    vocab
}

#[test]
fn a_mask_under_a_schema_as_text_has_the_tokens_that_can_follow_and_no_others() {
    let mut maker = Maker::new(rng(72), 0);
    let (mut masks, mut tokens, mut ends) = (0, 0, 0);
    for _ in 0..400 * setting("GRAMMAR_FUZZ", 1) {
        let doc = maker.document();
        let rng = &mut Rng(maker.rng.next());
        let (text, options) = (spelled(rng, &doc), some_options(rng));
        let Ok(grammar) = compiled(&text, &options) else { continue };
        let mut state = GrammarState::new(&Arc::new(grammar));
        let vocab = odd_vocabulary(rng, &doc);
        let index = VocabMaskIndex::new(&vocab);
        let mut mask = vec![0; index.words()];
        let mut written = vec![];
        for _ in 0..12 {
            let allowed = index.mask(&mut state, &mut mask);
            let here = state.checkpoint();
            let mut following = vec![];
            for (id, token) in vocab.iter().enumerate() {
                let follows = !token.is_empty() && state.advance(token);
                state.rollback(&here);
                let what = || format!("{:?} after {:?}\nfor {text}\n{options:?}", token.escape_ascii().to_string(), written.escape_ascii().to_string());
                assert_eq!(mask_has(&mask, id as u32), follows, "{}", what());
                if follows {
                    following.push(id);
                }
            }
            assert_eq!(allowed, Allowed { tokens: following.len(), end: state.can_end() });
            (masks, tokens, ends) = (masks + 1, tokens + following.len(), ends + allowed.end as usize);
            if following.is_empty() {
                break;
            }
            // Rather one that is more than white space.
            let telling: Vec<usize> = following.iter().copied().filter(|t| !vocab[*t].trim_ascii().is_empty()).collect();
            let next = *rng.pick(if telling.is_empty() { &following } else { &telling });
            assert!(state.advance(&vocab[next]));
            written.extend(&vocab[next]);
        }
    }
    println!("{masks} masks with {tokens} tokens, {ends} where the text may end");
    assert!(masks > 1000 && tokens > 20_000 && ends > 100, "too few of something");
}

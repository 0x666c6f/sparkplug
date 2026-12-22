//! How long a mask takes, by where the text is.
//!
//! `cargo run --release --offline -p sparkplug-grammar --example mask_latency [tokens | tekken.json]`
//!
//! It writes documents token by token under a grammar and times the mask at every token, the masks
//! of a window with seven drafts, and those of a tree of drafts. Without a file it uses a made-up
//! vocabulary of 131,072 tokens (see `tests/common/bpe.rs`). It uses one thread of the CPU and
//! nothing else.
//!
//! With cold caches a mask waits for the memory, and there CPU and GPU meet. How busy the memory was
//! shows in the time to write 64 MB, which is printed with the others.
#[path = "../tests/common/bpe.rs"]
mod bpe;
mod common;
#[path = "../tests/common/counting.rs"]
mod counting;
#[path = "../tests/common/documents.rs"]
mod documents;
#[path = "../tests/common/rng.rs"]
mod rng;

use bpe::Tokenizer;
use common::*;
use counting::{measured, Counting};
use documents::*;
use rng::Rng;
use sparkplug_grammar::*;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Of a window: the last token and seven drafts, the most that the engine has.
const ROWS: usize = 8;
/// Drafts for the same place in a tree at most: with them a window of so many levels has 64 rows.
const WIDTH: usize = 9;

struct Case {
    name: &'static str,
    grammar: Grammar,
    compiled_in: f64,
    documents: Vec<String>,
}

fn case(name: &'static str, options: &GrammarOptions, schema: Option<&str>, documents: &[&str]) -> Case {
    let compile = || match schema {
        Some(schema) => Grammar::json_schema(schema, options).unwrap_or_else(|e| panic!("{name}: {e}")),
        None => Grammar::json_object(options),
    };
    timed(name, compile, documents)
}

fn timed(name: &'static str, compile: impl Fn() -> Grammar, documents: &[&str]) -> Case {
    let mut times: Vec<f64> = (0..21)
        .map(|_| {
            let start = Instant::now();
            black_box(compile());
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    Case { name, grammar: compile(), compiled_in: times[times.len() / 2], documents: documents.iter().map(|d| d.to_string()).collect() }
}

fn cases() -> Vec<Case> {
    let canonical = GrammarOptions::canonical();
    let codes: Vec<String> = (0..1000).map(|n| format!("{}-{:04}", ["alpha", "beta", "gamma", "delta"][n % 4], n * 7)).collect();
    let code = format!(r#"{{"code": "{}", "note": null}}"#, codes[700]);
    let codes = format!(
        r#"{{"properties": {{"code": {{"enum": {codes:?}}}, "note": {{"type": ["string", "null"]}}}}, "required": ["code", "note"], "type": "object"}}"#
    );
    vec![
        case("json_object", &canonical, None, &[WEATHER, SEARCH, REPORT]),
        case("json_object, any whitespace", &GrammarOptions::complete(), None, &[WEATHER, SEARCH, REPORT]),
        case("tool: weather", &canonical, Some(WEATHER_TOOL), &[WEATHER]),
        case("tool: search", &canonical, Some(SEARCH_TOOL), &[SEARCH]),
        case("schema: report", &canonical, Some(REPORT_SCHEMA), &[REPORT]),
        case("enum of 1,000", &canonical, Some(&codes), &[&code]),
        case("union of 150 types", &canonical, Some(&union(150)), &[NESTED]),
        tagged("search between Qwen4's tags", Tags::Qwen4, SEARCH_QWEN4),
        tagged("search between Muse's tags", Tags::Muse, SEARCH_MUSE),
    ]
}

/// The arguments of a call as they stand between the tags of a chat format.
fn tagged(name: &'static str, tags: Tags, document: &str) -> Case {
    let compile = || Grammar::tagged_arguments(SEARCH_TOOL, &GrammarOptions::canonical(), tags).unwrap();
    timed(name, compile, &[document])
}

/// What was measured at one kind of place.
#[derive(Default)]
struct Found {
    warm: Vec<f64>,
    cold: Vec<f64>,
    allowed: Vec<usize>,
}

/// The drafts of a window, each with others that may stand in its place: tokens and parents of the
/// rows. `masks` are those of the window.
fn tree(drafts: &[u32], masks: &[u64], words: usize, rng: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    let (mut tokens, mut parents, mut parent) = (vec![0], vec![0], 0);
    for (draft, mask) in drafts.iter().zip(masks.chunks(words)) {
        let allowed: Vec<u32> = mask_tokens(mask).collect();
        let first = tokens.len();
        tokens.push(*draft);
        for _ in 1..WIDTH {
            let other = allowed[rng.below(allowed.len())];
            if !tokens[first..].contains(&other) {
                tokens.push(other);
            }
        }
        parents.resize(tokens.len(), parent);
        parent = first as u32;
    }
    (tokens, parents)
}

fn main() {
    let vocab = vocabulary(131_072);
    let quotes = vocab.iter().filter(|t| t.contains(&b'"')).count();
    let mean = vocab.iter().map(Vec::len).sum::<usize>() as f64 / vocab.iter().filter(|t| !t.is_empty()).count() as f64;
    println!("{} tokens, {quotes} with a quote, {mean:.1} bytes on average; load of the machine {}", vocab.len(), load());

    let start = Instant::now();
    let (index, made) = measured(|| Arc::new(VocabMaskIndex::new(&vocab)));
    println!("index: {:.0} ms, {:.1} MB", start.elapsed().as_secs_f64() * 1e3, made.held as f64 / 1e6);
    let tokenizer = Tokenizer::new(&vocab);
    let mut mask = vec![0u64; index.words()];
    let mut others = others();
    let mut rng = Rng(1);

    println!("\n| grammar | place | states | p50 µs | p99 µs | max µs | cold p50 µs | cold p99 µs | tokens allowed, median |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut all: (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    let (mut windows, mut checks, mut trees, mut forks, mut returns) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut cold_windows, mut writes) = (vec![], vec![]);
    let mut window = vec![0u64; MAX_ROWS * index.words()];
    let mut rows = 0;
    let (mut allocations, mut masks) = (0, 0);
    let mut lines = vec![];
    for case in cases() {
        let grammar = Arc::new(case.grammar);
        let mut found: BTreeMap<&str, Found> = BTreeMap::new();
        let (mut forced, mut bytes, mut advance, mut steps) = (0, 0, 0.0, 0);
        for text in &case.documents {
            let text = text.as_bytes();
            // As the tokenizer cuts it, and at random.
            let mut cuts = vec![tokenizer.encode(text)];
            for _ in 0..3 {
                let (mut at, mut tokens) = (0, vec![]);
                while at < text.len() {
                    let piece = &text[at..text.len().min(at + 1 + rng.below(5))];
                    let first = tokenizer.encode(piece)[0];
                    tokens.push(first);
                    at += vocab[first as usize].len();
                }
                cuts.push(tokens);
            }
            for (i, tokens) in cuts.iter().enumerate() {
                let (mut state, mut other) = (GrammarState::new(&grammar), GrammarState::new(&grammar));
                let mut session = SpecGrammarSession::new(&grammar, &index, &[]);
                let mut at = 0;
                for (n, token) in tokens.iter().enumerate() {
                    let mut allowed = index.mask(&mut state, &mut mask);
                    assert!(
                        mask_has(&mask, *token),
                        "{:?} after {:?}",
                        vocab[*token as usize].escape_ascii().to_string(),
                        text[..at].escape_ascii().to_string()
                    );
                    let (warm, counted) = measured(|| time(|| allowed = index.mask(black_box(&mut state), black_box(&mut mask))));
                    allocations += counted.allocations;
                    masks += 56;
                    let place = if grammar.tags().is_some() { place_in_call(&text[..at]) } else { place(&text[..at]) };
                    let entry = found.entry(place).or_default();
                    entry.warm.push(warm);
                    entry.allowed.push(allowed.tokens);
                    if rng.one_in(if i == 0 { 4 } else { 12 }) {
                        writes.push(disturb(&mut others));
                        let start = Instant::now();
                        index.mask(&mut state, &mut mask);
                        entry.cold.push(start.elapsed().as_secs_f64() * 1e6);
                        if let Some(drafts) = tokens.get(n..n + ROWS - 1) {
                            writes.push(disturb(&mut others));
                            let start = Instant::now();
                            session.mask_chain(drafts, &mut window[..ROWS * index.words()]);
                            cold_windows.push(start.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    if let Some(drafts) = tokens.get(n..n + ROWS - 1) {
                        let window = &mut window[..ROWS * index.words()];
                        checks.push(time(|| assert_eq!(session.check_chain(drafts), ROWS - 1)));
                        windows.push(time(|| assert_eq!(session.mask_chain(drafts, black_box(window)), ROWS - 1)));
                    }
                    if let Some(drafts) = tokens.get(n..n + ROWS - 1).filter(|_| rng.one_in(8)) {
                        let (tree, parents) = tree(drafts, &window, index.words(), &mut rng);
                        let window = &mut window[..tree.len() * index.words()];
                        trees.push(time(|| assert_eq!(session.mask_tree(&tree, &parents, black_box(window)).count_ones() as usize, tree.len())));
                        rows += tree.len();
                    }
                    assert!(session.commit(&[*token]));
                    let bytes = index.bytes(*token);
                    forks.push(1e3 * time(|| state.fork_into(black_box(&mut other))));
                    returns.push(
                        1e3 * time(|| {
                            let before = state.checkpoint();
                            assert!(state.advance(black_box(bytes)));
                            state.rollback(&before);
                        }),
                    );
                    assert!(state.advance(bytes));
                    state.commit();
                    at += bytes.len();
                }
                assert!(state.end(), "the document ends");
                let start = GrammarState::new(&grammar);
                advance += 1e3
                    * time(|| {
                        start.fork_into(&mut state);
                        for token in tokens {
                            assert!(state.advance(index.bytes(*token)));
                            state.commit();
                        }
                    });
                steps += tokens.len();
            }
            // How much of the text the grammar writes by itself.
            let mut state = GrammarState::new(&grammar);
            let mut at = 0;
            while at < text.len() {
                let mut ahead = [0; 256];
                let n = state.forced(&mut ahead);
                forced += n;
                let next = (at + n + 1).min(text.len());
                assert!(state.advance(&text[at..next]));
                at = next;
            }
            bytes += text.len();
        }
        for (place, Found { mut warm, mut cold, mut allowed }) in found {
            warm.sort_by(f64::total_cmp);
            cold.sort_by(f64::total_cmp);
            allowed.sort_unstable();
            let cold_at = |p| if cold.is_empty() { "–".to_string() } else { format!("{:.1}", percentile(&cold, p)) };
            println!(
                "| {} | {place} | {} | {:.2} | {:.2} | {:.2} | {} | {} | {} |",
                case.name,
                warm.len(),
                percentile(&warm, 0.5),
                percentile(&warm, 0.99),
                percentile(&warm, 1.0),
                cold_at(0.5),
                cold_at(0.99),
                allowed[allowed.len() / 2]
            );
            all.0.extend(warm);
            all.1.extend(cold);
        }
        lines.push(format!(
            "| {} | {:.0} | {:.0} | {:.0} % |",
            case.name,
            case.compiled_in * 1e6,
            advance / steps as f64,
            100.0 * forced as f64 / bytes as f64
        ));
    }
    println!("\n| | measured | p50 | p90 | p99 | max | |\n|---|---:|---:|---:|---:|---:|---|");
    for (what, times, unit) in [
        ("mask", &mut all.0, "µs"),
        ("mask, cold caches", &mut all.1, "µs"),
        ("the masks of a window of 8 rows", &mut windows, "µs"),
        ("that window, cold caches", &mut cold_windows, "µs"),
        ("which drafts of that window follow", &mut checks, "µs"),
        ("the masks of a tree", &mut trees, "µs"),
        ("checkpoint, a token, rollback", &mut returns, "ns"),
        ("fork into a state that exists", &mut forks, "ns"),
        ("64 MB written, before each cold one", &mut writes, "ms"),
    ] {
        times.sort_by(f64::total_cmp);
        let at = |p| percentile(times, p);
        println!("| {what} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {unit} |", times.len(), at(0.5), at(0.9), at(0.99), at(1.0));
    }
    println!("\n{:.1} rows in a tree on average; {allocations} allocations in {masks} masks", rows as f64 / trees.len() as f64);
    println!("\n| grammar | compile µs | advance and commit ns per token | bytes forced |\n|---|---:|---:|---:|");
    lines.iter().for_each(|l| println!("{l}"));
}

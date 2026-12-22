//! How long a mask takes, by where the text is.
//!
//! `cargo run --release --offline -p sparkplug-grammar --example mask_latency [tokens | tekken.json]`
//!
//! It writes documents token by token under a grammar and times the mask at every token. Without a
//! file it uses a made-up vocabulary of 131,072 tokens (see `tests/common/bpe.rs`). It uses one
//! thread of the CPU and nothing else.
#[path = "../tests/common/bpe.rs"]
mod bpe;
#[path = "../tests/common/counting.rs"]
mod counting;
#[path = "../tests/common/rng.rs"]
mod rng;

use bpe::Tokenizer;
use counting::{measured, Counting};
use rng::Rng;
use serde_json::Value;
use sparkplug_grammar::*;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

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

const WEATHER: &str = r#"{"location": "San Francisco, CA", "unit": "celsius"}"#;
const SEARCH: &str = r#"{"query": "wireless headphones with \"noise cancelling\"", "filters": {"category": "electronics", "price_min": 49.99, "price_max": 350, "brands": ["Sony", "Bose"]}, "sort": "price_asc", "limit": 25, "in_stock": true}"#;
const REPORT: &str = r#"{"title": "Quarterly revenue report", "sections": [{"heading": "Summary", "body": "Revenue increased by 12% compared to the previous quarter, driven by strong demand for cloud services.", "score": 0.875, "children": [{"heading": "Costs", "body": "Costs remained stable.\nMargins improved.", "score": 0.5, "children": []}]}, {"heading": "Outlook", "body": "The outlook for the next year remains positive.", "score": 1, "children": []}], "author": {"id": 1042, "email": null}, "tags": ["finance", "q3", "cloud"]}"#;

/// As text, because the order of the members in a schema is the order they are written in, and
/// `serde_json` would sort them.
const WEATHER_TOOL: &str = r#"{
    "type": "object",
    "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["location", "unit"]
}"#;
const SEARCH_TOOL: &str = r#"{
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 200},
        "filters": {
            "type": "object",
            "properties": {
                "category": {"enum": ["electronics", "books", "clothing", "garden", "toys"]},
                "price_min": {"type": "number", "minimum": 0},
                "price_max": {"type": "number", "minimum": 0, "maximum": 100000},
                "brands": {"type": "array", "items": {"type": "string"}, "maxItems": 10}
            }
        },
        "sort": {"enum": ["relevance", "price_asc", "price_desc", "rating"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        "in_stock": {"type": "boolean"}
    },
    "required": ["query"],
    "additionalProperties": false
}"#;
const REPORT_SCHEMA: &str = r##"{
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "sections": {"type": "array", "items": {"$ref": "#/$defs/section"}},
        "author": {"$ref": "#/$defs/author"},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 20}}
    },
    "required": ["title", "sections", "author", "tags"],
    "additionalProperties": false,
    "$defs": {
        "section": {
            "type": "object",
            "properties": {
                "heading": {"type": "string"},
                "body": {"type": "string"},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "children": {"type": "array", "items": {"$ref": "#/$defs/section"}}
            },
            "required": ["heading", "body", "score", "children"],
            "additionalProperties": false
        },
        "author": {
            "anyOf": [
                {"type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": ["string", "null"]}}, "required": ["id", "email"]},
                {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                {"type": "string"}
            ]
        }
    }
}"##;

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
    ]
}

/// Where a JSON text stops.
fn place(text: &[u8]) -> &'static str {
    let (mut string, mut escaped, mut name, mut last) = (false, false, false, b' ');
    let mut open = vec![];
    for b in text {
        if string {
            string = escaped || *b != b'"';
            escaped = !escaped && *b == b'\\';
        } else {
            match b {
                b'"' => (string, name) = (true, open.last() == Some(&b'{') && matches!(last, b'{' | b',')),
                b'{' | b'[' => open.push(*b),
                b'}' | b']' => drop(open.pop()),
                _ => {}
            }
        }
        if *b != b' ' {
            last = *b;
        }
    }
    match text.last() {
        _ if string && name => "in a name",
        _ if string => "in a string",
        Some(b'0'..=b'9' | b'-' | b'.') => "in a number",
        _ => "between",
    }
}

/// Like the synthetic one, a vocabulary by number: Mistral's Tekken, whose control tokens come first.
fn tekken(path: &str) -> Vec<Vec<u8>> {
    let file: Value = serde_json::from_slice(&std::fs::read(path).expect("a file")).expect("JSON");
    let config = |name: &str| file["config"][name].as_u64().expect("a number") as usize;
    let control = config("default_num_special_tokens");
    let decode = |text: &str| {
        let digit = |b: u8| b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().position(|d| *d == b).expect("base64") as u32;
        let mut bytes = vec![];
        for four in text.trim_end_matches('=').as_bytes().chunks(4) {
            let bits = four.iter().fold(0, |bits, b| bits << 6 | digit(*b)) << (6 * (4 - four.len()));
            bytes.extend(&bits.to_be_bytes()[1..four.len()]);
        }
        bytes
    };
    let regular = file["vocab"].as_array().expect("a list").iter().take(config("default_vocab_size") - control);
    vec![vec![]; control].into_iter().chain(regular.map(|t| decode(t["token_bytes"].as_str().expect("text")))).collect()
}

/// What was measured at one kind of place.
#[derive(Default)]
struct Found {
    warm: Vec<f64>,
    cold: Vec<f64>,
    allowed: Vec<usize>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// The median of a few batches, in microseconds per call.
fn time(mut call: impl FnMut()) -> f64 {
    let mut batches = [0.0; 7];
    for batch in &mut batches {
        let start = Instant::now();
        (0..8).for_each(|_| call());
        *batch = start.elapsed().as_secs_f64() * 1e6 / 8.0;
    }
    batches.sort_by(f64::total_cmp);
    batches[batches.len() / 2]
}

fn main() {
    let argument = std::env::args().nth(1);
    let vocab = match argument.as_deref() {
        Some(path) if path.ends_with(".json") => tekken(path),
        size => bpe::vocabulary(size.map_or(131_072, |n| n.parse().expect("a number of tokens or a .json file"))),
    };
    let quotes = vocab.iter().filter(|t| t.contains(&b'"')).count();
    let mean = vocab.iter().map(Vec::len).sum::<usize>() as f64 / vocab.iter().filter(|t| !t.is_empty()).count() as f64;
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!("{} tokens, {quotes} with a quote, {mean:.1} bytes on average; load of the machine {}", vocab.len(), load.split(' ').next().unwrap_or("?"));

    let start = Instant::now();
    let (index, made) = measured(|| VocabMaskIndex::new(&vocab));
    println!("index: {:.0} ms, {:.1} MB", start.elapsed().as_secs_f64() * 1e3, made.held as f64 / 1e6);
    let tokenizer = Tokenizer::new(&vocab);
    let mut mask = vec![0u64; index.words()];
    let mut others = vec![0u64; 8 << 20];
    let mut rng = Rng(1);

    println!("\n| grammar | place | states | p50 µs | p99 µs | max µs | cold p50 µs | cold p99 µs | tokens allowed, median |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut all: (Vec<f64>, Vec<f64>) = (vec![], vec![]);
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
                let mut state = GrammarState::new(&grammar);
                let mut at = 0;
                for token in tokens {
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
                    let entry = found.entry(place(&text[..at])).or_default();
                    entry.warm.push(warm);
                    entry.allowed.push(allowed.tokens);
                    // With other data in the caches, as after a step of the model.
                    if rng.one_in(if i == 0 { 4 } else { 12 }) {
                        others.iter_mut().for_each(|w| *w = w.wrapping_add(1));
                        black_box(&others);
                        let start = Instant::now();
                        index.mask(&mut state, &mut mask);
                        entry.cold.push(start.elapsed().as_secs_f64() * 1e6);
                    }
                    let start = Instant::now();
                    assert!(state.advance(index.bytes(*token)));
                    state.commit();
                    advance += start.elapsed().as_secs_f64() * 1e9;
                    steps += 1;
                    at += vocab[*token as usize].len();
                }
                assert!(state.end(), "the document ends");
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
    all.0.sort_by(f64::total_cmp);
    all.1.sort_by(f64::total_cmp);
    let of = |times: &[f64]| {
        format!(
            "p50 {:.2}, p90 {:.2}, p99 {:.2}, max {:.2} µs",
            percentile(times, 0.5),
            percentile(times, 0.9),
            percentile(times, 0.99),
            percentile(times, 1.0)
        )
    };
    println!("\nall {} states: {}", all.0.len(), of(&all.0));
    println!("cold, {} of them: {}", all.1.len(), of(&all.1));
    println!("{allocations} allocations in {masks} masks");
    println!("\n| grammar | compile µs | advance and commit ns per token | bytes forced |\n|---|---:|---:|---:|");
    lines.iter().for_each(|l| println!("{l}"));
}

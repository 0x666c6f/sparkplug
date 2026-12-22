//! How long the host takes to draw a token from a masked row of logits, by where the text is.
//!
//! `cargo run --release --offline -p sparkplug-grammar --example sampler_latency [tokens | tekken.json]`
//!
//! It writes documents token by token under a grammar. At every token it draws from a made-up row
//! of logits: token by token over the mask, as the sampler of `sparkplug-core` does by itself, and
//! from the [`Candidates`]. The two must agree. Without a file it uses a made-up vocabulary of
//! 262,144 tokens. It uses one thread of the CPU and nothing else.
//!
//! The times are those of a row that has just been read, which is where the engine has it. A row is
//! a megabyte. One that is in no cache is measured as well: the next of 64 rows, one after the other.
#[path = "../tests/common/bpe.rs"]
mod bpe;
mod common;
#[path = "../tests/common/documents.rs"]
mod documents;
#[path = "../tests/common/logits.rs"]
mod logits;
#[path = "../tests/common/rng.rs"]
mod rng;

use bpe::Tokenizer;
use common::*;
use documents::*;
use rng::Rng;
use sparkplug_core::sampler::{draw, kept_candidates, sample_candidates, Sampled};
use sparkplug_grammar::*;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

/// Temperature and `min_p`.
const SETTINGS: [(f32, f32); 4] = [(0.0, 0.0), (0.7, 0.01), (1.0, 0.005), (1.0, 0.0)];

/// Whether few tokens are left to draw from.
fn min_p_drops((temperature, min_p): (f32, f32)) -> bool {
    temperature == 0.0 || min_p > 0.0
}

/// The sampler over all tokens of the mask.
fn one_by_one(row: &[f32], mask: &[u64], (temperature, min_p): (f32, f32), position: u64) -> Sampled {
    let allowed = mask_tokens(mask).map(|t| (t, row[t as usize]));
    if temperature == 0.0 {
        let best = allowed.reduce(|best, c| if c.1 > best.1 { c } else { best }).expect("an allowed token");
        return Sampled { token: best.0, logprob: 0.0 };
    }
    draw(&kept_candidates(allowed, temperature, min_p), 0, 1.0, 42, position)
}

/// The sampler over the candidates.
fn shortcut(found: &mut Candidates, pairs: &mut Vec<(u32, f32)>, row: &[f32], mask: &[u64], (temperature, min_p): (f32, f32), position: u64) -> Sampled {
    assert!(found.find(row, mask, temperature, min_p));
    pairs.clear();
    pairs.extend(found.iter());
    sample_candidates(pairs, temperature, 0, 1.0, min_p, 42, position)
}

#[derive(Default)]
struct Found {
    before: Vec<f64>,
    after: Vec<f64>,
    find: Vec<f64>,
    cold: Vec<f64>,
    candidates: Vec<usize>,
    allowed: Vec<usize>,
}

fn main() {
    let vocab = vocabulary(262_144);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let tokenizer = Tokenizer::new(&vocab);
    println!("{} tokens; load of the machine {}", vocab.len(), load());
    let (mut mask, mut row) = (vec![0u64; index.words()], vec![0f32; index.tokens()]);
    let (mut found, mut pairs) = (Candidates::new(), vec![]);
    let mut rng = Rng(7);
    let mut far = vec![0f32; 64 * index.tokens()];
    let mut next = 0;
    let once = |call: &mut dyn FnMut() -> Sampled| {
        let start = Instant::now();
        black_box(call());
        start.elapsed().as_secs_f64() * 1e6
    };
    let median = |call: &mut dyn FnMut() -> Sampled| {
        let mut times = [0.0; 5];
        times.iter_mut().for_each(|t| *t = once(call));
        times.sort_by(f64::total_cmp);
        times[2]
    };
    println!("\n| the model is | place | T | min_p | rows | allowed | drawn from | one by one, p50 µs | candidates, p50 µs | p99 µs | of that, to find them µs | times faster | in no cache, p50 µs |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for sure in [true, false] {
        logits::fill(&mut far, &mut rng, None);
        if sure {
            far.chunks_mut(index.tokens()).for_each(|row| row[1234] = 19.0);
        }
        let mut table: BTreeMap<(&str, usize), Found> = BTreeMap::new();
        for (schema, document) in [(WEATHER_TOOL, WEATHER), (SEARCH_TOOL, SEARCH), (REPORT_SCHEMA, REPORT)] {
            let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).expect("a schema"));
            let mut state = GrammarState::new(&grammar);
            let mut at = 0;
            for (n, token) in tokenizer.encode(document.as_bytes()).iter().enumerate() {
                let allowed = index.mask(&mut state, &mut mask).tokens;
                logits::fill(&mut row, &mut rng, sure.then_some(*token));
                for (i, setting) in SETTINGS.iter().enumerate() {
                    if !min_p_drops(*setting) && n % 8 != 0 {
                        // The sampler sorts what is left, which takes long both ways.
                        continue;
                    }
                    let position = n as u64;
                    let entry = table.entry((place(&document.as_bytes()[..at]), i)).or_default();
                    let want = one_by_one(&row, &mask, *setting, position);
                    let got = shortcut(&mut found, &mut pairs, &row, &mask, *setting, position);
                    assert_eq!((want.token, want.logprob.to_bits()), (got.token, got.logprob.to_bits()));
                    entry.before.push(median(&mut || one_by_one(black_box(&row), &mask, *setting, position)));
                    entry.after.push(median(&mut || shortcut(&mut found, &mut pairs, black_box(&row), &mask, *setting, position)));
                    entry.find.push(time(|| assert!(found.find(black_box(&row), &mask, setting.0, setting.1))));
                    entry.candidates.push(found.len());
                    entry.allowed.push(allowed);
                    if min_p_drops(*setting) {
                        next = (next + 1) % 64;
                        let far = &far[next * index.tokens()..][..index.tokens()];
                        entry.cold.push(once(&mut || shortcut(&mut found, &mut pairs, far, &mask, *setting, position)));
                    }
                }
                let bytes = index.bytes(*token);
                assert!(state.advance(bytes));
                state.commit();
                at += bytes.len();
            }
        }
        for ((place, setting), mut f) in table {
            for times in [&mut f.before, &mut f.after, &mut f.find, &mut f.cold] {
                times.sort_by(f64::total_cmp);
            }
            f.candidates.sort_unstable();
            f.allowed.sort_unstable();
            let (t, min_p) = SETTINGS[setting];
            let (before, after) = (percentile(&f.before, 0.5), percentile(&f.after, 0.5));
            println!(
                "| {} | {place} | {t} | {min_p} | {} | {} | {} | {before:.1} | {after:.1} | {:.1} | {:.1} | {:.1} | {} |",
                if sure { "sure" } else { "unsure" },
                f.before.len(),
                f.allowed[f.allowed.len() / 2],
                f.candidates[f.candidates.len() / 2],
                percentile(&f.after, 0.99),
                percentile(&f.find, 0.5),
                before / after,
                if f.cold.is_empty() { "–".into() } else { format!("{:.0}", percentile(&f.cold, 0.5)) },
            );
        }
    }
}

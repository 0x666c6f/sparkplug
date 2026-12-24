//! How much longer a step takes with grammars, by when the masks are made and by the number of
//! streams.
//!
//! `cargo run --release --offline -p sparkplug-grammar --example step_latency [tokens | tekken.json]`
//!
//! A thread stands in for the device: it is busy for as long as a step takes there, and writes to
//! memory all the while, so that the host works with cold caches as it does beside a model. The
//! host makes the masks for three rows per stream (two drafts), after the step or during it. Then
//! it reads the rows of logits it needs, a megabyte each, and draws the tokens. The hard schema is
//! a union of 4,000 types, about the most that compiles. Without a file the vocabulary is a made-up
//! one of 262,144 tokens.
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
use sparkplug_core::sampler::sample_candidates;
use sparkplug_grammar::*;
use std::hint::black_box;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Drafts of a step.
const K: usize = 2;
/// Streams, and the milliseconds of a step for them with two drafts: what the engine took on the
/// device at eb5799b (docs/M2_NOTES.md: 112.8, 256 and 329 tokens per second for 1, 4 and 8 streams,
/// at 2.1 tokens per step). Sixteen streams count as two programs of eight, as they were at that commit.
const STEPS: [(usize, f64); 4] = [(1, 18.8), (4, 33.0), (8, 51.0), (16, 102.0)];
const ROUNDS: usize = 24;

/// Takes the time of a step, and says when it was done.
struct Device {
    launch: Sender<Duration>,
    done: Receiver<Instant>,
}

impl Device {
    fn new() -> Device {
        let ((launch, steps), (say, done)) = (channel::<Duration>(), channel());
        std::thread::spawn(move || {
            let mut memory = others();
            for step in steps {
                let end = Instant::now() + step;
                'step: loop {
                    for some in memory.chunks_mut(1 << 14) {
                        disturb(some);
                        if Instant::now() >= end {
                            break 'step;
                        }
                    }
                }
                if say.send(Instant::now()).is_err() {
                    return;
                }
            }
        });
        Device { launch, done }
    }
}

struct Stream {
    grammar: Arc<Grammar>,
    session: SpecGrammarSession,
    tokens: Vec<u32>,
    at: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Masks {
    None,
    After,
    During,
}

fn main() {
    let vocab = vocabulary(262_144);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let tokenizer = Tokenizer::new(&vocab);
    println!("{} tokens, load of the machine {}", vocab.len(), load());
    let compile = |schema: &str| Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).expect("a schema"));
    let usual = [(compile(WEATHER_TOOL), WEATHER), (compile(SEARCH_TOOL), SEARCH), (compile(REPORT_SCHEMA), REPORT)];
    let hard = [(compile(&union(4000)), NESTED)];
    let mut rng = Rng(3);
    let mut rows = vec![0f32; 16 * (K + 1) * index.tokens()];
    logits::fill(&mut rows, &mut rng, None);
    let mut logits = vec![0f32; index.tokens()];
    let device = Device::new();
    println!("\n| streams | schemas | step ms | masks are made | in, p50 ms | p99 ms | step longer by, p50 ms | p99 ms | late | rows read in, p50 ms | tokens drawn in, p50 ms |");
    println!("|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, schemas) in [("usual", &usual[..]), ("hard", &hard[..])] {
        for (n, step) in STEPS {
            for when in [Masks::None, Masks::After, Masks::During] {
                if when == Masks::None && name == "hard" {
                    continue;
                }
                let mut masks = StepMasks::new(&index, n, K + 1);
                let mut streams: Vec<Stream> = (0..n)
                    .map(|i| {
                        let (grammar, document) = &schemas[i % schemas.len()];
                        let mut tokens = tokenizer.encode(document.as_bytes());
                        tokens.push(2);
                        Stream { grammar: grammar.clone(), session: SpecGrammarSession::new(grammar, &index, &[2]), at: 0, tokens }
                    })
                    .collect();
                // They are at different places.
                for (i, s) in streams.iter_mut().enumerate() {
                    s.at = i * 7 % (s.tokens.len() - K - 1);
                    assert!(s.session.commit(&s.tokens[..s.at]));
                }
                let (mut making, mut longer, mut reading, mut drawing) = (vec![], vec![], vec![], vec![]);
                let (mut found, mut pairs) = (Candidates::new(), vec![]);
                for _ in 0..ROUNDS {
                    let drafts: Vec<[u32; K]> = streams
                        .iter()
                        .map(|s| {
                            let right = |i: usize| s.tokens[(s.at + i).min(s.tokens.len() - 1)];
                            [right(0), if rng.one_in(3) { 1500 } else { right(1) }]
                        })
                        .collect();
                    let mut prepare = |masks: &mut StepMasks, streams: &mut [Stream]| {
                        let start = Instant::now();
                        let windows = streams.iter_mut().zip(&drafts).enumerate();
                        masks.prepare(windows.map(|(stream, (s, drafts))| StepWindow { stream, session: &mut s.session, drafts }), Duration::from_secs(9));
                        making.push(start.elapsed().as_secs_f64() * 1e3);
                    };
                    device.launch.send(Duration::from_secs_f64(step / 1e3)).expect("a device");
                    if when == Masks::During {
                        prepare(&mut masks, &mut streams);
                    }
                    let done = device.done.recv().expect("a device");
                    if when == Masks::After {
                        prepare(&mut masks, &mut streams);
                    }
                    longer.push(done.elapsed().as_secs_f64() * 1e3);
                    let (mut read, mut drew) = (Duration::ZERO, Duration::ZERO);
                    for (i, s) in streams.iter_mut().enumerate() {
                        let from = s.at;
                        for row in 0..=K {
                            let token = s.tokens[s.at];
                            if when != Masks::None {
                                let start = Instant::now();
                                logits.copy_from_slice(&rows[(i * (K + 1) + row) * index.tokens()..][..index.tokens()]);
                                logits[token as usize] = 19.0;
                                read += start.elapsed();
                                let start = Instant::now();
                                let (mask, _) = masks.row(i, &mut s.session, &drafts[i][..row]).expect("a mask");
                                assert!(found.find(black_box(&logits), mask, 0.7, 0.01));
                                pairs.clear();
                                pairs.extend(found.iter());
                                assert_eq!(sample_candidates(&pairs, 0.7, 0, 1.0, 0.01, 1, s.at as u64).token, token);
                                drew += start.elapsed();
                            }
                            s.at += 1;
                            if s.at == s.tokens.len() || drafts[i].get(row) != Some(&token) {
                                break;
                            }
                        }
                        assert!(s.session.commit(&s.tokens[from..s.at]));
                    }
                    reading.push(read.as_secs_f64() * 1e3);
                    drawing.push(drew.as_secs_f64() * 1e3);
                    for s in streams.iter_mut().filter(|s| s.at == s.tokens.len()) {
                        (s.session, s.at) = (SpecGrammarSession::new(&s.grammar, &index, &[2]), 0);
                    }
                }
                for times in [&mut making, &mut longer, &mut reading, &mut drawing] {
                    times.sort_by(f64::total_cmp);
                }
                let of = |times: &[f64], p| if when == Masks::None { "–".into() } else { format!("{:.2}", percentile(times, p)) };
                let how = match when {
                    Masks::None => "– (no grammar)",
                    Masks::After => "after the step",
                    Masks::During => "during the step",
                };
                println!(
                    "| {n} | {name} | {step} | {how} | {} | {} | {:.2} | {:.2} | {} | {} | {} |",
                    of(&making, 0.5),
                    of(&making, 0.99),
                    percentile(&longer, 0.5),
                    percentile(&longer, 0.99),
                    masks.late(),
                    of(&reading, 0.5),
                    of(&drawing, 0.5),
                );
            }
        }
    }
}

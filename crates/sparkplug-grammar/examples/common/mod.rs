//! What the benchmarks share: vocabularies, clocks, and a way to empty the caches.
#![allow(dead_code)]

use crate::bpe;
use serde_json::Value;
use std::hint::black_box;
use std::time::Instant;

/// The vocabulary the first argument names: a `tekken.json`, or a made-up one of so many tokens.
pub fn vocabulary(tokens: usize) -> Vec<Vec<u8>> {
    match std::env::args().nth(1).as_deref() {
        Some(path) if path.ends_with(".json") => tekken(path),
        size => bpe::vocabulary(size.map_or(tokens, |n| n.parse().expect("a number of tokens or a .json file"))),
    }
}

/// Like the synthetic one, a vocabulary by number: Mistral's Tekken, whose control tokens come first.
pub fn tekken(path: &str) -> Vec<Vec<u8>> {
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

/// Where a JSON text stops.
pub fn place(text: &[u8]) -> &'static str {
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

/// Where the text of a call stops whose arguments stand between tags.
pub fn place_in_call(text: &[u8]) -> &'static str {
    let last = |tags: [&str; 2]| tags.iter().filter_map(|tag| text.windows(tag.len()).rposition(|w| w == tag.as_bytes())).max();
    match (last(["<parameter=", "<atem:parameter name="]), last(["</parameter>", "</atem:parameter>"])) {
        (Some(opened), closed) if closed.is_none_or(|closed| closed < opened) && text[opened..].contains(&b'>') => "in a value",
        _ => "in a tag",
    }
}

/// How many processes want to run, on average over the last minute.
pub fn load() -> String {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    load.split(' ').next().unwrap_or("?").to_string()
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// The median of a few batches, in microseconds per call.
pub fn time(mut call: impl FnMut()) -> f64 {
    let mut batches = [0.0; 7];
    for batch in &mut batches {
        let start = Instant::now();
        (0..8).for_each(|_| call());
        *batch = start.elapsed().as_secs_f64() * 1e6 / 8.0;
    }
    batches.sort_by(f64::total_cmp);
    batches[batches.len() / 2]
}

/// Memory for [`disturb`], more than the caches hold.
pub fn others() -> Vec<u64> {
    vec![0; 8 << 20]
}

/// Fills the caches with other data, as a step of the model does, and returns the milliseconds.
pub fn disturb(others: &mut [u64]) -> f64 {
    let start = Instant::now();
    others.iter_mut().for_each(|w| *w = w.wrapping_add(1));
    black_box(others);
    start.elapsed().as_secs_f64() * 1e3
}

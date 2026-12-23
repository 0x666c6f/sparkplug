//! Prints GOLDEN of test_convert_taps.py: the size and the FNV-1a 64 of three SPK3TAPS shards that
//! `sparkplug_eagle3::export` writes of the same rows, with raw taps, with taps normed to unit RMS, and with raw taps and
//! FP16 logits. The test builds the same three files from the documented format and the same draws.
//!
//! It also reads back what the Python side wrote: a `py_raw.spk3taps`, `py_unit.spk3taps` or `py_raw_f16.spk3taps` in
//! the directory is opened with the engine's reader and has to hold the sequences that the engine captured.
//!
//! To run it, copy it to `crates/sparkplug-eagle3/examples/`, then
//! `cargo run -p sparkplug-eagle3 --example golden_taps -- DIR`. The shards are written into DIR as `rs_*.spk3taps`.

use std::path::{Path, PathBuf};
use std::{fs, io};

use sparkplug_core::numerics::{f32_to_bf16, round_bf16};
use sparkplug_eagle3::export::{capture_sequence, LogitDtype, TapConfig, TapPrefillProvider, TapRowSink, TapSequence, TapShardReader, TapShardWriter};

const SEED: u64 = 913;
const D: usize = 3072;
const K: u32 = 7;
const VOCAB: usize = 40;
const LENGTHS: [usize; 3] = [3, 1, 6];
const EPS: f32 = 1e-5;

/// A trunk that says what the draws say.
struct Trunk {
    call: u64,
    row: usize,
}

impl Trunk {
    /// `n` BF16 values uniform in ± `scale`: SplitMix64 of the seed, the number of the call, and the index.
    fn next(&mut self, n: usize, scale: f32) -> Vec<f32> {
        let base = SEED << 48 | self.call << 32;
        self.call += 1;
        (1..=n as u64)
            .map(|i| {
                let mut z = (base + i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                round_bf16(scale * ((z >> 40) as f32 / (1 << 23) as f32 - 1.0))
            })
            .collect()
    }
}

impl TapPrefillProvider for Trunk {
    fn prefill(&mut self, tokens: &[u32], _layers: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
        for _ in tokens {
            let r = self.row;
            self.row += 1;
            let mut raw = Vec::with_capacity(3 * D);
            for t in 0..3 {
                // Larger from row to row and from tap to tap, one vector of very small values, and one of zeros.
                let scale = if (r, t) == (5, 0) { 1e-4 } else { 0.05 * (1 + r + 3 * t) as f32 };
                let x = self.next(D, scale);
                raw.extend(x.iter().map(|v| if (r, t) == (2, 1) { 0 } else { f32_to_bf16(*v) }));
            }
            // In steps of a half, so that many are equal. And in some rows few are numbers.
            let mut logits: Vec<f32> = self.next(VOCAB, 6.0).iter().map(|v| (v * 2.0).floor() / 2.0).collect();
            if r % 4 == 3 {
                for (j, logit) in logits.iter_mut().enumerate().skip(5) {
                    *logit = if j % 2 == 0 { f32::NAN } else { f32::NEG_INFINITY };
                }
            }
            emit(&raw, &logits)?;
        }
        Ok(())
    }
}

fn capture(config: TapConfig) -> io::Result<Vec<TapSequence>> {
    let mut trunk = Trunk { call: 0, row: 0 };
    LENGTHS
        .iter()
        .enumerate()
        .map(|(s, &len)| {
            let tokens = (0..len).map(|i| ((s * 31 + i * 7 + 3) % VOCAB) as u32).collect();
            capture_sequence(&mut trunk, tokens, config, EPS)
        })
        .collect()
}

fn read(path: &Path, config: TapConfig) -> io::Result<Vec<TapSequence>> {
    let mut reader = TapShardReader::open(path)?;
    assert_eq!(reader.header().config, config, "{}", path.display());
    let mut sequences = Vec::new();
    while let Some(seq) = reader.read_sequence()? {
        sequences.push(seq);
    }
    Ok(sequences)
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3))
}

fn main() -> io::Result<()> {
    let dir = PathBuf::from(std::env::args().nth(1).expect("a directory for the shards"));
    for (name, unit_rms, logit_dtype) in [("raw", false, LogitDtype::Bf16), ("unit", true, LogitDtype::Bf16), ("raw_f16", false, LogitDtype::F16)] {
        let config = TapConfig { layers: [2, 20, 39], hidden_size: D as u32, top_k: K, vocab_size: VOCAB as u32, unit_rms, logit_dtype };
        let sequences = capture(config)?;
        let path = dir.join(format!("rs_{name}.spk3taps"));
        if path.exists() {
            fs::remove_file(&path)?;
        }
        let mut writer = TapShardWriter::create(&path, config)?;
        for seq in &sequences {
            writer.write_sequence(seq)?;
        }
        writer.finish()?;
        assert!(read(&path, config)? == sequences, "{}", path.display());
        let bytes = fs::read(&path)?;
        println!("GOLDEN {name} {} {:016x}", bytes.len(), fnv(&bytes));

        let theirs = dir.join(format!("py_{name}.spk3taps"));
        if theirs.exists() {
            let same_bytes = fs::read(&theirs)? == bytes;
            assert!(read(&theirs, config)? == sequences, "{} does not hold the engine's sequences", theirs.display());
            println!("READ py_{name}.spk3taps: {} sequences, the engine's, and the bytes are the same: {same_bytes}", sequences.len());
        }
    }
    Ok(())
}

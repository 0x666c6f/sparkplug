//! Micro-benchmark of the trellis prototype: SQNR against stored bytes on synthetic tensors,
//! and encode and decode cost on one CPU core. `cargo bench -p sparkplug-exl3`.
//!
//! Environment: `EXL3_BENCH_L` (state bits of the ladder, default 16), `EXL3_BENCH_ROWS` (rows of
//! the `[rows, 768]` test matrix, default 256), `EXL3_BENCH_SWEEP` (state widths of the sweep,
//! default `8,10,12,14,16`). The figures of ADR-010 come from the defaults.
use sparkplug_exl3::baseline::{mxfp4_like, w25_like, MXFP4_BPW, W25_BPW};
use sparkplug_exl3::budget::{
    expert_mb, l8_int4_mb, l8_trellis_mb, l8_weights, record_bpw, step_ms, step_ms_saving, tokens_per_second, EXPERT, INT4_G32_BPW, MXFP4_RECORD_BYTES,
    PEAK_GB_S, PRACTICAL_GB_S, TOKENS_PER_STEP, W25_RECORD_BYTES,
};
use sparkplug_exl3::matrix::{rotate_input, TrellisExpert, TrellisMatrix, SEQ, SUB};
use sparkplug_exl3::metrics::{gaussian_bound_db, relative_mse, sqnr_db};
use sparkplug_exl3::synth::{expert_like, gaussian, ExpertLike};
use sparkplug_exl3::{Codebook, Decoder, Encoder, TailBiting, TrellisSpec};
use sparkplug_format::formats::int4;
use std::hint::black_box;
use std::time::Instant;

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn quantize(w: &[f32], rows: usize, cols: usize, l: u32, h: u32, code: Codebook) -> Vec<f32> {
    let spec = TrellisSpec::new(l, h, SEQ, code).expect("valid code");
    TrellisMatrix::quantize(w, rows, cols, spec, TailBiting::TwoPass).expect("finite weights").dequantize()
}

/// Sub-tiles taken alternately from two decoded matrices: the bytes of the mean rate.
fn checkerboard(a: &[f32], b: &[f32], cols: usize) -> Vec<f32> {
    let mut out = a.to_vec();
    for (i, v) in out.iter_mut().enumerate() {
        if ((i / cols) / SUB + (i % cols) / SUB) % 2 == 1 {
            *v = b[i];
        }
    }
    out
}

fn main() {
    let l = env_u32("EXL3_BENCH_L", 16);
    let rows = env_u32("EXL3_BENCH_ROWS", 256) as usize;
    let cols = 768usize;
    let sweep: Vec<u32> =
        std::env::var("EXL3_BENCH_SWEEP").unwrap_or_else(|_| "8,10,12,14,16".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
    println!(
        "sparkplug-exl3 micro-benchmark: L = {l}, matrix [{rows}, {cols}] = {} weights = {} sequences, {} threads",
        rows * cols,
        rows * cols / SEQ,
        rayon::current_num_threads()
    );

    let gauss = gaussian(2026, rows * cols);
    let mut expert = expert_like(2027, rows, cols, &ExpertLike::default());
    let unrotated = expert.clone();
    rotate_input(&mut expert, cols);

    println!("\n## 1. The codes against the published figures (unit Gaussian, T = 256, tail-biting)\n");
    println!("| code | L | bits | relative MSE | SQNR dB | QTIP (arXiv 2406.11235v4) |");
    println!("|---|---|---|---|---|---|");
    for (h, published) in [(4u32, "0.0733, Table 2"), (6, "0.0198, Table 2"), (8, "0.0055, Table 2")] {
        let d = quantize(&gauss, rows, cols, 12, h, Codebook::Inst3);
        println!("| Inst3 | 12 | {} | {:.4} | {:.2} | {published} |", h / 2, relative_mse(&gauss, &d), sqnr_db(&gauss, &d));
    }
    for code in [Codebook::Inst3, Codebook::Mad1] {
        let d = quantize(&gauss, rows, cols, l, 4, code);
        println!("| {code:?} | {l} | 2 | {:.4} | {:.2} | 0.069 at L = 16, Table 1 |", relative_mse(&gauss, &d), sqnr_db(&gauss, &d));
    }

    println!("\n## 2. SQNR against stored bytes (L = {l}, 3INST)\n");
    println!(
        "| format | rate | stored bpw | record B | MB/step | ms @225 | tok/s @225 | ms @273 | tok/s @273 | SQNR Gaussian | bound at the stored bpw − SQNR | SQNR expert-like |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let budget = |bytes: u64| {
        format!(
            "{:.4} | {} | {:.1} | {:.2} | {:.1} | {:.2} | {:.1}",
            record_bpw(bytes),
            bytes,
            expert_mb(bytes),
            step_ms(bytes, PRACTICAL_GB_S),
            tokens_per_second(bytes, PRACTICAL_GB_S),
            step_ms(bytes, PEAK_GB_S),
            tokens_per_second(bytes, PEAK_GB_S)
        )
    };
    println!(
        "| W25 structure, no LDLQ | 2.0 | {} | {:.2} | {:.2} | {:.2} |",
        budget(W25_RECORD_BYTES),
        sqnr_db(&gauss, &w25_like(&gauss)),
        gaussian_bound_db(W25_BPW) - sqnr_db(&gauss, &w25_like(&gauss)),
        sqnr_db(&expert, &w25_like(&expert))
    );
    let mut decoded = Vec::new();
    for h in 3..=8u32 {
        let record = TrellisExpert::record_size(EXPERT, &TrellisSpec::recipe(h).expect("valid code"));
        let start = Instant::now();
        let (g, e) = (quantize(&gauss, rows, cols, l, h, Codebook::Inst3), quantize(&expert, rows, cols, l, h, Codebook::Inst3));
        let secs = start.elapsed().as_secs_f64();
        let (sg, se) = (sqnr_db(&gauss, &g), sqnr_db(&expert, &e));
        println!("| trellis | {:.1} | {} | {sg:.2} | {:.2} | {se:.2} |", h as f64 / 2.0, budget(record), gaussian_bound_db(record_bpw(record)) - sg);
        eprintln!("  h {h}: {secs:.1} s wall for {} sequences", 2 * rows * cols / SEQ);
        decoded.push((h, g, e));
    }
    println!(
        "| MXFP4, round to nearest | 4.0 | {} | {:.2} | {:.2} | {:.2} |",
        budget(MXFP4_RECORD_BYTES),
        sqnr_db(&gauss, &mxfp4_like(&gauss)),
        gaussian_bound_db(MXFP4_BPW) - sqnr_db(&gauss, &mxfp4_like(&gauss)),
        sqnr_db(&expert, &mxfp4_like(&expert))
    );

    println!("\n## 3. A half-bit code against a mix of whole-bit codes at the same bytes\n");
    println!("| bytes of | half-bit trellis dB | mix of the two neighbours dB | gain dB |");
    println!("|---|---|---|---|");
    for h in [5u32, 7] {
        let find = |want: u32| &decoded.iter().find(|d| d.0 == want).expect("rate in the ladder").1;
        let (half, mix) = (sqnr_db(&gauss, find(h)), sqnr_db(&gauss, &checkerboard(find(h - 1), find(h + 1), cols)));
        println!("| {:.1} bits | {half:.2} | {mix:.2} | {:.2} |", h as f64 / 2.0, half - mix);
    }

    println!("\n## 4. The input rotation on the expert-like tensor (3.0 bits, L = {l})\n");
    let plain = sqnr_db(&unrotated, &quantize(&unrotated, rows, cols, l, 6, Codebook::Inst3));
    let rotated = sqnr_db(&expert, &decoded.iter().find(|d| d.0 == 6).expect("3.0 bits").2);
    println!("| not rotated | WHT64 input rotation |\n|---|---|\n| {plain:.2} dB | {rotated:.2} dB |");

    println!("\n## 5. State width: SQNR and encode cost on one core (unit Gaussian, 64 sequences)\n");
    println!("| L | SQNR 2.0 bits | SQNR 2.5 bits | SQNR 4.0 bits | encode µs/weight | one routed expert, core-minutes |");
    println!("|---|---|---|---|---|---|");
    let small = gaussian(4242, 64 * SEQ);
    for &lw in &sweep {
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("thread pool");
        let sq = |h: u32| sqnr_db(&small, &one.install(|| quantize(&small, 64, SEQ, lw, h, Codebook::Inst3)));
        let (s4, s8) = (sq(4), sq(8));
        let start = Instant::now();
        let s5 = sq(5);
        let us = start.elapsed().as_secs_f64() * 1e6 / small.len() as f64;
        println!("| {lw} | {s4:.2} | {s5:.2} | {s8:.2} | {us:.2} | {:.2} |", us * 6_291_456.0 / 60e6);
    }

    println!("\n## 6. Decode cost on one core (2.5 bits, L = {l})\n");
    let spec = TrellisSpec::new(l, 5, SEQ, Codebook::Inst3).expect("valid code");
    let mut enc = Encoder::new(spec, TailBiting::TwoPass);
    let mut stream = vec![0u8; spec.stream_bytes()];
    enc.encode(&small[..SEQ], &mut stream).expect("finite weights");
    let mut dec = Decoder::new(spec);
    let mut out = [0f32; SEQ];
    let reps = 200_000;
    let start = Instant::now();
    for _ in 0..reps {
        dec.decode(black_box(&stream), &mut out);
        black_box(&out);
    }
    let decode_ns = start.elapsed().as_secs_f64() * 1e9 / (reps * SEQ) as f64;
    let start = Instant::now();
    let mut acc = 0f32;
    for s in 0..(reps * SEQ / 8) as u32 {
        acc += Codebook::Inst3.raw(black_box(s & 0xFFFF));
    }
    black_box(acc);
    let hash_ns = start.elapsed().as_secs_f64() * 1e9 / (reps * SEQ / 8) as f64;
    println!("| the decoder, four weights at a time | 3INST hash alone, one at a time |\n|---|---|\n| {decode_ns:.2} ns/weight | {hash_ns:.2} ns/weight |");

    println!("\n## 7. Lever L8: INT4-g32 against the trellis on shared experts and dense MLPs (L = {l})\n");
    println!("| format | stored bpw | MB/step | MB saved | tok/s @225 | SQNR Gaussian | SQNR expert-like, as stored | SQNR expert-like, other basis |");
    println!("|---|---|---|---|---|---|---|---|");
    // The converter's own quantizer (WEIGHT_FORMAT.md §6.3): asymmetric codes, a zero point and a
    // BF16 scale per 32 weights of a row, MSE clip. The trunk does not rotate its input.
    let int4_decoded = |w: &[f32]| {
        let m = int4::quantize(w, rows, cols);
        (0..rows * cols).map(|i| m.value(i / cols, i % cols)).collect::<Vec<f32>>()
    };
    let tok = |saved_mb: f64| TOKENS_PER_STEP * 1e3 / step_ms_saving(saved_mb, PRACTICAL_GB_S);
    println!(
        "| INT4-g32, not rotated | {INT4_G32_BPW:.4} | {:.1} | 0.0 | {:.1} | {:.2} | {:.2} | {:.2} (rotated) |",
        l8_int4_mb(),
        tok(0.0),
        sqnr_db(&gauss, &int4_decoded(&gauss)),
        sqnr_db(&unrotated, &int4_decoded(&unrotated)),
        sqnr_db(&expert, &int4_decoded(&expert))
    );
    for (h, g, e) in decoded.iter().filter(|d| d.0 >= 4) {
        let mb = l8_trellis_mb(&TrellisSpec::recipe(*h).expect("valid code"));
        let plain = if *h == 6 { format!("{plain:.2} (not rotated)") } else { "—".to_string() };
        println!(
            "| trellis {:.1}, rotated | {:.4} | {mb:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {plain} |",
            *h as f64 / 2.0,
            mb * 8e6 / l8_weights() as f64,
            l8_int4_mb() - mb,
            tok(l8_int4_mb() - mb),
            sqnr_db(&gauss, g),
            sqnr_db(&expert, e)
        );
    }
}

//! K13's Q2 screen of the head on the device (kernels/k13_screen.cu, `SPK_HEAD_SCREEN |
//! SPK_HEAD_RESCORE`) against the reference K13 (sparkplug-core `reference::k13`) and against the
//! device full head on the same inputs. Needs a CUDA device (feature `cuda`).
//!
//! Asserted on every case:
//! - the approximate logits are the reference's bit for bit;
//! - the candidate ids, their counts and the control block (overflow cleared, then set per call)
//!   are the reference's exactly, and nothing after a row's last candidate is written;
//! - the candidate logits are the device full head's bit for bit, on both paths K03 takes, and
//!   within K13's gate of the reference's (rel ≤ 2e-3).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::layouts::int4_stride;
use sparkplug_core::numerics::f32_to_bf16_bytes;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::levers::l1_draft_screen::{build_q2, q2_weights};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::fixture::Rng;
use sparkplug_format::formats::int4;

fn put<B: Backend>(b: &mut B, bytes: &[u8]) -> Dev {
    let buf = b.alloc(bytes.len() as u64, MemClass::Scratch).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn read<B: Backend>(b: &mut B, at: Dev, n: usize) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n];
    b.read(at, &mut v).unwrap();
    v
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

#[derive(Clone, Copy, Debug)]
enum Acts {
    /// Normal activations, every row.
    Normal,
    /// Row 0 all zero: every approximate logit of that row ties.
    ZeroRow,
    /// Row 0 NaN.
    NanRow,
}

/// One call's shape and inputs.
#[derive(Clone, Copy, Debug)]
struct Case {
    v: usize,
    d: usize,
    rows: u32,
    cap: u32,
    margin: f32,
    min_rank: u32,
    seed: u64,
    acts: Acts,
    /// Head rows in identical pairs (2i, 2i + 1): exact ties at different ids.
    pairs: bool,
    /// FULL as well: the audit's call.
    full: bool,
}

impl Case {
    fn new(v: usize, d: usize, rows: u32, cap: u32, margin: f32, seed: u64) -> Case {
        Case { v, d, rows, cap, margin, min_rank: 16, seed, acts: Acts::Normal, pairs: false, full: false }
    }
}

struct Host {
    head: Vec<u8>,
    codes: Vec<u8>,
    params: Vec<u8>,
    x: Vec<u8>,
}

fn host(c: &Case) -> Host {
    let mut rng = Rng::new(c.seed);
    let mut w: Vec<f32> = (0..c.v * c.d).map(|_| rng.normal() * 0.05).collect();
    if c.pairs {
        for i in (0..c.v).step_by(2) {
            let (a, b) = w.split_at_mut((i + 1) * c.d);
            b[..c.d].copy_from_slice(&a[i * c.d..]);
        }
    }
    let head = int4::pack(&int4::quantize(&w, c.v, c.d));
    let (codes, params) = build_q2(&head, c.v, c.d, threads());
    let mut x: Vec<f32> = (0..c.rows as usize * c.d).map(|_| rng.normal()).collect();
    match c.acts {
        Acts::Normal => {}
        Acts::ZeroRow => x[..c.d].fill(0.0),
        Acts::NanRow => x[..c.d].fill(f32::NAN),
    }
    Host { head, codes, params, x: f32_to_bf16_bytes(&x) }
}

fn head_weight(dev: Dev, v: usize, d: usize) -> SpkWeight {
    SpkWeight {
        dev,
        bytes: (v / 16) as u64 * int4_stride(d as u64),
        format: TensorFormat::Int4G32T16 as u32,
        n: v as u32,
        k: d as u32,
        group: 32,
        tile_rows: 16,
        stride_bytes: int4_stride(d as u64),
        ..Default::default()
    }
}

/// A byte the outputs start as: what the call does not write must still read as it.
const UNTOUCHED: u8 = 0xA5;

/// The tensors on a backend and the arguments of the call. The control block starts with a stale
/// overflow and trunk counts in every row.
fn place<B: Backend>(b: &mut B, h: &Host, c: &Case) -> SpkHeadArgs {
    let (v, d, rows, cap) = (c.v, c.d, c.rows as usize, c.cap as usize);
    let head = put(b, &h.head);
    let (codes, params) = (put(b, &h.codes), put(b, &h.params));
    let (q2_codes, q2_params) = q2_weights(codes, params, v as u32, d as u32);
    let ctl = put(b, &SpkStepCtl { cand_count: [7; 8], flags_out: CTL_SCREEN_OVERFLOW, ..Default::default() }.to_bytes());
    let mut ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE;
    let mut logits = 0;
    if c.full {
        ops |= SPK_HEAD_FULL;
        logits = put(b, &vec![0u8; rows * v * 4]);
    }
    SpkHeadArgs {
        head: head_weight(head, v, d),
        q2_codes,
        q2_params,
        x: put(b, &h.x),
        logits,
        approx: put(b, &vec![UNTOUCHED; rows * v * 4]),
        cand_ids: put(b, &vec![UNTOUCHED; rows * cap * 4]),
        cand_logits: put(b, &vec![UNTOUCHED; rows * cap * 4]),
        ctl,
        margin: c.margin,
        ops,
        rows: c.rows,
        cap: c.cap,
        min_rank: c.min_rank,
        row_sel: SPK_ROWS_ALL,
        ..Default::default()
    }
}

/// What a call wrote.
struct Out {
    approx: Vec<f32>,
    ids: Vec<u32>,
    logits: Vec<f32>,
    ctl: SpkStepCtl,
}

fn outputs<B: Backend>(b: &mut B, a: &SpkHeadArgs) -> Out {
    let (v, rows, cap) = (a.head.n as usize, a.rows as usize, a.cap as usize);
    Out {
        approx: f32s(&read(b, a.approx, rows * v * 4)),
        ids: u32s(&read(b, a.cand_ids, rows * cap * 4)),
        logits: f32s(&read(b, a.cand_logits, rows * cap * 4)),
        ctl: SpkStepCtl::from_bytes(&read(b, a.ctl, SpkStepCtl::BYTES)),
    }
}

/// The device full head on the call's activations, with the same `rows`, whose every row has the
/// bits of a call of its own.
fn full_head(b: &mut CudaBackend, a: &SpkHeadArgs) -> Vec<f32> {
    let (v, rows) = (a.head.n as usize, a.rows as usize);
    let mut run = |first: usize, n: usize| {
        let (logits, x) = (put(b, &vec![0u8; n * v * 4]), a.x + (first * a.head.k as usize * 2) as u64);
        let full = SpkHeadArgs { head: a.head, x, logits, ops: SPK_HEAD_FULL, rows: n as u32, row_sel: SPK_ROWS_ALL, ..Default::default() };
        b.launch(&KernelCall::HeadScreen(&full)).unwrap();
        f32s(&read(b, logits, n * v * 4))
    };
    let window = run(0, rows);
    for r in 0..rows {
        let alone = run(r, 1);
        assert!(
            window[r * v..(r + 1) * v].iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()),
            "the full head: row {r} of {rows} against the row alone"
        );
    }
    window
}

fn rel(x: &[f32], reference: &[f32]) -> f64 {
    let num: f64 = x.iter().zip(reference).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = reference.iter().map(|&b| (b as f64).powi(2)).sum();
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// What a case saw, for the callers' own assertions.
struct Seen {
    counts: Vec<u32>,
    overflow: bool,
}

/// Runs a case on the device and on the reference and asserts everything the kernel file claims.
fn check(dev: &mut CudaBackend, c: &Case) -> Seen {
    let h = host(c);
    let mut cpu = ReferenceBackend::new();
    let da = place(dev, &h, c);
    let ca = place(&mut cpu, &h, c);
    dev.launch(&KernelCall::HeadScreen(&da)).unwrap();
    cpu.launch(&KernelCall::HeadScreen(&ca)).unwrap();
    let (got, want) = (outputs(dev, &da), outputs(&mut cpu, &ca));
    let what = format!("{c:?}");
    let (v, cap) = (c.v, c.cap as usize);
    for (i, (g, w)) in got.approx.iter().zip(&want.approx).enumerate() {
        assert!(g.to_bits() == w.to_bits(), "{what}: approx[{}][{}] = {g:e} on the device, {w:e} on the reference", i / v, i % v);
    }
    assert_eq!(got.ids, want.ids, "{what}: candidate ids (and the entries after the last)");
    assert_eq!(got.ctl.cand_count, want.ctl.cand_count, "{what}: cand_count");
    assert_eq!(got.ctl.flags_out, want.ctl.flags_out, "{what}: flags");
    assert_eq!(got.ctl.to_bytes(), want.ctl.to_bytes(), "{what}: the control block");
    let full = full_head(dev, &da);
    if c.full {
        let logits = f32s(&read(dev, da.logits, c.rows as usize * v * 4));
        assert!(logits.iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: the audit's full logits");
    }
    for r in 0..c.rows as usize {
        let n = got.ctl.cand_count[r] as usize;
        let row = r * cap..r * cap + n;
        for (&i, &l) in got.ids[row.clone()].iter().zip(&got.logits[row.clone()]) {
            let f = full[r * v + i as usize];
            assert!(l.to_bits() == f.to_bits(), "{what}: row {r}, head row {i}: candidate logit {l:e}, full head {f:e}");
        }
        let untouched = f32::from_bits(u32::from_ne_bytes([UNTOUCHED; 4]));
        assert!(got.logits[r * cap + n..(r + 1) * cap].iter().all(|l| l.to_bits() == untouched.to_bits()), "{what}: row {r}: logits after the last candidate");
        let e = rel(&got.logits[row.clone()], &want.logits[row]);
        assert!(e <= 2e-3, "{what}: row {r}: candidate logits rel {e:e} against the reference");
    }
    Seen { counts: got.ctl.cand_count[..c.rows as usize].to_vec(), overflow: got.ctl.flags_out & CTL_SCREEN_OVERFLOW != 0 }
}

#[test]
fn the_screen_keeps_the_candidates_of_the_reference() {
    let mut dev = CudaBackend::new().unwrap();
    let (mut few, mut many, mut overflowed) = (0, 0, 0);
    // The 4-bit integer path of K03 (D a multiple of 512) and its MMA path, windows of 1 … 8
    // rows, margins from none to everything, and heads of 1 to 64 screen blocks.
    for (k, &(v, d, rows, cap, margin)) in [
        (512usize, 512usize, 1u32, 512u32, 10.0f32),
        (4096, 512, 3, 512, 0.0),
        (4096, 256, 2, 64, 0.5),
        (16_384, 1024, 3, 512, 1.0),
        (16_384, 1024, 1, 512, 2.0),
        (65_536, 512, 3, 512, 0.25),
        (65_536, 512, 4, 512, 1.5),
        (65_536, 256, 3, 16, 1.0),
        (8192, 3072, 3, 512, 0.75),
        (8192, 3072, 1, 1, 0.0),
        (16_384, 1024, 5, 512, 1.0),
        (65_536, 256, 6, 64, 0.5),
        (8192, 3072, 7, 512, 0.75),
        (65_536, 512, 8, 512, 1.5),
        (4096, 256, 8, 16, 0.0),
    ]
    .iter()
    .enumerate()
    {
        let s = check(&mut dev, &Case::new(v, d, rows, cap, margin, 100 + k as u64));
        for &n in &s.counts {
            if n <= 16 {
                few += 1;
            } else {
                many += 1;
            }
        }
        overflowed += usize::from(s.overflow);
    }
    // The cases reach both sides of the rank floor and both outcomes of the cap.
    assert!(few > 0 && many > 0, "{few} rows at the rank floor, {many} above it");
    assert!(overflowed > 0, "no case overflowed");
}

#[test]
fn ties_flat_rows_and_wide_margins_take_the_exact_order() {
    let mut dev = CudaBackend::new().unwrap();
    // Identical head rows in pairs: exact ties at neighbouring ids, in every window row.
    let s = check(&mut dev, &Case { pairs: true, ..Case::new(16_384, 512, 3, 512, 0.5, 7) });
    assert!(s.counts.iter().all(|&n| n >= 16));
    // A zero row of activations: every approximate logit is ±0, all tie, and the candidates are
    // the lowest ids (more rows >= the bound than the collect buffer holds: the slow path).
    let s = check(&mut dev, &Case { acts: Acts::ZeroRow, ..Case::new(16_384, 512, 2, 512, 10.0, 8) });
    assert_eq!(s.counts[0], 512);
    assert!(s.overflow);
    // A margin that takes most of the head: overflow, the first `cap` in rank order.
    let s = check(&mut dev, &Case::new(65_536, 512, 3, 300, 10.0, 9));
    assert!(s.overflow && s.counts.iter().all(|&n| n == 300));
    // The rank floor alone, and a floor above the margin's count.
    check(&mut dev, &Case { min_rank: 0, ..Case::new(16_384, 512, 3, 512, 0.5, 10) });
    check(&mut dev, &Case { min_rank: 100, ..Case::new(16_384, 512, 3, 512, 0.5, 11) });
    // The audit: the full head and the screen in one call.
    check(&mut dev, &Case { full: true, ..Case::new(8192, 512, 3, 512, 1.0, 12) });
    check(&mut dev, &Case { full: true, ..Case::new(8192, 1024, 7, 512, 1.0, 13) });
}

#[test]
fn a_nan_activation_row_is_a_numeric_fault() {
    let mut dev = CudaBackend::new().unwrap();
    let c = Case { acts: Acts::NanRow, ..Case::new(4096, 512, 2, 512, 1.0, 13) };
    let h = host(&c);
    let a = place(&mut dev, &h, &c);
    dev.launch(&KernelCall::HeadScreen(&a)).unwrap();
    let out = outputs(&mut dev, &a);
    assert_ne!(out.ctl.flags_out & CTL_NUMERIC_FAULT, 0);
    // The other row is screened as ever.
    assert!(out.ctl.cand_count[1] >= 16);
}

/// Ignored timing aid: the screen at the main head's shape against the full head, 1 and 3 rows.
#[test]
#[ignore]
fn time_the_head_screen() {
    use std::time::Instant;
    let mut dev = CudaBackend::new().unwrap();
    let (v, d) = (262_144usize, 3072usize);
    // Random tensors of the right shape: the timing does not depend on the values.
    let mut rng = Rng::new(1);
    let mut bytes = |n: usize| (0..n).map(|_| (rng.next_u64() & 0xFF) as u8).collect::<Vec<u8>>();
    let head = bytes((v / 16) * int4_stride(d as u64) as usize);
    let codes = bytes(v * d / 4);
    let mut params = vec![0u8; v * d / 16];
    for p in params.chunks_exact_mut(4) {
        p.copy_from_slice(&[0x00, 0x2C, 0x00, 0xAC]); // step 1/16, offset −1/16 (FP16)
    }
    let h = Host { head, codes, params, x: vec![] };
    for rows in [1u32, 3] {
        // A margin of 0: the rank floor's 16 candidates, about what the real head keeps.
        let c = Case::new(v, d, rows, 512, 0.0, 2);
        let x: Vec<f32> = (0..rows as usize * d).map(|_| rng.normal()).collect();
        let h = Host { x: f32_to_bf16_bytes(&x), head: h.head.clone(), codes: h.codes.clone(), params: h.params.clone() };
        let a = place(&mut dev, &h, &c);
        let full = SpkHeadArgs { ops: SPK_HEAD_FULL, logits: put(&mut dev, &vec![0u8; rows as usize * v * 4]), ..a };
        let screen = SpkHeadArgs { ops: SPK_HEAD_SCREEN, ..a };
        for (name, call) in [("screen + rescore", a), ("screen alone", screen), ("full head", full)] {
            for _ in 0..3 {
                dev.launch(&KernelCall::HeadScreen(&call)).unwrap();
            }
            dev.sync().unwrap();
            let n = 20;
            let t = Instant::now();
            for _ in 0..n {
                dev.launch(&KernelCall::HeadScreen(&call)).unwrap();
            }
            dev.sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            let out = outputs(&mut dev, &a);
            eprintln!("{rows} rows: {name:16} {us:8.1} us   candidates {:?}", &out.ctl.cand_count[..rows as usize]);
        }
    }
}

/// Ignored timing aid: the screen at the main head's shape over the rows of a step program, 2 or 3
/// for each of up to sixteen entries. `SPK_TIME_ROWS` narrows it to some row counts.
#[test]
#[ignore = "timing aid"]
fn time_the_screen_of_a_step() {
    use std::time::Instant;
    let only = std::env::var("SPK_TIME_ROWS").ok().map(|v| v.split(',').map(|x| x.parse::<u32>().unwrap()).collect::<Vec<_>>());
    let mut dev = CudaBackend::new().unwrap();
    let (v, d) = (262_144usize, 3072usize);
    let mut rng = Rng::new(1);
    let codes: Vec<u8> = (0..v * d / 32).flat_map(|_| rng.next_u64().to_le_bytes()).collect();
    let params: Vec<u8> = (0..v * d / 64).flat_map(|_| [0x00, 0x2C, 0x00, 0xAC]).collect(); // step 1/16, offset −1/16 (FP16)
    let c = Case::new(v, d, 32, 512, 0.0, 2);
    let x: Vec<f32> = (0..c.rows as usize * d).map(|_| rng.normal()).collect();
    let h = Host { head: vec![0; (v / 16) * int4_stride(d as u64) as usize], codes, params, x: f32_to_bf16_bytes(&x) };
    let ctl = put(&mut dev, &SpkStepCtl::default().to_bytes().repeat(16));
    let a = SpkHeadArgs { ops: SPK_HEAD_SCREEN, ctl, ..place(&mut dev, &h, &c) };
    for rows in only.unwrap_or(vec![8, 12, 16, 24, 32]) {
        let call = SpkHeadArgs { rows, entry_rows: if rows % 3 == 0 { 3 } else { 2 }, ..a };
        let mut times: Vec<f64> = (0..9)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..10 {
                    dev.launch(&KernelCall::HeadScreen(&call)).unwrap();
                }
                dev.sync().unwrap();
                t.elapsed().as_secs_f64() * 1e5
            })
            .collect();
        times.sort_by(f64::total_cmp);
        eprintln!("{rows:>2} rows: median {:7.1} µs, best {:7.1}, {:5.1} GB/s", times[4], times[0], (v * d) as f64 * 0.3125 / times[4] / 1e3);
    }
}

#[test]
fn full_head_argmax_respects_the_byte_stride() {
    let c = Case { full: true, ..Case::new(512, 512, 2, 64, 2.0, 41) };
    let h = host(&c);
    let mut device = CudaBackend::new().unwrap();
    let mut a = place(&mut device, &h, &c);
    a.ops = SPK_HEAD_FULL | SPK_HEAD_ARGMAX;
    let logits = full_head(&mut device, &a);
    for stride in [0, 4, 16] {
        let mut expected = [UNTOUCHED; 32];
        a.argmax_out = put(&mut device, &expected);
        a.argmax_stride = stride;
        device.launch(&KernelCall::HeadScreen(&a)).unwrap();
        for (r, row) in logits.chunks_exact(c.v).enumerate() {
            let best = (0..row.len()).reduce(|i, j| if row[i] >= row[j] { i } else { j }).unwrap();
            let at = r * stride.max(4) as usize;
            expected[at..at + 4].copy_from_slice(&(best as u32).to_le_bytes());
        }
        assert_eq!(read(&mut device, a.argmax_out, expected.len()), expected, "stride {stride}");
    }
}

#[test]
fn full_head_argmax_shadow_checks_each_padded_row() {
    let c = Case { full: true, ..Case::new(512, 512, 2, 64, 2.0, 41) };
    let (mut b, report) = sparkplug_cuda::shadow::ShadowBackend::new().unwrap();
    let mut a = place(&mut b, &host(&c), &c);
    a.ops = SPK_HEAD_FULL | SPK_HEAD_ARGMAX;
    a.argmax_stride = 16;
    a.argmax_out = put(&mut b, &[UNTOUCHED; 32]);
    b.launch(&KernelCall::HeadScreen(&a)).unwrap();
    let stats = report.snapshot();
    assert_eq!(stats.failed, 0, "{:?}", stats.failures);
    assert_eq!(stats.families["K13"].outputs["argmax"].compared, 2);
}

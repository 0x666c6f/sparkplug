//! K03 on the device at NemoChonk-Nano's matrix shapes: the single-row INT4 decode path
//! (`k_linear_u4`, the 4-bit tensor core) against the reference backend, for every epilogue it
//! serves, every column split its launch plan picks, several rounds, the commit-row selector, and
//! activations at the edges of its fixed-point staging; and the decode window of 2 … 4 rows
//! (`k_linear_u4_rows`), bit for bit against its rows alone. The tiny fixture cannot reach these
//! paths: its matrices have fewer than 16 groups. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::layouts::int4_stride;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::formats::int4;

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(1) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn noise(i: usize) -> f32 {
    ((i.wrapping_mul(2654435761) >> 7) % 20001) as f32 / 10000.0 - 1.0
}

/// A packed INT4G32_T16 matrix with weights of mixed sign and per-row spread.
fn tiles(n: usize, k: usize) -> Vec<u8> {
    let w: Vec<f32> = (0..n * k).map(|i| noise(i) * 0.05 * (1.0 + (i / k % 7) as f32)).collect();
    int4::pack(&int4::quantize(&w, n, k))
}

fn weight<B: Backend>(b: &mut B, tiles: &[u8], n: usize, k: usize) -> SpkWeight {
    SpkWeight {
        dev: put(b, tiles, MemClass::Scratch),
        bytes: tiles.len() as u64,
        format: TensorFormat::Int4G32T16 as u16 as u32,
        n: n as u32,
        k: k as u32,
        group: 32,
        tile_rows: 16,
        stride_bytes: int4_stride(k as u64),
        sub_offsets: int4::sub_offsets(k as u64),
        ..Default::default()
    }
}

struct Case<'a> {
    n: usize,
    k: usize,
    tiles: &'a [u8],
    /// `[rows, k]`, as BF16 bytes.
    x: &'a [u8],
    rows: u32,
    commit_row: Option<u32>,
    epilogue: u32,
}

/// The stored output of the selected row.
fn run<B: Backend>(b: &mut B, c: &Case) -> Vec<u8> {
    let (n, k) = (c.n, c.k);
    let w = weight(b, c.tiles, n, k);
    let width = if c.epilogue == SPK_EPI_F32 { 4 } else { 2 };
    let rows = c.rows as usize;
    let add: Vec<f32> = (0..rows * n).map(|i| noise(i + 99) * 3.0).collect();
    let y = put(b, &vec![0u8; rows * n * width], MemClass::Scratch);
    let ctl = SpkStepCtl { commit_row: c.commit_row.unwrap_or(0), ..Default::default() };
    let a = SpkLinearArgs {
        w,
        x: put(b, c.x, MemClass::Scratch),
        y,
        add: put(b, &f32_to_bf16_bytes(&add), MemClass::Scratch),
        ctl: put(b, &ctl.to_bytes(), MemClass::Control),
        epilogue: c.epilogue,
        rows: c.rows,
        row_sel: if c.commit_row.is_some() { SPK_ROWS_COMMIT } else { SPK_ROWS_ALL },
        ..Default::default()
    };
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    b.sync().unwrap();
    let row = c.commit_row.unwrap_or(0) as usize;
    let mut out = vec![0u8; n * width];
    b.read(y + (row * n * width) as u64, &mut out).unwrap();
    out
}

fn values(bytes: &[u8], epilogue: u32) -> Vec<f32> {
    match epilogue {
        SPK_EPI_F32 => f32_slice(bytes),
        SPK_EPI_HALF => bytes.chunks_exact(2).map(|b| sparkplug_core::numerics::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        _ => bf16_slice_to_f32(bytes),
    }
}

fn rel(y: &[f32], r: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (a, b) in y.iter().zip(r) {
        num += (*a as f64 - *b as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// Activations as the trunk produces them: unit scale with a few large coordinates.
fn activations(rows: usize, k: usize, seed: usize) -> Vec<u8> {
    f32_to_bf16_bytes(&(0..rows * k).map(|i| noise(i + seed) * if i % 97 == 3 { 40.0 } else { 1.0 }).collect::<Vec<_>>())
}

const EPILOGUES: [(u32, &str); 5] =
    [(SPK_EPI_F32, "f32"), (SPK_EPI_NONE, "bf16"), (SPK_EPI_CLAMPED_RELU2_BF16, "relu2"), (SPK_EPI_ADD_BF16, "add"), (SPK_EPI_HALF, "half")];

/// CUDA_KERNELS.md §6.1 asks K03 for rel ≤ 2e-3. The integer path is exact up to the FP32 sum over
/// groups, so the FP32 output is held to 1e-5 here; stored BF16/FP16 values then differ by
/// rounding flips only.
#[test]
fn single_row_int4_decode_meets_the_reference_at_model_shapes() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    // [N, K]: the model's INT4 shapes that reach the 4-bit path — column splits 8, 12, 12, 2, with
    // ranges that start inside a scale or zero-point line — and one with more tiles than a round
    // holds (split 1, two rounds).
    for (n, k) in [(4096usize, 3072usize), (3072, 1536), (3072, 4096), (18432, 3072), (40960, 3072)] {
        let t = tiles(n, k);
        let x = activations(1, k, n);
        for (epilogue, name) in EPILOGUES {
            if n > 20000 && epilogue != SPK_EPI_F32 {
                continue;
            }
            let c = Case { n, k, tiles: &t, x: &x, rows: 1, commit_row: None, epilogue };
            let (y, r) = (values(&run(&mut cuda, &c), epilogue), values(&run(&mut refb, &c), epilogue));
            let e = rel(&y, &r);
            let differing = y.iter().zip(&r).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("K03 u4 [{n}x{k}] {name}: rel {e:.3e}, {differing} of {n} stored values differ");
            assert!(r.iter().any(|v| *v != 0.0), "[{n}x{k}] {name}: the reference output is all zero");
            let bound = if epilogue == SPK_EPI_F32 { 1e-5 } else { 2e-3 };
            assert!(e <= bound, "[{n}x{k}] {name}: rel {e:.3e} > {bound:e}");
        }
    }
}

#[test]
fn the_commit_row_selects_the_activation_and_output_row() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    let (n, k) = (4096usize, 3072usize);
    let t = tiles(n, k);
    let x = activations(3, k, 5);
    for commit in [0u32, 2] {
        let c = Case { n, k, tiles: &t, x: &x, rows: 3, commit_row: Some(commit), epilogue: SPK_EPI_F32 };
        let (y, r) = (f32_slice(&run(&mut cuda, &c)), f32_slice(&run(&mut refb, &c)));
        let e = rel(&y, &r);
        println!("K03 u4 commit row {commit}: rel {e:.3e}");
        assert!(e <= 1e-5, "commit row {commit}: rel {e:.3e}");
    }
}

/// The staging is fixed point relative to the largest exponent of each 32-column group: check
/// both ends of the exponent range (subnormal results included), a row whose groups span more
/// binades than the 30 bits hold, zeros, and that a non-finite activation still poisons every
/// output (the head's NUMERIC_FAULT check relies on it).
#[test]
fn fixed_point_staging_holds_at_the_edges_of_the_exponent_range() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    let (n, k) = (3072usize, 1536usize);
    let t = tiles(n, k);
    let base: Vec<f32> = (0..k).map(|i| noise(i + 31)).collect();
    let scaled = |s: f32| f32_to_bf16_bytes(&base.iter().map(|v| v * s).collect::<Vec<_>>());
    let mut wide = base.clone();
    for (i, v) in wide.iter_mut().enumerate() {
        *v *= [1.0, 1e-3, 1e-6, 1e-9, 1e-12][i % 5];
    }
    wide[7] = 3.0e4;
    for (name, x) in [("2^-100", scaled(7.9e-31)), ("2^+100", scaled(1.3e30)), ("subnormal", scaled(1.0e-39)), ("45 binades", f32_to_bf16_bytes(&wide))] {
        let c = Case { n, k, tiles: &t, x: &x, rows: 1, commit_row: None, epilogue: SPK_EPI_F32 };
        let (y, r) = (f32_slice(&run(&mut cuda, &c)), f32_slice(&run(&mut refb, &c)));
        let e = rel(&y, &r);
        println!("K03 u4 activations {name}: rel {e:.3e}");
        assert!(r.iter().all(|v| v.is_finite()) && r.iter().any(|v| *v != 0.0), "{name}: degenerate reference");
        assert!(e <= 1e-5, "{name}: rel {e:.3e}");
    }
    let zeros = f32_to_bf16_bytes(&vec![0.0f32; k]);
    let c = Case { n, k, tiles: &t, x: &zeros, rows: 1, commit_row: None, epilogue: SPK_EPI_F32 };
    assert!(f32_slice(&run(&mut cuda, &c)).iter().all(|v| *v == 0.0), "zero activations must give zero outputs");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut v = base.clone();
        v[k / 2] = bad;
        let x = f32_to_bf16_bytes(&v);
        let c = Case { n, k, tiles: &t, x: &x, rows: 1, commit_row: None, epilogue: SPK_EPI_F32 };
        let (y, r) = (f32_slice(&run(&mut cuda, &c)), f32_slice(&run(&mut refb, &c)));
        assert!(r.iter().all(|v| !v.is_finite()), "{bad}: the reference keeps finite outputs");
        assert!(y.iter().all(|v| !v.is_finite()), "{bad}: the device laundered a non-finite activation");
    }
}

/// K03 over `rows` rows of `x` (a decode window), every stored row; the addend of row `r` is the
/// one row `first + r` has in any other window, so a row can be run alone.
fn run_window<B: Backend>(b: &mut B, w: &SpkWeight, x: &[u8], rows: usize, first: usize, epilogue: u32) -> Vec<u8> {
    let n = w.n as usize;
    let width = if epilogue == SPK_EPI_F32 { 4 } else { 2 };
    let add: Vec<f32> = (0..rows * n).map(|i| noise(i + first * n + 99) * 3.0).collect();
    let y = put(b, &vec![0u8; rows * n * width], MemClass::Scratch);
    let a = SpkLinearArgs {
        w: *w,
        x: put(b, x, MemClass::Scratch),
        y,
        add: put(b, &f32_to_bf16_bytes(&add), MemClass::Scratch),
        ctl: put(b, &SpkStepCtl::default().to_bytes(), MemClass::Control),
        epilogue,
        rows: rows as u32,
        row_sel: SPK_ROWS_ALL,
        ..Default::default()
    };
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    b.sync().unwrap();
    let mut out = vec![0u8; rows * n * width];
    b.read(y, &mut out).unwrap();
    out
}

/// A decode window — the sampled row and its drafts — gives every row the bits it has alone
/// (`k_linear_u4_rows`, and `k_linear_u4_batch` above four rows, against `k_linear_u4`): what lets
/// K > 0 verify drafts against the tokens K = 0 emits (G-X1). Shapes: every column split of the model's INT4 matrices (8, 12, 12, 3, 2,
/// 1 with two rounds), blocks that leave warps idle, and one whose staging holds two rows per
/// launch only ([3072 × 6144]). The window also meets the reference.
#[test]
fn a_window_of_rows_is_bit_for_bit_its_rows_alone() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    for (n, k) in [(4096usize, 3072usize), (3072, 1536), (3072, 4096), (12288, 3072), (18432, 3072), (40960, 3072), (3072, 6144)] {
        let t = tiles(n, k);
        let (wc, wr) = (weight(&mut cuda, &t, n, k), weight(&mut refb, &t, n, k));
        for rows in 2..=8usize {
            let x = activations(rows, k, n + rows);
            for (epilogue, name) in EPILOGUES {
                if n > 20000 && epilogue != SPK_EPI_F32 {
                    continue;
                }
                let width = if epilogue == SPK_EPI_F32 { 4 } else { 2 };
                let window = run_window(&mut cuda, &wc, &x, rows, 0, epilogue);
                for r in 0..rows {
                    let alone = run_window(&mut cuda, &wc, &x[r * k * 2..(r + 1) * k * 2], 1, r, epilogue);
                    let got = &window[r * n * width..(r + 1) * n * width];
                    let differing = got.chunks_exact(width).zip(alone.chunks_exact(width)).filter(|(a, b)| a != b).count();
                    assert_eq!(differing, 0, "[{n}x{k}] {name}: row {r} of a window of {rows} differs from the row alone in {differing} of {n} values");
                }
                // The reference is slow, and the rows above are the rows alone, whatever their number.
                if (5..=7).contains(&rows) {
                    continue;
                }
                let reference = run_window(&mut refb, &wr, &x, rows, 0, epilogue);
                let e = rel(&values(&window, epilogue), &values(&reference, epilogue));
                let bound = if epilogue == SPK_EPI_F32 { 1e-5 } else { 2e-3 };
                assert!(e <= bound, "[{n}x{k}] {name}, {rows} rows: rel {e:.3e} > {bound:e}");
            }
        }
    }
}

/// The two orders of a MoE block's tail store the same bits: `shared_w2` with `lat_up` as its
/// addend (`SPK_EPI_ADD_BF16`) and K02 writing the result, or `shared_w2` in f32 beside the routed
/// experts and K02 adding `lat_up` (`SPK_RN_SUM`, the dual-stream order). One K02 grid reads and
/// writes both ways, on the device and on the reference.
#[test]
fn the_late_add_of_k02_stores_what_the_epilogue_of_k03_stores() {
    fn tail<B: Backend>(b: &mut B, t: &[u8], n: usize, k: usize, x: &[u8], rows: usize, late: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let w = weight(b, t, n, k);
        let x = put(b, x, MemClass::Scratch);
        let addend: Vec<f32> = (0..rows * n).map(|i| noise(i + 99) * 0.3).collect();
        let add = put(b, &f32_to_bf16_bytes(&addend), MemClass::Scratch);
        let y = put(b, &vec![0u8; rows * n * 4], MemClass::Scratch);
        let epilogue = if late { SPK_EPI_F32 } else { SPK_EPI_ADD_BF16 };
        let ctl = put(b, &SpkStepCtl::default().to_bytes(), MemClass::Control);
        b.launch(&KernelCall::LinearDecode(&SpkLinearArgs { w, x, y, add, ctl, epilogue, rows: rows as u32, row_sel: SPK_ROWS_ALL, ..Default::default() }))
            .unwrap();
        let streams = put(b, &f32_to_bf16_bytes(&(0..rows * 3 * n).map(|i| noise(i + 7) * 2.0).collect::<Vec<_>>()), MemClass::Scratch);
        let norms = put(b, &f32_to_bf16_bytes(&(0..2 * n).map(|i| 1.0 + noise(i + 3) * 0.2).collect::<Vec<_>>()), MemClass::Scratch);
        let out = put(b, &vec![0u8; 2 * rows * n * 2], MemClass::Scratch);
        b.launch(&KernelCall::ResidNorm(&SpkResidNormArgs {
            streams,
            plain_in: if late { y } else { 0 },
            update: if late { add } else { y },
            out_a: out,
            out_b: out + (rows * n * 2) as u64,
            write_gain: [0.7, 0.2, 0.05],
            retain: [0.95, 0.8, 1.0],
            read_a: [0.5, 0.3, 0.2],
            read_b: [0.1, 0.2, 0.7],
            weight_a: norms,
            weight_b: norms + (n * 2) as u64,
            eps: 1e-6,
            ops: SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B | if late { SPK_RN_SUM } else { 0 },
            rows: rows as u32,
            d_model: n as u32,
        }))
        .unwrap();
        b.sync().unwrap();
        let read = |b: &mut B, at: Dev, bytes: usize| {
            let mut v = vec![0u8; bytes];
            b.read(at, &mut v).unwrap();
            v
        };
        (read(b, streams, rows * 3 * n * 2), read(b, out, 2 * rows * n * 2), read(b, y, rows * n * 2))
    }
    let (n, k) = (3072usize, 4096usize);
    let t = tiles(n, k);
    for rows in [1usize, 3] {
        let x = activations(rows, k, 11 + rows);
        let mut cuda = CudaBackend::new().unwrap();
        let (streams, out, _) = tail(&mut cuda, &t, n, k, &x, rows, false);
        let (s, o, _) = tail(&mut cuda, &t, n, k, &x, rows, true);
        assert!(streams == s && out == o, "{rows} rows: the late add differs from the epilogue's on the device");
        let mut refb = ReferenceBackend::new();
        let (streams, out, _) = tail(&mut refb, &t, n, k, &x, rows, false);
        let (s, o, _) = tail(&mut refb, &t, n, k, &x, rows, true);
        assert!(streams == s && out == o, "{rows} rows: the late add differs from the epilogue's on the reference");
    }
}

/// Rows of a window are staged apart: each has its own fixed point per group, and a non-finite
/// activation poisons its own row only.
#[test]
fn rows_of_a_window_do_not_leak_into_each_other() {
    let mut cuda = CudaBackend::new().unwrap();
    let (n, k) = (3072usize, 1536usize);
    let t = tiles(n, k);
    let w = weight(&mut cuda, &t, n, k);
    let base: Vec<f32> = (0..k).map(|i| noise(i + 31)).collect();
    let mut rows: Vec<Vec<f32>> = vec![base.iter().map(|v| v * 1.3e30).collect(), base.clone(), base.iter().map(|v| v * 7.9e-31).collect()];
    rows[1][k / 2] = f32::NAN;
    let x = f32_to_bf16_bytes(&rows.concat());
    let window = f32_slice(&run_window(&mut cuda, &w, &x, 3, 0, SPK_EPI_F32));
    assert!(window[n..2 * n].iter().all(|v| !v.is_finite()), "the row with a NaN activation must be non-finite throughout");
    for r in [0usize, 2] {
        let alone = f32_slice(&run_window(&mut cuda, &w, &x[r * k * 2..(r + 1) * k * 2], 1, r, SPK_EPI_F32));
        let got = &window[r * n..(r + 1) * n];
        assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| *v != 0.0), "row {r}: degenerate output");
        assert!(got.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()), "row {r} of the window differs from the row alone");
    }
}

/// K13 with the full head: `flags_out`, the argmax, and the indices of the non-finite logits.
fn head<B: Backend>(b: &mut B, n: usize, k: usize, tiles: &[u8], x: &[u8], ops: u32) -> (u32, u32, Vec<usize>) {
    let logits = put(b, &vec![0u8; n * 4], MemClass::Scratch);
    let argmax_out = put(b, &[0u8; 4], MemClass::Scratch);
    let ctl = put(b, &SpkStepCtl::default().to_bytes(), MemClass::Control);
    let a = SpkHeadArgs {
        head: weight(b, tiles, n, k),
        x: put(b, x, MemClass::Scratch),
        logits,
        argmax_out,
        ctl,
        ops,
        rows: 1,
        row_sel: SPK_ROWS_ALL,
        ..Default::default()
    };
    b.launch(&KernelCall::HeadScreen(&a)).unwrap();
    b.sync().unwrap();
    let (mut c, mut am, mut l) = ([0u8; 512], [0u8; 4], vec![0u8; n * 4]);
    b.read(ctl, &mut c).unwrap();
    b.read(argmax_out, &mut am).unwrap();
    b.read(logits, &mut l).unwrap();
    let bad = f32_slice(&l).iter().enumerate().filter(|(_, v)| !v.is_finite()).map(|(i, _)| i).collect();
    (SpkStepCtl::from_bytes(&c).flags_out, u32::from_le_bytes(am), bad)
}

/// K13's finiteness check runs on many blocks unless the argmax is asked for: one non-finite
/// logit must raise NUMERIC_FAULT wherever it is, in both layouts, and a clean row must not. The
/// logit is made infinite through one scale of the packed matrix, so every other row stays finite.
#[test]
fn the_head_flags_one_non_finite_logit_wherever_it_is() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    let (n, k) = (40960usize, 3072usize);
    let clean = tiles(n, k);
    let x = activations(1, k, 17);
    let (f, pick, bad) = head(&mut cuda, n, k, &clean, &x, SPK_HEAD_FULL | SPK_HEAD_ARGMAX);
    let (fr, pick_r, bad_r) = head(&mut refb, n, k, &clean, &x, SPK_HEAD_FULL | SPK_HEAD_ARGMAX);
    assert!(bad.is_empty() && bad_r.is_empty() && f & CTL_NUMERIC_FAULT == 0 && fr & CTL_NUMERIC_FAULT == 0, "a clean head raised a fault");
    assert_eq!(pick, pick_r, "argmax");
    assert_eq!(head(&mut cuda, n, k, &clean, &x, SPK_HEAD_FULL).0 & CTL_NUMERIC_FAULT, 0, "a clean head raised a fault");
    let (stride, scales) = (int4_stride(k as u64) as usize, int4::sub_offsets(k as u64)[1] as usize);
    for row in [0usize, 20_011, n - 1] {
        let mut t = clean.clone();
        let at = row / 16 * stride + scales + row % 16 * 2; // the BF16 scale of (row, group 0)
        t[at..at + 2].copy_from_slice(&0x7F80u16.to_le_bytes());
        let (fr, _, bad_r) = head(&mut refb, n, k, &t, &x, SPK_HEAD_FULL);
        assert!(fr & CTL_NUMERIC_FAULT != 0 && bad_r == [row], "reference: row {row} gave {bad_r:?}, flags {fr:#x}");
        for ops in [SPK_HEAD_FULL, SPK_HEAD_FULL | SPK_HEAD_ARGMAX] {
            let (f, _, bad) = head(&mut cuda, n, k, &t, &x, ops);
            assert!(bad == [row], "device: row {row} gave {bad:?}");
            assert!(f & CTL_NUMERIC_FAULT != 0, "device, ops {ops}: the non-finite logit {row} was not flagged");
        }
    }
}

//! K04 on the device: the blocked GEMM (`k_linear_gemm`) against the reference backend, for the
//! three weight formats it takes, every epilogue, and the edges of its blocking — a last row block
//! with a partial batch, a last tile group with dead warps, a last window with a 32-column tail,
//! scale and zero-point arrays that end inside a line, and more than one slab. The tiny fixture
//! reaches the kernel but none of these edges. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::layouts::{int4_stride, mxfp8_stride};
use sparkplug_core::numerics::{bf16_slice_to_f32, f16_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::formats::{int4, mxfp8};

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(1) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn noise(i: usize) -> f32 {
    ((i.wrapping_mul(2654435761) >> 7) % 20001) as f32 / 10000.0 - 1.0
}

/// Weights of mixed sign whose scale varies by row and by 32-column group.
fn dense(n: usize, k: usize) -> Vec<f32> {
    (0..n * k).map(|i| noise(i) * 0.05 * (1.0 + (i / k % 7) as f32) * (1.0 + (i % k / 32 % 3) as f32)).collect()
}

#[derive(Clone, Copy, Debug)]
enum Fmt {
    Int4,
    Mxfp8,
    Bf16,
}

fn pack(fmt: Fmt, n: usize, k: usize) -> Vec<u8> {
    let w = dense(n, k);
    match fmt {
        Fmt::Int4 => int4::pack(&int4::quantize(&w, n, k)),
        Fmt::Mxfp8 => mxfp8::pack(&mxfp8::online(&w, n, k)),
        Fmt::Bf16 => f32_to_bf16_bytes(&w),
    }
}

fn weight<B: Backend>(b: &mut B, fmt: Fmt, bytes: &[u8], n: usize, k: usize) -> SpkWeight {
    let (format, stride_bytes, sub_offsets) = match fmt {
        Fmt::Int4 => (TensorFormat::Int4G32T16, int4_stride(k as u64), int4::sub_offsets(k as u64)),
        Fmt::Mxfp8 => (TensorFormat::Mxfp8T16, mxfp8_stride(k as u64), mxfp8::sub_offsets(k as u64)),
        Fmt::Bf16 => (TensorFormat::RawBf16, 0, [0; 4]),
    };
    SpkWeight {
        dev: put(b, bytes, MemClass::Scratch),
        bytes: bytes.len() as u64,
        format: format as u16 as u32,
        n: n as u32,
        k: k as u32,
        group: 32,
        tile_rows: 16,
        stride_bytes,
        sub_offsets,
        ..Default::default()
    }
}

const SIGN_MASK: u64 = 0x9E37_79B9_7F4A_7C15;

/// `[rows, n]` as stored, through K04.
fn run<B: Backend>(b: &mut B, fmt: Fmt, bytes: &[u8], n: usize, k: usize, rows: usize, epilogue: u32) -> Vec<f32> {
    let w = weight(b, fmt, bytes, n, k);
    let width = if epilogue == SPK_EPI_F32 { 4 } else { 2 };
    let x: Vec<f32> = (0..rows * k).map(|i| noise(i + 7 * n) * if i % 97 == 3 { 40.0 } else { 1.0 }).collect();
    let add: Vec<f32> = (0..rows * n).map(|i| noise(i + 99) * 3.0).collect();
    let y = put(b, &vec![0u8; rows * n * width], MemClass::Scratch);
    let a = SpkLinearArgs {
        w,
        x: put(b, &f32_to_bf16_bytes(&x), MemClass::Scratch),
        y,
        add: put(b, &f32_to_bf16_bytes(&add), MemClass::Scratch),
        wht_sign_mask: SIGN_MASK,
        epilogue,
        rows: rows as u32,
        row_sel: SPK_ROWS_ALL,
        ..Default::default()
    };
    b.launch(&KernelCall::LinearPrefill(&a)).unwrap();
    b.sync().unwrap();
    let mut out = vec![0u8; rows * n * width];
    b.read(y, &mut out).unwrap();
    match epilogue {
        SPK_EPI_F32 => f32_slice(&out),
        SPK_EPI_HALF | SPK_EPI_WHT64_HALF => out.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        _ => bf16_slice_to_f32(&out),
    }
}

/// The largest relative error of a row, `‖y − r‖ / ‖r‖`.
fn worst_row(y: &[f32], r: &[f32], n: usize) -> f64 {
    y.chunks(n)
        .zip(r.chunks(n))
        .map(|(a, b)| {
            let num: f64 = a.iter().zip(b).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum();
            let den: f64 = b.iter().map(|q| (*q as f64).powi(2)).sum();
            if den == 0.0 {
                num.sqrt()
            } else {
                (num / den).sqrt()
            }
        })
        .fold(0.0, f64::max)
}

const EPILOGUES: [(u32, &str); 6] = [
    (SPK_EPI_F32, "f32"),
    (SPK_EPI_NONE, "bf16"),
    (SPK_EPI_CLAMPED_RELU2_BF16, "relu2"),
    (SPK_EPI_ADD_BF16, "add"),
    (SPK_EPI_HALF, "half"),
    (SPK_EPI_WHT64_HALF, "wht64"),
];

fn check(cuda: &mut CudaBackend, refb: &mut ReferenceBackend, fmt: Fmt, n: usize, k: usize, rows: usize, epilogues: &[(u32, &str)]) {
    let bytes = pack(fmt, n, k);
    for &(epilogue, name) in epilogues {
        let (y, r) = (run(cuda, fmt, &bytes, n, k, rows, epilogue), run(refb, fmt, &bytes, n, k, rows, epilogue));
        let e = worst_row(&y, &r, n);
        println!("K04 {fmt:?} [{n}x{k}] {rows} rows {name}: worst row rel {e:.3e}");
        assert!(r.iter().all(|v| v.is_finite()) && r.chunks(n).all(|row| row.iter().any(|v| *v != 0.0)), "{fmt:?} [{n}x{k}] {name}: degenerate reference");
        // CUDA_KERNELS.md §6.1 asks K04 for rel ≤ 2e-3. The operands are exact, so the FP32 output is
        // held to 1e-5 per row; stored BF16/FP16 values then differ by rounding flips only.
        let bound = if epilogue == SPK_EPI_F32 { 1e-5 } else { 2e-3 };
        assert!(e <= bound, "{fmt:?} [{n}x{k}] {rows} rows {name}: rel {e:.3e} > {bound:e}");
    }
}

/// 68 tiles (two full tile groups and one of 20), 19 groups (a window of 256 columns, one of 256
/// and one of 96: a 64-column chunk and a 32-column tail; scale lines of 4 groups and zero-point
/// lines of 16 that end inside a line), 205 rows (two full row blocks and one of 13: a full batch
/// and one of 5 rows).
#[test]
fn every_format_and_epilogue_meets_the_reference_at_the_edges_of_the_blocking() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    let (n, k, rows) = (1088usize, 608usize, 205usize);
    check(&mut cuda, &mut refb, Fmt::Int4, n, k, rows, &EPILOGUES);
    check(&mut cuda, &mut refb, Fmt::Mxfp8, n, k, rows, &EPILOGUES);
    check(&mut cuda, &mut refb, Fmt::Bf16, n, k, rows, &EPILOGUES);
}

/// Row counts around the batch and block sizes, on one tile group and on a single tile.
#[test]
fn row_counts_around_a_batch_and_a_block() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    for rows in [9usize, 16, 95, 96, 97] {
        check(&mut cuda, &mut refb, Fmt::Int4, 384, 96, rows, &EPILOGUES[..2]);
        check(&mut cuda, &mut refb, Fmt::Mxfp8, 16, 224, rows, &EPILOGUES[..2]);
    }
}

/// K = 12288 puts 480 rows in a slab: 500 rows are two slabs, the second of one short block.
#[test]
fn more_than_one_slab() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    check(&mut cuda, &mut refb, Fmt::Int4, 32, 12288, 500, &EPILOGUES[..1]);
}

/// A model shape at full width: the dense MLP's first matrix over 100 rows.
#[test]
fn a_model_shape() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    check(&mut cuda, &mut refb, Fmt::Int4, 3072, 1536, 100, &EPILOGUES[..1]);
    check(&mut cuda, &mut refb, Fmt::Mxfp8, 768, 3072, 100, &EPILOGUES[5..]);
}

/// A non-finite activation or weight scale poisons the outputs it reaches and no others.
#[test]
fn non_finite_values_stay_where_the_reference_puts_them() {
    let mut cuda = CudaBackend::new().unwrap();
    let mut refb = ReferenceBackend::new();
    let (n, k, rows) = (400usize, 352usize, 30usize);
    for fmt in [Fmt::Int4, Fmt::Mxfp8, Fmt::Bf16] {
        let mut bytes = pack(fmt, n, k);
        // One output row's weights: the scale of (row 37, group 2), or a raw BF16 weight of row 37.
        match fmt {
            Fmt::Int4 => {
                let at = 37 / 16 * int4_stride(k as u64) as usize + int4::sub_offsets(k as u64)[1] as usize + 2 * 32 + 37 % 16 * 2;
                bytes[at..at + 2].copy_from_slice(&0x7F80u16.to_le_bytes());
            }
            Fmt::Mxfp8 => {
                let at = 37 / 16 * mxfp8_stride(k as u64) as usize + mxfp8::sub_offsets(k as u64)[1] as usize + 2 * 16 + 37 % 16;
                bytes[at] = 255;
            }
            Fmt::Bf16 => {
                let at = (37 * k + 70) * 2;
                bytes[at..at + 2].copy_from_slice(&0x7FC0u16.to_le_bytes());
            }
        }
        let (y, r) = (run(&mut cuda, fmt, &bytes, n, k, rows, SPK_EPI_F32), run(&mut refb, fmt, &bytes, n, k, rows, SPK_EPI_F32));
        for (i, (a, b)) in y.iter().zip(&r).enumerate() {
            assert_eq!(a.is_finite(), b.is_finite(), "{fmt:?}: output ({}, {}) is {a} on the device and {b} on the reference", i / n, i % n);
        }
        assert!(r.iter().enumerate().all(|(i, v)| v.is_finite() == (i % n != 37)), "{fmt:?}: the reference did not poison row 37 alone");
    }
}

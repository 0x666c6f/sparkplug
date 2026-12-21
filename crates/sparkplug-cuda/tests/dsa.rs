//! K11/K12 on the device at NemoChonk-Nano's DSA geometry (16 query heads of 256, indexer 4 × 128,
//! top-k 2,048, d_model 3072) with more positions than the top-k: KV rows, indexer keys and the
//! selection are bit-exact against the reference backend, the attention output meets
//! CUDA_KERNELS.md §6.1. The mixer inputs repeat with period 61, so indexer scores tie in groups
//! of about 38 positions and the threshold always falls inside a tie (the higher position wins).
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{
    Backend, Dev, KernelCall, MemClass, SpkDsaIndexArgs, SpkSlotView, SpkSmqaArgs, SpkStepCtl, SpkWeight, SPK_DSA_APPEND, SPK_DSA_TOPK, SPK_ROWS_ALL,
};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;

const QH: u32 = 16;
const HD: u32 = 256;
const IH: u32 = 4;
const IDIM: u32 = 128;
const TOPK: u32 = 2048;
const D: usize = 3072;
const ROWS: usize = 2304;
const CAPACITY: u64 = 2560;
/// Rows attended in the test (the reference's attention is slow): the last ones, which select.
const ATTEND: usize = 6;
const SCORE_ROWS: u32 = 64;

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn read<B: Backend>(b: &mut B, at: Dev, n: u64) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n as usize];
    b.read(at, &mut v).unwrap();
    v
}

struct Run {
    kv_rows: Vec<u8>,
    index_keys: Vec<u8>,
    head_w: Vec<u8>,
    x_ln: Vec<u8>,
    sel: Vec<u8>,
    attn: Vec<u8>,
}

/// Prefill-style: append all rows, select for all rows, attend for the last `ATTEND`; then one
/// decode-style step (position from the control block) appended at the end.
fn run<B: Backend>(b: &mut B) -> Run {
    let f = |i: usize, s: f32| ((i.wrapping_mul(2654435761)) % 1000) as f32 / 1000.0 * s - s / 2.0;
    let bf = |b: &mut B, v: Vec<f32>| put(b, &f32_to_bf16_bytes(&v), MemClass::Scratch);
    let rows = ROWS + 1; // the last row is the decode step
    let qkv_w = ((QH + 2) * HD) as usize;
    let qkv = bf(b, (0..rows * qkv_w).map(|i| f(i, 4.0)).collect());
    let x = bf(b, (0..rows * D).map(|i| f((i / D % 61) * D + i % D + 7, 2.0)).collect());
    let q_idx = bf(b, (0..rows * (IH * IDIM) as usize).map(|i| f(i + 3, 2.0)).collect());
    let wk_wp_bytes = f32_to_bf16_bytes(&(0..(IDIM + IH) as usize * D).map(|i| f(i + 5, 0.2)).collect::<Vec<_>>());
    let wk_wp_dev = put(b, &wk_wp_bytes, MemClass::Scratch);
    let wk_wp =
        SpkWeight { dev: wk_wp_dev, bytes: wk_wp_bytes.len() as u64, format: TensorFormat::RawBf16 as u32, n: IDIM + IH, k: D as u32, ..Default::default() };
    let q_norm = bf(b, (0..2 * D).map(|i| if i < D { 1.0 + f(i, 0.2) } else { f(i, 0.1) }).collect());
    let k_norm = bf(b, (0..2 * IDIM as usize).map(|i| if i < IDIM as usize { 1.0 + f(i + 1, 0.2) } else { f(i + 1, 0.1) }).collect());
    let (kvb, ikb) = (kv_row_bytes(HD) as u64, index_key_bytes(IDIM) as u64);
    let kv = put(b, &vec![0u8; (CAPACITY * kvb) as usize], MemClass::State);
    let ik = put(b, &vec![0u8; (CAPACITY * ikb) as usize], MemClass::State);
    let mut sv = SpkSlotView { capacity_tokens: CAPACITY, kv_layers: 1, ..Default::default() };
    sv.kv_rows[0] = kv;
    sv.index_keys[0] = ik;
    let slot = put(b, &sv.to_bytes(), MemClass::Control);
    let ctl = put(b, &SpkStepCtl { position: ROWS as u64, ..Default::default() }.to_bytes(), MemClass::Control);
    let head_w = put(b, &vec![0u8; rows * IH as usize * 4], MemClass::Scratch);
    let x_ln = put(b, &vec![0u8; rows * D * 2], MemClass::Scratch);
    let sel = put(b, &vec![0u8; rows * TOPK as usize * 4], MemClass::Scratch);
    let scores = put(b, &vec![0u8; (SCORE_ROWS as u64 * CAPACITY * 4) as usize], MemClass::Scratch);
    let attn_row = (QH * HD) as u64 * 2;
    let attn = put(b, &vec![0u8; ((ATTEND + 1) as u64 * attn_row) as usize], MemClass::Scratch);
    let idx = SpkDsaIndexArgs {
        qkv,
        x,
        q_idx,
        wk_wp,
        q_norm,
        k_norm,
        head_w,
        x_ln,
        sel,
        ctl,
        slot,
        start_position: 0,
        ops: SPK_DSA_APPEND,
        rows: ROWS as u32,
        kv_layer: 0,
        topk: TOPK,
        from_ctl: 0,
        row_sel: SPK_ROWS_ALL,
        q_heads: QH,
        head_dim: HD,
        idx_heads: IH,
        idx_dim: IDIM,
        scores,
        scores_stride: CAPACITY as u32,
        scores_rows: SCORE_ROWS,
    };
    b.launch(&KernelCall::DsaIndex(&idx)).unwrap();
    b.launch(&KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..idx })).unwrap();
    let first = (ROWS - ATTEND) as u64;
    let att = SpkSmqaArgs {
        qkv: qkv + first * qkv_w as u64 * 2,
        sel: sel + first * TOPK as u64 * 4,
        out: attn,
        ctl,
        slot,
        rows: ATTEND as u32,
        kv_layer: 0,
        heads: QH,
        head_dim: HD,
        topk: TOPK,
        row_sel: SPK_ROWS_ALL,
    };
    b.launch(&KernelCall::SmqaAttend(&att)).unwrap();
    // The decode step: one row at ctl.position, its buffers at row index ROWS.
    let r = ROWS as u64;
    let step = SpkDsaIndexArgs {
        qkv: qkv + r * qkv_w as u64 * 2,
        x: x + r * D as u64 * 2,
        q_idx: q_idx + r * (IH * IDIM) as u64 * 2,
        head_w: head_w + r * IH as u64 * 4,
        x_ln: x_ln + r * D as u64 * 2,
        sel: sel + r * TOPK as u64 * 4,
        rows: 1,
        from_ctl: 1,
        ..idx
    };
    b.launch(&KernelCall::DsaIndex(&step)).unwrap();
    b.launch(&KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..step })).unwrap();
    let att = SpkSmqaArgs { qkv: step.qkv, sel: step.sel, out: attn + ATTEND as u64 * attn_row, rows: 1, ..att };
    b.launch(&KernelCall::SmqaAttend(&att)).unwrap();
    Run {
        kv_rows: read(b, kv, rows as u64 * kvb),
        index_keys: read(b, ik, rows as u64 * ikb),
        head_w: read(b, head_w, rows as u64 * IH as u64 * 4),
        x_ln: read(b, x_ln, (rows * D * 2) as u64),
        sel: read(b, sel, rows as u64 * TOPK as u64 * 4),
        attn: read(b, attn, (ATTEND + 1) as u64 * attn_row),
    }
}

fn rel(got: &[u8], want: &[u8]) -> f64 {
    let (g, w) = (bf16_slice_to_f32(got), bf16_slice_to_f32(want));
    let (mut d2, mut w2) = (0f64, 0f64);
    for (&g, &w) in g.iter().zip(&w) {
        assert!(g.is_finite() && w.is_finite());
        d2 += (g as f64 - w as f64).powi(2);
        w2 += (w as f64).powi(2);
    }
    assert!(w2 > 0.0);
    (d2 / w2).sqrt()
}

#[test]
fn append_and_selection_are_exact_and_attention_meets_its_tolerance_at_model_geometry() {
    let got = run(&mut CudaBackend::new().expect("backend"));
    let want = run(&mut ReferenceBackend::new());
    assert!(got.kv_rows == want.kv_rows, "KV rows differ");
    assert!(got.index_keys == want.index_keys, "indexer keys differ");
    assert!(got.head_w == want.head_w, "head weights differ");
    let sel = |r: &Run, row: usize| -> Vec<i32> {
        r.sel[row * TOPK as usize * 4..(row + 1) * TOPK as usize * 4].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let differing: Vec<usize> = (0..=ROWS).filter(|&r| sel(&got, r) != sel(&want, r)).collect();
    assert!(differing.is_empty(), "selection differs on {} rows, first {}", differing.len(), differing[0]);
    // The test selects: the last rows see more than top-k positions and drop some.
    let last = sel(&want, ROWS);
    assert!(last.iter().all(|&s| s >= 0) && last.windows(2).all(|w| w[0] < w[1]) && (last[TOPK as usize - 1] as usize) < ROWS + 1);
    assert!(sel(&want, 100)[..101].iter().enumerate().all(|(i, &s)| s == i as i32) && sel(&want, 100)[101] == -1);
    let (x_ln, attn) = (rel(&got.x_ln, &want.x_ln), rel(&got.attn, &want.attn));
    eprintln!("K11/K12 at model geometry, {} positions: KV rows, indexer keys, head weights and selection exact; x_ln rel {x_ln:.3e} as stored; attention rel {attn:.3e} ({} rows)", ROWS + 1, ATTEND + 1);
    assert!(x_ln <= 1e-4 && attn <= 1e-4);
}

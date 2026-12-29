//! K11/K12 on the device at NemoChonk-Nano's DSA geometry (16 query heads of 256, indexer 4 × 128,
//! top-k 2,048, d_model 3072) with more positions than the top-k: KV rows, indexer keys and the
//! selection are bit-exact against the reference backend, the attention output meets
//! CUDA_KERNELS.md §6.1. The mixer inputs repeat with period 61, so indexer scores tie in groups
//! of about 38 positions and the threshold always falls inside a tie (the higher position wins).
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{
    smqa_parts_floats, Backend, Dev, KernelCall, MemClass, SpkDsaIndexArgs, SpkSlotView, SpkSmqaArgs, SpkStepCtl, SpkWeight, SPK_DSA_APPEND, SPK_DSA_EXTEND,
    SPK_DSA_EXTRA, SPK_DSA_TOPK, SPK_KV_PAGE_SHIFT, SPK_KV_PAGE_UNMAPPED, SPK_ROWS_ALL,
};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::shadow::ShadowBackend;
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
    /// The same attention with the scratch that lets the device split a row over blocks.
    attn_split: Vec<u8>,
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
    let attn_split = put(b, &vec![0u8; ((ATTEND + 1) as u64 * attn_row) as usize], MemClass::Scratch);
    // Room for 16 blocks per row of the prefill-style call and for one block per chunk of the step.
    let parts_floats = smqa_parts_floats(ATTEND as u32, 16, QH, HD).max(smqa_parts_floats(1, TOPK.div_ceil(32), QH, HD)) as u32;
    let parts = put(b, &vec![0u8; parts_floats as usize * 4], MemClass::Scratch);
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
        ..Default::default()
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
        ..Default::default()
    };
    b.launch(&KernelCall::SmqaAttend(&att)).unwrap();
    b.launch(&KernelCall::SmqaAttend(&SpkSmqaArgs { out: attn_split, parts, parts_floats, ..att })).unwrap();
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
    b.launch(&KernelCall::SmqaAttend(&SpkSmqaArgs { out: attn_split + ATTEND as u64 * attn_row, parts, parts_floats, ..att })).unwrap();
    Run {
        kv_rows: read(b, kv, rows as u64 * kvb),
        index_keys: read(b, ik, rows as u64 * ikb),
        head_w: read(b, head_w, rows as u64 * IH as u64 * 4),
        x_ln: read(b, x_ln, (rows * D * 2) as u64),
        sel: read(b, sel, rows as u64 * TOPK as u64 * 4),
        attn: read(b, attn, (ATTEND + 1) as u64 * attn_row),
        attn_split: read(b, attn_split, (ATTEND + 1) as u64 * attn_row),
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
    assert!(want.attn == want.attn_split, "the reference ignores the scratch");
    let (x_ln, attn, split) = (rel(&got.x_ln, &want.x_ln), rel(&got.attn, &want.attn), rel(&got.attn_split, &want.attn));
    eprintln!(
        "K11/K12 at model geometry, {} positions: KV rows, indexer keys, head weights and selection exact; x_ln rel {x_ln:.3e} as stored; attention rel {attn:.3e} one block per row, {split:.3e} split over blocks ({} rows)",
        ROWS + 1,
        ATTEND + 1
    );
    assert!(x_ln <= 1e-4 && attn <= 1e-4 && split <= 1e-4);
}

#[path = "common/scan_scores.rs"]
mod scan_scores;

/// The scores of K11's scan, which the selection only shows where it falls between two of them: for every
/// number of rows one copy of the keys serves, `Σ_h w'[h] · relu(q[h] · key)` with the products added in
/// their order, as the reference backend adds them. Keys of any code, their scales up to 2^12 apart; the
/// last geometry leaves shared memory for fewer rows a copy than an entry has.
#[test]
fn the_scores_of_the_scan_are_the_references_sums() {
    scan_scores::check(
        || CudaBackend::new().expect("backend"),
        put,
        |b, args| {
            b.launch(&KernelCall::DsaIndex(args)).unwrap();
            read(b, args.scores, u64::from(args.rows) * u64::from(args.scores_stride) * 4)
        },
    );
}

/// The scan of a prefill pass (`k_dsa_scan_rows`: tiles of rows and positions, for whole groups of rows whose
/// positions the host knows) writes the scores the scan of a step writes, bit for bit: one call over the rows of a
/// pass against the same rows as an entry whose position the control block holds, with keys of every code, NaN
/// among them. The pass begins below the top-k, so that its first rows score nothing, and ends past the slot's
/// capacity, so that its last rows score nothing either and no key behind the slot is read.
#[test]
fn the_scan_of_a_prefill_pass_writes_the_scores_of_a_steps_scan() {
    const TOPK: usize = 512;
    const CAPACITY: usize = 900;
    const STRIDE: usize = 1024;
    let h = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    let noise = |i: usize| (h(i) % 2001) as f32 / 1000.0 - 1.0;
    let (idim, ih, ikb) = (128usize, 4usize, index_key_bytes(128) as usize);
    let mut b = CudaBackend::new().expect("backend");
    let mut keys: Vec<u8> = (0..CAPACITY * ikb).map(|i| h(i) as u8).collect();
    for (r, rec) in keys.chunks_exact_mut(ikb).enumerate() {
        if r % 50 != 0 {
            rec[..idim].iter_mut().filter(|c| **c & 0x7F == 0x7F).for_each(|c| *c ^= 1);
        }
        rec[idim..].copy_from_slice(&2f32.powi(-((h(r + 5) % 13) as i32)).to_le_bytes());
    }
    let mut sv = SpkSlotView { capacity_tokens: CAPACITY as u64, kv_layers: 1, ..Default::default() };
    sv.index_keys[0] = put(&mut b, &keys, MemClass::State);
    let slot = put(&mut b, &sv.to_bytes(), MemClass::Control);
    // Groups of 32 rows, one that ends inside a tile, and more than one group a call.
    for (start, rows, group) in [(500usize, 32usize, 32usize), (505, 61, 64), (480, 200, 64), (860, 64, 64), (0, 100, 64)] {
        let q: Vec<f32> = (0..rows * ih * idim).map(|i| noise(i + 11) * 2f32.powi((h(i + 3) % 9) as i32 - 4)).collect();
        let w: Vec<u8> = (0..rows * ih).flat_map(|i| (0.05 * noise(i + 29)).to_le_bytes()).collect();
        let unset = 0x7FC0_1234u32.to_le_bytes();
        let args = SpkDsaIndexArgs {
            q_idx: put(&mut b, &f32_to_bf16_bytes(&q), MemClass::Scratch),
            head_w: put(&mut b, &w, MemClass::Scratch),
            sel: put(&mut b, &vec![0u8; rows * TOPK * 4], MemClass::Scratch),
            scores: put(&mut b, &unset.repeat(group * STRIDE), MemClass::Scratch),
            scores_stride: STRIDE as u32,
            scores_rows: group as u32,
            ctl: put(&mut b, &SpkStepCtl { position: start as u64, ..Default::default() }.to_bytes(), MemClass::Control),
            slot,
            start_position: start as u64,
            ops: SPK_DSA_TOPK,
            rows: rows as u32,
            topk: TOPK as u32,
            row_sel: SPK_ROWS_ALL,
            q_heads: QH,
            head_dim: HD,
            idx_heads: ih as u32,
            idx_dim: idim as u32,
            ..Default::default()
        };
        let mut both = [true, false].map(|pass| {
            b.write(args.scores, &unset.repeat(group * STRIDE)).unwrap();
            let missing = if pass { -2i32 } else { -3 };
            b.write(args.sel, &missing.to_le_bytes().repeat(rows * TOPK)).unwrap();
            // A step's position comes from the control block, and the rows are counted from there.
            let a = if pass { args } else { SpkDsaIndexArgs { from_ctl: 1, start_position: 0, ..args } };
            b.launch(&KernelCall::DsaIndex(&a)).unwrap();
            (read(&mut b, args.scores, (group * STRIDE * 4) as u64), read(&mut b, args.sel, (rows * TOPK * 4) as u64))
        });
        let (scores, sel) = std::mem::take(&mut both[0]);
        assert!(sel == both[1].1, "{rows} rows from {start}: the selections differ");
        let differ: Vec<usize> = scores.chunks_exact(4).zip(both[1].0.chunks_exact(4)).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
        assert!(
            differ.is_empty(),
            "{rows} rows from {start}: {} scores differ, the first of row {} for position {}",
            differ.len(),
            differ[0] / STRIDE,
            differ[0] % STRIDE
        );
        // The scratch holds the last group of rows; which of them score is the contract's.
        let last = (rows - 1) / group * group;
        for r in last..rows {
            let visible = start + r + 1;
            let scored = scores[(r - last) * STRIDE * 4..][..STRIDE * 4].chunks_exact(4).filter(|v| **v != unset).count();
            assert_eq!(scored, if visible > TOPK && visible <= CAPACITY { visible } else { 0 }, "{rows} rows from {start}: scores of row {r}");
        }
    }
}

/// K12 on selections the top-k never produces but the contract allows — holes, any order, a
/// last chunk that is not full, a row with a single position — at head dimensions that leave the
/// kernel's slices and scale groups partly empty and put KV rows at every offset of a line. The
/// shadow backend runs each launch on the device and on the reference and judges the output.
#[test]
fn attention_takes_any_selection_at_any_geometry() {
    let h = |i: u64| i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    for (case, &(heads, hd, topk, capacity)) in [(5u32, 20u32, 70u32, 200u64), (16, 200, 100, 300), (3, 256, 33, 64), (16, 128, 64, 4096)].iter().enumerate() {
        let (mut b, parity) = ShadowBackend::new().expect("backend");
        let kvb = kv_row_bytes(hd) as u64;
        let groups = hd.div_ceil(128) as usize;
        // KV rows: any E4M3 code but the two NaNs, power-of-two scales of different sizes.
        let mut kv = vec![0u8; (capacity * kvb) as usize];
        for (s, row) in kv.chunks_exact_mut(kvb as usize).enumerate() {
            for (c, byte) in row[..2 * hd as usize].iter_mut().enumerate() {
                let v = (h((case * 1_000_003 + s * 4099 + c) as u64) % 256) as u8;
                *byte = if v & 0x7F == 0x7F { v & 0xF3 } else { v };
            }
            for g in 0..2 * groups {
                let scale = 2f32.powi((h((s * 31 + g + 7 * case) as u64) % 5) as i32 - 9);
                row[2 * hd as usize + 4 * g..2 * hd as usize + 4 * g + 4].copy_from_slice(&scale.to_le_bytes());
            }
        }
        let kv = put(&mut b, &kv, MemClass::State);
        let mut sv = SpkSlotView { capacity_tokens: capacity, kv_layers: 1, ..Default::default() };
        sv.kv_rows[0] = kv;
        let slot = put(&mut b, &sv.to_bytes(), MemClass::Control);
        let rows = 4u32;
        let qkv_w = ((heads + 2) * hd) as usize;
        let q: Vec<f32> = (0..rows as usize * qkv_w).map(|i| (h((i + 17 * case) as u64) % 2001) as f32 / 1000.0 - 1.0).collect();
        let qkv = put(&mut b, &f32_to_bf16_bytes(&q), MemClass::Scratch);
        // Row 0: every entry, in a scrambled order. Row 1: holes. Row 2: one position, in the last
        // entry. Row 3: the first chunk empty.
        let mut sel = vec![-1i32; (rows * topk) as usize];
        for i in 0..topk as usize {
            let pos = |salt: usize| (h((i * 7919 + salt) as u64) % capacity) as i32;
            sel[i] = pos(1 + case);
            if i % 3 != 1 {
                sel[topk as usize + i] = pos(2 + case);
            }
            if i >= 32 {
                sel[3 * topk as usize + i] = pos(3 + case);
            }
        }
        sel[3 * topk as usize - 1] = (capacity - 1) as i32;
        let sel = put(&mut b, &sel.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>(), MemClass::Scratch);
        let out_bytes = (rows * heads * hd * 2) as usize;
        let out = put(&mut b, &vec![0u8; out_bytes], MemClass::Scratch);
        let chunks = topk.div_ceil(32);
        let parts_floats = smqa_parts_floats(rows, chunks, heads, hd) as u32;
        let parts = put(&mut b, &vec![0u8; parts_floats as usize * 4], MemClass::Scratch);
        let att = SpkSmqaArgs { qkv, sel, out, slot, rows, kv_layer: 0, heads, head_dim: hd, topk, row_sel: SPK_ROWS_ALL, ..Default::default() };
        // One block per row; one block per chunk; and a scratch that only holds two blocks per row.
        let poison = vec![0xff; out_bytes];
        for a in [att, SpkSmqaArgs { parts, parts_floats, ..att }, SpkSmqaArgs { parts, parts_floats: smqa_parts_floats(rows, 2, heads, hd) as u32, ..att }] {
            b.write(out, &poison).unwrap();
            b.launch(&KernelCall::SmqaAttend(&a)).unwrap();
        }
        // One row alone, as a decode step launches it.
        b.write(out, &poison[..out_bytes / rows as usize]).unwrap();
        b.launch(&KernelCall::SmqaAttend(&SpkSmqaArgs { qkv: qkv + qkv_w as u64 * 2, sel: sel + topk as u64 * 4, rows: 1, parts, parts_floats, ..att }))
            .unwrap();
        let got = bf16_slice_to_f32(&read(&mut b, out, out_bytes as u64));
        assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v != 0.0));
        let rep = parity.snapshot();
        eprintln!("heads {heads}, head_dim {hd}, top-k {topk}:\n{}", rep.table());
        assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
        assert!(rep.reference_only().is_empty() && rep.families.get("K12").is_some_and(|f| f.launches == 4));
    }
}

/// `SPK_DSA_EXTEND` for one entry and for two, from a context that top-k holds and from a longer one,
/// whichever row of the window was committed: the KV row and the extended selection are the
/// reference's, and K12 attends to the selection, a chunk longer than top-k, within its tolerance.
#[test]
fn an_extended_selection_is_exact_and_can_be_attended_to() {
    const WINDOW: usize = 3;
    let h = |i: u64| i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    let bytes = |v: &[i32]| v.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>();
    let (mut b, parity) = ShadowBackend::new().expect("backend");
    let (kvb, qkv_w, slots) = (kv_row_bytes(HD) as usize, ((QH + 2) * HD) as usize, TOPK + SPK_DSA_EXTRA);
    let qkv: Vec<f32> = (0..2 * qkv_w).map(|i| (h(i as u64) % 2001) as f32 / 1000.0 - 1.0).collect();
    let qkv = put(&mut b, &f32_to_bf16_bytes(&qkv), MemClass::Scratch);
    // Each entry's context, the row its window committed, and what the rows of the window selected:
    // all of a short context; of a long one TOPK positions with a gap at another place in every row.
    let entries = [(700u64, 2u32), (CAPACITY - 8, 0)];
    let (mut from, mut ctls, mut views) = (vec![], vec![], vec![]);
    for (e, &(context, commit_row)) in entries.iter().enumerate() {
        for r in 0..WINDOW {
            let gap = context.saturating_sub(TOPK as u64) as i32;
            from.extend((0..TOPK as i32).map(|i| {
                if i as u64 >= context {
                    -1
                } else if i < 100 * (1 + r as i32) {
                    i
                } else {
                    i + gap
                }
            }));
        }
        let mut kv: Vec<u8> = (0..CAPACITY as usize * kvb).map(|i| h((i + e) as u64) as u8 & 0xF7).collect();
        for row in kv.chunks_exact_mut(kvb) {
            row[2 * HD as usize..].chunks_exact_mut(4).for_each(|s| s.copy_from_slice(&0.0078125f32.to_le_bytes()));
        }
        let mut view = SpkSlotView { capacity_tokens: CAPACITY, kv_layers: 1, ..Default::default() };
        view.kv_rows[0] = put(&mut b, &kv, MemClass::State);
        views.extend(view.to_bytes());
        ctls.extend(SpkStepCtl { position: context, commit_row, ..Default::default() }.to_bytes());
    }
    let (from, ctl, slot) = (put(&mut b, &bytes(&from), MemClass::Scratch), put(&mut b, &ctls, MemClass::Control), put(&mut b, &views, MemClass::Control));
    let sel = put(&mut b, &vec![0u8; 2 * slots as usize * 4], MemClass::Scratch);
    let out = put(&mut b, &vec![0u8; 2 * (QH * HD) as usize * 2], MemClass::Scratch);
    let parts_floats = smqa_parts_floats(2, slots.div_ceil(32), QH, HD) as u32;
    let parts = put(&mut b, &vec![0u8; parts_floats as usize * 4], MemClass::Scratch);
    let mut calls = 0;
    // Both entries in one call, then each alone.
    for (first, rows, entry_rows) in [(0u64, 2u32, 1u32), (0, 1, 0), (1, 1, 0)] {
        let (qkv, sel) = (qkv + first * qkv_w as u64 * 2, sel + first * slots as u64 * 4);
        let (ctl, slot) = (ctl + first * SpkStepCtl::BYTES as u64, slot + first * SpkSlotView::BYTES as u64);
        for pass in [1u64, 2, 7] {
            let extend = SpkDsaIndexArgs {
                qkv,
                x: from + first * (WINDOW as u64 * TOPK as u64) * 4,
                sel,
                ctl,
                slot,
                start_position: pass - 1,
                ops: SPK_DSA_EXTEND,
                rows,
                topk: TOPK,
                from_ctl: 1,
                row_sel: SPK_ROWS_ALL,
                q_heads: QH,
                head_dim: HD,
                idx_heads: IH,
                idx_dim: IDIM,
                entry_rows,
                window: WINDOW as u32,
                ..Default::default()
            };
            b.launch(&KernelCall::DsaIndex(&extend)).unwrap();
            let att = SpkSmqaArgs {
                qkv,
                sel,
                out,
                slot,
                rows,
                heads: QH,
                head_dim: HD,
                topk: slots,
                row_sel: SPK_ROWS_ALL,
                parts,
                parts_floats,
                entry_rows,
                ..Default::default()
            };
            b.launch(&KernelCall::SmqaAttend(&att)).unwrap();
            calls += 1;
            for e in 0..rows as usize {
                let (context, _) = entries[first as usize + e];
                let got = read(&mut b, sel + (e * slots as usize * 4) as u64, slots as u64 * 4);
                let got: Vec<i32> = got.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).filter(|&p| p >= 0).collect();
                assert_eq!(got.len() as u64, context.min(TOPK as u64) + pass, "entry {e}, pass {pass}");
                assert!(got.windows(2).all(|w| w[0] < w[1]) && got.ends_with(&(0..pass).map(|i| (context + i) as i32).collect::<Vec<_>>()));
            }
        }
    }
    let rep = parity.snapshot();
    eprintln!("{}", rep.table());
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    assert!(rep.reference_only().is_empty() && ["K11", "K12"].iter().all(|f| rep.families.get(*f).is_some_and(|f| f.launches == calls)));
}

/// The rows of a window share a copy of the keys, up to four of them. Each has the scores it has as a step of its own, bit for
/// bit, at contexts of fewer items than the scan has blocks and of more; and nothing is written past them.
#[test]
fn the_rows_of_a_window_have_the_scores_they_have_alone() {
    const CAPACITY: usize = 26_000;
    let ikb = index_key_bytes(IDIM) as usize;
    let h = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    let mut b = CudaBackend::new().expect("backend");
    let mut keys: Vec<u8> = (0..CAPACITY * ikb).map(|i| h(i) as u8 & 0xF7).collect();
    keys.chunks_exact_mut(ikb).enumerate().for_each(|(r, rec)| rec[IDIM as usize..].copy_from_slice(&2f32.powi(-((h(r + 5) % 13) as i32)).to_le_bytes()));
    let mut sv = SpkSlotView { capacity_tokens: CAPACITY as u64, kv_layers: 1, ..Default::default() };
    sv.index_keys[0] = put(&mut b, &keys, MemClass::State);
    let slot = put(&mut b, &sv.to_bytes(), MemClass::Control);
    let (width, unset) = ((IH * IDIM) as usize, 0x7FC0_1234u32.to_le_bytes());
    let q: Vec<f32> = (0..8 * width).map(|i| (h(i + 11) % 2001) as f32 / 500.0 - 2.0).collect();
    let q = put(&mut b, &f32_to_bf16_bytes(&q), MemClass::Scratch);
    let w: Vec<u8> = (0..8 * IH as usize).flat_map(|i| (0.02 + 0.01 * (h(i) % 5) as f32).to_le_bytes()).collect();
    let w = put(&mut b, &w, MemClass::Scratch);
    let scores = put(&mut b, &unset.repeat(8 * CAPACITY), MemClass::Scratch);
    let sel = put(&mut b, &vec![0u8; 8 * TOPK as usize * 4], MemClass::Scratch);
    let ctl = put(&mut b, &SpkStepCtl::default().to_bytes(), MemClass::Control);
    let mut run = |first: usize, rows: usize, position: usize| {
        b.write(ctl, &SpkStepCtl { position: position as u64, ..Default::default() }.to_bytes()).unwrap();
        b.write(scores, &unset.repeat(rows * CAPACITY)).unwrap();
        let a = SpkDsaIndexArgs {
            q_idx: q + (first * width * 2) as u64,
            head_w: w + (first * IH as usize * 4) as u64,
            sel,
            scores,
            scores_stride: CAPACITY as u32,
            scores_rows: rows as u32,
            ctl,
            slot,
            ops: SPK_DSA_TOPK,
            rows: rows as u32,
            topk: TOPK,
            from_ctl: 1,
            row_sel: SPK_ROWS_ALL,
            q_heads: QH,
            head_dim: HD,
            idx_heads: IH,
            idx_dim: IDIM,
            ..Default::default()
        };
        b.launch(&KernelCall::DsaIndex(&a)).unwrap();
        read(&mut b, scores, (rows * CAPACITY * 4) as u64)
    };
    for (rows, position) in [(2usize, 3000usize), (2, 25_000), (3, 6000), (3, 12_287), (3, 24_576), (3, 25_990), (4, 25_000), (5, 25_000), (8, 24_570)] {
        let window = run(0, rows, position);
        for (r, got) in window.chunks_exact(CAPACITY * 4).enumerate() {
            let alone = run(r, 1, position + r);
            let differ = got.chunks_exact(4).zip(alone.chunks_exact(4)).position(|(a, b)| a != b);
            assert!(differ.is_none(), "{rows} rows from {position}: row {r} has another score for position {differ:?} than alone");
            assert_eq!(got.chunks_exact(4).filter(|v| **v != unset).count(), position + r + 1, "{rows} rows from {position}, row {r}");
        }
    }
}

/// The selection of `a` on `b`: entry `e` has the keys `recs` and sees `at[e]` positions from its first row.
fn topk_on<B: Backend>(b: &mut B, a: &SpkDsaIndexArgs, recs: &[u8], q: &[f32], w: &[u8], at: &[usize]) -> Vec<u8> {
    let keys = put(b, recs, MemClass::State);
    let (mut slots, mut ctls) = (vec![], vec![]);
    for &visible in at {
        let mut sv = SpkSlotView { capacity_tokens: a.scores_stride as u64, kv_layers: 1, ..Default::default() };
        sv.index_keys[0] = keys;
        slots.extend(sv.to_bytes());
        // The first row sees `visible` positions.
        ctls.extend(SpkStepCtl { position: visible as u64 - 1, ..Default::default() }.to_bytes());
    }
    let a = SpkDsaIndexArgs {
        q_idx: put(b, &f32_to_bf16_bytes(q), MemClass::Scratch),
        head_w: put(b, w, MemClass::Scratch),
        sel: put(b, &vec![0u8; (a.rows * TOPK) as usize * 4], MemClass::Scratch),
        scores: put(b, &vec![0u8; (a.rows * a.scores_stride) as usize * 4], MemClass::Scratch),
        ctl: put(b, &ctls, MemClass::Control),
        slot: put(b, &slots, MemClass::Control),
        ..*a
    };
    b.launch(&KernelCall::DsaIndex(&a)).unwrap();
    read(b, a.sel, a.rows as u64 * TOPK as u64 * 4)
}

/// The top-k of a step against the reference's, on keys that make the threshold hard to find: scores that are all one
/// value, or two; that rise or fall with the position; that differ in their last bits only, so that thousands lie
/// beside the threshold; that are mostly the zero of the relu, so that it falls into them; NaN and negative ones. With
/// contexts around the top-k and around the kernels' own steps (256 positions an item of the scan, 8,192 a round of the
/// select) and one with more items than the scan has blocks, for windows of one to eight rows, alone and as entries with
/// different contexts.
#[test]
fn a_steps_selection_is_the_references_whatever_the_scores() {
    const CAPACITY: usize = 26_000;
    let ikb = index_key_bytes(IDIM) as usize;
    let h = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    // An E4M3 code: `e` eighths of a power of two from 1 (`0x38`) on.
    let one = 0x38u8;
    type Key<'a> = &'a dyn Fn(usize, &mut [u8]) -> i32;
    let ramp = |i: usize, k: &mut [u8]| {
        // 128 magnitudes under each of the 16 scales: the score is a function of i that never falls, in steps of ties.
        k[0] = 8 + (i * 7 / CAPACITY * 16 + (i * 7 % CAPACITY) * 16 / CAPACITY) as u8;
        0
    };
    let keys: [(&str, Key); 9] = [
        ("random", &|i, k| {
            k.iter_mut().enumerate().for_each(|(d, c)| *c = h(i * 131 + d) as u8 & 0xF7);
            -((h(i + 5) % 5) as i32)
        }),
        ("one value", &|_, k| {
            k.fill(one);
            0
        }),
        ("two values", &|i, k| {
            k.fill(if h(i) % 9 == 0 { one + 1 } else { one });
            0
        }),
        ("rising", &|i, k| ramp(i, k)),
        ("falling", &|i, k| ramp(CAPACITY - 1 - i, k)),
        ("last bits", &|i, k| {
            k[0] = one;
            // 2^-6 times a few of 2^-7 … 2^-9 beside 1: all in one bucket of the select's first count.
            (1..12).for_each(|d| k[d] = (h(i * 17 + d) % 8) as u8);
            0
        }),
        ("mostly zero", &|i, k| {
            // One position in 40 above zero: fewer than the top-k takes.
            k[0] = if h(i) % 40 == 0 { one + (h(i + 1) % 8) as u8 } else { 0x80 | one };
            0
        }),
        ("NaN", &|i, k| {
            k.iter_mut().enumerate().for_each(|(d, c)| *c = h(i * 137 + d) as u8 & 0xF7);
            if h(i) % 3 != 0 {
                k[h(i + 9) as usize % 128] = 0x7F;
            }
            0
        }),
        ("mostly NaN", &|i, k| {
            k.fill(if h(i) % 30 == 0 { one } else { 0xFF });
            0
        }),
    ];
    let top = TOPK as usize;
    let contexts = [top - 1, top, top + 1, 2303, 2304, 2305, 8191, 8192, 8193, 16_383, 16_385, 25_000];
    let (mut device, mut chosen) = (CudaBackend::new().expect("backend"), 0);
    for (name, key) in keys {
        let mut recs = vec![0u8; CAPACITY * ikb];
        for (i, rec) in recs.chunks_exact_mut(ikb).enumerate() {
            let scale = key(i, &mut rec[..IDIM as usize]);
            rec[IDIM as usize..].copy_from_slice(&2f32.powi(scale).to_le_bytes());
        }
        // (rows an entry, the entries' contexts); one entry is a call without `entry_rows`.
        for (own, at) in [
            (1usize, &contexts[3..4]),
            (3, &contexts[2..3]),
            (3, &contexts[11..]),
            (2, &contexts[8..9]),
            (4, &contexts[9..10]),
            (5, &contexts[6..7]),
            (8, &contexts[10..11]),
            (3, &contexts[..4]),
            (2, &contexts[4..8]),
            (1, &contexts[..]),
        ] {
            let rows = own * at.len();
            // Head 0 alone sees the made-up scores, by its first dimensions; the random ones take all four. A row's
            // last head has a negative weight, so that some scores lie below zero.
            let plain = !matches!(name, "random" | "NaN");
            let q: Vec<f32> = (0..rows * (IH * IDIM) as usize)
                .map(|i| match (plain, i % (IH * IDIM) as usize) {
                    (true, d) if d < 12 => 1.0,
                    (true, _) => 0.0,
                    (false, _) => (h(i + 77) % 2001) as f32 / 500.0 - 2.0,
                })
                .collect();
            let w: Vec<u8> = (0..rows * IH as usize).flat_map(|i| (if i % 4 == 3 { -0.021f32 } else { 0.02 }).to_le_bytes()).collect();
            let args = SpkDsaIndexArgs {
                scores_stride: CAPACITY as u32,
                scores_rows: rows as u32,
                ops: SPK_DSA_TOPK,
                rows: rows as u32,
                entry_rows: if at.len() > 1 { own as u32 } else { 0 },
                topk: TOPK,
                from_ctl: 1,
                row_sel: SPK_ROWS_ALL,
                q_heads: QH,
                head_dim: HD,
                idx_heads: IH,
                idx_dim: IDIM,
                ..Default::default()
            };
            let got = topk_on(&mut device, &args, &recs, &q, &w, at);
            let want = topk_on(&mut ReferenceBackend::new(), &args, &recs, &q, &w, at);
            let ids = |b: &[u8]| b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
            for (r, (got, want)) in ids(&got).chunks_exact(top).zip(ids(&want).chunks_exact(top)).enumerate() {
                let first = got.iter().zip(want).position(|(a, b)| a != b);
                assert!(first.is_none(), "{name}, {own} rows an entry, contexts {at:?}, row {r}: slot {first:?} differs");
                chosen += 1;
            }
        }
    }
    assert_eq!(chosen, 9 * (1 + 3 + 3 + 2 + 4 + 5 + 8 + 12 + 8 + 12));
}

/// Certified hybrid BF16 tensor-core K11 prefill scan and 24-bit refined certified select
/// (`k_dsa_scan_tc`, `k_dsa_select_tc`, `k_dsa_tc_repair`) produce selections identical bit for bit
/// to the exact sequential scalar FP32 oracle across realistic long contexts (6K to 32K), unmapped
/// KV pages, massive boundary ties, all-equal scores, E4M3 NaN keys, negative head weights, and
/// extreme scales.
#[test]
fn certified_tc_scan_and_gvr_select_are_bit_exact_on_long_and_adversarial_contexts() {
    const CAP: usize = 33_280;
    const STRIDE: usize = 33_280; // multiple of 4 and >= 32,768 + 20
    const MAX_ROWS: usize = 256;
    let ikb = index_key_bytes(IDIM) as usize;
    let h = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    let noise = |i: usize| (h(i) % 2001) as f32 / 1000.0 - 1.0;

    let mut b = CudaBackend::new().expect("backend");
    let scores_dev = put(&mut b, &vec![0u8; MAX_ROWS * STRIDE * 4], MemClass::Scratch);
    let sel_tc = put(&mut b, &vec![0u8; MAX_ROWS * TOPK as usize * 4], MemClass::Scratch);
    let sel_ref = put(&mut b, &vec![0u8; MAX_ROWS * TOPK as usize * 4], MemClass::Scratch);
    let ctl_dev = put(&mut b, &SpkStepCtl::default().to_bytes(), MemClass::Control);

    enum Kind {
        Random,
        Period61Ties,
        PagedUnmapped,
        NanKey,
        AllEqual,
        ExtremeScaleNegHw,
    }
    let cases: [(&str, usize, usize, Kind); 14] = [
        ("archA_random_6k_tail72", 5_900, 72, Kind::Random),
        ("archA_random_8k_256", 8_000, 256, Kind::Random),
        ("archA_random_16k_256", 16_384, 256, Kind::Random),
        ("archA_ties_6k", 5_900, 128, Kind::Period61Ties),
        ("archA_paged_unmapped_6k", 5_900, 128, Kind::PagedUnmapped),
        ("archA_nan_key_6k", 5_900, 128, Kind::NanKey),
        ("archA_all_equal_6k", 5_900, 128, Kind::AllEqual),
        ("archA_extreme_scale_6k", 5_900, 128, Kind::ExtremeScaleNegHw),
        ("archB_random_24k_256", 24_320, 256, Kind::Random),
        ("archB_random_32k_256", 32_512, 256, Kind::Random),
        ("archB_random_32k_tail72", 32_512, 72, Kind::Random),
        ("archB_ties_24k", 24_320, 128, Kind::Period61Ties),
        ("archB_paged_unmapped_24k", 24_320, 128, Kind::PagedUnmapped),
        ("archB_nan_key_24k", 24_320, 128, Kind::NanKey),
    ];

    for (name, start, rows, kind) in cases {
        let vis_max = start + rows;
        let mut keys = vec![0u8; CAP * ikb];
        for (i, rec) in keys.chunks_exact_mut(ikb).enumerate().take(vis_max) {
            let src = match kind {
                Kind::Period61Ties => i % 61,
                _ => i,
            };
            match kind {
                Kind::AllEqual => {
                    rec[..IDIM as usize].fill(0x38u8);
                    rec[IDIM as usize..].copy_from_slice(&0.5f32.to_le_bytes());
                }
                _ => {
                    for (d, c) in rec[..IDIM as usize].iter_mut().enumerate() {
                        let v = h(src * 131 + d) as u8;
                        *c = if v & 0x7F == 0x7F { v & 0xF7 } else { v };
                    }
                    let sc = match kind {
                        Kind::ExtremeScaleNegHw if i == 777 => 2f32.powi(60),
                        _ => 2f32.powi(-((h(src + 5) % 9) as i32)),
                    };
                    rec[IDIM as usize..].copy_from_slice(&sc.to_le_bytes());
                }
            }
        }
        if matches!(kind, Kind::NanKey) {
            keys[1234 * ikb + 17] = 0x7Fu8;
        }
        let keys_dev = put(&mut b, &keys, MemClass::State);
        let mut sv = SpkSlotView { capacity_tokens: CAP as u64, kv_layers: 1, ..Default::default() };
        sv.index_keys[0] = keys_dev;
        if matches!(kind, Kind::PagedUnmapped) {
            let pages = CAP.div_ceil(1 << SPK_KV_PAGE_SHIFT);
            let mut tbl: Vec<u32> = (0..pages as u32).collect();
            for &p in &[3usize, 11, 21, 55] {
                if p < tbl.len() {
                    tbl[p] = SPK_KV_PAGE_UNMAPPED;
                }
            }
            let tbl_bytes: Vec<u8> = tbl.iter().flat_map(|x| x.to_le_bytes()).collect();
            sv.page_table = put(&mut b, &tbl_bytes, MemClass::Control);
        }
        let slot_dev = put(&mut b, &sv.to_bytes(), MemClass::Control);
        let q: Vec<f32> = (0..rows * (IH * IDIM) as usize).map(|i| noise(i + 17) * 2.0).collect();
        let w: Vec<f32> = (0..rows * IH as usize)
            .map(|i| match kind {
                Kind::ExtremeScaleNegHw if i % 4 == 3 => -0.04,
                _ => 0.02 + 0.015 * noise(i + 31),
            })
            .collect();
        let q_dev = put(&mut b, &f32_to_bf16_bytes(&q), MemClass::Scratch);
        let w_dev = put(&mut b, &w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), MemClass::Scratch);
        b.write(ctl_dev, &SpkStepCtl { position: start as u64, ..Default::default() }.to_bytes()).unwrap();

        let poison = (-3i32).to_le_bytes().repeat(rows * TOPK as usize);
        b.write(sel_tc, &poison).unwrap();
        b.write(sel_ref, &poison).unwrap();

        let base_args = SpkDsaIndexArgs {
            q_idx: q_dev,
            head_w: w_dev,
            sel: sel_tc,
            scores: scores_dev,
            scores_stride: STRIDE as u32,
            scores_rows: rows as u32,
            ctl: ctl_dev,
            slot: slot_dev,
            start_position: start as u64,
            ops: SPK_DSA_TOPK,
            rows: rows as u32,
            topk: TOPK,
            row_sel: SPK_ROWS_ALL,
            q_heads: QH,
            head_dim: HD,
            idx_heads: IH,
            idx_dim: IDIM,
            ..Default::default()
        };
        // Candidate: prefill TC / GVR path (from_ctl = 0)
        b.launch(&KernelCall::DsaIndex(&base_args)).unwrap();
        // Exact scalar FP32 oracle on device: step path (from_ctl = 1, chunked 8 rows at a time to fit step scratch)
        for chunk_first in (0..rows).step_by(8) {
            let n = (rows - chunk_first).min(8);
            b.write(ctl_dev, &SpkStepCtl { position: (start + chunk_first) as u64, ..Default::default() }.to_bytes()).unwrap();
            let oracle = SpkDsaIndexArgs {
                q_idx: q_dev + (chunk_first * (IH * IDIM) as usize * 2) as u64,
                head_w: w_dev + (chunk_first * IH as usize * 4) as u64,
                sel: sel_ref + (chunk_first * TOPK as usize * 4) as u64,
                scores_rows: n as u32,
                rows: n as u32,
                from_ctl: 1,
                start_position: 0,
                ..base_args
            };
            b.launch(&KernelCall::DsaIndex(&oracle)).unwrap();
        }
        let got = read(&mut b, sel_tc, (rows * TOPK as usize * 4) as u64);
        let want = read(&mut b, sel_ref, (rows * TOPK as usize * 4) as u64);
        assert!(got == want, "{name}: certified TC selection differs from exact scalar FP32 oracle");
    }

    // Extra Arch B all-equal + extreme-scale adversarial checks
    for (name, kind) in [("archB_all_equal_24k", Kind::AllEqual), ("archB_extreme_scale_24k", Kind::ExtremeScaleNegHw)] {
        let (start, rows) = (24_320usize, 64usize);
        let vis_max = start + rows;
        let mut keys = vec![0u8; CAP * ikb];
        for (i, rec) in keys.chunks_exact_mut(ikb).enumerate().take(vis_max) {
            match kind {
                Kind::AllEqual => {
                    rec[..IDIM as usize].fill(0x38u8);
                    rec[IDIM as usize..].copy_from_slice(&0.5f32.to_le_bytes());
                }
                _ => {
                    for (d, c) in rec[..IDIM as usize].iter_mut().enumerate() {
                        let v = h(i * 131 + d) as u8;
                        *c = if v & 0x7F == 0x7F { v & 0xF7 } else { v };
                    }
                    let sc = if i == 19_001 { 2f32.powi(60) } else { 2f32.powi(-((h(i + 5) % 9) as i32)) };
                    rec[IDIM as usize..].copy_from_slice(&sc.to_le_bytes());
                }
            }
        }
        let keys_dev = put(&mut b, &keys, MemClass::State);
        let mut sv = SpkSlotView { capacity_tokens: CAP as u64, kv_layers: 1, ..Default::default() };
        sv.index_keys[0] = keys_dev;
        let slot_dev = put(&mut b, &sv.to_bytes(), MemClass::Control);
        let q: Vec<f32> = (0..rows * (IH * IDIM) as usize).map(|i| noise(i + 41) * 2.0).collect();
        let w: Vec<f32> = (0..rows * IH as usize).map(|i| if i % 4 == 3 { -0.04 } else { 0.02 }).collect();
        let q_dev = put(&mut b, &f32_to_bf16_bytes(&q), MemClass::Scratch);
        let w_dev = put(&mut b, &w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), MemClass::Scratch);
        let args = SpkDsaIndexArgs {
            q_idx: q_dev,
            head_w: w_dev,
            sel: sel_tc,
            scores: scores_dev,
            scores_stride: STRIDE as u32,
            scores_rows: rows as u32,
            ctl: ctl_dev,
            slot: slot_dev,
            start_position: start as u64,
            ops: SPK_DSA_TOPK,
            rows: rows as u32,
            topk: TOPK,
            row_sel: SPK_ROWS_ALL,
            q_heads: QH,
            head_dim: HD,
            idx_heads: IH,
            idx_dim: IDIM,
            ..Default::default()
        };
        b.launch(&KernelCall::DsaIndex(&args)).unwrap();
        for chunk_first in (0..rows).step_by(8) {
            let n = (rows - chunk_first).min(8);
            b.write(ctl_dev, &SpkStepCtl { position: (start + chunk_first) as u64, ..Default::default() }.to_bytes()).unwrap();
            let oracle = SpkDsaIndexArgs {
                q_idx: q_dev + (chunk_first * (IH * IDIM) as usize * 2) as u64,
                head_w: w_dev + (chunk_first * IH as usize * 4) as u64,
                sel: sel_ref + (chunk_first * TOPK as usize * 4) as u64,
                scores_rows: n as u32,
                rows: n as u32,
                from_ctl: 1,
                start_position: 0,
                ..args
            };
            b.launch(&KernelCall::DsaIndex(&oracle)).unwrap();
        }
        let got = read(&mut b, sel_tc, (rows * TOPK as usize * 4) as u64);
        let want = read(&mut b, sel_ref, (rows * TOPK as usize * 4) as u64);
        assert!(got == want, "{name}: certified GVR repair selection differs from exact scalar FP32 oracle");
    }
}

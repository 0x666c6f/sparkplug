//! The kernels of a step program over several slots (ADR-003), up to eight entries of 1 + K rows:
//! every row has bit for bit what it has alone, at NemoChonk-Nano's shapes. That is what keeps a
//! slot's tokens independent of the company it decodes in (invariant I8), and it is checked here
//! kernel by kernel, where a difference still has an address.
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::layouts::{int4_stride, mxfp8_stride};
use sparkplug_core::numerics::{f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::levers::l1_draft_screen::q2_weights;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::formats::{int4, mxfp8};

const MAX_ROWS: usize = 24;

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn read<B: Backend>(b: &mut B, at: Dev, bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    b.read(at, &mut v).unwrap();
    v
}

fn noise(i: usize) -> f32 {
    ((i.wrapping_mul(2654435761) >> 7) % 20001) as f32 / 10000.0 - 1.0
}

// ---- K03: dense linear layers ---------------------------------------------------------------------

fn weight<B: Backend>(b: &mut B, format: TensorFormat, n: usize, k: usize) -> SpkWeight {
    let w: Vec<f32> = (0..n * k).map(|i| noise(i) * 0.05 * (1.0 + (i / k % 7) as f32)).collect();
    let (bytes, stride, sub_offsets, tile_rows) = match format {
        TensorFormat::Int4G32T16 => (int4::pack(&int4::quantize(&w, n, k)), int4_stride(k as u64), int4::sub_offsets(k as u64), 16),
        TensorFormat::Mxfp8T16 => (mxfp8::pack(&mxfp8::online(&w, n, k)), mxfp8_stride(k as u64), mxfp8::sub_offsets(k as u64), 16),
        _ => (f32_to_bf16_bytes(&w), 2 * k as u64, [0; 4], 1),
    };
    SpkWeight {
        dev: put(b, &bytes, MemClass::Scratch),
        bytes: bytes.len() as u64,
        format: format as u16 as u32,
        n: n as u32,
        k: k as u32,
        group: 32,
        tile_rows,
        stride_bytes: stride,
        sub_offsets,
        ..Default::default()
    }
}

/// The rows the trunk produces, and among them the ones a staging can get wrong: groups of zeros,
/// very large and very small rows, a row that spans more binades than the fixed point holds, one
/// that is all zero and one with a NaN.
fn activations(k: usize, seed: usize) -> Vec<u8> {
    let mut x: Vec<f32> = (0..MAX_ROWS * k).map(|i| noise(i + seed) * if i % 97 == 3 { 40.0 } else { 1.0 }).collect();
    for c in 0..k {
        let row = |m: usize| m * k + c;
        if c / 32 % 3 == 1 {
            x[row(2)] = 0.0;
        }
        x[row(4)] *= 1.0e18;
        x[row(5)] *= 1.0e-18;
        x[row(7)] *= [1.0, 1e-3, 1e-6, 1e-9, 1e-12][c % 5];
        x[row(10)] = 0.0;
    }
    x[13 * k + k / 2] = f32::NAN;
    f32_to_bf16_bytes(&x)
}

/// Rows [first, first + rows) of `x` in one call; a row's addend is its own wherever it runs.
fn linear<B: Backend>(b: &mut B, w: &SpkWeight, x: &[u8], first: usize, rows: usize, epilogue: u32) -> Vec<u8> {
    let (n, k) = (w.n as usize, w.k as usize);
    let width = if epilogue == SPK_EPI_F32 { 4 } else { 2 };
    let add: Vec<f32> = (0..rows * n).map(|i| noise(i + first * n + 99) * 3.0).collect();
    let y = put(b, &vec![0u8; rows * n * width], MemClass::Scratch);
    let a = SpkLinearArgs {
        w: *w,
        x: put(b, &x[first * k * 2..(first + rows) * k * 2], MemClass::Scratch),
        y,
        add: put(b, &f32_to_bf16_bytes(&add), MemClass::Scratch),
        ctl: put(b, &SpkStepCtl::default().to_bytes(), MemClass::Control),
        epilogue,
        rows: rows as u32,
        row_sel: SPK_ROWS_ALL,
        wht_sign_mask: 0x9E37_79B9_7F4A_7C15,
        ..Default::default()
    };
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    b.sync().unwrap();
    read(b, y, rows * n * width)
}

/// Values of `got` that are not the bits of `want`; a NaN is a NaN whatever its payload.
fn differing(got: &[u8], want: &[u8], width: usize, half: bool) -> usize {
    let nan = |v: &[u8]| match (width, half) {
        (4, _) => f32::from_le_bytes([v[0], v[1], v[2], v[3]]).is_nan(),
        (_, true) => u16::from_le_bytes([v[0], v[1]]) & 0x7FFF > 0x7C00,
        _ => u16::from_le_bytes([v[0], v[1]]) & 0x7FFF > 0x7F80,
    };
    got.chunks_exact(width).zip(want.chunks_exact(width)).filter(|(a, b)| a != b && !(nan(a) && nan(b))).count()
}

const ROWS: [usize; 11] = [2, 3, 5, 6, 8, 9, 12, 15, 16, 21, 24];

fn rows_have_their_bits_alone(format: TensorFormat, shapes: &[(usize, usize)], epilogues: &[(u32, &str)]) {
    let mut cuda = CudaBackend::new().unwrap();
    for &(n, k) in shapes {
        let w = weight(&mut cuda, format, n, k);
        let x = activations(k, n);
        for &(epilogue, name) in epilogues {
            let width = if epilogue == SPK_EPI_F32 { 4 } else { 2 };
            let alone: Vec<Vec<u8>> = (0..MAX_ROWS).map(|m| linear(&mut cuda, &w, &x, m, 1, epilogue)).collect();
            assert!(alone[0].iter().any(|v| *v != 0), "[{n}x{k}] {name}: the output is all zero");
            for rows in ROWS {
                let first = rows * 5 % (MAX_ROWS - rows + 1);
                let batch = linear(&mut cuda, &w, &x, first, rows, epilogue);
                for r in 0..rows {
                    let d =
                        differing(&batch[r * n * width..(r + 1) * n * width], &alone[first + r], width, matches!(epilogue, SPK_EPI_HALF | SPK_EPI_WHT64_HALF));
                    assert_eq!(d, 0, "[{n}x{k}] {name}: row {} in a batch of {rows} differs from the row alone in {d} of {n} values", first + r);
                }
            }
        }
    }
}

/// The matrices whose single row takes the 4-bit integer path, with every column split of the model
/// (12, 8, 3, 2, 1) and activations of 48 to 192 groups.
#[test]
fn int4_rows_have_their_bits_alone() {
    let all = [(SPK_EPI_F32, "f32"), (SPK_EPI_NONE, "bf16"), (SPK_EPI_CLAMPED_RELU2_BF16, "relu2"), (SPK_EPI_ADD_BF16, "add"), (SPK_EPI_HALF, "half")];
    rows_have_their_bits_alone(TensorFormat::Int4G32T16, &[(4096, 3072), (3072, 1536)], &all);
    rows_have_their_bits_alone(TensorFormat::Int4G32T16, &[(3072, 4096), (12288, 3072), (18432, 3072), (3072, 6144), (1552, 512)], &all[..1]);
}

/// INT4 matrices that take the FP16 path: too many columns for the integer path's staging, a
/// number of groups it does not serve, and the rotation epilogue.
#[test]
fn wide_int4_rows_have_their_bits_alone() {
    rows_have_their_bits_alone(TensorFormat::Int4G32T16, &[(3072, 12288), (1024, 736)], &[(SPK_EPI_F32, "f32"), (SPK_EPI_NONE, "bf16")]);
    rows_have_their_bits_alone(TensorFormat::Int4G32T16, &[(768, 3072)], &[(SPK_EPI_WHT64_HALF, "wht64")]);
}

#[test]
fn mxfp8_rows_have_their_bits_alone() {
    rows_have_their_bits_alone(
        TensorFormat::Mxfp8T16,
        &[(4608, 3072), (3072, 4096), (512, 3072), (3072, 768)],
        &[(SPK_EPI_F32, "f32"), (SPK_EPI_NONE, "bf16")],
    );
    rows_have_their_bits_alone(TensorFormat::Mxfp8T16, &[(768, 3072)], &[(SPK_EPI_F32, "f32"), (SPK_EPI_WHT64_HALF, "wht64")]);
}

#[test]
fn bf16_rows_have_their_bits_alone() {
    rows_have_their_bits_alone(TensorFormat::RawBf16, &[(512, 3072)], &[(SPK_EPI_F32, "f32"), (SPK_EPI_NONE, "bf16")]);
}

// ---- the per-entry families: a batched call is the calls of its entries --------------------------------

/// `n` pseudo-random bytes.
fn random(n: usize, seed: u64) -> Vec<u8> {
    let mut v = vec![0u8; n.next_multiple_of(8)];
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for c in v.chunks_exact_mut(8) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        c.copy_from_slice(&s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
    }
    v.truncate(n);
    v
}

/// Launches `call` (a batched call), or the calls of its entries one after the other.
fn launch(b: &mut CudaBackend, call: KernelCall, split: bool) {
    if split {
        for c in call.split_entries().unwrap().expect("a batched call") {
            b.launch(&c.as_call()).unwrap();
        }
    } else {
        b.launch(&call).unwrap();
    }
    b.sync().unwrap();
}

/// K09 over several slots, each with its own ring, ring base and position and, under factor commit,
/// its own chain of factors to replay: every output row and every byte of every ring is what one
/// launch per slot writes.
#[test]
fn the_mixer_step_of_a_batch_is_its_entries_steps() {
    const D: usize = 3072;
    let g = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };
    let (h, width) = (g.heads as usize, (g.conv_channels() + g.o_dim()) as usize);
    let mut b = CudaBackend::new().unwrap();
    let bf = |b: &mut CudaBackend, n: usize, seed: usize, s: f32, bias: f32| {
        put(b, &f32_to_bf16_bytes(&(0..n).map(|i| bias + s * noise(i + seed)).collect::<Vec<_>>()), MemClass::Scratch)
    };
    let base = SpkGdpDecodeArgs {
        u: bf(&mut b, MAX_ROWS * width, 1, 1.0, 0.0),
        x: bf(&mut b, MAX_ROWS * D, 2, 0.5, 0.0),
        decay_beta: bf(&mut b, (h + h * g.householder as usize) * D, 3, 0.05, 0.0),
        conv: bf(&mut b, g.conv_channels() as usize * 4, 5, 0.5, 0.0),
        decay_params: bf(&mut b, 2 * h, 11, 0.5, 0.0),
        o_norm_weight: bf(&mut b, g.o_dim() as usize, 13, 0.1, 1.0),
        records: put(&mut b, &vec![0u8; MAX_ROWS * g.record_bytes() as usize], MemClass::Scratch),
        heads: g.heads,
        key_dim: g.key_dim,
        value_dim: g.value_dim,
        householder: g.householder,
        d_model: D as u32,
        ..Default::default()
    };
    // The rings before the step: small numbers wherever a state or a factor record may be read.
    let ring_bytes = 4 * g.state_bytes() as usize;
    let state = |e: usize| -> Vec<u8> {
        let s = (0..(g.recurrent_bytes() / 4) as usize).flat_map(|i| (0.1 * noise(i + 31 * e)).to_le_bytes());
        s.chain(f32_to_bf16_bytes(&(0..g.conv_channels() as usize * 3).map(|i| noise(i + 17 * e)).collect::<Vec<_>>())).collect()
    };
    let before: Vec<u8> = (0..4 * 8).flat_map(state).collect();
    for (entries, rows) in [(2usize, 3usize), (3, 2), (5, 3), (8, 1), (8, 3)] {
        // Commit rows 0, 1 and 2, positions on, before and after the checkpoint grid.
        let ctl: Vec<u8> = (0..entries)
            .flat_map(|e| {
                let (ring_base, commit_row, position) = ((e * 3 % 4) as u32, (e % 3) as u32, 62 + (e * 5 % 7) as u64);
                SpkStepCtl { ring_base, commit_row, position, ..Default::default() }.to_bytes()
            })
            .collect();
        let ctl = put(&mut b, &ctl, MemClass::Control);
        for flags in [0, SPK_GDP_FACTOR_COMMIT] {
            let mut got = vec![];
            for split in [false, true] {
                let ring = put(&mut b, &before[..entries * ring_bytes], MemClass::Scratch);
                let views: Vec<u8> = (0..entries as u64)
                    .flat_map(|e| {
                        SpkSlotView { ring: ring + e * ring_bytes as u64, ring_entries: 4, recurrent_bytes: g.state_bytes(), ..Default::default() }.to_bytes()
                    })
                    .collect();
                let out_bytes = entries * rows * g.o_dim() as usize * 2;
                let a = SpkGdpDecodeArgs {
                    out: put(&mut b, &vec![0u8; out_bytes], MemClass::Scratch),
                    ctl,
                    slot: put(&mut b, &views, MemClass::Control),
                    rows: (entries * rows) as u32,
                    entry_rows: rows as u32,
                    flags,
                    ..base
                };
                launch(&mut b, KernelCall::GdpDecode(&a), split);
                got.push((read(&mut b, a.out, out_bytes), read(&mut b, ring, entries * ring_bytes)));
            }
            let what = format!("{entries} entries of {rows} rows, flags {flags}");
            assert!(got[0].0 == got[1].0, "{what}: outputs");
            assert!(got[0].1 == got[1].1, "{what}: rings");
            assert!(got[0].0.chunks_exact(2).any(|v| v != [0, 0]) && got[0].1 != before[..entries * ring_bytes], "{what}: nothing written");
        }
    }
}

/// The first `n` f32 of both buffers are the same bits, or both NaN.
fn same_f32(a: &[u8], b: &[u8], what: &str) {
    let bad = a.chunks_exact(4).zip(b.chunks_exact(4)).position(|(p, q)| {
        let f = |v: &[u8]| f32::from_le_bytes(v.try_into().unwrap());
        p != q && !(f(p).is_nan() && f(q).is_nan())
    });
    assert!(bad.is_none(), "{what}: value {} is {:?} in the batch and {:?} alone", bad.unwrap(), &a[bad.unwrap() * 4..][..4], &b[bad.unwrap() * 4..][..4]);
}

/// A head with random weights and an unrelated random Q2 copy: all the kernels need.
struct Head {
    head: SpkWeight,
    codes: SpkWeight,
    params: SpkWeight,
}

fn head(b: &mut CudaBackend, v: usize, d: usize, seed: u64) -> Head {
    let (stride, off) = (int4_stride(d as u64) as usize, int4::sub_offsets(d as u64));
    let mut tiles = random(v / 16 * stride, seed);
    for t in tiles.chunks_exact_mut(stride) {
        for (i, s) in t[off[1] as usize..off[2] as usize].chunks_exact_mut(2).enumerate() {
            s.copy_from_slice(&f32_to_bf16_bytes(&[0.004 + 0.001 * noise(i + seed as usize)]));
        }
    }
    let head = SpkWeight {
        dev: put(b, &tiles, MemClass::Scratch),
        bytes: tiles.len() as u64,
        format: TensorFormat::Int4G32T16 as u16 as u32,
        n: v as u32,
        k: d as u32,
        group: 32,
        tile_rows: 16,
        stride_bytes: stride as u64,
        sub_offsets: off,
        ..Default::default()
    };
    let codes = put(b, &random(v * d / 4, seed + 1), MemClass::Scratch);
    let params: Vec<u8> = (0..v * d / 64).flat_map(|i| f32_to_f16_bytes(&[0.03 + 0.01 * noise(i), -0.045 + 0.01 * noise(i + 7)])).collect();
    let params = put(b, &params, MemClass::Scratch);
    let (codes, params) = q2_weights(codes, params, v as u32, d as u32);
    Head { head, codes, params }
}

/// Rows of activations, of which row 1 is all zero (every logit ties), row 4 has a NaN and row 5
/// spans many binades.
fn head_activations(rows: usize, d: usize) -> Vec<u8> {
    let mut x: Vec<f32> = (0..rows * d).map(|i| noise(i * 31 + 5)).collect();
    for c in 0..d {
        if rows > 1 {
            x[d + c] = 0.0;
        }
        if rows > 5 {
            x[5 * d + c] *= [1.0, 1e-3, 1e-6, 30.0][c % 4];
        }
    }
    if rows > 4 {
        x[4 * d + 77] = f32::NAN;
    }
    f32_to_bf16_bytes(&x)
}

fn control_blocks(entries: usize) -> Vec<u8> {
    (0..entries)
        .flat_map(|e| SpkStepCtl { position: 100 + e as u64, flags_out: CTL_SCREEN_OVERFLOW, cand_count: [77; 8], ..Default::default() }.to_bytes())
        .collect()
}

/// K13's screen of the main head: 82,000 rows of the vocabulary are more than one round of a block.
#[test]
fn the_head_screen_of_a_batch_is_its_entries_screens() {
    let mut b = CudaBackend::new().unwrap();
    for (v, d) in [(81920usize, 3072usize), (1040, 1088)] {
        let h = head(&mut b, v, d, 3);
        for (entries, e) in [(2usize, 3usize), (3, 3), (4, 3), (5, 3), (8, 3), (5, 1), (8, 1), (8, 2), (1, 3)] {
            let (rows, cap) = (entries * e, 256usize);
            let x = put(&mut b, &head_activations(rows, d), MemClass::Scratch);
            let mut run = |split: bool| {
                let a = SpkHeadArgs {
                    head: h.head,
                    q2_codes: h.codes,
                    q2_params: h.params,
                    x,
                    approx: put(&mut b, &vec![0u8; rows * v * 4], MemClass::Scratch),
                    cand_ids: put(&mut b, &vec![0xAA; rows * cap * 4], MemClass::Scratch),
                    cand_logits: put(&mut b, &vec![0xAA; rows * cap * 4], MemClass::Scratch),
                    ctl: put(&mut b, &control_blocks(entries), MemClass::Control),
                    margin: 1.5,
                    min_rank: 16,
                    ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE,
                    rows: rows as u32,
                    cap: cap as u32,
                    row_sel: SPK_ROWS_ALL,
                    entry_rows: e as u32,
                    ..Default::default()
                };
                launch(&mut b, KernelCall::HeadScreen(&a), split);
                let ctl = read(&mut b, a.ctl, entries * SpkStepCtl::BYTES);
                (read(&mut b, a.approx, rows * v * 4), read(&mut b, a.cand_ids, rows * cap * 4), read(&mut b, a.cand_logits, rows * cap * 4), ctl)
            };
            let (got, want) = (run(false), run(true));
            let what = format!("[{v}x{d}], {entries} entries of {e}");
            same_f32(&got.0, &want.0, &format!("{what}: approx"));
            assert!(got.1 == want.1, "{what}: candidate ids");
            same_f32(&got.2, &want.2, &format!("{what}: candidate logits"));
            assert!(got.3 == want.3, "{what}: control blocks");
            let counts: Vec<u32> = want.3.chunks_exact(SpkStepCtl::BYTES).flat_map(|c| SpkStepCtl::from_bytes(c).cand_count[..e].to_vec()).collect();
            assert!(counts[0] >= 16 && counts.iter().all(|&c| c <= cap as u32), "{what}: {counts:?}");
        }
    }
}

/// L1's screen of the draft head: one row per entry, the pick into a field of every control block.
#[test]
fn the_draft_screen_of_a_batch_is_its_entries_screens() {
    let mut b = CudaBackend::new().unwrap();
    for (v, d) in [(44800usize, 3072usize), (512, 4096)] {
        let h = head(&mut b, v, d, 9);
        let shortlist = put(&mut b, &(0..v as u32).flat_map(|i| (5 * i + 1).to_le_bytes()).collect::<Vec<_>>(), MemClass::Scratch);
        for (entries, e) in [(2usize, 1usize), (4, 1), (5, 1), (8, 1), (4, 2), (1, 3)] {
            let (rows, cap, pitch) = (entries * e, 256usize, v + SPK_M2_SCREEN_BLOCKS as usize);
            let x = put(&mut b, &head_activations(rows, d), MemClass::Scratch);
            let mut run = |split: bool| {
                let a = SpkHeadArgs {
                    head: h.head,
                    q2_codes: h.codes,
                    q2_params: h.params,
                    shortlist,
                    x,
                    approx: put(&mut b, &vec![0u8; rows * pitch * 4], MemClass::Scratch),
                    cand_ids: put(&mut b, &vec![0xAA; rows * cap * 4], MemClass::Scratch),
                    cand_logits: put(&mut b, &vec![0xAA; rows * cap * 4], MemClass::Scratch),
                    argmax_out: put(&mut b, &vec![0xAA; rows * 512], MemClass::Scratch),
                    ctl: put(&mut b, &control_blocks(entries), MemClass::Control),
                    margin: 1.5,
                    ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX,
                    rows: rows as u32,
                    cap: cap as u32,
                    row_sel: SPK_ROWS_ALL,
                    reserved: SPK_M2_HEAD_DRAFT,
                    entry_rows: e as u32,
                    argmax_stride: 512,
                    ..Default::default()
                };
                launch(&mut b, KernelCall::HeadScreen(&a), split);
                let ctl = read(&mut b, a.ctl, entries * SpkStepCtl::BYTES);
                let mut approx = read(&mut b, a.approx, rows * pitch * 4);
                for r in 0..rows {
                    approx[(r * pitch + v) * 4..(r + 1) * pitch * 4].fill(0); // the kernels' scratch
                }
                (approx, read(&mut b, a.cand_ids, rows * cap * 4), read(&mut b, a.cand_logits, rows * cap * 4), read(&mut b, a.argmax_out, rows * 512), ctl)
            };
            let (got, want) = (run(false), run(true));
            let what = format!("[{v}x{d}], {entries} entries of {e}");
            same_f32(&got.0, &want.0, &format!("{what}: approx"));
            assert!(got.1 == want.1, "{what}: candidate ids");
            same_f32(&got.2, &want.2, &format!("{what}: candidate logits"));
            assert!(got.3 == want.3, "{what}: picks");
            assert!(got.4 == want.4, "{what}: control blocks");
        }
    }
}

//! The kernels of a step program over several slots (ADR-003), up to sixteen entries of 1 + K rows:
//! every row has bit for bit what it has alone, at NemoChonk-Nano's shapes. That is what keeps a
//! slot's tokens independent of the company it decodes in (invariant I8), and it is checked here
//! kernel by kernel, where a difference still has an address.
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::layouts::{int4_stride, mxfp8_stride};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::levers::l1_draft_screen::q2_weights;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::formats::{int4, mxfp8};

const MAX_ROWS: usize = SPK_STEP_ROWS as usize;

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

const ROWS: [usize; 16] = [2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 21, 24, 25, 30, 32];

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

/// The sums over the column ranges pass from one launch to the next through one scratch buffer per
/// lane. Calls that follow each other without a pause, each over other activations and another number
/// of rows, must neither miss a sum nor see one of the call before.
#[test]
fn launches_in_a_row_keep_their_sums_apart() {
    const CALLS: usize = 40;
    let mut b = CudaBackend::new().unwrap();
    let shapes = [
        (TensorFormat::Int4G32T16, 3072, 1536, SPK_EPI_NONE),
        (TensorFormat::Int4G32T16, 4096, 3072, SPK_EPI_NONE),
        (TensorFormat::Mxfp8T16, 3072, 768, SPK_EPI_NONE),
        (TensorFormat::Mxfp8T16, 768, 3072, SPK_EPI_WHT64_HALF),
    ];
    for (format, n, k, epilogue) in shapes {
        let w = weight(&mut b, format, n, k);
        let sets: Vec<Vec<u8>> = (0..5).map(|i| activations(k, n + 37 * i)).collect();
        let alone: Vec<Vec<Vec<u8>>> = sets.iter().map(|x| (0..MAX_ROWS).map(|m| linear(&mut b, &w, x, m, 1, epilogue)).collect()).collect();
        let calls: Vec<(usize, SpkLinearArgs)> = (0..CALLS)
            .map(|i| {
                let a = SpkLinearArgs {
                    w,
                    x: put(&mut b, &sets[i % sets.len()], MemClass::Scratch),
                    y: put(&mut b, &vec![0u8; MAX_ROWS * n * 2], MemClass::Scratch),
                    ctl: put(&mut b, &SpkStepCtl::default().to_bytes(), MemClass::Control),
                    epilogue,
                    rows: [16, 9, 24, 12, 21, 5, 8][i % 7],
                    row_sel: SPK_ROWS_ALL,
                    wht_sign_mask: 0x9E37_79B9_7F4A_7C15,
                    ..Default::default()
                };
                (i % sets.len(), a)
            })
            .collect();
        for pass in 0..25 {
            for (_, a) in &calls {
                b.launch(&KernelCall::LinearDecode(a)).unwrap();
            }
            b.sync().unwrap();
            for (i, (set, a)) in calls.iter().enumerate() {
                let got = read(&mut b, a.y, a.rows as usize * n * 2);
                for (r, row) in got.chunks_exact(n * 2).enumerate() {
                    let d = differing(row, &alone[*set][r], 2, epilogue == SPK_EPI_WHT64_HALF);
                    assert_eq!(d, 0, "[{n}x{k}] pass {pass}, call {i} of {} rows: row {r} differs from the row alone in {d} of {n} values", a.rows);
                }
                b.write(a.y, &vec![0u8; MAX_ROWS * n * 2]).unwrap();
            }
        }
    }
}

/// Timing aid, not a check: the INT4 layers of a GDP block and the drafter's widest over the rows of
/// a step program, copies of a matrix in turn so that none is still in a cache. `SPK_TIME_ROWS`
/// narrows the row counts.
#[test]
#[ignore = "timing aid"]
fn time_the_int4_layers_of_a_step() {
    let only = std::env::var("SPK_TIME_ROWS").ok().map(|v| v.split(',').map(|x| x.parse::<usize>().unwrap()).collect::<Vec<_>>());
    let mut b = CudaBackend::new().unwrap();
    for (n, k, copies) in [(18432, 3072, 3), (3072, 1536, 24), (3072, 6144, 9)] {
        let one = weight(&mut b, TensorFormat::Int4G32T16, n, k);
        let bytes = read(&mut b, one.dev, one.bytes as usize);
        let weights: Vec<SpkWeight> = (0..copies).map(|_| SpkWeight { dev: put(&mut b, &bytes, MemClass::Scratch), ..one }).collect();
        let x: Vec<f32> = (0..MAX_ROWS * k).map(noise).collect();
        let a = SpkLinearArgs {
            x: put(&mut b, &f32_to_bf16_bytes(&x), MemClass::Scratch),
            y: put(&mut b, &vec![0u8; MAX_ROWS * n * 2], MemClass::Scratch),
            ctl: put(&mut b, &SpkStepCtl::default().to_bytes(), MemClass::Control),
            epilogue: SPK_EPI_NONE,
            row_sel: SPK_ROWS_ALL,
            ..Default::default()
        };
        for &rows in only.as_ref().unwrap_or(&vec![1, 3, 4, 6, 8, 12, 16, 24, 32]) {
            let calls = copies * (72 / copies);
            let mut times: Vec<f64> = (0..9)
                .map(|_| {
                    let t = std::time::Instant::now();
                    for i in 0..calls {
                        b.launch(&KernelCall::LinearDecode(&SpkLinearArgs { w: weights[i % copies], rows: rows as u32, ..a })).unwrap();
                    }
                    b.sync().unwrap();
                    t.elapsed().as_secs_f64() * 1e6 / calls as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            eprintln!("[{n}x{k}] {rows:>2} rows: median {:>6.1} µs, best {:>6.1}, {:>5.1} GB/s", times[4], times[0], one.bytes as f64 / times[4] / 1e3);
        }
    }
}

/// K05: logits, routes and weights of every row of a batch are those of the row alone, and each
/// entry's control block counts its own rows' routes.
#[test]
fn the_router_of_a_batch_gives_a_row_its_own_routes() {
    const E: usize = 512;
    const D: usize = 3072;
    const K: usize = 10;
    let mut b = CudaBackend::new().unwrap();
    let gate: Vec<f32> = (0..E * D).map(|i| 0.05 * noise(i + 3)).collect();
    let bias: Vec<u8> = (0..E).flat_map(|i| (0.02 * noise(i * 7)).to_le_bytes()).collect();
    let x = activations(D, 11);
    let dev = put(&mut b, &f32_to_bf16_bytes(&gate), MemClass::Scratch);
    let gate = SpkWeight { dev, format: TensorFormat::RawBf16 as u16 as u32, n: E as u32, k: D as u32, ..Default::default() };
    let (bias, x_dev) = (put(&mut b, &bias, MemClass::Scratch), put(&mut b, &x, MemClass::Scratch));
    let mut route = |first: usize, rows: usize, entry_rows: usize| {
        let mut zeros = |bytes: usize| put(&mut b, &vec![0u8; bytes], MemClass::Scratch);
        let a = SpkRouterArgs {
            gate,
            bias,
            x: x_dev + (first * D * 2) as u64,
            logits: zeros(rows * E * 4),
            ids: zeros(rows * K * 4),
            weights: zeros(rows * K * 4),
            groups: zeros(GroupsLayout::new(E as u32, rows as u32, K as u32).bytes() as usize),
            ctl: zeros(MAX_ROWS * SpkStepCtl::BYTES),
            routed_scale: 2.5,
            cum_mass: 0.9,
            top_k: K as u32,
            min_k: 6,
            prune: 1,
            rows: rows as u32,
            row_sel: SPK_ROWS_ALL,
            group_width: 16,
            entry_rows: entry_rows as u32,
            ..Default::default()
        };
        b.launch(&KernelCall::RouterTopk(&a)).unwrap();
        b.sync().unwrap();
        let ctl = read(&mut b, a.ctl, MAX_ROWS * SpkStepCtl::BYTES);
        let counts: Vec<u32> = ctl.chunks_exact(SpkStepCtl::BYTES).map(|c| SpkStepCtl::from_bytes(c).active_routes).collect();
        (read(&mut b, a.logits, rows * E * 4), read(&mut b, a.ids, rows * K * 4), read(&mut b, a.weights, rows * K * 4), counts)
    };
    let alone: Vec<_> = (0..MAX_ROWS).map(|m| route(m, 1, 0)).collect();
    // One window (no `entry_rows`), then batches of windows.
    for (rows, entry_rows) in
        [(5, 0), (6, 0), (7, 0), (8, 0), (2, 1), (6, 3), (8, 1), (9, 3), (12, 2), (15, 3), (24, 3), (32, 2), (24, 1), (15, 5), (18, 6), (21, 7), (24, 8)]
    {
        // Entries are as many as the control blocks above hold; a step program has at most sixteen.
        let first = rows * 5 % (MAX_ROWS - rows + 1);
        let (logits, ids, weights, counts) = route(first, rows, entry_rows);
        for r in 0..rows {
            let (l, i, w, _) = &alone[first + r];
            let what = format!("row {} in a batch of {rows}", first + r);
            same_f32(&logits[r * E * 4..(r + 1) * E * 4], l, &format!("{what}: logits"));
            assert!(ids[r * K * 4..(r + 1) * K * 4] == i[..], "{what}: routes");
            same_f32(&weights[r * K * 4..(r + 1) * K * 4], w, &format!("{what}: weights"));
        }
        let window = if entry_rows == 0 { rows } else { entry_rows };
        for (e, &count) in counts.iter().enumerate() {
            let own: u32 = (e * window..(e + 1) * window).filter(|&r| r < rows).map(|r| alone[first + r].3[0]).sum();
            assert_eq!(count, own, "routes counted for entry {e} of a batch of {rows}");
        }
    }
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

/// How the attention tests run a batch: in one call, in one call per entry, or in one per row.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Split {
    Whole,
    Entries,
    Rows,
}

/// K09 over several slots, each with its own ring, ring base and position and, under factor commit,
/// its own chain of factors to replay: every output row and every byte of every ring is what one
/// launch per slot writes. Rings of four entries for windows of up to three rows, of nine for those
/// of up to eight.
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
    let state = |e: usize| -> Vec<u8> {
        let s = (0..(g.recurrent_bytes() / 4) as usize).flat_map(|i| (0.1 * noise(i + 31 * e)).to_le_bytes());
        s.chain(f32_to_bf16_bytes(&(0..g.conv_channels() as usize * 3).map(|i| noise(i + 17 * e)).collect::<Vec<_>>())).collect()
    };
    let before: Vec<u8> = (0..4 * SPK_MAX_ENTRIES as usize).flat_map(state).collect();
    for (entries, rows, ring) in [
        (2usize, 3usize, 4usize),
        (3, 2, 4),
        (5, 3, 4),
        (8, 1, 4),
        (8, 3, 4),
        (9, 2, 4),
        (16, 2, 4),
        (4, 3, 9),
        (3, 4, 9),
        (4, 5, 9),
        (3, 6, 9),
        (2, 7, 9),
        (3, 8, 9),
    ] {
        let ring_bytes = ring * g.state_bytes() as usize;
        // Every commit row the ring allows (up to two or seven records to replay), positions on,
        // before and after the checkpoint grid.
        let ctl: Vec<u8> = (0..entries)
            .flat_map(|e| {
                let (ring_base, commit_row, position) = ((e * 3 % ring) as u32, ((ring - 2) * (e + 1) % (ring - 1)) as u32, 62 + (e * 5 % 7) as u64);
                SpkStepCtl { ring_base, commit_row, position, ..Default::default() }.to_bytes()
            })
            .collect();
        let ctl = put(&mut b, &ctl, MemClass::Control);
        for flags in [0, SPK_GDP_FACTOR_COMMIT] {
            let mut got = vec![];
            for split in [false, true] {
                let rings = put(&mut b, &before[..entries * ring_bytes], MemClass::Scratch);
                let views: Vec<u8> = (0..entries as u64)
                    .flat_map(|e| {
                        let (at, ring_entries) = (rings + e * ring_bytes as u64, ring as u32);
                        SpkSlotView { ring: at, ring_entries, recurrent_bytes: g.state_bytes(), ..Default::default() }.to_bytes()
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
                got.push((read(&mut b, a.out, out_bytes), read(&mut b, rings, entries * ring_bytes)));
            }
            let what = format!("{entries} entries of {rows} rows, ring of {ring}, flags {flags}");
            assert!(got[0].0 == got[1].0, "{what}: outputs");
            assert!(got[0].1 == got[1].1, "{what}: rings");
            assert!(got[0].0.chunks_exact(2).any(|v| v != [0, 0]) && got[0].1 != before[..entries * ring_bytes], "{what}: nothing written");
        }
    }
}

/// K11 and K12 at NemoChonk-Nano's shape over up to sixteen slots, each with its own KV rows, indexer
/// keys and position.
struct Attention {
    b: CudaBackend,
    /// What the slots hold before the step: random codes (no NaN) under small scales.
    kv: Vec<u8>,
    keys: Vec<u8>,
    idx: SpkDsaIndexArgs,
    parts: Dev,
    parts_floats: u32,
}

impl Attention {
    const QH: usize = 16;
    const HD: usize = 256;
    const IH: usize = 4;
    const IDIM: usize = 128;
    const TOPK: usize = 2048;
    const D: usize = 3072;
    const CAPACITY: usize = 2600;
    const KVB: usize = kv_row_bytes(Self::HD as u32) as usize;
    const IKB: usize = index_key_bytes(Self::IDIM as u32) as usize;
    /// What a run leaves, in order.
    const PARTS: [&str; 6] = ["KV rows", "indexer keys", "head_w", "x_ln", "selection", "attention"];

    fn new() -> Attention {
        let mut b = CudaBackend::new().unwrap();
        let bf = |b: &mut CudaBackend, n: usize, seed: usize, s: f32, bias: f32| {
            put(b, &f32_to_bf16_bytes(&(0..n).map(|i| bias + s * noise(i + seed)).collect::<Vec<_>>()), MemClass::Scratch)
        };
        let records = |bytes: usize, codes: usize, seed: u64| -> Vec<u8> {
            let mut v = random(SPK_MAX_ENTRIES as usize * Self::CAPACITY * bytes, seed);
            for rec in v.chunks_exact_mut(bytes) {
                rec[..codes].iter_mut().filter(|c| **c & 0x7F == 0x7F).for_each(|c| *c ^= 1);
                rec[codes..].chunks_exact_mut(4).for_each(|s| s.copy_from_slice(&0.0078125f32.to_le_bytes()));
            }
            v
        };
        let (qh, hd, ih, idim) = (Self::QH as u32, Self::HD as u32, Self::IH as u32, Self::IDIM as u32);
        let wk_wp = bf(&mut b, (Self::IDIM + Self::IH) * Self::D, 5, 0.1, 0.0);
        let parts_floats = smqa_parts_floats(MAX_ROWS as u32, (Self::TOPK / 32) as u32, qh, hd) as u32;
        let idx = SpkDsaIndexArgs {
            qkv: bf(&mut b, MAX_ROWS * (Self::QH + 2) * Self::HD, 1, 2.0, 0.0),
            x: bf(&mut b, MAX_ROWS * Self::D, 2, 1.0, 0.0),
            q_idx: bf(&mut b, MAX_ROWS * Self::IH * Self::IDIM, 3, 1.0, 0.0),
            wk_wp: SpkWeight { dev: wk_wp, format: TensorFormat::RawBf16 as u16 as u32, n: idim + ih, k: Self::D as u32, ..Default::default() },
            q_norm: bf(&mut b, 2 * Self::D, 7, 0.1, 0.5),
            k_norm: bf(&mut b, 2 * Self::IDIM, 8, 0.1, 0.5),
            topk: Self::TOPK as u32,
            from_ctl: 1,
            q_heads: qh,
            head_dim: hd,
            idx_heads: ih,
            idx_dim: idim,
            scores: put(&mut b, &vec![0u8; MAX_ROWS * Self::CAPACITY * 4], MemClass::Scratch),
            scores_stride: Self::CAPACITY as u32,
            scores_rows: MAX_ROWS as u32,
            ..Default::default()
        };
        let parts = put(&mut b, &vec![0u8; parts_floats as usize * 4], MemClass::Scratch);
        let (kv, keys) = (records(Self::KVB, 2 * Self::HD, 21), records(Self::IKB, Self::IDIM, 22));
        Attention { b, kv, keys, idx, parts, parts_floats }
    }

    /// The step of `rows` rows for each of `positions`, on slots as they were at the start.
    fn run(&mut self, positions: &[u64], rows: usize, start_position: u64, split: Split) -> [Vec<u8>; 6] {
        let (entries, n, b) = (positions.len(), positions.len() * rows, &mut self.b);
        let (kv_slot, key_slot) = (Self::CAPACITY * Self::KVB, Self::CAPACITY * Self::IKB);
        let ctl: Vec<u8> = positions.iter().flat_map(|&position| SpkStepCtl { position, ..Default::default() }.to_bytes()).collect();
        let ctl = put(b, &ctl, MemClass::Control);
        let kv = put(b, &self.kv[..entries * kv_slot], MemClass::Scratch);
        let keys = put(b, &self.keys[..entries * key_slot], MemClass::Scratch);
        let views: Vec<u8> = (0..entries)
            .flat_map(|e| {
                let mut v = SpkSlotView { capacity_tokens: Self::CAPACITY as u64, kv_layers: 1, ..Default::default() };
                v.kv_rows[0] = kv + (e * kv_slot) as u64;
                v.index_keys[0] = keys + (e * key_slot) as u64;
                v.to_bytes()
            })
            .collect();
        let slot = put(b, &views, MemClass::Control);
        // Bytes of a row in each buffer.
        let (w_row, x_row, sel_row, out_row) = (Self::IH * 4, Self::D * 2, Self::TOPK * 4, Self::QH * Self::HD * 2);
        let mut zeros = |bytes: usize| put(b, &vec![0u8; bytes], MemClass::Scratch);
        let (head_w, x_ln, sel, out) = (zeros(n * w_row), zeros(n * x_row), zeros(n * sel_row), zeros(n * out_row));
        let idx = SpkDsaIndexArgs { head_w, x_ln, sel, ctl, slot, start_position, rows: n as u32, entry_rows: rows as u32, ..self.idx };
        let att = SpkSmqaArgs {
            qkv: idx.qkv,
            sel,
            out,
            ctl,
            slot,
            rows: n as u32,
            heads: Self::QH as u32,
            head_dim: Self::HD as u32,
            topk: Self::TOPK as u32,
            parts: self.parts,
            parts_floats: self.parts_floats,
            entry_rows: rows as u32,
            ..Default::default()
        };
        let steps: Vec<(SpkDsaIndexArgs, SpkSmqaArgs)> = if split == Split::Rows {
            // Row r of an entry at its place behind the entry's position, over what the rows before
            // it appended: a step of K = 0 at that position.
            let of_row = |i: usize| {
                let (e, r, at) = (i / rows, i % rows, |p: Dev, row_bytes: usize| p + (i * row_bytes) as u64);
                let (ctl, slot) = (ctl + (e * SpkStepCtl::BYTES) as u64, slot + (e * SpkSlotView::BYTES) as u64);
                let (qkv, sel) = (at(idx.qkv, (Self::QH + 2) * Self::HD * 2), at(sel, sel_row));
                let start_position = start_position + r as u64;
                let (x, q_idx) = (at(idx.x, x_row), at(idx.q_idx, Self::IH * Self::IDIM * 2));
                let (head_w, x_ln) = (at(head_w, w_row), at(x_ln, x_row));
                (
                    SpkDsaIndexArgs { qkv, x, q_idx, head_w, x_ln, sel, ctl, slot, start_position, rows: 1, entry_rows: 0, ..idx },
                    SpkSmqaArgs { qkv, sel, out: at(out, out_row), ctl, slot, rows: 1, entry_rows: 0, ..att },
                )
            };
            (0..n).map(of_row).collect()
        } else {
            vec![(idx, att)]
        };
        for (idx, att) in &steps {
            launch(b, KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_APPEND, ..*idx }), split == Split::Entries);
            launch(b, KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..*idx }), split == Split::Entries);
            launch(b, KernelCall::SmqaAttend(att), split == Split::Entries);
        }
        [(kv, entries * kv_slot), (keys, entries * key_slot), (head_w, n * w_row), (x_ln, n * x_row), (sel, n * sel_row), (out, n * out_row)]
            .map(|(dev, bytes)| read(b, dev, bytes))
    }
}

/// K11 and K12 over several slots: slots that see fewer positions than the top-k, just as many, and
/// all their capacity. KV rows, keys, the selection and the attention are, bit for bit, what one
/// call per slot leaves.
#[test]
fn the_attention_of_a_batch_is_its_entries_attentions() {
    const TOPK: usize = Attention::TOPK;
    let mut a = Attention::new();
    for (entries, rows, start_position) in
        [(2usize, 3usize, 0u64), (3, 2, 0), (8, 3, 0), (9, 1, 0), (16, 2, 0), (8, 1, 0), (5, 1, 1), (4, 5, 0), (4, 6, 0), (3, 7, 0), (3, 8, 0)]
    {
        let last = (Attention::CAPACITY - rows) as u64 - start_position;
        let positions = [2300, 37, 2046, last, 2100, 0, 2590 - rows as u64, 2048, 2331, 0, 1700, 2111, 2060, 42, 2250, last];
        let got = [Split::Whole, Split::Entries].map(|split| a.run(&positions[..entries], rows, start_position, split));
        for (i, what) in Attention::PARTS.iter().enumerate() {
            assert!(got[0][i] == got[1][i], "{entries} entries of {rows} rows at + {start_position}: {what}");
        }
        assert!(got[0][0] != a.kv[..got[0][0].len()] && got[0][1] != a.keys[..got[0][1].len()], "nothing appended");
        // Entry 0 selects 2,048 of its 2,301 positions; its attention is a number.
        let sel: Vec<i32> = got[0][4][..TOPK * 4].chunks_exact(4).map(|v| i32::from_le_bytes(v.try_into().unwrap())).collect();
        assert!(sel.windows(2).all(|w| w[0] < w[1]) && sel[0] >= 0 && sel[TOPK - 1] > TOPK as i32, "the selection of entry 0");
        assert!(bf16_slice_to_f32(&got[0][5]).iter().all(|v| v.is_finite()) && got[0][5].iter().any(|&v| v != 0), "the attention");
    }
}

/// A window of 1 + K rows leaves what its rows leave one step after the other: the KV rows and keys
/// they append, their selections among the positions up to their own, and their attention, bit for
/// bit. That is what makes a draft verified in a window the token K = 0 emits (G-X1).
#[test]
fn the_attention_of_a_window_is_its_rows_attentions() {
    let mut a = Attention::new();
    for rows in 2..=8usize {
        // Windows behind the top-k, across it, up to it, and of a slot that starts empty.
        for position in [2300u64, 2045, 2048 - rows as u64, 37, 0] {
            let got = [Split::Whole, Split::Rows].map(|split| a.run(&[position], rows, 0, split));
            for (i, what) in Attention::PARTS.iter().enumerate() {
                assert!(got[0][i] == got[1][i], "a window of {rows} rows at {position}: {what}");
            }
        }
    }
    // And in the company of other windows.
    let positions = [2300u64, 37, 2045];
    let got = [Split::Whole, Split::Rows].map(|split| a.run(&positions, 8, 0, split));
    for (i, what) in Attention::PARTS.iter().enumerate() {
        assert!(got[0][i] == got[1][i], "three windows of eight rows: {what}");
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
        for (entries, e) in
            [(2usize, 3usize), (3, 3), (4, 3), (5, 3), (8, 3), (5, 1), (8, 1), (8, 2), (9, 2), (16, 2), (1, 3), (1, 5), (1, 8), (4, 5), (3, 7), (3, 8)]
        {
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

/// `NUMERIC_FAULT` says whose logits were not numbers: the engine ends that request, and the others go on
/// (ARCHITECTURE.md §9.4). Whatever head a step has, a NaN raises it in the block of its own entry and in no other.
#[test]
fn a_nan_is_the_fault_of_its_own_entry() {
    let mut b = CudaBackend::new().unwrap();
    let (v, d, cap) = (1040usize, 1088usize, 256usize);
    let h = head(&mut b, v, d, 3);
    let screen = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE;
    let heads = [screen, SPK_HEAD_FULL, SPK_HEAD_FULL | screen];
    for (entries, e, ops) in [(4usize, 3usize), (16, 2)].into_iter().flat_map(|(entries, e)| heads.map(|ops| (entries, e, ops))) {
        let rows = entries * e;
        for bad in 0..=rows {
            let mut x: Vec<f32> = (0..rows * d).map(|i| noise(i * 31 + 5)).collect();
            if bad < rows {
                x[bad * d + 77] = f32::NAN;
            }
            let a = SpkHeadArgs {
                head: h.head,
                q2_codes: h.codes,
                q2_params: h.params,
                x: put(&mut b, &f32_to_bf16_bytes(&x), MemClass::Scratch),
                logits: put(&mut b, &vec![0u8; rows * v * 4], MemClass::Scratch),
                approx: put(&mut b, &vec![0u8; rows * v * 4], MemClass::Scratch),
                cand_ids: put(&mut b, &vec![0u8; rows * cap * 4], MemClass::Scratch),
                cand_logits: put(&mut b, &vec![0u8; rows * cap * 4], MemClass::Scratch),
                ctl: put(&mut b, &control_blocks(entries), MemClass::Control),
                margin: 1.5,
                min_rank: 16,
                ops,
                rows: rows as u32,
                cap: cap as u32,
                row_sel: SPK_ROWS_ALL,
                entry_rows: e as u32,
                ..Default::default()
            };
            launch(&mut b, KernelCall::HeadScreen(&a), false);
            let ctl = read(&mut b, a.ctl, entries * SpkStepCtl::BYTES);
            let faulty = |i: &usize| SpkStepCtl::from_bytes(&ctl[i * SpkStepCtl::BYTES..][..SpkStepCtl::BYTES]).flags_out & CTL_NUMERIC_FAULT != 0;
            let own: &[usize] = if bad < rows { &[bad / e] } else { &[] };
            assert_eq!((0..entries).filter(faulty).collect::<Vec<_>>(), own, "ops {ops:#x}, {entries} entries of {e}, a NaN in row {bad}");
        }
    }
}

/// Where two buffers first differ in a byte or in length. None: they are the same bits, those of a NaN included, of which
/// [`same_f32`] takes one for another.
fn first_other_byte(a: &[u8], b: &[u8]) -> Option<usize> {
    let common = a.iter().zip(b).position(|(p, q)| p != q);
    common.or((a.len() != b.len()).then_some(a.len().min(b.len())))
}

/// What the test below rests on: one bit of a logit or of a control block is a difference, wherever it is.
#[test]
fn a_bit_of_a_full_head_is_a_difference() {
    let logits: Vec<u8> = [1.0f32, f32::from_bits(0x7FC0_0000), 0.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let controls = control_blocks(2);
    for buffer in [&logits, &controls] {
        assert_eq!(first_other_byte(buffer, buffer), None);
        for bit in 0..buffer.len() * 8 {
            let mut other = buffer.clone();
            other[bit / 8] ^= 1 << (bit % 8);
            assert_eq!((first_other_byte(buffer, &other), first_other_byte(&other, buffer)), (Some(bit / 8), Some(bit / 8)), "bit {bit}");
        }
        let short = &buffer[..buffer.len() - 1];
        assert_eq!((first_other_byte(buffer, short), first_other_byte(short, buffer)), (Some(short.len()), Some(short.len())));
    }
    // Another NaN passes for the same value elsewhere in this file, and not here.
    let mut nan = logits.clone();
    nan[4] ^= 1;
    same_f32(&logits, &nan, "a NaN");
    assert_eq!(first_other_byte(&logits, &nan), Some(4));
}

/// The full LM head of a batch at its released shape, where entries share a read of it: the logits and the control blocks
/// are those of a call per entry to the bit, also with a row that is not a number at either side of every entry's boundary.
#[test]
fn the_full_head_of_a_batch_is_its_entries_full_heads() {
    let mut b = CudaBackend::new().unwrap();
    let (v, d) = (262_144usize, 3072usize);
    let h = head(&mut b, v, d, 3);
    for (entries, e) in [(8usize, 2usize), (16, 2), (16, 1), (5, 3), (6, 5), (4, 7), (8, 4)] {
        let rows = entries * e;
        let clean: Vec<f32> = (0..rows * d).map(|i| noise(i * 31 + 5)).collect();
        let edges = (0..rows).filter(|r| r % e == 0 || r % e == e - 1);
        let a = SpkHeadArgs {
            head: h.head,
            x: put(&mut b, &vec![0u8; rows * d * 2], MemClass::Scratch),
            logits: put(&mut b, &vec![0u8; rows * v * 4], MemClass::Scratch),
            ctl: put(&mut b, &control_blocks(entries), MemClass::Control),
            ops: SPK_HEAD_FULL,
            rows: rows as u32,
            row_sel: SPK_ROWS_ALL,
            entry_rows: e as u32,
            ..Default::default()
        };
        for bad in std::iter::once(None).chain(edges.flat_map(|r| [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(|v| Some((r, v))))) {
            let mut x = clean.clone();
            if let Some((r, value)) = bad {
                x[r * d + 77] = value;
            }
            b.write(a.x, &f32_to_bf16_bytes(&x)).unwrap();
            let mut run = |split: bool| {
                b.write(a.logits, &vec![0xAA; rows * v * 4]).unwrap();
                b.write(a.ctl, &control_blocks(entries)).unwrap();
                launch(&mut b, KernelCall::HeadScreen(&a), split);
                (read(&mut b, a.logits, rows * v * 4), read(&mut b, a.ctl, entries * SpkStepCtl::BYTES))
            };
            let (got, want) = (run(false), run(true));
            let what = format!("{entries} entries of {e}, {bad:?}");
            assert_eq!((got.0.len(), got.1.len()), (rows * v * 4, entries * SpkStepCtl::BYTES), "{what}");
            assert_eq!(first_other_byte(&got.0, &want.0), None, "{what}: a byte of the logits");
            assert_eq!(first_other_byte(&got.1, &want.1), None, "{what}: a byte of the control blocks");
            let faulty = |i: &usize| SpkStepCtl::from_bytes(&got.1[i * SpkStepCtl::BYTES..][..SpkStepCtl::BYTES]).flags_out & CTL_NUMERIC_FAULT != 0;
            assert_eq!((0..entries).filter(faulty).collect::<Vec<_>>(), bad.map(|(r, _)| r / e).into_iter().collect::<Vec<_>>(), "{what}");
        }
    }
}

/// The bare full head of `entries` entries of `e` rows, with an input, logits and control blocks of its own.
fn full_head_call(b: &mut CudaBackend, head: SpkWeight, entries: usize, e: usize) -> SpkHeadArgs {
    let (rows, v, d) = (entries * e, head.n as usize, head.k as usize);
    SpkHeadArgs {
        head,
        x: put(b, &vec![0u8; rows * d * 2], MemClass::Scratch),
        logits: put(b, &vec![0u8; rows * v * 4], MemClass::Scratch),
        ctl: put(b, &control_blocks(entries), MemClass::Control),
        ops: SPK_HEAD_FULL,
        rows: rows as u32,
        row_sel: SPK_ROWS_ALL,
        entry_rows: e as u32,
        ..Default::default()
    }
}

/// The same head as the engine runs it: captured once, and replayed over whatever its buffers hold by then. Two captures, one
/// window for all entries and a call per entry, against calls per entry that no graph has, each with buffers of its own.
/// Every replay finds another input, other logits and other control blocks, so what an earlier one left is a difference.
#[test]
fn a_captured_full_head_of_a_batch_replays_its_entries_full_heads() {
    let mut b = CudaBackend::new().unwrap();
    let (v, d) = (262_144usize, 3072usize);
    let h = head(&mut b, v, d, 3);
    for (entries, e) in [(8usize, 2usize), (16, 2)] {
        let rows = entries * e;
        let fill = |round: usize| vec![[0xAAu8, 0x55][round % 2]; rows * v * 4];
        let controls = |round: usize| {
            let mut blocks = control_blocks(entries);
            blocks.chunks_exact_mut(SpkStepCtl::BYTES).for_each(|c| c[..8].copy_from_slice(&(round as u64 + 1).to_le_bytes())); // request_seed
            blocks
        };
        let reset = |b: &mut CudaBackend, a: &SpkHeadArgs, x: &[u8], round: usize| {
            b.write(a.x, x).unwrap();
            b.write(a.logits, &fill(round)).unwrap();
            b.write(a.ctl, &controls(round)).unwrap();
        };
        let outputs = |b: &mut CudaBackend, a: &SpkHeadArgs| (read(b, a.logits, rows * v * 4), read(b, a.ctl, entries * SpkStepCtl::BYTES));

        let [eager, shared, split] = [(); 3].map(|_| full_head_call(&mut b, h.head, entries, e));
        let eager_calls = KernelCall::HeadScreen(&eager).split_entries().unwrap().expect("a batched call");
        let split_calls = KernelCall::HeadScreen(&split).split_entries().unwrap().expect("a batched call");
        for a in [&shared, &split] {
            reset(&mut b, a, &vec![0u8; rows * d * 2], 0);
        }
        b.sync().unwrap();
        // Between begin and end there are launches and nothing else.
        b.begin_graph().unwrap();
        b.launch(&KernelCall::HeadScreen(&shared)).unwrap();
        let window = b.end_graph().unwrap();
        // The device cuts a capture behind its 16th call. Sixteen entries, a call each, would leave the second part empty, so
        // they are two graphs. The engine has one call for all of them.
        let mut by_entry = vec![];
        for calls in split_calls.chunks(8) {
            b.begin_graph().unwrap();
            for call in calls {
                b.launch(&call.as_call()).unwrap();
            }
            by_entry.push(b.end_graph().unwrap());
        }
        let captured = [("one window", shared, vec![window]), ("a call per entry", split, by_entry)];
        for (name, a, _) in &captured {
            assert!(outputs(&mut b, a) == (fill(0), controls(0)), "{entries} entries of {e}, {name}: the capture ran what it recorded");
        }

        // Clean; a fault in every row, each of which is at a boundary of its entry; clean; one on either side of every
        // boundary between two entries; one in the first and the last row; clean.
        let mut rounds: Vec<Vec<usize>> = vec![vec![]];
        rounds.extend((0..rows).map(|r| vec![r]));
        rounds.push(vec![]);
        rounds.extend((1..entries).map(|entry| vec![entry * e - 1, entry * e]));
        rounds.extend([vec![0, rows - 1], vec![]]);
        let mut before: Vec<u8> = vec![];
        for (round, faults) in rounds.iter().enumerate() {
            let what = format!("{entries} entries of {e}, replay {round}, faults in rows {faults:?}");
            let mut x: Vec<f32> = (0..rows * d).map(|i| noise(i * 31 + 5 + round * 7919)).collect();
            let mut want_ctl = controls(round);
            for (i, &r) in faults.iter().enumerate() {
                x[r * d + 77] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][(round + i) % 3];
                let block = &mut want_ctl[r / e * SpkStepCtl::BYTES..][..SpkStepCtl::BYTES];
                let mut ctl = SpkStepCtl::from_bytes(block);
                ctl.flags_out |= CTL_NUMERIC_FAULT;
                block.copy_from_slice(&ctl.to_bytes());
            }
            let x = f32_to_bf16_bytes(&x);
            for a in [&eager, &shared, &split] {
                reset(&mut b, a, &x, round);
            }
            for call in &eager_calls {
                b.launch(&call.as_call()).unwrap();
            }
            b.sync().unwrap();
            let want = outputs(&mut b, &eager);
            assert!(want.1 == want_ctl, "{what}: eager, byte {:?} of the control blocks", first_other_byte(&want.1, &want_ctl));
            assert!(want.0 != before, "{what}: the logits of the replay before would pass");
            for (name, a, graphs) in &captured {
                let unrun = outputs(&mut b, a);
                assert!(unrun == (fill(round), controls(round)), "{what}: another call wrote the buffers of {name}");
                assert!(unrun.0 != want.0 && (faults.is_empty() || unrun.1 != want.1), "{what}: {name} would pass without a replay");
                for &graph in graphs {
                    b.run_graph(graph).unwrap();
                }
                b.sync().unwrap();
                let got = outputs(&mut b, a);
                assert!(got.0 == want.0, "{what}: {name}, byte {:?} of the logits", first_other_byte(&got.0, &want.0));
                assert!(got.1 == want.1, "{what}: {name}, byte {:?} of the control blocks", first_other_byte(&got.1, &want.1));
            }
            before = want.0;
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
        for (entries, e) in [(2usize, 1usize), (4, 1), (5, 1), (8, 1), (9, 1), (16, 1), (4, 2), (1, 3)] {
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

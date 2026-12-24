//! K06 on the device at NemoChonk-Nano's expert geometry (W1 [4096, 768], W2 [768, 4096], W25Q2):
//! one token, which takes the line kernel (`k_expert_line`: whole code lines, the tensor core's
//! diagonal as group sums), against the reference backend through the shadow backend. The tiny
//! fixture cannot reach this path: its expert rows have fewer than eight scale groups. The same
//! records placed off a line boundary take the general kernel and must agree as well. K08 (MXFP4,
//! the drafter's experts at the same geometry) is held to the same checks, and so is K08 over records
//! of format 22, whose scales are packed (`k08_s2.cu`; off a line boundary, the general kernel again).
//! The rows of a step program take the line kernel up to four, the batch kernel (`k06_batch.cu`: one
//! read of an expert for eight routes) from five on: bit for bit the same row either way. W1 of K08 has such a
//! kernel from two rows on (`k08_batch.cu`).
//! A window of many tokens (K07) takes the blocked GEMM (`k_expert_gemm`) and is held to the
//! reference the same way, with experts of 1 to more than 96 routes and pruned slots; K08's
//! (`k_expert_mxfp4_gemm`, k08_prefill.cu) is held to the bits of the general kernel as well.
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkExpertArgs, SpkWeight, SPK_STEP_ROWS};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::{ExpertGeom, W25_SIGN_MASK};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::shadow::ShadowBackend;
use sparkplug_cuda::CudaBackend;
use sparkplug_mxfp4s2::record::encode_record;
use sparkplug_mxfp4s2::Layout;
use std::time::Instant;

const N_MID: usize = 4096;
const K_LAT: usize = 768;
const EXPERTS: usize = 12;
const TOP_K: u32 = 10;

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn hash(i: u64) -> u64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The expert format under test: K06's W25Q2 or K08's MXFP4 and MXFP4_S2.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Fmt {
    W25,
    Fp4,
    S2,
}

impl Fmt {
    fn call(self, a: &SpkExpertArgs) -> KernelCall<'_> {
        match self {
            Fmt::W25 => KernelCall::W25Decode(a),
            Fmt::Fp4 | Fmt::S2 => KernelCall::Mxfp4Moe(a),
        }
    }
    fn family(self) -> &'static str {
        match self {
            Fmt::W25 => "K06",
            Fmt::Fp4 | Fmt::S2 => "K08",
        }
    }
}

/// `EXPERTS` records: every code pattern; W25 FP16 scales spread over three binades and both
/// signs, MXFP4 E8M0 scales over four binades. MXFP4_S2 has MXFP4's, but for one scale in every
/// seventh row, which is too far from the others to be packed.
fn records(fmt: Fmt) -> (Vec<u8>, [u64; 4], u64) {
    let geom = ExpertGeom { n_mid: N_MID, k_lat: K_LAT };
    if fmt == Fmt::S2 {
        let (mut mxfp4, so, size) = records(Fmt::Fp4);
        let lay = Layout::new(geom);
        let mut r = vec![];
        for rec in mxfp4.chunks_exact_mut(size as usize) {
            for (at, rows, blocks) in [(so[1] as usize, N_MID, K_LAT / 32), (so[3] as usize, K_LAT, N_MID / 32)] {
                (3..rows).step_by(7).for_each(|row| rec[at + row * blocks + row % blocks] = 127);
            }
            let far = encode_record(&lay, rec, &mut r).unwrap();
            assert!(far.w1_fallback > 0 && far.w2_fallback > 0 && far.packed_fraction() > 0.8);
        }
        return (r, so, lay.record_bytes);
    }
    let (so, rec) = if fmt == Fmt::W25 { geom.w25_sub_offsets() } else { geom.mxfp4_sub_offsets() };
    let mut r = vec![0u8; EXPERTS * rec as usize];
    for (i, chunk) in r.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&hash(i as u64).to_le_bytes());
    }
    for e in 0..EXPERTS {
        let base = e * rec as usize;
        for (lo, hi) in [(so[1] as usize, so[2] as usize), (so[3] as usize, rec as usize)] {
            if fmt == Fmt::Fp4 {
                for (j, o) in (base + lo..base + hi).enumerate() {
                    r[o] = 120 + (hash((e * 7_000_003 + lo + j) as u64) % 4) as u8;
                }
                continue;
            }
            for (j, o) in (base + lo..base + hi).step_by(2).enumerate() {
                let h = hash((e * 7_000_003 + lo + j) as u64);
                let scale = (0.01 + (h % 1000) as f32 * 6e-5) * if h & 0x1000 == 0 { 1.0 } else { -1.0 };
                r[o..o + 2].copy_from_slice(&f32_to_f16_bytes(&[scale]));
            }
        }
    }
    (r, so, rec)
}

/// One token routed to `routes` (expert, slot, weight), one group per route unless an expert
/// repeats, in which case its routes share a group.
fn groups<B: Backend>(b: &mut B, n_experts: u32, routes: &[(u32, u32, f32)]) -> Dev {
    let lay = GroupsLayout::new(n_experts, 1, TOP_K);
    let mut rec = vec![0u8; lay.bytes() as usize];
    let mut put_i32 = |off: u64, v: &[i32]| {
        for (i, x) in v.iter().enumerate() {
            rec[off as usize + 4 * i..off as usize + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    let mut experts: Vec<u32> = vec![];
    for &(e, _, _) in routes {
        if !experts.contains(&e) {
            experts.push(e);
        }
    }
    let ordered: Vec<(u32, u32, f32)> = experts.iter().flat_map(|&e| routes.iter().copied().filter(move |r| r.0 == e)).collect();
    put_i32(0, &[experts.len() as i32]);
    put_i32(lay.expert_off(), &experts.iter().map(|&e| e as i32).collect::<Vec<_>>());
    put_i32(lay.count_off(), &experts.iter().map(|&e| routes.iter().filter(|r| r.0 == e).count() as i32).collect::<Vec<_>>());
    put_i32(lay.token_off(), &vec![0; ordered.len()]);
    put_i32(lay.slot_off(), &ordered.iter().map(|r| r.1 as i32).collect::<Vec<_>>());
    put_i32(lay.weight_off(), &ordered.iter().map(|r| r.2.to_bits() as i32).collect::<Vec<_>>());
    put(b, &rec, MemClass::Scratch)
}

/// `copies` × `EXPERTS` records at `offset` in a line-aligned block, one input row and the scratch of
/// one token. Returns the arguments (without a `Groups` record) and the expert count.
fn setup<B: Backend>(b: &mut B, offset: u64, copies: usize, salt: u64) -> (SpkExpertArgs, u32) {
    setup_as(Fmt::W25, b, offset, copies, salt)
}

fn setup_as<B: Backend>(fmt: Fmt, b: &mut B, offset: u64, copies: usize, salt: u64) -> (SpkExpertArgs, u32) {
    let (bytes, so, rec) = records(fmt);
    let base = b.alloc((bytes.len() * copies) as u64 + 128, MemClass::Scratch).unwrap().dev;
    assert_eq!(base % 128, 0, "allocations are line-aligned");
    for c in 0..copies {
        b.write(base + offset + (c * bytes.len()) as u64, &bytes).unwrap();
    }
    let experts = SpkWeight {
        dev: base + offset,
        bytes: (bytes.len() * copies) as u64,
        format: match fmt {
            Fmt::W25 => TensorFormat::W25Q2,
            Fmt::Fp4 => TensorFormat::Mxfp4,
            Fmt::S2 => TensorFormat::Mxfp4S2,
        } as u32,
        n: N_MID as u32,
        k: K_LAT as u32,
        stride_bytes: rec,
        sub_offsets: so,
        aux: match fmt {
            Fmt::W25 => W25_SIGN_MASK,
            Fmt::Fp4 => 0,
            Fmt::S2 => Layout::new(ExpertGeom { n_mid: N_MID, k_lat: K_LAT }).s1_words,
        },
        ..Default::default()
    };
    let x: Vec<f32> = (0..K_LAT).map(|i| (hash(salt * 1_000_003 + i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
    let a = put(b, &f32_to_f16_bytes(&x), MemClass::Scratch);
    let h = put(b, &vec![0u8; TOP_K as usize * N_MID * 2], MemClass::Scratch);
    let y = put(b, &vec![0u8; TOP_K as usize * K_LAT * 4], MemClass::Scratch);
    let out = put(b, &vec![0u8; K_LAT * 2], MemClass::Scratch);
    let nw: Vec<f32> = (0..K_LAT).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let latent_norm_weight = put(b, &f32_to_bf16_bytes(&nw), MemClass::Scratch);
    let args = SpkExpertArgs { experts, a, h, y, out, latent_norm_weight, eps: 1e-5, clamp: 16.0, rows: 1, top_k: TOP_K, ..Default::default() };
    (args, (EXPERTS * copies) as u32)
}

fn run(offset: u64, routes: &[(u32, u32, f32)], salt: u64) {
    run_as(Fmt::W25, offset, routes, salt)
}

fn run_as(fmt: Fmt, offset: u64, routes: &[(u32, u32, f32)], salt: u64) {
    let (mut b, parity) = ShadowBackend::new().expect("backend");
    let (mut args, n) = setup_as(fmt, &mut b, offset, 1, salt);
    args.groups = groups(&mut b, n, routes);
    b.launch(&fmt.call(&args)).unwrap();
    b.sync().unwrap();
    let mut got = vec![0u8; K_LAT * 2];
    b.read(args.out, &mut got).unwrap();
    let got = bf16_slice_to_f32(&got);
    assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v.abs() > 0.1), "the output is degenerate");
    let rep = parity.snapshot();
    eprintln!("{} at model geometry, records at offset {offset}, {} routes:\n{}", fmt.family(), routes.len(), rep.table());
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    assert!(rep.reference_only().is_empty() && rep.families.get(fmt.family()).is_some_and(|f| f.launches == 1));
}

/// A `Groups` record over `rows` tokens: routes (token, expert, slot, weight), grouped by expert in
/// order of first appearance.
fn window_groups<B: Backend>(b: &mut B, n_experts: u32, rows: u32, routes: &[(u32, u32, u32, f32)]) -> Dev {
    let lay = GroupsLayout::new(n_experts, rows, TOP_K);
    let mut rec = vec![0u8; lay.bytes() as usize];
    let mut put_i32 = |off: u64, v: &[i32]| {
        for (i, x) in v.iter().enumerate() {
            rec[off as usize + 4 * i..off as usize + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    let mut experts: Vec<u32> = vec![];
    for r in routes {
        if !experts.contains(&r.1) {
            experts.push(r.1);
        }
    }
    let ordered: Vec<(u32, u32, u32, f32)> = experts.iter().flat_map(|&e| routes.iter().copied().filter(move |r| r.1 == e)).collect();
    put_i32(0, &[experts.len() as i32]);
    put_i32(lay.expert_off(), &experts.iter().map(|&e| e as i32).collect::<Vec<_>>());
    put_i32(lay.count_off(), &experts.iter().map(|&e| routes.iter().filter(|r| r.1 == e).count() as i32).collect::<Vec<_>>());
    put_i32(lay.token_off(), &ordered.iter().map(|r| r.0 as i32).collect::<Vec<_>>());
    put_i32(lay.slot_off(), &ordered.iter().map(|r| r.2 as i32).collect::<Vec<_>>());
    put_i32(lay.weight_off(), &ordered.iter().map(|r| r.3.to_bits() as i32).collect::<Vec<_>>());
    put(b, &rec, MemClass::Scratch)
}

/// K07 over a window: expert 3 takes every token (two chunks of routes, the second partial), expert
/// 0 one token, expert 11 nine (a batch and one route), expert 7 seventeen; most slots stay pruned
/// and the last token keeps a single route. Both stages run tile groups with dead warps (W1: 256
/// tiles in groups of 24) and whole ones (W2: 48 tiles).
#[test]
fn a_window_takes_the_gemm_and_meets_the_reference() {
    const ROWS: u32 = 120;
    let (mut b, parity) = ShadowBackend::new().expect("backend");
    let (mut args, n) = setup(&mut b, 0, 1, 5);
    let rows = ROWS as usize;
    let x: Vec<f32> = (0..rows * K_LAT).map(|i| (hash(77 + i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
    args.a = put(&mut b, &f32_to_f16_bytes(&x), MemClass::Scratch);
    args.h = put(&mut b, &vec![0u8; rows * TOP_K as usize * N_MID * 2], MemClass::Scratch);
    args.y = put(&mut b, &vec![0u8; rows * TOP_K as usize * K_LAT * 4], MemClass::Scratch);
    args.out = put(&mut b, &vec![0u8; rows * K_LAT * 2], MemClass::Scratch);
    args.rows = ROWS;
    args.chunk_rows = ROWS;
    let mut routes: Vec<(u32, u32, u32, f32)> = (0..ROWS).map(|t| (t, 3, t % 3, 0.2 + (t % 5) as f32 * 0.03)).collect();
    routes.push((40, 0, 9, 0.4));
    routes.extend((0..9).map(|i| (10 + 11 * i, 11, 4 + i % 2, 0.15)));
    routes.extend((0..17).map(|i| (2 + 6 * i, 7, 6 + i % 3, 0.05 + i as f32 * 0.01)));
    args.groups = window_groups(&mut b, n, ROWS, &routes);
    b.launch(&KernelCall::W25Prefill(&args)).unwrap();
    b.sync().unwrap();
    let mut got = vec![0u8; rows * K_LAT * 2];
    b.read(args.out, &mut got).unwrap();
    let got = bf16_slice_to_f32(&got);
    assert!(got.iter().all(|v| v.is_finite()) && got.chunks(K_LAT).all(|row| row.iter().any(|&v| v.abs() > 0.1)), "the output is degenerate");
    let rep = parity.snapshot();
    eprintln!("K07 at model geometry, {ROWS} tokens, {} routes:\n{}", routes.len(), rep.table());
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    assert!(rep.reference_only().is_empty() && rep.families.get("K07").is_some_and(|f| f.launches == 1));
}

/// Seven routes over ten slots (three slots pruned), an expert routed twice, the first and the
/// last record of the tensor.
const ROUTES: [(u32, u32, f32); 7] = [(3, 0, 0.21), (0, 1, 0.17), (11, 2, 0.13), (7, 4, 0.12), (5, 5, 0.11), (3, 8, 0.09), (9, 9, 0.07)];

#[test]
fn one_token_takes_the_line_kernel_and_meets_the_reference() {
    for fmt in [Fmt::W25, Fmt::Fp4, Fmt::S2] {
        run_as(fmt, 0, &ROUTES, 1);
        // All ten slots routed, ten different experts.
        let full: Vec<(u32, u32, f32)> = (0..TOP_K).map(|s| ((s * 5 + 1) % EXPERTS as u32, s, 0.3 / (1 + s) as f32)).collect();
        run_as(fmt, 0, &full, 2);
        // A single route.
        run_as(fmt, 0, &[(6, 3, 0.9)], 3);
    }
}

#[test]
fn records_off_a_line_boundary_take_the_general_kernel_and_meet_the_reference() {
    run(64, &ROUTES, 1);
    run_as(Fmt::Fp4, 64, &ROUTES, 1);
    run_as(Fmt::S2, 64, &ROUTES, 1);
}

/// Routes (token, expert, slot, weight) of a window whose rows share experts: expert 3 is every
/// row's, expert 7 two rows', one row keeps only three routes (the rest of its slots pruned), and an
/// expert is routed by the last row alone.
fn shared_routes(rows: u32) -> Vec<(u32, u32, u32, f32)> {
    let mut routes = vec![];
    for t in 0..rows {
        let mut mine: Vec<u32> = vec![3, (t * 5 + 1) % EXPERTS as u32, 7 + (t % 2) * 3, (t + 9) % EXPERTS as u32];
        if t != 1 {
            mine.extend([0, 11, 5 + t % 3]);
        }
        mine.dedup();
        let mut seen = vec![];
        for (s, e) in mine.into_iter().enumerate() {
            if !seen.contains(&e) {
                seen.push(e);
                routes.push((t, e, (s as u32 * 3 + t) % TOP_K, 0.05 + 0.03 * s as f32 + 0.01 * t as f32));
            }
        }
    }
    routes
}

/// A step gives every row the bits that row gets alone, whichever kernel takes it (the line kernel
/// for few rows, the batch kernel for more) and however the rows share experts: `h`, `y` and `out` of
/// every routed slot, compared bit for bit with the row run as a window of one.
#[test]
fn a_window_whose_rows_share_experts_gives_every_row_the_bits_it_has_alone() {
    window_rows_have_their_bits_alone(Fmt::W25);
    window_rows_have_their_bits_alone(Fmt::Fp4);
    window_rows_have_their_bits_alone(Fmt::S2);
}

/// Activations of like size (`wide` false), or of sizes 2^-14 … 2^3: there the order of a sum shows
/// in its bits.
fn activations(rows: u32, wide: bool) -> Vec<f32> {
    let even = |i: u64| (hash(313 + i) % 4001) as f32 / 1000.0 - 2.0;
    let spread = |i: u64| even(i) * 0.5f32.powi((hash(77 + i) % 18) as i32 - 2);
    (0..rows as u64 * K_LAT as u64).map(|i| if wide { spread(i) } else { even(i) }).collect()
}

/// `setup_as` with an input, the scratch and an output of `rows` tokens.
fn setup_rows<B: Backend>(fmt: Fmt, b: &mut B, rows: u32) -> (SpkExpertArgs, u32) {
    let (args, n) = setup_as(fmt, b, 0, 1, 7);
    let r = rows as usize;
    let mut room = |bytes: usize| b.alloc(bytes as u64, MemClass::Scratch).unwrap().dev;
    let (a, h) = (room(r * K_LAT * 2), room(r * TOP_K as usize * N_MID * 2));
    let (y, out) = (room(r * TOP_K as usize * K_LAT * 4), room(r * K_LAT * 2));
    (SpkExpertArgs { a, h, y, out, rows, chunk_rows: rows, ..args }, n)
}

/// One call over the rows of `x`: `h`, `y` and `out` as it leaves them, over scratch that was zero.
fn step_bits<B: Backend>(fmt: Fmt, b: &mut B, args: &SpkExpertArgs, n: u32, x: &[f32], routes: &[(u32, u32, u32, f32)]) -> [Vec<u8>; 3] {
    let r = x.len() / K_LAT;
    let args = SpkExpertArgs { rows: r as u32, chunk_rows: r as u32, groups: window_groups(b, n, r as u32, routes), ..*args };
    let sizes = [(args.h, r * TOP_K as usize * N_MID * 2), (args.y, r * TOP_K as usize * K_LAT * 4), (args.out, r * K_LAT * 2)];
    b.write(args.a, &f32_to_f16_bytes(x)).unwrap();
    for (dev, bytes) in sizes {
        b.write(dev, &vec![0u8; bytes]).unwrap();
    }
    b.launch(&fmt.call(&args)).unwrap();
    b.sync().unwrap();
    sizes.map(|(dev, bytes)| {
        let mut v = vec![0u8; bytes];
        b.read(dev, &mut v).unwrap();
        v
    })
}

fn window_rows_have_their_bits_alone(fmt: Fmt) {
    // The windows of several slots: a trunk's experts are W25 (K06) or MXFP4 (K08), and see up to 32 rows either way.
    let most = SPK_STEP_ROWS;
    let mut b = CudaBackend::new().expect("backend");
    let (window, n) = setup_rows(fmt, &mut b, most);
    let (one, _) = setup_rows(fmt, &mut b, 1);
    for rows in 1..=most {
        let routes = shared_routes(rows);
        for (wide, odd) in [(false, false), (true, false), (true, true)] {
            let mut x = activations(rows, wide);
            if odd {
                // A row with a NaN among the others, and a last row of zeros.
                x[(rows as usize - 1) / 2 * K_LAT + 100] = f32::NAN;
                x[(rows as usize - 1) * K_LAT..].fill(0.0);
            }
            let [wh, wy, wo] = step_bits(fmt, &mut b, &window, n, &x, &routes);
            for t in 0..rows as usize {
                let mine: Vec<_> = routes.iter().filter(|q| q.0 as usize == t).map(|&(_, e, s, w)| (0, e, s, w)).collect();
                let [oh, oy, oo] = step_bits(fmt, &mut b, &one, n, &x[t * K_LAT..(t + 1) * K_LAT], &mine);
                assert!(oo == wo[t * K_LAT * 2..(t + 1) * K_LAT * 2], "{fmt:?}, {rows} rows: out of row {t}");
                for &(_, _, s, _) in &mine {
                    let s = s as usize;
                    let (wslot, hb, yb) = (t * TOP_K as usize + s, N_MID * 2, K_LAT * 4);
                    assert!(wh[wslot * hb..(wslot + 1) * hb] == oh[s * hb..(s + 1) * hb], "{fmt:?}, {rows} rows: h of row {t}, slot {s}");
                    assert!(wy[wslot * yb..(wslot + 1) * yb] == oy[s * yb..(s + 1) * yb], "{fmt:?}, {rows} rows: y of row {t}, slot {s}");
                }
            }
        }
    }
}

/// The same steps against the reference, through the shadow backend.
#[test]
fn a_window_whose_rows_share_experts_meets_the_reference() {
    let k08 = &[2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 32][..];
    for (fmt, counts) in [(Fmt::W25, &[2u32, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32][..]), (Fmt::Fp4, k08), (Fmt::S2, k08)] {
        let (mut b, parity) = ShadowBackend::new().expect("backend");
        let (args, n) = setup_rows(fmt, &mut b, *counts.last().unwrap());
        for &rows in counts {
            for wide in [false, true] {
                step_bits(fmt, &mut b, &args, n, &activations(rows, wide), &shared_routes(rows));
                let rep = parity.snapshot();
                assert!(rep.failures.is_empty(), "{fmt:?}, {rows} rows: {} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
            }
        }
    }
}

/// Routes of a prefill pass over `rows` tokens: expert 3 takes every token (more than one item from 97 rows of
/// W1 and 49 of W2 on), expert 11 every ninth, expert 7 seventeen, expert 0 one; the other slots stay pruned.
fn pass_routes(rows: u32) -> Vec<(u32, u32, u32, f32)> {
    let mut routes: Vec<(u32, u32, u32, f32)> = (0..rows).map(|t| (t, 3, t % 3, 0.2 + (t % 5) as f32 * 0.03)).collect();
    routes.push((rows / 2, 0, 9, 0.4));
    routes.extend((0..rows).step_by(9).map(|t| (t, 11, 4 + t % 2, 0.15)));
    routes.extend((0..17).map(|t| (t, 7, 6 + t % 3, 0.05 + t as f32 * 0.01)));
    routes
}

/// K08 over the rows of a prefill pass (`k_expert_mxfp4_gemm`, from a row more than a step can have) gives
/// every value the bits of the general kernel (`k_expert`), which takes the same records when they lie
/// 8 bytes off a multiple of 16: `h`, `y` and `out`, for activations whose sizes show the order of a sum, a
/// clamp that is no power of two as well, and passes one after the other, which hand their queues on.
#[test]
fn a_prefill_pass_of_k08_has_the_bits_of_the_general_kernel() {
    let most = 120;
    let mut b = CudaBackend::new().expect("backend");
    let (pass, n) = setup_rows(Fmt::Fp4, &mut b, most);
    let general = SpkExpertArgs { experts: setup_as(Fmt::Fp4, &mut b, 8, 1, 7).0.experts, ..pass };
    for rows in [33, 48, 49, 96, 97, most] {
        for (wide, clamp) in [(false, 16.0), (true, 16.0), (true, 11.0)] {
            let (x, routes) = (activations(rows, wide), pass_routes(rows));
            let args = |a: &SpkExpertArgs| SpkExpertArgs { clamp, ..*a };
            let got = step_bits(Fmt::Fp4, &mut b, &args(&pass), n, &x, &routes);
            let want = step_bits(Fmt::Fp4, &mut b, &args(&general), n, &x, &routes);
            assert!(want[2].iter().any(|&v| v != 0), "the output is degenerate");
            for (name, (got, want)) in ["h", "y", "out"].iter().zip(got.iter().zip(&want)) {
                let differ = got.chunks_exact(2).zip(want.chunks_exact(2)).filter(|(g, w)| g != w).count();
                assert_eq!(differ, 0, "{rows} rows, wide {wide}, clamp {clamp}: half-words of {name} that differ");
            }
        }
    }
}

/// The same passes against the reference, through the shadow backend.
#[test]
fn a_prefill_pass_of_k08_meets_the_reference() {
    let (mut b, parity) = ShadowBackend::new().expect("backend");
    let (args, n) = setup_rows(Fmt::Fp4, &mut b, 100);
    for rows in [33, 100] {
        step_bits(Fmt::Fp4, &mut b, &args, n, &activations(rows, true), &pass_routes(rows));
    }
    let rep = parity.snapshot();
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    assert!(rep.reference_only().is_empty() && rep.families.get("K08").is_some_and(|f| f.launches == 2));
}

/// Timing aid, not a check: one decode call (W1, W2, reduction) with eight routes, queued back to
/// back over 516 records (913 MB, so that no call finds its experts in a cache).
/// `cargo test --release -p sparkplug-cuda --features cuda --test experts -- --ignored --nocapture`;
/// with `SPARKPLUG_KERNEL_TRACE=1` the shim adds the time per kernel.
#[test]
#[ignore = "timing aid"]
fn time_one_token() {
    let mut b = CudaBackend::new().expect("backend");
    let (args, n) = setup(&mut b, 0, 43, 1);
    let calls: Vec<SpkExpertArgs> = (0..n / 8)
        .map(|j| {
            let routes: Vec<(u32, u32, f32)> = (0..8).map(|i| (8 * j + i, i + i / 4, 0.1)).collect();
            SpkExpertArgs { groups: groups(&mut b, n, &routes), ..args }
        })
        .collect();
    for pass in 0..4 {
        let t = Instant::now();
        for a in &calls {
            b.launch(&KernelCall::W25Decode(a)).unwrap();
        }
        b.sync().unwrap();
        eprintln!("pass {pass}: {:.1} µs per call", t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64);
    }
}

/// The same for a decode window of three rows (the sampled token and two drafts), eight routes a
/// row over 24 different experts: what a K = 2 step asks of K06.
#[test]
#[ignore = "timing aid"]
fn time_a_decode_window() {
    const ROWS: u32 = 3;
    let mut b = CudaBackend::new().expect("backend");
    let (mut args, n) = setup(&mut b, 0, 43, 1);
    let rows = ROWS as usize;
    let x: Vec<f32> = (0..rows * K_LAT).map(|i| (hash(91 + i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
    args.a = put(&mut b, &f32_to_f16_bytes(&x), MemClass::Scratch);
    args.h = put(&mut b, &vec![0u8; rows * TOP_K as usize * N_MID * 2], MemClass::Scratch);
    args.y = put(&mut b, &vec![0u8; rows * TOP_K as usize * K_LAT * 4], MemClass::Scratch);
    args.out = put(&mut b, &vec![0u8; rows * K_LAT * 2], MemClass::Scratch);
    args.rows = ROWS;
    args.chunk_rows = ROWS;
    // The first `common` routes of every row go to the same experts.
    for common in [0u32, 2, 4, 6, 8] {
        let calls: Vec<SpkExpertArgs> = (0..n / 24)
            .map(|j| {
                let expert = |i: u32| 24 * j + if i % 8 < common { i % 8 } else { i };
                let mut routes: Vec<(u32, u32, u32, f32)> = (0..24).map(|i| (i / 8, expert(i), i % 8 + (i % 8) / 4, 0.1)).collect();
                routes.sort_by_key(|r| (r.1, r.0));
                SpkExpertArgs { groups: window_groups(&mut b, n, ROWS, &routes), ..args }
            })
            .collect();
        let mut best = f64::INFINITY;
        for _ in 0..4 {
            let t = Instant::now();
            for a in &calls {
                b.launch(&KernelCall::W25Decode(a)).unwrap();
            }
            b.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64);
        }
        eprintln!("24 routes, {} experts: {best:.1} µs per call", 24 - 2 * common);
    }
}

/// Timing aid, not a check: a batch of windows of three rows, eight routes a row. The rows of a
/// window choose 18 experts between them, and the windows choose theirs independently, so that a
/// batch of eight names about 127 of the 512.
#[test]
#[ignore = "timing aid"]
fn time_a_batch_of_windows() {
    let mut b = CudaBackend::new().expect("backend");
    let (mut args, n) = setup(&mut b, 0, 43, 1);
    for windows in [1u32, 2, 4, 6, 8] {
        let rows = 3 * windows;
        let r = rows as usize;
        let x: Vec<f32> = (0..r * K_LAT).map(|i| (hash(91 + i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
        args.a = put(&mut b, &f32_to_f16_bytes(&x), MemClass::Scratch);
        args.h = put(&mut b, &vec![0u8; r * TOP_K as usize * N_MID * 2], MemClass::Scratch);
        args.y = put(&mut b, &vec![0u8; r * TOP_K as usize * K_LAT * 4], MemClass::Scratch);
        args.out = put(&mut b, &vec![0u8; r * K_LAT * 2], MemClass::Scratch);
        args.rows = rows;
        args.chunk_rows = rows;
        let mut named = 0usize;
        let calls: Vec<SpkExpertArgs> = (0..24u64)
            .map(|j| {
                let mut routes: Vec<(u32, u32, u32, f32)> = vec![];
                for w in 0..windows {
                    let mut own: Vec<u32> = vec![];
                    let mut i = 0u64;
                    while own.len() < 18 {
                        let e = (hash(1_000_003 * j + 1009 * w as u64 + i) % 512) as u32;
                        i += 1;
                        if !own.contains(&e) {
                            own.push(e);
                        }
                    }
                    // Six of the 18 are chosen by two rows.
                    for m in 0..3u32 {
                        for s in 0..8u32 {
                            routes.push((3 * w + m, own[((m * 6 + s) % 18) as usize], s, 0.1));
                        }
                    }
                }
                let mut distinct: Vec<u32> = routes.iter().map(|r| r.1).collect();
                distinct.sort_unstable();
                distinct.dedup();
                named += distinct.len();
                SpkExpertArgs { groups: window_groups(&mut b, n, rows, &routes), ..args }
            })
            .collect();
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            for a in &calls {
                b.launch(&KernelCall::W25Decode(a)).unwrap();
            }
            b.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64);
        }
        let experts = named as f64 / calls.len() as f64;
        let mb = experts * args.experts.stride_bytes as f64 / 1e6;
        eprintln!("{windows} windows: {:>5.1} experts, {best:>6.1} µs per call, {mb:>5.1} MB, {:>5.1} GB/s", experts, mb / best * 1e3);
    }
}

/// Timing aid, not a check: the experts of one block over the rows of a step program. A row of the
/// trunk takes 8 or 9 routes (8.46 on average) to experts drawn evenly from 92, the occupancy model of
/// CUDA_KERNELS.md K06; one of the drafter (`SPK_TIME_FP4=1`, up to sixteen rows) ten from 128.
#[test]
#[ignore = "timing aid"]
fn time_the_rows_of_a_step() {
    let only = std::env::var("SPK_TIME_ROWS").ok().map(|v| v.split(',').map(|x| x.parse::<u32>().unwrap()).collect::<Vec<_>>());
    let fmt = if std::env::var_os("SPK_TIME_FP4").is_some() { Fmt::Fp4 } else { Fmt::W25 };
    let (pool, fewest, more) = if fmt == Fmt::W25 { (92u32, 8usize, 46) } else { (128, 10, 0) };
    let mut b = CudaBackend::new().expect("backend");
    let (mut args, n) = setup_as(fmt, &mut b, 0, 43, 1);
    for rows in only.unwrap_or(vec![3, 4, 6, 8, 12, 16, 24, 32]) {
        let r = rows as usize;
        let x: Vec<f32> = (0..r * K_LAT).map(|i| (hash(91 + i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
        args.a = put(&mut b, &f32_to_f16_bytes(&x), MemClass::Scratch);
        args.h = put(&mut b, &vec![0u8; r * TOP_K as usize * N_MID * 2], MemClass::Scratch);
        args.y = put(&mut b, &vec![0u8; r * TOP_K as usize * K_LAT * 4], MemClass::Scratch);
        args.out = put(&mut b, &vec![0u8; r * K_LAT * 2], MemClass::Scratch);
        args.rows = rows;
        args.chunk_rows = rows;
        let (mut named, mut routed) = (0usize, 0usize);
        let calls: Vec<SpkExpertArgs> = (0..20u64)
            .map(|j| {
                let base = pool * (j % (n / pool) as u64) as u32;
                let mut routes: Vec<(u32, u32, u32, f32)> = vec![];
                for t in 0..rows {
                    let mut own: Vec<u32> = vec![];
                    let mut i = 1_000_003 * j + 1009 * t as u64;
                    let count = fewest + usize::from(hash(i ^ 0x55) % 100 < more);
                    while own.len() < count {
                        let e = base + (hash(i) % pool as u64) as u32;
                        i += 1;
                        if !own.contains(&e) {
                            own.push(e);
                        }
                    }
                    routes.extend(own.iter().enumerate().map(|(s, &e)| (t, e, s as u32, 0.1)));
                }
                routes.sort_by_key(|r| (r.1, r.0));
                let mut distinct: Vec<u32> = routes.iter().map(|r| r.1).collect();
                distinct.dedup();
                (named, routed) = (named + distinct.len(), routed + routes.len());
                SpkExpertArgs { groups: window_groups(&mut b, n, rows, &routes), ..args }
            })
            .collect();
        let mut times: Vec<f64> = (0..15)
            .map(|_| {
                let t = Instant::now();
                for a in &calls {
                    b.launch(&fmt.call(a)).unwrap();
                }
                b.sync().unwrap();
                t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let (experts, routes) = (named as f64 / calls.len() as f64, routed as f64 / calls.len() as f64);
        let mb = experts * args.experts.stride_bytes as f64 / 1e6;
        eprintln!(
            "{rows:>2} rows: {routes:>5.1} routes, {experts:>4.1} experts, {mb:>5.1} MB: median {:>6.1} µs a call (best {:.1}), {:>5.1} GB/s",
            times[7],
            times[0],
            mb / times[7] * 1e3
        );
    }
}

/// Timing aid, not a check: the decode call by rows of the window and routes per row, every route
/// on a different expert, queued back to back. How a stage's items spread over the grid depends on
/// the number of routes, so one count does not speak for the others.
#[test]
#[ignore = "timing aid"]
fn time_by_route_count() {
    // `SPK_TIME_ROWS` and `SPK_TIME_ROUTES` narrow the sweep to one value (for the kernel trace).
    let only = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok());
    let (only_rows, only_routes) = (only("SPK_TIME_ROWS"), only("SPK_TIME_ROUTES"));
    for rows in [1u32, 2, 3] {
        if only_rows.is_some_and(|r| r != rows) {
            continue;
        }
        let mut b = CudaBackend::new().expect("backend");
        let (mut args, n) = setup(&mut b, 0, 43, 1);
        let r = rows as usize;
        let x: Vec<f32> = (0..r * K_LAT).map(|i| (hash(91 + i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
        args.a = put(&mut b, &f32_to_f16_bytes(&x), MemClass::Scratch);
        args.h = put(&mut b, &vec![0u8; r * TOP_K as usize * N_MID * 2], MemClass::Scratch);
        args.y = put(&mut b, &vec![0u8; r * TOP_K as usize * K_LAT * 4], MemClass::Scratch);
        args.out = put(&mut b, &vec![0u8; r * K_LAT * 2], MemClass::Scratch);
        args.rows = rows;
        args.chunk_rows = rows;
        for per_row in 5u32..=10 {
            if only_routes.is_some_and(|r| r != per_row) {
                continue;
            }
            let per_call = rows * per_row;
            let calls: Vec<SpkExpertArgs> = (0..(n / per_call).min(40))
                .map(|j| {
                    let routes: Vec<(u32, u32, u32, f32)> = (0..per_call).map(|i| (i / per_row, per_call * j + i, i % per_row, 0.1)).collect();
                    SpkExpertArgs { groups: window_groups(&mut b, n, rows, &routes), ..args }
                })
                .collect();
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t = Instant::now();
                for a in &calls {
                    b.launch(&KernelCall::W25Decode(a)).unwrap();
                }
                b.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64);
            }
            let mb = per_call as f64 * args.experts.stride_bytes as f64 / 1e6;
            eprintln!("{rows} rows × {per_row:>2} routes: {best:>6.1} µs per call, {mb:>5.1} MB, {:>5.1} GB/s", mb / best * 1e3);
        }
    }
}

/// Timing aid, not a check: K08 (MXFP4, the drafter's experts) for one token with ten routes, through
/// the line kernel and, with the records off a line boundary, through the general kernel, queued
/// back to back over 516 records (1.72 GB).
#[test]
#[ignore = "timing aid"]
fn time_mxfp4_one_token() {
    for offset in [0u64, 64] {
        let mut b = CudaBackend::new().expect("backend");
        let (args, n) = setup_as(Fmt::Fp4, &mut b, offset, 43, 1);
        let calls: Vec<SpkExpertArgs> = (0..n / 10)
            .map(|j| {
                let routes: Vec<(u32, u32, f32)> = (0..10).map(|i| (10 * j + i, i, 0.1)).collect();
                SpkExpertArgs { groups: groups(&mut b, n, &routes), ..args }
            })
            .collect();
        let mut best = f64::INFINITY;
        for _ in 0..4 {
            let t = Instant::now();
            for a in &calls {
                b.launch(&KernelCall::Mxfp4Moe(a)).unwrap();
            }
            b.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64);
        }
        let mb = 10.0 * args.experts.stride_bytes as f64 / 1e6;
        eprintln!("records at offset {offset}: {best:.1} µs per call, {mb:.1} MB, {:.1} GB/s", mb / best * 1e3);
    }
}

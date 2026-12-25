//! L2 on the device: `spk_m2_mxfp4_w2_sparse` (kernels/l2_sparse_w2.cu) against its CPU definition
//! (`levers::l2_sparse_w2::sparse_w2`, through `RefM2`) and against the device dense K08 on the
//! same `h` and the same Groups record.
//!
//! What is asserted, per the kernel's header comment:
//! - `y` is bit-identical to the CPU definition's (every slot, routed or not, over a buffer
//!   prefilled with NaNs);
//! - `out`, K08's own reduction and norm on that `y`, is within one BF16 step of the CPU's (the
//!   device sums the mean square in another order);
//! - against the device K08, which sums on the tensor core in another order, `y` per slot and
//!   `out` per row meet the K06–K08 tolerance of CUDA_KERNELS.md §6.1 (rel ≤ 5e-3);
//! - with flags bit 0 only `y` is written;
//! - the call captures into a graph that follows new activations and a new Groups record;
//! - malformed calls are rejected as the CPU definition rejects them.
//!
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkExpertArgs, SpkWeight};
use sparkplug_core::error::BackendError;
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, f32_to_f16, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::levers::l2_sparse_w2;
use sparkplug_cuda::step_graph::{M2Backend, M2Call, RefM2};
use sparkplug_cuda::CudaBackend;
use std::time::Instant;

/// The K06–K08 tolerance of CUDA_KERNELS.md §6.1: `‖got − ref‖ ≤ 0.005 · ‖ref‖`.
const K08_REL: f64 = 5e-3;

/// NemoChonk-Nano's drafter experts.
const NANO: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };

fn hash(i: u64) -> u64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn put<B: Backend + ?Sized>(b: &mut B, bytes: &[u8]) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, MemClass::Scratch).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn get<B: Backend + ?Sized>(b: &mut B, dev: Dev, n: usize) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n];
    b.read(dev, &mut v).unwrap();
    v
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// `n` dense MXFP4 records (`[W1 | S1 | W2 | S2]`): random codes; scales 2^-7 … 2^0, with about
/// one in 64 at 2^-127 or 2^-126 so that subnormal weights and products occur.
fn mxfp4_experts(n: usize, g: ExpertGeom, salt: u64) -> Vec<u8> {
    let (so, size) = g.mxfp4_sub_offsets();
    let size = size as usize;
    let mut out = vec![0u8; n * size];
    for (i, chunk) in out.chunks_mut(8).enumerate() {
        let len = chunk.len();
        chunk.copy_from_slice(&hash((salt << 40) ^ i as u64).to_le_bytes()[..len]);
    }
    for rec in out.chunks_mut(size) {
        for range in [so[1] as usize..so[2] as usize, so[3] as usize..size] {
            for b in &mut rec[range] {
                *b = if *b < 4 { *b % 2 } else { 120 + *b % 8 };
            }
        }
    }
    out
}

/// A route: (expert, token, slot, weight).
type Route = (u32, u32, u32, f32);

/// Where the mid activations come from.
#[derive(Clone, Copy, PartialEq)]
enum Mid {
    /// The device K08's first stage on random inputs: about half of the rows active.
    FromK08,
    /// Written by the test (`synthetic_mid`), with this seed.
    Synthetic(u64),
}

struct Case {
    name: &'static str,
    g: ExpertGeom,
    n_experts: u32,
    rows: u32,
    top_k: u32,
    routes: Vec<Route>,
    mid: Mid,
}

impl Case {
    fn slots(&self) -> usize {
        (self.rows * self.top_k) as usize
    }
    /// Bytes of h, y and out.
    fn sizes(&self) -> (usize, usize, usize) {
        let s = self.slots();
        (s * self.g.n_mid * 2, s * self.g.k_lat * 4, self.rows as usize * self.g.k_lat * 2)
    }
}

/// Every slot of the window routed unless `hash % skip == 0`, to an expert chosen by the hash.
fn scattered_routes(rows: u32, top_k: u32, n_experts: u32, skip: u64, salt: u64) -> Vec<Route> {
    let mut out = vec![];
    for t in 0..rows {
        for s in 0..top_k {
            let r = hash((salt << 32) ^ (t * top_k + s) as u64);
            if r % skip != 0 {
                out.push(((r >> 8) as u32 % n_experts, t, s, 0.05 + ((r >> 20) % 100) as f32 / 1000.0));
            }
        }
    }
    out
}

/// The Groups record of `routes`: one group per distinct expert, in order of first appearance.
fn groups_record(n_experts: u32, rows: u32, top_k: u32, routes: &[Route]) -> Vec<u8> {
    let lay = GroupsLayout::new(n_experts, rows, top_k);
    let mut rec = vec![0u8; lay.bytes() as usize];
    let mut put_i32 = |off: u64, v: &[i32]| {
        for (i, x) in v.iter().enumerate() {
            rec[off as usize + 4 * i..off as usize + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    let mut experts: Vec<u32> = vec![];
    for r in routes {
        if !experts.contains(&r.0) {
            experts.push(r.0);
        }
    }
    let ordered: Vec<Route> = experts.iter().flat_map(|&e| routes.iter().copied().filter(move |r| r.0 == e)).collect();
    put_i32(0, &[experts.len() as i32]);
    put_i32(lay.expert_off(), &experts.iter().map(|&e| e as i32).collect::<Vec<_>>());
    put_i32(lay.count_off(), &experts.iter().map(|&e| routes.iter().filter(|r| r.0 == e).count() as i32).collect::<Vec<_>>());
    put_i32(lay.token_off(), &ordered.iter().map(|r| r.1 as i32).collect::<Vec<_>>());
    put_i32(lay.slot_off(), &ordered.iter().map(|r| r.2 as i32).collect::<Vec<_>>());
    put_i32(lay.weight_off(), &ordered.iter().map(|r| r.3.to_bits() as i32).collect::<Vec<_>>());
    rec
}

/// FP16 activations with a density per slot: none (but −0 entries), all, about 10 %, about 33 %.
/// Active values are of both signs, some FP16 subnormals among them.
fn synthetic_mid(c: &Case, seed: u64) -> Vec<u8> {
    let nm = c.g.n_mid;
    let mut v = vec![0u16; c.slots() * nm];
    for (i, x) in v.iter_mut().enumerate() {
        let (q, r) = (i / nm, hash(seed.wrapping_mul(1_000_003) ^ i as u64));
        let on = match q % 4 {
            0 => false,
            1 => true,
            2 => r % 10 == 0,
            _ => r % 3 == 0,
        };
        let sign = if r & (1 << 40) != 0 { 0x8000 } else { 0 };
        *x = if !on {
            if r % 7 == 0 {
                0x8000
            } else {
                0
            }
        } else if r % 97 == 0 {
            sign | (1 + (r >> 16) as u16 % 0x3FF)
        } else {
            sign | f32_to_f16(((r >> 16) % 8000) as f32 / 1000.0 + 0.001)
        };
    }
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A case's buffers on one backend.
#[derive(Clone, Copy)]
struct Bufs {
    dense: Option<SpkWeight>,
    copy: SpkWeight,
    x: Dev,
    groups: Dev,
    h: Dev,
    y: Dev,
    out: Dev,
    norm: Dev,
}

fn upload<B: Backend + ?Sized>(b: &mut B, c: &Case, experts: Option<&[u8]>, copy: &[u8]) -> Bufs {
    let g = c.g;
    let (so, size) = g.mxfp4_sub_offsets();
    let (nh, ny, no) = c.sizes();
    let dense = experts.map(|e| SpkWeight {
        dev: put(b, e),
        bytes: e.len() as u64,
        format: TensorFormat::Mxfp4 as u32,
        n: g.n_mid as u32,
        k: g.k_lat as u32,
        stride_bytes: size,
        sub_offsets: so,
        ..Default::default()
    });
    let copy = l2_sparse_w2::weight(put(b, copy), c.n_experts as u64, g);
    let x: Vec<f32> = (0..c.rows as usize * g.k_lat).map(|i| (hash(0x5EED_0000 ^ i as u64) % 4001) as f32 / 1000.0 - 2.0).collect();
    let nw: Vec<f32> = (0..g.k_lat).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    Bufs {
        dense,
        copy,
        x: put(b, &f32_to_f16_bytes(&x)),
        groups: put(b, &groups_record(c.n_experts, c.rows, c.top_k, &c.routes)),
        h: put(b, &vec![0u8; nh]),
        y: put(b, &vec![0u8; ny]),
        out: put(b, &vec![0u8; no]),
        norm: put(b, &f32_to_bf16_bytes(&nw)),
    }
}

fn args(d: &Bufs, c: &Case, flags: u32) -> SpkExpertArgs {
    SpkExpertArgs {
        experts: d.copy,
        a: d.x,
        groups: d.groups,
        h: d.h,
        y: d.y,
        out: d.out,
        latent_norm_weight: d.norm,
        eps: 1e-5,
        clamp: 16.0,
        rows: c.rows,
        top_k: c.top_k,
        flags,
        ..Default::default()
    }
}

/// The sparse call on the CPU definition: `(y, out)` for the given `h`.
fn oracle(c: &Case, copy: &[u8], h: &[u8], routes: &[Route]) -> (Vec<u8>, Vec<u8>) {
    let (_, ny, no) = c.sizes();
    let mut cpu = RefM2::new();
    let r = upload(&mut cpu, c, None, copy);
    cpu.write(r.h, h).unwrap();
    cpu.write(r.groups, &groups_record(c.n_experts, c.rows, c.top_k, routes)).unwrap();
    cpu.write(r.y, &vec![0xFF; ny]).unwrap();
    cpu.launch_m2(&M2Call::SparseW2(args(&r, c, 0))).unwrap();
    (get(&mut cpu, r.y, ny), get(&mut cpu, r.out, no))
}

/// Asserts `y` bit for bit; the first difference names its slot and column.
fn assert_y_identical(c: &Case, got: &[u8], want: &[u8], what: &str) {
    let (g, w) = (f32s(got), f32s(want));
    if let Some(i) = (0..g.len()).find(|&i| g[i].to_bits() != w[i].to_bits()) {
        let (q, j) = (i / c.g.k_lat, i % c.g.k_lat);
        panic!(
            "{}, {what}: y[slot {q}, column {j}] = {:e} ({:#010x}), the CPU definition has {:e} ({:#010x})",
            c.name,
            g[i],
            g[i].to_bits(),
            w[i],
            w[i].to_bits()
        );
    }
}

/// BF16 steps between two values (as ordered integers).
fn bf16_steps(a: u16, b: u16) -> u32 {
    let ord = |x: u16| if x & 0x8000 != 0 { -((x & 0x7FFF) as i32) } else { x as i32 };
    ord(a).abs_diff(ord(b))
}

/// Asserts `out` within one BF16 step of the CPU definition's; returns how many values differ.
fn assert_out_close(c: &Case, got: &[u8], want: &[u8], what: &str) -> usize {
    let mut differ = 0;
    for (i, (a, b)) in got.chunks_exact(2).zip(want.chunks_exact(2)).enumerate() {
        let (a, b) = (u16::from_le_bytes([a[0], a[1]]), u16::from_le_bytes([b[0], b[1]]));
        let steps = bf16_steps(a, b);
        assert!(steps <= 1, "{}, {what}: out[{}, {}] = {a:#06x}, the CPU definition has {b:#06x}", c.name, i / c.g.k_lat, i % c.g.k_lat);
        differ += (steps != 0) as usize;
    }
    differ
}

/// `‖got − want‖ / ‖want‖` over each chunk of `n`; both all-zero counts as 0. Returns the largest.
fn max_rel(got: &[f32], want: &[f32], n: usize) -> f64 {
    let mut worst = 0.0f64;
    for (g, w) in got.chunks(n).zip(want.chunks(n)) {
        let (mut d, mut r) = (0.0f64, 0.0f64);
        for (a, b) in g.iter().zip(w) {
            assert!(a.is_finite() && b.is_finite(), "nonfinite dense or sparse result: {a} vs {b}");
            d += (*a as f64 - *b as f64).powi(2);
            r += (*b as f64).powi(2);
        }
        let rel = if r == 0.0 {
            if d == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            (d / r).sqrt()
        };
        worst = worst.max(rel);
    }
    worst
}

fn check(c: &Case) {
    let g = c.g;
    let (nh, ny, no) = c.sizes();
    let experts = mxfp4_experts(c.n_experts as usize, g, 1);
    let copy = l2_sparse_w2::build(&experts, g, 8);
    let mut dev = CudaBackend::new().expect("CUDA backend");
    let d = upload(&mut dev, c, Some(&experts), &copy);

    // The dense K08 on the device: its h is the input of both sparse calls.
    let k08 = (c.mid == Mid::FromK08).then(|| {
        let (y, out) = (put(&mut dev, &vec![0u8; ny]), put(&mut dev, &vec![0u8; no]));
        let a = SpkExpertArgs { experts: d.dense.unwrap(), y, out, ..args(&d, c, 0) };
        dev.launch(&KernelCall::Mxfp4Moe(&a)).unwrap();
        (f32s(&get(&mut dev, y, ny)), get(&mut dev, out, no))
    });
    let h = match c.mid {
        Mid::FromK08 => get(&mut dev, d.h, nh),
        Mid::Synthetic(seed) => {
            let h = synthetic_mid(c, seed);
            dev.write(d.h, &h).unwrap();
            h
        }
    };
    let active = h.chunks_exact(2).filter(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7FFF != 0).count();
    assert!(active > 0 && active < nh / 2, "{}: {active} active mid values", c.name);

    // L2 on the device, over NaN-filled y and garbage out.
    dev.write(d.y, &vec![0xFF; ny]).unwrap();
    dev.write(d.out, &vec![0xCD; no]).unwrap();
    dev.launch_m2(&M2Call::SparseW2(args(&d, c, 0))).unwrap();
    let (y_dev, out_dev) = (get(&mut dev, d.y, ny), get(&mut dev, d.out, no));
    let (y_ref, out_ref) = oracle(c, &copy, &h, &c.routes);

    assert_y_identical(c, &y_dev, &y_ref, "reduced call");
    let ys = f32s(&y_dev);
    assert!(ys.iter().any(|v| *v != 0.0) && ys.iter().all(|v| v.is_finite()), "{}: degenerate y", c.name);
    let differ = assert_out_close(c, &out_dev, &out_ref, "reduced call");
    eprintln!(
        "{}: {} routes, {active} of {} mid values active; y bit-identical to the CPU definition; {differ} of {} out values one BF16 step off it",
        c.name,
        c.routes.len(),
        nh / 2,
        no / 2
    );

    if let Some((y_k08, out_k08)) = k08 {
        let rel_y = max_rel(&y_k08, &ys, g.k_lat);
        let rel_out = max_rel(&bf16_slice_to_f32(&out_k08), &bf16_slice_to_f32(&out_dev), g.k_lat);
        eprintln!("{}: device K08 against L2, worst slot of y rel {rel_y:.3e}, worst row of out rel {rel_out:.3e}", c.name);
        assert!(rel_y <= K08_REL && rel_out <= K08_REL, "{}: the device K08 is off the sparse result (y {rel_y:e}, out {rel_out:e})", c.name);
    }

    // Flags bit 0: the same y, nothing else written (out and the norm weight may be null).
    let skip = args(&d, c, 1);
    for a in [SpkExpertArgs { out: 0, latent_norm_weight: 0, ..skip }, skip] {
        dev.write(d.y, &vec![0xFF; ny]).unwrap();
        dev.write(d.out, &vec![0xCD; no]).unwrap();
        dev.launch_m2(&M2Call::SparseW2(a)).unwrap();
        assert_y_identical(c, &get(&mut dev, d.y, ny), &y_ref, "flags bit 0");
        assert!(get(&mut dev, d.out, no).iter().all(|b| *b == 0xCD), "{}: flags bit 0 wrote out", c.name);
    }
}

/// NemoChonk-Nano's drafter: one row, ten slots, seven routes (three pruned), expert 3 twice.
#[test]
fn nano_geometry_one_token_matches_the_cpu_definition_and_the_device_k08() {
    let routes = vec![(3, 0, 0, 0.21), (0, 0, 1, 0.17), (11, 0, 2, 0.13), (7, 0, 4, 0.12), (5, 0, 5, 0.11), (3, 0, 8, 0.09), (9, 0, 9, 0.07)];
    check(&Case { name: "nano, 1 row", g: NANO, n_experts: 12, rows: 1, top_k: 10, routes, mid: Mid::FromK08 });
}

/// Twelve rows (the K08 path with four route batches), a latent width that ends in a partial
/// tile (800 = 3 · 256 + 32), experts shared across rows, pruned slots.
#[test]
fn twelve_rows_and_a_partial_column_tile_match_the_cpu_definition_and_the_device_k08() {
    let (rows, top_k, n_experts) = (12, 6, 8);
    let routes = scattered_routes(rows, top_k, n_experts, 5, 1);
    check(&Case { name: "12 rows, k_lat 800", g: ExpertGeom { n_mid: 256, k_lat: 800 }, n_experts, rows, top_k, routes, mid: Mid::FromK08 });
}

/// The largest window, 16 rows × 32 slots, on test-made activations: empty,
/// full and sparse routes, −0 entries, FP16 subnormals.
#[test]
fn the_largest_window_matches_the_cpu_definition() {
    let (rows, top_k, n_experts) = (16, 32, 40);
    let routes = scattered_routes(rows, top_k, n_experts, 7, 2);
    check(&Case { name: "16 × 32 slots", g: ExpertGeom { n_mid: 512, k_lat: 96 }, n_experts, rows, top_k, routes, mid: Mid::Synthetic(3) });
    // Nano's width on the same kind of activations: every round full, the last one partial.
    let routes = scattered_routes(2, 8, 12, 4, 3);
    check(&Case { name: "nano, 2 rows, synthetic h", g: NANO, n_experts: 12, rows: 2, top_k: 8, routes, mid: Mid::Synthetic(4) });
}

/// Captured once, replayed on new activations and new routes written in place: the route count
/// lives on the device, the grid does not depend on it.
#[test]
fn the_call_is_capturable_and_follows_its_inputs() {
    let (rows, top_k, n_experts) = (4, 8, 10);
    let g = ExpertGeom { n_mid: 1024, k_lat: 512 };
    let c = Case { name: "graph", g, n_experts, rows, top_k, routes: scattered_routes(rows, top_k, n_experts, 3, 4), mid: Mid::Synthetic(5) };
    let (_, ny, no) = c.sizes();
    let copy = l2_sparse_w2::build(&mxfp4_experts(n_experts as usize, g, 2), g, 8);
    let mut dev = CudaBackend::new().expect("CUDA backend");
    let d = upload(&mut dev, &c, None, &copy);
    dev.write(d.h, &synthetic_mid(&c, 5)).unwrap();
    dev.launch_m2(&M2Call::SparseW2(args(&d, &c, 0))).unwrap();
    dev.sync().unwrap();

    dev.begin_graph().unwrap();
    dev.launch_m2(&M2Call::SparseW2(args(&d, &c, 0))).unwrap();
    let graph = dev.end_graph().unwrap();
    for (seed, skip) in [(6u64, 3u64), (7, 2), (8, 9)] {
        let routes = scattered_routes(rows, top_k, n_experts, skip, seed);
        let h = synthetic_mid(&c, seed);
        dev.write(d.h, &h).unwrap();
        dev.write(d.groups, &groups_record(n_experts, rows, top_k, &routes)).unwrap();
        dev.write(d.y, &vec![0xFF; ny]).unwrap();
        dev.write(d.out, &vec![0xCD; no]).unwrap();
        dev.run_graph(graph).unwrap();
        let (y_dev, out_dev) = (get(&mut dev, d.y, ny), get(&mut dev, d.out, no));
        let (y_ref, out_ref) = oracle(&c, &copy, &h, &routes);
        assert_y_identical(&c, &y_dev, &y_ref, &format!("replay with seed {seed}"));
        assert_out_close(&c, &out_dev, &out_ref, &format!("replay with seed {seed}"));
    }
}

#[test]
fn malformed_calls_are_rejected_as_the_cpu_definition_rejects_them() {
    let (rows, top_k, n_experts) = (2, 4, 3);
    let g = ExpertGeom { n_mid: 128, k_lat: 64 };
    let c = Case { name: "errors", g, n_experts, rows, top_k, routes: scattered_routes(rows, top_k, n_experts, 3, 5), mid: Mid::Synthetic(1) };
    let copy = l2_sparse_w2::build(&mxfp4_experts(n_experts as usize, g, 3), g, 2);
    let mut dev = CudaBackend::new().expect("CUDA backend");
    let mut cpu = RefM2::new();
    let (d, r) = (upload(&mut dev, &c, None, &copy), upload(&mut cpu, &c, None, &copy));
    let ok = |b: &Bufs| args(b, &c, 0);
    dev.launch_m2(&M2Call::SparseW2(ok(&d))).unwrap();
    dev.sync().unwrap();
    cpu.launch_m2(&M2Call::SparseW2(ok(&r))).unwrap();

    type Bad = fn(SpkExpertArgs) -> SpkExpertArgs;
    let bad: [(Bad, &str); 12] = [
        (|a| SpkExpertArgs { experts: SpkWeight { format: TensorFormat::Mxfp4 as u32, ..a.experts }, ..a }, "the dense format"),
        (|a| SpkExpertArgs { experts: SpkWeight { stride_bytes: 1, ..a.experts }, ..a }, "a wrong stride"),
        (|a| SpkExpertArgs { experts: SpkWeight { n: 8192, ..a.experts }, ..a }, "n_mid over the kernel's limit"),
        (|a| SpkExpertArgs { experts: SpkWeight { n: 100, ..a.experts }, ..a }, "n_mid not in groups of 32"),
        (|a| SpkExpertArgs { h: 0, ..a }, "no activations"),
        (|a| SpkExpertArgs { y: 0, ..a }, "no route outputs"),
        (|a| SpkExpertArgs { groups: 0, ..a }, "no Groups record"),
        (|a| SpkExpertArgs { rows: 0, ..a }, "no rows"),
        (|a| SpkExpertArgs { rows: 17, ..a }, "too many rows"),
        (|a| SpkExpertArgs { top_k: 33, ..a }, "over the device limit and beyond the reference buffers"),
        (|a| SpkExpertArgs { out: 0, ..a }, "a reduction without an output"),
        (|a| SpkExpertArgs { latent_norm_weight: 0, ..a }, "a reduction without the norm weight"),
    ];
    for (f, why) in bad {
        assert!(matches!(dev.launch_m2(&M2Call::SparseW2(f(ok(&d)))), Err(BackendError::Invalid(_))), "device: {why}");
        assert!(matches!(cpu.launch_m2(&M2Call::SparseW2(f(ok(&r)))), Err(BackendError::Invalid(_))), "CPU: {why}");
    }
    // Give each backend a layout that really has 33 slots per row.
    let wide = Case { top_k: 33, routes: vec![(0, 0, 32, 1.0)], ..c };
    let (device, reference) = (upload(&mut dev, &wide, None, &copy), upload(&mut cpu, &wide, None, &copy));
    let err = dev.launch_m2(&M2Call::SparseW2(args(&device, &wide, 0))).unwrap_err();
    assert!(matches!(err, BackendError::Invalid(ref why) if why.contains("1..=32 routes")), "{err}");
    cpu.launch_m2(&M2Call::SparseW2(args(&reference, &wide, 0))).unwrap();
    // A device-only limit: the copy's u64 scale loads need 8-byte alignment.
    let off = SpkExpertArgs { experts: SpkWeight { dev: d.copy.dev + 4, ..d.copy }, ..ok(&d) };
    assert!(matches!(dev.launch_m2(&M2Call::SparseW2(off)), Err(BackendError::Unsupported(_))));
    dev.sync().unwrap();
}

/// Timing aid, not a check: the dense K08 call against the sparse call on the h it stored, ten
/// routes of one token at Nano's geometry, queued back to back over 40 experts (200 MB, so that
/// few calls find their experts in the 24 MiB L2 cache).
/// `cargo test --release -p sparkplug-cuda --features cuda --test m2_l2 -- --ignored --nocapture`;
/// with `SPARKPLUG_KERNEL_TRACE=1` the shim adds the time per kernel.
#[test]
#[ignore = "timing aid"]
fn time_one_token() {
    let n_experts = 40u32;
    let experts = mxfp4_experts(n_experts as usize, NANO, 4);
    let copy = l2_sparse_w2::build(&experts, NANO, 8);
    let mut dev = CudaBackend::new().expect("CUDA backend");
    let c = Case { name: "timing", g: NANO, n_experts, rows: 1, top_k: 10, routes: vec![], mid: Mid::FromK08 };
    let d = upload(&mut dev, &c, Some(&experts), &copy);
    let (nh, _, _) = c.sizes();
    let calls: Vec<(SpkExpertArgs, SpkExpertArgs)> = (0..n_experts / 10)
        .map(|j| {
            let routes: Vec<Route> = (0..10).map(|s| (10 * j + s, 0, s, 0.1)).collect();
            let groups = put(&mut dev, &groups_record(n_experts, 1, 10, &routes));
            let h = put(&mut dev, &vec![0u8; nh]);
            let sparse = SpkExpertArgs { groups, h, ..args(&d, &c, 0) };
            (SpkExpertArgs { experts: d.dense.unwrap(), ..sparse }, sparse)
        })
        .collect();
    for (dense, _) in &calls {
        dev.launch(&KernelCall::Mxfp4Moe(dense)).unwrap();
    }
    dev.sync().unwrap();
    for pass in 0..4 {
        let t = Instant::now();
        for (dense, _) in &calls {
            dev.launch(&KernelCall::Mxfp4Moe(dense)).unwrap();
        }
        dev.sync().unwrap();
        let dense_us = t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64;
        let t = Instant::now();
        for (_, sparse) in &calls {
            dev.launch_m2(&M2Call::SparseW2(*sparse)).unwrap();
        }
        dev.sync().unwrap();
        let sparse_us = t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64;
        eprintln!("pass {pass}: K08 (W1, W2, reduction) {dense_us:.1} µs per call; L2 (sparse W2, reduction) {sparse_us:.1} µs per call");
    }
}

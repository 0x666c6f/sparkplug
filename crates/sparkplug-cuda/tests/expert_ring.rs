//! K07 with the experts' hidden activations in a ring (kernels/k07_ring.cu) against K07 as it was
//! (`k_expert_gemm`): `y` and `out` have the same bits, call after call. The blocks of a grid pass the ring's
//! places to each other through counts in device memory, so this is also the test of those: only a device
//! has their timing. tools/p4_p5_proto runs the same kernel on the CPU, in random orders.
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkExpertArgs, SpkWeight};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::{ExpertGeom, W25_SIGN_MASK};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::shadow::ShadowBackend;
use sparkplug_cuda::CudaBackend;
use std::time::Instant;

const N_MID: usize = 4096;
const K_LAT: usize = 768;
const TOP_K: u32 = 10;

type Routes = Vec<(u32, u32, u32, f32)>; // token, expert, slot, weight

fn hash(i: u64) -> u64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn put<B: Backend>(b: &mut B, bytes: &[u8]) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, MemClass::Scratch).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

/// `n` W25 experts: every code pattern, FP16 scales of both signs over three binades.
fn experts<B: Backend>(b: &mut B, n: usize) -> SpkWeight {
    let (so, stride_bytes) = ExpertGeom { n_mid: N_MID, k_lat: K_LAT }.w25_sub_offsets();
    let record = stride_bytes as usize;
    let dev = b.alloc(n as u64 * stride_bytes, MemClass::Scratch).unwrap().dev;
    let mut rec = vec![0u8; record];
    for e in 0..n {
        for (i, chunk) in rec.chunks_exact_mut(8).enumerate() {
            chunk.copy_from_slice(&hash((e * record / 8 + i) as u64).to_le_bytes());
        }
        for (lo, hi) in [(so[1] as usize, so[2] as usize), (so[3] as usize, record)] {
            for (j, s) in rec[lo..hi].chunks_exact_mut(2).enumerate() {
                let h = hash((e * 7_000_003 + lo + j) as u64);
                let scale = (0.01 + (h % 1000) as f32 * 6e-5) * if h & 0x1000 == 0 { 1.0 } else { -1.0 };
                s.copy_from_slice(&f32_to_f16_bytes(&[scale]));
            }
        }
        b.write(dev + (e * record) as u64, &rec).unwrap();
    }
    SpkWeight {
        dev,
        bytes: n as u64 * stride_bytes,
        format: TensorFormat::W25Q2 as u32,
        n: N_MID as u32,
        k: K_LAT as u32,
        stride_bytes,
        sub_offsets: so,
        aux: W25_SIGN_MASK,
        ..Default::default()
    }
}

/// A pass whose experts have the given numbers of routes: `sizes[e]` rows chose expert `e`, and a row's
/// routes are in slots of its own, in the order of the experts.
fn routes_of(sizes: &[u32], rows: u32) -> Routes {
    let mut used = vec![0u32; rows as usize];
    let (mut all, mut at) = (vec![], 0u32);
    for (e, &n) in sizes.iter().enumerate() {
        let mut left = n;
        for _ in 0..rows {
            if left == 0 {
                break;
            }
            // Neighbouring routes of an expert are rows far apart.
            at = (at + 97) % rows;
            if used[at as usize] < TOP_K {
                all.push((at, e as u32, used[at as usize], 0.02 + (hash((e as u64) << 32 | at as u64) % 300) as f32 * 1e-3));
                used[at as usize] += 1;
                left -= 1;
            }
        }
        assert_eq!(left, 0, "expert {e} finds {} of {n} rows", n - left);
    }
    all
}

/// Every row draws eight or nine of the `n` experts, as the pruned router does (8.46 on average).
fn routes_of_a_prompt(n: u32, rows: u32) -> Routes {
    let mut all = vec![];
    for t in 0..rows {
        let (mut own, mut i) = (vec![], 1009 * t as u64);
        let count = 8 + usize::from(hash(i ^ 0x55) % 100 < 46);
        while own.len() < count {
            let e = (hash(i) % n as u64) as u32;
            i += 1;
            if !own.contains(&e) {
                own.push(e);
            }
        }
        all.extend(own.iter().enumerate().map(|(s, &e)| (t, e, s as u32, 0.1)));
    }
    all
}

fn window_groups<B: Backend>(b: &mut B, n_experts: u32, rows: u32, routes: &Routes) -> Dev {
    let lay = GroupsLayout::new(n_experts, rows, TOP_K);
    let mut rec = vec![0u8; lay.bytes() as usize];
    let mut put_i32 = |off: u64, v: Vec<i32>| {
        for (i, x) in v.iter().enumerate() {
            rec[off as usize + 4 * i..off as usize + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    let mut ordered = routes.clone();
    ordered.sort_by_key(|r| (r.1, r.0, r.2));
    let mut count = vec![0i32; n_experts as usize];
    ordered.iter().for_each(|r| count[r.1 as usize] += 1);
    let named: Vec<usize> = (0..n_experts as usize).filter(|&e| count[e] > 0).collect();
    put_i32(0, vec![named.len() as i32]);
    put_i32(lay.expert_off(), named.iter().map(|&e| e as i32).collect());
    put_i32(lay.count_off(), named.iter().map(|&e| count[e]).collect());
    put_i32(lay.token_off(), ordered.iter().map(|r| r.0 as i32).collect());
    put_i32(lay.slot_off(), ordered.iter().map(|r| r.2 as i32).collect());
    put_i32(lay.weight_off(), ordered.iter().map(|r| r.3.to_bits() as i32).collect());
    put(b, &rec)
}

/// Input, scratch and output of a pass. `h` has a slot for every route, or (`ring`) the ring's slots with
/// a guard behind them; then also the guard's address.
fn call<B: Backend>(b: &mut B, experts: SpkWeight, rows: u32, routes: &Routes, ring: bool) -> (SpkExpertArgs, Dev) {
    let r = rows as usize;
    let h_rows = if ring { b.expert_ring().expect("the backend's K07 has a ring").slots.div_ceil(TOP_K) } else { rows };
    // Activations of sizes 2^-14 … 2^3: the order of a sum shows in its bits.
    let x: Vec<f32> = (0..(r * K_LAT) as u64).map(|i| ((hash(313 + i) % 4001) as f32 / 1000.0 - 2.0) * 0.5f32.powi((hash(77 + i) % 18) as i32 - 2)).collect();
    let nw: Vec<f32> = (0..K_LAT).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let n = (experts.bytes / experts.stride_bytes) as u32;
    let mut room = |bytes: usize| b.alloc(bytes as u64, MemClass::Scratch).unwrap().dev;
    let h_bytes = h_rows as usize * TOP_K as usize * N_MID * 2;
    let (h, y, out) = (room(h_bytes + 4096), room(r * TOP_K as usize * K_LAT * 4), room(r * K_LAT * 2));
    b.write(h + h_bytes as u64, &[0x5A; 4096]).unwrap();
    let args = SpkExpertArgs {
        experts,
        a: put(b, &f32_to_f16_bytes(&x)),
        groups: window_groups(b, n, rows, routes),
        h,
        y,
        out,
        latent_norm_weight: put(b, &f32_to_bf16_bytes(&nw)),
        eps: 1e-5,
        clamp: 16.0,
        rows,
        chunk_rows: h_rows,
        flags: 0,
        top_k: TOP_K,
    };
    (args, h + h_bytes as u64)
}

/// `y` and `out` as the call leaves them, over scratch that was garbage.
fn bits<B: Backend>(b: &mut B, a: &SpkExpertArgs) -> [Vec<u8>; 2] {
    let r = a.rows as usize;
    let sizes = [(a.y, r * TOP_K as usize * K_LAT * 4), (a.out, r * K_LAT * 2)];
    for (dev, bytes) in sizes {
        b.write(dev, &vec![0xC5; bytes]).unwrap();
    }
    b.launch(&KernelCall::W25Prefill(a)).unwrap();
    b.sync().unwrap();
    sizes.map(|(dev, bytes)| {
        let mut v = vec![0u8; bytes];
        b.read(dev, &mut v).unwrap();
        v
    })
}

#[test]
fn a_pass_through_the_ring_has_the_bits_of_one_that_keeps_everything() {
    const N: usize = 64;
    let mut b = CudaBackend::new().expect("backend");
    let w = experts(&mut b, N);
    let many: Vec<u32> = (0..N as u64).map(|e| 1 + (hash(e) % 40) as u32).collect();
    let passes: [(&str, u32, Routes); 5] = [
        ("chunks at their limits", 256, routes_of(&[1, 96, 97, 0, 8, 49, 200, 3, 192, 193], 256)),
        ("one expert has every row", 700, routes_of(&[0, 0, 700], 700)),
        ("small chunks, more than two laps", 240, routes_of(&many, 240)),
        ("a prompt", 1500, routes_of_a_prompt(N as u32, 1500)),
        ("a long prompt", 4096, routes_of_a_prompt(N as u32, 4096)),
    ];
    for (what, rows, routes) in &passes {
        let (whole, _) = call(&mut b, w, *rows, routes, false);
        let want = bits(&mut b, &whole);
        assert!(bf16_slice_to_f32(&want[1]).iter().all(|v| v.is_finite()), "the output is degenerate");
        let (ring, guard) = call(&mut b, w, *rows, routes, true);
        assert!(!ring.h_has_every_slot(), "{rows} rows do not need the ring");
        // Blocks meet in another order every time.
        for again in 0..20 {
            let got = bits(&mut b, &ring);
            assert!(got[0] == want[0], "{what}, call {again}: y");
            assert!(got[1] == want[1], "{what}, call {again}: out");
        }
        let mut after = vec![0u8; 4096];
        b.read(guard, &mut after).unwrap();
        assert!(after.iter().all(|&v| v == 0x5A), "{what}: written behind the ring");
    }
}

/// The same against the reference, through the shadow backend.
#[test]
fn a_pass_through_the_ring_meets_the_reference() {
    let (mut b, parity) = ShadowBackend::new().expect("backend");
    let w = experts(&mut b, 8);
    let (a, _) = call(&mut b, w, 240, &routes_of(&[100, 1, 0, 9, 17, 0, 3, 97], 240), true);
    b.launch(&KernelCall::W25Prefill(&a)).unwrap();
    b.sync().unwrap();
    let rep = parity.snapshot();
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    assert!(rep.reference_only().is_empty() && rep.families.get("K07").is_some_and(|f| f.launches == 1));
}

/// Too little room for the ring is an error, not a wrong result.
#[test]
fn a_scratch_smaller_than_the_ring_is_refused() {
    let mut b = CudaBackend::new().expect("backend");
    let w = experts(&mut b, 4);
    let (a, _) = call(&mut b, w, 240, &routes_of(&[40, 1], 240), true);
    // 90 slots are fewer than one place has: too few for a ring of any shape (SPK_K07_RING).
    assert!(b.launch(&KernelCall::W25Prefill(&SpkExpertArgs { chunk_rows: 9, ..a })).is_err());
    b.launch(&KernelCall::W25Prefill(&a)).unwrap();
    b.sync().unwrap();
    // Kernels without a ring write a slot for every route: they refuse such a call.
    let step = SpkExpertArgs { rows: 3, chunk_rows: 2, ..a };
    let drafter = SpkExpertArgs { experts: SpkWeight { format: TensorFormat::Mxfp4 as u32, aux: 0, ..w }, ..step };
    for refused in [KernelCall::W25Decode(&step), KernelCall::W25Prefill(&step), KernelCall::Mxfp4Moe(&drafter)] {
        let e = b.launch(&refused).unwrap_err();
        assert!(e.to_string().contains("room"), "{}: {e}", refused.family());
    }
}

/// Timing aid, not a check: the experts of one block over the prompts of G-P1 and G-P2 (5,960 and 8,139
/// rows, 512 experts), with every hidden activation kept and through the ring in turn.
/// `cargo test --release -p sparkplug-cuda --features cuda --test expert_ring -- --ignored --nocapture`;
/// with `SPARKPLUG_KERNEL_TRACE=1` the shim adds the time per kernel.
#[test]
#[ignore = "timing aid"]
fn time_a_prompt() {
    let mut b = CudaBackend::new().expect("backend");
    let w = experts(&mut b, 512);
    for rows in [512u32, 2048, 5960, 8139] {
        let routes = routes_of_a_prompt(512, rows);
        let calls = [call(&mut b, w, rows, &routes, false).0, call(&mut b, w, rows, &routes, true).0];
        let mut times = [vec![], vec![]];
        for pass in 0..22 {
            let a = &calls[pass % 2];
            let t = Instant::now();
            for _ in 0..4 {
                b.launch(&KernelCall::W25Prefill(a)).unwrap();
            }
            b.sync().unwrap();
            if pass > 1 {
                times[pass % 2].push(t.elapsed().as_secs_f64() * 1e3 / 4.0);
            }
        }
        let [whole, ring] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        eprintln!(
            "{rows:>5} rows, {:>6} routes: median {whole:>6.2} ms a block, {ring:>6.2} through the ring; {:+.0} ms over 28 blocks",
            routes.len(),
            (ring - whole) * 28.0
        );
    }
}

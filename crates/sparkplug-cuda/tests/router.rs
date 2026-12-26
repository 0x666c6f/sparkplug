//! K05 on the device at NemoChonk-Nano's router geometry (512 experts, top-10, d 3072): the gate
//! and the route select for decode windows of 1 … 8 rows and for batches of up to eight windows
//! (`entry_rows`), pruned and unpruned, against the reference backend through the shadow backend (ids, weights, the Groups record and the control
//! block's route count). Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkRouterArgs, SpkStepCtl, SpkWeight, SPK_ROWS_ALL};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::numerics::f32_to_bf16_bytes;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::shadow::ShadowBackend;
use sparkplug_cuda::CudaBackend;
use std::time::Instant;

const E: u32 = 512;
const D: u32 = 3072;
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

fn unit(i: u64) -> f32 {
    (hash(i) % 20001) as f32 / 10000.0 - 1.0
}

/// A router call over `rows` rows of fresh activations: gate [E, D] BF16, a bias in the range the
/// checkpoint's has, and room for every output. `dup` copies row 0 into the last row, so that a
/// window holds two rows with the same routes (a draft that repeats the token).
fn setup<B: Backend>(b: &mut B, rows: u32, entry_rows: u32, prune: bool, salt: u64, dup: bool) -> SpkRouterArgs {
    let gate: Vec<f32> = (0..(E * D) as u64).map(|i| 0.05 * unit(salt * 7919 + i)).collect();
    let bias: Vec<f32> = (0..E as u64).map(|i| 0.02 * unit(salt * 104_729 + i)).collect();
    let mut x: Vec<f32> = (0..(rows * D) as u64).map(|i| unit(salt * 15_485_863 + i)).collect();
    if dup && rows > 1 {
        let (first, last) = (x[..D as usize].to_vec(), (rows - 1) as usize * D as usize);
        x[last..last + D as usize].copy_from_slice(&first);
    }
    let lay = GroupsLayout::new(E, rows, TOP_K);
    let f32s = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let gate_bytes = f32_to_bf16_bytes(&gate);
    let weight = SpkWeight {
        dev: put(b, &gate_bytes, MemClass::Scratch),
        bytes: gate_bytes.len() as u64,
        format: TensorFormat::RawBf16 as u32,
        n: E,
        k: D,
        ..Default::default()
    };
    SpkRouterArgs {
        gate: weight,
        bias: put(b, &f32s(&bias), MemClass::Scratch),
        x: put(b, &f32_to_bf16_bytes(&x), MemClass::Scratch),
        logits_in: 0,
        logits: put(b, &vec![0u8; (rows * E * 4) as usize], MemClass::Scratch),
        ids: put(b, &vec![0u8; (rows * TOP_K * 4) as usize], MemClass::Scratch),
        weights: put(b, &vec![0u8; (rows * TOP_K * 4) as usize], MemClass::Scratch),
        groups: put(b, &vec![0u8; lay.bytes() as usize], MemClass::Scratch),
        ctl: put(b, &vec![0u8; rows as usize * SpkStepCtl::BYTES], MemClass::Control),
        entry_rows,
        routed_scale: 2.5,
        cum_mass: if prune { 0.9 } else { 1.0 },
        top_k: TOP_K,
        min_k: if prune { 6 } else { TOP_K },
        prune: prune as u32,
        rows,
        row_sel: SPK_ROWS_ALL,
        group_width: 16,
        ..Default::default()
    }
}

fn active_groups(buf: &[u8]) -> Vec<u8> {
    let lay = GroupsLayout::new(E, 1, TOP_K);
    let size = i32::from_le_bytes(buf[..4].try_into().unwrap());
    assert!((1..=TOP_K as i32).contains(&size), "bad groups size {size}");
    let n = size as usize * 4;
    let part = |off: u64| &buf[off as usize..off as usize + n];
    [&buf[..4], part(lay.expert_off()), part(lay.count_off()), part(lay.token_off()), part(lay.slot_off()), part(lay.weight_off())].concat()
}

/// Without ctl (MTP draft at one stream and 1-row prefill), K05's single-row BF16 tile gate must
/// match the BF16 GEMM bit for bit across logits, ids, weights, Groups, 4-byte x offsets, and ties.
#[test]
fn single_row_gate_matches_the_bf16_gemm() {
    const TIED: [u32; 14] = [5, 13, 51, 61, 112, 125, 240, 251, 359, 504, 505, 509, 510, 511];
    let mut b = CudaBackend::new().expect("backend");
    let groups_bytes = GroupsLayout::new(E, 1, TOP_K).bytes() as usize;
    let x_buf = put(&mut b, &[0u8; D as usize * 2 + 16], MemClass::Scratch);
    for prune in [false, true] {
        let padded = SpkRouterArgs { ctl: 0, ..setup(&mut b, 2, 0, prune, 71, false) };
        let mut gate_bytes = vec![0u8; (E * D * 2) as usize];
        b.read(padded.gate.dev, &mut gate_bytes).unwrap();
        let mut shifted = vec![0u8; gate_bytes.len() + 8];
        shifted[8..].copy_from_slice(&gate_bytes);
        let gemm_gate = SpkWeight { dev: put(&mut b, &shifted, MemClass::Scratch) + 8, ..padded.gate };
        let gemm_one = SpkRouterArgs { ctl: 0, gate: gemm_gate, bias: padded.bias, ..setup(&mut b, 1, 0, prune, 72, false) };
        let single = SpkRouterArgs { ctl: 0, gate: padded.gate, bias: padded.bias, ..setup(&mut b, 1, 0, prune, 73, false) };
        let mut x_row = vec![0u8; D as usize * 2];
        b.read(padded.x, &mut x_row).unwrap();
        for case in 0..3 {
            if case == 1 {
                x_row.fill(0);
                b.write(padded.x, &[0u8; D as usize * 4]).unwrap();
                b.write(padded.bias, &[0u8; E as usize * 4]).unwrap();
            } else if case == 2 {
                x_row = f32_to_bf16_bytes(&[0.25f32; D as usize]);
                b.write(padded.x, &x_row).unwrap();
                b.write(padded.x + D as u64 * 2, &x_row).unwrap();
                let tie_w: Vec<f32> = (0..E * D).map(|i| if TIED.contains(&(i / D)) { 1.0 / 1024.0 } else { -1.0 / 1024.0 }).collect();
                let tie_bytes = f32_to_bf16_bytes(&tie_w);
                b.write(padded.gate.dev, &tie_bytes).unwrap();
                b.write(gemm_gate.dev, &tie_bytes).unwrap();
                let tie_bias: Vec<u8> = (0..E).flat_map(|_| 0.0625f32.to_le_bytes()).collect();
                b.write(padded.bias, &tie_bias).unwrap();
            }
            b.write(gemm_one.x, &x_row).unwrap();
            for dx in [0u64, 4, 8, 12] {
                b.write(x_buf + dx, &x_row).unwrap();
                for (a, fill) in [(&single, 0x5Au8), (&gemm_one, 0xA5u8)] {
                    b.write(a.logits, &[fill; (E * 4) as usize]).unwrap();
                    b.write(a.ids, &[fill; (TOP_K * 4) as usize]).unwrap();
                    b.write(a.weights, &[fill; (TOP_K * 4) as usize]).unwrap();
                    b.write(a.groups, &vec![fill; groups_bytes]).unwrap();
                }
                let run = SpkRouterArgs { x: x_buf + dx, ..single };
                for a in [&padded, &gemm_one, &run] {
                    b.launch(&KernelCall::RouterTopk(a)).unwrap();
                }
                b.sync().unwrap();
                for (got_dev, one_dev, two_dev, count) in [
                    (run.logits, gemm_one.logits, padded.logits, E),
                    (run.ids, gemm_one.ids, padded.ids, TOP_K),
                    (run.weights, gemm_one.weights, padded.weights, TOP_K),
                ] {
                    let n = count as usize * 4;
                    let (mut got, mut want_one, mut want_two) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
                    b.read(got_dev, &mut got).unwrap();
                    b.read(one_dev, &mut want_one).unwrap();
                    b.read(two_dev, &mut want_two).unwrap();
                    assert_eq!(got, want_one, "prune {prune}, case {case}, dx {dx}");
                    assert_eq!(got, want_two, "prune {prune}, case {case}, dx {dx}");
                    if got_dev == run.ids && case == 2 && !prune {
                        let ids: Vec<u32> = got.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                        assert_eq!(ids.as_slice(), &TIED[..TOP_K as usize]);
                    }
                }
                let (mut got_g, mut want_g) = (vec![0u8; groups_bytes], vec![0u8; groups_bytes]);
                b.read(run.groups, &mut got_g).unwrap();
                b.read(gemm_one.groups, &mut want_g).unwrap();
                assert_eq!(active_groups(&got_g), active_groups(&want_g), "groups: prune {prune}, case {case}, dx {dx}");
            }
        }
    }
}

#[test]
fn decode_windows_meet_the_reference() {
    for (rows, entry_rows) in [(1u32, 0u32), (2, 0), (3, 0), (4, 0), (8, 0), (6, 3), (9, 3), (16, 2), (24, 3)] {
        for prune in [false, true] {
            for dup in [false, true] {
                let (mut b, parity) = ShadowBackend::new().expect("backend");
                // Three calls on one runtime, each judged on its own.
                for salt in 0..3 {
                    let a = setup(&mut b, rows, entry_rows, prune, 3 + rows as u64 + 10 * salt, dup);
                    b.launch(&KernelCall::RouterTopk(&a)).unwrap();
                }
                b.sync().unwrap();
                let rep = parity.snapshot();
                assert!(rep.failures.is_empty(), "{rows} rows, prune {prune}, dup {dup}: {} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
                assert!(rep.reference_only().is_empty() && rep.families.get("K05").is_some_and(|f| f.launches == 3));
            }
        }
    }
}

/// Timing aid, not a check: router calls (gate and select) queued back to back, by rows of the
/// window, pruned as the trunk is. With `nsys profile` the kernels' own durations show.
/// `cargo test --release -p sparkplug-cuda --features cuda --test router -- --ignored --nocapture`
#[test]
#[ignore = "timing aid"]
fn time_the_router_by_rows() {
    let mut b = CudaBackend::new().expect("backend");
    for rows in [1u32, 2, 3, 6, 12, 24] {
        let entry_rows = if rows > 3 { 3 } else { 0 };
        let calls: Vec<SpkRouterArgs> = (0..8).map(|s| setup(&mut b, rows, entry_rows, true, 100 + s, false)).collect();
        for pass in 0..3 {
            const N: usize = 400;
            let t = Instant::now();
            for i in 0..N {
                b.launch(&KernelCall::RouterTopk(&calls[i % calls.len()])).unwrap();
            }
            b.sync().unwrap();
            eprintln!("{rows} rows, pass {pass}: {:.2} µs per call", t.elapsed().as_secs_f64() * 1e6 / N as f64);
        }
    }
}

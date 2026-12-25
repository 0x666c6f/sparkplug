//! The K03 sketch for small matrices (../../k03_small_m) on the CPU: with one part it has the bits of
//! production's k_linear_decode, compiled from the same file the device runs, and neither the grid, the
//! window, the stagger nor the split over blocks changes a bit.
use sparkplug_core::backend::*;
use sparkplug_core::numerics::{clamped_relu2_bf16, e4m3_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_bf16, wht64_rotate};
use sparkplug_prototype_tests::*;

const EPILOGUES: [u32; 5] = [SPK_EPI_NONE, SPK_EPI_CLAMPED_RELU2_BF16, SPK_EPI_ADD_BF16, SPK_EPI_F32, SPK_EPI_HALF];

#[test]
fn a_code_is_its_fp16_over_256() {
    for c in 0..=255u8 {
        for other in [0u8, 0x7F, 0xFF, 0x80] {
            let v = unsafe { k03_emu_code_pair(c as u32 | (other as u32) << 16) };
            for (half, code) in [(v as u16, c), ((v >> 16) as u16, other)] {
                let (got, want) = (f16_to_f32(half) * 256.0, e4m3_to_f32(code));
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "{code:#04x}: {got} for {want}");
            }
        }
    }
}

/// The emulated tensor core is right: production's kernel gives the reference's numbers, and so does the sketch.
#[test]
fn both_match_the_reference() {
    let f = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    for (n, k, rows) in [(64usize, 512usize, 3usize), (512, 3072, 3)] {
        let l = Linear::new(n, k, rows, SPK_EPI_F32, 5);
        let want = f(l.reference());
        for (name, got) in [("production", f(l.production(8))), ("sketch", f(l.small(16, 1, false, 1).unwrap()))] {
            for r in 0..rows {
                let (g, w) = (&got[r * n..(r + 1) * n], &want[r * n..(r + 1) * n]);
                let top = w.iter().fold(0f32, |m, v| m.max(v.abs()));
                let off = g.iter().zip(w).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / top;
                assert!(off < 1e-4, "{name} [{n}, {k}], row {r}: {off:e} of the largest");
            }
        }
    }
}

/// What production stores is the reference's epilogue of its own sums, bit for bit. The sketch has the epilogues from
/// the same file, so the two agree also where both are wrong. The rotation adds in another order than the reference's.
#[test]
fn an_epilogue_is_the_references_of_the_same_sums() {
    let halves = |b: &[u8]| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect() };
    let (n, k, rows) = (192usize, 320usize, 3usize);
    let with = |e: u32| Linear::new(n, k, rows, e, 13);
    let sums: Vec<f32> = with(SPK_EPI_F32).production(8).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let add = with(SPK_EPI_ADD_BF16).addend();
    let same = |e: u32, want: &dyn Fn(f32, f32) -> u16| {
        let got = halves(&with(e).production(8));
        let bad = (0..rows * n).filter(|&i| got[i] != want(sums[i], add[i])).count();
        assert_eq!(bad, 0, "epilogue {e}: {bad} of {} outputs", rows * n);
    };
    same(SPK_EPI_NONE, &|v, _| f32_to_bf16(v));
    same(SPK_EPI_CLAMPED_RELU2_BF16, &|v, _| f32_to_bf16(clamped_relu2_bf16(round_bf16(v), CLAMP)));
    same(SPK_EPI_ADD_BF16, &|v, add| f32_to_bf16(v + add));
    same(SPK_EPI_HALF, &|v, _| f32_to_f16(v));

    let got = halves(&with(SPK_EPI_WHT64_HALF).production(8));
    let mut want = sums;
    wht64_rotate(&mut want, SIGNS);
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (&g, w)) in got.iter().zip(want).enumerate() {
        // Half a step of an FP16, and the FP32 sums.
        assert!((f16_to_f32(g) - w).abs() <= w.abs() * 2f32.powi(-11) + top * 1e-6, "output {i}: {} for {w}", f16_to_f32(g));
    }
}

#[test]
fn one_part_is_productions_column_split() {
    for (n, k) in [(64usize, 512usize), (192, 320), (48, 1024)] {
        for (i, &e) in EPILOGUES.iter().enumerate() {
            for rows in [1usize, 3, 8] {
                let l = Linear::new(n, k, rows, e, (n + k + i) as u64);
                for ks in [2u32, 4, 8] {
                    assert!(l.small(ks, 1, false, rows as u32).unwrap() == l.production(ks), "[{n}, {k}], epilogue {e}, {rows} rows, {ks} slices");
                }
            }
        }
        // 64 outputs at a time through the rotation: the second launch has them.
        if n % 64 == 0 {
            let l = Linear::new(n, k, 2, SPK_EPI_WHT64_HALF, n as u64);
            assert!(l.small(8, 1, true, 1).unwrap() == l.production(8), "[{n}, {k}], WHT64");
        }
    }
}

/// The matrix the sketch is for, `dsa.indexer.wq_b`.
#[test]
fn the_indexers_query_matrix_too() {
    let l = Linear::new(512, 3072, 3, SPK_EPI_NONE, 9);
    assert!(l.small(8, 1, false, 1).unwrap() == l.production(8));
}

#[test]
fn neither_the_stagger_nor_the_split_changes_a_bit() {
    for (slices, parts) in [(8u32, 4u32), (16, 2), (5, 3), (32, 1), (1, 7)] {
        let l = Linear::new(128, 1536, 3, SPK_EPI_F32, slices as u64);
        let want = l.small(slices, parts, false, 0).unwrap();
        for stagger in [1, 2, 3, 5] {
            assert!(l.small(slices, parts, false, stagger).unwrap() == want, "{slices} × {parts}, stagger {stagger}");
        }
        assert!(l.small(slices, parts, true, 1).unwrap() == want, "{slices} × {parts} over blocks");
    }
}

/// The test above would see another order of the sums: another cut has other bits.
#[test]
fn the_cut_is_the_order_of_the_sums() {
    let l = Linear::new(128, 1536, 3, SPK_EPI_F32, 3);
    assert!(l.small(8, 4, false, 0).unwrap() != l.small(32, 1, false, 0).unwrap());
}

#[test]
fn a_row_has_the_bits_it_has_alone() {
    let l = Linear::new(64, 768, 8, SPK_EPI_NONE, 4);
    let all = l.small(12, 2, true, 1).unwrap();
    for r in 0..8 {
        assert!(l.row(r).small(12, 2, false, 3).unwrap() == all[r * l.row_bytes()..(r + 1) * l.row_bytes()], "row {r}");
    }
}

#[test]
fn the_commit_row_alone() {
    let mut l = Linear::new(64, 512, 3, SPK_EPI_NONE, 6);
    let all = l.small(16, 1, false, 1).unwrap();
    l.commit = Some(2);
    for split in [false, true] {
        let one = l.small(16, 1, split, 1).unwrap();
        let b = l.row_bytes();
        assert!(one[2 * b..] == all[2 * b..], "row 2");
        assert!(one[..2 * b].iter().all(|&v| v == 0x11), "the other rows stay as they were");
    }
}

#[test]
fn what_it_does_not_take_is_refused() {
    let l = Linear::new(64, 512, 3, SPK_EPI_WHT64_HALF, 6);
    assert!(l.small(16, 1, false, 0).unwrap_err().contains("WHT64"));
    let l = Linear::new(64, 512, 3, SPK_EPI_NONE, 6);
    assert!(l.small(16, 4, false, 0).unwrap_err().contains("slices"), "64 warps in a block");
    assert!(l.small(16, 2, true, 0).unwrap_err().contains("slices"), "more slices than groups");
    assert!(Linear::new(64, 512, 9, SPK_EPI_NONE, 6).small(16, 1, false, 0).unwrap_err().contains("rows"));
}

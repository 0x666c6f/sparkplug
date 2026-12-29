//! The index of a step (../../../kernels/k11_dsa.cu) on the CPU, from the file the device runs: its selection is the
//! definition's whatever the scores, and a call through the launcher selects what the reference backend selects, from
//! scores that have the bits a prefill pass gives them.
use sparkplug_prototype_tests::{hash, select, Index, Selector};

/// The `top` highest of `scores` as rising positions: of equal ones the higher position, NaN below everything, −0 as 0.
fn definition(scores: &[f32], top: usize) -> Vec<i32> {
    let rank = |i: usize| (!scores[i].is_nan(), if scores[i].is_nan() { 0.0 } else { scores[i] + 0.0 }, i);
    let mut at: Vec<usize> = (0..scores.len()).collect();
    at.sort_unstable_by(|&a, &b| rank(b).partial_cmp(&rank(a)).unwrap());
    let mut chosen: Vec<i32> = at[..top].iter().map(|&i| i as i32).collect();
    chosen.sort_unstable();
    chosen
}

/// `n` steps of the last place above 1.
fn above_one(n: u64) -> f32 {
    f32::from_bits(0x3F80_0000 + n as u32)
}

type Scores = fn(usize) -> f32;
const SCORES: [(&str, Scores); 14] = [
    ("spread", |i| (0..4).map(|k| (hash((i * 4 + k) as u64) >> 40) as f32 / 16_777_216.0 - 0.5).sum()),
    ("mostly zero", |i| (hash(i as u64) % 1000) as f32 / 1000.0 * (hash(i as u64) % 5 == 0) as u8 as f32),
    ("one value", |_| 1.5),
    ("zeros of both signs", |i| if i % 2 == 0 { 0.0 } else { -0.0 }),
    ("two values", |i| if hash(i as u64) % 9 == 0 { 1.125 } else { 1.0 }),
    ("rising", |i| i as f32),
    ("falling", |i| -(i as f32)),
    ("the last bits", |i| above_one(hash(i as u64) & 63)),
    ("one bucket of the first count", |i| above_one(hash(i as u64) & 0x7_FFFF)),
    ("negative", |i| -1.0 - (hash(i as u64) % 100_003) as f32 / 100_003.0),
    ("NaN", |i| if hash(i as u64) % 3 == 0 { (hash(i as u64) >> 20) as f32 } else { f32::NAN }),
    ("NaN of both signs, few others", |i| if hash(i as u64) % 100 == 0 { -1.0 } else { f32::from_bits(0x7FC0_0001 | (i as u32 & 1) << 31) }),
    ("infinities", |i| [f32::INFINITY, f32::NEG_INFINITY, 0.0][hash(i as u64) as usize % 3]),
    // The most the second read keeps for the threshold's bucket, and one more.
    ("4,096 or more in the bucket", |i| if i % 2 == 0 { above_one(hash(i as u64) & 0x7_FFFF) } else { 0.5 }),
];

#[test]
fn a_selection_is_the_definitions_whatever_the_scores() {
    const STRIDE: usize = 9216;
    for (name, score) in SCORES {
        // Two rows of a window with other scores each.
        let scores: Vec<f32> = (0..2 * STRIDE).map(|i| score(if i < STRIDE { i } else { 3 * STRIDE - i })).collect();
        for (top, seen) in [(2048usize, 2049usize), (2048, 2305), (2048, 8191), (2048, 8192), (2048, 8193), (2048, 9001), (16, 17), (64, 700), (1, 5000)] {
            let want: Vec<i32> = (0..2).flat_map(|r| definition(&scores[r * STRIDE..][..seen + r], top)).collect();
            for kernel in [Selector::Step, Selector::Plain] {
                let got = select(kernel, &scores, STRIDE, seen as u64 - 1, top);
                let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                assert_eq!(bad, 0, "{kernel:?}: {name}, the highest {top} of {seen}: {bad} of {} entries", want.len());
            }
        }
    }
}

/// A single prefill group can straddle the dispatch boundary. Poison the invisible tail and compare every
/// position in order, including ties on either side of the 2,048-candidate capacity of the prefill selector.
#[test]
fn k11_prefill_keeps_the_later_ties_and_returns_positions_in_order() {
    const STRIDE: usize = 4640;
    const TOP: usize = 2048;
    for ties in [2047, 2048, 2049, 4609] {
        let mut scores = vec![f32::INFINITY; 3 * STRIDE];
        let mut want = Vec::new();
        for (row, chunk) in scores.chunks_mut(STRIDE).enumerate() {
            let visible = &mut chunk[..4607 + row];
            for (i, score) in visible.iter_mut().enumerate() {
                // A permutation of positions puts higher scores among the ties. Both signs of zero tie.
                let rank = (i * 19) % (4607 + row);
                *score = if rank < ties {
                    [0.0, -0.0][i % 2]
                } else if rank < ties + 512 {
                    above_one((i % 3) as u64)
                } else if i % 7 == 0 {
                    f32::NAN
                } else {
                    f32::NEG_INFINITY
                };
            }
            want.extend(definition(visible, TOP));
        }
        for kernel in [Selector::Plain, Selector::Prefill] {
            let got = select(kernel, &scores, STRIDE, 4606, TOP);
            let mismatch = got.iter().zip(&want).position(|(g, w)| g != w);
            assert_eq!(mismatch, None, "{kernel:?}, {ties} ties, first differing position");
        }
    }
}

/// Run the launcher and the scan too, at the largest top-k that fits and the first one that does not.
#[test]
fn k11_long_prefill_fallback_matches_the_reference_with_ties() {
    for topk in [7900, 7901] {
        let group = Index::new(1, &[8191], topk, true, 42);
        let (got, _) = group.production(48, true);
        assert!(got == group.reference(), "highest {topk} of 8192");
    }
}

/// While there are no more positions than are selected, all of them are, and the rest is −1.
#[test]
fn a_short_context_is_selected_whole() {
    let scores = vec![1.0; 2 * 4096];
    for (seen, top) in [(1usize, 2048usize), (2047, 2048), (2048, 2048), (15, 16)] {
        let whole = |n: usize| (0..top).map(move |i| if i < n { i as i32 } else { -1 });
        let got = select(Selector::Step, &scores, 4096, seen as u64 - 1, top);
        assert_eq!(got[..top], whole(seen).collect::<Vec<_>>(), "{seen} positions, {top} selected");
        // The next row of the window sees one position more.
        let second: Vec<i32> = if seen + 1 > top { definition(&scores[..seen + 1], top) } else { whole(seen + 1).collect() };
        assert_eq!(got[top..], second, "{} positions, {top} selected", seen + 1);
    }
}

/// On 2 SMs the scan's grid has 4 blocks with several items each; on 48 it has more blocks than items.
#[test]
fn a_step_selects_what_the_reference_selects() {
    for (window, positions, topk) in [
        (1usize, vec![3000u64], 2048usize),
        (2, vec![2047], 2048),
        (3, vec![2300], 2048),
        (3, vec![5000], 2048),
        (4, vec![2559], 2048),
        (6, vec![3000], 2048),
        (3, vec![2500, 100, 3100], 2048),
        (2, vec![700, 5, 1500, 64], 64),
    ] {
        for ties in [false, true] {
            let step = Index::new(window, &positions, topk, ties, 11 * window as u64 + positions[0]);
            let want = step.reference();
            let (many, scores) = step.production(48, false);
            let few = step.production(2, false);
            let what = format!("{window} rows at {positions:?}, the highest {topk}, ties {ties}");
            assert!(many == want, "{what}: 48 SMs");
            assert!(few.0 == want, "{what}: 2 SMs");
            // One entry: the scores of k_dsa_scan. Several: at least the same from any grid.
            let other = if positions.len() == 1 { step.production(48, true).1 } else { few.1 };
            for r in 0..window * positions.len() {
                let seen = r * Index::CAPACITY..r * Index::CAPACITY + positions[r / window] as usize + r % window + 1;
                if seen.len() <= topk {
                    continue; // such a row is not scored
                }
                assert!(other[seen.clone()].iter().zip(&scores[seen]).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: the scores of row {r}");
            }
        }
    }
}

/// The 33-row window crosses the point where selection starts dropping positions.
#[test]
fn a_prefill_window_selects_what_the_reference_selects() {
    for (window, position, topk) in [(33usize, 2030u64, 2048usize), (40, 5000, 2048), (3, 2300, 2048), (64, 250, 64)] {
        for ties in [false, true] {
            let group = Index::new(window, &[position], topk, ties, 7 * window as u64 + position);
            let (sel, _) = group.production(48, true);
            assert!(sel == group.reference(), "{window} rows at {position}, the highest {topk}, ties {ties}");
        }
    }
}

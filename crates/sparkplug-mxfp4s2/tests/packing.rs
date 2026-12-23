//! The packed rows against their definition (ADR-013 §4.1), written out here block by block: every delta in every place,
//! every pair of a least and a greatest exponent, and rows of any length. The packers take a row eight or more blocks at
//! a time, so what is right for one length is not for another by itself.
use std::panic::catch_unwind;

use sparkplug_format::fixture::Rng;
use sparkplug_mxfp4s2::scales::*;

/// The word of a row of W1, as a sum.
fn word(row: &[u8]) -> u64 {
    let least = row.iter().copied().min().unwrap_or(0);
    if row.is_empty() || row.len() > 24 || row.iter().any(|e| e - least > 3) {
        return 1 << 56;
    }
    let deltas = row.iter().enumerate().map(|(b, e)| (e - least) as u64 * 4u64.pow(b as u32));
    least as u64 + 256 * deltas.sum::<u64>()
}

/// The base of a row of W2 and its bytes of deltas, as sums.
fn base_and_deltas(row: &[u8]) -> (u8, [u8; 32]) {
    let least = row.iter().copied().min().unwrap_or(0);
    if row.len() != 128 || least == 255 || row.iter().any(|e| e - least > 3) {
        return (255, [0; 32]);
    }
    (least, std::array::from_fn(|l| (0..4).map(|i| (row[l + 32 * i] - least) * 4u8.pow(i as u32)).sum()))
}

/// Exponents from any one on, of which the greatest is up to 5 above the least.
fn row(rng: &mut Rng, blocks: usize) -> Vec<u8> {
    let (least, values) = (rng.next_u64() as u8, 1 + rng.next_u64() % 6);
    (0..blocks).map(|_| least.saturating_add((rng.next_u64() % values) as u8)).collect()
}

/// Bytes worked out by hand, so that the packers are held to something else than a formula as well.
#[test]
fn a_word_and_a_base_by_hand() {
    let mut w1 = [120; 24];
    w1[..4].copy_from_slice(&[120, 121, 122, 123]);
    w1[23] = 123;
    assert_eq!(pack_w1_row(&w1).to_le_bytes(), [120, 0b11_10_01_00, 0, 0, 0, 0, 0b11_00_00_00, 0]);
    // Of two blocks, as W1 has them in the records of the other tests.
    assert_eq!(pack_w1_row(&[9, 7]).to_le_bytes(), [7, 0b00_00_00_10, 0, 0, 0, 0, 0, 0]);
    // Blocks 3, 35, 67 and 99 are lane 3's, and block 127 is the last of lane 31.
    let mut w2 = [100; 128];
    [w2[3], w2[35], w2[67], w2[99], w2[127]] = [101, 102, 103, 100, 103];
    let mut deltas = [0; 32];
    [deltas[3], deltas[31]] = [0b00_11_10_01, 0b11_00_00_00];
    assert_eq!(pack_w2_row(&w2), (100, deltas));
}

/// One block apart from the others, by every delta, in every place, over every base.
#[test]
fn every_delta_has_the_two_bits_of_its_block() {
    for least in 0..=252u8 {
        for delta in 1..=3u8 {
            for b in 0..W1_MAX_BLOCKS {
                let mut s = [least; W1_MAX_BLOCKS];
                s[b] += delta;
                assert_eq!(pack_w1_row(&s), least as u64 | (delta as u64) << (8 + 2 * b), "{least} + {delta} in block {b}");
            }
            for b in 0..W2_BLOCKS {
                let (mut s, mut deltas) = ([least; W2_BLOCKS], [0; W2_LANES]);
                s[b] += delta;
                deltas[b % 32] = delta << (2 * (b / 32));
                assert_eq!(pack_w2_row(&s), (least, deltas), "{least} + {delta} in block {b}");
            }
        }
    }
}

/// All 32,896 pairs, the two exponents in any two places and the other blocks between them.
#[test]
fn a_row_is_packed_or_not_by_its_least_and_its_greatest_exponent() {
    let mut rng = Rng::new(41);
    let mut far = [0; 2];
    for least in 0..=255u8 {
        for greatest in least..=255 {
            for blocks in [W1_MAX_BLOCKS, W2_BLOCKS] {
                let mut s: Vec<u8> = (0..blocks).map(|_| least + (rng.next_u64() % ((greatest - least) as u64 + 1)) as u8).collect();
                let at = (rng.next_u64() % blocks as u64) as usize;
                s[at] = least;
                s[(at + 1 + (rng.next_u64() % (blocks as u64 - 1)) as usize) % blocks] = greatest;
                assert_eq!(min_max(&s), Some((least, greatest)));
                if blocks == W1_MAX_BLOCKS {
                    assert_eq!(w1_is_fallback(pack_w1_row(&s)), greatest - least > 3, "{least} to {greatest}");
                    far[0] += (greatest - least > 3) as u32;
                } else {
                    // A row of nothing but 255 has no base: that byte is the mark.
                    assert_eq!(pack_w2_row(&s).0 == W2_FALLBACK, greatest - least > 3 || least == 255, "{least} to {greatest}");
                    far[1] += (pack_w2_row(&s) == (W2_FALLBACK, [0; 32])) as u32;
                }
            }
        }
    }
    assert_eq!(far, [32_896 - (253 * 4 + 3 + 2 + 1), 32_896 - (253 * 4 + 3 + 2)]);
}

#[test]
fn a_row_of_any_length_packs_to_what_the_definition_says_and_reads_back() {
    let mut rng = Rng::new(43);
    // By matrix, then packed or not.
    let mut seen = [[0; 2]; 2];
    for i in 0..80_000 {
        let s = row(&mut rng, i % 28);
        let w = pack_w1_row(&s);
        assert_eq!(w, word(&s), "{s:?}");
        assert!(s.iter().enumerate().all(|(b, &e)| w1_exponent(w, &s, b) == e), "{s:?}");
        seen[0][w1_is_fallback(w) as usize] += 1;

        let s = row(&mut rng, [128, 128, 128, 127, 129, 256, 1, 0][i % 8]);
        let (base, deltas) = pack_w2_row(&s);
        assert_eq!((base, deltas), base_and_deltas(&s), "{s:?}");
        assert!(s.iter().enumerate().all(|(b, &e)| w2_exponent(base, &deltas, &s, b) == e), "{s:?}");
        seen[1][(base == W2_FALLBACK) as usize] += 1;
    }
    assert!(seen.iter().flatten().all(|&n| n > 10_000), "{seen:?}");
}

/// A vector loop has a body and a rest: every length has another share of the two.
#[test]
fn the_least_and_the_greatest_exponent_are_found_wherever_they_are() {
    let mut rng = Rng::new(47);
    assert_eq!(min_max(&[]), None);
    for blocks in 1..=300 {
        for _ in 0..20 {
            let s: Vec<u8> = (0..blocks).map(|_| rng.next_u64() as u8).collect();
            assert_eq!(min_max(&s), Some((*s.iter().min().unwrap(), *s.iter().max().unwrap())), "{s:?}");
        }
        for at in 0..blocks {
            let mut s = vec![100; blocks];
            let others = |alone: u8| if blocks == 1 { alone } else { 100 };
            s[at] = 99;
            assert_eq!(min_max(&s), Some((99, others(99))), "block {at} of {blocks}");
            s[at] = 101;
            assert_eq!(min_max(&s), Some((others(101), 101)), "block {at} of {blocks}");
        }
    }
}

/// A shift by more bits than there are took another block's delta in a release build, and panicked in a debug one.
#[test]
fn a_block_that_a_row_does_not_have_has_no_exponent() {
    let word = pack_w1_row(&[100; 24]);
    let (base, deltas) = pack_w2_row(&[100; 128]);
    assert_eq!((w1_exponent(word, &[], 23), w2_exponent(base, &deltas, &[], 127)), (100, 100));
    for blk in [24, 28, 29, 64, usize::MAX] {
        assert!(catch_unwind(|| w1_exponent(word, &[100; 100], blk)).is_err(), "block {blk} of W1");
    }
    for blk in [128, 129, 256, 1024, usize::MAX] {
        assert!(catch_unwind(|| w2_exponent(base, &deltas, &[100; 300], blk)).is_err(), "block {blk} of W2");
    }
    // A row that is not packed has as many as the plane has.
    let wide: Vec<u8> = (0..=255).collect();
    assert_eq!((w1_exponent(W1_FALLBACK, &wide, 31), w2_exponent(W2_FALLBACK, &deltas, &wide, 255)), (31, 255));
    assert!(catch_unwind(|| w1_exponent(W1_FALLBACK, &wide, 256)).is_err());
    assert!(catch_unwind(|| w2_exponent(W2_FALLBACK, &deltas, &wide, 256)).is_err());
}

//! Format 22 without a device: the scales that K08's kernels for packed ones take from a record, computed by the
//! kernels' own functions (`kernels/k08_s2.cuh`, compiled for the host by `build.rs`), are the exponents that
//! ADR-013 §4 packed. `tests/packed_scales.rs` compares whole launches on a device, and `tools/p4_p5_proto` runs
//! the kernels themselves on the CPU.
#![cfg(not(feature = "cuda"))]

use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::e8m0_to_f32;
use sparkplug_format::fixture::Rng;
use sparkplug_mxfp4s2::record::{decode_exponents, encode_record};
use sparkplug_mxfp4s2::scales::{pack_w1_row, pack_w2_row, W1_FALLBACK, W2_FALLBACK};
use sparkplug_mxfp4s2::{Layout, PackStats};

#[cfg(s2_scales_failed)]
compile_error!("The tests of format 22 need a host C++17 compiler for tests/mxfp4_s2/scales.cpp. See the build script's warning.");

#[link(name = "s2_scales_test", kind = "static")]
unsafe extern "C" {
    fn s2_line_exponents(record: *const u8, w1: *mut u8, w2: *mut u8);
    fn s2_wide_exponents(record: *const u8, w1: *mut u8, w2: *mut u8);
    safe fn s2_scale_bits(e: u32) -> u32;
    fn s2_pack_w1(row: *const u8, word: *mut u64) -> bool;
    fn s2_pack_w2(row: *const u8, base: *mut u32, deltas: *mut u8) -> bool;
    fn s2_offsets(at: *mut u32);
}

const NANO: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
/// Blocks of 32 columns in a row of W1, and in one of W2.
const B1: usize = 768 / 32;
const B2: usize = 4096 / 32;

/// The exponents of W1 and of W2, by each of the two kernels.
fn kernels(record: &[u8]) -> [(Vec<u8>, Vec<u8>); 2] {
    assert_eq!(record.len() as u64, Layout::new(NANO).record_bytes);
    [s2_line_exponents, s2_wide_exponents].map(|kernel| {
        let (mut w1, mut w2) = (vec![0; 4096 * B1], vec![0; 768 * B2]);
        // SAFETY: a whole record, and room for the exponents of both matrices.
        unsafe { kernel(record.as_ptr(), w1.as_mut_ptr(), w2.as_mut_ptr()) };
        (w1, w2)
    })
}

/// An `MXFP4` record with these rows of exponents. The codes do not matter here, but none is zero: an exponent
/// read from the wrong plane is another number.
fn mxfp4(mut w1: impl FnMut(usize) -> Vec<u8>, mut w2: impl FnMut(usize) -> Vec<u8>) -> Vec<u8> {
    let codes = vec![0xEE; 4096 * 768 / 2];
    let record = [codes.clone(), (0..4096).flat_map(&mut w1).collect(), codes, (0..768).flat_map(&mut w2).collect()].concat();
    assert_eq!(record.len() as u64, NANO.mxfp4_sub_offsets().1);
    record
}

fn packed(mxfp4: &[u8]) -> (Vec<u8>, PackStats) {
    let mut record = vec![];
    let stats = encode_record(&Layout::new(NANO), mxfp4, &mut record).unwrap();
    (record, stats)
}

/// The scale planes of a record: W1's and W2's.
fn planes(record: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (so, size) = NANO.mxfp4_sub_offsets();
    (record[so[1] as usize..so[2] as usize].to_vec(), record[so[3] as usize..size as usize].to_vec())
}

/// Rows of every kind: packed ones of span 0 … 3 at any height, far ones with one exponent or many away from
/// the least, and at both ends of the byte, 0 and 255, the rows on either side of the limit.
fn row(rng: &mut Rng, r: usize, blocks: usize) -> Vec<u8> {
    let mut below = |n: usize| (rng.next_u64() % n as u64) as usize;
    let edges: [&[u8]; 8] = [&[0], &[0, 3], &[0, 4], &[252, 255], &[251, 255], &[254, 255], &[255], &[0, 255]];
    let mut row = match r % 8 {
        0 => edges[r / 8 % 8].iter().cycle().take(blocks).copied().collect(),
        1 => {
            let mut row = vec![120; blocks];
            row[below(blocks)] = 120 + [3, 4, 100][below(3)];
            row
        }
        2 => (0..blocks).map(|_| 60 + below(9) as u8).collect::<Vec<_>>(),
        _ => {
            let (least, span) = (below(253), 1 + below(4));
            (0..blocks).map(|_| (least + below(span)) as u8).collect()
        }
    };
    row.rotate_left(below(blocks));
    row
}

#[test]
fn the_kernels_look_where_the_record_has_it() {
    let at = Layout::new(NANO);
    let mut kernel = [0u32; 5];
    // SAFETY: room for the five numbers.
    unsafe { s2_offsets(kernel.as_mut_ptr()) };
    let from = |to: u64| to - at.s1_words;
    assert_eq!(kernel.map(u64::from), [at.mxfp4_bytes, from(at.s2_bases), from(at.s2_deltas), from(at.s2_end), at.s1_words - at.sub_offsets[1]]);
    assert_eq!(kernel, [3_342_336, 32_768, 33_536, 58_112, 1_769_472]);
}

/// Every least exponent there is, 0 … 252, with every delta in every block of a row.
#[test]
fn the_kernels_read_every_exponent_in_every_place() {
    let mut seen = [vec![false; 253 * 4 * B1], vec![false; 253 * 4 * B2]];
    for shift in 0..2 {
        let least = |r: usize| (r % 256).min(252);
        let delta = |r: usize, b: usize| (r / 256 + shift + b + b / 32) % 4;
        let row = |r: usize, blocks: usize| (0..blocks).map(|b| (least(r) + delta(r, b)) as u8).collect::<Vec<_>>();
        let src = mxfp4(|r| row(r, B1), |r| row(r, B2));
        let (record, stats) = packed(&src);
        assert_eq!((stats.w1_fallback, stats.w2_fallback), (0, 0));
        for (kernel, got) in ["line", "wide"].into_iter().zip(kernels(&record)) {
            assert!(got == planes(&src), "{kernel}");
        }
        for (seen, (rows, blocks)) in seen.iter_mut().zip([(4096, B1), (768, B2)]) {
            (0..rows * blocks).map(|i| (i / blocks, i % blocks)).for_each(|(r, b)| seen[(least(r) * 4 + delta(r, b)) * blocks + b] = true);
        }
    }
    assert!(seen.iter().flatten().all(|&s| s));
}

/// Three decoders, the kernels', the reference backend's and that of the crate which writes these records, on
/// rows of every kind.
#[test]
fn the_kernels_and_both_decoders_read_what_was_packed() {
    let mut rng = Rng::new(22);
    for _ in 0..4 {
        let mut rows = |blocks: usize| (0..4096).map(|r| row(&mut rng, r, blocks)).collect::<Vec<_>>();
        let (w1, w2) = (rows(B1), rows(B2));
        let src = mxfp4(|r| w1[r].clone(), |r| w2[r].clone());
        let (mut record, stats) = packed(&src);
        assert!(stats.w1_fallback > 500 && stats.w1_fallback < 2000 && stats.w2_fallback > 90 && stats.w2_fallback < 400, "{stats:?}");
        let want = planes(&src);
        let same = |record: &[u8], what: &str| {
            let [line, wide] = kernels(record);
            assert!(line == want, "k_s2_line, {what}");
            assert!(wide == want, "k_s2_wide, {what}");
            assert!(NANO.mxfp4_s2_exponents(record) == want, "the reference backend, {what}");
            assert!(decode_exponents(&Layout::new(NANO), record) == want, "sparkplug-mxfp4s2, {what}");
        };
        same(&record, "the record as it is written");

        // A packed row's own exponents may be anything: they are the bytes a kernel saves.
        let at = Layout::new(NANO);
        for r in 0..4096 {
            if record[at.s1_words as usize + 8 * r + 7] == 0 {
                record[at.sub_offsets[1] as usize + r * B1..][..B1].fill(0x5A);
            }
        }
        for r in 0..768 {
            if record[at.s2_bases as usize + r] != W2_FALLBACK {
                record[at.sub_offsets[3] as usize + r * B2..][..B2].fill(0x5A);
            }
        }
        same(&record, "the exponents of packed rows overwritten");
    }
}

/// The two packers there are, of the artifact (ADR-013 §4.1) and of `--packed-scales`, agree on what is far and
/// on every byte of the rest, so a table of one is a table of the other.
#[test]
fn the_kernels_pack_a_row_as_the_artifact_has_it() {
    let mut rng = Rng::new(23);
    let mut far = [0, 0];
    for r in 0..8192 {
        let w1 = row(&mut rng, r, B1);
        let mut word = 0;
        // SAFETY: a row of 24 exponents, and room for its word.
        let near = unsafe { s2_pack_w1(w1.as_ptr(), &mut word) };
        assert_eq!(if near { word } else { W1_FALLBACK }, pack_w1_row(&w1), "{w1:?}");
        let w2 = row(&mut rng, r, B2);
        let (mut base, mut deltas) = (0, [0; 32]);
        // SAFETY: a row of 128 exponents, and room for its base and its 32 bytes of deltas.
        let near2 = unsafe { s2_pack_w2(w2.as_ptr(), &mut base, deltas.as_mut_ptr()) };
        assert_eq!(if near2 { (base as u8, deltas) } else { (W2_FALLBACK, [0; 32]) }, pack_w2_row(&w2), "{w2:?}");
        far = [far[0] + !near as u32, far[1] + !near2 as u32];
    }
    assert!(far.iter().all(|&n| n > 1000 && n < 4000), "{far:?}");
}

/// E8M0, all of it: 2^(e − 127), of which the first is subnormal, and 255 is no number.
#[test]
fn a_scale_has_the_bits_of_the_number_it_stands_for() {
    for e in 0..=255u8 {
        assert_eq!(s2_scale_bits(e as u32), e8m0_to_f32(e).to_bits(), "{e}");
    }
    assert_eq!([0, 1, 127, 254, 255].map(|e| s2_scale_bits(e)), [0x0040_0000, 0x0080_0000, 0x3F80_0000, 0x7F00_0000, 0x7FC0_0000]);
}

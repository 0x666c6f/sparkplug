//! Tensors of format 22 that are not what they say they are: damaged records, descriptors that contradict their shape,
//! sizes that wrap. Each is refused with an error that says where it is wrong. What is not refused decodes to its own
//! exponents, and nothing that a file can say makes the crate panic.
use std::any::Any;
use std::panic::catch_unwind;

use sparkplug_core::layouts::{mxfp4_expert_decode, ExpertGeom};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_format::checksum::crc32c;
use sparkplug_format::fixture::Rng;
use sparkplug_format::image::desc;
use sparkplug_format::FormatError;
use sparkplug_mxfp4s2::record::{decode_exponents, encode_record, s2_region};
use sparkplug_mxfp4s2::*;

/// Rows of W1 with two blocks and rows of W2 with 128: both can be packed.
const SLIM: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 64 };
/// Rows with 32 and with 256 blocks: neither can.
const WIDE: ExpertGeom = ExpertGeom { n_mid: 8192, k_lat: 1024 };

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn random(rng: &mut Rng, bytes: usize) -> Vec<u8> {
    (0..bytes).map(|_| rng.next_u64() as u8).collect()
}

/// An `MXFP4` record with random codes. The exponents of a row begin anywhere and span up to 6, so rows are near or far
/// at both ends of the scale as well.
fn mxfp4(rng: &mut Rng, g: ExpertGeom) -> Vec<u8> {
    let mut record = Vec::new();
    for (rows, blocks) in [(g.n_mid, g.k_lat / 32), (g.k_lat, g.n_mid / 32)] {
        record.extend(random(rng, 16 * rows * blocks));
        for _ in 0..rows {
            let (least, span) = (rng.next_u64() as u8, below(rng, 7));
            record.extend((0..blocks).map(|_| least.saturating_add(below(rng, span + 1) as u8)));
        }
    }
    record
}

fn packed(g: ExpertGeom, mxfp4: &[u8]) -> (Layout, Vec<u8>) {
    let (lay, mut record) = (Layout::new(g), Vec::new());
    encode_record(&lay, mxfp4, &mut record).unwrap();
    (lay, record)
}

/// The exponents of a record where `MXFP4` has them.
fn planes(g: ExpertGeom, record: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let ([_, s1, w2, s2], size) = g.mxfp4_sub_offsets();
    (record[s1 as usize..w2 as usize].to_vec(), record[s2 as usize..size as usize].to_vec())
}

/// The descriptor of so many `MXFP4` experts, as the converter writes it.
fn mxfp4_desc(g: ExpertGeom, experts: u32) -> TensorDesc {
    let (planes, size) = g.mxfp4_sub_offsets();
    let shape = [experts, g.n_mid as u32, g.k_lat as u32];
    let mut d = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, TensorFormat::Mxfp4 as u16, &shape, experts as u64 * size);
    (d.stride_bytes, d.sub_offsets, d.group) = (size, planes, 32);
    d
}

/// The bits of every weight, and the same ones for every NaN: which of them a product is, Rust leaves open.
fn bits(w: &(Vec<f32>, Vec<f32>)) -> [Vec<u32>; 2] {
    [&w.0, &w.1].map(|v| v.iter().map(|x| if x.is_nan() { f32::NAN.to_bits() } else { x.to_bits() }).collect())
}

#[test]
fn a_tensor_names_the_expert_that_is_damaged_and_hands_out_the_others() {
    let mut rng = Rng::new(1);
    let experts: Vec<_> = (0..5).map(|_| mxfp4(&mut rng, SLIM)).collect();
    let (d, mut bytes, stats) = transcode(&mxfp4_desc(SLIM, 5), &experts.concat()).unwrap();
    let t = S2Tensor::open(&d, &bytes).unwrap();
    assert_eq!((t.experts(), *t.layout(), t.verify()), (5, Layout::new(SLIM), Ok(stats)));
    assert!(stats.w1_fallback > 0 && stats.w1_fallback < stats.w1_rows && stats.w2_fallback > 0 && stats.w2_fallback < stats.w2_rows);
    for (e, x) in experts.iter().enumerate() {
        assert_eq!(t.record(e).unwrap().0, packed(SLIM, x).1);
        assert!(bits(&t.expert(e).unwrap()) == bits(&mxfp4_expert_decode(x, SLIM)), "expert {e}");
    }

    let lay = *t.layout();
    let base = |e: u64, row: u64| (e * lay.record_bytes + lay.s2_bases + row) as usize;
    let (first, last) = (bytes[base(1, 5)], bytes[base(4, 63)]);
    bytes[base(1, 5)] ^= 1;
    bytes[base(4, 63)] ^= 0x80;
    let t = S2Tensor::open(&d, &bytes).unwrap();
    let fault = |expert, row, want: u8, got| S2Error::Record { expert, fault: RecordFault::W2Base { row, got, want } };
    assert_eq!(t.verify(), Err(fault(1, 5, first, first ^ 1)));
    assert_eq!((t.record(4), t.expert(4)), (Err(fault(4, 63, last, last ^ 0x80)), Err(fault(4, 63, last, last ^ 0x80))));
    assert!([0, 2, 3].iter().all(|&e| t.record(e).is_ok() && t.expert(e).is_ok()));
    // The way back to `MXFP4` says the same in words.
    let message = format!("blk.3.moe.experts: expert 1: S2 region: the base of W2 row 5 is {}, its exponents pack to {first}", first ^ 1);
    assert_eq!(to_mxfp4(&d, &bytes), Err(FormatError::Checksum(message)));
}

#[test]
fn a_changed_byte_behind_the_mxfp4_record_is_found_in_its_row() {
    let g = ExpertGeom { n_mid: 4096, k_lat: 32 };
    let mut rng = Rng::new(2);
    let (d, mut bytes, _) = transcode(&mxfp4_desc(g, 1), &mxfp4(&mut rng, g)).unwrap();
    let lay = Layout::new(g);
    let [words, bases, deltas, end] = [lay.s1_words, lay.s2_bases, lay.s2_deltas, lay.s2_end].map(|v| v as usize);
    for at in words..bytes.len() {
        let was = bytes[at];
        let word = |bytes: &[u8]| u64::from_le_bytes(bytes[at / 8 * 8..][..8].try_into().unwrap());
        let want = word(&bytes);
        bytes[at] ^= 1 + below(&mut rng, 255) as u8;
        let expected = match at {
            _ if at < bases => RecordFault::W1Word { row: (at - words) / 8, got: word(&bytes), want },
            _ if at < deltas => RecordFault::W2Base { row: at - bases, got: bytes[at], want: was },
            _ if at < end => RecordFault::W2Deltas { row: (at - deltas) / 32, lane: (at - deltas) % 32, got: bytes[at], want: was },
            _ => RecordFault::Padding { at, got: bytes[at] },
        };
        assert_eq!(S2Tensor::open(&d, &bytes).unwrap().verify(), Err(S2Error::Record { expert: 0, fault: expected }));
        match verify_record(&lay, &bytes) {
            Err(FormatError::Checksum(m)) => assert!(at < end && m == expected.to_string()),
            Err(FormatError::Invalid(m)) => assert!(at >= end && m == expected.to_string()),
            other => panic!("byte {at}: {other:?}"),
        }
        bytes[at] = was;
    }
    assert!(verify_record(&lay, &bytes).is_ok());
}

/// Damage of the kinds that come close to passing: an exponent moves by no more than a delta can say, a row has the
/// packed form of another one.
fn damage(rng: &mut Rng, lay: &Layout, record: &mut [u8]) {
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    let [_, s1, _, s2] = lay.sub_offsets.map(|v| v as usize);
    let [words, bases, deltas] = [lay.s1_words, lay.s2_bases, lay.s2_deltas].map(|v| v as usize);
    match below(rng, 5) {
        0 => record[below(rng, lay.record_bytes as usize)] = rng.next_u64() as u8,
        1 | 2 => {
            let at = [s1, s2][below(rng, 2)] + below(rng, n * k / 32);
            record[at] = record[at].wrapping_add(below(rng, 7) as u8).wrapping_sub(3);
        }
        3 => {
            let (from, to) = (below(rng, n), below(rng, n));
            record.copy_within(words + 8 * from..words + 8 * from + 8, words + 8 * to);
        }
        _ => {
            let (from, to) = (below(rng, k), below(rng, k));
            record[bases + to] = record[bases + from];
            record.copy_within(deltas + 32 * from..deltas + 32 * from + 32, deltas + 32 * to);
        }
    }
}

/// What the check is for. It holds for every record there is, so it is tried on records that are nearly right.
#[test]
fn a_record_that_passes_decodes_to_its_own_exponents() {
    let mut rng = Rng::new(3);
    for g in [SLIM, ExpertGeom { n_mid: 64, k_lat: 32 }, ExpertGeom { n_mid: 32, k_lat: 1024 }] {
        let (lay, good) = packed(g, &mxfp4(&mut rng, g));
        let mut seen = [0; 2];
        for _ in 0..1_000 {
            let mut record = good.clone();
            for _ in 0..1 + below(&mut rng, 3) {
                damage(&mut rng, &lay, &mut record);
            }
            let passes = verify_record(&lay, &record).is_ok();
            // Of all regions and paddings exactly one passes, the one that is written.
            assert_eq!(passes, packed(g, &record[..lay.mxfp4_bytes as usize]).1 == record);
            if passes {
                let own = planes(g, &record);
                assert!(decode_exponents(&lay, &record) == own && g.mxfp4_s2_exponents(&record) == own, "{g:?}");
            }
            seen[passes as usize] += 1;
        }
        assert!(seen.iter().all(|&n| n > 100), "{g:?}: {seen:?}");
    }
}

#[test]
fn a_row_that_says_the_same_in_other_words_is_refused() {
    let lay = Layout::new(SLIM);
    let (_, mut record) = packed(SLIM, &vec![100; lay.mxfp4_bytes as usize]);
    record[lay.s2_bases as usize + 7] = 99;
    record[lay.s2_deltas as usize + 7 * 32..][..32].fill(0b01_01_01_01);
    assert!(decode_exponents(&lay, &record) == planes(SLIM, &record), "99 + 1");
    let Err(FormatError::Checksum(why)) = verify_record(&lay, &record) else { panic!("not refused") };
    assert_eq!(why, "S2 region: the base of W2 row 7 is 99, its exponents pack to 100");
}

#[test]
fn a_field_that_is_not_the_one_of_the_shape_is_named() {
    let bytes = mxfp4(&mut Rng::new(4), SLIM);
    let from = mxfp4_desc(SLIM, 1);
    let (to, s2_bytes, _) = transcode(&from, &bytes).unwrap();
    type Change = fn(&mut TensorDesc);
    let changes: [(&str, Change); 12] = [
        ("format", |d| d.format = TensorFormat::W25Q2 as u16),
        ("rank", |d| d.rank = 4),
        ("shape[3]", |d| d.shape[3] = 1),
        ("stride_bytes", |d| d.stride_bytes += 4096),
        ("bytes", |d| d.bytes -= 1),
        ("sub_offsets[0]", |d| d.sub_offsets[0] = 128),
        ("sub_offsets[1]", |d| d.sub_offsets.swap(1, 3)),
        ("sub_offsets[2]", |d| d.sub_offsets[2] = 0),
        ("sub_offsets[3]", |d| d.sub_offsets[3] += 1 << 32),
        ("aux", |d| d.aux ^= 4096),
        ("group", |d| d.group = 64),
        ("tile_rows", |d| d.tile_rows = 16),
    ];
    for (name, change) in changes {
        let (mut from, mut to) = (from.clone(), to.clone());
        change(&mut from);
        change(&mut to);
        let Err(S2Error::Field { format: TensorFormat::Mxfp4S2, field, got, want }) = S2Tensor::open(&to, &s2_bytes).map(|_| ()) else { panic!("{name}") };
        assert!(field == name && got != want, "{name}: {field}");
        // `transcode` writes a new descriptor, in which nobody could see any more what was wrong with the old one.
        for (refused, format) in [(validate_desc(&to).map(|_| ()), "MXFP4_S2"), (transcode(&from, &bytes).map(|_| ()), "MXFP4")] {
            let Err(FormatError::Invalid(why)) = refused else { panic!("{format}, {name}: {refused:?}") };
            assert!(why.starts_with(&format!("blk.3.moe.experts: {name} is ")) && why.contains(&format!(", {format} has ")), "{why}");
        }
    }
    for (n, k) in [(4112, 64), (4096, 0)] {
        let mut d = to.clone();
        (d.shape[1], d.shape[2]) = (n, k);
        assert!(matches!(S2Tensor::open(&d, &s2_bytes), Err(S2Error::Geometry { .. })));
    }
}

/// A release build does not notice an overflow. These descriptors were good ones to it: a record of 16 KiB, and 64
/// experts in an empty buffer.
#[test]
fn a_shape_with_more_bytes_than_64_bits_can_count_is_refused() {
    let (n, k) = (4_117_581_760u32, 4_216_465_472u32);
    let codes = n as u64 * k as u64 / 2;
    let mut d = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, FORMAT_ID, &[1, n, k], 16_384);
    d.sub_offsets = [0, codes, codes.wrapping_add(codes / 16), codes.wrapping_mul(2).wrapping_add(codes / 16)];
    (d.stride_bytes, d.aux, d.group) = (16_384, d.sub_offsets[3].wrapping_add(codes / 16), 32);
    let too_large = S2Error::TooLarge { experts: 1, n_mid: n as usize, k_lat: k as usize };
    assert_eq!(S2Tensor::open(&d, &[0; 16_384]).map(|_| ()), Err(too_large));
    assert_eq!(validate_desc(&d), Err(too_large.in_tensor("blk.3.moe.experts")));

    let side = 1u32 << 31;
    let codes = side as u64 * side as u64 / 2;
    let mut d = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, TensorFormat::Mxfp4 as u16, &[64, side, side], 0);
    (d.stride_bytes, d.group) = (2 * (codes + codes / 16), 32);
    d.sub_offsets = [0, codes, codes + codes / 16, 2 * codes + codes / 16];
    let why = "blk.3.moe.experts: [64, 2147483648, 2147483648] in MXFP4_S2 has more bytes than 64 bits can count";
    assert_eq!(transcode(&d, &[]), Err(FormatError::Invalid(why.into())));
}

#[test]
fn bytes_of_another_size_are_refused_and_so_is_a_layout_of_none() {
    let mut rng = Rng::new(5);
    let src = mxfp4(&mut rng, SLIM);
    let from = mxfp4_desc(SLIM, 1);
    let (to, record, _) = transcode(&from, &src).unwrap();
    let lay = Layout::new(SLIM);
    let long = [&record[..], &record[..]].concat();
    for size in [0, 1, src.len() - 1, src.len(), src.len() + 1, lay.s2_end as usize, record.len() - 1, record.len(), record.len() + 1, long.len()] {
        let cut = &long[..size];
        assert_eq!(verify_record(&lay, cut).is_ok(), size == record.len());
        assert_eq!(s2_region(&lay, cut).is_ok(), size == src.len());
        assert_eq!(transcode(&from, cut).is_ok(), size == src.len());
        if size != record.len() {
            let (got, want) = (size as u64, record.len() as u64);
            assert_eq!(S2Tensor::open(&to, cut).map(|_| ()), Err(S2Error::Size { got, want }));
            assert_eq!(to_mxfp4(&to, cut), Err(FormatError::Truncated(format!("blk.3.moe.experts: {got} of {want} bytes"))));
        }
    }

    let none = [
        Layout { geom: ExpertGeom { n_mid: 4_117_581_760, k_lat: 4_216_465_472 }, ..lay },
        Layout { geom: ExpertGeom { n_mid: 4096, k_lat: 96 }, ..lay },
        Layout { geom: ExpertGeom { n_mid: 0, k_lat: 0 }, ..lay },
        Layout { sub_offsets: [0, lay.record_bytes, 0, 0], ..lay },
        Layout { mxfp4_bytes: u64::MAX, ..lay },
        Layout { s1_words: 0, ..lay },
        Layout { s2_bases: u64::MAX, ..lay },
        Layout { s2_deltas: lay.record_bytes, ..lay },
        Layout { s2_end: 0, ..lay },
        Layout { record_bytes: lay.s2_end, ..lay },
    ];
    for lay in none {
        for bytes in [&src[..], &record, &record[..lay.s2_end as usize], &[]] {
            assert!(matches!(verify_record(&lay, bytes), Err(FormatError::Invalid(_))), "{lay:?}");
            assert!(matches!(s2_region(&lay, bytes), Err(FormatError::Invalid(_))), "{lay:?}");
            let mut out = Vec::new();
            assert!(encode_record(&lay, bytes, &mut out).is_err() && out.is_empty(), "{lay:?}");
        }
        // The decoders have no error to return. Unchecked, they give the exponents of other rows, or ask for so many bytes
        // that the process ends, which no caller can catch.
        let why = |e: Box<dyn Any + Send>| e.downcast::<String>().unwrap();
        for refused in [catch_unwind(|| drop(decode_exponents(&lay, &record))), catch_unwind(|| drop(expert_decode(&lay, &record)))] {
            let why = why(refused.expect_err("a layout of none"));
            assert!(why.starts_with("invalid artifact: ") && why.contains("MXFP4"), "{lay:?}: {why}");
        }
    }
}

/// A record of format 22 has its exponents twice and its codes once, one of `MXFP4` has both once: only the checksum of the
/// tensor shows damage to those. A tensor of the other format gets a new one. Neither function looked at the old one, so
/// what came out of a damaged tensor had a checksum that was right, and nothing could show the damage any more.
#[test]
fn a_tensor_whose_bytes_do_not_have_its_checksum_is_not_made_into_one_with_a_new_one() {
    let mut rng = Rng::new(12);
    let mut mxfp4_bytes = [mxfp4(&mut rng, SLIM), mxfp4(&mut rng, SLIM)].concat();
    let from = TensorDesc { crc32c: crc32c(&mxfp4_bytes), ..mxfp4_desc(SLIM, 2) };
    let (to, mut bytes, stats) = transcode(&from, &mxfp4_bytes).unwrap();
    let to = TensorDesc { crc32c: crc32c(&bytes), ..to };
    assert!(to_mxfp4(&to, &bytes).unwrap() == (TensorDesc { crc32c: 0, ..from.clone() }, mxfp4_bytes.clone(), stats));

    let lay = Layout::new(SLIM);
    let [_, s1, w2, s2] = lay.sub_offsets.map(|v| v as usize);
    let refused =
        |bytes: &[u8], d: &TensorDesc| format!("blk.3.moe.experts: the CRC32C of its bytes is {:#010x}, its descriptor has {:#010x}", crc32c(bytes), d.crc32c);
    // The first and the last byte of both planes of codes, in both experts.
    for expert in 0..2 {
        for at in [0, s1 - 1, w2, s2 - 1] {
            let (old, new) = (expert * lay.mxfp4_bytes as usize + at, expert * lay.record_bytes as usize + at);
            mxfp4_bytes[old] ^= 0x40;
            bytes[new] ^= 0x40;
            assert_eq!(transcode(&from, &mxfp4_bytes).map(|_| ()), Err(FormatError::Checksum(refused(&mxfp4_bytes, &from))), "expert {expert}, byte {at}");
            assert_eq!(to_mxfp4(&to, &bytes).map(|_| ()), Err(FormatError::Checksum(refused(&bytes, &to))), "expert {expert}, byte {at}");
            // No record is wrong by itself, and a descriptor that is not from a file has no checksum.
            assert_eq!(S2Tensor::open(&to, &bytes).unwrap().verify(), Ok(stats));
            assert!(transcode(&TensorDesc { crc32c: 0, ..from.clone() }, &mxfp4_bytes).unwrap().1 == bytes);
            assert!(to_mxfp4(&TensorDesc { crc32c: 0, ..to.clone() }, &bytes).unwrap().1 == mxfp4_bytes);
            mxfp4_bytes[old] ^= 0x40;
            bytes[new] ^= 0x40;
        }
    }
    mxfp4_bytes[s1] ^= 1;
    assert_eq!(transcode(&from, &mxfp4_bytes).map(|_| ()), Err(FormatError::Checksum(refused(&mxfp4_bytes, &from))), "an exponent");
    // Where a record shows the damage as well, its place is the better answer.
    bytes[lay.record_bytes as usize + lay.s2_end as usize] = 7;
    let why = format!("blk.3.moe.experts: expert 1: byte {} of the MXFP4_S2 record is padding and 0x07, not 0", lay.s2_end);
    assert_eq!(to_mxfp4(&to, &bytes).map(|_| ()), Err(FormatError::Invalid(why)));
}

/// In the order of the check: W1 by its rows, then W2 by its rows, of each the base and then the deltas, then the zeros.
#[test]
fn of_two_damaged_places_the_first_is_named() {
    let mut rng = Rng::new(8);
    let (lay, record) = packed(SLIM, &mxfp4(&mut rng, SLIM));
    let [words, bases, deltas, end] = [lay.s1_words, lay.s2_bases, lay.s2_deltas, lay.s2_end].map(|v| v as usize);
    let fault = |places: &[usize]| {
        let mut record = record.clone();
        places.iter().for_each(|&at| record[at] ^= 0x10);
        let d = TensorDesc { format: FORMAT_ID, stride_bytes: lay.record_bytes, bytes: lay.record_bytes, aux: lay.s1_words, ..mxfp4_desc(SLIM, 1) };
        S2Tensor::open(&d, &record).unwrap().verify().unwrap_err()
    };
    let rank = |at: usize| match at {
        _ if at < bases => (0, (at - words) / 8, 0),
        _ if at < deltas => (1, at - bases, 0),
        _ if at < end => (1, (at - deltas) / 32, 1 + (at - deltas) % 32),
        _ => (2, at, 0),
    };
    let place = |rng: &mut Rng| match rng.next_u64() % 4 {
        0 => words + below(rng, bases - words),
        1 => bases + below(rng, deltas - bases),
        2 => deltas + below(rng, end - deltas),
        _ => end + below(rng, record.len() - end),
    };
    for i in 0..600 {
        // Anywhere, or both close together: then they are often in one row.
        let a = place(&mut rng);
        let b = if i % 2 == 0 { place(&mut rng) } else { (a + 1 + below(&mut rng, 40)).min(record.len() - 1) };
        // Two bytes of one word are one fault.
        if rank(a) != rank(b) {
            assert_eq!(fault(&[a, b]), fault(&[if rank(a) < rank(b) { a } else { b }]), "bytes {a} and {b}");
        }
    }
}

/// Nothing is wrong with a tensor that has no expert.
#[test]
fn a_tensor_without_experts_is_an_empty_one() {
    let from = mxfp4_desc(SLIM, 0);
    let (to, bytes, stats) = transcode(&from, &[]).unwrap();
    assert_eq!((to.bytes, to.stride_bytes, bytes.len(), stats), (0, Layout::new(SLIM).record_bytes, 0, PackStats::default()));
    let t = S2Tensor::open(&to, &bytes).unwrap();
    assert_eq!((t.experts(), t.verify()), (0, Ok(PackStats::default())));
    assert_eq!(to_mxfp4(&to, &bytes), Ok((from, vec![], PackStats::default())));
    assert_eq!(S2Tensor::open(&to, &[0]).map(|_| ()), Err(S2Error::Size { got: 1, want: 0 }));
}

#[test]
#[should_panic(expected = "expert 2 of 2")]
fn an_expert_that_the_tensor_does_not_have_is_asked_for_in_vain() {
    let mut rng = Rng::new(9);
    let experts = [mxfp4(&mut rng, SLIM), mxfp4(&mut rng, SLIM)].concat();
    let (d, bytes, _) = transcode(&mxfp4_desc(SLIM, 2), &experts).unwrap();
    let _ = S2Tensor::open(&d, &bytes).unwrap().record(2);
}

/// Nobody has to ask for a check first: bytes that were never a record still have exponents, and a debug build has the
/// same ones as a release build and the reference backend.
#[test]
fn bytes_that_are_no_record_decode_without_a_panic() {
    let mut rng = Rng::new(6);
    let lay = Layout::new(SLIM);
    let mut record = random(&mut rng, lay.record_bytes as usize);
    record[lay.s2_bases as usize..][..3].copy_from_slice(&[253, 254, 255]);
    record[lay.s2_deltas as usize..][..96].fill(0xFF);
    let got = decode_exponents(&lay, &record);
    assert_eq!((got.1[0], got.1[128]), (0, 1), "253 + 3 and 254 + 3");
    assert!(got == SLIM.mxfp4_s2_exponents(&record));
    // A matrix whose rows have no packed form is read from its plane: no region can say anything about it. (The reference
    // does not look at the number of blocks, and need not: only a damaged record says that such a row is packed.)
    for (n_mid, k_lat) in [(64, 32), (64, 800), (4064, 768), (4096, 768), (4096, 800), (4128, 736), (WIDE.n_mid, WIDE.k_lat)] {
        let g = ExpertGeom { n_mid, k_lat };
        let lay = Layout::new(g);
        let record = random(&mut rng, lay.record_bytes as usize);
        let ((e1, e2), (s1, s2)) = (decode_exponents(&lay, &record), planes(g, &record));
        let reference = || g.mxfp4_s2_exponents(&record);
        assert!(e1 == if k_lat <= 768 { reference().0 } else { s1 }, "W1 of {g:?}");
        assert!(e2 == if n_mid == 4096 { reference().1 } else { s2 }, "W2 of {g:?}");
    }
}

/// The padding is not needed to decode a record, and the rest of it is, to the last byte.
#[test]
fn a_record_decodes_up_to_the_end_of_its_region_and_not_a_byte_shorter() {
    let mut rng = Rng::new(10);
    let (lay, record) = packed(SLIM, &mxfp4(&mut rng, SLIM));
    let end = lay.s2_end as usize;
    assert!(end < record.len() && decode_exponents(&lay, &record[..end]) == decode_exponents(&lay, &record));
    let why = catch_unwind(|| decode_exponents(&lay, &record[..end - 1])).unwrap_err();
    assert_eq!(*why.downcast::<String>().unwrap(), format!("{} bytes are no MXFP4_S2 record of [4096, 64], which has {}", end - 1, record.len()));
}

#[test]
#[should_panic(expected = "278528 bytes are no MXFP4_S2 record of [4096, 64], which has 315392")]
fn decoding_an_mxfp4_record_as_format_22_says_what_is_missing() {
    let lay = Layout::new(SLIM);
    expert_decode(&lay, &vec![0; lay.mxfp4_bytes as usize]);
}

/// Every code at every exponent, from near rows and from far ones of both matrices, against the product in FP64: the
/// smallest are subnormal and exact, −0 keeps its sign, what FP32 cannot hold is infinite, and 255 is no number.
#[test]
fn every_code_at_every_exponent_is_the_product_it_stands_for() {
    const VALUES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    // By matrix, then far or near, then exponent and code.
    let mut seen = [[[false; 4096]; 2]; 2];
    let [mut subnormal, mut negative_zero, mut infinite, mut nan] = [0; 4];
    for outlier in [false, true] {
        let e1 = |r: usize, b: usize| if b == 0 { r / 16 } else { (r / 16 + r % 16).saturating_sub(8).min(255) } as u8;
        let e2 = |r: usize, b: usize| if outlier && b == 127 { (4 * r) as u8 ^ 0x80 } else { (4 * r + b % 4) as u8 };
        // Column c has code c % 16.
        let codes = (0..4096 * 64 / 2).map(|i| 2 * i % 16).map(|c| (c | ((c + 1) << 4)) as u8);
        let mut src: Vec<u8> = codes.clone().collect();
        src.extend((0..4096 * 2).map(|i| e1(i / 2, i % 2)));
        src.extend(codes);
        src.extend((0..64 * 128).map(|i| e2(i / 128, i % 128)));
        let (lay, record) = packed(SLIM, &src);
        verify_record(&lay, &record).unwrap();
        let (w1, w2) = expert_decode(&lay, &record);
        for (m, w, blocks, e) in [(0, w1, 2, &e1 as &dyn Fn(usize, usize) -> u8), (1, w2, 128, &e2)] {
            for (r, row) in w.chunks(32 * blocks).enumerate() {
                let exponents: Vec<u8> = (0..blocks).map(|b| e(r, b)).collect();
                let far = exponents.iter().max().unwrap() - exponents.iter().min().unwrap() > 3;
                for (c, &got) in row.iter().enumerate() {
                    let (e, code) = (exponents[c / 32] as usize, c % 16);
                    let sign = if code >= 8 { -1.0 } else { 1.0 };
                    let scale = if e == 255 { f64::NAN } else { f64::from_bits((1023 - 127 + e as u64) << 52) };
                    let want = (sign * VALUES[code % 8] * scale) as f32;
                    assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "2^({e} − 127) × code {code}: {got:e}, not {want:e}");
                    subnormal += got.is_subnormal() as usize;
                    negative_zero += (got.to_bits() == 1 << 31) as usize;
                    infinite += got.is_infinite() as usize;
                    nan += got.is_nan() as usize;
                    seen[m][far as usize][16 * e + code] = true;
                }
            }
        }
    }
    assert!(seen.iter().flatten().flatten().all(|&s| s));
    assert!([subnormal, negative_zero, infinite, nan].iter().all(|&n| n > 0));
}

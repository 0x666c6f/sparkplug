//! MXFP4-S2 against MXFP4: bit-identical weights, a KL divergence of exactly 0, and a `.splug`
//! round trip through the reader's checks (ADR-013 gate G-MX1).
use sparkplug_core::layouts::{mxfp4_expert_decode, ExpertGeom};
use sparkplug_core::numerics::clamped_relu2_f32;
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole, WeightStore};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_format::checksum::crc32c;
use sparkplug_format::fixture::Rng;
use sparkplug_format::image::{desc, ImageBuilder};
use sparkplug_format::tables::SectionKind;
use sparkplug_format::{FormatError, MemStore};
use sparkplug_mxfp4s2::record::{decode_exponents, encode_record, s2_region};
use sparkplug_mxfp4s2::scales::W1_FALLBACK;
use sparkplug_mxfp4s2::*;

const REAL: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };

/// Exponents of one row: mostly a span of ≤ 3 around 2⁰ (127), with a share of wide rows (span up
/// to 9), and, when `nan` is set, a few rows holding the E8M0 NaN (255).
fn exponent_row(rng: &mut Rng, blocks: usize, wide_share: f32, nan: bool) -> Vec<u8> {
    let base = 118 + (rng.next_u64() % 10) as u8;
    let span = if rng.uniform() < wide_share { 4 + (rng.next_u64() % 6) as u8 } else { (rng.next_u64() % 4) as u8 };
    let mut row: Vec<u8> = (0..blocks).map(|_| base + (rng.next_u64() % (span as u64 + 1)) as u8).collect();
    if nan && rng.uniform() < 0.01 {
        row[(rng.next_u64() as usize) % blocks] = 255;
    }
    row
}

/// One synthetic `MXFP4` record: random codes (all 16 E2M1 values) and the exponents above.
fn mxfp4_record(rng: &mut Rng, g: ExpertGeom, wide_share: f32, nan: bool) -> Vec<u8> {
    let (n, k) = (g.n_mid, g.k_lat);
    let mut rec = Vec::new();
    let codes = |rng: &mut Rng, len: usize| (0..len).map(|_| rng.next_u64() as u8).collect::<Vec<u8>>();
    rec.extend(codes(rng, n * k / 2));
    for _ in 0..n {
        rec.extend(exponent_row(rng, k / 32, wide_share, nan));
    }
    rec.extend(codes(rng, k * n / 2));
    for _ in 0..k {
        rec.extend(exponent_row(rng, n / 32, wide_share, nan));
    }
    assert_eq!(rec.len() as u64, g.mxfp4_sub_offsets().1);
    rec
}

/// The bits of every weight, and the same ones for every NaN: which of them a product is, Rust leaves open.
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| if x.is_nan() { f32::NAN.to_bits() } else { x.to_bits() }).collect()
}

#[test]
fn decoding_through_the_s2_region_is_bit_identical_including_fallbacks_and_nan() {
    let mut rng = Rng::new(0x5_2025);
    for (g, wide) in [(REAL, 0.02f32), (ExpertGeom { n_mid: 4096, k_lat: 64 }, 0.3), (ExpertGeom { n_mid: 64, k_lat: 32 }, 0.0)] {
        let lay = Layout::new(g);
        let src = mxfp4_record(&mut rng, g, wide, true);
        let mut rec = Vec::new();
        let st = encode_record(&lay, &src, &mut rec).unwrap();
        assert_eq!(rec.len() as u64, lay.record_bytes);
        assert_eq!(&rec[..src.len()], &src[..], "the MXFP4 planes are kept unchanged");
        assert_eq!(verify_record(&lay, &rec).unwrap(), st);
        let (a1, a2) = mxfp4_expert_decode(&src, g);
        let (b1, b2) = expert_decode(&lay, &rec);
        assert_eq!(bits(&a1), bits(&b1), "W1 of {g:?}");
        assert_eq!(bits(&a2), bits(&b2), "W2 of {g:?}");
        // The exponent planes themselves, byte for byte.
        let so = lay.sub_offsets.map(|v| v as usize);
        let (e1, e2) = decode_exponents(&lay, &rec);
        assert_eq!(&e1[..], &src[so[1]..so[2]]);
        assert_eq!(&e2[..], &src[so[3]..]);
        // The reference backend's K08 has a decoder of its own.
        assert!(g.mxfp4_s2_exponents(&rec) == (e1, e2), "{g:?}");
        let (c1, c2) = g.mxfp4_s2_expert_decode(&rec);
        assert!((bits(&c1), bits(&c2)) == (bits(&b1), bits(&b2)), "{g:?}");
        if g.n_mid == 64 {
            // W2 rows of 2 blocks cannot use the lane layout: every one falls back, still exact.
            assert_eq!(st.w2_fallback, st.w2_rows);
        } else {
            assert!(st.w1_fallback > 0 && st.w1_fallback < st.w1_rows, "{st:?}");
        }
    }
}

/// What the statistics say a kernel reads of the scales, against the bytes that decoding does read: those of the planes
/// that change an exponent when they change.
#[test]
fn the_statistics_count_the_scales_that_decoding_reads() {
    let mut rng = Rng::new(13);
    for (g, wide) in [(REAL, 0.1), (REAL, 0.0), (REAL, 1.0), (ExpertGeom { n_mid: 4096, k_lat: 800 }, 0.3), (ExpertGeom { n_mid: 64, k_lat: 32 }, 0.5)] {
        let lay = Layout::new(g);
        let mut rec = Vec::new();
        let st = encode_record(&lay, &mxfp4_record(&mut rng, g, wide, false), &mut rec).unwrap();
        let before = decode_exponents(&lay, &rec);
        for (from, to) in [(lay.sub_offsets[1], lay.sub_offsets[2]), (lay.sub_offsets[3], lay.mxfp4_bytes)] {
            rec[from as usize..to as usize].iter_mut().for_each(|e| *e = !*e);
        }
        let after = decode_exponents(&lay, &rec);
        let read = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count() as u64;
        let (region, planes) = (lay.scale_bytes().1, read(&before.0, &after.0) + read(&before.1, &after.1));
        assert_eq!(st.streamed_scale_bytes_per_expert(&lay, 1), (region + planes) as f64, "{g:?}, {wide}: {st:?}");
        // Of three such records the mean is the same, and so is the share of packed rows.
        let mut three = st;
        (0..2).for_each(|_| three.add(st));
        assert_eq!((three.w1_rows, three.w2_rows), (3 * g.n_mid as u64, 3 * g.k_lat as u64));
        assert_eq!(three.streamed_scale_bytes_per_expert(&lay, 3), (region + planes) as f64);
        assert_eq!(three.packed_fraction(), st.packed_fraction());
        if g == REAL && wide == 0.0 {
            assert_eq!((planes, st.packed_fraction()), (0, 1.0));
            assert_eq!(lay.streamed_bytes(), 2 * (4096 * 768 / 2) + region);
        }
    }
    // Every row far: a kernel reads all there is. No row at all: none is packed.
    let (lay, all) = (Layout::new(REAL), PackStats { w1_rows: 4096, w1_fallback: 4096, w2_rows: 768, w2_fallback: 768 });
    let (orig, region) = lay.scale_bytes();
    assert_eq!((all.packed_fraction(), all.streamed_scale_bytes_per_expert(&lay, 1)), (0.0, (orig + region) as f64));
    let none = PackStats::default();
    assert_eq!((none.packed_fraction(), none.streamed_scale_bytes_per_expert(&lay, 0)), (0.0, region as f64));
}

/// A record goes behind what the buffer has, and one that is refused leaves the buffer as it was.
#[test]
fn records_are_appended() {
    let g = ExpertGeom { n_mid: 4096, k_lat: 64 };
    let (mut rng, lay) = (Rng::new(17), Layout::new(g));
    let src: Vec<Vec<u8>> = (0..2).map(|_| mxfp4_record(&mut rng, g, 0.2, true)).collect();
    let mut out = b"abc".to_vec();
    for src in &src {
        encode_record(&lay, src, &mut out).unwrap();
        let before = out.clone();
        assert!(encode_record(&lay, &src[1..], &mut out).is_err() && out == before);
    }
    let one = |src: &[u8]| [src, &s2_region(&lay, src).unwrap().0, &vec![0; (lay.record_bytes - lay.s2_end) as usize]].concat();
    assert!(out == [&b"abc"[..], &one(&src[0]), &one(&src[1])].concat());
}

#[test]
fn the_kl_divergence_of_an_expert_forward_is_exactly_zero() {
    // A routed expert as K08 computes it (clamped ReLU², ×0.25, ×4 · route weight), into a 64-way
    // softmax; MXFP4 and MXFP4-S2 weights give the same logits bit for bit, so KL is 0.0 exactly.
    let mut rng = Rng::new(7);
    let lay = Layout::new(REAL);
    let src = mxfp4_record(&mut rng, REAL, 0.05, false);
    let mut rec = Vec::new();
    encode_record(&lay, &src, &mut rec).unwrap();
    let x: Vec<f32> = (0..REAL.k_lat).map(|_| rng.normal() * 0.05).collect();
    let proj: Vec<f32> = (0..64 * REAL.k_lat).map(|_| rng.normal()).collect();
    let forward = |w1: &[f32], w2: &[f32]| -> Vec<f64> {
        let (n, k) = (REAL.n_mid, REAL.k_lat);
        let h: Vec<f32> = (0..n).map(|i| clamped_relu2_f32(w1[i * k..(i + 1) * k].iter().zip(&x).map(|(a, b)| a * b).sum(), 16.0) * 0.25).collect();
        let y: Vec<f32> = (0..k).map(|j| w2[j * n..(j + 1) * n].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>() * 0.37 * 4.0).collect();
        let logits: Vec<f64> = (0..64).map(|v| proj[v * k..(v + 1) * k].iter().zip(&y).map(|(a, b)| a * b).sum::<f32>() as f64).collect();
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = logits.iter().map(|l| (l - mx).exp()).sum();
        logits.iter().map(|l| (l - mx).exp() / z).collect()
    };
    let (a1, a2) = mxfp4_expert_decode(&src, REAL);
    let (b1, b2) = expert_decode(&lay, &rec);
    let (p, q) = (forward(&a1, &a2), forward(&b1, &b2));
    assert!(p.iter().all(|v| v.is_finite()) && (p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    let kl: f64 = p.iter().zip(&q).map(|(a, b)| if *a > 0.0 { a * (a / b).ln() } else { 0.0 }).sum();
    assert_eq!(kl, 0.0);
    assert_eq!(p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), q.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn a_corrupted_s2_region_or_padding_is_caught() {
    let mut rng = Rng::new(11);
    let g = ExpertGeom { n_mid: 4096, k_lat: 64 };
    let lay = Layout::new(g);
    let src = mxfp4_record(&mut rng, g, 0.1, false);
    let mut rec = Vec::new();
    encode_record(&lay, &src, &mut rec).unwrap();
    for at in [lay.s1_words, lay.s2_bases + 3, lay.s2_deltas + 31, lay.s2_end] {
        let mut bad = rec.clone();
        bad[at as usize] ^= 0x04;
        assert!(verify_record(&lay, &bad).is_err(), "flip at {at}");
    }
    // An exponent changed in an original plane no longer matches its packed row either.
    let mut bad = rec.clone();
    bad[lay.sub_offsets[1] as usize] ^= 1;
    assert!(matches!(verify_record(&lay, &bad), Err(FormatError::Checksum(_))));
    assert!(verify_record(&lay, &rec[1..]).is_err());
    // Fallback words are exactly 1 << 56 and fallback rows' delta bytes are zero.
    let (s2, _) = s2_region(&lay, &src).unwrap();
    let words: Vec<u64> = s2[..8 * g.n_mid].chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(words.iter().all(|&w| w >> 56 == 0 || w == W1_FALLBACK));
    let (bases, deltas) = s2[8 * g.n_mid..].split_at(g.k_lat);
    for (r, &b) in bases.iter().enumerate() {
        if b == 0xFF {
            assert!(deltas[r * 32..(r + 1) * 32].iter().all(|&d| d == 0));
        }
    }
}

fn mxfp4_artifact(tensors: &[(u16, ExpertGeom, Vec<Vec<u8>>)]) -> Vec<u8> {
    let mut b = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::MXFP4);
    for (layer, g, recs) in tensors {
        let sec = b.section(SectionKind::Experts, *layer as u32, 0).unwrap();
        let (so, stride) = g.mxfp4_sub_offsets();
        let bytes: Vec<u8> = recs.concat();
        let mut d = desc(
            &format!("blk.{layer}.moe.experts"),
            TensorRole::MoeExperts as u16,
            *layer,
            TensorFormat::Mxfp4 as u16,
            &[recs.len() as u32, g.n_mid as u32, g.k_lat as u32],
            bytes.len() as u64,
        );
        d.stride_bytes = stride;
        d.sub_offsets = so;
        d.group = 32;
        d.flags = 1;
        b.tensor(sec, d, bytes).unwrap();
    }
    b.build().unwrap()
}

#[test]
fn an_mxfp4_artifact_transcodes_to_mxfp4_s2_and_back_byte_for_byte() {
    let mut rng = Rng::new(3);
    let small = ExpertGeom { n_mid: 4096, k_lat: 64 };
    let src = vec![
        (3u16, REAL, (0..2).map(|_| mxfp4_record(&mut rng, REAL, 0.01, true)).collect::<Vec<_>>()),
        (40u16, small, (0..3).map(|_| mxfp4_record(&mut rng, small, 0.2, false)).collect::<Vec<_>>()),
    ];
    let a = MemStore::from_bytes(&mxfp4_artifact(&src)).unwrap();

    let mut b = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::MXFP4);
    let mut total = PackStats::default();
    for (layer, _, _) in &src {
        let v = a.tensor(TensorRole::MoeExperts, Some(*layer)).unwrap();
        let (d, bytes, st) = transcode(v.desc, v.host).unwrap();
        total.add(st);
        let sec = b.section(SectionKind::Experts, *layer as u32, 0).unwrap();
        b.tensor(sec, d, bytes).unwrap();
    }
    assert!(total.packed_fraction() > 0.8 && total.packed_fraction() < 1.0, "{total:?}");
    let s2 = MemStore::from_bytes(&b.build().unwrap()).unwrap();
    for (layer, g, recs) in &src {
        let v = s2.tensor(TensorRole::MoeExperts, Some(*layer)).unwrap();
        assert_eq!(v.desc.format(), Some(TensorFormat::Mxfp4S2));
        assert_eq!(v.desc.flags, 1, "LOSSLESS_FROM_SOURCE survives: the checkpoint bytes are inside");
        let lay = validate_desc(v.desc).unwrap();
        assert_eq!(lay.geom, *g);
        for (e, rec) in v.host.chunks(lay.record_bytes as usize).enumerate() {
            verify_record(&lay, rec).unwrap();
            let (a1, a2) = mxfp4_expert_decode(&recs[e], *g);
            let (b1, b2) = expert_decode(&lay, rec);
            assert!(bits(&a1) == bits(&b1) && bits(&a2) == bits(&b2), "layer {layer} expert {e}");
        }
        let (d0, back, _) = to_mxfp4(v.desc, v.host).unwrap();
        let orig = a.tensor(TensorRole::MoeExperts, Some(*layer)).unwrap();
        assert_eq!(back, orig.host, "the MXFP4 tensor comes back unchanged");
        assert_eq!((d0.format, d0.stride_bytes, d0.bytes, d0.sub_offsets, d0.aux), (19, orig.desc.stride_bytes, orig.desc.bytes, orig.desc.sub_offsets, 0));
    }
}

/// What the new descriptor does not take over is what the format says, and the checksum of bytes that are no more.
#[test]
fn a_descriptor_keeps_what_the_format_does_not_say() {
    let g = ExpertGeom { n_mid: 4096, k_lat: 64 };
    let (lay, src) = (Layout::new(g), mxfp4_record(&mut Rng::new(19), g, 0.2, false));
    let mut from = desc("blk.7.moe.experts", TensorRole::MoeExperts as u16, 7, TensorFormat::Mxfp4 as u16, &[1, 4096, 64], lay.mxfp4_bytes);
    (from.stride_bytes, from.sub_offsets, from.group) = (lay.mxfp4_bytes, lay.sub_offsets, 32);
    (from.flags, from.offset, from.section_index, from.crc32c) = (1, 5 * 4096, 2, crc32c(&src));
    let (to, bytes, _) = transcode(&from, &src).unwrap();
    let size = lay.record_bytes;
    assert_eq!(to, TensorDesc { format: FORMAT_ID, stride_bytes: size, bytes: size, aux: lay.s1_words, crc32c: 0, ..from.clone() });
    let (back, same, _) = to_mxfp4(&TensorDesc { crc32c: crc32c(&bytes), ..to }, &bytes).unwrap();
    assert!(back == TensorDesc { crc32c: 0, ..from } && same == src, "{back:?}");
}

#[test]
fn descriptors_that_do_not_match_the_layout_are_rejected() {
    let g = ExpertGeom { n_mid: 4096, k_lat: 64 };
    let lay = Layout::new(g);
    let mut d = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, FORMAT_ID, &[2, 4096, 64], 2 * lay.record_bytes);
    d.stride_bytes = lay.record_bytes;
    d.sub_offsets = lay.sub_offsets;
    d.aux = lay.s1_words;
    d.group = 32;
    assert_eq!(validate_desc(&d).unwrap(), lay);
    let mutations: [fn(&mut sparkplug_core::weights::TensorDesc); 6] =
        [|d| d.aux += 128, |d| d.stride_bytes -= 4096, |d| d.bytes += 1, |d| d.sub_offsets[3] = 0, |d| d.format = 19, |d| d.rank = 2];
    for m in mutations {
        let mut x = d.clone();
        m(&mut x);
        assert!(validate_desc(&x).is_err(), "{x:?}");
    }
    // transcode refuses what is not MXFP4 or not whole records.
    let mut m = d.clone();
    m.format = TensorFormat::Mxfp4 as u16;
    m.stride_bytes = lay.mxfp4_bytes;
    m.bytes = 2 * lay.mxfp4_bytes;
    assert!(transcode(&m, &vec![0u8; 2 * lay.mxfp4_bytes as usize - 1]).is_err());
    assert!(transcode(&d, &[]).is_err());
}

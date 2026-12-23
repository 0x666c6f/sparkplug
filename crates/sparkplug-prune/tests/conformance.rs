//! Conformance: everything this crate re-implements is held against the crate it mirrors.
//!
//! `sparkplug-prune` depends on neither the format crate nor the engine — it is an offline tool
//! that must build and run on its own — so it carries its own copy of the numerics, of the
//! record layouts, of the routed-expert formula and of the router's pruning. These tests are what
//! keeps the copies honest: the numerics against `sparkplug_core::numerics`, the layouts and
//! decoders against `sparkplug_core::layouts` and `sparkplug_format::formats`, the reference
//! evaluator against the K06 CPU reference, the pruning of routes against that of K05, and the two
//! container readers against what the format crate writes.
use std::os::unix::fs::FileExt;

use sparkplug_core::backend::{Backend, KernelCall, SpkRouterArgs, SpkWeight, SPK_ROWS_ALL};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::layouts::{self as el, ExpertGeom};
use sparkplug_core::numerics as en;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::{RecipeId, TensorDesc, TensorFormat, TensorRole};
use sparkplug_format::fixture as ffx;
use sparkplug_format::formats::int4 as fint4;
use sparkplug_format::header as fh;
use sparkplug_format::Artifact;

use sparkplug_prune::codec::{decode, decode_record, Int4Dense, Mat};
use sparkplug_prune::eval::{DenseExpert, FfnSpec, Route};
use sparkplug_prune::fixture::{input, ExpertFixture, Planted, Rng};
use sparkplug_prune::mask::{self, Criterion, PackFooter, PackHeader, PackView};
use sparkplug_prune::numerics as pn;
use sparkplug_prune::payload::{self, FfnGeom, PayloadKind, RecordLayout};
use sparkplug_prune::pipeline::{repack_to, verify_parity, MaskSource, ParityOptions, RepackOptions};
use sparkplug_prune::policy::Policy;
use sparkplug_prune::routes::{kept_routes, Thresholds};
use sparkplug_prune::safetensors::SafetensorsSource;
use sparkplug_prune::source::{ExpertSource, Parts};
use sparkplug_prune::splug::{self, SplugSource};

const W25: PayloadKind = PayloadKind::W25Q2;
const MX: PayloadKind = PayloadKind::Mxfp4;

/// Bit equality, every NaN equal to every other NaN.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn all_same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(*x, *y))
}

/// Floats that exercise every rounding branch, then random bit patterns.
fn probes(n: usize, seed: u64) -> Vec<f32> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        1.5,
        65504.0,
        65519.99,
        65520.0,
        -65520.0,
        1e-8,
        -1e-8,
        5.960_464_5e-8,
        2.980_232_2e-8,
        2.980_232_4e-8,
        6.103_515_6e-5,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        16.0,
        -16.0,
        1e30,
        -1e30,
    ];
    let mut rng = Rng::new(seed);
    v.extend((0..n).map(|_| f32::from_bits(rng.next_u64() as u32)));
    v.extend((0..n).map(|_| rng.normal() * 8.0));
    v
}

#[test]
fn numerics_are_the_engines_bit_for_bit() {
    for h in 0..=u16::MAX {
        assert!(same(pn::f16_to_f32(h), en::f16_to_f32(h)), "f16_to_f32({h:#06x})");
        assert!(same(pn::bf16_to_f32(h), en::bf16_to_f32(h)), "bf16_to_f32({h:#06x})");
    }
    let f16_nan = |h: u16| h & 0x7C00 == 0x7C00 && h & 0x03FF != 0;
    let bf16_nan = |h: u16| h & 0x7F80 == 0x7F80 && h & 0x007F != 0;
    for x in probes(200_000, 1) {
        let (a, b) = (pn::f32_to_f16(x), en::f32_to_f16(x));
        assert!(a == b || (f16_nan(a) && f16_nan(b)), "f32_to_f16({x:e}): {a:#06x} vs {b:#06x}");
        let (a, b) = (pn::f32_to_bf16(x), en::f32_to_bf16(x));
        assert!(a == b || (bf16_nan(a) && bf16_nan(b)), "f32_to_bf16({x:e}): {a:#06x} vs {b:#06x}");
        assert!(same(pn::round_f16(x), en::round_f16(x)), "round_f16({x:e})");
        assert!(same(pn::silu(x), en::silu(x)), "silu({x:e})");
        for clamp in [16.0f32, 1.0, 4.0] {
            assert!(same(pn::clamped_relu2(x, clamp), en::clamped_relu2_f32(x, clamp)), "clamped_relu2({x:e}, {clamp})");
        }
    }
    for c in 0..=u8::MAX {
        assert!(same(pn::e8m0_to_f32(c), en::e8m0_to_f32(c)), "e8m0({c})");
        assert!(same(pn::e2m1_to_f32(c), en::e2m1_to_f32(c)), "e2m1({c})");
    }
    assert_eq!(pn::W25_CODEBOOK, el::W25_CODEBOOK);
    assert_eq!(pn::W25_SIGN_MASK, el::W25_SIGN_MASK);
    for i in 0..64 {
        assert_eq!(pn::w25_pos(i), el::w25_pos(i));
    }
    for l in 0..32 {
        for e in 0..8 {
            assert_eq!((pn::frag_row(l, e), pn::frag_col(l, e)), (el::frag_row(l, e), el::frag_col(l, e)), "lane {l}, element {e}");
        }
    }
    let mut rng = Rng::new(2);
    for mask in [pn::W25_SIGN_MASK, 0, u64::MAX, 0x0123_4567_89AB_CDEF] {
        let x: Vec<f32> = (0..256).map(|_| rng.normal()).collect();
        let (mut a, mut b) = (x.clone(), x);
        pn::wht64_rotate(&mut a, mask);
        en::wht64_rotate(&mut b, mask);
        assert!(all_same(&a, &b), "wht64 with sign mask {mask:#x}");
    }
}

#[test]
fn alignments_strides_and_ids_are_the_formats() {
    assert_eq!(payload::ALIGN_TILE as u64, fh::ALIGN_TILE);
    assert_eq!(payload::ALIGN_TENSOR as u64, fh::ALIGN_TENSOR);
    assert_eq!(payload::ALIGN_SECTION as u64, fh::ALIGN_SECTION);
    assert_eq!(payload::ALIGN_TILE as u64, el::ALIGN_TILE);
    for k in (32..=4096).step_by(32) {
        assert_eq!(payload::int4_stride(k) as u64, el::int4_stride(k as u64), "INT4 stride of {k} columns");
    }
    for (x, a) in [(0u64, 128u64), (1, 128), (128, 128), (129, 4096), (5000, 2 << 20)] {
        assert_eq!(payload::up(x as usize, a as usize) as u64, el::up(x, a));
    }
    // Payload kinds are `.splug` TensorFormat values wherever `.splug` 1.0 defines the format.
    for (kind, format) in [
        (PayloadKind::RawBf16, TensorFormat::RawBf16),
        (PayloadKind::RawF32, TensorFormat::RawF32),
        (PayloadKind::Int4G32T16, TensorFormat::Int4G32T16),
        (W25, TensorFormat::W25Q2),
        (MX, TensorFormat::Mxfp4),
    ] {
        assert_eq!(kind as u32, format as u16 as u32, "{kind}");
        assert_eq!(kind.splug_format(), Some(format as u16));
    }
    assert!(TensorFormat::from_u16(PayloadKind::RawF16 as u32 as u16).is_none(), "FP16 experts use an id .splug 1.0 does not define");
    assert_eq!(PayloadKind::RawF16.splug_format(), None);
    assert_eq!(splug::ROLE_MOE_EXPERTS, TensorRole::MoeExperts as u16);
    assert_eq!(splug::MAGIC, fh::MAGIC);
    assert_eq!(mask::CHECKSUM_KIND, fh::CHECKSUM_CRC32C | fh::CHECKSUM_BLAKE3);
    assert_eq!((mask::HEADER_BYTES as u32, mask::FOOTER_BYTES, mask::ENDIAN_TAG), (fh::HEADER_BYTES, fh::FOOTER_BYTES, fh::ENDIAN_TAG));
}

#[test]
fn the_pack_header_and_footer_put_common_fields_where_splug_puts_them() {
    let f = fh::FileHeader {
        version_major: 1,
        version_minor: 0,
        file_bytes: 0x0000_1234_5678_9000,
        flags: 3,
        arch_id: 0,
        recipe_id: 0,
        section_table_offset: 4096,
        section_count: 29,
        tensor_table_offset: 8192,
        tensor_count: 14_848,
        string_table_offset: 0,
        string_table_bytes: 0,
        payload_offset: 6 << 20,
        index_used_bytes: 0,
        align_tile: 128,
        align_tensor: 4096,
        align_section: 2 << 20,
        checksum_kind: 3,
        index_blake3: [0x11; 32],
        payload_blake3: [0x22; 32],
        uuid: [0x33; 16],
        created_unix_s: 0,
        footer_offset: 0x0000_1234_5678_8000,
        header_crc32c: 0,
    }
    .encode();
    let p = PackHeader {
        version_major: 1,
        version_minor: 0,
        file_bytes: 0x0000_1234_5678_9000,
        flags: 3,
        criterion: Criterion::ExactZero,
        epsilon: 0.0,
        layer_table_offset: 4096,
        layer_count: 29,
        expert_table_offset: 8192,
        expert_count: 14_848,
        planes_offset: 0,
        index_end: 0,
        records_offset: 6 << 20,
        records_end: 0,
        align_tile: 128,
        align_tensor: 4096,
        align_section: 2 << 20,
        checksum_kind: 3,
        index_blake3: [0x11; 32],
        records_blake3: [0x22; 32],
        source_id: [0x33; 16],
        total_units: 0,
        footer_offset: 0x0000_1234_5678_8000,
        live_units: 0,
        layer_table_crc32c: 0,
        expert_table_crc32c: 0,
        align_record: 128,
        header_crc32c: 0,
    }
    .encode();
    // version, header size, endian tag, file size, flags; table offset and count twice; the
    // payload offset; alignments and checksum kind; both hashes and the id; the footer offset.
    for range in [8..40, 48..60, 64..76, 96..104, 112..208, 216..224] {
        assert_eq!(p[range.clone()], f[range.clone()], "bytes {range:?}");
    }
    assert_eq!((&p[0..8], &f[0..8]), (&mask::MAGIC[..], &fh::MAGIC[..]));
    let crc = |b: &[u8]| u32::from_le_bytes(b[252..256].try_into().unwrap());
    assert_eq!((crc(&p), crc(&f)), (crc32c::crc32c(&p[..252]), crc32c::crc32c(&f[..252])), "both seal [0, 252) at 252");

    let ff = fh::FileFooter { file_bytes: 77 << 12, header_crc32c: 0xCAFE_F00D, payload_blake3: [0x44; 32] }.encode();
    let pf = PackFooter { file_bytes: 77 << 12, header_crc32c: 0xCAFE_F00D, records_blake3: [0x44; 32] }.encode();
    assert_eq!((&pf[8..20], &pf[24..64]), (&ff[8..20], &ff[24..64]));
    assert_eq!((&pf[0..8], &ff[0..8]), (&mask::MAGIC_END[..], &fh::MAGIC_END[..]));
    let crc = |b: &[u8]| u32::from_le_bytes(b[20..24].try_into().unwrap());
    assert_eq!((crc(&pf), crc(&ff)), (crc32c::crc32c(&pf[..20]), crc32c::crc32c(&ff[..20])));
}

#[test]
fn w25_and_mxfp4_records_are_the_engines_records() {
    for (hidden, latent) in [(128usize, 64usize), (256, 128), (4096, 768)] {
        let (g, geom) = (ExpertGeom { n_mid: hidden, k_lat: latent }, FfnGeom::new(hidden, latent, latent));
        for (kind, (so, size)) in [(W25, g.w25_sub_offsets()), (MX, g.mxfp4_sub_offsets())] {
            let l = RecordLayout::dense(kind, geom).unwrap();
            let planes = [l.up.codes.offset, l.up.scales.unwrap().offset, l.down.codes.offset, l.down.scales.unwrap().offset];
            assert_eq!(planes.map(|p| p as u64), so, "{kind} [{hidden}, {latent}]");
            assert_eq!(l.bytes as u64, size, "{kind} [{hidden}, {latent}]");
        }
    }
    assert_eq!(RecordLayout::dense(W25, FfnGeom::NEMOCHONK_EXPERT).unwrap().bytes, 1_769_472);
    assert_eq!(RecordLayout::dense(MX, FfnGeom::NEMOCHONK_EXPERT).unwrap().bytes, 3_342_336);

    // Decoded weights, on random records and on records with planted zeros.
    let (g, geom) = (ExpertGeom { n_mid: 256, k_lat: 64 }, FfnGeom::new(256, 64, 64));
    for (seed, planted) in [(3u64, Planted::none()), (4, Planted::mixed())] {
        for kind in [W25, MX] {
            let fx = ExpertFixture::generate(kind, geom, seed, &planted);
            let (w1, w2) = if kind == W25 { el::w25_expert_decode(&fx.record, g) } else { el::mxfp4_expert_decode(&fx.record, g) };
            let mine = decode_record(&fx.record, &fx.layout(), None).unwrap();
            match (&mine.up, &mine.down) {
                (Mat::Flat { w: up, .. }, Mat::Flat { w: down, .. }) => assert!(all_same(up, &w1) && all_same(down, &w2), "{kind}"),
                _ => panic!("{kind} decodes to flat matrices"),
            }
        }
    }
    // Every byte value in the code planes, every scale the formats can hold.
    let mut rng = Rng::new(5);
    for kind in [W25, MX] {
        let l = RecordLayout::dense(kind, geom).unwrap();
        let mut rec: Vec<u8> = (0..l.bytes).map(|_| rng.next_u64() as u8).collect();
        if kind == W25 {
            // Random FP16 scales would mostly be huge; keep them finite and of both signs.
            for m in [l.up, l.down] {
                for o in m.scales.unwrap().range().step_by(2) {
                    rec[o..o + 2].copy_from_slice(&pn::f32_to_f16(rng.normal() * 0.1).to_le_bytes());
                }
            }
        }
        let (w1, w2) = if kind == W25 { el::w25_expert_decode(&rec, g) } else { el::mxfp4_expert_decode(&rec, g) };
        let mine = decode_record(&rec, &l, None).unwrap();
        match (&mine.up, &mine.down) {
            (Mat::Flat { w: up, .. }, Mat::Flat { w: down, .. }) => assert!(all_same(up, &w1) && all_same(down, &w2), "{kind}, random bytes"),
            _ => panic!("{kind} decodes to flat matrices"),
        }
    }
}

#[test]
fn int4_tiles_are_the_format_crates_tiles() {
    let mut rng = Rng::new(6);
    for (n, k) in [(16usize, 32usize), (32, 64), (48, 160), (128, 96)] {
        let w: Vec<f32> = (0..n * k).map(|_| rng.normal() / (k as f32).sqrt()).collect();
        let q = fint4::quantize(&w, n, k);
        let bytes = fint4::pack(&q);
        assert_eq!(bytes.len(), n / 16 * payload::int4_stride(k));

        let mine = Int4Dense::unpack(&bytes, n, k).unwrap();
        assert_eq!((&mine.codes, &mine.zp, &mine.scale), (&q.codes, &q.zp, &q.scale), "unpack [{n}, {k}]");
        assert_eq!(mine.pack(), bytes, "pack [{n}, {k}]");

        let theirs = el::int4_decode(&bytes, n, k);
        let Mat::Grouped { q: mq, scale: ms, .. } = decode(PayloadKind::Int4G32T16, &bytes, None, n, k).unwrap() else {
            panic!("INT4 decodes to a grouped matrix")
        };
        assert!(all_same(&mq, &theirs.q) && all_same(&ms, &theirs.scale), "decode [{n}, {k}]");

        // The grouped dot product is the engine's `matvec`, bit for bit.
        let m = Mat::Grouped { rows: n, cols: k, q: mq, scale: ms };
        let x: Vec<f32> = (0..k).map(|_| rng.normal()).collect();
        let mut y = vec![0.0f32; n];
        theirs.matvec(&x, &mut y);
        let got: Vec<f32> = (0..n).map(|r| m.dot_row(r, &x)).collect();
        assert!(all_same(&got, &y), "matvec [{n}, {k}]");
        let dense = theirs.dense();
        assert!((0..n * k).all(|i| same(m.value(i / k, i % k), dense[i])), "dense values [{n}, {k}]");
        assert!((0..n * k).all(|i| same(m.value(i / k, i % k), q.value(i / k, i % k))), "quantizer values [{n}, {k}]");
    }
}

/// The routed-expert slot of the engine's K06 CPU reference
/// (`sparkplug-core/src/reference/k06.rs`), transcribed with the engine's own decoders and
/// numerics: `h = clamped_relu2(W1·x)·¼`, the WHT64 rotation for W25, FP16 rounding,
/// `y = (W2·h)·w·4`, every dot product an `Iterator::sum`.
fn k06_slot(kind: PayloadKind, record: &[u8], g: ExpertGeom, x: &[f32], w: f32, aux: u64) -> Vec<f32> {
    let (w1, w2) = if kind == W25 { el::w25_expert_decode(record, g) } else { el::mxfp4_expert_decode(record, g) };
    let (nm, kl) = (g.n_mid, g.k_lat);
    let mut h: Vec<f32> = (0..nm).map(|i| en::clamped_relu2_f32(w1[i * kl..(i + 1) * kl].iter().zip(x).map(|(p, q)| p * q).sum(), 16.0) * 0.25).collect();
    if kind == W25 {
        en::wht64_rotate(&mut h, aux);
    }
    let h: Vec<f32> = h.into_iter().map(en::round_f16).collect();
    (0..kl)
        .map(|j| {
            let acc: f32 = w2[j * nm..(j + 1) * nm].iter().zip(&h).map(|(p, q)| p * q).sum();
            acc * w * 4.0
        })
        .collect()
}

#[test]
fn the_reference_evaluator_is_the_engines_k06() {
    let (g, geom) = (ExpertGeom { n_mid: 256, k_lat: 64 }, FfnGeom::new(256, 64, 64));
    let mut rng = Rng::new(7);
    let (mut outputs, mut sign_only) = (0usize, 0usize);
    for kind in [W25, MX] {
        for (seed, planted) in [(10u64, Planted::none()), (11, Planted::mixed()), (12, Planted { dead_blocks: vec![0, 1, 2], ..Planted::default() })] {
            let fx = ExpertFixture::generate(kind, geom, seed, &planted);
            let dense = DenseExpert::new(FfnSpec::routed_expert(kind, geom).unwrap(), &fx.record).unwrap();
            for _ in 0..6 {
                let x = input(&mut rng, 64);
                let w = pn::round_f16(0.05 + 0.4 * rng.uniform());
                let (mine, theirs) = (dense.forward(&x, w).unwrap(), k06_slot(kind, &fx.record, g, &x, w, pn::W25_SIGN_MASK));
                for (a, b) in mine.iter().zip(&theirs) {
                    outputs += 1;
                    // The one licensed difference: the sign of a sum that is exactly zero.
                    assert!(same(*a, *b) || (*a == 0.0 && *b == 0.0), "{kind}: {a:e} vs {b:e}");
                    sign_only += !same(*a, *b) as usize;
                }
            }
        }
    }
    assert!(outputs >= 2 * 3 * 6 * 64);
    assert_eq!(sign_only, 0, "live experts never produce an exactly-zero output on these inputs");
}

/// The routes that K05 hands on for rows of router logits, `top_k` slots a row; a slot whose route
/// it pruned has expert −1. `prune` is `(min_k, cum_mass)`.
fn k05(logits: &[f32], bias: &[f32], top_k: usize, prune: Option<(usize, f32)>) -> Vec<(i32, f32)> {
    let (experts, rows) = (bias.len(), logits.len() / bias.len());
    let mut be = ReferenceBackend::new();
    let m = be.mem_mut();
    let [d_logits, d_bias, d_ids, d_weights] = [logits.len(), experts, rows * top_k, rows * top_k].map(|n| m.alloc(4 * n as u64));
    m.put_f32(d_logits, logits).unwrap();
    m.put_f32(d_bias, bias).unwrap();
    let (min_k, cum_mass) = prune.unwrap_or_default();
    let args = SpkRouterArgs {
        gate: SpkWeight { n: experts as u32, ..SpkWeight::default() },
        bias: d_bias,
        logits_in: d_logits,
        ids: d_ids,
        weights: d_weights,
        routed_scale: 3.16,
        cum_mass,
        top_k: top_k as u32,
        min_k: min_k as u32,
        prune: prune.is_some() as u32,
        rows: rows as u32,
        row_sel: SPK_ROWS_ALL,
        ..SpkRouterArgs::default()
    };
    be.launch(&KernelCall::RouterTopk(&args)).unwrap();
    be.mem().i32s(d_ids, rows * top_k).unwrap().into_iter().zip(be.mem().f32s(d_weights, rows * top_k).unwrap()).collect()
}

#[test]
fn the_routes_that_stay_are_those_of_k05() {
    let (rows, experts, top_k) = (40, 48, 10);
    let mut rng = Rng::new(0x105);
    // In steps of ⅛ some experts of a row have the same logit, and the bias makes the order in
    // which they are chosen another than that of their weights.
    let logits: Vec<f32> = (0..rows * experts).map(|_| (rng.normal() * 8.0).round() / 8.0).collect();
    let bias: Vec<f32> = (0..experts).map(|_| 0.1 * rng.normal()).collect();
    // What a trace has of these rows: every chosen expert, and σ of its logit.
    let unpruned = k05(&logits, &bias, top_k, None);
    let trace: Vec<Vec<Route>> = unpruned
        .chunks_exact(top_k)
        .zip(logits.chunks_exact(experts))
        .map(|(row, logits)| row.iter().map(|&(e, _)| (e as usize, en::sigmoid(logits[e as usize]))).collect())
        .collect();
    let falling = |row: &[Route]| row.windows(2).all(|w| w[0].1 >= w[1].1);
    let has_a_tie = |row: &[Route]| (1..top_k).any(|i| row[..i].iter().any(|r| r.1 == row[i].1));
    assert!(trace.iter().filter(|row| !falling(row)).count() > rows / 2 && trace.iter().filter(|row| has_a_tie(row)).count() > rows / 2);

    let kept_by_k05 = |min_k: usize, cum_mass: f32| -> Vec<Vec<(i32, u32)>> {
        let slots = k05(&logits, &bias, top_k, Some((min_k, cum_mass)));
        slots.chunks_exact(top_k).map(|row| row.iter().filter(|r| r.0 >= 0).map(|r| (r.0, r.1.to_bits())).collect()).collect()
    };
    let same_as_k05 = |min_k: usize, cum_mass: f32| {
        let t = Thresholds::new(min_k, cum_mass).unwrap();
        for (i, (row, theirs)) in trace.iter().zip(kept_by_k05(min_k, cum_mass)).enumerate() {
            let mine: Vec<(i32, u32)> = kept_routes(row, t, 3.16).iter().map(|r| (r.0 as i32, r.1.to_bits())).collect();
            assert_eq!(mine, theirs, "row {i} at {t:?}: {row:?}");
        }
    };
    for min_k in [1, 2, 4, 6, 9, 10, 12] {
        for cum_mass in [1e-6, 0.1, 0.35, 0.6, 0.75, 0.85, 0.9, 0.97, 0.999_999_9, 1.0] {
            same_as_k05(min_k, cum_mass);
        }
    }

    // Thresholds that are, to the last bit, the share of the weight before a route. K05 drops that
    // route, and keeps it at the next float: so these tell its FP32 sums from any other.
    let mut told_apart = 0;
    for (i, row) in trace.iter().enumerate() {
        let total: f32 = row.iter().map(|r| r.1).sum();
        let mut weights: Vec<f32> = row.iter().map(|r| r.1).collect();
        weights.sort_by(|a, b| b.total_cmp(a));
        let mut before = 0.0f32;
        for (rank, w) in weights.iter().enumerate() {
            let (share, next) = (before / total, f32::from_bits((before / total).to_bits() + 1));
            if rank > 0 {
                same_as_k05(1, share);
                same_as_k05(1, next);
                assert_eq!((kept_by_k05(1, share)[i].len(), kept_by_k05(1, next)[i].len()), (rank, rank + 1), "row {i}, route {rank}");
                told_apart += 1;
            }
            before += w;
        }
    }
    assert_eq!(told_apart, rows * (top_k - 1));

    // The weights that K05 hands on where it does not prune are as good for a trace as the sigmoids:
    // only a threshold within their rounding could tell one from the other.
    for t in [Thresholds::DEFAULT, Thresholds::new(4, 0.8123).unwrap(), Thresholds::new(1, 0.6789).unwrap()] {
        for (row, normalised) in trace.iter().zip(unpruned.chunks_exact(top_k)) {
            let normalised: Vec<Route> = normalised.iter().map(|&(e, w)| (e as usize, w)).collect();
            let ids = |row: &[Route]| kept_routes(row, t, 3.16).iter().map(|r| r.0).collect::<Vec<_>>();
            assert_eq!(ids(&normalised), ids(row), "{t:?}");
        }
    }
}

#[test]
fn the_default_thresholds_and_what_is_lossy_are_the_engines() {
    let engine = RouterConfig::default();
    let default = Thresholds::DEFAULT;
    assert_eq!((default.min_k() as u32, default.cum_mass()), (engine.min_k, engine.cum_mass));
    let mut lossy = 0;
    for min_k in 1..=10u32 {
        for cum_mass in [0.5, 0.8999, 0.9, 0.9001, 1.0] {
            let engine = RouterConfig { min_k, cum_mass, ..RouterConfig::default() }.is_lossy();
            assert_eq!(Thresholds::new(min_k as usize, cum_mass).unwrap().is_lossy(), engine, "{min_k} and {cum_mass}");
            lossy += engine as usize;
        }
    }
    assert_eq!(lossy, 5 * 5 + 5 * 2, "every setting below 6 routes, and of the others those below 0.90");
}

#[test]
fn the_canonical_sum_differs_from_iterator_sum_only_in_the_sign_of_an_exact_zero() {
    // An MXFP4 expert whose every down_proj weight is the nibble 0x8, "−0": every term of every
    // output is −0. `Iterator::sum` starts at −0.0 and returns −0.0; the canonical accumulation
    // starts at +0.0 and returns +0.0. The values are equal; the sign bit is not.
    let (g, geom) = (ExpertGeom { n_mid: 64, k_lat: 32 }, FfnGeom::new(64, 32, 32));
    let mut fx = ExpertFixture::generate(MX, geom, 13, &Planted::none());
    let l = fx.layout();
    fx.record[l.down.codes.range()].fill(0x88);
    let x = input(&mut Rng::new(14), 32);
    let mine = DenseExpert::new(FfnSpec::routed_expert(MX, geom).unwrap(), &fx.record).unwrap().forward(&x, 0.25).unwrap();
    let theirs = k06_slot(MX, &fx.record, g, &x, 0.25, 0);
    assert!(mine.iter().all(|v| v.to_bits() == 0.0f32.to_bits()), "canonical: +0");
    assert!(theirs.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()), "Iterator::sum: −0");

    // Why the canonical order starts at +0.0. Three hidden units feed one output with the terms
    // (−0, +0, −0); the middle unit is dead and is dropped. From a −0.0 start the sum is +0
    // with the dead unit and −0 without it: dropping an exactly-zero term changed a bit. From
    // +0.0 both are +0.
    let (with, without) = ([-0.0f32, 0.0, -0.0], [-0.0f32, -0.0]);
    let from = |start: f32, terms: &[f32]| terms.iter().fold(start, |a, t| a + t).to_bits();
    assert_eq!(without.iter().sum::<f32>().to_bits(), (-0.0f32).to_bits(), "Iterator::sum starts at −0.0");
    assert_eq!(with.iter().sum::<f32>().to_bits(), from(-0.0, &with));
    assert_ne!(from(-0.0, &with), from(-0.0, &without));
    assert_eq!(from(0.0, &with), from(0.0, &without));
    assert_eq!(from(0.0, &with), 0.0f32.to_bits());
}

fn expert_tensors(a: &Artifact) -> Vec<&TensorDesc> {
    let mut v: Vec<&TensorDesc> = a.tensors.iter().filter(|t| t.role == TensorRole::MoeExperts as u16).collect();
    v.sort_by_key(|t| t.layer);
    v
}

/// Reads every expert of `source` and checks it against the bytes of the artifact file.
fn assert_reads_the_artifact(source: &dyn ExpertSource, descs: &[&TensorDesc], file: &std::fs::File) {
    assert_eq!(source.layers().len(), descs.len());
    for (li, (layer, d)) in source.layers().iter().zip(descs).enumerate() {
        assert_eq!((layer.layer_id, layer.kind as u32, layer.n_experts), (d.layer as u32, d.format as u32, d.shape[0]), "{}", d.name);
        assert_eq!(layer.geom, FfnGeom::new(d.shape[1] as usize, d.shape[2] as usize, d.shape[2] as usize));
        assert_eq!(layer.layout().unwrap().bytes as u64, d.stride_bytes);
        let mut want = vec![0u8; d.stride_bytes as usize];
        let (mut all, mut down) = (Vec::new(), Vec::new());
        for e in 0..layer.n_experts {
            file.read_exact_at(&mut want, d.offset + e as u64 * d.stride_bytes).unwrap();
            source.read(li, e, Parts::All, &mut all).unwrap();
            assert_eq!(all, want, "{} expert {e}", d.name);
            source.read(li, e, Parts::Down, &mut down).unwrap();
            let from = d.sub_offsets[2] as usize;
            assert_eq!(down[from..], want[from..], "{} expert {e}: down_proj", d.name);
            assert!(down[..from].iter().all(|&b| b == 0), "a down-only read leaves the up_proj planes zero");
        }
        assert!(source.read(li, layer.n_experts, Parts::All, &mut all).is_err());
    }
}

#[test]
fn the_splug_reader_reads_what_the_format_crate_writes() {
    let dir = tempfile::tempdir().unwrap();
    for recipe in [RecipeId::MXFP4, RecipeId::W25_INT4_MXFP8] {
        let (_, report) = ffx::build_artifact(dir.path(), 21, recipe).unwrap();
        let (artifact, file) = Artifact::open(&report.output).unwrap();
        let descs = expert_tensors(&artifact);
        assert_eq!(descs.len(), 2, "the MoE of block 1 and the drafter block");
        let source = SplugSource::open(&report.output).unwrap();
        assert!(source.skipped().is_empty());
        assert_eq!(source.source_id(), artifact.header.uuid);
        assert_reads_the_artifact(&source, &descs, &file);
        let kinds: Vec<PayloadKind> = source.layers().iter().map(|l| l.kind).collect();
        let names: Vec<&str> = source.layers().iter().map(|l| l.name.as_str()).collect();
        assert_eq!(names, descs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>());
        if recipe == RecipeId::MXFP4 {
            assert_eq!(kinds, [MX, MX]);
        } else {
            assert_eq!(kinds, [W25, MX], "W25 routed experts, an MXFP4 drafter");
            assert_eq!((source.layers()[0].aux, source.layers()[1].aux), (pn::W25_SIGN_MASK, 0));
        }
        assert_eq!(source.layers()[0].geom, FfnGeom::new(ffx::EXPERT_HIDDEN, ffx::EXPERT_LATENT, ffx::EXPERT_LATENT));
        assert_eq!(source.layers()[0].n_experts as usize, ffx::EXPERTS);
        // `open` recognises the container by its magic.
        assert_eq!(sparkplug_prune::source::open(&report.output).unwrap().layers(), source.layers());
    }
}

#[test]
fn the_splug_reader_refuses_what_the_format_crate_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = ffx::build_artifact(dir.path(), 24, RecipeId::W25_INT4_MXFP8).unwrap();
    let path = &report.output;
    let (artifact, _) = Artifact::open(path).unwrap();
    let h = &artifact.header;
    // A single bit anywhere in the header, in the footer or in the index. Of the index: every field of
    // the expert tensors, and places all over.
    let mut rng = Rng::new(25);
    let mut places: Vec<u64> = (0..fh::HEADER_BYTES as u64).chain(h.footer_offset..h.footer_offset + 56).collect();
    let experts = artifact.tensors.iter().enumerate().filter(|(_, t)| t.role == TensorRole::MoeExperts as u16);
    places.extend(experts.flat_map(|(i, _)| (0..32).map(move |k| h.tensor_table_offset + 128 * i as u64 + 4 * k)));
    places.extend((0..32).map(|_| 4096 + rng.below((h.payload_offset - 4096) as usize) as u64));
    let file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    for at in places {
        let (mut byte, bit) = ([0u8], 1u8 << rng.below(8));
        file.read_exact_at(&mut byte, at).unwrap();
        file.write_all_at(&[byte[0] ^ bit], at).unwrap();
        assert!(Artifact::open(path).is_err(), "the format crate, bit {bit:#04x} of byte {at}");
        assert!(SplugSource::open(path).is_err(), "bit {bit:#04x} of byte {at}");
        file.write_all_at(&byte, at).unwrap();
    }
    assert!(Artifact::open(path).is_ok() && SplugSource::open(path).is_ok());

    // What a converter with a bug writes: every checksum is right, and an expert tensor is not. Where the
    // format crate refuses the artifact, this reader leaves the tensor out and says so.
    type Bug = fn(&mut TensorDesc);
    let name = expert_tensors(&artifact)[0].name.clone();
    let bugs: [(&str, Bug); 4] = [
        ("an expert that is not listed", |t| t.shape[0] -= 1),
        ("one that is not there", |t| t.shape[0] += 1),
        ("another stride", |t| t.stride_bytes -= 128),
        ("another sign mask", |t| t.aux ^= 1 << 5),
    ];
    for (bug, change) in bugs {
        let mut other = ffx::Unsealed::read(path).unwrap();
        change(other.tensor(&name));
        let other_path = dir.path().join("other.splug");
        std::fs::write(&other_path, other.seal()).unwrap();
        assert!(Artifact::open(&other_path).is_err(), "the format crate, {bug}");
        let source = SplugSource::open(&other_path).unwrap();
        assert_eq!((source.layers().len(), source.skipped().len()), (1, 1), "{bug}");
        assert_eq!(source.skipped()[0].0, name, "{bug}");
    }
}

#[test]
fn the_safetensors_reader_assembles_the_records_the_converter_stores() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, report) = ffx::build_artifact(dir.path(), 22, RecipeId::MXFP4).unwrap();
    let (artifact, file) = Artifact::open(&report.output).unwrap();
    let descs = expert_tensors(&artifact);
    // The MXFP4 recipe stores the checkpoint's packed experts verbatim, so the records this
    // crate assembles from the checkpoint's four tensors per expert must be the artifact's.
    let ckpt = SafetensorsSource::open(&paths.checkpoint).unwrap();
    assert!(ckpt.skipped().is_empty());
    assert_reads_the_artifact(&ckpt, &descs, &file);
    let ids: Vec<(String, u32)> = ckpt.layers().iter().map(|l| (l.name.clone(), l.layer_id)).collect();
    assert_eq!(ids, [("layers.2".to_string(), 1), ("mtp_layers.0".to_string(), 2)], "sublayer 2 of `M-*E` is block 1; the drafter is block 2");
    assert_eq!(ckpt.checkpoint().pattern(), Some(ffx::PATTERN));

    // And the two sources are the same experts to everything downstream.
    let splug = SplugSource::open(&report.output).unwrap();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for li in 0..2 {
        for e in 0..ffx::EXPERTS as u32 {
            ckpt.read(li, e, Parts::All, &mut a).unwrap();
            splug.read(li, e, Parts::All, &mut b).unwrap();
            assert_eq!(a, b);
        }
    }
}

/// Makes `units` dead in expert `expert` of an expert tensor of an artifact file, in place:
/// MXFP4 columns become zero nibbles, W25 units take their whole 64-column scale group to zero.
fn plant_dead_units(path: &std::path::Path, d: &TensorDesc, expert: u64, units: &[usize]) {
    let (hidden, latent) = (d.shape[1] as usize, d.shape[2] as usize);
    let mut rec = vec![0u8; d.stride_bytes as usize];
    let file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let at = d.offset + expert * d.stride_bytes;
    file.read_exact_at(&mut rec, at).unwrap();
    let (codes, scales) = (d.sub_offsets[2] as usize, d.sub_offsets[3] as usize);
    for &u in units {
        for row in 0..latent {
            if d.format == TensorFormat::Mxfp4 as u16 {
                let byte = &mut rec[codes + row * (hidden / 2) + u / 2];
                // A zero magnitude of either sign.
                *byte = if u % 2 == 0 { (*byte & 0xF0) | 0x08 } else { *byte & 0x0F };
            } else {
                let o = scales + (row * (hidden / 64) + u / 64) * 2;
                rec[o..o + 2].copy_from_slice(&[0x00, if row % 2 == 0 { 0x80 } else { 0x00 }]);
            }
        }
    }
    file.write_all_at(&rec, at).unwrap();
}

#[test]
fn an_artifact_with_dead_units_is_repacked_and_proved_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    for recipe in [RecipeId::MXFP4, RecipeId::W25_INT4_MXFP8] {
        let (_, report) = ffx::build_artifact(dir.path(), 23, recipe).unwrap();
        let (artifact, _) = Artifact::open(&report.output).unwrap();
        let descs = expert_tensors(&artifact);

        // As converted, the fixture has no dead unit: the pack is all dense records.
        let source = SplugSource::open(&report.output).unwrap();
        let (out, rep) = repack_to(&source, MaskSource::Scan { epsilon: None }, std::io::Cursor::new(Vec::new()), &RepackOptions::default()).unwrap();
        assert_eq!((rep.header.pruned_units(), rep.dense_bytes()), (0, rep.compact_bytes()));
        let blob = out.into_inner();
        let view = PackView::parse(&blob).unwrap();
        view.verify().unwrap();
        assert!(verify_parity(&source, &view, &ParityOptions { per_layer: None, ..ParityOptions::default() }).unwrap().holds());
        drop(source);

        // Plant dead units in the payload. (This reader checks the header and the tables of an
        // artifact, not the payload hash, which the patch invalidates.)
        let routed = descs[0];
        let w25 = routed.format == TensorFormat::W25Q2 as u16;
        let planted: Vec<(u64, Vec<usize>)> = if w25 {
            vec![(2, (0..64).collect()), (5, (64..128).collect())]
        } else {
            vec![(2, vec![5, 6, 40, 41, 43]), (5, (32..71).collect()), (6, (0..128).collect())]
        };
        for (e, units) in &planted {
            plant_dead_units(&report.output, routed, *e, units);
        }
        plant_dead_units(&report.output, descs[1], 1, &(64..96).collect::<Vec<_>>());
        let n_planted: usize = planted.iter().map(|(_, u)| u.len()).sum::<usize>() + 32;

        // Census policy: every dead unit goes, whatever its index costs (at this toy size the
        // default policy leaves a handful of scattered units alone: they save about as much as
        // the 256 B of index a visit would read). The MXFP4 sets are odd-sized on purpose, so
        // that the columns behind them change nibble parity.
        let census = RepackOptions { policy: Policy { census: true, ..Policy::default() }, ..RepackOptions::default() };
        let source = SplugSource::open(&report.output).unwrap();
        let (out, rep) = repack_to(&source, MaskSource::Scan { epsilon: None }, std::io::Cursor::new(Vec::new()), &census).unwrap();
        assert!(rep.header.is_lossless() && rep.header.has_records());
        assert_eq!(rep.header.pruned_units(), n_planted as u64, "{recipe:?}");
        assert!(rep.compact_bytes() < rep.dense_bytes());
        let blob = out.into_inner();
        let view = PackView::parse(&blob).unwrap();
        view.verify().unwrap();
        assert_eq!(view.header().source_id, artifact.header.uuid);
        let parity = verify_parity(&source, &view, &ParityOptions { per_layer: None, inputs: 3, routes: 8, ..ParityOptions::default() }).unwrap();
        assert_eq!(parity.experts, 2 * ffx::EXPERTS as u64);
        assert_eq!(parity.pruned_experts, planted.len() as u64 + 1);
        assert!(
            parity.reference_vs_pruned.is_bit_exact() && parity.masked_vs_pruned.is_bit_exact() && parity.layer_reference_vs_pruned.is_bit_exact(),
            "{}",
            parity.to_markdown()
        );
        assert!(parity.holds());

        // The compact record of a pruned expert evaluates like the engine's K06 on the dense one.
        let g = ExpertGeom { n_mid: ffx::EXPERT_HIDDEN, k_lat: ffx::EXPERT_LATENT };
        let layer = view.layer(0).unwrap();
        let x = input(&mut Rng::new(24), ffx::EXPERT_LATENT);
        let mut dense = Vec::new();
        for (e, _) in &planted {
            source.read(0, *e as u32, Parts::All, &mut dense).unwrap();
            let ex = layer.expert(*e as u32).unwrap();
            assert!(!ex.entry.is_dense());
            let kind = source.layers()[0].kind;
            let spec = FfnSpec::routed_expert(kind, source.layers()[0].geom).unwrap();
            let pruned = sparkplug_prune::eval::PrunedExpert::new(spec, ex.record().unwrap(), &ex.mask_words(), &ex.ait()).unwrap();
            let (mine, theirs) = (pruned.forward(&x, 0.5).unwrap(), k06_slot(kind, &dense, g, &x, 0.5, pn::W25_SIGN_MASK));
            assert!(mine.iter().zip(&theirs).all(|(a, b)| same(*a, *b) || (*a == 0.0 && *b == 0.0)), "{kind} expert {e}");
            if ex.entry.is_empty() {
                assert!(mine.iter().all(|v| v.to_bits() == 0), "an expert with no live unit outputs +0");
            }
        }
    }
}

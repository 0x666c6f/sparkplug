//! MXFP4-S2 on the device (kernels/k08_s2.cu): K08 over experts whose scales are packed leaves the bits
//! that K08 leaves over the plain ones (`h`, `y` and `out`, at every number of rows a step has and in a
//! prefill window), from planes in a buffer of their own, from planes in the place of the W1 scales, and
//! from records of format 22, which have them behind the experts (ADR-013 §4.2);
//! and a tensor with more far rows than a plane has room for is left as it was.
//! tools/p4_p5_proto runs the same kernels on the CPU. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkExpertArgs, SpkWeight};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;
use sparkplug_mxfp4s2::record::encode_record;
use sparkplug_mxfp4s2::Layout;
use std::time::Instant;

const N_MID: usize = 4096;
const K_LAT: usize = 768;
const EXPERTS: usize = 12;
const TOP_K: u32 = 10;
/// Bytes of an S2 plane, and of either scale plane of a record.
const PLANE: usize = 98_304;
/// Far rows of W1 a plane has room for.
const ROOM: u32 = 1_674;

fn hash(i: u64) -> u64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn put(b: &mut CudaBackend, bytes: &[u8]) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, MemClass::Scratch).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn bytes_at(b: &mut CudaBackend, dev: Dev, bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    b.read(dev, &mut v).unwrap();
    v
}

/// The exponents of a row: within 3 of the least, but for `far` rows in a hundred.
fn exponents(row: &mut [u8], seed: u64, far: u64) {
    let least = 116 + (hash(seed) % 6) as u8;
    let span = if hash(seed ^ 0xFA5) % 100 < far { 4 + hash(seed ^ 0x51) % 5 } else { hash(seed ^ 0x52) % 4 };
    for (g, e) in row.iter_mut().enumerate() {
        *e = least + (hash(seed ^ (g as u64 + 1) << 40) % (span + 1)) as u8;
    }
    // The span is what was asked for.
    row[0] = least;
    row[1] = least + span as u8;
}

/// `EXPERTS` records with every code pattern; expert `e` has far rows as `far(e)` in a hundred. Also the
/// far rows of W1 and of W2, and the most of W1 in an expert, by the definition: a span over 3.
fn records(far: impl Fn(usize) -> u64) -> (Vec<u8>, [u32; 3]) {
    let (so, record) = ExpertGeom { n_mid: N_MID, k_lat: K_LAT }.mxfp4_sub_offsets();
    let mut r = vec![0u8; EXPERTS * record as usize];
    for (i, chunk) in r.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&hash(i as u64).to_le_bytes());
    }
    let mut count = [0u32; 3];
    for (e, rec) in r.chunks_exact_mut(record as usize).enumerate() {
        for (m, (at, groups)) in [(so[1] as usize, K_LAT / 32), (so[3] as usize, N_MID / 32)].into_iter().enumerate() {
            let mut n = 0;
            for (i, row) in rec[at..at + PLANE].chunks_exact_mut(groups).enumerate() {
                exponents(row, ((e * 2 + m) * 1_000_003 + i) as u64, far(e));
                n += (row.iter().max().unwrap() - row.iter().min().unwrap() > 3) as u32;
            }
            count[m] += n;
            if m == 0 {
                count[2] = count[2].max(n);
            }
        }
    }
    (r, count)
}

fn experts(dev: Dev, copies: usize) -> SpkWeight {
    let (sub_offsets, stride_bytes) = ExpertGeom { n_mid: N_MID, k_lat: K_LAT }.mxfp4_sub_offsets();
    let bytes = (EXPERTS * copies) as u64 * stride_bytes;
    SpkWeight { dev, bytes, format: TensorFormat::Mxfp4 as u32, n: N_MID as u32, k: K_LAT as u32, stride_bytes, sub_offsets, ..Default::default() }
}

/// The records of an `MXFP4` tensor as records of format 22.
fn stored(mxfp4: &[u8]) -> Vec<u8> {
    let lay = Layout::new(ExpertGeom { n_mid: N_MID, k_lat: K_LAT });
    let mut r = vec![];
    for rec in mxfp4.chunks_exact(lay.mxfp4_bytes as usize) {
        encode_record(&lay, rec, &mut r).unwrap();
    }
    r
}

fn stored_experts(dev: Dev, copies: usize) -> SpkWeight {
    let lay = Layout::new(ExpertGeom { n_mid: N_MID, k_lat: K_LAT });
    let w = experts(dev, copies);
    let bytes = w.bytes / w.stride_bytes * lay.record_bytes;
    SpkWeight { bytes, format: TensorFormat::Mxfp4S2 as u32, stride_bytes: lay.record_bytes, aux: lay.s1_words, ..w }
}

/// A `Groups` record over `rows` tokens, its routes (token, expert, slot, weight) by expert.
fn window_groups(b: &mut CudaBackend, n_experts: u32, rows: u32, routes: &[(u32, u32, u32, f32)]) -> Dev {
    let lay = GroupsLayout::new(n_experts, rows, TOP_K);
    let mut rec = vec![0u8; lay.bytes() as usize];
    let mut put_i32 = |off: u64, v: Vec<i32>| {
        for (i, x) in v.iter().enumerate() {
            rec[off as usize + 4 * i..off as usize + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    let mut ordered = routes.to_vec();
    ordered.sort_by_key(|r| (r.1, r.0, r.2));
    let mut named: Vec<u32> = ordered.iter().map(|r| r.1).collect();
    named.dedup();
    put_i32(0, vec![named.len() as i32]);
    put_i32(lay.expert_off(), named.iter().map(|&e| e as i32).collect());
    put_i32(lay.count_off(), named.iter().map(|&e| ordered.iter().filter(|r| r.1 == e).count() as i32).collect());
    put_i32(lay.token_off(), ordered.iter().map(|r| r.0 as i32).collect());
    put_i32(lay.slot_off(), ordered.iter().map(|r| r.2 as i32).collect());
    put_i32(lay.weight_off(), ordered.iter().map(|r| r.3.to_bits() as i32).collect());
    put(b, &rec)
}

/// Every row draws six to ten different experts of the first `pool`, each in a slot of its own.
fn routes(rows: u32, pool: u32, seed: u64) -> Vec<(u32, u32, u32, f32)> {
    let mut all = vec![];
    for t in 0..rows {
        let count = 6 + hash(seed ^ (t as u64) << 20) % 5;
        let (mut own, mut i) = (vec![], seed.wrapping_mul(977) + 1009 * t as u64);
        while (own.len() as u64) < count {
            let e = (hash(i) % pool as u64) as u32;
            i += 1;
            if !own.contains(&e) {
                own.push(e);
            }
        }
        all.extend(own.iter().enumerate().map(|(s, &e)| (t, e, (s as u32 * 3 + t) % TOP_K, 0.05 + 0.03 * s as f32)));
    }
    all
}

/// Input, scratch and output for `rows` tokens; the activations are of sizes 2^-14 … 2^3, so that the
/// order of a sum shows in its bits.
fn call(b: &mut CudaBackend, experts: SpkWeight, rows: u32, routes: &[(u32, u32, u32, f32)]) -> SpkExpertArgs {
    let r = rows as usize;
    let x: Vec<f32> = (0..(r * K_LAT) as u64).map(|i| ((hash(313 + i) % 4001) as f32 / 1000.0 - 2.0) * 0.5f32.powi((hash(77 + i) % 18) as i32 - 2)).collect();
    let nw: Vec<f32> = (0..K_LAT).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let n = (experts.bytes / experts.stride_bytes) as u32;
    let mut room = |bytes: usize| b.alloc(bytes as u64, MemClass::Scratch).unwrap().dev;
    let (h, y, out) = (room(r * TOP_K as usize * N_MID * 2), room(r * TOP_K as usize * K_LAT * 4), room(r * K_LAT * 2));
    SpkExpertArgs {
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
        chunk_rows: rows,
        flags: 0,
        top_k: TOP_K,
    }
}

/// `h`, `y` and `out` as the call leaves them, over scratch that was zero.
fn bits(b: &mut CudaBackend, a: &SpkExpertArgs) -> [Vec<u8>; 3] {
    let r = a.rows as usize;
    let sizes = [(a.h, r * TOP_K as usize * N_MID * 2), (a.y, r * TOP_K as usize * K_LAT * 4), (a.out, r * K_LAT * 2)];
    for (dev, bytes) in sizes {
        b.write(dev, &vec![0u8; bytes]).unwrap();
    }
    b.launch(&KernelCall::Mxfp4Moe(a)).unwrap();
    b.sync().unwrap();
    sizes.map(|(dev, bytes)| bytes_at(b, dev, bytes))
}

#[test]
fn packed_experts_give_the_bits_of_the_plain_ones() {
    let mut b = CudaBackend::new().expect("backend");
    // Experts without a far row, with a few, and with a third of them.
    let (bytes, count) = records(|e| [0, 5, 33][e % 3]);
    let plain = experts(put(&mut b, &bytes), 1);
    let image = b.alloc((EXPERTS * PLANE) as u64, MemClass::Scratch).unwrap().dev;

    // Planes beside the experts: nothing of theirs changes.
    let stats = b.s2_pack(&plain, image, false).unwrap().expect("the backend packs this geometry");
    assert_eq!([stats.w1_far, stats.w2_far, stats.most_w1_far], count, "far rows as the definition has them");
    assert_eq!((stats.experts, stats.changed, stats.usable), (EXPERTS as u32, 0, 1));
    assert!(bytes_at(&mut b, plain.dev, bytes.len()) == bytes, "packing beside the experts leaves them alone");
    let beside = SpkWeight { aux: image, ..plain };

    // Planes in the place of the W1 scales, through another image that is overwritten afterwards.
    let own = experts(put(&mut b, &bytes), 1);
    let spare = put(&mut b, &vec![0x5A; EXPERTS * PLANE]);
    assert_eq!(b.s2_pack(&own, spare, true).unwrap(), Some(stats));
    b.write(spare, &vec![0xA5; EXPERTS * PLANE]).unwrap();
    let in_place = SpkWeight { aux: own.dev + own.sub_offsets[1], ..own };
    let (so, record) = (plain.sub_offsets, plain.stride_bytes as usize);
    let now = bytes_at(&mut b, own.dev, bytes.len());
    for (e, (is, was)) in now.chunks_exact(record).zip(bytes.chunks_exact(record)).enumerate() {
        let planes = so[1] as usize..so[2] as usize;
        assert!(is[..planes.start] == was[..planes.start] && is[planes.end..] == was[planes.end..], "expert {e}: only the W1 scales are replaced");
    }

    // Planes in the records, as an artifact of format 22 has them. A packed row's own exponents are still
    // there; the ones here are wrong, and no kernel may read them.
    let mut records = stored(&bytes);
    let lay = Layout::new(ExpertGeom { n_mid: N_MID, k_lat: K_LAT });
    for rec in records.chunks_exact_mut(lay.record_bytes as usize) {
        for r in 0..N_MID {
            if rec[lay.s1_words as usize + 8 * r + 7] == 0 {
                rec[so[1] as usize + r * (K_LAT / 32)..][..K_LAT / 32].fill(0x5A);
            }
        }
        for r in 0..K_LAT {
            if rec[lay.s2_bases as usize + r] != 0xFF {
                rec[so[3] as usize + r * (N_MID / 32)..][..N_MID / 32].fill(0x5A);
            }
        }
    }
    let in_records = stored_experts(put(&mut b, &records), 1);
    assert_eq!(b.s2_pack(&in_records, image, true).unwrap(), None, "there is nothing left to pack");

    for rows in [1u32, 2, 3, 4, 5, 8, 9, 16, 24, 120] {
        let mut a = call(&mut b, plain, rows, &routes(rows, EXPERTS as u32, rows as u64));
        let want = bits(&mut b, &a);
        assert!(bf16_slice_to_f32(&want[2]).iter().all(|v| v.is_finite()), "the output is degenerate");
        for (what, w) in [("beside", beside), ("in place", in_place), ("in the records", in_records)] {
            a.experts = w;
            let got = bits(&mut b, &a);
            for (name, (g, w)) in ["h", "y", "out"].into_iter().zip(got.iter().zip(&want)) {
                assert!(g == w, "{rows} rows, planes {what}: {name}");
            }
        }
        if rows > 1 {
            let e = b.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { chunk_rows: rows - 1, ..a })).unwrap_err();
            assert!(e.to_string().contains("room"), "{rows} rows, h has slots for one row less: {e}");
        }
    }
}

#[test]
fn experts_with_too_many_far_rows_stay_as_they_were() {
    let mut b = CudaBackend::new().expect("backend");
    let (bytes, count) = records(|e| if e == 7 { 60 } else { 2 });
    assert!(count[2] > ROOM);
    let w = experts(put(&mut b, &bytes), 1);
    let image = b.alloc((EXPERTS * PLANE) as u64, MemClass::Scratch).unwrap().dev;
    let stats = b.s2_pack(&w, image, true).unwrap().unwrap();
    assert_eq!((stats.usable, stats.most_w1_far), (0, count[2]));
    assert!(bytes_at(&mut b, w.dev, bytes.len()) == bytes, "nothing was installed");
}

#[test]
fn only_experts_of_the_kernels_geometry_are_packed() {
    let mut b = CudaBackend::new().expect("backend");
    let image = b.alloc(PLANE as u64, MemClass::Scratch).unwrap().dev;
    let w = experts(image, 1);
    for other in [SpkWeight { format: TensorFormat::W25Q2 as u32, ..w }, SpkWeight { n: 64, k: 64, ..w }] {
        assert_eq!(b.s2_pack(&other, image, true).unwrap(), None);
    }
}

/// Timing aid, not a check (gate G-MX3): K08 by rows of a step, over 516 records (1.7 GB, so that no call
/// finds its experts in a cache), plain, packed and of format 22 in turn. `SPK_TIME_FAR` is the share of
/// far rows, in a hundred (default 5); set it to what the engine reports of the model.
/// `cargo test --release -p sparkplug-cuda --features cuda --test packed_scales -- --ignored --nocapture`
#[test]
#[ignore = "timing aid"]
fn time_packed_scales() {
    const COPIES: usize = 43;
    let far = std::env::var("SPK_TIME_FAR").ok().map_or(5, |v| v.parse::<u64>().unwrap());
    let mut b = CudaBackend::new().expect("backend");
    let (bytes, _) = records(|_| far);
    let mut tensor = |bytes: &[u8]| {
        let dev = b.alloc((COPIES * bytes.len()) as u64, MemClass::Scratch).unwrap().dev;
        for c in 0..COPIES {
            b.write(dev + (c * bytes.len()) as u64, bytes).unwrap();
        }
        dev
    };
    let (plain, own) = (experts(tensor(&bytes), COPIES), experts(tensor(&bytes), COPIES));
    let in_records = stored_experts(tensor(&stored(&bytes)), COPIES);
    let image = b.alloc((COPIES * EXPERTS * PLANE) as u64, MemClass::Scratch).unwrap().dev;
    let t = Instant::now();
    let stats = b.s2_pack(&own, image, true).unwrap().unwrap();
    eprintln!("packed {} experts in {:.1} ms: {stats:?}", stats.experts, t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(stats.usable, 1);
    let packed = SpkWeight { aux: own.dev + own.sub_offsets[1], ..own };
    let n = (COPIES * EXPERTS) as u32;
    for rows in [1u32, 2, 3, 4, 8, 16, 24] {
        let first = call(&mut b, plain, rows, &routes(rows, n, 1));
        let mut named = 0;
        let calls: Vec<SpkExpertArgs> = (0..20u64)
            .map(|j| {
                let r = routes(rows, n, 1 + j);
                let mut e: Vec<u32> = r.iter().map(|r| r.1).collect();
                e.sort_unstable();
                e.dedup();
                named += e.len();
                SpkExpertArgs { groups: window_groups(&mut b, n, rows, &r), ..first }
            })
            .collect();
        let mut times = [vec![], vec![], vec![]];
        for pass in 0..45 {
            let t = Instant::now();
            for a in &calls {
                b.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { experts: [plain, packed, in_records][pass % 3], ..*a })).unwrap();
            }
            b.sync().unwrap();
            times[pass % 3].push(t.elapsed().as_secs_f64() * 1e6 / calls.len() as f64);
        }
        let [p, s, r] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        let mb = named as f64 / calls.len() as f64 * plain.stride_bytes as f64 / 1e6;
        let than_plain = |v: f64| (v / p - 1.0) * 100.0;
        eprintln!(
            "{rows:>2} rows, {mb:>6.1} MB plain: median {p:>7.1} µs a call plain, {s:>7.1} packed ({:+.1}%), {r:>7.1} of format 22 ({:+.1}%)",
            than_plain(s),
            than_plain(r)
        );
    }
}

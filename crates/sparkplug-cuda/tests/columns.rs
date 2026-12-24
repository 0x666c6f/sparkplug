//! W2 of MXFP4 experts by column on the device (kernels/k08_columns.cu): the reordering stores what the
//! definition says, and K08 over reordered experts leaves the bits that it leaves over plain ones (`h`, `y` and
//! `out`), at every number of rows a step has and in passes of a prefill up to 4,096 rows, whether W1 leaves h full of
//! zeros or without one, with a NaN in a row, launched or replayed from a graph.
//!
//! That is also what holds the property of the device the kernel stands on, and which nothing specifies: an MMA
//! of m16n8k16 returns the same bits wherever among its 16 K positions the products stand. The kernel puts the
//! columns of up to eight sums into one MMA, in another place than the kernels by row have them.
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{
    Backend, Dev, KernelCall, MemClass, SpkColumnsStats, SpkExpertArgs, SpkWeight, SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED, SPK_EXPERT_PREFILL,
};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f16_slice_to_f32, f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;

const N_MID: usize = 4096;
const K_LAT: usize = 768;
const EXPERTS: usize = 12;
const TOP_K: u32 = 10;
/// A row's exponents in W2; the outputs of a tile, which share a part of the plane; and the far rows of one that
/// is not crowded (`kCrowded`).
const GROUPS: usize = N_MID / 32;
const TILE: usize = 256;
const LISTED: usize = 24;
/// Bytes of W2 in a record, its codes and its scales.
const CODES: usize = N_MID * K_LAT / 2;
const W2: usize = CODES + K_LAT * GROUPS;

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

fn experts(dev: Dev) -> SpkWeight {
    let (sub_offsets, stride_bytes) = ExpertGeom { n_mid: N_MID, k_lat: K_LAT }.mxfp4_sub_offsets();
    SpkWeight {
        dev,
        bytes: EXPERTS as u64 * stride_bytes,
        format: TensorFormat::Mxfp4 as u32,
        n: N_MID as u32,
        k: K_LAT as u32,
        stride_bytes,
        sub_offsets,
        ..Default::default()
    }
}

/// `EXPERTS` records with every code pattern. In column 0 of W1 every row has the code of −6: what the call's
/// first input is decides how much of h is zero. Of the rows of W2, `far(expert)` in a hundred have exponents that
/// span 4 to 8, the others 0 to 3.
fn records(far: impl Fn(usize) -> u64) -> Vec<u8> {
    let w = experts(0);
    let mut r = vec![0u8; w.bytes as usize];
    for (i, chunk) in r.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&hash(i as u64).to_le_bytes());
    }
    for (e, rec) in r.chunks_exact_mut(w.stride_bytes as usize).enumerate() {
        for row in rec[..w.sub_offsets[1] as usize].chunks_exact_mut(K_LAT / 2) {
            row[0] |= 0x0F;
        }
        rec[w.sub_offsets[1] as usize..w.sub_offsets[2] as usize].iter_mut().for_each(|x| *x = 116 + *x % 4);
        for (i, row) in rec[w.sub_offsets[3] as usize..].chunks_exact_mut(GROUPS).enumerate() {
            let seed = (e * 1_000_003 + i) as u64;
            let least = 112 + (hash(seed) % 6) as u8;
            let span = if hash(seed ^ 0xFA5) % 100 < far(e) { 4 + hash(seed ^ 0x51) % 5 } else { hash(seed ^ 0x52) % 4 };
            for (g, x) in row.iter_mut().enumerate() {
                *x = least + (hash(seed ^ (g as u64 + 1) << 40) % (span + 1)) as u8;
            }
            (row[0], row[1]) = (least, least + span as u8);
        }
    }
    r
}

/// W2 of a record by column, by the definition, its far rows and its crowded tiles.
fn by_column(w2: &[u8]) -> (Vec<u8>, SpkColumnsStats) {
    let mut to = vec![0u8; W2];
    let (codes, exponents) = w2.split_at(CODES);
    for row in 0..K_LAT {
        for col in 0..N_MID {
            let code = codes[row * N_MID / 2 + col / 2] >> (4 * (col % 2)) & 15;
            to[col * K_LAT / 2 + row / 2] |= code << (4 * (row % 2));
        }
    }
    let mut stats = SpkColumnsStats { experts: 1, ..Default::default() };
    for (part, rows) in to[CODES..].chunks_exact_mut(TILE * GROUPS).zip(exponents.chunks_exact(TILE * GROUPS)) {
        let span = |x: &[u8]| (*x.iter().min().unwrap(), x.iter().max().unwrap() - x.iter().min().unwrap());
        let far = rows.chunks_exact(GROUPS).filter(|x| span(x).1 > 3).count();
        stats.far_rows += far as u32;
        if far > LISTED {
            stats.crowded += 1;
            part.copy_from_slice(rows);
            continue;
        }
        // Two bits an exponent by group, a base a row, a far row's place, a line of 255, the list.
        let (bases, places, mark, list) = (GROUPS * TILE / 4, GROUPS * TILE / 4 + TILE, GROUPS * TILE / 4 + 2 * TILE, GROUPS * TILE / 4 + 2 * TILE + GROUPS);
        part[mark..list].fill(255);
        let mut place = 0;
        for (i, x) in rows.chunks_exact(GROUPS).enumerate() {
            let (least, apart) = span(x);
            if apart > 3 {
                (part[bases + i], part[places + i]) = (255, place as u8);
                part[list + place * GROUPS..][..GROUPS].copy_from_slice(x);
                place += 1;
            } else {
                part[bases + i] = least;
                for (g, v) in x.iter().enumerate() {
                    part[g * TILE / 4 + i / 4] |= (v - least) << (2 * (i % 4));
                }
            }
        }
    }
    (to, stats)
}

/// A `Groups` record over `rows` tokens, its routes (token, expert, slot, weight) by expert.
fn window_groups(b: &mut CudaBackend, rows: u32, routes: &[(u32, u32, u32, f32)]) -> Dev {
    let lay = GroupsLayout::new(EXPERTS as u32, rows, TOP_K);
    let mut rec = vec![0u8; lay.bytes() as usize];
    let mut put_u32 = |off: u64, v: Vec<u32>| {
        for (i, x) in v.iter().enumerate() {
            rec[off as usize + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
        }
    };
    let mut ordered = routes.to_vec();
    ordered.sort_by_key(|r| (r.1, r.0, r.2));
    let mut named: Vec<u32> = ordered.iter().map(|r| r.1).collect();
    named.dedup();
    put_u32(0, vec![named.len() as u32]);
    put_u32(lay.count_off(), named.iter().map(|&e| ordered.iter().filter(|r| r.1 == e).count() as u32).collect());
    put_u32(lay.expert_off(), named);
    put_u32(lay.token_off(), ordered.iter().map(|r| r.0).collect());
    put_u32(lay.slot_off(), ordered.iter().map(|r| r.2).collect());
    put_u32(lay.weight_off(), ordered.iter().map(|r| r.3.to_bits()).collect());
    put(b, &rec)
}

/// Every row takes six to ten different experts, each in a slot of its own.
fn routes(rows: u32) -> Vec<(u32, u32, u32, f32)> {
    let mut all = vec![];
    for t in 0..rows {
        let (count, first) = (6 + hash(t as u64) % 5, hash(1000 + t as u64) as u32 % EXPERTS as u32);
        all.extend((0..count as u32).map(|s| (t, (first + 5 * s) % EXPERTS as u32, (s * 3 + t) % TOP_K, 0.05 + 0.03 * s as f32)));
    }
    all
}

/// What W1 leaves in h. The input of column 0, which every row of W1 multiplies by −6, is a bias.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Zeros {
    /// About nine in ten, as in the model.
    Most,
    /// About half.
    Half,
    /// Hardly any: every half group has more columns than a pack has places for eight of them.
    Few,
    All,
}

/// Input, scratch and output for `rows` tokens. The other activations are of sizes 2^-14 … 2^3, so that the order
/// of a sum shows in its bits.
fn call(b: &mut CudaBackend, experts: SpkWeight, rows: u32, zeros: Zeros) -> SpkExpertArgs {
    let r = rows as usize;
    let mut x: Vec<f32> =
        (0..(r * K_LAT) as u64).map(|i| ((hash(313 + i) % 4001) as f32 / 1000.0 - 2.0) * 0.5f32.powi((hash(77 + i) % 18) as i32 - 2)).collect();
    let bias = match zeros {
        Zeros::Most => 36.0,
        Zeros::Half => 0.0,
        Zeros::Few => -120.0,
        Zeros::All => 4000.0,
    };
    x.chunks_exact_mut(K_LAT).for_each(|row| row[0] = bias);
    let nw: Vec<f32> = (0..K_LAT).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let mut room = |bytes: usize| b.alloc(bytes as u64, MemClass::Scratch).unwrap().dev;
    let (h, y, out) = (room(r * TOP_K as usize * N_MID * 2), room(r * TOP_K as usize * K_LAT * 4), room(r * K_LAT * 2));
    SpkExpertArgs {
        experts,
        a: put(b, &f32_to_f16_bytes(&x)),
        groups: window_groups(b, rows, &routes(rows)),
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

/// `h`, `y` and `out` as `run` leaves them, over scratch that was zero.
fn bits(b: &mut CudaBackend, a: &SpkExpertArgs, run: impl FnOnce(&mut CudaBackend)) -> [Vec<u8>; 3] {
    let r = a.rows as usize;
    let sizes = [(a.h, r * TOP_K as usize * N_MID * 2), (a.y, r * TOP_K as usize * K_LAT * 4), (a.out, r * K_LAT * 2)];
    for (dev, bytes) in sizes {
        b.write(dev, &vec![0u8; bytes]).unwrap();
    }
    run(b);
    b.sync().unwrap();
    sizes.map(|(dev, bytes)| bytes_at(b, dev, bytes))
}

fn launch(b: &mut CudaBackend, a: &SpkExpertArgs) -> [Vec<u8>; 3] {
    bits(b, a, |b| b.launch(&KernelCall::Mxfp4Moe(a)).unwrap())
}

/// The experts of `bytes` on the device, reordered through an image with room for `at_once` of them.
fn reordered(b: &mut CudaBackend, bytes: &[u8], at_once: usize) -> (SpkWeight, SpkColumnsStats) {
    let own = experts(put(b, bytes));
    let image = put(b, &vec![0x5A; at_once * W2]);
    let stats = b.w2_columns(&own, image, (at_once * W2) as u64).unwrap().expect("the backend reorders this geometry");
    // Nothing of the image is read later.
    b.write(image, &vec![0xA5; at_once * W2]).unwrap();
    (SpkWeight { aux: stats.aux as u64, ..own }, stats)
}

/// Experts without a far row, and with a few in a tile.
fn few_far(e: usize) -> u64 {
    [0, 4][e % 2]
}

/// The same, and experts in which a third of the rows are far, or all of them: their tiles are crowded.
fn many_far(e: usize) -> u64 {
    [0, 4, 33, 100][e % 4]
}

#[test]
fn w2_is_stored_as_the_definition_has_it() {
    let mut b = CudaBackend::new().expect("backend");
    let record = experts(0).stride_bytes as usize;
    for (far, aux, crowded) in [(few_far as fn(usize) -> u64, SPK_AUX_W2_COLUMNS, 0), (many_far, SPK_AUX_W2_CROWDED, 18)] {
        let bytes = records(far);
        let (mut want, mut stats) = (bytes.clone(), SpkColumnsStats { aux: aux as u32, ..Default::default() });
        for rec in want.chunks_exact_mut(record) {
            let (columns, one) = by_column(&rec[record - W2..]);
            rec[record - W2..].copy_from_slice(&columns);
            (stats.experts, stats.far_rows, stats.crowded) = (stats.experts + 1, stats.far_rows + one.far_rows, stats.crowded + one.crowded);
        }
        assert!(stats.far_rows > 100 && stats.crowded == crowded, "{stats:?}");
        // All experts at once, in batches of five and a rest of two, one by one, and an image larger than the tensor.
        for at_once in [EXPERTS, 5, 1, EXPERTS + 3] {
            let (w, got) = reordered(&mut b, &bytes, at_once);
            assert_eq!(got, stats, "{at_once} at once");
            let is = bytes_at(&mut b, w.dev, bytes.len());
            for (e, (is, want)) in is.chunks_exact(record).zip(want.chunks_exact(record)).enumerate() {
                assert!(is[..record - W2] == want[..record - W2], "{at_once} at once, expert {e}: W1");
                assert!(is[record - W2..][..CODES] == want[record - W2..][..CODES], "{at_once} at once, expert {e}: codes of W2");
                assert!(is[record - W2 + CODES..] == want[record - W2 + CODES..], "{at_once} at once, expert {e}: scales of W2");
            }
        }
    }
}

#[test]
fn w2_by_column_gives_the_bits_of_w2_by_row() {
    let mut b = CudaBackend::new().expect("backend");
    let tensors = [few_far as fn(usize) -> u64, many_far].map(|far| {
        let bytes = records(far);
        (experts(put(&mut b, &bytes)), reordered(&mut b, &bytes, EXPERTS).0)
    });
    assert_eq!(tensors.map(|(_, w)| w.aux), [SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED]);
    for zeros in [Zeros::Most, Zeros::Half, Zeros::Few, Zeros::All] {
        // The rows of a step, those of a longer pass, for which there are two kernels by column (`kPassRows`), and the
        // few of a prefill, which are summed as many are. 4,096 rows are 460 MB to compare: once, with a model's zeros.
        let steps = [1u32, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 32, 33, 128, 600, 700, 1200, 4096].map(|rows| (rows, 0));
        for (rows, flags) in steps.into_iter().chain([1u32, 3, 8, 16, 17, 1200].map(|rows| (rows, SPK_EXPERT_PREFILL))) {
            if rows == 4096 && zeros != Zeros::Most {
                continue;
            }
            let mut a = SpkExpertArgs { flags, ..call(&mut b, tensors[0].0, rows, zeros) };
            for (plain, columns) in tensors {
                a.experts = plain;
                let want = launch(&mut b, &a);
                let routed: Vec<usize> = routes(rows).iter().map(|r| (r.0 * TOP_K + r.2) as usize).collect();
                let h = f16_slice_to_f32(&want[0]);
                let active: usize = routed.iter().map(|s| h[s * N_MID..][..N_MID].iter().filter(|v| **v != 0.0).count()).sum();
                let share = active as f64 / (routed.len() * N_MID) as f64;
                let expected = match zeros {
                    Zeros::Most => 0.02..0.25,
                    Zeros::Half => 0.35..0.65,
                    Zeros::Few => 0.9..1.01,
                    Zeros::All => 0.0..1e-9,
                };
                assert!(expected.contains(&share), "{zeros:?}, {rows} rows: {share} of h is not zero");
                assert!(bf16_slice_to_f32(&want[2]).iter().all(|v| v.is_finite()), "the output is degenerate");
                a.experts = columns;
                let got = launch(&mut b, &a);
                for (name, (g, w)) in ["h", "y", "out"].into_iter().zip(got.iter().zip(&want)) {
                    assert!(g == w, "{zeros:?}, {rows} rows, flags {flags}, experts {}: {name}", columns.aux);
                }
            }
        }
    }
}

/// A row with a NaN has the bits it has by row, and so has every other row. W1's ReLU makes 0 of the NaN, so that this
/// is a row whose h is all zero next to others.
#[test]
fn a_row_with_a_nan_has_its_bits_by_column_too() {
    let mut b = CudaBackend::new().expect("backend");
    let bytes = records(many_far);
    let plain = experts(put(&mut b, &bytes));
    let (columns, _) = reordered(&mut b, &bytes, EXPERTS);
    for rows in [3u32, 12, 24, 900] {
        let mut a = call(&mut b, plain, rows, Zeros::Most);
        b.write(a.a + 2 * (K_LAT as u64 + 7), &f32_to_f16_bytes(&[f32::NAN])).unwrap();
        let want = launch(&mut b, &a);
        let of_row_1 = &want[0][2 * TOP_K as usize * N_MID..][..2 * TOP_K as usize * N_MID];
        assert!(of_row_1.iter().all(|v| *v == 0) && want[0].iter().any(|v| *v != 0), "{rows} rows: the h of row 1");
        a.experts = columns;
        assert!(launch(&mut b, &a) == want, "{rows} rows");
    }
}

/// A pass that the GEMMs do not take, here for its y, has the kernel that leaves out zeros at any number of rows.
#[test]
fn a_pass_with_y_off_a_16_byte_boundary_has_its_bits_too() {
    let mut b = CudaBackend::new().expect("backend");
    let bytes = records(many_far);
    let plain = experts(put(&mut b, &bytes));
    let (columns, _) = reordered(&mut b, &bytes, EXPERTS);
    for rows in [24u32, 700] {
        let mut a = call(&mut b, plain, rows, Zeros::Most);
        a.y = b.alloc(rows as u64 * TOP_K as u64 * K_LAT as u64 * 4 + 16, MemClass::Scratch).unwrap().dev + 8;
        let want = launch(&mut b, &a);
        a.experts = columns;
        assert!(launch(&mut b, &a) == want, "{rows} rows");
        // The queues are as a pass leaves them that has some.
        let after = call(&mut b, columns, rows, Zeros::Half);
        let plain_after = SpkExpertArgs { experts: plain, ..after };
        assert!(launch(&mut b, &after) == launch(&mut b, &plain_after), "{rows} rows, the call behind it");
    }
}

#[test]
fn a_graph_replays_the_same_bits() {
    let mut b = CudaBackend::new().expect("backend");
    let bytes = records(few_far);
    let plain = experts(put(&mut b, &bytes));
    let (columns, _) = reordered(&mut b, &bytes, EXPERTS);
    // A graph of 900 rows has the queue of both stages, one of 24 that of the kernel for fewer rows.
    for rows in [1u32, 3, 16, 24, 900] {
        let mut a = call(&mut b, plain, rows, Zeros::Most);
        let want = launch(&mut b, &a);
        a.experts = columns;
        b.begin_graph().unwrap();
        b.launch(&KernelCall::Mxfp4Moe(&a)).unwrap();
        let g = b.end_graph().unwrap();
        for replay in 0..3 {
            assert!(bits(&mut b, &a, |b| b.run_graph(g).unwrap()) == want, "{rows} rows, replay {replay}");
        }
    }
}

/// A tensor with an exponent that the kernel does not decode stays as it was.
#[test]
fn a_tensor_with_an_exponent_of_0_or_255_is_left_alone() {
    let mut b = CudaBackend::new().expect("backend");
    for exponent in [0, 255] {
        let mut bytes = records(|_| 2);
        *bytes.last_mut().unwrap() = exponent;
        let (w, stats) = reordered(&mut b, &bytes, 3);
        assert_eq!((stats.aux, stats.experts), (0, EXPERTS as u32));
        assert!(bytes_at(&mut b, w.dev, bytes.len()) == bytes, "nothing was written");
    }
}

#[test]
fn what_has_no_columns_is_refused() {
    let mut b = CudaBackend::new().expect("backend");
    let bytes = records(|_| 0);
    let (columns, _) = reordered(&mut b, &bytes, EXPERTS);
    let image = b.alloc(W2 as u64, MemClass::Scratch).unwrap().dev;
    let plain = SpkWeight { aux: 0, ..columns };
    for other in [
        SpkWeight { format: TensorFormat::W25Q2 as u32, ..plain },
        SpkWeight { format: TensorFormat::Mxfp4S2 as u32, ..plain },
        SpkWeight { n: 64, k: 64, ..plain },
    ] {
        assert_eq!(b.w2_columns(&other, image, W2 as u64).unwrap(), None);
    }
    // Reordered already, off a line, and an image without room for an expert.
    for (w, room) in [(columns, W2), (SpkWeight { dev: plain.dev + 64, ..plain }, W2), (plain, W2 - 1)] {
        b.w2_columns(&w, image, room as u64).unwrap_err();
    }
    let a = call(&mut b, columns, 3, Zeros::Most);
    launch(&mut b, &a);
    let e = b.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { experts: SpkWeight { dev: columns.dev + 64, ..columns }, ..a })).unwrap_err();
    assert!(e.to_string().contains("by column"), "{e}");
}

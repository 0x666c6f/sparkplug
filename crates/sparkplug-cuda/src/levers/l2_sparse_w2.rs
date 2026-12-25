//! L2 — the sparse-W2 copy of the drafter's routed experts (ROADMAP.md §5 item 8; KP-08).
//!
//! An MXFP4 expert is `W1 [n_mid, k_lat]` and `W2 [k_lat, n_mid]`. Its mid activations
//! `h = clamped_relu2(W1·a)/4` are mostly zero, and `W2·h` needs only the columns of `W2` whose
//! `h` is not: a column of `W2` is a row of `W2ᵀ`, so a transposed copy lets the kernel stream
//! just those rows. For NemoChonk-Nano that is 1,671,168 B per expert, 855,638,016 B for the
//! drafter's 512 experts — the +855.6 MB of SPEC.md §4.5.
//!
//! # The copy (`SPK_M2_FMT_MXFP4_W2T`)
//!
//! One record per expert, `SpkWeight::stride_bytes` apart, `n = n_mid`, `k = k_lat`:
//!
//! ```text
//! codes  [n_mid, k_lat/2]    E2M1 nibbles of W2ᵀ, row-major; the even column in the low nibble
//! scales [n_mid/32, k_lat]   E8M0; the scale of W2[j, i] is scales[i/32][j]
//! ```
//!
//! It is built at load time from the artifact's MXFP4 records ([`build`]) and is the same
//! numbers as the dense `W2`, so the artifact does not change.
//!
//! # The sum (`spk_m2_mxfp4_w2_sparse`)
//!
//! For each route `(token, slot, weight)` of the `Groups` record, with `h` as K08 stored it:
//!
//! ```text
//! y[j] = (Σ_{i: h[i] ≠ 0, ascending} W2ᵀ[i, j] · h[i]) · weight · 4
//! ```
//!
//! in FP32, one addition per active row in ascending order — the order of the reference K08 over
//! all rows, of which the skipped terms are zeros. The result equals the dense reference's up to
//! the sign of a zero; the slot reduction and latent RMSNorm that follow are K08's.
use sparkplug_core::backend::{Dev, SpkExpertArgs, SpkWeight};
use sparkplug_core::error::BackendError;
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{e2m1_to_f32, e8m0_to_f32};
use sparkplug_core::reference::Mem;

use super::SPK_M2_FMT_MXFP4_W2T;

/// Largest `n_mid` the kernel takes: it keeps the active rows of a route in shared memory.
pub const SPK_M2_W2_MAX_MID: u32 = 4096;

fn invalid<T>(msg: impl Into<String>) -> Result<T, BackendError> {
    Err(BackendError::Invalid(msg.into()))
}

/// Bytes of the codes plane of one record.
pub const fn codes_bytes(g: ExpertGeom) -> u64 {
    (g.n_mid * g.k_lat / 2) as u64
}

/// Bytes of one expert's record (1,671,168 for NemoChonk-Nano).
pub const fn record_bytes(g: ExpertGeom) -> u64 {
    codes_bytes(g) + (g.n_mid / 32 * g.k_lat) as u64
}

/// Whether the geometry has a sparse copy: whole groups of 32 on both sides.
pub const fn supported(g: ExpertGeom) -> bool {
    g.n_mid > 0 && g.k_lat > 0 && g.n_mid % 32 == 0 && g.k_lat % 32 == 0
}

/// The weight descriptor of a copy of `n_experts` records at `dev`.
pub fn weight(dev: Dev, n_experts: u64, g: ExpertGeom) -> SpkWeight {
    SpkWeight {
        dev,
        bytes: n_experts * record_bytes(g),
        format: SPK_M2_FMT_MXFP4_W2T,
        n: g.n_mid as u32,
        k: g.k_lat as u32,
        group: 32,
        stride_bytes: record_bytes(g),
        sub_offsets: [0, codes_bytes(g), 0, 0],
        ..Default::default()
    }
}

/// The sparse record of one expert from its MXFP4 record (`[W1 | S1 | W2 | S2]`).
pub fn build_record(record: &[u8], g: ExpertGeom) -> Vec<u8> {
    assert!(supported(g), "the sparse-W2 copy needs n_mid and k_lat in whole groups of 32");
    let (so, size) = g.mxfp4_sub_offsets();
    assert!(record.len() as u64 >= size, "MXFP4 record shorter than its geometry");
    let (nm, kl) = (g.n_mid, g.k_lat);
    let w2 = &record[so[2] as usize..so[3] as usize];
    let s2 = &record[so[3] as usize..size as usize];
    let mut out = vec![0u8; record_bytes(g) as usize];
    let (codes, scales) = out.split_at_mut(codes_bytes(g) as usize);
    for j in 0..kl {
        let row = &w2[j * nm / 2..(j + 1) * nm / 2];
        let shift = 4 * (j % 2) as u32;
        for (i2, &byte) in row.iter().enumerate() {
            codes[2 * i2 * kl / 2 + j / 2] |= (byte & 0xF) << shift;
            codes[(2 * i2 + 1) * kl / 2 + j / 2] |= (byte >> 4) << shift;
        }
        for gi in 0..nm / 32 {
            scales[gi * kl + j] = s2[j * (nm / 32) + gi];
        }
    }
    out
}

/// The sparse copy of a whole expert tensor (`n_experts` MXFP4 records), built on `threads`
/// threads.
pub fn build(experts: &[u8], g: ExpertGeom, threads: usize) -> Vec<u8> {
    let (_, size) = g.mxfp4_sub_offsets();
    let (src, dst) = (size as usize, record_bytes(g) as usize);
    assert!(experts.len() % src == 0, "the expert tensor is not a whole number of records");
    let n = experts.len() / src;
    let mut out = vec![0u8; n * dst];
    let per = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (chunk, records) in out.chunks_mut(per * dst).zip(experts.chunks(per * src)) {
            scope.spawn(move || {
                for (o, r) in chunk.chunks_mut(dst).zip(records.chunks(src)) {
                    o.copy_from_slice(&build_record(r, g));
                }
            });
        }
    });
    out
}

/// `W2ᵀ[i, j]` of a sparse record.
fn w2t(rec: &[u8], g: ExpertGeom, i: usize, j: usize) -> f32 {
    let byte = rec[i * g.k_lat / 2 + j / 2];
    let nib = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
    e2m1_to_f32(nib) * e8m0_to_f32(rec[codes_bytes(g) as usize + (i / 32) * g.k_lat + j])
}

/// A sparse record as the dense `W2ᵀ [n_mid, k_lat]`.
pub fn decode_record(rec: &[u8], g: ExpertGeom) -> Vec<f32> {
    (0..g.n_mid).flat_map(|i| (0..g.k_lat).map(move |j| (i, j))).map(|(i, j)| w2t(rec, g, i, j)).collect()
}

/// A route of a `Groups` record: `(expert, token, slot, weight)`.
type Route = (usize, usize, usize, f32);

/// The routes of a `Groups` record, grouped by expert in record order.
fn read_routes(m: &Mem, at: u64, n_experts: usize, rows: u32, k: usize) -> Result<Vec<Route>, BackendError> {
    let lay = GroupsLayout::new(n_experts as u32, rows, k as u32);
    let size = m.i32s(at, 1)?[0];
    if size < 0 || size as u32 > lay.limit {
        return invalid("sparse W2: Groups size exceeds its limit");
    }
    let size = size as usize;
    let experts = m.i32s(at + lay.expert_off(), size)?;
    let counts = m.i32s(at + lay.count_off(), size)?;
    if experts.iter().any(|&e| e < 0 || e as usize >= n_experts) || counts.iter().any(|&c| c < 0) {
        return invalid("sparse W2: malformed Groups record");
    }
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    if total > rows as usize * k {
        return invalid("sparse W2: more routes than the window holds");
    }
    let tokens = m.i32s(at + lay.token_off(), total)?;
    let slots = m.i32s(at + lay.slot_off(), total)?;
    let weights = m.f32s(at + lay.weight_off(), total)?;
    let mut out = Vec::with_capacity(total);
    let mut o = 0;
    for (e, c) in experts.iter().zip(&counts) {
        for i in o..o + *c as usize {
            if tokens[i] < 0 || tokens[i] as u32 >= rows || slots[i] < 0 || slots[i] as usize >= k {
                return invalid("sparse W2: route outside the window");
            }
            out.push((*e as usize, tokens[i] as usize, slots[i] as usize, weights[i]));
        }
        o += *c as usize;
    }
    Ok(out)
}

/// `spk_m2_mxfp4_w2_sparse` on the CPU.
///
/// Reads `a.h` (FP16 `[rows·top_k, n_mid]`, as K08 stores it) and the `Groups` record, writes
/// `a.y` (FP32 `[rows·top_k, k_lat]`; zeros for a slot without a route) and, unless bit 0 of
/// `a.flags` is set, the slot reduction with the latent RMSNorm into `a.out` (BF16
/// `[rows, k_lat]`). `a.a` and `a.chunk_rows` are not used.
pub fn sparse_w2(m: &mut Mem, a: &SpkExpertArgs) -> Result<(), BackendError> {
    if a.experts.format != SPK_M2_FMT_MXFP4_W2T {
        return invalid(format!("sparse W2: weight format {:#x} is not the sparse-W2 copy", a.experts.format));
    }
    let g = ExpertGeom { n_mid: a.experts.n as usize, k_lat: a.experts.k as usize };
    if !supported(g) || a.experts.n > SPK_M2_W2_MAX_MID {
        return invalid(format!("sparse W2: unsupported geometry n_mid = {}, k_lat = {}", g.n_mid, g.k_lat));
    }
    let stride = a.experts.stride_bytes;
    if stride != record_bytes(g) || a.experts.bytes == 0 || a.experts.bytes % stride != 0 {
        return invalid("sparse W2: record size does not match the geometry");
    }
    let (rows, k) = (a.rows as usize, a.top_k as usize);
    if rows == 0 || rows > 16 || k == 0 || k > 64 {
        return invalid(format!("sparse W2: {rows} rows × {k} routes (1..=16 rows, 1..=64 routes)"));
    }
    if a.h == 0 || a.y == 0 || a.groups == 0 {
        return invalid("sparse W2: needs the mid activations, the route outputs and the Groups record");
    }
    let reduce = a.flags & 1 == 0;
    if reduce && (a.out == 0 || a.latent_norm_weight == 0) {
        return invalid("sparse W2: the reduction needs an output and the latent norm weight");
    }
    let n_experts = (a.experts.bytes / stride) as usize;
    let (nm, kl) = (g.n_mid, g.k_lat);
    let mut y = vec![0.0f32; rows * k * kl];
    let mut record: Option<(usize, Vec<u8>)> = None;
    for (e, t, s, w) in read_routes(m, a.groups, n_experts, a.rows, k)? {
        if record.as_ref().is_none_or(|(loaded, _)| *loaded != e) {
            record = Some((e, m.read(a.experts.dev + e as u64 * stride, stride as usize)?));
        }
        let rec = &record.as_ref().unwrap().1;
        let h = m.f16(a.h + ((t * k + s) * nm * 2) as u64, nm)?;
        let active: Vec<usize> = (0..nm).filter(|&i| h[i] != 0.0).collect();
        for j in 0..kl {
            let mut acc = 0.0f32;
            for &i in &active {
                acc += w2t(rec, g, i, j) * h[i];
            }
            y[(t * k + s) * kl + j] = acc * w * 4.0;
        }
    }
    m.put_f32(a.y, &y)?;
    if reduce {
        let nw = m.bf16(a.latent_norm_weight, kl)?;
        for t in 0..rows {
            let mut sum = vec![0.0f32; kl];
            for s in 0..k {
                for (j, v) in sum.iter_mut().enumerate() {
                    *v += y[(t * k + s) * kl + j];
                }
            }
            let mut ms = 0.0f32;
            for v in &sum {
                ms += v * v;
            }
            let r = 1.0 / (ms / kl as f32 + a.eps).sqrt();
            let out: Vec<f32> = sum.iter().zip(&nw).map(|(v, g)| v * r * g).collect();
            m.put_bf16(a.out + (t * kl * 2) as u64, &out)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use sparkplug_core::backend::*;
    use sparkplug_core::layouts::mxfp4_expert_decode;
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_core::weights::TensorFormat;
    use sparkplug_format::fixture::Rng;

    use super::*;

    const NANO: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
    const TINY: ExpertGeom = ExpertGeom { n_mid: 128, k_lat: 64 };

    fn random_experts(rng: &mut Rng, n: usize, g: ExpertGeom) -> Vec<u8> {
        let (so, size) = g.mxfp4_sub_offsets();
        let mut out = vec![0u8; n * size as usize];
        for rec in out.chunks_mut(size as usize) {
            for (i, b) in rec.iter_mut().enumerate() {
                let scale = (so[1]..so[2]).contains(&(i as u64)) || i as u64 >= so[3];
                // Scales near 2^-3 … 2^0; codes are any nibble pair.
                *b = if scale { 124 + (rng.next_u64() % 4) as u8 } else { rng.next_u64() as u8 };
            }
        }
        out
    }

    #[test]
    fn documented_sizes() {
        assert_eq!(record_bytes(NANO), 1_671_168);
        assert_eq!(512 * record_bytes(NANO), 855_638_016);
        assert_eq!(record_bytes(NANO), NANO.mxfp4_sub_offsets().1 / 2, "the copy is as large as the W2 half of a record");
        let w = weight(0x1000, 512, NANO);
        assert_eq!((w.bytes, w.format, w.n, w.k, w.stride_bytes, w.sub_offsets[1]), (855_638_016, 0x113, 4096, 768, 1_671_168, 1_572_864));
        assert!(supported(TINY) && !supported(ExpertGeom { n_mid: 100, k_lat: 64 }));
    }

    #[test]
    fn the_copy_is_w2_transposed() {
        let mut rng = Rng::new(5);
        let experts = random_experts(&mut rng, 3, TINY);
        let size = TINY.mxfp4_sub_offsets().1 as usize;
        let copy = build(&experts, TINY, 2);
        assert_eq!(copy.len(), 3 * record_bytes(TINY) as usize);
        for (e, rec) in copy.chunks(record_bytes(TINY) as usize).enumerate() {
            let (_, w2) = mxfp4_expert_decode(&experts[e * size..(e + 1) * size], TINY);
            let w2t = decode_record(rec, TINY);
            for i in 0..TINY.n_mid {
                for j in 0..TINY.k_lat {
                    assert_eq!(w2t[i * TINY.k_lat + j].to_bits(), w2[j * TINY.n_mid + i].to_bits(), "expert {e}, W2[{j}, {i}]");
                }
            }
        }
        // The thread count does not change the bytes.
        assert_eq!(build(&experts, TINY, 1), copy);
        assert_eq!(build(&experts, TINY, 7), copy);
    }

    /// The dense K08 of the reference backend and the sparse call on the `h` it stored.
    #[test]
    fn the_sparse_sum_is_the_dense_reference() {
        let g = TINY;
        let (n_experts, rows, k) = (8usize, 3u32, 4u32);
        let mut rng = Rng::new(17);
        let experts = random_experts(&mut rng, n_experts, g);
        let copy = build(&experts, g, 2);
        let mut be = ReferenceBackend::new();
        let dense_dev = be.alloc(experts.len() as u64, MemClass::Scratch).unwrap().dev;
        be.write(dense_dev, &experts).unwrap();
        let copy_dev = be.alloc(copy.len() as u64, MemClass::Scratch).unwrap().dev;
        be.write(copy_dev, &copy).unwrap();
        let (so, size) = g.mxfp4_sub_offsets();
        let dense = SpkWeight {
            dev: dense_dev,
            bytes: experts.len() as u64,
            format: TensorFormat::Mxfp4 as u32,
            n: 128,
            k: 64,
            stride_bytes: size,
            sub_offsets: so,
            ..Default::default()
        };

        // Routes: experts 5 and 2 share tokens; token 1 has an empty slot; a zero weight is dropped
        // by the router and so never reaches the record.
        let lay = GroupsLayout::new(n_experts as u32, rows, k);
        let groups = be.alloc(lay.bytes(), MemClass::Scratch).unwrap().dev;
        type Group<'a> = (i32, &'a [(i32, i32, f32)]);
        let routes: [Group; 3] = [(2, &[(0, 1, 0.25), (2, 0, 0.5)]), (5, &[(0, 0, 0.75), (1, 3, 1.0), (2, 2, 0.125)]), (7, &[(1, 0, 0.375)])];
        let m = be.mem_mut();
        m.put_i32(groups, &[routes.len() as i32]).unwrap();
        m.put_i32(groups + lay.expert_off(), &routes.iter().map(|r| r.0).collect::<Vec<_>>()).unwrap();
        m.put_i32(groups + lay.count_off(), &routes.iter().map(|r| r.1.len() as i32).collect::<Vec<_>>()).unwrap();
        let flat: Vec<(i32, i32, f32)> = routes.iter().flat_map(|r| r.1.iter().copied()).collect();
        m.put_i32(groups + lay.token_off(), &flat.iter().map(|r| r.0).collect::<Vec<_>>()).unwrap();
        m.put_i32(groups + lay.slot_off(), &flat.iter().map(|r| r.1).collect::<Vec<_>>()).unwrap();
        m.put_f32(groups + lay.weight_off(), &flat.iter().map(|r| r.2).collect::<Vec<_>>()).unwrap();

        let slots = (rows * k) as u64;
        let x = m.alloc(rows as u64 * 64 * 2);
        m.put_f16(x, &(0..rows * 64).map(|_| rng.normal() * 0.4).collect::<Vec<_>>()).unwrap();
        let norm = m.alloc(64 * 2);
        m.put_bf16(norm, &(0..64).map(|_| 1.0 + rng.normal() * 0.1).collect::<Vec<_>>()).unwrap();
        let (h, y_dense, y_sparse) = (m.alloc(slots * 128 * 2), m.alloc(slots * 64 * 4), m.alloc(slots * 64 * 4));
        let (out_dense, out_sparse) = (m.alloc(rows as u64 * 64 * 2), m.alloc(rows as u64 * 64 * 2));
        m.fill(y_sparse, slots * 64 * 4, 0xAB).unwrap();

        let base = SpkExpertArgs { a: x, groups, h, latent_norm_weight: norm, eps: 1e-5, rows, top_k: k, ..Default::default() };
        be.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { experts: dense, y: y_dense, out: out_dense, ..base })).unwrap();
        let m = be.mem_mut();
        let sparse = SpkExpertArgs { experts: weight(copy_dev, n_experts as u64, g), y: y_sparse, out: out_sparse, ..base };
        sparse_w2(m, &sparse).unwrap();

        // The activations are sparse enough for the test to mean something, and not empty.
        let hs = m.f16(h, (slots * 128) as usize).unwrap();
        let active = hs.iter().filter(|v| **v != 0.0).count();
        assert!(active > 100 && active < 6 * 128 - 100, "{active} active mid values over 6 routes");
        // Equal as numbers (a zero may differ in sign), slot by slot; empty slots are zero.
        let (yd, ys) = (m.f32s(y_dense, (slots * 64) as usize).unwrap(), m.f32s(y_sparse, (slots * 64) as usize).unwrap());
        assert!(yd.iter().zip(&ys).all(|(a, b)| a == b));
        assert!(ys.iter().any(|v| *v != 0.0) && ys[2 * 64..3 * 64].iter().all(|v| *v == 0.0));
        assert_eq!(m.read(out_sparse, rows as usize * 64 * 2).unwrap(), m.read(out_dense, rows as usize * 64 * 2).unwrap());

        // Without the reduction only y is written.
        for out in [0, out_sparse] {
            m.fill(y_sparse, slots * 64 * 4, 0xff).unwrap();
            m.fill(out_sparse, rows as u64 * 64 * 2, 0xcd).unwrap();
            sparse_w2(m, &SpkExpertArgs { flags: 1, out, ..sparse }).unwrap();
            assert_eq!(m.f32s(y_sparse, (slots * 64) as usize).unwrap(), yd);
            assert!(m.read(out_sparse, rows as usize * 64 * 2).unwrap().iter().all(|b| *b == 0xcd));
        }
    }

    #[test]
    fn malformed_calls_are_rejected() {
        let mut be = ReferenceBackend::new();
        let m = be.mem_mut();
        let dev = m.alloc(record_bytes(TINY));
        let scratch = m.alloc(4096);
        m.put_i32(scratch, &[0]).unwrap();
        let ok = SpkExpertArgs { experts: weight(dev, 1, TINY), groups: scratch, h: scratch, y: scratch, flags: 1, rows: 1, top_k: 2, ..Default::default() };
        sparse_w2(m, &ok).unwrap();
        let dense_format = SpkWeight { format: TensorFormat::Mxfp4 as u32, ..ok.experts };
        for (bad, why) in [
            (SpkExpertArgs { experts: dense_format, ..ok }, "the dense record"),
            (SpkExpertArgs { experts: SpkWeight { stride_bytes: 1, ..ok.experts }, ..ok }, "a wrong stride"),
            (SpkExpertArgs { experts: SpkWeight { n: 8192, ..ok.experts }, ..ok }, "n_mid over the kernel's limit"),
            (SpkExpertArgs { h: 0, ..ok }, "no activations"),
            (SpkExpertArgs { y: 0, ..ok }, "no route outputs"),
            (SpkExpertArgs { rows: 17, ..ok }, "too many rows"),
            (SpkExpertArgs { flags: 0, ..ok }, "a reduction without an output"),
        ] {
            assert!(matches!(sparse_w2(m, &bad), Err(BackendError::Invalid(_))), "{why}");
        }
    }
}

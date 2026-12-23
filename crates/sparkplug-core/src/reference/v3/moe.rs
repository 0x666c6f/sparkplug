//! K18 `route` and `experts`: a MoE at the model's width whose routes are weighed by the softmax over
//! the chosen ones, next to a gated shared expert.
use std::collections::BTreeMap;

use super::super::common::{invalid, Matrix};
use super::{elem, nvfp4, Memory};
use crate::backend_v3::{SpkExpertsV3Args, SpkRouteV3Args};
use crate::error::BackendError;
use crate::layouts::ExpertGeom;
use crate::numerics::{sigmoid, silu};

pub fn route(m: &mut dyn Memory, a: &SpkRouteV3Args) -> Result<(), BackendError> {
    let (e, w, top_k) = (elem(a.elem)?, m.matrix(&a.gate)?, a.top_k as usize);
    if top_k == 0 || top_k >= w.n() {
        return invalid(format!("{top_k} routes to {} experts and a shared one", w.n().saturating_sub(1)));
    }
    for r in 0..a.rows as usize {
        let mut z = e.matvec(&w, &m.row(a.x, r, w.k(), e)?);
        let shared = sigmoid(z.pop().expect("the shared expert's row"));
        let mut best: Vec<usize> = (0..z.len()).collect();
        best.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then(a.cmp(&b)));
        best.truncate(top_k);
        let mut weights = e.softmax(&best.iter().map(|&i| z[i]).collect::<Vec<_>>());
        weights.push(shared);
        m.put_u32s(a.ids + (r * top_k * 4) as u64, &best.iter().map(|&i| i as u32).collect::<Vec<_>>())?;
        m.put_f32s(a.weights + (r * (top_k + 1) * 4) as u64, &weights)?;
    }
    Ok(())
}

pub fn experts(m: &mut dyn Memory, a: &SpkExpertsV3Args) -> Result<(), BackendError> {
    let (e, top_k, rows) = (elem(a.elem)?, a.top_k as usize, a.rows as usize);
    let (hidden, d, stride) = (a.experts.n as usize, a.experts.k as usize, a.experts.stride_bytes);
    let geom = ExpertGeom { n_mid: hidden, k_lat: d };
    let fits = |record: u64| record > 0 && stride >= record && a.experts.bytes % stride == 0;
    let Some((record, decode)) = nvfp4::record(a.experts.format, geom).filter(|r| fits(r.0)) else {
        return invalid(format!("experts [{hidden}, {d}] of format {} in records of {stride} bytes", a.experts.format));
    };
    // An expert is decoded once, for all the routes to it.
    let ids = m.u32s(a.ids, rows * top_k)?;
    let mut routes: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (route, &id) in ids.iter().enumerate() {
        if id as u64 >= a.experts.bytes / stride {
            return invalid(format!("a route to expert {id} of {}", a.experts.bytes / stride));
        }
        routes.entry(id).or_default().push(route);
    }
    let mut said = vec![vec![]; ids.len()];
    for (id, routes) in routes {
        let (w1, w2) = decode(geom, &m.bytes(a.experts.dev + id as u64 * stride, record as usize)?);
        let (w1, w2) = (Matrix::Dense { n: 2 * hidden, k: d, w: w1 }, Matrix::Dense { n: d, k: hidden, w: w2 });
        for route in routes {
            let y = e.matvec(&w1, &m.row(a.x, route / top_k, d, e)?);
            let (gate, up) = y.split_at(hidden);
            said[route] = e.matvec(&w2, &gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect::<Vec<_>>());
        }
    }
    for r in 0..rows {
        let weights = m.f32s(a.weights + (r * (top_k + 1) * 4) as u64, top_k + 1)?;
        let mut out: Vec<f32> = m.row(a.shared, r, d, e)?.into_iter().map(|y| weights[top_k] * y).collect();
        for (weight, y) in weights.iter().zip(&said[r * top_k..][..top_k]) {
            out.iter_mut().zip(y).for_each(|(o, y)| *o += weight * y);
        }
        m.put_row(a.out, r, &out, e)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::Mem;
    use super::*;
    use crate::backend::{Dev, SpkWeight};
    use crate::backend_v3::Elem;
    use crate::numerics::{e2m1_to_f32, f32_bytes, f32_to_bf16_bytes, f32_to_e4m3};
    use crate::weights::TensorFormat;

    const G: ExpertGeom = ExpertGeom { n_mid: 16, k_lat: 32 };
    const EXPERTS: usize = 3;
    const FORMATS: [u16; 3] = [TensorFormat::Fp8B128 as u16, TensorFormat::Nvfp4 as u16, TensorFormat::RawBf16 as u16];

    /// A shape whose record has more bytes than 64 bits count has no record: the sizes were products that overflowed.
    #[test]
    fn a_shape_too_large_to_count_has_no_record() {
        for (n_mid, k_lat) in [(0xC000_0000, 0xC000_0000), (0xD000_0000, 0xD000_0000), (0x8000_0000, 0x8000_0000), (0xFFFF_FFF0, 0xFFFF_FFF0)] {
            for format in FORMATS {
                assert!(nvfp4::record(format as u32, ExpertGeom { n_mid, k_lat }).is_none(), "{format} of [{n_mid}, {k_lat}]");
            }
        }
        assert!(FORMATS.iter().all(|&format| nvfp4::record(format as u32, G).is_some()));
    }

    fn put(m: &mut Mem, bytes: &[u8]) -> Dev {
        let at = m.alloc(bytes.len() as u64);
        m.write(at, bytes).unwrap();
        at
    }

    /// Expert `e` in a format: weights of E2M1 codes, a power of two per 16 columns, and a scale per
    /// matrix with three significant bits. All three formats hold them exactly.
    fn record(format: u16, e: usize) -> Vec<u8> {
        let elements = G.n_mid * G.k_lat;
        let code = |matrix: usize, i: usize| ((i * 7919 + matrix * 104_729 + e * 1_299_709) % 2039 % 16) as u8;
        let power = |matrix: usize, i: usize| 2f32.powi(((i / 16 * 31 + matrix + e) % 5) as i32 - 2);
        let scale_2 = [1.25f32, 0.875, 1.75].map(|s| s * 2f32.powi(-3 - e as i32));
        let value = |matrix: usize, i: usize| e2m1_to_f32(code(matrix, i)) * power(matrix, i);
        let mut out = vec![0; 8192];
        let mut at = |at: usize, bytes: &[u8]| {
            out[at..][..bytes.len()].copy_from_slice(bytes);
            at + bytes.len()
        };
        let end = match format {
            FP8 => {
                let (so, size) = G.fp8_sub_offsets();
                let so = so.map(|v| v as usize);
                for (matrix, [codes, scale]) in [[so[0], so[1]], [so[0] + elements, so[1] + 4], [so[2], so[3]]].into_iter().enumerate() {
                    at(codes, &(0..elements).map(|i| f32_to_e4m3(value(matrix, i))).collect::<Vec<_>>());
                    at(scale, &scale_2[matrix].to_le_bytes());
                }
                size as usize
            }
            NVFP4 => {
                let (so, size) = G.nvfp4_sub_offsets();
                let so = so.map(|v| v as usize);
                for (matrix, [codes, scales]) in [[so[0], so[1]], [so[0] + elements / 2, so[1] + elements / 16], [so[2], so[3]]].into_iter().enumerate() {
                    at(codes, &(0..elements / 2).map(|i| code(matrix, 2 * i) | code(matrix, 2 * i + 1) << 4).collect::<Vec<_>>());
                    at(scales, &(0..elements / 16).map(|i| f32_to_e4m3(power(matrix, 16 * i))).collect::<Vec<_>>());
                }
                // Scales of activations that would show if anything read them.
                at(size as usize - 24, &f32_bytes(&[scale_2.as_slice(), &[f32::NAN; 3]].concat()))
            }
            _ => at(0, &f32_to_bf16_bytes(&(0..3 * elements).map(|i| value(i / elements, i % elements) * scale_2[i / elements]).collect::<Vec<_>>())),
        };
        out.truncate(end);
        out
    }

    const FP8: u16 = TensorFormat::Fp8B128 as u16;
    const NVFP4: u16 = TensorFormat::Nvfp4 as u16;

    /// What two rows with two routes each become, by the experts in a format.
    fn run(e: Elem, change: impl Fn(&mut SpkWeight)) -> impl Fn(u16) -> Result<Vec<u8>, String> {
        move |format| {
            let (mut m, d) = (Mem::default(), G.k_lat);
            let records: Vec<Vec<u8>> = (0..EXPERTS).map(|e| record(format, e)).collect();
            // Records begin at multiples of 128 bytes.
            let stride = records[0].len().next_multiple_of(128);
            let all: Vec<u8> = records.into_iter().flat_map(|r| [r.clone(), vec![0xEE; stride - r.len()]].concat()).collect();
            let row = |salt: usize| (0..2 * d).map(|i| ((i * 7919 + salt) % 2039) as f32 / 1019.0 - 1.0).collect::<Vec<_>>();
            let rows = |m: &mut Mem, v: &[f32]| put(m, &if e == Elem::F32 { f32_bytes(v) } else { f32_to_bf16_bytes(v) });
            let mut experts = SpkWeight {
                dev: put(&mut m, &all),
                bytes: all.len() as u64,
                format: format as u32,
                n: G.n_mid as u32,
                k: d as u32,
                stride_bytes: stride as u64,
                ..Default::default()
            };
            change(&mut experts);
            let (x, shared) = (rows(&mut m, &row(1)), rows(&mut m, &row(2)));
            let ids = put(&mut m, &[2u32, 0, 1, 2].map(u32::to_le_bytes).concat());
            let weights = put(&mut m, &f32_bytes(&[0.75, 0.25, 0.5, 0.625, 0.375, 0.25]));
            let out = m.alloc(2 * d as u64 * e.bytes());
            let a = SpkExpertsV3Args { experts, x, shared, ids, weights, out, rows: 2, top_k: 2, elem: e as u32, ..Default::default() };
            super::experts(&mut m, &a).map_err(|e| e.to_string())?;
            let mut said = vec![0; 2 * d * e.bytes() as usize];
            m.read_into(out, &mut said).unwrap();
            Ok(said)
        }
    }

    /// The codes of a release, whichever they are, and BF16 are three ways to write one matrix.
    #[test]
    fn an_expert_says_the_same_from_every_record() {
        for e in [Elem::F32, Elem::Bf16] {
            let said = FORMATS.map(|f| run(e, |_| ())(f).unwrap());
            assert!(said[0].iter().any(|b| *b != 0) && said[0] == said[1] && said[0] == said[2], "{e:?}");
        }
    }

    #[test]
    fn what_is_no_expert_is_refused() {
        for f in FORMATS {
            let short = run(Elem::F32, |w| w.stride_bytes = 128)(f).unwrap_err();
            assert!(short.contains(&format!("experts [16, 32] of format {f} in records of 128 bytes")), "{short}");
        }
        // A scale of NVFP4 covers 16 columns of either matrix.
        let odd = run(Elem::F32, |w| w.n = 8)(NVFP4).unwrap_err();
        assert!(odd.contains("experts [8, 32] of format 25"), "{odd}");
        let w25 = run(Elem::F32, |w| w.format = TensorFormat::W25Q2 as u32)(FP8).unwrap_err();
        assert!(w25.contains("experts [16, 32] of format 18"), "{w25}");
    }
}

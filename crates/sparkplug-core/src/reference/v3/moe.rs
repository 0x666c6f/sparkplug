//! K18 `route` and `experts`: a MoE at the model's width whose routes are weighed by the softmax over
//! the chosen ones, next to a gated shared expert.
use std::collections::BTreeMap;

use super::super::common::{invalid, Matrix};
use super::{elem, Memory};
use crate::backend_v3::{SpkExpertsV3Args, SpkRouteV3Args};
use crate::error::BackendError;
use crate::layouts::{fp8_expert_decode, ExpertGeom};
use crate::numerics::{sigmoid, silu};
use crate::weights::TensorFormat;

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
    let record = geom.fp8_sub_offsets().1;
    if a.experts.format != TensorFormat::Fp8B128 as u32 || stride < record || a.experts.bytes % stride != 0 {
        return invalid(format!("experts [{hidden}, {d}] of format {} in records of {stride} bytes", a.experts.format));
    }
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
        let (w1, w2) = fp8_expert_decode(&m.bytes(a.experts.dev + id as u64 * stride, record as usize)?, geom);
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

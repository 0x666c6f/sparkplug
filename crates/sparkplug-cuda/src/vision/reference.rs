//! The four launches of the encoder on the reference backend, in the arithmetic and the order of
//! `sparkplug_core::reference::vision`: a pass of [`super::VisionEncoder`] over it gives the bits of `encode_images`
//! (tests/vision_program.rs), and a launch of a kernel is compared with the same launch here (tests/vision.rs).
use sparkplug_core::backend::{Backend, Dev};
use sparkplug_core::error::BackendError;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice};
use sparkplug_core::reference::vision::{gelu_erf, gelu_tanh, rmsnorm};
use sparkplug_core::reference::ReferenceBackend;

use super::*;

fn floats(b: &mut ReferenceBackend, at: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
    let mut bytes = vec![0u8; 4 * n];
    b.read(at, &mut bytes)?;
    Ok(f32_slice(&bytes))
}

fn weights(b: &mut ReferenceBackend, at: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
    let mut bytes = vec![0u8; 2 * n];
    b.read(at, &mut bytes)?;
    Ok(bf16_slice_to_f32(&bytes))
}

fn put(b: &mut ReferenceBackend, at: Dev, values: &[f32]) -> Result<(), BackendError> {
    b.write(at, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn linear(b: &mut ReferenceBackend, a: &SpkVisLinearArgs) -> Result<(), BackendError> {
    let (rows, n, k) = (a.rows as usize, a.n as usize, a.k as usize);
    let x = floats(b, a.x, rows * k)?;
    let times = |w: &[f32]| x.chunks_exact(k).flat_map(|row| w.chunks_exact(k).map(move |w| dot(row, w))).collect::<Vec<f32>>();
    let mut y = times(&weights(b, a.w, n * k)?);
    match a.epilogue {
        SPK_VIS_NONE => {}
        SPK_VIS_ADD => y.iter_mut().zip(floats(b, a.y, rows * n)?).for_each(|(y, x)| *y += x),
        SPK_VIS_ROPE => {
            let (cols, half) = (a.cols as usize, a.head_dim as usize / 2);
            let table = floats(b, a.rope, a.positions as usize * half * 2)?;
            for (r, row) in y.chunks_exact_mut(n).enumerate() {
                for (i, v) in row.chunks_exact_mut(2).enumerate() {
                    let pair = i % half;
                    let at = 2 * (if pair < half.div_ceil(2) { r / cols } else { r % cols } * half + pair);
                    let (cos, sin) = (table[at], table[at + 1]);
                    (v[0], v[1]) = (v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos);
                }
            }
        }
        SPK_VIS_GATE => {
            let up = times(&weights(b, a.w2, n * k)?);
            y.iter_mut().zip(up).for_each(|(gate, up)| *gate = *gate / (1.0 + (-*gate).exp()) * up);
        }
        SPK_VIS_GELU_TANH => y.iter_mut().for_each(|v| *v = gelu_tanh(*v)),
        SPK_VIS_GELU_ERF => y.iter_mut().for_each(|v| *v = gelu_erf(*v)),
        other => return Err(BackendError::Invalid(format!("vision product: unknown epilogue {other}"))),
    }
    put(b, a.y, &y)
}

fn attend(b: &mut ReferenceBackend, a: &SpkVisAttendArgs) -> Result<(), BackendError> {
    let (rows, hd) = (a.rows as usize, a.head_dim as usize);
    let d = a.heads as usize * hd;
    let (q, k, v) = (floats(b, a.q, rows * d)?, floats(b, a.k, rows * d)?, floats(b, a.v, rows * d)?);
    let mut out = vec![0.0f32; rows * d];
    let mut scores = vec![0.0f32; rows];
    for at in (0..rows * d).step_by(hd) {
        let head = at % d;
        for (s, k) in scores.iter_mut().zip(k.chunks_exact(d)) {
            *s = dot(&q[at..at + hd], &k[head..head + hd]) * a.scale;
        }
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f32;
        for s in &mut scores {
            *s = (*s - top).exp();
            total += *s;
        }
        for (s, v) in scores.iter().zip(v.chunks_exact(d)) {
            let share = s / total;
            out[at..at + hd].iter_mut().zip(&v[head..head + hd]).for_each(|(o, v)| *o += share * v);
        }
    }
    put(b, a.out, &out)
}

fn unfold(b: &mut ReferenceBackend, a: &SpkVisUnfoldArgs) -> Result<(), BackendError> {
    let [rows, cols, side, channels, stride] = [a.rows, a.cols, a.side, a.channels, a.stride].map(|n| n as usize);
    let (height, width) = (rows * side, cols * side);
    let x = floats(b, a.x, height * width * channels)?;
    let mut y = vec![0.0f32; rows * cols * stride];
    for (cell, row) in y.chunks_exact_mut(stride).enumerate() {
        for (at, value) in row[..channels * side * side].iter_mut().enumerate() {
            let (c, dr, dc) = (at / (side * side), at / side % side, at % side);
            let (r, col) = (cell / cols * side + dr, cell % cols * side + dc);
            *value = x[if a.interleaved != 0 { (r * width + col) * channels + c } else { (c * height + r) * width + col }];
        }
    }
    put(b, a.y, &y)
}

impl VisionBackend for ReferenceBackend {
    fn launch_vision(&mut self, call: &VisionCall) -> Result<(), BackendError> {
        match call {
            VisionCall::Linear(a) => linear(self, a),
            VisionCall::Norm(a) => {
                let (x, weight) = (floats(self, a.x, a.rows as usize * a.d as usize)?, weights(self, a.weight, a.d as usize)?);
                put(self, a.y, &rmsnorm(&x, &weight, a.eps).map_err(BackendError::Invalid)?)
            }
            VisionCall::Attend(a) => attend(self, a),
            VisionCall::Unfold(a) => unfold(self, a),
        }
    }
}

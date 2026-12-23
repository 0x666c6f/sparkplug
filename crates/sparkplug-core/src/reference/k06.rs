//! K06 `w25_decode`, K07 `w25_prefill` and K08 `mxfp4_moe`: routed experts over a `Groups` record,
//! then the slot reduction fused with the latent RMSNorm (CUDA_KERNELS.md K06–K08).
use super::common::{invalid, rms_norm};
use super::k05::read_groups;
use super::Mem;
use crate::backend::{SpkExpertArgs, SpkWeight};
use crate::error::BackendError;
use crate::layouts::{mxfp4_expert_decode, w25_expert_decode, ExpertGeom};
use crate::numerics::{clamped_relu2_f32, round_f16, wht64_rotate};
use crate::weights::TensorFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    W25,
    Mxfp4,
}

/// The two matrices of a record.
type Decode = fn(&[u8], ExpertGeom) -> (Vec<f32>, Vec<f32>);

/// The size of a record and what reads it. K08 has two formats.
fn record_of(w: &SpkWeight, g: ExpertGeom, kind: Kind) -> Result<(u64, Decode), BackendError> {
    let format = u16::try_from(w.format).ok().and_then(TensorFormat::from_u16);
    Ok(match (kind, format) {
        (Kind::W25, Some(TensorFormat::W25Q2)) => (g.w25_sub_offsets().1, w25_expert_decode),
        (Kind::Mxfp4, Some(TensorFormat::Mxfp4)) if w.aux != 0 => return invalid("MXFP4 experts with S2 planes: a device's (`Backend::s2_pack`)"),
        (Kind::Mxfp4, Some(TensorFormat::Mxfp4)) => (g.mxfp4_sub_offsets().1, mxfp4_expert_decode),
        (Kind::Mxfp4, Some(TensorFormat::Mxfp4S2)) => {
            let at = g.mxfp4_s2_offsets();
            if w.aux != at.words {
                return invalid(format!("the S2 region of a record is at {}, not at {}", at.words, w.aux));
            }
            (at.record, |record, g| g.mxfp4_s2_expert_decode(record))
        }
        _ => return invalid(format!("expert kernel {kind:?} given format {}", w.format)),
    })
}

pub fn experts(m: &mut Mem, a: &SpkExpertArgs, kind: Kind) -> Result<(), BackendError> {
    let g = ExpertGeom { n_mid: a.experts.n as usize, k_lat: a.experts.k as usize };
    let (record, decode) = record_of(&a.experts, g, kind)?;
    let stride = a.experts.stride_bytes;
    if stride != record || a.experts.bytes % stride != 0 {
        return invalid("expert record size does not match the geometry");
    }
    let n_experts = (a.experts.bytes / stride) as usize;
    let (rows, k) = (a.rows as usize, a.top_k as usize);
    let (nm, kl) = (g.n_mid, g.k_lat);
    let clamp = if a.clamp == 0.0 { 16.0 } else { a.clamp };
    let groups = read_groups(m, a.groups, n_experts, a.rows, k)?;
    let mut y = vec![0.0f32; rows * k * kl];
    for (e, routes) in groups {
        let rec = m.read(a.experts.dev + e as u64 * stride, stride as usize)?;
        let (w1, w2) = decode(&rec, g);
        for (t, s, w) in routes {
            if t >= rows || s >= k {
                return invalid("route outside the window");
            }
            let x = m.f16(a.a + (t * kl * 2) as u64, kl)?;
            let mut h: Vec<f32> = (0..nm).map(|i| clamped_relu2_f32(w1[i * kl..(i + 1) * kl].iter().zip(&x).map(|(p, q)| p * q).sum(), clamp) * 0.25).collect();
            if kind == Kind::W25 {
                wht64_rotate(&mut h, a.experts.aux);
            }
            let h: Vec<f32> = h.into_iter().map(round_f16).collect();
            if a.h != 0 && a.h_has_every_slot() {
                m.put_f16(a.h + ((t * k + s) * nm * 2) as u64, &h)?;
            }
            for j in 0..kl {
                let acc: f32 = w2[j * nm..(j + 1) * nm].iter().zip(&h).map(|(p, q)| p * q).sum();
                y[(t * k + s) * kl + j] = acc * w * 4.0;
            }
        }
    }
    if a.y != 0 {
        m.put_f32(a.y, &y)?;
    }
    if a.flags & 1 == 0 {
        let nw = m.bf16(a.latent_norm_weight, kl)?;
        for t in 0..rows {
            let sum: Vec<f32> = (0..kl).map(|j| (0..k).map(|s| y[(t * k + s) * kl + j]).sum()).collect();
            m.put_bf16(a.out + (t * kl * 2) as u64, &rms_norm(&sum, &nw, a.eps))?;
        }
    }
    Ok(())
}

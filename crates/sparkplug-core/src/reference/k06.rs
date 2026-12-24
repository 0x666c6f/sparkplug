//! K06 `w25_decode`, K07 `w25_prefill` and K08 `mxfp4_moe`: routed experts over a `Groups` record,
//! then the slot reduction fused with the latent RMSNorm (CUDA_KERNELS.md K06–K08).
use super::common::{invalid, rms_norm};
use super::k05::read_groups;
use super::Mem;
use crate::backend::{SpkExpertArgs, SpkWeight};
use crate::error::BackendError;
use crate::layouts::{mxfp4_expert_decode, w25_expert_decode, ExpertGeom, Mxfp4S2Offsets};
use crate::numerics::{clamped_relu2_f32, round_f16, wht64_rotate};
use crate::weights::TensorFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    W25,
    Mxfp4,
}

/// The two matrices of a record, or why its bytes are none.
type Decode = fn(&[u8], ExpertGeom) -> Result<(Vec<f32>, Vec<f32>), BackendError>;

/// The size of a record and what reads it. K08 has two formats.
fn record_of(w: &SpkWeight, g: ExpertGeom, kind: Kind) -> Result<(u64, Decode), BackendError> {
    let format = u16::try_from(w.format).ok().and_then(TensorFormat::from_u16);
    Ok(match (kind, format) {
        (Kind::W25, Some(TensorFormat::W25Q2)) => (g.w25_sub_offsets().1, |record, g| Ok(w25_expert_decode(record, g))),
        (Kind::Mxfp4, Some(TensorFormat::Mxfp4)) if w.aux != 0 => {
            return invalid("MXFP4 experts with S2 planes or W2 by column: a device's (`Backend::s2_pack`, `Backend::w2_columns`)")
        }
        (Kind::Mxfp4, Some(TensorFormat::Mxfp4)) => {
            mxfp4_geometry(g)?;
            (g.mxfp4_sub_offsets().1, |record, g| Ok(mxfp4_expert_decode(record, g)))
        }
        (Kind::Mxfp4, Some(TensorFormat::Mxfp4S2)) => {
            let at = mxfp4_geometry(g)?;
            if w.aux != at.words {
                return invalid(format!("the S2 region of a record is at {}, not at {}", at.words, w.aux));
            }
            // The records are a file's: a damaged one is an error of the call.
            (at.record, |record, g| g.try_mxfp4_s2_expert_decode(record).map_err(|e| BackendError::Invalid(e.to_string())))
        }
        _ => return invalid(format!("expert kernel {kind:?} given format {}", w.format)),
    })
}

/// A shape from a file: an `MXFP4` matrix has a scale for every 32 columns, and nothing for what is left of a row; and
/// the sizes of a record, of either format, are sums that 64 bits have to count.
fn mxfp4_geometry(g: ExpertGeom) -> Result<Mxfp4S2Offsets, BackendError> {
    if g.n_mid == 0 || g.k_lat == 0 || g.n_mid % 32 != 0 || g.k_lat % 32 != 0 {
        return invalid(format!("MXFP4 experts of [{}, {}]: no whole blocks of 32 columns", g.n_mid, g.k_lat));
    }
    g.try_mxfp4_s2_offsets().map_err(|e| BackendError::Invalid(e.to_string()))
}

pub fn experts(m: &mut Mem, a: &SpkExpertArgs, kind: Kind) -> Result<(), BackendError> {
    let g = ExpertGeom { n_mid: a.experts.n as usize, k_lat: a.experts.k as usize };
    let (record, decode) = record_of(&a.experts, g, kind)?;
    let stride = a.experts.stride_bytes;
    if stride == 0 || stride != record || a.experts.bytes % stride != 0 {
        return invalid("expert record size does not match the geometry");
    }
    let n_experts = (a.experts.bytes / stride) as usize;
    let (rows, k) = (a.rows as usize, a.top_k as usize);
    // The `Groups` record counts its slots in 32 bits.
    if n_experts as u64 * 32 + a.rows as u64 * a.top_k as u64 > u32::MAX as u64 {
        return invalid(format!("{n_experts} experts and {rows} rows of {k} routes: more slots than a Groups record has"));
    }
    let (nm, kl) = (g.n_mid, g.k_lat);
    let clamp = if a.clamp == 0.0 { 16.0 } else { a.clamp };
    let groups = read_groups(m, a.groups, n_experts, a.rows, k)?;
    let mut y = vec![0.0f32; rows * k * kl];
    for (e, routes) in groups {
        let rec = m.read(a.experts.dev + e as u64 * stride, stride as usize)?;
        let (w1, w2) = decode(&rec, g)?;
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

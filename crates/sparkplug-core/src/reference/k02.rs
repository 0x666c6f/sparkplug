//! K02 `resid_norm`: wide-residual write, read mix and RMSNorm, fused (CUDA_KERNELS.md K02).
use super::common::{invalid, rms_norm};
use super::Mem;
use crate::backend::{SpkResidNormArgs, SPK_RN_PAIR, SPK_RN_PLAIN, SPK_RN_READ_A, SPK_RN_READ_B, SPK_RN_SUM, SPK_RN_TAP, SPK_RN_WRITE};
use crate::error::BackendError;
use crate::numerics::round_bf16;

pub fn resid_norm(m: &mut Mem, a: &SpkResidNormArgs) -> Result<(), BackendError> {
    let (rows, d) = (a.rows as usize, a.d_model as usize);
    let rb = (d * 2) as u64;
    if a.ops & SPK_RN_TAP != 0 {
        if a.ops != SPK_RN_TAP || rows == 0 || d == 0 {
            return invalid("resid_norm: TAP requires nonempty plain rows and no other operation");
        }
        let unit = vec![1.0; d];
        for r in 0..rows as u64 {
            let x = m.bf16(a.plain_in + r * rb, d)?;
            m.put_bf16(a.out_a + r * 3 * rb, &rms_norm(&x, &unit, a.eps))?;
        }
        return Ok(());
    }
    if a.ops & SPK_RN_PAIR != 0 {
        // Two plain inputs, each with its own RMSNorm, stored side by side (the `eagle` input).
        if a.ops != SPK_RN_PLAIN | SPK_RN_PAIR {
            return invalid("resid_norm: PAIR goes with PLAIN only");
        }
        let (wa, wb) = (m.bf16(a.weight_a, d)?, m.bf16(a.weight_b, d)?);
        for r in 0..rows as u64 {
            let mut out = rms_norm(&m.bf16(a.plain_in + r * rb, d)?, &wa, a.eps);
            out.extend(rms_norm(&m.bf16(a.update + r * rb, d)?, &wb, a.eps));
            m.put_bf16(a.out_a + r * 2 * rb, &out)?;
        }
        return Ok(());
    }
    if a.ops & SPK_RN_PLAIN != 0 {
        let w = m.bf16(a.weight_a, d)?;
        for r in 0..rows as u64 {
            let x = m.bf16(a.plain_in + r * rb, d)?;
            m.put_bf16(a.out_a + r * rb, &rms_norm(&x, &w, a.eps))?;
        }
        return Ok(());
    }
    if a.ops & (SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B) == 0 {
        return invalid("resid_norm with no operation");
    }
    if a.ops & SPK_RN_SUM != 0 && a.ops & SPK_RN_WRITE == 0 {
        return invalid("resid_norm: SUM goes with WRITE only");
    }
    let wa = if a.ops & SPK_RN_READ_A != 0 { m.bf16(a.weight_a, d)? } else { vec![] };
    let wb = if a.ops & SPK_RN_READ_B != 0 { m.bf16(a.weight_b, d)? } else { vec![] };
    for r in 0..rows as u64 {
        let base = a.streams + r * 3 * rb;
        let mut st = m.bf16(base, 3 * d)?;
        if a.ops & SPK_RN_WRITE != 0 {
            let mut u = m.bf16(a.update + r * rb, d)?;
            if a.ops & SPK_RN_SUM != 0 {
                let v = m.f32s(a.plain_in + r * 2 * rb, d)?;
                u.iter_mut().zip(&v).for_each(|(u, v)| *u = round_bf16(v + *u));
            }
            for s in 0..3 {
                for i in 0..d {
                    st[s * d + i] = round_bf16(st[s * d + i] * a.retain[s] + a.write_gain[s] * u[i]);
                }
            }
            m.put_bf16(base, &st)?;
        }
        let read = |g: &[f32; 3]| -> Vec<f32> { (0..d).map(|i| g[0] * st[i] + g[1] * st[d + i] + g[2] * st[2 * d + i]).collect() };
        if a.ops & SPK_RN_READ_A != 0 {
            m.put_bf16(a.out_a + r * rb, &rms_norm(&read(&a.read_a), &wa, a.eps))?;
        }
        if a.ops & SPK_RN_READ_B != 0 {
            m.put_bf16(a.out_b + r * rb, &rms_norm(&read(&a.read_b), &wb, a.eps))?;
        }
    }
    Ok(())
}

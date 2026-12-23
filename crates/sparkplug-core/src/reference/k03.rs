//! K03 `linear_decode` / K04 `linear_prefill`: `y[r] = W · x[r]` with an epilogue. The two
//! families compute the same function; they differ only in how a GPU schedules it.
use super::common::{invalid, selected_rows, Matrix};
use super::{fp8, Mem};
use crate::backend::*;
use crate::error::BackendError;
use crate::numerics::{clamped_relu2_bf16, round_bf16, silu, wht64_rotate};

pub fn linear(m: &mut Mem, a: &SpkLinearArgs) -> Result<(), BackendError> {
    linear_as(m, a, false)
}

/// K04 for a call of its FP8 path ([`SpkLinearArgs::takes_fp8`]): the same product over the activations as
/// the tensor core's operands, a row's sums then times the row's scale ([`fp8::operands`]). The weights and
/// the epilogue are those of [`linear`].
pub fn linear_fp8(m: &mut Mem, a: &SpkLinearArgs) -> Result<(), BackendError> {
    linear_as(m, a, true)
}

fn linear_as(m: &mut Mem, a: &SpkLinearArgs, rounded: bool) -> Result<(), BackendError> {
    let w = Matrix::load(m, &a.w)?;
    let (n, k) = (w.n(), w.k());
    let rows = selected_rows(m, a.rows, a.row_sel, a.ctl)?;
    let clamp = if a.clamp == 0.0 { 16.0 } else { a.clamp };
    let mut y = vec![0.0f32; n];
    for r in rows {
        let x = m.bf16(a.x + (r * k * 2) as u64, k)?;
        if rounded {
            let (codes, scale) = fp8::operands(&x);
            w.matvec(&codes, &mut y);
            y.iter_mut().for_each(|v| *v *= scale);
        } else {
            w.matvec(&x, &mut y);
        }
        match a.epilogue {
            SPK_EPI_NONE => m.put_bf16(a.y + (r * n * 2) as u64, &y)?,
            SPK_EPI_CLAMPED_RELU2_BF16 => {
                let v: Vec<f32> = y.iter().map(|&v| clamped_relu2_bf16(round_bf16(v), clamp)).collect();
                m.put_bf16(a.y + (r * n * 2) as u64, &v)?
            }
            SPK_EPI_ADD_BF16 | SPK_EPI_ADD_ROUNDED_BF16 => {
                if a.epilogue == SPK_EPI_ADD_ROUNDED_BF16 {
                    y.iter_mut().for_each(|v| *v = round_bf16(*v));
                }
                let add = m.bf16(a.add + (r * n * 2) as u64, n)?;
                let v: Vec<f32> = y.iter().zip(&add).map(|(p, q)| p + q).collect();
                m.put_bf16(a.y + (r * n * 2) as u64, &v)?
            }
            SPK_EPI_WHT64_HALF => {
                if n % 64 != 0 {
                    return invalid("WHT64 epilogue needs N multiple of 64");
                }
                let mut v = y.clone();
                wht64_rotate(&mut v, a.wht_sign_mask);
                m.put_f16(a.y + (r * n * 2) as u64, &v)?
            }
            SPK_EPI_SWIGLU_BF16 => {
                let gate = m.bf16(a.add + (r * n * 2) as u64, n)?;
                let v: Vec<f32> = y.iter().zip(&gate).map(|(&up, &g)| silu(g) * up).collect();
                m.put_bf16(a.y + (r * n * 2) as u64, &v)?
            }
            SPK_EPI_HALF => m.put_f16(a.y + (r * n * 2) as u64, &y)?,
            SPK_EPI_F32 => m.put_f32(a.y + (r * n * 4) as u64, &y)?,
            e => return invalid(format!("unknown epilogue {e}")),
        }
    }
    Ok(())
}

//! K03 / K04 on rows in either format, with the epilogues of gated residuals and SwiGLUs.
use super::super::common::invalid;
use super::{elem, offset, Memory};
use crate::backend_v3::*;
use crate::error::BackendError;
use crate::numerics::{sigmoid, silu};

pub fn linear(m: &mut dyn Memory, a: &SpkLinearV3Args) -> Result<(), BackendError> {
    let (e, w) = (elem(a.elem)?, m.matrix(&a.w)?);
    let (n, k, b, rank) = (w.n(), w.k(), a.branches as usize, a.rank as usize);
    let fits = match a.epilogue {
        SPK_V3_EPI_NONE | SPK_V3_EPI_GATE => true,
        SPK_V3_EPI_MIX_IN => b > 0 && rank <= n,
        SPK_V3_EPI_MIX_OUT => b > 0 && n % b == 0,
        SPK_V3_EPI_SWIGLU => n % 2 == 0,
        other => return invalid(format!("unknown epilogue {other}")),
    };
    if !fits {
        return invalid(format!("epilogue {} on {n} rows: {b} streams, a rank of {rank}", a.epilogue));
    }
    let stride = if a.x_stride == 0 { k } else { a.x_stride as usize };
    if stride < k {
        return invalid(format!("rows of {stride} elements for a matrix [{n}, {k}]"));
    }
    let mean = b as f32;
    for r in 0..a.rows as usize {
        let x = m.elems(a.x + offset(e, r, stride), k, e)?;
        let y = e.matvec(&w, &x);
        let y: Vec<f32> = match a.epilogue {
            SPK_V3_EPI_MIX_IN => y.iter().map(|y| y / mean).enumerate().map(|(i, y)| if i < rank { silu(y) } else { 2.0 * sigmoid(y) }).collect(),
            SPK_V3_EPI_MIX_OUT => {
                let (d, streams) = (n / b, m.row(a.add, r, n, e)?);
                let element = |(i, w): (usize, &[f32])| w.iter().enumerate().fold(0.0, |x, (s, w)| x + sigmoid(*w) * streams[s * d + i] / mean);
                y.chunks_exact(b).enumerate().map(element).collect()
            }
            SPK_V3_EPI_SWIGLU => {
                let (gate, up) = y.split_at(n / 2);
                gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect()
            }
            SPK_V3_EPI_GATE => m.row(a.add, r, n, e)?.iter().zip(&y).map(|(x, g)| x * sigmoid(*g)).collect(),
            _ => y,
        };
        m.put_row(a.y, r, &y, e)?;
    }
    Ok(())
}

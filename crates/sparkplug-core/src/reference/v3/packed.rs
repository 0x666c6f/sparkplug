//! K01 and K02 with the tensors of a release as they are: a table in its 4-bit codes
//! ([`crate::layouts::packed_int4`]), and the weights of a norm around zero.
use super::super::common::{invalid, rms_norm};
use super::Memory;
use crate::backend::{SpkResidNormArgs, SpkStepCtl, SPK_RN_PLAIN, SPK_RN_READ_A, SPK_RN_WRITE};
use crate::backend_v3::{Elem, SpkEmbedPackedArgs};
use crate::error::BackendError;
use crate::layouts::packed_int4 as int4;
use crate::numerics::round_bf16;
use crate::weights::TensorFormat;

pub fn embed(m: &mut dyn Memory, a: &SpkEmbedPackedArgs) -> Result<(), BackendError> {
    let (t, d, rows) = (&a.table, a.table.k as usize, a.rows as usize);
    let row_bytes = int4::row_stride(d as u64);
    if t.format != TensorFormat::PackedInt4G256 as u32 || t.tile_rows != 1 || d % int4::RUN != 0 || t.stride_bytes != row_bytes || a.normed > 1 {
        return invalid(format!("format {} in tiles of {} rows, {} bytes each, is no packed INT4 table of rows of {d}", t.format, t.tile_rows, t.stride_bytes));
    }
    // Row 0 is never filled: a launch of the token `fill` alone has it in `ids`.
    let named = if a.fill_from == 0 { rows } else { rows.min(a.fill_from as usize) };
    if a.ids == 0 && named > SpkStepCtl::default().window_ids.len() {
        return invalid(format!("{named} rows, and the step control block holds {}", SpkStepCtl::default().window_ids.len()));
    }
    let mut ids = m.tokens(a.ids, a.ctl, named as u32)?;
    ids.resize(rows, a.fill);
    for (r, id) in ids.into_iter().enumerate() {
        if id >= t.n {
            return invalid(format!("token {id} in a table of {}", t.n));
        }
        let row = m.bytes(t.dev + id as u64 * row_bytes, row_bytes as usize)?;
        let mut w = int4::decode_row(&row, d);
        if a.normed == 1 {
            let factor = int4::row_factor(&row, d);
            w.iter_mut().for_each(|w| *w *= factor);
        }
        for b in 0..a.branches as usize {
            m.put_row(a.streams, r * a.branches as usize + b, &w, Elem::Bf16)?;
        }
    }
    Ok(())
}

/// K02's order of operations, with one more sum before it.
pub fn centered_norm(m: &mut dyn Memory, a: &SpkResidNormArgs) -> Result<(), BackendError> {
    let (rows, d, e) = (a.rows as usize, a.d_model as usize, Elem::Bf16);
    if a.ops != SPK_RN_PLAIN && a.ops & !SPK_RN_WRITE != SPK_RN_READ_A {
        return invalid(format!("centered_norm with ops {}: it has one weight, for a plain row or for what it reads of the streams", a.ops));
    }
    let factors: Vec<f32> = m.bf16s(a.weight_a, d)?.into_iter().map(|w| 1.0 + w).collect();
    for r in 0..rows {
        let x = if a.ops == SPK_RN_PLAIN {
            m.row(a.plain_in, r, d, e)?
        } else {
            let mut streams = m.row(a.streams, r, 3 * d, e)?;
            if a.ops & SPK_RN_WRITE != 0 {
                let update = m.row(a.update, r, d, e)?;
                for (i, h) in streams.iter_mut().enumerate() {
                    *h = round_bf16(*h * a.retain[i / d] + a.write_gain[i / d] * update[i % d]);
                }
                m.put_row(a.streams, r, &streams, e)?;
            }
            (0..d).map(|i| a.read_a[0] * streams[i] + a.read_a[1] * streams[d + i] + a.read_a[2] * streams[2 * d + i]).collect()
        };
        m.put_row(a.out_a, r, &rms_norm(&x, &factors, a.eps), e)?;
    }
    Ok(())
}

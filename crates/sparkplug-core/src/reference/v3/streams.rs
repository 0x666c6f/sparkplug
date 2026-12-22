//! K01 with a stream count, and K18 `stream_mix`: the streams of a gated residual.
use super::super::common::invalid;
use super::{elem, offset, Memory};
use crate::backend_v3::{SpkEmbedStreamsArgs, SpkStreamMixArgs, SPK_V3_MIX_NORM, SPK_V3_MIX_WRITE};
use crate::error::BackendError;
use crate::weights::TensorFormat;

pub fn embed(m: &mut dyn Memory, a: &SpkEmbedStreamsArgs) -> Result<(), BackendError> {
    let (e, d) = (elem(a.elem)?, a.table.k as usize);
    if a.table.format != TensorFormat::RawBf16 as u32 || a.table.bytes != 2 * a.table.n as u64 * d as u64 {
        return invalid("the embedding table is RAW_BF16 [vocab, d]");
    }
    for (r, id) in m.tokens(a.ids, a.ctl, a.rows)?.into_iter().enumerate() {
        if id >= a.table.n {
            return invalid(format!("token {id} in a vocabulary of {}", a.table.n));
        }
        let row = m.bf16s(a.table.dev + 2 * id as u64 * d as u64, d)?;
        m.put_row(a.streams, r, &row.repeat(a.branches as usize), e)?;
    }
    Ok(())
}

pub fn mix(m: &mut dyn Memory, a: &SpkStreamMixArgs) -> Result<(), BackendError> {
    let (e, d, b) = (elem(a.elem)?, a.d_model as usize, a.branches as usize);
    let (write, norm) = (a.ops & SPK_V3_MIX_WRITE != 0, a.ops & SPK_V3_MIX_NORM != 0);
    if d == 0 || b == 0 || (write && (a.gain_stride as usize) < b) {
        return invalid(format!("{b} streams of {d}, their gains in rows of {}", a.gain_stride));
    }
    let weight = if norm { m.f32s(a.weight, b * d)? } else { vec![] };
    for r in 0..a.rows as usize {
        let mut h = m.row(a.streams, r, b * d, e)?;
        if write {
            let update = m.row(a.update, r, d, e)?;
            let gains = m.elems(a.gains + offset(e, r, a.gain_stride as usize), b, e)?;
            for (stream, g) in h.chunks_exact_mut(d).zip(&gains) {
                stream.iter_mut().zip(&update).for_each(|(h, x)| *h += g * x);
            }
            m.put_row(a.streams, r, &h, e)?;
        }
        if norm {
            // What the norm reads is what the streams hold.
            e.round(&mut h);
            e.rms_norm(&mut h, Some(&weight), d, a.eps, 1.0);
            m.put_row(a.out, r, &h, e)?;
        }
    }
    Ok(())
}

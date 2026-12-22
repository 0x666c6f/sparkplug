//! K01 `embed_gather`: token ids → embedding rows → the initial wide residual.
use super::common::{invalid, read_ctl};
use super::Mem;
use crate::backend::{entry_count, stride_or_4, SpkEmbedGatherArgs, SpkStepCtl, SPK_NO_DRAFT};
use crate::error::BackendError;
use crate::weights::TensorFormat;

pub fn embed_gather(m: &mut Mem, a: &SpkEmbedGatherArgs) -> Result<(), BackendError> {
    let (rows, d) = (a.rows as usize, a.d_model as usize);
    if a.table.format != TensorFormat::RawBf16 as u32 || a.table.k as usize != d {
        return invalid("embedding table must be RAW_BF16 [V, d_model]");
    }
    let ids: Vec<u32> = if a.ids != 0 {
        let stride = stride_or_4(a.ids_stride);
        (0..a.rows).map(|r| Ok(m.u32s(a.ids + r as u64 * stride, 1)?[0].wrapping_add(r * a.id_step))).collect::<Result<_, BackendError>>()?
    } else {
        let entries = entry_count(a.rows, a.entry_rows)?;
        let window = rows / entries as usize;
        if window > 8 {
            return invalid("window_ids holds at most 8 rows");
        }
        let mut ids = vec![];
        for b in 0..entries as u64 {
            ids.extend_from_slice(&read_ctl(m, a.ctl + b * SpkStepCtl::BYTES as u64)?.window_ids[..window]);
        }
        ids
    };
    let row_bytes = (d * 2) as u64;
    for (r, &id) in ids.iter().enumerate() {
        let emb = match id {
            // The draft head found no finite logit and raised NUMERIC_FAULT (K13). The next draft step
            // of the program reads a zero row, as on the device, and the host finds the flag at the end.
            SPK_NO_DRAFT => vec![0; d * 2],
            id if id >= a.table.n => return invalid(format!("token id {id} outside the vocabulary")),
            id => m.read(a.table.dev + id as u64 * row_bytes, d * 2)?,
        };
        if a.streams != 0 {
            for s in 0..3u64 {
                m.write(a.streams + (r as u64 * 3 + s) * row_bytes, &emb)?;
            }
        }
        if a.plain != 0 {
            m.write(a.plain + r as u64 * row_bytes, &emb)?;
        }
    }
    Ok(())
}

//! K01 `embed_gather`: token ids → embedding rows → the initial wide residual.
use super::common::{invalid, read_ctl};
use super::Mem;
use crate::backend::SpkEmbedGatherArgs;
use crate::error::BackendError;
use crate::weights::TensorFormat;

pub fn embed_gather(m: &mut Mem, a: &SpkEmbedGatherArgs) -> Result<(), BackendError> {
    let (rows, d) = (a.rows as usize, a.d_model as usize);
    if a.table.format != TensorFormat::RawBf16 as u32 || a.table.k as usize != d {
        return invalid("embedding table must be RAW_BF16 [V, d_model]");
    }
    let ids: Vec<u32> = if a.ids != 0 {
        m.u32s(a.ids, rows)?
    } else {
        if rows > 8 {
            return invalid("window_ids holds at most 8 rows");
        }
        read_ctl(m, a.ctl)?.window_ids[..rows].to_vec()
    };
    let row_bytes = (d * 2) as u64;
    for (r, &id) in ids.iter().enumerate() {
        if id >= a.table.n {
            return invalid(format!("token id {id} outside the vocabulary"));
        }
        let emb = m.read(a.table.dev + id as u64 * row_bytes, d * 2)?;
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

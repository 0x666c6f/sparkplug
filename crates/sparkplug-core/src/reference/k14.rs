//! K14 `sample_verify`: in-graph sampling, verification and commit bookkeeping.
use super::common::{invalid, read_ctl, write_ctl};
use super::Mem;
use crate::backend::{SpkSampleArgs, SPK_SV_SAMPLE, SPK_SV_VERIFY};
use crate::error::BackendError;
use crate::sampler::{sample_candidates, verify_commit};

pub fn sample_verify(m: &mut Mem, a: &SpkSampleArgs) -> Result<(), BackendError> {
    let mut ctl = read_ctl(m, a.ctl)?;
    let rows = a.rows as usize;
    if rows == 0 || rows > 8 {
        return invalid("sample_verify handles 1..=8 rows");
    }
    if a.ops & SPK_SV_SAMPLE != 0 {
        let mut out = vec![];
        for r in 0..rows {
            let cands: Vec<(u32, f32)> = if a.cand_ids != 0 {
                let n = ctl.cand_count[r] as usize;
                let ids = m.u32s(a.cand_ids + (r * a.cap as usize * 4) as u64, n)?;
                let lg = m.f32s(a.cand_logits + (r * a.cap as usize * 4) as u64, n)?;
                ids.into_iter().zip(lg).collect()
            } else {
                let v = a.vocab as usize;
                m.f32s(a.logits + (r * v * 4) as u64, v)?.into_iter().enumerate().map(|(i, l)| (i as u32, l)).collect()
            };
            if cands.is_empty() {
                return invalid("no candidates to sample from");
            }
            let s = sample_candidates(&cands, ctl.temperature, ctl.top_k, ctl.top_p, ctl.min_p, ctl.request_seed, ctl.position + r as u64 + 1);
            out.push(s.token);
        }
        m.put_u32(a.sampled, &out)?;
    }
    if a.ops & SPK_SV_VERIFY != 0 {
        let sampled = m.u32s(a.sampled, rows)?;
        if ctl.k_drafts as usize + 1 != rows {
            return invalid("verify needs rows = 1 + k_drafts");
        }
        verify_commit(&mut ctl, &sampled, a.ring_entries);
        write_ctl(m, a.ctl, &ctl)?;
    }
    Ok(())
}

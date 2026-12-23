//! K14 `sample_verify`: in-graph sampling, verification and commit bookkeeping.
//!
//! Sampling: one token per row, from the candidates of a screened head or from the logits
//! (`cand_ids == 0`), by `sampler::sample_candidates` — with the one limit a device kernel has:
//! a row of which `min_p` keeps more than `SPK_SV_KEEP_MAX` tokens (or than `cap`, when it draws
//! from the logits and `cap != 0`) takes the greedy token and sets `CTL_SCREEN_OVERFLOW`, and the
//! engine samples that step on the host.
//!
//! A row without a number has no candidates, and the head has raised `CTL_NUMERIC_FAULT` over it. Its token is then
//! what stands first in its list, from whatever step, as on a device. The engine drops it together with the request, and
//! the entries beside this one go on.
use super::common::{invalid, read_ctl, write_ctl};
use super::Mem;
use crate::backend::{SpkSampleArgs, CTL_NUMERIC_FAULT, CTL_SCREEN_OVERFLOW, SPK_SV_COUPLED, SPK_SV_KEEP_MAX, SPK_SV_SAMPLE, SPK_SV_VERIFY};
use crate::error::BackendError;
use crate::sampled_drafts::{coupled_bounded, Records};
use crate::sampler::{sample_bounded, verify_commit, SCREEN_MIN_P};
use crate::tree::{verify_commit_tree, SpkTreeWindow};

pub fn sample_verify(m: &mut Mem, a: &SpkSampleArgs) -> Result<(), BackendError> {
    sample_verify_rows(m, a, None)
}

/// K14 over the rows of a chain, or of the draft tree `tree`.
pub(super) fn sample_verify_rows(m: &mut Mem, a: &SpkSampleArgs, tree: Option<&SpkTreeWindow>) -> Result<(), BackendError> {
    let mut ctl = read_ctl(m, a.ctl)?;
    let rows = a.rows as usize;
    if rows == 0 || rows > 8 {
        return invalid("sample_verify handles 1..=8 rows");
    }
    if a.ops & SPK_SV_SAMPLE != 0 {
        if !(ctl.temperature == 0.0 || (ctl.temperature > 0.0 && ctl.temperature <= 1.0 && ctl.min_p >= SCREEN_MIN_P && ctl.min_p <= 1.0)) {
            return invalid("K14 draws at 0 < temperature <= 1 with min_p >= 0.005 only");
        }
        // From the logits, K14 owns the overflow bit; a screened head's overflow stands.
        if a.cand_ids == 0 {
            ctl.flags_out &= !CTL_SCREEN_OVERFLOW;
        }
        let keep_max = if a.cand_ids == 0 && a.cap != 0 { a.cap.min(SPK_SV_KEEP_MAX) } else { SPK_SV_KEEP_MAX };
        // The drafts of the window that were sampled, and what from (`sampled_drafts`).
        let coupled = a.ops & SPK_SV_COUPLED != 0 && a.cand_ids != 0 && tree.is_none();
        let records = match Records::current(&ctl).filter(|_| coupled) {
            Some(at) => Some(Records::read(at, ctl.k_drafts as usize, |at, out| m.read_into(at, out))?),
            None => None,
        };
        let mut out = vec![];
        for r in 0..rows {
            let cands: Vec<(u32, f32)> = if a.cand_ids != 0 {
                let n = match ctl.cand_count[r] as usize {
                    0 if ctl.flags_out & CTL_NUMERIC_FAULT != 0 => 1,
                    n => n,
                };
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
            let depth = tree.map_or(r as u64, |t| t.depth[r] as u64);
            let at = ctl.position + depth + 1;
            let (token, fits) = match records.as_ref().and_then(|rec| rec.vouched(&ctl, r)) {
                Some(draft) => coupled_bounded(cands.iter().copied(), &ctl, at, keep_max, draft),
                None => sample_bounded(cands.iter().copied(), &ctl, at, keep_max),
            };
            if !fits {
                ctl.flags_out |= CTL_SCREEN_OVERFLOW;
            }
            out.push(token);
        }
        m.put_u32(a.sampled, &out)?;
        if a.ops & SPK_SV_VERIFY == 0 {
            write_ctl(m, a.ctl, &ctl)?;
        }
    }
    if a.ops & SPK_SV_VERIFY != 0 {
        let sampled = m.u32s(a.sampled, rows)?;
        let window = ctl.k_drafts as usize + 1;
        match tree {
            // Fewer drafts than rows: the last rows pad the window to those of the program's others.
            None if window <= rows => verify_commit(&mut ctl, &sampled, a.ring_entries),
            None => return invalid("verify needs a row for every draft"),
            // A tree has a program of its own: each of its rows is the input or a draft.
            Some(t) if window == rows => verify_commit_tree(&mut ctl, t, &sampled, a.ring_entries),
            Some(_) => return invalid("verify over a draft tree needs rows = 1 + k_drafts"),
        }
        write_ctl(m, a.ctl, &ctl)?;
    }
    Ok(())
}

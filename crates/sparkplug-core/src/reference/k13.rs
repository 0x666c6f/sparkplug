//! K13 `head_screen`: LM head — Q2 screen + exact rescore, or the full INT4-g32 head; draft head.
use super::common::{invalid, read_ctl, selected_rows, write_ctl, Matrix};
use super::Mem;
use crate::backend::*;
use crate::error::BackendError;
use crate::layouts::q2_decode;

pub fn head(m: &mut Mem, a: &SpkHeadArgs) -> Result<(), BackendError> {
    let w = Matrix::load(m, &a.head)?;
    let (v, d) = (w.n(), w.k());
    let rows = selected_rows(m, a.rows, a.row_sel, a.ctl)?;
    let mut fault = false;
    if a.ops & SPK_HEAD_FULL != 0 {
        let shortlist = if a.shortlist != 0 { Some(m.u32s(a.shortlist, v)?) } else { None };
        let mut logits = vec![0.0f32; v];
        for &r in &rows {
            let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
            w.matvec(&x, &mut logits);
            fault |= logits.iter().any(|l| !l.is_finite());
            if a.logits != 0 {
                m.put_f32(a.logits + (r * v * 4) as u64, &logits)?;
            }
            if a.ops & SPK_HEAD_ARGMAX != 0 {
                let mut best = 0;
                for i in 1..v {
                    if logits[i] > logits[best] {
                        best = i;
                    }
                }
                let id = shortlist.as_ref().map_or(best as u32, |s| s[best]);
                m.put_u32(a.argmax_out + (r * 4) as u64, &[id])?;
            }
        }
    }
    if a.ops & (SPK_HEAD_SCREEN | SPK_HEAD_RESCORE) != 0 {
        if a.q2_codes.dev == 0 || a.q2_params.dev == 0 {
            return invalid("Q2 screen requested without screen tensors");
        }
        // The screen's weights are a table of the artifact: decoded once while it is read-only.
        let (codes, params) = (a.q2_codes, a.q2_params);
        let approx_w = m.memo(&[(codes.dev, codes.bytes), (params.dev, params.bytes)], ((v as u64) << 32) | d as u64, |m| {
            Ok(q2_decode(&m.read(codes.dev, codes.bytes as usize)?, &m.read(params.dev, params.bytes as usize)?, v, d))
        })?;
        let cap = a.cap as usize;
        let mut ctl = read_ctl(m, a.ctl)?;
        // The flag describes this step's screen: set or cleared here, kept by K14's verify.
        ctl.flags_out &= !CTL_SCREEN_OVERFLOW;
        for &r in &rows {
            let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
            let approx: Vec<f32> = (0..v).map(|i| approx_w[i * d..(i + 1) * d].iter().zip(&x).map(|(p, q)| p * q).sum()).collect();
            if a.ops & SPK_HEAD_SCREEN != 0 && a.approx != 0 {
                m.put_f32(a.approx + (r * v * 4) as u64, &approx)?;
            }
            if a.ops & SPK_HEAD_RESCORE != 0 {
                let mut order: Vec<usize> = (0..v).collect();
                order.sort_by(|&p, &q| approx[q].partial_cmp(&approx[p]).unwrap_or(std::cmp::Ordering::Equal).then(p.cmp(&q)));
                let best = approx[order[0]];
                let mut cands: Vec<usize> =
                    order.iter().enumerate().take_while(|(rank, &i)| *rank < a.min_rank as usize || approx[i] >= best - a.margin).map(|(_, &i)| i).collect();
                if cands.len() > cap {
                    ctl.flags_out |= CTL_SCREEN_OVERFLOW;
                    cands.truncate(cap);
                }
                let exact: Vec<f32> = cands.iter().map(|&i| w.row_dot(i, &x)).collect();
                fault |= exact.iter().any(|l| !l.is_finite());
                m.put_u32(a.cand_ids + (r * cap * 4) as u64, &cands.iter().map(|&i| i as u32).collect::<Vec<_>>())?;
                m.put_f32(a.cand_logits + (r * cap * 4) as u64, &exact)?;
                ctl.cand_count[r] = cands.len() as u32;
            }
        }
        write_ctl(m, a.ctl, &ctl)?;
    }
    if fault && a.ctl != 0 {
        let mut ctl = read_ctl(m, a.ctl)?;
        ctl.flags_out |= CTL_NUMERIC_FAULT;
        write_ctl(m, a.ctl, &ctl)?;
    }
    Ok(())
}

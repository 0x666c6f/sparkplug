//! K13's full head on rows in either format, and the softcap on its logits.
use super::super::common::invalid;
use super::{elem, Memory};
use crate::backend::CTL_NUMERIC_FAULT;
use crate::backend_v3::SpkHeadV3Args;
use crate::error::BackendError;

pub fn head(m: &mut dyn Memory, a: &SpkHeadV3Args) -> Result<(), BackendError> {
    let vocab = a.vocab as usize;
    let bend = |z: f32| if a.cap != 0.0 && z.is_finite() { a.cap * (z * a.multiplier / a.cap).tanh() } else { z };
    let row = |r: usize| a.logits + (4 * r * vocab) as u64;
    if a.head.dev == 0 {
        for r in 0..a.rows as usize {
            let z: Vec<f32> = m.f32s(row(r), vocab)?.into_iter().map(bend).collect();
            m.put_f32s(row(r), &z)?;
        }
        return Ok(());
    }
    let (e, w) = (elem(a.elem)?, m.matrix(&a.head)?);
    if w.n() != vocab {
        return invalid(format!("a head of {} rows for {vocab} logits", w.n()));
    }
    let mut fault = false;
    for r in 0..a.rows as usize {
        let z = e.matvec(&w, &m.row(a.x, r, w.k(), e)?);
        fault |= z.iter().any(|z| !z.is_finite());
        m.put_f32s(row(r), &z.into_iter().map(bend).collect::<Vec<_>>())?;
    }
    if fault && a.ctl != 0 {
        let mut ctl = m.ctl(a.ctl)?;
        ctl.flags_out |= CTL_NUMERIC_FAULT;
        m.store(a.ctl, &ctl.to_bytes())?;
    }
    Ok(())
}

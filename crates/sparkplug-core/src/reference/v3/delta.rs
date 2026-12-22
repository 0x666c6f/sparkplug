//! K17 `gated_delta`: Gated DeltaNet's linear recurrence.
use super::super::common::invalid;
use super::{elem, offset, tap_sum, Memory, Slot};
use crate::backend_v3::{Elem, SpkGatedDeltaArgs, SPK_V3_GATE_SIGMOID, SPK_V3_GATE_SILU};
use crate::error::BackendError;
use crate::numerics::{sigmoid, silu, softplus};

pub fn gated_delta(m: &mut dyn Memory, a: &SpkGatedDeltaArgs) -> Result<(), BackendError> {
    let (e, d, taps) = (elem(a.elem)?, a.d_model as usize, a.taps as usize);
    let (key_heads, heads, dk, dv) = (a.key_heads as usize, a.value_heads as usize, a.key_dim as usize, a.value_dim as usize);
    let gate = match a.gate {
        SPK_V3_GATE_SIGMOID => sigmoid,
        SPK_V3_GATE_SILU => silu,
        other => return invalid(format!("unknown gate {other}")),
    };
    if key_heads == 0 || heads % key_heads != 0 || dk == 0 || dv == 0 || taps == 0 {
        return invalid(format!("{heads} value heads of {dv} over {key_heads} key heads of {dk}, {taps} taps"));
    }
    let (keys, values) = (key_heads * dk, heads * dv);
    let channels = 2 * keys + values;
    let decay_beta = m.bf16s(a.decay_beta, 2 * heads * d)?;
    let conv = m.bf16s(a.conv, channels * taps)?;
    let params = m.bf16s(a.decay_params, 2 * heads)?;
    let norm = m.bf16s(a.norm, dv)?;

    let slot = Slot::open(m, &a.at)?;
    slot.owns(a.state_offset, (values * dk * 4) as u64)?;
    slot.owns(a.window_offset, offset(e, taps - 1, channels))?;
    let before = slot.before()?;
    let mut state = m.f32s(before + a.state_offset, values * dk)?;
    let mut window = m.elems(before + a.window_offset, (taps - 1) * channels, e)?;
    for r in 0..a.at.rows as usize {
        let u = m.row(a.u, r, channels + values, e)?;
        let x = m.row(a.x, r, d, e)?;
        window.extend(&u[..channels]);
        let c: Vec<f32> = conv.chunks_exact(taps).enumerate().map(|(i, taps)| silu(tap_sum(e, taps, &window[i..], channels))).collect();
        window.drain(..channels);
        let (q, rest) = c.split_at(keys);
        let (k, v) = rest.split_at(keys);

        let rows: Vec<f32> = decay_beta.chunks_exact(d).map(|row| e.dot(row, &x)).collect();
        let mut out = Vec::with_capacity(values);
        for h in 0..heads {
            let key_head = h * key_heads / heads * dk;
            let (q, k) = (unit(e, &q[key_head..][..dk]), unit(e, &k[key_head..][..dk]));
            let decay = (-params[h].exp() * softplus(rows[h] + params[heads + h])).exp();
            let beta = sigmoid(rows[heads + h]);
            for (s, v) in state[h * dv * dk..][..dv * dk].chunks_exact_mut(dk).zip(&v[h * dv..]) {
                s.iter_mut().for_each(|s| *s *= decay);
                let delta = (v - e.dot(s, &k)) * beta;
                s.iter_mut().zip(&k).for_each(|(s, k)| *s += delta * k);
                out.push(e.dot(s, &q) / (dk as f32).sqrt());
            }
        }
        e.rms_norm(&mut out, Some(&norm), dv, a.eps, 1.0);
        out.iter_mut().zip(&u[channels..]).for_each(|(o, z)| *o *= gate(*z));
        m.put_row(a.out, r, &out, e)?;
        for to in slot.after(r as u32)? {
            m.put_f32s(to + a.state_offset, &state)?;
            m.put_elems(to + a.window_offset, &window, e)?;
        }
    }
    Ok(())
}

/// `x / √(Σx² + 10⁻⁶)`.
fn unit(e: Elem, x: &[f32]) -> Vec<f32> {
    let r = 1.0 / (e.dot(x, x) + 1e-6).sqrt();
    x.iter().map(|x| x * r).collect()
}

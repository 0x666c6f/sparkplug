//! K09 `gdp_decode` and K10 `gdp_prefill`: gated delta-product mixer (CUDA_KERNELS.md K09/K10).
//!
//! Both run the same per-token function `step`, in the same order, so a state reached by prefill
//! is bit-identical to the one decode reaches (P-11).
use super::common::{invalid, read_ctl};
use super::Mem;
use crate::backend::{SpkGdpDecodeArgs, SpkGdpPrefillArgs, SpkSlotView};
use crate::error::BackendError;
use crate::geometry::GdpGeom;
use crate::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, sigmoid, silu, softplus};

/// One mixer's state: recurrent `S[h] ∈ R^(dv×dk)` and the conv window of raw inputs.
pub struct GdpState {
    pub s: Vec<f32>,
    pub conv: Vec<f32>,
}

impl GdpState {
    pub fn load(m: &Mem, at: u64, g: &GdpGeom) -> Result<GdpState, BackendError> {
        let s = m.f32s(at, (g.recurrent_bytes() / 4) as usize)?;
        let conv = bf16_slice_to_f32(&m.read(at + g.recurrent_bytes(), g.conv_bytes() as usize)?);
        Ok(GdpState { s, conv })
    }
    pub fn store(&self, m: &mut Mem, at: u64, g: &GdpGeom) -> Result<(), BackendError> {
        m.put_f32(at, &self.s)?;
        m.write(at + g.recurrent_bytes(), &f32_to_bf16_bytes(&self.conv))
    }
}

/// The per-mixer weights a step needs, widened to f32.
pub struct GdpWeights {
    pub decay_beta: Vec<f32>,
    pub conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub o_norm: Vec<f32>,
}

impl GdpWeights {
    fn load(m: &Mem, g: &GdpGeom, d: usize, decay_beta: u64, conv: u64, decay_params: u64, o_norm: u64) -> Result<Self, BackendError> {
        let h = g.heads as usize;
        let rows = h + h * g.householder as usize;
        let dp = m.bf16(decay_params, 2 * h)?;
        Ok(GdpWeights {
            decay_beta: m.bf16(decay_beta, rows * d)?,
            conv: m.bf16(conv, g.conv_channels() as usize * 4)?,
            a_log: dp[..h].to_vec(),
            dt_bias: dp[h..].to_vec(),
            o_norm: m.bf16(o_norm, g.o_dim() as usize)?,
        })
    }
}

fn l2n(v: &[f32]) -> Vec<f32> {
    let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
    v.iter().map(|x| x * r).collect()
}

/// One token through one GDP mixer: `u` is the projection row (q ‖ k ‖ v ‖ gate), `x` the normed
/// mixer input. Returns the gated, normed output `[o_dim]`.
pub fn step(st: &mut GdpState, u: &[f32], x: &[f32], w: &GdpWeights, g: &GdpGeom) -> Vec<f32> {
    let (h, dk, dv, nh) = (g.heads as usize, g.key_dim as usize, g.value_dim as usize, g.householder as usize);
    let ch = g.conv_channels() as usize;
    let d = x.len();
    // Causal conv (kernel 4) over the raw q, k, v inputs, then SiLU.
    let mut c = vec![0.0f32; ch];
    for i in 0..ch {
        let wi = &w.conv[i * 4..i * 4 + 4];
        let s = [st.conv[i * 3], st.conv[i * 3 + 1], st.conv[i * 3 + 2]];
        c[i] = silu(s[0] * wi[0] + s[1] * wi[1] + s[2] * wi[2] + u[i] * wi[3]);
        st.conv[i * 3] = s[1];
        st.conv[i * 3 + 1] = s[2];
        st.conv[i * 3 + 2] = u[i];
    }
    let (q_all, rest) = c.split_at(g.q_dim() as usize);
    let (k_all, v_all) = rest.split_at(g.k_dim() as usize);
    let gate = &u[ch..ch + g.o_dim() as usize];
    let proj = |row: usize| -> f32 { w.decay_beta[row * d..(row + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum() };
    let qscale = 1.0 / (dk as f32).sqrt();
    let mut out = vec![0.0f32; h * dv];
    for hh in 0..h {
        let gdecay = -w.a_log[hh].exp() * softplus(proj(hh) + w.dt_bias[hh]);
        let s = &mut st.s[hh * dv * dk..(hh + 1) * dv * dk];
        let e = gdecay.exp();
        s.iter_mut().for_each(|v| *v *= e);
        for j in 0..nh {
            let beta = sigmoid(proj(h + hh * nh + j));
            let kh = l2n(&k_all[(hh * nh + j) * dk..(hh * nh + j + 1) * dk]);
            let vj = &v_all[(hh * nh + j) * dv..(hh * nh + j + 1) * dv];
            for a in 0..dv {
                let sk: f32 = s[a * dk..(a + 1) * dk].iter().zip(&kh).map(|(p, q)| p * q).sum();
                let vp = (vj[a] - sk) * beta;
                for b in 0..dk {
                    s[a * dk + b] += vp * kh[b];
                }
            }
        }
        let qh: Vec<f32> = l2n(&q_all[hh * dk..(hh + 1) * dk]).into_iter().map(|v| v * qscale).collect();
        let o: Vec<f32> = (0..dv).map(|a| s[a * dk..(a + 1) * dk].iter().zip(&qh).map(|(p, q)| p * q).sum()).collect();
        // Output gate before the per-head RMSNorm (groups of dv, eps 1e-5).
        let y: Vec<f32> = (0..dv).map(|a| o[a] * silu(gate[hh * dv + a])).collect();
        let ms = y.iter().map(|v| v * v).sum::<f32>() / dv as f32;
        let r = 1.0 / (ms + 1e-5).sqrt();
        for a in 0..dv {
            out[hh * dv + a] = y[a] * r * w.o_norm[hh * dv + a];
        }
    }
    out
}

fn slot_view(m: &Mem, at: u64) -> Result<SpkSlotView, BackendError> {
    if at == 0 {
        return invalid("GDP needs the active-slot record");
    }
    Ok(SpkSlotView::from_bytes(&m.read(at, SpkSlotView::BYTES)?))
}

fn entry_addr(sv: &SpkSlotView, entry: u32, ring_offset: u64) -> Result<u64, BackendError> {
    if entry >= sv.ring_entries {
        return invalid("ring entry out of range");
    }
    Ok(sv.ring + entry as u64 * sv.recurrent_bytes + ring_offset)
}

pub fn gdp_decode(m: &mut Mem, a: &SpkGdpDecodeArgs) -> Result<(), BackendError> {
    gdp_rows(m, a, |r| r - 1)
}

/// K09 over rows that each follow row `parent(r)` (for `r ≥ 1`, an earlier one): the row before in
/// a chain, whose state is in registers; any other in a draft tree, whose state is read back from
/// the ring entry it wrote.
pub(super) fn gdp_rows(m: &mut Mem, a: &SpkGdpDecodeArgs, parent: impl Fn(usize) -> usize) -> Result<(), BackendError> {
    let g = GdpGeom { heads: a.heads, key_dim: a.key_dim, value_dim: a.value_dim, householder: a.householder };
    let d = a.d_model as usize;
    let w = GdpWeights::load(m, &g, d, a.decay_beta, a.conv, a.decay_params, a.o_norm_weight)?;
    let ctl = read_ctl(m, a.ctl)?;
    let sv = slot_view(m, a.slot)?;
    let width = (g.conv_channels() + g.o_dim()) as usize;
    let after = |r: usize| entry_addr(&sv, (ctl.ring_base + 1 + r as u32) % sv.ring_entries, a.ring_offset);
    let mut st = GdpState::load(m, entry_addr(&sv, ctl.ring_base, a.ring_offset)?, &g)?;
    for r in 0..a.rows as usize {
        if r > 0 && parent(r) != r - 1 {
            st = GdpState::load(m, after(parent(r))?, &g)?;
        }
        let u = m.bf16(a.u + (r * width * 2) as u64, width)?;
        let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
        let o = step(&mut st, &u, &x, &w, &g);
        m.put_bf16(a.out + (r * g.o_dim() as usize * 2) as u64, &o)?;
        st.store(m, after(r)?, &g)?;
    }
    Ok(())
}

pub fn gdp_prefill(m: &mut Mem, a: &SpkGdpPrefillArgs) -> Result<(), BackendError> {
    let g = GdpGeom { heads: a.heads, key_dim: a.key_dim, value_dim: a.value_dim, householder: a.householder };
    let d = a.d_model as usize;
    let w = GdpWeights::load(m, &g, d, a.decay_beta, a.conv, a.decay_params, a.o_norm_weight)?;
    let sv = slot_view(m, a.slot)?;
    let width = (g.conv_channels() + g.o_dim()) as usize;
    let bitmap: u128 = if a.checkpoint_bitmap != 0 {
        let b = m.read(a.checkpoint_bitmap, 16)?;
        u128::from_le_bytes(b.try_into().unwrap())
    } else {
        0
    };
    let first_grid = (a.start_position / 64 + 1) * 64;
    let mut st = GdpState::load(m, entry_addr(&sv, a.ring_in, a.ring_offset)?, &g)?;
    for r in 0..a.rows as usize {
        let u = m.bf16(a.u + (r * width * 2) as u64, width)?;
        let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
        let o = step(&mut st, &u, &x, &w, &g);
        m.put_bf16(a.out + (r * g.o_dim() as usize * 2) as u64, &o)?;
        let p = a.start_position + r as u64 + 1;
        if p % 64 == 0 && p >= first_grid {
            let bit = (p - first_grid) / 64;
            if bit < 128 && bitmap >> bit & 1 == 1 {
                if a.checkpoint_out == 0 {
                    return invalid("checkpoint requested without a checkpoint buffer");
                }
                let k = (bitmap & ((1u128 << bit) - 1)).count_ones() as u64;
                st.store(m, a.checkpoint_out + k * sv.recurrent_bytes + a.ring_offset, &g)?;
            }
        }
    }
    st.store(m, entry_addr(&sv, a.ring_out, a.ring_offset)?, &g)
}

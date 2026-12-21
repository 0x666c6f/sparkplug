//! L3 — factor commit of the GDP state ring (ROADMAP.md §5 item 9; KP-09, bit-identical).
//!
//! K09 writes the whole recurrent state of every row to the ring: `[heads, dv, dk]` FP32, 786 KB
//! per mixer and row for NemoChonk-Nano. A draft row's state is read again only if the draft is
//! accepted, and it differs from the state before it by a decay and `nh` rank-one updates:
//!
//! ```text
//! S ← e·S;   for j < nh:  S[a, ·] += v'[j][a] · k̂[j]        (a < dv)
//! ```
//!
//! With factor commit, row 0 of a step still stores its full state (row 0 is always committed,
//! and that bounds the chain), and rows `r ≥ 1` store only the factors `e`, `k̂`, `v'` of their
//! update — `nh·(dk + dv) + 1` floats per head, 55 KB per mixer and row. The next step rebuilds its
//! start state from the last full entry by replaying the factors of the accepted rows.
//!
//! **Why this is bit-identical.** `v'[j][a] = (v[j][a] − S[a]·k̂[j])·β[j]` is a number the original
//! update computes and then uses in `S[a, b] += v'·k̂[b]`. Recording `e`, `k̂` and `v'` as computed
//! and re-applying `S *= e`, `S[a, b] += v'[j][a]·k̂[j][b]` in the same order performs the same
//! floating-point operations on the same operands: the replayed state has the bits of the state
//! the original would have stored. [`step_recording`] is K09's step with the factors kept, and
//! the tests hold it to `sparkplug_core::reference::k09::step` bit for bit; [`replay`] is held to
//! the state after that step. The device kernel (`l3_gdp_factor.cu`) replays with the operations
//! its own scan used (`__fmul_rn`, `__fmaf_rn`), so the same argument holds there per backend.
//!
//! # The ring under factor commit
//!
//! `ctl.commit_row = c` (as K14 left it) is the chain depth; `ctl.ring_base = B`; `N` entries.
//!
//! * entry `F = (B − c) mod N` holds a full state, entries `F + 1 … F + c = B` hold factors;
//! * every entry holds its conv window in full, at its usual place after the recurrent block;
//! * a factor record is at the start of its head's block: `k̂[nh][dk] | v'[nh][dv] | e` (f32).
//!
//! A decode step loads `F`, replays `c` entries, and stores row `r` to entry `(B + 1 + r) mod N`:
//! row 0 in full, the others as factors. With `N = 4` and K = 2 the destinations overlap the
//! sources, so every load precedes every store, and a padding entry of a batched graph — a repeat
//! of a live entry that already stored — stores nothing (`SPK_CTL_IN_PADDING`).
//!
//! # What the engine owes
//!
//! * A host that installs a full state at `ring_base` (prefill, a restored checkpoint, a slot
//!   reset) leaves `commit_row = 0`.
//! * Anything other than a factor decode that reads the ring at `ring_base` as a full state — K10
//!   continuing a slot, a checkpoint store, plain K09 — needs [`materialize`] first: in place
//!   (then the host zeroes `commit_row` once every mixer is done) or into a record of its own.
//! * The speculative-launch undo (`prev_ring_base`) is not available with `N < 2K + 2`: the
//!   entries of the previous base are overwritten by the step being undone.
use sparkplug_core::backend::{SpkGdpDecodeArgs, SpkSlotView, SpkStepCtl};
use sparkplug_core::error::BackendError;
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, sigmoid, silu, softplus};
use sparkplug_core::reference::k09::{GdpState, GdpWeights};
use sparkplug_core::reference::Mem;

use crate::step_graph::glue::SPK_CTL_IN_PADDING;

fn invalid<T>(msg: impl Into<String>) -> Result<T, BackendError> {
    Err(BackendError::Invalid(msg.into()))
}

fn dims(g: &GdpGeom) -> (usize, usize, usize, usize) {
    (g.heads as usize, g.key_dim as usize, g.value_dim as usize, g.householder as usize)
}

/// f32 values of one head's factor record: `k̂[nh][dk] | v'[nh][dv] | e` (577 for NemoChonk-Nano).
pub const fn factor_floats(g: &GdpGeom) -> u64 {
    g.householder as u64 * (g.key_dim as u64 + g.value_dim as u64) + 1
}

/// Bytes a factor entry writes per mixer (55,392 for NemoChonk-Nano, against 786,432 in full).
pub const fn factor_bytes(g: &GdpGeom) -> u64 {
    g.heads as u64 * factor_floats(g) * 4
}

/// Whether a head's factor record fits the head's block of a ring entry.
pub const fn fits(g: &GdpGeom) -> bool {
    factor_floats(g) <= g.value_dim as u64 * g.key_dim as u64
}

/// The factors of one token's update of one mixer.
#[derive(Debug, Clone, PartialEq)]
pub struct Factors {
    /// `[heads]`: the decay.
    pub e: Vec<f32>,
    /// `[heads, nh, dk]`: the normalised keys.
    pub kh: Vec<f32>,
    /// `[heads, nh, dv]`: `(v − S·k̂)·β`, per value row.
    pub vp: Vec<f32>,
}

impl Factors {
    fn zeros(g: &GdpGeom) -> Factors {
        let (h, dk, dv, nh) = dims(g);
        Factors { e: vec![0.0; h], kh: vec![0.0; h * nh * dk], vp: vec![0.0; h * nh * dv] }
    }

    /// Reads the factor records of a mixer's block `at` of a ring entry.
    pub fn load(m: &Mem, at: u64, g: &GdpGeom) -> Result<Factors, BackendError> {
        let (h, dk, dv, nh) = dims(g);
        let mut f = Factors::zeros(g);
        for hh in 0..h {
            let rec = m.f32s(at + (hh * dv * dk * 4) as u64, factor_floats(g) as usize)?;
            f.kh[hh * nh * dk..(hh + 1) * nh * dk].copy_from_slice(&rec[..nh * dk]);
            f.vp[hh * nh * dv..(hh + 1) * nh * dv].copy_from_slice(&rec[nh * dk..nh * (dk + dv)]);
            f.e[hh] = rec[nh * (dk + dv)];
        }
        Ok(f)
    }

    /// Writes the factor records into a mixer's block `at` of a ring entry; the rest of each
    /// head's block keeps what it held.
    pub fn store(&self, m: &mut Mem, at: u64, g: &GdpGeom) -> Result<(), BackendError> {
        let (h, dk, dv, nh) = dims(g);
        for hh in 0..h {
            let mut rec = Vec::with_capacity(factor_floats(g) as usize);
            rec.extend_from_slice(&self.kh[hh * nh * dk..(hh + 1) * nh * dk]);
            rec.extend_from_slice(&self.vp[hh * nh * dv..(hh + 1) * nh * dv]);
            rec.push(self.e[hh]);
            m.put_f32(at + (hh * dv * dk * 4) as u64, &rec)?;
        }
        Ok(())
    }
}

fn l2n(v: &[f32]) -> Vec<f32> {
    let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
    v.iter().map(|x| x * r).collect()
}

/// One token through one GDP mixer, as `sparkplug_core::reference::k09::step` — the same
/// operations in the same order — returning the factors of the state update with the output.
pub fn step_recording(st: &mut GdpState, u: &[f32], x: &[f32], w: &GdpWeights, g: &GdpGeom) -> (Vec<f32>, Factors) {
    let (h, dk, dv, nh) = dims(g);
    let ch = g.conv_channels() as usize;
    let d = x.len();
    let mut f = Factors::zeros(g);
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
        f.e[hh] = e;
        s.iter_mut().for_each(|v| *v *= e);
        for j in 0..nh {
            let beta = sigmoid(proj(h + hh * nh + j));
            let kh = l2n(&k_all[(hh * nh + j) * dk..(hh * nh + j + 1) * dk]);
            let vj = &v_all[(hh * nh + j) * dv..(hh * nh + j + 1) * dv];
            f.kh[(hh * nh + j) * dk..(hh * nh + j + 1) * dk].copy_from_slice(&kh);
            for a in 0..dv {
                let sk: f32 = s[a * dk..(a + 1) * dk].iter().zip(&kh).map(|(p, q)| p * q).sum();
                let vp = (vj[a] - sk) * beta;
                f.vp[(hh * nh + j) * dv + a] = vp;
                for b in 0..dk {
                    s[a * dk + b] += vp * kh[b];
                }
            }
        }
        let qh: Vec<f32> = l2n(&q_all[hh * dk..(hh + 1) * dk]).into_iter().map(|v| v * qscale).collect();
        let o: Vec<f32> = (0..dv).map(|a| s[a * dk..(a + 1) * dk].iter().zip(&qh).map(|(p, q)| p * q).sum()).collect();
        let y: Vec<f32> = (0..dv).map(|a| o[a] * silu(gate[hh * dv + a])).collect();
        let ms = y.iter().map(|v| v * v).sum::<f32>() / dv as f32;
        let r = 1.0 / (ms + 1e-5).sqrt();
        for a in 0..dv {
            out[hh * dv + a] = y[a] * r * w.o_norm[hh * dv + a];
        }
    }
    (out, f)
}

/// Applies one token's factors to the recurrent state `s` (`[heads, dv, dk]`): the state update of
/// [`step_recording`] without its inputs.
pub fn replay(s: &mut [f32], f: &Factors, g: &GdpGeom) {
    let (h, dk, dv, nh) = dims(g);
    for hh in 0..h {
        let s = &mut s[hh * dv * dk..(hh + 1) * dv * dk];
        let e = f.e[hh];
        s.iter_mut().for_each(|v| *v *= e);
        for j in 0..nh {
            let kh = &f.kh[(hh * nh + j) * dk..(hh * nh + j + 1) * dk];
            for a in 0..dv {
                let vp = f.vp[(hh * nh + j) * dv + a];
                for b in 0..dk {
                    s[a * dk + b] += vp * kh[b];
                }
            }
        }
    }
}

/// The mixer's weights as K09 loads them.
fn load_weights(m: &Mem, g: &GdpGeom, a: &SpkGdpDecodeArgs) -> Result<GdpWeights, BackendError> {
    let (h, d) = (g.heads as usize, a.d_model as usize);
    let rows = h + h * g.householder as usize;
    let dp = m.bf16(a.decay_params, 2 * h)?;
    Ok(GdpWeights {
        decay_beta: m.bf16(a.decay_beta, rows * d)?,
        conv: m.bf16(a.conv, g.conv_channels() as usize * 4)?,
        a_log: dp[..h].to_vec(),
        dt_bias: dp[h..].to_vec(),
        o_norm: m.bf16(a.o_norm_weight, g.o_dim() as usize)?,
    })
}

/// A mixer's view of its slot's ring under factor commit.
struct Ring {
    ctl: SpkStepCtl,
    sv: SpkSlotView,
    ring_offset: u64,
    g: GdpGeom,
}

impl Ring {
    fn open(m: &Mem, a: &SpkGdpDecodeArgs, what: &str) -> Result<Ring, BackendError> {
        let g = GdpGeom { heads: a.heads, key_dim: a.key_dim, value_dim: a.value_dim, householder: a.householder };
        if g.heads == 0 || g.key_dim == 0 || g.value_dim == 0 {
            return invalid(format!("{what}: empty mixer geometry"));
        }
        if !fits(&g) {
            return invalid(format!("{what}: a factor record ({} floats) does not fit a head's state ({} floats)", factor_floats(&g), g.value_dim * g.key_dim));
        }
        if a.ctl == 0 || a.slot == 0 {
            return invalid(format!("{what}: needs the step control block and the active-slot record"));
        }
        let ctl = SpkStepCtl::from_bytes(&m.read(a.ctl, SpkStepCtl::BYTES)?);
        let sv = SpkSlotView::from_bytes(&m.read(a.slot, SpkSlotView::BYTES)?);
        let n = sv.ring_entries;
        if n < 2 || ctl.ring_base >= n {
            return invalid(format!("{what}: ring base {} of {n} entries", ctl.ring_base));
        }
        if ctl.commit_row + 2 > n {
            return invalid(format!("{what}: commit_row {} cannot be a chain depth in a ring of {n} entries", ctl.commit_row));
        }
        Ok(Ring { ctl, sv, ring_offset: a.ring_offset, g })
    }

    fn depth(&self) -> u32 {
        self.ctl.commit_row
    }

    /// The mixer's block in entry `(ring_base + n + delta) mod n`, for `delta ≥ −n`.
    fn block(&self, delta: i64) -> u64 {
        let n = self.sv.ring_entries as i64;
        let entry = (self.ctl.ring_base as i64 + delta).rem_euclid(n) as u64;
        self.sv.ring + entry * self.sv.recurrent_bytes + self.ring_offset
    }

    /// The state after row `target ≤ depth` of the chain: the full entry, `target` replays, and
    /// the conv window of that row's entry.
    fn state(&self, m: &Mem, target: u32) -> Result<GdpState, BackendError> {
        let depth = self.depth() as i64;
        let mut s = m.f32s(self.block(-depth), (self.g.recurrent_bytes() / 4) as usize)?;
        for t in 1..=target as i64 {
            replay(&mut s, &Factors::load(m, self.block(t - depth), &self.g)?, &self.g);
        }
        let conv = m.read(self.block(target as i64 - depth) + self.g.recurrent_bytes(), self.g.conv_bytes() as usize)?;
        Ok(GdpState { s, conv: bf16_slice_to_f32(&conv) })
    }
}

/// `spk_m2_gdp_decode_factor` on the CPU: K09 over a ring under factor commit.
///
/// The outputs are those of K09 on the full-state ring, bit for bit. A padding entry
/// (`SPK_CTL_IN_PADDING` in `flags_in`) computes and stores nothing in the ring.
pub fn decode_factor(m: &mut Mem, a: &SpkGdpDecodeArgs) -> Result<(), BackendError> {
    let ring = Ring::open(m, a, "gdp_decode_factor")?;
    let g = ring.g;
    if a.rows == 0 || a.rows > 8 || a.rows + 1 > ring.sv.ring_entries {
        return invalid(format!("gdp_decode_factor: {} rows in a ring of {} entries", a.rows, ring.sv.ring_entries));
    }
    let d = a.d_model as usize;
    let w = load_weights(m, &g, a)?;
    let width = (g.conv_channels() + g.o_dim()) as usize;
    // Every load of the ring precedes every store: the destinations may be the sources.
    let mut st = ring.state(m, ring.depth())?;
    let padding = ring.ctl.flags_in & SPK_CTL_IN_PADDING != 0;
    for r in 0..a.rows as usize {
        let u = m.bf16(a.u + (r * width * 2) as u64, width)?;
        let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
        let (o, f) = step_recording(&mut st, &u, &x, &w, &g);
        m.put_bf16(a.out + (r * g.o_dim() as usize * 2) as u64, &o)?;
        if padding {
            continue;
        }
        let at = ring.block(1 + r as i64);
        if r == 0 {
            st.store(m, at, &g)?;
        } else {
            f.store(m, at, &g)?;
            m.write(at + g.recurrent_bytes(), &f32_to_bf16_bytes(&st.conv))?;
        }
    }
    Ok(())
}

/// `spk_m2_gdp_materialize` on the CPU: the full state of a row of the chain.
///
/// `a.reserved` selects the row: 0 = the commit row (the state at `ring_base`), `t + 1` = row
/// `t ≤ commit_row` of the last step. `a.out` is the destination, a mixer record `[S | conv]` of
/// `GdpGeom::state_bytes`; 0 writes the state in place at `ring_base` (commit row only), after
/// which the host zeroes `commit_row` once every mixer of the slot is materialised.
pub fn materialize(m: &mut Mem, a: &SpkGdpDecodeArgs) -> Result<(), BackendError> {
    let ring = Ring::open(m, a, "gdp_materialize")?;
    let depth = ring.depth();
    let target = if a.reserved == 0 { depth } else { a.reserved - 1 };
    if target > depth {
        return invalid(format!("gdp_materialize: row {target} is past the commit row {depth}"));
    }
    let st = ring.state(m, target)?;
    if a.out != 0 {
        st.store(m, a.out, &ring.g)
    } else if target != depth {
        invalid("gdp_materialize: only the commit row can be materialised in place")
    } else {
        m.put_f32(ring.block(0), &st.s)
    }
}

#[cfg(test)]
mod tests {
    use sparkplug_core::backend::*;
    use sparkplug_core::reference::k09;
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_format::fixture::Rng;

    use super::*;

    const FIXTURE: GdpGeom = GdpGeom { heads: 4, key_dim: 16, value_dim: 8, householder: 3 };
    const NANO: GdpGeom = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn bf16s(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| sparkplug_core::numerics::round_bf16(rng.normal() * scale)).collect()
    }

    fn weights(rng: &mut Rng, g: &GdpGeom, d: usize) -> GdpWeights {
        let h = g.heads as usize;
        GdpWeights {
            decay_beta: bf16s(rng, (h + h * g.householder as usize) * d, 0.2),
            conv: bf16s(rng, g.conv_channels() as usize * 4, 0.5),
            a_log: bf16s(rng, h, 0.3),
            dt_bias: bf16s(rng, h, 0.3),
            o_norm: bf16s(rng, g.o_dim() as usize, 1.0),
        }
    }

    #[test]
    fn record_sizes() {
        assert_eq!((factor_floats(&NANO), factor_bytes(&NANO), NANO.recurrent_bytes()), (577, 55_392, 786_432));
        assert_eq!(factor_floats(&FIXTURE), 73);
        assert!(fits(&NANO) && fits(&FIXTURE));
        // One key, one value: nothing to gain, and no room for the decay.
        assert!(!fits(&GdpGeom { heads: 1, key_dim: 2, value_dim: 2, householder: 2 }));
    }

    #[test]
    fn the_recording_step_is_k09s_step_and_replay_is_its_state_update() {
        for (g, d, seed) in [(FIXTURE, 64usize, 1u64), (GdpGeom { heads: 3, key_dim: 8, value_dim: 12, householder: 2 }, 40, 2)] {
            let mut rng = Rng::new(seed);
            let w = weights(&mut rng, &g, d);
            let width = (g.conv_channels() + g.o_dim()) as usize;
            let s0 = bf16s(&mut rng, (g.recurrent_bytes() / 4) as usize, 0.7);
            let conv0 = bf16s(&mut rng, g.conv_channels() as usize * 3, 1.0);
            let mut plain = GdpState { s: s0.clone(), conv: conv0.clone() };
            let mut recorded = GdpState { s: s0.clone(), conv: conv0 };
            let mut replayed = s0;
            for _ in 0..6 {
                let u = bf16s(&mut rng, width, 1.0);
                let x = bf16s(&mut rng, d, 1.0);
                let want = k09::step(&mut plain, &u, &x, &w, &g);
                let (got, f) = step_recording(&mut recorded, &u, &x, &w, &g);
                assert_eq!(bits(&got), bits(&want), "outputs");
                assert_eq!(bits(&recorded.s), bits(&plain.s), "state");
                assert_eq!(bits(&recorded.conv), bits(&plain.conv), "conv window");
                replay(&mut replayed, &f, &g);
                assert_eq!(bits(&replayed), bits(&plain.s), "replayed state");
            }
            assert!(plain.s.iter().all(|v| v.is_finite()) && plain.s.iter().any(|v| *v != 0.0));
        }
    }

    /// Two slots with the same weights and inputs: one stepped by the reference K09 on a
    /// full-state ring, one by `decode_factor`.
    struct Rig {
        be: ReferenceBackend,
        g: GdpGeom,
        d: usize,
        entry_bytes: u64,
        ring_offset: u64,
        entries: u32,
        args: [SpkGdpDecodeArgs; 2],
        ctl: [Dev; 2],
        ring: [Dev; 2],
        rng: Rng,
    }

    impl Rig {
        fn new(g: GdpGeom, entries: u32, seed: u64) -> Rig {
            let mut be = ReferenceBackend::new();
            let mut rng = Rng::new(seed);
            let d = 48usize;
            let w = weights(&mut rng, &g, d);
            let width = (g.conv_channels() + g.o_dim()) as usize;
            // The mixer is the second of three in its ring entry.
            let (ring_offset, entry_bytes) = (g.state_bytes(), 3 * g.state_bytes());
            let m = be.mem_mut();
            let put = |m: &mut Mem, v: &[f32]| {
                let at = m.alloc(v.len() as u64 * 2);
                m.put_bf16(at, v).unwrap();
                at
            };
            let decay_beta = put(m, &w.decay_beta);
            let conv = put(m, &w.conv);
            let decay_params = put(m, &[w.a_log.clone(), w.dt_bias.clone()].concat());
            let o_norm_weight = put(m, &w.o_norm);
            let u = m.alloc(8 * width as u64 * 2);
            let x = m.alloc(8 * d as u64 * 2);
            // The same start state in entry 1 of both rings.
            let state = GdpState { s: bf16s(&mut rng, (g.recurrent_bytes() / 4) as usize, 0.7), conv: bf16s(&mut rng, g.conv_channels() as usize * 3, 1.0) };
            let side = |m: &mut Mem| {
                let ring = m.alloc(entries as u64 * entry_bytes);
                m.write(ring, &(0..entries as u64 * entry_bytes).map(|i| (i * 31 % 251) as u8).collect::<Vec<_>>()).unwrap();
                state.store(m, ring + entry_bytes + ring_offset, &g).unwrap();
                let slot = m.alloc(SpkSlotView::BYTES as u64);
                m.write(slot, &SpkSlotView { ring, ring_entries: entries, recurrent_bytes: entry_bytes, ..Default::default() }.to_bytes()).unwrap();
                let ctl = m.alloc(SpkStepCtl::BYTES as u64);
                m.write(ctl, &SpkStepCtl { ring_base: 1, rows: 1, ..Default::default() }.to_bytes()).unwrap();
                let out = m.alloc(8 * g.o_dim() as u64 * 2);
                let args = SpkGdpDecodeArgs {
                    u,
                    x,
                    out,
                    decay_beta,
                    conv,
                    decay_params,
                    o_norm_weight,
                    ctl,
                    slot,
                    ring_offset,
                    heads: g.heads,
                    key_dim: g.key_dim,
                    value_dim: g.value_dim,
                    householder: g.householder,
                    d_model: d as u32,
                    ..Default::default()
                };
                (args, ctl, ring)
            };
            let (a0, c0, r0) = side(m);
            let (a1, c1, r1) = side(m);
            Rig { be, g, d, entry_bytes, ring_offset, entries, args: [a0, a1], ctl: [c0, c1], ring: [r0, r1], rng }
        }

        fn ctl(&self, side: usize) -> SpkStepCtl {
            SpkStepCtl::from_bytes(&self.be.mem().read(self.ctl[side], 512).unwrap())
        }

        fn set_ctl(&mut self, side: usize, c: &SpkStepCtl) {
            self.be.mem_mut().write(self.ctl[side], &c.to_bytes()).unwrap();
        }

        /// The mixer's record `[S | conv]` in entry `entry` of a side's ring.
        fn record(&self, side: usize, entry: u32) -> Vec<u8> {
            self.be.mem().read(self.ring[side] + entry as u64 * self.entry_bytes + self.ring_offset, self.g.state_bytes() as usize).unwrap()
        }

        /// One step of `rows` rows on both sides; returns the two outputs.
        fn step(&mut self, rows: u32) -> (Vec<u8>, Vec<u8>) {
            let width = (self.g.conv_channels() + self.g.o_dim()) as usize;
            let u = bf16s(&mut self.rng, rows as usize * width, 1.0);
            let x = bf16s(&mut self.rng, rows as usize * self.d, 1.0);
            let m = self.be.mem_mut();
            m.put_bf16(self.args[0].u, &u).unwrap();
            m.put_bf16(self.args[0].x, &x).unwrap();
            k09::gdp_decode(m, &SpkGdpDecodeArgs { rows, ..self.args[0] }).unwrap();
            decode_factor(m, &SpkGdpDecodeArgs { rows, ..self.args[1] }).unwrap();
            let bytes = rows as usize * self.g.o_dim() as usize * 2;
            (m.read(self.args[0].out, bytes).unwrap(), m.read(self.args[1].out, bytes).unwrap())
        }

        /// What K14 does to the ring fields of both control blocks when row `commit` commits.
        fn commit(&mut self, commit: u32) {
            for side in 0..2 {
                let mut c = self.ctl(side);
                c.prev_ring_base = c.ring_base;
                c.ring_base = (c.ring_base + 1 + commit) % self.entries;
                c.commit_row = commit;
                self.set_ctl(side, &c);
            }
        }

        /// The committed state of the factor side, materialised into a record of its own.
        fn materialized(&mut self, reserved: u32) -> Vec<u8> {
            let m = self.be.mem_mut();
            let out = m.alloc(self.g.state_bytes());
            materialize(m, &SpkGdpDecodeArgs { out, reserved, ..self.args[1] }).unwrap();
            let rec = m.read(out, self.g.state_bytes() as usize).unwrap();
            m.free(out);
            rec
        }
    }

    #[test]
    fn a_factor_ring_decodes_what_the_full_ring_decodes() {
        // K = 2 in the ring of four entries the engine allocates: destinations overlap sources.
        let mut rig = Rig::new(FIXTURE, 4, 7);
        let mut depths = [0u32; 3];
        for step in 0..40u32 {
            let rows = 1 + (rig.rng.next_u64() % 3) as u32;
            let (want, got) = rig.step(rows);
            assert_eq!(got, want, "step {step}: outputs of {rows} rows");
            let commit = (rig.rng.next_u64() % rows as u64) as u32;
            rig.commit(commit);
            depths[commit as usize] += 1;
            // The committed state, materialised, is the full ring's entry at the new base — the
            // recurrent state and the conv window.
            let base = rig.ctl(0).ring_base;
            assert_eq!(rig.materialized(0), rig.record(0, base), "step {step}: state after committing row {commit}");
            // And so is the state of every earlier row of the step.
            for t in 0..=commit {
                let entry = (base + rig.entries - commit + t) % rig.entries;
                assert_eq!(rig.materialized(t + 1), rig.record(0, entry), "step {step}: row {t}");
            }
            // The conv window of the base entry is in place on both sides.
            let conv_at = rig.g.recurrent_bytes() as usize;
            assert_eq!(rig.record(1, base)[conv_at..], rig.record(0, base)[conv_at..]);
        }
        assert!(depths.iter().all(|&n| n > 0), "every chain depth was exercised: {depths:?}");
    }

    #[test]
    fn row_zero_is_stored_in_full_so_k0_rings_are_identical() {
        let mut rig = Rig::new(FIXTURE, 4, 11);
        for _ in 0..9 {
            let (want, got) = rig.step(1);
            assert_eq!(got, want);
            rig.commit(0);
            for entry in 0..4 {
                assert_eq!(rig.record(1, entry), rig.record(0, entry), "entry {entry}");
            }
        }
    }

    #[test]
    fn a_draft_row_writes_only_its_factors() {
        let mut rig = Rig::new(FIXTURE, 4, 3);
        let before: Vec<Vec<u8>> = (0..4).map(|e| rig.record(1, e)).collect();
        rig.step(3);
        let g = rig.g;
        let (head, factors) = ((g.value_dim * g.key_dim * 4) as usize, factor_floats(&g) as usize * 4);
        // Entry 2 is row 0: the full state. Entries 3 and 0 are rows 1 and 2.
        assert_eq!(rig.record(1, 2), rig.record(0, 2));
        for entry in [3u32, 0] {
            let (now, was) = (rig.record(1, entry), &before[entry as usize]);
            for hh in 0..g.heads as usize {
                let block = hh * head..(hh + 1) * head;
                assert_ne!(now[block.start..block.start + factors], was[block.start..block.start + factors], "head {hh}: factors written");
                assert_eq!(now[block.start + factors..block.end], was[block.start + factors..block.end], "head {hh}: the rest untouched");
            }
        }
        // The source entry was read, not written.
        assert_eq!(rig.record(1, 1), before[1]);
    }

    #[test]
    fn in_place_materialisation_restores_a_full_state_ring_entry() {
        let mut rig = Rig::new(FIXTURE, 4, 5);
        rig.step(3);
        rig.commit(2);
        let base = rig.ctl(1).ring_base;
        assert_ne!(rig.record(1, base), rig.record(0, base), "the base entry holds factors");
        let args = SpkGdpDecodeArgs { out: 0, ..rig.args[1] };
        materialize(rig.be.mem_mut(), &args).unwrap();
        assert_eq!(rig.record(1, base), rig.record(0, base));
        // The host zeroes the depth; from here plain K09 and the factor decode agree again.
        let mut c = rig.ctl(1);
        c.commit_row = 0;
        rig.set_ctl(1, &c);
        let mut c0 = rig.ctl(0);
        c0.commit_row = 0;
        rig.set_ctl(0, &c0);
        let (want, got) = rig.step(2);
        assert_eq!(got, want);
        // Only the commit row can be materialised in place.
        rig.commit(1);
        let err = materialize(rig.be.mem_mut(), &SpkGdpDecodeArgs { out: 0, reserved: 1, ..rig.args[1] }).unwrap_err();
        assert!(matches!(err, BackendError::Invalid(m) if m.contains("in place")));
    }

    #[test]
    fn a_padding_entry_stores_nothing() {
        let mut rig = Rig::new(FIXTURE, 4, 9);
        rig.step(3);
        rig.commit(2);
        // The live entry of a batched graph steps …
        rig.step(3);
        let ring: Vec<Vec<u8>> = (0..4).map(|e| rig.record(1, e)).collect();
        // … then its padding repeat runs on the same records with the flag set. Its sources are
        // gone (the live entry overwrote them), so whatever it computes must stay out of the ring.
        let mut c = rig.ctl(1);
        c.flags_in |= SPK_CTL_IN_PADDING;
        rig.set_ctl(1, &c);
        let args = SpkGdpDecodeArgs { rows: 3, ..rig.args[1] };
        decode_factor(rig.be.mem_mut(), &args).unwrap();
        for (e, was) in ring.iter().enumerate() {
            assert_eq!(&rig.record(1, e as u32), was, "entry {e}");
        }
        // The slot goes on as if the padding entry had not run.
        c.flags_in &= !SPK_CTL_IN_PADDING;
        rig.set_ctl(1, &c);
        rig.commit(1);
        let (want, got) = rig.step(2);
        assert_eq!(got, want);
    }

    #[test]
    fn malformed_calls_are_rejected() {
        let mut rig = Rig::new(FIXTURE, 4, 13);
        let args = rig.args[1];
        let m = rig.be.mem_mut();
        // Four rows would overwrite the base entry of a ring of four.
        assert!(decode_factor(m, &SpkGdpDecodeArgs { rows: 4, ..args }).is_err());
        assert!(decode_factor(m, &SpkGdpDecodeArgs { rows: 0, ..args }).is_err());
        assert!(decode_factor(m, &SpkGdpDecodeArgs { rows: 1, slot: 0, ..args }).is_err());
        // A geometry whose factors do not fit a head's block.
        assert!(decode_factor(m, &SpkGdpDecodeArgs { rows: 1, key_dim: 2, value_dim: 2, ..args }).is_err());
        // A depth no step of this ring can have produced.
        let mut c = rig.ctl(1);
        c.commit_row = 3;
        rig.set_ctl(1, &c);
        let m = rig.be.mem_mut();
        assert!(matches!(decode_factor(m, &SpkGdpDecodeArgs { rows: 1, ..args }), Err(BackendError::Invalid(e)) if e.contains("chain depth")));
        assert!(materialize(m, &args).is_err());
        c.commit_row = 1;
        rig.set_ctl(1, &c);
        assert!(
            matches!(materialize(rig.be.mem_mut(), &SpkGdpDecodeArgs { reserved: 3, ..args }), Err(BackendError::Invalid(e)) if e.contains("past the commit row"))
        );
    }
}

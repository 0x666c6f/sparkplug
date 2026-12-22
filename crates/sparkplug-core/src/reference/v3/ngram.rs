//! K18 `ngram_rows`, `ngram_gather` and `ngram_mix`: the n-gram layer.
use super::super::common::invalid;
use super::{elem, offset, tap_sum, Memory, Slot};
use crate::backend_v3::{SpkNgramGatherArgs, SpkNgramMixArgs, SpkNgramRowsArgs, SPK_V3_NGRAM_MAX_HEADS, SPK_V3_NGRAM_MAX_N};
use crate::error::BackendError;
use crate::numerics::{e4m3_to_f32, sigmoid, silu};
use crate::weights::TensorFormat;

pub fn rows(m: &mut dyn Memory, a: &SpkNgramRowsArgs) -> Result<(), BackendError> {
    let (max_n, per_n) = (a.max_n as usize, a.heads_per_n as usize);
    let heads = max_n.saturating_sub(1) * per_n;
    if !(2..=SPK_V3_NGRAM_MAX_N).contains(&max_n) || heads == 0 || heads > SPK_V3_NGRAM_MAX_HEADS || a.head_rows[..heads].contains(&0) {
        return invalid(format!("n-grams of up to {max_n} tokens with {per_n} heads each, of {:?} rows", a.head_rows));
    }
    let slot = Slot::open(m, &a.at)?;
    slot.owns(a.ring_offset, 4 * (max_n as u64 - 1))?;
    let mut context: Vec<u32> = m.u32s(slot.before()? + a.ring_offset, max_n - 1)?.into_iter().map(|t| t ^ a.eos).collect();
    for (r, token) in m.tokens(a.ids, a.at.ctl, a.at.rows)?.into_iter().enumerate() {
        let mut hash = (token as u64).wrapping_mul(a.multipliers[0]);
        let mut at = Vec::with_capacity(heads);
        for (n, before) in context.iter().enumerate() {
            hash ^= (*before as u64).wrapping_mul(a.multipliers[n + 1]);
            at.extend((n * per_n..(n + 1) * per_n).map(|h| hash % a.head_rows[h] + a.head_offsets[h]));
        }
        m.store(a.out + (r * heads * 8) as u64, &at.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        if token == a.eos {
            context.fill(token);
        } else {
            context.rotate_right(1);
            context[0] = token;
        }
        for to in slot.after(r as u32)? {
            m.put_u32s(to + a.ring_offset, &context.iter().map(|t| t ^ a.eos).collect::<Vec<_>>())?;
        }
    }
    Ok(())
}

pub fn gather(m: &mut dyn Memory, a: &SpkNgramGatherArgs) -> Result<(), BackendError> {
    let (e, heads, dim, scale) = (elem(a.elem)?, a.heads as usize, a.table.k as usize, f32::from_bits(a.table.aux as u32));
    if a.table.format != TensorFormat::RawE4M3 as u32 || a.table.bytes != a.table.n as u64 * dim as u64 {
        return invalid("the n-gram table is RAW_E4M3 [rows, dim]");
    }
    for r in 0..a.rows as usize {
        let mut out = Vec::with_capacity(heads * dim);
        for row in m.u64s(a.index + (r * heads * 8) as u64, heads)? {
            if row >= a.table.n as u64 {
                return invalid(format!("n-gram row {row} of {}", a.table.n));
            }
            out.extend(m.bytes(a.table.dev + row * dim as u64, dim)?.into_iter().map(|c| e4m3_to_f32(c) * scale));
        }
        m.put_row(a.out, r, &out, e)?;
    }
    Ok(())
}

pub fn mix(m: &mut dyn Memory, a: &SpkNgramMixArgs) -> Result<(), BackendError> {
    let (e, b, d, taps, dilation) = (elem(a.elem)?, a.branches as usize, a.d_model as usize, a.taps as usize, a.dilation as usize);
    if b == 0 || d == 0 || taps == 0 || dilation == 0 {
        return invalid(format!("{b} streams of {d} through {taps} taps {dilation} tokens apart"));
    }
    let width = b * d;
    let weight = m.f32s(a.weight, 3 * width)?;
    let [keys, queries, input] = [0, 1, 2].map(|i| Some(&weight[i * width..][..width]));
    let conv = m.bf16s(a.conv, width * taps)?;
    let slot = Slot::open(m, &a.at)?;
    let held = (taps - 1) * dilation;
    slot.owns(a.ring_offset, offset(e, held, width))?;
    let mut window = m.elems(slot.before()? + a.ring_offset, held * width, e)?;
    for r in 0..a.at.rows as usize {
        let mut key = m.row(a.kv, r, width + d, e)?;
        let value = key.split_off(width);
        let mut h = m.row(a.streams, r, width, e)?;
        let mut query = h.clone();
        e.rms_norm(&mut key, keys, d, a.eps, 1.0);
        e.rms_norm(&mut query, queries, d, a.eps, 1.0);
        let mut out = Vec::with_capacity(width);
        for (k, q) in key.chunks_exact(d).zip(query.chunks_exact(d)) {
            let g = sigmoid(signed_root(e.dot(k, q) / (d as f32).sqrt()));
            out.extend(value.iter().map(|v| g * v));
        }
        let mut seen = out.clone();
        e.rms_norm(&mut seen, input, d, a.eps, 1.0);
        // The window is read back from the slot at the next step.
        e.round(&mut seen);
        window.extend(seen);
        for (i, (h, o)) in h.iter_mut().zip(&out).enumerate() {
            *h += o + silu(tap_sum(e, &conv[i * taps..][..taps], &window[i..], width * dilation));
        }
        window.drain(..width);
        m.put_row(a.streams, r, &h, e)?;
        for to in slot.after(r as u32)? {
            m.put_elems(to + a.ring_offset, &window, e)?;
        }
    }
    Ok(())
}

/// `sign(a) · √|a|`: the root of nothing less than 10⁻⁶, and nothing at all of zero.
fn signed_root(a: f32) -> f32 {
    if a == 0.0 {
        0.0
    } else {
        a.abs().max(1e-6).sqrt().copysign(a)
    }
}

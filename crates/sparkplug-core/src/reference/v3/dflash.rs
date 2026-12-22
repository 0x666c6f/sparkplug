//! The operations of a DFlash-2 draft block: an attention that is not causal, and K19.
use super::super::common::{dot, invalid};
use super::qkv::KvRows;
use super::{offset, Memory};
use crate::backend_v3::{Elem, SpkAttendBlockArgs, SpkCopyRowsArgs, SpkGroupedConvArgs, SpkSelectDraftsArgs};
use crate::error::BackendError;

const E: Elem = Elem::Bf16;

pub fn attend_block(m: &mut dyn Memory, a: &SpkAttendBlockArgs) -> Result<(), BackendError> {
    let (hq, hkv, hd, rows, stride) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize, a.at.rows as usize, a.stride as usize);
    if hkv == 0 || hq % hkv != 0 || hd == 0 || stride < hq * hd {
        return invalid(format!("{hq} q heads over {hkv} KV heads of {hd} in rows of {stride}"));
    }
    let KvRows { window, layer } = KvRows::open(m, &a.at, a.layer, a.layers, [a.kv_heads, a.head_dim], E)?;
    let reach = if a.window == 0 { u64::MAX } else { a.window as u64 };
    let first = |r: usize| (window.base + r as u64 + 1).saturating_sub(reach);
    let from = first(0);
    let kv = (from..window.base + rows as u64).map(|p| m.elems(window.row(p) + layer, 2 * hkv * hd, E)).collect::<Result<Vec<_>, _>>()?;
    for r in 0..rows {
        // With a window shorter than the block, its first rows are out of a late row's reach as well.
        let seen = &kv[(first(r) - from) as usize..];
        let q = m.elems(a.q + offset(E, r, stride), hq * hd, E)?;
        let mut out = Vec::with_capacity(hq * hd);
        for (h, q) in q.chunks_exact(hd).enumerate() {
            let head = h * hkv / hq * hd;
            let scale = 1.0 / (hd as f32).sqrt();
            let scores: Vec<f32> = seen.iter().map(|kv| dot(q, &kv[head..][..hd]) * scale).collect();
            let mut o = vec![0f32; hd];
            for (p, kv) in E.softmax(&scores).iter().zip(seen) {
                o.iter_mut().zip(&kv[hkv * hd + head..]).for_each(|(o, v)| *o += p * v);
            }
            out.extend(o);
        }
        m.put_row(a.out, r, &out, E)?;
    }
    Ok(())
}

pub fn copy_rows(m: &mut dyn Memory, a: &SpkCopyRowsArgs) -> Result<(), BackendError> {
    if a.width > a.src_stride.min(a.dst_stride) {
        return invalid(format!("{} elements of rows of {}, into rows of {}", a.width, a.src_stride, a.dst_stride));
    }
    for r in 0..a.rows as usize {
        let row = m.bytes(a.src + offset(E, r, a.src_stride as usize), 2 * a.width as usize)?;
        m.store(a.dst + offset(E, r, a.dst_stride as usize), &row)?;
    }
    Ok(())
}

pub fn grouped_conv(m: &mut dyn Memory, a: &SpkGroupedConvArgs) -> Result<(), BackendError> {
    let (rows, taps, d, groups) = (a.rows as usize, a.taps as usize, a.d_model as usize, a.groups as usize);
    if taps == 0 || groups == 0 || d % groups != 0 || (a.dyn_stride as usize) < taps * groups || a.out == a.x {
        return invalid(format!("{taps} taps in {groups} groups on rows of {d}, kernels in rows of {}", a.dyn_stride));
    }
    let base = m.bf16s(a.base, taps * d)?;
    let x = (0..rows).map(|r| m.row(a.x, r, d, E)).collect::<Result<Vec<_>, _>>()?;
    for r in 0..rows {
        let dynamic = m.elems(a.dynamic + offset(E, r, a.dyn_stride as usize), taps * groups, E)?;
        let add = if a.add == 0 { vec![0.0; d] } else { m.row(a.add, r, d, E)? };
        let element = |i: usize| {
            let terms = (0..taps.min(r + 1)).map(|t| (base[t * d + i], dynamic[t * groups + i / (d / groups)], x[r - t][i]));
            terms.fold(0f32, |y, (base, dynamic, x)| y + base * x + dynamic * x) + add[i]
        };
        m.put_row(a.out, r, &(0..d).map(element).collect::<Vec<_>>(), E)?;
    }
    Ok(())
}

pub fn select_drafts(m: &mut dyn Memory, a: &SpkSelectDraftsArgs) -> Result<(), BackendError> {
    let (rows, vocab, rank, top_k) = (a.rows as usize, a.vocab as usize, a.rank as usize, a.top_k as usize);
    let mut ctl = m.ctl(a.ctl)?;
    if rows + 1 > ctl.window_ids.len() || top_k == 0 || top_k > vocab {
        return invalid(format!("{rows} drafts of {top_k} candidates out of {vocab} (a step has room for {})", ctl.window_ids.len() - 1));
    }
    for r in 0..rows {
        let logits = m.f32s(a.logits + (4 * r * vocab) as u64, vocab)?;
        let hidden = m.row(a.hidden, r, rank, E)?;
        let last = ctl.window_ids[r] as usize;
        if last >= vocab {
            return invalid(format!("token {last} in a table of {vocab}"));
        }
        let before = m.row(a.before, last, rank, E)?;
        let mut order: Vec<usize> = (0..vocab).collect();
        // `total_cmp` puts a NaN above every number: it is a poor draft, and no reason to stop.
        order.select_nth_unstable_by(top_k - 1, |&i, &j| logits[j].total_cmp(&logits[i]).then(i.cmp(&j)));
        let mut best: Option<(f32, usize)> = None;
        for &c in &order[..top_k] {
            let after = m.row(a.after, c, rank, E)?;
            let score = logits[c] + before.iter().zip(&hidden).zip(&after).fold(0f32, |s, ((b, h), a)| s + b * h * a);
            if best.is_none_or(|(s, id)| score > s || (score == s && c < id)) {
                best = Some((score, c));
            }
        }
        ctl.window_ids[r + 1] = best.expect("top_k is not zero").1 as u32;
    }
    m.store(a.ctl, &ctl.to_bytes())
}

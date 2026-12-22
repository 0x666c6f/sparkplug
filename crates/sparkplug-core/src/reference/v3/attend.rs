//! K16 over the positions a rule leaves (a window, or the groups of an index), and K18
//! `group_index`, which picks the groups.
use super::super::common::invalid;
use super::super::k15::rope_half;
use super::qkv::KvRows;
use super::{elem, offset, Memory, Slot};
use crate::backend::{SPK_MAX_WINDOW_ROWS, SPK_TREE_ROOT};
use crate::backend_v3::{Elem, SpkAttendV3Args, SpkGroupIndexArgs};
use crate::error::BackendError;
use crate::numerics::sigmoid;

pub fn attend(m: &mut dyn Memory, a: &SpkAttendV3Args) -> Result<(), BackendError> {
    let (hq, hkv, hd) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
    let (e, rows, stride) = (elem(a.elem)?, a.at.rows as usize, a.stride as usize);
    if hkv == 0 || hq % hkv != 0 || hd == 0 || stride < hq * hd {
        return invalid(format!("{hq} q heads over {hkv} KV heads of {hd} in rows of {stride}"));
    }
    let KvRows { mut window, layer } = KvRows::open(m, &a.at, a.layer, a.layers, [a.kv_heads, a.head_dim], e)?;
    if a.tree != 0 {
        if a.at.rows > SPK_MAX_WINDOW_ROWS || a.groups != 0 {
            return invalid(format!("a draft tree has {SPK_MAX_WINDOW_ROWS} rows at most, and no index"));
        }
        let parents = m.u32s(a.tree, rows)?;
        if parents.first() != Some(&SPK_TREE_ROOT) || parents.iter().enumerate().skip(1).any(|(r, &p)| p as usize >= r) {
            return invalid("a draft tree's rows come after their parents, row 0 is the root");
        }
        window.parents = Some(parents);
    }
    // K and V of a position, read when a row first attends to it.
    let mut kept: Vec<Option<Vec<f32>>> = vec![None; window.base as usize + rows];
    let root = (hd as f32).sqrt();
    for r in 0..rows {
        let seen: Vec<usize> = if a.groups != 0 {
            let p = window.base as usize + r;
            in_groups(p, a.group as usize, |n| m.u32s(a.groups + (r * a.group_cap as usize * 4) as u64, n.min(a.group_cap as usize)))?
        } else {
            let reach = if a.window == 0 { u64::MAX } else { a.window as u64 };
            let from = (window.base + window.depth(r) + 1).saturating_sub(reach) as usize;
            let own = (0..rows).filter(|&j| window.sees(r, j) && window.depth(r) - window.depth(j) < reach);
            (from..window.base as usize).chain(own.map(|j| window.base as usize + j)).collect()
        };
        for &p in &seen {
            if kept[p].is_none() {
                kept[p] = Some(m.elems(window.row(p as u64) + layer, 2 * hkv * hd, e)?);
            }
        }
        let kv: Vec<&[f32]> = seen.iter().map(|&p| kept[p].as_deref().expect("read above")).collect();
        let q = m.elems(a.q + offset(e, r, stride), hq * hd, e)?;
        let mut out = Vec::with_capacity(hq * hd);
        for (h, q) in q.chunks_exact(hd).enumerate() {
            let head = h * hkv / hq * hd;
            // The reference model divides by the root, a kernel multiplies by its inverse.
            let scale = |z: f32| if e == Elem::F32 { z / root } else { z * (1.0 / root) };
            let scores: Vec<f32> = kv.iter().map(|kv| scale(e.dot(q, &kv[head..][..hd]))).collect();
            let mut o = vec![0f32; hd];
            for (p, kv) in e.softmax(&scores).iter().zip(&kv) {
                o.iter_mut().zip(&kv[hkv * hd + head..]).for_each(|(o, v)| *o += p * v);
            }
            out.extend(o);
        }
        if a.gate != 0 {
            let gate = m.elems(a.gate + offset(e, r, stride), hq * hd, e)?;
            out.iter_mut().zip(gate).for_each(|(o, g)| *o *= sigmoid(g));
        }
        m.put_row(a.out, r, &out, e)?;
    }
    Ok(())
}

/// The positions of the groups `picked` of a row at `p`, then those after the last complete group.
fn in_groups(p: usize, group: usize, picked: impl FnOnce(usize) -> Result<Vec<u32>, BackendError>) -> Result<Vec<usize>, BackendError> {
    if group == 0 {
        return invalid("groups of no tokens");
    }
    let complete = (p + 1) / group;
    let picked = picked(complete)?;
    if picked.windows(2).any(|w| w[0] >= w[1]) || picked.last().is_some_and(|&g| g as usize >= complete) {
        return invalid(format!("groups {picked:?} for a row that sees {complete}"));
    }
    Ok(picked.iter().flat_map(|&g| g as usize * group..(g as usize + 1) * group).chain(complete * group..p + 1).collect())
}

pub fn group_index(m: &mut dyn Memory, a: &SpkGroupIndexArgs) -> Result<(), BackendError> {
    let (e, heads, dim, group, cap) = (elem(a.elem)?, a.heads as usize, a.dim as usize, a.group as usize, a.group_cap as usize);
    let slot = Slot::open(m, &a.at)?;
    if heads == 0 || dim == 0 || dim % 2 != 0 || group == 0 || a.layer >= a.layers || slot.view.index_keys[0] == 0 {
        return invalid(format!("an index of {heads} heads of {dim} over groups of {group}, layer {} of {}", a.layer, a.layers));
    }
    slot.owns(a.ring_offset, offset(e, group - 1, dim))?;
    let key_at = |g: usize| slot.view.index_keys[0] + offset(e, g * a.layers as usize + a.layer as usize, dim);
    let weight = m.f32s(a.weight, 2 * dim)?;
    let (q_weight, k_weight) = weight.split_at(dim);
    let frequencies = m.f32s(a.inv_freq, dim / 2)?;

    let p0 = slot.p0 as usize;
    let mut open = m.elems(slot.before()? + a.ring_offset, p0 % group * dim, e)?;
    let mut keys = vec![];
    for g in 0..p0 / group {
        keys.extend(m.elems(key_at(g), dim, e)?);
    }
    for r in 0..a.at.rows as usize {
        let p = p0 + r;
        let mut q = m.row(a.qk, r, (heads + 1) * dim, e)?;
        open.extend(q.split_off(heads * dim));
        if open.len() == group * dim {
            let mut key: Vec<f32> = (0..dim).map(|i| open.iter().skip(i).step_by(dim).sum::<f32>() / group as f32).collect();
            e.rms_norm(&mut key, Some(k_weight), dim, a.eps, 1.0);
            rope_half(&mut key, (p + 1 - group) as u64, &frequencies);
            m.put_elems(key_at(p / group), &key, e)?;
            // What a later launch reads back is what this one scores.
            e.round(&mut key);
            keys.extend(key);
            open.clear();
        }
        e.rms_norm(&mut q, Some(q_weight), dim, a.eps, 1.0);
        q.chunks_exact_mut(dim).for_each(|head| rope_half(head, p as u64, &frequencies));
        let root = (dim as f32).sqrt();
        let score = |key: &[f32]| q.chunks_exact(dim).map(|head| e.dot(head, key).max(0.0)).sum::<f32>() / root;
        let mut picked = best(&keys.chunks_exact(dim).map(score).collect::<Vec<_>>(), cap);
        picked.resize(cap, u32::MAX);
        m.put_u32s(a.groups + (r * cap * 4) as u64, &picked)?;

        let mut left = open.clone();
        left.resize((group - 1) * dim, 0.0);
        for to in slot.after(r as u32)? {
            m.put_elems(to + a.ring_offset, &left, e)?;
        }
    }
    Ok(())
}

/// The best `cap` groups, in ascending order; of equal ones the older.
fn best(scores: &[f32], cap: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
    order.truncate(cap);
    order.sort_unstable();
    order
}

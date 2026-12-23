//! K05 `router_topk`: router scores, top-k, adaptive pruning, weights and route grouping.
use super::common::{invalid, larger_first, read_ctl, selected_rows, write_ctl, Matrix};
use super::Mem;
use crate::backend::{entry_count, SpkRouterArgs, SpkStepCtl};
use crate::error::BackendError;
use crate::geometry::GroupsLayout;
use crate::numerics::sigmoid;

/// Selection for one row: `(expert id or −1, weight)` per slot, in selection order.
///
/// The device's rules for a NaN (k05_router.cu, `k_router_select`): as a key it is −∞. As a weight it has rank 0, since
/// none is larger, and the mass is then a NaN as well: `min_k` alone decides who stays.
pub fn select(logits: &[f32], bias: &[f32], top_k: usize, prune: bool, min_k: usize, cum_mass: f32, routed_scale: f32) -> Vec<(i32, f32)> {
    let keys = logits.iter().zip(bias).map(|(&l, b)| sigmoid(l) + b);
    let keys: Vec<f32> = keys.map(|k| if k.is_nan() { f32::NEG_INFINITY } else { k }).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| larger_first(keys[a], keys[b]).then(a.cmp(&b)));
    let chosen = &order[..top_k];
    let mut routes: Vec<(i32, f32)> = chosen.iter().map(|&e| (e as i32, sigmoid(logits[e]))).collect();
    if prune {
        // A route's rank: how many have more weight, or as much and a lower id.
        let ahead = |a: &(i32, f32), b: &(i32, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
        let ranks: Vec<usize> = routes.iter().map(|b| routes.iter().filter(|a| ahead(a, b)).count()).collect();
        let mut by_rank: Vec<usize> = (0..top_k).collect();
        by_rank.sort_by_key(|&slot| ranks[slot]);
        let total: f32 = routes.iter().map(|r| r.1).sum();
        let mut before = 0.0f32;
        for slot in by_rank {
            let w = routes[slot].1;
            let keep = ranks[slot] < min_k || before / total < cum_mass;
            before += w;
            if !keep {
                routes[slot] = (-1, 0.0);
            }
        }
    }
    let kept: f32 = routes.iter().filter(|r| r.0 >= 0).map(|r| r.1).sum();
    for r in routes.iter_mut().filter(|r| r.0 >= 0) {
        r.1 = r.1 / kept * routed_scale;
    }
    routes
}

pub fn router_topk(m: &mut Mem, a: &SpkRouterArgs) -> Result<(), BackendError> {
    let e = a.gate.n as usize;
    let k = a.top_k as usize;
    if k == 0 || k > e {
        return invalid("router top_k must be in 1..=n_experts");
    }
    let rows = selected_rows(m, a.rows, a.row_sel, a.ctl)?;
    let bias = m.f32s(a.bias, e)?;
    let gate = if a.logits_in == 0 { Some(Matrix::load(m, &a.gate)?) } else { None };
    let mut all: Vec<(usize, Vec<(i32, f32)>)> = vec![];
    for &r in &rows {
        let logits = match &gate {
            Some(g) => {
                let x = m.bf16(a.x + (r * g.k() * 2) as u64, g.k())?;
                let mut l = vec![0.0; e];
                g.matvec(&x, &mut l);
                l
            }
            None => m.f32s(a.logits_in + (r * e * 4) as u64, e)?,
        };
        if a.logits != 0 {
            m.put_f32(a.logits + (r * e * 4) as u64, &logits)?;
        }
        let routes = select(&logits, &bias, k, a.prune != 0, a.min_k as usize, a.cum_mass, a.routed_scale);
        m.put_i32(a.ids + (r * k * 4) as u64, &routes.iter().map(|x| x.0).collect::<Vec<_>>())?;
        m.put_f32(a.weights + (r * k * 4) as u64, &routes.iter().map(|x| x.1).collect::<Vec<_>>())?;
        all.push((r, routes));
    }
    if a.ctl != 0 {
        let entries = entry_count(a.rows, a.entry_rows)?;
        let window = (a.rows / entries) as usize;
        for b in 0..entries as usize {
            let at = a.ctl + (b * SpkStepCtl::BYTES) as u64;
            let mut c = read_ctl(m, at)?;
            let routes = all.iter().filter(|(r, _)| r / window == b);
            c.active_routes += routes.map(|(_, rt)| rt.iter().filter(|x| x.0 >= 0).count() as u32).sum::<u32>();
            write_ctl(m, at, &c)?;
        }
    }
    if a.groups != 0 {
        write_groups(m, a.groups, e, a.rows, k, &all)?;
    }
    Ok(())
}

/// Groups routes by expert: distinct experts in increasing id order, each with its
/// `(token, slot, weight)` entries in (token, slot) order; ids out of range and zero weights dropped.
fn write_groups(m: &mut Mem, at: u64, e: usize, rows: u32, k: usize, all: &[(usize, Vec<(i32, f32)>)]) -> Result<(), BackendError> {
    let lay = GroupsLayout::new(e as u32, rows, k as u32);
    let mut per: Vec<Vec<(i32, i32, f32)>> = vec![vec![]; e];
    for (r, routes) in all {
        for (s, &(id, w)) in routes.iter().enumerate() {
            if id >= 0 && (id as usize) < e && w != 0.0 {
                per[id as usize].push((*r as i32, s as i32, w));
            }
        }
    }
    let (mut experts, mut counts, mut tokens, mut slots, mut weights) = (vec![], vec![], vec![], vec![], vec![]);
    for (id, list) in per.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
        experts.push(id as i32);
        counts.push(list.len() as i32);
        for &(t, s, w) in list {
            tokens.push(t);
            slots.push(s);
            weights.push(w);
        }
    }
    m.put_i32(at, &[experts.len() as i32])?;
    m.put_i32(at + lay.expert_off(), &experts)?;
    m.put_i32(at + lay.count_off(), &counts)?;
    m.put_i32(at + lay.token_off(), &tokens)?;
    m.put_i32(at + lay.slot_off(), &slots)?;
    m.put_f32(at + lay.weight_off(), &weights)?;
    Ok(())
}

/// Reads a `Groups` record back: `(expert, [(token, slot, weight)])`.
/// Routes grouped by expert: `(expert, [(token, slot, weight)])`.
pub type RouteGroups = Vec<(usize, Vec<(usize, usize, f32)>)>;

pub fn read_groups(m: &Mem, at: u64, e: usize, rows: u32, k: usize) -> Result<RouteGroups, BackendError> {
    let lay = GroupsLayout::new(e as u32, rows, k as u32);
    let size = m.i32s(at, 1)?[0] as usize;
    if size > lay.limit as usize {
        return invalid("Groups size exceeds its limit");
    }
    let experts = m.i32s(at + lay.expert_off(), size)?;
    let counts = m.i32s(at + lay.count_off(), size)?;
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    let tokens = m.i32s(at + lay.token_off(), total)?;
    let slots = m.i32s(at + lay.slot_off(), total)?;
    let weights = m.f32s(at + lay.weight_off(), total)?;
    let mut out = vec![];
    let mut o = 0;
    for i in 0..size {
        let c = counts[i] as usize;
        out.push((experts[i] as usize, (o..o + c).map(|j| (tokens[j] as usize, slots[j] as usize, weights[j])).collect()));
        o += c;
    }
    Ok(out)
}

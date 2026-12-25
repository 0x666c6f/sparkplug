//! K11 `dsa_index`: KV-row and indexer-key append; indexer scoring and top-k (CUDA_KERNELS.md K11).
use super::common::{fp8_dequant, fp8_quant, invalid, larger_first, layer_norm, read_ctl, selected_rows, Matrix};
use super::Mem;
use crate::backend::{SpkDsaIndexArgs, SpkSlotView, SPK_DSA_APPEND, SPK_DSA_EXTEND, SPK_DSA_EXTRA, SPK_DSA_PACKED_NORMS, SPK_DSA_TOPK};
use crate::error::BackendError;
use crate::geometry::{index_key_bytes, kv_row_bytes};

/// Encodes one KV row: key codes, value codes, key scales, value scales (per 128-group).
pub fn encode_kv_row(k: &[f32], v: &[f32]) -> Vec<u8> {
    let hd = k.len();
    let (mut kc, mut vc, mut ks, mut vs) = (vec![], vec![], vec![], vec![]);
    for g in (0..hd).step_by(128) {
        let e = (g + 128).min(hd);
        let (c, s) = fp8_quant(&k[g..e]);
        kc.extend(c);
        ks.push(s);
        let (c, s) = fp8_quant(&v[g..e]);
        vc.extend(c);
        vs.push(s);
    }
    let mut out = kc;
    out.extend(vc);
    out.extend(ks.iter().chain(&vs).flat_map(|s| s.to_le_bytes()));
    out
}

/// Decodes one KV row into (key, value).
pub fn decode_kv_row(row: &[u8], hd: usize) -> (Vec<f32>, Vec<f32>) {
    let ng = hd.div_ceil(128);
    let sc = |i: usize| f32::from_le_bytes(row[2 * hd + 4 * i..2 * hd + 4 * i + 4].try_into().unwrap());
    let (mut k, mut v) = (vec![], vec![]);
    for g in 0..ng {
        let (a, e) = (g * 128, ((g + 1) * 128).min(hd));
        k.extend(fp8_dequant(&row[a..e], sc(g)));
        v.extend(fp8_dequant(&row[hd + a..hd + e], sc(ng + g)));
    }
    (k, v)
}

fn slot(m: &Mem, at: u64) -> Result<SpkSlotView, BackendError> {
    if at == 0 {
        return invalid("DSA needs the active-slot record");
    }
    Ok(SpkSlotView::from_bytes(&m.read(at, SpkSlotView::BYTES)?))
}

/// `SPK_DSA_EXTEND` for one entry: the KV row of draft pass `start_position + 1`, and the commit row's
/// selection with the drafts' positions behind it.
fn extend(m: &mut Mem, a: &SpkDsaIndexArgs, sv: &SpkSlotView) -> Result<(), BackendError> {
    let (hd, topk, drafts) = (a.head_dim as usize, a.topk as usize, a.start_position + 1);
    let ctl = read_ctl(m, a.ctl)?;
    if a.ops != SPK_DSA_EXTEND || a.rows != 1 || a.from_ctl != 1 || drafts > SPK_DSA_EXTRA as u64 || ctl.commit_row >= a.window {
        return invalid("SPK_DSA_EXTEND takes the commit row of one window and a draft's position");
    }
    let (l, p) = (a.kv_layer as usize, ctl.position + a.start_position);
    if l >= sv.kv_layers as usize {
        return invalid("kv_layer out of range");
    }
    if p >= sv.capacity_tokens {
        return invalid("position beyond the slot's capacity");
    }
    let (q, w) = (a.q_heads as usize * hd, (a.q_heads as usize + 2) * hd);
    let qkv = m.bf16(a.qkv, w)?;
    let at = if sv.page_table == 0 { p } else { super::paged::record(m, sv, p)? };
    m.write(sv.kv_rows[l] + at * kv_row_bytes(a.head_dim) as u64, &encode_kv_row(&qkv[q..q + hd], &qkv[q + hd..]))?;
    let mut sel = m.i32s(a.x + (ctl.commit_row as usize * topk * 4) as u64, topk)?;
    sel.truncate(ctl.position.min(topk as u64) as usize);
    sel.extend((0..drafts).map(|i| (ctl.position + i) as i32));
    sel.resize(topk + SPK_DSA_EXTRA as usize, -1);
    m.put_i32(a.sel, &sel)
}

pub fn dsa_index(m: &mut Mem, a: &SpkDsaIndexArgs) -> Result<(), BackendError> {
    dsa_rows(m, a, None)
}

/// K11 with, for a draft tree, the window rows each row sees: bit `j` of `attend[r]` stands for the
/// position window row `j` was appended at. Without it row `r` sees every position up to its own.
pub(super) fn dsa_rows(m: &mut Mem, a: &SpkDsaIndexArgs, attend: Option<&[u64]>) -> Result<(), BackendError> {
    let sv = slot(m, a.slot)?;
    if a.ops & SPK_DSA_EXTEND != 0 {
        return extend(m, a, &sv);
    }
    if sv.page_table != 0 {
        // The record says where a position's rows lie (ADR-017 §4). A draft tree has no such form yet.
        return match attend {
            None => super::paged::dsa_index_tabled(m, a, &sv),
            Some(_) => invalid("a draft tree does not read through a page table"),
        };
    }
    let l = a.kv_layer as usize;
    if l >= sv.kv_layers as usize {
        return invalid("kv_layer out of range");
    }
    let (hd, qh, ih, idim) = (a.head_dim as usize, a.q_heads as usize, a.idx_heads as usize, a.idx_dim as usize);
    let d = a.wk_wp.k as usize;
    let kvb = kv_row_bytes(a.head_dim) as u64;
    let ikb = index_key_bytes(a.idx_dim) as u64;
    // From the control block, `start_position` is an offset (0 in the trunk; `j − 1` in draft pass j).
    let base = if a.from_ctl != 0 { read_ctl(m, a.ctl)?.position + a.start_position } else { a.start_position };
    let rows = selected_rows(m, a.rows, a.row_sel, a.ctl)?;
    let qkv_w = qh * hd + 2 * hd;
    if a.ops & SPK_DSA_APPEND != 0 {
        let wkp = Matrix::load(m, &a.wk_wp)?;
        if wkp.n() != idim + ih {
            return invalid("wk_wp must have idx_dim + idx_heads rows");
        }
        // Weight then bias: contiguous per norm in the trunk, `d + idim` apart in the MTP block's tensor.
        let packed = a.ops & SPK_DSA_PACKED_NORMS != 0;
        let (qb, kb) = if packed { (d + idim, d + idim) } else { (d, idim) };
        let (qn_w, qn_b) = (m.bf16(a.q_norm, d)?, m.bf16(a.q_norm + 2 * qb as u64, d)?);
        let (kn_w, kn_b) = (m.bf16(a.k_norm, idim)?, m.bf16(a.k_norm + 2 * kb as u64, idim)?);
        for &r in &rows {
            let p = base + r as u64;
            if p >= sv.capacity_tokens {
                return invalid("position beyond the slot's capacity");
            }
            let qkv = m.bf16(a.qkv + (r * qkv_w * 2) as u64, qkv_w)?;
            let row = encode_kv_row(&qkv[qh * hd..qh * hd + hd], &qkv[qh * hd + hd..]);
            m.write(sv.kv_rows[l] + p * kvb, &row)?;
            let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
            let mut kw = vec![0.0; idim + ih];
            wkp.matvec_lanes64(&x, &mut kw);
            let key = layer_norm(&kw[..idim], &kn_w, &kn_b, 1e-6);
            let (codes, s) = fp8_quant(&key);
            let mut rec = codes;
            rec.extend(s.to_le_bytes());
            m.write(sv.index_keys[l] + p * ikb, &rec)?;
            let hs = 1.0 / ((idim as f32).sqrt() * (ih as f32).sqrt());
            let hw: Vec<f32> = kw[idim..].iter().map(|v| v * hs).collect();
            m.put_f32(a.head_w + (r * ih * 4) as u64, &hw)?;
            m.put_bf16(a.x_ln + (r * d * 2) as u64, &layer_norm(&x, &qn_w, &qn_b, 1e-6))?;
        }
    }
    if a.ops & SPK_DSA_TOPK != 0 {
        let topk = a.topk as usize;
        for &r in &rows {
            let p = base + r as u64;
            let q = m.bf16(a.q_idx + (r * ih * idim * 2) as u64, ih * idim)?;
            let hw = m.f32s(a.head_w + (r * ih * 4) as u64, ih)?;
            let end = p as usize + 1;
            // The positions the row sees, in increasing order.
            let visible: Vec<usize> = (0..end).filter(|&s| attend.is_none_or(|t| s < base as usize || t[r] >> (s - base as usize) & 1 == 1)).collect();
            let mut sel: Vec<i32> = if visible.len() <= topk {
                visible.iter().map(|&s| s as i32).collect()
            } else {
                let keys = m.read(sv.index_keys[l], end * ikb as usize)?;
                let mut scored: Vec<(f32, usize)> = visible
                    .into_iter()
                    .map(|s| {
                        let rec = &keys[s * ikb as usize..(s + 1) * ikb as usize];
                        let sc = f32::from_le_bytes(rec[idim..idim + 4].try_into().unwrap());
                        let key = fp8_dequant(&rec[..idim], sc);
                        let score = (0..ih).map(|h| hw[h] * q[h * idim..(h + 1) * idim].iter().zip(&key).map(|(x, y)| x * y).sum::<f32>().max(0.0)).sum();
                        (score, s)
                    })
                    .collect();
                // Highest scores first, NaNs last; ties go to the higher position (k11_dsa.cu, `okey`).
                scored.sort_by(|x, y| larger_first(x.0, y.0).then(y.1.cmp(&x.1)));
                let mut s: Vec<i32> = scored[..topk].iter().map(|v| v.1 as i32).collect();
                s.sort_unstable();
                s
            };
            sel.resize(topk, -1);
            m.put_i32(a.sel + (r * topk * 4) as u64, &sel)?;
        }
    }
    Ok(())
}

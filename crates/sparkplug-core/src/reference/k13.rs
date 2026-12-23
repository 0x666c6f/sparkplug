//! K13 `head_screen`: LM head — Q2 screen + exact rescore, or the full INT4-g32 head; draft head,
//! in full or through its own Q2 screen ([`draft_screen`], lever L1).
use super::common::{invalid, larger_first, read_ctl, selected_rows, write_ctl, Matrix};
use super::Mem;
use crate::backend::*;
use crate::error::BackendError;
use crate::layouts::{int4_decode, int4_stride, q2_decode, GroupMatrix};
use crate::numerics::round_f16;
use crate::sampled_drafts::{draft_dist, draw_draft, store_draft, Draft};
use crate::weights::TensorFormat;

pub fn head(m: &mut Mem, a: &SpkHeadArgs) -> Result<(), BackendError> {
    if a.reserved == SPK_M2_HEAD_DRAFT && a.ops & SPK_HEAD_SCREEN != 0 {
        return draft_screen(m, a);
    }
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
                m.put_u32(a.argmax_out + r as u64 * stride_or_4(a.argmax_stride), &[id])?;
            }
        }
    }
    if a.ops & (SPK_HEAD_SCREEN | SPK_HEAD_RESCORE) != 0 {
        if a.q2_codes.dev == 0 || a.q2_params.dev == 0 {
            return invalid("Q2 screen requested without screen tensors");
        }
        // The screen's weights are a table of the artifact: decoded once while it is read-only.
        let (codes, params) = (a.q2_codes, a.q2_params);
        if codes.bytes < v as u64 * d as u64 / 4 || params.bytes < v as u64 * d as u64 / 16 {
            return invalid("Q2 screen: the tensors are shorter than the head's shape");
        }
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
                // No exact logit shows it, since a NaN is no candidate.
                fault |= approx.iter().any(|l| l.is_nan());
                let mut cands = candidates(&approx, a.margin, a.min_rank as usize);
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

/// The head rows that get their exact logits: the best `min_rank` and all within `margin` of the best, in the order of
/// their approximate logits, ties by id. A NaN is not among them and has no rank; without a number there are none
/// (k13_screen.cu, `k_head_collect` and `k_head_order`).
fn candidates(approx: &[f32], margin: f32, min_rank: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..approx.len()).filter(|&i| !approx[i].is_nan()).collect();
    order.sort_by(|&p, &q| larger_first(approx[p], approx[q]).then(p.cmp(&q)));
    let Some(&best) = order.first() else { return order };
    let threshold = approx[best] - margin;
    let n = order.iter().enumerate().take_while(|&(rank, &i)| rank < min_rank || approx[i] >= threshold).count();
    order.truncate(n);
    order
}

// ---- The draft-head screen (lever L1) -------------------------------------------------------
//
// The drafter picks its proposal greedily from the draft head (`[44,800 × 3,072]` INT4-g32 for
// NemoChonk-Nano: 79.6 MB a draft). The screen streams the head's Q2 copy instead (34.4 MB of
// codes, 8.6 MB of parameters) and takes the argmax of the exact INT4 logits of the rows whose
// approximate logit is within a margin of the best. Per row of activations, with
// `approx[i] = Σ_c q2(i, c) · fp16(x[c])`:
//
// 1. `best = max approx`; the candidates of level `j` are the rows with
//    `approx ≥ best − margin_j`, for `margin_j = margin · (1, ½, ¼, ⅛, 1⁄16, 0)`;
// 2. the level is the first whose candidates number at most `cap`; if even the last has more
//    (a tie of more than `cap` rows), its `cap` lowest ids;
// 3. the candidates, in ascending id order, get their exact logits (the INT4 head's numbers) and
//    the pick is the largest, ties to the lower id, through the shortlist if there is one.
//
// Unlike the LM head's screen there is no rank floor, no sort and no overflow: the margin shrinks
// until the candidates fit. A proposal the screen gets wrong is a draft verification rejects; the
// emitted tokens never depend on it. No candidate (every approximate logit NaN) proposes
// `SPK_NO_DRAFT` and raises `NUMERIC_FAULT`, as does a non-finite exact logit. `ctl.cand_count[]`
// is the trunk's and is not touched. The device's `spk_m2_draft_head_screen`
// (sparkplug-cuda `kernels/l1_draft_screen.cu`) is held to this definition by `tests/m2_l1.rs`.

/// Rows of activations one draft-screen call takes (`SPK_M2_SCREEN_ROWS`).
pub const DRAFT_SCREEN_ROWS: u32 = 4;
/// Blocks of the device's screen kernel, and floats of kernel scratch after each row of `approx`
/// (`SPK_M2_SCREEN_BLOCKS`): row `r` of `approx` starts at `r · (v + DRAFT_SCREEN_BLOCKS)`.
pub const DRAFT_SCREEN_BLOCKS: u32 = SPK_M2_SCREEN_BLOCKS;
/// Margin levels of the rule (`SPK_M2_SCREEN_LEVELS`).
pub const DRAFT_SCREEN_LEVELS: usize = 6;
/// Largest candidate cap (`SPK_M2_SCREEN_CAP`).
pub const DRAFT_SCREEN_CAP: u32 = 512;
/// Largest head the device takes: `[65,536 × 4,096]` (`SPK_M2_SCREEN_MAX_VOCAB`, `…_MAX_D`).
pub const DRAFT_SCREEN_MAX_VOCAB: u32 = 65_536;
pub const DRAFT_SCREEN_MAX_D: u32 = 4096;

/// The margins of the rule's levels.
pub fn margins(margin: f32) -> [f32; DRAFT_SCREEN_LEVELS] {
    [1.0, 0.5, 0.25, 0.125, 0.0625, 0.0].map(|f| margin * f)
}

/// Steps 1 and 2 of the rule: `(level, candidate ids in ascending order)`.
pub fn select(approx: &[f32], margin: f32, cap: usize) -> (usize, Vec<u32>) {
    // NaN is never the best and never a candidate.
    let best = approx.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let passes = |level: usize| {
        let threshold = best - margins(margin)[level];
        approx.iter().enumerate().filter(move |(_, v)| **v >= threshold).map(|(i, _)| i as u32)
    };
    let level = (0..DRAFT_SCREEN_LEVELS).find(|&l| passes(l).count() <= cap).unwrap_or(DRAFT_SCREEN_LEVELS - 1);
    (level, passes(level).take(cap).collect())
}

/// The exact logit of head row `r`: `Σ_g scale[r, g] · Σ_{c ∈ g} q[r, c] · x[c]`, every sum in
/// column order from zero — the full head's number (`GroupMatrix::matvec`).
pub fn exact_logit(w: &GroupMatrix, r: usize, x: &[f32]) -> f32 {
    let groups = w.k / 32;
    let mut total = 0.0f32;
    for g in 0..groups {
        let mut acc = 0.0f32;
        for c in g * 32..g * 32 + 32 {
            acc += w.q[r * w.k + c] * x[c];
        }
        total += w.scale[r * groups + g] * acc;
    }
    total
}

/// The pick among candidates with exact logits `exact`: the largest, ties to the earlier one; a
/// NaN never wins a comparison, so a NaN in first place stays (K13's argmax).
fn pick(exact: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..exact.len() {
        if exact[i] > exact[best] {
            best = i;
        }
    }
    best
}

/// The draft-head screen: K13 with `reserved == SPK_M2_HEAD_DRAFT` and `SPK_HEAD_SCREEN`.
///
/// Reads `a.x` (BF16 `[rows, d]`); writes `a.approx` (FP32, `v` logits per row at a pitch of
/// `v + DRAFT_SCREEN_BLOCKS`), `a.cand_ids` and `a.cand_logits` (`[rows, cap]`, the ids ended by
/// `SPK_NO_DRAFT` when fewer than `cap`), and `a.argmax_out[row]`.
pub fn draft_screen(m: &mut Mem, a: &SpkHeadArgs) -> Result<(), BackendError> {
    let (v, d) = (a.head.n as usize, a.head.k as usize);
    if a.ops & SPK_HEAD_SCREEN == 0 || a.ops & SPK_HEAD_FULL != 0 {
        return invalid("draft head screen: ops must ask for the screen and not for the full head");
    }
    if a.head.format != TensorFormat::Int4G32T16 as u32
        || a.q2_codes.format != TensorFormat::Q2G64Codes as u32
        || a.q2_params.format != TensorFormat::Q2G64Params as u32
    {
        return invalid("draft head screen: needs an INT4-g32 head and its Q2 codes and parameters");
    }
    if v == 0 || v % 16 != 0 || d == 0 || d % 64 != 0 || v as u32 > DRAFT_SCREEN_MAX_VOCAB || d as u32 > DRAFT_SCREEN_MAX_D {
        return invalid(format!("draft head screen: head [{v} × {d}] (rows in 16s up to {DRAFT_SCREEN_MAX_VOCAB}, columns in 64s up to {DRAFT_SCREEN_MAX_D})"));
    }
    let head_bytes = (v / 16) as u64 * int4_stride(d as u64);
    if a.head.dev == 0 || a.head.bytes < head_bytes || a.head.stride_bytes != int4_stride(d as u64) {
        return invalid("draft head screen: the head tensor does not match its shape");
    }
    let (codes_bytes, params_bytes) = (v as u64 * d as u64 / 4, v as u64 * d as u64 / 16);
    if a.q2_codes.dev == 0 || a.q2_params.dev == 0 || a.q2_codes.bytes < codes_bytes || a.q2_params.bytes < params_bytes {
        return invalid("draft head screen: the Q2 tensors do not match the head's shape");
    }
    let (rows, cap) = (a.rows as usize, a.cap as usize);
    if rows == 0 || a.rows > DRAFT_SCREEN_ROWS || cap == 0 || a.cap > DRAFT_SCREEN_CAP || a.row_sel != SPK_ROWS_ALL {
        return invalid(format!("draft head screen: {rows} rows, cap {cap} (1..={DRAFT_SCREEN_ROWS} rows, cap 1..={DRAFT_SCREEN_CAP}, all rows)"));
    }
    if !(a.margin >= 0.0 && a.margin.is_finite()) {
        return invalid(format!("draft head screen: margin {}", a.margin));
    }
    if a.x == 0 || a.approx == 0 || a.cand_ids == 0 || a.cand_logits == 0 || a.argmax_out == 0 {
        return invalid("draft head screen: needs x, the approx scratch, the candidate buffers and an output");
    }
    let output = a.draft_control()?;
    let w = int4_decode(&m.read(a.head.dev, head_bytes as usize)?, v, d);
    // The Q2 copy is a table of the program: decoded once while it is read-only, as the LM head's.
    let (codes, params) = (a.q2_codes, a.q2_params);
    let q2 = m.memo(&[(codes.dev, codes_bytes), (params.dev, params_bytes)], ((v as u64) << 32) | d as u64, |m| {
        Ok(q2_decode(&m.read(codes.dev, codes_bytes as usize)?, &m.read(params.dev, params_bytes as usize)?, v, d))
    })?;
    let shortlist = if a.shortlist != 0 { Some(m.u32s(a.shortlist, v)?) } else { None };
    let pitch = v + DRAFT_SCREEN_BLOCKS as usize;
    let mut fault = false;
    for r in 0..rows {
        let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
        // The tensor core takes FP16 operands.
        let xh: Vec<f32> = x.iter().map(|&v| round_f16(v)).collect();
        let approx: Vec<f32> = (0..v).map(|i| q2[i * d..(i + 1) * d].iter().zip(&xh).map(|(p, q)| p * q).sum()).collect();
        m.put_f32(a.approx + (r * pitch * 4) as u64, &approx)?;
        let (_, mut ids) = select(&approx, a.margin, cap);
        let exact: Vec<f32> = ids.iter().map(|&i| exact_logit(&w, i as usize, &x)).collect();
        fault |= ids.is_empty() || exact.iter().any(|l| !l.is_finite());
        let best = (!ids.is_empty()).then(|| pick(&exact));
        let through = |id: u32| shortlist.as_ref().map_or(id, |s| s[id as usize]);
        let mut token = best.map_or(SPK_NO_DRAFT, |i| through(ids[i]));
        if let Some((addr, j)) = output {
            let mut ctl = read_ctl(m, addr)?;
            if ctl.flags_in & CTL_IN_DRAFT_CONFIDENCE != 0 {
                ctl.draft_confidence[j] = best.filter(|_| !fault).map_or(0.0, |i| {
                    let sum: f32 = exact.iter().map(|x| (x - exact[i]).exp()).sum();
                    sum.recip()
                });
                write_ctl(m, addr, &ctl)?;
            }
        }
        if let Some((addr, j)) = output.filter(|_| a.ops & SPK_HEAD_DRAW != 0) {
            let mut ctl = read_ctl(m, addr)?;
            if ctl.draft_records != 0 && ctl.draft_temperature > 0.0 {
                // A sampled draft (`sampled_drafts`), with what it was drawn from; of a row without numbers,
                // the best token as before, which no row is coupled to.
                let cands: Vec<(u32, f32)> = ids.iter().zip(&exact).map(|(&id, &l)| (through(id), l)).collect();
                let sound = best.is_some() && exact.iter().all(|l| l.is_finite());
                let dist = if sound { draft_dist(cands.into_iter(), ctl.draft_temperature, ctl.min_p) } else { vec![] };
                if !dist.is_empty() {
                    token = draw_draft(&dist, ctl.request_seed, ctl.position + 1 + j as u64);
                }
                store_draft(&mut ctl, j, &Draft { token, dist }, |at, bytes| m.write(at, bytes))?;
                write_ctl(m, addr, &ctl)?;
            }
        }
        m.put_f32(a.cand_logits + (r * cap * 4) as u64, &exact)?;
        if ids.len() < cap {
            ids.push(SPK_NO_DRAFT);
        }
        m.put_u32(a.cand_ids + (r * cap * 4) as u64, &ids)?;
        m.put_u32(a.argmax_out + r as u64 * stride_or_4(a.argmax_stride), &[token])?;
    }
    if fault && a.ctl != 0 {
        let mut ctl = read_ctl(m, a.ctl)?;
        ctl.flags_out |= CTL_NUMERIC_FAULT;
        write_ctl(m, a.ctl, &ctl)?;
    }
    Ok(())
}

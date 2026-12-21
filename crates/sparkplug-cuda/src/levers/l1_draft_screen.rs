//! L1 — a Q2 screen for the draft head (ROADMAP.md §5 item 7; the P-13 screen, draft variant).
//!
//! The drafter picks its proposal greedily from the draft head, `[44,800 × 3,072]` INT4-g32 for
//! NemoChonk-Nano: 79.6 MB streamed per draft step for one argmax. The screen streams a 2-bit
//! copy instead (34.4 MB of codes and 8.6 MB of parameters), keeps the rows whose approximate
//! logit is within a margin of the best, and takes the argmax of their exact INT4 logits.
//!
//! # The copy
//!
//! `Q2G64_CODES` / `Q2G64_PARAMS` (WEIGHT_FORMAT.md §6.7) of the draft head. The artifact carries
//! the Q2 screen of the LM head only, so this one is built at load time from the draft head's
//! INT4 tiles by [`build_q2`] — the converter's row search, held to it byte for byte by a test.
//!
//! # The rule
//!
//! Per row of activations, with `approx[i] = Σ_c q2(i, c) · fp16(x[c])`:
//!
//! 1. `best = max approx`; the candidates of level `j` are the rows with
//!    `approx ≥ best − margin_j`, for `margin_j = margin · (1, ½, ¼, ⅛, 1⁄16, 0)`;
//! 2. the level is the first whose candidates number at most `cap`; if even the last has more
//!    (a tie of more than `cap` rows), its `cap` lowest ids;
//! 3. the candidates, in ascending id order, get their exact logits — the INT4 head's numbers,
//!    bit for bit those of the full head — and the pick is the largest, ties to the lower id,
//!    through the shortlist if there is one.
//!
//! This differs from the trunk's screen (K13) where a greedy drafter lets it be simpler: no rank
//! floor, no sort, and no overflow to report — the margin shrinks until the candidates fit, so
//! the call never asks for a second pass. A proposal that the screen gets wrong is a draft the
//! verification rejects; the emitted tokens do not depend on it.
//!
//! No candidates (every approximate logit is NaN) proposes nothing (`SPK_NO_DRAFT`) and raises
//! `NUMERIC_FAULT`, as does a non-finite exact logit. `ctl.cand_count[]` is the trunk's and is
//! not touched: the candidate list ends at `cap` entries or at an `SPK_NO_DRAFT`.
use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::layouts::{int4_decode, int4_stride, q2_decode, q2_pos, GroupMatrix};
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16, round_bf16, round_f16};
use sparkplug_core::reference::Mem;
use sparkplug_core::weights::TensorFormat;

use crate::step_graph::glue::SPK_NO_DRAFT;

/// Rows of activations one call screens.
pub const SPK_M2_SCREEN_ROWS: u32 = 4;
/// Blocks of the screen kernel, and floats of kernel scratch after each row of `approx`.
pub const SPK_M2_SCREEN_BLOCKS: u32 = 64;
/// Margin levels of the rule.
pub const SPK_M2_SCREEN_LEVELS: usize = 6;
/// Largest candidate cap.
pub const SPK_M2_SCREEN_CAP: u32 = 512;
/// Largest head the kernels take: `[65,536 × 4,096]`.
pub const SPK_M2_SCREEN_MAX_VOCAB: u32 = 65_536;
pub const SPK_M2_SCREEN_MAX_D: u32 = 4096;

fn invalid<T>(msg: impl Into<String>) -> Result<T, BackendError> {
    Err(BackendError::Invalid(msg.into()))
}

/// Bytes of the Q2 codes of a head `[v, d]`: 2 bits per weight (34,406,400 for the draft head).
pub const fn q2_codes_bytes(v: u64, d: u64) -> u64 {
    v * d / 4
}

/// Bytes of the Q2 parameters of a head `[v, d]`: FP16 step and offset per row and 64 columns
/// (8,601,600 for the draft head).
pub const fn q2_params_bytes(v: u64, d: u64) -> u64 {
    v * d / 16
}

/// Floats of the `approx` scratch of a call: per row, the logits and the kernel's block maxima.
pub const fn approx_floats(rows: u64, v: u64) -> u64 {
    rows * (v + SPK_M2_SCREEN_BLOCKS as u64)
}

/// The weight descriptors of a Q2 copy at `codes` and `params`.
pub fn q2_weights(codes: Dev, params: Dev, v: u32, d: u32) -> (SpkWeight, SpkWeight) {
    let w = |dev, bytes, format: TensorFormat| SpkWeight { dev, bytes, format: format as u32, n: v, k: d, group: 64, tile_rows: 16, ..Default::default() };
    (w(codes, q2_codes_bytes(v as u64, d as u64), TensorFormat::Q2G64Codes), w(params, q2_params_bytes(v as u64, d as u64), TensorFormat::Q2G64Params))
}

/// The candidate range factors of the row search, tried as (lower, upper) pairs in this order.
pub const FACTORS: [f32; 3] = [0.70, 0.85, 1.00];

/// The best `(codes, step bits, offset bits)` for one row of 64 values: the converter's
/// `formats::q2::quantize_row` (the baseline's `quantize_rows_to_q2`), transcribed.
pub fn quantize_row(v: &[f32]) -> ([u8; 64], u16, u16) {
    assert_eq!(v.len(), 64);
    let low = v.iter().copied().fold(f32::INFINITY, f32::min);
    let high = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let center = v.iter().sum::<f32>() / 64.0;
    let mut best: Option<([u8; 64], u16, u16, f32)> = None;
    for lower in FACTORS {
        for upper in FACTORS {
            let off_bits = f32_to_f16(center + (low - center) * lower);
            let offset = f16_to_f32(off_bits);
            let step_bits = f32_to_f16((center + (high - center) * upper - offset) / 3.0);
            let step = f16_to_f32(step_bits);
            let denom = step.max(1e-12);
            let mut codes = [0u8; 64];
            let mut err = 0f32;
            for (c, &x) in codes.iter_mut().zip(v) {
                let q = ((x - offset) / denom).round_ties_even().clamp(0.0, 3.0);
                *c = q as u8;
                let r = f16_to_f32(f32_to_f16(q * step + offset));
                err += (r - x) * (r - x);
            }
            if best.as_ref().is_none_or(|b| err < b.3) {
                best = Some((codes, step_bits, off_bits, err));
            }
        }
    }
    let b = best.unwrap();
    (b.0, b.1, b.2)
}

/// One tile (16 head rows) of codes and parameters from its dequantised INT4 values.
fn build_tile(tile: &GroupMatrix, codes: &mut [u8], params: &mut [u8]) {
    let d = tile.k;
    for g in 0..d / 64 {
        let mut grid = [[0u8; 64]; 16];
        for (r, row_codes) in grid.iter_mut().enumerate() {
            // The baseline's BF16 dequantisation: bf16((code − zp) · scale).
            let row: Vec<f32> = (0..64).map(|c| 64 * g + c).map(|c| round_bf16(tile.q[r * d + c] * tile.scale[r * (d / 32) + c / 32])).collect();
            let (c, step, off) = quantize_row(&row);
            *row_codes = c;
            let po = (g * 16 + r) * 4;
            params[po..po + 2].copy_from_slice(&step.to_le_bytes());
            params[po + 2..po + 4].copy_from_slice(&off.to_le_bytes());
        }
        for w in 0..64 {
            let mut word = 0u32;
            for s in 0..8 {
                let (r, c) = q2_pos(w, s);
                word |= (grid[r][c] as u32) << (2 * s) | (grid[r][c + 16] as u32) << (2 * s + 16);
            }
            let o = (g * 64 + w) * 4;
            codes[o..o + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// Builds the Q2 copy `(codes, params)` of an `INT4G32_T16` head `[v, d]` from its tensor bytes,
/// on `threads` threads. About 17 µs per row and 64 columns: a few seconds for the draft head.
pub fn build_q2(head: &[u8], v: usize, d: usize, threads: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(v % 16 == 0 && d % 64 == 0, "Q2G64 needs V % 16 == 0 and D % 64 == 0");
    let stride = int4_stride(d as u64) as usize;
    assert!(head.len() >= v / 16 * stride, "INT4 head shorter than its shape");
    let (tile_codes, tile_params) = (d * 4, d);
    let mut codes = vec![0u8; v / 16 * tile_codes];
    let mut params = vec![0u8; v / 16 * tile_params];
    let per = (v / 16).div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (i, (cs, ps)) in codes.chunks_mut(per * tile_codes).zip(params.chunks_mut(per * tile_params)).enumerate() {
            scope.spawn(move || {
                for (j, (c, p)) in cs.chunks_mut(tile_codes).zip(ps.chunks_mut(tile_params)).enumerate() {
                    let t = i * per + j;
                    build_tile(&int4_decode(&head[t * stride..(t + 1) * stride], 16, d), c, p);
                }
            });
        }
    });
    (codes, params)
}

/// The margins of the rule's levels.
pub fn margins(margin: f32) -> [f32; SPK_M2_SCREEN_LEVELS] {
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
    let level = (0..SPK_M2_SCREEN_LEVELS).find(|&l| passes(l).count() <= cap).unwrap_or(SPK_M2_SCREEN_LEVELS - 1);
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

/// `spk_m2_draft_head_screen` on the CPU.
///
/// Reads `a.x` (BF16 `[rows, d]`); writes `a.approx` (FP32, `v` logits per row at a pitch of
/// `v + 64`), `a.cand_ids` and `a.cand_logits` (`[rows, cap]`, the ids ended by `SPK_NO_DRAFT`
/// when fewer than `cap`), and `a.argmax_out[row]`.
pub fn screen(m: &mut Mem, a: &SpkHeadArgs) -> Result<(), BackendError> {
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
    if v == 0 || v % 16 != 0 || d == 0 || d % 64 != 0 || v as u32 > SPK_M2_SCREEN_MAX_VOCAB || d as u32 > SPK_M2_SCREEN_MAX_D {
        return invalid(format!(
            "draft head screen: head [{v} × {d}] (rows in 16s up to {SPK_M2_SCREEN_MAX_VOCAB}, columns in 64s up to {SPK_M2_SCREEN_MAX_D})"
        ));
    }
    let head_bytes = (v / 16) as u64 * int4_stride(d as u64);
    if a.head.dev == 0 || a.head.bytes < head_bytes || a.head.stride_bytes != int4_stride(d as u64) {
        return invalid("draft head screen: the head tensor does not match its shape");
    }
    let (codes_bytes, params_bytes) = (q2_codes_bytes(v as u64, d as u64), q2_params_bytes(v as u64, d as u64));
    if a.q2_codes.dev == 0 || a.q2_params.dev == 0 || a.q2_codes.bytes < codes_bytes || a.q2_params.bytes < params_bytes {
        return invalid("draft head screen: the Q2 tensors do not match the head's shape");
    }
    let (rows, cap) = (a.rows as usize, a.cap as usize);
    if rows == 0 || a.rows > SPK_M2_SCREEN_ROWS || cap == 0 || a.cap > SPK_M2_SCREEN_CAP || a.row_sel != SPK_ROWS_ALL {
        return invalid(format!("draft head screen: {rows} rows, cap {cap} (1..={SPK_M2_SCREEN_ROWS} rows, cap 1..={SPK_M2_SCREEN_CAP}, all rows)"));
    }
    if !(a.margin >= 0.0 && a.margin.is_finite()) {
        return invalid(format!("draft head screen: margin {}", a.margin));
    }
    if a.x == 0 || a.approx == 0 || a.cand_ids == 0 || a.cand_logits == 0 || a.argmax_out == 0 {
        return invalid("draft head screen: needs x, the approx scratch, the candidate buffers and an output");
    }
    let w = int4_decode(&m.read(a.head.dev, head_bytes as usize)?, v, d);
    let q2 = q2_decode(&m.read(a.q2_codes.dev, codes_bytes as usize)?, &m.read(a.q2_params.dev, params_bytes as usize)?, v, d);
    let shortlist = if a.shortlist != 0 { Some(m.u32s(a.shortlist, v)?) } else { None };
    let pitch = v + SPK_M2_SCREEN_BLOCKS as usize;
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
        let token = match ids.is_empty() {
            true => SPK_NO_DRAFT,
            false => {
                let id = ids[pick(&exact)];
                shortlist.as_ref().map_or(id, |s| s[id as usize])
            }
        };
        m.put_f32(a.cand_logits + (r * cap * 4) as u64, &exact)?;
        if ids.len() < cap {
            ids.push(SPK_NO_DRAFT);
        }
        m.put_u32(a.cand_ids + (r * cap * 4) as u64, &ids)?;
        m.put_u32(a.argmax_out + (r * 4) as u64, &[token])?;
    }
    if fault && a.ctl != 0 {
        let mut ctl = SpkStepCtl::from_bytes(&m.read(a.ctl, SpkStepCtl::BYTES)?);
        ctl.flags_out |= CTL_NUMERIC_FAULT;
        m.write(a.ctl, &ctl.to_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_format::fixture::Rng;
    use sparkplug_format::formats::{int4, q2};

    use super::*;

    #[test]
    fn documented_sizes() {
        assert_eq!((q2_codes_bytes(44_800, 3072), q2_params_bytes(44_800, 3072)), (34_406_400, 8_601_600));
        // The LM head's screen, WEIGHT_FORMAT.md §6.7.
        assert_eq!((q2_codes_bytes(262_144, 3072), q2_params_bytes(262_144, 3072)), (201_326_592, 50_331_648));
        assert_eq!(approx_floats(2, 44_800), 2 * 44_864);
        assert_eq!(margins(10.0), [10.0, 5.0, 2.5, 1.25, 0.625, 0.0]);
    }

    #[test]
    fn the_row_search_is_the_converters() {
        let v: Vec<f32> = (0..64).map(|i| ((i * 13) % 64) as f32 / 32.0 - 1.0).collect();
        let (codes, step, off) = quantize_row(&v);
        assert_eq!((step, off, &codes[..8]), (0x3759, 0xB9A3, &[0u8, 0, 1, 2, 3, 0, 0, 1][..]));
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            let row: Vec<f32> = (0..64).map(|_| round_bf16(rng.normal() * 0.05)).collect();
            assert_eq!(quantize_row(&row), q2::quantize_row(&row));
        }
    }

    fn random_head(rng: &mut Rng, v: usize, d: usize) -> (int4::Int4Matrix, Vec<u8>) {
        let w: Vec<f32> = (0..v * d).map(|_| rng.normal() * 0.05).collect();
        let m = int4::quantize(&w, v, d);
        let bytes = int4::pack(&m);
        (m, bytes)
    }

    #[test]
    fn the_load_time_copy_is_the_converters_byte_for_byte() {
        let mut rng = Rng::new(21);
        let (v, d) = (64, 192);
        let (matrix, bytes) = random_head(&mut rng, v, d);
        let (codes, params) = build_q2(&bytes, v, d, 3);
        assert_eq!((codes.len() as u64, params.len() as u64), (q2_codes_bytes(v as u64, d as u64), q2_params_bytes(v as u64, d as u64)));
        let (want_codes, want_params) = q2::build(&matrix);
        assert!(codes == want_codes && params == want_params);
        assert!(build_q2(&bytes, v, d, 1) == (codes, params));
    }

    #[test]
    fn the_levels_shrink_the_margin_until_the_candidates_fit() {
        let approx = [5.0, 9.0, 1.0, 9.5, f32::NAN, 10.0, 8.9, 7.4, 10.0];
        // Margin 4: 9.0, 9.5, 10, 8.9, 7.4, 10 pass at level 0.
        assert_eq!(select(&approx, 4.0, 6), (0, vec![1, 3, 5, 6, 7, 8]));
        // Cap 5: level 1 (margin 2) drops 7.4.
        assert_eq!(select(&approx, 4.0, 5), (1, vec![1, 3, 5, 6, 8]));
        // Caps 4 and 3: levels 2 and 3 (margins 1, 0.5) keep four and three.
        assert_eq!(select(&approx, 4.0, 4), (2, vec![1, 3, 5, 8]));
        assert_eq!(select(&approx, 4.0, 3), (3, vec![3, 5, 8]));
        // Cap 2: margin 0.25 leaves the best and its tie.
        assert_eq!(select(&approx, 4.0, 2), (4, vec![5, 8]));
        // Cap 1: the tie itself does not fit; the lowest id of the last level.
        assert_eq!(select(&approx, 4.0, 1), (5, vec![5]));
        // A zero margin is the last level from the start; all-NaN has no candidate.
        assert_eq!(select(&approx, 0.0, 8), (0, vec![5, 8]));
        assert_eq!(select(&[f32::NAN, f32::NAN], 4.0, 8), (0, vec![]));
    }

    struct Rig {
        be: ReferenceBackend,
        args: SpkHeadArgs,
        v: usize,
        d: usize,
    }

    fn rig(v: usize, d: usize, rows: u32, cap: u32, seed: u64) -> Rig {
        let mut rng = Rng::new(seed);
        let (_, head) = random_head(&mut rng, v, d);
        let (codes, params) = build_q2(&head, v, d, 2);
        let mut be = ReferenceBackend::new();
        let m = be.mem_mut();
        let mut put = |bytes: &[u8]| {
            let at = m.alloc(bytes.len() as u64);
            m.write(at, bytes).unwrap();
            at
        };
        let (head_dev, codes_dev, params_dev) = (put(&head), put(&codes), put(&params));
        let shortlist = put(&(0..v as u32).flat_map(|i| (1000 + 3 * i).to_le_bytes()).collect::<Vec<_>>());
        let (q2_codes, q2_params) = q2_weights(codes_dev, params_dev, v as u32, d as u32);
        let x = m.alloc((rows as usize * d * 2) as u64);
        m.put_bf16(x, &(0..rows as usize * d).map(|_| rng.normal()).collect::<Vec<_>>()).unwrap();
        let ctl = m.alloc(512);
        m.write(ctl, &SpkStepCtl { cand_count: [7; 8], ..Default::default() }.to_bytes()).unwrap();
        let args = SpkHeadArgs {
            head: SpkWeight {
                dev: head_dev,
                bytes: head.len() as u64,
                format: TensorFormat::Int4G32T16 as u32,
                n: v as u32,
                k: d as u32,
                group: 32,
                tile_rows: 16,
                stride_bytes: int4_stride(d as u64),
                ..Default::default()
            },
            q2_codes,
            q2_params,
            shortlist,
            x,
            approx: m.alloc(approx_floats(rows as u64, v as u64) * 4),
            cand_ids: m.alloc((rows * cap * 4) as u64),
            cand_logits: m.alloc((rows * cap * 4) as u64),
            argmax_out: m.alloc(rows as u64 * 4),
            ctl,
            margin: 10.0,
            ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX,
            rows,
            cap,
            reserved: crate::levers::SPK_M2_HEAD_DRAFT,
            ..Default::default()
        };
        Rig { be, args, v, d }
    }

    impl Rig {
        /// The full head of the reference backend on the same activations: logits and argmax.
        fn full(&mut self) -> (Vec<f32>, Vec<u32>) {
            let rows = self.args.rows as usize;
            let m = self.be.mem_mut();
            let (logits, out) = (m.alloc((rows * self.v * 4) as u64), m.alloc(rows as u64 * 4));
            let full = SpkHeadArgs {
                head: self.args.head,
                shortlist: self.args.shortlist,
                x: self.args.x,
                logits,
                argmax_out: out,
                ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX,
                rows: self.args.rows,
                ..Default::default()
            };
            self.be.launch(&KernelCall::HeadScreen(&full)).unwrap();
            (self.be.mem().f32s(logits, rows * self.v).unwrap(), self.be.mem().u32s(out, rows).unwrap())
        }

        /// The candidate ids of a row, up to the terminator.
        fn candidates(&self, r: usize) -> Vec<u32> {
            let cap = self.args.cap as usize;
            let ids = self.be.mem().u32s(self.args.cand_ids + (r * cap * 4) as u64, cap).unwrap();
            ids.into_iter().take_while(|&i| i != SPK_NO_DRAFT).collect()
        }
    }

    #[test]
    fn candidates_carry_the_full_heads_logits_and_the_pick_is_their_argmax() {
        let mut r = rig(256, 128, 3, 64, 4);
        let (logits, _) = r.full();
        let args = r.args;
        screen(r.be.mem_mut(), &args).unwrap();
        let m = r.be.mem();
        let mut sizes = vec![];
        for row in 0..3usize {
            let approx = m.f32s(args.approx + (row * (256 + 64) * 4) as u64, 256).unwrap();
            let ids = r.candidates(row);
            assert_eq!(ids, select(&approx, args.margin, 64).1);
            assert!(!ids.is_empty() && ids.windows(2).all(|w| w[0] < w[1]));
            let exact = m.f32s(args.cand_logits + (row * 64 * 4) as u64, ids.len()).unwrap();
            for (&i, &l) in ids.iter().zip(&exact) {
                assert_eq!(l.to_bits(), logits[row * 256 + i as usize].to_bits(), "row {row}, head row {i}");
            }
            let best = ids.iter().copied().max_by(|&p, &q| logits[row * 256 + p as usize].total_cmp(&logits[row * 256 + q as usize]).then(q.cmp(&p))).unwrap();
            assert_eq!(m.u32s(args.argmax_out + row as u64 * 4, 1).unwrap()[0], 1000 + 3 * best, "through the shortlist");
            sizes.push(ids.len());
        }
        assert!(sizes.iter().any(|&n| n < 64), "the screen screened: {sizes:?}");
        // The trunk's candidate counts and the flags are untouched.
        let ctl = SpkStepCtl::from_bytes(&m.read(args.ctl, 512).unwrap());
        assert_eq!((ctl.cand_count, ctl.flags_out), ([7; 8], 0));
    }

    #[test]
    fn a_margin_above_twice_the_screens_error_keeps_the_true_argmax() {
        let mut r = rig(256, 192, 4, 512, 8);
        let (logits, argmax) = r.full();
        // Screen once to read the approximation, then set the margin from its measured error.
        let args = r.args;
        screen(r.be.mem_mut(), &args).unwrap();
        let mut worst = 0.0f32;
        for row in 0..4usize {
            let approx = r.be.mem().f32s(args.approx + (row * (256 + 64) * 4) as u64, 256).unwrap();
            worst = approx.iter().zip(&logits[row * 256..]).fold(worst, |w, (a, l)| w.max((a - l).abs()));
        }
        assert!(worst > 0.0, "a 2-bit copy is an approximation");
        let args = SpkHeadArgs { margin: 2.0 * worst * 1.001, ..args };
        screen(r.be.mem_mut(), &args).unwrap();
        let picks = r.be.mem().u32s(args.argmax_out, 4).unwrap();
        assert_eq!(picks, argmax);
        // With that margin the screen still discards rows.
        assert!((0..4).any(|row| r.candidates(row).len() < 256));
    }

    #[test]
    fn nan_activations_propose_nothing_and_raise_the_fault() {
        let mut r = rig(64, 64, 2, 8, 2);
        let args = r.args;
        let m = r.be.mem_mut();
        // Row 1's activations are NaN.
        m.put_bf16(args.x + (r.d * 2) as u64, &vec![f32::NAN; r.d]).unwrap();
        screen(m, &args).unwrap();
        let picks = m.u32s(args.argmax_out, 2).unwrap();
        assert!(picks[0] != SPK_NO_DRAFT && picks[1] == SPK_NO_DRAFT);
        assert!(r.candidates(1).is_empty());
        let ctl = SpkStepCtl::from_bytes(&r.be.mem().read(args.ctl, 512).unwrap());
        assert_eq!((ctl.flags_out, ctl.cand_count), (CTL_NUMERIC_FAULT, [7; 8]));
    }

    #[test]
    fn malformed_calls_are_rejected() {
        let mut r = rig(64, 64, 1, 8, 6);
        let ok = r.args;
        let m = r.be.mem_mut();
        screen(m, &ok).unwrap();
        for (bad, why) in [
            (SpkHeadArgs { ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, ..ok }, "the full head"),
            (SpkHeadArgs { rows: 5, ..ok }, "too many rows"),
            (SpkHeadArgs { cap: 513, ..ok }, "cap over the limit"),
            (SpkHeadArgs { cap: 0, ..ok }, "no cap"),
            (SpkHeadArgs { margin: -1.0, ..ok }, "a negative margin"),
            (SpkHeadArgs { margin: f32::NAN, ..ok }, "a NaN margin"),
            (SpkHeadArgs { approx: 0, ..ok }, "no approx scratch"),
            (SpkHeadArgs { row_sel: SPK_ROWS_COMMIT, ..ok }, "a row selection"),
            (SpkHeadArgs { q2_codes: SpkWeight { bytes: 16, ..ok.q2_codes }, ..ok }, "short Q2 codes"),
            (SpkHeadArgs { q2_params: SpkWeight { format: 0, ..ok.q2_params }, ..ok }, "parameters of another format"),
            (SpkHeadArgs { head: SpkWeight { format: TensorFormat::RawBf16 as u32, ..ok.head }, ..ok }, "a head that is not INT4"),
        ] {
            assert!(matches!(screen(m, &bad), Err(BackendError::Invalid(_))), "{why}");
        }
    }
}

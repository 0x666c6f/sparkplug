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
//! The screen rule, its CPU definition and its constants are the reference backend's K13
//! ([`sparkplug_core::reference::k13::draft_screen`], re-exported here as [`screen`]): K13 on
//! the CPU runs it for a call tagged `SPK_M2_HEAD_DRAFT`, so the oracle, the shadow parity and the
//! engine's programs on the reference backend all screen the draft head the way the device does.
//! In short: keep the rows whose approximate logit is within `margin` of the best, halving the
//! margin until at most `cap` remain, and take the argmax of their exact INT4 logits. A proposal
//! that the screen gets wrong is a draft the verification rejects; the emitted tokens do not
//! depend on it.
use sparkplug_core::backend::*;
use sparkplug_core::layouts::{int4_decode, int4_stride, q2_pos, GroupMatrix};
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16, round_bf16};
pub use sparkplug_core::reference::k13::{
    draft_screen as screen, exact_logit, margins, select, DRAFT_SCREEN_BLOCKS as SPK_M2_SCREEN_BLOCKS, DRAFT_SCREEN_CAP as SPK_M2_SCREEN_CAP,
    DRAFT_SCREEN_LEVELS as SPK_M2_SCREEN_LEVELS, DRAFT_SCREEN_MAX_D as SPK_M2_SCREEN_MAX_D, DRAFT_SCREEN_MAX_VOCAB as SPK_M2_SCREEN_MAX_VOCAB,
    DRAFT_SCREEN_ROWS as SPK_M2_SCREEN_ROWS,
};
use sparkplug_core::weights::TensorFormat;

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

#[cfg(test)]
mod tests {
    use sparkplug_core::error::BackendError;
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

    /// The engine does not run the row search at load: the draft head is the LM head's rows at
    /// the shortlist's ids (the converter's `select_rows`), so its copy is gathered from the
    /// artifact's LM-head copy (`layouts::q2_gather_rows`). That is the copy `build_q2` makes.
    #[test]
    fn the_lm_heads_copy_gathered_at_the_shortlist_is_the_draft_heads_copy() {
        let mut rng = Rng::new(31);
        let (v, d) = (96, 192);
        let (head, _) = random_head(&mut rng, v, d);
        let (codes, params) = q2::build(&head);
        let ids: Vec<u32> = (0..v as u32).filter(|i| i % 3 != 1).take(32).collect();
        let g = d / 32;
        let mut draft = int4::Int4Matrix { n: ids.len(), k: d, codes: vec![], zp: vec![], scale: vec![], clipped: vec![] };
        for &r in &ids {
            let r = r as usize;
            draft.codes.extend_from_slice(&head.codes[r * d..(r + 1) * d]);
            draft.zp.extend_from_slice(&head.zp[r * g..(r + 1) * g]);
            draft.scale.extend_from_slice(&head.scale[r * g..(r + 1) * g]);
            draft.clipped.extend_from_slice(&head.clipped[r * g..(r + 1) * g]);
        }
        let built = build_q2(&int4::pack(&draft), ids.len(), d, 2);
        assert!(sparkplug_core::layouts::q2_gather_rows(&codes, &params, d, &ids) == built);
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
    fn draft_confidence_uses_the_exact_candidates_of_each_entry_and_depth() {
        let mut r = rig(256, 128, 4, 64, 4);
        let stride = SpkStepCtl::BYTES as u64;
        let m = r.be.mem_mut();
        let base = m.alloc(4 * stride);
        for b in 0..4 {
            let flags_in = if b == 1 { 0 } else { CTL_IN_DRAFT_CONFIDENCE };
            m.write(base + b * stride, &SpkStepCtl { flags_in, ..Default::default() }.to_bytes()).unwrap();
        }
        // Tied logits in the third entry, no candidates in the fourth.
        m.put_bf16(r.args.x + 4 * r.d as u64, &vec![0.0; r.d]).unwrap();
        m.put_bf16(r.args.x + 6 * r.d as u64, &vec![f32::NAN; r.d]).unwrap();
        for draft_index in [1, 7] {
            let args = SpkHeadArgs {
                ctl: 0,
                entry_rows: 1,
                draft_index,
                argmax_out: base + SpkStepCtl::window_id_offset(draft_index as usize),
                argmax_stride: stride as u32,
                ..r.args
            };
            r.be.launch(&KernelCall::HeadScreen(&args)).unwrap();
        }
        for b in 0..4 {
            let m = r.be.mem();
            let c = SpkStepCtl::from_bytes(&m.read(base + b * stride, stride as usize).unwrap());
            let n = r.candidates(b as usize).len();
            let exact = m.f32s(r.args.cand_logits + b * 64 * 4, n).unwrap();
            let want = match b {
                1 | 3 => 0.0,
                2 => 1.0 / 64.0,
                _ => {
                    let weights = exact.iter().map(|&x| (x as f64).exp());
                    weights.clone().fold(0.0, f64::max) / weights.sum::<f64>()
                }
            };
            assert!((c.draft_confidence[0] as f64 - want).abs() < 1e-6);
            assert_eq!(c.draft_confidence[6], c.draft_confidence[0]);
            assert_eq!(c.draft_confidence[1..6], [0.0; 5]);
            assert_eq!(c.window_ids[1], c.window_ids[7]);
            assert_eq!(c.window_ids[1] == SPK_NO_DRAFT, b == 3);
            assert_eq!(c.flags_out, 0);
        }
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
            (SpkHeadArgs { draft_index: 1, ..ok }, "not a control block stride"),
            (SpkHeadArgs { draft_index: 8, argmax_stride: 512, ..ok }, "outside window_ids"),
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

//! K14 on the device at a temperature above 0: the draw of `sampler::draw` over the tokens
//! `min_p` keeps, bit for bit the reference backend's — the weights (`exp64` on both sides), the
//! order of the kept tokens, `top_k`, `top_p`, the inverse-CDF draw — from full logits and from a
//! candidate list, for windows of 1 … 4 rows; the working-set limit and its overflow flag; and
//! the fault for a draw K14 does not make. The tiny fixture's vocabulary is too small to reach
//! the limit or the second pass of the ranking. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::numerics::{exp64, f32_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::sampler::{kept_candidates, sample_logits, weight};
use sparkplug_cuda::CudaBackend;

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(1) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 29) as f32 / (1u64 << 24) as f32
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[(self.next() % of.len() as u64) as usize]
    }
    /// Roughly normal: the sum of four uniforms, centred.
    fn bell(&mut self) -> f32 {
        (0..4).map(|_| self.unit()).sum::<f32>() - 2.0
    }
}

/// One K14 launch: `rows` rows over `vocab` logits each, or over candidate lists of `cap` entries.
#[derive(Clone)]
struct Case {
    logits: Vec<f32>,
    vocab: usize,
    rows: usize,
    /// `(ids, logits, counts)`, `[rows, cap]` each, when K14 draws from candidates.
    cands: Option<(Vec<u32>, Vec<f32>, Vec<u32>)>,
    cap: u32,
    ctl: SpkStepCtl,
    ops: u32,
    /// The two generations of the slot's draft records (`sampled_drafts`), for SPK_SV_COUPLED.
    records: Option<Vec<u8>>,
}

/// A control block as a launch left it; equal when every byte is.
#[derive(Debug, Clone, Copy)]
struct Ctl(SpkStepCtl);

impl PartialEq for Ctl {
    fn eq(&self, other: &Ctl) -> bool {
        self.0.to_bytes() == other.0.to_bytes()
    }
}

impl std::ops::Deref for Ctl {
    type Target = SpkStepCtl;
    fn deref(&self) -> &SpkStepCtl {
        &self.0
    }
}

fn launch<B: Backend>(b: &mut B, c: &Case) -> (Vec<u32>, Ctl) {
    let logits = put(b, &f32_bytes(&c.logits), MemClass::Scratch);
    let sampled = put(b, &vec![0xEEu8; 4 * c.rows], MemClass::Scratch);
    let mut ctl = c.ctl;
    let (mut cand_ids, mut cand_logits) = (0, 0);
    if let Some((ids, lg, counts)) = &c.cands {
        cand_ids = put(b, &u32_bytes(ids), MemClass::Scratch);
        cand_logits = put(b, &f32_bytes(lg), MemClass::Scratch);
        ctl.cand_count[..c.rows].copy_from_slice(counts);
    }
    if let Some(records) = &c.records {
        ctl.draft_records = put(b, records, MemClass::Scratch);
    }
    let ctl_dev = put(b, &ctl.to_bytes(), MemClass::Control);
    let a = SpkSampleArgs {
        ctl: ctl_dev,
        cand_ids,
        cand_logits,
        logits,
        sampled,
        ops: c.ops,
        rows: c.rows as u32,
        cap: c.cap,
        vocab: c.vocab as u32,
        ring_entries: 9,
        entry_rows: 0,
    };
    b.launch(&KernelCall::SampleVerify(&a)).unwrap();
    b.sync().unwrap();
    let mut s = vec![0u8; 4 * c.rows];
    b.read(sampled, &mut s).unwrap();
    let mut cb = vec![0u8; SpkStepCtl::BYTES];
    b.read(ctl_dev, &mut cb).unwrap();
    // Where a backend put the records is its own business.
    let after = SpkStepCtl { draft_records: 0, ..SpkStepCtl::from_bytes(&cb) };
    (s.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), Ctl(after))
}

/// Logits of one of a few shapes: spread out, peaked, on a coarse grid (exact ties), or flat.
fn row(rng: &mut Rng, vocab: usize, shape: u32) -> Vec<f32> {
    match shape {
        0 => (0..vocab).map(|_| rng.bell() * 1.5).collect(),
        1 => (0..vocab).map(|_| rng.bell() * 6.0).collect(),
        2 => (0..vocab).map(|_| (rng.bell() * 8.0).round() * 0.25).collect(),
        3 => {
            let mut v: Vec<f32> = (0..vocab).map(|_| rng.bell() * 0.5 - 12.0).collect();
            let at = (rng.next() % vocab as u64) as usize;
            v[at] = 9.0;
            v
        }
        _ => (0..vocab).map(|_| 3.25 + (rng.next() % 3) as f32 * 0.03125).collect(),
    }
}

fn params(rng: &mut Rng, rows: usize) -> SpkStepCtl {
    let mut ctl = SpkStepCtl {
        temperature: rng.pick(&[1.0, 0.6, 0.6, 0.25, 0.05, 0.0]),
        min_p: rng.pick(&[0.005, 0.005, 0.02, 0.3, 1.0]),
        top_k: rng.pick(&[0, 0, 1, 3, 40]),
        top_p: rng.pick(&[1.0, 1.0, 0.95, 0.5, 0.01]),
        request_seed: rng.next(),
        position: rng.next() % 100_000,
        rows: rows as u32,
        k_drafts: rows as u32 - 1,
        ..Default::default()
    };
    ctl.sampler_mode = u32::from(ctl.temperature > 0.0);
    ctl
}

#[test]
fn the_device_weighs_a_logit_with_the_bits_of_the_host() {
    let mut dev = CudaBackend::new().unwrap();
    let mut rng = Rng(11);
    let n = 1 << 20;
    for (t, best) in [(1.0f32, 17.5f32), (0.6, 3.3125), (0.05, -2.0), (0.31, 40.0), (1.0, 0.0)] {
        // Logits at every distance below the best that matters and far beyond, the best itself,
        // values a hair below it, and what a weight must not trip over.
        let mut logits: Vec<f32> = (0..n)
            .map(|i| match i % 4 {
                0 => best - rng.unit() * 8.0 * t,
                1 => best - rng.unit() * 60.0,
                2 => best - rng.unit() * 1e-3,
                _ => best - rng.unit() * 800.0 * t,
            })
            .collect();
        logits[0] = best;
        logits[1] = f32::from_bits(best.to_bits().wrapping_sub(1)).min(best);
        logits[2] = f32::NEG_INFINITY;
        logits[3] = -3.0e38;
        logits[4] = best - 5.298_317_4 * t;
        let l = put(&mut dev, &f32_bytes(&logits), MemClass::Scratch);
        let w = put(&mut dev, &vec![0u8; 8 * n], MemClass::Scratch);
        dev.sample_weights(l, w, n as u32, t, best).unwrap();
        dev.sync().unwrap();
        let mut out = vec![0u8; 8 * n];
        dev.read(w, &mut out).unwrap();
        let m = best / t;
        let mut differing = 0;
        for (i, (c, &lg)) in out.chunks_exact(8).zip(&logits).enumerate() {
            let got = u64::from_le_bytes(c.try_into().unwrap());
            let want = weight(lg, t, m).to_bits();
            if got != want {
                differing += 1;
                assert!(differing < 5, "t {t} logit {lg} ({i}): device {got:#018x}, host {want:#018x}");
            }
        }
        assert_eq!(differing, 0, "t {t}");
        assert_eq!(f64::from_le_bytes(out[..8].try_into().unwrap()), 1.0, "the best logit weighs exactly 1");
    }
    // The pinned values of numerics::exp64 hold on the device too: exp64(x) = weight(x, 1, 0).
    let xs = [-1.0f32, -5.298_317_4, -0.346_573_6, -37.25, -744.5, 88.722_84];
    let l = put(&mut dev, &f32_bytes(&xs), MemClass::Scratch);
    let w = put(&mut dev, &[0u8; 48], MemClass::Scratch);
    dev.sample_weights(l, w, 6, 1.0, 0.0).unwrap();
    dev.sync().unwrap();
    let mut out = [0u8; 48];
    dev.read(w, &mut out).unwrap();
    for (c, &x) in out.chunks_exact(8).zip(&xs) {
        assert_eq!(u64::from_le_bytes(c.try_into().unwrap()), exp64(x as f64).to_bits(), "exp64({x})");
    }
}

#[test]
fn k14_draws_the_token_of_the_reference_from_full_logits() {
    let mut dev = CudaBackend::new().unwrap();
    let mut rng = Rng(5);
    let (mut drawn, mut most_kept, mut accepted) = (0, 0, 0);
    for case in 0..260u32 {
        let vocab = if case % 65 == 64 { 262_144 } else { rng.pick(&[5usize, 33, 1000, 4097, 40_000]) };
        let rows = 1 + (rng.next() % 8) as usize;
        let shape = case % 5;
        let logits: Vec<f32> = (0..rows).flat_map(|_| row(&mut rng, vocab, shape)).collect();
        let mut ctl = params(&mut rng, rows);
        // Drafts that are sometimes the token K14 will draw, so that verification accepts some.
        for r in 0..rows {
            let lg = &logits[r * vocab..(r + 1) * vocab];
            let y = sample_logits(lg, ctl.temperature, ctl.top_k, ctl.top_p, ctl.min_p, ctl.request_seed, ctl.position + r as u64 + 1).token;
            if r + 1 < rows {
                ctl.window_ids[r + 1] = if rng.next() % 3 == 0 { (y + 1) % vocab as u32 } else { y };
            }
            if ctl.temperature > 0.0 {
                let kept = kept_candidates(lg.iter().enumerate().map(|(i, &l)| (i as u32, l)), ctl.temperature, ctl.min_p).len();
                most_kept = most_kept.max(kept.min(SPK_SV_KEEP_MAX as usize));
                drawn += usize::from(kept > 1);
            }
        }
        let c = Case {
            logits,
            vocab,
            rows,
            cands: None,
            cap: 0,
            ctl,
            ops: if case % 7 == 0 { SPK_SV_SAMPLE } else { SPK_SV_SAMPLE | SPK_SV_VERIFY },
            records: None,
        };
        let want = launch(&mut ReferenceBackend::new(), &c);
        let got = launch(&mut dev, &c);
        assert_eq!(
            got.0, want.0,
            "case {case}: vocab {vocab}, rows {rows}, shape {shape}, T {}, min_p {}, top_k {}, top_p {}",
            ctl.temperature, ctl.min_p, ctl.top_k, ctl.top_p
        );
        assert_eq!(got.1, want.1, "case {case}: the control block");
        // And both are the host sampler's tokens, unless the row did not fit K14's working set.
        if want.1.flags_out & CTL_SCREEN_OVERFLOW == 0 {
            for r in 0..rows {
                let lg = &c.logits[r * vocab..(r + 1) * vocab];
                let y = sample_logits(lg, ctl.temperature, ctl.top_k, ctl.top_p, ctl.min_p, ctl.request_seed, ctl.position + r as u64 + 1).token;
                assert_eq!(got.0[r], y, "case {case} row {r}");
            }
        }
        accepted += want.1.n_acc;
    }
    // The cases reach what they are for: real draws, a kept set that takes the ranking's second
    // pass over the block, and accepted drafts.
    assert!(drawn > 150, "{drawn} rows drew among several tokens");
    assert!(most_kept > 1024, "the largest kept set had {most_kept} tokens");
    assert!(accepted > 40, "{accepted} drafts accepted");
}

#[test]
fn k14_draws_the_token_of_the_reference_from_candidates() {
    let mut dev = CudaBackend::new().unwrap();
    let mut rng = Rng(23);
    for case in 0..120u32 {
        let rows = 1 + (rng.next() % 8) as usize;
        let cap = rng.pick(&[8u32, 64, 256]);
        let vocab = 50_000u32;
        let (mut ids, mut lg, mut counts) = (vec![0u32; rows * cap as usize], vec![0f32; rows * cap as usize], vec![0u32; rows]);
        for r in 0..rows {
            let n = 1 + (rng.next() % cap as u64) as usize;
            counts[r] = n as u32;
            // Increasing ids, as the screen leaves them; logits from a coarse grid now and then.
            let mut id = rng.next() as u32 % 7;
            let coarse = case % 3 == 0;
            for i in 0..n {
                ids[r * cap as usize + i] = id;
                id += 1 + (rng.next() % (vocab as u64 / cap as u64)) as u32;
                let v = rng.bell() * 3.0;
                lg[r * cap as usize + i] = if coarse { (v * 2.0).round() * 0.5 } else { v };
            }
        }
        let ctl = params(&mut rng, rows);
        let c = Case {
            logits: vec![0.0; 4],
            vocab: vocab as usize,
            rows,
            cands: Some((ids, lg, counts)),
            cap,
            ctl,
            ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
            records: None,
        };
        let want = launch(&mut ReferenceBackend::new(), &c);
        let got = launch(&mut dev, &c);
        assert_eq!(got, want, "case {case}: rows {rows}, cap {cap}, T {}, min_p {}, top_k {}, top_p {}", ctl.temperature, ctl.min_p, ctl.top_k, ctl.top_p);
    }
}

#[test]
fn a_row_that_keeps_more_than_the_working_set_overflows_to_the_greedy_token() {
    let mut dev = CudaBackend::new().unwrap();
    let base =
        SpkStepCtl { temperature: 1.0, min_p: 0.005, top_p: 1.0, request_seed: 9, position: 40, rows: 2, k_drafts: 1, sampler_mode: 1, ..Default::default() };
    // Row 0 is flat over 5,000 tokens (all kept); row 1 has one token far above the rest.
    let vocab = 5000;
    let mut logits = vec![1.5f32; 2 * vocab];
    logits[777] = 1.5000001;
    for (i, v) in logits[vocab..].iter_mut().enumerate() {
        *v = if i == 4321 { 30.0 } else { 0.0 };
    }
    let flat = Case { logits: logits.clone(), vocab, rows: 2, cands: None, cap: 0, ctl: base, ops: SPK_SV_SAMPLE | SPK_SV_VERIFY, records: None };
    let want = launch(&mut ReferenceBackend::new(), &flat);
    let got = launch(&mut dev, &flat);
    assert_eq!(got, want);
    assert_eq!(got.0, vec![777, 4321], "the overflowing row takes the greedy token, the other row its draw");
    assert_ne!(got.1.flags_out & CTL_SCREEN_OVERFLOW, 0);

    // Exactly the working set fits; one more does not.
    for (n, fits) in [(SPK_SV_KEEP_MAX as usize, true), (SPK_SV_KEEP_MAX as usize + 1, false)] {
        let mut lg = vec![-40.0f32; 3000];
        lg[..n].fill(2.0);
        let c =
            Case { logits: lg, vocab: 3000, rows: 1, cands: None, cap: 0, ctl: SpkStepCtl { rows: 1, k_drafts: 0, ..base }, ops: SPK_SV_SAMPLE, records: None };
        let want = launch(&mut ReferenceBackend::new(), &c);
        let got = launch(&mut dev, &c);
        assert_eq!(got, want, "{n} tokens kept");
        assert_eq!(got.1.flags_out & CTL_SCREEN_OVERFLOW == 0, fits, "{n} tokens kept");
    }

    // `cap` lowers the limit when K14 draws from the logits, and an overflow of the step before
    // does not outlive a step that fits.
    let mut lg = vec![-40.0f32; 64];
    lg[..17].fill(0.5);
    let stale = SpkStepCtl { rows: 1, k_drafts: 0, flags_out: CTL_SCREEN_OVERFLOW, ..base };
    for (cap, fits) in [(16u32, false), (17, true), (0, true)] {
        let c = Case { logits: lg.clone(), vocab: 64, rows: 1, cands: None, cap, ctl: stale, ops: SPK_SV_SAMPLE | SPK_SV_VERIFY, records: None };
        let want = launch(&mut ReferenceBackend::new(), &c);
        let got = launch(&mut dev, &c);
        assert_eq!(got, want, "cap {cap}");
        assert_eq!(got.1.flags_out & CTL_SCREEN_OVERFLOW == 0, fits, "cap {cap}");
    }
}

#[test]
fn a_draw_k14_does_not_make_is_a_fault_not_a_different_token() {
    let mut dev = CudaBackend::new().unwrap();
    let logits = vec![0.0f32, 2.0, 1.0, 2.0];
    for (temperature, min_p) in [(1.5f32, 0.005f32), (0.6, 0.0), (0.6, 0.001), (-1.0, 0.005), (f32::NAN, 0.005), (0.6, 1.5)] {
        let ctl = SpkStepCtl { temperature, min_p, top_p: 1.0, rows: 1, k_drafts: 0, ..Default::default() };
        let c = Case { logits: logits.clone(), vocab: 4, rows: 1, cands: None, cap: 0, ctl, ops: SPK_SV_SAMPLE | SPK_SV_VERIFY, records: None };
        let (sampled, after) = launch(&mut dev, &c);
        assert_ne!(after.flags_out & CTL_NUMERIC_FAULT, 0, "T {temperature}, min_p {min_p}");
        assert_eq!(sampled, vec![1], "the greedy token stands in");
    }
    // The same parameters at temperature 0 are greedy and no fault.
    let ctl = SpkStepCtl { temperature: 0.0, min_p: 0.0, top_p: 1.0, rows: 1, k_drafts: 0, ..Default::default() };
    let c = Case { logits, vocab: 4, rows: 1, cands: None, cap: 0, ctl, ops: SPK_SV_SAMPLE | SPK_SV_VERIFY, records: None };
    let (sampled, after) = launch(&mut dev, &c);
    assert_eq!((sampled, after.flags_out), (vec![1], 0));
}

/// The residual rule (SPK_SV_COUPLED): a row behind a sampled draft is `sampled_drafts::
/// coupled_bounded` on the device, bit for bit the reference backend's — the accept test and its
/// variate, the residual and its draw — and every other row is the plain draw: a window whose
/// records are of another position, a draft that is not the one drawn, a record without a
/// distribution or without its draft, a row behind a broken chain, temperature 0.
///
/// The drafts' distributions are the rows' own candidates with other logits and a temperature of
/// their own, with tokens the row does not have and without some it has. Over the cases every
/// branch is taken: drafts kept, residual draws, and plain draws.
#[test]
fn k14_samples_a_row_behind_a_sampled_draft_as_the_reference_does() {
    use sparkplug_core::sampled_drafts::{draft_dist, draw_draft, Draft, Records, DRAFT_BYTES, GEN_BYTES, HEADER_BYTES, SLOT_BYTES};
    let mut dev = CudaBackend::new().unwrap();
    let mut rng = Rng(77);
    let (mut kept_drafts, mut other_tokens, mut coupled_rows, mut plain_rows, mut changed) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for case in 0..400u32 {
        let rows = 1 + (rng.next() % 8) as usize;
        let cap = rng.pick(&[8u32, 64, 256, 512]);
        let vocab = 50_000u32;
        let (mut ids, mut lg, mut counts) = (vec![0u32; rows * cap as usize], vec![0f32; rows * cap as usize], vec![0u32; rows]);
        let spread = rng.pick(&[0.7f32, 1.5, 3.0]);
        for r in 0..rows {
            let n = 1 + (rng.next() % cap as u64) as usize;
            counts[r] = n as u32;
            let mut id = rng.next() as u32 % 7;
            let coarse = case % 5 == 0;
            for i in 0..n {
                ids[r * cap as usize + i] = id;
                id += 1 + (rng.next() % (vocab as u64 / cap as u64)) as u32;
                let v = rng.bell() * spread;
                lg[r * cap as usize + i] = if coarse { (v * 2.0).round() * 0.5 } else { v };
            }
        }
        let mut ctl = params(&mut rng, rows);
        if case % 9 != 0 && ctl.temperature == 0.0 {
            ctl.temperature = 1.0;
        }
        ctl.draft_temperature = ctl.temperature.max(0.05) * rng.pick(&[0.8f32, 1.0, 0.5]);
        ctl.draft_gen = (rng.next() % 2) as u32;
        // The records of the window: draft r is for the token of row r.
        let mut records = vec![0xFFu8; SLOT_BYTES as usize];
        let at = ctl.draft_gen as usize * GEN_BYTES;
        records[at..at + HEADER_BYTES].fill(0);
        let stale = case % 11 == 3;
        records[at..at + 8].copy_from_slice(&(ctl.position + stale as u64).to_le_bytes());
        for r in 0..rows - 1 {
            let n = counts[r] as usize;
            // The drafter's view of the row: its logits moved a little, some tokens gone, some new.
            let noise = rng.pick(&[0.0f32, 0.3, 1.0]);
            let mut cands: Vec<(u32, f32)> = vec![];
            for i in 0..n {
                if rng.next() % 8 != 0 {
                    cands.push((ids[r * cap as usize + i], lg[r * cap as usize + i] + noise * rng.bell()));
                }
            }
            for _ in 0..rng.next() % 3 {
                cands.push((vocab + (rng.next() % 1000) as u32, rng.bell() * spread));
            }
            cands.truncate(512);
            let dist = draft_dist(cands.iter().copied(), ctl.draft_temperature, ctl.min_p);
            let mut draft = Draft { token: 9, dist };
            if !draft.dist.is_empty() {
                draft.token = draw_draft(&draft.dist, ctl.request_seed, ctl.position + 1 + r as u64);
            }
            match rng.next() % 16 {
                // A record without its draft, and one without a distribution.
                0 => draft.token = vocab + 5_000,
                1 => draft.dist.clear(),
                _ => {}
            }
            // The window holds the draft, or now and then another token: the chain ends there.
            ctl.window_ids[r + 1] = if rng.next() % 12 == 0 { draft.token + 1 } else { draft.token };
            let to = at + HEADER_BYTES + r * DRAFT_BYTES;
            records[to..to + DRAFT_BYTES].copy_from_slice(&Records::draft_bytes(&draft));
        }
        let ops = SPK_SV_SAMPLE | SPK_SV_VERIFY | SPK_SV_COUPLED;
        let c = Case { logits: vec![0.0; 4], vocab: vocab as usize, rows, cands: Some((ids, lg, counts)), cap, ctl, ops, records: Some(records) };
        let want = launch(&mut ReferenceBackend::new(), &c);
        let got = launch(&mut dev, &c);
        assert_eq!(got, want, "case {case}: rows {rows}, cap {cap}, T {}, min_p {}, top_k {}, top_p {}", ctl.temperature, ctl.min_p, ctl.top_k, ctl.top_p);
        // What the rule did, from the reference: the plain draws of the same rows beside it.
        let plain = launch(&mut ReferenceBackend::new(), &Case { ops: SPK_SV_SAMPLE, ..c.clone() }).0;
        let coupled = launch(&mut ReferenceBackend::new(), &Case { ops: SPK_SV_SAMPLE | SPK_SV_COUPLED, ..c.clone() }).0;
        let off = launch(&mut dev, &Case { ops: SPK_SV_SAMPLE, records: None, ..c.clone() }).0;
        assert_eq!(off, plain, "case {case}: without the rule, the plain draw");
        assert_eq!(launch(&mut dev, &Case { ops: SPK_SV_SAMPLE | SPK_SV_COUPLED, ..c.clone() }).0, coupled, "case {case}: SAMPLE alone");
        if stale || ctl.temperature == 0.0 {
            assert_eq!(coupled, plain, "case {case}: records of another window, or temperature 0, vouch for nothing");
            plain_rows += rows as u32;
            continue;
        }
        for r in 0..rows {
            changed += (coupled[r] != plain[r]) as u32;
            if r + 1 < rows && coupled[r] == ctl.window_ids[r + 1] {
                kept_drafts += 1;
            } else if coupled[r] != plain[r] {
                other_tokens += 1;
            }
        }
        coupled_rows += rows as u32 - 1;
        plain_rows += 1;
    }
    assert!(
        kept_drafts > 300 && other_tokens > 100 && changed > 200,
        "{kept_drafts} drafts kept, {other_tokens} residual draws, {changed} of {coupled_rows} rows differ from the plain draw"
    );
    assert!(plain_rows > 400);
}

/// Temperatures so small that the best logit over them overflows, or nearly does, behind sampled drafts: K14 takes the best
/// token, ties to the lower id, and the host's sample of the full row (`sampled_drafts::coupled_token`) is the same.
#[test]
fn k14_and_the_host_take_the_same_token_at_a_vanishing_temperature() {
    use sparkplug_core::sampled_drafts::{coupled_token, Draft, Records, DRAFT_BYTES, GEN_BYTES, HEADER_BYTES, SLOT_BYTES};
    use sparkplug_core::sampler::{RowSampler, SamplingParams};
    let mut dev = CudaBackend::new().unwrap();
    let mut rng = Rng(123);
    let (mut host, mut infinite, mut finite) = (RowSampler::default(), 0u32, 0u32);
    for case in 0..240u32 {
        let (rows, cap) = (8usize, 64usize);
        let ids: Vec<u32> = (0..rows).flat_map(|_| 0..cap as u32).collect();
        // Rows on a coarse grid, with ties for the best token: above 0, below it, or with 0 as the best.
        let mut lg: Vec<f32> = (0..rows * cap).map(|_| (rng.bell() * 8.0).round() * 2.5).collect();
        for row in lg.chunks_mut(cap) {
            let shift = row.iter().copied().fold(f32::MIN, f32::max) - rng.pick(&[40.0f32, 17.5, 0.0, -2.5]);
            row.iter_mut().for_each(|l| *l -= shift);
        }
        // The border for a best logit of 40, 17.5 or -2.5, a few floats to both sides of it, and temperatures far from it.
        let border = (rng.pick(&[40.0f32, 17.5, 2.5]) / f32::MAX).to_bits() + case % 7 - 3;
        let temperature = if case % 2 == 0 { f32::from_bits(border) } else { rng.pick(&[1e-45f32, 1e-39, 1e-38, 1e-37, 3e-37, 1e-36, 1e-3]) };
        let p = SamplingParams {
            temperature,
            top_k: rng.pick(&[0u32, 0, 1, 3]),
            top_p: rng.pick(&[1.0f32, 0.9, 0.3]),
            min_p: rng.pick(&[0.005f32, 0.05, 1.0]),
            seed: rng.next(),
            ..Default::default()
        };
        let mut ctl = SpkStepCtl {
            position: rng.next() % 1_000,
            rows: rows as u32,
            k_drafts: rows as u32 - 1,
            temperature,
            draft_temperature: 1.0,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            request_seed: p.seed,
            ..Default::default()
        };
        let mut records = vec![0u8; SLOT_BYTES as usize];
        records[..8].copy_from_slice(&ctl.position.to_le_bytes());
        let mut drafts = vec![];
        for r in 0..rows - 1 {
            let token = rng.next() as u32 % 80;
            let dist = if rng.next() % 8 == 0 { vec![(token + 1, 1.0f32)] } else { vec![(token, 1.0f32), (token + 1, 0.25), (0, 0.5)] };
            let draft = Draft { token, dist };
            ctl.window_ids[r + 1] = token;
            let to = HEADER_BYTES + r * DRAFT_BYTES;
            assert!(to + DRAFT_BYTES <= GEN_BYTES);
            records[to..to + DRAFT_BYTES].copy_from_slice(&Records::draft_bytes(&draft));
            drafts.push(draft);
        }
        let ops = SPK_SV_SAMPLE | SPK_SV_VERIFY | SPK_SV_COUPLED;
        let cands = Some((ids, lg.clone(), vec![cap as u32; rows]));
        let c = Case { logits: vec![0.0; 4], vocab: cap, rows, cands, cap: cap as u32, ctl, ops, records: Some(records) };
        let got = launch(&mut dev, &c);
        assert_eq!(got, launch(&mut ReferenceBackend::new(), &c), "case {case}: T {temperature:e}, {p:?}");
        for (r, row) in lg.chunks(cap).enumerate() {
            let at = ctl.position + 1 + r as u64;
            let token = match drafts.get(r) {
                Some(draft) => coupled_token(&mut host, row, &p, at, draft),
                None => host.token(row, &p, at),
            };
            assert_eq!(got.0[r], token, "case {case}, row {r}: T {temperature:e}, {p:?}, {:?}", drafts.get(r));
            let best = (1..cap).fold(0, |b, i| if row[i] > row[b] { i } else { b });
            if (row[best] / temperature).is_finite() {
                finite += 1;
            } else {
                assert_eq!(token, best as u32, "case {case}, row {r}: T {temperature:e}");
                infinite += 1;
            }
        }
    }
    assert!(infinite > 300 && finite > 300, "{infinite} and {finite} rows on the two sides of the border");
}

/// The greedy pick over full logits runs on every SM first, a slice of each row per block, and
/// K14 folds the slices' picks: still the largest logit, ties to the lower id even when the tied
/// logits sit in different slices, NaN never picked unless it is the first logit, -inf a
/// candidate like any other.
#[test]
fn the_greedy_pick_over_slices_of_a_row_is_the_pick_of_the_whole_row() {
    let mut dev = CudaBackend::new().unwrap();
    let greedy = SpkStepCtl { temperature: 0.0, top_p: 1.0, ..Default::default() };
    // The reference's rule, spelled out: scanning in id order, a logit replaces the pick only when
    // it is larger, so a tie keeps the lower id and nothing replaces a NaN first logit.
    let pick = |lg: &[f32]| (1..lg.len()).fold(0usize, |b, i| if lg[i] > lg[b] { i } else { b }) as u32;
    let mut rng = Rng(77);
    // Vocabularies of 1, 2, 16 and 48 slices, and some that end mid-slice.
    for vocab in [4096usize, 8193, 65_536, 196_609, 262_144, 262_145] {
        for case in 0..6u32 {
            let rows = 1 + (case as usize % 3);
            let mut logits: Vec<f32> = (0..rows * vocab).map(|_| rng.bell()).collect();
            for r in 0..rows {
                let lg = &mut logits[r * vocab..(r + 1) * vocab];
                let a = (rng.next() % vocab as u64) as usize;
                let b = (rng.next() % vocab as u64) as usize;
                match case {
                    // The largest value twice, far apart: the lower id.
                    0 => (lg[a], lg[b]) = (9.0, 9.0),
                    // The largest value at the very end of the row.
                    1 => lg[vocab - 1] = 9.0,
                    // NaN everywhere but three logits, one of them -inf.
                    2 => {
                        lg.fill(f32::NAN);
                        (lg[0], lg[a], lg[b]) = (-5.0, f32::NEG_INFINITY, -3.0);
                    }
                    // NaN first: the first logit is the pick, whatever follows.
                    3 => (lg[0], lg[a]) = (f32::NAN, 9.0),
                    // Nothing but -inf: the first.
                    4 => lg.fill(f32::NEG_INFINITY),
                    // -0.0 and +0.0 tie at the top: the lower id.
                    _ => {
                        lg.iter_mut().for_each(|v| *v = -v.abs() - 1.0);
                        (lg[a], lg[b]) = (-0.0, 0.0);
                    }
                }
            }
            let ctl = SpkStepCtl { rows: rows as u32, k_drafts: rows as u32 - 1, ..greedy };
            let c = Case { logits, vocab, rows, cands: None, cap: 0, ctl, ops: SPK_SV_SAMPLE, records: None };
            let want = launch(&mut ReferenceBackend::new(), &c);
            let got = launch(&mut dev, &c);
            assert_eq!(got, want, "vocab {vocab}, case {case}");
            for r in 0..rows {
                assert_eq!(got.0[r], pick(&c.logits[r * vocab..(r + 1) * vocab]), "vocab {vocab}, case {case}, row {r}");
            }
        }
    }
}

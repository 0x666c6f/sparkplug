//! Lever L1 on the device: `spk_m2_draft_head_screen` (kernels/l1_draft_screen.cu) against its
//! CPU definition (src/levers/l1_draft_screen.rs, through `RefM2`) and against the device full
//! head (K13 with `SPK_HEAD_FULL`) on the same inputs. Needs a CUDA device (feature `cuda`).
//!
//! What the kernel file claims, and what is asserted here:
//! - the approximate logits are the CPU's bit for bit, so the candidate lists are identical;
//! - the candidate logits are the device full head's bit for bit, on both paths K03 takes
//!   (`k_linear_u4` for one row with `(D/32) % 16 == 0`, `k_linear_decode` otherwise);
//! - against the CPU's exact logits they meet K13's gate (rel ≤ 2e-3); the picks agree with the
//!   CPU's wherever its best and second-best candidates are not within that noise;
//! - the call replays from a CUDA graph with new activations.
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::layouts::int4_stride;
use sparkplug_core::numerics::{f32_to_bf16, f32_to_bf16_bytes};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::levers::l1_draft_screen::{approx_floats, build_q2, q2_weights, SPK_M2_SCREEN_BLOCKS};
use sparkplug_cuda::step_graph::{M2Backend, M2Call, RefM2, SPK_NO_DRAFT};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::fixture::Rng;
use sparkplug_format::formats::int4;

fn put<B: Backend>(b: &mut B, bytes: &[u8]) -> Dev {
    let buf = b.alloc(bytes.len() as u64, MemClass::Scratch).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn read<B: Backend>(b: &mut B, at: Dev, n: usize) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n];
    b.read(at, &mut v).unwrap();
    v
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// One call's shape and inputs.
#[derive(Clone, Copy)]
struct Case {
    v: usize,
    d: usize,
    rows: u32,
    cap: u32,
    margin: f32,
    seed: u64,
    shortlist: bool,
    /// Activation rows replaced by NaN, and by zeros.
    nan_row: Option<usize>,
    zero_row: Option<usize>,
}

impl Case {
    fn new(v: usize, d: usize, rows: u32, cap: u32, margin: f32, seed: u64) -> Case {
        Case { v, d, rows, cap, margin, seed, shortlist: true, nan_row: None, zero_row: None }
    }
}

/// The tensors of a case as bytes: a random INT4G32_T16 head through the converter's quantizer,
/// its load-time Q2 copy, BF16 activations and a shortlist.
struct Host {
    head: Vec<u8>,
    codes: Vec<u8>,
    params: Vec<u8>,
    x: Vec<u8>,
    shortlist: Vec<u8>,
}

fn activations(rng: &mut Rng, c: &Case) -> Vec<u8> {
    let d = c.d;
    let mut x: Vec<f32> = (0..c.rows as usize * d).map(|_| rng.normal()).collect();
    if let Some(r) = c.nan_row {
        x[r * d..(r + 1) * d].fill(f32::NAN);
    }
    if let Some(r) = c.zero_row {
        x[r * d..(r + 1) * d].fill(0.0);
    }
    f32_to_bf16_bytes(&x)
}

fn host(c: &Case) -> Host {
    let mut rng = Rng::new(c.seed);
    let w: Vec<f32> = (0..c.v * c.d).map(|_| rng.normal() * 0.05).collect();
    let head = int4::pack(&int4::quantize(&w, c.v, c.d));
    let (codes, params) = build_q2(&head, c.v, c.d, threads());
    let x = activations(&mut rng, c);
    let shortlist = (0..c.v as u32).flat_map(|i| (1000 + 3 * i).to_le_bytes()).collect();
    Host { head, codes, params, x, shortlist }
}

/// The head descriptor of an INT4G32_T16 tensor `[v, d]` at `dev`.
fn head_weight(dev: Dev, v: usize, d: usize) -> SpkWeight {
    SpkWeight {
        dev,
        bytes: (v / 16) as u64 * int4_stride(d as u64),
        format: TensorFormat::Int4G32T16 as u32,
        n: v as u32,
        k: d as u32,
        group: 32,
        tile_rows: 16,
        stride_bytes: int4_stride(d as u64),
        ..Default::default()
    }
}

/// The tensors on a backend and the arguments of the call; outputs zero-filled, a control block
/// whose trunk candidate counts must survive.
fn place<B: Backend>(b: &mut B, h: &Host, c: &Case) -> SpkHeadArgs {
    let (v, d, rows, cap) = (c.v, c.d, c.rows as usize, c.cap as usize);
    let head = put(b, &h.head);
    let (codes, params) = (put(b, &h.codes), put(b, &h.params));
    let (q2_codes, q2_params) = q2_weights(codes, params, v as u32, d as u32);
    let shortlist = if c.shortlist { put(b, &h.shortlist) } else { 0 };
    let ctl = put(b, &SpkStepCtl { cand_count: [7; 8], ..Default::default() }.to_bytes());
    SpkHeadArgs {
        head: head_weight(head, v, d),
        q2_codes,
        q2_params,
        shortlist,
        x: put(b, &h.x),
        approx: put(b, &vec![0u8; approx_floats(rows as u64, v as u64) as usize * 4]),
        cand_ids: put(b, &vec![0u8; rows * cap * 4]),
        cand_logits: put(b, &vec![0u8; rows * cap * 4]),
        argmax_out: put(b, &vec![0u8; rows * 4]),
        ctl,
        margin: c.margin,
        ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX,
        rows: c.rows,
        cap: c.cap,
        ..Default::default()
    }
}

/// What a call wrote.
struct Out {
    /// Per row, the V approximate logits (the 64 floats of kernel scratch after them excluded).
    approx: Vec<Vec<f32>>,
    /// Per row, the candidate ids up to the terminator, and the terminator if there is one.
    ids: Vec<Vec<u32>>,
    terminated: Vec<bool>,
    /// Per row, the exact logits of the candidates.
    logits: Vec<Vec<f32>>,
    picks: Vec<u32>,
    ctl: SpkStepCtl,
}

fn outputs<B: Backend>(b: &mut B, a: &SpkHeadArgs) -> Out {
    let (v, rows, cap) = (a.head.n as usize, a.rows as usize, a.cap as usize);
    let pitch = v + SPK_M2_SCREEN_BLOCKS as usize;
    let approx = f32s(&read(b, a.approx, rows * pitch * 4));
    let ids = u32s(&read(b, a.cand_ids, rows * cap * 4));
    let logits = f32s(&read(b, a.cand_logits, rows * cap * 4));
    let mut out = Out {
        approx: vec![],
        ids: vec![],
        terminated: vec![],
        logits: vec![],
        picks: u32s(&read(b, a.argmax_out, rows * 4)),
        ctl: SpkStepCtl::from_bytes(&read(b, a.ctl, SpkStepCtl::BYTES)),
    };
    for r in 0..rows {
        out.approx.push(approx[r * pitch..r * pitch + v].to_vec());
        let row = &ids[r * cap..(r + 1) * cap];
        let n = row.iter().position(|&i| i == SPK_NO_DRAFT).unwrap_or(cap);
        out.ids.push(row[..n].to_vec());
        out.terminated.push(n < cap);
        out.logits.push(logits[r * cap..r * cap + n].to_vec());
    }
    out
}

/// The device full head on the call's activations, with the same `rows`: logits and picks.
fn full_head(b: &mut CudaBackend, a: &SpkHeadArgs) -> (Vec<f32>, Vec<u32>) {
    let (v, rows) = (a.head.n as usize, a.rows as usize);
    let logits = put(b, &vec![0u8; rows * v * 4]);
    let out = put(b, &vec![0u8; rows * 4]);
    let full = SpkHeadArgs {
        head: a.head,
        shortlist: a.shortlist,
        x: a.x,
        logits,
        argmax_out: out,
        ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX,
        rows: a.rows,
        ..Default::default()
    };
    b.launch(&KernelCall::HeadScreen(&full)).unwrap();
    (f32s(&read(b, logits, rows * v * 4)), u32s(&read(b, out, rows * 4)))
}

/// The CPU definition's pick among candidates: the largest, ties to the earlier, NaN first stays.
fn pick(exact: &[f32]) -> usize {
    exact.iter().enumerate().skip(1).fold(0, |best, (i, &e)| if e > exact[best] { i } else { best })
}

fn same_bits(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn rel(x: &[f32], reference: &[f32]) -> f64 {
    let num: f64 = x.iter().zip(reference).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = reference.iter().map(|&b| (b as f64).powi(2)).sum();
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// Candidates per row, for the callers' own assertions.
struct Seen {
    candidates: Vec<usize>,
}

/// Runs a case on the device and on `RefM2` and asserts everything the kernel file claims.
fn check(c: &Case) -> Seen {
    let h = host(c);
    let mut dev = CudaBackend::new().unwrap();
    let mut cpu = RefM2::new();
    let da = place(&mut dev, &h, c);
    let ca = place(&mut cpu, &h, c);
    dev.launch_m2(&M2Call::DraftHeadScreen(da)).unwrap();
    cpu.launch_m2(&M2Call::DraftHeadScreen(ca)).unwrap();
    let (got, want) = (outputs(&mut dev, &da), outputs(&mut cpu, &ca));
    let (full, full_picks) = full_head(&mut dev, &da);
    let v = c.v;
    let mut seen = Seen { candidates: vec![] };
    for r in 0..c.rows as usize {
        let what = format!("[{} x {}], {} rows, row {r}", c.v, c.d, c.rows);
        let bad = (0..v).find(|&i| !same_bits(got.approx[r][i], want.approx[r][i]));
        assert!(bad.is_none(), "{what}: approx[{}] = {} on the device, {} on the CPU", bad.unwrap(), got.approx[r][bad.unwrap()], want.approx[r][bad.unwrap()]);
        assert_eq!(got.ids[r], want.ids[r], "{what}: candidate ids");
        assert_eq!(got.terminated[r], want.terminated[r], "{what}: terminator");
        let ids = &got.ids[r];
        seen.candidates.push(ids.len());
        // Bit for bit the full head's numbers.
        for (&i, &l) in ids.iter().zip(&got.logits[r]) {
            let f = full[r * v + i as usize];
            assert!(same_bits(l, f), "{what}: head row {i}: candidate logit {l:e} ({:#010x}), full head {f:e} ({:#010x})", l.to_bits(), f.to_bits());
        }
        // The CPU's exact logits within K13's gate.
        let e = rel(&got.logits[r], &want.logits[r]);
        assert!(e <= 2e-3, "{what}: candidate logits rel {e:e} against the CPU");
        // The pick is the argmax of the device's candidate logits, through the shortlist.
        let map = |id: u32| if c.shortlist { 1000 + 3 * id } else { id };
        let expect = if ids.is_empty() { SPK_NO_DRAFT } else { map(ids[pick(&got.logits[r])]) };
        assert_eq!(got.picks[r], expect, "{what}: pick");
        // And the CPU's wherever its two best candidates are apart by more than the noise.
        let mut sorted: Vec<f32> = want.logits[r].iter().copied().filter(|l| l.is_finite()).collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let clear = sorted.len() < 2 || sorted[0] - sorted[1] > 1e-3 * sorted[0].abs().max(1.0);
        if clear {
            assert_eq!(got.picks[r], want.picks[r], "{what}: pick against the CPU");
        }
        // The full head's argmax, when the screen kept it.
        if !ids.is_empty() && full_picks[r] != SPK_NO_DRAFT {
            let full_best = (0..v).fold(0, |b, i| if full[r * v + i] > full[r * v + b] { i } else { b });
            if ids.contains(&(full_best as u32)) {
                assert_eq!(got.picks[r], full_picks[r], "{what}: the screen kept the full head's argmax");
            }
        }
    }
    assert_eq!(got.ctl.flags_out, want.ctl.flags_out, "NUMERIC_FAULT as the CPU raises it");
    assert_eq!(got.ctl.cand_count, [7; 8], "the trunk's candidate counts are not touched");
    seen
}

#[test]
fn one_row_on_the_integer_path_with_eight_column_ranges() {
    // K03 for one row with D/32 = 32: k_linear_u4, KS = 8 (4 · KS ≤ 32), ranges of 4 groups.
    let seen = check(&Case::new(512, 1024, 1, 64, 2.0, 11));
    assert!((1..512).contains(&seen.candidates[0]), "the screen screened: {:?}", seen.candidates);
}

#[test]
fn one_row_on_the_integer_path_with_twelve_column_ranges() {
    // D/32 = 48: three zero-point lines, KS = 12.
    check(&Case { shortlist: false, ..Case::new(256, 1536, 1, 32, 1.5, 12) });
}

#[test]
fn one_row_on_the_integer_path_with_uneven_column_ranges() {
    // D/32 = 64 with KS = 12: ranges of 5 or 6 groups that start inside a line of scales.
    check(&Case::new(256, 2048, 1, 32, 1.5, 23));
}

#[test]
fn one_row_on_the_integer_path_with_two_column_ranges() {
    // 1,024 tiles: more than two ranges per tile would pass the 2,304 warps of a round, KS = 2.
    check(&Case { shortlist: false, ..Case::new(16_384, 512, 1, 64, 2.0, 24) });
}

#[test]
fn one_row_on_the_tensor_core_path() {
    // D/32 = 18 is not a multiple of 16: k_linear_decode<INT4> even for one row, KS = 8.
    check(&Case::new(1024, 576, 1, 64, 2.0, 13));
}

#[test]
fn four_rows_on_the_integer_path() {
    // A decode window of a matrix whose single row takes k_linear_u4: every row has that kernel's
    // numbers (k_linear_u4_rows), and so does every row's rescore.
    let seen = check(&Case::new(1024, 1024, 4, 64, 2.0, 14));
    assert!(seen.candidates.iter().all(|n| (1..=64).contains(n)), "{:?}", seen.candidates);
}

#[test]
fn four_rows_on_the_tensor_core_path() {
    // D/32 = 18: k_linear_decode<INT4> for the four rows in one pass, each in its own B column.
    let seen = check(&Case::new(1024, 576, 4, 64, 2.0, 16));
    assert!(seen.candidates.iter().all(|n| (1..=64).contains(n)), "{:?}", seen.candidates);
}

#[test]
fn the_largest_cap_with_more_candidates_than_rescoring_blocks() {
    // Margin 3 against logits of spread ~1.1 keeps a few hundred of 2,048 rows at level 0: more
    // candidates than the 128 rescoring blocks of a row, so the blocks loop.
    let seen = check(&Case::new(2048, 512, 2, 512, 3.0, 15));
    assert!(seen.candidates.iter().any(|&n| n > 128), "{:?}", seen.candidates);
}

#[test]
fn the_margin_shrinks_until_the_candidates_fit() {
    // A margin far above the spread: every row passes the first levels, the cap of 8 forces the
    // descent (and with all rows passing even margin/16, the last level's ties).
    let seen = check(&Case::new(512, 512, 2, 8, 100.0, 16));
    assert!(seen.candidates.iter().all(|n| (1..=8).contains(n)), "{:?}", seen.candidates);
}

#[test]
fn a_nan_row_proposes_nothing_and_a_zero_row_ties_everywhere() {
    // Row 1 NaN: no candidate, SPK_NO_DRAFT, NUMERIC_FAULT. Row 2 zero: every approximate logit
    // ties at the best on every level, so the cap lowest ids, exact logits all zero, pick id 0.
    let c = Case { nan_row: Some(1), zero_row: Some(2), ..Case::new(256, 512, 3, 16, 2.0, 17) };
    let seen = check(&c);
    assert_eq!((seen.candidates[1], seen.candidates[2]), (0, 16));
}

#[test]
fn a_nan_row_alone_on_the_integer_path() {
    let c = Case { nan_row: Some(0), ..Case::new(256, 512, 1, 16, 2.0, 18) };
    assert_eq!(check(&c).candidates, vec![0]);
}

/// What the entries of a draft-head call with SPK_HEAD_DRAW asked for: a control block each, with
/// its records where it has any.
struct Drawn {
    ctls: Vec<SpkStepCtl>,
    /// Per entry, the two generations of its records.
    records: Vec<Vec<u8>>,
    ids: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
}

/// Runs the draft head for drafts `0 .. drafts` of `c.rows` entries, as the step program does (one
/// row an entry, the draft into `window_ids[1 + j]` of its control block), and checks after every
/// draft what `sampled_drafts` defines, over the candidates the backend itself rescored: the token
/// is the draw of the draft's stream over what `min_p` keeps at the drafter's temperature, the
/// record holds the token and that distribution bit for bit, draft 0 begins the other generation
/// and leaves the one the step began with alone, and an entry without records gets the best token.
///
/// `by_entry`: one call an entry, which is how a CPU backend takes a call for several
/// (`KernelCall::split_entries`); the device takes them in one.
fn check_drawn<B: M2Backend>(b: &mut B, c: &Case, drafts: usize, td: f32, min_p: f32, by_entry: bool) -> Drawn {
    use sparkplug_core::sampled_drafts::{draft_dist, draw_draft, Draft, Records, DRAFT_BYTES, GEN_BYTES, HEADER_BYTES, SLOT_BYTES};
    let h = host(c);
    let (entries, cap) = (c.rows as usize, c.cap as usize);
    let stride = SpkStepCtl::BYTES as u64;
    let mut a = place(b, &h, c);
    let records = put(b, &vec![0xFFu8; entries * SLOT_BYTES as usize]);
    // The last entry has no records, the first asks for the confidence too, the second starts in generation 1.
    let before: Vec<SpkStepCtl> = (0..entries)
        .map(|e| SpkStepCtl {
            request_seed: 0x9E37_79B9_7F4A_7C15 ^ (c.seed + e as u64),
            position: 1_000 + 77 * e as u64,
            min_p,
            temperature: 1.0,
            draft_temperature: td,
            draft_records: if e + 1 == entries && entries > 1 { 0 } else { records + e as u64 * SLOT_BYTES },
            draft_gen: (e == 1) as u32,
            flags_in: if e == 0 { CTL_IN_DRAFT_CONFIDENCE } else { 0 },
            cand_count: [7; 8],
            ..Default::default()
        })
        .collect();
    let ctls = put(b, &before.iter().flat_map(|c| c.to_bytes()).collect::<Vec<u8>>());
    let mut out = Drawn { ctls: vec![], records: vec![], ids: vec![], logits: vec![] };
    for j in 0..drafts {
        (a.ctl, a.entry_rows, a.argmax_stride, a.draft_index) = (0, 1, stride as u32, 1 + j as u32);
        a.argmax_out = ctls + SpkStepCtl::window_id_offset(1 + j);
        a.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX | SPK_HEAD_DRAW;
        a.reserved = SPK_M2_HEAD_DRAFT;
        let calls = if by_entry { KernelCall::HeadScreen(&a).split_entries().unwrap().unwrap() } else { vec![OwnedCall::HeadScreen(a)] };
        for call in calls {
            let OwnedCall::HeadScreen(one) = call else { unreachable!() };
            b.launch_m2(&M2Call::DraftHeadScreen(one)).unwrap();
        }
        let ids = u32s(&read(b, a.cand_ids, entries * cap * 4));
        let logits = f32s(&read(b, a.cand_logits, entries * cap * 4));
        for e in 0..entries {
            let what = format!("[{} x {}], entry {e}, draft {j}", c.v, c.d);
            let ctl = SpkStepCtl::from_bytes(&read(b, ctls + e as u64 * stride, stride as usize));
            let n = ids[e * cap..(e + 1) * cap].iter().position(|&i| i == SPK_NO_DRAFT).unwrap_or(cap);
            let map = |id: u32| if c.shortlist { 1000 + 3 * id } else { id };
            let cands: Vec<(u32, f32)> = (0..n).map(|i| (map(ids[e * cap + i]), logits[e * cap + i])).collect();
            let exact: Vec<f32> = cands.iter().map(|c| c.1).collect();
            let best = if n == 0 { SPK_NO_DRAFT } else { cands[pick(&exact)].0 };
            if before[e].draft_records == 0 {
                assert_eq!(ctl.window_ids[1 + j], best, "{what}: without records, the best token");
                assert_eq!(ctl.draft_gen, before[e].draft_gen, "{what}: the generation of an entry without records");
                continue;
            }
            let dist = if n > 0 && exact.iter().all(|l| l.is_finite()) { draft_dist(cands.iter().copied(), td, min_p) } else { vec![] };
            let token = if dist.is_empty() { best } else { draw_draft(&dist, ctl.request_seed, ctl.position + 1 + j as u64) };
            assert_eq!(ctl.window_ids[1 + j], token, "{what}: the draft ({} candidates, {} kept)", n, dist.len());
            let gen = (before[e].draft_gen ^ 1) as u64;
            assert_eq!(ctl.draft_gen as u64, gen, "{what}: draft 0 moved to the other generation, once");
            let at = before[e].draft_records + gen * GEN_BYTES as u64;
            let header = read(b, at, HEADER_BYTES);
            assert_eq!(header[..8], ctl.position.to_le_bytes(), "{what}: the position the drafts were made at");
            let record = read(b, at + (HEADER_BYTES + j * DRAFT_BYTES) as u64, DRAFT_BYTES);
            let want = Records::draft_bytes(&Draft { token, dist: dist.clone() });
            let filled = 8 + 4 * dist.len();
            assert_eq!(record[..filled], want[..filled], "{what}: the token, the count and the ids");
            assert_eq!(record[8 + 4 * 512..8 + 4 * (512 + dist.len())], want[8 + 4 * 512..8 + 4 * (512 + dist.len())], "{what}: the weights");
            // The later drafts of the generation hold nothing until they are made.
            for later in j + 1..7 {
                assert_eq!(u32s(&read(b, at + (HEADER_BYTES + later * DRAFT_BYTES + 4) as u64, 4)), [0], "{what}: draft {later} is empty");
            }
            let other = before[e].draft_records + (gen ^ 1) * GEN_BYTES as u64;
            assert!(read(b, other, GEN_BYTES).iter().all(|&x| x == 0xFF), "{what}: the generation the step began with was written");
            if e == 0 {
                assert!(n == 0 || ctl.draft_confidence[j] > 0.0, "{what}: the confidence");
            } else {
                assert_eq!(ctl.draft_confidence, [0.0; 7], "{what}: no confidence was asked for");
            }
            assert_eq!(ctl.cand_count, [7; 8], "{what}: the trunk's candidate counts");
        }
        if j + 1 == drafts {
            out.ids = (0..entries).map(|e| ids[e * cap..(e + 1) * cap].to_vec()).collect();
            out.logits = (0..entries).map(|e| logits[e * cap..(e + 1) * cap].to_vec()).collect();
        }
    }
    out.ctls = (0..entries).map(|e| SpkStepCtl::from_bytes(&read(b, ctls + e as u64 * stride, stride as usize))).collect();
    out.records = (0..entries).map(|e| read(b, records + e as u64 * SLOT_BYTES, SLOT_BYTES as usize)).collect();
    out
}

/// SPK_HEAD_DRAW on the device and on the CPU: each draws what `sampled_drafts` defines over its
/// own candidates (`check_drawn`). Their exact logits differ in the last places (K13's gate), so
/// the tokens are compared only through that definition. Over the cases, drafts other than the
/// best token are drawn: the rule is at work.
#[test]
fn a_sampled_draft_is_the_cpu_draw_over_the_candidates_of_the_backend() {
    let mut dev = CudaBackend::new().unwrap();
    let mut cpu = RefM2::new();
    let cases = [
        (Case::new(1024, 1024, 4, 64, 2.0, 41), 0.8, 0.005),
        (Case::new(2048, 512, 2, 512, 3.0, 42), 1.0, 0.005),
        (Case::new(2048, 512, 3, 512, 3.0, 43), 0.48, 0.02),
        (Case { shortlist: false, ..Case::new(1024, 576, 4, 64, 2.0, 44) }, 0.8, 0.005),
        (Case::new(512, 512, 2, 8, 100.0, 45), 0.25, 0.3),
        (Case { nan_row: Some(1), zero_row: Some(2), ..Case::new(256, 512, 4, 16, 2.0, 46) }, 0.8, 0.005),
        (Case::new(512, 1024, 1, 64, 2.0, 47), 0.8, 1.0),
    ];
    let mut not_the_best = 0;
    for (c, td, min_p) in cases {
        let got = check_drawn(&mut dev, &c, 3, td, min_p, false);
        check_drawn(&mut cpu, &c, 3, td, min_p, true);
        for (e, ctl) in got.ctls.iter().enumerate() {
            let n = got.ids[e].iter().position(|&i| i == SPK_NO_DRAFT).unwrap_or(c.cap as usize);
            if ctl.draft_records != 0 && n > 0 {
                let map = |id: u32| if c.shortlist { 1000 + 3 * id } else { id };
                not_the_best += (ctl.window_ids[3] != map(got.ids[e][pick(&got.logits[e][..n])])) as u32;
            }
        }
    }
    assert!(not_the_best >= 3, "{not_the_best} drafts were not the best token");
}

/// A random INT4G32_T16 head straight from bytes (random codes, zero points and positive BF16
/// scales): the draft head's shape without the quantizer's cost.
fn random_head_bytes(rng: &mut Rng, v: usize, d: usize) -> Vec<u8> {
    let (g, stride) = (d / 32, int4_stride(d as u64) as usize);
    let mut bytes = vec![0u8; v / 16 * stride];
    for tile in bytes.chunks_exact_mut(stride) {
        for b in &mut tile[..g * 256] {
            *b = (rng.uniform() * 256.0) as u8;
        }
        for s in tile[g * 256..g * 288].chunks_exact_mut(2) {
            s.copy_from_slice(&f32_to_bf16(0.002 + 0.004 * rng.uniform()).to_le_bytes());
        }
        for z in &mut tile[g * 288..g * 296] {
            *z = (rng.uniform() * 256.0) as u8;
        }
    }
    bytes
}

#[test]
fn at_the_draft_heads_shape_the_candidates_carry_the_full_heads_logits() {
    // [44,800 × 3,072]: 2,800 tiles, KS = 1 on both paths, 704 threads per screen block. Device
    // only — the CPU oracle at this size is the small cases' job.
    let (v, d) = (44_800usize, 3072usize);
    let mut rng = Rng::new(19);
    let head = random_head_bytes(&mut rng, v, d);
    let (codes, params) = build_q2(&head, v, d, threads());
    for rows in [1u32, 2] {
        let c = Case::new(v, d, rows, 512, 10.0, 20 + rows as u64);
        let h = Host { head: head.clone(), codes: codes.clone(), params: params.clone(), x: activations(&mut rng, &c), shortlist: vec![] };
        let c = Case { shortlist: false, ..c };
        let mut dev = CudaBackend::new().unwrap();
        let a = place(&mut dev, &h, &c);
        dev.launch_m2(&M2Call::DraftHeadScreen(a)).unwrap();
        let got = outputs(&mut dev, &a);
        let (full, full_picks) = full_head(&mut dev, &a);
        for r in 0..rows as usize {
            let ids = &got.ids[r];
            assert!(!ids.is_empty() && ids.len() <= 512 && ids.windows(2).all(|w| w[0] < w[1]), "rows {rows}, row {r}: {} candidates", ids.len());
            for (&i, &l) in ids.iter().zip(&got.logits[r]) {
                assert!(same_bits(l, full[r * v + i as usize]), "rows {rows}, row {r}, head row {i}: {l:e} against {:e}", full[r * v + i as usize]);
            }
            assert_eq!(got.picks[r], ids[pick(&got.logits[r])], "rows {rows}, row {r}: pick");
            if ids.contains(&full_picks[r]) {
                assert_eq!(got.picks[r], full_picks[r], "rows {rows}, row {r}: the screen kept the full head's argmax");
            }
        }
        assert_eq!(got.ctl.flags_out, 0);
    }
}

fn assert_same(got: &Out, want: &Out, what: &str) {
    for (g, w) in got.approx.iter().zip(&want.approx) {
        assert!(g.iter().zip(w).all(|(&p, &q)| same_bits(p, q)), "{what}: approx");
    }
    assert_eq!((&got.ids, &got.picks), (&want.ids, &want.picks), "{what}: candidates and picks");
    for (g, w) in got.logits.iter().zip(&want.logits) {
        assert!(g.iter().zip(w).all(|(&p, &q)| same_bits(p, q)), "{what}: candidate logits");
    }
}

#[test]
fn the_screen_replays_from_a_graph_with_new_activations() {
    let c = Case::new(512, 1024, 1, 64, 2.0, 21);
    let h = host(&c);
    let mut dev = CudaBackend::new().unwrap();
    let a = place(&mut dev, &h, &c);
    dev.launch_m2(&M2Call::DraftHeadScreen(a)).unwrap();
    let eager = outputs(&mut dev, &a);
    dev.begin_graph().unwrap();
    dev.launch_m2(&M2Call::DraftHeadScreen(a)).unwrap();
    let g = dev.end_graph().unwrap();
    dev.run_graph(g).unwrap();
    let first = outputs(&mut dev, &a);
    assert_same(&first, &eager, "replay on the captured activations");
    // New activations at the same address, nothing else written: the replay follows them.
    let x2 = activations(&mut Rng::new(99), &c);
    dev.write(a.x, &x2).unwrap();
    dev.run_graph(g).unwrap();
    let second = outputs(&mut dev, &a);
    dev.launch_m2(&M2Call::DraftHeadScreen(a)).unwrap();
    let eager2 = outputs(&mut dev, &a);
    assert_same(&second, &eager2, "replay on new activations");
    assert!(first.approx[0] != second.approx[0], "the second replay saw other activations");
}

#[test]
fn malformed_calls_are_rejected() {
    let c = Case::new(64, 64, 1, 8, 2.0, 22);
    let h = host(&c);
    let mut dev = CudaBackend::new().unwrap();
    let ok = place(&mut dev, &h, &c);
    dev.launch_m2(&M2Call::DraftHeadScreen(ok)).unwrap();
    for (bad, why) in [
        (SpkHeadArgs { ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, ..ok }, "the full head"),
        (SpkHeadArgs { ops: SPK_HEAD_SCREEN | SPK_HEAD_FULL, ..ok }, "the screen with the full head"),
        (SpkHeadArgs { rows: 5, ..ok }, "too many rows"),
        (SpkHeadArgs { rows: 0, ..ok }, "no rows"),
        (SpkHeadArgs { cap: 513, ..ok }, "cap over the limit"),
        (SpkHeadArgs { cap: 0, ..ok }, "no cap"),
        (SpkHeadArgs { margin: -1.0, ..ok }, "a negative margin"),
        (SpkHeadArgs { margin: f32::NAN, ..ok }, "a NaN margin"),
        (SpkHeadArgs { margin: f32::INFINITY, ..ok }, "an infinite margin"),
        (SpkHeadArgs { approx: 0, ..ok }, "no approx scratch"),
        (SpkHeadArgs { cand_ids: 0, ..ok }, "no candidate ids"),
        (SpkHeadArgs { row_sel: SPK_ROWS_COMMIT, ..ok }, "a row selection"),
        (SpkHeadArgs { q2_codes: SpkWeight { bytes: 16, ..ok.q2_codes }, ..ok }, "short Q2 codes"),
        (SpkHeadArgs { q2_params: SpkWeight { format: 0, ..ok.q2_params }, ..ok }, "parameters of another format"),
        (SpkHeadArgs { head: SpkWeight { format: TensorFormat::RawBf16 as u32, ..ok.head }, ..ok }, "a head that is not INT4"),
        (SpkHeadArgs { head: SpkWeight { stride_bytes: ok.head.stride_bytes + 128, ..ok.head }, ..ok }, "a padded tile stride"),
        (SpkHeadArgs { head: SpkWeight { n: 72, ..ok.head }, ..ok }, "rows not in sixteens"),
        (SpkHeadArgs { head: SpkWeight { k: 96, ..ok.head }, ..ok }, "columns not in sixty-fours"),
    ] {
        assert!(matches!(dev.launch_m2(&M2Call::DraftHeadScreen(bad)), Err(BackendError::Invalid(_))), "{why}");
    }
    // A misaligned activation buffer is a layout the kernels cannot read.
    let misaligned = SpkHeadArgs { x: ok.x + 2, ..ok };
    assert!(matches!(dev.launch_m2(&M2Call::DraftHeadScreen(misaligned)), Err(BackendError::Unsupported(_))));
    // The rejected calls launched nothing: the device is still healthy.
    dev.launch_m2(&M2Call::DraftHeadScreen(ok)).unwrap();
    dev.sync().unwrap();
}

/// Timing aid, not a check: the screen against the full head at the draft head's shape, each
/// queued back to back. `cargo test --release -p sparkplug-cuda --features cuda --test m2_l1 --
/// --ignored --nocapture`; with `SPARKPLUG_KERNEL_TRACE=1` the shim adds the time per kernel.
#[test]
#[ignore = "timing aid"]
fn time_the_screen_at_the_draft_heads_shape() {
    let (v, d) = (44_800usize, 3072usize);
    let mut rng = Rng::new(19);
    let head = random_head_bytes(&mut rng, v, d);
    let (codes, params) = build_q2(&head, v, d, threads());
    for rows in [1u32, 3] {
        let c = Case::new(v, d, rows, 512, 10.0, 21);
        let h = Host { head: head.clone(), codes: codes.clone(), params: params.clone(), x: activations(&mut rng, &c), shortlist: vec![] };
        let c = Case { shortlist: false, ..c };
        let mut dev = CudaBackend::new().unwrap();
        let a = place(&mut dev, &h, &c);
        let logits = put(&mut dev, &vec![0u8; rows as usize * v * 4]);
        let out = put(&mut dev, &vec![0u8; rows as usize * 4]);
        let full = SpkHeadArgs { head: a.head, x: a.x, logits, argmax_out: out, ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, rows, ..Default::default() };
        for pass in 0..3 {
            let t = std::time::Instant::now();
            for _ in 0..40 {
                dev.launch_m2(&M2Call::DraftHeadScreen(a)).unwrap();
            }
            dev.sync().unwrap();
            let screen = t.elapsed().as_secs_f64() * 1e6 / 40.0;
            let t = std::time::Instant::now();
            for _ in 0..40 {
                dev.launch(&KernelCall::HeadScreen(&full)).unwrap();
            }
            dev.sync().unwrap();
            eprintln!("{rows} rows, pass {pass}: screen {screen:.1} µs, full head {:.1} µs per call", t.elapsed().as_secs_f64() * 1e6 / 40.0);
        }
    }
}

#[test]
fn shadow_draft_screen_compares_only_the_logits_of_each_row() {
    let (mut b, report) = sparkplug_cuda::shadow::ShadowBackend::new().unwrap();
    let c = Case::new(512, 512, 2, 64, 2.0, 41);
    let mut a = place(&mut b, &host(&c), &c);
    a.reserved = SPK_M2_HEAD_DRAFT;
    a.argmax_stride = 16;
    a.argmax_out = put(&mut b, &[0xa5; 32]);
    b.launch(&KernelCall::HeadScreen(&a)).unwrap();
    let stats = report.snapshot();
    assert_eq!(stats.failed, 0, "{:?}", stats.failures);
    let outputs = &stats.families["K13"].outputs;
    assert_eq!(outputs["approx"].compared, 2);
    assert_eq!(outputs["argmax"].compared, 2);
}

#[test]
fn shadow_replays_a_draw_from_the_original_generation_even_on_redo() {
    use sparkplug_core::sampled_drafts::{Records, GEN_BYTES, SLOT_BYTES};
    let (mut b, report) = sparkplug_cuda::shadow::ShadowBackend::new().unwrap();
    let c = Case::new(512, 512, 1, 64, 2.0, 41);
    let mut a = place(&mut b, &host(&c), &c);
    a.ctl = 0;
    a.reserved = SPK_M2_HEAD_DRAFT;
    a.ops |= SPK_HEAD_DRAW;
    a.entry_rows = 1;
    a.argmax_stride = SpkStepCtl::BYTES as u32;
    let records = put(&mut b, &vec![0xa5; SLOT_BYTES as usize]);
    let mut step = SpkStepCtl { draft_records: records, draft_temperature: 0.8, request_seed: 41, position: 100, ..Default::default() };
    let ctl = put(&mut b, &step.to_bytes());
    for gen in [0, 1] {
        step.draft_gen = gen;
        let old = records + gen as u64 * GEN_BYTES as u64;
        let before = read(&mut b, old, GEN_BYTES);
        let mut previous = None;
        for _ in 0..2 {
            // A redo reinstalls the step's control block, leaving the records in place.
            b.write(ctl, &step.to_bytes()).unwrap();
            for index in 1..=2 {
                a.draft_index = index;
                a.argmax_out = ctl + SpkStepCtl::window_id_offset(index as usize);
                b.launch(&KernelCall::HeadScreen(&a)).unwrap();
            }
            let after = SpkStepCtl::from_bytes(&read(&mut b, ctl, SpkStepCtl::BYTES));
            assert_eq!(after.draft_gen, gen ^ 1);
            assert!(read(&mut b, old, GEN_BYTES) == before);
            let active = Records::read(Records::current(&after).unwrap(), 2, |at, bytes| b.read(at, bytes)).unwrap();
            assert_eq!(active.position, step.position);
            for (j, draft) in active.drafts.iter().enumerate() {
                assert!(!draft.dist.is_empty());
                assert_eq!(draft.token, after.window_ids[j + 1]);
            }
            if let Some(first) = previous.replace(active.clone()) {
                assert_eq!(first, active);
            }
        }
        step.position += 1;
    }
    assert_eq!(report.snapshot().failed, 0, "{:?}", report.snapshot().failures);
}

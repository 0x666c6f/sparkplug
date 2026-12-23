//! K05, K11, K13 and K14 with NaNs among their numbers: each has the place that the device's kernels give it.
//!
//! An activation that overflowed or a damaged weight leaves NaNs in a row of logits or scores. The kernels run on over
//! them until the engine reads a `NUMERIC_FAULT`, and the other requests of the step are in the same launches. So none of
//! the kernels may panic, and what they choose is what the device chooses.
//!
//! The examples are worked out by hand. The functions `device_*` are what the kernels of `sparkplug-cuda` do, written
//! down from their source, for the drawn cases.
use super::*;
use crate::numerics::{e4m3_to_f32, f32_to_e4m3, sigmoid};

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;

/// One of `of`.
fn one<T: Copy>(seed: &mut u64, of: &[T]) -> T {
    of[((lcg(seed) + 1.0) / 2.0 * of.len() as f32) as usize]
}

/// `n` of `numbers`, with NaNs in place of none, a few, half or all of them.
fn drawn(seed: &mut u64, n: usize, numbers: &[f32]) -> Vec<f32> {
    let nans = one(seed, &[-1.0, -0.9, 0.0, 1.0]);
    (0..n).map(|_| if lcg(seed) < nans { NAN } else { one(seed, numbers) }).collect()
}

/// `n` numbers with a NaN in every third place, from the first on.
fn every_third_a_nan(n: usize, number: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..n).map(|i| if i % 3 == 0 { NAN } else { number(i) }).collect()
}

/// The bits of `v`, with one NaN for all.
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| if x.is_nan() { NAN } else { *x }.to_bits()).collect()
}

/// What K05 makes of a row: its routes, how many the control block counts, and the experts that have a group.
#[derive(Debug, PartialEq)]
struct Routed {
    ids: Vec<i32>,
    weights: Vec<u32>,
    active: u32,
    experts: Vec<usize>,
}

/// K05 over a row of logits; pruned to `(min_k, cum_mass)`.
fn route(logits: &[f32], bias: &[f32], top_k: u32, prune: Option<(u32, f32)>) -> Routed {
    let mut b = ReferenceBackend::new();
    let e = logits.len() as u32;
    let (logits_in, bias, ctl) = (f32_buf(&mut b, logits), f32_buf(&mut b, bias), ctl_buf(&mut b, &SpkStepCtl::default()));
    let (ids, weights) = (buf(&mut b, top_k as u64 * 4), buf(&mut b, top_k as u64 * 4));
    let groups = buf(&mut b, GroupsLayout::new(e, 1, top_k).bytes());
    let (min_k, cum_mass) = prune.unwrap_or_default();
    let a = SpkRouterArgs {
        gate: SpkWeight { n: e, ..Default::default() },
        bias,
        logits_in,
        ids,
        weights,
        groups,
        ctl,
        routed_scale: 2.0,
        cum_mass,
        top_k,
        min_k,
        prune: prune.is_some() as u32,
        rows: 1,
        ..Default::default()
    };
    b.launch(&KernelCall::RouterTopk(&a)).unwrap();
    Routed {
        ids: b.mem().i32s(ids, top_k as usize).unwrap(),
        weights: bits(&b.mem().f32s(weights, top_k as usize).unwrap()),
        active: read_ctl(&b, ctl).active_routes,
        experts: k05::read_groups(b.mem(), groups, e as usize, 1, top_k as usize).unwrap().iter().map(|g| g.0).collect(),
    }
}

/// `k_router_select` (k05_router.cu).
fn device_route(logits: &[f32], bias: &[f32], top_k: usize, prune: Option<(u32, f32)>) -> Routed {
    let better = |b: (f32, usize), a: (f32, usize)| b.0 > a.0 || (b.0 == a.0 && b.1 < a.1);
    let rank_in = |all: &[(f32, usize)], a| all.iter().filter(|&&b| better(b, a)).count();
    let key = |(&l, &b): (&f32, &f32)| if (sigmoid(l) + b).is_nan() { -INF } else { sigmoid(l) + b };
    let keys: Vec<(f32, usize)> = logits.iter().zip(bias).map(key).zip(0..).collect();
    // The rows of a window: the best of what is left, once for each slot.
    let mut left = keys.clone();
    let mut slots = vec![];
    for _ in 0..top_k {
        let best = left.iter().fold((-INF, usize::MAX), |a, &b| if better(b, a) { b } else { a });
        left.retain(|k| k.1 != best.1);
        slots.push((sigmoid(logits[best.1]), best.1));
    }
    // One row alone: each expert into the slot of its rank.
    assert!(slots.iter().enumerate().all(|(s, slot)| rank_in(&keys, keys[slot.1]) == s));

    let ranks: Vec<usize> = slots.iter().map(|&s| rank_in(&slots, s)).collect();
    let sum = |weights: &mut dyn Iterator<Item = f32>| weights.fold(0.0f32, |sum, w| sum + w);
    let total = sum(&mut slots.iter().map(|s| s.0));
    let keep = |s: usize| {
        let Some((min_k, cum_mass)) = prune else { return true };
        // The weight of a rank is that of the last slot which has it, or of slot 0.
        let before = sum(&mut (0..ranks[s]).map(|r| slots[ranks.iter().rposition(|&x| x == r).unwrap_or(0)].0));
        ranks[s] < min_k as usize || before / total < cum_mass
    };
    let kept: Vec<bool> = (0..top_k).map(keep).collect();
    let kept_sum = sum(&mut (0..top_k).filter(|&s| kept[s]).map(|s| slots[s].0));
    let weights: Vec<f32> = (0..top_k).map(|s| if kept[s] { slots[s].0 / kept_sum * 2.0 } else { 0.0 }).collect();
    let mut experts: Vec<usize> = (0..top_k).filter(|&s| kept[s] && weights[s] != 0.0).map(|s| slots[s].1).collect();
    experts.sort_unstable();
    Routed {
        ids: (0..top_k).map(|s| if kept[s] { slots[s].1 as i32 } else { -1 }).collect(),
        weights: bits(&weights),
        active: kept.iter().filter(|&&k| k).count() as u32,
        experts,
    }
}

#[test]
fn k05_selects_the_best_experts_from_between_nans() {
    // The higher the id, the larger the logit.
    let got = route(&every_third_a_nan(64, |e| e as f32 / 16.0), &[0.0; 64], 4, None);
    assert_eq!((got.ids, got.experts), (vec![62, 61, 59, 58], vec![58, 59, 61, 62]));
    assert!(got.weights.iter().all(|&w| f32::from_bits(w).is_finite()));
}

#[test]
fn k05_selects_a_nan_as_minus_infinity() {
    // Experts 0 and 3 are ruled out by their bias. Beside them, 1 and 4 are in the order of their ids.
    let got = route(&[0.0, NAN, 1.0, 0.0, NAN, 2.0], &[-INF, 0.0, 0.0, -INF, 0.0, 0.0], 5, None);
    assert_eq!(got.ids, [5, 2, 0, 1, 3]);
}

#[test]
fn k05_prunes_beside_a_nan_by_min_k_alone() {
    // The slots have experts 1 and 3, then the NaNs, 0 and 2. No weight is larger than a NaN: it has rank 0. And no
    // share of a sum that is a NaN is below `cum_mass`.
    let pruned = |min_k| route(&[NAN, 2.0, NAN, 1.0], &[0.0; 4], 4, Some((min_k, 0.9)));
    assert_eq!(pruned(0), Routed { ids: vec![-1; 4], weights: bits(&[0.0; 4]), active: 0, experts: vec![] });
    assert_eq!(pruned(1), Routed { ids: vec![1, -1, 0, 2], weights: bits(&[NAN, 0.0, NAN, NAN]), active: 3, experts: vec![0, 1, 2] });
    assert_eq!(pruned(2), Routed { ids: vec![1, 3, 0, 2], weights: bits(&[NAN; 4]), active: 4, experts: vec![0, 1, 2, 3] });
    // Of a row that is nothing but NaNs all ten routes stay, not the first six.
    let got = route(&[NAN; 32], &[0.0; 32], 10, Some((6, 0.9)));
    assert_eq!((got.ids, got.active), ((0..10).collect(), 10));
}

#[test]
fn k05_routes_as_the_device_does() {
    let mut seed = 5;
    for case in 0..600 {
        let e = one(&mut seed, &[10usize, 16, 33, 96]);
        let logits = drawn(&mut seed, e, &[INF, -INF, -1.5, -0.0, 0.0, 0.5, 0.75, 2.0]);
        let bias = drawn(&mut seed, e, &[0.0, 0.0, 0.0, 0.25, -0.25, -INF]);
        let top_k = one(&mut seed, &[1u32, 2, 4, 10]);
        let prune = one(&mut seed, &[None, Some((0, 0.6)), Some((1, 0.6)), Some((2, 0.9)), Some((6, 0.9))]);
        let (got, want) = (route(&logits, &bias, top_k, prune), device_route(&logits, &bias, top_k as usize, prune));
        assert_eq!(got, want, "case {case}: {top_k} of {logits:?} + {bias:?}, pruned to {prune:?}");
    }
}

/// K11's selection among positions with these `scores`, whose sizes are on the grid of E4M3. Each kind of score has a
/// head that makes it out of an element of the key. The positions of other kinds have a 0 there and get a 0 from it: ∞ · 0
/// is a NaN, but `relu` makes a 0 of that.
fn positions(scores: &[f32], topk: usize) -> Vec<i32> {
    // The query at that element and the weight of the head, for NaN, numbers from 0 on, numbers below, ∞ and −∞.
    const HEADS: [(f32, f32); 5] = [(INF, 0.0), (1.0, 1.0), (1.0, -1.0), (INF, 1.0), (INF, -1.0)];
    let mut b = ReferenceBackend::new();
    let mut q = [[0.0f32; 16]; 5];
    (0..5).for_each(|h| q[h][h] = HEADS[h].0);
    let records = scores.iter().flat_map(|&s| {
        let (head, element) = match s {
            _ if s.is_nan() => (0, 1.0),
            INF => (3, 1.0),
            f32::NEG_INFINITY => (4, 1.0),
            _ => (if s >= 0.0 { 1 } else { 2 }, s.abs()),
        };
        let mut codes = [0u8; 16];
        codes[head] = f32_to_e4m3(element);
        codes.into_iter().chain(1.0f32.to_le_bytes())
    });
    let records: Vec<u8> = records.collect();
    let index_keys = buf(&mut b, records.len() as u64);
    b.write(index_keys, &records).unwrap();
    let mut sv = SpkSlotView { capacity_tokens: scores.len() as u64, kv_layers: 1, ..Default::default() };
    sv.index_keys[0] = index_keys;
    let slot = buf(&mut b, SpkSlotView::BYTES as u64);
    b.write(slot, &sv.to_bytes()).unwrap();
    let a = SpkDsaIndexArgs {
        q_idx: bf16_buf(&mut b, &q.concat()),
        head_w: f32_buf(&mut b, &HEADS.map(|h| h.1)),
        sel: buf(&mut b, topk as u64 * 4),
        slot,
        start_position: scores.len() as u64 - 1,
        ops: SPK_DSA_TOPK,
        rows: 1,
        topk: topk as u32,
        q_heads: 1,
        head_dim: 32,
        idx_heads: 5,
        idx_dim: 16,
        ..Default::default()
    };
    b.launch(&KernelCall::DsaIndex(&a)).unwrap();
    b.mem().i32s(a.sel, topk).unwrap()
}

/// `okey` and `k_dsa_select` (k11_dsa.cu), where more than `topk` positions are visible.
fn device_positions(scores: &[f32], topk: usize) -> Vec<i32> {
    let okey = |v: f32| match v.to_bits() {
        b if b & 0x7FFF_FFFF == 0 => 0x8000_0000,
        b if b & 0x7FFF_FFFF > 0x7F80_0000 => 0,
        b if b & 0x8000_0000 != 0 => !b,
        b => b | 0x8000_0000,
    };
    let keys: Vec<u32> = scores.iter().map(|&s| okey(s)).collect();
    // The key of the last one taken: all above it are, and of its equals the last `need`.
    let mut falling = keys.clone();
    falling.sort_unstable_by_key(|&k| std::cmp::Reverse(k));
    let threshold = falling[topk - 1];
    let (above, equal) = (keys.iter().filter(|&&k| k > threshold).count(), keys.iter().filter(|&&k| k == threshold).count());
    let (skip, mut met) = (equal - (topk - above), 0);
    let mut taken = |k: u32| {
        met += (k == threshold) as usize;
        k > threshold || (k == threshold && met > skip)
    };
    (0..keys.len()).filter(|&s| taken(keys[s])).map(|s| s as i32).collect()
}

#[test]
fn k11_selects_the_best_positions_from_between_nans() {
    // The higher the position, the smaller the score.
    let scores = every_third_a_nan(40, |s| e4m3_to_f32(0x60 - s as u8));
    assert_eq!(positions(&scores, 4), [1, 2, 4, 5]);
}

#[test]
fn k11_takes_a_position_without_a_score_last_and_the_higher_one_first() {
    // Seven of 40 positions have a score.
    let mut scores = [NAN; 40];
    for (s, score) in [(3, 2.0), (4, 2.0), (9, -1.0), (17, INF), (20, 0.5), (21, -INF), (30, 0.0)] {
        scores[s] = score;
    }
    assert_eq!(positions(&scores, 2), [4, 17], "of equal scores that of the higher position");
    assert_eq!(positions(&scores, 5), [3, 4, 17, 20, 30]);
    assert_eq!(positions(&scores, 7), [3, 4, 9, 17, 20, 21, 30], "−∞ is a score");
    assert_eq!(positions(&scores, 10), [3, 4, 9, 17, 20, 21, 30, 37, 38, 39]);
}

#[test]
fn k11_selects_as_the_device_does() {
    let mut seed = 11;
    for case in 0..600 {
        let topk = one(&mut seed, &[1usize, 3, 8, 24]);
        let n = topk + one(&mut seed, &[1, 2, 17, 90]);
        let scores = drawn(&mut seed, n, &[INF, -INF, -3.0, -0.5, -0.0, 0.0, 0.5, 0.625, 1.0, 2.0]);
        assert_eq!(positions(&scores, topk), device_positions(&scores, topk), "case {case}: {topk} of {scores:?}");
    }
}

/// K13's screen and rescore of `rows` rows of `x`. The approximate logit of head row `r` is `offsets[r] · Σx`, the
/// exact one `r · Σx`.
fn screened(b: &mut ReferenceBackend, offsets: &[f32], x: &[f32], ctl: Dev, cap: u32) -> SpkHeadArgs {
    let (q2_codes, q2_params) = q2_constant_rows(b, offsets);
    let head: Vec<f32> = (0..offsets.len()).flat_map(|r| [r as f32; 64]).collect();
    let rows = x.len() as u32 / 64;
    SpkHeadArgs {
        head: bf16_weight(b, offsets.len() as u32, 64, &head),
        q2_codes,
        q2_params,
        x: bf16_buf(b, x),
        cand_ids: buf(b, (rows * cap * 4) as u64),
        cand_logits: buf(b, (rows * cap * 4) as u64),
        ctl,
        margin: 2.5,
        ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE,
        rows,
        cap,
        ..Default::default()
    }
}

/// `k_head_collect` and `k_head_order` (k13_screen.cu): the candidates, and whether there were more.
fn device_candidates(approx: &[f32], margin: f32, min_rank: usize, cap: usize) -> (Vec<u32>, bool) {
    let order_key = |a: f32| match a.to_bits() {
        u if u & 0x7FFF_FFFF == 0 => 0x8000_0000,
        u if u & 0x8000_0000 != 0 => !u,
        u => u | 0x8000_0000,
    };
    // `fmaxf` passes over a NaN, as `f32::max` does.
    let threshold = order_key(approx.iter().fold(-INF, |best, &a| best.max(a)) - margin);
    let numbers = approx.iter().zip(0u32..).filter(|(a, _)| !a.is_nan());
    let mut keys: Vec<u64> = numbers.map(|(&a, i)| (!order_key(a) as u64) << 32 | i as u64).collect();
    keys.sort_unstable();
    let within = keys.iter().filter(|&&k| !((k >> 32) as u32) >= threshold).count();
    let n = within.max(min_rank.min(keys.len()));
    (keys[..n.min(cap)].iter().map(|&k| k as u32).collect(), n > cap)
}

#[test]
fn k13_has_no_nan_for_a_candidate_and_raises_a_fault() {
    let mut b = ReferenceBackend::new();
    let offsets = every_third_a_nan(32, |r| r as f32);
    let ctl = ctl_buf(&mut b, &SpkStepCtl::default());
    let a = screened(&mut b, &offsets, &[1.0 / 64.0; 64], ctl, 8);
    // The screen by itself looks for no candidates, and at no logit.
    let approx = buf(&mut b, 32 * 4);
    b.launch(&KernelCall::HeadScreen(&SpkHeadArgs { approx, ops: SPK_HEAD_SCREEN, ..a })).unwrap();
    assert_eq!(bits(&b.mem().f32s(approx, 32).unwrap()), bits(&offsets));
    assert_eq!(read_ctl(&b, ctl).to_bytes(), SpkStepCtl::default().to_bytes());
    // Within 2.5 of the best, row 31, is row 29. The best four are 31, 29, 28 and 26: a NaN has no rank.
    for (min_rank, want) in [(0, vec![31, 29]), (4, vec![31, 29, 28, 26])] {
        b.launch(&KernelCall::HeadScreen(&SpkHeadArgs { min_rank, ..a })).unwrap();
        let c = read_ctl(&b, ctl);
        // Every exact logit is a number. The fault is the screen's.
        assert_eq!((c.cand_count[0], c.flags_out), (want.len() as u32, CTL_NUMERIC_FAULT));
        assert_eq!(b.mem().u32s(a.cand_ids, want.len()).unwrap(), want);
        assert_eq!(b.mem().f32s(a.cand_logits, want.len()).unwrap(), want.iter().map(|&r| r as f32).collect::<Vec<_>>());
    }
}

#[test]
fn k13_and_k14_take_a_row_of_nans_for_the_fault_of_its_entry_alone() {
    for (temperature, min_rank) in [(0.0, 0), (0.0, 4), (0.7, 0), (0.7, 4)] {
        let mut b = ReferenceBackend::new();
        // Two entries of two rows. One activation of the first entry's second row is not a number, so no logit is.
        let mut x = [1.0 / 64.0; 4 * 64];
        x[64 + 7] = NAN;
        let entry = SpkStepCtl { temperature, min_p: 1.0, k_drafts: 1, rows: 2, ..Default::default() };
        let ctl = ctl_bufs(&mut b, &[entry; 2]);
        let offsets: [f32; 16] = std::array::from_fn(|r| -(r as f32));
        let a = SpkHeadArgs { min_rank, entry_rows: 2, ..screened(&mut b, &offsets, &x, ctl, 4) };
        // What the step before left in the lists.
        b.mem_mut().put_u32(a.cand_ids, &[9; 16]).unwrap();
        b.mem_mut().put_f32(a.cand_logits, &[0.25; 16]).unwrap();
        b.launch(&KernelCall::HeadScreen(&a)).unwrap();
        let n = if min_rank == 0 { 3 } else { 4 };
        let left = |b: &ReferenceBackend| [0, 1].map(|e| read_ctl_of(b, ctl, e)).map(|c| (c.cand_count[0], c.cand_count[1], c.flags_out));
        assert_eq!(left(&b), [(n, 0, CTL_NUMERIC_FAULT), (n, n, 0)]);
        assert_eq!(b.mem().u32s(a.cand_ids + 16, 4).unwrap(), [9; 4], "nothing is written for a row without candidates");
        assert_eq!(b.mem().f32s(a.cand_logits + 16, 4).unwrap(), [0.25; 4]);
        // Its token is nobody's: the one at the head of the list. The other rows have the best of their candidates.
        let sampled = buf(&mut b, 16);
        let s = SpkSampleArgs {
            ctl,
            cand_ids: a.cand_ids,
            cand_logits: a.cand_logits,
            sampled,
            ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
            rows: 4,
            cap: 4,
            vocab: 16,
            ring_entries: 4,
            entry_rows: 2,
            ..Default::default()
        };
        b.launch(&KernelCall::SampleVerify(&s)).unwrap();
        assert_eq!(b.mem().u32s(sampled, 4).unwrap(), [n - 1, 9, n - 1, n - 1]);
        assert_eq!(left(&b).map(|c| c.2), [CTL_NUMERIC_FAULT, 0], "the fault stands until the engine has read it");
    }
}

#[test]
fn k14_without_a_candidate_is_an_error_unless_the_head_raised_a_fault() {
    let mut b = ReferenceBackend::new();
    let (cand_ids, cand_logits, sampled) = (buf(&mut b, 16), buf(&mut b, 16), buf(&mut b, 4));
    for (flags_out, runs) in [(0, false), (CTL_SCREEN_OVERFLOW, false), (CTL_NUMERIC_FAULT, true)] {
        let ctl = ctl_buf(&mut b, &SpkStepCtl { flags_out, ..Default::default() });
        let a = SpkSampleArgs { ctl, cand_ids, cand_logits, sampled, ops: SPK_SV_SAMPLE, rows: 1, cap: 4, vocab: 16, ring_entries: 4, ..Default::default() };
        assert_eq!(b.launch(&KernelCall::SampleVerify(&a)).is_ok(), runs, "flags {flags_out:#x}");
    }
}

#[test]
fn k13_screens_as_the_device_does() {
    let mut seed = 13;
    for case in 0..400 {
        let mut b = ReferenceBackend::new();
        let v = one(&mut seed, &[16usize, 32, 64]);
        let approx = drawn(&mut seed, v, &[INF, -INF, -3.0, -1.5, -0.0, 0.0, 0.5, 1.0, 2.0, 2.5]);
        let (margin, min_rank) = (one(&mut seed, &[0.0, 0.5, 2.5]), one(&mut seed, &[0u32, 1, 5, 16, 80]));
        let cap = one(&mut seed, &[1u32, 4, 16, 64]);
        let ctl = ctl_buf(&mut b, &SpkStepCtl { flags_out: CTL_SCREEN_OVERFLOW, ..Default::default() });
        let a = SpkHeadArgs { margin, min_rank, ..screened(&mut b, &approx, &[1.0 / 64.0; 64], ctl, cap) };
        b.launch(&KernelCall::HeadScreen(&a)).unwrap();
        let c = read_ctl(&b, ctl);
        let got = (b.mem().u32s(a.cand_ids, c.cand_count[0] as usize).unwrap(), c.flags_out & CTL_SCREEN_OVERFLOW != 0);
        let want = device_candidates(&approx, margin, min_rank as usize, cap as usize);
        assert_eq!(got, want, "case {case}: margin {margin}, min_rank {min_rank}, cap {cap} of {approx:?}");
        assert_eq!(c.flags_out & CTL_NUMERIC_FAULT != 0, approx.iter().any(|a| a.is_nan()), "case {case}: {approx:?}");
    }
}

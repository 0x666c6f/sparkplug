//! Parity with the engine (docs/V2_SPEC_TREE.md §7): where this crate generalises a kernel of
//! version 1, it computes what `sparkplug-core` computes on the windows version 1 has.
//!
//! - the variate of a position is the one K14 draws;
//! - a weight is the one K14 computes: `exp64` and `weight`, bit for bit;
//! - a row is sampled as `sample_rows` samples it, bit for bit;
//! - a chain is committed as `verify_commit` commits it, field by field of the step control block;
//! - routes are selected as K05 selects them and grouped into the same `Groups` bytes, by the
//!   reference backend itself.
use sparkplug_core::backend::{Backend, KernelCall, SpkRouterArgs, SpkStepCtl, SpkWeight, CTL_STOP_HIT, SPK_ROWS_ALL};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::sampler::{sample_candidates, sample_logits, verify_commit};
use sparkplug_spec::coroute::{CoRoutePolicy, CoRouter, ExpertFormat, RouterConfig};
use sparkplug_spec::projection::NEMOCHONK;
use sparkplug_spec::rng::{exp64, uniform_at, weight, SplitMix64};
use sparkplug_spec::tree::DraftTree;
use sparkplug_spec::verify::{DenseRows, Row, Rule, SamplingParams, StepState, Verifier, VerifyInput};
use sparkplug_spec::TokenId;

#[test]
fn the_variate_of_a_position_is_the_one_k14_draws() {
    let mut rng = SplitMix64(1);
    for i in 0..100_000u64 {
        let (seed, position) = if i < 1_000 { (i, i * 7) } else { (rng.next_u64(), rng.next_u64() >> (i % 40)) };
        assert_eq!(uniform_at(seed, position).to_bits(), sparkplug_core::numerics::uniform_at(seed, position).to_bits());
    }
}

#[test]
fn a_weight_is_the_one_k14_computes() {
    let same = |x: f64| {
        let (mine, k14) = (exp64(x), sparkplug_core::numerics::exp64(x));
        assert!(mine.to_bits() == k14.to_bits() || (mine.is_nan() && k14.is_nan()), "exp64({x}): {mine:e} against {k14:e}");
    };
    // The edges: exact 1, overflow, underflow through the subnormals, NaN.
    for x in [0.0, -0.0, 1.0, -1.0, -1e-40, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -744.5, -745.2, -708.4, 709.7, 709.79, 710.0] {
        same(x);
    }
    // The sampler's range (weights within 46 logits of the best at T ≥ 1/16), and beyond.
    let mut rng = SplitMix64(5);
    for i in 0..400_000u32 {
        let u = rng.unit();
        same(match i % 4 {
            0 => -8.0 * u,
            1 => -745.0 * u,
            2 => 709.0 * u,
            _ => (-(u * 64.0) as f32 / 0.6f32) as f64,
        });
    }
    // A weight: the same single-precision quotient and difference ahead of `exp64`.
    for _ in 0..100_000 {
        let t = [0.3f32, 0.6, 0.8, 1.0, 1.3][rng.below(5) as usize];
        let best = (rng.normal() * 4.0) as f32;
        let logit = if rng.below(50) == 0 { f32::NEG_INFINITY } else { best - (rng.unit() * 30.0) as f32 };
        let m = best / t;
        assert_eq!(weight(logit, t, m).to_bits(), sparkplug_core::sampler::weight(logit, t, m).to_bits(), "weight({logit}, {t}, {m})");
    }
}

/// The weights K14 draws with are the engine's: `exp64` bit for bit over the sampler's range and
/// beyond (overflow, underflow to subnormals and zero, NaN), and `weight` as the sampler takes it.
#[test]
fn the_weight_of_a_logit_is_the_one_k14_draws_with() {
    let mut rng = SplitMix64(4);
    for i in 0..200_000u32 {
        let u = rng.unit();
        let x = match i % 5 {
            0 => -8.0 * u,
            1 => -750.0 * u,
            2 => 712.0 * u,
            3 => (-(u * 64.0) as f32 / 0.6f32) as f64,
            _ => rng.normal() * 30.0,
        };
        assert_eq!(exp64(x).to_bits(), sparkplug_core::numerics::exp64(x).to_bits(), "exp64({x:e})");
    }
    assert!(exp64(f64::NAN).is_nan() && sparkplug_core::numerics::exp64(f64::NAN).is_nan());
    for _ in 0..50_000 {
        let (logit, best, t) = ((rng.normal() * 8.0) as f32, (rng.normal() * 8.0) as f32, [0.05f32, 0.3, 0.7, 1.0][rng.below(4) as usize]);
        assert_eq!(weight(logit, t, best / t).to_bits(), sparkplug_core::sampler::weight(logit, t, best / t).to_bits());
    }
}

fn params(rng: &mut SplitMix64) -> SamplingParams {
    SamplingParams {
        temperature: [0.0, 0.3, 0.8, 1.0][rng.below(4) as usize],
        top_k: [0, 1, 5, 40][rng.below(4) as usize],
        top_p: [1.0, 0.9, 0.5][rng.below(3) as usize],
        min_p: [0.0, 0.005, 0.1][rng.below(3) as usize],
        seed: rng.next_u64(),
        ..SamplingParams::default()
    }
}

#[test]
fn a_row_is_sampled_as_k14_samples_it() {
    let mut rng = SplitMix64(2);
    let mut v = Verifier::new(512);
    let mut stochastic = 0;
    for trial in 0..20_000u64 {
        let p = params(&mut rng);
        let n = 1 + rng.below(if trial % 50 == 0 { 512 } else { 48 }) as usize;
        let scale = [0.5, 2.0, 6.0][rng.below(3) as usize];
        // Candidates as the screen hands them over: distinct ids in no order; coarse logits so
        // that ties happen, and now and then a masked candidate.
        let mut ids: Vec<TokenId> = (0..n as u32).map(|i| i * 37 + rng.below(37) as u32).collect();
        for i in (1..n).rev() {
            ids.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let mut logits: Vec<f32> = (0..n).map(|_| ((rng.normal() * scale * 4.0).round() / 4.0) as f32).collect();
        if n > 2 && trial % 7 == 0 {
            logits[1] = f32::NEG_INFINITY;
        }
        let position = rng.next_u64() >> 20;
        let cands: Vec<(TokenId, f32)> = ids.iter().copied().zip(logits.iter().copied()).collect();
        let want = sample_candidates(&cands, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, position).token;
        assert_eq!(v.sample_row(Row::Sparse { ids: &ids, logits: &logits }, &p, position).unwrap(), want, "trial {trial}: {p:?}");
        // Full logits.
        let want = sample_logits(&logits, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, position).token;
        assert_eq!(v.sample_row(Row::Dense(&logits), &p, position).unwrap(), want, "trial {trial}, dense: {p:?}");
        stochastic += (p.temperature > 0.0) as u32;
    }
    assert!(stochastic > 10_000);
}

#[test]
fn a_chain_is_committed_as_verify_commit_commits_it() {
    const VOCAB: usize = 16;
    let mut rng = SplitMix64(3);
    let mut v = Verifier::new(VOCAB);
    let (mut stops, mut multi) = (0, 0);
    for trial in 0..20_000u64 {
        let p = params(&mut rng);
        let k = rng.below(8) as usize;
        let ring_entries = k as u32 + 2 + rng.below(3) as u32;
        let (position, ring_base) = (rng.next_u64() >> 24, rng.below(ring_entries as u64) as u32);
        let data: Vec<f32> = (0..(k + 1) * VOCAB).map(|_| (rng.normal() * 2.0) as f32).collect();
        // What K14 samples at each row, then drafts that are right two times in three.
        let sampled: Vec<TokenId> = (0..=k)
            .map(|r| sample_logits(&data[r * VOCAB..(r + 1) * VOCAB], p.temperature, p.top_k, p.top_p, p.min_p, p.seed, position + r as u64 + 1).token)
            .collect();
        let drafts: Vec<TokenId> = (0..k).map(|r| if rng.below(3) > 0 { sampled[r] } else { rng.below(VOCAB as u64) as TokenId }).collect();
        let n_stop = rng.below(3) as usize;
        let stop_ids: Vec<TokenId> = (0..n_stop).map(|_| rng.below(VOCAB as u64) as TokenId).collect();

        let mut ctl = SpkStepCtl {
            request_seed: p.seed,
            position,
            rows: k as u32 + 1,
            k_drafts: k as u32,
            ring_base,
            n_stop_ids: n_stop as u32,
            ..SpkStepCtl::default()
        };
        ctl.window_ids[0] = 99;
        ctl.window_ids[1..=k].copy_from_slice(&drafts);
        ctl.stop_ids[..n_stop].copy_from_slice(&stop_ids);
        verify_commit(&mut ctl, &sampled, ring_entries);

        let tree = DraftTree::chain(99, &drafts).unwrap();
        let input = VerifyInput {
            params: p,
            rule: Rule::Equality,
            stop_ids: &stop_ids,
            max_emit: 8,
            live: u64::MAX,
            state: StepState { position, ring_base, ring_entries, checkpoint_grid: 64 },
        };
        let out = v.verify(&tree, &DenseRows { data: &data, vocab: VOCAB }, &input).unwrap();
        let n = ctl.n_emit as usize;
        assert_eq!(out.n_emit(), n, "trial {trial}");
        assert_eq!(out.emitted(), &ctl.emit_ids[..n]);
        assert_eq!((out.rollback.commit_row as u32, out.rollback.position, out.rollback.context_len), (ctl.commit_row, ctl.position, ctl.context_len));
        assert_eq!((out.rollback.ring_base, out.rollback.prev_position, out.rollback.prev_ring_base), (ctl.ring_base, ctl.prev_position, ctl.prev_ring_base));
        assert_eq!((out.bonus(), out.stop_hit), (ctl.window_ids[0], ctl.flags_out & CTL_STOP_HIT != 0));
        if !out.stop_hit {
            assert_eq!(out.accepted() as u32, ctl.n_acc);
        }
        assert!(out.rollback.moves().is_empty() && !out.live_cut);
        assert_eq!(out.path(), (0..n as u8).collect::<Vec<_>>());
        // The same from the samples of every row, as the in-graph kernel has them.
        let mut mine = vec![0; k + 1];
        v.sample_rows(&tree, &DenseRows { data: &data, vocab: VOCAB }, &p, position, u64::MAX, &mut mine).unwrap();
        assert_eq!(mine, sampled);
        assert_eq!(Verifier::commit(&tree, &mine, &input).unwrap(), out);
        stops += out.stop_hit as u32;
        multi += (n > 2) as u32;
    }
    assert!(stops > 1_000 && multi > 3_000, "{stops} stops, {multi} steps of three tokens or more");
}

/// Runs K05 of the reference backend on router logits and returns `(ids, weights, Groups bytes)`.
fn reference_k05(logits: &[f32], bias: &[f32], rows: usize, cfg: &RouterConfig) -> (Vec<i32>, Vec<f32>, Vec<u8>) {
    let (e, k) = (bias.len(), 10usize);
    let mut be = ReferenceBackend::new();
    let lay = GroupsLayout::new(e as u32, rows as u32, k as u32);
    let m = be.mem_mut();
    let (d_logits, d_bias) = (m.alloc((rows * e * 4) as u64), m.alloc((e * 4) as u64));
    let (d_ids, d_weights, d_groups) = (m.alloc((rows * k * 4) as u64), m.alloc((rows * k * 4) as u64), m.alloc(lay.bytes()));
    m.put_f32(d_logits, logits).unwrap();
    m.put_f32(d_bias, bias).unwrap();
    let args = SpkRouterArgs {
        gate: SpkWeight { n: e as u32, ..SpkWeight::default() },
        bias: d_bias,
        logits_in: d_logits,
        ids: d_ids,
        weights: d_weights,
        groups: d_groups,
        routed_scale: cfg.routed_scale,
        cum_mass: cfg.cum_mass,
        top_k: k as u32,
        min_k: cfg.min_k as u32,
        prune: cfg.prune as u32,
        rows: rows as u32,
        row_sel: SPK_ROWS_ALL,
        group_width: 16,
        ..SpkRouterArgs::default()
    };
    be.launch(&KernelCall::RouterTopk(&args)).unwrap();
    (be.mem().i32s(d_ids, rows * k).unwrap(), be.mem().f32s(d_weights, rows * k).unwrap(), be.mem().read(d_groups, lay.bytes() as usize).unwrap())
}

#[test]
fn routes_and_groups_are_those_of_k05() {
    let mut rng = SplitMix64(4);
    let mut router = CoRouter::new(512, 10, 64, 16).unwrap();
    let mut pruned = 0usize;
    for trial in 0..120 {
        let rows = [1, 3, 8, 16, 64][trial % 5];
        let cfg = if trial % 4 == 3 { RouterConfig { prune: false, ..RouterConfig::NEMOCHONK } } else { RouterConfig::NEMOCHONK };
        // Rows of one window route alike: a shared part, and coarse values so that keys tie.
        let spread = [0.5f64, 1.5, 4.0][trial % 3];
        let shared: Vec<f64> = (0..512).map(|_| rng.normal() * spread).collect();
        let logits: Vec<f32> = (0..rows * 512).map(|i| (((shared[i % 512] + rng.normal()) * 8.0).round() / 8.0) as f32).collect();
        let bias: Vec<f32> = (0..512).map(|_| if trial % 2 == 0 { 0.0 } else { (rng.normal() * 0.02) as f32 }).collect();
        let (ids, weights, groups) = reference_k05(&logits, &bias, rows, &cfg);

        router.route(&logits, &bias, &cfg, rows).unwrap();
        let (my_ids, my_weights) = router.routes();
        assert_eq!(my_ids, &ids[..], "trial {trial}");
        assert_eq!(my_weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(), weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(), "trial {trial}");
        pruned += ids.iter().filter(|&&i| i < 0).count();

        let drafts: Vec<TokenId> = (1..rows as u32).collect();
        let tree = DraftTree::chain(0, &drafts).unwrap();
        let report = router.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
        assert_eq!(router.groups_bytes() as u64, GroupsLayout::new(512, rows as u32, 10).bytes());
        let mut mine = vec![0u8; router.groups_bytes()];
        router.write_groups(&mut mine).unwrap();
        assert!(mine == groups, "trial {trial}: the Groups record differs");
        // The record says what the report says: one group per distinct expert, one entry per route.
        let size = i32::from_le_bytes(groups[..4].try_into().unwrap());
        assert_eq!((size as u32, report.routes as usize), (report.union_experts, ids.iter().filter(|&&i| i >= 0).count()));
        // The routes of another source (the device's own K05) plan to the same record.
        router.set_routes(&ids, &weights, rows).unwrap();
        router.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
        let mut again = vec![0u8; router.groups_bytes()];
        router.write_groups(&mut again).unwrap();
        assert!(again == groups);
    }
    assert!(pruned > 1_000, "pruning was exercised: {pruned} routes pruned");
}

#[test]
fn the_step_model_uses_the_engine_s_sizes() {
    // CUDA_KERNELS.md §4.2 counts KV rows of 528 B, indexer keys of 132 B and a GDP state of
    // 32 mixers × 786,432 B; the step model must count the same.
    assert_eq!(NEMOCHONK.kv_row_bytes, kv_row_bytes(256) as f64);
    assert_eq!(NEMOCHONK.index_key_bytes, index_key_bytes(128) as f64);
    let gdp = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };
    assert_eq!(NEMOCHONK.gdp_state_mb * 1e6, (32 * gdp.recurrent_bytes()) as f64);
    assert_eq!(GroupsLayout::new(512, 8192, 10).bytes(), 1_224_708);
    // A window of 8 rows is what the control block of version 1 can describe.
    assert_eq!(SpkStepCtl::default().window_ids.len(), 8);
}

//! Parity with the engine (docs/V2_SPEC_TREE.md §7): where this crate generalises a kernel of
//! version 1, it computes what `sparkplug-core` computes on the windows version 1 has.
//!
//! - the variate of a position is the one K14 draws;
//! - a weight is the one K14 computes: `exp64` and `weight`, bit for bit;
//! - a row is sampled as `sample_rows` samples it, bit for bit;
//! - a chain is committed as `verify_commit` commits it, field by field of the step control block;
//! - a chain of sampled drafts under the rejection rule emits the tokens of the engine's residual
//!   rule (`sampled_drafts`), and the drafts are drawn as the engine's draft head draws them;
//! - a draft tree is described by the record the engine's tree launches read, byte for byte, and
//!   committed as `verify_commit_tree` commits it;
//! - routes are selected as K05 selects them and grouped into the same `Groups` bytes, by the
//!   reference backend itself;
//! - the census reads the draft counters that the engine's telemetry writes, and prices programs as
//!   large as the device's.
use std::time::{Duration, Instant};

use sparkplug_core::backend::{
    Backend, KernelCall, SpkRouterArgs, SpkStepCtl, SpkWeight, CTL_STOP_HIT, SPK_MAX_ENTRIES, SPK_ROWS_ALL, SPK_STEP_ROWS, SPK_TREE_ROOT,
};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::sampled_drafts::{coupled_bounded, draft_dist, draw_draft, Draft};
use sparkplug_core::sampler::{sample_candidates, sample_logits, verify_commit};
use sparkplug_core::speculation::WindowShape;
use sparkplug_core::telemetry::{Mode, StepShapeWord, Telemetry};
use sparkplug_core::tree::{verify_commit_tree, SpkTreeWindow, TREE_NO_ROW};
use sparkplug_spec::census::{BatchCosts, Census, Mean};
use sparkplug_spec::coroute::{CoRoutePolicy, CoRouter, ExpertFormat, RouterConfig};
use sparkplug_spec::projection::{Head, StepModel, NEMOCHONK};
use sparkplug_spec::rng::{exp64, uniform_at, weight, SplitMix64};
use sparkplug_spec::tree::{self, DraftTree, SPK_TREE_WINDOW_BYTES};
use sparkplug_spec::verify::{sample_children, DenseRows, DraftDists, Row, Rule, SamplingParams, StepState, Verifier, VerifyInput};
use sparkplug_spec::{TokenId, MAX_ROWS};

#[test]
fn the_census_reads_the_counters_the_engine_writes() {
    let t = Telemetry::default();
    let read = || {
        let mut s = String::new();
        t.render_prometheus(&mut s);
        s
    };
    let step = |k, n_acc| {
        let shape = StepShapeWord { batch: 1, graph_batch: 1, k, rows: k + 1, n_emit: n_acc + 1, n_acc };
        t.step(Mode::Speculative, 1, 0, Instant::now(), Duration::from_millis(1), 0, shape, 0);
    };
    // Before the first reading: windows that do not count.
    (0..5).for_each(|_| step(2, 2));
    let before = read();
    for (windows, k, n_acc) in [(9, 0, 0), (30, 2, 0), (30, 2, 1), (40, 2, 2)] {
        (0..windows).for_each(|_| step(k, n_acc));
    }
    let mut c = Census::default();
    c.counted(&before, &read());
    let right = |sum, of| Mean { sum, of };
    assert_eq!(c.right[..3], [right(70.0, 100.0), right(40.0, 70.0), Mean::default()]);
}

#[test]
fn the_census_prices_another_launch_where_the_devices_programs_end() {
    let (rows, entries) = (SPK_STEP_ROWS as usize, SPK_MAX_ENTRIES as usize);
    let line = BatchCosts::line(10.0, 1.0);
    assert_eq!([rows - 1, rows, rows + 1].map(|rows| line.rows_ms[rows] - rows as f64), [10.0, 10.0, 20.0]);
    // By the step model it is the dense trunk once more.
    let model = BatchCosts::of(&StepModel::REFERENCE, Head::Screen).rows_ms;
    assert!(model[rows] - model[rows - 1] < 1.0 && model[rows + 1] - model[rows] > 9.0, "{:?}", &model[rows - 1..=rows + 1]);
    assert_eq!((line.draft_ms.len(), line.rows_ms.len()), (entries + 1, 8 * entries + 1), "from none to all of them, with windows of 8 rows");
}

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

/// Where the best logit over the temperature overflows, the engine's sampler takes the best token. The
/// temperatures here are on both sides of that.
#[test]
fn a_row_at_a_vanishing_temperature_is_sampled_as_the_engine_samples_it() {
    let mut rng = SplitMix64(8);
    let mut v = Verifier::new(48);
    let mut overflows = 0;
    for trial in 0..20_000u64 {
        let p = SamplingParams { temperature: f32::from_bits(1 + rng.below(1e-37f32.to_bits() as u64) as u32), ..params(&mut rng) };
        let mut logits: Vec<f32> = (0..1 + rng.below(48)).map(|_| ((rng.normal() * 16.0).round() / 4.0) as f32).collect();
        if logits.len() > 2 && trial % 7 == 0 {
            logits[1] = f32::NEG_INFINITY;
        }
        let position = rng.next_u64() >> 20;
        let want = sample_logits(&logits, p.temperature, p.top_k, p.top_p, p.min_p, p.seed, position).token;
        assert_eq!(v.sample_row(Row::Dense(&logits), &p, position).unwrap(), want, "trial {trial}: {p:?}, {logits:?}");
        overflows += (logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) / p.temperature).is_infinite() as u32;
    }
    assert!((5_000..15_000).contains(&overflows), "{overflows} rows overflow");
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

/// What a chain of sampled drafts declares to the rejection rule: the distribution each draft was
/// drawn from, and no deterministic child.
struct Drawn(Vec<(Vec<TokenId>, Vec<f32>)>);

impl DraftDists for Drawn {
    fn dist(&self, row: usize) -> Option<(&[TokenId], &[f32])> {
        self.0.get(row).map(|d| (&d.0[..], &d.1[..]))
    }
}

/// `--draft-rule residual` is `Rule::Residual` on a chain with one drawn child a row, variate for
/// variate: the draft head's draw is `sample_children`'s, and the tokens K14 samples behind the
/// drafts (`coupled_bounded`), committed by equality, are the tokens the verifier emits: the same
/// accept test, the same residual, the same draw from it. The drafter's rows are the trunk's with
/// noise, at a temperature of their own, so that drafts are kept, refused and replaced.
#[test]
fn a_chain_of_sampled_drafts_is_verified_as_the_engine_samples_it() {
    const VOCAB: usize = 24;
    let mut rng = SplitMix64(58);
    let mut v = Verifier::new(VOCAB);
    let (mut kept, mut refused, mut whole) = (0u32, 0u32, 0u32);
    for trial in 0..20_000u64 {
        // What K14 draws at: a temperature in (0, 1] and min_p from 0.005.
        let p = SamplingParams { temperature: [0.3, 0.6, 1.0][rng.below(3) as usize], min_p: [0.005, 0.02, 0.1][rng.below(3) as usize], ..params(&mut rng) };
        let k = 1 + rng.below(3) as usize;
        let position = rng.next_u64() >> 24;
        let spread = [0.7, 2.0, 5.0][rng.below(3) as usize];
        let data: Vec<f32> = (0..(k + 1) * VOCAB).map(|_| ((rng.normal() * spread * 8.0).round() / 8.0) as f32).collect();
        let ctl =
            SpkStepCtl { request_seed: p.seed, position, temperature: p.temperature, min_p: p.min_p, top_k: p.top_k, top_p: p.top_p, ..SpkStepCtl::default() };
        let td = p.temperature * [0.8, 1.0, 0.5][rng.below(3) as usize];
        // The drafts, each drawn from the drafter's row behind the drafts before it.
        let noise = [0.0, 0.5, 2.0][rng.below(3) as usize];
        let mut drafts: Vec<Draft> = vec![];
        for r in 0..k {
            let row = &data[r * VOCAB..(r + 1) * VOCAB];
            let mut cands: Vec<(TokenId, f32)> = vec![];
            for (i, &l) in row.iter().enumerate() {
                // A token the drafter does not have, now and then.
                if rng.below(9) > 0 {
                    cands.push((i as TokenId, l + (noise * rng.normal()) as f32));
                }
            }
            if cands.is_empty() {
                cands.push((0, row[0]));
            }
            let dist = draft_dist(cands.into_iter(), td, p.min_p);
            let at = position + 1 + r as u64;
            let token = draw_draft(&dist, p.seed, at);
            let (ids, weights): (Vec<TokenId>, Vec<f32>) = dist.iter().copied().unzip();
            let mut theirs = [0; 1];
            assert_eq!(sample_children(&ids, &weights, &[], p.seed, at, &mut theirs), 1, "trial {trial}");
            assert_eq!(theirs[0], token, "trial {trial}, draft {r}: the draw of the draft");
            drafts.push(Draft { token, dist });
        }
        // The engine: K14 samples every row behind its draft, the last one plainly, and commits by equality.
        let mut mine = vec![];
        for r in 0..=k {
            let row = data[r * VOCAB..(r + 1) * VOCAB].iter().enumerate().map(|(i, &l)| (i as TokenId, l));
            let at = position + 1 + r as u64;
            let token = match drafts.get(r) {
                Some(draft) => coupled_bounded(row, &ctl, at, 2048, draft).0,
                None => sample_logits(&data[r * VOCAB..(r + 1) * VOCAB], p.temperature, p.top_k, p.top_p, p.min_p, p.seed, at).token,
            };
            mine.push(token);
            if drafts.get(r).is_none_or(|d| d.token != token) {
                break;
            }
        }
        let drawn: Vec<TokenId> = drafts.iter().map(|d| d.token).collect();
        let tree = DraftTree::chain(99, &drawn).unwrap();
        let declared = Drawn(drafts.iter().map(|d| d.dist.iter().copied().unzip()).collect());
        let input = VerifyInput {
            params: p,
            rule: Rule::Residual(&declared),
            stop_ids: &[],
            max_emit: 8,
            live: u64::MAX,
            state: StepState { position, ring_base: 0, ring_entries: 8, checkpoint_grid: 64 },
        };
        let out = v.verify(&tree, &DenseRows { data: &data, vocab: VOCAB }, &input).unwrap();
        assert_eq!(out.emitted(), &mine[..], "trial {trial}: {p:?}, drafter at {td}, drafts {drawn:?}");
        kept += out.accepted() as u32;
        refused += (out.accepted() < k) as u32;
        whole += (out.accepted() == k) as u32;
    }
    assert!(kept > 10_000 && refused > 5_000 && whole > 2_000, "{kept} drafts kept, {refused} windows cut, {whole} kept whole");
}

/// A random draft tree over few tokens, so that a walk goes deep and siblings compete.
fn random_tree(rng: &mut SplitMix64, drafts: usize, vocab: u64) -> DraftTree {
    let mut t = DraftTree::new(99);
    while t.drafts() < drafts {
        // Half the drafts continue the last row; a token its parent already has is refused.
        let parent = if rng.below(2) == 0 { t.rows() - 1 } else { rng.below(t.rows() as u64) as usize };
        let _ = t.push(parent, rng.below(vocab) as TokenId, 1.0, tree::Sources::OTHER);
    }
    t
}

/// The record of `t` as this crate writes it.
fn record(t: &DraftTree, live: u64) -> [u8; SPK_TREE_WINDOW_BYTES] {
    let (mut w, mut bytes) = (tree::SpkTreeWindow::zeroed(), [0xAA; SPK_TREE_WINDOW_BYTES]);
    t.fill_window(live, &mut w);
    assert_eq!(w.write_le(&mut bytes).unwrap(), bytes.len());
    bytes
}

#[test]
fn a_tree_is_described_by_the_record_the_tree_launches_read() {
    assert_eq!((SPK_TREE_WINDOW_BYTES, MAX_ROWS, tree::NO_ROW), (SpkTreeWindow::BYTES, SpkTreeWindow::MAX_ROWS, TREE_NO_ROW));
    let mut rng = SplitMix64(6);
    let mut dead = 0;
    for trial in 0..4_000usize {
        let t = random_tree(&mut rng, trial % 64, 12);
        // From the shape and the tokens, as the engine's crates have them, the same bytes.
        if t.rows() <= 16 {
            let parents: Vec<u32> = (0..t.rows()).map(|r| t.parent(r).map_or(SPK_TREE_ROOT, |p| p as u32)).collect();
            let core = SpkTreeWindow::new(&WindowShape::from_parents(&parents).unwrap(), t.tokens()).unwrap();
            assert!(core.to_bytes() == record(&t, u64::MAX), "trial {trial}");
        }
        // Up to 64 rows and with any set of live rows: a record the launches accept, and the tree it
        // was made from.
        let live = rng.next_u64() | rng.next_u64();
        let core = SpkTreeWindow::from_bytes(&record(&t, live));
        assert_eq!(core.check(), Ok(()), "trial {trial}");
        assert_eq!((core.rows as usize, core.max_depth as usize, core.live), (t.rows(), t.max_depth(), t.close_live(live)));
        dead += (core.live != t.all_rows()) as u32;
        for r in 0..t.rows() {
            assert!(core.children(r).eq(t.children(r)), "trial {trial}, row {r}");
            let mut path = [0; MAX_ROWS];
            let n = t.path(r, &mut path);
            assert!(core.path(r as u32).iter().eq(path[..n].iter().map(|&r| r as u32).collect::<Vec<_>>().iter()), "trial {trial}, row {r}");
        }
    }
    assert!(dead > 2_000, "{dead} records with dead rows");
}

#[test]
fn a_tree_is_committed_as_verify_commit_tree_commits_it() {
    const VOCAB: u64 = 4;
    let mut rng = SplitMix64(7);
    let (mut stops, mut cuts, mut moved, mut deep) = (0, 0, 0, 0);
    for trial in 0..40_000u64 {
        let k = rng.below(8) as usize;
        let t = random_tree(&mut rng, k, VOCAB);
        // Two rows in three sample the token of one of their children, if they have any.
        let sampled: Vec<TokenId> = (0..=k)
            .map(|r| match t.children(r).count() as u64 {
                n if n > 0 && rng.below(3) > 0 => t.token(t.children(r).nth(rng.below(n) as usize).unwrap()),
                _ => rng.below(VOCAB) as TokenId,
            })
            .collect();
        let stop_ids: Vec<TokenId> = (0..rng.below(2)).map(|_| rng.below(VOCAB) as TokenId).collect();
        let live = if trial % 4 == 0 { rng.next_u64() } else { u64::MAX };
        let ring_entries = k as u32 + 2 + rng.below(3) as u32;
        let (position, ring_base) = (rng.next_u64() >> 24, rng.below(ring_entries as u64) as u32);

        let mut ctl = SpkStepCtl { position, rows: k as u32 + 1, k_drafts: k as u32, ring_base, n_stop_ids: stop_ids.len() as u32, ..SpkStepCtl::default() };
        ctl.window_ids[..=k].copy_from_slice(t.tokens());
        ctl.stop_ids[..stop_ids.len()].copy_from_slice(&stop_ids);
        let rec = SpkTreeWindow::from_bytes(&record(&t, live));
        verify_commit_tree(&mut ctl, &rec, &sampled, ring_entries);

        let state = StepState { position, ring_base, ring_entries, checkpoint_grid: 64 };
        let input = VerifyInput { params: SamplingParams::greedy(), rule: Rule::Equality, stop_ids: &stop_ids, max_emit: 8, live, state };
        let out = Verifier::commit(&t, &sampled, &input).unwrap();
        assert_eq!(out.emitted(), &ctl.emit_ids[..ctl.n_emit as usize], "trial {trial}");
        assert_eq!((out.rollback.commit_row as u32, out.rollback.position, out.rollback.context_len), (ctl.commit_row, ctl.position, ctl.context_len));
        assert_eq!((out.rollback.ring_base, out.rollback.prev_position, out.rollback.prev_ring_base), (ctl.ring_base, ctl.prev_position, ctl.prev_ring_base));
        assert_eq!((out.bonus(), out.stop_hit), (ctl.window_ids[0], ctl.flags_out & CTL_STOP_HIT != 0));
        assert!(out.path().iter().map(|&r| r as u32).eq(rec.path(ctl.commit_row).iter().copied()));
        assert!(out.rollback.moves().iter().map(|m| (m.src as u32, m.dst as u32)).eq(rec.moves(ctl.commit_row)));
        if !out.stop_hit {
            assert_eq!(out.accepted() as u32, ctl.n_acc);
        }
        stops += out.stop_hit as u32;
        cuts += out.live_cut as u32;
        moved += !out.rollback.moves().is_empty() as u32;
        deep += (out.n_emit() > 3) as u32;
    }
    assert!(stops > 5_000 && cuts > 1_000 && moved > 5_000 && deep > 1_000, "{stops} stops, {cuts} dead rows met, {moved} paths moved, {deep} deep ones");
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

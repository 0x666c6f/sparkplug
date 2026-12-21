//! Parity of the two-rank forward pass with the single-rank one, on the CPU.
//!
//! Each operation that a rank view cuts is run three ways: on one rank as an engine at TP = 1
//! computes it (every sum left to right, or in the range order of K03 as built), on one rank
//! in the *rank-root* order (every cut sum as rank 0's part plus rank 1's part), and on two
//! ranks that exchange their partials through [`Collectives`]. What is required:
//!
//! - two ranks equal the rank-root order **bit for bit**, always;
//! - a split by rows, the router, the dispatch and the head's candidates equal the plain
//!   single-rank computation **bit for bit**: no sum is cut;
//! - a split by columns equals the plain single-rank computation **within the rounding bound
//!   of a reordered sum**, `(γ_a + γ_b) · Σ|term|` with `γ_n = n·u ÷ (1 − n·u)` and
//!   `u = 2⁻²⁴`, and is not bit-exact against it: the tests require both.
//!
//! No GPU, no network, no provider library: threads over the in-process fabric.
use sparkplug_tp::collective::{channels, Collectives};
use sparkplug_tp::rankops::*;
use sparkplug_tp::rankview::{Geometry, MoeSplit, Plan, StepShape, CANDIDATES};
use sparkplug_tp::{Fabric, Link, TpError};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(60);
const SPLITS: [MoeSplit; 3] = [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced];

/// The orders a single rank may form a row sum in: one sum, and the `ksplit` ranges of K03
/// reduced left to right (as built) or pairwise.
const ORDERS: [SumOrder; 7] = [
    SumOrder::ONE_SUM,
    SumOrder { ranges: 2, reduction: Reduction::Sequential },
    SumOrder { ranges: 4, reduction: Reduction::Sequential },
    SumOrder { ranges: 8, reduction: Reduction::Sequential },
    SumOrder { ranges: 4, reduction: Reduction::Pairwise },
    SumOrder { ranges: 8, reduction: Reduction::Pairwise },
    SumOrder { ranges: 16, reduction: Reduction::Pairwise },
];

/// Runs `run` once per rank, each on its own thread with its own end of a fabric that has the
/// exchange points `capacities`.
fn on_two_ranks<T: Send>(capacities: &[usize], run: impl Fn(&mut Collectives<'_>) -> Result<T, TpError> + Sync) -> [T; 2] {
    let widest = capacities.iter().copied().max().unwrap_or(1);
    let fabric = Fabric::new(2, channels(capacities.len()), widest, Link { latency: Duration::ZERO });
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|rank| {
                let (fabric, run) = (&fabric, &run);
                scope.spawn(move || {
                    let end = fabric.endpoint(rank);
                    let mut collectives = Collectives::new(&end, capacities).expect("two ranks");
                    run(&mut collectives).expect("the exchange completes")
                })
            })
            .collect();
        let mut results = handles.into_iter().map(|handle| handle.join().expect("a rank panicked"));
        [results.next().unwrap(), results.next().unwrap()]
    })
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// A matrix and an input: plain random, or with magnitudes over twelve binades so that sums cancel.
fn problem(rows: usize, cols: usize, seed: u64, wide: bool) -> (Matrix, Vec<f32>) {
    let mut rng = Rng::new(seed);
    if wide {
        (Matrix::wide(rows, cols, &mut rng), rng.wide_vector(cols))
    } else {
        (Matrix::random(rows, cols, &mut rng, 2.0 / (cols as f32).sqrt()), rng.vector(cols, 1.0))
    }
}

/// The two halves of a column split, added in rank order.
fn column_split(m: &Matrix, x: &[f32], order: SumOrder) -> Vec<f32> {
    let part = |rank: usize| {
        let cols = half(rank, m.cols);
        gemv_columns(m, &x[cols.clone()], cols, order.of_rank())
    };
    add(&part(0), &part(1))
}

/// The bound on `|single − split|` of every row for a single-rank sum in order `order`.
fn column_bounds(m: &Matrix, x: &[f32], order: SumOrder) -> Vec<f64> {
    (0..m.rows).map(|row| reorder_bound(order.height(m.cols), order.split_height(m.cols), abs_dot(m.row(row), x))).collect()
}

#[test]
fn a_row_split_is_bit_exact() {
    // Shapes with the column counts of the model's row-split projections and a few rows.
    for (rows, cols) in [(64usize, 3_072usize), (96, 768), (32, 6_144), (256, 96), (2, 8)] {
        for seed in 0..6u64 {
            for wide in [false, true] {
                let (m, x) = problem(rows, cols, 0xa0 + seed, wide);
                for order in [SumOrder::ONE_SUM, ORDERS[2], ORDERS[5]] {
                    let single = gemv(&m, &x, order);
                    let two: Vec<f32> = (0..2).flat_map(|rank| gemv_rows(&m, &x, half(rank, rows), order)).collect();
                    assert_eq!(bits(&single), bits(&two), "[{rows}, {cols}] seed {seed} {order:?}");
                }
            }
        }
    }
}

/// The rows of the plan, not of an even cut: the heads of a GDP mixer are head-major in four
/// parts, and a DSA mixer keeps its k and v rows on both ranks.
#[test]
fn the_row_ranges_of_the_plan_cover_every_row_with_the_single_rank_bits() {
    let plan = Plan::nemochonk_nano();
    for (role, both_rows) in [
        ("gdp.wqkv_gate", 0usize),
        ("gdp.w_decay_beta", 0),
        ("gdp.conv1d", 0),
        ("dsa.qkv_proj", 512),
        ("mlp.w1", 0),
        ("moe.shared.w1", 0),
        ("mtp.draft_head", 0),
    ] {
        let t = plan.tensor(role);
        let rows = t.rows as usize;
        // The real number of rows, a few columns: the cut is about rows.
        let (m, x) = problem(rows, 24, 0xb0, false);
        let single = gemv(&m, &x, SumOrder::ONE_SUM);
        let mut seen = vec![0u8; rows];
        for rank in 0..2 {
            for range in t.rank_rows(rank) {
                let range = range.start as usize..range.end as usize;
                let mine = gemv_rows(&m, &x, range.clone(), SumOrder::ONE_SUM);
                assert_eq!(bits(&mine), bits(&single[range.clone()]), "{role}: rows {range:?} of rank {rank}");
                range.for_each(|row| seen[row] += 1);
            }
        }
        // Every row is computed, and only the rows both ranks need are computed twice.
        assert!(seen.iter().all(|&n| n >= 1), "{role}: a row nobody computes");
        assert_eq!(seen.iter().filter(|&&n| n == 2).count(), both_rows, "{role}");
    }
    // The k and v rows are the last 512 of `dsa.qkv_proj`: both ranks append the same KV row.
    assert_eq!(plan.tensor("dsa.qkv_proj").rank_rows(0).last().unwrap().clone(), 4_096..4_608);
    assert_eq!(plan.tensor("dsa.qkv_proj").rank_rows(1), vec![2_048..4_608]);
}

#[test]
fn a_column_split_is_bit_exact_against_the_rank_root_order_and_within_the_bound_of_any_other() {
    // The column counts of the model's column-split projections: `gdp.o_proj`, `dsa.o_proj` and
    // the shared expert's W2, `moe.latent_up`, `mlp.w2`, `mtp.eagle`; a few rows of each.
    let mut inexact_orders_that_differed = 0;
    for (rows, cols) in [(48usize, 1_536usize), (48, 4_096), (48, 768), (24, 12_288), (24, 6_144), (64, 64)] {
        for seed in 0..5u64 {
            for wide in [false, true] {
                let (m, x) = problem(rows, cols, 0xc0 + seed, wide);
                for order in ORDERS {
                    let what = format!("[{rows}, {cols}] seed {seed} wide {wide} {order:?}");
                    let single = gemv(&m, &x, order);
                    let split = column_split(&m, &x, order);
                    let drift = Drift::of(&single, &split, Some(&column_bounds(&m, &x, order)));
                    if order.splits_exactly() {
                        assert!(drift.is_exact(), "{what}: {drift:?}");
                    } else {
                        assert!(drift.max_of_bound <= 1.0, "{what}: {drift:?}");
                        // Far inside the tolerance K03 is held to against its reference (CUDA_KERNELS.md §6.1).
                        assert!(drift.rel <= 2e-3 * 1e-2, "{what}: rel {}", drift.rel);
                        inexact_orders_that_differed += !drift.is_exact() as usize;
                    }
                }
            }
        }
    }
    // The bound is not there for nothing: the orders that do not split exactly do differ.
    assert!(inexact_orders_that_differed > 100, "{inexact_orders_that_differed}");
    assert_eq!(ORDERS.iter().filter(|o| o.splits_exactly()).count(), 4);
}

/// `gdp.o_proj` at its real size, the partials through an all-reduce: `[3, 3072]` FP32 per
/// rank, the exchange of a GDP mixer at c1, K = 2.
#[test]
fn a_projection_of_the_models_size_through_an_all_reduce() {
    let g = Geometry::NEMOCHONK_NANO;
    let plan = Plan::nemochonk_nano();
    let t = plan.tensor("gdp.o_proj");
    let (rows, cols, batch) = (t.rows as usize, t.cols as usize, StepShape::C1_K2.rows() as usize);
    assert_eq!((rows, cols, batch), (g.d_model as usize, 1_536, 3));
    let mut rng = Rng::new(0xd0);
    let m = Matrix::random(rows, cols, &mut rng, 2.0 / (cols as f32).sqrt());
    let xs: Vec<Vec<f32>> = (0..batch).map(|_| rng.vector(cols, 1.0)).collect();
    // What the plan says each rank reads of the tensor is what it multiplies here.
    assert_eq!((t.rank_columns(0), t.rank_columns(1)), (0..768, 768..1_536));
    let sums = on_two_ranks(&[batch * rows], |c| {
        let cols = half(c.rank(), cols);
        let partial: Vec<f32> = xs.iter().flat_map(|x| gemv_columns(&m, &x[cols.clone()], cols.clone(), SumOrder::ONE_SUM)).collect();
        let mut sum = vec![0f32; batch * rows];
        c.all_reduce(0, &partial, &mut sum, WAIT)?;
        Ok(sum)
    });
    // The same bits on both ranks, and those of the rank-root order on one rank.
    assert_eq!(bits(&sums[0]), bits(&sums[1]));
    let root: Vec<f32> = xs.iter().flat_map(|x| gemv(&m, x, SumOrder::RANK_ROOT)).collect();
    assert_eq!(bits(&sums[0]), bits(&root));
    // Against one left-to-right sum and against eight ranges reduced left to right: rounding only.
    for order in [SumOrder::ONE_SUM, ORDERS[3]] {
        let (mut single, mut bounds) = (Vec::new(), Vec::new());
        for x in &xs {
            single.extend(gemv(&m, x, order));
            bounds.extend((0..rows).map(|row| reorder_bound(order.height(cols), SumOrder::ONE_SUM.split_height(cols), abs_dot(m.row(row), x))));
        }
        let drift = Drift::of(&single, &sums[0], Some(&bounds));
        assert!(!drift.is_exact() && drift.max_of_bound <= 1.0 && drift.rel < 1e-6, "{order:?}: {drift:?}");
    }
}

/// What the K02 after an exchange stores: `to_bf16(residual + sum)`. The sum of two ranks is
/// off the single-rank sum by FP32 rounding, far below a BF16 step, but a value next to a
/// rounding boundary lands on its other side. The stored residual is therefore the single-rank
/// one in almost every value and the neighbouring BF16 value in a few (further off only where
/// the residual and the sum cancel), and one such value is a `rel` of its vector beyond the
/// tolerance K02 is held to against its own reference (CUDA_KERNELS.md §6.1: 1e-5). Against
/// the rank-root order nothing differs.
#[test]
fn the_bf16_write_after_an_exchange_moves_a_few_values_across_a_rounding_boundary() {
    let (rows, cols) = (3_072usize, 768usize);
    let (mut differing, mut adjacent, mut worst) = (0usize, 0usize, 0f64);
    let seeds = 12u64;
    for seed in 0..seeds {
        let (m, x) = problem(rows, cols, 0xbf16 + seed, false);
        let residual: Vec<f32> = Rng::new(0x2e5 + seed).vector(rows, 1.0).into_iter().map(to_bf16).collect();
        let write = |sum: &[f32]| -> Vec<f32> { residual.iter().zip(sum).map(|(&r, &s)| to_bf16(r + s)).collect() };
        let (single, split) = (gemv(&m, &x, SumOrder::ONE_SUM), column_split(&m, &x, SumOrder::ONE_SUM));
        let (one, two) = (write(&single), write(&split));
        assert_eq!(bits(&two), bits(&write(&gemv(&m, &x, SumOrder::RANK_ROOT))), "seed {seed}: the rank-root order");
        for i in 0..rows {
            // Rounding to BF16 moves a value by at most half a step, 2⁻⁸ of its magnitude.
            let (a, b) = ((residual[i] + single[i]) as f64, (residual[i] + split[i]) as f64);
            let gap = (one[i] as f64 - two[i] as f64).abs();
            assert!(gap <= (a - b).abs() + (a.abs() + b.abs()) / 256.0, "seed {seed}, value {i}: {} against {}", one[i], two[i]);
            if one[i].to_bits() != two[i].to_bits() {
                differing += 1;
                // Neighbouring BF16 values are 2¹⁶ FP32 values apart.
                adjacent += (ulps(one[i], two[i]) == 1 << 16) as usize;
            }
        }
        worst = worst.max(Drift::of(&one, &two, None).rel);
    }
    // 13 of 36,864 values, 11 of them one BF16 step apart: rare, and not never.
    assert!(differing > 0 && differing * 500 < rows * seeds as usize, "{differing} values differ");
    assert!(adjacent * 4 >= differing * 3, "{adjacent} of {differing} are one step apart");
    // One such value in a vector of 3,072 is past K02's 1e-5 and far inside K03's 2e-3.
    assert!(worst > 1e-5 && worst < 2e-3 * 0.1, "{worst}");
}

/// The three collectives on the same partials: a reduce-scatter and an all-gather are an
/// all-reduce in two exchanges that carry half the values each.
#[test]
fn reduce_scatter_and_all_gather_give_the_all_reduce() {
    for seed in 0..4u64 {
        let (rows, cols) = (96usize, 512usize);
        let (m, x) = problem(rows, cols, 0xe0 + seed, seed % 2 == 1);
        let results = on_two_ranks(&[rows, rows, rows], |c| {
            let cols = half(c.rank(), cols);
            let partial = gemv_columns(&m, &x[cols.clone()], cols, SumOrder::ONE_SUM);
            let mut reduced = vec![0f32; rows];
            c.all_reduce(0, &partial, &mut reduced, WAIT)?;
            // Rank 0 keeps the first half of the rows, rank 1 the second.
            let mut mine = vec![0f32; rows / 2];
            c.reduce_scatter(1, rows / 2, &partial, &mut mine, WAIT)?;
            let mut gathered = vec![0f32; rows];
            c.all_gather(2, &mine, &mut gathered, WAIT)?;
            Ok((reduced, gathered, c.stats().values_sent))
        });
        for (reduced, gathered, sent) in &results {
            assert_eq!(bits(reduced), bits(&column_split(&m, &x, SumOrder::ONE_SUM)), "seed {seed}");
            assert_eq!(bits(gathered), bits(reduced), "seed {seed}");
            // An all-reduce of 96 values; then 48 and 48.
            assert_eq!(*sent, (rows + rows / 2 + rows / 2) as u64);
        }
    }
}

/// A feed-forward network cut along its hidden units: rows of W1, columns of W2. The dense
/// MLP, the shared expert and (under the hidden split) every routed expert are cut this way.
#[test]
fn a_feed_forward_network_cut_along_its_hidden_units() {
    for (d, hidden) in [(96usize, 384usize), (128, 512), (64, 1_024), (48, 16)] {
        for seed in 0..6u64 {
            let mut rng = Rng::new(0xf0 + seed);
            let w1 = Matrix::random(hidden, d, &mut rng, 2.0 / (d as f32).sqrt());
            let w2 = Matrix::random(d, hidden, &mut rng, 2.0 / (hidden as f32).sqrt());
            let x = rng.vector(d, 1.0);
            let what = format!("d {d}, hidden {hidden}, seed {seed}");
            let sums = on_two_ranks(&[d], |c| {
                let mut sum = vec![0f32; d];
                c.all_reduce(0, &ffn_rank(&w1, &w2, &x, c.rank(), SumOrder::RANK_ROOT), &mut sum, WAIT)?;
                Ok(sum)
            });
            assert_eq!(bits(&sums[0]), bits(&sums[1]), "{what}");
            assert_eq!(bits(&sums[0]), bits(&ffn(&w1, &w2, &x, SumOrder::RANK_ROOT)), "{what}");
            // The hidden units are the same bits on whichever rank computes them: only the sum over them is reordered.
            let units: Vec<f32> = gemv(&w1, &x, SumOrder::ONE_SUM).into_iter().map(relu2).collect();
            let single = ffn(&w1, &w2, &x, SumOrder::ONE_SUM);
            let bounds: Vec<f64> = (0..d)
                .map(|row| reorder_bound(SumOrder::ONE_SUM.height(hidden), SumOrder::ONE_SUM.split_height(hidden), abs_dot(w2.row(row), &units)))
                .collect();
            let drift = Drift::of(&single, &sums[0], Some(&bounds));
            assert!(drift.max_of_bound <= 1.0 && drift.rel < 1e-5, "{what}: {drift:?}");
        }
    }
}

/// `Σ_slots |weight| · Σ_units |w2 · unit|` for every latent value of one row: what the bound
/// on the routed experts' sum scales with.
fn latent_abs(moe: &Moe, routes: &[Route], x_shortcut: &[f32]) -> Vec<f64> {
    let a = gemv(&moe.latent_down, x_shortcut, SumOrder::ONE_SUM);
    let mut abs = vec![0f64; moe.shape.latent];
    for route in routes {
        let (w1, w2) = (&moe.w1[route.expert as usize], &moe.w2[route.expert as usize]);
        let units: Vec<f32> = gemv(w1, &a, SumOrder::ONE_SUM).into_iter().map(relu2).collect();
        for (row, abs) in abs.iter_mut().enumerate() {
            *abs += route.weight.abs() as f64 * abs_dot(w2.row(row), &units);
        }
    }
    abs
}

#[test]
fn the_latent_moe_dispatches_and_combines_to_the_single_rank_result() {
    let shapes = [
        MoeShape { d_model: 64, experts: 16, top_k: 4, latent: 16, hidden: 32 },
        MoeShape { d_model: 96, experts: 32, top_k: 4, latent: 32, hidden: 64 },
        MoeShape { d_model: 192, experts: 64, top_k: 10, latent: 48, hidden: 128 },
        // The ratios of the model: 512 experts, top-10, latent d/4, hidden 16/3 of the latent.
        MoeShape { d_model: 96, experts: 512, top_k: 10, latent: 24, hidden: 128 },
    ];
    for shape in shapes {
        for rows in [1usize, 3, 8] {
            for seed in 0..3u64 {
                let mut rng = Rng::new(0x30e0 + seed);
                let moe = Moe::random(shape, &mut rng);
                let shortcut: Vec<Vec<f32>> = (0..rows).map(|_| rng.vector(shape.d_model, 1.0)).collect();
                let ffn_in: Vec<Vec<f32>> = (0..rows).map(|_| rng.vector(shape.d_model, 1.0)).collect();
                let reference = moe_reference(&moe, &shortcut, &ffn_in);
                for split in SPLITS {
                    let what = format!("{shape:?}, {rows} rows, seed {seed}, {split:?}");
                    let out = on_two_ranks(&[rows * shape.latent, rows * shape.d_model], |c| moe_rank(&moe, split, &shortcut, &ffn_in, c, (0, 1), WAIT));
                    // Both ranks hold the same bits, and they are those of the rank-root order.
                    assert_eq!(out[0], out[1], "{what}");
                    assert_eq!(out[0], moe_rank_root(&moe, split, &shortcut, &ffn_in), "{what}");
                    // The router ran on both ranks on the same bits: the routes of one rank.
                    assert_eq!(out[0].routes, reference.routes, "{what}");
                    for row in 0..rows {
                        // The routed experts' sum: rounding only. A value passes through an
                        // expert's sum over its hidden units, one product and the sum over the slots.
                        let (single, two) = (shape.hidden + 1 + shape.top_k, shape.hidden / 2 + 2 + shape.top_k);
                        let (single, two) = if split == MoeSplit::Hidden { (single, two) } else { (single, single + 1) };
                        let bounds: Vec<f64> =
                            latent_abs(&moe, &reference.routes[row], &shortcut[row]).into_iter().map(|abs| reorder_bound(single, two, abs)).collect();
                        let latent = Drift::of(&reference.latent[row], &out[0].latent[row], Some(&bounds));
                        assert!(latent.max_of_bound <= 1.0, "{what}, row {row}: {latent:?}");
                        // The update from the latent sum the two ranks hold: `latent_up` and the
                        // shared expert, each cut in two and the four parts added.
                        let normed = rms_norm(&out[0].latent[row], &moe.latent_norm);
                        let units: Vec<f32> = gemv(&moe.shared_w1, &ffn_in[row], SumOrder::ONE_SUM).into_iter().map(relu2).collect();
                        let longest = shape.latent.max(shape.hidden);
                        let bounds: Vec<f64> = (0..shape.d_model)
                            .map(|i| {
                                reorder_bound(longest + 1, longest / 2 + 2, abs_dot(moe.latent_up.row(i), &normed) + abs_dot(moe.shared_w2.row(i), &units))
                            })
                            .collect();
                        let update = Drift::of(&moe_update_reference(&moe, &out[0].latent[row], &ffn_in[row]), &out[0].update[row], Some(&bounds));
                        assert!(update.max_of_bound <= 1.0, "{what}, row {row}: {update:?}");
                        // End to end, far inside the tolerance of K06 against its reference (5e-3).
                        let end_to_end = Drift::of(&reference.update[row], &out[0].update[row], None);
                        assert!(end_to_end.rel < 5e-3 * 1e-2, "{what}, row {row}: {end_to_end:?}");
                    }
                }
            }
        }
    }
}

/// Dispatch: every route is computed by exactly one rank under an expert-parallel split, and
/// by both, half each, under the hidden split.
#[test]
fn every_route_has_its_rank() {
    let shape = MoeShape { d_model: 96, experts: 64, top_k: 10, latent: 24, hidden: 48 };
    for seed in 0..8u64 {
        let mut rng = Rng::new(0xd15 + seed);
        let moe = Moe::random(shape, &mut rng);
        let shortcut: Vec<Vec<f32>> = (0..3).map(|_| rng.vector(shape.d_model, 1.0)).collect();
        let routes: Vec<Vec<Route>> = shortcut.iter().map(|x| route(&moe, x)).collect();
        let groups = dispatch(&routes);
        // The groups are the distinct experts in ascending order and hold every route once.
        assert!(groups.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(groups.iter().map(|g| g.1.len()).sum::<usize>(), 3 * shape.top_k);
        assert!(groups.iter().all(|(expert, slots)| slots.iter().all(|&(row, slot)| routes[row][slot].expert == *expert)));
        let owned = |split: MoeSplit, rank: usize| groups.iter().filter(|g| owner(split, &groups, g.0) == Some(rank)).count();
        assert_eq!(owned(MoeSplit::ExpertsById, 0) + owned(MoeSplit::ExpertsById, 1), groups.len());
        assert_eq!(owned(MoeSplit::ExpertsById, 0), groups.iter().filter(|g| g.0 % 2 == 0).count());
        // Balanced: the ranks differ by at most one expert, whatever the ids are.
        assert_eq!(owned(MoeSplit::ExpertsBalanced, 0), groups.len().div_ceil(2));
        assert_eq!(owned(MoeSplit::ExpertsBalanced, 1), groups.len() / 2);
        assert!(groups.iter().all(|g| owner(MoeSplit::Hidden, &groups, g.0).is_none()));
        // The partials of an expert-parallel split are whole experts: a rank's partial of a row
        // is the left-to-right sum of the slots it owns.
        for split in [MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced] {
            for rank in 0..2 {
                let partial = moe_latent_partial(&moe, split, &routes, &shortcut, rank);
                for (row, x) in shortcut.iter().enumerate() {
                    let a = gemv(&moe.latent_down, x, SumOrder::ONE_SUM);
                    let mut want = vec![0f32; shape.latent];
                    for r in routes[row].iter().filter(|r| owner(split, &groups, r.expert) == Some(rank)) {
                        let y = ffn(&moe.w1[r.expert as usize], &moe.w2[r.expert as usize], &a, SumOrder::ONE_SUM);
                        want.iter_mut().zip(&y).for_each(|(w, &y)| *w += y * r.weight);
                    }
                    assert_eq!(bits(&partial[row]), bits(&want), "seed {seed} {split:?} row {row} rank {rank}");
                }
            }
        }
    }
}

#[test]
fn the_head_split_by_vocabulary_gives_the_candidates_of_one_rank() {
    // The exchange of the head carries a token id and a logit per candidate.
    let plan = Plan::nemochonk_nano();
    let head_point = plan.exchange_points(&StepShape::C1_K0).into_iter().find(|p| p.block.is_none()).unwrap();
    assert_eq!(head_point.width, 2 * CANDIDATES);
    for (vocab, d) in [(512usize, 64usize), (2_048, 96), (4_096, 48), (96, 32), (2, 8)] {
        for seed in 0..6u64 {
            let (head, x) = problem(vocab, d, 0x4ead + seed, seed % 3 == 2);
            for k in [1usize, 8, CANDIDATES as usize] {
                let what = format!("vocabulary {vocab}, d {d}, seed {seed}, k {k}");
                let reference = head_reference(&head, &x, k);
                assert_eq!(reference.len(), k.min(vocab), "{what}");
                let merged = on_two_ranks(&[2 * k], |c| head_rank(&head, &x, k, c, 0, WAIT));
                for candidates in &merged {
                    // Tokens and logit bits, in order: the argmax is the first.
                    assert_eq!(candidates.len(), reference.len(), "{what}");
                    assert!(candidates.iter().zip(&reference).all(|(a, b)| a.token == b.token && a.logit.to_bits() == b.logit.to_bits()), "{what}");
                }
            }
        }
    }
}

/// Equal logits on the two sides of the rank boundary, and logits that are not numbers.
#[test]
fn ties_across_the_rank_boundary_go_to_the_lower_token_on_both_ranks() {
    let (vocab, d, k) = (256usize, 32usize, 8usize);
    let (mut head, x) = problem(vocab, d, 0x71e5, false);
    let copy = |head: &mut Matrix, from: usize, to: usize| {
        let row = head.row(from).to_vec();
        head.values[to * d..(to + 1) * d].copy_from_slice(&row);
    };
    // The best row of the lower half, copied into the upper half and next to itself.
    let best = head_reference(&head, &x, 1)[0].token as usize;
    let (low, high) = (best % 128, 128 + best % 128);
    if best >= 128 {
        copy(&mut head, best, low);
    }
    copy(&mut head, low, high);
    copy(&mut head, low, 127);
    copy(&mut head, low, 128);
    let reference = head_reference(&head, &x, k);
    let mut tied: Vec<u32> = [low, high, 127, 128].iter().map(|&t| t as u32).collect();
    tied.sort_unstable();
    tied.dedup();
    assert_eq!(reference.iter().take(tied.len()).map(|c| c.token).collect::<Vec<_>>(), tied, "equal logits rank by token id");
    let merged = on_two_ranks(&[2 * k], |c| head_rank(&head, &x, k, c, 0, WAIT));
    assert_eq!(merged[0], reference);
    assert_eq!(merged[1], reference);
    // All logits equal: the first k tokens, all of them on rank 0's half.
    let zero = vec![0f32; d];
    let merged = on_two_ranks(&[2 * k], |c| head_rank(&head, &zero, k, c, 0, WAIT));
    assert_eq!(merged[0].iter().map(|c| c.token).collect::<Vec<_>>(), (0..k as u32).collect::<Vec<_>>());
    assert_eq!(merged[0], head_reference(&head, &zero, k));
    // A logit that is not a number never wins, on whichever rank its row is: a row of NaN, and
    // a row of infinities, whose products with an input of both signs add up to one.
    head.values[low * d..(low + 1) * d].fill(f32::NAN);
    head.values[high * d..(high + 1) * d].fill(f32::NEG_INFINITY);
    assert!(gemv_rows(&head, &x, high..high + 1, SumOrder::ONE_SUM)[0].is_nan());
    let reference = head_reference(&head, &x, k);
    assert!(reference.iter().all(|c| c.logit.is_finite()));
    assert!(reference.iter().all(|c| c.token as usize != low && c.token as usize != high));
    let merged = on_two_ranks(&[2 * k], |c| head_rank(&head, &x, k, c, 0, WAIT));
    assert!(merged.iter().all(|m| m.iter().zip(&reference).all(|(a, b)| a.token == b.token && a.logit.to_bits() == b.logit.to_bits())));
}

/// State cut by head: a rank holds the state of its heads and nothing of the others, the two
/// halves are the single-rank state bit for bit, and the leader continues alone from a mirror
/// of the follower's half.
#[test]
fn recurrent_state_is_cut_by_head_and_a_mirror_resumes_it_bit_for_bit() {
    for (heads, head_dim, d) in [(24usize, 8usize, 96usize), (8, 16, 64), (2, 4, 16)] {
        for seed in 0..4u64 {
            let mut rng = Rng::new(0x57a7e + seed);
            let mixer = StateMixer::random(heads, head_dim, d, &mut rng);
            let (tokens, grid, fault) = (40usize, 8usize, 21usize);
            let inputs: Vec<Vec<f32>> = (0..tokens).map(|_| rng.vector(d, 1.0)).collect();
            let what = format!("{heads} heads of {head_dim}, d {d}, seed {seed}");
            // One rank, the output sum in rank-root order and as one left-to-right sum.
            let (mut root_state, mut plain_state) = (vec![0f32; mixer.state_len()], vec![0f32; mixer.state_len()]);
            let (mut root_updates, mut states) = (Vec::new(), Vec::new());
            for x in &inputs {
                root_updates.push(mixer.step(&mut root_state, x, SumOrder::RANK_ROOT));
                let plain = mixer.step(&mut plain_state, x, SumOrder::ONE_SUM);
                states.push(root_state.clone());
                // The state never depends on the order of the output sum; the update does, by rounding.
                assert_eq!(bits(&root_state), bits(&plain_state), "{what}");
                let bounds: Vec<f64> = (0..d)
                    .map(|row| {
                        reorder_bound(
                            SumOrder::ONE_SUM.height(mixer.state_len()),
                            SumOrder::ONE_SUM.split_height(mixer.state_len()),
                            abs_dot(mixer.w_out.row(row), &root_state),
                        )
                    })
                    .collect();
                assert!(Drift::of(&plain, root_updates.last().unwrap(), Some(&bounds)).max_of_bound <= 1.0, "{what}");
            }
            // Two ranks: each with the state of its heads only. The follower's half is recorded
            // on the grid, as the mirror delivers it; the leader's as its ring holds it.
            let runs = on_two_ranks(&[d], |c| {
                let rank = c.rank();
                let mut state = vec![0f32; mixer.rank_state(rank).len()];
                let (mut updates, mut checkpoints) = (Vec::new(), Vec::new());
                for (t, x) in inputs.iter().enumerate() {
                    if t % grid == 0 {
                        checkpoints.push(state.clone());
                    }
                    let mut update = vec![0f32; d];
                    c.all_reduce(0, &mixer.step_rank(&mut state, x, rank), &mut update, WAIT)?;
                    updates.push(update);
                }
                Ok((state, updates, checkpoints))
            });
            let (leader, follower) = (&runs[0], &runs[1]);
            assert_eq!(leader.0.len() + follower.0.len(), mixer.state_len());
            assert_eq!(bits(&[leader.0.clone(), follower.0.clone()].concat()), bits(&root_state), "{what}: the halves are the state");
            for t in 0..tokens {
                assert_eq!(bits(&leader.1[t]), bits(&root_updates[t]), "{what}: token {t}");
                assert_eq!(bits(&follower.1[t]), bits(&root_updates[t]), "{what}: token {t}");
            }
            // The follower is lost before token `fault`. The leader takes both halves at the
            // newest grid point, replays the tokens since, and goes on alone with both views.
            let at = fault / grid;
            let mut state = [leader.2[at].clone(), follower.2[at].clone()].concat();
            assert_eq!(bits(&state), bits(&if at == 0 { vec![0f32; mixer.state_len()] } else { states[at * grid - 1].clone() }), "{what}: the checkpoint");
            for (t, x) in inputs.iter().enumerate().skip(at * grid) {
                let update = mixer.step(&mut state, x, SumOrder::RANK_ROOT);
                assert_eq!(bits(&update), bits(&root_updates[t]), "{what}: token {t} after the fallback");
            }
            assert_eq!(bits(&state), bits(&root_state), "{what}: the state after the fallback");
        }
    }
}

/// Every cut at once, chained, with a sampler on both ranks that feeds the next step.
#[test]
fn a_whole_model_on_two_ranks_is_the_rank_root_model_bit_for_bit() {
    let moe = MoeShape { d_model: 0, experts: 16, top_k: 4, latent: 16, hidden: 32 };
    let cases = [("M-MEMME", 48usize, 384usize), ("M-M-MEMEMEMMEM-", 64, 1_024), ("MEMEMEME", 32, 128)];
    for (pattern, d, vocab) in cases {
        for split in SPLITS {
            for seed in 0..3u64 {
                let model = TinyModel::random(pattern, d, vocab, MoeShape { d_model: d, ..moe }, split, 0x7141 + seed);
                let (prompt, steps) = ((seed * 37 % vocab as u64) as u32, 24usize);
                let what = format!("{pattern}, d {d}, vocabulary {vocab}, {split:?}, seed {seed}");
                let runs = on_two_ranks(&vec![model.exchange_capacity(); model.exchange_points()], |c| model.run_rank(prompt, steps, c, WAIT));
                let root = model.run(prompt, steps, Association::RankRoot);
                // Tokens, candidates with their logit bits, and the residual: identical.
                assert_eq!(runs[0], root, "{what}: rank 0");
                assert_eq!(runs[1], root, "{what}: rank 1");
                assert_eq!(root.tokens.len(), steps + 1);
                // Against the left-to-right single rank: a step starts from a token alone, so
                // while the tokens agree the inputs are the same bits, and the outputs may
                // differ by rounding only. A token may differ only where two logits are that close.
                let plain = model.run(prompt, steps, Association::Sequential);
                for step in 0..steps {
                    if plain.tokens[step] != root.tokens[step] {
                        break;
                    }
                    let (a, b) = (&plain.candidates[step], &root.candidates[step]);
                    let gap = a[0].logit - a[1].logit;
                    assert!(a[0].token == b[0].token || gap.abs() < 1e-4, "{what}: step {step} picks {} or {} at a gap of {gap}", a[0].token, b[0].token);
                    assert!((a[0].logit - b[0].logit).abs() <= 1e-3 * a[0].logit.abs().max(1.0), "{what}: step {step}: {} against {}", a[0].logit, b[0].logit);
                }
            }
        }
    }
}

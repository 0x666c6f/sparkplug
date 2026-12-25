//! Prints the figures of docs/V2_TP2_NOTES.md: the rank-view plan of NemoChonk-Nano-95B-A7B,
//! what a rank holds and streams, the exchange points, CPU parity of the rank-split
//! operations, and the timing of a TP = 2 step over a ConnectX-7 link.
//!
//! `cargo run --release -p sparkplug-tp --example tp2_report`
//!
//! Nothing here touches a GPU or a network. Kernel times are `[ROOFLINE]`: bytes ÷ 225 GB/s +
//! launches × 2.5 µs, but in section 7, which starts from times that the GPU lane measured.
//! Everything that involves the link is an `[ESTIMATE]` on ADR-009's assumptions about it.
use sparkplug_tp::collective::Collectives;
use sparkplug_tp::measured::{self, one_spark, two_sparks, Lanes, Profile, A011A9B, B809F2A, GRAPH_CREDIT_US, K0, K2, STREAMS};
use sparkplug_tp::overlap::{
    as_built_ms, base_us_for_rate, break_even_base_us, roce_v2_payload_share, run, sampled, steady, sublayers, trace, Machine, Program, Recurrence, Sampling,
    Schedule,
};
use sparkplug_tp::projection::{self, LinkModel, LINK, LINK_FAST, LINK_SLOW, PRACTICAL_GB_S};
use sparkplug_tp::rankops::{self, Association, Drift, Matrix, Moe, MoeShape, Reduction, Rng, SumOrder, TinyModel};
use sparkplug_tp::rankview::{Accounting, Deployment, MoeSplit, Plan, Read, Section, Site, Split, Stage, StepShape, RANKS};
use sparkplug_tp::simlink::{ms_from_ps, Ps, Wire};
use sparkplug_tp::{Fabric, Link};
use std::time::Duration;

const MB: f64 = 1e6;
const SHAPES: [StepShape; 3] = [StepShape::C1_K2, StepShape::C1_K0, StepShape::C8_K0];

/// Only calculate the size of the registered window. There is no adapter discovery.
#[cfg(all(target_os = "linux", feature = "rdma"))]
fn budgets() {
    use sparkplug_tp::rankview::{NanoBudget, NanoRecipe};
    use sparkplug_tp::verbs::window::Layout;

    println!("# Nano decode budgets per rank [MEASURED-CPU]\n");
    println!("Mapped bytes for w25-int4-mxfp8 = {}, mxfp4 = {}.\n", NanoRecipe::W25.mapped_bytes(), NanoRecipe::Mxfp4.mapped_bytes());
    println!("AsRun, 16 slots, up to 16 entries and 32 rows, two rails, sealed banks and mirror channels.");
    println!("Excludes scratch, prefill, KV, checkpoints and allocator rounding. The tiny decoder stops at K = 2.\n");
    println!("| Drafts | K ceiling | Ring entries | Points | Registered bytes or protocol error |");
    println!("|---|---:|---:|---:|---|");
    for k in 0..=7 {
        for (source, mtp, host) in [("MTP", k, 0), ("Host", 0, k)] {
            let b = NanoBudget::new(16, mtp, host).unwrap();
            let window = match b.mailboxes() {
                Ok(channels) => Layout::new(&channels, 2).unwrap().bytes().to_string(),
                Err(error) => error.to_string(),
            };
            println!("| {source} | {k} | {} | {} | {window} |", b.ring_entries, b.capacities().len());
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !args.is_empty() {
        #[cfg(all(target_os = "linux", feature = "rdma"))]
        if args.len() == 1 && args[0] == "--budget" {
            return budgets();
        }
        eprintln!("usage: tp2_report [--budget] (the registered layout requires Linux and --features rdma)");
        std::process::exit(2);
    }
    let plan = Plan::nemochonk_nano();
    println!("# TP = 2 report: NemoChonk-Nano-95B-A7B at 2 ranks\n");
    println!("Historical w25-int4-mxfp8 tables. Section 3 assumes two drafts and the original unsealed exchanges.");
    println!("For both recipes and the AsRun layout, use --features rdma --example tp2_report -- --budget.\n");
    println!("plan digest {:016x}; MoE split {:?}\n", plan.digest(), plan.moe);
    tensors(&plan);
    ledger(&plan);
    footprint(&plan);
    exchange_points(&plan);
    parity();
    timing(&plan);
    let plan = plan.as_run();
    tables_of_adr_009(&plan);
    measured_kernels(&plan);
}

fn split_name(split: &Split) -> &'static str {
    match split {
        Split::Both => "both",
        Split::Rows(runs) if runs.iter().all(|r| r.halved) => "rows",
        Split::Rows(_) => "rows + both",
        Split::Columns => "columns",
        Split::Hidden => "hidden",
        Split::ExpertsById => "experts by id",
        Split::ExpertsBalanced => "experts balanced",
    }
}

/// §1: the tensors a step streams, and how the two ranks divide them.
fn tensors(plan: &Plan) {
    let g = &plan.geometry;
    println!("## 1. Rank views of the tensors a step streams\n");
    println!("| Role | Count | Shape | Split | MB (all) | MB rank 0 | MB rank 1 | Whole-line MB rank 0 | rank 1 |");
    println!("|---|---:|---|---|---:|---:|---:|---:|---:|");
    for t in plan.tensors.iter().filter(|t| !matches!(t.read, Read::Load)) {
        let n = t.count as f64;
        let (v0, v1) = (t.view(0, g), t.view(1, g));
        let shape = if t.cols == 0 { format!("{} records", t.rows) } else { format!("[{}, {}]", t.rows, t.cols) };
        println!(
            "| `{}` | {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
            t.role,
            t.count,
            shape,
            split_name(&t.split),
            n * t.bytes as f64 / MB,
            n * v0.exact as f64 / MB,
            n * v1.exact as f64 / MB,
            n * v0.lines as f64 / MB,
            n * v1.lines as f64 / MB
        );
    }
    let constants: u64 = plan.tensors.iter().filter(|t| t.read == Read::Load).map(|t| t.count as u64 * t.bytes).sum();
    println!("| norms, logits, biases (widened at load) | | | both | {:.1} | | | | |", constants as f64 / MB);
    println!();
    for section in [Section::Trunk, Section::Experts, Section::Head, Section::Embed, Section::Mtp] {
        println!("- {section:?}: {} B", plan.section_bytes(section));
    }
    println!("- all {} tensors: {} B", plan.tensor_count(), plan.tensor_bytes());
    for rank in 0..RANKS {
        let v = plan.in_view(rank);
        println!(
            "- in the view of rank {rank}: {} B used, {} B in whole lines ({:.1} % of the tensors)",
            v.exact,
            v.lines,
            100.0 * v.lines as f64 / plan.tensor_bytes() as f64
        );
    }
    println!("\nRow ranges of rank 0 and rank 1 (head-major tensors):\n");
    for role in ["gdp.wqkv_gate", "gdp.w_decay_beta", "gdp.conv1d", "dsa.qkv_proj", "mlp.w1", "moe.shared.w1", "head.lm", "mtp.draft_head"] {
        let t = plan.tensor(role);
        println!("- `{role}`: {:?} | {:?}", t.rank_rows(0), t.rank_rows(1));
    }
    println!();
}

/// §2: what a step streams, stage by stage.
fn ledger(plan: &Plan) {
    println!("## 2. Active bytes per step\n");
    for shape in SHAPES {
        let l = plan.ledger(&shape);
        println!("### {}: {} launches, {} exchanges, {} B of payload per rank\n", shape.name, l.launches, l.exchanges, l.payload_bytes);
        println!("| Stage | Instances | TP = 1 MB | Both ranks MB | Rank 0 MB | Rank 1 MB | Rank 0 whole-line MB | Rank 1 whole-line MB |");
        println!("|---|---:|---:|---:|---:|---:|---:|---:|");
        let stages = [
            Stage::GdpMixer,
            Stage::DsaMixer,
            Stage::MoeRouted,
            Stage::MoeLatentUp,
            Stage::MoeShared,
            Stage::Mlp,
            Stage::Head,
            Stage::DraftEagle,
            Stage::DraftMixer,
            Stage::DraftRouted,
            Stage::DraftLatentUp,
            Stage::DraftShared,
            Stage::DraftHead,
        ];
        for stage in stages {
            let tp1 = l.stage_tp1(stage);
            if tp1 == 0.0 {
                continue;
            }
            let both: f64 = l.entries.iter().filter(|e| e.stage == stage).map(|e| e.both).sum();
            println!(
                "| {stage:?} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
                plan.stage_instances(stage, &shape),
                tp1 / MB,
                both / MB,
                l.stage_rank(stage, 0, Accounting::Exact) / MB,
                l.stage_rank(stage, 1, Accounting::Exact) / MB,
                l.stage_rank(stage, 0, Accounting::Lines) / MB,
                l.stage_rank(stage, 1, Accounting::Lines) / MB
            );
        }
        println!(
            "| **step** | | **{:.1}** | **{:.1}** | **{:.1}** | **{:.1}** | **{:.1}** | **{:.1}** |\n",
            l.tp1_bytes() / MB,
            l.both_bytes() / MB,
            l.rank_bytes(0, Accounting::Exact) / MB,
            l.rank_bytes(1, Accounting::Exact) / MB,
            l.rank_bytes(0, Accounting::Lines) / MB,
            l.rank_bytes(1, Accounting::Lines) / MB
        );
        println!(
            "TP = 1 {:.2} ms; TP = 2 as ADR-009 prices it {:.2} ms (exact bytes), {:.2} ms (whole lines), {:.2} ms (whole lines of the slower rank per interval) [ROOFLINE + ESTIMATE of the link]\n",
            l.tp1_ms(PRACTICAL_GB_S),
            l.tp2_ms(Accounting::Exact, PRACTICAL_GB_S, &LINK),
            l.tp2_ms(Accounting::Lines, PRACTICAL_GB_S, &LINK),
            l.tp2_ms(Accounting::Pace, PRACTICAL_GB_S, &LINK)
        );
    }
    // The largest entries of the whole-line overhead.
    let l = plan.ledger(&StepShape::C1_K2);
    println!("Whole-line overhead per rank at c1, K = 2, by role (rank 0 | rank 1, bytes):\n");
    for e in &l.entries {
        let over = [e.rank_lines[0] - e.rank_exact[0], e.rank_lines[1] - e.rank_exact[1]];
        if over[0] != 0.0 || over[1] != 0.0 {
            println!("- `{}`: {:.0} | {:.0}", e.name, over[0], over[1]);
        }
    }
    println!();
}

/// §3: resident memory per rank.
fn footprint(plan: &Plan) {
    let d = Deployment::DEFAULT;
    let f = plan.footprint(&d);
    let s = plan.state();
    println!("## 3. Footprint per rank ({} slots, {} tokens of context, {} ring entries)\n", d.slots, d.context, d.ring_entries);
    println!("| What | TP = 1 B | Leader B | Follower B |");
    println!("|---|---:|---:|---:|");
    for item in &f.items {
        println!("| {} | {} | {} | {} |", item.what, item.tp1, item.leader, item.follower);
    }
    println!("| **total** | **{}** | **{}** | **{}** |\n", f.tp1(), f.leader(), f.follower());
    println!("- GDP state of one slot: {} B; a rank's half {} B (recurrent part alone {} B)", s.gdp_slot_bytes, s.gdp_rank_bytes, s.gdp_rank_recurrent_bytes);
    println!("- KV row and indexer key of one token in all DSA mixers: {} B, on both ranks", s.kv_bytes_per_token);
    println!(
        "- mirror of a rank's GDP half on one 98 Gb/s rail: {:.2} ms; of the recurrent part alone {:.2} ms",
        s.gdp_rank_bytes as f64 * 8.0 / 98e9 * 1e3,
        s.gdp_rank_recurrent_bytes as f64 * 8.0 / 98e9 * 1e3
    );
    println!("- exchange window: {} B per rank\n", plan.exchange_window_bytes(&d));
}

/// §4: the exchange points of a step.
fn exchange_points(plan: &Plan) {
    println!("## 4. Exchange points\n");
    for shape in SHAPES {
        let points = plan.exchange_points(&shape);
        println!("### {}: {} points, {} that no reordering hides\n", shape.name, points.len(), plan.hard_exchanges(&shape));
        println!("| Site | Collective | Points | Values per rank | Bytes per rank |");
        println!("|---|---|---:|---:|---:|");
        let sites = [
            Site::GdpMixer,
            Site::DsaMixer,
            Site::MoeLatent,
            Site::MoeUpdate,
            Site::MlpUpdate,
            Site::HeadCandidates,
            Site::Eagle,
            Site::DraftMixer,
            Site::DraftLatent,
            Site::DraftUpdate,
            Site::DraftCandidates,
        ];
        for site in sites {
            let of: Vec<_> = points.iter().filter(|p| p.site == site).collect();
            if let Some(first) = of.first() {
                println!("| {site:?} | {:?} | {} | {} | {} |", first.collective, of.len(), first.values(), first.bytes());
            }
        }
        println!("| **all** | | **{}** | | **{}** |\n", points.len(), points.iter().map(|p| p.bytes()).sum::<u64>());
    }
}

fn gemv_drift(rows: usize, cols: usize, order: SumOrder, seed: u64, wide: bool) -> Drift {
    let mut rng = Rng::new(seed);
    let m = if wide { Matrix::wide(rows, cols, &mut rng) } else { Matrix::random(rows, cols, &mut rng, 2.0 / (cols as f32).sqrt()) };
    let x = if wide { rng.wide_vector(cols) } else { rng.vector(cols, 1.0) };
    let single = rankops::gemv(&m, &x, order);
    let (c0, c1) = (rankops::half(0, cols), rankops::half(1, cols));
    let p0 = rankops::gemv_columns(&m, &x[c0.clone()], c0, order.of_rank());
    let p1 = rankops::gemv_columns(&m, &x[c1.clone()], c1, order.of_rank());
    let two: Vec<f32> = p0.iter().zip(&p1).map(|(a, b)| a + b).collect();
    let bounds: Vec<f64> = (0..rows).map(|r| rankops::reorder_bound(order.height(cols), order.split_height(cols), rankops::abs_dot(m.row(r), &x))).collect();
    Drift::of(&single, &two, Some(&bounds))
}

/// What the K02 after a column split stores, on one rank in order `order` and on two ranks:
/// `to_bf16(residual + sum)` for `vectors` residual vectors of `rows` values. Returns the values
/// that differ, the vectors that hold one, and the largest `rel` of a vector.
fn bf16_write_drift(rows: usize, cols: usize, order: SumOrder, vectors: u64) -> (usize, usize, f64) {
    let (mut differing, mut touched, mut worst) = (0usize, 0usize, 0f64);
    for seed in 0..vectors {
        let mut rng = Rng::new(0xbf16 + seed);
        let m = Matrix::random(rows, cols, &mut rng, 2.0 / (cols as f32).sqrt());
        let x = rng.vector(cols, 1.0);
        let residual: Vec<f32> = rng.vector(rows, 1.0).into_iter().map(rankops::to_bf16).collect();
        let write = |sum: &[f32]| -> Vec<f32> { residual.iter().zip(sum).map(|(&r, &s)| rankops::to_bf16(r + s)).collect() };
        let (c0, c1) = (rankops::half(0, cols), rankops::half(1, cols));
        let p0 = rankops::gemv_columns(&m, &x[c0.clone()], c0, order.of_rank());
        let p1 = rankops::gemv_columns(&m, &x[c1.clone()], c1, order.of_rank());
        let two: Vec<f32> = p0.iter().zip(&p1).map(|(a, b)| a + b).collect();
        let drift = Drift::of(&write(&rankops::gemv(&m, &x, order)), &write(&two), None);
        differing += drift.values - drift.identical;
        touched += (drift.identical != drift.values) as usize;
        worst = worst.max(drift.rel);
    }
    (differing, touched, worst)
}

/// §5: parity of the rank-split operations on the CPU.
fn parity() {
    println!("## 5. CPU parity of the rank-split operations\n");
    println!("### Column split of a dense projection against one rank, by the order of the single-rank sum\n");
    println!("| Shape | Single-rank order | Seeds | Rows | Bit-identical | Max ulps | Max `rel` | Max share of the bound |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    let shapes = [(3_072usize, 1_536usize), (3_072, 4_096), (3_072, 768), (3_072, 12_288), (768, 3_072)];
    let orders = [
        ("one left-to-right sum", SumOrder::ONE_SUM),
        ("2 ranges", SumOrder { ranges: 2, reduction: Reduction::Sequential }),
        ("4 ranges, sequential (K03 as built)", SumOrder { ranges: 4, reduction: Reduction::Sequential }),
        ("8 ranges, sequential (K03 as built)", SumOrder { ranges: 8, reduction: Reduction::Sequential }),
        ("4 ranges, pairwise", SumOrder { ranges: 4, reduction: Reduction::Pairwise }),
        ("8 ranges, pairwise", SumOrder { ranges: 8, reduction: Reduction::Pairwise }),
    ];
    for (rows, cols) in shapes {
        for (name, order) in orders {
            let seeds = 3u64;
            let drift = (0..seeds).map(|seed| gemv_drift(rows, cols, order, 0x5eed + seed, false)).fold(Drift::default(), Drift::merge);
            println!(
                "| [{rows}, {cols}] | {name} | {seeds} | {} | {} ({:.1} %) | {} | {:.1e} | {:.4} |",
                drift.values,
                drift.identical,
                100.0 * drift.identical as f64 / drift.values as f64,
                drift.max_ulps,
                drift.rel,
                drift.max_of_bound
            );
        }
    }
    println!("\nValues spread over twelve binades (cancellation), [256, 1024], 8 seeds:\n");
    for (name, order) in orders {
        let drift = (0..8u64).map(|seed| gemv_drift(256, 1_024, order, 0xbad + seed, true)).fold(Drift::default(), Drift::merge);
        println!(
            "- {name}: {} of {} bit-identical, max {} ulps, max rel {:.1e}, max {:.4} of the bound",
            drift.identical, drift.values, drift.max_ulps, drift.rel, drift.max_of_bound
        );
    }

    println!("\n### After the consuming K02: `to_bf16(residual + sum)`, a [3072, 1536] column split, 48 residual vectors\n");
    println!("| Single-rank order | Values | BF16 values that differ | Vectors with one | Max `rel` of a vector |");
    println!("|---|---:|---:|---:|---:|");
    for (name, order) in orders {
        let vectors = 48u64;
        let (differing, touched, worst) = bf16_write_drift(3_072, 1_536, order, vectors);
        println!("| {name} | {} | {differing} | {touched} of {vectors} | {worst:.1e} |", 3_072 * vectors);
    }

    println!("\n### Latent MoE: two ranks against one\n");
    println!("| Shape (d, experts, top-k, latent, hidden) | Split | Rows × seeds | Routes equal | vs rank-root single rank | Latent vs left-to-right: identical, max ulps, max `rel` | Update: identical, max ulps, max `rel` |");
    println!("|---|---|---:|---|---|---|---|");
    let moe_shapes = [
        MoeShape { d_model: 96, experts: 32, top_k: 4, latent: 32, hidden: 64 },
        MoeShape { d_model: 256, experts: 64, top_k: 10, latent: 64, hidden: 256 },
        MoeShape { d_model: 384, experts: 128, top_k: 10, latent: 96, hidden: 512 },
    ];
    for shape in moe_shapes {
        for split in [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced] {
            let (mut latent, mut update, mut exact, mut routes_equal) = (Drift::default(), Drift::default(), true, true);
            let (rows, seeds) = (3usize, 4u64);
            for seed in 0..seeds {
                let mut rng = Rng::new(0x30e + seed);
                let moe = Moe::random(shape, &mut rng);
                let shortcut: Vec<Vec<f32>> = (0..rows).map(|_| rng.vector(shape.d_model, 1.0)).collect();
                let ffn_in: Vec<Vec<f32>> = (0..rows).map(|_| rng.vector(shape.d_model, 1.0)).collect();
                let reference = rankops::moe_reference(&moe, &shortcut, &ffn_in);
                let root = rankops::moe_rank_root(&moe, split, &shortcut, &ffn_in);
                let fabric = Fabric::new(2, sparkplug_tp::collective::channels(2), rows * shape.d_model, Link { latency: Duration::ZERO });
                let outs: Vec<rankops::MoeOut> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..2)
                        .map(|rank| {
                            let (fabric, moe, shortcut, ffn_in) = (&fabric, &moe, &shortcut, &ffn_in);
                            scope.spawn(move || {
                                let end = fabric.endpoint(rank);
                                let mut c = Collectives::new(&end, &[rows * shape.latent, rows * shape.d_model]).unwrap();
                                rankops::moe_rank(moe, split, shortcut, ffn_in, &mut c, (0, 1), Duration::from_secs(30)).unwrap()
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                exact &= outs[0] == root && outs[1] == root;
                routes_equal &= outs[0].routes == reference.routes;
                for row in 0..rows {
                    latent = latent.merge(Drift::of(&reference.latent[row], &outs[0].latent[row], None));
                    update = update.merge(Drift::of(&reference.update[row], &outs[0].update[row], None));
                }
            }
            println!(
                "| ({}, {}, {}, {}, {}) | {split:?} | {rows} × {seeds} | {routes_equal} | {} | {} of {}, {}, {:.1e} | {} of {}, {}, {:.1e} |",
                shape.d_model,
                shape.experts,
                shape.top_k,
                shape.latent,
                shape.hidden,
                if exact { "bit-identical" } else { "DIFFERS" },
                latent.identical,
                latent.values,
                latent.max_ulps,
                latent.rel,
                update.identical,
                update.values,
                update.max_ulps,
                update.rel
            );
        }
    }

    println!("\n### A chained tiny model: greedy decode on two ranks against one\n");
    println!("| Pattern | d | Vocabulary | MoE split | Seeds × steps | Two ranks vs rank-root single rank | Tokens equal to the left-to-right single rank | Steps until the first other token |");
    println!("|---|---:|---:|---|---|---|---|---|");
    let moe = MoeShape { d_model: 64, experts: 16, top_k: 4, latent: 16, hidden: 32 };
    for (pattern, d, vocab) in [("M-MEMME", 64usize, 512usize), ("M-M-MEMEMEMMEM-", 64, 2_048)] {
        for split in [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced] {
            let (seeds, steps) = (6u64, 48usize);
            let (mut exact, mut same_tokens, mut first_other) = (true, 0usize, None::<usize>);
            for seed in 0..seeds {
                let model = TinyModel::random(pattern, d, vocab, MoeShape { d_model: d, ..moe }, split, 0x7141 + seed);
                let sequential = model.run(seed as u32 % vocab as u32, steps, Association::Sequential);
                let root = model.run(seed as u32 % vocab as u32, steps, Association::RankRoot);
                // Two blocking ranks need two threads: the wall-clock fabric, not the virtual-time one.
                let wall =
                    Fabric::new(2, sparkplug_tp::collective::channels(model.exchange_points()), model.exchange_capacity(), Link { latency: Duration::ZERO });
                let runs: Vec<rankops::TinyRun> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..2)
                        .map(|rank| {
                            let (wall, model) = (&wall, &model);
                            scope.spawn(move || {
                                let end = wall.endpoint(rank);
                                let mut c = Collectives::new(&end, &vec![model.exchange_capacity(); model.exchange_points()]).unwrap();
                                model.run_rank(seed as u32 % vocab as u32, steps, &mut c, Duration::from_secs(30)).unwrap()
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                exact &= runs[0] == root && runs[1] == root;
                let other = (0..=steps).find(|&i| sequential.tokens[i] != runs[0].tokens[i]);
                same_tokens += other.is_none() as usize;
                first_other = match (first_other, other) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
            }
            println!(
                "| `{pattern}` | {d} | {vocab} | {split:?} | {seeds} × {steps} | {} | {same_tokens} of {seeds} runs | {} |",
                if exact { "bit-identical" } else { "DIFFERS" },
                first_other.map_or("never".to_string(), |s| s.to_string())
            );
        }
    }
    println!();
}

fn wire_of(link: &LinkModel) -> Wire {
    Wire::from_model(link)
}

/// §6: the step on the time axis.
fn timing(plan: &Plan) {
    let machine = Machine::GB10;
    println!("## 6. Timing of a TP = 2 step over ConnectX-7\n");
    println!(
        "RoCEv2 payload share at a 4,096-byte path MTU: {:.4} ({:.1} Gb/s of 200); at 1,024: {:.4} ({:.1} Gb/s of 100) [ESTIMATE]\n",
        roce_v2_payload_share(4_096, true),
        200.0 * roce_v2_payload_share(4_096, true),
        roce_v2_payload_share(1_024, true),
        100.0 * roce_v2_payload_share(1_024, true)
    );

    println!("### 6.1 Kernel time of a sublayer against its exchanges, c1, K = 2 (µs; whole-line bytes; LINK = 8.7 µs + payload at 98 Gb/s)\n");
    println!("| Sublayer | Count | TP = 1 [ROOFLINE] | One rank at TP = 2 [ROOFLINE] | Exchanges | Waited, blocking [ESTIMATE] | Waited, overlapped [ESTIMATE] | Speed-up blocking | Speed-up overlapped |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in sublayers(plan, &StepShape::C1_K2, Accounting::Lines, &machine, wire_of(&LINK)) {
        println!(
            "| {} | {} | {:.1} | {:.1} | {} | {:.1} | {:.1} | {:.2} | {:.2} |",
            row.what,
            row.count,
            row.tp1_us,
            row.rank_us,
            row.exchanges,
            row.blocking_us,
            row.overlapped_us,
            row.speedup(Schedule::Blocking),
            row.speedup(Schedule::Overlapped)
        );
    }

    println!("\n### 6.2 Step time and tokens per second\n");
    println!(
        "| Step | Bytes | Schedule | TP = 1 ms | TP = 1 tok/s | Work ms per rank | Exchange ms | Waits per rank per step | TP = 2 ms | TP = 2 tok/s | Ratio |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for shape in SHAPES {
        let l = plan.ledger(&shape);
        let tp1 = l.tp1_ms(PRACTICAL_GB_S);
        for accounting in [Accounting::Exact, Accounting::Lines] {
            for schedule in [Schedule::Blocking, Schedule::Overlapped] {
                let t = steady(plan, &shape, schedule, accounting, &machine, wire_of(&LINK), 16);
                println!(
                    "| {} | {accounting:?} | {schedule:?} | {tp1:.2} | {:.1} | {:.3} | {:.3} | {:.1} | {:.3} | {:.1} | {:.3} |",
                    shape.name,
                    shape.tokens_per_step() * 1e3 / tp1,
                    t.work_ms(),
                    t.exchange_ms(),
                    t.waits[0] as f64 / t.steps as f64,
                    t.step_ms(),
                    t.tokens_per_second(&shape),
                    tp1 / t.step_ms()
                );
            }
        }
    }
    println!(
        "\nADR-009's own figure adds 1 µs of skew per exchange to the blocking schedule: {:.2} ms, {:.1} tok/s at c1, K = 2.\n",
        projection::c1_k2().tp2_ms(PRACTICAL_GB_S, &LINK),
        projection::c1_k2().tokens_per_second(projection::c1_k2().tp2_ms(PRACTICAL_GB_S, &LINK))
    );

    println!("### 6.3 The trace through the collectives against the recurrence\n");
    for schedule in [Schedule::Blocking, Schedule::Overlapped] {
        let mut rng = Rng::new(0x7ace);
        let programs: Vec<Program> = (0..4)
            .map(|_| {
                let mut p = Program::drawn(plan, &StepShape::C1_K2, schedule, Accounting::Lines, &machine, &mut rng);
                p.jitter(3_000_000, &mut rng);
                p
            })
            .collect();
        let traced = trace(&programs, wire_of(&LINK)).expect("the trace completes");
        let mut recurrence = Recurrence::new(wire_of(&LINK));
        programs.iter().for_each(|p| recurrence.step(p));
        println!(
            "- {schedule:?}: {} steps, {} messages, {} B; clocks {:?} ps by the trace, {:?} ps by the recurrence ({}); at most {} points posted at once; rounds per rank {}",
            traced.timing.steps,
            traced.puts,
            traced.payload_bytes,
            traced.timing.end_ps,
            recurrence.timing().end_ps,
            if traced.timing == recurrence.timing() { "equal" } else { "DIFFERENT" },
            traced.stats[0].max_outstanding,
            traced.stats[0].rounds
        );
    }

    println!("\n### 6.4 Sensitivity to the link, c1, K = 2, whole-line bytes\n");
    println!("| Link | Base µs | Rail Gb/s | Blocking ms | tok/s | Overlapped ms | tok/s |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    let links = [
        ("ADR-009 assumption", LINK),
        ("both rails striped", LinkModel { rail_gbit_s: 196.0, ..LINK }),
        ("fast (4.4 µs, both rails)", LINK_FAST),
        ("slow (26 µs, host proxy on a bad day)", LINK_SLOW),
        ("50 µs", LinkModel { base_us: 50.0, ..LINK }),
        ("100 µs", LinkModel { base_us: 100.0, ..LINK }),
    ];
    for (name, link) in links {
        let b = steady(plan, &StepShape::C1_K2, Schedule::Blocking, Accounting::Lines, &machine, wire_of(&link), 16);
        let o = steady(plan, &StepShape::C1_K2, Schedule::Overlapped, Accounting::Lines, &machine, wire_of(&link), 16);
        println!(
            "| {name} | {} | {} | {:.3} | {:.1} | {:.3} | {:.1} |",
            link.base_us,
            link.rail_gbit_s,
            b.step_ms(),
            b.tokens_per_second(&StepShape::C1_K2),
            o.step_ms(),
            o.tokens_per_second(&StepShape::C1_K2)
        );
    }
    println!();
    for shape in SHAPES {
        for schedule in [Schedule::Blocking, Schedule::Overlapped] {
            println!(
                "- break-even base time, {} {schedule:?}: {:.1} µs (whole-line bytes, 98 Gb/s)",
                shape.name,
                break_even_base_us(plan, &shape, schedule, Accounting::Lines, &machine, 98e9)
            );
        }
    }
    println!();
    // Gate G-T3 of ADR-009 in terms of the base time.
    for (shape, rate) in [(StepShape::C1_K2, 165.0), (StepShape::C1_K0, 90.0)] {
        let at = |schedule: Schedule| base_us_for_rate(plan, &shape, schedule, Accounting::Lines, &machine, 98e9, rate);
        println!(
            "- G-T3, {} at {rate} tok/s: met up to a base time of {:.1} µs blocking, {:.1} µs overlapped (whole-line bytes, 98 Gb/s)",
            shape.name,
            at(Schedule::Blocking),
            at(Schedule::Overlapped)
        );
    }

    let sampling =
        |schedule: Schedule, accounting: Accounting, steps: u32, seed: u64| Sampling { schedule, accounting, machine, wire: wire_of(&LINK), steps, seed };
    let both = [Schedule::Blocking, Schedule::Overlapped];
    let k2 = StepShape::C1_K2;
    println!("\n### 6.5 Kernels that do not take the same time twice, c1, K = 2, whole-line bytes, 400 drawn steps\n");
    println!("Every stretch of work of every rank moved by an even draw from ±a:\n");
    println!("| a µs | Blocking ms | Δ vs a = 0, µs | Overlapped ms | Δ vs a = 0, µs |");
    println!("|---:|---:|---:|---:|---:|");
    let jittered = |schedule: Schedule, amplitude: Ps| {
        sampled(plan, &k2, &sampling(schedule, Accounting::Lines, 400, 0x117), |program, rng| program.jitter(amplitude, rng)).step_ms()
    };
    let quiet = both.map(|s| jittered(s, 0));
    for a_us in [0.0f64, 1.0, 2.0, 5.0, 8.0, 10.0, 20.0, 50.0] {
        let t = both.map(|s| jittered(s, (a_us * 1e6) as Ps));
        println!("| {a_us} | {:.3} | {:+.1} | {:.3} | {:+.1} |", t[0], (t[0] - quiet[0]) * 1e3, t[1], (t[1] - quiet[1]) * 1e3);
    }
    println!("\nADR-009's allowance of 1 µs per exchange is 111 µs per K = 2 step.\n");
    println!("Every stretch of work stretched by an even draw from 1 ± s (a bandwidth that varies from kernel to kernel):\n");
    println!("| s | Blocking ms | Δ µs | Overlapped ms | Δ µs |");
    println!("|---:|---:|---:|---:|---:|");
    for share in [0.005f64, 0.01, 0.02, 0.05, 0.10, 0.20] {
        let t = both.map(|s| sampled(plan, &k2, &sampling(s, Accounting::Lines, 400, 0x117), |program, rng| program.jitter_share(share, rng)).step_ms());
        println!("| ±{:.1} % | {:.3} | {:+.1} | {:.3} | {:+.1} |", share * 100.0, t[0], (t[0] - quiet[0]) * 1e3, t[1], (t[1] - quiet[1]) * 1e3);
    }
    println!("\nOne Spark slower than the other all the time (rank 1's kernels take f times as long):\n");
    println!("| f | Blocking ms | of the slowdown paid | Overlapped ms | of the slowdown paid | Slower rank's own work ms |");
    println!("|---:|---:|---:|---:|---:|---:|");
    let even = both.map(|s| sampled(plan, &k2, &sampling(s, Accounting::Lines, 100, 0x117), |_, _| {}));
    for factor in [1.01f64, 1.02, 1.05, 1.10, 1.20, 1.30] {
        let t = both.map(|s| sampled(plan, &k2, &sampling(s, Accounting::Lines, 100, 0x117), |program, _| program.slow_down(1, factor)));
        let paid = |i: usize| (t[i].step_ms() - even[i].step_ms()) / (even[i].work_ms() * (factor - 1.0));
        println!("| {factor} | {:.3} | {:.2} | {:.3} | {:.2} | {:.3} |", t[0].step_ms(), paid(0), t[1].step_ms(), paid(1), t[0].work_ms());
    }

    println!("\n### 6.6 The three ways to divide the routed experts, c1, K = 2, 400 drawn steps\n");
    println!("| Split | Bytes | Schedule | Mean step ms | tok/s | Bound: slower rank of every interval, ms |");
    println!("|---|---|---|---:|---:|---:|");
    for split in [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced] {
        let p = Plan::new(plan.geometry, split);
        for accounting in [Accounting::Exact, Accounting::Lines] {
            for schedule in both {
                let t = sampled(&p, &k2, &sampling(schedule, accounting, 400, 0x5b117), |_, _| {});
                let pace = steady(&p, &k2, schedule, Accounting::Pace, &machine, wire_of(&LINK), 4);
                println!("| {split:?} | {accounting:?} | {schedule:?} | {:.3} | {:.1} | {:.3} |", t.step_ms(), t.tokens_per_second(&k2), pace.step_ms());
            }
        }
    }
    for shape in [StepShape::C1_K0, StepShape::C8_K0] {
        for split in [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced] {
            let p = Plan::new(plan.geometry, split);
            let t = both.map(|s| sampled(&p, &shape, &sampling(s, Accounting::Lines, 400, 0x5b117), |_, _| {}));
            println!(
                "- {}, {split:?}, whole lines: blocking {:.3} ms ({:.1} tok/s), overlapped {:.3} ms ({:.1} tok/s)",
                shape.name,
                t[0].step_ms(),
                t[0].tokens_per_second(&shape),
                t[1].step_ms(),
                t[1].tokens_per_second(&shape)
            );
        }
    }

    println!("\n### 6.7 A GDP mirror on the rail of the exchanges\n");
    let s = plan.state();
    let program = Program::new(plan, &StepShape::C1_K2, Schedule::Overlapped, Accounting::Lines, &machine);
    let quiet = run(&program, wire_of(&LINK), 1).step_ms();
    let mut with_mirror = Recurrence::new(wire_of(&LINK));
    with_mirror.background_write(1, s.gdp_rank_bytes);
    with_mirror.step(&program);
    println!(
        "- one step: {:.3} ms; with the follower's {} B queued on the same rail at its start: {:.3} ms (+{:.3} ms)",
        quiet,
        s.gdp_rank_bytes,
        with_mirror.timing().step_ms(),
        with_mirror.timing().step_ms() - quiet
    );
    println!("- the mirror alone occupies a 98 Gb/s rail for {:.3} ms\n", ms_from_ps(wire_of(&LINK).payload_ps(s.gdp_rank_bytes)));

    println!("### 6.8 Context length, c1, K = 2, whole-line bytes\n");
    println!("| Context tokens | Indexer scan MB per rank | TP = 1 ms | TP = 1 tok/s | Blocking ms | tok/s | Overlapped ms | tok/s |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    for context in [5_633u32, 32_768, 131_072, 524_288] {
        let shape = StepShape { context, ..StepShape::C1_K2 };
        let l = plan.ledger(&shape);
        let scan: f64 = l.entries.iter().filter(|e| e.name.starts_with("indexer scan")).map(|e| e.rank_exact[0]).sum();
        let t = [Schedule::Blocking, Schedule::Overlapped].map(|s| steady(plan, &shape, s, Accounting::Lines, &machine, wire_of(&LINK), 16));
        let tp1 = l.tp1_ms(PRACTICAL_GB_S);
        println!(
            "| {context} | {:.1} | {tp1:.2} | {:.1} | {:.3} | {:.1} | {:.3} | {:.1} |",
            scan / MB,
            shape.tokens_per_step() * 1e3 / tp1,
            t[0].step_ms(),
            t[0].tokens_per_second(&shape),
            t[1].step_ms(),
            t[1].tokens_per_second(&shape)
        );
    }
    println!();

    println!("### 6.9 As built\n");
    let k0 = StepShape::C1_K0;
    for (name, measured, at_bound) in [("the first ADR-009's row (M1 before its performance pass)", 19.2, 12.7), ("M1_NOTES.md today (60.9 tok/s)", 16.4, 12.7)]
    {
        let old = projection::as_built_tp2_ms(&projection::c1_k0(), measured, at_bound, &LINK);
        let blocking = as_built_ms(
            plan,
            &k0,
            Accounting::Lines,
            measured,
            at_bound,
            &steady(plan, &k0, Schedule::Blocking, Accounting::Lines, &machine, wire_of(&LINK), 16),
        );
        let overlapped = as_built_ms(
            plan,
            &k0,
            Accounting::Lines,
            measured,
            at_bound,
            &steady(plan, &k0, Schedule::Overlapped, Accounting::Lines, &machine, wire_of(&LINK), 16),
        );
        println!(
            "- {name}: TP = 1 {measured} ms ({:.1} tok/s) -> its formula {old:.2} ms ({:.1} tok/s); whole lines, blocking {blocking:.2} ms ({:.1} tok/s); overlapped {overlapped:.2} ms ({:.1} tok/s) [ESTIMATE]",
            1e3 / measured,
            1e3 / old,
            1e3 / blocking,
            1e3 / overlapped
        );
    }
}

/// §6.10: the roofline tables of ADR-009, on the exchanges that keep the engine's tokens (`plan`).
fn tables_of_adr_009(plan: &Plan) {
    let both = [Schedule::Blocking, Schedule::Overlapped];
    let step = |shape: &StepShape, gb_per_s: f64, link: &LinkModel| {
        both.map(|s| steady(plan, shape, s, Accounting::Lines, &Machine { gb_per_s, ..Machine::GB10 }, wire_of(link), 16).step_ms())
    };
    println!("\n### 6.10 The roofline tables of ADR-009: two sums behind every latent MoE, whole-line bytes\n");
    println!("| Step | GB/s | Payload B | TP = 1 ms | tok/s | Blocking ms | tok/s | Ratio | Overlapped ms | tok/s | Ratio |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    // The second row has the live acceptance of 52.71%, 2.054 tokens per step.
    let k2 = StepShape::C1_K2;
    let rows = [(k2, 225.0, 2.143), (k2, 225.0, 2.054), (k2, 273.0, 2.143), (StepShape::C1_K0, 225.0, 1.0), (StepShape::C8_K0, 225.0, 8.0)];
    for (shape, gb_per_s, tokens) in rows {
        let ledger = plan.ledger(&shape);
        let (one, [blocking, overlapped]) = (ledger.tp1_ms(gb_per_s), step(&shape, gb_per_s, &LINK));
        println!(
            "| {}, {tokens} tokens | {gb_per_s} | {} | {one:.2} | {:.1} | {blocking:.2} | {:.1} | {:.3} | {overlapped:.2} | {:.1} | {:.3} |",
            shape.name,
            ledger.payload_bytes,
            tokens * 1e3 / one,
            tokens * 1e3 / blocking,
            one / blocking,
            tokens * 1e3 / overlapped,
            one / overlapped
        );
    }
    println!("\n| c1, K = 2 | Blocking tok/s | Overlapped tok/s |\n|---|---:|---:|");
    let line = |name: &str, [blocking, overlapped]: [f64; 2]| println!("| {name} | {blocking:.1} | {overlapped:.1} |");
    for (name, link) in [("a base of 4.4 µs, both rails", LINK_FAST), ("a base of 26 µs, one rail", LINK_SLOW)] {
        line(name, step(&k2, PRACTICAL_GB_S, &link).map(|ms| 2.143e3 / ms));
    }
    for context in [131_072, 524_288] {
        line(&format!("{context} tokens of context"), step(&StepShape { context, ..k2 }, PRACTICAL_GB_S, &LINK).map(|ms| 2.143e3 / ms));
    }
    line("break-even with TP = 1 at a base of, µs", both.map(|s| break_even_base_us(plan, &k2, s, Accounting::Lines, &Machine::GB10, 98e9)));
}

/// §7: the same step on the kernel times of today's engine. `plan` has the exchanges that keep its tokens.
fn measured_kernels(plan: &Plan) {
    const BLOCKING: Lanes = Lanes::One(Schedule::Blocking);
    let payload = |shape: &StepShape| plan.exchange_points(shape).iter().map(|p| p.bytes()).sum::<u64>();
    println!("\n## 7. A TP = 2 step on measured kernel times\n");
    println!(
        "Kernel times and steps of one Spark [MEASURED] by the GPU lane; everything on two Sparks [ESTIMATE]. {} B of payload per rank and K = 2 step.\n",
        payload(&K2.shape)
    );

    println!("### 7.1 The model against steps of one Spark\n");
    println!("| Step at c1 | Lanes | Model ms | Measured ms | |");
    println!("|---|---|---:|---:|---|");
    for (profile, lanes, name, measured, note) in [
        (&K2, BLOCKING, "one", "21.73", "other K08, 0.24 ms slower; the graph credit is fitted to it"),
        (&K0, BLOCKING, "one", "15.03–15.08", "not fitted"),
        (&K2, A011A9B, "two, 2762403", "19.39–19.44", "the shared bandwidth is fitted to it"),
        (&K0, A011A9B, "two, 2762403", "14.29", "not fitted"),
        (&K2, B809F2A, "two, 411c82a", "18.45", "the shared bandwidth is fitted to it"),
    ] {
        println!("| {} | {name} | {:.2} | {measured} | {note} |", profile.shape.name, one_spark(profile, lanes).ms);
    }
    println!("\nA launch costs {GRAPH_CREDIT_US} µs less in a graph than with a sync behind it.\n");

    println!("### 7.2 Two Sparks\n");
    println!("| Step at c1 | Lanes | TP = 1 ms | tok/s | TP = 2 ms | tok/s | Ratio | Waited ms | Without a link ms | As fast as TP = 1 up to a base time of | G-T3 met up to |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let gate = |profile: &Profile| if profile.shape.drafts > 0 { 165.0 } else { 90.0 };
    for profile in [&K2, &K0] {
        for (name, lanes) in
            [("one, blocking", BLOCKING), ("one, overlapped", Lanes::One(Schedule::Overlapped)), ("two, 2762403", A011A9B), ("two, 411c82a", B809F2A)]
        {
            let (one, two) = (one_spark(profile, lanes), two_sparks(profile, lanes, plan, wire_of(&LINK)));
            let base = |target_ms: f64| measured::base_us_at(profile, lanes, plan, LINK.rail_gbit_s * 1e9, target_ms);
            println!(
                "| {} | {name} | {:.2} | {:.1} | {:.2} | {:.1} | {:.2} | {:.2} | {:.2} | {:.1} µs | {:.1} µs |",
                profile.shape.name,
                one.ms,
                profile.tokens_per_second(one.ms),
                two.ms,
                profile.tokens_per_second(two.ms),
                one.ms / two.ms,
                two.idle_ms,
                two_sparks(profile, lanes, plan, Wire::INSTANT).ms,
                base(one.ms),
                base(1e3 * profile.tokens_per_step / gate(profile))
            );
        }
    }

    println!("\n### 7.3 Sensitivity to the link, c1, K = 2, two lanes as on 411c82a\n");
    println!("| Link | Base µs | Rail Gb/s | TP = 2 ms | tok/s |");
    println!("|---|---:|---:|---:|---:|");
    // G-T1 allows a median of 15 µs for 36,864 B, of which the payload takes 3.0.
    let slowest = LinkModel { base_us: 12.0, ..LINK };
    for (name, link) in [("ADR-009 assumption", LINK), ("fast", LINK_FAST), ("the slowest that passes G-T1", slowest), ("slow", LINK_SLOW)] {
        let ms = two_sparks(&K2, B809F2A, plan, wire_of(&link)).ms;
        println!("| {name} | {} | {} | {ms:.2} | {:.1} |", link.base_us, link.rail_gbit_s, K2.tokens_per_second(ms));
    }

    println!("\n### 7.4 Several streams: gate G-T4\n");
    let [_, (_, _, c4, _), (slots, drafts, c8, ms)] = STREAMS;
    let needed = 1.15 * 2.0 * c4;
    let shape = StepShape { slots, drafts, ..K2.shape };
    let gain = |s| plan.ledger(&shape).tp1_ms(PRACTICAL_GB_S) / steady(plan, &shape, s, Accounting::Lines, &Machine::GB10, wire_of(&LINK), 16).step_ms();
    println!("- one Spark, e9a437f, different prompts, one draft a slot [MEASURED]: {c4} tok/s at c4, {c8} at c8 ({ms} ms per step)");
    println!("- the gate at c8: 1.5 × TP = 1 is {:.0} tok/s, a step of {:.1} ms", 1.5 * c8, ms / 1.5);
    println!("- 1.15 × two engines at c4 is {needed:.0} tok/s, a step of {:.1} ms: {:.2} × TP = 1", ms * c8 / needed, needed / c8);
    println!("- the roofline of this step gains × {:.2} blocking, × {:.2} overlapped [ESTIMATE]", gain(Schedule::Blocking), gain(Schedule::Overlapped));
    println!(
        "- half of today's step is {:.1} ms, and the payload keeps the rail busy for {:.1} ms [ESTIMATE]",
        ms / 2.0,
        ms_from_ps(wire_of(&LINK).payload_ps(payload(&shape)))
    );
}

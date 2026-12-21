//! The hybrid recipes of docs/V2_SHORTLIST_QUANT.md §3 as tables: arithmetic on the step model,
//! and a few seconds of trellis coding for the measured ladder.
//! `cargo bench -p sparkplug-exl3 --bench recipes`.
//!
//! Environment: `EXL3_RECIPE_L` (state bits of the measured ladder, default 12).
use sparkplug_exl3::budget::{artifact_bytes, PEAK_GB_S, PRACTICAL_GB_S};
use sparkplug_exl3::matrix::rotate_input;
use sparkplug_exl3::recipe::{
    expert_mb_at, hybrid_ladder, measured_ladder, sample_steps, simulate, Granularity, RateOption, Recipe, RecipeProblem, RouteModel, Sensitivity, Solved,
    EXPERTS, MOE_BLOCKS,
};
use sparkplug_exl3::synth::{expert_like, ExpertLike};

/// `6 × 1.75, 19 × 2.0, 3 × 2.5`: the MoE blocks at each rate, a block counted at the rate most of its routed experts have.
fn blocks_by_rate(solved: &Solved) -> String {
    let mut counts = vec![0usize; solved.recipe.ladder.len()];
    for b in 0..MOE_BLOCKS.len() {
        let of_block = solved.recipe.block_counts(b);
        let most = (0..of_block.len()).max_by_key(|&o| of_block[o]).expect("a ladder has options");
        counts[most] += 1;
    }
    let parts: Vec<String> = counts
        .iter()
        .enumerate()
        .filter(|(_, &n)| n > 0)
        .map(|(o, n)| format!("{n} × {}", solved.recipe.ladder[o].stream_bits().expect("trellis records")))
        .collect();
    parts.join(", ")
}

/// Weighted SQNR of one rate at the bytes of `quarter_bits`: between two options, the mix of the two that ignores the depth.
fn one_rate_db(quarter_bits: f64) -> f64 {
    let at = |q: u32| RateOption::trellis(q / 2, q - q / 2).expect("a rate of the family").rel_mse;
    let (low, share) = (quarter_bits.floor(), quarter_bits - quarter_bits.floor());
    let mse = if share == 0.0 { at(low as u32) } else { at(low as u32) * (1.0 - share) + at(low as u32 + 1) * share };
    -10.0 * mse.log10()
}

/// Mean bits of the bit streams over `experts` of every MoE block.
fn mean_bits(recipe: &Recipe, experts: std::ops::Range<usize>) -> f64 {
    let n = (MOE_BLOCKS.len() * experts.len()) as f64;
    recipe.option.iter().flat_map(|block| &block[experts.clone()]).map(|&o| recipe.ladder[o as usize].stream_bits().expect("trellis records")).sum::<f64>() / n
}

fn main() {
    let uniform = RouteModel::uniform();
    let zipf = RouteModel::zipf(1.0);
    println!("sparkplug-exl3 hybrid recipes: NemoChonk-Nano, c1, K = 2, 2.143 tokens per step");
    println!("[ROOFLINE] = streamed bytes ÷ bandwidth + launches (SPEC.md §4.1); [ESTIMATE] = the TP = 2 model of ADR-009 with its assumed link");

    println!("\n## 1. One rate for every routed expert\n");
    println!("| recipe | stored bpw | SQNR dB | MB of routed experts per step | MB per step | artifact GB | 1 Spark tok/s @225 [ROOFLINE] | @273 [ROOFLINE] | 2 Sparks TP = 2 tok/s @225 [ESTIMATE] | @273 [ESTIMATE] |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut options = vec![RateOption::w25()];
    options.extend(hybrid_ladder(6, 12).expect("rates of the family"));
    options.push(RateOption::mxfp4());
    for option in options {
        let recipe = Recipe::uniform(option.clone());
        let (practical, peak) = (recipe.simulate(&uniform, PRACTICAL_GB_S), recipe.simulate(&uniform, PEAK_GB_S));
        println!(
            "| {} | {:.4} | {:.2} | {:.1} | {:.1} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} |",
            option.name,
            option.stored_bpw(),
            option.sqnr_db(),
            practical.expert_mb,
            practical.step_mb(),
            recipe.artifact_bytes() as f64 / 1e9,
            practical.one_spark.tokens_per_second,
            peak.one_spark.tokens_per_second,
            practical.two_sparks.tokens_per_second,
            peak.two_sparks.tokens_per_second
        );
    }

    println!("\n## 2. Hybrid recipes by budget (floor 1.75 bits, block units, uniform routes, sensitivity 1 + 3·(1 − block/39))\n");
    println!("| bytes of | MB of routed experts per step | MoE blocks by rate | weighted SQNR dB | one rate at these bytes dB | gain dB | relaxation dB | artifact GB | 1 Spark tok/s @225 [ROOFLINE] | 2 Sparks tok/s @225 [ESTIMATE] |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let problem = RecipeProblem::new(hybrid_ladder(7, 16).expect("rates of the family"));
    for quarter_bits in [7.0, 7.25, 7.5, 7.75, 8.0, 8.5, 9.0] {
        let solved = problem.solve(expert_mb_at(quarter_bits)).expect("a budget above the floor");
        let sim = solved.recipe.simulate(&uniform, PRACTICAL_GB_S);
        println!(
            "| {:.4} bits | {:.1} | {} | {:.3} | {:.3} | {:+.3} | {:.3} | {:.2} | {:.1} | {:.1} |",
            quarter_bits / 4.0,
            solved.expert_mb,
            blocks_by_rate(&solved),
            solved.weighted_sqnr_db,
            one_rate_db(quarter_bits),
            solved.weighted_sqnr_db - one_rate_db(quarter_bits),
            solved.bound_sqnr_db,
            solved.artifact_bytes as f64 / 1e9,
            sim.one_spark.tokens_per_second,
            sim.two_sparks.tokens_per_second
        );
    }

    println!("\n## 3. What the spread of the sensitivities is worth (bytes of 2.0 bits, block units)\n");
    println!("| sensitivity | block 3 : block 37 | bound of the gain dB | floor 1.5: blocks by rate | weighted SQNR dB | gain dB | floor 1.75: blocks by rate | weighted SQNR dB | gain dB |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let sensitivities = [
        ("flat", Sensitivity::Flat),
        ("linear 4 : 1", Sensitivity::EARLY),
        ("linear 31 : 1", Sensitivity::EarlyBlocks { gain: 30.0, power: 1.0 }),
        ("geometric 10 : 1", Sensitivity::Geometric { ratio: 10.0 }),
        ("geometric 100 : 1", Sensitivity::Geometric { ratio: 100.0 }),
    ];
    for (name, sensitivity) in sensitivities {
        let mut row = format!("| {name} | {:.1} | {:.3} |", sensitivity.weight(3) / sensitivity.weight(37), sensitivity.ideal_gain_db());
        for floor in [6, 7] {
            let problem = RecipeProblem { sensitivity, ..RecipeProblem::new(hybrid_ladder(floor, 16).expect("rates of the family")) };
            let solved = problem.solve(expert_mb_at(8.0)).expect("a budget above the floor");
            row += &format!(" {} | {:.3} | {:+.3} |", blocks_by_rate(&solved), solved.weighted_sqnr_db, solved.weighted_sqnr_db - one_rate_db(8.0));
        }
        println!("{row}");
    }

    println!("\n## 4. The recipe by MoE block (floor 1.75 bits, sensitivity 1 + 3·(1 − block/39))\n");
    println!("| block | weight | bits at the bytes of 1.875 | bits at the bytes of 2.0 | stored bpw at 2.0 | MB per step at 2.0 |");
    println!("|---|---|---|---|---|---|");
    let (lean, full) = (problem.solve(expert_mb_at(7.5)).expect("above the floor"), problem.solve(expert_mb_at(8.0)).expect("above the floor"));
    for (b, &block) in MOE_BLOCKS.iter().enumerate() {
        let bits = |solved: &Solved| solved.recipe.ladder[solved.recipe.option[b][0] as usize].stream_bits().expect("trellis records");
        println!(
            "| {block} | {:.3} | {} | {} | {:.4} | {:.2} |",
            problem.sensitivity.weight(block),
            bits(&lean),
            bits(&full),
            full.recipe.block_bpw(b, &uniform),
            full.recipe.block_mb(b, &uniform)
        );
    }

    println!("\n## 5. Units and budgets (Zipf routes of exponent 1, floor 1.75 bits)\n");
    println!("| units | budget | usage exponent | MB of routed experts per step | artifact GB | weighted SQNR dB | bits of the 64 most routed | bits of the 64 rarest | 1 Spark tok/s @225 [ROOFLINE] | 2 Sparks tok/s @225 [ESTIMATE] |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let two_bits = artifact_bytes(RateOption::trellis(4, 4).expect("2.0 bits").record_bytes);
    let cases: [(Granularity, &str, Option<f64>, f64); 7] = [
        (Granularity::Block, "step, bytes of 1.80 bits", Some(7.2), 1.0),
        (Granularity::Expert, "step, bytes of 1.80 bits", Some(7.2), 1.0),
        (Granularity::Expert, "step, bytes of 1.80 bits", Some(7.2), 0.5),
        (Granularity::Expert, "step, bytes of 1.80 bits", Some(7.2), 0.0),
        (Granularity::Expert, "step, bytes of 2.0 bits", Some(8.0), 1.0),
        (Granularity::Expert, "artifact of 2.0 bits", None, 1.0),
        (Granularity::Expert, "artifact of 2.0 bits", None, 0.5),
    ];
    for (granularity, budget, step_quarter_bits, usage_exponent) in cases {
        let mut problem = RecipeProblem::new(hybrid_ladder(7, 16).expect("rates of the family"));
        (problem.granularity, problem.routes, problem.usage_exponent) = (granularity, zipf.clone(), usage_exponent);
        let solved = match step_quarter_bits {
            Some(q) => problem.solve(expert_mb_at(q)),
            None => problem.solve_artifact(two_bits),
        }
        .expect("a budget above the floor");
        let sim = solved.recipe.simulate(&zipf, PRACTICAL_GB_S);
        println!(
            "| {granularity:?} | {budget} | {usage_exponent} | {:.1} | {:.2} | {:.3} | {:.3} | {:.3} | {:.1} | {:.1} |",
            solved.expert_mb,
            solved.artifact_bytes as f64 / 1e9,
            solved.weighted_sqnr_db,
            mean_bits(&solved.recipe, 0..64),
            mean_bits(&solved.recipe, EXPERTS - 64..EXPERTS),
            sim.one_spark.tokens_per_second,
            sim.two_sparks.tokens_per_second
        );
    }

    println!("\n## 6. Sampled steps: every routed expert drawn independently (2,000 steps, hybrid at the bytes of 1.875 bits)\n");
    println!("| routes | expected MB | mean MB | p50 MB | p95 MB | max MB | 1 Spark tok/s at the mean [ROOFLINE] | at p95 [ROOFLINE] | 2 Sparks tok/s at p95 [ESTIMATE] |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for (name, routes) in [("uniform", &uniform), ("Zipf, exponent 1", &zipf)] {
        let sample = sample_steps(&lean.recipe, routes, 2_000, 7);
        let (mean, p95) = (simulate(sample.mean_mb, PRACTICAL_GB_S), simulate(sample.p95_mb, PRACTICAL_GB_S));
        println!(
            "| {name} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
            lean.recipe.expert_mb(routes),
            sample.mean_mb,
            sample.p50_mb,
            sample.p95_mb,
            sample.max_mb,
            mean.one_spark.tokens_per_second,
            p95.one_spark.tokens_per_second,
            p95.two_sparks.tokens_per_second
        );
    }

    let l: u32 = std::env::var("EXL3_RECIPE_L").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    println!("\n## 7. A ladder measured on a tensor: expert-like [64, 768], WHT64 input rotation, L = {l}\n");
    let (rows, cols) = (64, 768);
    let mut tensor = expert_like(2027, rows, cols, &ExpertLike::default());
    rotate_input(&mut tensor, cols);
    let measured = measured_ladder(&tensor, rows, cols, l, 6, 12).expect("a finite tensor");
    let table = hybrid_ladder(6, 12).expect("rates of the family");
    println!("| record | record bytes | SQNR of the table (Gaussian, L = 16) | SQNR measured |");
    println!("|---|---|---|---|");
    for (m, t) in measured.iter().zip(&table) {
        println!("| {} | {} | {:.2} | {:.2} |", m.name, m.record_bytes, t.sqnr_db(), m.sqnr_db());
    }
    let solved = RecipeProblem::new(measured[1..].to_vec()).solve(expert_mb_at(8.0)).expect("a budget above the floor");
    println!(
        "\nRecipe at the bytes of 2.0 bits on the measured ladder (floor 1.75): {}; weighted SQNR {:.3} dB, {:.3} dB for 2.0 bits everywhere.",
        blocks_by_rate(&solved),
        solved.weighted_sqnr_db,
        measured[2].sqnr_db()
    );
}

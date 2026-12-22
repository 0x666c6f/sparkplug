//! The figures of docs/V2_SPEC_TREE.md, table by table, as the document prints them. A number
//! there that was not measured on a machine is computed here; change the model and these fail.
use sparkplug_spec::census::{sibling_ms, Census, Verdict, RANKS};
use sparkplug_spec::projection::{chain_tokens_per_step, Drafter, Head, Link, ModelShape, StepModel, Window, LINK, NEMOCHONK};
use sparkplug_spec::replay::{next_token_hits, replay, synth, DraftPolicy, ReplayConfig};
use sparkplug_spec::tree::{DraftTree, RankBy, Sources, SpkTreeWindow, TreeBuilder, TreeShape};
use sparkplug_spec::{BatchConfig, BatchCosts, CoRouter, LookupConfig, StepCosts};

const M: StepModel = StepModel::REFERENCE;
const LOOKUP: Drafter = Drafter::None;
const MTP: Drafter = Drafter::Mtp { steps: 2 };

/// `x` as the document prints it.
fn fig(x: f64, decimals: usize) -> String {
    format!("{x:.decimals$}")
}

/// The per-draft acceptance at which a chain of `k` drafts commits `tokens` per step; `-` when
/// even a chain accepted whole does not.
fn acceptance_for(k: usize, tokens: f64) -> String {
    if tokens > k as f64 + 1.0 {
        return "-".into();
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if chain_tokens_per_step(&vec![mid; k]) < tokens {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    fig(hi, 2)
}

#[test]
fn section_2_1_the_step_of_a_lookup_chain() {
    // K, distinct routed experts per latent MoE, MB, ms, then at TP = 2 ms; and for 200 tok/s the
    // tokens per step and the per-draft acceptance that gives them, on one Spark and on two.
    let want = [
        ["0", "8.08", "2922.6", "14.19", "9.21", "2.84", "-", "1.84", "-"],
        ["1", "15.46", "3322.9", "15.97", "10.20", "3.19", "-", "2.04", "-"],
        ["2", "22.18", "3691.0", "17.61", "11.11", "3.52", "-", "2.22", "0.71"],
        ["3", "28.31", "4029.9", "19.12", "11.97", "3.82", "0.97", "2.39", "0.66"],
        ["4", "33.91", "4342.0", "20.50", "12.76", "4.10", "0.90", "2.55", "0.66"],
        ["5", "39.01", "4629.8", "21.78", "13.50", "4.36", "0.87", "2.70", "0.66"],
        ["6", "43.67", "4895.4", "22.96", "14.19", "4.59", "0.85", "2.84", "0.67"],
        ["7", "47.91", "5140.8", "24.05", "14.83", "4.81", "0.85", "2.97", "0.68"],
    ];
    for (k, want) in want.iter().enumerate() {
        let w = Window::chain(k);
        let c = M.cost(&w, LOOKUP, Head::Screen);
        let (ms, tp2) = (M.step_ms(&w, LOOKUP, Head::Screen), M.tp2_step_ms(&w, LOOKUP, Head::Screen, &LINK));
        assert_eq!(c.launches, 482.0, "no drafter kernel: the launches of the trunk step");
        let got = [
            k.to_string(),
            fig(M.distinct_experts(w.rows), 2),
            fig(c.total_mb(), 1),
            fig(ms, 2),
            fig(tp2, 2),
            fig(0.2 * ms, 2),
            acceptance_for(k, 0.2 * ms),
            fig(0.2 * tp2, 2),
            acceptance_for(k, 0.2 * tp2),
        ];
        assert_eq!(got, *want);
    }
    // The ninth row opens a second pass of the kernels as built.
    let nine = Window::chain(8);
    let c = M.cost(&nine, LOOKUP, Head::Screen);
    assert_eq!((fig(c.total_mb(), 1), c.launches, fig(M.step_ms(&nine, LOOKUP, Head::Screen), 2)), ("8353.1".into(), 964.0, "39.53".into()));
    // Without a lookup draft the step is the K = 0 step with the screened head: 70.5 tok/s.
    assert_eq!(fig(M.tok_s(&Window::chain(0), LOOKUP, Head::Screen, 1.0), 1), "70.5");
    // The parts of the table that opens section 2, in MB: the KV gathers of a row in one DSA
    // mixer, one indexer scan at the benchmark prompt, the rescore of a row, one MTP draft step.
    let s = &NEMOCHONK;
    let parts =
        [s.kv_gather_rows * s.kv_row_bytes / 1e6, M.context_tokens * s.index_key_bytes / 1e6, s.rescore_tiles * s.rescore_tile_bytes / 1e6, s.mtp_step_mb];
    assert_eq!(parts.map(|mb| fig(mb, 2)), ["1.08", "0.74", "1.14", "176.45"]);
    // At TP = 2 a row adds 971,264 B to the exchanges of a step.
    let one = Window::chain(0);
    let unmetered = Link { rail_gbit_s: f64::INFINITY, ..LINK };
    let payload_ms = M.tp2_step_ms(&one, LOOKUP, Head::Screen, &LINK) - M.tp2_step_ms(&one, LOOKUP, Head::Screen, &unmetered);
    assert_eq!((payload_ms * LINK.rail_gbit_s * 1e6 / 8.0).round(), 971_264.0);
}

#[test]
fn section_2_2_what_a_row_costs() {
    // Row n of a lookup chain: the routed experts it adds per latent MoE, its MB and its ms.
    let want = [
        ["2", "7.37", "400.2", "1.78"],
        ["3", "6.72", "368.1", "1.64"],
        ["4", "6.13", "338.9", "1.51"],
        ["5", "5.60", "312.2", "1.39"],
        ["6", "5.10", "287.8", "1.28"],
        ["7", "4.66", "265.6", "1.18"],
        ["8", "4.25", "245.3", "1.09"],
    ];
    for want in want {
        let rows: usize = want[0].parse().unwrap();
        let (a, b) = (M.cost(&Window::chain(rows - 2), LOOKUP, Head::Screen), M.cost(&Window::chain(rows - 1), LOOKUP, Head::Screen));
        let mb = b.total_mb() - a.total_mb();
        assert_eq!(
            [rows.to_string(), fig(M.distinct_experts(rows as f64) - M.distinct_experts(rows as f64 - 1.0), 2), fig(mb, 1), fig(mb / M.bandwidth_gb_s, 2)],
            want
        );
    }
    // The fourth row by part.
    let (three, four) = (M.cost(&Window::chain(2), LOOKUP, Head::Screen), M.cost(&Window::chain(3), LOOKUP, Head::Screen));
    let parts = [
        four.experts_mb - three.experts_mb,
        four.gdp_state_mb - three.gdp_state_mb,
        four.kv_gather_mb - three.kv_gather_mb,
        four.rescore_mb - three.rescore_mb,
    ];
    assert_eq!(parts.map(|p| fig(p, 1)), ["303.9", "25.2", "8.7", "1.1"]);
    assert_eq!(fig(parts.iter().sum::<f64>(), 1), "338.9");
    assert_eq!((four.trunk_mb, four.head_mb, four.launches), (three.trunk_mb, three.head_mb, three.launches));
    // The bar: at the published operating point a token costs 9.01 ms, so the row pays above a
    // path probability of 0.17; a token is worth 40.9 new routed experts per latent MoE.
    let per_token = 19.31 / 2.143;
    assert_eq!(
        (fig(per_token, 2), fig(parts.iter().sum::<f64>() / M.bandwidth_gb_s / per_token, 2), fig(M.experts_per_token(19.31, 2.143), 1)),
        ("9.01".into(), "0.17".into(), "40.9".into())
    );
    // A row whose parent is not the row before it reloads one GDP state.
    let tree = DraftTree::from_parents(0, &[1, 2, 3], &[0, 0, 2]).unwrap();
    let jump = M.step_mb(&Window::of(&tree), LOOKUP, Head::Screen) - four.total_mb();
    assert_eq!((fig(jump, 1), fig(jump / M.bandwidth_gb_s, 2)), ("25.2".into(), "0.11".into()));
    // The same row in a model without routed experts (NemoChonk with its latent MoEs taken out).
    let dense = StepModel { shape: ModelShape { moe_blocks: 0.0, ..NEMOCHONK }, ..M };
    let row = dense.step_mb(&Window::chain(3), LOOKUP, Head::Screen) - dense.step_mb(&Window::chain(2), LOOKUP, Head::Screen);
    assert_eq!((fig(row, 1), fig(row / M.bandwidth_gb_s, 2), fig(row / M.bandwidth_gb_s / per_token, 3)), ("35.0".into(), "0.16".into(), "0.017".into()));
}

#[test]
fn section_2_3_the_economic_k() {
    // Per-draft acceptance, then the K that maximises tok/s with its tokens per step, its step
    // and its tok/s; then the same at TP = 2.
    let want = [
        ["0.50", "2", "1.75", "17.61", "99.4", "2", "157.4"],
        ["0.60", "3", "2.18", "19.12", "113.8", "3", "181.8"],
        ["0.70", "4", "2.77", "20.50", "135.3", "5", "217.9"],
        ["0.80", "7", "4.16", "24.05", "173.0", "7", "280.6"],
        ["0.90", "7", "5.70", "24.05", "236.8", "7", "384.1"],
        ["0.95", "7", "6.73", "24.05", "279.9", "7", "453.9"],
    ];
    for want in want {
        let a: f64 = want[0].parse().unwrap();
        let path: Vec<f32> = (1..=12).map(|k| a.powi(k) as f32).collect();
        let (k, rate) = M.best_prefix(&path, LOOKUP, Head::Screen);
        let tp2 = (0..=7usize)
            .map(|k| (k, chain_tokens_per_step(&vec![a; k]) * 1e3 / M.tp2_step_ms(&Window::chain(k), LOOKUP, Head::Screen, &LINK)))
            .fold((0, 0.0), |best, x| if x.1 > best.1 { x } else { best });
        let got = [
            fig(a, 2),
            k.to_string(),
            fig(chain_tokens_per_step(&vec![a; k]), 2),
            fig(M.step_ms(&Window::chain(k), LOOKUP, Head::Screen), 2),
            fig(rate, 1),
            tp2.0.to_string(),
            fig(tp2.1, 1),
        ];
        assert_eq!(got, want);
    }
    // Rows that cost no routed experts, in kernels that take 16 rows per launch: K grows to what
    // the mission calls the dense range. With routed experts the same kernels move K only where
    // nearly every draft is accepted.
    let dense = StepModel { shape: ModelShape { moe_blocks: 0.0, ..NEMOCHONK }, rows_per_launch: 16.0, ..M };
    let wide = StepModel { rows_per_launch: 16.0, ..M };
    let best = |m: &StepModel, a: f64| m.best_prefix(&(1..=15).map(|k| a.powi(k) as f32).collect::<Vec<_>>(), LOOKUP, Head::Screen);
    assert_eq!([0.5, 0.6, 0.7, 0.8].map(|a| best(&dense, a).0), [5, 6, 9, 13]);
    assert_eq!([0.5, 0.6, 0.7, 0.8].map(|a| best(&wide, a).0), [2, 3, 4, 7]);
    assert_eq!((best(&wide, 0.9).0, fig(best(&wide, 0.9).1, 1)), (15, "268.4".into()));
}

#[test]
fn section_2_4_windows_that_keep_the_mtp_drafter() {
    // Rows, MB, ms, ms at TP = 2, with the two draft steps of version 1 in the step.
    let want = [["3", "4049.7", "19.31", "12.18"], ["4", "4388.6", "20.82", "13.03"], ["6", "4988.5", "23.49", "14.56"], ["8", "5499.5", "25.76", "15.90"]];
    for want in want {
        let rows: usize = want[0].parse().unwrap();
        let w = Window::chain(rows - 1);
        let c = M.cost(&w, MTP, Head::Screen);
        assert_eq!(c.launches, 526.0);
        assert_eq!(
            [rows.to_string(), fig(c.total_mb(), 1), fig(M.step_ms(&w, MTP, Head::Screen), 2), fig(M.tp2_step_ms(&w, MTP, Head::Screen, &LINK), 2)],
            want
        );
    }
    // The drafter itself, in a 3-row step.
    let three = Window::chain(2);
    assert_eq!(fig(M.step_ms(&three, MTP, Head::Screen) - M.step_ms(&three, LOOKUP, Head::Screen), 2), "1.70");
}

#[test]
fn section_2_6_the_step_as_measured() {
    // Streams, K, and ms of the step on main: ITL p50, ADR-003 there but for the steps of a lone stream
    // (617613d, b809f2a, and f24d4d4 from K = 3 on), 2 streams at K = 0 (one pass), and the middle of 28.0 to 28.5 for
    // 8. Then its rows, the step model, the line and the batch fit, the last two with how far they are off in percent.
    let want = [
        (1, 0, 14.91, ["1", "14.19", "14.66", "-1.7", "13.28", "-10.9"]),
        (1, 2, 18.45, ["3", "19.31", "18.49", "+0.2", "18.46", "+0.1"]),
        (1, 3, 20.89, ["4", "21.67", "20.40", "-2.3", "21.05", "+0.8"]),
        (1, 4, 23.21, ["5", "23.91", "22.32", "-3.9", "23.65", "+1.9"]),
        (1, 5, 26.66, ["6", "26.04", "24.23", "-9.1", "26.24", "-1.6"]),
        (1, 7, 29.87, ["8", "30.02", "28.05", "-6.1", "31.42", "+5.2"]),
        (2, 0, 16.17, ["2", "16.11", "16.58", "+2.5", "17.26", "+6.7"]),
        (2, 1, 22.4, ["4", "20.25", "20.40", "-8.9", "21.73", "-3.0"]),
        (2, 2, 25.5, ["6", "23.92", "24.23", "-5.0", "26.21", "+2.8"]),
        (3, 1, 26.2, ["6", "23.19", "24.23", "-7.5", "25.48", "-2.7"]),
        (3, 2, 30.8, ["9", "27.59", "29.97", "-2.7", "31.83", "+3.3"]),
        (4, 1, 28.9, ["8", "25.71", "28.05", "-2.9", "29.22", "+1.1"]),
        (4, 2, 36.2, ["12", "30.57", "35.71", "-1.4", "37.43", "+3.4"]),
        (5, 1, 33.3, ["10", "27.90", "31.88", "-4.3", "32.94", "-1.1"]),
        (5, 2, 44.5, ["15", "33.01", "41.45", "-6.9", "43.00", "-3.4"]),
        (6, 1, 37.4, ["12", "29.80", "35.71", "-4.5", "36.66", "-2.0"]),
        (6, 2, 49.7, ["18", "35.03", "47.18", "-5.1", "48.55", "-2.3"]),
        (8, 0, 28.25, ["8", "25.02", "28.05", "-0.7", "28.53", "+1.0"]),
        (8, 1, 44.2, ["16", "32.94", "43.36", "-1.9", "44.06", "-0.3"]),
        (8, 2, 59.1, ["24", "38.22", "58.66", "-0.7", "59.60", "+0.8"]),
    ];
    let (model, line, fit) = (BatchCosts::of(&M, Head::Screen), StepCosts::measured(), BatchCosts::device());
    let row_ms = line.window_ms[1] - line.window_ms[0];
    let mut worst = [0.0f64; 5];
    let mut wrong = vec![];
    for (streams, k, ms, want) in want {
        let (rows, mtp) = (streams * (1 + k), Some(k).filter(|&k| k > 0));
        let on_line = line.window_ms[0] + (rows - 1) as f64 * row_ms;
        let off = |x: f64| 100.0 * (x / ms - 1.0);
        let (modelled, fitted) = (model.program_ms(rows, streams, mtp), fit.program_ms(rows, streams, mtp));
        let got = [rows.to_string(), fig(modelled, 2), fig(on_line, 2), format!("{:+.1}", off(on_line)), fig(fitted, 2), format!("{:+.1}", off(fitted))];
        if got != want {
            wrong.push(format!("{streams} streams at K = {k}: {got:?}"));
        }
        let at = if [1, 4, 8].contains(&streams) && k <= 2 { 0 } else { 1 };
        worst[at] = worst[at].max(off(on_line).abs());
        if ![(1, 0), (2, 0), (1, 7)].contains(&(streams, k)) {
            worst[2] = worst[2].max(off(fitted).abs());
        }
        let at = if streams == 1 { 3 } else { 4 };
        worst[at] = worst[at].max(off(modelled).abs());
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // The line at the numbers of streams it was fitted to with up to two drafts each, and elsewhere; the batch fit
    // but for the two smallest steps without drafts and a lone stream's 8 rows; the step model for a stream alone, and
    // for several.
    assert_eq!(worst.map(|w| fig(w, 1)), ["2.9", "9.1", "3.4", "4.8", "35.3"]);
    // Main's sweep at 617613d, a prompt of its own for every stream: how far off the batch fit and the line are.
    let sweep = [(1, 2, 19.18), (4, 1, 29.25), (8, 1, 45.55)].map(|(streams, k, ms)| {
        let rows = streams * (1 + k);
        [fit.program_ms(rows, streams, Some(k)), line.window_ms[0] + (rows - 1) as f64 * row_ms].map(|x| format!("{:+.1}", 100.0 * (x / ms - 1.0)))
    });
    assert_eq!(sweep, [["-3.7", "-3.6"], ["-0.1", "-4.1"], ["-3.3", "-4.8"]]);
    // One stream's window of 7 lookup drafts, which nobody has timed: the step model and the batch fit without a
    // pass of the MTP block and with one, and the line.
    let of_model = StepCosts::of(&M, Head::Screen);
    let eight = [of_model.window_ms[7], of_model.window_ms[7] + of_model.track_ms, fit.alone().window_ms[7], fit.program_ms(8, 1, Some(0)), line.window_ms[7]];
    assert_eq!(eight.map(|ms| fig(ms, 2)), ["24.05", "24.90", "25.46", "26.31", "28.05"]);
    // From the 3 rows of one stream to the 24 of eight, at K = 2, by the row: with everything in it, and
    // without. What else there is: an entry, and an MTP draft for one stream and for eight.
    let climb = (fit.program_ms(24, 8, Some(2)) - fit.program_ms(3, 1, Some(2))) / 21.0;
    let row = fit.rows_ms[2] - fit.rows_ms[1];
    assert_eq!([climb, row, climb - row, row_ms].map(|ms| fig(ms, 2)), ["1.96", "1.74", "0.22", "1.91"]);
    assert_eq!([fit.entry_ms, fit.draft_ms[1], fit.draft_ms[8]].map(|ms| fig(ms, 2)), ["0.14", "0.85", "1.62"]);
    // Main's run of longer windows (f24d4d4): a row and its MTP draft, from 3 rows to 8. If a draft costs what the
    // step model has for it: a row by itself, and the step of 8 rows without its drafts, then with the KV rows of the
    // MTP block.
    let (short, long) = (18.15, 29.87);
    let climb = (long - short) / 5.0;
    assert_eq!([climb, climb - line.behind_ms].map(|ms| fig(ms, 2)), ["2.34", "1.49"]);
    assert_eq!([long - 7.0 * line.behind_ms, long - 6.0 * line.behind_ms].map(|ms| fig(ms, 1)), ["23.9", "24.8"]);
    // The same from a lone stream over eight prompts, without drafts and with two (617613d).
    let (none, two) = (14.91, 19.06);
    let row = (two - none) / 2.0 - line.behind_ms;
    assert_eq!([(two - none) / 2.0, row].map(|ms| fig(ms, 2)), ["2.07", "1.22"]);
    assert_eq!([none + 7.0 * row, none + 7.0 * row + line.behind_ms].map(|ms| fig(ms, 1)), ["23.5", "24.3"]);
    assert_eq!([line.window_ms[0] / none, line.window_ms[2] / two].map(|x| format!("{:+.1}", 100.0 * (x - 1.0))), ["-1.7", "-3.0"]);
    // Where the step model falls short: of the 16 rows of eight streams, the experts and all the rest. Main's
    // profile charges the expert kernels 12.67 ms of 42.5 (110b3c2).
    let (rows, experts) = (BatchCosts::of(&M, Head::Screen).program_ms(16, 8, Some(1)), M.distinct_experts(16.0) * BatchCosts::of(&M, Head::Screen).expert_ms);
    assert_eq!([experts, rows - experts, 42.5 - 12.67].map(|ms| fig(ms, 1)), ["15.6", "17.3", "29.8"]);
    // The MTP drafter charged twice.
    let twice = line.window_ms[2] + 2.0 * line.behind_ms;
    assert_eq!([fig(twice, 2), fig(100.0 * (1.0 - line.window_ms[2] / twice), 0)], ["20.19", "8"]);
    // The acceptance that makes 200 tok/s with 6 and with 7 drafts.
    assert_eq!([6, 7].map(|k| acceptance_for(k, 0.2 * line.window_ms[k])), ["0.90", "0.90"]);
    // What a row costs next to the tokens of the step as measured: the acceptance a draft needs for its
    // row, at the tokens per second of one, four and eight streams with two MTP drafts (1, 4: b809f2a and
    // ADR-003, 8: ADR-003).
    assert_eq!([114.8, 229.3, 283.5].map(|tok_s| fig(row_ms * tok_s / 1e3, 2)), ["0.22", "0.44", "0.54"]);
}

/// The candidates of a two-step drafter: the three best tokens after row 0 and after its best draft.
fn two_step_candidates(b: &mut TreeBuilder, rank_accept: &[f32; 3]) {
    b.begin(0);
    let mut spine = b.root();
    for depth in 0..2u32 {
        let mut best = None;
        for (rank, &conf) in rank_accept.iter().enumerate() {
            let node = b.add_child(spine, 10 * depth + rank as u32 + 1, conf, Sources::MTP);
            if rank == 0 {
                best = node;
            }
        }
        spine = best.expect("the builder has room");
    }
}

#[test]
fn section_4_3_three_ways_to_spend_rows() {
    // Acceptance of the drafter's first, second and third candidate; then rows, jumps, tokens per
    // step, ms and tok/s of the chain of version 1, of a fixed comb and of the economic prefix.
    let want = [
        ([0.68f32, 0.12, 0.05], [["3", "0", "2.14", "19.31", "110.9"], ["5", "2", "2.34", "22.43", "104.5"], ["3", "0", "2.14", "19.31", "110.9"]]),
        ([0.5, 0.25, 0.1], [["3", "0", "1.75", "19.31", "90.6"], ["5", "2", "2.12", "22.43", "94.7"], ["4", "1", "2.00", "20.93", "95.5"]]),
        ([0.4, 0.3, 0.15], [["3", "0", "1.56", "19.31", "80.8"], ["5", "2", "1.98", "22.43", "88.3"], ["5", "2", "2.01", "22.43", "89.6"]]),
    ];
    let mut b = TreeBuilder::new(16);
    let mut tree = DraftTree::new(0);
    let comb = TreeShape::comb(2, 2).unwrap();
    let rate = |tree: &DraftTree| (1.0 + tree.expected_accepted() as f64) * 1e3 / M.step_ms(&Window::of(tree), MTP, Head::Screen);
    let line = |tree: &DraftTree| {
        let ms = M.step_ms(&Window::of(tree), MTP, Head::Screen);
        let tokens = 1.0 + tree.expected_accepted() as f64;
        [tree.rows().to_string(), tree.jumps().to_string(), fig(tokens, 2), fig(ms, 2), fig(rate(tree), 1)]
    };
    // What the comb and the economic prefix gain over the chain, in tok/s.
    let mut gains = vec![];
    for (rank_accept, want) in want {
        two_step_candidates(&mut b, &rank_accept);
        b.build_chain(2, &mut tree);
        assert_eq!(line(&tree), want[0], "{rank_accept:?}, chain");
        let chain = rate(&tree);
        two_step_candidates(&mut b, &rank_accept);
        b.build_static(&comb, RankBy::Confidence, &mut tree);
        assert_eq!(line(&tree), want[1], "{rank_accept:?}, comb");
        gains.push(fig(rate(&tree) - chain, 1));
        // The ranked drafts that pay for their rows.
        two_step_candidates(&mut b, &rank_accept);
        b.rank(63, 0.0);
        let k = M.best_ranked_prefix(&b, MTP, Head::Screen).0;
        b.build(k, &mut tree);
        assert_eq!(line(&tree), want[2], "{rank_accept:?}, economic prefix");
        gains.push(fig(rate(&tree) - chain, 1));
    }
    assert_eq!(gains, ["-6.4", "0.0", "4.1", "4.9", "7.5", "8.8"]);
    // What the shapes expect to accept, whatever a row costs (K = 4 and K = 8).
    for (rank_accept, want) in [
        ([0.68f32, 0.12, 0.05], ["1.67", "1.34", "1.67", "2.03", "1.97", "2.12"]),
        ([0.5, 0.25, 0.1], ["0.94", "1.12", "1.12", "1.00", "1.41", "1.54"]),
        ([0.4, 0.3, 0.15], ["0.65", "0.98", "1.01", "0.67", "1.14", "1.40"]),
    ] {
        let mut got = vec![];
        for k in [4usize, 8] {
            for shape in [TreeShape::chain(k).unwrap(), TreeShape::comb(k / 2, 2).unwrap(), TreeShape::optimal(k, &rank_accept).unwrap()] {
                got.push(fig(shape.expected_accepted(&rank_accept) as f64, 2));
            }
        }
        assert_eq!(got, want, "{rank_accept:?}");
    }
}

#[test]
fn section_7_what_the_seam_costs() {
    // A state ring entry is the GDP state of all 32 mixers, recurrent state and conv window
    // (ARCHITECTURE.md §6); the ring holds rows + 1 entries: 3, 8 and 16 rows.
    const ENTRY: u64 = 32 * (786_432 + 101_376);
    assert_eq!([4, 9, 17].map(|entries| entries * ENTRY), [113_639_424, 255_688_704, 482_967_552]);
    assert_eq!([4, 9, 17].map(|entries| fig((entries * ENTRY) as f64 / 1e6, 1)), ["113.6", "255.7", "483.0"]);
    // What windows of 4 and of 8 rows take more than version 1's four entries, a slot; and eight slots of the latter.
    assert_eq!([1, 5, 8 * 5].map(|entries| fig((entries * ENTRY) as f64 / 1e6, 1)), ["28.4", "142.0", "1136.4"]);
    // The step model streams the recurrent part of it per read and per write.
    assert_eq!(fig(NEMOCHONK.gdp_state_mb, 1), fig(32.0 * 786_432.0 / 1e6, 1));
    // The conv windows a jump reloads with the state: 32 × 101,376 B, which the step model leaves out.
    assert_eq!(fig(32.0 * 101_376.0 / 1e6, 1), "3.2");
    // A KV move copies the 660 B of a position in 8 DSA mixers and the MTP block.
    assert_eq!(9 * (NEMOCHONK.kv_row_bytes as u64 + NEMOCHONK.index_key_bytes as u64), 5_940);
    // The Groups record of 8, 16 and 64 rows, and the window record.
    let mut c = CoRouter::new(512, 10, 64, 16).unwrap();
    let ids: Vec<i32> = (0..640).map(|i| i % 10).collect();
    let bytes = [8usize, 16, 64].map(|rows| {
        c.set_routes(&ids[..rows * 10], &vec![0.316; rows * 10], rows).unwrap();
        c.groups_bytes()
    });
    assert_eq!(bytes, [201_708, 202_708, 208_708]);
    assert_eq!(std::mem::size_of::<SpkTreeWindow>(), 1_152);
    // The host's turn against the shortest step of §2.1 (K = 0 at TP = 2), in percent: 0.42 µs of
    // CPU measured (§9), 3.64 µs with the verification, each with one write of the control block
    // through `spk_rt_copy` (about 4 µs as built, ARCHITECTURE.md §5.2).
    let shortest = M.tp2_step_ms(&Window::chain(0), LOOKUP, Head::Screen, &LINK);
    assert_eq!(fig(shortest, 2), "9.21");
    assert_eq!([0.42e-3 + 4e-3, 3.64e-3 + 4e-3].map(|ms| fig(100.0 * ms / shortest, 2)), ["0.05", "0.08"]);
}

#[test]
fn section_7_6_what_a_program_costs() {
    let models = [BatchCosts::of(&M, Head::Screen), BatchCosts::device()];
    // Streams, drafts per window, MTP drafts made behind it; its rows, and its ms under both.
    let want = [
        (1, 2, Some(2), 3, ["19.31", "18.46"]),
        (1, 7, Some(0), 8, ["24.90", "26.31"]),
        (3, 7, Some(0), 24, ["35.42", "56.80"]),
        (4, 2, Some(2), 12, ["30.57", "37.43"]),
        (4, 3, Some(0), 16, ["32.01", "43.14"]),
        (8, 0, None, 8, ["25.02", "28.53"]),
        (8, 1, Some(1), 16, ["32.94", "44.06"]),
        (8, 2, Some(2), 24, ["38.22", "59.60"]),
    ];
    let c = BatchConfig::new(16);
    for (streams, k, mtp, rows, ms) in want {
        assert_eq!(streams * (1 + k), rows);
        assert!(streams <= c.entries(k), "{streams} windows of {k} drafts in one program");
        assert_eq!(models.map(|m| fig(m.program_ms(rows, streams, mtp), 2)), ms, "{streams} streams, {k} drafts");
    }
    // What a row adds: to a program of one, of 11, and of 23. The 25th opens another pass.
    let row = |m: &BatchCosts, r: usize| fig(m.rows_ms[r] - m.rows_ms[r - 1], 2);
    assert_eq!([2, 12, 24, 25].map(|r| row(&models[0], r)), ["1.78", "0.80", "0.37", "21.93"]);
    assert_eq!([2, 12, 24, 25].map(|r| row(&models[1], r)), ["1.74", "1.74", "1.74", "13.14"]);
    // The entries a program of 24 rows holds, and with that the shapes of uniform programs.
    let entries: Vec<usize> = (0..8).map(|k| c.entries(k)).collect();
    assert_eq!(entries, [8, 8, 8, 6, 4, 4, 3, 3]);
    assert_eq!((entries.iter().sum::<usize>(), entries[..4].iter().sum::<usize>()), (44, 30));
}

#[test]
fn section_7_7_what_a_row_has_to_bring_in() {
    let fits = [BatchCosts::device(), BatchCosts::measured()];
    let both = |f: &dyn Fn(&BatchCosts) -> String| fits.map(|c| f(&c)).join(" / ");
    // What the baseline's MTP drafter had at T = 0, by path. What a ms is worth goes by it.
    let mtp = |c: &BatchCosts, streams: usize| c.mtp_cycle(streams, 2, |k| streams as f64 * [0.676, 0.676 * 0.596][k - 1]);
    // Streams; the drafts that drafter does best with alone, the tokens per second of all streams then,
    // and how often a draft has to be accepted for its row to pay. Under both fits.
    let want = [
        (1, ["2 / 2", "112.6 / 112.4", "0.20 / 0.22"]),
        (2, ["2 / 2", "158.6 / 171.6", "0.28 / 0.33"]),
        (3, ["1 / 2", "197.3 / 208.1", "0.34 / 0.40"]),
        (4, ["1 / 1", "229.4 / 239.0", "0.40 / 0.46"]),
        (6, ["1 / 1", "274.3 / 281.6", "0.48 / 0.54"]),
        (8, ["1 / 1", "304.3 / 309.2", "0.53 / 0.59"]),
    ];
    for (streams, want) in want {
        let got = [
            both(&|c| mtp(c, streams).0.to_string()),
            both(&|c| fig(1e3 * mtp(c, streams).1, 1)),
            both(&|c| fig(c.row_price(streams, 2, mtp(c, streams).1), 2)),
        ];
        assert_eq!(got, want, "{streams} streams");
    }
    // The drafts that pay when every stream copies, and each copy goes on with this probability a token:
    // 1, 2, 3, 4, 6 and 8 streams to a program of 24 rows.
    let want = [
        (0.6, ["3 / 3", "2 / 2", "2 / 1", "1 / 1", "1 / 1", "1 / 1"]),
        (0.7, ["4 / 4", "3 / 3", "2 / 2", "2 / 2", "2 / 1", "1 / 1"]),
        (0.8, ["7 / 6", "5 / 4", "4 / 4", "4 / 3", "3 / 2", "2 / 2"]),
        (0.9, ["7 / 7", "7 / 7", "7 / 7", "5 / 5", "3 / 3", "2 / 2"]),
        (1.0f64, ["7 / 7", "7 / 7", "7 / 7", "5 / 5", "3 / 3", "2 / 2"]),
    ];
    for (goes_on, want) in want {
        let depth = |c: &BatchCosts, streams: usize| {
            let most = 7.min(24 / streams - 1);
            c.depth(streams, most, mtp(c, streams).1, |k| streams as f64 * goes_on.powi(k as i32))
        };
        assert_eq!([1, 2, 3, 4, 6, 8].map(|streams| both(&|c| depth(c, streams).to_string())), want, "{goes_on}");
    }
}

#[test]
fn section_7_8_what_a_tree_has_to_show() {
    // What a run of the baseline had at T = 0: the first and the second draft of the MTP drafter, each
    // behind right ones (V2_LOOKUP_ACCEPTANCE.md §4.5).
    let right = [0.676, 0.596];
    let fits = [BatchCosts::device(), BatchCosts::measured()];
    let both = |f: &dyn Fn(&BatchCosts) -> String| fits.map(|c| f(&c)).join(" / ");
    let chain = |right: &[f64], drafts, streams, costs: &BatchCosts| {
        let mut given = [[0.0; RANKS]; 7];
        right.iter().zip(&mut given).for_each(|(r, g)| g[0] = *r);
        Verdict::chain(&given, drafts, streams, costs)
    };
    // Streams, and the share of a sibling's experts that the rest of its program reads: ms of its row, the
    // path probability that pays for it, and the share of wrong first drafts that the second candidate has
    // to make up for, to break even and for 3 % more tokens per second. At the batch fit, and at the line.
    let want = [
        ("1", 0.0, ["2.20 / 2.25", "0.25 / 0.25", "76 / 78", "96 / 98"]),
        ("1", 0.5, ["1.35 / 1.70", "0.15 / 0.19", "47 / 59", "63 / 76"]),
        ("1", 0.8, ["0.85 / 1.37", "0.10 / 0.15", "29 / 48", "43 / 64"]),
        ("1", 1.0, ["0.51 / 1.15", "0.06 / 0.13", "18 / 40", "30 / 55"]),
        ("2", 0.8, ["1.12 / 1.55", "0.18 / 0.27", "55 / 82", "72 / -"]),
        ("2", 1.0, ["0.78 / 1.33", "0.12 / 0.23", "38 / 70", "53 / 89"]),
        ("3", 1.0, ["1.00 / 1.47", "0.20 / 0.31", "61 / 95", "78 / -"]),
        ("4", 1.0, ["1.17 / 1.58", "0.27 / 0.38", "83 / -", "- / -"]),
        ("8", 1.0, ["1.58 / 1.85", "0.48 / 0.57", "- / -", "- / -"]),
    ];
    let mut wrong = vec![];
    for (streams, shared, want) in want {
        let n = streams.parse().unwrap();
        let best =
            |c: &BatchCosts| Verdict::of(&std::array::from_fn(|p| std::array::from_fn(|r| if r == 0 && p < 2 { right[p] } else { 0.0 })), shared, n, c).chain;
        let caught = |c: &BatchCosts, gain| Verdict::least_caught(&right, shared, n, c, gain).map_or("-".into(), |c| fig(c * 100.0, 0));
        let got = [
            both(&|c| fig(sibling_ms(shared, n, c), 2)),
            both(&|c| fig(sibling_ms(shared, n, c) * best(c).rate(), 2)),
            both(&|c| caught(c, 0.0)),
            both(&|c| caught(c, Verdict::GO)),
        ];
        if got != want {
            wrong.push(format!("{streams} streams, {shared} shared: {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // As shares of all windows. GO, at the dearer end: with half of its experts shared, and with four fifths.
    // NO-GO, at the cheaper end with all of them shared: one stream, two and three.
    let of_all = |shared, streams, c: &BatchCosts| fig(Verdict::least_caught(&right, shared, streams, c, Verdict::GO).unwrap() * (1.0 - right[0]), 2);
    assert_eq!([0.5, 0.8].map(|shared| of_all(shared, 1, &fits[1])), ["0.25", "0.21"]);
    assert_eq!([1, 2, 3].map(|streams| of_all(1.0, streams, &fits[0])), ["0.10", "0.17", "0.25"]);
    // The same bars at the prices a lone stream's own steps say (§2.6), with the cheaper expert.
    let own = BatchCosts { expert_ms: fits[1].expert_ms, ..BatchCosts::line(14.91 - 1.22 - fits[0].entry_ms, 1.22) };
    assert_eq!(fig(own.program_ms(3, 1, Some(2)), 2), "19.05");
    assert_eq!([1.0, 0.8, 0.5].map(|shared| of_all(shared, 1, &own)), ["0.09", "0.12", "0.16"]);
    assert_eq!(fig(100.0 * Verdict::least_caught(&right, 1.0, 1, &own, Verdict::GO).unwrap(), 0), "28");
    // And at those of main's longer windows.
    let longer = BatchCosts { expert_ms: fits[1].expert_ms, ..BatchCosts::line(18.15 - 2.0 * fits[0].draft_ms[1] - fits[0].entry_ms - 3.0 * 1.49, 1.49) };
    assert_eq!(fig(longer.program_ms(3, 1, Some(2)), 2), "18.15");
    assert_eq!([1.0, 0.8, 0.5].map(|shared| of_all(shared, 1, &longer)), ["0.13", "0.16", "0.20"]);
    // What the third row of a window is expected to add of experts, and a jump.
    assert_eq!([fig(M.distinct_experts(3.0) - M.distinct_experts(2.0), 2), fig(fits[0].alone().jump_ms, 2)], ["6.72", "0.11"]);
    // An expert: by K06, by whole steps, by the step model. The second is what main's steps at 617613d are
    // shorter where four and eight streams with a draft each are at two places of one text, not in a text
    // each: the experts a block reads fewer, the ms, and those of an expert.
    assert_eq!([fits[0].expert_ms, fits[1].expert_ms, BatchCosts::of(&M, Head::Screen).expert_ms].map(|ms| fig(ms, 2)), ["0.20", "0.13", "0.22"]);
    let shorter = [(8.0, 29.25, 25.48), (16.0, 45.55, 40.02)].map(|(rows, apart, one)| {
        let fewer = M.distinct_experts(rows) - M.distinct_experts(4.0);
        [fig(fewer, 1), fig(apart - one, 2), fig((apart - one) / fewer, 2)]
    });
    assert_eq!(shorter, [["19.6", "3.77", "0.19"], ["42.6", "5.53", "0.13"]]);
    // The experts of three rows, drawn at random, for as many routes as the baseline had at T = 0 and 0.6.
    let gauges = [(8.614, 19.92), (8.468, 18.76)].map(|(routes, distinct)| {
        let mut c = Census::default();
        c.routed(&format!("vllm:moe_active_k {routes}\nvllm:moe_distinct_experts_per_step {distinct}\n"), 3);
        let expected = c.expected_distinct(3).unwrap();
        [fig(expected, 2), format!("{:+.1}", 100.0 * (distinct / expected - 1.0))]
    });
    assert_eq!(gauges, [["22.53", "-11.6"], ["22.20", "-15.5"]]);
    // A third MTP draft that is right as often as the baseline's was, against two.
    let third = |c: &BatchCosts| format!("{:+.1}", 100.0 * (chain(&[0.615, 0.554, 0.583], 3, 1, c).rate() / chain(&[0.615, 0.554], 2, 1, c).rate() - 1.0));
    assert_eq!(both(&third), "-3.4 / -0.2");
    let third = |c: &BatchCosts| format!("{:+.1}", 100.0 * (chain(&[0.676, 0.596, 0.583], 3, 1, c).rate() / chain(&right, 2, 1, c).rate() - 1.0));
    assert_eq!(both(&third), "-2.4 / +0.9");
    // What main timed: tok/s of a lone stream with 3, 4, 5 and 7 drafts against two (f24d4d4).
    assert_eq!([114.8, 111.8, 98.7, 89.5].map(|tok_s| format!("{:+.1}", 100.0 * (tok_s / 116.6 - 1.0))), ["-1.5", "-4.1", "-15.4", "-23.2"]);
}

#[test]
fn section_8_replays_of_the_synthetic_sequences() {
    // One MTP draft step, on one Spark and on two: the bound on what a step with lookup drafts
    // spends on the KV rows of the MTP block.
    let one = ReplayConfig::new(1);
    let two = ReplayConfig { link: Some(LINK), ..one };
    assert_eq!([fig(one.draft_step_ms(), 2), fig(two.draft_step_ms(), 2)], ["0.85", "0.53"]);
    // Steps, mean_a, acceptance rate, share of the steps with a lookup draft, rows per step, tok/s
    // with the lookup drafter alone, tok/s with the MTP drafter of version 1 on the rest: with
    // that upkeep in every step that has lookup drafts, and without it.
    let cases = [
        ("quoted text", synth::quoting(1, 2_000, 40, 48, 0.0), DraftPolicy::Fixed, ["422", "4.86", "0.940", "0.588", "5.11", "243.4", "262.8", "270.1"]),
        (
            "quoted text, one token in ten changed",
            synth::quoting(1, 2_000, 40, 48, 0.1),
            DraftPolicy::Fixed,
            ["826", "2.49", "0.590", "0.361", "3.52", "140.2", "166.0", "169.4"],
        ),
        ("records", synth::records(2, 60, 8), DraftPolicy::Fixed, ["1733", "2.48", "0.498", "0.426", "3.98", "135.0", "155.2", "158.8"]),
        ("records", synth::records(2, 60, 8), DraftPolicy::Economic, ["1739", "2.47", "0.535", "0.428", "3.76", "136.4", "156.9", "160.7"]),
        ("code", synth::code(3, 600), DraftPolicy::Fixed, ["2208", "2.01", "0.170", "0.851", "6.95", "89.2", "89.1", "92.1"]),
        ("code", synth::code(3, 600), DraftPolicy::Economic, ["2382", "1.87", "0.393", "0.862", "3.20", "104.5", "104.1", "108.6"]),
        ("text that does not repeat", synth::prose(4, 5_000), DraftPolicy::Fixed, ["4000", "1.00", "0.000", "0.000", "1.00", "70.5", "106.4", "106.4"]),
    ];
    let mtp_alone = 2.054e3 / 19.31;
    let mut gains = vec![];
    for (name, seq, policy, want) in cases {
        let cfg = ReplayConfig { policy, ..ReplayConfig::new(seq.1) };
        let rep = replay(&seq.0, &cfg).unwrap();
        let (low, high) = (rep.blended_tok_s(19.31, 2.054, cfg.draft_step_ms()), rep.blended_tok_s(19.31, 2.054, 0.0));
        let got = [
            rep.steps.to_string(),
            fig(rep.mean_a(), 2),
            fig(rep.acceptance_rate(), 3),
            fig(rep.coverage(), 3),
            fig(rep.mean_rows(), 2),
            fig(rep.tok_s(), 1),
            fig(low, 1),
            fig(high, 1),
        ];
        assert_eq!(got, want, "{name}, {policy:?}");
        gains.push([fig(low - mtp_alone, 1), fig(high - mtp_alone, 1)]);
    }
    // Against the MTP drafter alone (106.4 tok/s): quoted text, with changes, records and code
    // under the economic policy.
    assert_eq!([&gains[0], &gains[1], &gains[3], &gains[5]], [&["156.4", "163.7"], &["59.6", "63.1"], &["50.6", "54.3"], &["-2.3", "2.2"]]);
    // The same on two Sparks (ADR-009): steps, mean_a, rows per step, tok/s with the lookup drafter
    // alone, tok/s with the MTP drafter on the rest (12.18 ms a step), with and without the
    // upkeep. The economic policy cuts against the step times of two Sparks, hence its other
    // step counts.
    let cases = [
        ("quoted text", synth::quoting(1, 2_000, 40, 48, 0.0), DraftPolicy::Fixed, ["422", "4.86", "5.11", "388.8", "424.0", "435.9"]),
        (
            "quoted text, one token in ten changed",
            synth::quoting(1, 2_000, 40, 48, 0.1),
            DraftPolicy::Fixed,
            ["826", "2.49", "3.52", "221.4", "266.6", "272.3"],
        ),
        ("records", synth::records(2, 60, 8), DraftPolicy::Economic, ["1738", "2.48", "3.77", "216.0", "252.3", "258.3"]),
        ("code", synth::code(3, 600), DraftPolicy::Economic, ["2371", "1.87", "3.41", "164.0", "163.9", "170.8"]),
        ("text that does not repeat", synth::prose(4, 5_000), DraftPolicy::Fixed, ["4000", "1.00", "1.00", "108.6", "168.6", "168.6"]),
    ];
    for (name, seq, policy, want) in cases {
        let cfg = ReplayConfig { policy, link: Some(LINK), ..ReplayConfig::new(seq.1) };
        let rep = replay(&seq.0, &cfg).unwrap();
        let (low, high) = (rep.blended_tok_s(12.18, 2.054, cfg.draft_step_ms()), rep.blended_tok_s(12.18, 2.054, 0.0));
        let got = [rep.steps.to_string(), fig(rep.mean_a(), 2), fig(rep.mean_rows(), 2), fig(rep.tok_s(), 1), fig(low, 1), fig(high, 1)];
        assert_eq!(got, want, "{name}, {policy:?}, TP = 2");
        if name == "code" {
            // Lookup alone and the lower figure print alike here and are not the same number.
            assert!((rep.tok_s() - low).abs() > 1e-3, "{} and {low}", rep.tok_s());
        }
    }
    // How often the suffix has a match, and how often its first draft is the next token.
    for (seq, want) in
        [(synth::quoting(1, 2_000, 40, 48, 0.0), ["0.937", "0.970"]), (synth::records(2, 60, 8), ["0.843", "0.777"]), (synth::code(3, 600), ["0.998", "0.526"])]
    {
        let (matched, right, positions) = next_token_hits(&seq.0, seq.1, LookupConfig::default()).unwrap();
        assert_eq!([fig(matched as f64 / positions as f64, 3), fig(right as f64 / matched as f64, 3)], want);
    }
}

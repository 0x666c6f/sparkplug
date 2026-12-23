//! What the censuses of ADR-012 say, from whatever was written down of them, and whether trees are to be
//! built (docs/V2_SPEC_TREE.md §7.8). Without a file it says what a census has to show.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example census -- [--records FILE]... [--counters BEFORE AFTER]...
//!   [--routes METRICS [--rows N]]... [--run LOG TASKS]... [--utc-offset H] [--tekken FILE]
//! ```
//!
//! - `--records`: windows, one JSON object per line: `{"ranks": [1, 1, 3]}` or `{"chain": [[3, 17], [3,
//!   40]], "siblings": [[3, 9]]}` ([`Census::record`]).
//! - `--counters`: two readings of the `/metrics` of a server, sparkplug's or a vLLM: what its MTP drafter
//!   did in between.
//! - `--routes`: a reading taken while one stream ran, each of whose windows had as many rows as the `--rows`
//!   behind it says (3).
//! - `--run`: the log of a vLLM server and what came of the quality run it served meanwhile, four tasks at
//!   a time: how often the MTP drafter is right where the text copies itself ([`AtCopies`]). The log
//!   keeps local time, `--utc-offset` hours ahead of the run's. `--tekken`: the vocabulary.
use std::error::Error;

use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::{Tekken, TokTab};
use sparkplug_spec::census::{sibling_ms, AtCopies, BatchCosts, Census, Interval, Mean, Output, Verdict, RANKS};
use sparkplug_spec::json::Json;
use sparkplug_spec::replay::copied_tokens;

/// Tasks that a quality run has under way.
const TASKS: usize = 4;
/// How often the drafts of the stock MTP drafter are right, each behind right ones `[MEASURED]`: the two
/// quality runs of docs/V2_LOOKUP_ACCEPTANCE.md §4.5.
const MTP: [f64; 2] = [0.676, 0.596];

fn main() -> Result<(), Box<dyn Error>> {
    let (mut census, mut routed, mut runs, mut offset, mut tekken) = (Census::default(), vec![], vec![], 0.0, None);
    let mut args = std::env::args().skip(1);
    let mut any = false;
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} takes a value"));
        let read = |path: String| std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"));
        any = true;
        match flag.as_str() {
            "--records" => {
                for (i, line) in read(value()?)?.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                    let at = |e: &dyn Error| format!("line {}: {e}", i + 1);
                    census.record(&Json::parse(line).map_err(|e| at(&e))?).map_err(|e| at(&e))?;
                }
            }
            "--counters" => census.counted(&read(value()?)?, &read(value()?)?),
            "--routes" => routed.push((read(value()?)?, 3)),
            "--rows" => routed.last_mut().ok_or("--rows goes behind the --routes it is of")?.1 = value()?.parse().map_err(|e| format!("--rows: {e}"))?,
            "--run" => runs.push((read(value()?)?, Json::parse(&read(value()?)?)?)),
            "--utc-offset" => offset = value()?.parse()?,
            "--tekken" => tekken = Some(value()?),
            _ => return Err(format!("{flag}: see the head of this example").into()),
        }
    }
    for (metrics, rows) in &routed {
        census.routed(metrics, *rows)?;
    }
    if census != Census::default() {
        drafts(&census);
        routes(&census);
    } else if any && runs.is_empty() {
        return Err("nothing was counted: these files have no record, and no counter that moved".into());
    }
    if !runs.is_empty() {
        let tekken = std::fs::read(tekken.ok_or("--run needs --tekken")?)?;
        copies(&runs, offset, &Tekken::from_toktab(TokTab::from_tekken_json(&tekken)?)?)?;
    }
    if !any || census != Census::default() {
        thresholds(&census);
    }
    Ok(())
}

fn share(m: &Mean) -> String {
    m.get().map_or("–".into(), |p| format!("{p:.3} ± {:.3} of {}", m.error(), m.of))
}

/// E-M4: how far down a chain the MTP drafter is right, and which of its candidates are.
fn drafts(c: &Census) {
    if c.right[0].of == 0.0 {
        return;
    }
    println!("Drafts (E-M4), each behind right ones:\n\n| position | right | candidate 2 | 3 | 4 | none of the first {RANKS} |\n|--:|--:|--:|--:|--:|--:|");
    for (p, (right, ranked)) in c.right.iter().zip(&c.ranked).enumerate().filter(|(_, (r, _))| r.of > 0.0) {
        let rank = |r: usize| ranked[r].get().map_or("–".into(), |p| format!("{p:.3}"));
        let none = if ranked[0].of > 0.0 { format!("{:.3}", 1.0 - ranked.iter().map(|m| m.sum).sum::<f64>() / ranked[0].of) } else { "–".into() };
        println!("| {} | {} | {} | {} | {} | {none} |", p + 1, share(right), rank(1), rank(2), rank(3));
    }
    if let Some(third) = c.right[2].get() {
        let says = [(0.55, "right often enough for E-S1"), (0.45, "between the bars of E-S1")];
        println!("\nPosition 3 at {third:.3}: {}.", says.iter().find(|s| third >= s.0).map_or("the MTP drafter stays at 2 drafts", |s| s.1));
        for (name, costs) in fits() {
            let of = |drafts: usize| Verdict::chain(&c.given(), drafts, 1, &costs).rate();
            println!("A third draft for a stream alone, at {name}: {:+.1} % tokens per second.", (of(3) / of(2) - 1.0) * 100.0);
        }
    }
}

/// The two fits of main's timed steps.
fn fits() -> [(&'static str, BatchCosts); 2] {
    [("the batch fit", BatchCosts::device()), ("the line", BatchCosts::measured())]
}

/// E-M3: what the rows of a window share.
fn routes(c: &Census) {
    let Some(each) = c.routes.get() else { return };
    println!("\nRoutes (E-M3), {each:.2} experts a row in every block:\n\n| rows | distinct experts | drawn at random from 92 | |\n|--:|--:|--:|--:|");
    for (rows, distinct) in (1..).zip(&c.distinct) {
        if let (Some(got), Some(expected)) = (distinct.get(), c.expected_distinct(rows)) {
            println!("| {rows} | {got:.2} | {expected:.2} | {:+.1} % |", (got / expected - 1.0) * 100.0);
        }
    }
    let off = |rows: usize| Some(c.distinct[rows - 1].get()? / c.expected_distinct(rows)? - 1.0);
    let says = match (off(5), off(8)) {
        (Some(a), Some(b)) if a.max(b) <= 0.1 => "chains cost what they are planned at",
        (Some(a), Some(b)) if a.max(b) > 0.25 => "every figure for more than 2 drafts is withdrawn",
        (Some(_), Some(_)) => "chains cost more than they are planned at",
        _ => "windows of 5 and 8 rows are still to be seen",
    };
    println!("\nChains (E-M3 a): {says}.\nSiblings (E-M3 b), of whose experts the chain reads as many: {}.", share(&c.shared));
}

/// Whether trees beat chains, and what it takes.
fn thresholds(c: &Census) {
    let seen = c.right.iter().map_while(Mean::get).collect::<Vec<_>>();
    let right = if seen.is_empty() { MTP.to_vec() } else { seen };
    for (name, costs) in &fits() {
        println!(
            "\nTrees against chains, rows priced at {name} and an expert at {:.2} ms, first candidates right {right:.3?} of the time. Of the drafts \
             that are wrong, the second candidate has to make up for\n\n| streams | best chain | experts shared | a sibling's row, ms | which pays at a path of | to break even | for +3 % |\n\
             |--:|--:|--:|--:|--:|--:|--:|",
            costs.expert_ms
        );
        for streams in [1, 2, 3, 4, 8] {
            for shared in [0.0, 0.5, 0.8, 1.0] {
                let mut given = [[0.0; RANKS]; 7];
                right.iter().zip(&mut given).for_each(|(r, g)| g[0] = *r);
                let chain = Verdict::of(&given, shared, streams, costs).chain;
                let caught =
                    |gain| Verdict::least_caught(&right, shared, streams, costs, gain).map_or("more than all".into(), |c| format!("{:.0} %", c * 100.0));
                let (ms, go) = (sibling_ms(shared, streams, costs), Verdict::GO);
                println!("| {streams} | {} | {:.0} % | {ms:.2} | {:.3} | {} | {} |", chain.drafts, shared * 100.0, chain.rate() * ms, caught(0.0), caught(go));
            }
        }
    }
    if c.ranked[0][0].of == 0.0 {
        println!("\nNo record says which candidate was right where the first was wrong: no trees.");
        return;
    }
    // Where nobody saw a sibling's experts they are all taken to be shared: the best there is for a tree.
    let shared = c.shared.get().unwrap_or(1.0);
    for (name, costs) in &fits() {
        for streams in [1, 2, 3, 4, 8] {
            let v = Verdict::of(&c.given(), shared, streams, costs);
            let (says, tree) = (if v.go() { "GO" } else { "NO-GO" }, v.tree);
            println!(
                "{says} at {streams} streams, at {name}: {} drafts, {} of them siblings, {:+.1} % on a chain of {}.",
                tree.drafts,
                tree.siblings,
                v.gain() * 100.0,
                v.chain.drafts
            );
        }
    }
}

/// How much more often the MTP drafter is right at copies.
fn copies(runs: &[(String, Json)], offset: f64, tekken: &Tekken) -> Result<(), Box<dyn Error>> {
    println!("\nThe MTP drafter at tokens that the text copies from itself, first draft and second behind a right one:\n");
    println!("| run | windows | overall | elsewhere | at copies | tokens copied |\n|---|--:|--:|--:|--:|--:|");
    let (mut outputs, mut intervals) = (vec![], vec![]);
    let row = |name: &str, outputs: &[Output], intervals: &[Interval]| {
        let Some(fit) = AtCopies::fit(outputs, intervals) else { return println!("| {name} | cannot be told apart |") };
        let pair = |r: [f64; 2], e: [f64; 2]| format!("{:.3} ± {:.3}, {:.3} ± {:.3}", r[0], e[0], r[1], e[1]);
        let copied = outputs.iter().flat_map(|o| &o.copied);
        let part = copied.clone().filter(|c| **c).count() as f64 / copied.count() as f64;
        let overall = format!("{:.3}, {:.3}", fit.overall[0], fit.overall[1]);
        println!(
            "| {name} | {:.0} | {overall} | {} | {} | {:.1} % |",
            fit.windows,
            pair(fit.elsewhere, fit.errors[0]),
            pair(fit.copied, fit.errors[1]),
            part * 100.0
        );
    };
    for (i, (log, run)) in runs.iter().enumerate() {
        // Runs of different days do not meet.
        let apart = i as f64 * 1e8;
        let (wrote, mut said) = (outputs_of(run, tekken).ok_or("--run: not the results of a quality run")?, Interval::logged(log));
        let start = started(run).ok_or("--run: it does not say when it started")? + offset * 3_600.0;
        said.iter_mut().for_each(|s| (s.from, s.to) = (s.from - start, s.to - start));
        row(&format!("{}", i + 1), &wrote, &said);
        outputs.extend(wrote.into_iter().map(|o| Output { from: o.from + apart, to: o.to + apart, ..o }));
        intervals.extend(said.into_iter().map(|s| Interval { from: s.from + apart, to: s.to + apart, ..s }));
    }
    row("all", &outputs, &intervals);
    Ok(())
}

/// When a run started, in s since the month began.
fn started(run: &Json) -> Option<f64> {
    let at: Vec<f64> = run.get("meta")?.get("started_at")?.str()?.split(['-', 'T', ':', '+']).map_while(|n| n.parse().ok()).collect();
    let [_, _, day, h, m, s, ..] = at[..] else { return None };
    Some(((day * 24.0 + h) * 60.0 + m) * 60.0 + s)
}

/// What a quality run wrote, and when: each of its workers takes the next task when it is done with one.
fn outputs_of(run: &Json, tekken: &Tekken) -> Option<Vec<Output>> {
    let mut free = [0.0f64; TASKS];
    let task = |t: &Json| {
        let worker = free.iter_mut().min_by(|a, b| a.total_cmp(b))?;
        let start = *worker;
        *worker += t.get("wall_ms")?.number()? / 1e3;
        let mut tokens = vec![];
        for part in ["reasoning_content", "raw_response"] {
            let mut ids = vec![];
            tekken.encode(t.get(part).and_then(Json::str).unwrap_or(""), &mut ids);
            tokens.extend(ids);
        }
        let first = t.get("ttft_ms").and_then(Json::number).unwrap_or(0.0) / 1e3;
        Some(Output { from: start + first, to: *worker, copied: copied_tokens(&tokens, 0) })
    };
    run.get("results")?.array()?.iter().map(task).collect()
}

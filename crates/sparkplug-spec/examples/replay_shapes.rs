//! What the shape of a window is worth over the replay corpus (docs/V2_LOOKUP_ACCEPTANCE.md §6): the
//! hybrid drafter with chains of lookup drafts, with chains that can start with the MTP drafts, and
//! with trees; and how often a second guess is right where the first is wrong, on which trees turn.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_shapes -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! The scenarios, the tokenizers and the simulated MTP drafter are those of `replay_corpus`. How
//! often drafts are right is `[MEASURED-CPU-REPLAY]`; tokens per second are `[ESTIMATE]`, at what main
//! has timed a step at (`StepCosts::measured`) and the step model's price for a jump, and so is
//! everything beside the simulated drafter, whose wrong drafts are never the lookup drafter's. Means
//! are geometric, over scenarios. `--seed N` redraws that drafter.
use std::process::ExitCode;

use sparkplug_spec::acceptance::Priors;
use sparkplug_spec::lookup::{len_bucket, LookupConfig, LEN_BUCKETS};
use sparkplug_spec::offer::{Chain, Copies, Evidence, Source};
use sparkplug_spec::replay::{replay_trees, SimulatedMtp, StandIn, TreeReport};
use sparkplug_spec::{HybridConfig, HybridDrafter, Shape, StepCosts};

mod corpus;
use corpus::{each, geomean, table, Input, Scenario};

/// The bounds on a window: what the device's kernels compute exactly today, and the control block's.
const ROOMS: [usize; 2] = [3, 7];

/// The hybrid drafter over the sequences of a scenario in turn, as one engine slot serves its
/// requests.
fn replay(s: &Scenario, cfg: HybridConfig, mtp: Option<StandIn>) -> TreeReport {
    let mut d = HybridDrafter::new(cfg).unwrap();
    let mut r = TreeReport::default();
    for (i, q) in s.seqs.iter().enumerate() {
        d.begin(&q.tokens[..q.prompt]);
        replay_trees(&mut d, &q.tokens, q.prompt, mtp.map(|m| m.of_request(i)), &mut r).unwrap();
    }
    r
}

/// `(right, seen)` by where the second guess comes from and the tokens that speak for it, and over
/// all its first drafts whatever the first guess was.
#[derive(Clone, Default)]
struct Rescues {
    behind_a_wrong_one: [[(u64, u64); LEN_BUCKETS]; Source::COUNT],
    at_large: [(u64, u64); Source::COUNT],
}

/// At every step the best chain on offer is the first guess, and every other one is a second guess
/// from the first token on that differs. The step emits what the first guess had right and one
/// token more.
fn rescues(s: &Scenario) -> Rescues {
    let mut n = Rescues::default();
    let mut copies = Copies::new(LookupConfig::default(), Evidence::default(), Priors::default()).unwrap();
    let expected = |c: &Chain| c.given.iter().fold((0.0, 1.0), |(tokens, path), p| (tokens + path * p, path * p)).0;
    for q in &s.seqs {
        copies.clear();
        copies.extend(&q.tokens[..q.prompt]);
        let mut at = q.prompt;
        while at < q.tokens.len() {
            let next = &q.tokens[at..];
            let mut chains = copies.offer().to_vec();
            chains.sort_by(|a, b| expected(b).total_cmp(&expected(a)));
            let first: Vec<_> = chains.iter().map(|c| c.tokens[0]).collect();
            chains.extend(copies.other(&first));
            let mut held = 0;
            if let Some((spine, others)) = chains.split_first() {
                held = spine.tokens.iter().zip(next).take_while(|(a, b)| a == b).count();
                for c in others {
                    let shared = c.tokens.iter().zip(&spine.tokens).take_while(|(a, b)| a == b).count();
                    let Some(&token) = next.get(shared).filter(|_| shared < c.drafts) else { continue };
                    let right = c.tokens[shared] == token;
                    if held >= shared {
                        let all = &mut n.at_large[c.source as usize];
                        (all.0, all.1) = (all.0 + u64::from(right), all.1 + 1);
                    }
                    if held == shared {
                        let cell = &mut n.behind_a_wrong_one[c.source as usize][len_bucket(c.len + shared as u32)];
                        (cell.0, cell.1) = (cell.0 + u64::from(right), cell.1 + 1);
                    }
                }
            }
            let step = (held + 1).min(next.len());
            copies.extend(&next[..step]);
            at += step;
        }
    }
    n
}

/// The mean of the scenarios' rates, each with the same weight, less where it saw few.
fn mean(cells: impl Iterator<Item = (u64, u64)> + Clone) -> String {
    let seen: u64 = cells.clone().map(|c| c.1).sum();
    if seen < 100 {
        return "–".into();
    }
    let weight = |n: u64| n as f64 / (n as f64 + 50.0);
    let of = |f: &dyn Fn((u64, u64)) -> f64| cells.clone().filter(|c| c.1 > 0).map(|c| weight(c.1) * f(c)).sum::<f64>();
    format!("{:.2}", of(&|c| c.0 as f64 / c.1 as f64) / of(&|_| 1.0))
}

fn print_rescues(all: &[Scenario], threads: usize) {
    let n = each(all, threads, Scenario::tokens, rescues);
    table(
        "How often a second guess is right where the first is wrong [MEASURED-CPU-REPLAY]",
        &["second guess", "at large", "1", "2", "3–4", "5–8", "9–16", "17–32", "33+", "all lengths", "seen"],
    );
    for (source, name) in [(Source::Match, "the longest match"), (Source::Resumed, "a copy that broke"), (Source::Other, "another occurrence")] {
        let k = source as usize;
        let by_length: Vec<String> = (0..LEN_BUCKETS).map(|b| mean(n.iter().map(|n| n.behind_a_wrong_one[k][b]))).collect();
        let whole = n.iter().map(|n| n.behind_a_wrong_one[k].iter().fold((0, 0), |a, c| (a.0 + c.0, a.1 + c.1)));
        let seen: u64 = whole.clone().map(|c| c.1).sum();
        println!("| {name} | {} | {} | {} | {seen} |", mean(n.iter().map(|n| n.at_large[k])), by_length.join(" | "), mean(whole));
    }
}

const SHAPES: [Shape; 3] = [Shape::Chain, Shape::Joined, Shape::Tree];
/// Of every scenario: by bound on the window, then by shape.
type Runs = Vec<[[TreeReport; 3]; 2]>;

fn runs(all: &[Scenario], threads: usize, costs: StepCosts, mtp: Option<StandIn>) -> Runs {
    let cfg = |max_drafts, shape| HybridConfig { max_drafts, shape, costs, ..Default::default() };
    each(all, threads, Scenario::tokens, |s| ROOMS.map(|k| SHAPES.map(|shape| replay(s, cfg(k, shape), mtp))))
}

const COLUMNS: [&str; 13] = [
    "scenarios",
    "K ≤ 3: chains",
    "joined",
    "Δ",
    "trees",
    "Δ",
    "trees that branch, saved by it",
    "K ≤ 7: chains",
    "joined",
    "Δ",
    "trees",
    "Δ",
    "trees that branch, saved by it",
];

/// The row of a table of [`COLUMNS`] over the runs of the scenarios `of`.
fn row(name: &str, all: &[Scenario], runs: &Runs, of: impl Fn(&Scenario) -> bool) {
    let runs = || all.iter().zip(runs).filter(|(s, _)| of(s)).map(|(_, r)| r);
    let cells = [0, 1].map(|k| {
        let [chains, joined, trees] = [0, 1, 2].map(|shape| geomean(runs().map(|r| r[k][shape].steps.tok_s())));
        let share = |part: fn(&TreeReport) -> u64, of: fn(&TreeReport) -> u64| {
            let shares: Vec<f64> = runs().map(|r| &r[k][2]).filter(|r| of(r) > 0).map(|r| part(r) as f64 / of(r) as f64).collect();
            100.0 * shares.iter().sum::<f64>() / shares.len().max(1) as f64
        };
        let (branched, saved) = (share(|r| r.branched, |r| r.steps.lookup.steps), share(|r| r.rescued, |r| r.branched));
        let gain = |rate: f64| format!("{rate:.1} | {:+.1} %", 100.0 * (rate / chains - 1.0) + 0.0);
        format!("{chains:.1} | {} | {} | {branched:.0} %, {saved:.0} %", gain(joined), gain(trees))
    });
    println!("| {name} | {} |", cells.join(" | "));
}

fn print_shapes(all: &[Scenario], seed: u64, threads: usize) {
    let costs = StepCosts::default();
    let seeded = |m: StandIn| StandIn { mtp: SimulatedMtp { seed, ..m.mtp }, ..m };
    let beside = Some(seeded(StandIn::LIVE));
    for (title, mtp) in [
        ("The lookup drafter alone, tok/s [ESTIMATE]", None),
        ("Beside the MTP drafter, tok/s [ESTIMATE]", beside),
        ("Beside an MTP drafter that is right at 95 % of what the text copies, tok/s [ESTIMATE]", Some(seeded(StandIn::AT_COPIES))),
    ] {
        let runs = |costs| runs(all, threads, costs, mtp);
        let timed = runs(costs);
        table(title, &COLUMNS);
        let mut kinds: Vec<&str> = all.iter().map(|s| s.kind).collect();
        kinds.dedup();
        for kind in kinds {
            row(kind, all, &timed, |s| s.kind == kind);
        }
        row("**all**", all, &timed, |_| true);
        if mtp == beside {
            let free = StepCosts { jump_ms: 0.0, ..costs };
            row(&format!("**all**, at 0 instead of {:.2} ms per jump", costs.jump_ms), all, &runs(free), |_| true);
        }
    }
}

fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut input, mut seed) = (Input::default(), 0);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} takes a value"));
        match arg.as_str() {
            "--seed" => seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
            _ if input.take(&arg, &mut value)? => {}
            _ => return Err(format!("usage: replay_shapes {} [--seed N]", Input::USAGE)),
        }
    }
    let (mut tokenizers, source) = input.load()?;
    for tok in &mut tokenizers {
        let all = source.scenarios(64, tok);
        println!("# Tokenizer `{}`: {source}; {} scenarios", tok.name(), all.len());
        print_rescues(&all, input.threads);
        print_shapes(&all, seed, input.threads);
        println!();
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

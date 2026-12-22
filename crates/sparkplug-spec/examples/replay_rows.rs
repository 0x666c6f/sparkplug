//! The best K by kind of text (docs/V2_SPEC_TREE.md §7.7): what every bound on the drafts of a window is
//! worth to 1, 4 and 8 streams that all write one kind of text, and what the row rule makes of it, which
//! runs a row where its draft is accepted more often than the row costs
//! ([`BatchCosts::depth`](sparkplug_spec::BatchCosts::depth)).
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_rows -- --rev d2bea75 --tekken path/to/tekken.json
//! cargo run --release -p sparkplug-spec --example replay_rows -- --text a_quality_run.json --tekken path/to/tekken.json
//! ```
//!
//! The texts are those of `replay_corpus`, grouped by what a request asks for; requests made of the
//! repository are cut at 384 tokens, and what the model itself wrote is taken whole. How often drafts are
//! right is counted, but for the MTP drafter's: it has two stand-ins, one as good on every text and one
//! fitted to the baseline's logs, which is better where the text copies itself. Every time goes by one of the
//! two fits to what main has timed, the batch fit or the line (docs/V2_SPEC_TREE.md §2.6), so tokens per
//! second, of all streams together, are `[ESTIMATE]`. `--seed N` redraws the stand-ins.
use std::process::ExitCode;

use sparkplug_spec::batch::{Ask, BatchConfig, BatchCosts, Coordinator, Depth, Plan};
use sparkplug_spec::offer::MAX_WINDOW_DRAFTS;
use sparkplug_spec::replay::{replay_batch, BatchReport, Request, StandIn};
use sparkplug_spec::{DrafterPool, HybridConfig, SpecError};

mod corpus;
use corpus::{each, table, traffic, Input, Scenario};

const STREAMS: [usize; 3] = [1, 4, 8];
/// Tokens that a request made of the repository emits at most, and how many requests there are.
const BUDGET: usize = 384;
const REQUESTS: usize = 160;

/// What a request asks for.
fn kind(s: &Scenario) -> &'static str {
    match s.name {
        "edit-rs" | "blocks-rs" | "edit-md" | "blocks-md" | "chat-rename" | "chat-follow-up" | "chat-quote" => "edits and copies",
        "doc-summary" | "commit-message" => "prose",
        _ => s.kind,
    }
}

/// How many drafts a window holds.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Policy {
    /// None, and no drafter runs.
    Plain,
    /// So many of the MTP drafter's.
    Mtp(usize),
    /// Up to so many, a copy's where the text copies and the MTP drafter's elsewhere.
    Fixed(usize),
    /// As many as pay for their rows.
    Priced,
    /// What the coordinator finds best, the programs picked with it.
    Searched,
}

const POLICIES: [Policy; 12] = [
    Policy::Plain,
    Policy::Mtp(1),
    Policy::Mtp(2),
    Policy::Fixed(1),
    Policy::Fixed(2),
    Policy::Fixed(3),
    Policy::Fixed(4),
    Policy::Fixed(5),
    Policy::Fixed(6),
    Policy::Fixed(7),
    Policy::Priced,
    Policy::Searched,
];

#[derive(Clone, Copy)]
struct Run<'a> {
    requests: &'a [Request<'a>],
    streams: usize,
    policy: Policy,
    costs: BatchCosts,
    mtp: StandIn,
}

impl Run<'_> {
    fn report(&self) -> BatchReport {
        let (most, depth) = match self.policy {
            Policy::Plain => (0, Depth::Full),
            Policy::Mtp(k) | Policy::Fixed(k) => (k, Depth::Full),
            Policy::Priced => (MAX_WINDOW_DRAFTS, Depth::Priced),
            Policy::Searched => (MAX_WINDOW_DRAFTS, Depth::Searched),
        };
        let cfg = BatchConfig { depth, max_window_rows: 1 + most, costs: self.costs, ..BatchConfig::new(self.streams) };
        let mut c = Coordinator::new(DrafterPool::new(self.streams, HybridConfig::default()).unwrap(), cfg).unwrap();
        let alone = matches!(self.policy, Policy::Mtp(_));
        let plan = |c: &mut Coordinator, asks: &[Ask<'_>], plan: &mut Plan| -> Result<(), SpecError> {
            if !alone {
                return c.plan(asks, plan);
            }
            c.plan(&asks.iter().map(|a| Ask { lease: None, ..*a }).collect::<Vec<_>>(), plan)
        };
        replay_batch(&mut c, self.requests, (self.policy != Policy::Plain).then_some(self.mtp), plan).unwrap()
    }
}

/// The index of the largest rate of `of`.
fn best(of: &[BatchReport]) -> usize {
    (0..of.len()).max_by(|&a, &b| of[a].tok_s().total_cmp(&of[b].tok_s())).expect("there are some")
}

fn print(all: &[Scenario], whole: bool, seed: u64, threads: usize) {
    let mut kinds: Vec<&str> = vec![];
    all.iter().map(kind).for_each(|k| {
        if !kinds.contains(&k) {
            kinds.push(k)
        }
    });
    let of_kind = |k: &str| all.iter().filter(|s| kind(s) == k).collect::<Vec<_>>();
    let requests: Vec<_> = kinds
        .iter()
        .map(|k| {
            let of = of_kind(k);
            // Whole texts: as many as go through all of the scenario that has the most, and enough for 8 streams.
            let texts = of.iter().map(|s| s.seqs.len()).max().unwrap_or(0).clamp(24, 80) * of.len();
            if whole {
                traffic(&of, texts, usize::MAX)
            } else {
                traffic(&of, REQUESTS, BUDGET)
            }
        })
        .collect();
    let fits = [("the batch fit", BatchCosts::device()), ("the line", BatchCosts::measured())];
    let stand_ins = [("as the logs of the baseline have it", StandIn::FITTED), ("as good on every text", StandIn::LIVE)];
    let mut runs = vec![];
    for (_, costs) in fits {
        for (_, mtp) in stand_ins {
            for requests in &requests {
                for streams in STREAMS {
                    runs.extend(POLICIES.map(|policy| Run { requests, streams, policy, costs, mtp: mtp.seeded(seed) }));
                }
            }
        }
    }
    let emitted = |r: &Run<'_>| r.requests.iter().map(|q| q.tokens.len() - q.prompt_tokens).sum();
    let reports = each(&runs, threads, emitted, Run::report);
    let mut reports = reports.chunks(POLICIES.len());
    for (fit, _) in fits {
        for (stand_in, _) in stand_ins {
            let rows: Vec<Vec<&[BatchReport]>> = kinds.iter().map(|_| STREAMS.iter().map(|_| reports.next().unwrap()).collect()).collect();
            println!("\n# Steps on {fit}, the MTP drafter {stand_in} [ESTIMATE]");
            let head = ["", "c", "no drafts", "MTP alone", "K ≤ 1", "K ≤ 2", "K ≤ 3", "K ≤ 4", "K ≤ 5", "K ≤ 6", "K ≤ 7", "row rule", "its mean K", "search"];
            table("Tokens per second by the bound on K", &head);
            for (kind, rows) in kinds.iter().zip(&rows) {
                for (streams, r) in STREAMS.iter().zip(rows) {
                    let (mtp, fixed) = (best(&r[1..3]), best(&r[3..10]));
                    let bounds: Vec<String> = r[3..10]
                        .iter()
                        .enumerate()
                        .map(|(k, r)| if k == fixed { format!("**{:.1}**", r.tok_s()) } else { format!("{:.1}", r.tok_s()) })
                        .collect();
                    let alone = format!("{:.1} (K = {})", r[1 + mtp].tok_s(), mtp + 1);
                    println!(
                        "| {kind} | {streams} | {:.1} | {alone} | {} | {:.1} | {:.2} | {:.1} |",
                        r[0].tok_s(),
                        bounds.join(" | "),
                        r[10].tok_s(),
                        r[10].mean_k(),
                        r[11].tok_s()
                    );
                }
            }
            table(
                "The best K, and what the row rule gains over the MTP drafter alone",
                &["", "c1: best K", "row rule's mean K", "gain", "c4: best K", "row rule's mean K", "gain", "c8: best K", "row rule's mean K", "gain"],
            );
            for (kind, rows) in kinds.iter().zip(&rows) {
                let cells = rows.iter().map(|r| {
                    let alone = r[1 + best(&r[1..3])].tok_s();
                    format!("{} | {:.1} | {:+.1} %", 1 + best(&r[3..10]), r[10].mean_k(), 100.0 * (r[10].tok_s() / alone - 1.0))
                });
                println!("| {kind} | {} |", cells.collect::<Vec<_>>().join(" | "));
            }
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
            _ => return Err(format!("usage: replay_rows {} [--seed N]", Input::USAGE)),
        }
    }
    let (mut tokenizers, source) = input.load()?;
    for tok in &mut tokenizers {
        let all = source.scenarios(64, tok);
        println!("Tokenizer `{}`: {source}; {} scenarios", tok.name(), all.len());
        print(&all, matches!(source, corpus::Source::Written(_)), seed, input.threads);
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

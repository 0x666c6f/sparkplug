//! What speculation is worth to a batch over the replay corpus (docs/V2_LOOKUP_ACCEPTANCE.md §7):
//! concurrent streams whose windows the coordinator picks together, against the same streams with
//! the stock MTP drafter alone, and against drafters that each act as if theirs were the only one.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_batch -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! The requests are those of `replay_corpus`, cut at 384 tokens: one of every scenario in turn, or
//! those of one kind of text. A drafter is forgotten between two of them. How often drafts are right
//! is counted; every time is a model's, so tokens per second are `[ESTIMATE]`: of the step model, and
//! of a line through what main measured on the device. `--seed N` redraws the simulated MTP drafter.
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use sparkplug_spec::batch::{Ask, BatchConfig, BatchCosts, Coordinator, Entry, Packing, Plan};
use sparkplug_spec::offer::{Chain, Source, MAX_WINDOW_DRAFTS};
use sparkplug_spec::projection::{Head, StepModel};
use sparkplug_spec::replay::{replay_batch, BatchReport, Request, SimulatedMtp};
use sparkplug_spec::{DrafterPool, HybridConfig, MtpBeside, SpecError};

mod corpus;
use corpus::{load, scenarios, tokenizers, Scenario};

const USAGE: &str = "usage: replay_batch [--rev REV] [--tekken PATH] [--seed N] [--threads N]";
/// Tokens a request emits at most.
const BUDGET: usize = 384;
const STREAMS: [usize; 5] = [1, 2, 4, 8, 16];

/// Who says what a step runs.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Planner {
    /// `K` MTP drafts for every stream. Main's loop makes two for up to three streams and one for more.
    Mtp(usize),
    /// Every stream's drafter fills its window as it does when it is alone, and the program pads them
    /// to the deepest one.
    Uncoordinated,
    Coordinated(Packing),
}

const PLANNERS: [Planner; 5] =
    [Planner::Mtp(2), Planner::Mtp(1), Planner::Uncoordinated, Planner::Coordinated(Packing::Uniform), Planner::Coordinated(Packing::Ragged)];

fn window(source: Source, tokens: &[u32]) -> Chain {
    let mut w = Chain { source, drafts: tokens.len(), ..Chain::NONE };
    w.tokens[..tokens.len()].copy_from_slice(tokens);
    w
}

impl Planner {
    fn plan(self, c: &mut Coordinator, asks: &[Ask<'_>], plan: &mut Plan) -> Result<(), SpecError> {
        let depth = match self {
            Planner::Coordinated(_) => return c.plan(asks, plan),
            Planner::Mtp(k) => k,
            Planner::Uncoordinated => MAX_WINDOW_DRAFTS,
        };
        plan.clear();
        let mut windows = Vec::with_capacity(asks.len());
        for ask in asks {
            let mtp = ask.mtp.ok_or(SpecError::Config("the baselines run beside the MTP drafter"))?;
            let mut out = [0; MAX_WINDOW_DRAFTS];
            let copied = match (self, ask.lease) {
                (Planner::Uncoordinated, Some(lease)) => c.pool_mut().get_mut(lease)?.propose(Some(MtpBeside::from(mtp)), &mut out[..ask.room]),
                _ => 0,
            };
            windows.push(if copied > 0 { window(Source::Match, &out[..copied]) } else { window(Source::Mtp, &mtp.tokens[..mtp.tokens.len().min(depth)]) });
        }
        let most = asks.iter().filter_map(|a| a.mtp).map(|m| m.most.min(depth)).max();
        let entries: Vec<_> = windows.into_iter().enumerate().map(|(ask, window)| Entry { ask, window }).collect();
        let deepest = entries.iter().map(|e| e.window.drafts).max().unwrap_or(0);
        for part in entries.chunks(c.config().entries(deepest)) {
            plan.push(0, Packing::Uniform, most, part.iter().copied());
        }
        Ok(())
    }
}

/// A run: the traffic, who plans it, and the batch it runs in.
#[derive(Clone, Copy)]
struct Run {
    traffic: usize,
    planner: Planner,
    cfg: BatchConfig,
}

/// The requests of `of`, one of every scenario in turn, at least `n`.
fn traffic<'a>(of: &[&'a Scenario], n: usize) -> Vec<Request<'a>> {
    let mut out = vec![];
    for i in 0.. {
        for s in of {
            // A stride that shares no factor with the number of sequences goes through all of them.
            let q = &s.seqs[i * 7_919 % s.seqs.len()];
            out.push(Request { tokens: &q.tokens[..q.tokens.len().min(q.prompt + BUDGET)], prompt_tokens: q.prompt });
        }
        if out.len() >= n {
            break;
        }
    }
    out
}

fn measure(traffic: &[Vec<Request<'_>>], runs: &[Run], mtp: SimulatedMtp, threads: usize) -> Vec<BatchReport> {
    let (next, out) = (AtomicUsize::new(0), Mutex::new(vec![BatchReport::default(); runs.len()]));
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, runs.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(run) = runs.get(i) else { break };
                let pool = DrafterPool::new(run.cfg.streams, HybridConfig::default()).unwrap();
                let mut c = Coordinator::new(pool, run.cfg).unwrap();
                let report = replay_batch(&mut c, &traffic[run.traffic], Some(mtp), |c, asks, plan| run.planner.plan(c, asks, plan)).unwrap();
                out.lock().unwrap()[i] = report;
            });
        }
    });
    out.into_inner().unwrap()
}

fn cfg(streams: usize, planner: Planner, costs: BatchCosts) -> BatchConfig {
    let packing = if let Planner::Coordinated(packing) = planner { packing } else { Packing::Uniform };
    BatchConfig { packing, costs, ..BatchConfig::new(streams) }
}

fn table(title: &str, columns: &[&str]) {
    println!("\n## {title}\n\n| {} |", columns.join(" | "));
    println!("|---|{}", "---:|".repeat(columns.len() - 1));
}

/// The better of one and two MTP drafts for every stream.
fn mtp_alone(of: &[BatchReport]) -> &BatchReport {
    &of[usize::from(of[1].tok_s() > of[0].tok_s())]
}

/// The rate of a run, and what it gains over MTP drafts `alone`.
fn gain(r: &BatchReport, alone: &BatchReport) -> String {
    format!("{:.1} | {:+.1} %", r.tok_s(), 100.0 * (r.tok_s() / alone.tok_s() - 1.0))
}

/// Rates of [`PLANNERS`], those of the coordinator with their gain.
fn rates(of: &[BatchReport]) -> String {
    let alone = mtp_alone(of);
    format!("{:.1} | {:.1} | {:.1} | {} | {}", of[0].tok_s(), of[1].tok_s(), of[2].tok_s(), gain(&of[3], alone), gain(&of[4], alone))
}

const RATES: [&str; 8] = ["", "MTP, K = 2", "MTP, K = 1", "uncoordinated", "uniform", "Δ", "ragged", "Δ"];

fn print(all: &[Scenario], mtp: SimulatedMtp, threads: usize) {
    let mut kinds: Vec<&str> = all.iter().map(|s| s.kind).collect();
    kinds.dedup();
    let of_kind = |kind: &str| all.iter().filter(|s| s.kind == kind && !s.seqs.is_empty()).collect::<Vec<_>>();
    let mut requests = vec![traffic(&all.iter().filter(|s| !s.seqs.is_empty()).collect::<Vec<_>>(), 400)];
    requests.extend(kinds.iter().map(|k| traffic(&of_kind(k), 160)));

    let costs = [("the step model", BatchCosts::of(&StepModel::REFERENCE, Head::Screen)), ("the device's line", BatchCosts::device())];
    let mut runs = vec![];
    for (_, costs) in costs {
        for streams in STREAMS {
            runs.extend(PLANNERS.map(|planner| Run { traffic: 0, planner, cfg: cfg(streams, planner, costs) }));
        }
        for kind in 0..kinds.len() {
            runs.extend(PLANNERS.map(|planner| Run { traffic: 1 + kind, planner, cfg: cfg(8, planner, costs) }));
        }
        // The backend's bounds, one changed at a time.
        for streams in STREAMS {
            for packing in [Packing::Uniform, Packing::Ragged] {
                let planner = Planner::Coordinated(packing);
                let cfg = cfg(streams, planner, costs);
                let windows = |rows| BatchConfig { max_window_rows: rows, ..cfg };
                let (rows, entries) = (BatchConfig { max_rows: 128, ..cfg }, BatchConfig { max_entries: 16, ..cfg });
                runs.extend([windows(3), windows(4), rows, entries].map(|cfg| Run { traffic: 0, planner, cfg }));
            }
        }
    }
    let reports = measure(&requests, &runs, mtp, threads);
    let mut reports = reports.chunks(runs.len() / costs.len());
    for (name, _) in costs {
        let mut of = reports.next().unwrap();
        let mut take = |n: usize| {
            let (head, tail) = of.split_at(n);
            of = tail;
            head
        };
        table(&format!("Tokens per second of a batch, all kinds of text, on {name} [ESTIMATE]"), &RATES);
        let by_streams: Vec<&[BatchReport]> = STREAMS.iter().map(|_| take(PLANNERS.len())).collect();
        for (streams, r) in STREAMS.iter().zip(&by_streams) {
            println!("| c{streams} | {} |", rates(r));
        }
        table(
            &format!("What a step runs, on {name}"),
            &["", "packing", "ms", "MTP alone", "tokens per stream", "MTP alone", "programs", "rows per stream", "lookup windows", "accepted", "MTP accepted"],
        );
        for (streams, r) in STREAMS.iter().zip(&by_streams) {
            let alone = mtp_alone(r);
            let emitted = |x: &BatchReport| x.emitted() as f64 / (x.steps * *streams as u64) as f64;
            for (packing, x) in [("uniform", &r[3]), ("ragged", &r[4])] {
                let steps = (x.steps * *streams as u64) as f64;
                println!(
                    "| c{streams} | {packing} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} | {:.2} | {:.0} % | {:.0} % | {:.0} % |",
                    x.step_ms(),
                    alone.step_ms(),
                    emitted(x),
                    emitted(alone),
                    x.programs as f64 / x.steps as f64,
                    x.rows as f64 / steps,
                    100.0 * x.lookup.steps as f64 / steps,
                    100.0 * x.lookup.acceptance_rate(),
                    100.0 * x.mtp.acceptance_rate(),
                );
            }
        }
        table(&format!("Tokens per second at c8 by kind of text, on {name} [ESTIMATE]"), &RATES);
        for kind in &kinds {
            println!("| {kind} | {} |", rates(take(PLANNERS.len())));
        }
        let bounds: Vec<&[BatchReport]> = (0..2 * STREAMS.len()).map(|_| take(4)).collect();
        // Of a row: its streams and packing, the run within all bounds, and MTP drafts alone.
        let of_row = |i: usize| (STREAMS[i / 2], ["uniform", "ragged"][i % 2], &by_streams[i / 2][3 + i % 2], mtp_alone(by_streams[i / 2]));
        table(
            &format!("What the rows of a window are worth, on {name} [ESTIMATE]"),
            &["", "packing", "windows of 3 rows", "Δ", "windows of 4", "Δ", "windows of 8", "Δ"],
        );
        for (i, r) in bounds.iter().enumerate() {
            let (streams, packing, within, alone) = of_row(i);
            println!("| c{streams} | {packing} | {} | {} | {} |", gain(&r[0], alone), gain(&r[1], alone), gain(within, alone));
        }
        table(
            &format!("What the bounds of a program are worth, on {name} [ESTIMATE]"),
            &["", "packing", "8 entries, 24 rows", "any number of rows", "16 entries"],
        );
        for (i, r) in bounds.iter().enumerate() {
            let (streams, packing, within, _) = of_row(i);
            println!("| c{streams} | {packing} | {:.1} | {:.1} | {:.1} |", within.tok_s(), r[2].tok_s(), r[3].tok_s());
        }
    }
}

fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut rev, mut tekken, mut mtp, mut threads) = ("HEAD".to_string(), None, SimulatedMtp::LIVE, 8);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} takes a value\n{USAGE}"));
        match arg.as_str() {
            "--rev" => rev = value()?,
            "--tekken" => tekken = Some(value()?),
            "--seed" => mtp.seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
            "--threads" => threads = value()?.parse().map_err(|_| "--threads takes a number")?,
            _ => return Err(USAGE.into()),
        }
    }
    let mut tokenizers = tokenizers(tekken.as_deref())?;
    let corpus = load(&rev)?;
    for tok in &mut tokenizers {
        let all = scenarios(&corpus, 64, tok);
        println!("# Tokenizer `{}`, revision `{}`: {} scenarios", tok.name(), corpus.rev, all.len());
        print(&all, mtp, threads);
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

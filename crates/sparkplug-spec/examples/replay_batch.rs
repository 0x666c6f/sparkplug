//! What speculation is worth to a batch over the replay corpus (docs/V2_LOOKUP_ACCEPTANCE.md §7):
//! concurrent streams whose windows the coordinator picks together, against the same streams with
//! the stock MTP drafter alone, against drafters that each act as if theirs were the only one, and
//! against programs that are as deep as their rows pay for (docs/V2_SPEC_TREE.md §7.7).
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_batch -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! The requests are those of `replay_corpus`, cut at 384 tokens: one of every scenario in turn, or
//! those of one kind of text. A drafter is forgotten between two of them. How often drafts are right
//! is counted; every time is a model's, so tokens per second are `[ESTIMATE]`: of the two lines through
//! what main has timed, the one fitted to batches of 2 to 8 streams (`BatchCosts::device`) and the one of
//! whole steps (`BatchCosts::measured`; docs/V2_SPEC_TREE.md §2.6 has both). `--seed N` redraws the
//! simulated MTP drafter, and `--fitted` takes the one that is as good at copies as the baseline's logs
//! have it.
use std::process::ExitCode;

use sparkplug_spec::batch::{Ask, BatchConfig, BatchCosts, Coordinator, Depth, Entry, Packing, Plan};
use sparkplug_spec::offer::{Chain, Source, MAX_WINDOW_DRAFTS};
use sparkplug_spec::replay::{replay_batch, BatchReport, Request, StandIn};
use sparkplug_spec::{DrafterPool, HybridConfig, MtpBeside, SpecError};

mod corpus;
use corpus::{each, table, traffic, Input, Scenario};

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
    /// Programs in the order of the streams, each as deep as its rows pay for.
    Priced,
}

const PLANNERS: [Planner; 6] =
    [Planner::Mtp(2), Planner::Mtp(1), Planner::Uncoordinated, Planner::Coordinated(Packing::Uniform), Planner::Coordinated(Packing::Ragged), Planner::Priced];

fn window(source: Source, tokens: &[u32]) -> Chain {
    let mut w = Chain { source, drafts: tokens.len(), ..Chain::NONE };
    w.tokens[..tokens.len()].copy_from_slice(tokens);
    w
}

impl Planner {
    fn plan(self, c: &mut Coordinator, asks: &[Ask<'_>], plan: &mut Plan) -> Result<(), SpecError> {
        let depth = match self {
            Planner::Coordinated(_) | Planner::Priced => return c.plan(asks, plan),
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

fn measure(traffic: &[Vec<Request<'_>>], runs: &[Run], mtp: StandIn, threads: usize) -> Vec<BatchReport> {
    each(
        runs,
        threads,
        |_| 1,
        |run| {
            let pool = DrafterPool::new(run.cfg.streams, HybridConfig::default()).unwrap();
            let mut c = Coordinator::new(pool, run.cfg).unwrap();
            replay_batch(&mut c, &traffic[run.traffic], Some(mtp), |c, asks, plan| run.planner.plan(c, asks, plan)).unwrap()
        },
    )
}

fn cfg(streams: usize, planner: Planner, costs: BatchCosts) -> BatchConfig {
    let (packing, depth) = match planner {
        Planner::Coordinated(packing) => (packing, Depth::Searched),
        Planner::Priced => (Packing::Uniform, Depth::Priced),
        _ => (Packing::Uniform, Depth::Searched),
    };
    BatchConfig { packing, depth, costs, ..BatchConfig::new(streams) }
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
    let [two, one, uncoordinated, uniform, ragged, priced] = of else { unreachable!("one run of every planner") };
    let own = format!("{:.1} | {:.1} | {:.1}", two.tok_s(), one.tok_s(), uncoordinated.tok_s());
    format!("{own} | {} | {} | {}", gain(priced, alone), gain(uniform, alone), gain(ragged, alone))
}

const RATES: [&str; 10] = ["", "MTP, K = 2", "MTP, K = 1", "uncoordinated", "by row price", "Δ", "uniform", "Δ", "ragged", "Δ"];

fn print(all: &[Scenario], mtp: StandIn, threads: usize) {
    let mut kinds: Vec<&str> = all.iter().map(|s| s.kind).collect();
    kinds.dedup();
    let mut requests = vec![traffic(&all.iter().collect::<Vec<_>>(), 400, BUDGET)];
    requests.extend(kinds.iter().map(|k| traffic(&all.iter().filter(|s| s.kind == *k).collect::<Vec<_>>(), 160, BUDGET)));

    let costs = [("the line of batches", BatchCosts::device()), ("the line of whole steps", BatchCosts::measured())];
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
    let (mut input, mut mtp, mut seed) = (Input::default(), StandIn::LIVE, 0);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} takes a value"));
        match arg.as_str() {
            "--seed" => seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
            "--fitted" => mtp = StandIn::FITTED,
            _ if input.take(&arg, &mut value)? => {}
            _ => return Err(format!("usage: replay_batch {} [--seed N] [--fitted]", Input::USAGE)),
        }
    }
    let (mut tokenizers, source) = input.load()?;
    for tok in &mut tokenizers {
        let all = source.scenarios(64, tok);
        println!("# Tokenizer `{}`: {source}; {} scenarios", tok.name(), all.len());
        print(&all, mtp.seeded(seed), input.threads);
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

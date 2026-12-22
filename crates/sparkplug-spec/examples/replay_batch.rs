//! What drafts are worth to a batch over the replay corpus (docs/V2_LOOKUP_ACCEPTANCE.md §7): concurrent
//! requests on the engine, whose own code picks the windows (docs/ADRs/ADR-003), with the stock MTP drafter
//! alone and with the hybrid drafter beside it.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --features engine --example replay_batch -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! The requests are those of `replay_corpus`, cut at 384 tokens: one of every scenario in turn, or those of
//! one kind of text. How often a copy is right is counted. The MTP drafter is a stand-in, fitted to the
//! baseline's logs, or with `--live` one that is as good at copies as elsewhere; `--seed N` redraws it. Every
//! time is the engine's table of step costs, the line of ADR-003 (`--line`) or a file that `tools/step_sim
//! --json` wrote (`--step-costs`): tokens per second are `[ESTIMATE]`.
use std::process::ExitCode;

mod corpus;

#[cfg(feature = "engine")]
mod replayed {
    use sparkplug_core::engine::{KPolicy, StepCosts};
    use sparkplug_spec::engine::factory;
    use sparkplug_spec::replay::{replay_engine, BatchReport, Request, StandIn, Steps};
    use sparkplug_spec::{HybridConfig, HybridDrafter};

    use super::corpus::{each, table, traffic, Costs, Input, Scenario};

    /// Tokens a request emits at most.
    const BUDGET: usize = 384;
    const STREAMS: [usize; 5] = [1, 2, 4, 8, 16];

    /// `(who drafts, whether the host does, whether the engine picks the K, the most drafts the host writes)`.
    type Drafts = (&'static str, bool, bool, u8);

    const DRAFTS: [Drafts; 7] = [
        ("MTP, fixed K", false, false, 2),
        ("MTP", false, true, 2),
        ("hybrid, fixed K", true, false, 7),
        ("hybrid", true, true, 7),
        ("up to 5 drafts", true, true, 5),
        ("up to 3", true, true, 3),
        ("up to 2", true, true, 2),
    ];
    /// Of these, what every other is compared with, and the one that `--drafter hybrid` stands for.
    const MTP: usize = 1;
    const HYBRID: usize = 3;

    /// `drafts` for `streams` requests at a time of one kind of traffic.
    #[derive(Clone, Copy)]
    struct Run {
        traffic: usize,
        streams: usize,
        drafts: Drafts,
    }

    fn measure(run: &Run, traffic: &[Vec<Request<'_>>], mtp: StandIn, costs: StepCosts) -> BatchReport {
        let (_, by_host, priced, host_k) = run.drafts;
        let host = by_host.then(|| factory(HybridDrafter::new(HybridConfig { max_drafts: host_k as usize, ..Default::default() }).unwrap()));
        let engine = Steps::new(run.streams, host.as_ref(), costs);
        let policy = if priced { engine.policy } else { KPolicy::Fixed };
        replay_engine(&Steps { host_k, policy, ..engine }, &traffic[run.traffic], mtp).unwrap()
    }

    /// The rate of a run, and what it gains over the MTP drafter alone.
    fn gain(r: &BatchReport, alone: &BatchReport) -> String {
        format!("{:.1} ({:+.1} %)", r.tok_s(), 100.0 * (r.tok_s() / alone.tok_s() - 1.0))
    }

    fn print(all: &[Scenario], mtp: StandIn, costs: StepCosts, threads: usize) {
        let mut kinds: Vec<&str> = all.iter().map(|s| s.kind).collect();
        kinds.dedup();
        let mut requests = vec![traffic(&all.iter().collect::<Vec<_>>(), 400, BUDGET)];
        // The mixed traffic has one of every scenario in turn.
        let kind_of: Vec<&str> = (0..requests[0].len()).map(|i| all[i % all.len()].kind).collect();
        requests.extend(kinds.iter().map(|k| traffic(&all.iter().filter(|s| s.kind == *k).collect::<Vec<_>>(), 160, BUDGET)));
        let runs: Vec<Run> = (0..requests.len())
            .flat_map(|traffic| STREAMS.into_iter().flat_map(move |streams| DRAFTS.map(|drafts| Run { traffic, streams, drafts })))
            .collect();
        let reports = each(&runs, threads, |r| if r.traffic == 0 { 2 } else { 1 }, |r| measure(r, &requests, mtp, costs));
        let of_kind: Vec<Vec<&[BatchReport]>> = reports.chunks(DRAFTS.len() * STREAMS.len()).map(|of| of.chunks(DRAFTS.len()).collect()).collect();

        let columns: Vec<&str> = [""].into_iter().chain(DRAFTS.iter().map(|d| d.0)).collect();
        table("Tokens per second of all streams, all kinds of text [ESTIMATE]", &columns);
        for (streams, r) in STREAMS.iter().zip(&of_kind[0]) {
            println!("| c{streams} | {} |", r.iter().map(|x| gain(x, &r[MTP])).collect::<Vec<_>>().join(" | "));
        }
        table(
            "What a step runs, all kinds of text",
            &["", "drafts", "ms", "tokens per stream", "programs", "mean K", "copies", "accepted", "MTP windows", "accepted", "MTP on demand"],
        );
        for (streams, r) in STREAMS.iter().zip(&of_kind[0]) {
            for ((name, ..), x) in DRAFTS.iter().zip(*r) {
                let steps = (x.steps * *streams as u64) as f64;
                println!(
                    "| c{streams} | {name} | {:.1} | {:.2} | {:.2} | {:.2} | {:.0} % | {:.0} % | {:.0} % | {:.0} % | {:.2} |",
                    x.step_ms(),
                    x.emitted() as f64 / steps,
                    x.programs as f64 / x.steps as f64,
                    x.mean_k(),
                    100.0 * x.lookup.steps as f64 / steps,
                    100.0 * x.lookup.acceptance_rate(),
                    100.0 * x.mtp.steps as f64 / steps,
                    100.0 * x.mtp.acceptance_rate(),
                    x.on_demand as f64 / x.steps as f64,
                );
            }
        }
        let columns: Vec<String> = STREAMS.iter().map(|n| format!("c{n}")).collect();
        let columns: Vec<&str> = [""].into_iter().chain(columns.iter().map(String::as_str)).collect();
        table("Tokens per second with the hybrid drafter by kind of text, and what it gains over the MTP drafter alone [ESTIMATE]", &columns);
        for (kind, of) in ["all kinds"].iter().chain(&kinds).zip(&of_kind) {
            println!("| {kind} | {} |", of.iter().map(|r| gain(&r[HYBRID], &r[MTP])).collect::<Vec<_>>().join(" | "));
        }
        table("Tokens per second of one stream among streams of all kinds, and what they gain [ESTIMATE]", &columns);
        for kind in &kinds {
            // From the first token of its requests to their last.
            let rate = |x: &BatchReport| {
                let of = x.served.iter().filter(|s| kind_of[s.request] == *kind);
                let (tokens, ms) = of.fold((0, 0.0), |(tokens, ms), s| (tokens + s.tokens, ms + s.ms));
                tokens as f64 * 1e3 / ms
            };
            let cell = |r: &&[BatchReport]| format!("{:.1} ({:+.1} %)", rate(&r[HYBRID]), 100.0 * (rate(&r[HYBRID]) / rate(&r[MTP]) - 1.0));
            println!("| {kind} | {} |", of_kind[0].iter().map(cell).collect::<Vec<_>>().join(" | "));
        }
    }

    pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
        let (mut input, mut costs, mut mtp, mut seed) = (Input::default(), Costs::default(), StandIn::FITTED, 0);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or(format!("{arg} takes a value"));
            match arg.as_str() {
                "--seed" => seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
                "--live" => mtp = StandIn::LIVE,
                _ if input.take(&arg, &mut value)? || costs.take(&arg, &mut value)? => {}
                _ => return Err(format!("usage: replay_batch {} {} [--seed N] [--live]", Input::USAGE, Costs::USAGE)),
            }
        }
        let (mut tokenizers, source) = input.load()?;
        for tok in &mut tokenizers {
            let all = source.scenarios(64, tok);
            println!("# Tokenizer `{}`: {source}; {} scenarios", tok.name(), all.len());
            print(&all, mtp.seeded(seed), costs.of, input.threads);
            println!();
        }
        Ok(())
    }
}

#[cfg(not(feature = "engine"))]
mod replayed {
    pub fn run(_: impl Iterator<Item = String>) -> Result<(), String> {
        Err("the engine picks the windows: run it with `--features engine`".into())
    }
}

fn main() -> ExitCode {
    match replayed::run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

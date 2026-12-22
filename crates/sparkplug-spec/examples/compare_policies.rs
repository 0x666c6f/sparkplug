//! The two planners that pick the windows of a batch, over the same requests and at the same step times
//! (ADR-003): the engine's (`sparkplug_core::engine::batch`), whose own code runs here, and the coordinator
//! ([`sparkplug_spec::batch`]), whose search the engine has taken over. MTP drafts alone are what either has
//! to beat.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --features engine --example compare_policies -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! The requests are those of `replay_batch`: one of every scenario in turn, cut at 384 tokens. How often a
//! copy is right is counted. The MTP drafter is a stand-in (`--live` for the one that is as good at copies
//! as elsewhere), and every time is the engine's table of step costs or, with `--line`, the line of ADR-003, or
//! with `--step-costs FILE` one that `tools/step_sim --json` wrote: tokens per second are `[ESTIMATE]`.
use std::process::ExitCode;

mod corpus;

#[cfg(feature = "engine")]
mod compared {
    use sparkplug_core::arch::Drafter;
    use sparkplug_core::engine::{CostLine, HostDrafterFactory, KPolicy, StepCosts};
    use sparkplug_spec::batch::{BatchConfig, BatchCosts, Coordinator, Depth, ProgramTimes};
    use sparkplug_spec::engine::{factory, step_costs};
    use sparkplug_spec::replay::{replay_batch, replay_engine, BatchReport, Request, StandIn, Steps};
    use sparkplug_spec::{hybrid, DrafterPool, HybridConfig, HybridDrafter};

    use super::corpus::{each, table, traffic, Input, Scenario};

    /// Tokens a request emits at most.
    const BUDGET: usize = 384;
    const STREAMS: [usize; 4] = [1, 4, 8, 16];

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Policy {
        /// MTP drafts alone: two a slot up to three slots and one above, or as many as pay.
        Fixed,
        Alone,
        /// The engine beside the hybrid drafter. `kept`: a request gets the drafter of one that has ended, as the
        /// engine lends them, and not a new one.
        Engine {
            kept: bool,
        },
        /// The coordinator: with its search or by the price of a row, and with MTP drafts on demand.
        Coordinator {
            depth: Depth,
            on_demand: bool,
        },
    }

    const POLICIES: [(&str, Policy); 7] = [
        ("MTP, fixed K", Policy::Fixed),
        ("MTP, engine", Policy::Alone),
        ("engine", Policy::Engine { kept: true }),
        ("fresh drafters", Policy::Engine { kept: false }),
        ("coordinator, price of a row", Policy::Coordinator { depth: Depth::Priced, on_demand: false }),
        ("search", Policy::Coordinator { depth: Depth::Searched, on_demand: false }),
        ("search, on demand", Policy::Coordinator { depth: Depth::Searched, on_demand: true }),
    ];

    /// The table as the coordinator reads it.
    fn times(c: &StepCosts) -> &'static ProgramTimes {
        let of = |entries: usize, window: usize, drafter: usize| {
            let drafter = match drafter {
                0 => Drafter::Off,
                1 => Drafter::Track,
                n => Drafter::Draft(n as u8 - 1),
            };
            c.program_ms(1 + entries, 1 + window, drafter)
        };
        Box::leak(Box::new(std::array::from_fn(|e| std::array::from_fn(|w| std::array::from_fn(|d| of(e, w, d))))))
    }

    /// The table for a stream that has a program to itself, as the hybrid drafter goes by it.
    fn alone(c: &StepCosts) -> hybrid::StepCosts {
        let ms = |window, drafter| c.program_ms(1, window, drafter);
        let draft_ms = ms(3, Drafter::Draft(2)) - ms(3, Drafter::Draft(1));
        hybrid::StepCosts {
            window_ms: std::array::from_fn(|k| ms(1 + k, Drafter::Off)),
            draft_ms,
            track_ms: ms(3, Drafter::Track) - ms(3, Drafter::Off),
            behind_ms: draft_ms,
            ..hybrid::StepCosts::default()
        }
    }

    #[derive(Clone, Copy)]
    struct Run {
        traffic: usize,
        policy: Policy,
        streams: usize,
    }

    fn measure(run: &Run, traffic: &[Vec<Request<'_>>], mtp: StandIn, costs: &StepCosts, times: &'static ProgramTimes) -> BatchReport {
        let requests = &traffic[run.traffic];
        let engine = |host: Option<HostDrafterFactory>, policy: KPolicy, kept: bool| {
            let steps = Steps { policy, kept, ..Steps::new(run.streams, host.as_ref(), costs.clone()) };
            replay_engine(&steps, requests, mtp).unwrap()
        };
        let priced = KPolicy::Priced(costs.clone());
        match run.policy {
            Policy::Fixed => engine(None, KPolicy::Fixed, true),
            Policy::Alone => engine(None, priced, true),
            Policy::Engine { kept } => engine(Some(factory(HybridDrafter::new(HybridConfig::default()).unwrap())), priced, kept),
            Policy::Coordinator { depth, on_demand } => {
                let hybrid = HybridConfig { costs: alone(costs), ..HybridConfig::default() };
                let costs = BatchCosts { times: Some(times), ..BatchCosts::device() };
                let cfg = BatchConfig { depth, on_demand, costs, ..BatchConfig::new(run.streams) };
                let mut c = Coordinator::new(DrafterPool::new(run.streams, hybrid).unwrap(), cfg).unwrap();
                replay_batch(&mut c, requests, Some(mtp), Coordinator::plan).unwrap()
            }
        }
    }

    fn print(all: &[Scenario], mtp: StandIn, costs: &StepCosts, threads: usize) {
        let mut kinds: Vec<&str> = all.iter().map(|s| s.kind).collect();
        kinds.dedup();
        let mut requests = vec![traffic(&all.iter().collect::<Vec<_>>(), 400, BUDGET)];
        // The mixed traffic has one of every scenario in turn.
        let kind_of: Vec<&str> = (0..requests[0].len()).map(|i| all[i % all.len()].kind).collect();
        requests.extend(kinds.iter().map(|k| traffic(&all.iter().filter(|s| s.kind == *k).collect::<Vec<_>>(), 160, BUDGET)));
        let mut runs = vec![];
        for traffic in 0..requests.len() {
            for streams in STREAMS {
                runs.extend(POLICIES.map(|(_, policy)| Run { traffic, policy, streams }));
            }
        }
        let times = times(costs);
        let reports = each(&runs, threads, |r| if r.traffic == 0 { 2 } else { 1 }, |r| measure(r, &requests, mtp, costs, times));
        let mut rows = reports.chunks(POLICIES.len());
        let columns: Vec<&str> = [""].into_iter().chain(POLICIES.iter().map(|p| p.0)).collect();
        for of in ["all kinds"].iter().chain(&kinds) {
            table(&format!("Tokens per second, {of} [ESTIMATE]"), &columns);
            for streams in STREAMS {
                let r = rows.next().unwrap();
                // Beside MTP drafts as the engine makes them today.
                let cell = |x: &BatchReport| format!("{:.1} ({:+.1} %)", x.tok_s(), 100.0 * (x.tok_s() / r[1].tok_s() - 1.0));
                println!("| c{streams} | {} |", r.iter().map(cell).collect::<Vec<_>>().join(" | "));
            }
        }
        for streams in STREAMS.iter().filter(|s| **s > 1) {
            let r = &reports[STREAMS.iter().position(|s| s == streams).unwrap() * POLICIES.len()..][..POLICIES.len()];
            table(&format!("Tokens per second of a stream among {streams} of all kinds [ESTIMATE]"), &columns);
            for kind in &kinds {
                let rate = |x: &BatchReport| {
                    let of = x.served.iter().filter(|s| kind_of[s.request] == *kind);
                    let (tokens, ms) = of.fold((0, 0.0), |(tokens, ms), s| (tokens + s.tokens, ms + s.ms));
                    tokens as f64 * 1e3 / ms
                };
                let cell = |x: &BatchReport| format!("{:.1} ({:+.1} %)", rate(x), 100.0 * (rate(x) / rate(&r[1]) - 1.0));
                println!("| {kind} | {} |", r.iter().map(cell).collect::<Vec<_>>().join(" | "));
            }
        }
        table(
            "What the steps run, all kinds",
            &["", "policy", "ms", "tokens per stream", "programs", "mean K", "copies", "accepted", "MTP windows", "accepted", "on demand"],
        );
        for (streams, r) in STREAMS.iter().zip(reports.chunks(POLICIES.len())) {
            for ((name, _), x) in POLICIES.iter().zip(r) {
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
    }

    pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
        let (mut input, mut mtp, mut seed, mut costs) = (Input::default(), StandIn::FITTED, 0, StepCosts::default());
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or(format!("{arg} takes a value"));
            match arg.as_str() {
                "--seed" => seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
                "--live" => mtp = StandIn::LIVE,
                "--line" => costs = CostLine::default().costs()?,
                "--step-costs" => {
                    let path = value()?;
                    costs = step_costs(&std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?)?;
                }
                _ if input.take(&arg, &mut value)? => {}
                _ => return Err(format!("usage: compare_policies {} [--seed N] [--live] [--line | --step-costs FILE]", Input::USAGE)),
            }
        }
        let (mut tokenizers, source) = input.load()?;
        for tok in &mut tokenizers {
            let all = source.scenarios(64, tok);
            println!("# Tokenizer `{}`: {source}; {} scenarios", tok.name(), all.len());
            print(&all, mtp.seeded(seed), &costs, input.threads);
            println!();
        }
        Ok(())
    }
}

#[cfg(not(feature = "engine"))]
mod compared {
    pub fn run(_: impl Iterator<Item = String>) -> Result<(), String> {
        Err("one of the rules is the engine's: run it with `--features engine`".into())
    }
}

fn main() -> ExitCode {
    match compared::run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

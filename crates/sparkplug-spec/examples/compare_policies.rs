//! The two rules that pick the windows of a batch, over the same requests and at the same step times
//! (ADR-003): the engine's (`sparkplug_core::engine::k`), whose own code runs here, and the coordinator's
//! ([`sparkplug_spec::batch`]). MTP drafts alone are what either has to beat.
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
    use sparkplug_core::engine::{CostLine, HostDrafter, HostDrafterFactory, MtpWindow, StepCosts};
    use sparkplug_spec::batch::{BatchConfig, BatchCosts, Coordinator, Depth, ProgramTimes};
    use sparkplug_spec::engine::{factory, step_costs};
    use sparkplug_spec::replay::{replay_batch, replay_engine, BatchReport, Request, StandIn, Steps};
    use sparkplug_spec::{hybrid, DrafterPool, HybridConfig, HybridDrafter, TokenId};

    use super::corpus::{each, table, traffic, Input, Scenario};

    /// Tokens a request emits at most.
    const BUDGET: usize = 384;
    const STREAMS: [usize; 4] = [1, 4, 8, 16];

    /// What the rows of a program have to be worth at least.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Worth {
        /// What its slots do in the next steps: a token a step while they copy.
        Next,
        /// What the last programs brought, a program counting so much once the next one is through.
        Last(f64),
        /// What its slots would do with the MTP drafter alone.
        Mtp,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Policy {
        /// MTP drafts alone: two a slot up to three slots and one above, or as many as pay.
        Fixed,
        Alone,
        /// The engine's rule beside the hybrid drafter, which goes by the line of its own or by the table, and
        /// says how sure it is of its drafts or leaves that to the engine's averages.
        Engine {
            own_line: bool,
            sure: bool,
            /// Above eight streams, those with the most use for deep windows share a program, or those that
            /// waited longest.
            by_depth: bool,
            worth: Worth,
            /// A request gets the drafter of one that has ended, as the engine lends them.
            kept: bool,
        },
        /// The coordinator: with its search or by the price of a row, and with MTP drafts on demand.
        Coordinator {
            depth: Depth,
            on_demand: bool,
        },
    }

    const fn sure(by_depth: bool, worth: Worth, kept: bool) -> Policy {
        Policy::Engine { own_line: false, sure: true, by_depth, worth, kept }
    }

    const POLICIES: [(&str, Policy); 16] = [
        ("MTP, fixed K", Policy::Fixed),
        ("MTP, engine", Policy::Alone),
        ("engine, as it is", Policy::Engine { own_line: true, sure: false, by_depth: false, worth: Worth::Next, kept: false }),
        ("one table", Policy::Engine { own_line: false, sure: false, by_depth: false, worth: Worth::Next, kept: false }),
        ("and chances", sure(false, Worth::Next, false)),
        ("drafters kept", sure(false, Worth::Next, true)),
        ("worth: last 10", sure(false, Worth::Last(0.9), false)),
        ("worth: last 33", sure(false, Worth::Last(0.97), false)),
        ("worth: last 100", sure(false, Worth::Last(0.99), false)),
        ("worth: MTP", sure(false, Worth::Mtp, false)),
        ("by depth", sure(true, Worth::Next, false)),
        ("by depth, last 10", sure(true, Worth::Last(0.9), false)),
        ("by depth, MTP", sure(true, Worth::Mtp, false)),
        ("coordinator, rows", Policy::Coordinator { depth: Depth::Priced, on_demand: false }),
        ("coordinator, search", Policy::Coordinator { depth: Depth::Searched, on_demand: false }),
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

    /// One that does not say how sure it is of its drafts.
    #[derive(Clone)]
    struct Unsure(HybridDrafter);

    impl HostDrafter for Unsure {
        fn begin(&mut self, prompt: &[TokenId]) {
            HostDrafter::begin(&mut self.0, prompt);
        }
        fn extend(&mut self, emitted: &[TokenId]) {
            HostDrafter::extend(&mut self.0, emitted);
        }
        fn propose(&mut self, out: &mut [TokenId]) -> usize {
            HostDrafter::propose(&mut self.0, out)
        }
        fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
            self.0.propose_beside(mtp, out)
        }
        fn mtp_drafts(&mut self, most: u8) -> u8 {
            HostDrafter::mtp_drafts(&mut self.0, most)
        }
        fn mtp_on_demand(&mut self, most: u8) -> u8 {
            HostDrafter::mtp_on_demand(&mut self.0, most)
        }
        fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
            HostDrafter::observe(&mut self.0, drafted, accepted, refused);
        }
        fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
            HostDrafter::observe_mtp(&mut self.0, drafted, accepted, refused);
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
        let hybrid = HybridConfig { costs: alone(costs), ..HybridConfig::default() };
        let engine = |host: Option<HostDrafterFactory>, goes_by: Option<StepCosts>, by_depth: bool, worth: Worth, kept: bool| {
            let steps = Steps {
                streams: run.streams,
                step_batch: 8,
                step_rows: 24,
                mtp_k: 2,
                host_k: if host.is_some() { 7 } else { 2 },
                goes_by,
                full_k: 3,
                by_depth,
                floor: if let Worth::Last(memory) = worth { memory } else { 0.0 },
                beside_mtp: worth == Worth::Mtp,
                kept,
                host: host.as_ref(),
                costs: costs.clone(),
            };
            replay_engine(&steps, requests, mtp).unwrap()
        };
        match run.policy {
            Policy::Fixed => engine(None, None, false, Worth::Next, false),
            Policy::Alone => engine(None, Some(costs.clone()), false, Worth::Next, false),
            Policy::Engine { own_line, sure, by_depth, worth, kept } => {
                let proto = HybridDrafter::new(if own_line { HybridConfig::default() } else { hybrid }).unwrap();
                let host = if sure { factory(proto) } else { factory(Unsure(proto)) };
                engine(Some(host), Some(costs.clone()), by_depth, worth, kept)
            }
            Policy::Coordinator { depth, on_demand } => {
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

//! The best K by kind of text (docs/V2_LOOKUP_ACCEPTANCE.md §7): what every bound on the drafts of a window is
//! worth to 1, 4 and 8 streams that all write one kind of text, and what the engine makes of it, which runs a
//! row where its draft is right more often than the row costs (docs/ADRs/ADR-003).
//!
//! ```text
//! cargo run --release -p sparkplug-spec --features engine --example replay_rows -- --rev b4a27b1 --tekken path/to/tekken.json
//! cargo run --release -p sparkplug-spec --features engine --example replay_rows -- --text a_quality_run.json --tekken path/to/tekken.json
//! ```
//!
//! The texts are those of `replay_corpus`, grouped by what a request asks for; requests made of the
//! repository are cut at 384 tokens, and what the model itself wrote is taken whole. How often drafts are
//! right is counted, but for the MTP drafter's: it has two stand-ins, one as good on every text and one
//! fitted to the baseline's logs, which is better where the text copies itself. Every time is the engine's
//! table of step costs, the line of ADR-003 (`--line`) or a file (`--step-costs`), so tokens per second, of all
//! streams together, are `[ESTIMATE]`. `--seed N` redraws the stand-ins.
use std::process::ExitCode;

mod corpus;

#[cfg(feature = "engine")]
mod replayed {
    use sparkplug_core::engine::k::MAX_DRAFTS;
    use sparkplug_core::engine::{KPolicy, StepCosts};
    use sparkplug_spec::engine::factory;
    use sparkplug_spec::replay::{replay_engine, BatchReport, Request, StandIn, Steps};
    use sparkplug_spec::{HybridConfig, HybridDrafter};

    use super::corpus::{each, table, traffic, Costs, Input, Scenario, Source};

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
    enum K {
        /// None, and no drafter runs.
        None,
        /// So many of the MTP drafter's.
        Mtp(u8),
        /// Up to so many, a copy's where the text copies and the MTP drafter's elsewhere, whatever they cost.
        UpTo(u8),
        /// As many as the engine finds worth their rows.
        Priced,
    }

    const KS: [K; 11] = [K::None, K::Mtp(1), K::Mtp(2), K::UpTo(1), K::UpTo(2), K::UpTo(3), K::UpTo(4), K::UpTo(5), K::UpTo(6), K::UpTo(7), K::Priced];

    #[derive(Clone, Copy)]
    struct Run<'a> {
        requests: &'a [Request<'a>],
        streams: usize,
        k: K,
        costs: StepCosts,
        mtp: StandIn,
    }

    impl Run<'_> {
        fn report(&self) -> BatchReport {
            let (mtp_k, host_k) = match self.k {
                K::None => (0, 0),
                K::Mtp(k) => (k, 0),
                K::UpTo(k) => (k.min(2), k),
                K::Priced => (2, MAX_DRAFTS as u8),
            };
            let proto = HybridConfig { max_drafts: host_k.max(1) as usize, ..Default::default() };
            let host = (host_k > 0).then(|| factory(HybridDrafter::new(proto).unwrap()));
            let engine = Steps::new(self.streams, host.as_ref(), self.costs);
            // A K that is given holds whatever the slots of a program.
            let policy = if self.k == K::Priced { engine.policy } else { KPolicy::Fixed };
            replay_engine(&Steps { mtp_k, host_k, policy, full_k: self.streams, ..engine }, self.requests, self.mtp).unwrap()
        }
    }

    /// The index of the largest rate of `of`.
    fn best(of: &[BatchReport]) -> usize {
        (0..of.len()).max_by(|&a, &b| of[a].tok_s().total_cmp(&of[b].tok_s())).expect("there are some")
    }

    fn print(all: &[Scenario], whole: bool, seed: u64, costs: StepCosts, threads: usize) {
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
        let stand_ins = [("as the logs of the baseline have it", StandIn::FITTED), ("as good on every text", StandIn::LIVE)];
        let mut runs = vec![];
        for (_, mtp) in stand_ins {
            for requests in &requests {
                for streams in STREAMS {
                    runs.extend(KS.map(|k| Run { requests, streams, k, costs, mtp: mtp.seeded(seed) }));
                }
            }
        }
        let emitted = |r: &Run<'_>| r.requests.iter().map(|q| q.tokens.len() - q.prompt_tokens).sum();
        let reports = each(&runs, threads, emitted, Run::report);
        let mut reports = reports.chunks(KS.len());
        for (stand_in, _) in stand_ins {
            let rows: Vec<Vec<&[BatchReport]>> = kinds.iter().map(|_| STREAMS.iter().map(|_| reports.next().unwrap()).collect()).collect();
            println!("\n# The MTP drafter {stand_in} [ESTIMATE]");
            let head = ["", "c", "no drafts", "MTP alone", "K ≤ 1", "K ≤ 2", "K ≤ 3", "K ≤ 4", "K ≤ 5", "K ≤ 6", "K ≤ 7", "the engine's", "its mean K"];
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
                    println!("| {kind} | {streams} | {:.1} | {alone} | {} | {:.1} | {:.2} |", r[0].tok_s(), bounds.join(" | "), r[10].tok_s(), r[10].mean_k());
                }
            }
            table(
                "The best K, and what the engine gains over the MTP drafter alone",
                &["", "c1: best K", "the engine's mean K", "gain", "c4: best K", "mean K", "gain", "c8: best K", "mean K", "gain"],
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

    pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
        let (mut input, mut costs, mut seed) = (Input::default(), Costs::default(), 0);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or(format!("{arg} takes a value"));
            match arg.as_str() {
                "--seed" => seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
                _ if input.take(&arg, &mut value)? || costs.take(&arg, &mut value)? => {}
                _ => return Err(format!("usage: replay_rows {} {} [--seed N]", Input::USAGE, Costs::USAGE)),
            }
        }
        let (mut tokenizers, source) = input.load()?;
        for tok in &mut tokenizers {
            let all = source.scenarios(64, tok);
            println!("Tokenizer `{}`: {source}; {} scenarios", tok.name(), all.len());
            print(&all, matches!(source, Source::Written(_)), seed, costs.of, input.threads);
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

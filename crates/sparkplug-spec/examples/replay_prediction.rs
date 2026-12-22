//! What a request gains that says what its answer will be (docs/V2_SPEC_TREE.md §3.6): 1, 4 and 8 streams
//! of requests that all have a prediction, beside the same requests without one, with that of another
//! request, and with the answer itself, which nobody has but which is the most a prediction can be worth.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_prediction -- --rev d2bea75 --tekken path/to/tekken.json
//! cargo run --release -p sparkplug-spec --example replay_prediction -- --text run1.json --text run2.json --tekken path/to/tekken.json
//! ```
//!
//! Out of the repository, a client that asks for an edit expects the text as it was. Out of what the model
//! wrote, one that asks a question again expects the answer it got before: every answer to a question
//! that an earlier file answers too, alike or not. Requests made of the repository are cut at 1,024 tokens.
//!
//! What came of a prediction is counted, and so is what lookup drafts are accepted with. The MTP drafter
//! has a stand-in that is fitted to the baseline's logs, and every time goes by one of the two fits to what
//! main has timed, the batch fit or the line (docs/V2_SPEC_TREE.md §2.6): tokens per second, of all streams
//! together, are `[ESTIMATE]`. `--seed N` redraws the stand-in.
use std::process::ExitCode;

use sparkplug_spec::batch::{Ask, BatchConfig, BatchCosts, Coordinator, Depth, Plan};
use sparkplug_spec::replay::{replay_batch, replay_hybrid, BatchReport, HybridReport, Request, StandIn};
use sparkplug_spec::{DrafterPool, HybridConfig, HybridDrafter, SpecError};

mod corpus;
use corpus::{each, table, Input, Scenario, Seq, PREDICTED};

const STREAMS: [usize; 3] = [1, 4, 8];
/// Tokens that a request made of the repository emits at most, and the fewest requests of a run.
const BUDGET: usize = 1_024;
const REQUESTS: usize = 48;

/// Who drafts, and what the request has said.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Told {
    /// The MTP drafter drafts alone, at its best depth.
    MtpAlone(usize),
    /// Lookup beside it, over the prompt and what was emitted.
    Nothing,
    Prediction,
    /// The prediction of another request.
    Another,
    Answer,
}

const TOLD: [Told; 6] = [Told::MtpAlone(1), Told::MtpAlone(2), Told::Nothing, Told::Prediction, Told::Another, Told::Answer];

#[derive(Clone, Copy)]
struct Run<'a> {
    of: &'a Scenario,
    budget: usize,
    streams: usize,
    told: Told,
    costs: BatchCosts,
    mtp: StandIn,
}

impl<'a> Run<'a> {
    fn requests(&self) -> Vec<Request<'a>> {
        let seqs = &self.of.seqs;
        // The other request is far away: neighbours may be edits of the same file.
        let prediction = |i: usize, q: &'a Seq| match self.told {
            Told::MtpAlone(_) | Told::Nothing => &[][..],
            Told::Prediction => &q.prediction[..],
            Told::Another => &seqs[(i + seqs.len() / 2) % seqs.len()].prediction[..],
            Told::Answer => &q.tokens[q.prompt..],
        };
        let request = |i: usize| {
            let q = &seqs[i % seqs.len()];
            Request { prediction: prediction(i, q), ..Request::new(q.cut(self.budget), q.prompt) }
        };
        (0..seqs.len().max(REQUESTS)).map(request).collect()
    }

    fn report(&self) -> BatchReport {
        let cfg = BatchConfig { costs: self.costs, ..BatchConfig::new(self.streams) };
        let cfg = match self.told {
            Told::MtpAlone(k) => BatchConfig { depth: Depth::Full, max_window_rows: 1 + k, ..cfg },
            _ => cfg,
        };
        let mut c = Coordinator::new(DrafterPool::new(self.streams, HybridConfig::default()).unwrap(), cfg).unwrap();
        let plan = |c: &mut Coordinator, asks: &[Ask<'_>], plan: &mut Plan| -> Result<(), SpecError> {
            if !matches!(self.told, Told::MtpAlone(_)) {
                return c.plan(asks, plan);
            }
            c.plan(&asks.iter().map(|a| Ask { lease: None, ..*a }).collect::<Vec<_>>(), plan)
        };
        replay_batch(&mut c, &self.requests(), Some(self.mtp), plan).unwrap()
    }
}

/// One request after the other with the drafter to itself: without the predictions, with each in front of
/// its prompt like any other text, and with each as what comes next.
fn places(s: &Scenario, budget: usize, mtp: StandIn) -> [f64; 3] {
    let mut d = HybridDrafter::new(HybridConfig::default()).unwrap();
    [0, 1, 2].map(|place| {
        let mut report = HybridReport::default();
        for (i, q) in s.seqs.iter().enumerate() {
            let prompt = &q.tokens[..q.prompt];
            d.reset();
            match place {
                0 => d.begin(prompt),
                1 => d.begin(&[&q.prediction, prompt].concat()),
                _ => {
                    d.begin(prompt);
                    d.predict(&q.prediction);
                }
            }
            replay_hybrid(&mut d, q.cut(budget), q.prompt, Some(mtp.of_request(i)), &mut report).unwrap();
        }
        report.tok_s()
    })
}

fn print(all: &[Scenario], whole: bool, seed: u64, threads: usize) {
    let budget = if whole { usize::MAX } else { BUDGET };
    let fits = [("the batch fit", BatchCosts::device()), ("the line", BatchCosts::measured())];
    let mut runs = vec![];
    for (_, costs) in fits {
        for of in all {
            for streams in STREAMS {
                runs.extend(TOLD.map(|told| Run { of, budget, streams, told, costs, mtp: StandIn::FITTED.seeded(seed) }));
            }
        }
    }
    let emitted = |r: &Run<'_>| r.of.seqs.iter().map(|q| q.cut(r.budget).len() - q.prompt).sum();
    let reports = each(&runs, threads, emitted, Run::report);

    let head = ["", "requests", "tokens emitted", "copied from the prediction", "from another's", "tokens predicted", "of them accepted"];
    table("What came of the predictions", &head);
    let per_scenario = STREAMS.len() * TOLD.len();
    for (s, r) in all.iter().zip(reports.chunks(per_scenario)) {
        let share = |n: u64, of: u64| 100.0 * n as f64 / of.max(1) as f64;
        let (emitted, came) = (r[3].emitted(), r[3].predicted);
        let predicted = came.accepted + came.rejected;
        println!(
            "| {} | {} | {emitted} | {:.1} % | {:.1} % | {predicted} | {:.1} % |",
            s.name,
            s.seqs.len().max(REQUESTS),
            share(came.accepted, emitted),
            share(r[4].predicted.accepted, emitted),
            share(came.accepted, predicted),
        );
    }
    let places = each(all, threads, Scenario::tokens, |s| places(s, budget, StandIn::FITTED.seeded(seed)));
    table(
        "Where a prediction is put: tokens per second of one stream, steps on the line [ESTIMATE]",
        &["", "no prediction", "in front of the prompt, like any text", "as what comes next"],
    );
    for (s, [none, text, next]) in all.iter().zip(places) {
        println!("| {} | {none:.1} | {text:.1} | {next:.1} |", s.name);
    }
    let mut reports = reports.chunks(TOLD.len());
    for (fit, _) in fits {
        println!("\n# Steps on {fit} [ESTIMATE]");
        table(
            "Tokens per second by what the request says",
            &["", "c", "MTP alone", "lookup, no prediction", "a prediction", "gain", "another's", "loss", "the answer itself", "gain", "drafts per window"],
        );
        for s in all {
            for streams in STREAMS {
                let r = reports.next().expect("every run has a report");
                let rate = |i: usize| r[i].tok_s();
                let gain = |i: usize| 100.0 * (rate(i) / rate(2) - 1.0);
                println!(
                    "| {} | {streams} | {:.1} | {:.1} | {:.1} | {:+.1} % | {:.1} | {:+.1} % | {:.1} | {:+.1} % | {:.2} |",
                    s.name,
                    rate(0).max(rate(1)),
                    rate(2),
                    rate(3),
                    gain(3),
                    rate(4),
                    gain(4),
                    rate(5),
                    gain(5),
                    r[3].mean_k(),
                );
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
            _ => return Err(format!("usage: replay_prediction {} [--seed N]", Input::USAGE)),
        }
    }
    let (mut tokenizers, source) = input.load()?;
    for tok in &mut tokenizers {
        let all = source.predicted(64, tok);
        println!("Tokenizer `{}`: {source}\n", tok.name());
        for s in &all {
            println!("- {}: {}", s.name, PREDICTED.iter().find(|p| p.0 == s.name).map_or("", |p| p.2));
        }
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

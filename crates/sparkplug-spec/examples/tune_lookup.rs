//! What the settings of the lookup drafter are worth over the replay corpus
//! (docs/V2_LOOKUP_ACCEPTANCE.md §5): the hash index against a suffix automaton, the n-gram orders
//! and the shortest match drafted from, which occurrence is copied, how far a search goes, what
//! else the drafts are weighed by, and where the priors come from.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example tune_lookup -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! The scenarios, the tokenizers and the simulated MTP drafter are those of `replay_corpus`. Tokens
//! per step at every match are `[MEASURED-CPU-REPLAY]`: counted, whatever a step costs. Tokens per
//! second are `[ESTIMATE]`: the step model's, beside the simulated drafter. Every figure is the
//! geometric mean over the scenarios, so that none counts for more because it is longer.
use std::process::ExitCode;

use sparkplug_spec::acceptance::{Kind, Priors};
use sparkplug_spec::automaton::Occurrence;
use sparkplug_spec::lookup::{Calibrator, LookupCandidate, LookupConfig, LookupIndex, LEN_BUCKETS};
use sparkplug_spec::offer::{Copies, Evidence, MAX_WINDOW_DRAFTS};
use sparkplug_spec::replay::{replay_hybrid, replay_with, HybridReport, ReplayConfig, SimulatedMtp};
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupMatch, SuffixAutomaton, TokenId};

mod corpus;
use corpus::{each, geomean, load, scenarios, tokenizers, Scenario};

const USAGE: &str = "usage: tune_lookup [--rev REV] [--tekken PATH] [--threads N]";
/// The bounds on a window: one more entry in the state ring than version 1 has, and the control block's 8 rows.
const ROOMS: [usize; 2] = [3, 7];

/// Something that says what followed an earlier occurrence of the current suffix.
trait Finder {
    fn begin(&mut self, prompt: &[TokenId]);
    fn extend(&mut self, tokens: &[TokenId]);
    /// The length of the match, 0 without one, and what followed it.
    fn find(&mut self, out: &mut [TokenId]) -> u32;
}

/// The hash index: the most recent of the longest matches, or what most of them were followed by.
struct Index {
    index: LookupIndex,
    majority: bool,
}

impl Finder for Index {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.index.clear();
        self.index.extend(prompt);
    }

    fn extend(&mut self, tokens: &[TokenId]) {
        self.index.extend(tokens);
    }

    fn find(&mut self, out: &mut [TokenId]) -> u32 {
        let Some(mut m) = self.index.longest_match() else { return 0 };
        if self.majority {
            let mut best = [LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 }];
            self.index.candidates(&mut best);
            (m.source, m.distance) = (best[0].source, self.index.len() - best[0].source);
        }
        self.index.continuation(&m, out);
        m.len
    }
}

impl Finder for SuffixAutomaton {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.clear();
        Finder::extend(self, prompt);
    }

    fn extend(&mut self, tokens: &[TokenId]) {
        tokens.iter().for_each(|&t| self.push(t).expect("as large as the longest sequence"));
    }

    fn find(&mut self, out: &mut [TokenId]) -> u32 {
        let Some(m) = self.longest_match() else { return 0 };
        self.continuation(&m, out);
        m.len
    }
}

/// Tokens per step when every step drafts `room` tokens behind any match of `min` or more.
fn every_match(s: &Scenario, room: usize, min: u32, finder: &mut dyn Finder) -> f64 {
    let (mut steps, mut emitted) = (0u64, 0u64);
    for q in &s.seqs {
        finder.begin(&q.tokens[..q.prompt]);
        let mut at = q.prompt;
        while at < q.tokens.len() {
            let next = &q.tokens[at..];
            let mut out = [0; MAX_WINDOW_DRAFTS];
            let room = room.min(next.len() - 1);
            let n = if finder.find(&mut out[..room]) >= min { room } else { 0 };
            let held = out[..n].iter().zip(next).take_while(|(a, b)| a == b).count();
            finder.extend(&next[..=held]);
            (steps, emitted, at) = (steps + 1, emitted + held as u64 + 1, at + held + 1);
        }
    }
    emitted as f64 / steps as f64
}

/// Positions of the emitted text where the longest match of an index that examines `max_chain`
/// occurrences is as long as the automaton's, as far as the index measures, and all of them.
fn same_length(s: &Scenario, longest: usize, max_chain: u32) -> (u64, u64) {
    let cfg = LookupConfig { max_chain, ..Default::default() };
    let (mut index, mut all) = (LookupIndex::new(cfg).unwrap(), SuffixAutomaton::new(longest, Occurrence::Oldest).unwrap());
    let (mut same, mut positions) = (0, 0);
    for q in &s.seqs {
        Finder::begin(&mut all, &q.tokens[..q.prompt]);
        index.clear();
        index.extend(&q.tokens[..q.prompt]);
        for &t in &q.tokens[q.prompt..] {
            let len = |m: Option<LookupMatch>| m.map_or(0, |m| m.len.min(cfg.max_match));
            same += u64::from(len(index.longest_match()) == len(all.longest_match()));
            positions += 1;
            index.push(t);
            Finder::extend(&mut all, &[t]);
        }
    }
    (same, positions)
}

/// The hybrid drafter over the sequences of a scenario in turn, as one engine slot serves its
/// requests, beside the simulated MTP drafter. `afresh`: what it learned is forgotten in between.
fn hybrid(s: &Scenario, cfg: HybridConfig, afresh: bool) -> (HybridReport, f64) {
    let mut d = HybridDrafter::new(cfg).unwrap();
    let mut r = HybridReport::default();
    for (i, q) in s.seqs.iter().enumerate() {
        if afresh {
            d.reset();
        }
        d.begin(&q.tokens[..q.prompt]);
        replay_hybrid(&mut d, &q.tokens, q.prompt, Some(SimulatedMtp { seed: i as u64, ..SimulatedMtp::LIVE }), &mut r).unwrap();
    }
    let x = d.copies().index().stats();
    (r, x.chain_steps as f64 / x.searches.max(1) as f64)
}

/// `LookupDrafter` under the fixed policy, drafting behind matches of `min` tokens or more:
/// tokens per step, and tokens per second beside the MTP drafter at its mean.
fn fixed(s: &Scenario, room: usize, min: u32) -> (f64, f64) {
    let model = ReplayConfig { max_drafts: room, min_match: min, ..ReplayConfig::new(1) };
    let mut d = model.drafter().unwrap();
    let (mut steps, mut emitted, mut ms) = (0, 0, 0.0);
    let resume_ms = model.step_ms(0) + 2.0 * model.draft_step_ms();
    for q in &s.seqs {
        d.begin(&q.tokens[..q.prompt]);
        let r = replay_with(&mut d, &q.tokens, &ReplayConfig { prompt_tokens: q.prompt, ..model }).unwrap();
        (steps, emitted) = (steps + r.steps, emitted + r.emitted);
        ms += r.emitted as f64 * 1e3 / r.blended_tok_s_without_on_demand(19.31, 2.054, model.draft_step_ms(), resume_ms);
    }
    (emitted as f64 / steps as f64, emitted as f64 * 1e3 / ms)
}

/// `(accepted, verified)` drafts of each kind: at every step every chain on offer is compared with
/// the text, and the step emits what the best of them had right and one token more.
fn counts(s: &Scenario) -> Vec<(f64, f64)> {
    let mut n = vec![(0.0, 0.0); Kind::COUNT];
    let mut copies = Copies::new(LookupConfig::default(), Evidence::default(), Priors::default()).unwrap();
    for q in &s.seqs {
        copies.clear();
        copies.extend(&q.tokens[..q.prompt]);
        let mut at = q.prompt;
        while at < q.tokens.len() {
            let next = &q.tokens[at..];
            let mut most = 0;
            copies.offer();
            for (chain, kinds) in copies.offered().iter().zip(copies.kinds()) {
                for (i, ((draft, kind), token)) in chain.tokens.iter().zip(kinds).zip(next).enumerate() {
                    n[kind.index()].1 += 1.0;
                    if draft != token {
                        break;
                    }
                    n[kind.index()].0 += 1.0;
                    most = most.max(i + 1);
                }
            }
            let step = (most + 1).min(next.len());
            copies.extend(&next[..step]);
            at += step;
        }
    }
    n
}

/// The rate of each kind over the scenarios of `of`: every scenario weighs the same, less where it
/// has few drafts of the kind. A kind that hardly occurs keeps what the length of the match says.
fn fit(of: &[&Vec<(f64, f64)>]) -> Priors {
    let by_length = by_length();
    Priors(std::array::from_fn(|k| {
        let seen: Vec<(f64, f64)> = of.iter().map(|n| n[k]).filter(|n| n.1 >= 10.0).collect();
        if seen.iter().map(|n| n.1).sum::<f64>() < 30.0 {
            return by_length.0[k];
        }
        let weight = |verified: f64| verified / (verified + 50.0);
        (seen.iter().map(|n| weight(n.1) * n.0 / n.1).sum::<f64>() / seen.iter().map(|n| weight(n.1)).sum::<f64>()) as f32
    }))
}

/// Priors that go by the length of the match alone, as [`LookupDrafter`] has them.
fn by_length() -> Priors {
    let prior = Calibrator::default().prior;
    let matched = Kind::COUNT - 3 - 3 * LEN_BUCKETS;
    Priors(std::array::from_fn(|k| if k < matched { prior[k % LEN_BUCKETS] } else { 0.4 }))
}

struct Bench<'a> {
    all: &'a [Scenario],
    threads: usize,
}

impl Bench<'_> {
    fn every_match(&self, min: u32, finder: impl Fn() -> Box<dyn Finder> + Sync) -> [f64; 2] {
        let r = each(self.all, self.threads, |s| ROOMS.map(|room| every_match(s, room, min, &mut *finder())));
        [0, 1].map(|k| geomean(r.iter().map(|r| r[k])))
    }

    /// Tokens per second at both bounds, and occurrences examined per search.
    fn hybrid(&self, cfg: HybridConfig, afresh: bool) -> ([f64; 2], f64) {
        let r = each(self.all, self.threads, |s| ROOMS.map(|max_drafts| hybrid(s, HybridConfig { max_drafts, ..cfg }, afresh)));
        ([0, 1].map(|k| geomean(r.iter().map(|r| r[k].0.tok_s()))), r.iter().map(|r| r[1].1).sum::<f64>() / r.len() as f64)
    }
}

fn table(title: &str, columns: &[&str]) {
    println!("\n## {title}\n\n| {} |", columns.join(" | "));
    println!("|---|{}", "---:|".repeat(columns.len() - 1));
}

fn print_finders(b: &Bench<'_>, longest: usize) {
    let cfg = LookupConfig { orders: [2, 4, 8, 0], ..Default::default() };
    table("What is copied, at every match of two tokens or more [MEASURED-CPU-REPLAY]", &["finder", "K ≤ 3: tokens per step", "K ≤ 7: tokens per step"]);
    let index = |majority| b.every_match(2, move || Box::new(Index { index: LookupIndex::new(cfg).unwrap(), majority }));
    let automaton = |follow| b.every_match(2, move || Box::new(SuffixAutomaton::new(longest, follow).unwrap()));
    for (name, [three, seven]) in [
        ("index: the most recent of the longest matches", index(false)),
        ("index: what most of the longest matches were followed by", index(true)),
        ("automaton: the most recent of the longest matches", automaton(Occurrence::Newest)),
        ("automaton: the first of the longest matches", automaton(Occurrence::Oldest)),
    ] {
        println!("| {name} | {three:.3} | {seven:.3} |");
    }
    println!("\nThe index's match is as long as the automaton's, up to 64 tokens:\n");
    for max_chain in [8, 32] {
        let same = each(b.all, b.threads, |s| same_length(s, longest, max_chain));
        let (same, all) = same.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        println!("- examining {max_chain} occurrences per order, at {same} of {all} positions ({:.2} %)", 100.0 * same as f64 / all as f64);
    }
}

fn print_orders(b: &Bench<'_>) {
    let columns = ["orders", "bytes", "K ≤ 3: tokens per step at every match", "K ≤ 7", "K ≤ 3: hybrid, tok/s [ESTIMATE]", "K ≤ 7"];
    table("n-gram orders", &columns);
    for orders in [[1, 2, 4, 8], [1, 2, 4, 0], [1, 3, 8, 0], [2, 4, 8, 0], [2, 4, 8, 16], [2, 0, 0, 0], [3, 5, 8, 0], [4, 8, 0, 0], [8, 0, 0, 0]] {
        let lookup = LookupConfig { orders, ..Default::default() };
        let [a3, a7] = b.every_match(1, || Box::new(Index { index: LookupIndex::new(lookup).unwrap(), majority: false }));
        let ([h3, h7], _) = b.hybrid(HybridConfig { lookup, ..Default::default() }, false);
        let used: Vec<u8> = orders.into_iter().filter(|&o| o > 0).collect();
        println!("| {used:?} | {} | {a3:.3} | {a7:.3} | {h3:.1} | {h7:.1} |", LookupIndex::new(lookup).unwrap().memory_bytes());
    }
    let columns = ["shortest match", "K ≤ 3: tokens per step", "tok/s [ESTIMATE]", "K ≤ 7: tokens per step", "tok/s [ESTIMATE]"];
    table("The shortest match a drafter that does not weigh its drafts should take", &columns);
    for min in [1, 2, 3, 4, 6, 8, 12] {
        let r = each(b.all, b.threads, |s| ROOMS.map(|room| fixed(s, room, min)));
        let of = |k: usize| (geomean(r.iter().map(|r| r[k].0)), geomean(r.iter().map(|r| r[k].1)));
        let (three, seven) = (of(0), of(1));
        println!("| {min} | {:.3} | {:.1} | {:.3} | {:.1} |", three.0, three.1, seven.0, seven.1);
    }
}

fn print_limits(b: &Bench<'_>) {
    table("How far a search goes", &["occurrences per order", "longest match measured", "examined per search", "K ≤ 3: hybrid, tok/s [ESTIMATE]", "K ≤ 7"]);
    for (max_chain, max_match) in [(1, 64), (2, 64), (4, 64), (8, 64), (16, 64), (32, 64), (1024, 64), (8, 16), (8, 32), (8, 255)] {
        let lookup = LookupConfig { max_chain, max_match, ..Default::default() };
        let ([h3, h7], examined) = b.hybrid(HybridConfig { lookup, ..Default::default() }, false);
        println!("| {max_chain} | {max_match} | {examined:.2} | {h3:.1} | {h7:.1} |");
    }
}

fn print_evidence(b: &Bench<'_>) {
    table("What the drafts are weighed by besides length and agreement", &["evidence", "K ≤ 3: hybrid, tok/s [ESTIMATE]", "K ≤ 7"]);
    for (name, marks, resume) in [("nothing", false, false), ("marks", true, false), ("copies that broke", false, true), ("both", true, true)] {
        let ([h3, h7], _) = b.hybrid(HybridConfig { evidence: Evidence { marks, resume }, ..Default::default() }, false);
        println!("| {name} | {h3:.1} | {h7:.1} |");
    }
}

fn print_priors(b: &Bench<'_>) {
    let n = each(b.all, b.threads, counts);
    let columns = ["priors", "K ≤ 3: carried over, tok/s [ESTIMATE]", "K ≤ 7", "K ≤ 3: every request afresh", "K ≤ 7"];
    table("Priors, and what a drafter that starts over loses", &columns);
    for (name, priors) in [("by length alone", by_length()), ("the corpus's, as built", Priors::CORPUS)] {
        let [carried, afresh] = [false, true].map(|afresh| b.hybrid(HybridConfig { priors, ..Default::default() }, afresh).0);
        println!("| {name} | {:.1} | {:.1} | {:.1} | {:.1} |", carried[0], carried[1], afresh[0], afresh[1]);
    }
    // Each scenario under what the scenarios of the other kinds of text say.
    let held_out = |afresh: bool| {
        let r = each(b.all, b.threads, |s| {
            let others: Vec<&Vec<(f64, f64)>> = b.all.iter().zip(&n).filter(|(o, _)| o.kind != s.kind).map(|(_, n)| n).collect();
            ROOMS.map(|max_drafts| hybrid(s, HybridConfig { priors: fit(&others), max_drafts, ..Default::default() }, afresh).0.tok_s())
        });
        [0, 1].map(|k| geomean(r.iter().map(|r| r[k])))
    };
    let [carried, afresh] = [held_out(false), held_out(true)];
    println!("| from the other kinds of text | {:.1} | {:.1} | {:.1} | {:.1} |", carried[0], carried[1], afresh[0], afresh[1]);

    println!("\n## Acceptance by kind of draft, every scenario with the same weight [MEASURED-CPU-REPLAY]\n");
    println!("| kind | mark | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ | drafts |\n|---|---|{}", "---:|".repeat(8));
    let fitted = fit(&n.iter().collect::<Vec<_>>());
    let verified = |k: usize| n.iter().map(|n| n[k].1).sum::<f64>();
    let marks = ["new", "copied", "changed"];
    for (row, first) in (0..Kind::COUNT - 3 - 3 * LEN_BUCKETS).step_by(LEN_BUCKETS).enumerate() {
        let kind = ["one occurrence, or a later draft", "unanimous", "majority", "minority"][row / 3];
        print_row(kind, marks[row % 3], (first..first + LEN_BUCKETS).map(|k| (fitted.0[k], verified(k))));
    }
    let replaced = Kind::COUNT - 3 - 3 * LEN_BUCKETS;
    for (m, mark) in marks.iter().enumerate() {
        print_row("behind the change", mark, std::iter::once((fitted.0[replaced + m], verified(replaced + m))));
    }
    for (m, mark) in marks.iter().enumerate() {
        let first = replaced + 3 + m * LEN_BUCKETS;
        print_row("resumed, by one more than came back", mark, (first..first + LEN_BUCKETS).map(|k| (fitted.0[k], verified(k))));
    }
}

/// Rates by bucket of match length, a dash where fewer than 30 drafts were seen.
fn print_row(kind: &str, mark: &str, cells: impl Iterator<Item = (f32, f64)> + Clone) {
    let mut rates: Vec<String> = cells.clone().map(|(rate, n)| if n < 30.0 { "–".into() } else { format!("{rate:.2}") }).collect();
    rates.resize(LEN_BUCKETS, String::new());
    println!("| {kind} | {mark} | {} | {:.0} |", rates.join(" | "), cells.map(|c| c.1).sum::<f64>());
}

fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut rev, mut tekken, mut threads) = ("HEAD".to_string(), None, 8);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} takes a value\n{USAGE}"));
        match arg.as_str() {
            "--rev" => rev = value()?,
            "--tekken" => tekken = Some(value()?),
            "--threads" => threads = value()?.parse().map_err(|_| "--threads takes a number")?,
            _ => return Err(USAGE.into()),
        }
    }
    let mut tokenizers = tokenizers(tekken.as_deref())?;
    let corpus = load(&rev)?;
    for tok in &mut tokenizers {
        let all = scenarios(&corpus, 64, tok);
        let sequences = || all.iter().flat_map(|s| &s.seqs);
        let longest = sequences().map(|q| q.tokens.len()).max().unwrap_or(2);
        println!(
            "# Tokenizer `{}`, revision `{}`: {} scenarios, {} sequences of up to {longest} tokens",
            tok.name(),
            corpus.rev,
            all.len(),
            sequences().count()
        );
        let b = Bench { all: &all, threads };
        print_finders(&b, longest);
        print_orders(&b);
        print_limits(&b);
        print_evidence(&b);
        print_priors(&b);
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

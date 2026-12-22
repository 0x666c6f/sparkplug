//! Lookup acceptance on the repository's own text (docs/V2_LOOKUP_ACCEPTANCE.md): code, JSON,
//! answers grounded in documents, and prose, made of the files of `crates/**/*.rs` and
//! `docs/**/*.md` at a git revision and of its history, replayed through the drafters the engine
//! runs. Or on what the model itself wrote (§4.6 there).
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_corpus
//! cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json
//! cargo run --release -p sparkplug-spec --example replay_corpus -- --text a_quality_run.json --text math=answers.jsonl
//! ```
//!
//! Every sequence is teacher-forced: the text after its prompt stands for what the model emits,
//! and a draft is accepted exactly when it is the next token of that text — the equality rule of
//! verification, exact for any model that would emit this text. No model and no device are
//! involved, which sets what the numbers are:
//!
//! - `[MEASURED-CPU-REPLAY]`: what the text accepts of lookup drafts. Counted, not modelled.
//! - `[ESTIMATE]`: everything in ms or tokens per second, and everything that depends on the MTP
//!   drafter. A step costs what main has timed, a line of 12.75 ms and 1.913 ms per row
//!   (`StepCosts::measured`, docs/V2_SPEC_TREE.md §2.6), the dearest price there is for a window of
//!   lookup drafts. `--costs fit` and `--costs model` have the two others, the batch fit and the step
//!   model. The drafter goes by the prices the steps take, or by those of `--go-by`: that is what
//!   prices that are off lose. The MTP drafter only the model can run: [`SimulatedMtp`] stands in for
//!   it at the acceptance `--mtp A1,A2` gives: `A1` of the first drafts, and `A2` of the second drafts
//!   behind a first one that is right. A rate counted over every second draft made is `A1 × A2`. What
//!   the hybrid drafter gains is against the MTP drafter alone over the same draws, so that the luck of
//!   the draws is in neither. `--seed N` makes other draws.
//!
//! The real drafter is right more often where the text copies itself, which is where lookup drafts are
//! right as well. A second table has a stand-in that is, fitted to what the baseline logged
//! ([`StandIn::FITTED`]): that is the gain to go by, and the first table has the most there can be.
//!
//! Two bounds on a window run over each scenario: `--k` drafts, and at most 3 of them, for which the
//! state ring grows by one entry of 28 MB a slot, where 7 take five. Each drafter serves the scenario's
//! sequences in turn, as an engine slot serves its requests.
//!
//! Tokenizers: `pieces` interns each piece of the Tekken v15 split pattern as one token (no piece
//! is ever two tokens, as in a vocabulary that holds every piece); `tiny` is the 512-token BPE of
//! the tiny fixture over the same pattern (most pieces are several tokens); `--tekken PATH` runs a
//! `tekken.json` of the real vocabulary instead of both.
use std::process::ExitCode;

use sparkplug_spec::batch::BatchCosts;
use sparkplug_spec::lookup::{LookupConfig, LEN_BUCKETS};
use sparkplug_spec::projection::{Head, StepModel};
use sparkplug_spec::replay::{next_token_hits, replay_hybrid_at, replay_mtp, replay_with, HybridReport, ReplayConfig, ReplayReport, SimulatedMtp, StandIn};
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupDrafter, StepCosts, MAX_ROWS};

mod corpus;
use corpus::{each, geomean, Input, Scenario, Seq};

const USAGE: &str = "[--k 1..7] [--mtp A1,A2] [--seed N] [--costs line|fit|model] [--go-by line|fit|model] [--only SCENARIO] [--conversations N]";

/// The shorter windows: one more entry in the state ring than version 1 has, and what the kernels of
/// this branch compute exactly. Main's take 7 drafts (docs/V2_SPEC_TREE.md §7.1).
const K_SHORT: usize = 3;

/// The shorter bound beside a bound of `k` drafts.
fn short(k: usize) -> usize {
    k.min(K_SHORT)
}

struct Args {
    input: Input,
    k: usize,
    mtp: SimulatedMtp,
    /// What a step takes, and what the hybrid drafter takes it to take where that is something else.
    costs: StepCosts,
    go_by: Option<StepCosts>,
    only: Option<String>,
    conversations: usize,
}

impl Args {
    /// Up to `k` drafts per window, and what a step of them costs.
    fn model(&self, k: usize) -> ReplayConfig {
        ReplayConfig { max_drafts: k, costs: Some(self.costs), ..ReplayConfig::new(1) }
    }
}

/// The three price lists of docs/V2_SPEC_TREE.md §2.6.
fn price_list(name: &str) -> Result<StepCosts, String> {
    match name {
        "line" => Ok(StepCosts::measured()),
        "fit" => Ok(BatchCosts::device().alone()),
        "model" => Ok(StepCosts::of(&StepModel::REFERENCE, Head::Screen)),
        other => Err(format!("a price list is line, fit or model, not {other}")),
    }
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args { input: Input::default(), k: 7, mtp: SimulatedMtp::LIVE, costs: StepCosts::measured(), go_by: None, only: None, conversations: 64 };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} takes a value"));
        match arg.as_str() {
            "--only" => a.only = Some(value()?),
            "--k" => a.k = value()?.parse().map_err(|_| "--k takes a number")?,
            "--mtp" => {
                let v = value()?;
                let rates: Option<Vec<f32>> = v.split(',').map(|a| a.parse().ok().filter(|a| (0.0..=1.0).contains(a))).collect();
                a.mtp.acceptance = rates
                    .and_then(|r| r.try_into().ok())
                    .ok_or("--mtp takes the acceptance of the first draft, and of the second where the first is right: 0.65,0.62")?;
            }
            "--seed" => a.mtp.seed = value()?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
            "--costs" => a.costs = price_list(&value()?)?,
            "--go-by" => a.go_by = Some(price_list(&value()?)?),
            "--conversations" => a.conversations = value()?.parse().map_err(|_| "--conversations takes a number")?,
            "-h" | "--help" => return Err(String::new()),
            _ if a.input.take(&arg, &mut value)? => {}
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if a.k == 0 || a.k > 7 {
        return Err("--k is 1 to 7: the drafts of one window".into());
    }
    Ok(a)
}

/// The two stand-ins for the MTP drafter: `mtp`, and the one fitted to the baseline's logs.
fn stand_ins(mtp: &SimulatedMtp) -> [StandIn; 2] {
    [(*mtp).into(), StandIn::FITTED.seeded(mtp.seed)]
}

/// Replays of one scenario under one bound on the lookup drafts of a window.
struct Bounded {
    /// Drafts whenever there is a match, as many as the window holds.
    every_match: ReplayReport,
    /// The hybrid drafter without MTP: windows as deep as they pay against plain steps.
    alone: HybridReport,
    /// The hybrid drafter beside the simulated MTP drafter, and beside the fitted one.
    beside: HybridReport,
    fitted: HybridReport,
    /// What ran before it: the lookup drafter, drafting only where it beats an MTP step.
    gate: ReplayReport,
}

/// Replays of one scenario, added up.
struct Totals {
    seqs: usize,
    prompt: u64,
    near: Bounded,
    full: Bounded,
    /// The simulated MTP drafter alone, over the draws the hybrid drafter had beside it, and the fitted one.
    mtp: HybridReport,
    mtp_fitted: HybridReport,
    /// `(matched, right, positions)` of the first draft, position by position.
    hits: (u64, u64, u64),
    /// Tokens per step of each sequence, drafting at every match with full windows, sorted.
    mean_a: Vec<f64>,
    /// Bytes and tokens of the sequences, prompts included.
    bytes: u64,
    tokens: u64,
}

fn add(a: &mut ReplayReport, b: &ReplayReport) {
    a.emitted += b.emitted;
    a.steps += b.steps;
    a.draft_steps += b.draft_steps;
    a.draft_tokens += b.draft_tokens;
    a.draft_ms += b.draft_ms;
    a.plain_ms += b.plain_ms;
    a.resumes += b.resumes;
    a.drafted += b.drafted;
    a.accepted += b.accepted;
    a.rows += b.rows;
    for d in 0..MAX_ROWS {
        a.drafted_by_depth[d] += b.drafted_by_depth[d];
        a.accepted_by_depth[d] += b.accepted_by_depth[d];
    }
    for (x, y) in a.by_match_len.iter_mut().zip(&b.by_match_len) {
        x.0 += y.0;
        x.1 += y.1;
    }
}

fn empty() -> ReplayReport {
    ReplayReport {
        emitted: 0,
        steps: 0,
        draft_steps: 0,
        draft_tokens: 0,
        draft_ms: 0.0,
        plain_ms: 0.0,
        resumes: 0,
        drafted: 0,
        accepted: 0,
        rows: 0,
        drafted_by_depth: [0; MAX_ROWS],
        accepted_by_depth: [0; MAX_ROWS],
        by_match_len: [(0, 0); LEN_BUCKETS],
    }
}

/// The stock MTP drafter alone, at K = 2 `[ESTIMATE]`.
#[derive(Clone, Copy)]
struct MtpAlone {
    tokens: f64,
    step_ms: f64,
}

impl MtpAlone {
    fn of(args: &Args) -> MtpAlone {
        let ([a, b], cfg) = (args.mtp.acceptance.map(f64::from), args.model(2));
        MtpAlone { tokens: 1.0 + a + a * b, step_ms: cfg.step_ms(2) + 2.0 * cfg.draft_step_ms() }
    }

    fn tok_s(&self) -> f64 {
        self.tokens * 1e3 / self.step_ms
    }
}

/// Each drafter runs over the scenario's sequences in turn, as one engine slot serves its requests:
/// the index starts afresh with each prompt, what was learned of acceptance carries over.
fn bounded(seqs: &[Seq], k: usize, args: &Args) -> Result<Bounded, String> {
    let e = |e: sparkplug_spec::SpecError| e.to_string();
    let model = args.model(k);
    // Beside MTP a step with lookup drafts also keeps the MTP block's KV rows, where they are not in its cost.
    let beside: Vec<f64> = (0..=k).map(|n| model.step_ms(n) + if n > 0 { model.draft_step_ms() } else { 0.0 }).collect();
    let mut every_match = LookupDrafter::new(model.lookup, k).map_err(e)?;
    let mut gate = LookupDrafter::new(model.lookup, k).map_err(e)?.economic_over(&beside, MtpAlone::of(args).tok_s()).map_err(e)?;
    let hybrid = || HybridDrafter::new(HybridConfig { max_drafts: k, costs: args.go_by.unwrap_or(args.costs), ..HybridConfig::default() }).map_err(e);
    let (mut alone, mut both, mut fitted) = (hybrid()?, hybrid()?, hybrid()?);
    let none = HybridReport::default();
    let mut b = Bounded { every_match: empty(), alone: none, beside: none, fitted: none, gate: empty() };
    for (i, s) in seqs.iter().enumerate() {
        let (prompt, cfg) = (&s.tokens[..s.prompt], ReplayConfig { prompt_tokens: s.prompt, ..model });
        for (d, into) in [(&mut every_match, &mut b.every_match), (&mut gate, &mut b.gate)] {
            d.begin(prompt);
            add(into, &replay_with(d, &s.tokens, &cfg).map_err(e)?);
        }
        let [live, logged] = stand_ins(&args.mtp).map(|m| Some(m.of_request(i)));
        for (d, mtp, into) in [(&mut alone, None, &mut b.alone), (&mut both, live, &mut b.beside), (&mut fitted, logged, &mut b.fitted)] {
            d.begin(prompt);
            replay_hybrid_at(&args.costs, d, &s.tokens, s.prompt, mtp, into).map_err(e)?;
        }
    }
    Ok(b)
}

fn measure(seqs: &[Seq], args: &Args) -> Result<Totals, String> {
    let k = args.k;
    let e = |e: sparkplug_spec::SpecError| e.to_string();
    let (near, full, none) = (bounded(seqs, short(k), args)?, bounded(seqs, k, args)?, HybridReport::default());
    let mut t = Totals { seqs: seqs.len(), prompt: 0, near, full, mtp: none, mtp_fitted: none, hits: (0, 0, 0), mean_a: vec![], bytes: 0, tokens: 0 };
    let cfg = args.model(k);
    let mut every_match = LookupDrafter::new(cfg.lookup, k).map_err(e)?;
    for (i, s) in seqs.iter().enumerate() {
        for (mtp, into) in stand_ins(&args.mtp).into_iter().zip([&mut t.mtp, &mut t.mtp_fitted]) {
            replay_mtp(&s.tokens, s.prompt, mtp.of_request(i), &args.costs, into).map_err(e)?;
        }
        every_match.begin(&s.tokens[..s.prompt]);
        t.mean_a.push(replay_with(&mut every_match, &s.tokens, &ReplayConfig { prompt_tokens: s.prompt, ..cfg }).map_err(e)?.mean_a());
        let (m, r, p) = next_token_hits(&s.tokens, s.prompt, cfg.lookup).map_err(e)?;
        t.hits = (t.hits.0 + m, t.hits.1 + r, t.hits.2 + p);
        t.prompt += s.prompt as u64;
        t.bytes += s.bytes as u64;
        t.tokens += s.tokens.len() as u64;
    }
    t.mean_a.sort_by(f64::total_cmp);
    Ok(t)
}

fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// `a` of `b` in percent.
fn pct(a: u64, b: u64) -> String {
    format!("{:.1} %", 100.0 * a as f64 / b.max(1) as f64)
}

/// The least and the largest of `v`.
fn range(v: impl Iterator<Item = f64> + Clone, digits: usize) -> String {
    let (lo, hi) = (v.clone().fold(f64::INFINITY, f64::min), v.fold(f64::NEG_INFINITY, f64::max));
    format!("{lo:.digits$} to {hi:.digits$}")
}

type Measured<'a> = Vec<(&'a str, &'a str, Totals)>;

/// What the text accepts of lookup drafts: at every match, then in the hybrid drafter's windows.
fn print_acceptance(measured: &Measured<'_>, tok: &str, k: usize) {
    println!("## Tokenizer `{tok}`: lookup drafts at every match [MEASURED-CPU-REPLAY]\n");
    println!("Tokens per step count the accepted drafts and the token the trunk adds.\n");
    println!("| kind | scenario | seqs | bytes per token | prompt tokens | emitted | next token: matched | right when matched | K ≤ {}: tokens per step | K ≤ {k}: tokens per step | p10 / p50 / p90 by sequence | coverage | accepted ÷ drafted |", short(k));
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|");
    for (name, kind, t) in measured {
        let f = &t.full.every_match;
        println!(
            "| {kind} | `{name}` | {} | {:.2} | {} | {} | {} | {} | {:.3} | {:.3} | {:.2} / {:.2} / {:.2} | {} | {:.3} |",
            t.seqs,
            t.bytes as f64 / t.tokens.max(1) as f64,
            t.prompt,
            f.emitted,
            pct(t.hits.0, t.hits.2),
            pct(t.hits.1, t.hits.0),
            t.near.every_match.mean_a(),
            f.mean_a(),
            quantile(&t.mean_a, 0.1),
            quantile(&t.mean_a, 0.5),
            quantile(&t.mean_a, 0.9),
            pct(f.draft_steps, f.steps),
            f.acceptance_rate(),
        );
    }
    println!("\n## Tokenizer `{tok}`: the hybrid drafter's windows, without MTP [MEASURED-CPU-REPLAY]\n");
    println!("Which windows it opens, and how deep, follows what a step costs; what they accept is the text's.\n");
    let columns = |k| format!("K ≤ {k}: tokens per step | steps with drafts | drafts per window | accepted ÷ drafted");
    println!("| kind | scenario | {} | {} |", columns(short(k)), columns(k));
    println!("|---|---|{}", "---:|".repeat(8));
    for (name, kind, t) in measured {
        let side = |r: &HybridReport| {
            let drafts = r.lookup.drafted as f64 / r.lookup.steps.max(1) as f64;
            format!("{:.3} | {} | {drafts:.2} | {:.3}", r.tokens_per_step(), pct(r.lookup.steps, r.steps()), r.lookup.acceptance_rate())
        };
        println!("| {kind} | `{name}` | {} | {} |", side(&t.near.alone), side(&t.full.alone));
    }
}

/// The hybrid drafter beside the simulated MTP drafter.
fn print_estimates(measured: &Measured<'_>, tok: &str, args: &Args) {
    let (k, mtp, cfg) = (args.k, MtpAlone::of(args), args.model(2));
    let alone = mtp.tok_s();
    println!("\n## Tokenizer `{tok}`: the hybrid drafter beside a simulated MTP drafter [ESTIMATE]\n");
    println!("Δ is against the MTP drafter alone over the same draws: {alone:.1} tok/s but for their luck. \"Gate\" is the drafter before it, `LookupDrafter::economic_over`, in an engine that makes no MTP drafts on demand; \"every match\" drafts whenever there is one. Both take the MTP drafter at its mean.\n");
    let columns = |k| format!("K ≤ {k}: lookup steps | tokens per lookup step | tokens per step | tok/s | Δ | gate, tok/s");
    println!("| kind | scenario | MTP alone, tok/s | {} | {} | every match, tok/s |", columns(short(k)), columns(k));
    println!("|---|---|{}", "---:|".repeat(14));
    // A step that resumes MTP: no drafts, and the two draft steps for the next one.
    let (upkeep, resume_ms) = (cfg.draft_step_ms(), cfg.step_ms(0) + 2.0 * cfg.draft_step_ms());
    let gate = |b: &Bounded| b.gate.blended_tok_s_without_on_demand(mtp.step_ms, mtp.tokens, upkeep, resume_ms);
    for (name, kind, t) in measured {
        let side = |b: &Bounded| {
            let r = &b.beside;
            let (share, rate) = (pct(r.lookup.steps, r.steps()), r.tok_s());
            let delta = 100.0 * (rate / t.mtp.tok_s() - 1.0);
            format!("{share} | {:.2} | {:.3} | {rate:.1} | {delta:+.1} % | {:.1}", r.lookup.tokens_per_step(), r.tokens_per_step(), gate(b))
        };
        let every = t.full.every_match.blended_tok_s_without_on_demand(mtp.step_ms, mtp.tokens, upkeep, resume_ms);
        println!("| {kind} | `{name}` | {:.1} | {} | {} | {every:.1} |", t.mtp.tok_s(), side(&t.near), side(&t.full));
    }
    print_fitted(measured, tok, k);
    print_grounded(measured, k);
    println!("\n## Tokenizer `{tok}`: by kind of text\n");
    let measure = |k| format!("K ≤ {k}: tokens per step at every match [MEASURED-CPU-REPLAY] | with MTP, tokens per step [ESTIMATE] | tok/s [ESTIMATE]");
    println!("| kind | scenarios | {} | {} |", measure(short(k)), measure(k));
    println!("|---|---:|{}", "---:|".repeat(6));
    let mut kinds: Vec<&str> = measured.iter().map(|m| m.1).collect();
    kinds.dedup();
    for kind in kinds {
        let of: Vec<&Totals> = measured.iter().filter(|m| m.1 == kind).map(|m| &m.2).collect();
        let side = |pick: fn(&Totals) -> &Bounded| {
            let b = of.iter().map(|t| pick(t));
            let (steps, both, rate) = (b.clone().map(|b| b.every_match.mean_a()), b.clone().map(|b| b.beside.tokens_per_step()), b.map(|b| b.beside.tok_s()));
            format!("{} | {} | {}", range(steps, 2), range(both, 2), range(rate, 1))
        };
        println!("| {kind} | {} | {} | {} |", of.len(), side(|t| &t.near), side(|t| &t.full));
    }
    let mean = |f: &dyn Fn(&Totals) -> f64| geomean(measured.iter().map(|m| f(&m.2)));
    println!(
        "\nGeometric mean over the {} scenarios, tok/s [ESTIMATE]: K ≤ {} {:.1} (gate {:.1}), K ≤ {k} {:.1} (gate {:.1}), MTP alone {:.1}.",
        measured.len(),
        short(k),
        mean(&|t| t.near.beside.tok_s()),
        mean(&|t| gate(&t.near)),
        mean(&|t| t.full.beside.tok_s()),
        mean(&|t| gate(&t.full)),
        mean(&|t| t.mtp.tok_s()),
    );
}

/// The same beside the fitted stand-in, which is good at copies itself.
fn print_fitted(measured: &Measured<'_>, tok: &str, k: usize) {
    let near = short(k);
    println!("\n## Tokenizer `{tok}`: beside the MTP drafter as the logs of the baseline have it, better at what the text copies [ESTIMATE]\n");
    println!("| kind | scenario | its drafts accepted | MTP alone, tok/s | K ≤ {near}: lookup steps | tok/s | Δ | K ≤ {k}: lookup steps | tok/s | Δ |");
    println!("|---|---|{}", "---:|".repeat(8));
    let gain = |r: &HybridReport, t: &Totals| 100.0 * (r.tok_s() / t.mtp_fitted.tok_s() - 1.0);
    for (name, kind, t) in measured {
        let side = |r: &HybridReport| format!("{} | {:.1} | {:+.1} %", pct(r.lookup.steps, r.steps()), r.tok_s(), gain(r, t));
        let accepted = pct(t.mtp_fitted.mtp.accepted, t.mtp_fitted.mtp.drafted);
        println!("| {kind} | `{name}` | {accepted} | {:.1} | {} | {} |", t.mtp_fitted.tok_s(), side(&t.near.fitted), side(&t.full.fitted));
    }
    let mean = |f: &dyn Fn(&Totals) -> f64| geomean(measured.iter().map(|m| f(&m.2)));
    println!(
        "\nGeometric mean, tok/s [ESTIMATE]: K ≤ {near} {:.1}, K ≤ {k} {:.1}, MTP alone {:.1}.",
        mean(&|t| t.near.fitted.tok_s()),
        mean(&|t| t.full.fitted.tok_s()),
        mean(&|t| t.mtp_fitted.tok_s()),
    );
}

/// What E-M2 of ADR-012 asks: whether lookup drafts bring 10 % over grounded work, less than 3 % being a no.
fn print_grounded(measured: &Measured<'_>, k: usize) {
    /// Edits of code, an answer that quotes, the arguments of a tool, and what of the model's own is like them.
    const GROUNDED: [&str; 7] = ["edit-rs", "blocks-rs", "chat-rename", "chat-follow-up", "chat-quote", "json-edits", "answer-json"];
    let of: Vec<_> = measured.iter().filter(|m| GROUNDED.contains(&m.0)).collect();
    if of.is_empty() {
        return;
    }
    let gain = |rates: fn(&Totals) -> (f64, f64)| {
        let over = |t: &Totals| rates(t).0 / rates(t).1;
        100.0 * (geomean(of.iter().map(|m| over(&m.2))) - 1.0)
    };
    let says = |k: usize, fitted: f64, most: f64| {
        let verdict = if fitted >= 10.0 { "GO" } else { ["between the two bars", "NO-GO"][usize::from(fitted < 3.0)] };
        format!("K ≤ {k} {fitted:+.1} % (at most {most:+.1} %), {verdict}")
    };
    println!(
        "\nE-M2, GO from +10 % and NO-GO below +3 %, the geometric mean over {} [ESTIMATE]: {}; {}.",
        of.iter().map(|m| format!("`{}`", m.0)).collect::<Vec<_>>().join(", "),
        says(short(k), gain(|t| (t.near.fitted.tok_s(), t.mtp_fitted.tok_s())), gain(|t| (t.near.beside.tok_s(), t.mtp.tok_s())),),
        says(k, gain(|t| (t.full.fitted.tok_s(), t.mtp_fitted.tok_s())), gain(|t| (t.full.beside.tok_s(), t.mtp.tok_s()))),
    );
}

fn print_depths(measured: &Measured<'_>, tok: &str, k: usize) {
    println!("\n## Tokenizer `{tok}`: acceptance by depth and by match length, at every match, K ≤ {k} [MEASURED-CPU-REPLAY]\n");
    let depths: Vec<String> = (1..=k).map(|d| format!("depth {d}")).collect();
    println!("| scenario | {} | match 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ |", depths.join(" | "));
    println!("|---|{}---:|---:|---:|---:|---:|---:|", "---:|".repeat(k));
    for (name, _, t) in measured {
        let f = &t.full.every_match;
        let by_depth: Vec<String> = (0..k)
            .map(|d| if f.drafted_by_depth[d] > 0 { format!("{:.2}", f.accepted_by_depth[d] as f64 / f.drafted_by_depth[d] as f64) } else { "–".into() })
            .collect();
        // The drafter takes no match of one token.
        let by_len: Vec<String> =
            f.by_match_len[1..].iter().map(|&(acc, ver)| if ver > 0 { format!("{:.2} ({ver})", acc as f64 / ver as f64) } else { "–".into() }).collect();
        println!("| `{name}` | {} | {} |", by_depth.join(" | "), by_len.join(" | "));
    }
    println!();
}

fn run(a: &Args) -> Result<(), String> {
    let (mut toks, source) = a.input.load()?;
    println!("Corpus: {source}.\n");
    let (lookup, model, alone) = (LookupConfig::default(), a.model(a.k), MtpAlone::of(a));
    println!(
        "Lookup index of {} tokens, orders {:?}. A step of one stream [ESTIMATE]: {:.2} ms at K = 0, {:.2} ms at K = {K_SHORT}, {:.2} ms at K = {}{}. MTP drafter simulated at {:.1} % and {:.1} %: alone {:.3} tokens per {:.2} ms step, {:.1} tok/s [ESTIMATE].\n",
        lookup.capacity,
        lookup.orders,
        model.step_ms(0),
        a.costs.window_ms[K_SHORT],
        model.step_ms(a.k),
        a.k,
        if model.draft_step_ms() > 0.0 { "" } else { ", what the MTP block does in it included" },
        100.0 * a.mtp.acceptance[0],
        100.0 * a.mtp.acceptance[1],
        alone.tokens,
        alone.step_ms,
        alone.tok_s(),
    );
    if let Some(g) = a.go_by.filter(|g| *g != a.costs) {
        println!(
            "The hybrid drafter goes by {:.2} ms at K = 0, {:.2} ms at K = {K_SHORT} and {:.2} ms at K = 7.\n",
            g.window_ms[0], g.window_ms[K_SHORT], g.window_ms[7]
        );
    }
    let mut scenarios = vec![];
    for tok in &mut toks {
        let mut all = source.scenarios(a.conversations, tok);
        all.retain(|s| a.only.as_deref().is_none_or(|o| o == s.name));
        if all.is_empty() {
            return Err("no such scenario".into());
        }
        let totals = each(&all, a.input.threads, Scenario::tokens, |s| measure(&s.seqs, a));
        let measured = all.iter().zip(totals).map(|(s, t)| Ok((s.name, s.kind, t?))).collect::<Result<Vec<_>, String>>()?;
        print_acceptance(&measured, tok.name(), a.k);
        print_estimates(&measured, tok.name(), a);
        print_depths(&measured, tok.name(), a.k);
        scenarios = all.iter().map(|s| (s.name, s.kind)).collect();
    }
    println!("Scenarios:\n");
    for (name, kind) in scenarios {
        println!("- `{name}` ({kind}): {}", source.what(name));
    }
    Ok(())
}

fn main() -> ExitCode {
    let a = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("{e}");
            }
            eprintln!("usage: replay_corpus {} {USAGE}", Input::USAGE);
            return ExitCode::from(2);
        }
    };
    match run(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

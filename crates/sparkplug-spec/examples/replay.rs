//! Replays a recorded token sequence against the lookup drafter (docs/V2_SPEC_TREE.md §8).
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay -- transcript.txt --prompt 5633
//! cargo run --release -p sparkplug-spec --example replay -- --synthetic records --economic
//! ```
//!
//! The file holds the token ids of one sequence, prompt first, separated by white space or
//! commas; `-` reads standard input. The acceptance is measured on that sequence. The tokens per
//! second are the step model's and so an estimate; no device is involved.
use std::io::Read;
use std::process::ExitCode;

use sparkplug_spec::lookup::{LookupConfig, LEN_BUCKETS};
use sparkplug_spec::projection::{Head, StepModel, LINK};
use sparkplug_spec::replay::{next_token_hits, replay, synth, DraftPolicy, ReplayConfig};
use sparkplug_spec::TokenId;

const USAGE: &str =
    "usage: replay (<file> | - | --synthetic quoting|records|code|prose) [--prompt N] [--k 1..63] [--economic] [--full-head] [--tp2] [--capacity TOKENS]";

/// The MTP drafter of version 1, live: 2.054 tokens per step of 19.31 ms (SPEC.md §4.3), or of
/// 12.18 ms at TP = 2 (ADR-009).
const MTP_TOKENS: f64 = 2.054;
const MTP_STEP_MS: [f64; 2] = [19.31, 12.18];

struct Args {
    source: Option<String>,
    synthetic: Option<String>,
    prompt: Option<usize>,
    k: usize,
    economic: bool,
    full_head: bool,
    tp2: bool,
    capacity: usize,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a =
        Args { source: None, synthetic: None, prompt: None, k: 7, economic: false, full_head: false, tp2: false, capacity: LookupConfig::default().capacity };
    let number = |flag: &str, v: Option<String>| v.and_then(|v| v.parse::<usize>().ok()).ok_or(format!("{flag} takes a number"));
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--synthetic" => a.synthetic = Some(args.next().ok_or("--synthetic takes a name")?),
            "--prompt" => a.prompt = Some(number("--prompt", args.next())?),
            "--k" => a.k = number("--k", args.next())?,
            "--capacity" => a.capacity = number("--capacity", args.next())?,
            "--economic" => a.economic = true,
            "--full-head" => a.full_head = true,
            "--tp2" => a.tp2 = true,
            "-h" | "--help" => return Err(String::new()),
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            _ if a.source.is_some() => return Err("one sequence at a time".into()),
            _ => a.source = Some(arg),
        }
    }
    if a.source.is_some() == a.synthetic.is_some() {
        return Err("give a file, `-` or --synthetic".into());
    }
    Ok(a)
}

fn load(a: &Args) -> Result<(Vec<TokenId>, usize), String> {
    if let Some(name) = &a.synthetic {
        let (tokens, prompt) = match name.as_str() {
            "quoting" => synth::quoting(1, 2_000, 40, 48, 0.0),
            "records" => synth::records(2, 60, 8),
            "code" => synth::code(3, 600),
            "prose" => synth::prose(4, 5_000),
            other => return Err(format!("no synthetic sequence named {other}")),
        };
        return Ok((tokens, a.prompt.unwrap_or(prompt)));
    }
    let path = a.source.as_deref().unwrap_or("-");
    let mut text = String::new();
    if path == "-" {
        std::io::stdin().read_to_string(&mut text).map_err(|e| format!("standard input: {e}"))?;
    } else {
        text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    }
    let tokens = text
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<TokenId>().map_err(|_| format!("{s:?} is not a token id")))
        .collect::<Result<Vec<_>, _>>()?;
    let prompt = a.prompt.ok_or("--prompt N: how many of the tokens are the prompt")?;
    Ok((tokens, prompt))
}

fn run(a: &Args) -> Result<(), String> {
    let (tokens, prompt) = load(a)?;
    let lookup = LookupConfig { capacity: a.capacity, ..LookupConfig::default() };
    let head = if a.full_head { Head::Full } else { Head::Screen };
    let policy = if a.economic { DraftPolicy::Economic } else { DraftPolicy::Fixed };
    let cfg = ReplayConfig { max_drafts: a.k, policy, lookup, head, link: a.tp2.then_some(LINK), ..ReplayConfig::new(prompt) };
    let rep = replay(&tokens, &cfg).map_err(|e| e.to_string())?;
    let (matched, right, positions) = next_token_hits(&tokens, prompt, lookup).map_err(|e| e.to_string())?;
    let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;

    println!("sequence         {} tokens, {} of them the prompt", tokens.len(), prompt);
    println!(
        "policy           at most {} drafts per step, {}",
        a.k,
        if a.economic { "as many as pay for their rows" } else { "all of them whenever the suffix has a match" }
    );
    println!("steps            {} ({:.1} % with a lookup draft), {:.2} rows per step", rep.steps, 100.0 * rep.coverage(), rep.mean_rows());
    println!("drafts           {} drafted, {} accepted: acceptance rate {:.3}", rep.drafted, rep.accepted, rep.acceptance_rate());
    println!("mean_a           {:.3} tokens committed per step", rep.mean_a());
    println!(
        "next token       a match at {:.1} % of the {positions} positions; its first draft is right {:.1} % of the time",
        pct(matched, positions),
        pct(right, matched)
    );
    print!("by depth        ");
    for d in 0..a.k.min(rep.drafted_by_depth.len()) {
        if rep.drafted_by_depth[d] > 0 {
            print!(" {}: {:.2}", d + 1, rep.accepted_by_depth[d] as f64 / rep.drafted_by_depth[d] as f64);
        }
    }
    println!();
    print!("by match length ");
    let buckets: [&str; LEN_BUCKETS] = ["1", "2", "3-4", "5-8", "9-16", "17-32", "33+"];
    for (name, &(accepted, verified)) in buckets.iter().zip(&rep.by_match_len) {
        if verified > 0 {
            print!(" {name}: {:.2} ({verified})", accepted as f64 / verified as f64);
        }
    }
    println!();
    let k0 = 1e3 / cfg.step_ms(0);
    let mtp_ms = MTP_STEP_MS[a.tp2 as usize];
    println!("tok/s [ESTIMATE] {:.1} with the lookup drafter alone ({k0:.1} without a drafter)", rep.tok_s());
    let upkeep = cfg.draft_step_ms();
    println!(
        "                 {:.1} to {:.1} with the MTP drafter of version 1 on the tokens no lookup draft covered ({mtp_ms} ms, {MTP_TOKENS} tokens per step)",
        rep.blended_tok_s(mtp_ms, MTP_TOKENS, upkeep),
        rep.blended_tok_s(mtp_ms, MTP_TOKENS, 0.0)
    );
    println!("                 the lower figure charges every step with lookup drafts one draft step ({upkeep:.2} ms) for the KV rows of the MTP block");
    let model: &StepModel = &cfg.model;
    println!(
        "step model       {}, {} GB/s, {} rows per launch, context of {} tokens",
        if a.tp2 { "TP = 2" } else { "one Spark" },
        model.bandwidth_gb_s,
        model.rows_per_launch,
        model.context_tokens
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(why) => {
            if !why.is_empty() {
                eprintln!("replay: {why}");
            }
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("replay: {why}");
            ExitCode::FAILURE
        }
    }
}

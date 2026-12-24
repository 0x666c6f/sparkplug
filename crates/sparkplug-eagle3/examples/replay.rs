//! Replays exported texts with the drafters of artifacts: how many tokens a step emits with each of them,
//! and how many more than with the first (ADR-013 §2.7).
//!
//! ```text
//! cargo run --release -p sparkplug-eagle3 --example replay -- plain.splug eagle3.splug
//!   --shard FILE [--shard FILE]... [--k 3] [--prompt N | --manifest FILE] [--ranks FILE]
//! ```
//!
//! - The artifacts have the trunk that the shards were exported from (`sparkplug export-taps --raw-taps`),
//!   and an MTP drafter each, a plain one or a 3-tap one.
//! - `--k`: the most drafts to a window, 1 to 7. Beside the steps with exactly so many there are those that the
//!   engine takes if it picks the number itself, as `serve` does unless a request names one: `≤ K` in the table,
//!   for a stream that has the device to itself, and without the draft screen, whose doubts would count too.
//! - `--prompt`: how many tokens of every text are its prompt. Not needed for texts that were written
//!   greedily: their teacher tells. On a device it does not always: a prefill and a decode step can take
//!   different tokens of a near-tie.
//! - `--manifest`: the prompt of each text, in the order of the shards, from the file that
//!   `tools/eagle3_hass_train/taps_input.py` writes beside the input of the export.
//! - `--ranks`: writes down which candidate the tokens were, window by window, with the last artifact at the
//!   largest K. It is what `cargo run -p sparkplug-spec --example census -- --records FILE` reads.
//!
//! It counts the tokens of steps, on these texts. How long a step takes is for a device to say.
use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sparkplug_core::engine::StepCosts;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_eagle3::graft::arch_of;
use sparkplug_eagle3::replay::{check, greedy_prompt};
use sparkplug_eagle3::splug::taps;
use sparkplug_eagle3::{load, replay, walk, walk_priced, DrafterWeights, Estimate, Replay, TapShardReader, Walk};
use sparkplug_format::{MlockPolicy, MmapStore, OpenOptions, ResidencyPolicy};

const USAGE: &str = "usage: replay <plain.splug> [<eagle3.splug>]... --shard FILE [--shard FILE]... [--k 1..7] [--prompt N | --manifest FILE] [--ranks FILE]";
/// The most drafts that a window of the engine holds, and as many as it makes unless told otherwise.
const MOST: usize = 7;
const DEFAULT: usize = 2;

struct Args {
    artifacts: Vec<PathBuf>,
    shards: Vec<PathBuf>,
    k: usize,
    prompt: Option<usize>,
    manifest: Option<PathBuf>,
    ranks: Option<PathBuf>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args { artifacts: vec![], shards: vec![], k: 3, prompt: None, manifest: None, ranks: None };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} takes a value"));
        match arg.as_str() {
            "--shard" => a.shards.push(value()?.into()),
            "--k" => a.k = value()?.parse().ok().filter(|k| (1..=MOST).contains(k)).ok_or("--k: 1 to 7")?,
            "--prompt" => a.prompt = Some(value()?.parse().map_err(|_| "--prompt: a number of tokens")?),
            "--manifest" => a.manifest = Some(value()?.into()),
            "--ranks" => a.ranks = Some(value()?.into()),
            _ if arg.starts_with('-') => return Err(USAGE.into()),
            _ => a.artifacts.push(arg.into()),
        }
    }
    if a.artifacts.is_empty() || a.shards.is_empty() || (a.prompt.is_some() && a.manifest.is_some()) {
        return Err(USAGE.into());
    }
    Ok(a)
}

fn drafter(path: &Path) -> Result<DrafterWeights, Box<dyn Error>> {
    // The trunk is most of the file, and nothing here reads it.
    let opts = OpenOptions { residency: ResidencyPolicy::Host, populate: false, mlock: MlockPolicy::Off, measure_pmd: false, ..OpenOptions::default() };
    let store = MmapStore::open_with(path, opts)?;
    let mut arch = arch_of(store.artifact(), store.metadata(MetaKind::Params).ok_or("no META_PARAMS")?)?;
    if let Some(taps) = taps(&store, &arch)? {
        arch.taps = taps;
    }
    Ok(load(&store, &arch)?)
}

/// The tokens of each text and of its prompt, line by line.
fn manifest(path: &Path) -> Result<Vec<(usize, usize)>, String> {
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(&e))?;
    let line = |(i, line): (usize, &str)| {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| at(&format!("line {}: {e}", i + 1)))?;
        let of = |key: &str| v[key].as_u64().map(|n| n as usize).ok_or_else(|| at(&format!("line {}: no `{key}`", i + 1)));
        Ok((of("tokens")?, of("prompt_tokens")?))
    };
    text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).map(line).collect()
}

/// Every text of the shards, with one drafter.
fn texts(w: &DrafterWeights, args: &Args) -> Result<Vec<Replay>, Box<dyn Error>> {
    let lengths = args.manifest.as_deref().map(manifest).transpose()?;
    let open = |path: &PathBuf| -> Result<TapShardReader, String> {
        let shard = TapShardReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        check(w, &shard.header().config).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(shard)
    };
    // A shard that does not fit is not to be found out about after an hour with the others.
    args.shards.iter().try_for_each(|path| open(path).map(|_| ()))?;
    let mut out = vec![];
    for path in &args.shards {
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let mut shard = open(path)?;
        while let Some(seq) = shard.read_sequence().map_err(|e| at(&e))? {
            let began = Instant::now();
            let prompt = match &lengths {
                // The texts are those of the manifest from its first line on: an export can have stopped before the last.
                Some(all) => match all.get(out.len()) {
                    Some(&(tokens, prompt)) if tokens == seq.token_ids.len() => Some(prompt),
                    _ => return Err(at(&format!("text {} has {} tokens, and is not that of the manifest", out.len() + 1, seq.token_ids.len())).into()),
                },
                None => args.prompt.or_else(|| greedy_prompt(&seq)),
            };
            let prompt = prompt.ok_or_else(|| at(&"a text that was not written greedily: --prompt or --manifest has to say how long its prompt is"))?;
            let text = replay(w, &shard.header().config, &seq, prompt, args.k).map_err(|e| at(&e))?;
            eprintln!("text {}: {} tokens behind a prompt of {prompt}, {:.1} s", out.len() + 1, seq.token_ids.len() - prompt, began.elapsed().as_secs_f64());
            if text.not_finite() > 0 {
                eprintln!("  behind {} of them the drafter had no finite scores: its weights overflow", text.not_finite());
            }
            out.push(text);
        }
    }
    Ok(out)
}

fn percent(e: Estimate) -> String {
    format!("{:+.1} ± {:.1} %", 100.0 * e.value, 100.0 * e.error)
}

/// Of the drafts at each place in the window those that were kept, if there were any.
fn kept(w: &Walk) -> String {
    let share = |(kept, all): (&u64, &u64)| if *all > 0 { format!("{:.3}", *kept as f64 / *all as f64) } else { "–".into() };
    w.accepted.iter().zip(&w.drafted).map(share).collect::<Vec<_>>().join(" ")
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse(std::env::args().skip(1))?;
    let mut drafters: Vec<(String, Vec<Replay>)> = vec![];
    // One after the other: a drafter of NemoChonk-Nano takes 17 GB decoded.
    for path in &args.artifacts {
        eprintln!("{}", path.display());
        let w = drafter(path).map_err(|e| format!("{}: {e}", path.display()))?;
        drafters.push((path.file_name().unwrap_or_default().to_string_lossy().into(), texts(&w, &args)?));
    }
    let (first, base) = &drafters[0];
    let tokens: usize = base.iter().map(Replay::tokens).sum();
    if tokens == 0 {
        return Err("no text has a second token behind its prompt, which is the first that a step emits".into());
    }

    let usual = args.k.min(DEFAULT);
    println!("Tokens that steps emit: {tokens}. Texts: {}.\n", base.len());
    println!("| drafter | K | tokens per step | against {first} | against {first} at K = {usual} | drafts kept, by position |");
    println!("|---|--:|--:|--:|--:|---|");
    let at_usual = walk(base, usual);
    for (name, texts) in &drafters {
        let row = |k: String, w: Walk, same: Walk| {
            let e = w.per_step();
            println!("| {name} | {k} | {:.3} ± {:.3} | {} | {} | {} |", e.value, e.error, percent(w.gain(&same)), percent(w.gain(&at_usual)), kept(&w));
        };
        for k in 1..=args.k {
            row(k.to_string(), walk(texts, k), walk(base, k));
        }
        for most in usual..=args.k {
            let priced = |texts: &[Replay]| walk_priced(texts, most, StepCosts::default());
            row(format!("≤ {most}"), priced(texts), priced(base));
        }
    }
    println!("\nA gain is gone once a step takes that much longer.\n");
    for (name, texts) in &drafters {
        let wrong: Vec<u8> = texts.iter().flat_map(|t| t.ranks(args.k)).filter(|r| r[0] != 1).map(|r| r[0]).collect();
        let second = wrong.iter().filter(|&&r| r == 2).count();
        println!("{name}: the second candidate was right in {second} of {} windows whose first draft was wrong.", wrong.len());
    }

    if let (Some(path), Some((_, texts))) = (&args.ranks, drafters.last()) {
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        for ranks in texts.iter().flat_map(|t| t.ranks(args.k)) {
            writeln!(out, "{{\"ranks\": {ranks:?}}}")?;
        }
        out.flush()?;
    }
    Ok(())
}

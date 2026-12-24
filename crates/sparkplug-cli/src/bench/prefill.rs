//! `bench --suite prefill` (API_AND_CLI.md §4): for each probe length, never-seen prompts of
//! exactly that many tokens with `max_tokens` 1; TTFT, and tok/s = prompt tokens ÷ TTFT.
//!
//! A prompt is a random order of common words, so no two share a prefix the prefix cache could
//! restore. In-process the token count is exact by construction (the rendered prompt is cut to
//! length). Over HTTP the client has no tokenizer: it sizes the text from the `prompt_tokens` the
//! server reports, each sizing request being itself a never-seen prompt, and keeps as runs the
//! requests that came out at exactly the probe length.
//!
//! G-P1 (5,960 tokens, TTFT ≤ 1.703 s) and G-P2 (8,139 tokens, ≤ 2.325 s) are judged on the
//! median of the runs of their probe.
use serde_json::{json, Value};
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;

use super::report::{Cmp, Criterion, Gate, Section, Table, TargetInfo, Why};
use super::room::Room;
use super::target::{self, Pass, Remote};
use super::{min_median_max, off_default, Rng, WORDS};
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, UNCLASSIFIED, USAGE};
use crate::model::PoolArgs;

/// `(probe tokens, gate, TTFT bound in seconds)` — SPEC.md §10.
const GATES: [(u32, &str, f64); 2] = [(5960, "G-P1", 1.703), (8139, "G-P2", 2.325)];

/// The prefix cache restores whole 64-token sub-blocks: fewer cached tokens than that is a miss.
pub(super) const CACHE_GRAIN: u64 = 64;

/// Sizing requests a probe may spend over HTTP beyond its runs.
const SIZING_BUDGET: u32 = 12;

/// `words` in a fresh random order.
fn shuffled(words: &mut [&'static str], rng: &mut Rng) -> String {
    rng.shuffle(words);
    words.join(" ")
}

fn random_words(n: usize, rng: &mut Rng) -> Vec<&'static str> {
    (0..n).map(|_| WORDS[rng.below(WORDS.len() as u64) as usize]).collect()
}

/// A rendered chat prompt of exactly `n` tokens that no earlier request shares a prefix with.
pub(super) fn never_seen(t: &dyn Tokenizer, n: usize, rng: &mut Rng) -> Vec<TokenId> {
    let mut words = random_words(n, rng);
    loop {
        let ids = crate::chat::render(t, None, &shuffled(&mut words, rng), None);
        if ids.len() >= n {
            // Cut the text, keep what closes the turn.
            let mut out = ids[..n - 1].to_vec();
            out.push(ids[ids.len() - 1]);
            return out;
        }
        words.extend(random_words(n, rng));
    }
}

struct Probe {
    tokens: u32,
    runs: Vec<Pass>,
    /// Sizing requests that did not come out at the probe length (HTTP only).
    sizing: Vec<Pass>,
    skipped: Option<String>,
}

fn local(a: &BenchArgs, rng: &mut Rng, room: &mut Room) -> Result<(TargetInfo, Vec<Probe>, Option<Fail>)> {
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench needs an artifact or --url"))?;
    let mut m = room.open(artifact, &a.engine, &PoolArgs::single())?;
    let max_context = m.engine.info().max_context as u64;
    let mut probes = vec![];
    for &tokens in &a.prefill_tokens {
        let mut p = Probe { tokens, runs: vec![], sizing: vec![], skipped: None };
        if tokens as u64 + 1 > max_context {
            p.skipped = Some(format!("{tokens} tokens and one generated do not fit the context of {max_context}"));
        } else if tokens < 8 {
            p.skipped = Some("a probe is at least 8 tokens".into());
        } else {
            for run in 0..a.warm_passes.max(1) {
                let prompt = never_seen(&m.tokenizer, tokens as usize, rng);
                let pass = target::generate_local(&m, &prompt, 1, 0.0, 0)
                    .map_err(|f| Fail::new(f.code, format!("prefill probe {tokens}, run {run}: {}", f.message)))?;
                p.runs.push(pass);
            }
        }
        probes.push(p);
    }
    let lost = m.finish_trace().err();
    Ok((target::local_info(&m, artifact), probes, lost))
}

fn remote(a: &BenchArgs, rng: &mut Rng) -> Result<(TargetInfo, Vec<Probe>, String)> {
    let r = Remote::connect(a)?;
    let before = r.metrics();
    let mut probes = vec![];
    for &tokens in &a.prefill_tokens {
        let mut p = Probe { tokens, runs: vec![], sizing: vec![], skipped: None };
        if r.max_context.is_some_and(|c| tokens as u64 + 1 > c) {
            p.skipped = Some(format!("{tokens} tokens and one generated do not fit the model's context of {}", r.max_context.unwrap_or(0)));
            probes.push(p);
            continue;
        }
        let runs = a.warm_passes.max(1) as usize;
        // A first guess of four tokens for three words; the server's count corrects it.
        let mut words = random_words((tokens as usize * 3 / 4).max(1), rng);
        for _ in 0..runs as u32 + SIZING_BUDGET {
            if p.runs.len() == runs {
                break;
            }
            let pass = target::generate_remote(&r, &shuffled(&mut words, rng), 1, 0.0, 0, None)
                .map_err(|f| Fail::new(f.code, format!("prefill probe {tokens}: {}", f.message)))?;
            if !pass.counted || pass.prompt_tokens == 0 {
                return Err(Fail::new(
                    UNCLASSIFIED,
                    format!("bench --url {}: no usage.prompt_tokens in the answer, so a prompt cannot be sized to {tokens} tokens", r.ep.url()),
                ));
            }
            let got = pass.prompt_tokens as i64;
            if got == tokens as i64 {
                p.runs.push(pass);
                continue;
            }
            p.sizing.push(pass);
            let per_word = (got as f64 / words.len() as f64).max(0.1);
            let step = ((tokens as i64 - got) as f64 / per_word).round() as i64;
            let step = if step == 0 { (tokens as i64 - got).signum() } else { step };
            let target_len = (words.len() as i64 + step).max(1) as usize;
            if target_len < words.len() {
                words.truncate(target_len);
            } else {
                let more = random_words(target_len - words.len(), rng);
                words.extend(more);
            }
        }
        probes.push(p);
    }
    let mode = target::mode_between(before.as_deref(), r.metrics().as_deref());
    Ok((r.info.clone(), probes, mode))
}

/// What the runs of a probe did that its gate does not: `warm_cache` of them restored cached tokens.
/// Over HTTP the configuration is the server's, which says of it only the `mode` it answered in.
fn off_protocol(a: &BenchArgs, p: &Probe, warm_cache: usize, mode: &str) -> Vec<String> {
    let mut off = vec![];
    if p.runs.is_empty() {
        off.push(format!("no run of exactly {} tokens", p.tokens));
    }
    if warm_cache > 0 {
        off.push("a run restored cached tokens".into());
    }
    if a.url.is_none() {
        off.extend(off_default(&a.engine, &[], &[]));
    } else if matches!(mode, "lossy" | "mixed") {
        off.push(format!("the gate is measured at the default configuration, and this server answered in mode {mode}"));
    }
    off
}

pub fn run(a: &BenchArgs, room: &mut Room) -> Result<Section> {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64) ^ ((std::process::id() as u64) << 32);
    let mut rng = Rng::new(nonce);
    let mut lost = None;
    let (info, probes, mode) = if a.url.is_some() {
        remote(a, &mut rng)?
    } else {
        let (info, probes, trace) = local(a, &mut rng, room)?;
        lost = trace;
        let modes: Vec<&String> = probes.iter().flat_map(|p| p.runs.iter().filter_map(|r| r.mode.as_ref())).collect();
        let mode = match modes.first() {
            Some(f) if modes.iter().all(|m| m == f) => (*f).clone(),
            Some(_) => "mixed".into(),
            None => "none".into(),
        };
        (info, probes, mode)
    };
    let local = info.kind == "local";
    let mut s = Section { name: "prefill".into(), target: info.clone(), mode: mode.clone(), k: None, lost, ..Section::default() };
    s.headline = format!(
        "sparkplug bench · suite prefill · {} · mode {mode} · never-seen prompts, max_tokens 1 · probes {:?} · {} runs each",
        info.describe(),
        a.prefill_tokens,
        a.warm_passes.max(1)
    );
    let mut runs_table = Table::new("", &["probe", "run", "prompt_tokens", "cached", "ttft_ms", "tok_s", "engine_prefill_ms", "queue_ms"]);
    let mut summary = Table::new("", &["probe", "runs", "ttft_min_ms", "ttft_median_ms", "ttft_max_ms", "tok_s_at_median"]);
    let mut body = vec![];
    for p in &probes {
        if let Some(why) = &p.skipped {
            s.notes.push(format!("probe {} skipped: {why}", p.tokens));
            body.push(json!({"tokens": p.tokens, "skipped": why, "runs": []}));
            // A gate whose probe did not run is not passed over in silence.
            if let Some(&(_, id, limit)) = GATES.iter().find(|g| g.0 == p.tokens) {
                let c = Criterion::new("TTFT, median of 0 cold runs", f64::NAN, Cmp::AtMost, limit, "s");
                let not_run = Why::Protocol(format!("the probe was skipped: {why}"));
                s.gates.push(Gate::new(
                    id,
                    format!("cold prefill of {} tokens: TTFT ≤ {limit} s", p.tokens),
                    vec![c.withheld(Some(info.unjudged().unwrap_or(not_run)))],
                ));
            }
            continue;
        }
        let opt_ms = |v: Option<f64>| v.map_or("—".to_string(), |x| format!("{:.3}", x * 1e3));
        let run_json = |r: &Pass| {
            json!({"prompt_tokens": r.prompt_tokens, "cached_tokens": r.cached_tokens, "ttft_s": r.ttft_s, "total_s": r.total_s,
                   "tok_s": if r.ttft_s > 0.0 { r.prompt_tokens as f64 / r.ttft_s } else { 0.0 }, "engine_prefill_s": r.prefill_s, "queue_wait_s": r.queue_wait_s})
        };
        for (i, r) in p.runs.iter().enumerate() {
            runs_table.push(vec![
                p.tokens.to_string(),
                i.to_string(),
                r.prompt_tokens.to_string(),
                r.cached_tokens.to_string(),
                format!("{:.3}", r.ttft_s * 1e3),
                format!("{:.1}", if r.ttft_s > 0.0 { r.prompt_tokens as f64 / r.ttft_s } else { 0.0 }),
                opt_ms(r.prefill_s),
                opt_ms(r.queue_wait_s),
            ]);
        }
        let ttfts: Vec<f64> = p.runs.iter().map(|r| r.ttft_s).collect();
        let stats = min_median_max(&ttfts);
        let warm_cache = p.runs.iter().filter(|r| r.cached_tokens >= CACHE_GRAIN).count();
        let mut entry = json!({
            "tokens": p.tokens, "exact": !p.runs.is_empty(), "runs": p.runs.iter().map(run_json).collect::<Vec<_>>(),
            "sizing_runs": p.sizing.iter().map(run_json).collect::<Vec<_>>(), "runs_that_hit_the_prefix_cache": warm_cache,
        });
        if let Some((min, median, max)) = stats {
            let tok_s = p.tokens as f64 / median;
            summary.push(vec![
                p.tokens.to_string(),
                p.runs.len().to_string(),
                format!("{:.3}", min * 1e3),
                format!("{:.3}", median * 1e3),
                format!("{:.3}", max * 1e3),
                format!("{tok_s:.1}"),
            ]);
            entry["ttft_s"] = json!({"min": min, "median": median, "max": max});
            entry["tok_s_at_median"] = json!(tok_s);
            s.metric(&format!("{}.ttft_median_s", p.tokens), median);
            s.metric(&format!("{}.tok_s_at_median", p.tokens), tok_s);
        } else {
            s.notes.push(format!(
                "probe {}: no request came out at exactly {} tokens in {} sizing requests (closest: {:?} tokens)",
                p.tokens,
                p.tokens,
                p.sizing.len(),
                p.sizing.iter().map(|r| r.prompt_tokens).min_by_key(|t| t.abs_diff(p.tokens as u64))
            ));
        }
        let unseen = p.runs.iter().filter(|r| r.ttft_unseen).count();
        if unseen > 0 {
            s.notes.push(format!("probe {}: {unseen} run(s) streamed no text, so their TTFT is the time to the end of the answer", p.tokens));
        }
        if warm_cache > 0 {
            s.notes.push(format!("probe {}: {warm_cache} run(s) restored cached tokens — not a cold prefill", p.tokens));
        }
        if let Some(&(_, id, limit)) = GATES.iter().find(|g| g.0 == p.tokens) {
            let off = off_protocol(a, p, warm_cache, &mode);
            let c = Criterion::new(format!("TTFT, median of {} cold runs", p.runs.len()), stats.map_or(f64::NAN, |x| x.1), Cmp::AtMost, limit, "s");
            s.gates.push(Gate::new(id, format!("cold prefill of {} tokens: TTFT ≤ {limit} s", p.tokens), vec![c.withheld(info.withheld(off))]));
        }
        body.push(entry);
    }
    if !runs_table.rows.is_empty() {
        s.tables.push(runs_table);
        s.tables.push(summary);
    } else {
        s.notes.push("no probe was measured".into());
    }
    if !local && probes.iter().any(|p| !p.sizing.is_empty()) {
        s.notes.push("over HTTP a prompt is sized from the server's own token count; the sizing requests are reported, not counted as runs".into());
    }
    s.body.insert("probes".into(), Value::Array(body));
    s.body.insert("runs_per_probe".into(), json!(a.warm_passes.max(1)));
    s.body.insert("nonce".into(), json!(nonce));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::ByteTokenizer;

    #[test]
    fn a_probe_is_exactly_its_length_and_shares_no_prefix_with_another() {
        let names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"];
        let t = ByteTokenizer { n_special: 5, specials: names.iter().map(|s| s.to_string()).collect() };
        let mut rng = Rng::new(7);
        for n in [8usize, 64, 1000, 5960] {
            let (a, b) = (never_seen(&t, n, &mut rng), never_seen(&t, n, &mut rng));
            assert_eq!((a.len(), b.len()), (n, n));
            assert_eq!((a[0], a[1], a[n - 1]), (1, 3, 4), "the turn is opened and closed: <s> [INST] … [/INST]");
            let shared = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
            assert!(shared < 64, "{shared} tokens shared: the prefix cache would restore a sub-block");
        }
        // Without chat markers the prompt is still cut to length.
        let bare = ByteTokenizer { n_special: 2, specials: vec!["<unk>".into(), "<s>".into()] };
        assert_eq!(never_seen(&bare, 100, &mut rng).len(), 100);
    }

    #[test]
    fn a_probe_is_judged_as_the_gate_runs_it_and_nothing_else() {
        use clap::Parser;
        let off = |extra: &[&str], runs: usize, warm: usize, mode: &str| {
            let argv = ["sparkplug", "bench", "--suite", "prefill"].iter().chain(extra);
            let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv).command else { unreachable!() };
            let p = Probe { tokens: 5960, runs: vec![Pass::default(); runs], sizing: vec![], skipped: None };
            off_protocol(&a, &p, warm, mode)
        };
        assert!(off(&["x.splug"], 5, 0, "speculative").is_empty());
        assert_eq!(off(&["x.splug"], 0, 0, "none"), ["no run of exactly 5960 tokens"]);
        // A router that prunes more prefills faster: every reason is named, that one too.
        let two = off(&["x.splug", "--router-min-k", "4"], 5, 1, "lossy");
        assert!(two.len() == 2 && two[0] == "a run restored cached tokens" && two[1].ends_with("this run changed --router-min-k"), "{two:?}");
        // The flags of this command are not the server's; what it says of itself is its mode.
        let http = ["--url", "http://x:1", "--router-min-k", "4"];
        assert!(off(&http, 5, 0, "speculative").is_empty());
        assert_eq!(off(&http, 5, 0, "lossy"), ["the gate is measured at the default configuration, and this server answered in mode lossy"]);
    }

    #[test]
    fn the_gates_are_the_two_probes_of_the_study() {
        assert_eq!(GATES.map(|g| (g.0, g.1)), [(5960, "G-P1"), (8139, "G-P2")]);
        // ≥ 3,500 tok/s at each bound.
        for (tokens, _, limit) in GATES {
            assert!((tokens as f64 / limit - 3500.0).abs() < 1.0, "{tokens} / {limit}");
        }
    }
}

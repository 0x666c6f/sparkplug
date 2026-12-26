//! The regression matrix: c1, c2, c4, c8 and c16 at every K in one command, held against a result kept
//! in the repository (`tools/prod_bench/matrix.json`, built into the binary).
//!
//! It is `decode --prompts suite` over both axes at temperature 0, by the protocol of the gates, and its
//! result is an ordinary decode result. The reference is one too, cut down to what [`crate::diff`] reads
//! ([`reference_of`]), and the diff says what got worse.
//!
//! **Slower twice.** A matrix compares some twenty rates with a margin of two standard errors each. On a
//! server whose passes vary by 1 %, noise alone puts one of them beyond it in every second run. So what
//! came out slower is measured once more, and only what is slower both times counts: one run in nine
//! then, and one in a thousand at 0.5 %, while a loss of 3 % is still found in 99 of 100 (simulated).
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::decode::{self, DecodeConfig, Sweep};
use crate::diff::{self, Diff};
use crate::k::{self, K};
use crate::openai::Target;
use crate::prompts::SUITE_BLAKE3_16;
use crate::report;
use crate::stats;

/// The rows.
pub const CONCURRENCY: [usize; 5] = [1, 2, 4, 8, 16];

/// The columns, unless the command names others: every fixed K, and the engine's choice where it makes one.
pub fn columns(t: &Target) -> Vec<K> {
    fixed_columns().chain(t.mtp_k().filter(|k| *k == K::Auto)).collect()
}

fn fixed_columns() -> impl Iterator<Item = K> {
    (0..=k::MAX).map(K::Fixed)
}

/// The reference this build carries.
pub fn built_in() -> Value {
    serde_json::from_str(include_str!("../matrix.json")).expect("a test reads this file")
}

/// A reference from a file: one [`reference_of`] made, or the whole result of an earlier matrix.
pub fn load(path: &Path) -> Result<Value, String> {
    let e = report::read_json(path)?;
    if e["tool"] != report::TOOL || e["kind"] != "decode" || e["config"]["prompts"] != "suite" {
        return Err(format!("{}: not the result of a matrix", path.display()));
    }
    Ok(e)
}

/// Leaves in a reference what a run of `cfg` measures: for a run that is not meant to cover the rest.
pub fn narrow(reference: &mut Value, cfg: &DecodeConfig) {
    let keys = cfg.keys();
    narrow_to(reference, |key| keys.iter().any(|k| key.as_str() == Some(k.as_str())));
}

fn narrow_to(reference: &mut Value, keep: impl Fn(&Value) -> bool) {
    for field in ["settings", "again"] {
        if let Some(all) = reference["results"].get_mut(field).and_then(Value::as_array_mut) {
            all.retain(|s| keep(&s["key"]));
        }
    }
}

/// Reference-side evidence for one planned key. The live comparison still needs measurements.
fn reference_gap(reference: &Value, planned: &Value, cell: &Value, c: usize, k: K, need_solo: bool) -> Option<String> {
    let Some(expected) = SUITE_BLAKE3_16.get(..c) else { return Some(format!("{c} streams exceed the public suite")) };
    if cell["temperature"].as_f64() != Some(0.0) || cell["concurrency"].as_u64() != Some(c as u64) || cell["k"] != k.json() {
        return Some("setting fields disagree with the key".into());
    }
    if diff::prompts_of(reference, cell) != json!(expected) {
        return Some("prompt fingerprints differ or are incomplete".into());
    }
    if ["arch", "recipe"].iter().any(|field| !reference["target"]["x_sparkplug"][*field].as_str().is_some_and(|s| !s.trim().is_empty())) {
        return Some("reference model identity is unavailable".into());
    }
    if reference["config"].get("extra_body").is_some_and(|v| !v.is_null() && !v.is_object()) || !diff::off_decode_config(reference, planned).is_empty() {
        return Some("decode request settings differ or are incomplete".into());
    }
    let summary = &cell["summary"];
    if summary["conformance"]["ok"] != true {
        return Some("reference conformance is unavailable or failed".into());
    }
    if planned["config"]["warm_passes"].as_u64().unwrap_or(0) < 2
        || ["decode_tok_s", "tok_s_incl_ttft"].iter().any(|field| {
            !summary[*field]["values"].as_array().is_some_and(|v| v.len() >= 2 && v.iter().all(|n| n.as_f64().is_some_and(|f| f.is_finite() && f > 0.0)))
        })
    {
        return Some("rate comparison needs at least two passes on each side".into());
    }
    if need_solo && reference["target"]["server"] == "sparkplug" {
        let expected = reference["config"]["warmup_passes"]
            .as_u64()
            .zip(summary["warm_passes"].as_u64().filter(|n| *n >= 2))
            .and_then(|(warmup, warm)| warmup.checked_add(warm)?.checked_mul(c as u64));
        let solo = &summary["as_solo"];
        if expected.is_none() || solo["streams"].as_u64() != expected || solo["differing"] != 0 || !solo["first"].is_null() {
            return Some("reference solo parity is unavailable or failed".into());
        }
    }
    report::off_asked_k(reference, cell).or_else(|| report::repeat(reference, cell).err())
}

/// An offline plan for the matrix's temperature-zero suite. No target is inferred from a reference.
pub fn coverage(cfg: &DecodeConfig, reference: &Value, subset: bool) -> Value {
    let plan = |assumption: &str, ks: &[K]| {
        let cells: Vec<_> = ks.iter().flat_map(|&k| cfg.concurrency.iter().map(move |&c| (c, k, decode::setting_key(c, 0.0, "suite", Some(k))))).collect();
        let selected = |key: &Value| cells.iter().any(|(_, _, planned)| key.as_str() == Some(planned.as_str()));
        // Scope references the same way as a live explicit subset, including its repeats.
        let mut reference = reference.clone();
        if subset {
            narrow_to(&mut reference, selected);
        }
        let saved = reference["results"]["settings"].as_array();
        let planned = json!({"config": cfg.json()});
        let rows: Vec<_> = cells
            .iter()
            .map(|(c, k, key)| {
                let Some(saved) = saved else { return json!({"key": key, "status": "unknown", "why": "reference settings are not a list"}) };
                let mut matching = saved.iter().filter(|s| s["key"] == key.as_str());
                let Some(cell) = matching.next() else { return json!({"key": key, "status": "missing"}) };
                let why = if matching.next().is_some() {
                    Some("duplicate reference key".into())
                } else {
                    reference_gap(&reference, &planned, cell, *c, *k, cfg.solo_prompts() > 0)
                };
                match why {
                    Some(why) => json!({"key": key, "status": "unknown", "why": why}),
                    None => json!({"key": key, "status": "covered"}),
                }
            })
            .collect();
        let solo = 2 * cfg.solo_prompts();
        let batch = cells.iter().try_fold(0usize, |sum, (c, _, _)| sum.checked_add(*c));
        let first = cfg.warmup_passes.checked_add(cfg.warm_passes).zip(batch).and_then(|(passes, batch)| passes.checked_mul(batch)?.checked_add(solo));
        let reference_only: BTreeSet<_> = saved.into_iter().flatten().filter(|s| !selected(&s["key"])).filter_map(|s| s["key"].as_str()).collect();
        json!({
            "assumption": assumption, "settings": rows, "reference_only_keys": reference_only,
            "first_sweep_requests": first, "first_sweep_solo_requests": solo,
        })
    };
    let plans = if cfg.k.is_empty() {
        let fixed: Vec<_> = fixed_columns().collect();
        let with_auto: Vec<_> = fixed_columns().chain([K::Auto]).collect();
        vec![plan("fixed", &fixed), plan("fixed_and_auto", &with_auto)]
    } else {
        vec![plan("explicit", &cfg.k)]
    };
    let scope = if subset { "requested_settings" } else { "all_reference_settings" };
    json!({"kind": "matrix-reference-coverage", "target_capabilities": "unknown", "reference_scope": scope, "plans": plans})
}

/// Why this server cannot run the matrix, or not against this reference: asked before the first request.
pub fn check(t: &Target, cfg: &DecodeConfig, reference: &Value) -> Result<(), String> {
    let most = cfg.concurrency.iter().copied().max().unwrap_or(0) as u64;
    if let Some(n) = t.entry["x_sparkplug"]["max_concurrency"].as_u64().filter(|n| *n < most) {
        return Err(format!(
            "c{most}: the server runs at most {n} sequences at once. Start it with --max-concurrency {most}, or name the rows with --concurrency"
        ));
    }
    let runs = |x: &Value| ["arch", "recipe"].map(|f| x["x_sparkplug"][f].as_str().unwrap_or("?").to_string()).join(" / ");
    let (ours, theirs) = (runs(&t.entry), runs(&reference["target"]));
    if !report::settings(reference).is_empty() && ours != theirs {
        return Err(format!("the server runs {ours}, and the reference was measured on {theirs}: name another with --reference"));
    }
    Ok(())
}

/// Why no run of `cfg` on this server could become a reference, whatever it measures. Asked before the first
/// request of one that is to be kept: afterwards the answer would cost a quarter of an hour.
pub fn check_kept(t: &Target, cfg: &DecodeConfig) -> Result<(), String> {
    let e = json!({"target": t.describe(), "config": cfg.json()});
    let mut why = report::off_plan(&e, &e["config"]["warm_passes"], 0.0, report::off_model_in_either_recipe);
    why.extend(report::off_suite(cfg.concurrency.iter().copied().max().unwrap_or(0)));
    if !cfg.scrape_metrics {
        why.push("with --no-metrics nothing says in which mode the server decoded".into());
    }
    if why.is_empty() {
        Ok(())
    } else {
        Err(why.join("; "))
    }
}

/// Measures the matrix and holds it against the reference; what came out slower is measured once more.
/// `envelope` makes the result of a sweep.
pub fn run(
    t: &Target,
    cfg: &DecodeConfig,
    reference: &Value,
    envelope: &dyn Fn(&Sweep) -> Value,
    log: &mut dyn FnMut(String),
) -> Result<(Value, Diff), String> {
    let held = |sweep: &Sweep| {
        let e = envelope(sweep);
        let d = diff::diff(std::slice::from_ref(reference), std::slice::from_ref(&e));
        (e, d)
    };
    let mut sweep = decode::run(t, cfg, log)?;
    let (e, d) = held(&sweep);
    if d.slower.is_empty() {
        return Ok((e, d));
    }
    log(format!("slower than the reference, so measured once more: {}", d.slower.join(", ")));
    sweep.measure_again(t, cfg, &d.slower, log)?;
    Ok(held(&sweep))
}

/// A result as the reference of later runs: what a diff reads, without the URL it was measured at.
/// The error says why it cannot be one: a reference follows the protocol of the gates in every setting,
/// and no stream of it leaves the text of its prompt.
pub fn reference_of(e: &Value) -> Result<Value, String> {
    let settings = report::settings(e);
    // Each reason once, with the settings it holds for.
    let mut why: Vec<(String, Vec<&str>)> = vec![];
    if settings.is_empty() {
        return Err("the matrix has no settings".into());
    }
    let solo = settings.iter().any(|s| s["concurrency"].as_u64().unwrap_or(0) > 1) || e["results"]["solo"].as_array().is_some_and(|a| !a.is_empty());
    for first in &settings {
        let repeat = report::repeat(e, first).map_err(|why| format!("{}: {why}", first["key"]))?;
        for s in std::iter::once(*first).chain(repeat) {
            let c = s["concurrency"].as_u64().unwrap_or(0);
            let mut off = report::off_batch_protocol(e, s, c as usize, report::off_model_in_either_recipe);
            if s["temperature"].as_f64() != Some(0.0) {
                off.push("the matrix needs temperature zero".into());
            }
            let a = &s["summary"]["as_solo"];
            let passes = e["config"]["warmup_passes"].as_u64().unwrap_or(0).saturating_add(s["summary"]["warm_passes"].as_u64().unwrap_or(0));
            if let Some(text) = a["first"].as_str() {
                off.push(text.to_string());
            } else if (solo || !a.is_null()) && (a["streams"].as_u64() != Some(passes.saturating_mul(c)) || a["differing"] != 0) {
                off.push("not every stream matched its prompt alone".into());
            }
            for reason in off {
                let key = s["key"].as_str().unwrap_or("?");
                match why.iter_mut().find(|(r, _)| *r == reason) {
                    Some((_, keys)) => keys.push(key),
                    None => why.push((reason, vec![key])),
                }
            }
        }
    }
    if why.is_empty() {
        return Ok(slim(e));
    }
    let of = |keys: &[&str]| if keys.len() == settings.len() { String::new() } else { format!(" ({})", keys.join(", ")) };
    Err(why.iter().map(|(reason, keys)| format!("{reason}{}", of(keys))).collect::<Vec<_>>().join("; "))
}

/// Numbers to four decimals: more than a verdict needs, and they read back as they were written.
fn rounded(v: &Value) -> Value {
    match v {
        Value::Number(n) if n.is_f64() => json!((n.as_f64().unwrap_or(0.0) * 1e4).round() / 1e4),
        Value::Array(a) => a.iter().map(rounded).collect(),
        Value::Object(m) => Value::Object(m.iter().map(|(field, v)| (field.clone(), rounded(v))).collect()),
        v => v.clone(),
    }
}

fn slim(e: &Value) -> Value {
    let keep = |v: &Value, fields: &[&str]| Value::Object(fields.iter().map(|f| (f.to_string(), v[*f].clone())).collect::<Map<_, _>>());
    let pass = |p: &Value| {
        let streams: Vec<Value> = p["streams"].as_array().into_iter().flatten().map(|s| keep(s, &["stream", "text_blake3_16"])).collect();
        json!({"kind": p["kind"], "ttft_ms": keep(&p["ttft_ms"], &["p50"]), "itl_ms": keep(&p["itl_ms"], &["p50", "p99"]), "streams": streams})
    };
    let setting = |s: &Value| {
        let mut slim = keep(s, &["key", "concurrency", "temperature", "k", "prompts_blake3_16"]);
        let mut summary = keep(&s["summary"], &["warm_passes", "acceptance", "drafts_per_step", "modes", "as_solo", "conformance"]);
        for rate in ["decode_tok_s", "tok_s_incl_ttft"] {
            summary[rate] = keep(&s["summary"][rate], &["values", "mean", "sd"]);
        }
        slim["summary"] = summary;
        slim["passes"] = s["passes"].as_array().into_iter().flatten().filter(|p| p["kind"] == "warm").map(pass).collect();
        rounded(&slim)
    };
    let mut r = keep(e, &["tool", "version", "git_sha", "kind", "label", "started_unix", "host_load", "target", "config"]);
    if let Some(target) = r["target"].as_object_mut() {
        target.remove("url");
    }
    r["results"] = json!({"settings": report::settings(e).into_iter().map(setting).collect::<Vec<_>>()});
    r
}

/// A reference as its file: a line for each setting, so that a new one shows in a commit as the settings
/// that changed.
pub fn text(reference: &Value) -> String {
    let mut out = String::from("{\n");
    for (field, v) in reference.as_object().into_iter().flatten().filter(|(field, _)| *field != "results") {
        let _ = writeln!(out, "  \"{field}\": {v},");
    }
    let settings: Vec<String> = report::settings(reference).into_iter().map(|s| format!("\n    {s}")).collect();
    let _ = writeln!(out, "  \"results\": {{\"settings\": [{}\n  ]}}\n}}", settings.join(","));
    out
}

/// Streams × K: the rate of each cell, and its change against the reference.
fn grid(reference: &Value, e: &Value) -> String {
    let rate = |s: &Value| s["summary"]["tok_s_incl_ttft"]["mean"].as_f64();
    let was = |key: &Value| report::settings(reference).into_iter().find(|s| s["key"] == *key).and_then(rate);
    let all: Vec<(u64, K, f64, Option<f64>)> =
        report::settings(e).into_iter().filter_map(|s| Some((s["concurrency"].as_u64()?, K::from_json(&s["k"])?, rate(s)?, was(&s["key"])))).collect();
    let (rows, ks): (BTreeSet<u64>, BTreeSet<K>) = (all.iter().map(|c| c.0).collect(), all.iter().map(|c| c.1).collect());
    let chosen = ks.contains(&K::Auto) && ks.len() > 1;

    let mut md = format!("| streams |{}", ks.iter().map(|k| format!(" K = {k} |")).collect::<String>());
    let _ = writeln!(md, "{}", if chosen { " auto against the best fixed K |" } else { "" });
    let _ = writeln!(md, "|---:|{}{}", "---:|".repeat(ks.len()), if chosen { "---|" } else { "" });
    for c in rows {
        let row: Vec<_> = all.iter().filter(|x| x.0 == c).collect();
        let best = row.iter().map(|x| x.2).fold(0.0, f64::max);
        let _ = write!(md, "| {c} |");
        for k in &ks {
            let shown = row.iter().find(|x| x.1 == *k).map_or("—".into(), |(_, _, now, was)| {
                let bold = if *now == best { "**" } else { "" };
                format!("{bold}{now:.2}{bold}{}", was.map(|was| format!(" ({:+.2} %)", 100.0 * (now / was - 1.0))).unwrap_or_default())
            });
            let _ = write!(md, " {shown} |");
        }
        let fixed = row.iter().filter(|x| x.1 != K::Auto).max_by(|a, b| a.2.total_cmp(&b.2));
        if let (true, Some(auto), Some((_, k, fixed, _))) = (chosen, row.iter().find(|x| x.1 == K::Auto), fixed) {
            let _ = write!(md, " {:+.2} % (K = {k}) |", 100.0 * (auto.2 / fixed - 1.0));
        }
        md.push('\n');
    }
    md
}

/// The drafts a step made in the cells whose K does not say it, a line for each such K.
fn drafts(e: &Value) -> String {
    let mut of: BTreeMap<K, Vec<String>> = BTreeMap::new();
    for s in report::settings(e) {
        if let Some((k, ran)) = report::chosen_drafts(e, s) {
            of.entry(k).or_default().push(format!("{ran:.2} at c{}", s["concurrency"]));
        }
    }
    of.iter().map(|(k, cells)| format!("Drafts a step the engine made at K = {k}: {}.\n", cells.join(", "))).collect()
}

/// How many standard errors a loss lies beyond the margin of the verdict if it is found in both measurements
/// nine times in ten (simulated: 86 to 92 of 100, for passes that vary by 0.15 to 2 %).
const NINE_IN_TEN: f64 = 1.64;

/// How much the passes of a setting vary, and how large a loss has to be for this run to find it. Without
/// that, a run on a busy machine that finds nothing looks like one that would have.
fn spread(reference: &Value, e: &Value) -> String {
    let rates = |s: &Value| -> Vec<f64> { s["summary"]["tok_s_incl_ttft"]["values"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect() };
    let median = |xs: Vec<f64>| stats::percentile(&xs, 50.0).map(|x| 100.0 * x);
    let (now, was) = (report::settings(e), report::settings(reference));
    let varies = |s: &&Value| Some(stats::sample_sd(&rates(s))? / stats::mean(&rates(s))?);
    let found = |s: &&Value| {
        let d = stats::difference(&rates(was.iter().find(|r| r["key"] == s["key"])?), &rates(s))?;
        let se = d.se / d.control_mean;
        Some((stats::SE_MULTIPLE * se).max(stats::REGRESSION_REL) + NINE_IN_TEN * se)
    };
    let Some(sd) = median(now.iter().filter_map(varies).collect()) else { return String::new() };
    let mut line = format!("The passes of a setting vary by {sd:.1} % (standard deviation, median of the settings).");
    if let Some(loss) = median(now.iter().filter_map(found).collect()) {
        let _ = write!(line, " A loss of about {loss:.1} % is found nine times in ten; a smaller one may go unnoticed.");
    }
    line + "\n"
}

/// The settings the reference does not have, by key.
pub fn without_reference(d: &Diff) -> Vec<&str> {
    d.after_only.iter().map(|name| name.strip_prefix("decode ").unwrap_or(name)).collect()
}

/// The grid, what got worse, and the result itself.
pub fn markdown(reference: &Value, e: &Value, d: &Diff) -> String {
    let mut md = format!("# prod-bench matrix — {}\n\n", e["label"].as_str().unwrap_or("?"));
    let _ = writeln!(
        md,
        "tok/s incl. TTFT at temperature 0, stream i on suite prompt i. In brackets the change against the reference; the fastest K of a row is bold.\n\n{}",
        grid(reference, e)
    );
    let chosen = drafts(e);
    if !chosen.is_empty() {
        let _ = writeln!(md, "{chosen}");
    }
    let spread = spread(reference, e);
    if !spread.is_empty() {
        let _ = writeln!(md, "{spread}");
    }
    if !d.after_only.is_empty() {
        let _ = writeln!(md, "**No reference** for {}: record one with `--write-reference FILE`.\n", without_reference(d).join(", "));
    }
    let _ = write!(md, "{}\n{}\n", d.markdown.replacen("# ", "## ", 1).replace("\n## ", "\n### "), report::decode_markdown(e));
    md.push_str(&report::gates_markdown(&report::gates(e)));
    md
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::decode::PromptSet;
    use crate::mock::{MockConfig, MockServer};
    use crate::report::{GATE_ARCH, GATE_RECIPE};

    fn target(m: &MockServer) -> Target {
        Target::connect(&m.url(), None, None, Duration::from_secs(30)).unwrap()
    }

    fn sweep(concurrency: &[usize], k: &[K]) -> DecodeConfig {
        DecodeConfig { concurrency: concurrency.to_vec(), k: k.to_vec(), prompts: PromptSet::Suite, warm_passes: 2, max_tokens: 12, ..DecodeConfig::protocol() }
    }

    fn measure(cfg: &DecodeConfig, mock: MockConfig) -> Value {
        let m = MockServer::start(MockConfig { arch: GATE_ARCH.into(), recipe: GATE_RECIPE.into(), ..mock }, 0).unwrap();
        let t = target(&m);
        let sweep = decode::run(&t, cfg, &mut |_| ()).unwrap();
        report::envelope("decode", "sparkplug", t.describe(), cfg.json(), sweep.json(cfg), 7200, 1.0)
    }

    #[test]
    fn the_reference_of_the_repository_is_empty_or_the_whole_matrix_by_the_protocol() {
        let r = built_in();
        let settings = report::settings(&r);
        if settings.is_empty() {
            return;
        }
        reference_of(&r).unwrap();
        let fixed: Vec<K> = (0..=k::MAX).map(K::Fixed).collect();
        for key in sweep(&CONCURRENCY, &fixed).keys() {
            assert!(settings.iter().any(|s| s["key"] == key.as_str()), "no {key}");
        }
        assert_eq!(text(&r), include_str!("../matrix.json"), "as --write-reference writes it");
        assert!(r["target"]["url"].is_null(), "where it was measured is nobody's business");
    }

    #[test]
    fn a_reference_reads_as_the_result_it_was_cut_from() {
        let e = measure(&sweep(&[1, 4], &[K::Fixed(0), K::Fixed(2)]), MockConfig::default());
        let r: Value = serde_json::from_str(&text(&slim(&e))).unwrap();
        assert!(r == slim(&e) && text(&r) == text(&slim(&e)), "it reads back as it was written");
        let rows = |before: &Value| {
            let d = diff::diff(std::slice::from_ref(before), std::slice::from_ref(&e));
            let row = |r: &Value| ["of", "metric", "verdict", "change", "note"].map(|f| r[f].as_str().unwrap_or("?").replace('-', "+"));
            d.json["rows"].as_array().unwrap().iter().map(row).collect::<Vec<_>>()
        };
        assert_eq!(rows(&r), rows(&e));
        let d = diff::diff(std::slice::from_ref(&r), std::slice::from_ref(&e));
        assert_eq!((d.worse, d.not_compared, d.compared > 0), (0, 0, true), "{}", d.markdown);
        assert!(!d.markdown.contains("What changed besides"), "{}", d.markdown);
        assert!(text(&r).len() * 4 < e.to_string().len(), "it is a fraction of the result");
        assert!(!text(&r).contains("127.0.0.1"), "{}", text(&r));
    }

    #[test]
    fn a_run_off_the_protocol_or_with_a_wrong_text_is_no_reference() {
        let short = measure(&sweep(&[1, 2], &[K::Fixed(2)]), MockConfig::default());
        assert_eq!(reference_of(&short).unwrap_err(), "this run: 1 warm-up and 2 warm passes, max_tokens 12", "once for both settings");
        let cfg = DecodeConfig { concurrency: vec![1, 2], k: vec![K::Fixed(2)], prompts: PromptSet::Suite, ..DecodeConfig::protocol() };
        let mut full = measure(&cfg, MockConfig { chunk_ms: 0, tokens_per_chunk: 3, ..MockConfig::default() });
        assert!(reference_of(&full).is_ok(), "{:?}", reference_of(&full));
        let mut twice = full.clone();
        twice["results"]["again"] = full["results"]["settings"].clone();
        assert!(reference_of(&twice).is_ok());
        for solo in [Value::Null, json!({"streams": 11, "differing": 0}), json!({"streams": 12, "differing": 1})] {
            for field in ["settings", "again"] {
                let mut bad = twice.clone();
                bad["results"][field][1]["summary"]["as_solo"] = solo.clone();
                assert!(reference_of(&bad).is_err(), "{field} {solo}");
            }
        }
        twice["results"]["again"][0]["summary"]["conformance"]["ok"] = json!(false);
        assert!(reference_of(&twice).is_err());
        full["results"]["settings"][1]["summary"]["as_solo"] = json!({"streams": 12, "differing": 1, "first": "pass 2 stream 0 leaves the text"});
        assert_eq!(reference_of(&full).unwrap_err(), "pass 2 stream 0 leaves the text (c2_t0_suite_k2)");
    }

    #[test]
    fn a_server_is_asked_what_it_can_run_before_the_first_request() {
        let m = MockServer::start(
            MockConfig { arch: GATE_ARCH.into(), recipe: GATE_RECIPE.into(), mtp_k: K::Auto, max_concurrency: 8, ..MockConfig::default() },
            0,
        )
        .unwrap();
        let (t, none) = (target(&m), json!({"results": {"settings": []}}));
        assert_eq!(columns(&t), [K::Fixed(0), K::Fixed(1), K::Fixed(2), K::Auto]);
        assert_eq!(columns(&target(&MockServer::start(MockConfig::default(), 0).unwrap())), [K::Fixed(0), K::Fixed(1), K::Fixed(2)]);
        assert!(check(&t, &sweep(&CONCURRENCY, &[]), &none).unwrap_err().starts_with("c16: the server runs at most 8 sequences at once"));
        assert_eq!(check(&t, &sweep(&[1, 8], &[]), &none), Ok(()));
        let of = |arch: &str| json!({"target": {"x_sparkplug": {"arch": arch, "recipe": GATE_RECIPE}}, "results": {"settings": [{"key": "c1_t0_suite_k0"}]}});
        assert_eq!(check(&t, &sweep(&[1], &[]), &of(GATE_ARCH)), Ok(()));
        assert!(check(&t, &sweep(&[1], &[]), &of("qwen4")).unwrap_err().contains("the reference was measured on qwen4 / "));
        // To be kept, a run has to follow the protocol on the model of the gates.
        let gate = || DecodeConfig { prompts: PromptSet::Suite, ..DecodeConfig::protocol() };
        assert_eq!(check_kept(&t, &gate()), Ok(()));
        let mock = MockServer::start(MockConfig::default(), 0).unwrap();
        for (t, cfg, why) in [
            (&t, sweep(&[1], &[]), "1 warm-up and 2 warm passes, max_tokens 12"),
            (&t, DecodeConfig { seeds: vec![1, 2, 3, 4, 5], ..gate() }, "seeds [1,2,3,4,5], not [42,43,44,45,46]"),
            (&t, DecodeConfig { scrape_metrics: false, ..gate() }, "--no-metrics"),
            (&t, DecodeConfig { concurrency: vec![4, 32], ..gate() }, "32 streams on 16 suite prompts"),
            (&target(&mock), gate(), "the server runs mock / mock, the gate is defined on"),
        ] {
            assert!(check_kept(t, &cfg).unwrap_err().contains(why), "{why}: {:?}", check_kept(t, &cfg));
        }
        assert_eq!((m.requests(), mock.requests()), (0, 0));
    }

    #[test]
    fn a_run_of_some_cells_is_held_against_those() {
        let cell = |key: &str| json!({"key": key});
        let mut r = json!({"results": {"settings": [cell("c1_t0_suite_k0"), cell("c1_t0_suite_k2"), cell("c4_t0_suite_k2")]}});
        narrow(&mut r, &sweep(&[1, 8], &[K::Fixed(2)]));
        assert_eq!(r["results"]["settings"], json!([cell("c1_t0_suite_k2")]));
    }

    #[test]
    fn the_grid_shows_each_rate_its_change_and_the_best_k() {
        let cell =
            |c: u64, k: K, rate: f64| json!({"key": format!("c{c}_k{k}"), "concurrency": c, "k": k.json(), "summary": {"tok_s_incl_ttft": {"mean": rate}}});
        let env = |settings: Vec<Value>| json!({"results": {"settings": settings}});
        let reference = env(vec![cell(1, K::Fixed(2), 100.0), cell(4, K::Fixed(1), 250.0)]);
        let now = env(vec![
            cell(1, K::Fixed(1), 90.0),
            cell(1, K::Fixed(2), 112.0),
            cell(1, K::Auto, 111.0),
            cell(4, K::Fixed(1), 245.0),
            cell(4, K::Fixed(2), 230.0),
            cell(4, K::Auto, 246.0),
        ]);
        let want = "| streams | K = 1 | K = 2 | K = auto | auto against the best fixed K |\n\
                    |---:|---:|---:|---:|---|\n\
                    | 1 | 90.00 | **112.00** (+12.00 %) | 111.00 | -0.89 % (K = 2) |\n\
                    | 4 | 245.00 (-2.00 %) | 230.00 | **246.00** | +0.41 % (K = 1) |\n";
        assert_eq!(grid(&reference, &now), want);
        assert_eq!(grid(&reference, &reference).lines().next(), Some("| streams | K = 1 | K = 2 |"), "nothing to choose from");
    }

    #[test]
    fn the_report_says_how_large_a_loss_the_run_could_have_seen() {
        // Five passes around 100 with a standard deviation of `sd`.
        let cell = |key: &str, sd: f64| {
            let values = [-sd, -sd, 0.0, sd, sd].map(|off| 100.0 + off);
            json!({"key": key, "summary": {"tok_s_incl_ttft": {"values": values}}})
        };
        let env = |settings: &[Value]| json!({"results": {"settings": settings}});
        let (busy, quiet) = (env(&[cell("a", 2.0), cell("b", 0.2), cell("c", 2.0)]), env(&[cell("a", 0.2), cell("b", 0.2), cell("c", 0.2)]));
        let varies = "The passes of a setting vary by";
        let of = "(standard deviation, median of the settings).";
        let found = |loss: &str| format!("A loss of about {loss} % is found nine times in ten; a smaller one may go unnoticed.\n");
        assert_eq!(spread(&busy, &busy), format!("{varies} 2.0 % {of} {}", found("4.6")));
        assert_eq!(spread(&quiet, &quiet), format!("{varies} 0.2 % {of} {}", found("1.2")));
        // A reference from a busy machine hides losses from a run on a quiet one.
        assert_eq!(spread(&busy, &quiet), format!("{varies} 0.2 % {of} {}", found("3.3")));
        assert_eq!(spread(&env(&[]), &busy), format!("{varies} 2.0 % {of}\n"), "nothing to compare with");
        let one_pass = env(&[json!({"key": "a", "summary": {"tok_s_incl_ttft": {"values": [100.0]}}})]);
        assert_eq!(spread(&one_pass, &one_pass), "");
    }

    #[test]
    fn what_the_engine_drafted_is_said_where_k_does_not_say_it() {
        let cell = |c: u64, k: K, drafts: f64| json!({"concurrency": c, "k": k.json(), "summary": {"drafts_per_step": drafts}});
        let e = |cells: &[Value]| json!({"results": {"settings": cells}});
        let as_asked = [cell(1, K::Fixed(0), 0.0), cell(8, K::Fixed(1), 0.99), cell(1, K::Fixed(2), 1.98)];
        assert_eq!(drafts(&e(&as_asked)), "");
        let chosen = [cell(4, K::Fixed(2), 1.04), cell(8, K::Fixed(2), 1.01), cell(1, K::Auto, 1.98), cell(8, K::Auto, 0.99)];
        let want = "Drafts a step the engine made at K = 2: 1.04 at c4, 1.01 at c8.\nDrafts a step the engine made at K = auto: 1.98 at c1, 0.99 at c8.\n";
        assert_eq!(drafts(&e(&[&as_asked[..], &chosen].concat())), want);
    }

    #[test]
    fn more_streams_than_there_are_prompts_are_measured_but_are_no_reference() {
        let mut e = measure(&sweep(&[1], &[K::Fixed(2)]), MockConfig::default());
        e["results"]["settings"][0]["concurrency"] = json!(32);
        assert!(reference_of(&e).is_err_and(|why| why.contains("32 streams on 16 suite prompts")), "{:?}", reference_of(&e));
    }
}

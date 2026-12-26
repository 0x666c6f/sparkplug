//! An opt-in diagnostic for public built-in G-X1 reports from matched builds.
use serde_json::{json, Value};
use sparkplug_format::checksum::{blake3, hex};
use sparkplug_format::header::FileHeader;

use super::{k, target, Screens, TokenId, GATE_MAX_TOKENS, GATE_PROMPTS, PROMPTS};
use crate::bench::report::{self, TargetInfo};
use crate::cli::{BenchArgs, Suite};
use crate::fail::{Fail, Result};

pub(in crate::bench) const FIELD: &str = "exactness_digests";
pub(super) const SCHEMA: u32 = 1;
const BUILTIN: &str = "200b51c892e94487";
const INPUT: &str = "input_ids_blake3";
const GREEDY: &str = "greedy_ids_blake3";
// Fields emitted by bench::config for the current report schema. Optional values are
// present as null; equal but truncated objects must not establish comparability.
const ENGINE_FIELDS: &[&str] = &[
    "backend",
    "profile",
    "max_context",
    "mtp_k",
    "residency",
    "mlock",
    "expert_ring",
    "serial_start",
    "router_min_k",
    "router_cum_mass",
    "router_unpruned_blocks",
    "no_router_pruning",
    "no_head_screen",
    "no_draft_screen",
    "no_dual_stream",
    "mtp_reuse_selection",
    "step_batch",
    "mtp_full_batch",
    "drafts",
    "head_audit",
    "no_telemetry",
    "precapture",
    "packed_scales",
    "cpu_affinity",
    "ram_tier",
    "ssd_cache",
    "ssd_cache_budget",
    "on_demand_kv",
    "vision",
    "vision_cache_next_use",
    "vision_repetition_penalty",
    "no_w2_columns",
    "prefill_fp8",
];

fn is_hex(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn valid_hex(value: &Value, len: usize) -> Option<&str> {
    value.as_str().filter(|s| s.len() == len && is_hex(s))
}

pub(in crate::bench) fn check_digest_args(a: &BenchArgs) -> Result<()> {
    let Some(payload) = a.exactness_digests.as_deref() else { return Ok(()) };
    if payload.len() != 64 || !is_hex(payload) {
        return Err(Fail::usage("--exactness-digests needs the verified payload BLAKE3 (64 lowercase hex digits)"));
    }
    if a.url.is_some() || !matches!(a.suite, Suite::Exactness | Suite::All) || a.max_tokens != GATE_MAX_TOKENS {
        return Err(Fail::usage("--exactness-digests needs local --suite exactness or all with --max-tokens 256"));
    }
    if matches!(a.suite, Suite::Exactness) && (a.prompt.is_some() || a.prompt_file.is_some()) {
        return Err(Fail::usage("--exactness-digests uses the built-in exactness prompts"));
    }
    Ok(())
}

pub(super) fn capture_payload<'a>(a: &'a BenchArgs, source: &str, builtin: bool) -> Option<&'a str> {
    a.exactness_digests
        .as_deref()
        .filter(|_| source == "builtin" && builtin && a.max_tokens == GATE_MAX_TOKENS && target::fingerprint(&PROMPTS.join("\n")) == BUILTIN)
}

/// Bind the operator's separately verified payload digest to the artifact actually opened for
/// this section. The loader already checked its index. The diagnostic does not read the payload.
pub(super) fn provenance(payload: &str, h: &FileHeader, info: &TargetInfo, max_context: u32, max_k: u8) -> std::result::Result<Value, &'static str> {
    if hex(&h.payload_blake3) != payload {
        return Err("verified payload digest does not match the loaded artifact");
    }
    Ok(json!({
        "schema": SCHEMA, "suite_blake3_16": BUILTIN,
        "artifact": {
            "uuid": info.artifact_uuid, "arch": info.arch, "recipe": info.recipe, "header_crc32c": h.header_crc32c,
            "index_blake3": hex(&h.index_blake3), "payload_blake3": payload,
        },
        "execution": {
            "backend": info.backend, "residency": info.residency, "runtime_profile": info.runtime_profile,
            "runtime_profile_requested": info.runtime_profile_requested, "max_context": max_context, "max_k": max_k,
        },
    }))
}

fn token_digest(role: u8, ids: &[TokenId]) -> String {
    const DOMAIN: &[u8] = b"sparkplug.exactness.token-ids.v1\0";
    let mut bytes = Vec::with_capacity(DOMAIN.len() + 9 + std::mem::size_of_val(ids));
    bytes.extend_from_slice(DOMAIN);
    bytes.push(role);
    bytes.extend_from_slice(&(ids.len() as u64).to_le_bytes());
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    hex(&blake3(&bytes))
}

pub(super) fn record(row: &mut Value, input: &[TokenId], greedy: &[TokenId]) {
    row[INPUT] = json!(token_digest(0, input));
    row[GREEDY] = json!(token_digest(1, greedy));
}

fn exactness_section(r: &Value) -> Option<&Value> {
    match r["suite"].as_str()? {
        "exactness" if r.get("suites").is_none() => Some(r),
        "all" => r["suites"].get("exactness"),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct Row<'a> {
    input_len: u64,
    input: &'a str,
    greedy: &'a str,
}

struct Snapshot<'a> {
    artifact: &'a Value,
    execution: &'a Value,
    engine: &'a Value,
    rows: [Row<'a>; GATE_PROMPTS],
}

fn text(v: &Value) -> bool {
    v.as_str().is_some_and(|s| !s.is_empty())
}

fn passing_gate(report: &Value) -> bool {
    let Some(gates) = report["gates"].as_array() else { return false };
    let mut exact = gates.iter().filter(|g| g["id"] == "G-X1");
    exact.next().is_some_and(|g| g["suite"] == "exactness" && g["verdict"] == "pass") && exact.next().is_none()
}

fn rows(section: &Value) -> Option<[Row<'_>; GATE_PROMPTS]> {
    let rows = section["prompts"].as_array().filter(|rows| rows.len() == GATE_PROMPTS)?;
    let mut slots = [None; GATE_PROMPTS];
    for row in rows {
        let i = usize::try_from(row["prompt"].as_u64()?).ok()?;
        let prompt = PROMPTS.get(i)?;
        if row["prompt_blake3_16"] != target::fingerprint(prompt)
            || row["tokens"] != GATE_MAX_TOKENS
            || row["identical"] != true
            || row.get("first_difference") != Some(&Value::Null)
        {
            return None;
        }
        let row =
            Row { input_len: row["prompt_tokens"].as_u64().filter(|n| *n > 0)?, input: valid_hex(&row[INPUT], 64)?, greedy: valid_hex(&row[GREEDY], 64)? };
        if slots[i].replace(row).is_some() {
            return None;
        }
    }
    // A row at every distinct index in a fixed-size suite is required.
    let complete: Vec<Row<'_>> = slots.into_iter().collect::<Option<_>>()?;
    complete.try_into().ok()
}

fn snapshot(r: &Value) -> std::result::Result<Snapshot<'_>, &'static str> {
    let s = exactness_section(r).ok_or("missing exactness section")?;
    let d = &s[FIELD];
    if r["schema"] != report::SCHEMA || r.get("incomplete").is_some() {
        return Err("incomplete or unsupported bench report");
    }
    if d.get("unavailable").is_some() {
        return Err("verified payload digest does not match the loaded artifact");
    }
    if d["schema"] != SCHEMA || d["suite_blake3_16"] != BUILTIN {
        return Err("missing or unsupported public built-in digests");
    }
    let build = &r["sparkplug"];
    let revision = build["git_sha"].as_str().is_some_and(|s| (12..=64).contains(&s.len()) && is_hex(s));
    if !revision || !text(&build["features"]) || !text(&build["abi"]) {
        return Err("missing build identity");
    }
    if !passing_gate(r)
        || s["prompt_source"] != "builtin"
        || s["differing_prompts"] != 0
        || s["k"] != k::GATE_K.json()
        || s["mode"] != "speculative"
        || s["max_tokens"] != GATE_MAX_TOKENS
        || s["tokens_compared"] != GATE_PROMPTS as u64 * u64::from(GATE_MAX_TOKENS)
        || s["screens"] != Screens::GATE.json()
        || s["full_head"] != true
    {
        return Err("requires a complete passing built-in G-X1 run at fixed K = 2");
    }
    let artifact = &d["artifact"];
    if !text(&artifact["arch"])
        || !text(&artifact["recipe"])
        || valid_hex(&artifact["uuid"], 32).is_none()
        || valid_hex(&artifact["index_blake3"], 64).is_none()
        || valid_hex(&artifact["payload_blake3"], 64).is_none()
        || !artifact["header_crc32c"].is_u64()
    {
        return Err("missing artifact identity");
    }
    if ["uuid", "arch", "recipe"].iter().any(|key| artifact[*key] != r["artifact"][*key]) {
        return Err("exactness and report artifact identities differ");
    }
    let execution = &d["execution"];
    let config = &r["config"];
    let engine = &config["engine"];
    if r["target"]["kind"] != "local"
        || config["suite"] != r["suite"]
        || config["max_tokens"] != GATE_MAX_TOKENS
        || ["backend", "residency", "runtime_profile", "runtime_profile_requested"].iter().any(|key| !text(&execution[*key]))
        || execution["max_k"].as_u64().unwrap_or(0) < 2
        || execution["max_context"].as_u64().unwrap_or(0) == 0
        || ENGINE_FIELDS.iter().any(|key| engine.get(*key).is_none())
        || !text(&engine["backend"])
        || !text(&engine["profile"])
        || !engine["drafts"].is_array()
        || !engine["max_context"].is_u64()
        || !engine["mtp_k"].is_u64()
    {
        return Err("missing engine configuration");
    }
    if r["suite"] == "exactness"
        && ["backend", "residency", "runtime_profile", "runtime_profile_requested"].iter().any(|key| execution[*key] != r["target"][*key])
    {
        return Err("exactness and report execution settings differ");
    }
    if ["cpus", "mem_total_bytes"].iter().any(|key| r["host"][*key].as_u64().unwrap_or(0) == 0) {
        return Err("missing host resource identity");
    }
    Ok(Snapshot { artifact, execution, engine, rows: rows(s).ok_or("missing, duplicate or invalid public prompt rows")? })
}

fn compare(old: &Value, new: &Value) -> std::result::Result<Value, &'static str> {
    let (a, b) = (snapshot(old)?, snapshot(new)?);
    if a.artifact != b.artifact {
        return Err("artifact identity differs");
    }
    if a.engine != b.engine || a.execution != b.execution || ["abi", "features"].iter().any(|key| old["sparkplug"][*key] != new["sparkplug"][*key]) {
        return Err("engine configuration or build features differ");
    }
    if ["cpus", "mem_total_bytes"].iter().any(|key| old["host"][*key] != new["host"][*key]) {
        return Err("recorded host resources differ");
    }
    let (mut input_changed, mut greedy_changed) = (vec![], vec![]);
    for (i, (a, b)) in a.rows.iter().zip(&b.rows).enumerate() {
        if a.input != b.input {
            input_changed.push(i);
        } else if a.input_len != b.input_len {
            return Err("matching input digests have different token counts");
        } else if a.greedy != b.greedy {
            greedy_changed.push(i);
        }
    }
    let status = if input_changed.is_empty() && greedy_changed.is_empty() { "match" } else { "different" };
    Ok(json!({"status": status, "prompts": GATE_PROMPTS, "input_changed": input_changed, "greedy_changed": greedy_changed}))
}

pub(in crate::bench) fn compare_digests(old: &Value, new: &Value) -> Option<Value> {
    [old, new]
        .iter()
        .any(|r| exactness_section(r).is_some_and(|s| s.get(FIELD).is_some()))
        .then(|| compare(old, new).unwrap_or_else(|reason| json!({"status": "unknown", "why": reason})))
}

pub(in crate::bench) fn digest_summary(result: &Value) -> Option<String> {
    let prefix = "G-X1 cross-build token digests";
    match result["status"].as_str()? {
        "match" => Some(format!("{prefix} match on all {GATE_PROMPTS} prompts")),
        "different" => Some(format!(
            "{prefix} differ. Input changed at {}. Greedy output changed on matched inputs at {} (zero-based prompt indices).",
            result["input_changed"], result["greedy_changed"]
        )),
        "unknown" => Some(format!("{prefix} are unknown ({})", result["why"].as_str()?)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::bench::exactness::{first_difference, gate, prompt_row, Compared, Run};
    use crate::bench::report::{Section, Started};
    use crate::cli::{Cli, Command};

    fn args(suite: &str, extra: &[&str]) -> BenchArgs {
        let cli = Cli::try_parse_from([&["sparkplug", "bench", "synthetic.splug", "--suite", suite][..], extra].concat()).unwrap();
        let Command::Bench(a) = cli.command else { unreachable!() };
        a
    }

    #[test]
    fn digests_are_opt_in_and_only_the_actual_builtin_text_source_can_supply_ids() {
        let digest = "a".repeat(64);
        let flag = ["--exactness-digests", digest.as_str()];
        assert_eq!(capture_payload(&args("exactness", &[]), "builtin", true), None);
        let builtin = args("exactness", &flag);
        assert!(check_digest_args(&builtin).is_ok());
        assert_eq!(capture_payload(&builtin, "builtin", true), Some(digest.as_str()));
        for (extra, source) in [(["--prompt", PROMPTS[0]], "flag"), (["--prompt-file", "same-as-builtin.txt"], "file:same-as-builtin.txt")] {
            let custom = args("exactness", &[flag, extra].concat());
            assert!(check_digest_args(&custom).is_err());
            assert_eq!(capture_payload(&custom, source, true), None, "even an exact copy has custom provenance");
            let all = args("all", &[flag, extra].concat());
            assert!(check_digest_args(&all).is_ok());
            assert_eq!(capture_payload(&all, source, true), None);
            assert_eq!(capture_payload(&all, "builtin", true), Some(digest.as_str()));
        }
        assert_eq!(capture_payload(&builtin, "builtin", false), None);
        assert!(check_digest_args(&args("exactness", &["--exactness-digests", &"G".repeat(64)])).is_err());
        assert!(check_digest_args(&args("decode", &flag)).is_err());
        assert!(check_digest_args(&args("all", &[flag, ["--max-tokens", "255"]].concat())).is_err());
    }

    #[test]
    fn digest_framing_keeps_role_order_count_and_all_32_bits() {
        let ids = [0x0102_0304, 0x0506_0708];
        let framed = b"sparkplug.exactness.token-ids.v1\0\x00\x02\x00\x00\x00\x00\x00\x00\x00\x04\x03\x02\x01\x08\x07\x06\x05";
        assert_eq!(token_digest(0, &ids), hex(&blake3(framed)));
        assert_ne!(token_digest(0, &ids), token_digest(1, &ids));
        assert_ne!(token_digest(0, &ids), token_digest(0, &[ids[1], ids[0]]));
        assert_ne!(token_digest(0, &ids), token_digest(0, &ids[..1]));
    }

    #[test]
    fn artifact_attestation_has_to_match_the_loaded_header() {
        let header = FileHeader { payload_blake3: [0xac; 32], ..FileHeader::default() };
        assert!(provenance(&"ad".repeat(32), &header, &TargetInfo::default(), 131_072, 2).is_err());
        let bound = provenance(&"ac".repeat(32), &header, &TargetInfo::default(), 131_072, 2).unwrap();
        assert_eq!(bound["artifact"]["payload_blake3"], "ac".repeat(32));
    }

    #[derive(PartialEq, Eq)]
    enum Mutation {
        None,
        BothArms,
        OnlyInput,
        OnlyK,
    }

    fn fixture(suite: &str, revision: &str, mutation: Mutation, enabled: bool) -> (Value, Vec<Section>) {
        let run = |ids| Run { ids, tok_s: 100.0, mean_a: 1.0, mode: "speculative".into() };
        let mut differing = 0;
        let rows: Vec<_> = PROMPTS
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let mut input = [i as u32, 100, 200];
                let mut greedy: Vec<_> = (0..GATE_MAX_TOKENS).map(|p| p + i as u32 * GATE_MAX_TOKENS).collect();
                if i == 7 {
                    if mutation == Mutation::BothArms {
                        greedy[127] += 100_000;
                    }
                    if mutation == Mutation::OnlyInput {
                        input[1] += 100_000;
                    }
                }
                let mut spec = greedy.clone();
                if i == 7 && mutation == Mutation::OnlyK {
                    spec[127] += 100_000;
                }
                let (greedy, spec) = (run(greedy), run(spec));
                let first = first_difference(&greedy.ids, &spec.ids);
                differing += first.is_some() as usize;
                let mut row = prompt_row(i, text, &input, &greedy, &spec, first);
                if enabled {
                    record(&mut row, &input, &greedy.ids);
                }
                row
            })
            .collect();
        let screens = Screens::GATE;
        let protocol = Compared { differing, k: k::GATE_K, prompts: GATE_PROMPTS, builtin: true, max_tokens: GATE_MAX_TOKENS, short: 0, screens };
        let target = TargetInfo {
            kind: "local",
            judged: true,
            artifact_uuid: Some("12".repeat(16)),
            arch: Some("nemochonk_nano".into()),
            recipe: Some("mxfp4".into()),
            backend: "synthetic".into(),
            residency: Some("device".into()),
            runtime_profile: Some("moe".into()),
            runtime_profile_requested: Some("auto".into()),
            ..TargetInfo::default()
        };
        let mut s = Section {
            name: "exactness".into(),
            mode: "speculative".into(),
            k: Some(k::GATE_K),
            target: target.clone(),
            gates: vec![gate(protocol, None)],
            ..Section::default()
        };
        s.body = json!({
            "prompt_source": "builtin", "max_tokens": GATE_MAX_TOKENS, "prompts": rows, "full_head": true, "screens": screens.json(),
            "differing_prompts": differing, "tokens_compared": GATE_PROMPTS as u64 * u64::from(GATE_MAX_TOKENS)
        })
        .as_object()
        .unwrap()
        .clone();
        s.metric("differing_prompts", differing as f64);
        if enabled {
            let header = FileHeader { header_crc32c: 42, index_blake3: [0xab; 32], payload_blake3: [0xac; 32], ..FileHeader::default() };
            let digests = provenance(&"ac".repeat(32), &header, &target, 131_072, 2).unwrap();
            s.body.insert(FIELD.into(), digests);
        }
        let a = if suite == "all" { args(suite, &["--prompt", "Custom decode text"]) } else { args(suite, &[]) };
        let mut sections = vec![];
        if suite == "all" {
            let mut decode = Section { name: "decode".into(), target, k: Some(k::K::Fixed(0)), mode: "lossless_k0".into(), ..Section::default() };
            decode.body.insert("prompt_source".into(), json!("flag"));
            sections.push(decode);
        }
        sections.push(s);
        let cfg = crate::bench::config(&a, &[]);
        let run = report::Run { suite, config: cfg, stamp: Started::now().stamp(), incomplete: None };
        let mut result = report::build(&run, &sections);
        result["sparkplug"]["git_sha"] = json!(revision);
        (result, sections)
    }

    #[test]
    fn a_shared_mutation_leaves_both_direct_gates_passing_and_changes_one_digest() {
        let (a, _) = fixture("exactness", "aaaaaaaaaaaa", Mutation::None, true);
        let (b, _) = fixture("exactness", "bbbbbbbbbbbb", Mutation::BothArms, true);
        assert_eq!(a["gates"][0]["verdict"], "pass");
        assert_eq!(b["gates"], a["gates"]);
        let legacy_rows = |report: &Value| {
            let mut rows = report["prompts"].as_array().unwrap().clone();
            for row in &mut rows {
                let row = row.as_object_mut().unwrap();
                row.remove(INPUT).unwrap();
                row.remove(GREEDY).unwrap();
            }
            rows
        };
        assert_eq!(legacy_rows(&a), legacy_rows(&b));
        let changed: Vec<_> = (0..GATE_PROMPTS).filter(|i| a["prompts"][*i][GREEDY] != b["prompts"][*i][GREEDY]).collect();
        assert_eq!(changed, [7]);
        let comparison = report::compare(&a, &b, "saved.json");
        assert_eq!(comparison.json["deltas"]["exactness.differing_prompts"]["delta"], 0.0);
        assert_eq!(comparison.json[FIELD], json!({"status": "different", "prompts": 32, "input_changed": [], "greedy_changed": [7]}));
        assert!(comparison.text().contains("Greedy output changed on matched inputs at [7]"));
    }

    #[test]
    fn input_changes_and_k_arm_changes_have_distinct_evidence() {
        let (a, _) = fixture("exactness", "aaaaaaaaaaaa", Mutation::None, true);
        let (input, _) = fixture("exactness", "bbbbbbbbbbbb", Mutation::OnlyInput, true);
        let (spec, _) = fixture("exactness", "cccccccccccc", Mutation::OnlyK, true);
        assert_eq!(input["gates"], a["gates"]);
        assert_eq!(compare(&a, &input).unwrap(), json!({"status": "different", "prompts": 32, "input_changed": [7], "greedy_changed": []}));
        assert_eq!(spec["gates"][0]["verdict"], "fail");
        assert_eq!(spec["differing_prompts"], 1);
        assert_eq!(spec["prompts"][7]["first_difference"], 127);
        assert_eq!(spec["prompts"][7][GREEDY], a["prompts"][7][GREEDY]);
        assert_eq!(report::compare(&a, &spec, "saved.json").json[FIELD]["status"], "unknown");
    }

    #[test]
    fn standalone_nested_and_shuffled_storage_keep_the_same_prompt_keys() {
        let (a, _) = fixture("exactness", "aaaaaaaaaaaa", Mutation::None, true);
        let (mut b, sections) = fixture("all", "bbbbbbbbbbbb", Mutation::None, true);
        b["suites"]["exactness"]["prompts"].as_array_mut().unwrap().reverse();
        assert!(b.get(FIELD).is_none());
        assert!(b["suites"]["decode"].get(FIELD).is_none());
        assert_eq!(b["suites"]["decode"]["prompt_source"], "flag");
        let c = report::compare(&a, &b, "saved.json");
        assert!(!c.comparable, "legacy metric comparison still cares about suite and mode");
        assert_eq!(c.json[FIELD]["status"], "match");
        assert_eq!(report::compare(&b, &a, "saved.json").json[FIELD]["status"], "match");
        assert!(report::markdown(&b, &sections, Some(&c)).contains("G-X1 cross-build token digests match on all 32 prompts"));
    }

    #[test]
    fn equal_but_incomplete_engine_records_and_mismatched_host_or_envelope_are_unknown() {
        let (a, _) = fixture("exactness", "aaaaaaaaaaaa", Mutation::None, true);
        let mut partial = a.clone();
        partial["config"]["engine"].as_object_mut().unwrap().remove("no_dual_stream");
        assert_eq!(report::compare(&partial, &partial, "saved.json").json[FIELD]["status"], "unknown");
        let mut other = a.clone();
        other["host"]["cpus"] = json!(a["host"]["cpus"].as_u64().unwrap() + 1);
        assert_eq!(report::compare(&a, &other, "saved.json").json[FIELD]["status"], "unknown");
        let mut inconsistent = a.clone();
        inconsistent["target"]["backend"] = json!("elsewhere");
        assert_eq!(report::compare(&a, &inconsistent, "saved.json").json[FIELD]["status"], "unknown");
    }

    #[test]
    fn incomplete_or_unmatched_evidence_stays_unknown_and_default_output_stays_legacy() {
        let (a, _) = fixture("exactness", "aaaaaaaaaaaa", Mutation::None, true);
        let (legacy, _) = fixture("exactness", "bbbbbbbbbbbb", Mutation::None, false);
        assert!(legacy.get(FIELD).is_none() && legacy["prompts"][0].get(INPUT).is_none() && legacy["prompts"][0].get(GREEDY).is_none());
        assert!(report::compare(&legacy, &legacy, "saved.json").json.get(FIELD).is_none());
        assert_eq!(report::compare(&a, &legacy, "saved.json").json[FIELD]["status"], "unknown");

        type Mutator = fn(&mut Value);
        let cases: [(&str, Mutator); 14] = [
            ("duplicate", |r| r["prompts"][1] = r["prompts"][0].clone()),
            ("missing", |r| {
                r["prompts"].as_array_mut().unwrap().pop();
            }),
            ("shuffled prompt identity", |r| r["prompts"][1]["prompt_blake3_16"] = r["prompts"][0]["prompt_blake3_16"].clone()),
            ("short generation", |r| r["prompts"][0]["tokens"] = json!(255)),
            ("truncated digest", |r| r["prompts"][0][GREEDY] = json!("f".repeat(63))),
            ("missing digest", |r| {
                r["prompts"][0].as_object_mut().unwrap().remove(INPUT);
            }),
            ("different config", |r| r["config"]["engine"]["max_context"] = json!(64)),
            ("different runtime", |r| r[FIELD]["execution"]["runtime_profile"] = json!("dense")),
            ("different effective K", |r| r["k"] = json!("auto")),
            ("different payload with the same UUID", |r| r[FIELD]["artifact"]["payload_blake3"] = json!("f".repeat(64))),
            ("different index with the same UUID", |r| r[FIELD]["artifact"]["index_blake3"] = json!("f".repeat(64))),
            ("different envelope artifact", |r| r["artifact"]["uuid"] = json!("ff".repeat(16))),
            ("incomplete", |r| r["incomplete"] = json!({"exit_code": 6})),
            ("different digest version", |r| r[FIELD]["schema"] = json!(2)),
        ];
        for (name, mutate) in cases {
            let mut b = a.clone();
            mutate(&mut b);
            let result = report::compare(&a, &b, "saved.json").json;
            assert_eq!(result[FIELD]["status"], "unknown", "{name}: {result}");
        }
    }
}

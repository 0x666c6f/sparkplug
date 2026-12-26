//! `sparkplug doctor` with the real binary, held against `sparkplug serve` with the same flags. The
//! checks themselves are tested on made-up machines in `src/doctor.rs`.
mod common;

use std::net::TcpListener;
use std::path::PathBuf;

use common::{bin, code, dense_fixture, fixture, full_disk, qwen4_fixture, run, s, stderr, stdout, three_tap_artifact, Server};
use serde_json::Value;
use sparkplug_core::ids::ArchId;
use sparkplug_core::telemetry::Telemetry;
use sparkplug_diag::{Meta, Reason, Redactor};
use sparkplug_format::header::FileHeader;
use sparkplug_ssd_cache::os::OsVfs;
use sparkplug_ssd_cache::vfs::Vfs;
use sparkplug_ssd_cache::SsdCacheConfig;

fn doctor(args: &[&str]) -> (i32, Value) {
    let o = run(&[&["doctor", "--json"], args].concat());
    let v: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}\n{}", stdout(&o), stderr(&o)));
    assert_eq!(v["exit_code"], code(&o), "{v}");
    assert_eq!(v["ok"], code(&o) == 0, "{v}");
    for c in v["checks"].as_array().unwrap() {
        let finding = matches!(c["status"].as_str().unwrap(), "warn" | "fail");
        assert!(!finding || c["advice"].is_string(), "a finding without advice: {c}");
    }
    (code(&o), v)
}

fn check<'a>(v: &'a Value, name: &str) -> &'a Value {
    v["checks"].as_array().unwrap().iter().find(|c| c["check"] == name).unwrap_or_else(|| panic!("no check {name}: {v}"))
}

const CHECKS: [&str; 8] = ["port", "driver", "artifact", "page_cache", "huge_pages", "memlock", "memory", "self_check"];

#[test]
fn a_setup_that_works_passes_every_check() {
    let artifact = s(&fixture().artifact);
    let (exit, v) = doctor(&[artifact, "--port", "0"]);
    assert_eq!(exit, 0, "{v}");
    assert_eq!(v["checks"].as_array().unwrap().iter().map(|c| c["check"].as_str().unwrap()).collect::<Vec<_>>(), CHECKS);
    let a = check(&v, "artifact");
    assert_eq!((a["status"].as_str(), a["data"]["arch"].as_str()), (Some("ok"), Some("tiny_fixture")));
    assert_eq!(check(&v, "driver")["status"], "skipped", "the reference backend needs none");
    let m = &check(&v, "memory")["data"];
    let parts = ["weights_bytes", "slots_bytes", "checkpoints_bytes", "ram_tier_bytes", "ssd_cache_bytes", "scratch_bytes"].map(|p| m[p].as_u64().unwrap());
    assert_eq!(m["needed_bytes"].as_u64(), Some(parts.iter().sum()));
    // The same as text: a line per check, then the verdict.
    let o = run(&["doctor", artifact, "--port", "0"]);
    let text = stdout(&o);
    for name in CHECKS {
        assert_eq!(text.lines().filter(|l| l.split_whitespace().nth(1) == Some(name)).count(), 1, "{name}:\n{text}");
    }
    assert!(text.ends_with("serve would start\n"), "{text}");
}

#[test]
fn a_draft_layer_without_its_head_only_warns_when_asked_to_draft() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.splug");
    let o = run(&["convert", "--from-safetensors", s(&fixture().paths.checkpoint), "-o", s(&path)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    for (model, k, max, status) in [(&path, "2", 0, "warn"), (&path, "0", 0, "ok"), (&fixture().artifact, "2", 2, "ok")] {
        let (exit, v) = doctor(&[s(model), "--port", "0", "--mtp-k", k]);
        assert_eq!(exit, 0, "{v}");
        let a = check(&v, "artifact");
        assert_eq!(a["data"]["requested_mtp_k"], k.parse::<u8>().unwrap());
        assert_eq!(a["data"]["max_mtp_k"], max);
        assert_eq!(a["status"], status, "{a}");
        if status == "warn" {
            assert!(a["detail"].as_str().unwrap().contains("K = 0"));
            assert!(a["advice"].as_str().unwrap().contains("--shortlist-first"));
        }
    }
}

/// Nothing but the machine: no artifact, and in a build without CUDA no GPU either.
#[test]
fn doctor_runs_without_an_artifact() {
    let (_, v) = doctor(&["--port", "0"]);
    assert_eq!(v["checks"].as_array().unwrap().len(), CHECKS.len());
    for name in ["artifact", "page_cache", "memory", "self_check"] {
        assert_eq!(check(&v, name)["status"], "skipped", "{v}");
    }
    let (exit, v) = doctor(&["--backend", "reference", "--port", "0"]);
    assert_eq!(exit, 0, "{v}");
}

/// The claim of the exit code: each of these setups stops `serve`, and `doctor` ends with the same
/// code without starting it.
#[test]
fn doctor_ends_with_the_exit_code_of_serve() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let good = std::fs::read(&f.artifact).unwrap();
    let write = |name: &str, change: &dyn Fn(&mut Vec<u8>)| -> PathBuf {
        let mut bytes = good.clone();
        change(&mut bytes);
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    };
    let arch = |id: u32| {
        move |b: &mut Vec<u8>| {
            let mut h = FileHeader::decode(&b[..256]).unwrap();
            h.arch_id = id;
            b[..256].copy_from_slice(&h.encode());
        }
    };
    let payload = FileHeader::decode(&good[..256]).unwrap().payload_offset as usize;
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let (missing, junk) = (dir.path().join("missing.splug"), write("junk.splug", &|b| b.fill(0x42)));
    let (cut, index) = (write("cut.splug", &|b| b.truncate(b.len() / 2)), write("index.splug", &|b| b[5000] ^= 1));
    let (weights, unknown) = (write("weights.splug", &|b| b[payload + 100] ^= 1), write("unknown.splug", &arch(0x7777)));
    let (not_ours, own) = (dir.path().join("answers.json"), write("own.splug", &|_| {}));
    let cache = dir.path().join("cache");
    let answers = r#"{"sparkplug_self_check": 1, "artifact_uuid": "00", "prompts": [{"name": "a", "text": "a", "prompt": [1], "tokens": [2]}]}"#;
    std::fs::write(&not_ours, answers).unwrap();
    let good = &f.artifact;
    let (known, beyond) = (dir.path().join("known.json"), dir.path().join("beyond.json"));
    let o = run(&["serve", s(good), "--checkpoint-budget", "1MiB", "--self-check-record", "--self-check", s(&known)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let mut edited: Value = serde_json::from_slice(&std::fs::read(&known).unwrap()).unwrap();
    edited["prompts"][0]["tokens"][0] = 1_000_000.into();
    std::fs::write(&beyond, edited.to_string()).unwrap();
    let mut cases = vec![
        (vec![s(&missing)], 6, "artifact"),
        (vec![s(dir.path())], 3, "artifact"),
        (vec![s(&junk)], 3, "artifact"),
        (vec![s(&cut)], 3, "artifact"),
        (vec![s(&index)], 3, "artifact"),
        (vec![s(&unknown)], 3, "artifact"),
        (vec![s(&weights), "--verify-payload"], 3, "artifact"),
        (vec![s(good), "--profile", "dense"], 2, "artifact"),
        (vec![s(good), "--residency", "hybrid"], 4, "driver"),
        (vec![s(&dense_fixture().artifact), "--backend", "cuda"], 4, "driver"),
        (vec![s(&qwen4_fixture().artifact), "--backend", "cuda"], 4, "driver"),
        (vec![s(&qwen4_fixture().artifact), "--router-min-k", "4"], 4, "artifact"),
        (vec![s(&junk), "--port", &port], 6, "port"),
        (vec![s(good), "--trace-out", "/no/such/folder/trace.jsonl"], 6, "trace_out"),
        (vec![s(good), "--trace-out", s(dir.path())], 6, "trace_out"),
        (vec![s(&own), "--trace-out", s(&own)], 2, "trace_out"),
        (vec![s(good), "--self-check", s(&not_ours), "--trace-out", s(&not_ours)], 2, "trace_out"),
        (vec![s(good), "--ssd-cache", s(dir.path())], 6, "ssd_cache"),
        (vec![s(good), "--ssd-cache", s(&junk)], 6, "ssd_cache"),
        (vec![s(good), "--ssd-cache", s(&cache), "--ssd-cache-budget", "1KiB"], 2, "ssd_cache"),
        // `serve` knows that before it looks at the directory.
        (vec![s(good), "--ssd-cache", s(&junk), "--ssd-cache-budget", "1KiB"], 2, "ssd_cache"),
        (vec![s(good), "--ram-tier", "1KiB"], 2, "memory"),
        (vec![s(&dense_fixture().artifact), "--ram-tier", "1KiB"], 2, "memory"),
        (vec![s(good), "--ram-tier", "1KiB", "--memory-reserve", "1000000GiB"], 5, "memory"),
        (vec![s(good), "--kv-pool", "4096", "--on-demand-kv"], 2, "memory"),
        (vec![s(good), "--kv-pool", "4096", "--ssd-cache", s(&cache)], 2, "memory"),
        (vec![s(&dense_fixture().artifact), "--kv-pool", "4096"], 2, "memory"),
        (vec![s(&qwen4_fixture().artifact), "--kv-pool", "4096"], 2, "memory"),
        (vec![s(good), "--kv-pool", "4096", "--memory-reserve", "1000000GiB"], 5, "memory"),
        (vec![s(good), "--port", &port], 6, "port"),
        (vec![s(good), "--host", "203.0.113.7"], 6, "port"),
        (vec![s(good), "--memory-reserve", "1000000GiB"], 5, "memory"),
        (vec![s(good), "--self-check", s(&missing)], 6, "self_check"),
        (vec![s(good), "--self-check", s(&junk)], 2, "self_check"),
        (vec![s(good), "--self-check", s(&not_ours)], 2, "self_check"),
        // `serve` reads the known answers first.
        (vec![s(&junk), "--self-check", s(&missing)], 6, "self_check"),
        (vec![s(&junk), "--self-check", s(&junk)], 2, "self_check"),
        (vec![s(good), "--self-check", s(&known), "--max-context", "64"], 2, "self_check"),
        (vec![s(good), "--self-check", s(&beyond)], 2, "self_check"),
        (vec![s(good), "--self-check-record", "--self-check", "off"], 2, "self_check"),
        (vec![s(good), "--self-check-record", "--self-check", s(&junk)], 2, "self_check"),
        (vec![s(&own), "--self-check-record", "--self-check", s(&own)], 2, "self_check"),
        (vec![s(&junk), "--self-check-record", "--self-check", "/no/such/folder/answers.json"], 6, "self_check"),
        // It verifies the weights unasked: the answers are worth no more than they are.
        (vec![s(&weights), "--self-check-record"], 3, "artifact"),
    ];
    // Two faults in one: the footer no longer matches the header, and there is no GPU for it.
    let nano = write("nano.splug", &arch(ArchId::NEMOCHONK_NANO.0));
    if !cfg!(feature = "cuda") {
        cases.extend([(vec![s(&nano)], 4, "driver"), (vec![s(good), "--backend", "cuda"], 4, "driver"), (vec![s(good), "--backend", "shadow"], 4, "driver")]);
    }
    for (args, want, failing) in cases {
        let (exit, v) = doctor(&args);
        let serve = run(&[&["serve", "--checkpoint-budget", "1MiB"], &args[..]].concat());
        assert_eq!((exit, code(&serve)), (want, want), "{args:?}\ndoctor: {v}\nserve: {}", stderr(&serve));
        let first = v["checks"].as_array().unwrap().iter().find(|c| c["status"] == "fail").unwrap();
        assert_eq!(first["check"], failing, "{args:?}: {v}");
    }
    assert!(std::fs::read(&own).unwrap() == std::fs::read(good).unwrap(), "the trace went over the artifact");
    assert_eq!(std::fs::read_to_string(&not_ours).unwrap(), answers);
    let ranges = [
        ["--max-concurrency", "17"],
        ["--slots", "0"],
        ["--kv-pool", "255"],
        ["--kv-pool", "2147483649"],
        ["--max-context", "10"],
        ["--max-prefill-rows", "0"],
        ["--max-prefill-rows", "8193"],
        ["--queue-capacity", "0"],
        ["--served-model-name", "two words"],
    ];
    for flags in ranges {
        for command in ["doctor", "serve"] {
            let o = run(&[&[command, s(good)], &flags[..]].concat());
            assert_eq!((code(&o), stderr(&o).contains(flags[0])), (2, true), "{command} {flags:?}: {}", stderr(&o));
        }
    }
}

/// Who follows the advice gets on: it speaks of the flags that were given, and of a command that there is.
#[test]
fn the_advice_is_about_what_was_found() {
    let dir = tempfile::tempdir().unwrap();
    let cut = dir.path().join("cut.splug");
    let whole = std::fs::read(&fixture().artifact).unwrap();
    std::fs::write(&cut, &whole[..whole.len() / 2]).unwrap();
    let router = "leave --profile and the --router flags out: `serve` takes this artifact with their defaults";
    let damaged = "the file is damaged, no artifact, or of another version: copy it again, or write it again with `sparkplug convert`";
    let cases = [
        (vec![s(&dense_fixture().artifact), "--router-min-k", "4"], 2, router),
        (vec![s(&dense_fixture().artifact), "--no-router-pruning"], 2, router),
        (vec![s(&qwen4_fixture().artifact), "--router-min-k", "4"], 4, router),
        (vec![s(&cut)], 3, damaged),
        (vec![s(&fixture().artifact), "--profile", "dense"], 2, router),
    ];
    for (args, want, advice) in cases {
        let (exit, v) = doctor(&[&args[..], &["--port", "0"]].concat());
        assert_eq!((exit, check(&v, "artifact")["advice"].as_str()), (want, Some(advice)), "{args:?}: {v}");
    }
}

/// `serve` makes the file of --trace-out, or empties it. Doctor only looks.
#[test]
fn the_trace_file_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (new, old) = (dir.path().join("new.jsonl"), dir.path().join("old.jsonl"));
    std::fs::write(&old, "a record").unwrap();
    for file in [&new, &old] {
        let (exit, v) = doctor(&[s(&fixture().artifact), "--port", "0", "--trace-out", s(file)]);
        assert_eq!((exit, check(&v, "trace_out")["status"].as_str()), (0, Some("ok")), "{v}");
    }
    assert!(!new.exists());
    assert_eq!(std::fs::read_to_string(&old).unwrap(), "a record");
}

/// `serve` makes the directory of --ssd-cache and marks it. Doctor only looks.
#[test]
fn the_cache_directory_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (new, empty, used) = (dir.path().join("a/new"), dir.path().join("empty"), dir.path().join("used"));
    std::fs::create_dir(&empty).unwrap();
    let first = run(&["run", s(&fixture().artifact), "-p", "hello", "--max-tokens", "2", "--ssd-cache", s(&used)]);
    assert_eq!(code(&first), 0, "{}", stderr(&first));
    // On a drive with less than that free the cache would save nothing.
    let room = OsVfs.free_bytes(dir.path()).unwrap() >= SsdCacheConfig::default().min_free_bytes;
    let expected = if room { "ok" } else { "warn" };
    for cache in [&new, &empty, &used] {
        let (exit, v) = doctor(&[s(&fixture().artifact), "--port", "0", "--ssd-cache", s(cache)]);
        assert_eq!((exit, check(&v, "ssd_cache")["status"].as_str()), (0, Some(expected)), "{v}");
    }
    assert!(!dir.path().join("a").exists() && std::fs::read_dir(&empty).unwrap().next().is_none());
}

/// A model without GDP state has no use for the cache: `serve` starts, whatever the directory is, and leaves it alone.
#[test]
fn a_cache_that_the_model_does_not_use_stops_nobody() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a file");
    std::fs::write(&file, "of somebody else").unwrap();
    let dense = &dense_fixture().artifact;
    for flags in [&["--ssd-cache", s(dir.path())][..], &["--ssd-cache", s(&file), "--ssd-cache-budget", "1KiB"]] {
        let (exit, v) = doctor(&[&[s(dense), "--port", "0"], flags].concat());
        assert_eq!((exit, check(&v, "ssd_cache")["status"].as_str()), (0, Some("warn")), "{v}");
        Server::try_start_on(dense, flags).unwrap_or_else(|(code, says)| panic!("exit {code:?}: {says}"));
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "nothing was made there");
}

/// `serve --self-check-record` does not listen, and its file need not be there yet. One that is may be from other flags.
#[test]
fn known_answers_can_be_recorded_beside_a_server() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("answers.json");
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let flags = [s(&fixture().artifact), "--port", &port, "--checkpoint-budget", "1MiB", "--self-check", s(&file), "--self-check-record"];
    for more in [&[][..], &["--router-min-k", "2"]] {
        let (flags, before) = ([&flags[..], more].concat(), std::fs::read(&file).ok());
        let (exit, v) = doctor(&flags);
        let status = |name| check(&v, name)["status"].as_str();
        assert_eq!((exit, status("port"), status("self_check")), (0, Some("skipped"), Some("ok")), "{v}");
        assert_eq!(std::fs::read(&file).ok(), before, "doctor only looks");
        let o = run(&[&["serve"], &flags[..]].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
    }
    // They need more room than a slot has: with `auto` the server starts, and does without.
    let auto = dir.path().join("a.splug");
    std::fs::copy(&fixture().artifact, &auto).unwrap();
    std::fs::rename(&file, dir.path().join("a.selfcheck.json")).unwrap();
    for (context, status, prompts) in [("4096", "ok", 6), ("256", "ok", 5), ("64", "warn", 6)] {
        let (exit, v) = doctor(&[s(&auto), "--port", "0", "--router-min-k", "2", "--max-context", context]);
        let c = check(&v, "self_check");
        assert_eq!((exit, c["status"].as_str(), c["data"]["prompts"].as_u64()), (0, Some(status), Some(prompts)), "{context}: {v}");
    }
}

/// More than any machine has: said, and not tried.
#[test]
fn memory_that_is_not_there_fails_with_5() {
    let (exit, v) = doctor(&[s(&fixture().artifact), "--port", "0", "--checkpoint-budget", "1048576GiB"]);
    assert_eq!((exit, check(&v, "memory")["status"].as_str()), (5, Some("fail")), "{v}");
}

/// Nobody sees what it has found. Its exit code says it still.
#[test]
fn a_finding_that_cannot_be_printed_keeps_its_exit_code() {
    let o = bin().args(["doctor", s(&fixture().artifact), "--port", "0", "--checkpoint-budget", "1048576GiB"]).stdout(full_disk()).output().unwrap();
    let says = "sparkplug: stdout: No space left on device (os error 28)\n";
    assert!(code(&o) == 5 && stderr(&o).ends_with(says), "exit {}: {}", code(&o), stderr(&o));
}

#[test]
fn doctor_reads_the_flags_where_serve_does() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("sparkplug.toml");
    std::fs::write(&file, format!("[serve]\nartifact = {:?}\nport = 0\nmax_context = 256\nslots = 3\n", fixture().artifact)).unwrap();
    let o = bin().env("SPARKPLUG_SLOTS", "2").args(["doctor", "--json", "--config", s(&file), "--max-context", "128"]).output().unwrap();
    let v: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", stderr(&o)));
    let m = &check(&v, "memory")["data"];
    assert_eq!((m["slots"].as_u64(), m["max_context"].as_u64()), (Some(2), Some(128)), "variable over file, flag over file: {v}");
    assert_eq!(check(&v, "port")["data"]["port"], 0, "the file's");
    assert_eq!(code(&o), 0);
}

#[test]
fn a_three_tap_drafter_is_supported() {
    let dir = tempfile::tempdir().unwrap();
    let (exit, v) = doctor(&[s(&three_tap_artifact(dir.path())), "--port", "0"]);
    let a = check(&v, "artifact");
    assert_eq!((exit, a["status"].as_str()), (0, Some("ok")), "{v}");
    assert_eq!(a["data"]["three_tap"], true);
    // Every program runs the fusion of such a drafter, and none can be said to run without it: the field that said so was
    // `false` for every artifact since then.
    assert!(a["data"].get("unfused_drafter").is_none(), "{a}");
    assert!(a["detail"].as_str().unwrap().contains("3-tap"), "{a}");
}

/// A server's bundle says what was wrong with it, to a person and to a program. The machine at hand, the variables of
/// a server on it and the exit code have nothing to do with that.
#[test]
fn a_bundle_is_read_instead_of_this_machine() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparkplug-bundle-of-a-fault.tar.gz");
    let tel = Telemetry::default();
    let parts = [sparkplug_diag::trace(&tel, &[]), sparkplug_diag::fault("the device does not answer", &tel)];
    let reason = Reason::Fault { message: "the device does not answer".into() };
    let mut bytes = vec![];
    sparkplug_diag::write(&parts, &Meta::now(reason, "0.1.0", "6d795e7"), &Redactor::new(), &mut bytes).unwrap();
    std::fs::write(&path, &bytes).unwrap();

    let o = bin().args(["doctor", "--bundle", s(&path)]).env("SPARKPLUG_MODEL", "/no/such.splug").output().unwrap();
    let text = stdout(&o);
    assert_eq!((code(&o), stderr(&o).as_str()), (0, ""), "{text}");
    assert!(text.starts_with("bundle ") && text.contains("\nversion  sparkplug 0.1.0, commit 6d795e7\n"), "{text}");
    assert!(text.contains("\ncritical engine_failed      the engine failed: the device does not answer\n"), "{text}");
    let o = run(&["doctor", "--json", "--bundle", s(&path)]);
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!((code(&o), &v["findings"][0]["kind"], &v["bundle"]["git_sha"]), (0, &"engine_failed".into(), &"6d795e7".into()), "{v}");

    // A file that is not whole, one that is something else, and one that is not there.
    std::fs::write(&path, &bytes[..bytes.len() - 100]).unwrap();
    let o = run(&["doctor", "--bundle", s(&path)]);
    assert_eq!((code(&o), stdout(&o).as_str()), (3, ""));
    assert!(stderr(&o).contains("sparkplug-bundle-of-a-fault.tar.gz: damaged: "), "{}", stderr(&o));
    std::fs::write(&path, "{}").unwrap();
    let o = run(&["doctor", "--bundle", s(&path)]);
    assert_eq!((code(&o), stdout(&o).as_str()), (3, ""), "{}", stderr(&o));
    let o = run(&["doctor", "--bundle", s(&dir.path().join("nothing"))]);
    assert_eq!((code(&o), stdout(&o).as_str()), (6, ""), "{}", stderr(&o));
}

#[test]
fn small_budgets_fail_before_weight_placement() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = &fixture().artifact;
    for (flag, name) in [("--ram-tier", "memory"), ("--ssd-cache-budget", "ssd_cache")] {
        let path = dir.path().join(name);
        let flags = ["--ssd-cache", s(&path), "--log-level", "debug", flag];
        let with = |bytes| [&flags[..], &[bytes]].concat();
        let preflight = |bytes| doctor(&[&[s(artifact), "--port", "0"], &with(bytes)[..]].concat());
        let (exit, v) = preflight("1KiB");
        let failure = check(&v, name);
        assert_eq!((exit, failure["status"].as_str()), (2, Some("fail")), "{v}");
        let least = failure["data"]["minimum_bytes"].as_u64().unwrap();
        let short = (least - 1).to_string();
        let (exit, v) = preflight(&short);
        let (status, log) = Server::try_start_on(artifact, &with(&short)).err().expect("it started");
        assert_eq!((exit, status), (2, Some(2)), "{v}\n{log}");
        let why = check(&v, name)["detail"].as_str().unwrap();
        assert!(why.contains(flag) && why.contains(&format!("{least} bytes")) && log.contains(why), "{v}\n{log}");
        assert!(!path.exists(), "{log}");

        let enough = least.to_string();
        assert_eq!(preflight(&enough).0, 0);
        let server = Server::try_start_on(artifact, &with(&enough)).unwrap_or_else(|(_, log)| panic!("{log}"));
        for event in ["starting SSD prefix cache worker", "placing weights", "artifact loaded"] {
            assert!(!log.contains(event), "{log}");
            assert_eq!(server.log.iter().filter(|l| l.contains(event)).count(), 1, "{:?}", server.log);
        }
    }
}

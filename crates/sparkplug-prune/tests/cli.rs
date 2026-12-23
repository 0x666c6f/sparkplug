//! The `sparkplug-prune` binary, end to end: every subcommand on synthetic checkpoints, what it
//! prints, and what it exits with (0 success, 1 an error, 2 a parity check that does not hold, a
//! calibration target out of reach or a usage error).
use std::fs::OpenOptions;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Command, Stdio};

use sparkplug_core::engine::RouterConfig;
use sparkplug_prune::fixture::LayerFixture;
use sparkplug_prune::payload::{FfnGeom, PayloadKind};

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str]) -> Out {
    let out = Command::new(env!("CARGO_BIN_EXE_sparkplug-prune")).args(args).output().expect("the binary runs");
    Out { code: out.status.code().expect("an exit code"), stdout: String::from_utf8(out.stdout).unwrap(), stderr: String::from_utf8(out.stderr).unwrap() }
}

fn ok(args: &[&str]) -> Out {
    let out = run(args);
    assert_eq!(out.code, 0, "`{}` failed:\n{}\n{}", args.join(" "), out.stdout, out.stderr);
    out
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn a_checkpoint_goes_through_every_command() {
    let dir = tempfile::tempdir().unwrap();
    let (ckpt, pack, json) = (dir.path().join("ckpt"), dir.path().join("experts.spprmask"), dir.path().join("census.json"));

    // fixture: packed MXFP4 experts as the reference checkpoint stores them, plus a drafter.
    let out = ok(&["fixture", s(&ckpt), "--layers", "2", "--experts", "6", "--hidden", "256", "--dead", "0.3", "--mtp", "--seed", "3"]);
    let geom = FfnGeom::new(256, 64, 64);
    let planted: usize = (0..2).map(|i| LayerFixture::generate(i, PayloadKind::Mxfp4, geom, 6, 3, 0.3).dead_units()).sum::<usize>()
        + LayerFixture::generate(2, PayloadKind::Mxfp4, geom, 6, 3 ^ 0x4D54, 0.3).dead_units();
    assert!(out.stdout.contains(&format!("{planted} dead units planted")), "{}", out.stdout);

    // analyze: the census finds what was planted, prices it in two kinds, labels its projections.
    let out = ok(&["analyze", s(&ckpt), "--target", "w25", "--companions", "--threads", "2", "--json", s(&json)]);
    assert!(out.stdout.contains("criterion: exact zero"), "{}", out.stdout);
    assert!(out.stdout.contains("bytes removed if the experts are stored as `mxfp4`") && out.stdout.contains("stored as `w25`"), "{}", out.stdout);
    assert!(out.stdout.contains("[ROOFLINE]") && out.stdout.contains("[ESTIMATE]"), "{}", out.stdout);
    assert!(out.stderr.contains("SafeTensors"), "{}", out.stderr);
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let layers = doc["analysis"]["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 3);
    assert_eq!(layers.iter().map(|l| l["dead_units_sampled"].as_u64().unwrap()).sum::<u64>(), planted as u64);
    assert!(layers.iter().all(|l| l["kind"] == "mxfp4" && l["n_experts"] == 6 && l["sampled"] == 6));
    assert!(!doc["projections"].as_array().unwrap().is_empty());

    // repack: writes the pack and proves a sample of it before returning.
    let out = ok(&["repack", s(&ckpt), "-o", s(&pack), "--threads", "2"]);
    assert!(out.stdout.contains("lossless (every mask checked against its record), with records"), "{}", out.stdout);
    assert!(out.stdout.contains("claimed lossless: PASS") && out.stdout.contains("bit-exact"), "{}", out.stdout);
    assert!(pack.is_file());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3, "checkpoint, JSON, pack: no temporary file is left");

    // verify: checksums alone, then parity over every expert against the checkpoint.
    let out = ok(&["verify", s(&pack)]);
    assert!(out.stdout.contains("index:") && out.stdout.contains("records: BLAKE3"), "{}", out.stdout);
    let out = ok(&["verify", s(&pack), "--source", s(&ckpt), "--per-layer", "0", "--inputs", "3"]);
    assert!(out.stdout.contains("parity over 18 experts"), "{}", out.stdout);
    assert_eq!(out.stdout.matches("bit-exact over").count(), 3, "masked, reference and routed sums: {}", out.stdout);
    assert!(out.stdout.contains("claimed lossless: PASS"));

    // prove: the same proof straight from the checkpoint, nothing written.
    let before = std::fs::read_dir(dir.path()).unwrap().count();
    let out = ok(&["prove", s(&ckpt), "--per-layer", "0", "--threads", "2"]);
    assert!(out.stdout.contains("parity over 18 experts") && out.stdout.contains("claimed lossless: PASS"), "{}", out.stdout);
    assert_eq!(out.stdout.matches("bit-exact over").count(), 3, "{}", out.stdout);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), before);
    ok(&["prove", s(&ckpt), "--granularity", "aligned", "--layers", "1", "--per-layer", "2"]);

    // inspect: the header, the layers, one expert's mask words and index table.
    let out = ok(&["inspect", s(&pack), "--expert", "1:1"]);
    assert!(
        out.stdout.contains("prune pack v1.0") && out.stdout.contains("criterion: exact-zero") && out.stdout.contains("lossless: every mask was checked"),
        "{}",
        out.stdout
    );
    assert!(out.stdout.contains("layer 1 expert 1:") && out.stdout.contains("row_base | group_base"), "{}", out.stdout);
    // Expert 1 of a fixture layer has blocks 0–2 dead and block 3 live.
    assert!(out.stdout.contains("| 3 | 192..256 | 0xffffffffffffffff | 0 | 0 |") && out.stdout.contains("| total | | | 64 | 2 |"), "{}", out.stdout);
    assert_eq!(run(&["inspect", s(&pack), "--expert", "9:0"]).code, 1);
    assert_eq!(run(&["inspect", s(&pack), "--expert", "nine"]).code, 1);
}

#[test]
fn masks_travel_between_packs_and_lossy_masks_must_be_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("ckpt");
    ok(&[
        "fixture",
        s(&ckpt),
        "--kind",
        "f16",
        "--gated",
        "--layers",
        "1",
        "--experts",
        "5",
        "--hidden",
        "200",
        "--d-in",
        "48",
        "--d-out",
        "24",
        "--dead",
        "0.2",
    ]);

    // A census: masks only, every dead unit, to be priced again by whoever takes it over.
    let masks = dir.path().join("census.spprmask");
    let out = ok(&["repack", s(&ckpt), "-o", s(&masks), "--masks-only", "--census"]);
    assert!(out.stdout.contains("masks only"), "{}", out.stdout);
    assert_eq!(run(&["repack", s(&ckpt), "-o", s(&masks), "--census"]).code, 2, "--census is for masks-only packs");
    let taken = dir.path().join("from-census.spprmask");
    let out = ok(&["repack", s(&ckpt), "-o", s(&taken), "--masks-from", s(&masks)]);
    assert!(out.stdout.contains("lossless (every mask checked against its record)"), "{}", out.stdout);
    assert!(ok(&["inspect", s(&taken)]).stdout.contains("criterion: external"));
    ok(&["verify", s(&taken), "--source", s(&ckpt), "--per-layer", "0"]);

    // An epsilon above every weight kills every unit. Refused, unless the loss is accepted.
    let lossy = dir.path().join("lossy.spprmask");
    let out = run(&["repack", s(&ckpt), "-o", s(&lossy), "--epsilon", "100"]);
    assert_eq!(out.code, 1);
    assert!(out.stderr.contains("not lossless") && !lossy.exists(), "{}", out.stderr);
    let out = ok(&["repack", s(&ckpt), "-o", s(&lossy), "--epsilon", "100", "--allow-lossy"]);
    assert!(out.stdout.contains("NOT lossless") && out.stdout.contains("not claimed lossless: PASS"), "{}", out.stdout);
    assert!(ok(&["inspect", s(&lossy)]).stdout.contains("criterion: epsilon (ε = 1e2)"));
    // Such a pack still does exactly what its masks say, and `verify` reports both facts.
    let out = ok(&["verify", s(&lossy), "--source", s(&ckpt), "--per-layer", "0"]);
    assert!(out.stdout.contains("with dead activations zeroed: bit-exact") && out.stdout.contains("outputs differ"), "{}", out.stdout);
}

#[test]
fn damage_and_misuse_exit_non_zero() {
    let dir = tempfile::tempdir().unwrap();
    let (ckpt, other, pack) = (dir.path().join("ckpt"), dir.path().join("other"), dir.path().join("p.spprmask"));
    ok(&["fixture", s(&ckpt), "--layers", "1", "--experts", "4", "--hidden", "128"]);
    ok(&["fixture", s(&other), "--layers", "1", "--experts", "4", "--hidden", "128", "--seed", "2"]);
    ok(&["repack", s(&ckpt), "-o", s(&pack)]);

    // A pack is tied to the records it was made from.
    let out = run(&["verify", s(&pack), "--source", s(&other)]);
    assert_eq!(out.code, 1);
    assert!(out.stderr.contains("checksum mismatch") && out.stderr.contains("not made from this record"), "{}", out.stderr);

    // One flipped bit in a record, one in the index.
    let good = std::fs::read(&pack).unwrap();
    let records_offset = u64::from_le_bytes(good[96..104].try_into().unwrap()) as usize;
    for (at, what) in [(records_offset + 5, "records_blake3"), (4096 + 12, "layer_table_crc32c"), (40, "header_crc32c")] {
        let mut bad = good.clone();
        bad[at] ^= 0x04;
        let path = dir.path().join("bad.spprmask");
        std::fs::write(&path, &bad).unwrap();
        let out = run(&["verify", s(&path)]);
        assert_eq!(out.code, 1, "byte {at}");
        assert!(out.stderr.contains("checksum mismatch") && out.stderr.contains(what), "byte {at}: {}", out.stderr);
    }
    let path = dir.path().join("short.spprmask");
    std::fs::write(&path, &good[..good.len() - 4096]).unwrap();
    assert!(run(&["verify", s(&path)]).stderr.contains("truncated"));

    // Things that are not what the command needs.
    assert_eq!(run(&["inspect", s(&ckpt.join("consolidated-00001-of-00001.safetensors"))]).code, 1);
    let out = run(&["analyze", s(&pack)]);
    assert_eq!(out.code, 1);
    assert!(out.stderr.contains("is a prune pack, not a source"), "{}", out.stderr);
    assert_eq!(run(&["analyze", s(&dir.path().join("missing"))]).code, 1);
    assert_eq!(run(&["repack", s(&ckpt), "-o", s(&dir.path().join("no/such/dir/p"))]).code, 1);
    assert_eq!(run(&["repack", s(&ckpt), "-o", s(&pack), "--layers", "99"]).code, 1);
    assert_eq!(run(&["repack", s(&ckpt), "-o", s(&pack), "--align-record", "100"]).code, 1);
    assert_eq!(run(&["fixture", s(&dir.path().join("w")), "--kind", "w25"]).code, 1, "W25 has no SafeTensors naming");
    assert_eq!(run(&["fixture", s(&dir.path().join("g")), "--gated"]).code, 1, "packed MXFP4 experts have no gate");
    assert_eq!(run(&["analyze", s(&ckpt), "--target", "int8"]).code, 2);
    assert_eq!(run(&["project"]).code, 1);
    assert_eq!(run(&["project", "--saved-mb", "99999"]).code, 1);

    // Work that would be less than what was asked for, or nothing at all, is no success.
    let fails = |args: &[&str], why: &str| {
        let out = run(args);
        assert!(out.code == 1 && out.stderr.contains(why) && !out.stdout.contains("PASS"), "{args:?}: {} {}{}", out.code, out.stdout, out.stderr);
    };
    fails(&["verify", s(&pack), "--source", s(&ckpt), "--inputs", "0"], "proves nothing");
    fails(&["prove", s(&ckpt), "--inputs", "0"], "proves nothing");
    fails(&["analyze", s(&ckpt), "--per-layer", "0"], "at least one expert");
    // An epsilon without an end is not below zero, and is not told that it is.
    for command in [&["analyze", s(&ckpt)][..], &["repack", s(&ckpt), "-o", s(&dir.path().join("inf.spprmask")), "--allow-lossy"]] {
        fails(&[command, &["--epsilon", "inf"]].concat(), "epsilon inf is not a finite non-negative number");
        fails(&[command, &["--epsilon", "NaN"]].concat(), "epsilon NaN is not a finite non-negative number");
    }
    assert!(!dir.path().join("inf.spprmask").exists());
    let new = dir.path().join("new.spprmask");
    for command in [
        &["analyze", s(&ckpt)][..],
        &["repack", s(&ckpt), "-o", s(&new)],
        &["verify", s(&pack)],
        &["verify", s(&pack), "--index-only", "--source", s(&ckpt)],
        &["verify", s(&pack), "--index-only"],
        &["prove", s(&ckpt)],
        &["selftest"],
    ] {
        fails(&[command, &["--threads", "0"]].concat(), "0 threads do no work");
    }
    fails(&["repack", s(&ckpt), "-o", s(&new), "--layers", "0,99"], "no layer 99");
    fails(&["prove", s(&ckpt), "--layers", "0,99"], "no layer 99");
    fails(&["fixture", s(&dir.path().join("d")), "--dead", "10"], "a share");
    assert!(!new.exists() && !dir.path().join("d").exists());
    // A bar that no expert can reach leaves every expert dense.
    let out = ok(&["repack", s(&ckpt), "-o", s(&new), "--min-gain", &usize::MAX.to_string()]);
    assert!(out.stdout.contains("0 of 512 hidden units pruned"), "{}", out.stdout);
    assert!(std::fs::read(&pack).unwrap() == good, "a failed repack leaves the existing pack alone");
}

/// Standard output that fails is an error, and not a panic that takes the work of an hour with it. A
/// reader that has left is no error, and neither is a standard error that nobody takes.
#[test]
fn what_was_found_out_is_not_lost_with_the_standard_output() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let (ckpt, trace, pack, census, l6) = (at("ckpt"), at("routes.jsonl"), at("p.spprmask"), at("census.json"), at("l6.json"));
    let full = || Stdio::from(OpenOptions::new().write(true).open("/dev/full").unwrap());
    let left = || Stdio::from(OwnedFd::from(UnixStream::pair().unwrap().0));
    let run_into = |args: &[&str], stdout: Stdio, stderr: Stdio| {
        let out = Command::new(env!("CARGO_BIN_EXE_sparkplug-prune")).args(args).stdout(stdout).stderr(stderr).output().expect("the binary runs");
        (out.status.code(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    ok(&["fixture", s(&ckpt), "--layers", "2", "--experts", "11", "--hidden", "128", "--routes", s(&trace)]);
    let analyze = ["analyze", s(&ckpt), "--json", s(&census)];
    let calibrate = ["calibrate", s(&trace), "--json", s(&l6)];
    let repack = ["repack", s(&ckpt), "-o", s(&pack)];
    let texts = [ok(&analyze).stdout, ok(&calibrate).stdout];
    ok(&repack);

    // Each command with the file it is to leave behind, whatever becomes of its two outputs.
    let commands: [(&[&str], Option<&Path>); 8] = [
        (&analyze, Some(&census)),
        (&calibrate, Some(&l6)),
        (&repack, Some(&pack)),
        (&["verify", s(&pack), "--source", s(&ckpt)], None),
        (&["prove", s(&ckpt)], None),
        (&["inspect", s(&pack), "--expert", "1:1"], None),
        (&["project", "--mean-active", "7"], None),
        (&["selftest"], None),
    ];
    for (args, file) in commands {
        let expected = file.map(|path| std::fs::read(path).unwrap());
        let into = |stdout: Stdio, stderr: Stdio| {
            file.iter().for_each(|path| std::fs::remove_file(path).unwrap());
            let (code, stdout, stderr) = run_into(args, stdout, stderr);
            assert!(file.map(|path| std::fs::read(path).unwrap_or_default()) == expected, "{args:?}: {code:?}, and its file is not there: {stderr}");
            (code, stdout, stderr)
        };
        let (code, _, stderr) = into(left(), Stdio::piped());
        assert!(code == Some(0) && !stderr.contains("error"), "{args:?}, a reader that has left: {code:?} {stderr}");
        let (code, _, stderr) = into(full(), Stdio::piped());
        let last = stderr.lines().last().unwrap_or_default();
        assert!(code == Some(1) && last.starts_with("error: I/O error: stdout: "), "{args:?}, a full disk: {code:?} {stderr}");
        let (code, stdout, _) = into(Stdio::piped(), full());
        assert!(code == Some(0) && !stdout.is_empty(), "{args:?}, a full disk under standard error: {code:?} {stdout}");
    }
    // A fixture wants a directory of its own each time.
    for (name, stdout, code) in [("a", left(), 0), ("b", full(), 1)] {
        assert_eq!(run_into(&["fixture", s(&at(name))], stdout, full()).0, Some(code), "{name}");
    }
    // The error itself may be what cannot be told.
    assert_eq!(run_into(&["prove", s(&at("missing"))], Stdio::piped(), full()).0, Some(1));

    // The other way round, too: the tables are there although the JSON is not, and both are named if both are lost.
    let nowhere = at("no/such/file.json");
    for (args, text) in [&analyze, &calibrate].into_iter().zip(&texts) {
        let args = [args[0], args[1], args[2], s(&nowhere)];
        let out = run(&args);
        assert!(out.code == 1 && out.stdout == *text && out.stderr.contains("file.json: No such file"), "{args:?}: {} {}", out.code, out.stderr);
        let (code, _, stderr) = run_into(&args, full(), Stdio::piped());
        assert!(code == Some(1) && stderr.contains("stdout: ") && stderr.contains("file.json: No such file"), "{args:?}: {code:?} {stderr}");
    }
}

#[test]
fn projections_are_labelled_and_reproduce_the_step_model() {
    // ADR-012's figure: 1.954% of the routed-expert bytes of a c1 step.
    let out = ok(&["project", "--routed-share", "1.954"]);
    assert!(out.stdout.contains("[ROOFLINE]") && out.stdout.contains("[ESTIMATE]"), "{}", out.stdout);
    assert!(out.stdout.contains("a step of 4049.7 MB that stops streaming 21.47 MB"), "{}", out.stdout);
    // The reference point of SPEC.md §4.3: 110.95 tok/s at 225 GB/s, 132.69 at 273 GB/s.
    assert!(out.stdout.contains("110.95") && out.stdout.contains("132.69"), "{}", out.stdout);
    assert!(
        !out.stdout.lines().any(|l| l.contains("tok/s") && !(l.contains("[ESTIMATE]") || l.contains("[ROOFLINE]") || l.starts_with('|'))),
        "an unlabelled projection:\n{}",
        out.stdout
    );
    let out = ok(&["project", "--saved-mb", "0"]);
    assert!(out.stdout.contains("+0.00%") || out.stdout.contains("0.00%"), "{}", out.stdout);
    // A step that streams nothing or everything has no throughput to project, and no more than all of the
    // routed-expert bytes can go.
    for step in ["0", "-1", "inf", "nan"] {
        let out = run(&["project", "--saved-mb", "0", &format!("--step-mb={step}")]);
        assert!(out.code == 1 && out.stderr.contains("a step streams") && out.stdout.is_empty(), "{step}: {}{}", out.stdout, out.stderr);
    }
    for share in ["100.1", "-1", "nan"] {
        let out = run(&["project", &format!("--routed-share={share}")]);
        assert!(out.code == 1 && out.stderr.contains("of the routed-expert bytes") && out.stdout.is_empty(), "{share}: {}{}", out.stdout, out.stderr);
    }
    assert!(ok(&["project", "--routed-share", "100"]).stdout.contains("stops streaming 1098.90 MB"));
}

fn json_of(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn a_trace_is_calibrated_and_the_setting_scored_on_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let (ckpt, trace, pack, json) = (at("ckpt"), at("routes.jsonl"), at("p.spprmask"), at("l6.json"));
    // Block 27 is the last of the 28 layers, and the drafter's layer is not in the trace.
    let shape = ["--layers", "28", "--experts", "24", "--hidden", "128", "--dead", "0.3", "--mtp"];
    let out = ok(&[&["fixture", s(&ckpt), "--routes", s(&trace)], &shape[..]].concat());
    assert!(out.stdout.contains("route trace: 1792 windows, 5376 rows of 10 routes, 28 blocks"), "{}", out.stdout);
    ok(&["repack", s(&ckpt), "-o", s(&pack), "--census", "--masks-only"]);

    // The target is L6's if none is given. The setting is what a run then needs, and it is lossy.
    let args = ["calibrate", s(&trace), "--pack", s(&pack), "--json", s(&json)];
    let out = ok(&args);
    assert!(out.stderr.contains("route trace: 1792 windows"), "{}", out.stderr);
    let doc = json_of(&json);
    let (found, default, setting) = (&doc["calibration"], &doc["comparison"]["default"], &doc["comparison"]["setting"]);
    let number = |v: &serde_json::Value| v.as_f64().unwrap_or_else(|| panic!("{v} is no number"));
    assert_eq!((&found["goal"]["mean_active"], &found["goal"]["max_kl"]), (&7.0.into(), &serde_json::Value::Null));
    assert!(number(&setting["mean_active"]) <= 7.0 && number(&setting["mean_active"]) > 6.9 && number(&default["mean_active"]) > 8.0, "{doc}");
    assert_eq!((&setting["lossy"], &default["lossy"], &found["misses_target"]), (&true.into(), &false.into(), &false.into()));
    for name in ["min_k", "cum_mass", "mean_active", "kl_nats"] {
        assert_eq!(found["best"][name], setting[name]);
    }
    let (min_k, cum_mass) = (setting["min_k"].to_string(), setting["cum_mass"].to_string());
    let flags = format!("--router-min-k {min_k} --router-cum-mass {cum_mass} --router-unpruned-blocks 27");
    assert_eq!(doc["comparison"]["flags"], flags.as_str());
    assert!(out.stdout.contains(&format!("flags: `{flags}` (`lossy`)")), "{}", out.stdout);
    // It reads fewer records than the default, and the pack has fewer bytes of each.
    for name in ["records_read", "dense_bytes_read", "pack_bytes_read"] {
        assert!(number(&setting[name]) < number(&default[name]), "{name}: {doc}");
    }
    assert!(number(&setting["pack_bytes_read"]) < number(&setting["dense_bytes_read"]));
    // 28 routers with ten routes are the reference model's: the step is projected, and labelled.
    assert!(out.stdout.contains("[ESTIMATE]") && out.stdout.contains("tok/s before") && out.stdout.contains("passes no gate"), "{}", out.stdout);

    // The same trace gives the same answer.
    let first = std::fs::read(&json).unwrap();
    let again = ok(&args);
    assert!(again.stdout == out.stdout && std::fs::read(&json).unwrap() == first);

    // The setting on its own, as one would score it on other texts: the same numbers.
    let out = ok(&["calibrate", s(&trace), "--setting", &format!("{min_k}:{cum_mass}"), "--pack", s(&pack), "--json", s(&json)]);
    let scored = json_of(&json);
    assert!(scored["calibration"].is_null() && scored["comparison"] == doc["comparison"] && !out.stdout.contains("goal:"), "{scored}");
    // The default setting is the engine's, blocks that are not pruned included.
    let engine = RouterConfig::default();
    ok(&["calibrate", s(&trace), "--setting", &format!("{}:{}", engine.min_k, engine.cum_mass), "--json", s(&json)]);
    let scored = json_of(&json);
    assert_eq!(scored["comparison"]["setting"], scored["comparison"]["default"]);
    assert_eq!(scored["comparison"]["unpruned_blocks"], serde_json::json!(engine.unpruned_blocks));
    assert!(scored["comparison"]["default"]["pack_bytes_read"].is_null());

    // A cap that the target does not fit under holds, and the exit status says that it was missed.
    let out = run(&["calibrate", s(&trace), "--target-k", "7", "--max-kl", "0.1", "--json", s(&json)]);
    let doc = json_of(&json);
    let best = &doc["calibration"]["best"];
    assert_eq!((out.code, &doc["calibration"]["misses_target"]), (2, &true.into()), "{}", out.stderr);
    assert!(out.stdout.contains("keeps the target out of reach"), "{}", out.stdout);
    assert!(number(&best["kl_nats"]) <= 0.1 && number(&best["mean_active"]) > 7.0, "{best}");
    // Without a target the same cap is a goal of its own, and met.
    ok(&["calibrate", s(&trace), "--max-kl", "0.1", "--json", s(&json)]);
    assert_eq!(json_of(&json)["calibration"]["best"]["mean_active"], best["mean_active"]);
}

#[test]
fn what_cannot_be_calibrated_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let (ckpt, small, trace, pack) = (at("ckpt"), at("small"), at("routes.jsonl"), at("small.spprmask"));
    ok(&["fixture", s(&ckpt), "--layers", "2", "--experts", "16", "--hidden", "64", "--routes", s(&trace)]);
    ok(&["fixture", s(&small), "--layers", "2", "--experts", "11", "--hidden", "64"]);
    ok(&["repack", s(&small), "-o", s(&pack), "--masks-only"]);
    let fails = |args: &[&str], code: i32, why: &str| {
        let out = run(&[&["calibrate"], args].concat());
        assert!(out.code == code && out.stderr.contains(why) && out.stdout.is_empty(), "{args:?}: {} {}{}", out.code, out.stdout, out.stderr);
    };
    fails(&[s(&trace), "--pack", s(&pack)], 1, "which the pack does not have");
    fails(&[s(&trace), "--pack", s(&trace)], 1, "bad magic");
    fails(&[s(&trace), "--target-k", "0.5"], 1, "no thresholds keep 0.5 routes a row or fewer: this trace has 1.000");
    // A cap does not make such a target one that only the cap keeps away.
    fails(&[s(&trace), "--target-k", "0.5", "--max-kl", "100"], 1, "no thresholds keep 0.5 routes a row or fewer: this trace has 1.000");
    fails(&[s(&trace), "--target-k", "NaN", "--max-kl", "100"], 1, "no thresholds keep NaN routes a row or fewer");
    fails(&[s(&trace), "--max-kl", "-1"], 2, "unexpected argument");
    fails(&[s(&trace), "--max-kl=-1"], 1, "0 nats or more");
    fails(&[s(&at("missing.jsonl"))], 1, "missing.jsonl");
    for (setting, why) in [("6", "MIN_K:CUM_MASS"), ("0:0.9", "1 route or more"), ("6:1.5", "1 route or more")] {
        fails(&[s(&trace), "--setting", setting], 2, why);
    }
    fails(&[s(&trace), "--setting", "6:0.9", "--target-k", "7"], 2, "cannot be used with");
    // A log of what was left after pruning has rows of any length, or −1 for what is gone.
    let good = r#"{"block": 3, "experts": [[4, 9, 1]], "weights": [[0.9, 0.5, 0.2]]}"#;
    for (bad, why) in [
        (r#"{"block": 3, "experts": [[4, 9]], "weights": [[0.9, 0.5]]}"#, "line 2: a row of 2 routes among rows of 3"),
        (r#"{"block": 3, "experts": [[4, 9, -1]], "weights": [[0.9, 0.5, 0.0]]}"#, "line 2: an expert is a number from 0"),
        ("not JSON", "line 2: "),
    ] {
        std::fs::write(at("bad.jsonl"), format!("{good}\n{bad}\n")).unwrap();
        fails(&[s(&at("bad.jsonl"))], 1, why);
    }
    std::fs::write(at("bad.jsonl"), "\n").unwrap();
    fails(&[s(&at("bad.jsonl"))], 1, "without a window");
    // A trace of other routers than the model's is scored, but no throughput is made up for it.
    let out = ok(&["calibrate", s(&trace)]);
    assert!(out.stdout.contains("no throughput is projected") && !out.stdout.contains("tok/s"), "{}", out.stdout);
    let out = ok(&["fixture", s(&at("few")), "--experts", "8", "--routes", s(&at("few.jsonl"))]);
    assert!(out.stdout.contains("rows of 8 routes"), "a router chooses no more than all experts: {}", out.stdout);
}

#[test]
fn fewer_routes_are_projected_with_the_documents_numbers() {
    // V2_IDEAS.md §3.2 of L6, and what it is worth at 225 GB/s (SPEC.md §4.5: −0.75 ms).
    let out = ok(&["project", "--mean-active", "7"]);
    assert!(out.stdout.contains("mean active k 8.46 → 7: 621.0 → 525.7 routed-expert records a step"), "{}", out.stdout);
    assert!(out.stdout.contains("a step of 4049.7 MB that stops streaming 168.67 MB"), "{}", out.stdout);
    assert!(out.stdout.contains("110.95") && out.stdout.contains("115.43") && out.stdout.contains("[ESTIMATE]"), "{}", out.stdout);
    assert!(ok(&["project", "--mean-active", "8.46"]).stdout.contains("stops streaming 0.00 MB"));
    for k in ["0", "0.99", "9", "nan"] {
        let out = run(&["project", "--mean-active", k]);
        assert!(out.code == 1 && out.stderr.contains("it is 8.46 today") && out.stdout.is_empty(), "{k}: {}{}", out.stdout, out.stderr);
    }
    assert_eq!(run(&["project", "--mean-active", "7", "--saved-mb", "1"]).code, 2);
}

#[test]
fn the_selftest_passes() {
    let out = ok(&["selftest", "--threads", "2"]);
    assert!(out.stdout.trim_end().ends_with("selftest: PASS"), "{}", out.stdout);
    assert_eq!(out.stdout.matches("| PASS |").count(), 40, "every kind × gate × granularity × masks-only");
    assert!(!out.stdout.contains("FAIL"));
}

//! The `sparkplug-prune` binary, end to end: every subcommand on synthetic checkpoints, what it
//! prints, and what it exits with (0 success, 1 an error, 2 a parity check that does not hold or
//! a usage error).
use std::path::Path;
use std::process::Command;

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
    assert!(std::fs::read(&pack).unwrap() == good, "a failed repack leaves the existing pack alone");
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
}

#[test]
fn the_selftest_passes() {
    let out = ok(&["selftest", "--threads", "2"]);
    assert!(out.stdout.trim_end().ends_with("selftest: PASS"), "{}", out.stdout);
    assert_eq!(out.stdout.matches("| PASS |").count(), 40, "every kind × gate × granularity × masks-only");
    assert!(!out.stdout.contains("FAIL"));
}

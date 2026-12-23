//! `sparkplug convert --base FILE.splug --eagle3 FILE.safetensors` (ADR-013 §2.6) through the
//! binary: a plain drafter onto the tiny artifact the CLI converted, which `run` then speculates
//! with; a 3-tap drafter onto the EAGLE-3 crate's synthetic base; the exit codes of the refusals;
//! and (ignored) the published drafter onto a base with NemoChonk-Nano's drafter interface.
mod common;

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};

use common::{bin, code, fixture, revision, run, s, signalled_while_it_writes, stderr, stdout};
use serde_json::Value;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::ArchId;
use sparkplug_eagle3::fixture as e3;
use sparkplug_eagle3::graft::arch_of;
use sparkplug_eagle3::inventory::{DrafterKind, HF_FILES, HF_REVISION};
use sparkplug_eagle3::Eagle3Arch;
use sparkplug_format::{MemStore, MmapStore, ResidencyPolicy};

/// The drafter interface of a base artifact, as the graft reads it.
fn arch(base: &Path) -> Eagle3Arch {
    let st = MemStore::open(base).unwrap();
    arch_of(st.artifact(), st.metadata(MetaKind::Params).unwrap()).unwrap()
}

/// A synthetic drafter file for `a`, under the HF names.
fn drafter(dir: &Path, a: &Eagle3Arch, kind: DrafterKind, seed: u64) -> PathBuf {
    let p = dir.join(format!("{}-{seed}.safetensors", if kind == DrafterKind::ThreeTap { "three" } else { "plain" }));
    let meta: &[(&str, &str)] = if kind == DrafterKind::ThreeTap { &e3::V7_STOCK_METADATA } else { &[] };
    std::fs::write(&p, e3::safetensors(a, kind, &e3::drafter(a, kind, seed), meta)).unwrap();
    p
}

fn json(o: &std::process::Output) -> Value {
    assert_eq!(code(o), 0, "{}", stderr(o));
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", stdout(o)))
}

/// Greedy tokens of `run` on `artifact` at a given K.
fn generate(artifact: &Path, k: &str) -> Value {
    json(&run(&["run", s(artifact), "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "24", "--json", "--mtp-k", k]))
}

#[test]
fn a_plain_drafter_grafted_by_the_cli_verifies_and_run_speculates_losslessly_with_it() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let plain = drafter(dir.path(), &arch(&f.artifact), DrafterKind::Plain, 31);
    let out = dir.path().join("grafted.splug");
    let o = run(&["convert", "--base", s(&f.artifact), "--eagle3", s(&plain), "-o", s(&out), "--reproducible", "--threads", "2"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(!stderr(&o).contains("3-tap"), "a plain drafter has no fusion: {}", stderr(&o));
    let text = stdout(&o);
    for want in ["plain MTP drafter", "MTP section: 10 replaced, 0 added, 0 removed", "mtp.eagle INT4G32_T16", "payload_blake3 ", "verified: "] {
        assert!(text.contains(want), "{want:?} not in\n{text}");
    }
    let v = run(&["convert", "--verify", s(&out)]);
    assert_eq!(code(&v), 0, "{}", stderr(&v));
    assert!(stdout(&v).starts_with("ok: "), "{}", stdout(&v));
    // Against the original checkpoint, the sampled re-derivation finds the drafter's tensors: 8.
    let v = run(&["convert", "--verify", s(&out), "--from-safetensors", s(&f.paths.checkpoint), "--w25", s(&f.paths.w25)]);
    assert_eq!(code(&v), 8, "{}", stderr(&v));
    assert!(stderr(&v).contains("mtp."), "{}", stderr(&v));
    // `run` binds the grafted block: speculation is on and the tokens are K = 0's.
    let (k2, k0) = (generate(&out, "2"), generate(&out, "0"));
    assert_eq!(k2["timings"]["mode"], "speculative");
    assert_eq!(k0["timings"]["mode"], "lossless_k0");
    assert_eq!(k2["token_ids"].as_array().unwrap().len(), 24);
    assert_eq!(k2["token_ids"], k0["token_ids"], "speculation never changes the tokens");
    // The base's K = 0 tokens too: the graft changed only the drafter.
    assert_eq!(generate(&f.artifact, "0")["token_ids"], k0["token_ids"]);
    // The provenance names the drafter file by its SHA-256, and the base by its payload digest.
    let i = json(&run(&["convert", "--inspect", s(&out), "--json"]));
    let e = &i["provenance"]["eagle3"];
    let sha = sparkplug_format::checksum::hex(&sparkplug_eagle3::sha256::sha256(&std::fs::read(&plain).unwrap()));
    assert_eq!(e["drafter"]["sha256"].as_str(), Some(sha.as_str()), "{e}");
    assert_eq!(e["grafted_by"]["git_sha"], revision(), "{e}");
    let base = json(&run(&["convert", "--inspect", s(&f.artifact), "--json"]));
    assert_eq!(e["base"]["file_bytes"], base["header"]["file_bytes"], "{e}");
    assert_eq!(e["base"]["payload_blake3"], base["header"]["payload_blake3"], "{e}");
}

#[test]
fn the_dry_run_predicts_the_graft_and_a_reproducible_graft_is_deterministic() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let plain = drafter(dir.path(), &arch(&f.artifact), DrafterKind::Plain, 32);
    let out = dir.path().join("g.splug");
    let args = |extra: &[&str]| {
        let mut v = vec!["convert", "--base", s(&f.artifact), "--eagle3", s(&plain), "-o", s(&out), "--reproducible", "--threads", "2"];
        v.extend_from_slice(extra);
        v.into_iter().map(String::from).collect::<Vec<_>>()
    };
    let call = |extra: &[&str]| {
        let a = args(extra);
        run(&a.iter().map(String::as_str).collect::<Vec<_>>())
    };
    let plan = json(&call(&["--dry-run", "--json"]));
    assert!(!out.exists(), "a dry run writes nothing");
    let r = json(&call(&["--json"]));
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(plan["file_bytes"].as_u64(), Some(bytes.len() as u64), "the dry run's size is the file's");
    assert_eq!(r["file_bytes"], plan["file_bytes"]);
    assert_eq!(r["replaced"].as_array().unwrap().len(), 10);
    assert_eq!(r["kind"], "plain MTP");
    assert!(r["verify"]["tensors"].as_u64().unwrap() > 0);
    // An existing output needs --force (I/O, 6); with it the same inputs give the same bytes.
    let again = call(&[]);
    assert_eq!(code(&again), 6, "{}", stderr(&again));
    assert!(stderr(&again).contains("--force"), "{}", stderr(&again));
    let forced = json(&call(&["--force", "--json"]));
    assert_eq!(forced["payload_blake3"], r["payload_blake3"]);
    assert_eq!(std::fs::read(&out).unwrap(), bytes, "byte for byte");
}

#[test]
fn a_3tap_drafter_is_grafted_with_its_fusion_and_taps() {
    let dir = tempfile::tempdir().unwrap();
    let a = e3::tiny();
    let base = dir.path().join("base.splug");
    std::fs::write(&base, e3::base_artifact(&a, ArchId::TINY_FIXTURE, 5)).unwrap();
    let three = drafter(dir.path(), &a, DrafterKind::ThreeTap, 6);
    let out = dir.path().join("three.splug");
    let base_args = ["convert", "--base", s(&base), "--eagle3", s(&three), "-o", s(&out), "--threads", "2"];
    // No default taps off NemoChonk-Nano: usage (2), and nothing written.
    let o = run(&base_args);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("--eagle3-taps"), "{}", stderr(&o));
    assert!(!out.exists());
    for bad in ["1,3", "1,3,5,7", "1,x,5"] {
        let o = run(&[&base_args[..], &["--eagle3-taps", bad]].concat());
        assert_eq!(code(&o), 2, "--eagle3-taps {bad}: {}", stderr(&o));
    }
    // Taps that are not two mixer inputs in order and the final layer: usage.
    let o = run(&[&base_args[..], &["--eagle3-taps", "3,1,5"]].concat());
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    let o = run(&[&base_args[..], &["--eagle3-taps", "1,3,5", "--eagle3-fc", "bf16", "--json"]].concat());
    assert!(!stderr(&o).contains("does not run its fusion"), "{}", stderr(&o));
    let r = json(&o);
    assert_eq!(r["kind"], "3-tap EAGLE-3");
    assert_eq!(r["taps"], serde_json::json!([1, 3, 5]));
    assert_eq!(r["fc_3tap_format"], "bf16");
    assert_eq!(r["added"], serde_json::json!(["mtp.eagle3.fc_3tap", "mtp.eagle3.taps"]));
    let fc = r["grafted"].as_array().unwrap().iter().find(|t| t["name"] == "mtp.eagle3.fc_3tap").unwrap();
    assert_eq!((fc["format"].as_str(), fc["lossless"].as_bool()), (Some("RAW_BF16"), Some(true)));
    assert_eq!(r["drafter"]["training_metadata"]["method"], "eagle3_v7_3tap_hass_onpolicy");
    let v = run(&["convert", "--verify", s(&out)]);
    assert_eq!(code(&v), 0, "{}", stderr(&v));
    // The store that `run` and `serve` open holds the file against the inventory (WEIGHT_FORMAT.md §9
    // rule 8), these two tensors with the others. The loader reads the fusion back from it, at the taps written.
    let w = sparkplug_eagle3::load(&MmapStore::open(&out, ResidencyPolicy::Auto).unwrap(), &a).unwrap();
    assert!(w.fc_3tap.is_some());
}

#[test]
fn refusals_map_to_exit_codes_and_leave_nothing_behind() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let a = arch(&f.artifact);
    let plain = drafter(dir.path(), &a, DrafterKind::Plain, 33);
    let out = dir.path().join("x.splug");
    let graft = |base: &Path, file: &Path, extra: &[&str]| run(&[&["convert", "--base", s(base), "--eagle3", s(file), "-o", s(&out)][..], extra].concat());
    // Flags: --eagle3 needs --base; it does not mix with a conversion's sources.
    for args in [
        vec!["convert", "--eagle3", s(&plain), "-o", s(&out)],
        vec!["convert", "--base", s(&f.artifact), "-o", s(&out)],
        vec!["convert", "--base", s(&f.artifact), "--eagle3", s(&plain), "--from-safetensors", s(&f.paths.checkpoint), "-o", s(&out)],
        vec!["convert", "--base", s(&f.artifact), "--eagle3", s(&plain), "--eagle3-fc", "fp16", "-o", s(&out)],
    ] {
        let o = run(&args);
        assert_eq!(code(&o), 2, "{args:?}: {}", stderr(&o));
    }
    // Options the drafter cannot use: usage (2).
    for extra in [["--eagle3-taps", "0,1,1"], ["--eagle3-fc", "bf16"]] {
        let o = graft(&f.artifact, &plain, &extra);
        assert_eq!(code(&o), 2, "{extra:?}: {}", stderr(&o));
    }
    let o = graft(&f.artifact, &plain, &[]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let o = run(&["convert", "--base", s(&out), "--eagle3", s(&plain), "-o", s(&out), "--force"]);
    assert_eq!(code(&o), 2, "the output cannot be the base: {}", stderr(&o));
    std::fs::remove_file(&out).unwrap();
    // A drafter of other dimensions: source mismatch (7).
    let wide = drafter(dir.path(), &Eagle3Arch { shared_hidden: 2 * a.shared_hidden, ..a.clone() }, DrafterKind::Plain, 34);
    let o = graft(&f.artifact, &wide, &[]);
    assert_eq!(code(&o), 7, "{}", stderr(&o));
    assert!(stderr(&o).contains("shared_experts.w1"), "{}", stderr(&o));
    // A damaged base: invalid artifact (3), found while copying.
    let damaged = dir.path().join("damaged.splug");
    let mut b = std::fs::read(&f.artifact).unwrap();
    let st = MemStore::open(&f.artifact).unwrap();
    let t = st.artifact().tensors.iter().find(|t| t.name.starts_with("blk.") && t.bytes > 0).unwrap().clone();
    b[t.offset as usize + 1] ^= 0x40;
    std::fs::write(&damaged, &b).unwrap();
    let o = graft(&damaged, &plain, &[]);
    assert_eq!(code(&o), 3, "{}", stderr(&o));
    assert!(!out.exists());
    let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n.contains(".tmp.")).collect();
    assert!(left.is_empty(), "{left:?}");
}

/// Like a conversion: what it writes is as large as the base, and stayed when somebody stopped it.
#[test]
fn an_interrupted_graft_leaves_nothing_behind() {
    let base = &fixture().artifact;
    let (from, to) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let plain = drafter(from.path(), &arch(base), DrafterKind::Plain, 35);
    let mut graft = bin();
    graft.args(["convert", "--base", s(base), "--eagle3", s(&plain), "-o", s(&to.path().join("new.splug")), "--threads", "1"]);
    let ended = signalled_while_it_writes(&mut graft, to.path(), libc::SIGTERM);
    assert_eq!((ended.signal(), std::fs::read_dir(to.path()).unwrap().count()), (Some(libc::SIGTERM), 0));
}

/// The command of ADR-013 §2.6 on the published file, onto a base with NemoChonk-Nano's drafter
/// interface (real MTP shapes, synthetic trunk, small vocabulary and experts).
#[test]
#[ignore = "reads the published 220 MB drafter file; builds a 140 MB synthetic base (run with --release)"]
fn the_published_drafter_grafts_through_the_cli_with_the_v7_defaults() {
    let file = std::env::var_os("SPARKPLUG_EAGLE3_FILE").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/sparkplug-eagle3-3tap").join(HF_REVISION).join(HF_FILES[0].name)
    });
    assert!(file.is_file(), "{} is missing (see crates/sparkplug-eagle3/tests/real_checkpoint.rs)", file.display());
    let dir = tempfile::tempdir().unwrap();
    let a = Eagle3Arch { vocab: 2048, shortlist: 512, expert: sparkplug_core::layouts::ExpertGeom { n_mid: 64, k_lat: 768 }, ..Eagle3Arch::nemochonk_nano() };
    let base = dir.path().join("nano-synthetic.splug");
    std::fs::write(&base, e3::partial_base_artifact(&a, ArchId::NEMOCHONK_NANO, 1)).unwrap();
    let out = dir.path().join("nano-synthetic-eagle3.splug");
    let t = std::time::Instant::now();
    // The base is partial, so `verify` would refuse the graft as well.
    let r = json(&run(&["convert", "--base", s(&base), "--eagle3", s(&file), "-o", s(&out), "--reproducible", "--json", "--no-verify"]));
    eprintln!("[MEASURED] CLI graft of the published drafter: {:.2} s wall; {}", t.elapsed().as_secs_f64(), r["seconds"]);
    assert_eq!(r["drafter"]["published"]["revision"], HF_REVISION);
    assert_eq!(r["drafter"]["sha256"], HF_FILES[0].sha256);
    assert_eq!((r["kind"].as_str(), r["taps"].clone(), r["fc_3tap_format"].as_str()), (Some("3-tap EAGLE-3"), serde_json::json!([2, 20, 39]), Some("int4")));
    assert_eq!(r["file_bytes"].as_u64(), Some(std::fs::metadata(&out).unwrap().len()));
    let st = MemStore::open(&out).unwrap();
    for t in &st.artifact().tensors {
        let stored = &st.bytes()[t.offset as usize..(t.offset + t.bytes) as usize];
        assert_eq!(sparkplug_format::checksum::crc32c(stored), t.crc32c, "{}", t.name);
    }
}

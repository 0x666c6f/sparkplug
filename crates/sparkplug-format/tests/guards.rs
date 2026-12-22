//! What the converter and `verify` refuse, so that an incomplete or damaged model never passes for a
//! good one (docs/WEIGHT_FORMAT.md §8.2): an artifact that lacks a tensor, and an output
//! replaced before its replacement has verified. Findings P2-13 and P2-15 of the W4 review; each test
//! here failed before its fix.
use std::path::{Path, PathBuf};

use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::stage;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{self, dense, muse};
use sparkplug_format::header::{FLAG_HAS_MTP, FLAG_HAS_Q2_SCREEN};
use sparkplug_format::tables::SectionKind;
use sparkplug_format::{convert, verify, ConvertOptions, FormatError, VerifyReport, VerifySources};

/// The converted fixtures, by name: both recipes of the hybrid, the dense model and Muse-Glimmer's.
fn artifacts(dir: &Path) -> Vec<(&'static str, Vec<u8>)> {
    let read = |p: &PathBuf| std::fs::read(p).unwrap();
    let sub = |name: &str| {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        d
    };
    vec![
        ("w25", read(&fixture::build_artifact(&sub("w25"), 7, RecipeId::W25_INT4_MXFP8).unwrap().1.output)),
        ("mxfp4", read(&fixture::build_artifact(&sub("mxfp4"), 7, RecipeId::MXFP4).unwrap().1.output)),
        ("dense", read(&dense::build_artifact(&sub("dense"), 7, dense::Variant::HF).unwrap().1.output)),
        ("muse", read(&muse::build_artifact(&sub("muse"), 7, muse::Variant::default()).unwrap().1.output)),
    ]
}

/// `verify` on these bytes, without sources.
fn check(dir: &Path, bytes: &[u8]) -> Result<VerifyReport, FormatError> {
    let p = dir.join("under-test.splug");
    std::fs::write(&p, bytes).unwrap();
    verify(&p, None)
}

/// The refusal of these parts, as text.
fn refusal(dir: &Path, p: &Parts) -> String {
    match check(dir, &p.seal().unwrap()) {
        Err(FormatError::Invalid(m)) => m,
        other => panic!("expected an invalid artifact, got {other:?}"),
    }
}

/// P2-13. Every tensor of every fixture, taken out one at a time, with all checksums right: `verify`
/// refuses the file and names the tensor. (It used to walk the tensors that were there.)
#[test]
fn verify_names_the_tensor_an_artifact_lacks() {
    let dir = tempfile::tempdir().unwrap();
    for (which, bytes) in artifacts(dir.path()) {
        let parts = Parts::of(&bytes).unwrap();
        // Taking an artifact apart and sealing it again changes nothing that `verify` checks.
        assert_eq!(check(dir.path(), &parts.seal().unwrap()).unwrap().tensors, parts.names().len(), "{which}");
        for name in parts.names() {
            let m = refusal(dir.path(), &parts.clone().without(&[&name]));
            assert!(m.contains(&format!("{name} is missing")), "{which} without {name}: {m}");
        }
        // All of the last block: the parameters say how many blocks there are.
        let last: Vec<String> = parts.names().into_iter().filter(|n| n.starts_with(if which == "muse" { "blk.4." } else { "blk.1." })).collect();
        let m = refusal(dir.path(), &parts.without(&last.iter().map(String::as_str).collect::<Vec<_>>()));
        assert!(m.contains("is missing") && m.contains("more"), "{which}: {m}");
    }
}

/// What a conversion may leave out by choice — the Q2 screen (`--no-q2-screen`), the draft head
/// (no `--shortlist`) — is not missing, unless the artifact itself says it was put in.
#[test]
fn verify_tells_a_tensor_left_out_from_one_that_is_lost() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, report) = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap();
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("bare.splug"));
    o.recipe = RecipeId::MXFP4;
    o.q2_screen = false;
    let bare = convert(&o).unwrap();
    assert_eq!(bare.tensors + 4, report.tensors, "no screen (2 tensors) and no draft head (2)");
    verify(&bare.output, None).unwrap();

    let parts = Parts::of(&std::fs::read(&report.output).unwrap()).unwrap();
    // The header's flag says that there is a screen.
    let unscreened = parts.clone().without(&["head.q2.codes", "head.q2.params"]);
    let m = refusal(dir.path(), &unscreened);
    assert!(m.contains("head.q2.codes is missing") && m.contains("head.q2.params"), "{m}");
    check(dir.path(), &Parts { flags: unscreened.flags & !FLAG_HAS_Q2_SCREEN, ..unscreened }.seal().unwrap()).unwrap();
    // The provenance says that a shortlist went in.
    let undrafted = parts.clone().without(&["mtp.draft_head", "mtp.shortlist_ids"]);
    let m = refusal(dir.path(), &undrafted);
    assert!(m.contains("mtp.draft_head") && m.contains("shortlist"), "{m}");
    // The flag says that there is a drafter, and so do the parameters.
    assert_ne!(parts.flags & FLAG_HAS_MTP, 0);
    let mtp: Vec<String> = parts.names().into_iter().filter(|n| n.starts_with("mtp.")).collect();
    let m = refusal(dir.path(), &Parts { flags: parts.flags & !FLAG_HAS_MTP, ..parts.without(&mtp.iter().map(String::as_str).collect::<Vec<_>>()) });
    assert!(m.contains("mtp."), "{m}");
}

type Change = fn(&mut TensorDesc);

/// A tensor that is there under the right name but is not the one the program reads.
#[test]
fn verify_refuses_a_tensor_that_is_not_the_planned_one() {
    let dir = tempfile::tempdir().unwrap();
    let good = Parts::of(&std::fs::read(fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap().1.output).unwrap()).unwrap();
    let with = |name: &str, change: Change| {
        let mut p = good.clone();
        change(&mut p.tensor(name).0);
        refusal(dir.path(), &p)
    };
    // The same bytes under another shape, format, role, block, tile row count or stride.
    let m = with("mtp.norms", |d| d.shape = [3, 128, 0, 0]);
    assert!(m.contains("mtp.norms") && m.contains("[3, 128]") && m.contains("[6, 64]"), "{m}");
    let m = with("blk.1.moe.router_biases", |d| d.format = TensorFormat::RawU32 as u16);
    assert!(m.contains("blk.1.moe.router_biases") && m.contains("RAW_U32") && m.contains("RAW_F32"), "{m}");
    let changes: [(&str, Change); 6] = [
        ("blk.0.mixer_norm", |d| d.role = TensorRole::ResidFfnNorm as u16),
        ("blk.0.mixer_norm", |d| d.layer = 1),
        ("blk.0.gdp.conv1d", |d| d.stride_bytes = 16),
        ("head.lm", |d| d.sub_offsets[1] += 128),
        ("head.q2.codes", |d| d.group = 32),
        ("blk.1.moe.experts", |d| d.aux = 1),
    ];
    for (name, change) in changes {
        let m = with(name, change);
        assert!(m.contains(name), "{name}: {m}");
    }
    // Under another section: residency tiers copy whole sections, so the place is part of it.
    let mut p = good.clone();
    let t = p.tensor("blk.0.mixer_norm").clone();
    p = p.without(&["blk.0.mixer_norm"]);
    p.sections.iter_mut().find(|s| s.kind == SectionKind::Embed).unwrap().tensors.push(t);
    let m = refusal(dir.path(), &p);
    assert!(m.contains("blk.0.mixer_norm") && m.contains("EMBED") && m.contains("TRUNK"), "{m}");
}

/// The other way round: a tensor nobody asked for is a sign of another model, unless it is one this
/// version cannot know (§4.1: a reader ignores the roles it does not know) or an EAGLE-3 drafter's.
#[test]
fn verify_refuses_a_tensor_the_model_does_not_have() {
    let dir = tempfile::tempdir().unwrap();
    let good = Parts::of(&std::fs::read(fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap().1.output).unwrap()).unwrap();
    let adding = |name: &str, role: u16, layer: u16| {
        let mut p = good.clone();
        let (mut d, bytes) = p.tensor("blk.0.mixer_norm").clone();
        (d.name, d.role, d.layer) = (name.into(), role, layer);
        p.sections[0].tensors.push((d, bytes));
        p
    };
    let m = refusal(dir.path(), &adding("blk.1.mlp.norm", TensorRole::MtpNorms as u16, 1));
    assert!(m.contains("blk.1.mlp.norm") && m.contains("does not have"), "{m}");
    // A second tensor for a role and block: the reader would take whichever comes last.
    let m = refusal(dir.path(), &adding("blk.0.other_norm", TensorRole::ResidMixerNorm as u16, 0));
    assert!(m.contains("blk.0.other_norm"), "{m}");
    check(dir.path(), &adding("blk.0.later_version", 0x0F00, 0).seal().unwrap()).unwrap();
    check(dir.path(), &adding("mtp.eagle3.fc_3tap", TensorRole::MtpFc3Tap as u16, 2).seal().unwrap()).unwrap();
}

/// The tokenizer's table is checked against the tokenizer; one without the other is not a pass.
#[test]
fn verify_needs_both_tokenizer_blobs() {
    let dir = tempfile::tempdir().unwrap();
    let good = Parts::of(&std::fs::read(dense::build_artifact(dir.path(), 7, dense::Variant::HF).unwrap().1.output).unwrap()).unwrap();
    for kind in [SectionKind::MetaTokenizerJson, SectionKind::MetaTokTab] {
        let mut p = good.clone();
        p.meta.retain(|(k, _)| *k != kind);
        let m = refusal(dir.path(), &p);
        assert!(m.contains(kind.name()), "{m}");
    }
}

fn options(checkpoint: &Path, output: &Path, recipe: RecipeId) -> ConvertOptions {
    let mut o = ConvertOptions::new(checkpoint, output);
    (o.recipe, o.reproducible, o.threads) = (recipe, true, Some(2));
    o
}

/// The names of the files in `dir`, sorted.
fn listing(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

/// P2-15. The new artifact verifies under a temporary name before it takes the output's: when it does
/// not, the artifact that was there is untouched, and nothing else is left behind.
#[test]
fn a_replacement_that_does_not_verify_replaces_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dense::write_checkpoint(&dir.path().join("a"), 7, dense::Variant::NATIVE).unwrap();
    let other = dense::write_checkpoint(&dir.path().join("b"), 8, dense::Variant::NATIVE).unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir(&out_dir).unwrap();
    let out = out_dir.join("model.splug");
    convert(&options(&path, &out, RecipeId::INT4)).unwrap();
    let old = std::fs::read(&out).unwrap();
    let same = |why: &str| {
        assert!(std::fs::read(&out).unwrap() == old, "{why}: the output changed");
        assert_eq!(listing(&out_dir), ["model.splug"], "{why}");
    };

    // A byte of the sealed file goes bad on the way to the disk.
    let mut o = options(&other, &out, RecipeId::INT4);
    (o.force, o.damage_before_verify) = (true, true);
    let e = convert(&o).unwrap_err();
    assert!(matches!(e, FormatError::Checksum(_)), "{e}");
    same("a verification that fails");
    // Without the verification there is nothing to replace it with.
    (o.damage_before_verify, o.verify) = (false, false);
    let e = convert(&o).unwrap_err().to_string();
    assert!(e.contains("model.splug exists") && e.contains("verif"), "{e}");
    same("an unverified replacement");
    // Without --force either.
    (o.verify, o.force) = (true, false);
    assert!(convert(&o).unwrap_err().to_string().contains("--force"));
    same("no --force");

    o.force = true;
    let r = convert(&o).unwrap();
    assert!(r.verify.is_some());
    assert!(std::fs::read(&out).unwrap() != old, "seed 8 is another model");
    assert_eq!(listing(&out_dir), ["model.splug"]);
    verify(&out, Some(&VerifySources { checkpoint: Some(other), w25: None })).unwrap();
}

/// The same under a new name: a file that did not verify never has it.
#[test]
fn an_artifact_that_does_not_verify_never_has_the_output_s_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dense::write_checkpoint(&dir.path().join("a"), 7, dense::Variant::NATIVE).unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir(&out_dir).unwrap();
    let mut o = options(&path, &out_dir.join("model.splug"), RecipeId::INT4);
    o.damage_before_verify = true;
    assert!(convert(&o).is_err());
    assert_eq!(listing(&out_dir), Vec::<String>::new());
}

/// The steps one by one, as `sparkplug convert` takes them: until it is published the artifact is
/// beside the output, and publishing asks again what is there by then.
#[test]
fn a_staged_artifact_is_published_last() {
    let dir = tempfile::tempdir().unwrap();
    let path = dense::write_checkpoint(&dir.path().join("a"), 7, dense::Variant::NATIVE).unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir(&out_dir).unwrap();
    let out = out_dir.join("model.splug");
    let mut o = options(&path, &out, RecipeId::INT4);

    let mut staged = stage(&o).unwrap();
    let tmp = staged.path().to_path_buf();
    assert!(tmp.exists() && tmp.parent() == out.parent() && !out.exists());
    staged.verify().unwrap();
    assert!(!out.exists());
    let r = staged.publish().unwrap();
    assert_eq!((r.verify.map(|v| v.tensors), listing(&out_dir)), (Some(r.tensors), vec!["model.splug".to_string()]));

    // Another conversion took the name in the meantime: it keeps it.
    std::fs::remove_file(&out).unwrap();
    o.verify = false;
    let staged = stage(&o).unwrap();
    std::fs::write(&out, b"the other one").unwrap();
    let e = staged.publish().unwrap_err().to_string();
    assert!(e.contains("--force"), "{e}");
    assert_eq!((std::fs::read(&out).unwrap(), listing(&out_dir)), (b"the other one".to_vec(), vec!["model.splug".to_string()]));
    // With --force it is replaced, by an artifact that verified and by no other.
    (o.force, o.verify) = (true, true);
    let e = stage(&o).unwrap().publish().unwrap_err().to_string();
    assert!(e.contains("verified"), "{e}");
    assert_eq!(std::fs::read(&out).unwrap(), b"the other one");
    convert(&o).unwrap();
    verify(&out, None).unwrap();
}

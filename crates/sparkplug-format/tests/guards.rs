//! What the converter and `verify` refuse, so that an incomplete or damaged model never passes for a
//! good one (docs/WEIGHT_FORMAT.md §8.2): an artifact that lacks a tensor, weights that are not
//! finite, and an output replaced before its replacement has verified. Findings P2-13, P2-14 and
//! P2-15 of the W4 review; each test here failed before its fix.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::layouts::{int4_decode, mxfp4_expert_decode, mxfp8_decode, w25_expert_decode, ExpertGeom};
use sparkplug_core::numerics::f16_to_f32;
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::convert::stage;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{self, dense, muse, qwen4};
use sparkplug_format::formats::w25::W25File;
use sparkplug_format::header::{FLAG_HAS_MTP, FLAG_HAS_Q2_SCREEN};
use sparkplug_format::tables::SectionKind;
use sparkplug_format::{convert, verify, ConvertOptions, FormatError, MmapStore, ResidencyPolicy, TokTab, VerifyReport, VerifySources};

/// The converted fixtures, by name: both recipes of the hybrid, the dense model, Muse-Glimmer's and
/// the three of Qwen4 MoE's.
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
        ("qwen4", read(&qwen4::build_artifact(&sub("qwen4"), 7, RecipeId::FP8).unwrap().1.output)),
        ("qwen4 in NVFP4", read(&qwen4::build_artifact(&sub("qwen4-nvfp4"), 7, RecipeId::NVFP4).unwrap().1.output)),
        ("qwen4 in INT4", read(&qwen4::build_artifact(&sub("qwen4-int4"), 7, RecipeId::INT4_FP8).unwrap().1.output)),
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
            assert_eq!(m, format!("tensors missing: {name}"), "{which}");
        }
        // All of the last block: the parameters say how many blocks there are.
        let last = if which == "muse" || which.starts_with("qwen4") { "blk.4." } else { "blk.1." };
        let last: Vec<String> = parts.names().into_iter().filter(|n| n.starts_with(last)).collect();
        let m = refusal(dir.path(), &parts.without(&last.iter().map(String::as_str).collect::<Vec<_>>()));
        assert!(m.starts_with("tensors missing: ") && m.contains("more"), "{which}: {m}");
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
    assert!(refusal(dir.path(), &unscreened).contains("HAS_Q2_SCREEN"));
    // The provenance still lists it.
    let m = refusal(dir.path(), &Parts { flags: unscreened.flags & !FLAG_HAS_Q2_SCREEN, ..unscreened });
    assert!(m.contains("head.q2.codes") && m.contains("META_PROVENANCE"), "{m}");
    // So it does the draft head.
    let undrafted = parts.clone().without(&["mtp.draft_head", "mtp.shortlist_ids"]);
    let m = refusal(dir.path(), &undrafted);
    assert!(m.contains("mtp.draft_head") && m.contains("META_PROVENANCE"), "{m}");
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
    assert!(m.contains("blk.1.moe.router_biases") && m.contains("format is"), "{m}");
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
    assert!(m.contains("blk.0.mixer_norm") && m.contains("section"), "{m}");
}

/// The other way round: a tensor nobody asked for is a sign of another model, unless it is one this
/// version cannot know (§4.1: a reader ignores the roles it does not know).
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
    assert!(m.contains("blk.1.mlp.norm") && m.contains("call for no MtpNorms"), "{m}");
    // A second tensor for a role and block: the reader would take whichever comes last.
    let m = refusal(dir.path(), &adding("blk.0.other_norm", TensorRole::ResidMixerNorm as u16, 0));
    assert!(m.contains("blk.0.other_norm"), "{m}");
    check(dir.path(), &adding("blk.0.later_version", 0x0F00, 0).seal().unwrap()).unwrap();
}

/// A graft adds two tensors that no conversion writes: the matrix that fuses the three taps, and the
/// layers it taps. They are a pair, each has one shape and one place, and only the hybrid has an MTP
/// block to graft on.
#[test]
fn verify_checks_what_a_three_tap_drafter_adds() {
    let dir = tempfile::tempdir().unwrap();
    let base = Parts::of(&std::fs::read(fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap().1.output).unwrap()).unwrap();
    let (fusion, list) = ("mtp.eagle3.fc_3tap", "mtp.eagle3.taps");
    for format in [TensorFormat::Int4G32T16, TensorFormat::Mxfp8T16, TensorFormat::RawBf16] {
        let graft = base.clone().with_three_taps(format, [0, 0, 1]);
        let r = check(dir.path(), &graft.seal().unwrap()).unwrap();
        assert_eq!(r.tensors, base.names().len() + 2, "{}", format.name());
        for name in [fusion, list] {
            let m = refusal(dir.path(), &graft.clone().without(&[name]));
            assert!(m.contains(name) && m.contains("missing"), "{} without {name}: {m}", format.name());
            // Opening it reads the same list.
            let e = MmapStore::open(&dir.path().join("under-test.splug"), ResidencyPolicy::Auto).map(|_| ()).unwrap_err().to_string();
            assert!(e.contains(&m), "{e}");
        }
    }
    let graft = base.with_three_taps(TensorFormat::Int4G32T16, [0, 0, 1]);
    // The matrix of a drafter that fuses two taps; one for the first block; the format of an expert.
    let d = fixture::D as u32;
    let changes: [(&str, Change, String); 5] = [
        (fusion, |t| t.shape[1] -= fixture::D as u32, format!("[{d}, {}]", 2 * d)),
        (fusion, |t| t.layer = 0, "missing".into()),
        (fusion, |t| t.format = TensorFormat::Mxfp4 as u16, String::new()),
        (list, |t| t.format = TensorFormat::RawF32 as u16, "format".into()),
        (list, |t| t.role = TensorRole::MtpShortlistIds as u16, String::new()),
    ];
    for (name, change, why) in changes {
        let mut p = graft.clone();
        change(&mut p.tensor(name).0);
        let m = refusal(dir.path(), &p);
        assert!(m.contains("mtp.") && m.contains(&why), "{name}, {why}: {m}");
    }
    // A model without the block: here the pair is of another model, not half of this one.
    let pair: Vec<_> = graft.sections.iter().flat_map(|s| &s.tensors).filter(|(t, _)| t.name.starts_with("mtp.eagle3")).cloned().collect();
    let mut p = Parts::of(&std::fs::read(dense::build_artifact(&dir.path().join("dense"), 7, dense::Variant::HF).unwrap().1.output).unwrap()).unwrap();
    p.sections[0].tensors.extend(pair);
    let m = refusal(dir.path(), &p);
    assert!(m.contains(fusion) && m.contains("MtpFc3Tap"), "{m}");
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
        assert!(m.contains("missing Tokenizer") || m.contains("missing TokTab") || m.contains("HAS_TOKTAB") || m.contains(kind.name()), "{m}");
    }
}

/// The two blobs may agree with each other and be another model's.
#[test]
fn verify_refuses_another_models_tokenizer() {
    let dir = tempfile::tempdir().unwrap();
    let good = Parts::of(&std::fs::read(muse::build_artifact(dir.path(), 7, muse::Variant::default()).unwrap().1.output).unwrap()).unwrap();
    let with = |json: &str| {
        let mut p = good.clone();
        let tab = TokTab::from_json(json.as_bytes()).unwrap().encode();
        for (kind, blob) in &mut p.meta {
            match kind {
                SectionKind::MetaTokenizerJson => *blob = json.as_bytes().to_vec(),
                SectionKind::MetaTokTab => blob.clone_from(&tab),
                _ => {}
            }
        }
        p
    };
    check(dir.path(), &with(muse::TOKENIZER_JSON).seal().unwrap()).unwrap();
    // The hybrid's has as many tokens, and its control tokens are the first ones.
    let m = refusal(dir.path(), &with(&fixture::tekken_json()));
    assert!(m.contains("META_TOKENIZER_JSON is not this model's tokenizer") && m.contains("bos_token_id 496"), "{m}");
    // One table with the other file.
    let mut p = with(&fixture::tekken_json());
    p.meta.iter_mut().find(|(k, _)| *k == SectionKind::MetaTokenizerJson).unwrap().1 = muse::TOKENIZER_JSON.into();
    let m = refusal(dir.path(), &p);
    assert!(m.contains("META_TOKTAB does not match META_TOKENIZER_JSON"), "{m}");
}

/// Overwrites `bytes` at `at` of `path`, and returns what was there.
fn overwrite(path: &Path, at: u64, bytes: &[u8]) -> Vec<u8> {
    let f = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let mut old = vec![0u8; bytes.len()];
    f.read_exact_at(&mut old, at).unwrap();
    f.write_all_at(bytes, at).unwrap();
    old
}

/// Where element `i` of a checkpoint tensor is, and `v` as an element of its type. An MXFP4 scale
/// has one value that is not a number, 0xFF, and E4M3 one per sign.
fn element(ck: &Checkpoint, name: &str, i: u64, v: f32) -> (PathBuf, u64, Vec<u8>) {
    let e = ck.entry(name).unwrap();
    let bytes = match e.dtype.as_str() {
        "BF16" => ((v.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
        "F32" => v.to_le_bytes().to_vec(),
        "U8" => vec![0xFF],
        "F8_E4M3" => vec![if v < 0.0 { 0xFF } else { 0x7F }],
        d => panic!("{name}: {d}"),
    };
    (ck.shards[e.shard].path.clone(), e.start + i * bytes.len() as u64, bytes)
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

/// P2-14. A NaN or an infinity in any tensor the converter reads, in whatever format it is stored:
/// the conversion stops, names the tensor and the element, and writes nothing. (INT4 has no code for
/// a NaN: one in `output.weight` was stored as −0.2153, the error folds ignored it, `verify` passed.)
fn refuses_non_finite_weights(which: &str, dir: &Path, path: PathBuf, recipe: RecipeId, of: &dyn Fn(&str) -> bool) {
    let out = dir.join("out");
    std::fs::create_dir(&out).unwrap();
    let ck = Checkpoint::open(&path).unwrap();
    let mut names: Vec<&String> = ck.tensors.keys().collect();
    names.sort();
    let mut refused = 0;
    for (j, name) in names.into_iter().enumerate() {
        // Vision towers are left out, every E2M1 code is a number, and so is every integer.
        let e2m1 = ck.entry(name).unwrap().dtype == "U8" && name.ends_with(".weight");
        if name.contains("vision") || name.contains(".visual.") || e2m1 || ck.entry(name).unwrap().dtype == "I64" || !of(name) {
            continue;
        }
        let last = ck.entry(name).unwrap().elems() - 1;
        let (v, i) = [(f32::NAN, 0), (f32::INFINITY, last), (f32::NEG_INFINITY, last / 2)][j % 3];
        let (file, at, bytes) = element(&ck, name, i, v);
        let old = overwrite(&file, at, &bytes);
        let mut o = options(&path, &out.join("x.splug"), recipe);
        o.verify = false;
        match convert(&o) {
            Err(FormatError::Inventory(m)) => assert!(m.contains(name.as_str()) && m.contains("finite"), "{which} {name}: {m}"),
            other => panic!("{which}: {v} in {name}[{i}] was converted: {other:?}"),
        }
        overwrite(&file, at, &old);
        refused += 1;
    }
    assert!(refused > 20, "{which}: {refused} tensors");
    assert_eq!(listing(&out), Vec::<String>::new(), "{which}: nothing is left of a refused conversion");
    convert(&options(&path, &out.join("x.splug"), recipe)).unwrap();
}

#[test]
fn a_hybrid_weight_that_is_not_finite_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    refuses_non_finite_weights("hybrid", dir.path(), paths.checkpoint, RecipeId::MXFP4, &|_| true);
}

#[test]
fn a_dense_weight_that_is_not_finite_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dense::write_checkpoint(dir.path(), 7, dense::Variant::NATIVE).unwrap();
    refuses_non_finite_weights("dense", dir.path(), path, RecipeId::INT4, &|_| true);
}

#[test]
fn a_muse_weight_that_is_not_finite_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = muse::write_checkpoint(dir.path(), 7, muse::Variant::default()).unwrap();
    refuses_non_finite_weights("muse", dir.path(), path, RecipeId::INT4, &|_| true);
}

/// The codes of a release and their scales go into the artifact as they are, and in the recipes `fp8` and
/// `nvfp4` every other weight does. Of the experts, all alike, two: the first of a block and the last of
/// the draft layer, or in NVFP4 the two tensors that have all of these.
#[test]
fn a_qwen4_weight_that_is_not_finite_is_refused_by_name() {
    for (recipe, form) in [(RecipeId::FP8, Form::Fp8), (RecipeId::NVFP4, Form::Nvfp4), (RecipeId::INT4_FP8, Form::Fp8)] {
        let dir = tempfile::tempdir().unwrap();
        let path = qwen4::write_checkpoint(dir.path(), 7, form).unwrap();
        let some = ["layers.3.mlp.experts.0.", "mtp.layers.0.mlp.experts.7.", ".experts.gate_up_proj", ".experts.down_proj"];
        let of = |name: &str| !name.contains(".experts.") || some.iter().any(|s| name.contains(s));
        refuses_non_finite_weights(&format!("qwen4 in {}", recipe.name()), dir.path(), path, recipe, &of);
    }
}

/// The message says which element, as an index into the tensor's own shape.
#[test]
fn the_refusal_says_where_the_weight_is() {
    let dir = tempfile::tempdir().unwrap();
    let path = dense::write_checkpoint(dir.path(), 7, dense::Variant::NATIVE).unwrap();
    let ck = Checkpoint::open(&path).unwrap();
    let (file, at, bytes) = element(&ck, "output.weight", 3 * fixture::D as u64 + 17, f32::NAN);
    overwrite(&file, at, &bytes);
    let e = convert(&options(&path, &dir.path().join("x.splug"), RecipeId::INT4)).unwrap_err().to_string();
    assert!(e.contains("output.weight[3, 17] is NaN"), "{e}");
}

/// The routed experts of a CHW25V01 file: FP16 scales, copied byte for byte.
#[test]
fn a_w25_scale_that_is_not_finite_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let f = W25File::open(&paths.w25).unwrap();
    let (planes, record) = f.header.geom().w25_sub_offsets();
    let first = f.entries[0].data_offset + f.header.table_bytes();
    let mut o = options(&paths.checkpoint, &dir.path().join("x.splug"), RecipeId::W25_INT4_MXFP8);
    (o.w25, o.verify) = (Some(paths.w25.clone()), false);
    for (expert, plane, bits) in [(0u64, 1, 0x7E00u16), (5, 3, 0x7C00), (7, 3, 0xFC00)] {
        let at = first + expert * record + planes[plane] + 6;
        let old = overwrite(&paths.w25, at, &bits.to_le_bytes());
        let e = convert(&o).unwrap_err();
        let m = e.to_string();
        assert!(matches!(e, FormatError::Inventory(_)) && m.contains("finite") && m.contains(&format!("expert {expert}")), "{m}");
        overwrite(&paths.w25, at, &old);
    }
    convert(&o).unwrap();
}

/// Finite weights whose range has no BF16 step: stored, they would decode to infinities.
#[test]
fn a_weight_too_large_for_its_format_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dense::write_checkpoint(dir.path(), 7, dense::Variant::NATIVE).unwrap();
    let ck = Checkpoint::open(&path).unwrap();
    for (i, v) in [(0, 3.3e38f32), (1, -3.3e38)] {
        let (file, at, bytes) = element(&ck, "layers.0.feed_forward.w1.weight", i, v);
        overwrite(&file, at, &bytes);
    }
    let e = convert(&options(&path, &dir.path().join("x.splug"), RecipeId::INT4)).unwrap_err().to_string();
    assert!(e.contains("blk.0.mlp.w1") && e.contains("too large"), "{e}");
}

/// An artifact of a converter that copied a NaN verbatim: `verify` finds it without the sources.
#[test]
fn verify_finds_a_raw_value_that_is_not_finite() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = |path: PathBuf| Parts::of(&std::fs::read(path).unwrap()).unwrap();
    let finds = |good: &Parts, name: &str, at: usize, bytes: &[u8], what: &str| {
        let mut p = good.clone();
        p.tensor(name).1[at..at + bytes.len()].copy_from_slice(bytes);
        assert_eq!(refusal(dir.path(), &p), format!("{name}: non-finite values: 1, the first {what} at byte {at}"));
    };
    let good = artifact(fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap().1.output);
    finds(&good, "embed.tok", 2 * (5 * 64 + 9), &0x7FC0u16.to_le_bytes(), "NaN");
    finds(&good, "blk.1.moe.router_biases", 12, &f32::INFINITY.to_le_bytes(), "inf");
    // The FP8 formats: a code has no infinity and one NaN, a scale has both. And what a stock artifact
    // has beside them: matrices in BF16, factors of norms in FP32.
    let good = artifact(qwen4::build_artifact(dir.path(), 7, RecipeId::FP8).unwrap().1.output);
    let g = ExpertGeom { n_mid: qwen4::HIDDEN, k_lat: qwen4::D };
    let (planes, _) = g.fp8_sub_offsets();
    let stride = good.clone().tensor("blk.2.moe.experts").0.stride_bytes as usize;
    finds(&good, "blk.1.ngram.table", 16 * 700 + 3, &[0x7F], "NaN");
    finds(&good, "blk.2.moe.experts", 5 * stride + 150 * qwen4::D + 9, &[0xFF], "NaN");
    finds(&good, "blk.2.moe.experts", 7 * stride + planes[1] as usize + 12, &f32::INFINITY.to_le_bytes(), "inf");
    finds(&good, "mtp.moe.experts", planes[2] as usize, &[0x7F], "NaN");
    finds(&good, "blk.3.gdp.wqkv_gate", 2 * (2 * qwen4::D + 7), &0xFF80u16.to_le_bytes(), "-inf");
    finds(&good, "head.lm", 2 * (3 * qwen4::D), &0x7FC0u16.to_le_bytes(), "NaN");
    finds(&good, "blk.4.ffn_norm", 4 * 700, &f32::NAN.to_le_bytes(), "NaN");
    // The one scale of the table is in its descriptor, and the reader looks at it.
    for scale in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let mut p = good.clone();
        p.tensor("blk.1.ngram.table").0.aux = scale.to_bits() as u64;
        let e = p.seal().map(|b| check(dir.path(), &b)).and_then(|r| r).map(|_| panic!("a scale of {scale}")).unwrap_err().to_string();
        assert!(e.contains("blk.1.ngram.table") && e.contains("is not the scale of its codes"), "{e}");
    }
    // In NVFP4 every code is a number. A group's scale is E4M3, a matrix's FP32, and so is that of the
    // activations, which nothing applies; the draft layer's experts are BF16.
    let good = artifact(qwen4::build_artifact(dir.path(), 7, RecipeId::NVFP4).unwrap().1.output);
    let (planes, size) = g.nvfp4_sub_offsets();
    let stride = good.clone().tensor("blk.2.moe.experts").0.stride_bytes as usize;
    finds(&good, "blk.2.moe.experts", 5 * stride + planes[1] as usize + 3, &[0x7F], "NaN");
    finds(&good, "blk.2.moe.experts", planes[3] as usize + 1_727, &[0xFF], "NaN");
    finds(&good, "blk.4.moe.experts", 7 * stride + size as usize - 24, &f32::INFINITY.to_le_bytes(), "inf");
    finds(&good, "blk.4.moe.experts", 6 * stride + size as usize - 4, &f32::NAN.to_le_bytes(), "NaN");
    finds(&good, "mtp.moe.experts", 2 * 77_777, &0x7F80u16.to_le_bytes(), "inf");
}

/// The formats whose weights share scales, where a tile or a record has integers and floats side by
/// side. Four bytes of ones are NaN as two BF16 or FP16 or as four E4M3 or E8M0, and an ordinary
/// number as anything else. At both ends of every plane, `verify` refuses them where the decoder turns
/// them into a weight that is not finite, and nowhere else.
#[test]
fn verify_finds_a_scale_that_is_not_finite_in_every_format() {
    use TensorFormat::*;
    let dir = tempfile::tempdir().unwrap();
    let g = ExpertGeom { n_mid: fixture::EXPERT_HIDDEN, k_lat: fixture::EXPERT_LATENT };
    let (mut refused, mut taken) = (vec![], vec![]);
    for (recipe, names) in [
        (RecipeId::W25_INT4_MXFP8, &["blk.1.moe.experts", "head.lm", "blk.1.dsa.qkv_proj", "head.q2.params", "head.q2.codes", "mtp.shortlist_ids"][..]),
        (RecipeId::MXFP4, &["blk.1.moe.experts", "mtp.eagle3.fc_3tap"][..]),
    ] {
        let good = Parts::of(&std::fs::read(fixture::build_artifact(&dir.path().join(recipe.name()), 7, recipe).unwrap().1.output).unwrap()).unwrap();
        let good = good.with_three_taps(Mxfp8T16, [0, 0, 1]);
        for name in names {
            let (t, bytes) = good.clone().tensor(name).clone();
            let (format, k) = (t.format().unwrap(), t.shape[1] as usize);
            let decode = |record: &[u8]| -> Vec<u32> {
                let w = match format {
                    Int4G32T16 => int4_decode(record, 16, k).dense(),
                    Mxfp8T16 => mxfp8_decode(record, 16, k).dense(),
                    W25Q2 => <[_; 2]>::from(w25_expert_decode(record, g)).concat(),
                    Mxfp4 => <[_; 2]>::from(mxfp4_expert_decode(record, g)).concat(),
                    Q2G64Params => record.chunks(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
                    Q2G64Codes | RawU32 => record.iter().map(|&b| b as f32).collect(),
                    f => panic!("{name}: {}", f.name()),
                };
                w.iter().map(|x| x.to_bits()).collect()
            };
            let stride = t.stride_bytes as usize;
            let mut at: Vec<usize> = t.sub_offsets.iter().map(|&o| o as usize).flat_map(|o| [o, o.wrapping_sub(4)]).collect();
            at.extend([0, stride - 4]);
            at.retain(|&o| o < stride);
            at.sort_unstable();
            at.dedup();
            for o in at {
                let mut p = good.clone();
                let from = bytes.len() - stride;
                p.tensor(name).1[from + o..from + o + 4].fill(0xFF);
                let weights = decode(&p.tensor(name).1[from..]);
                if weights == decode(&bytes[from..]) {
                    continue; // What pads a tile to 128 bytes is no weight.
                }
                let ok = weights.iter().all(|&w| f32::from_bits(w).is_finite());
                match check(dir.path(), &p.seal().unwrap()) {
                    // The shortlist, the screen and the draft head have rules of their own, after this one.
                    Err(FormatError::Invalid(m)) if m.contains("finite") => {
                        assert!(!ok && m.contains(name), "{name} at {o}: {m}");
                        refused.push(format.name());
                    }
                    other => {
                        assert!(ok, "{name} at {o}: {other:?}");
                        taken.push(format.name());
                    }
                }
            }
        }
    }
    let count = |of: &[&str], f: TensorFormat| of.iter().filter(|n| **n == f.name()).count();
    let counts = |f| (count(&refused, f), count(&taken, f));
    // An expert has two planes of scales between its codes. An INT4 tile has its scales between codes
    // and zero points, whose end the padding hides; the codes of the two MXFP8 matrices have a NaN too.
    assert_eq!([W25Q2, Mxfp4, Int4G32T16].map(counts), [(4, 4), (4, 4), (2, 3)]);
    assert_eq!([Mxfp8T16, Q2G64Params, Q2G64Codes, RawU32].map(counts), [(6, 0), (2, 0), (0, 2), (0, 2)]);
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
    // The conversion itself fails.
    let ck = Checkpoint::open(&other).unwrap();
    let (file, at, bytes) = element(&ck, "norm.weight", 0, f32::NAN);
    let was = overwrite(&file, at, &bytes);
    o.damage_before_verify = false;
    assert!(matches!(convert(&o), Err(FormatError::Inventory(_))));
    same("a conversion that fails");
    overwrite(&file, at, &was);
    // Without the verification there is nothing to replace it with.
    o.verify = false;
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

/// An hour of work would be lost on a name that the artifact cannot have. So it is looked at before anything is read: the
/// checkpoint of these conversions is not there.
#[test]
fn an_output_that_cannot_be_written_is_refused_before_anything_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("model.splug");
    let refused = |force: bool| {
        let mut o = options(&dir.path().join("no checkpoint"), &out, RecipeId::INT4);
        o.force = force;
        stage(&o).map(|_| ()).unwrap_err().to_string()
    };
    assert!(refused(false).contains("no checkpoint"));
    // A link that leads nowhere has the name all the same.
    std::os::unix::fs::symlink(dir.path().join("gone"), &out).unwrap();
    assert!(refused(false).contains("model.splug exists") && refused(true).contains("no checkpoint"));
    std::fs::remove_file(&out).unwrap();
    std::fs::create_dir(&out).unwrap();
    assert!([false, true].into_iter().all(|force| refused(force).contains("model.splug is a directory")));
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

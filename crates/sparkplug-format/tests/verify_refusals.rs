//! What `verify` and the serving path refuse in a file whose checksums all agree (WEIGHT_FORMAT.md
//! §8.2 step 5, §9 rule 8): what a converter with a bug would write. CPU only, tiny fixture.
use std::path::{Path, PathBuf};

use sparkplug_core::weights::{MetaKind, TensorDesc, TensorRole, WeightStore};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_format::checksum::{blake3, hex};
use sparkplug_format::fixture::{self, Unsealed};
use sparkplug_format::header::{FLAG_HAS_MTP, FLAG_HAS_Q2_SCREEN};
use sparkplug_format::tables::SectionKind;
use sparkplug_format::{contents, convert, verify, ConvertOptions, FormatError, MemStore, MmapStore, ResidencyPolicy, VerifyReport};

fn build(dir: &Path, recipe: RecipeId) -> PathBuf {
    fixture::build_artifact(dir, 7, recipe).unwrap().1.output
}

/// A changed artifact as `verify`, without sources, and the serving path see it.
fn judge(dir: &Path, u: Unsealed) -> (Result<VerifyReport, FormatError>, Result<(), FormatError>) {
    let p = dir.join("changed.splug");
    std::fs::write(&p, u.seal()).unwrap();
    (verify(&p, None), MmapStore::open(&p, ResidencyPolicy::Auto).map(|_| ()))
}

fn check(dir: &Path, u: Unsealed) -> Result<(), FormatError> {
    judge(dir, u).0.map(|_| ())
}

/// Both refuse it, for the same reason.
fn refused(dir: &Path, u: Unsealed) -> String {
    let (verified, opened) = judge(dir, u);
    let e = opened.expect_err("the serving path opened it");
    assert_eq!(verified.map(|_| ()), Err(e.clone()));
    match e {
        FormatError::Invalid(m) => m,
        e => panic!("not an invalid artifact: {e}"),
    }
}

#[test]
fn sealing_an_unchanged_artifact_gives_the_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = build(dir.path(), RecipeId::MXFP4);
    assert!(Unsealed::read(&p).unwrap().seal() == std::fs::read(&p).unwrap());
}

/// P2-14: a stored value that is not finite, one case per storage format that can hold one.
#[test]
fn a_stored_value_that_is_not_finite_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // The W25 recipe has a tensor of every format.
    let good = Unsealed::read(&build(dir.path(), RecipeId::W25_INT4_MXFP8)).unwrap();
    check(dir.path(), good.clone()).unwrap();
    // The plane of the tensor's last tile or record that starts at `sub_offsets[plane]`.
    let last = |name: &str, plane: usize| {
        let t = good.clone().tensor(name).clone();
        (t.bytes - t.stride_bytes + t.sub_offsets[plane]) as usize
    };
    let nan = [0xFFu8, 0xFF];
    let cases: [(&str, usize, &[u8]); 9] = [
        ("final.norm", 2 * 66, &nan),
        ("blk.1.moe.router_biases", 0, &[0, 0, 0x80, 0x7F]),
        ("blk.0.mlp.w1", last("blk.0.mlp.w1", 1), &nan),
        ("blk.1.dsa.qkv_proj", last("blk.1.dsa.qkv_proj", 0), &nan[..1]),
        ("blk.1.dsa.qkv_proj", last("blk.1.dsa.qkv_proj", 1), &nan[..1]),
        ("blk.1.moe.experts", last("blk.1.moe.experts", 1), &nan),
        ("blk.1.moe.experts", last("blk.1.moe.experts", 3), &nan),
        ("mtp.moe.experts", last("mtp.moe.experts", 3), &nan[..1]),
        ("head.q2.params", 6, &nan),
    ];
    for (name, at, bad) in cases {
        let mut u = good.clone();
        u.data(name)[at..at + bad.len()].copy_from_slice(bad);
        let e = check(dir.path(), u).unwrap_err();
        let what = if name == "blk.1.moe.router_biases" { "inf" } else { "NaN" };
        assert_eq!(e, FormatError::Invalid(format!("{name}: non-finite values: 1, the first {what} at byte {at}")));
    }
}

/// P2-13, the three cases of the review: the engine served the first two as another model and the
/// last one without its drafter.
#[test]
fn an_artifact_that_lacks_a_tensor_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&build(dir.path(), RecipeId::MXFP4)).unwrap();
    for name in ["blk.1.moe.gate", "blk.1.mixer_norm", "mtp.dsa.indexer.norms"] {
        let mut u = good.clone();
        u.remove(name);
        assert_eq!(refused(dir.path(), u), format!("tensors missing: {name}"));
    }
    // Many at once: the first few by name.
    let mut u = good.clone();
    for t in good.tensors.iter().filter(|t| t.layer == 1) {
        u.remove(&t.name);
    }
    let m = refused(dir.path(), u);
    assert!(m.starts_with("tensors missing: blk.1.mixer_norm, blk.1.mixer_logits, ") && m.ends_with(" more"), "{m}");
    // A `MemStore` is for tools and tests, whose images may be partial.
    let mut u = good;
    u.remove("blk.1.moe.gate");
    MemStore::from_bytes(&u.seal()).unwrap();
}

/// The inventory check alone, in memory.
fn inventory(u: Unsealed) -> Result<(), FormatError> {
    let store = MemStore::from_bytes(&u.seal()).unwrap();
    contents::check(store.artifact(), store.metadata(MetaKind::Params).unwrap()).map(|_| ())
}

#[test]
fn every_tensor_the_converter_writes_is_one_the_artifact_must_hold() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&build(dir.path(), RecipeId::W25_INT4_MXFP8)).unwrap();
    inventory(good.clone()).unwrap();
    assert_eq!(good.tensors.len(), 31 + 3 + 17 + 1 + 1, "trunk, head, MTP block, embeddings, experts");
    for t in &good.tensors {
        let mut u = good.clone();
        u.remove(&t.name);
        // Half of a pair the converter may leave out is missing too.
        assert_eq!(inventory(u), Err(FormatError::Invalid(format!("tensors missing: {}", t.name))));
    }
}

/// Without `--shortlist` there is no draft head, with `--no-q2-screen` no screen. Dropped later, a
/// pair leaves a trace: the header flag of the screen, and the provenance of both.
#[test]
fn the_two_optional_pairs_are_there_or_not_as_a_whole() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("without.splug"));
    (o.recipe, o.q2_screen) = (RecipeId::MXFP4, false);
    assert_eq!(convert(&o).unwrap().tensors, 53 - 4);
    MmapStore::open(&o.output, ResidencyPolicy::Auto).unwrap();
    verify(&o.output, None).unwrap();

    let good = Unsealed::read(&build(dir.path(), RecipeId::MXFP4)).unwrap();
    let mut u = good.clone();
    u.remove("head.q2.codes");
    u.remove("head.q2.params");
    assert_eq!(refused(dir.path(), u.clone()), "the header flag HAS_Q2_SCREEN is 1, the content says 0");
    u.header.flags &= !FLAG_HAS_Q2_SCREEN;
    let (verified, opened) = judge(dir.path(), u);
    assert_eq!(verified.unwrap_err(), FormatError::Invalid("tensors missing: head.q2.codes, which META_PROVENANCE lists".into()));
    opened.expect("the engine can do without a screen");

    let mut u = good;
    u.remove("mtp.draft_head");
    u.remove("mtp.shortlist_ids");
    let (verified, opened) = judge(dir.path(), u);
    assert_eq!(verified.unwrap_err(), FormatError::Invalid("tensors missing: mtp.draft_head, which META_PROVENANCE lists".into()));
    opened.expect("the engine can do without a drafter");
}

/// A tensor under the right role that is not what the plan says, and a header or parameters that call
/// for another model than the one stored.
#[test]
fn an_artifact_that_differs_from_its_own_parameters_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&build(dir.path(), RecipeId::W25_INT4_MXFP8)).unwrap();
    type Edit = fn(&mut Unsealed);
    let cases: [(&str, Edit); 15] = [
        ("blk.0.mlp.w1: name is \"blk.0.mlp.w7\", not \"blk.0.mlp.w1\"", |u| u.tensor("blk.0.mlp.w1").name = "blk.0.mlp.w7".into()),
        // A format of a later version in a role this one requires (§3.1).
        ("mtp.moe.experts: format is 22, not 19", |u| u.tensor("mtp.moe.experts").format = 22),
        ("blk.0.mixer_norm: shape is [32], not [64]", |u| u.tensor("blk.0.mixer_norm").shape[0] = 32),
        ("final.norm: size in bytes is 132, not 134", |u| u.tensor("final.norm").bytes = 132),
        ("final.norm: stride is 2, not 134", |u| u.tensor("final.norm").stride_bytes = 2),
        ("blk.0.mlp.w1: sub-offsets is [0, 512, 512, 0], not [0, 512, 576, 0]", |u| u.tensor("blk.0.mlp.w1").sub_offsets[2] = 512),
        ("head.q2.codes: group is 32, not 64", |u| u.tensor("head.q2.codes").group = 32),
        ("final.norm: tile height is 16, not 0", |u| u.tensor("final.norm").tile_rows = 16),
        ("mtp.moe.experts: aux is 1, not 0", |u| u.tensor("mtp.moe.experts").aux = 1),
        ("blk.1.moe.experts: section (kind, index) is (20, 0), not (20, 1)", |u| {
            u.sections.iter_mut().find(|s| s.kind() == Some(SectionKind::Experts)).unwrap().index = 0;
        }),
        ("the header names architecture nemochonk_nano and META_PARAMS tiny_fixture", |u| u.header.arch_id = ArchId::NEMOCHONK_NANO.0),
        ("blk.1.moe.experts: format is 18, not 19", |u| u.header.recipe_id = RecipeId::MXFP4.0),
        ("unknown recipe 9", |u| u.header.recipe_id = 9),
        ("the header flag HAS_MTP is 0, the content says 1", |u| u.header.flags &= !FLAG_HAS_MTP),
        ("blk.0.mlp.w1: shape is [128, 64], not [256, 64]", |u| {
            let s = u.sections.iter().find(|s| s.kind() == Some(SectionKind::MetaParams)).unwrap().clone();
            let params = &mut u.bytes[s.offset as usize..(s.offset + s.bytes) as usize];
            let at = params.windows(17).position(|w| w == b"\"hidden_dim\": 128").unwrap();
            params[at + 14..at + 17].copy_from_slice(b"256");
        }),
    ];
    for (reason, edit) in cases {
        let mut u = good.clone();
        edit(&mut u);
        assert_eq!(refused(dir.path(), u), reason);
    }
}

/// The other direction: more than the parameters call for.
#[test]
fn a_tensor_the_parameters_do_not_call_for_is_refused_unless_its_role_is_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&build(dir.path(), RecipeId::MXFP4)).unwrap();
    // An empty tensor beside `blk.1.moe.gate`, so that nothing has to move.
    let with = |name: &str, role: u16, layer: u16| {
        let mut u = good.clone();
        let i = u.tensors.iter().position(|t| t.name == "blk.1.moe.gate").unwrap();
        u.tensors.insert(i, TensorDesc { name: name.into(), role, layer, bytes: 0, ..u.tensors[i].clone() });
        u
    };
    // Block 0 has a dense MLP. The engine would have found a router there too.
    let gate = TensorRole::MoeGate as u16;
    let m = refused(dir.path(), with("blk.0.moe.gate", gate, 0));
    assert_eq!(m, "blk.0.moe.gate: META_PARAMS and the recipe call for no MoeGate in layer 0");
    // Two for one role: no reader accepts it, whichever it would have served.
    let twice = with("blk.1.moe.gate2", gate, 1);
    assert_eq!(refused(dir.path(), twice.clone()), "blk.1.moe.gate: a second MoeGate in layer 1, after blk.1.moe.gate2");
    assert!(MemStore::from_bytes(&twice.seal()).is_err());
    // A role of a later version is ignored (§3.1), and reported.
    let (verified, opened) = judge(dir.path(), with("blk.1.later", 0x0099, 1));
    assert_eq!(verified.unwrap().unknown, ["blk.1.later"]);
    opened.unwrap();
}

/// What only `verify` reads: the bytes after a section's last tensor, and the shortlist's ids.
#[test]
fn verify_checks_the_end_of_a_section_and_the_shortlist() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&build(dir.path(), RecipeId::MXFP4)).unwrap();
    let mut u = good.clone();
    let i = u.sections.iter().position(|s| s.kind() == Some(SectionKind::Embed)).unwrap();
    let end = (u.sections[i].offset + u.sections[i].bytes) as usize;
    u.sections[i].bytes += 4096;
    check(dir.path(), u.clone()).expect("zero padding");
    u.bytes[end + 100] = 1;
    assert_eq!(check(dir.path(), u), Err(FormatError::Invalid(format!("non-zero padding after the last tensor of section {i}"))));

    // The last id is the vocabulary's size: in order, and no token.
    let mut u = good;
    let ids = u.data("mtp.shortlist_ids");
    let last = ids.len() - 4;
    ids[last..].copy_from_slice(&512u32.to_le_bytes());
    assert_eq!(check(dir.path(), u), Err(FormatError::Invalid("shortlist id 512 ≥ vocab 512".into())));
}

#[test]
fn verify_checks_generated_shortlist_provenance_against_the_stored_ids() {
    use serde_json::{json, Value};

    let dir = tempfile::tempdir().unwrap();
    // The older explicit fixture stores a valid non-prefix list and its matching draft head.
    let (paths, report) = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap();
    let mut explicit = Unsealed::read(&report.output).unwrap();
    check(dir.path(), explicit.clone()).unwrap();
    let mut opts = ConvertOptions::new(&paths.checkpoint, dir.path().join("first.splug"));
    opts.shortlist_first = Some(fixture::SHORTLIST as u64);
    opts.threads = Some(2);
    convert(&opts).unwrap();
    verify(&opts.output, None).unwrap();
    let mut first = Unsealed::read(&opts.output).unwrap();

    let changed = |mut u: Unsealed, rows: usize, digest: String, reason: &str| {
        let i = u.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaProvenance)).unwrap();
        let (start, end) = (u.sections[i].offset as usize, (u.sections[i].offset + u.sections[i].bytes) as usize);
        let mut provenance: Value = serde_json::from_slice(&u.bytes[start..end]).unwrap();
        provenance["sources"]["shortlist"] = json!({"method": "first", "version": 1, "rows": rows, "ids_le_blake3": digest});
        let updated = serde_json::to_vec(&provenance).unwrap();
        let limit = u.sections.iter().filter(|s| s.offset > u.sections[i].offset).map(|s| s.offset).min().unwrap_or(u.header.payload_offset);
        assert!(start + updated.len() <= limit as usize);
        u.bytes[start..end].fill(0);
        u.bytes[start..start + updated.len()].copy_from_slice(&updated);
        u.sections[i].bytes = updated.len() as u64;
        let (verified, opened) = judge(dir.path(), u);
        opened.expect("the checksums and serving inventory agree");
        assert_eq!(verified.unwrap_err(), FormatError::Invalid(format!("META_PROVENANCE shortlist (first version 1): {reason}")));
    };

    let first_digest = hex(&blake3(first.data("mtp.shortlist_ids")));
    let explicit_digest = hex(&blake3(explicit.data("mtp.shortlist_ids")));
    changed(first.clone(), fixture::VOCAB, first_digest, "rows does not match the stored ID count");
    changed(first, fixture::SHORTLIST, "0".repeat(64), "ids_le_blake3 does not match the stored ID bytes");
    changed(explicit, fixture::SHORTLIST, explicit_digest, "stored IDs must be the consecutive sequence starting at 0");
}

/// The tokenizer file of an artifact is the artifact's own, as its parameters are: one that is no tokenizer file is
/// an invalid artifact, and no source that does not fit the checkpoint.
#[test]
fn a_tokenizer_file_that_is_none_is_an_invalid_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&build(dir.path(), RecipeId::MXFP4)).unwrap();
    check(dir.path(), good.clone()).unwrap();
    let i = good.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaTokenizerJson)).unwrap();
    let (at, len) = (good.sections[i].offset as usize, good.sections[i].bytes as usize);
    for (blob, says) in [(&b"{}"[..], "neither a tekken.json nor a tokenizer.json"), (b"[", "the tokenizer file: ")] {
        let mut u = good.clone();
        u.bytes[at..at + len].fill(0);
        u.bytes[at..at + blob.len()].copy_from_slice(blob);
        u.sections[i].bytes = blob.len() as u64;
        let r = check(dir.path(), u);
        assert!(matches!(&r, Err(FormatError::Invalid(m)) if m.contains(says)), "{r:?}");
    }
}

//! The optional section with the image encoder's weights: an artifact without it is the one it was, with it every other
//! section has the same bytes, and nothing but who asks for its tensors reads it.
use std::path::Path;

use sparkplug_core::weights::{TensorRole, WeightStore};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::vision::{add, config, roles, AddVision};
use sparkplug_format::convert::{convert, dry_run, safetensors::Checkpoint, verify, ConvertOptions, VerifySources};
use sparkplug_format::fixture::{self, parts::Parts, vision as fx};
use sparkplug_format::header::FLAG_HAS_VISION;
use sparkplug_format::tables::{SectionEntry, SectionKind};
use sparkplug_format::{Artifact, FormatError, MmapStore, OpenOptions};

const SEED: u64 = 7;

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap()
}

fn payload(path: &Path) -> Vec<SectionEntry> {
    let (art, _) = Artifact::open(path).unwrap();
    art.sections.into_iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).collect()
}

fn from(base: &Path, checkpoint: &Path, output: &Path) -> AddVision {
    AddVision {
        base: base.into(),
        checkpoint: checkpoint.into(),
        output: output.into(),
        threads: Some(2),
        force: false,
        verify: true,
        reproducible: true,
        git_sha: "unknown".into(),
    }
}

#[test]
fn only_a_conversion_that_is_asked_writes_the_section() {
    let dir = tempfile::tempdir().unwrap();
    let (_, without) = fx::build_artifact(dir.path(), SEED, false).unwrap();
    let (alone, with) = fx::build_artifact(dir.path(), SEED, true).unwrap();
    let (text, all) = (payload(&without.output), payload(&with.output));
    let vision = all.last().unwrap();
    assert_eq!(vision.kind(), Some(SectionKind::Vision));
    assert!(text.iter().all(|s| s.kind() != Some(SectionKind::Vision)));
    // The sections of the text model are the same, one by one, and lie before the new one.
    let digests = |s: &[SectionEntry]| s.iter().map(|s| (s.kind, s.index, s.bytes, s.flags, s.blake3)).collect::<Vec<_>>();
    assert_eq!(digests(&text), digests(&all[..all.len() - 1]));
    assert!(all.iter().all(|s| s.offset <= vision.offset));
    let flags = |path: &Path| Artifact::open(path).unwrap().0.header.flags;
    assert_eq!(flags(&with.output), flags(&without.output) | FLAG_HAS_VISION);
    assert_eq!(flags(&without.output) & FLAG_HAS_VISION, 0);

    // Every tensor under its published name, with its published bytes.
    let cfg = config(fx::params_json().as_bytes()).unwrap().unwrap();
    assert_eq!(cfg, fx::config());
    let store = MmapStore::open_with(&with.output, OpenOptions { verify_payload: true, ..OpenOptions::default() }).unwrap();
    let source = Checkpoint::open(&alone).unwrap();
    let inventory = cfg.tensor_inventory();
    assert_eq!(with.tensors - without.tensors, inventory.len());
    for ((name, shape), (role, layer)) in inventory.iter().zip(roles(&cfg)) {
        let t = store.tensor(role, (layer != 0xFFFF).then_some(layer)).unwrap();
        assert_eq!((&t.desc.name, t.desc.dims().iter().map(|&n| n as usize).collect::<Vec<_>>()), (name, shape.clone()));
        assert!(t.host == source.read(name).unwrap(), "{name}");
    }
    // No tier makes it resident, nor is it a part of the region that a device reads in place.
    assert_eq!(store.payload_region().bytes, vision.offset - store.artifact().header.payload_offset);
    assert!(store.section_ranges().iter().all(|(name, ..)| name != "VISION"));

    // Held against its sources, all of them again.
    let paths = fx::write_checkpoint(dir.path(), SEED).unwrap().0;
    let sources = VerifySources { checkpoint: Some(paths.checkpoint), w25: None };
    let sampled = |path: &Path| verify(path, Some(&sources)).unwrap().sampled_tensors;
    assert_eq!(sampled(&with.output) - sampled(&without.output), inventory.len());
}

/// What a file has to say of its own content, as for the other parts that a conversion may leave out.
#[test]
fn an_encoder_is_there_whole_or_not_at_all() {
    let dir = tempfile::tempdir().unwrap();
    let (_, r) = fx::build_artifact(dir.path(), SEED, true).unwrap();
    let parts = Parts::of(&read(&r.output)).unwrap();
    let refusal = |p: &Parts| {
        let path = dir.path().join("changed.splug");
        std::fs::write(&path, p.seal().unwrap()).unwrap();
        match (verify(&path, None), MmapStore::open_with(&path, OpenOptions::default())) {
            (Err(FormatError::Invalid(a)), Err(FormatError::Invalid(_))) => a,
            (a, b) => panic!("{a:?}, {:?}", b.err()),
        }
    };
    let m = refusal(&parts.clone().without(&["patch_merger.merging_layer.weight"]));
    assert_eq!(m, "tensors missing: patch_merger.merging_layer.weight");
    assert!(refusal(&Parts { flags: parts.flags & !FLAG_HAS_VISION, ..parts.clone() }).contains("HAS_VISION"));
    let names: Vec<String> = fx::config().tensor_inventory().into_iter().map(|(name, _)| name).collect();
    let gone = parts.clone().without(&names.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(refusal(&gone).contains("HAS_VISION"));
    // Another shape of the same size, and a role of another layer.
    let mut turned = parts.clone();
    turned.tensor("vision_encoder.transformer.layers.1.feed_forward.w1.weight").0.shape = [32, 64, 0, 0];
    assert!(refusal(&turned).contains("shape"));
    let mut moved = parts.clone();
    moved.tensor("vision_encoder.ln_pre.weight").0.role = TensorRole::VisionProjNorm as u16;
    refusal(&moved);
}

/// The way for an artifact whose checkpoint is not at hand: a copy of its sections, and the encoder behind them.
#[test]
fn the_section_can_be_added_to_an_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let (alone, base) = fx::build_artifact(dir.path(), SEED, false).unwrap();
    let (_, converted) = fx::build_artifact(dir.path(), SEED, true).unwrap();
    let before = read(&base.output);
    let out = dir.path().join("added.splug");
    let o = from(&base.output, &alone, &out);
    let r = add(&o).unwrap();
    // The same payload as from the whole checkpoint. Only the provenance tells the two apart.
    assert_eq!(r.payload_blake3, converted.payload_blake3);
    assert_eq!((r.tensors, r.lossless_tensors), (converted.tensors, fx::config().tensor_inventory().len()));
    assert_eq!(r.verify.unwrap().tensors, converted.tensors);
    assert!(read(&base.output) == before, "the base is only read");
    let provenance = |path: &Path| {
        let (art, _) = Artifact::open(path).unwrap();
        let s = art.sections.iter().find(|s| s.kind() == Some(SectionKind::MetaProvenance)).unwrap().clone();
        serde_json::from_slice::<serde_json::Value>(&read(path)[s.offset as usize..][..s.bytes as usize]).unwrap()
    };
    let v = provenance(&out);
    assert_eq!(v["sources"], provenance(&base.output)["sources"]);
    assert_eq!(v["per_tensor"].as_array().unwrap().len(), r.tensors);
    assert_eq!(v["vision"]["source"]["shards"][0]["name"], "consolidated-vision.safetensors");
    // Twice the same file, and never over one that is there.
    let again = dir.path().join("again.splug");
    add(&from(&base.output, &alone, &again)).unwrap();
    assert!(read(&again) == read(&out));
    assert!(matches!(add(&o), Err(FormatError::Io(_))));

    let refused = |base: &Path, checkpoint: &Path| {
        let out = dir.path().join("refused.splug");
        let e = add(&from(base, checkpoint, &out)).unwrap_err();
        let left = std::fs::read_dir(dir.path()).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("refused")).count();
        assert_eq!(left, 0, "{e}");
        e
    };
    assert!(matches!(refused(&out, &alone), FormatError::Inventory(m) if m.contains("already")));
    // A model that has no encoder, and an encoder that is another one by a number that no shape shows.
    let plain = fixture::build_artifact(&dir.path().join("plain"), SEED, RecipeId::MXFP4);
    let plain = plain.or_else(|_| {
        std::fs::create_dir_all(dir.path().join("plain")).unwrap();
        fixture::build_artifact(&dir.path().join("plain"), SEED, RecipeId::MXFP4)
    });
    assert!(matches!(refused(&plain.unwrap().1.output, &alone), FormatError::Inventory(m) if m.contains("vision_encoder")));
    let other = dir.path().join("other");
    std::fs::create_dir(&other).unwrap();
    std::fs::copy(alone.join("consolidated-vision.safetensors"), other.join("consolidated-vision.safetensors")).unwrap();
    std::fs::write(other.join("params.json"), fx::params_json().replace("\"rope_theta\": 10000.0", "\"rope_theta\": 5000.0")).unwrap();
    assert!(matches!(refused(&base.output, &other), FormatError::Inventory(m) if m.contains("another image encoder")));
    // A base with a damaged byte is not copied.
    let mut bytes = before;
    let trunk = &payload(&base.output)[0];
    bytes[(trunk.offset + trunk.bytes / 2) as usize] ^= 4;
    let damaged = dir.path().join("damaged.splug");
    std::fs::write(&damaged, bytes).unwrap();
    assert!(matches!(refused(&damaged, &alone), FormatError::Checksum(m) if m.contains("damaged")));
}

#[test]
fn an_encoder_that_is_not_there_or_not_known_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), SEED).unwrap();
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("x.splug"));
    o.recipe = RecipeId::MXFP4;
    o.vision = true;
    assert!(matches!(dry_run(&o).err(), Some(FormatError::Inventory(m)) if m.contains("vision_encoder")));
    // The description without the tensors.
    std::fs::write(paths.checkpoint.join("params.json"), fx::params_json()).unwrap();
    assert!(matches!(convert(&o).err(), Some(FormatError::Inventory(m)) if m.contains("vision_encoder.patch_conv.weight")));

    let changed = |key: &str, value: serde_json::Value| {
        let mut v: serde_json::Value = serde_json::from_str(&fx::params_json()).unwrap();
        v["vision_encoder"][key] = value;
        config(v.to_string().as_bytes())
    };
    assert!(matches!(changed("mm_projector_id", "linear".into()), Err(FormatError::Unsupported(_))));
    assert!(matches!(changed("adapter_bias", true.into()), Err(FormatError::Unsupported(_))));
    assert!(matches!(changed("add_pre_mm_projector_layer_norm", false.into()), Err(FormatError::Unsupported(_))));
    for (key, value) in [("hidden_size", 0u64), ("hidden_size", 1 << 40), ("num_attention_heads", 3), ("spatial_merge_size", 1 << 20), ("image_token_id", 16)] {
        assert!(matches!(changed(key, value.into()), Err(FormatError::Inventory(_))), "{key} {value}");
    }
    assert_eq!(config(fixture::params_json().as_bytes()), Ok(None));
}

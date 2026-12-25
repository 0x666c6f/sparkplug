//! Seam S3 for the dense GQA family (ADR-011's `dense` profile): the converter reads Mistral's
//! consolidated layout and Hugging Face's, writes one artifact for both, and refuses what it cannot
//! represent.
use std::path::Path;

use serde_json::Value;
use sparkplug_core::layouts::int4_decode;
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, WeightStore};
use sparkplug_core::{ArchId, ProfileEvidence, RecipeId};
use sparkplug_format::convert::default_recipe;
use sparkplug_format::convert::dense::{self as conv, rope_source_row, SourceLayout};
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::dense::{self as fx, ConfigStyle, RopeKind, Variant};
use sparkplug_format::fixture::{self, D, HIDDEN, VOCAB};
use sparkplug_format::{convert, dry_run, verify, Artifact, ConvertOptions, MemStore, VerifySources};

fn build(dir: &Path, v: Variant) -> (std::path::PathBuf, sparkplug_format::ConvertReport) {
    fx::build_artifact(dir, 7, v).unwrap_or_else(|e| panic!("{v:?}: {e}"))
}

fn stack(ck: &Checkpoint, names: &[String]) -> Vec<f32> {
    names.iter().flat_map(|n| ck.read_f32(n).unwrap()).collect()
}

/// Both layouts of the tiny dense model convert, verify against their sources and give the same
/// payload, bit for bit: the converter's RoPE permutation turns interleaved q and k rows into the
/// rotate-half rows a Hugging Face checkpoint already has.
#[test]
fn both_layouts_convert_to_one_payload_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let (native_ck, native) = build(dir.path(), Variant::NATIVE);
    let (hf_ck, hf) = build(dir.path(), Variant::HF);
    assert_eq!(native.payload_blake3, hf.payload_blake3, "one model, one payload");
    for r in [&native, &hf] {
        let v = r.verify.as_ref().expect("verified after conversion");
        assert!(v.sampled_tensors >= 3 * 7 + 4, "every source tensor re-derived: {v:?}");
        // On the INT4 grid: everything is exact but the 2-bit screen.
        assert_eq!(r.lossless_tensors, r.tensors - 2, "{r:?}");
    }
    let a = MemStore::open(&native.output).unwrap();
    let b = MemStore::open(&hf.output).unwrap();
    assert_eq!((a.arch_id(), a.recipe()), (ArchId::TINY_DENSE, RecipeId::INT4));
    assert_eq!(a.metadata(MetaKind::Params), b.metadata(MetaKind::Params), "canonical parameters");
    let params: Value = serde_json::from_slice(a.metadata(MetaKind::Params).unwrap()).unwrap();
    assert_eq!((params["sparkplug_arch"].as_str(), params["rope_layout"].as_str()), (Some("tiny_dense"), Some("rotate_half")));
    // 4 metadata sections, TRUNK, HEAD, EMBED: no MTP, no experts.
    assert_eq!(a.artifact().sections.len(), 7);
    let ev = ProfileEvidence::from_tensors(a.tensors());
    assert_eq!(ev, ProfileEvidence { routed_blocks: 0, dense_blocks: fx::LAYERS as u32 });

    // The fused QKV is the Hugging Face q, k, v rows, and the consolidated rows permuted.
    let (q, kv) = (fx::Q_HEADS * fx::HEAD_DIM, fx::KV_HEADS * fx::HEAD_DIM);
    let rows = q + 2 * kv;
    let qkv = a.tensor(TensorRole::AttnQkv, Some(1)).unwrap();
    assert_eq!((qkv.desc.format, qkv.desc.dims()), (TensorFormat::Int4G32T16 as u16, &[rows as u32, D as u32][..]));
    let got = int4_decode(qkv.host, rows, D).dense();
    let ck = Checkpoint::open(&hf_ck).unwrap();
    assert_eq!(ck.layout, SourceLayout::Hf);
    let names: Vec<String> = ["q", "k", "v"].iter().map(|p| format!("model.layers.1.self_attn.{p}_proj.weight")).collect();
    assert_eq!(got, stack(&ck, &names));
    let ck = Checkpoint::open(&native_ck).unwrap();
    assert_eq!(ck.layout, SourceLayout::Consolidated);
    let src = stack(&ck, &["wq", "wk", "wv"].map(|p| format!("layers.1.attention.{p}.weight")));
    for r in 0..rows {
        let s = rope_source_row(r as u64, (q + kv) as u64, fx::HEAD_DIM as u64) as usize;
        assert_eq!(got[r * D..(r + 1) * D], src[s * D..(s + 1) * D], "row {r} is source row {s}");
    }
    // The SwiGLU projections keep their roles: w1 the gate, w3 the up projection.
    let w3 = a.tensor(TensorRole::MlpW3, Some(2)).unwrap();
    assert_eq!(int4_decode(w3.host, HIDDEN, D).dense(), ck.read_f32("layers.2.feed_forward.w3.weight").unwrap());
    let head = a.tensor(TensorRole::HeadInt4, None).unwrap();
    assert_eq!(int4_decode(head.host, VOCAB, D).dense(), ck.read_f32("output.weight").unwrap());
    assert_eq!(a.tensor(TensorRole::EmbedTok, None).unwrap().host, ck.read("tok_embeddings.weight").unwrap().as_slice());
    // RoPE frequencies θ^(−2i/d), f64 rounded once.
    let f = f32_slice(a.tensor(TensorRole::RopeInvFreq, None).unwrap().host);
    let want: Vec<f32> = (0..fx::HEAD_DIM / 2).map(|i| fx::ROPE_THETA.powf(-2.0 * i as f64 / fx::HEAD_DIM as f64) as f32).collect();
    assert_eq!(f, want);

    // An artifact checks against either layout of its model.
    let other = VerifySources { checkpoint: Some(hf_ck.clone()), w25: None };
    let rep = verify(&native.output, Some(&other)).unwrap();
    assert!(rep.sampled_tensors >= 25, "{rep:?}");
    let prov: Value = serde_json::from_slice(a.metadata(MetaKind::Provenance).unwrap()).unwrap();
    assert_eq!(prov["weights_license"], "test fixture (synthetic)");
    assert!(prov["notes"][0].as_str().unwrap().contains("rotate-half"), "{}", prov["notes"]);
}

/// A tied head is the embedding table quantized; Llama 3.1 RoPE scaling is in the frequencies.
#[test]
fn tied_heads_and_llama3_scaling_convert() {
    let dir = tempfile::tempdir().unwrap();
    let v = Variant { tied: true, rope: RopeKind::Llama3, ..Variant::HF };
    let (ck, r) = build(dir.path(), v);
    let (_, native) = build(dir.path(), v.with_layout(SourceLayout::Consolidated));
    assert_eq!(r.payload_blake3, native.payload_blake3);
    let ck = Checkpoint::open(&ck).unwrap();
    assert!(ck.entry("lm_head.weight").is_err(), "a tied checkpoint has no head tensor");
    let s = MemStore::open(&r.output).unwrap();
    let head = int4_decode(s.tensor(TensorRole::HeadInt4, None).unwrap().host, VOCAB, D).dense();
    assert_eq!(head, ck.read_f32("model.embed_tokens.weight").unwrap(), "the head is the embeddings, exactly");
    let f = f32_slice(s.tensor(TensorRole::RopeInvFreq, None).unwrap().host);
    let plain: Vec<f32> = (0..8).map(|i| fx::ROPE_THETA.powf(-(i as f64) / 8.0) as f32).collect();
    // Wavelengths 2π·10000^(i/8): below 2048 kept (i < 6), above 8192 divided by 8 (i = 7).
    assert_eq!(f[..6], plain[..6]);
    assert!(f[6] < plain[6] && f[6] > plain[6] / 8.0, "blended: {} vs {}", f[6], plain[6]);
    assert_eq!(f[7], (fx::ROPE_THETA.powf(-7.0 / 8.0) / 8.0) as f32);
    let params: Value = serde_json::from_slice(s.metadata(MetaKind::Params).unwrap()).unwrap();
    assert_eq!((params["tied_embeddings"].as_bool(), params["rope_scaling"]["rope_type"].as_str()), (Some(true), Some("llama3")));
}

/// One model, one artifact, however its file spells the rotation: transformers 4's top-level keys,
/// transformers 5's `rope_parameters`, Mistral's `rope_theta` and `yarn`. The bases are not the
/// 10,000 a reader that misses them falls back to.
#[test]
fn every_spelling_of_the_rotation_converts_to_one_payload() {
    let dir = tempfile::tempdir().unwrap();
    let mut payloads = std::collections::BTreeSet::new();
    for rope in [RopeKind::Theta1M, RopeKind::Llama3, RopeKind::Yarn, RopeKind::YarnUnscaled] {
        let native = Variant { rope, ..Variant::NATIVE };
        let v4 = Variant { rope, ..Variant::HF };
        let v5 = Variant { style: ConfigStyle::V5, ..v4 };
        let built: Vec<_> = [native, v4, v5].map(|v| build(dir.path(), v).1).into();
        let params: Vec<_> = built.iter().map(|r| MemStore::open(&r.output).unwrap().metadata(MetaKind::Params).unwrap().to_vec()).collect();
        for i in 1..3 {
            assert_eq!(params[i], params[0], "{rope:?}: canonical parameters");
            assert_eq!(built[i].payload_blake3, built[0].payload_blake3, "{rope:?}");
        }
        assert!(built.iter().all(|r| r.verify.is_some()));
        payloads.insert(built[0].payload_blake3);
    }
    assert_eq!(payloads.len(), 4, "four rotations, four payloads");
}

/// YaRN's attention factor multiplies the q and k rows of the source, and those only; without one
/// the rows are the source's.
#[test]
fn yarn_scales_the_q_and_k_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (q, kv) = (fx::Q_HEADS * fx::HEAD_DIM, fx::KV_HEADS * fx::HEAD_DIM);
    let rows = q + 2 * kv;
    let gain = (0.1 * 16f64.ln() + 1.0) as f32;
    for (rope, gain) in [(RopeKind::Yarn, gain), (RopeKind::YarnUnscaled, 1.0)] {
        let (ck, r) = build(dir.path(), Variant { rope, ..Variant::HF });
        let s = MemStore::open(&r.output).unwrap();
        let got = int4_decode(s.tensor(TensorRole::AttnQkv, Some(2)).unwrap().host, rows, D).dense();
        let names: Vec<String> = ["q", "k", "v"].iter().map(|p| format!("model.layers.2.self_attn.{p}_proj.weight")).collect();
        let src = stack(&Checkpoint::open(&ck).unwrap(), &names);
        for (i, (g, w)) in got.iter().zip(&src).enumerate() {
            let want = if i / D < q + kv { w * gain } else { *w };
            // The scaled groups' steps round to BF16: 2^-9 of 10 steps at most (zero points 6..=9).
            assert!((g - want).abs() <= want.abs() / 256.0, "{rope:?} row {} col {}: {g} vs {want}", i / D, i % D);
        }
        let prov: Value = serde_json::from_slice(s.metadata(MetaKind::Provenance).unwrap()).unwrap();
        assert_eq!(prov["notes"].to_string().contains("attention factor"), gain != 1.0, "{}", prov["notes"]);
        // Only the scaled rows can round.
        assert_eq!(r.lossless_tensors, r.tensors - 2 - if gain != 1.0 { fx::LAYERS } else { 0 });
    }
}

/// An artifact whose parameters were misread agrees with itself. Checked against its checkpoint it
/// does not pass: this is how artifacts of the converter that skipped `rope_parameters` are found.
#[test]
fn verification_reads_the_parameters_of_the_checkpoint_again() {
    let dir = tempfile::tempdir().unwrap();
    // The same weights under the base that converter fell back to, and under their own.
    let (_, misread) = build(dir.path(), Variant::HF);
    let ck = fx::write_checkpoint(dir.path(), 7, Variant { rope: RopeKind::Theta1M, style: ConfigStyle::V5, ..Variant::HF }).unwrap();
    verify(&misread.output, None).unwrap();
    let m = verify(&misread.output, Some(&VerifySources { checkpoint: Some(ck), w25: None })).unwrap_err().to_string();
    assert!(m.contains("rope_theta 10000.0 (the checkpoint: 1000000.0)") && m.contains("convert it again"), "{m}");
}

/// The dry run is the file the converter writes; `auto` recipes follow the checkpoint.
#[test]
fn dry_runs_and_default_recipes_follow_the_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, r) = build(dir.path(), Variant::HF);
    assert_eq!(default_recipe(&ck, false).unwrap(), RecipeId::INT4);
    let hybrid = fixture::write_checkpoint(dir.path(), 7).unwrap();
    assert_eq!(default_recipe(&hybrid.checkpoint, false).unwrap(), RecipeId::MXFP4);
    assert_eq!(default_recipe(&hybrid.checkpoint, true).unwrap(), RecipeId::W25_INT4_MXFP8);
    assert_eq!(default_recipe(&ck, true).unwrap(), RecipeId::INT4, "a W25 file is refused where a dense checkpoint is converted, not here");
    let mut o = ConvertOptions::new(&ck, dir.path().join("unused.splug"));
    o.recipe = RecipeId::INT4;
    let plan = dry_run(&o).unwrap();
    let (art, _) = Artifact::open(&r.output).unwrap();
    assert_eq!((plan.file_bytes, plan.payload_offset), (art.header.file_bytes, art.header.payload_offset));
    assert_eq!(plan.tensors.len(), art.tensors.len());
    for (p, t) in plan.tensors.iter().zip(&art.tensors) {
        assert_eq!((p.name.as_str(), p.offset, p.bytes), (t.name.as_str(), t.offset, t.bytes));
    }
    assert!(!dir.path().join("unused.splug").exists());
    // Without the Q2 screen, the head is all the HEAD section holds.
    o.q2_screen = false;
    assert_eq!(dry_run(&o).unwrap().tensors.len(), art.tensors.len() - 2);
}

/// What the converter cannot represent faithfully is refused, with the reason.
#[test]
fn what_a_dense_checkpoint_cannot_be_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), 7, Variant::HF).unwrap();
    let err = |o: &ConvertOptions| match convert(o) {
        Err(e) => e.to_string(),
        Ok(r) => panic!("converted: {r:?}"),
    };
    let mut o = ConvertOptions::new(&ck, dir.path().join("out.splug"));
    // The hybrid's recipes hold routed experts.
    let m = err(&o);
    assert!(m.contains("int4") && m.contains("no routed experts"), "{m}");
    o.recipe = RecipeId::INT4;
    o.w25 = Some(dir.path().join("experts.bin"));
    assert!(err(&o).contains("--w25"));
    o.w25 = None;
    let hybrid = fixture::write_checkpoint(dir.path(), 7).unwrap();
    o.shortlist = Some(hybrid.shortlist.clone());
    assert!(err(&o).contains("shortlist"));
    o.shortlist = None;
    // The hybrid has no INT4-only recipe.
    let mut h = ConvertOptions::new(&hybrid.checkpoint, dir.path().join("hybrid.splug"));
    h.recipe = RecipeId::INT4;
    assert!(err(&h).contains("w25-int4-mxfp8 or mxfp4"));
    // A tokenizer.json has no tokens for the chat format of a plain dense artifact: the Tekken file is required.
    std::fs::remove_file(ck.join("tekken.json")).unwrap();
    let m = err(&o);
    assert!(m.contains("tekken.json") && m.contains("tokenizer.json"), "{m}");
    // Shapes the program does not have.
    std::fs::write(ck.join("tekken.json"), fixture::tekken_json()).unwrap();
    let mut cfg: Value = serde_json::from_slice(&std::fs::read(ck.join("config.json")).unwrap()).unwrap();
    cfg["attention_bias"] = true.into();
    std::fs::write(ck.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    assert!(err(&o).contains("biases"));
    cfg["attention_bias"] = false.into();
    cfg["num_key_value_heads"] = 3.into();
    std::fs::write(ck.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    assert!(err(&o).contains("KV heads"));
    assert!(!dir.path().join("out.splug").exists());
}

/// Real Mistral metadata, when present (CPU only, read-only: `params.json` and `config.json` of a
/// Hugging Face cache snapshot): both files of one model give one canonical form, and a
/// vision-language checkpoint is refused rather than read as its language model.
#[test]
fn real_mistral_metadata_canonicalizes_if_present() {
    let snap = |model: &str| -> Option<std::path::PathBuf> {
        let hub = std::env::var_os("HF_HUB_CACHE")
            .map(std::path::PathBuf::from)
            .or_else(|| Some(Path::new(&std::env::var_os("HOME")?).join(".cache/huggingface/hub")))?;
        let d = hub.join(format!("models--mistralai--{model}/snapshots"));
        std::fs::read_dir(d).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.join("params.json").exists() && p.join("config.json").exists())
    };
    let Some(m7) = snap("Mistral-7B-Instruct-v0.3") else {
        eprintln!("skipped: no Mistral-7B-Instruct-v0.3 metadata in the Hugging Face cache");
        return;
    };
    let params: Value = serde_json::from_slice(&std::fs::read(m7.join("params.json")).unwrap()).unwrap();
    let a = conv::canonical_from_consolidated(&params).unwrap();
    let b = conv::canonical_from_hf(&std::fs::read(m7.join("config.json")).unwrap()).unwrap();
    assert_eq!(a, b);
    let v: Value = serde_json::from_slice(&a).unwrap();
    let (arch, d, vocab, hidden, dd) = conv::parse(&v).unwrap();
    assert_eq!((arch, d, vocab, hidden), (ArchId::DENSE_GQA, 4096, 32768, 14336));
    assert_eq!((dd.layers, dd.q_heads, dd.kv_heads, dd.head_dim), (32, 32, 8, 128));
    assert_eq!(v["max_position_embeddings"], 32768);
    if let Some(small) = snap("Mistral-Small-3.2-24B-Instruct-2506") {
        let p: Value = serde_json::from_slice(&std::fs::read(small.join("params.json")).unwrap()).unwrap();
        assert!(conv::canonical_from_consolidated(&p).unwrap_err().to_string().contains("vision_encoder"));
        assert!(conv::canonical_from_hf(&std::fs::read(small.join("config.json")).unwrap()).unwrap_err().to_string().contains("mistral3"));
    }
}

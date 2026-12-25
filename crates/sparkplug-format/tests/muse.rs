//! Muse-Glimmer (text backbone) at seam S3: the fixture is the reference implementation's model, the
//! converter folds into tables what a table can hold and says in the parameters what is left, and
//! every tensor of the checkpoint is read, left out by name, or refused.
use std::path::Path;

use serde_json::Value;
use sparkplug_core::layouts::int4_decode;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, round_bf16};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, TensorRole, WeightStore};
use sparkplug_core::{ArchId, ProfileEvidence, RecipeId};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::convert::safetensors::{self, Checkpoint};
use sparkplug_format::convert::{default_recipe, muse};
use sparkplug_format::fixture::muse::{self as fx, Variant};
use sparkplug_format::fixture::{D, HIDDEN, VOCAB};
use sparkplug_format::toktab::IdLayout;
use sparkplug_format::{convert, dry_run, tokenizer_json, verify, ConvertOptions, FormatError, MemStore, Plan, Tekken, VerifySources};

const SEED: u64 = 7;

fn options(ck: &Path, dir: &Path, name: &str) -> ConvertOptions {
    let mut o = ConvertOptions::new(ck, dir.join(name));
    o.recipe = RecipeId::INT4;
    o.reproducible = true;
    o
}

fn against(ck: &Path) -> VerifySources {
    VerifySources { checkpoint: Some(ck.to_path_buf()), w25: None }
}

type Entry = (String, Vec<u64>, Vec<u8>);

/// Rewrites the BF16 tensors of a checkpoint as `edit` returns them, in one shard.
fn rewrite(ck: &Path, edit: impl Fn(&mut Vec<Entry>)) {
    let src = Checkpoint::open(ck).unwrap();
    let mut names: Vec<&String> = src.tensors.keys().collect();
    names.sort();
    let mut list: Vec<Entry> = names.into_iter().map(|n| (n.clone(), src.entry(n).unwrap().shape.clone(), src.read(n).unwrap())).collect();
    edit(&mut list);
    for s in &src.shards {
        std::fs::remove_file(&s.path).unwrap();
    }
    let list: Vec<_> = list.into_iter().map(|(n, s, b)| (n, "BF16", s, b)).collect();
    std::fs::write(ck.join("model.safetensors"), safetensors::encode(&list)).unwrap();
}

/// The oracle every other test leans on, against transformers' own model run on the same checkpoint
/// (`tests/data/muse_glimmer_ref.py`), at positions inside and beyond the window. That model computes
/// its norms and softmax in f32 whatever its weights are.
#[test]
fn the_oracle_is_the_reference_implementation() {
    let r: Value = serde_json::from_str(include_str!("data/muse_glimmer_ref.json")).unwrap();
    let ints = |k: &str| r[k].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>();
    assert_eq!(r["seed"], SEED);
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Variant::default()).unwrap();
    let tokens: Vec<u32> = ints("tokens").iter().map(|&t| t as u32).collect();
    let got = fx::oracle_logits(&ck, &tokens).unwrap();
    let mut worst = 0f64;
    for (i, p) in ints("positions").into_iter().enumerate() {
        for (j, id) in ints("ids").into_iter().enumerate() {
            worst = worst.max((got[p][id] - r["logits"][i][j].as_f64().unwrap()).abs());
        }
    }
    eprintln!("oracle against transformers {}: at most {worst:.2e} on logits within ±20", r["commit"]);
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn the_text_model_converts_and_the_vision_tower_is_left_out_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let (ck_dir, r) = fx::build_artifact(dir.path(), SEED, Variant::default()).unwrap();
    assert_eq!(default_recipe(&ck_dir, false).unwrap(), RecipeId::INT4);
    let v = r.verify.as_ref().unwrap();
    assert_eq!((r.tensors, v.sampled_tensors), (fx::LAYERS * 7 + 6, fx::LAYERS * 7 + 6), "every tensor checked against its source: {v:?}");
    let s = MemStore::open(&r.output).unwrap();
    assert_eq!((s.arch_id(), s.recipe()), (ArchId::TINY_DENSE, RecipeId::INT4));
    assert_eq!(ProfileEvidence::from_tensors(s.tensors()), ProfileEvidence { routed_blocks: 0, dense_blocks: fx::LAYERS as u32 });
    let ck = Checkpoint::open(&ck_dir).unwrap();
    let src = |l: usize, n: &str| ck.read_f32(&format!("model.language_model.layers.{l}.{n}.weight")).unwrap();

    // The fused projection: q, k and v heads, then the gate, one row per element of the output.
    let (q, kv) = (fx::Q_HEADS * fx::HEAD_DIM, fx::KV_HEADS * fx::HEAD_DIM);
    let qkv = s.tensor(TensorRole::AttnQkv, Some(2)).unwrap();
    assert_eq!(qkv.desc.dims(), &[(2 * q + 2 * kv) as u32, D as u32]);
    let want = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"].map(|n| src(2, n)).concat();
    assert_eq!(int4_decode(qkv.host, 2 * q + 2 * kv, D).dense(), want);
    // The MLP's gate, up and down projections, and the output projection.
    for (role, name, n, k) in [
        (TensorRole::MlpW1, "gate", HIDDEN, D),
        (TensorRole::MlpW3, "up", HIDDEN, D),
        (TensorRole::MlpW2, "down", D, HIDDEN),
        (TensorRole::AttnOproj, "o", D, q),
    ] {
        let t = s.tensor(role, Some(4)).unwrap();
        let from = if role == TensorRole::AttnOproj { "self_attn.o_proj".to_string() } else { format!("mlp.{name}_proj") };
        assert_eq!(int4_decode(t.host, n, k).dense(), src(4, &from), "{role:?}");
    }
    // Both norms of a sublayer, as the factors they are.
    for (role, before, after) in [
        (TensorRole::ResidMixerNorm, "input_layernorm", "post_attention_layernorm"),
        (TensorRole::ResidFfnNorm, "pre_feedforward_layernorm", "post_feedforward_layernorm"),
    ] {
        let t = s.tensor(role, Some(1)).unwrap();
        assert_eq!(t.desc.dims(), &[2, D as u32]);
        let want: Vec<f32> = [src(1, before), src(1, after)].concat().iter().map(|w| round_bf16(1.0 + w)).collect();
        assert_eq!(bf16_slice_to_f32(t.host), want);
    }
    let norm = s.tensor(TensorRole::FinalNorm, None).unwrap();
    assert_eq!(norm.host, ck.read("model.language_model.norm.weight").unwrap(), "the final norm's weight is not centred");
    // Unit rows: whatever the length of an embedding, the model sees its direction.
    let embed = bf16_slice_to_f32(s.tensor(TensorRole::EmbedTok, None).unwrap().host);
    let raw = ck.read_f32("model.language_model.embed_tokens.weight").unwrap();
    for t in [0, 17, VOCAB - 1] {
        let rms = |w: &[f32]| (w[t * D..(t + 1) * D].iter().map(|x| x * x).sum::<f32>() / D as f32).sqrt();
        assert!((rms(&embed) - 1.0).abs() < 0.01, "row {t}: {} from {}", rms(&embed), rms(&raw));
        assert_eq!(embed[t * D] > 0.0, raw[t * D] > 0.0);
    }
    // The rotation, and the one that rotates by nothing.
    let table = s.tensor(TensorRole::RopeInvFreq, None).unwrap();
    assert_eq!(table.desc.dims(), &[2, fx::HEAD_DIM as u32 / 2]);
    let f = f32_slice(table.host);
    let want: Vec<f32> = (0..8).map(|i| 500_000f64.powf(-i as f64 / 8.0) as f32).collect();
    assert_eq!((&f[..8], &f[8..]), (&want[..], &[0f32; 8][..]));

    let p: Value = serde_json::from_slice(s.metadata(MetaKind::Params).unwrap()).unwrap();
    assert_eq!(p["block"]["layer_windows"], serde_json::json!([null, 8, 8, 8, null]));
    assert_eq!(p["block"]["layer_rotary"], serde_json::json!([false, true, true, true, false]));
    assert_eq!((&p["bos_token_id"], &p["eos_token_ids"]), (&serde_json::json!(fx::BOS), &serde_json::json!(fx::EOS)));
    let prov: Value = serde_json::from_slice(s.metadata(MetaKind::Provenance).unwrap()).unwrap();
    let notes = prov["notes"].to_string();
    assert!(notes.contains(&format!("the vision encoder and its projection, left out: {} tensors", fx::VISION_TENSORS)), "{notes}");
    assert!(notes.contains("1 + w") && notes.contains("divided by their RMS"), "{notes}");
}

/// The tokenizer is the checkpoint's `tokenizer.json`: stored as it is, and as the table the runtime
/// reads, which encodes as the file does (`tests/tokenizer_json.rs` compares that with the reference).
#[test]
fn the_checkpoint_converts_with_its_tokenizer_json() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, r) = fx::build_artifact(dir.path(), SEED, Variant::default()).unwrap();
    assert!(!ck.join("tekken.json").exists());
    let s = MemStore::open(&r.output).unwrap();
    assert_eq!(s.metadata(MetaKind::TokenizerJson).unwrap(), std::fs::read(ck.join("tokenizer.json")).unwrap());
    let t = Tekken::from_store(&s).unwrap();
    assert_eq!((t.vocab_size() as usize, t.toktab().layout), (VOCAB, IdLayout::RegularFirst));
    assert_eq!(t.toktab(), &tokenizer_json::read(fx::TOKENIZER_JSON.as_bytes()).unwrap());
    assert_eq!(["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>"].map(|n| t.special(n).unwrap()), [fx::BOS, fx::EOS[0], fx::EOS[1]]);
}

/// Another model's tokenizer would give every text other ids, and an end of turn that never comes.
#[test]
fn a_tokenizer_that_is_not_the_models_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Variant::default()).unwrap();
    let refused = |file: &str, bytes: &[u8]| {
        let old = std::fs::read(ck.join(file)).unwrap();
        std::fs::write(ck.join(file), bytes).unwrap();
        let e = dry_run(&options(&ck, dir.path(), "x.splug")).map(|_| panic!("planned")).unwrap_err();
        std::fs::write(ck.join(file), old).unwrap();
        assert!(matches!(e, FormatError::Inventory(_)));
        e.to_string()
    };
    // A token more than the model has rows for; one less is a row without a token.
    let mut file: Value = serde_json::from_str(fx::TOKENIZER_JSON).unwrap();
    file["added_tokens"][15]["id"] = 512.into();
    let m = refused("tokenizer.json", file.to_string().as_bytes());
    assert!(m.contains("tokenizer.json is not this model's tokenizer") && m.contains("ids up to 512, and the model's vocab_size is 512"), "{m}");
    file["added_tokens"].as_array_mut().unwrap().pop();
    std::fs::write(ck.join("tokenizer.json"), file.to_string()).unwrap();
    dry_run(&options(&ck, dir.path(), "x.splug")).unwrap();
    std::fs::write(ck.join("tokenizer.json"), fx::TOKENIZER_JSON).unwrap();
    // First and last tokens that are pieces of text there: a configuration for a Tekken vocabulary.
    let config: Value = serde_json::from_slice(&std::fs::read(ck.join("config.json")).unwrap()).unwrap();
    let mut c = config.clone();
    c["text_config"]["bos_token_id"] = 1.into();
    let m = refused("config.json", c.to_string().as_bytes());
    assert!(m.contains("the model's bos_token_id 1 is not a control token of it"), "{m}");
    let m = refused("generation_config.json", br#"{"eos_token_id": [497, 2]}"#);
    assert!(m.contains("the model's eos_token_ids 2 is not a control token of it"), "{m}");
    // The same vocabulary's `special: false` tokens are text too.
    let mut file: Value = serde_json::from_str(fx::TOKENIZER_JSON).unwrap();
    file["added_tokens"][3]["special"] = false.into();
    let m = refused("tokenizer.json", file.to_string().as_bytes());
    assert!(m.contains("eos_token_ids 499"), "{m}");
    // A setting the runtime does not implement, by the reader's own message.
    let mut file: Value = serde_json::from_str(fx::TOKENIZER_JSON).unwrap();
    file["normalizer"] = serde_json::json!({"type": "NFC"});
    let m = refused("tokenizer.json", file.to_string().as_bytes());
    assert!(m.contains("a normalizer, NFC"), "{m}");
    // The Tekken file is not a stand-in.
    std::fs::rename(ck.join("tokenizer.json"), ck.join("tekken.json")).unwrap();
    let m = convert(&options(&ck, dir.path(), "x.splug")).unwrap_err().to_string();
    assert!(m.contains("a Muse-Glimmer checkpoint converts with its tokenizer.json") && m.contains("No such file"), "{m}");
}

/// The per-layer lists may be left to their defaults, and a text-only checkpoint is the same model.
#[test]
fn one_model_one_payload() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, a) = fx::build_artifact(dir.path(), SEED, Variant::default()).unwrap();
    let (implied, b) = fx::build_artifact(dir.path(), SEED, Variant { implied_layers: true, ..Variant::default() }).unwrap();
    assert_eq!(a.payload_blake3, b.payload_blake3);
    let params = |r: &sparkplug_format::ConvertReport| MemStore::open(&r.output).unwrap().metadata(MetaKind::Params).unwrap().to_vec();
    assert_eq!(params(&a), params(&b));
    verify(&a.output, Some(&against(&implied))).unwrap();

    rewrite(&implied, |t| t.retain(|(n, ..)| !n.contains(".vision_")));
    let text = convert(&options(&implied, dir.path(), "text.splug")).unwrap();
    assert_eq!(text.payload_blake3, a.payload_blake3);
    assert!(dry_run(&options(&implied, dir.path(), "x.splug")).unwrap().left_out.is_none());

    let plan = dry_run(&options(&ck, dir.path(), "x.splug")).unwrap();
    let left = plan.left_out.clone().unwrap();
    assert_eq!((left.tensors, left.prefixes.as_slice()), (fx::VISION_TENSORS, &muse::VISION[..]));
    assert!(plan.render().contains("the vision encoder and its projection, left out: 25 tensors"), "{}", plan.render());
    assert_eq!(plan.to_json()["left_out"]["tensors"], fx::VISION_TENSORS);
}

/// A tensor nobody reads is a part of the model the artifact would lack.
#[test]
fn tensors_the_converter_does_not_know_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let refused = |name: &str, edit: &dyn Fn(&mut Vec<Entry>)| {
        let ck = fx::write_checkpoint(&dir.path().join(name), SEED, Variant::default()).unwrap();
        rewrite(&ck, edit);
        convert(&options(&ck, dir.path(), "x.splug")).map(|_| panic!("{name}: converted")).unwrap_err().to_string()
    };
    let extra = |n: &str| (n.to_string(), vec![D as u64], vec![0u8; 2 * D]);
    let m = refused("extra", &|t| t.push(extra("model.language_model.layers.1.self_attn.q_norm.weight")));
    assert!(m.contains("does not read: model.language_model.layers.1.self_attn.q_norm.weight;"), "{m}");
    let m = refused("many", &|t| t.extend((0..6).map(|i| extra(&format!("mtp.{i}.weight")))));
    assert!(m.contains("mtp.0.weight, mtp.1.weight, mtp.2.weight, mtp.3.weight and 2 more"), "{m}");
    let m = refused("missing", &|t| t.retain(|(n, ..)| !n.ends_with("layers.3.self_attn.gate_proj.weight")));
    assert!(m.contains("no tensor model.language_model.layers.3.self_attn.gate_proj.weight"), "{m}");
}

/// The same for every dense checkpoint, with the one tensor old ones store and nobody needs.
#[test]
fn llama_checkpoints_are_accounted_for_too() {
    use sparkplug_format::fixture::dense as llama;
    let dir = tempfile::tempdir().unwrap();
    let ck = llama::write_checkpoint(dir.path(), SEED, llama::Variant::HF).unwrap();
    let want = convert(&options(&ck, dir.path(), "plain.splug")).unwrap();
    rewrite(&ck, |t| t.push(("model.layers.0.self_attn.rotary_emb.inv_freq".into(), vec![8], vec![0; 16])));
    assert_eq!(convert(&options(&ck, dir.path(), "table.splug")).unwrap().payload_blake3, want.payload_blake3);
    rewrite(&ck, |t| t.push(("model.layers.0.self_attn.q_proj.bias".into(), vec![64], vec![0; 128])));
    let m = convert(&options(&ck, dir.path(), "bias.splug")).unwrap_err().to_string();
    assert!(m.contains("model.layers.0.self_attn.q_proj.bias"), "{m}");
}

/// Verification against the checkpoint finds another configuration and another weight, in the
/// tensors that are not copies of their source too.
#[test]
fn verification_reads_the_source_again() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, r) = fx::build_artifact(dir.path(), SEED, Variant::default()).unwrap();
    let wider = fx::write_checkpoint(dir.path(), SEED, Variant { window: 16, ..Variant::default() }).unwrap();
    let m = verify(&r.output, Some(&against(&wider))).unwrap_err().to_string();
    assert!(m.contains("META_PARAMS is not what this checkpoint converts to: block"), "{m}");
    for (name, tensor) in [
        ("model.language_model.layers.2.post_attention_layernorm.weight", "blk.2.attn_norm"),
        ("model.language_model.embed_tokens.weight", "embed.tok"),
        ("model.language_model.layers.4.self_attn.gate_proj.weight", "blk.4.attn.qkv"),
    ] {
        let other = fx::write_checkpoint(&dir.path().join(tensor), SEED, Variant::default()).unwrap();
        rewrite(&other, |t| t.iter_mut().find(|(n, ..)| n == name).unwrap().2.chunks_mut(2).for_each(|x| x[1] ^= 0x80));
        let m = verify(&r.output, Some(&against(&other))).unwrap_err().to_string();
        assert!(m.contains(tensor), "{name}: {m}");
    }
    verify(&r.output, Some(&against(&ck))).unwrap();
    verify(&r.output, None).unwrap();
}

/// The released Muse-Glimmer-1.5-30B: what the artifact will weigh, from its `config.json` alone.
#[test]
fn the_released_model_has_a_plan() {
    let layers = 0..52;
    let config = serde_json::json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 202048, "max_position_embeddings": 1048576, "sliding_window": 2048,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "eos_token_id": 200001,
            "layer_types": layers.map(|i| if i % 4 == 3 { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
        }
    });
    let params = muse::canonical_from_config(&serde_json::to_vec(&config).unwrap(), None).unwrap();
    let dims = Dims::from_params(&params).unwrap();
    let list = tensors(&dims, RecipeId::INT4, None, None).unwrap();
    let plan = Plan::layout(dims, RecipeId::INT4, list, [params.len() as u64, 30 << 20, 4 << 20]);
    let bytes = |f: &dyn Fn(&str) -> bool| plan.tensors.iter().filter(|t| f(&t.name)).map(|t| t.bytes).sum::<u64>();
    // INT4-g32 is 4.625 bits per weight: 4 of code, 0.5 of scale, 0.125 of zero point.
    let int4 = |n: u64, k: u64| n * k * 37 / 64;
    let (d, h) = (6656u64, 19968u64);
    assert_eq!(bytes(&|n| n.starts_with("blk.0.")), int4(8704, d) + int4(d, 4096) + 3 * int4(h, d) + 2 * 2 * d * 2);
    assert_eq!(bytes(&|n| n == "embed.tok"), 202048 * d * 2);
    assert_eq!(bytes(&|n| n == "head.lm"), int4(202048, d));
    // What a token reads: every block and the head (the Q2 screen is 2.5 bits per weight on top).
    let read = bytes(&|n| n.starts_with("blk.") || n == "head.lm" || n == "final.norm");
    assert_eq!((plan.tensors.len(), plan.tensor_bytes(), read), (52 * 7 + 6, 18_437_965_824, 15_328_042_496));
}

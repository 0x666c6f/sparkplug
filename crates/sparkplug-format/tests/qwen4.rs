//! Qwen4 MoE checkpoints: the released files read as they are, every tensor is accounted for in both
//! forms, and what is read is in the order a program wants. And the artifact made of the FP8 form:
//! where every tensor went, and what is refused. (That the numbers make the model is
//! `sparkplug-models`' test, which runs it.)
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::backend::{Backend, Buf, BufSlice, Dev, DeviceCaps, GraphId, KernelCall, MemClass, SpkDeviceInfo};
use sparkplug_core::error::BackendError;
use sparkplug_core::layouts::{fp8_expert_decode, int4_decode, int4_stride, ExpertGeom};
use sparkplug_core::numerics::{bf16_slice_to_f32, e4m3_to_f32, f32_slice, round_bf16};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, TensorDesc, TensorFormat, TensorRole, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_format::convert::inspect::inspect_json;
use sparkplug_format::convert::inventory::tensors;
use sparkplug_format::convert::qwen4::{check, inventory, Config, Form, Mixer, Part, Source, Wanted};
use sparkplug_format::convert::safetensors::{self, Checkpoint};
use sparkplug_format::convert::{default_recipe, Dims, Plan, SecKey, Src};
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{self, qwen4 as fx};
use sparkplug_format::formats::int4::quantize;
use sparkplug_format::reader::{MlockPolicy, OpenOptions};
use sparkplug_format::{convert, dry_run, verify, Artifact, ConvertOptions, MmapStore, ResidencyPolicy, VerifySources};

const SEED: u64 = 7;
/// The release as it is, and with its linears in INT4.
const RECIPES: [RecipeId; 2] = [RecipeId::FP8, RecipeId::INT4_FP8];
const BF16: &str = "Qwen/Qwen4-35B-A3B";
const FP8: &str = "Qwen/Qwen4-35B-A3B-FP8";

/// The released repositories' configuration files and tensor tables (`data/qwen4_35b_a3b.py`).
fn released(repo: &str) -> Value {
    let all: Value = serde_json::from_str(include_str!("data/qwen4_35b_a3b.json")).unwrap();
    all[repo].clone()
}

fn read(config: &Value, generation: &Value) -> Result<Config, String> {
    let bytes = |v: &Value| serde_json::to_vec(v).unwrap();
    Config::read(&bytes(config), Some(&bytes(generation))).map_err(|e| e.to_string())
}

/// The released configuration with edits to `text_config`; `None` removes a key.
fn edited(edits: &[(&str, Option<Value>)]) -> Result<Config, String> {
    let r = released(BF16);
    let mut c = r["config"].clone();
    for (path, to) in edits {
        let (object, key) = match path.split_once('.') {
            Some((o, k)) => (&mut c["text_config"][o], k),
            None => (&mut c["text_config"], *path),
        };
        let object = object.as_object_mut().unwrap();
        match to {
            Some(v) => object.insert(key.into(), v.clone()),
            None => object.remove(key),
        };
    }
    read(&c, &r["generation_config"])
}

/// Tensors grouped as the data file groups them.
fn grouped(list: &[Wanted]) -> Vec<Value> {
    // By name, type and shape: how many, and in which blocks.
    let mut groups = BTreeMap::<_, (u64, Vec<u64>)>::new();
    for t in list {
        let (mut name, mut digits) = (String::new(), String::new());
        for c in t.name.chars().chain(['.']) {
            match c {
                '0'..='9' => digits.push(c),
                '.' if !digits.is_empty() => {
                    name.push_str("*.");
                    digits.clear();
                }
                c => {
                    name.push_str(&std::mem::take(&mut digits));
                    name.push(c);
                }
            }
        }
        name.pop();
        let g = groups.entry((name, t.dtype, t.shape.clone())).or_default();
        g.0 += 1;
        if let Some(rest) = t.name.strip_prefix("model.language_model.layers.") {
            let block = rest.split('.').next().unwrap().parse().unwrap();
            if g.1.last() != Some(&block) {
                g.1.push(block);
            }
        }
    }
    let ranges = |blocks: &[u64]| {
        let runs = blocks.chunk_by(|a, b| a + 1 == *b).map(|r| if r.len() == 1 { r[0].to_string() } else { format!("{}-{}", r[0], r[r.len() - 1]) });
        runs.collect::<Vec<_>>().join(",")
    };
    groups.into_iter().map(|((name, dtype, shape), (n, blocks))| json!([name, dtype, shape, n, ranges(&blocks)])).collect()
}

/// Both released checkpoints, tensor for tensor: names, types, shapes and which blocks have them.
#[test]
fn the_released_checkpoints_are_the_inventory() {
    for (repo, form) in [(BF16, Form::Bf16), (FP8, Form::Fp8)] {
        let r = released(repo);
        let list = inventory(&read(&r["config"], &r["generation_config"]).unwrap(), form);
        assert_eq!(list.len() as u64 + r["vision"]["tensors"].as_u64().unwrap(), if form == Form::Bf16 { 1466 } else { 64_361 });
        let (got, want) = (grouped(&list), r["tensors"].as_array().unwrap());
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g, w);
        }
        assert_eq!(got.len(), want.len());
    }
}

#[test]
fn the_released_parameters() {
    let r = released(BF16);
    let c = read(&r["config"], &r["generation_config"]).unwrap();
    // Three of every four blocks are recurrent; `ple_layer_ids` [2] is the second block.
    assert_eq!(c.mixers.iter().filter(|m| **m == Mixer::DeltaNet).count(), 30);
    assert_eq!(c.mixers[..4], [Mixer::DeltaNet, Mixer::DeltaNet, Mixer::DeltaNet, Mixer::SparseAttention]);
    let n = c.ngram.as_ref().unwrap();
    assert_eq!((n.block, n.heads(), n.head_dim(), n.table_rows, n.parts), (1, 16, 128, 160_003_584, 128));
    // A turn ends on <|im_end|>, a text on <|endoftext|>: n-grams reach across the first only.
    assert_eq!((c.eos.as_slice(), n.eos), (&[248_046, 248_044][..], 248_044));
    assert_eq!((c.attention.rotary_dim, c.attention.index_budget / c.attention.index_group), (64, 512));
    let p = c.to_canonical();
    assert_eq!(p["sparse_attention"]["index"], json!({"heads": 4, "dim": 128, "group": 4, "budget": 2048}));
    assert_eq!(p["delta_net"], json!({"key_heads": 16, "value_heads": 32, "key_dim": 128, "value_dim": 128, "conv": 4, "gate": "sigmoid"}));
    assert_eq!(p["ngram"]["multipliers"], json!([23_703_573_157_769u64, 20_109_073_645_365u64, 8_052_911_324_071u64]));
    // How the weights are stored is no part of the model.
    let q = released(FP8);
    assert_eq!(read(&q["config"], &q["generation_config"]).unwrap(), c);
}

/// The memory and the bandwidth ADR-014 §4 budgets with, from the inventory of the released files.
#[test]
fn what_the_released_model_weighs() {
    let r = released(BF16);
    let c = read(&r["config"], &r["generation_config"]).unwrap();
    let by_part = |form: Form| {
        let mut m: BTreeMap<Part, (u64, u64)> = BTreeMap::new();
        for t in inventory(&c, form).iter().filter(|t| t.dtype != "I64") {
            let e = m.entry(t.part).or_default();
            // A scale is not a parameter.
            e.0 += if t.name.contains("weight_scale") { 0 } else { t.elems() };
            e.1 += t.bytes();
        }
        m
    };
    let (bf16, fp8) = (by_part(Form::Bf16), by_part(Form::Fp8));
    for (part, (params, bytes)) in &bf16 {
        eprintln!("{part:?}: {params} parameters, {bytes} B in BF16, {} B in the FP8 release", fp8[part].1);
        assert_eq!(*params, fp8[part].0, "{part:?}");
    }
    let params = |parts: &[Part]| parts.iter().map(|p| bf16[p].0).sum::<u64>();
    let text = [Part::Embedding, Part::Head, Part::Residual, Part::DeltaNet, Part::SparseAttention, Part::Router, Part::Experts, Part::Ngram];
    assert_eq!((params(&text), params(&[Part::NgramTable]), params(&[Part::Draft])), (35_037_607_040, 20_480_458_752, 858_624_768));
    assert_eq!(fp8[&Part::NgramTable].1, 20_480_458_754);
    let total = |m: &BTreeMap<Part, (u64, u64)>| m.values().map(|v| v.1).sum::<u64>();
    assert_eq!((total(&bf16), total(&fp8)), (112_753_381_120, 59_263_422_210));
}

/// What a decoded token reads of the target's weights: the experts it routes to, and everything else
/// but the embeddings and the n-gram table whole.
#[test]
fn what_a_token_of_the_released_model_reads() {
    let r = released(FP8);
    let c = read(&r["config"], &r["generation_config"]).unwrap();
    // The projections as INT4G32_T16; tiles of 16 rows are filled up.
    let int4 = |t: &Wanted| match t.shape[..] {
        [n, k] if !["in_proj_a.weight", "in_proj_b.weight", "mlp.gate.weight", "shared_expert_gate.weight"].iter().any(|s| t.name.ends_with(s)) => {
            n.div_ceil(16) * int4_stride(k)
        }
        _ => t.bytes(),
    };
    let list = inventory(&c, Form::Fp8);
    let sum = |parts: &[Part], bytes: &dyn Fn(&Wanted) -> u64| list.iter().filter(|t| parts.contains(&t.part) && t.dtype != "I64").map(bytes).sum::<u64>();
    let whole = [Part::Head, Part::Residual, Part::DeltaNet, Part::SparseAttention, Part::Router, Part::Ngram];
    let experts = |bytes: &dyn Fn(&Wanted) -> u64| sum(&[Part::Experts], bytes) * c.moe.top_k / c.moe.experts;
    let int4_experts = |t: &Wanted| if t.dtype == "F32" { 0 } else { int4(t) };
    assert_eq!((sum(&whole, &Wanted::bytes), sum(&whole, &int4)), (4_633_585_920, 1_384_564_992));
    assert_eq!((experts(&Wanted::bytes), experts(&int4_experts)), (1_006_878_720, 581_959_680));
    let by_part: Vec<u64> = whole.iter().map(|p| sum(&[*p], &int4)).collect();
    assert_eq!(by_part, [294_010_880, 206_454_784, 591_801_600, 165_207_040, 114_851_840, 12_238_848]);
}

/// A key that is missing means what it means to the reference class.
#[test]
fn defaults_are_the_reference_classes() {
    let want = edited(&[]).unwrap();
    let gone = ["rms_norm_eps", "layer_types", "full_attention_interval", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram"];
    let gone: Vec<_> = gone.into_iter().chain(["linear_conv_kernel_dim", "partial_rotary_factor", "tie_word_embeddings"]).map(|k| (k, None)).collect();
    assert_eq!(edited(&gone).unwrap(), want);
    assert_eq!(edited(&[("output_gate_type", None)]).unwrap().delta_net.gate, "silu");
    let plain = edited(&[("ple_layer_ids", Some(json!([]))), ("mtp", None), ("mtp_num_hidden_layers", Some(json!(0)))]).unwrap();
    assert!(plain.ngram.is_none() && !plain.draft && plain.to_canonical()["ngram"].is_null());
}

/// What would make another model of the same tensors is refused by name.
#[test]
fn parameters_that_are_not_implemented_are_refused() {
    let kinds = |n: usize, last: &str| Some(json!((0..n).map(|i| if i + 1 == n { last } else { "linear_attention" }).collect::<Vec<_>>()));
    for (key, value, why) in [
        ("hidden_act", Some(json!("gelu")), "hidden_act \"gelu\""),
        ("attention_bias", Some(json!(true)), "projection biases"),
        ("tie_word_embeddings", Some(json!(true)), "a tied head"),
        ("norm_topk_prob", Some(json!(false)), "not renormalised"),
        ("layer_types", kinds(40, "sliding_attention"), "layer type \"sliding_attention\""),
        ("layer_types", kinds(39, "full_attention"), "39 entries for 40 layers"),
        ("hc_count", Some(json!(1)), "at least two streams"),
        ("output_gate_type", Some(json!("tanh")), "output_gate_type \"tanh\""),
        ("linear_num_value_heads", Some(json!(24)), "24 value heads over 16 key heads"),
        ("num_experts_per_tok", Some(json!(300)), "300 of 256 experts"),
        ("indexer_kv_heads", Some(json!(2)), "one index key"),
        ("indexer_budget", Some(json!(2046)), "2046 tokens in groups of 4"),
        ("indexer_head_dim", Some(json!(32)), "64 rotated elements in an index head of 32"),
        ("indexer_n_heads", None, "missing integer indexer_n_heads"),
        ("partial_rotary_factor", Some(json!(0.5)), "which one holds?"),
        ("rope_parameters", None, "no `rope_parameters`"),
        ("rope_parameters.rope_type", Some(json!("yarn")), "rope_type \"yarn\""),
        ("rope_parameters.factor", Some(json!(4.0)), "`factor` is not known"),
        ("ple_layer_ids", Some(json!([4])), "holds 4, which is not a linear_attention layer"),
        ("ple_layer_ids", Some(json!([0])), "counted from 1"),
        ("ple_layer_ids", Some(json!([2, 3])), "2 n-gram layers"),
        ("ple_embed_dim", Some(json!(2050)), "2050 n-gram values over 16 heads"),
        ("split_ngram_parts", Some(json!(127)), "in 127 parts"),
        ("seed", Some(Value::Null), "missing integer seed"),
        ("eos_token_id", Some(Value::Null), "n-grams do not reach across"),
        ("eos_token_id", Some(json!([])), "n-grams do not reach across"),
        ("mtp.layer_types", Some(json!(["linear_attention"])), "a draft layer of type"),
        ("mtp.rope_theta", Some(json!(1_000_000)), "rope_theta 1000000"),
        ("mtp.mtp_use_hidden_state_from_layer", Some(json!(30)), "`mtp_use_hidden_state_from_layer` is not known"),
        ("mtp_num_hidden_layers", Some(json!(2)), "draft layers"),
        ("mtp_use_dedicated_embeddings", Some(json!(true)), "embeddings of its own"),
        ("attention_multiplier", Some(json!(2.0)), "`attention_multiplier` is not known"),
    ] {
        let m = edited(&[(key, value)]).map(|_| panic!("{key}: accepted")).unwrap_err();
        assert!(m.contains(why), "{key}: {m}");
    }
}

type Entry = (String, String, Vec<u64>, Vec<u8>);

/// The fixture's checkpoint with its tensors as `edit` leaves them.
fn rewritten(dir: &Path, form: Form, edit: impl Fn(&mut Vec<Entry>)) -> PathBuf {
    let ck = fx::write_checkpoint(dir, SEED, form).unwrap();
    let src = Checkpoint::open(&ck).unwrap();
    let mut list: Vec<Entry> = src.tensors.iter().map(|(n, e)| (n.clone(), e.dtype.clone(), e.shape.clone(), src.read(n).unwrap())).collect();
    edit(&mut list);
    src.shards.iter().for_each(|s| std::fs::remove_file(&s.path).unwrap());
    let list: Vec<_> = list.iter().map(|(n, d, s, b)| (n.clone(), d.as_str(), s.clone(), b.clone())).collect();
    std::fs::write(ck.join("model.safetensors"), safetensors::encode(&list)).unwrap();
    ck
}

#[test]
fn every_tensor_is_read_left_out_or_refused() {
    let dir = tempfile::tempdir().unwrap();
    let refused = |name: &str, form: Form, edit: &dyn Fn(&mut Vec<Entry>)| {
        let ck = rewritten(&dir.path().join(name), form, edit);
        Source::open(&ck).map(|_| panic!("{name}: accepted")).unwrap_err().to_string()
    };
    let m = refused("extra", Form::Bf16, &|t| t.push(("model.language_model.layers.0.input_layernorm.weight".into(), "BF16".into(), vec![1], vec![0; 2])));
    assert!(m.contains("does not read: model.language_model.layers.0.input_layernorm.weight;"), "{m}");
    let m = refused("missing", Form::Bf16, &|t| t.retain(|t| t.0 != "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"));
    assert!(m.contains("no tensor mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"), "{m}");
    let m = refused("scale", Form::Fp8, &|t| t.retain(|t| t.0 != "model.language_model.layers.3.mlp.experts.5.up_proj.weight_scale_inv"));
    assert!(m.contains("no tensor model.language_model.layers.3.mlp.experts.5.up_proj.weight_scale_inv"), "{m}");
    // A table hashed otherwise has every row, each for another n-gram.
    let m = refused("hash", Form::Bf16, &|t| t.iter_mut().find(|t| t.0.ends_with("layer_multipliers")).unwrap().3[8] ^= 2);
    assert!(m.contains("layer_multipliers holds") && m.contains("made with another hash"), "{m}");

    let text_only = rewritten(&dir.path().join("text"), Form::Fp8, |t| t.retain(|t| !t.0.starts_with("model.visual.")));
    assert!(Source::open(&text_only).unwrap().left_out.is_none());
    let whole = Source::open(&fx::write_checkpoint(dir.path(), SEED, Form::Bf16).unwrap()).unwrap();
    assert_eq!((whole.form, whole.left_out.unwrap().tensors), (Form::Bf16, fx::VISION_TENSORS));
}

/// The declared form is the one the tensors have to be in.
#[test]
fn the_form_is_declared() {
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Form::Bf16).unwrap();
    let with = |quantization: Value| {
        let mut c = fx::config_json(Form::Bf16);
        c["quantization_config"] = quantization;
        std::fs::write(ck.join("config.json"), c.to_string()).unwrap();
        check(&Checkpoint::open(&ck).unwrap()).map(|_| panic!("accepted")).unwrap_err().to_string()
    };
    let m = with(fx::config_json(Form::Fp8)["quantization_config"].clone());
    assert!(m.contains("no tensor model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"), "{m}");
    let m = with(json!({"quant_method": "fp8", "weight_block_size": [64, 64]}));
    assert!(m.contains("a scale per 128 × 128"), "{m}");
    let m = with(json!({"quant_method": "awq", "bits": 4}));
    assert!(m.contains("`bits` is not known"), "{m}");
}

#[test]
fn parameters_come_in_the_order_a_program_wants() {
    let dir = tempfile::tempdir().unwrap();
    let (plain, quantized) = (fx::write_checkpoint(dir.path(), SEED, Form::Bf16).unwrap(), fx::write_checkpoint(dir.path(), SEED, Form::Fp8).unwrap());
    let (s, q) = (Source::open(&plain).unwrap(), Source::open(&quantized).unwrap());
    let ck = Checkpoint::open(&plain).unwrap();
    let raw = |n: &str| ck.read_f32(&format!("model.language_model.layers.{n}")).unwrap();
    let rows = |w: &[f32], from: usize, n: usize| w[from * fx::D..(from + n) * fx::D].to_vec();

    // `q_proj` has the rows of a head's query and then those of its gate: here the gates come last.
    let (hd, w) = (fx::HEAD_DIM, raw("2.self_attn.q_proj.weight"));
    let input = s.read("blocks.2.sparse_attention.input").unwrap();
    let (heads, kv) = (fx::Q_HEADS * hd, 2 * fx::KV_HEADS * hd);
    for h in 0..fx::Q_HEADS {
        assert_eq!(rows(&input, h * hd, hd), rows(&w, 2 * h * hd, hd), "the query of head {h}");
        assert_eq!(rows(&input, heads + kv + h * hd, hd), rows(&w, (2 * h + 1) * hd, hd), "the gate of head {h}");
    }
    assert_eq!(rows(&input, heads, kv / 2), raw("2.self_attn.k_proj.weight"));
    assert_eq!(rows(&input, heads + kv / 2, kv / 2), raw("2.self_attn.v_proj.weight"));
    // Norms are factors, but for the one that is stored as such.
    let factors: Vec<f32> = raw("0.attn_hyper_connection.hc_norm.weight").iter().map(|w| 1.0 + w).collect();
    assert_eq!(s.read("blocks.0.mixer_residual.norm").unwrap(), factors);
    assert_eq!(s.read("blocks.0.delta_net.norm").unwrap(), raw("0.linear_attn.norm.weight"));
    let mix = s.read("blocks.0.ffn_residual.mix_in").unwrap();
    assert_eq!(mix[fx::RANK * fx::BRANCHES * fx::D..], raw("0.mlp_hyper_connection.block_inject_weight.weight"));

    // An expert, whole in one form and in pieces in the other: codes times the scale of their block.
    let fp8 = Checkpoint::open(&quantized).unwrap();
    let up = "model.language_model.layers.4.mlp.experts.6.up_proj.weight";
    let (codes, scales) = (fp8.read(up).unwrap(), f32_slice(&fp8.read(&format!("{up}_scale_inv")).unwrap()));
    assert_eq!((fp8.entry(up).unwrap().shape.as_slice(), scales.len()), (&[fx::HIDDEN as u64, fx::D as u64][..], 4));
    let expert = q.read("blocks.4.moe.experts.6.in").unwrap();
    for (row, col) in [(0, 0), (127, 127), (127, 128), (128, 127), (128, 128), (143, 191)] {
        let want = e4m3_to_f32(codes[row * fx::D + col]) * scales[row / 128 * 2 + col / 128];
        assert_eq!(expert[(fx::HIDDEN + row) * fx::D + col], want, "row {row}, column {col}");
    }
    assert_eq!(expert, s.read("blocks.4.moe.experts.6.in").unwrap());
    assert_eq!(q.read("draft.blocks.0.moe.experts.7.out").unwrap(), s.read("draft.blocks.0.moe.experts.7.out").unwrap());

    // Rows of the table, across the tensors it is split into.
    let table = |i: usize| bf16_slice_to_f32(&ck.read(&format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight")).unwrap());
    let want = [&table(0)[..16], &table(0)[223 * 16..], &table(1)[..16], &table(3)[223 * 16..]].concat();
    assert_eq!(s.ngram_rows(&[0, 223, 224, 895]).unwrap(), want);
    assert_eq!(q.ngram_rows(&[0, 223, 224, 895]).unwrap(), want);
    assert!(s.ngram_rows(&[896]).unwrap_err().to_string().contains("n-gram row 896 of 896"));

    for unknown in
        ["blocks.0.delta_net", "blocks.0.moe.experts.x.in", "blocks.0.delta_net.inputs", "draft.embed", "mtp.fc_hidden.weight", "blocks.7.moe.router"]
    {
        assert!(s.read(unknown).is_err(), "{unknown}");
    }
}

fn options(checkpoint: &Path, output: &Path, recipe: RecipeId) -> ConvertOptions {
    let mut o = ConvertOptions::new(checkpoint, output);
    (o.recipe, o.reproducible, o.threads) = (recipe, true, Some(2));
    o
}

/// The FP8 form becomes an artifact, every tensor of which `verify` derives again from the checkpoint.
/// By default no weight becomes another one: the recipe `fp8` quantizes nothing.
#[test]
fn the_fp8_release_becomes_an_artifact() {
    for recipe in RECIPES {
        let dir = tempfile::tempdir().unwrap();
        let (ck, r) = fx::build_artifact(dir.path(), SEED, recipe).unwrap();
        assert_eq!(default_recipe(&ck).unwrap(), RecipeId::FP8);
        let v = r.verify.unwrap();
        assert_eq!((v.tensors, v.sampled_tensors), (r.tensors, r.tensors));
        let (art, _) = Artifact::open(&r.output).unwrap();
        assert_eq!((art.arch(), art.recipe()), (ArchId::TINY_QWEN4, recipe));
        let sections: Vec<_> = art.sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).map(|s| (s.kind().unwrap().name(), s.index)).collect();
        let experts = (0..fx::LAYERS as u32).map(|b| ("EXPERTS", b));
        assert_eq!(sections, [("TRUNK", 0), ("HEAD", 0), ("MTP", 0), ("EMBED", 0)].into_iter().chain(experts).chain([("NGRAM", 0)]).collect::<Vec<_>>());
        let provenance = inspect_json(&r.output).unwrap()["provenance"].clone();
        let notes: Vec<&str> = provenance["notes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap()).collect();
        // What is copied is copied exactly: the experts, the table, and all that was BF16 and stays so.
        let lossy = |t: &TensorDesc| t.flags & 1 == 0;
        let formats: BTreeSet<&str> = art.tensors.iter().map(|t| t.format().unwrap().name()).collect();
        if recipe == RecipeId::FP8 {
            assert_eq!(formats, ["FP8B128", "RAW_BF16", "RAW_E4M3", "RAW_F32"].into());
            assert_eq!((r.lossless_tensors, art.tensors.iter().any(lossy)), (r.tensors, false));
            assert_eq!(provenance["quantization"], json!({}));
            assert!(notes.iter().any(|n| n.contains("nothing was quantized")), "{notes:?}");
        } else {
            let exact = ["embed.tok", "blk.0.gdp.decay_beta", "blk.1.gdp.conv1d", "blk.3.gdp.decay", "blk.0.gdp.o_norm", "blk.2.moe.gate", "blk.4.moe.experts"];
            for name in exact.into_iter().chain(["mtp.moe.experts", "blk.1.ngram.conv", "blk.1.ngram.table", "rope.inv_freq"]) {
                assert!(!lossy(art.by_name(name).unwrap()), "{name}");
            }
            assert!(art.tensors.iter().filter(|t| t.format() == Some(TensorFormat::Int4G32T16)).all(lossy));
        }
        // The vision tower is what it does without, and the artifact says so.
        assert!(notes.iter().any(|n| n.starts_with("the vision tower, left out: 21 tensors")), "{notes:?}");
        // The same checkpoint gives the same file.
        let again = dir.path().join("again.splug");
        convert(&options(&ck, &again, recipe)).unwrap();
        assert!(std::fs::read(&again).unwrap() == std::fs::read(&r.output).unwrap());
    }
}

/// Every tensor of the text checkpoint is a source of one tensor of the artifact, or a constant that
/// the parameters hold.
#[test]
fn every_tensor_of_the_checkpoint_has_a_place() {
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Form::Fp8).unwrap();
    let s = Source::open(&ck).unwrap();
    for recipe in RECIPES {
        let plan = dry_run(&options(&ck, &dir.path().join("x.splug"), recipe)).unwrap();
        let mut placed = BTreeMap::new();
        for t in &plan.tensors {
            let sources = match &t.src {
                Src::Raw(names) | Src::Int4(names) => names.clone(),
                Src::Qwen4(stored) => stored.parts.iter().flat_map(|p| s.tensors_of(p).unwrap()).collect(),
                Src::Fp8(prefix) => {
                    let of =
                        |e: usize| ["gate", "up", "down"].map(|p| [format!("{prefix}.{e}.{p}_proj.weight"), format!("{prefix}.{e}.{p}_proj.weight_scale_inv")]);
                    (0..fx::EXPERTS).flat_map(of).flatten().collect()
                }
                Src::RopeInvFreq | Src::Q2Codes | Src::Q2Params => vec![],
                other => panic!("{}: {other:?}", t.name),
            };
            for name in sources {
                assert_eq!(placed.insert(name.clone(), &t.name), None, "{name} has two places");
            }
        }
        let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        let want: Vec<String> = inventory(&s.config, Form::Fp8).into_iter().filter(|t| t.dtype != "I64" && t.name != table).map(|t| t.name).collect();
        assert_eq!(placed.len(), want.len());
        want.iter().for_each(|n| assert!(placed.contains_key(n), "{n} has no place"));
        // The scale of the table's codes is in its descriptor.
        let aux = plan.tensors.iter().find(|t| t.name == "blk.1.ngram.table").unwrap().aux;
        assert_eq!(f32::from_bits(aux as u32), Checkpoint::open(&ck).unwrap().read_f32(table).unwrap()[0]);
    }
}

/// Where a row of the checkpoint went, tensor by tensor, by the rules of WEIGHT_FORMAT.md §4.6 written
/// out for this fixture, in both recipes.
#[test]
fn the_rows_of_an_artifact() {
    RECIPES.into_iter().for_each(rows_of);
}

fn rows_of(recipe: RecipeId) {
    let stock = recipe == RecipeId::FP8;
    let dir = tempfile::tempdir().unwrap();
    let (path, r) = fx::build_artifact(dir.path(), SEED, recipe).unwrap();
    let (ck, store) = (Checkpoint::open(&path).unwrap(), MmapStore::open(&r.output, ResidencyPolicy::Host).unwrap());
    let raw = |n: &str| ck.read_f32(&format!("model.language_model.{n}.weight")).unwrap();
    let tensor = |role: TensorRole, layer: u16| store.tensor(role, Some(layer)).unwrap();
    let matrix = |role: TensorRole, layer: u16| {
        let t = tensor(role, layer);
        let (n, k) = (t.desc.shape[0] as usize, t.desc.shape[1] as usize);
        assert_eq!(t.desc.format(), Some(if stock { TensorFormat::RawBf16 } else { TensorFormat::Int4G32T16 }));
        (if stock { bf16_slice_to_f32(t.host) } else { int4_decode(t.host, n, k).dense() }, n, k)
    };
    // The factors of a norm, 1 + w: exact or rounded.
    let factors = |role: TensorRole, layer: u16| {
        let t = tensor(role, layer);
        assert_eq!(t.desc.format(), Some(if stock { TensorFormat::RawF32 } else { TensorFormat::RawBf16 }));
        if stock {
            f32_slice(t.host)
        } else {
            bf16_slice_to_f32(t.host)
        }
    };
    let factor = |w: f32| if stock { 1.0 + w } else { round_bf16(1.0 + w) };
    // A row of the artifact is a row of the source, or what INT4 makes of it by itself.
    let same = |what: &str, got: &[f32], source: &[f32]| {
        let filled: Vec<f32> = source.iter().copied().chain(std::iter::repeat(0.0)).take(got.len()).collect();
        let q = (!stock).then(|| quantize(&filled, 1, got.len()));
        assert!((0..got.len()).all(|c| got[c] == q.as_ref().map_or(filled[c], |q| q.value(0, c))), "{what}");
    };
    let (d, streams, rank) = (fx::D, fx::BRANCHES * fx::D, fx::RANK);

    // The gated residual. In INT4 rank 16 is stored as 32, and the four gains begin the third tile.
    let (whole, rows) = if stock { (16, 20) } else { (32, 48) };
    let (mix, n, k) = matrix(TensorRole::ResidFfnMixIn, 3);
    assert_eq!((n, k), (rows, streams));
    let (down, gains) = (raw("layers.3.mlp_hyper_connection.input_mix_weight_down"), raw("layers.3.mlp_hyper_connection.block_inject_weight"));
    for row in 0..n {
        let got = &mix[row * k..][..k];
        match row.checked_sub(whole) {
            None if row < rank => same(&format!("mix_in row {row}"), got, &down[row * k..][..k]),
            Some(gain @ 0..4) => same(&format!("gain {gain}"), got, &gains[gain * k..][..k]),
            _ => assert!(got.iter().all(|x| *x == 0.0), "row {row}"),
        }
    }
    let (mix, n, k) = matrix(TensorRole::ResidFfnMixOut, 3);
    let up = raw("layers.3.mlp_hyper_connection.input_mix_weight_up");
    assert_eq!((n, k), (streams, whole));
    for (element, stream) in [(0, 0), (0, 1), (0, 3), (1, 0), (77, 2), (d - 1, 3)] {
        let got = &mix[(fx::BRANCHES * element + stream) * k..][..k];
        same(&format!("element {element} of stream {stream}"), got, &up[(stream * d + element) * rank..][..rank]);
        assert!(got[rank..].iter().all(|x| *x == 0.0));
    }

    // A head of 32 of which 8 elements turn, 0 with 4: a kernel turns 0 with 16.
    let order: Vec<usize> = [0..4, 8..20, 4..8, 20..32].into_iter().flatten().collect();
    let (hd, (qkv, n, _)) = (fx::HEAD_DIM, matrix(TensorRole::AttnQkv, 2));
    let (q, kv) = (fx::Q_HEADS * hd, fx::KV_HEADS * hd);
    assert_eq!(n, 2 * q + 2 * kv);
    let [wq, wk, wv] = ["q", "k", "v"].map(|p| raw(&format!("layers.2.self_attn.{p}_proj")));
    for (j, &i) in order.iter().enumerate() {
        // The checkpoint has the gate of a head after its query; here the gates come last, unturned.
        for h in 0..fx::Q_HEADS {
            same("q", &qkv[(h * hd + j) * d..][..d], &wq[(2 * h * hd + i) * d..][..d]);
            same("gate", &qkv[(q + 2 * kv + h * hd + j) * d..][..d], &wq[((2 * h + 1) * hd + j) * d..][..d]);
        }
        for h in 0..fx::KV_HEADS {
            same("k", &qkv[(q + h * hd + j) * d..][..d], &wk[(h * hd + i) * d..][..d]);
            same("v", &qkv[(q + kv + h * hd + j) * d..][..d], &wv[(h * hd + j) * d..][..d]);
        }
    }
    let norms = factors(TensorRole::AttnQkNorm, 2);
    let (qn, kn) = (raw("layers.2.self_attn.q_norm"), raw("layers.2.self_attn.k_norm"));
    assert!(order.iter().enumerate().all(|(j, &i)| norms[j] == factor(qn[i]) && norms[hd + j] == factor(kn[i])));
    // An index head of 16 turns the same 8.
    let order: Vec<usize> = [0..4, 8..12, 4..8, 12..16].into_iter().flatten().collect();
    let (qk, n, _) = matrix(TensorRole::AttnIdxQk, 2);
    let w = raw("layers.2.self_attn.indexer.index_qk_proj");
    assert_eq!(n, (fx::IDX_HEADS + 1) * fx::IDX_DIM);
    (0..n).for_each(|row| same("index", &qk[row * d..][..d], &w[(row / 16 * 16 + order[row % 16]) * d..][..d]));
    // One table of frequencies for both: four that turn, and zeros for the rest of the wider head.
    let f = f32_slice(store.tensor(TensorRole::RopeInvFreq, None).unwrap().host);
    assert_eq!((f.len(), &f[4..]), (16, &[0.0; 12][..]));
    assert_eq!(f[..4], [0, 1, 2, 3].map(|i| (1.0 / 1e7f64.powf(i as f64 / 4.0)) as f32));

    // A norm is stored as the factor, the recurrent mixer's as it was.
    let norm = factors(TensorRole::ResidMixerNorm, 0);
    assert_eq!(norm, raw("layers.0.attn_hyper_connection.hc_norm").into_iter().map(factor).collect::<Vec<_>>());
    assert_eq!(bf16_slice_to_f32(tensor(TensorRole::GdpOnorm, 0).host), raw("layers.0.linear_attn.norm"));
    // The shared expert's gate is one more router.
    let gate = bf16_slice_to_f32(tensor(TensorRole::MoeGate, 4).host);
    assert_eq!(gate, [raw("layers.4.mlp.gate"), raw("layers.4.mlp.shared_expert_gate")].concat());

    // The draft layer is block 5: its projections, and an expert, bytes for bytes.
    let (proj, n, _) = matrix(TensorRole::DraftProj, 5);
    assert_eq!(n, 2 * d);
    same("fc_embedding", &proj[5 * d..][..d], &ck.read_f32("mtp.fc_embedding.weight").unwrap()[5 * d..][..d]);
    same("fc_hidden", &proj[(d + 5) * d..][..d], &ck.read_f32("mtp.fc_hidden.weight").unwrap()[5 * d..][..d]);
    let experts = tensor(TensorRole::MoeExperts, 5);
    let g = ExpertGeom { n_mid: fx::HIDDEN, k_lat: d };
    let (w1, w2) = fp8_expert_decode(&experts.host[7 * experts.desc.stride_bytes as usize..], g);
    let s = Source::open(&path).unwrap();
    assert_eq!((w1, w2), (s.read("draft.blocks.0.moe.experts.7.in").unwrap(), s.read("draft.blocks.0.moe.experts.7.out").unwrap()));

    // The table in one piece, with the one scale of its codes.
    let table = tensor(TensorRole::NgramTable, 1);
    assert_eq!(table.desc.dims(), [fx::NGRAM_ROWS as u32, 16]);
    let scale = f32::from_bits(table.desc.aux as u32);
    let all: Vec<u64> = (0..fx::NGRAM_ROWS as u64).collect();
    assert_eq!(table.host.iter().map(|&c| e4m3_to_f32(c) * scale).collect::<Vec<_>>(), s.ngram_rows(&all).unwrap());

    // The head: INT4 with a screen made of its codes, or the release's BF16 and no screen.
    let head = store.tensor(TensorRole::HeadInt4, None).unwrap();
    let screen = [TensorRole::HeadQ2Codes, TensorRole::HeadQ2Params].map(|r| store.tensor(r, None).is_ok());
    assert_eq!(screen, [!stock; 2]);
    let first = if stock { bf16_slice_to_f32(&head.host[..2 * d]) } else { int4_decode(head.host, fixture::VOCAB, d).dense()[..d].to_vec() };
    same("head", &first, &ck.read_f32("lm_head.weight").unwrap()[..d]);
}

/// ADR-014 §4: the released model as an artifact, from its published shapes.
#[test]
fn the_released_model_as_an_artifact() {
    let r = released(FP8);
    let c = read(&r["config"], &r["generation_config"]).unwrap();
    let dims = Dims::from_params(&serde_json::to_vec(&c.to_canonical()).unwrap()).unwrap();
    // Everything but the FP8 codes, the whole, and what a token reads besides its experts; tensors; and
    // the rows of a mix with gains, whole tiles in INT4. As released, everything but the codes is the
    // BF16 of the checkpoint, 5,755,878,656 B without the scale of the table, the 2,925,568 B of the
    // norms in FP32, and the rotation's 512 B.
    released_as(&dims, RecipeId::FP8, [5_755_878_656 + 2_925_568 + 512, 59_299_816_192, 4_634_977_536], 660, 260);
    released_as(&dims, RecipeId::INT4_FP8, [2_592_444_672, 56_133_456_128, 1_384_564_992], 662, 272);
}

fn released_as(dims: &Dims, recipe: RecipeId, bytes_in: [u64; 3], count: usize, mix_rows: u32) {
    let list = tensors(dims, recipe, None, None).unwrap();
    // The sizes of the metadata move the payload by less than a section's alignment.
    let plan = Plan::layout(dims.clone(), recipe, list, [2_000, 14_000_000, 4_000_000]);
    let t = |name: &str| plan.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no {name}"));
    for (name, role, shape) in [
        ("blk.0.gdp.wqkv_gate", TensorRole::GdpWqkvGate, &[12_288, 2_048][..]),
        ("blk.0.gdp.decay_beta", TensorRole::GdpDecayBeta, &[64, 2_048]),
        ("blk.0.gdp.conv1d", TensorRole::GdpConv, &[8_192, 4]),
        ("blk.0.gdp.decay", TensorRole::GdpDecayParams, &[2, 32]),
        ("blk.0.gdp.o_norm", TensorRole::GdpOnorm, &[128]),
        ("blk.0.gdp.o_proj", TensorRole::GdpOproj, &[2_048, 4_096]),
        ("blk.3.attn.qkv", TensorRole::AttnQkv, &[9_216, 2_048]),
        ("blk.3.attn.o_proj", TensorRole::AttnOproj, &[2_048, 4_096]),
        ("blk.3.attn.qk_norm", TensorRole::AttnQkNorm, &[2, 256]),
        ("blk.3.attn.index.qk", TensorRole::AttnIdxQk, &[640, 2_048]),
        ("blk.3.attn.index.norm", TensorRole::AttnIdxNorm, &[2, 128]),
        ("blk.7.mixer_norm", TensorRole::ResidMixerNorm, &[8_192]),
        ("blk.7.mixer_mix_in", TensorRole::ResidMixerMixIn, &[mix_rows, 8_192]),
        ("blk.7.mixer_mix_out", TensorRole::ResidMixerMixOut, &[8_192, 256]),
        ("blk.7.ffn_mix_in", TensorRole::ResidFfnMixIn, &[mix_rows, 8_192]),
        ("blk.7.moe.gate", TensorRole::MoeGate, &[257, 2_048]),
        ("blk.7.moe.shared.w1", TensorRole::MoeSharedW1, &[1_024, 2_048]),
        ("blk.7.moe.shared.w2", TensorRole::MoeSharedW2, &[2_048, 512]),
        ("blk.7.moe.experts", TensorRole::MoeExperts, &[256, 512, 2_048]),
        ("blk.1.ngram.proj", TensorRole::NgramProj, &[10_240, 2_048]),
        ("blk.1.ngram.norms", TensorRole::NgramNorms, &[3, 8_192]),
        ("blk.1.ngram.conv", TensorRole::NgramConv, &[8_192, 4]),
        ("blk.1.ngram.table", TensorRole::NgramTable, &[160_003_584, 128]),
        ("final.mix_in", TensorRole::FinalMixIn, &[256, 8_192]),
        ("final.mix_out", TensorRole::FinalMixOut, &[8_192, 256]),
        ("rope.inv_freq", TensorRole::RopeInvFreq, &[128]),
        ("mtp.proj", TensorRole::DraftProj, &[4_096, 2_048]),
        ("mtp.norms", TensorRole::DraftNorms, &[10_240]),
        ("mtp.attn.qkv", TensorRole::AttnQkv, &[9_216, 2_048]),
        ("mtp.final.mix_out", TensorRole::FinalMixOut, &[8_192, 256]),
        ("head.lm", TensorRole::HeadInt4, &[248_320, 2_048]),
        ("embed.tok", TensorRole::EmbedTok, &[248_320, 2_048]),
    ] {
        assert_eq!((t(name).role, t(name).shape.as_slice()), (role, shape), "{name}");
    }
    assert_eq!((t("mtp.proj").layer, t("mtp.final.norm").layer, t("final.norm").layer), (40, 40, LAYER_GLOBAL));
    assert_eq!(plan.tensors.iter().map(|t| (t.role as u16, t.layer)).collect::<BTreeSet<_>>().len(), plan.tensors.len());

    let bytes = |of: &dyn Fn(SecKey) -> bool| plan.tensors.iter().filter(|t| of(t.section)).map(|t| t.bytes).sum::<u64>();
    let (experts, table) = (bytes(&|s| matches!(s, SecKey::Experts(_))), bytes(&|s| s == SecKey::Ngram));
    let draft: u64 = t("mtp.moe.experts").bytes;
    let rest = plan.tensor_bytes() - experts - table - draft;
    // The rotation is a table of 128 numbers, and the full head does without its screen.
    let aside = ["head.q2.codes", "head.q2.params", "rope.inv_freq"].map(|n| plan.tensors.iter().find(|t| t.name == n).map_or(0, |t| t.bytes));
    let read = bytes(&|s| matches!(s, SecKey::Trunk | SecKey::Head)) - aside.iter().sum::<u64>();
    eprintln!("{}: {} tensors, about {:.1} GB", recipe.name(), plan.tensors.len(), plan.file_bytes as f64 / 1e9);
    assert_eq!((experts, draft, table), (32_254_197_760, 806_354_944, 20_480_458_752));
    assert_eq!(([rest, plan.tensor_bytes(), read], plan.tensors.len()), (bytes_in, count), "{}", recipe.name());
}

/// The parameters an artifact stores say all that its tensors depend on, and are read strictly.
#[test]
fn canonical_parameters_are_read_back_or_refused() {
    for repo in [BF16, FP8] {
        let r = released(repo);
        let mut c = read(&r["config"], &r["generation_config"]).unwrap();
        let again = Config::from_canonical(&c.to_canonical()).unwrap();
        // In how many files' tensors the table came is no part of the model.
        c.ngram.as_mut().unwrap().parts = 1;
        assert_eq!(again, c);
    }
    let good = edited(&[]).unwrap().to_canonical();
    for (path, value, why) in [
        ("/sparkplug_arch", json!("dense_gqa"), "is not a Qwen4 MoE model"),
        ("/residual", json!({"branches": 4, "rank": 256, "skip": 1}), "`skip` is not known"),
        ("/residual/rank", json!(0), "`rank` is 0"),
        ("/mixers/7", json!("attention"), "a mixer of type"),
        ("/mixers", json!([]), "0 blocks"),
        ("/moe", Value::Null, "no `moe`"),
        ("/draft", Value::Null, "no `draft`"),
        ("/sparse_attention/rotary_dim", json!(130), "130 elements turn, of heads of 256 and 128"),
        ("/sparse_attention/index/dim", json!(127), "of heads of 256 and 127"),
        ("/ngram/block", json!(3), "block 3 is not a delta_net block"),
        ("/ngram/head_rows", json!([5, 7]), "2 heads for n-grams of up to 3 tokens"),
        ("/ngram/eos", Value::Null, "missing integer eos"),
    ] {
        let mut v = good.clone();
        *v.pointer_mut(path).unwrap() = value;
        let m = Config::from_canonical(&v).map(|_| panic!("{path}: accepted")).unwrap_err().to_string();
        assert!(m.contains(why), "{path}: {m}");
    }
}

/// What is not converted, and why; nothing is written.
#[test]
fn conversions_that_would_make_another_model_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.splug");
    let refused = |o: &ConvertOptions| {
        let m = convert(o).map(|_| panic!("converted")).unwrap_err().to_string();
        assert_eq!(dry_run(o).unwrap_err().to_string(), m);
        assert!(!out.exists());
        m
    };
    // Quantizing the experts and the table here would be another FP8 model than the released one.
    let bf16 = fx::write_checkpoint(dir.path(), SEED, Form::Bf16).unwrap();
    let m = refused(&options(&bf16, &out, RecipeId::FP8));
    assert!(m.contains("the checkpoint is complete") && m.contains("Qwen/Qwen4-35B-A3B-FP8"), "{m}");
    assert_eq!(default_recipe(&bf16).unwrap_err().to_string(), m);
    // One that is not even complete says that first.
    let broken = rewritten(&dir.path().join("broken"), Form::Bf16, |t| t.retain(|t| t.0 != "lm_head.weight"));
    assert!(refused(&options(&broken, &out, RecipeId::FP8)).contains("no tensor lm_head.weight"));

    let fp8 = fx::write_checkpoint(dir.path(), SEED, Form::Fp8).unwrap();
    let with = |change: &dyn Fn(&mut ConvertOptions)| {
        let mut o = options(&fp8, &out, RecipeId::FP8);
        change(&mut o);
        refused(&o)
    };
    for recipe in [RecipeId::INT4, RecipeId::MXFP4, RecipeId::W25_INT4_MXFP8] {
        let m = with(&|o| o.recipe = recipe);
        assert!(m.contains(recipe.name()) && m.contains("its recipe is fp8, or int4-fp8"), "{m}");
    }
    let m = with(&|o| o.w25 = Some("experts.w25".into()));
    assert!(m.contains("--w25") && m.contains("the checkpoint's own"), "{m}");
    let shortlist = dir.path().join("shortlist.json");
    std::fs::write(&shortlist, json!((0..256).collect::<Vec<u32>>()).to_string()).unwrap();
    let m = with(&|o| o.shortlist = Some(shortlist.clone()));
    assert!(m.contains("a shortlist does not apply"), "{m}");
    // The recipes are this model's alone.
    let hybrid = fixture::write_checkpoint(&dir.path().join("hybrid"), SEED).unwrap().checkpoint;
    let dense = fixture::dense::write_checkpoint(&dir.path().join("dense"), SEED, fixture::dense::Variant::HF).unwrap();
    for (ck, recipe) in [&hybrid, &dense].into_iter().flat_map(|ck| RECIPES.map(|r| (ck, r))) {
        let m = refused(&options(ck, &out, recipe));
        assert!(m.contains(&format!("recipe {}", recipe.name())), "{m}");
    }

    let tokenizer = fp8.join("tokenizer-compat/tokenizer.json");
    std::fs::write(&tokenizer, fixture::tekken_json()).unwrap();
    let m = with(&|_| {});
    assert!(m.contains("tokenizer-compat/tokenizer.json is not this model's tokenizer") && m.contains("bos_token_id 496"), "{m}");
    std::fs::remove_file(&tokenizer).unwrap();
    let m = with(&|_| {});
    assert!(m.contains("a Qwen4 MoE checkpoint converts with its tokenizer-compat/tokenizer.json"), "{m}");
}

/// What a faulty converter does to a tensor and its descriptor.
type Change = dyn Fn(&mut (TensorDesc, Vec<u8>));

/// `verify` with the checkpoint finds an artifact that was made of other weights, in every format.
#[test]
fn an_artifact_of_other_weights_does_not_verify_against_the_checkpoint() {
    RECIPES.into_iter().for_each(other_weights);
}

fn other_weights(recipe: RecipeId) {
    let dir = tempfile::tempdir().unwrap();
    let (ck, r) = fx::build_artifact(dir.path(), SEED, recipe).unwrap();
    let good = Parts::of(&std::fs::read(&r.output).unwrap()).unwrap();
    let path = dir.path().join("changed.splug");
    let sources = VerifySources { checkpoint: Some(ck), w25: None };
    let with = |name: &str, change: &Change| {
        let mut p = good.clone();
        change(p.tensor(name));
        std::fs::write(&path, p.seal().unwrap()).unwrap();
        // By itself it is a sound artifact.
        verify(&path, None).unwrap();
        verify(&path, Some(&sources)).map(|_| panic!("{name}: passed")).unwrap_err().to_string()
    };
    // In INT4 the head has a screen, which a changed head no longer fits.
    let (linear, head) = if recipe == RecipeId::FP8 { ("its values", Some(("head.lm", "raw bytes"))) } else { ("row 0", None) };
    for (name, what) in [
        ("blk.0.gdp.wqkv_gate", linear),
        ("blk.2.attn.index.qk", linear),
        ("mtp.final.mix_in", linear),
        ("blk.2.attn.qk_norm", "its values"),
        ("blk.1.ngram.table", "raw bytes"),
        ("blk.3.moe.experts", "expert 0"),
        ("mtp.moe.experts", "expert 0"),
    ]
    .into_iter()
    .chain(head)
    {
        let m = with(name, &|t| t.1[0] ^= 1);
        assert!(m.contains(name) && m.contains(what), "{m}");
    }
    let m = with("blk.1.ngram.table", &|t| t.0.aux = 2f32.to_bits() as u64);
    assert!(m.contains("blk.1.ngram.table") && m.contains("the scale is") && m.contains("not 2"), "{m}");
    // The frequencies of the rotation follow from the parameters: with others an artifact is unsound by
    // itself.
    let mut p = good.clone();
    p.tensor("rope.inv_freq").1[0] ^= 1;
    std::fs::write(&path, p.seal().unwrap()).unwrap();
    let m = verify(&path, None).unwrap_err().to_string();
    assert!(m.contains("rope.inv_freq"), "{m}");
}

/// The reference backend with a device's attributes, as far as loading asks: it reads host memory
/// through the host's page tables, and can register it.
struct AsDevice {
    inner: ReferenceBackend,
    /// What it was told to register, and the bytes it was asked for.
    registered: Vec<HostRegion>,
    allocated: u64,
}

impl Backend for AsDevice {
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        Some(SpkDeviceInfo {
            abi_version: 0,
            cc_major: 0,
            cc_minor: 0,
            sm_count: 1,
            total_mem_bytes: 1 << 30,
            integrated: 1,
            can_map_host_memory: 1,
            unified_addressing: 1,
            host_register_supported: 1,
            host_register_read_only_supported: 1,
            can_use_host_pointer_for_registered_mem: 1,
            pageable_memory_access: 1,
            pageable_uses_host_page_tables: 1,
            concurrent_managed_access: 1,
            direct_managed_mem_access_from_host: 1,
            reserved: [0; 6],
            name: [0; 64],
        })
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.allocated += bytes;
        self.inner.alloc(bytes, class)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.registered.push(region);
        self.inner.adopt(region, read_only)
    }
    fn host_ptr(&self, dev: Dev, _: u64) -> Option<*mut u8> {
        Some(dev as *mut u8)
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.inner.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
}

/// The table of n-grams is 20 GB of which a token reads 2 KiB: no tier makes it resident. It is
/// checked like the rest all the same.
#[test]
fn the_ngram_table_stays_in_the_mapping() {
    let dir = tempfile::tempdir().unwrap();
    let (_, r) = fx::build_artifact(dir.path(), SEED, RecipeId::FP8).unwrap();
    let (store, _) = MmapStore::open_host(&r.output, OpenOptions { verify_payload: true, ..OpenOptions::default() }).unwrap();
    let served = store.section_ranges();
    let names: Vec<&str> = served.iter().map(|(name, ..)| name.as_str()).collect();
    assert_eq!(names, ["TRUNK", "HEAD", "MTP", "EMBED", "EXPERTS[0]", "EXPERTS[1]", "EXPERTS[2]", "EXPERTS[3]", "EXPERTS[4]"]);
    let bytes: u64 = served.iter().map(|(.., bytes)| bytes).sum();
    let table = |store: &MmapStore| {
        let t = store.tensor(TensorRole::NgramTable, Some(1)).unwrap();
        assert_eq!((t.host.len(), t.device_addr), (fx::NGRAM_ROWS * 16, t.host.as_ptr() as u64));
        t.device_addr
    };
    table(&store);
    for residency in [ResidencyPolicy::Device, ResidencyPolicy::Pinned, ResidencyPolicy::Hybrid, ResidencyPolicy::Registered, ResidencyPolicy::Pageable] {
        let mut on = AsDevice { inner: ReferenceBackend::new(), registered: vec![], allocated: 0 };
        let (mut store, rep) = MmapStore::open_on(&r.output, OpenOptions { residency, mlock: MlockPolicy::Off, ..OpenOptions::default() }, &mut on).unwrap();
        assert_eq!(rep.device_bytes + rep.pinned_bytes + rep.zero_copy_bytes, bytes, "{residency:?}");
        assert!(on.allocated < bytes + 4096 * served.len() as u64, "{residency:?}: {} bytes of {bytes}", on.allocated);
        // One region, up to the table's section and not into it.
        let ends: Vec<u64> = on.registered.iter().map(|r| r.addr + r.bytes).collect();
        assert_eq!(ends.len(), (residency == ResidencyPolicy::Registered) as usize, "{residency:?}");
        assert!(ends.iter().all(|end| *end <= table(&store)), "{residency:?}");
        store.unload(&mut on).unwrap();
    }

    let table = store.tensor(TensorRole::NgramTable, Some(1)).unwrap();

    let at = table.desc.offset as usize + 77;
    let mut b = std::fs::read(&r.output).unwrap();
    b[at] ^= 1;
    let bad = dir.path().join("bad.splug");
    std::fs::write(&bad, b).unwrap();
    let opened = |verify_payload: bool| MmapStore::open_host(&bad, OpenOptions { verify_payload, ..OpenOptions::default() });
    assert!(opened(false).is_ok(), "the serving path does not read the payload");
    assert!(opened(true).unwrap_err().to_string().contains("NGRAM"));
}

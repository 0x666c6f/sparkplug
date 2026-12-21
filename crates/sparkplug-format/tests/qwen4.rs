//! Qwen4 MoE checkpoints: the released files read as they are, every tensor is accounted for in both
//! forms, and what is read is in the order a program wants. (That the numbers make the model is
//! `sparkplug-models`' test, which runs it.)
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::layouts::int4_stride;
use sparkplug_core::numerics::{bf16_slice_to_f32, e4m3_to_f32, f32_slice};
use sparkplug_format::convert::default_recipe;
use sparkplug_format::convert::qwen4::{check, inventory, Config, Form, Mixer, Part, Source, Wanted};
use sparkplug_format::convert::safetensors::{self, Checkpoint};
use sparkplug_format::fixture::qwen4 as fx;
use sparkplug_format::{convert, dry_run, ConvertOptions};

const SEED: u64 = 7;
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

/// Nothing is written, and the reason given is the right one.
#[test]
fn conversion_says_why_it_stops() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.splug");
    let ck = fx::write_checkpoint(dir.path(), SEED, Form::Fp8).unwrap();
    let o = ConvertOptions::new(&ck, &out);
    for m in [default_recipe(&ck).unwrap_err().to_string(), dry_run(&o).unwrap_err().to_string(), convert(&o).unwrap_err().to_string()] {
        assert!(m.contains("the checkpoint is complete") && m.contains("ADR-014"), "{m}");
    }
    let broken = rewritten(&dir.path().join("broken"), Form::Bf16, |t| t.retain(|t| t.0 != "lm_head.weight"));
    let m = dry_run(&ConvertOptions::new(&broken, &out)).unwrap_err().to_string();
    assert!(m.contains("no tensor lm_head.weight"), "{m}");
    assert!(!out.exists());
}

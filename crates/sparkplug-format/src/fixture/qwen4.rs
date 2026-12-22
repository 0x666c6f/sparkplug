//! The tiny Qwen4 MoE fixture: a seeded, scaled-down checkpoint with the names, the shapes and the
//! `config.json` of the released model — text model, n-gram table, draft layer and vision tower — in
//! any released form ([`crate::convert::qwen4`]).
//!
//! Five blocks: three with Gated DeltaNet, the second of them behind the n-gram layer, and two with
//! sparse attention, whose budget of 16 tokens a prompt of a few dozen exceeds. An expert's matrices
//! are larger than an FP8 scale's block of 128 × 128 and not a multiple of it in either direction.
//!
//! The BF16 and the FP8 form hold the same numbers: an E4M3 value times a scale of four significant bits
//! is exact in BF16. `tests/data/qwen4_moe_ref.py` in `sparkplug-models` runs transformers' own model on
//! the BF16 form; the artifacts (arch `tiny_qwen4`) are made of the others. In the NVFP4 form the blocks'
//! experts are those numbers in the nearest codes, with ModelOpt's scales, and all else is the same again.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{e2m1_to_f32, e4m3_to_f32, f32_bytes, f32_to_e4m3, round_bf16};
use sparkplug_core::RecipeId;

use super::dense::bf16_bytes;
use super::{Rng, VOCAB};
use crate::convert::qwen4::{Form, NgramHash, FP8_BLOCK};
use crate::convert::{convert, safetensors, ConvertOptions, ConvertReport};
use crate::FormatError;

pub const D: usize = 192;
pub const LAYERS: usize = 5;
pub const BRANCHES: usize = 4;
pub const RANK: usize = 16;
pub const Q_HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 32;
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 16;
pub const IDX_GROUP: usize = 4;
pub const IDX_BUDGET: usize = 16;
pub const KEY_HEADS: usize = 2;
pub const KEY_DIM: usize = 16;
pub const VALUE_HEADS: usize = 4;
pub const VALUE_DIM: usize = 24;
pub const CONV: usize = 4;
pub const EXPERTS: usize = 8;
pub const TOP_K: usize = 3;
pub const HIDDEN: usize = 144;
pub const SHARED_HIDDEN: usize = 96;
/// The block with the n-gram layer, counted from 0 (`ple_layer_ids` counts from 1).
pub const NGRAM_BLOCK: usize = 1;
pub const NGRAM_EMBED: usize = 64;
pub const NGRAM_HEADS: usize = 4;
pub const NGRAM_ROWS: usize = 896;
const NGRAM_ROWS_FROM: u64 = 200;
const NGRAM_PARTS: usize = 4;
/// The checkpoint's tokenizer: 510 ids, with the settings and the names of the released file's
/// (`tests/data/tokenizer_json/generate.py`).
pub const TOKENIZER_JSON: &str = include_str!("../../tests/data/tokenizer_json/qwen4_mini.json");
/// `<|endoftext|>`, the end of a text, across which no n-gram reaches; and `<|im_end|>`, the end of a
/// chat turn.
pub const EOS: u32 = 496;
pub const TURN_END: u32 = 498;
/// Tensors of the vision tower in the fixture's checkpoint.
pub const VISION_TENSORS: u64 = 21;
/// Width of the tiny vision tower.
const VISION_D: usize = 16;

/// Whether block `l` has sparse attention.
pub fn is_sparse(l: usize) -> bool {
    l == 2 || l == 4
}

pub fn config_json(form: Form) -> Value {
    let mut text = json!({
        "model_type": "qwen4_moe_text", "vocab_size": VOCAB, "hidden_size": D, "num_hidden_layers": LAYERS, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096, "tie_word_embeddings": false, "dtype": "bfloat16", "initializer_range": 0.02, "use_cache": true,
        "bos_token_id": EOS, "eos_token_id": EOS, "pad_token_id": null, "attention_bias": false, "attention_dropout": 0.0,
        "layer_types": (0..LAYERS).map(|l| if is_sparse(l) { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(),
        "full_attention_interval": 4, "hc_count": BRANCHES, "hc_lowrank": RANK,
        "num_attention_heads": Q_HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [2, 1, 1],
        },
        "indexer_n_heads": IDX_HEADS, "indexer_kv_heads": 1, "indexer_head_dim": IDX_DIM, "indexer_budget": IDX_BUDGET, "indexer_compress_ratio": IDX_GROUP,
    });
    let rest = json!({
        "linear_conv_kernel_dim": CONV, "linear_num_key_heads": KEY_HEADS, "linear_key_head_dim": KEY_DIM, "output_gate_type": "sigmoid",
        "linear_num_value_heads": VALUE_HEADS, "linear_value_head_dim": VALUE_DIM, "mamba_ssm_dtype": "float32",
        "num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "moe_intermediate_size": HIDDEN, "shared_expert_intermediate_size": SHARED_HIDDEN,
        "output_router_logits": false, "router_aux_loss_coef": 0.001,
        "ple_layer_ids": [NGRAM_BLOCK + 1], "ple_embed_dim": NGRAM_EMBED, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": NGRAM_HEADS / 2,
        "ngram_vocab_size_base": NGRAM_ROWS_FROM, "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": NGRAM_PARTS,
        "mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10_000_000},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
    });
    text.as_object_mut().unwrap().extend(rest.as_object().unwrap().clone());
    let mut c = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "sparkplug_arch": "tiny_qwen4",
        "language_model_only": false, "tie_word_embeddings": false, "transformers_version": "5.26.0.dev0",
        "image_token_id": 11, "video_token_id": 12, "vision_start_token_id": 13, "vision_end_token_id": 14,
        "text_config": text,
        "vision_config": {
            "model_type": "qwen4_moe_vision", "depth": 1, "hidden_size": VISION_D, "intermediate_size": 24, "num_heads": 2, "in_channels": 3, "patch_size": 2,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": D, "num_position_embeddings": 4, "hidden_act": "gelu_pytorch_tanh",
            "initializer_range": 0.02, "deepstack_visual_indexes": [],
        },
    });
    if form == Form::Fp8 {
        c["quantization_config"] = json!({
            "quant_method": "fp8", "activation_scheme": "dynamic", "act_per_tensor": false, "weight_per_tensor": false,
            "weight_block_size": [FP8_BLOCK, FP8_BLOCK], "modules_to_convert": ["ple.ple_embedding.ngram_embedding"], "modules_to_not_convert": ["lm_head"],
        });
    }
    if form == Form::Nvfp4 {
        let experts: Vec<String> = (0..LAYERS).map(|l| format!("model.language_model.layers.{l}.mlp.experts")).collect();
        let table = format!("model.language_model.layers.{NGRAM_BLOCK}.ple.ple_embedding.ngram_embedding");
        let numbers = |bits: u32| json!({"dynamic": false, "num_bits": bits, "type": "float"});
        let mut in_groups = numbers(4);
        in_groups["group_size"] = json!(16);
        let mut layers: serde_json::Map<String, Value> = experts.iter().map(|e| (e.clone(), json!({"quant_algo": "NVFP4", "group_size": 16}))).collect();
        layers.insert(table.clone(), json!({"quant_algo": "FP8"}));
        c["quantization_config"] = json!({
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "producer": {"name": "modelopt", "version": "0.0.0"},
            "config_groups": {
                "group_0": {"input_activations": in_groups, "weights": in_groups, "targets": experts},
                "group_1": {"input_activations": numbers(8), "weights": numbers(8), "targets": [table]},
            },
            "quantized_layers": layers, "ignore": ["lm_head", "model.visual*", "mtp*"],
        });
    }
    c
}

/// An FP8 matrix: codes, and a scale for every block of 128 × 128.
struct Fp8 {
    k: usize,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

impl Fp8 {
    /// Values of standard deviation `std`, about 16 steps of a scale that differs between blocks.
    fn random(rng: &mut Rng, n: usize, k: usize, std: f32) -> Fp8 {
        let (b, across) = (FP8_BLOCK as usize, k.div_ceil(FP8_BLOCK as usize));
        let base = 2f32.powi((std / 16.0).log2().floor() as i32);
        let scales: Vec<f32> = (0..n.div_ceil(b) * across).map(|_| base * (1.0 + (rng.next_u64() % 8) as f32 / 8.0)).collect();
        let codes = (0..n * k).map(|i| f32_to_e4m3((std * rng.normal() / scales[i / k / b * across + i % k / b]).clamp(-448.0, 448.0))).collect();
        Fp8 { k, codes, scales }
    }

    /// One scale for the whole matrix.
    fn with_one_scale(rng: &mut Rng, n: usize, k: usize, std: f32) -> Fp8 {
        let scale = 2f32.powi((std / 16.0).log2().floor() as i32) * 1.25;
        Fp8 { k, codes: (0..n * k).map(|_| f32_to_e4m3((std * rng.normal() / scale).clamp(-448.0, 448.0))).collect(), scales: vec![scale] }
    }

    fn values(&self) -> Vec<f32> {
        let (b, across) = (FP8_BLOCK as usize, self.k.div_ceil(FP8_BLOCK as usize));
        let scale = |i: usize| if self.scales.len() == 1 { self.scales[0] } else { self.scales[i / self.k / b * across + i % self.k / b] };
        let w: Vec<f32> = self.codes.iter().enumerate().map(|(i, &c)| e4m3_to_f32(c) * scale(i)).collect();
        assert!(w.iter().all(|&x| round_bf16(x) == x), "a value of the FP8 form that BF16 does not hold");
        w
    }
}

/// An NVFP4 matrix as ModelOpt makes one (`NVFP4QTensor.quantize`): a scale for the matrix that takes its
/// largest value to 6 · 448, one per 16 columns that takes theirs to 6, and the nearest code to each.
struct Nvfp4 {
    /// Two to a byte, the first in the low half.
    codes: Vec<u8>,
    scales: Vec<u8>,
    scale_2: f32,
}

impl Nvfp4 {
    fn of(w: &[f32]) -> Nvfp4 {
        let largest = |w: &[f32]| w.iter().fold(0f32, |m, x| m.max(x.abs()));
        let scale_2 = largest(w) / (6.0 * 448.0);
        let groups = w.chunks_exact(ExpertGeom::NVFP4_GROUP);
        // No scale is less than the smallest one there is: a block of nothing would have none.
        let scales: Vec<u8> = groups.clone().map(|g| f32_to_e4m3((largest(g) / (6.0 * scale_2)).max(2f32.powi(-9)))).collect();
        let nearest = |x: f32| {
            let magnitude = (1..8).fold(0u8, |best, c| if (e2m1_to_f32(c) - x.abs()).abs() < (e2m1_to_f32(best) - x.abs()).abs() { c } else { best });
            magnitude | (x.is_sign_negative() as u8) << 3
        };
        let codes: Vec<u8> = groups.zip(&scales).flat_map(|(g, &s)| g.iter().map(move |x| nearest(x / (e4m3_to_f32(s) * scale_2)))).collect();
        Nvfp4 { codes: codes.chunks_exact(2).map(|c| c[0] | c[1] << 4).collect(), scales, scale_2 }
    }

    /// The tensors of a release for matrix `i` of expert `e`, by the end of their names. Nobody measured
    /// activations here: their scale is another number for every matrix.
    fn tensors(self, e: usize, i: usize) -> [(&'static str, Vec<u8>); 4] {
        let input_scale = 0.001 * (3 * e + i + 1) as f32;
        [("weight", self.codes), ("weight_scale", self.scales), ("weight_scale_2", f32_bytes(&[self.scale_2])), ("input_scale", f32_bytes(&[input_scale]))]
    }
}

struct Writer {
    form: Form,
    rng: Rng,
    list: Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
}

impl Writer {
    fn put(&mut self, name: String, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.list.push((name, dtype, shape.iter().map(|&x| x as u64).collect(), bytes));
    }

    fn normal(&mut self, name: String, shape: &[usize], mean: f32, std: f32) {
        let w: Vec<f32> = (0..shape.iter().product()).map(|_| mean + std * self.rng.normal()).collect();
        self.put(name, "BF16", shape, bf16_bytes(&w));
    }

    /// `[n, k]` with outputs `gain` times the root mean square of the input.
    fn matrix(&mut self, name: String, n: usize, k: usize, gain: f32) {
        self.normal(name, &[n, k], 0.0, gain / (k as f32).sqrt());
    }

    fn residual(&mut self, p: &str, inject: bool) {
        let streams = BRANCHES * D;
        self.normal(format!("{p}.hc_norm.weight"), &[streams], 0.0, 0.1);
        self.matrix(format!("{p}.input_mix_weight_down.weight"), RANK, streams, 4.0);
        self.matrix(format!("{p}.input_mix_weight_up.weight"), streams, RANK, 3.0);
        if inject {
            self.matrix(format!("{p}.block_inject_weight.weight"), BRANCHES, streams, 4.0);
        }
    }

    fn block(&mut self, p: &str, sparse: bool) {
        self.residual(&format!("{p}.attn_hyper_connection"), true);
        self.residual(&format!("{p}.mlp_hyper_connection"), true);
        if sparse {
            let (p, q) = (format!("{p}.self_attn"), Q_HEADS * HEAD_DIM);
            self.matrix(format!("{p}.q_proj.weight"), 2 * q, D, 2.0);
            self.matrix(format!("{p}.k_proj.weight"), KV_HEADS * HEAD_DIM, D, 2.0);
            self.matrix(format!("{p}.v_proj.weight"), KV_HEADS * HEAD_DIM, D, 3.0);
            self.matrix(format!("{p}.o_proj.weight"), D, q, 2.0);
            self.normal(format!("{p}.q_norm.weight"), &[HEAD_DIM], 0.0, 0.1);
            self.normal(format!("{p}.k_norm.weight"), &[HEAD_DIM], 0.0, 0.1);
            self.matrix(format!("{p}.indexer.index_qk_proj.weight"), (IDX_HEADS + 1) * IDX_DIM, D, 2.0);
            self.normal(format!("{p}.indexer.q_layernorm.weight"), &[IDX_DIM], 0.0, 0.1);
            self.normal(format!("{p}.indexer.k_layernorm.weight"), &[IDX_DIM], 0.0, 0.1);
        } else {
            let (p, k, v) = (format!("{p}.linear_attn"), KEY_HEADS * KEY_DIM, VALUE_HEADS * VALUE_DIM);
            // States that forget over a few tokens to a few hundred.
            self.normal(format!("{p}.A_log"), &[VALUE_HEADS], 0.0, 1.0);
            self.normal(format!("{p}.dt_bias"), &[VALUE_HEADS], -3.0, 1.0);
            self.normal(format!("{p}.conv1d.weight"), &[2 * k + v, 1, CONV], 0.0, 0.7);
            self.matrix(format!("{p}.in_proj_qkv.weight"), 2 * k + v, D, 2.0);
            self.matrix(format!("{p}.in_proj_z.weight"), v, D, 2.0);
            self.matrix(format!("{p}.in_proj_a.weight"), VALUE_HEADS, D, 2.0);
            self.matrix(format!("{p}.in_proj_b.weight"), VALUE_HEADS, D, 2.0);
            self.normal(format!("{p}.norm.weight"), &[VALUE_DIM], 1.0, 0.1);
            self.matrix(format!("{p}.out_proj.weight"), D, v, 2.0);
        }
        self.matrix(format!("{p}.mlp.gate.weight"), EXPERTS, D, 4.0);
        self.matrix(format!("{p}.mlp.shared_expert_gate.weight"), 1, D, 4.0);
        self.matrix(format!("{p}.mlp.shared_expert.gate_proj.weight"), SHARED_HIDDEN, D, 3.0);
        self.matrix(format!("{p}.mlp.shared_expert.up_proj.weight"), SHARED_HIDDEN, D, 3.0);
        self.matrix(format!("{p}.mlp.shared_expert.down_proj.weight"), D, SHARED_HIDDEN, 1.0);
        self.experts(&format!("{p}.mlp.experts"), p.starts_with("mtp."));
    }

    fn experts(&mut self, p: &str, draft: bool) {
        // NVIDIA's release leaves those of the draft layer in BF16.
        let form = if draft && self.form == Form::Nvfp4 { Form::Bf16 } else { self.form };
        let (mut gate_up, mut down) = (vec![], vec![]);
        for e in 0..EXPERTS {
            for (i, (name, n, k, gain)) in
                [("gate_proj", HIDDEN, D, 3.0f32), ("up_proj", HIDDEN, D, 3.0), ("down_proj", D, HIDDEN, 1.0)].into_iter().enumerate()
            {
                let w = Fp8::random(&mut self.rng, n, k, gain / (k as f32).sqrt());
                let name = format!("{p}.{e}.{name}");
                match form {
                    Form::Fp8 => {
                        let b = FP8_BLOCK as usize;
                        self.put(format!("{name}.weight_scale_inv"), "F32", &[n.div_ceil(b), k.div_ceil(b)], f32_bytes(&w.scales));
                        self.put(format!("{name}.weight"), "F8_E4M3", &[n, k], w.codes);
                    }
                    Form::Nvfp4 => {
                        for (tensor, bytes) in Nvfp4::of(&w.values()).tensors(e, i) {
                            let (dtype, shape) = match tensor {
                                "weight" => ("U8", vec![n, k / 2]),
                                "weight_scale" => ("F8_E4M3", vec![n, k / ExpertGeom::NVFP4_GROUP]),
                                _ => ("F32", vec![]),
                            };
                            self.put(format!("{name}.{tensor}"), dtype, &shape, bytes);
                        }
                    }
                    Form::Bf16 => if i == 2 { &mut down } else { &mut gate_up }.extend(w.values()),
                }
            }
        }
        if form == Form::Bf16 {
            self.put(format!("{p}.gate_up_proj"), "BF16", &[EXPERTS, 2 * HIDDEN, D], bf16_bytes(&gate_up));
            self.put(format!("{p}.down_proj"), "BF16", &[EXPERTS, D, HIDDEN], bf16_bytes(&down));
        }
    }

    fn ngram(&mut self, p: &str) {
        let streams = BRANCHES * D;
        self.matrix(format!("{p}.key_proj.weight"), streams, NGRAM_EMBED, 1.0);
        self.matrix(format!("{p}.value_proj.weight"), D, NGRAM_EMBED, 3.0);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            self.normal(format!("{p}.{n}.weight"), &[streams], 0.0, 0.1);
        }
        self.normal(format!("{p}.conv1d.weight"), &[streams, 1, 4], 0.0, 0.7);
        let hash = NgramHash::derive(VOCAB as u64, 3, NGRAM_HEADS as u64, NGRAM_ROWS_FROM, 1234);
        let ints = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let p = format!("{p}.ple_embedding");
        self.put(format!("{p}.layer_multipliers"), "I64", &[3], ints(&hash.multipliers));
        self.put(format!("{p}.ngram_heads_vocab_sizes"), "I64", &[NGRAM_HEADS], ints(&hash.head_rows));
        self.put(format!("{p}.ngram_heads_offsets"), "I64", &[NGRAM_HEADS], ints(&hash.head_offsets));
        let (dim, per_part) = (NGRAM_EMBED / NGRAM_HEADS, NGRAM_ROWS / NGRAM_PARTS);
        let table = Fp8::with_one_scale(&mut self.rng, NGRAM_ROWS, dim, 1.0);
        let values = table.values();
        for i in 0..NGRAM_PARTS {
            let at = i * per_part * dim..(i + 1) * per_part * dim;
            let (dtype, bytes) = if self.form == Form::Bf16 { ("BF16", bf16_bytes(&values[at])) } else { ("F8_E4M3", table.codes[at].to_vec()) };
            self.put(format!("{p}.ngram_embedding.shard_{i}.weight"), dtype, &[per_part, dim], bytes);
        }
        match self.form {
            Form::Bf16 => {}
            Form::Fp8 => self.put(format!("{p}.ngram_embedding.weight_scale"), "BF16", &[1], bf16_bytes(&table.scales)),
            Form::Nvfp4 => self.put(format!("{p}.ngram_embedding.weight_scale"), "F32", &[1], f32_bytes(&table.scales)),
        }
    }

    fn draft(&mut self) {
        self.matrix("mtp.fc_embedding.weight".into(), D, D, 1.0);
        self.matrix("mtp.fc_hidden.weight".into(), D, D, 1.0);
        self.normal("mtp.pre_fc_norm_embedding.weight".into(), &[D], 0.0, 0.1);
        self.normal("mtp.pre_fc_norm_hidden.weight".into(), &[BRANCHES * D], 0.0, 0.1);
        self.block("mtp.layers.0", true);
        self.residual("mtp.hyper_connection_mixer", false);
    }

    fn vision(&mut self) {
        let (d, mlp, merged) = (VISION_D, 24, 4 * VISION_D);
        let mut random = |name: &str, shape: &[usize]| self.normal(format!("model.visual.{name}"), shape, 0.0, 0.1);
        random("patch_embed.proj.weight", &[d, 3, 2, 2, 2]);
        random("patch_embed.proj.bias", &[d]);
        random("pos_embed.weight", &[4, d]);
        for n in ["blocks.0.norm1", "blocks.0.norm2", "merger.norm"] {
            random(&format!("{n}.weight"), &[d]);
            random(&format!("{n}.bias"), &[d]);
        }
        for (name, o, i) in [
            ("blocks.0.attn.qkv", 3 * d, d),
            ("blocks.0.attn.proj", d, d),
            ("blocks.0.mlp.linear_fc1", mlp, d),
            ("blocks.0.mlp.linear_fc2", d, mlp),
            ("merger.linear_fc1", merged, merged),
            ("merger.linear_fc2", D, merged),
        ] {
            random(&format!("{name}.weight"), &[o, i]);
            random(&format!("{name}.bias"), &[o]);
        }
    }
}

/// Writes the checkpoint of `seed` in `form` under `dir` (`tiny-qwen4-bf16/`, `-fp8/` or `-nvfp4/`), in
/// two shards with their index, and returns its directory.
pub fn write_checkpoint(dir: &Path, seed: u64, form: Form) -> Result<PathBuf, FormatError> {
    let ck = dir.join(match form {
        Form::Bf16 => "tiny-qwen4-bf16",
        Form::Fp8 => "tiny-qwen4-fp8",
        Form::Nvfp4 => "tiny-qwen4-nvfp4",
    });
    std::fs::create_dir_all(&ck).map_err(|e| FormatError::io(ck.display(), e))?;
    let mut w = Writer { form, rng: Rng::new(seed ^ 0x0E3E_4000), list: vec![] };
    w.normal("model.language_model.embed_tokens.weight".into(), &[VOCAB, D], 0.0, 1.0);
    for l in 0..LAYERS {
        let p = format!("model.language_model.layers.{l}");
        w.block(&p, is_sparse(l));
        if l == NGRAM_BLOCK {
            w.ngram(&format!("{p}.ple"));
        }
    }
    w.residual("model.language_model.hyper_connection_mixer", false);
    w.matrix("lm_head.weight".into(), VOCAB, D, 6.0);
    w.draft();
    w.vision();

    let file = |name: &str, b: &[u8]| {
        let p = ck.join(name);
        std::fs::write(&p, b).map_err(|e| FormatError::io(p.display(), e))
    };
    let mut map = serde_json::Map::new();
    let half = w.list.len() / 2;
    for (i, part) in [&w.list[..half], &w.list[half..]].into_iter().enumerate() {
        let shard = format!("model-0000{}-of-00002.safetensors", i + 1);
        map.extend(part.iter().map(|t| (t.0.clone(), json!(shard))));
        file(&shard, &safetensors::encode(part))?;
    }
    let total: usize = w.list.iter().map(|t| t.3.len()).sum();
    file("model.safetensors.index.json", json!({"metadata": {"total_size": total}, "weight_map": map}).to_string().as_bytes())?;
    file("config.json", serde_json::to_string_pretty(&config_json(form)).unwrap().as_bytes())?;
    file("generation_config.json", json!({"bos_token_id": EOS, "eos_token_id": [TURN_END, EOS], "do_sample": true, "top_k": 20}).to_string().as_bytes())?;
    let compat = ck.join("tokenizer-compat");
    std::fs::create_dir_all(&compat).map_err(|e| FormatError::io(compat.display(), e))?;
    file("tokenizer-compat/tokenizer.json", TOKENIZER_JSON.as_bytes())?;
    Ok(ck)
}

/// Generates the checkpoint of `seed` under `dir` in the form whose codes `recipe` keeps (`nvfp4`; FP8 for
/// `fp8` and `int4-fp8`) and converts it, reproducible and verified. Returns the checkpoint directory
/// and the report.
pub fn build_artifact(dir: &Path, seed: u64, recipe: RecipeId) -> Result<(PathBuf, ConvertReport), FormatError> {
    let ck = write_checkpoint(dir, seed, if recipe == RecipeId::NVFP4 { Form::Nvfp4 } else { Form::Fp8 })?;
    let mut o = ConvertOptions::new(&ck, dir.join(format!("tiny-qwen4-{}.splug", recipe.name())));
    (o.recipe, o.reproducible, o.force, o.threads) = (recipe, true, true, Some(2));
    let report = convert(&o)?;
    Ok((ck, report))
}

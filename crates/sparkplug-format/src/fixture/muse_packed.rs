//! The tiny fixtures of Muse-Glimmer's INT4 release and of the drafter that goes with it (docs/MUSE_W7.md
//! §1): checkpoints with the names, the types, the shapes and the files of the published ones, and each a
//! second time in BF16, with the weights that its codes stand for.
//!
//! A run of a release's codes is 256 columns, so the model is four times as wide as [`super::muse`]'s; the
//! layers, the window, the block and the tokenizer are the same. Each run has the scale and the fractional
//! offset with which its 16 codes span its weights, as training with quantization leaves them. The weights
//! are computed here, from the codes before they are packed. Nothing of the reader stands behind the BF16
//! checkpoints, so they can judge it.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::layouts::packed_int4::RUN;
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16, round_bf16};
use sparkplug_core::RecipeId;

use super::muse::{self, normal, put, vision_tensors, write_files, Tensors, MAX_POSITION};
use super::{Rng, VOCAB};
use crate::convert::muse_packed::LAYOUT_FILE;
use crate::convert::{convert, safetensors, ConvertOptions, ConvertReport};
use crate::FormatError;

pub use super::muse::{is_global, BOS, EOS, KV_HEADS, LAYERS, Q_HEADS, WINDOW};

pub const D: usize = 256;
pub const HIDDEN: usize = 512;
pub const HEAD_DIM: usize = 32;

/// The drafter's own dimensions.
pub mod drafter {
    pub const LAYERS: usize = 2;
    pub const Q_HEADS: usize = 8;
    pub const KV_HEADS: usize = 4;
    /// Wider than a block, so that a row of one sees tokens before it too.
    pub const WINDOW: usize = 12;
    /// The layers of the model whose outputs it reads: the first and the last that can be, the global one
    /// among them.
    pub const TAPS: [usize; 3] = [0, 1, 3];
    pub const BLOCK: usize = 8;
    /// `<|reserved_special_token_15|>`.
    pub const MASK: u32 = 511;
    pub const CONV_TAPS: usize = 2;
    pub const CONV_GROUP: usize = 16;
    pub const RANK: usize = 32;
    pub const TOP_K: usize = 4;
}

/// How a checkpoint stores the matrices of its seed. The model is the same in both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// As the INT4 release does.
    Int4,
    /// The weights that the codes stand for, in BF16.
    Bf16,
}

/// Tokens that the model would rather say than others, and its drafter with it: random weights agree on a
/// token once in a vocabulary, and a test of drafts wants some of them kept.
///
/// The embeddings have a direction in common, which both of them keep, and the head's rows of the favourites
/// lie in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Favourites {
    #[default]
    None,
    /// These four, the earlier ones rather than the later: a block of drafts is right in none of its places,
    /// in some, or in all.
    Four,
    /// The first of them and nothing else: every draft is right.
    One,
}

impl Favourites {
    pub const TOKENS: [u32; 4] = [20, 90, 200, 333];

    /// How far the rows of the head that are theirs lie in the direction that all embeddings share.
    fn leads(self) -> &'static [f32] {
        match self {
            Favourites::None => &[],
            Favourites::Four => &[8.0, 7.0, 6.0, 5.0],
            Favourites::One => &[12.0],
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Favourites::None => "",
            Favourites::Four => "-four",
            Favourites::One => "-one",
        }
    }
}

/// Columns of the direction that all embeddings share.
const COMMON: usize = 64;

/// A quantized matrix before its codes are packed: one code per weight, and FP16 bits per run.
struct Module {
    k: usize,
    codes: Vec<u8>,
    scales: Vec<u16>,
    offsets: Vec<u16>,
}

impl Module {
    fn of(k: usize, w: &[f32]) -> Module {
        let mut m = Module { k, codes: Vec::with_capacity(w.len()), scales: vec![], offsets: vec![] };
        for run in w.chunks(RUN) {
            let (lo, hi) = run.iter().fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
            let scale = f32_to_f16((hi - lo) / 15.0);
            let offset = f32_to_f16(lo / f16_to_f32(scale));
            m.codes.extend(run.iter().map(|x| (x / f16_to_f32(scale) - f16_to_f32(offset)).round().clamp(0.0, 15.0) as u8));
            m.scales.push(scale);
            m.offsets.push(offset);
        }
        m
    }

    fn weights(&self) -> Vec<f32> {
        let of = |(i, q): (usize, &u8)| round_bf16((*q as f32 + f16_to_f32(self.offsets[i / RUN])) * f16_to_f32(self.scales[i / RUN]));
        self.codes.iter().enumerate().map(of).collect()
    }

    fn put(&self, list: &mut Tensors, name: &str, form: Form) {
        let n = self.codes.len() / self.k;
        if form == Form::Bf16 {
            return put(list, format!("{name}.weight"), &[n, self.k], &self.weights());
        }
        let packed = self.codes.chunks(2).map(|c| c[0] | c[1] << 4).collect();
        list.push((format!("{name}.weight_packed"), "U8", vec![n as u64, self.k as u64 / 2], packed));
        for (part, v) in [("weight_scale", &self.scales), ("weight_offset", &self.offsets)] {
            list.push((format!("{name}.{part}"), "F16", vec![n as u64, (self.k / RUN) as u64], halves(v)));
        }
    }
}

fn halves(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|h| h.to_le_bytes()).collect()
}

/// The tensors of a checkpoint, drawn one after the other.
struct Draw {
    rng: Rng,
    form: Form,
    list: Tensors,
}

impl Draw {
    /// A quantized matrix whose products have `gain` times the size of what it is applied to.
    fn matrix(&mut self, name: String, n: usize, k: usize, gain: f32) {
        let w = normal(&mut self.rng, n * k, 0.0, gain / (k as f32).sqrt());
        Module::of(k, &w).put(&mut self.list, &name, self.form);
    }

    /// A tensor that the releases have in BF16.
    fn plain(&mut self, name: String, shape: &[usize], mean: f32, std: f32) {
        let w = normal(&mut self.rng, shape.iter().product(), mean, std);
        put(&mut self.list, name, shape, &w);
    }
}

fn text_tensors(draw: &mut Draw, favourites: Favourites) {
    let (q, kv) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    // As in `super::muse`: mean squares near 1e-6 before the norms after a sublayer. Many of the scales are
    // FP16 subnormals.
    const SMALL: f32 = 1.0 / 1024.0;
    for l in 0..LAYERS {
        let n = |s: &str| format!("model.language_model.layers.{l}.{s}");
        draw.plain(n("input_layernorm.weight"), &[D], 0.0, 0.1);
        for (name, rows, gain) in [("q_proj", q, 1.0), ("k_proj", kv, 1.0), ("v_proj", kv, 1.0), ("gate_proj", q, 2.0)] {
            draw.matrix(n(&format!("self_attn.{name}")), rows, D, gain);
        }
        draw.matrix(n("self_attn.o_proj"), D, q, SMALL);
        draw.plain(n("post_attention_layernorm.weight"), &[D], -0.3, 0.1);
        draw.plain(n("pre_feedforward_layernorm.weight"), &[D], 0.0, 0.1);
        draw.matrix(n("mlp.gate_proj"), HIDDEN, D, 1.0);
        draw.matrix(n("mlp.up_proj"), HIDDEN, D, 1.0);
        draw.matrix(n("mlp.down_proj"), D, HIDDEN, SMALL);
        draw.plain(n("post_feedforward_layernorm.weight"), &[D], -0.3, 0.1);
    }
    draw.plain("model.language_model.norm.weight".into(), &[D], 1.0, 0.1);

    // Rows whose lengths differ by up to 2⁷. The model sees their directions, the drafter the rows.
    let mut embed = Vec::with_capacity(VOCAB * D);
    for token in 0..VOCAB {
        let scale = 2f32.powi((draw.rng.next_u64() % 8) as i32 - 5);
        let scale = if token as u32 == drafter::MASK { 1.0 } else { scale };
        embed.extend(normal(&mut draw.rng, D, 0.0, scale));
        embed[token * D..][..COMMON].iter_mut().for_each(|x| *x += scale);
    }
    Module::of(D, &embed).put(&mut draw.list, "model.language_model.embed_tokens", draw.form);
    let mut head = normal(&mut draw.rng, VOCAB * D, 0.0, 24.0 / (D as f32).sqrt());
    for (token, lead) in Favourites::TOKENS.iter().zip(favourites.leads()) {
        head[*token as usize * D..][..COMMON].iter_mut().for_each(|x| *x += lead);
    }
    Module::of(D, &head).put(&mut draw.list, "lm_head", draw.form);
}

/// Of the vision tower in the INT4 release, a module of each kind: 4-bit codes in runs of 32 with a minimum
/// in the place of an offset, and 8-bit codes.
fn packed_vision() -> Tensors {
    let (n, k) = (32, 32);
    let mut list = Tensors::new();
    let mut add = |name: &str, dtype, shape: &[u64], width: u64| {
        list.push((format!("model.{name}"), dtype, shape.to_vec(), vec![0x11; (shape.iter().product::<u64>() * width) as usize]));
    };
    add("vision_tower.layers.0.attn.q_proj.weight_packed", "U8", &[n, k / 2], 1);
    add("vision_tower.layers.0.attn.q_proj.weight_scale", "F16", &[n, 1], 2);
    add("vision_tower.layers.0.attn.q_proj.weight_min", "F16", &[n, 1], 2);
    add("vision_tower.layers.0.attn.q_proj.bias", "BF16", &[n], 2);
    add("vision_tower.layers.0.attn.v_proj.weight", "I8", &[n, k], 1);
    add("vision_tower.layers.0.attn.v_proj.weight_scale", "F16", &[n, 1], 2);
    add("vision_projection.weight", "BF16", &[D as u64, n], 2);
    list
}

/// The tensors of [`packed_vision`].
pub const VISION_TENSORS: u64 = 7;

/// Matrices that the model's release has as 4-bit codes.
pub const MODULES: usize = 8 * LAYERS + 2;

/// What a published `packed_quant_config.json` says of the codes.
fn layout(modules: Option<usize>) -> Value {
    let mut v = json!({
        "tensors": {
            "<name>.weight_packed": {"dtype": "uint8", "shape": "[N, K/2]"},
            "<name>.weight_scale": {"dtype": "float16", "shape": "[N, K/256]"},
            "<name>.weight_offset": {"dtype": "float16", "shape": "[N, K/256]", "meaning": "fractional zero point"},
        },
        "code_dtype": "uint4", "code_range": [0, 15], "packing_order": "low_nibble_even_col", "group_size": 256, "quant_axis": -1,
        "unpack": "q_even = weight_packed & 0x0F; q_odd = weight_packed >> 4; q = stack([q_even, q_odd], -1).reshape(N, K)",
        "dequant": "((q.float().view(N, K // 256, 256) + weight_offset.float()[..., None]) * weight_scale.float()[..., None]).view(N, K).to(torch.bfloat16)",
        "row_order": "q_proj and k_proj rows, including their weight_scale and weight_offset rows, are in Hugging Face half-split (rotate_half) order",
    });
    if let Some(n) = modules {
        v["num_modules"] = json!(n);
    }
    v
}

fn quantization_config() -> Value {
    json!({"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256, "packed_layout": "see packed_quant_config.json"})
}

pub fn config_json(form: Form) -> String {
    let mut c: Value = serde_json::from_str(&muse::config_json(muse::Variant::default())).unwrap();
    for (key, value) in [("hidden_size", json!(D)), ("intermediate_size", json!(HIDDEN)), ("head_dim", json!(HEAD_DIM))] {
        c["text_config"][key] = value;
    }
    // The release's: 1 / √26.
    c["text_config"]["output_multiplier"] = json!(0.196_116_135_138_184_04);
    if form == Form::Int4 {
        c["quantization_config"] = quantization_config();
        c["quantization_config"]["vision_encoder"] = json!("int4_affine gs=32 + int8_symmetric gs=32");
    }
    serde_json::to_string_pretty(&c).unwrap()
}

/// Writes the model's checkpoint of `seed` under `dir` and returns its directory.
pub fn write_checkpoint(dir: &Path, seed: u64, favourites: Favourites, form: Form) -> Result<PathBuf, FormatError> {
    let mut draw = Draw { rng: Rng::new(seed ^ 0x6715_3E04), form, list: vec![] };
    text_tensors(&mut draw, favourites);
    let Draw { mut rng, mut list, .. } = draw;
    let ck = dir.join(format!("tiny-muse{}-{}", favourites.tag(), if form == Form::Int4 { "int4" } else { "bf16" }));
    if form == Form::Bf16 {
        list.extend(vision_tensors(&mut rng, D));
        return write_files(ck, &list, &config_json(form));
    }
    list.extend(packed_vision());
    let ck = write_files(ck, &list, &config_json(form))?;
    let says = json!({"format": "a test fixture", "language_model": layout(Some(MODULES)), "vision_encoder": {"int4_affine": {"group_size": 32}}});
    write(&ck, LAYOUT_FILE, says.to_string().as_bytes())?;
    Ok(ck)
}

fn write(ck: &Path, name: &str, bytes: &[u8]) -> Result<(), FormatError> {
    let p = ck.join(name);
    std::fs::write(&p, bytes).map_err(|e| FormatError::io(p.display(), e))
}

fn drafter_tensors(draw: &mut Draw) {
    use drafter as r;
    draw.matrix("fc".into(), D, r::TAPS.len() * D, 1.0);
    draw.plain("hidden_norm.weight".into(), &[D], 1.0, 0.1);
    draw.plain("norm.weight".into(), &[D], 1.0, 0.1);
    for l in 0..r::LAYERS {
        let n = |s: &str| format!("layers.{l}.{s}");
        draw.plain(n("input_layernorm.weight"), &[D], 1.0, 0.1);
        draw.plain(n("post_attention_layernorm.weight"), &[D], 1.0, 0.1);
        for conv in ["attention_conv", "mlp_conv"] {
            // Kernels of a row's own, over ones that let most of the row through.
            draw.plain(n(&format!("{conv}.kernel_projection.weight")), &[2 * r::CONV_TAPS * D / r::CONV_GROUP, D], 0.0, 0.3 / (D as f32).sqrt());
            let base = (0..2 * r::CONV_TAPS).flat_map(|t| normal(&mut draw.rng, D, if t % r::CONV_TAPS == 0 { 0.8 } else { 0.3 }, 0.2)).collect::<Vec<_>>();
            put(&mut draw.list, n(&format!("{conv}.base_kernel")), &[2, r::CONV_TAPS, D], &base);
        }
        let (q, kv) = (r::Q_HEADS * HEAD_DIM, r::KV_HEADS * HEAD_DIM);
        for (name, rows, k, gain) in [("q_proj", q, D, 1.0), ("k_proj", kv, D, 1.0), ("v_proj", kv, D, 1.0), ("o_proj", D, q, 1.5)] {
            draw.matrix(n(&format!("self_attn.{name}")), rows, k, gain);
        }
        draw.plain(n("self_attn.q_norm.weight"), &[HEAD_DIM], 1.5, 0.2);
        draw.plain(n("self_attn.k_norm.weight"), &[HEAD_DIM], 1.2, 0.2);
        for (name, rows, k, gain) in [("gate_proj", HIDDEN, D, 1.0), ("up_proj", HIDDEN, D, 1.0), ("down_proj", D, HIDDEN, 1.5)] {
            draw.matrix(n(&format!("mlp.{name}")), rows, k, gain);
        }
    }
    // What a token says of the next weighs about as much as what the head says of it.
    draw.plain("candidate_selector.hidden_projection.weight".into(), &[r::RANK, D], 0.0, 1.0 / (D as f32).sqrt());
    draw.plain("candidate_selector.predecessor_codebook".into(), &[VOCAB, r::RANK], 0.0, 1.0);
    draw.plain("candidate_selector.successor_codebook".into(), &[VOCAB, r::RANK], 0.0, 3.0);
}

/// Matrices that the drafter's release has as 4-bit codes.
pub const DRAFTER_MODULES: usize = 1 + 7 * drafter::LAYERS;

pub fn drafter_config_json(form: Form) -> String {
    use drafter as r;
    let mut c = json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": D, "intermediate_size": HIDDEN,
        "num_hidden_layers": r::LAYERS, "num_attention_heads": r::Q_HEADS, "num_key_value_heads": r::KV_HEADS, "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500_000.0, "rope_type": "default"}, "vocab_size": VOCAB,
        "max_position_embeddings": MAX_POSITION, "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false,
        "is_causal": false, "num_target_layers": LAYERS, "bos_token_id": BOS, "eos_token_id": EOS, "pad_token_id": 500,
        "dflash_config": {"block_size": r::BLOCK, "mask_token_id": r::MASK, "target_layer_ids": r::TAPS, "conv_kernel_size": r::CONV_TAPS,
            "conv_group_size": r::CONV_GROUP, "selector_rank": r::RANK, "selector_top_k": r::TOP_K},
        "dtype": "bfloat16", "sliding_window": r::WINDOW, "use_sliding_window": true, "max_window_layers": r::LAYERS,
        "layer_types": vec!["sliding_attention"; r::LAYERS], "use_cache": false,
    });
    if form == Form::Int4 {
        c["quantization_config"] = quantization_config();
    }
    serde_json::to_string_pretty(&c).unwrap()
}

/// Writes the drafter's checkpoint of `seed` under `dir` and returns its directory.
pub fn write_drafter(dir: &Path, seed: u64, form: Form) -> Result<PathBuf, FormatError> {
    let mut draw = Draw { rng: Rng::new(seed ^ 0xDF1A_5402), form, list: vec![] };
    drafter_tensors(&mut draw);
    let ck = dir.join(if form == Form::Int4 { "tiny-dflash2-int4" } else { "tiny-dflash2-bf16" });
    std::fs::create_dir_all(&ck).map_err(|e| FormatError::io(ck.display(), e))?;
    write(&ck, "model.safetensors", &safetensors::encode(&draw.list))?;
    write(&ck, "config.json", drafter_config_json(form).as_bytes())?;
    if form == Form::Int4 {
        write(&ck, LAYOUT_FILE, layout(None).to_string().as_bytes())?;
    }
    Ok(ck)
}

/// Converts the INT4 checkpoint of `seed`, with its drafter's or without (recipe `packed-int4`,
/// reproducible, verified). Returns the directory of the model's checkpoint and the report.
pub fn build_artifact(dir: &Path, seed: u64, favourites: Favourites, with_drafter: bool) -> Result<(PathBuf, ConvertReport), FormatError> {
    let ck = write_checkpoint(dir, seed, favourites, Form::Int4)?;
    let mut o = ConvertOptions::new(&ck, dir.join(format!("tiny-muse{}-packed{}.splug", favourites.tag(), if with_drafter { "-dflash2" } else { "" })));
    o.drafter = with_drafter.then(|| write_drafter(dir, seed, Form::Int4)).transpose()?;
    o.recipe = RecipeId::PACKED_INT4;
    o.reproducible = true;
    o.force = true;
    o.threads = Some(2);
    let report = convert(&o)?;
    Ok((ck, report))
}

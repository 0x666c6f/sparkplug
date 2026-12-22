//! The tiny dense fixture (ADR-011's `dense` runtime profile): a seeded, scaled-down dense GQA
//! checkpoint of the Llama-3 / Mistral-dense family in either of its two layouts
//! ([`SourceLayout`]), so the dense inventory and converter produce the `tiny_dense` artifact
//! (arch `0x8000_0002`, recipe `int4`). Nothing binary is committed: tests generate it.
//!
//! Every INT4 weight sits on its INT4-g32 grid — per group of 32 a power-of-two scale, a zero point
//! in 6..=9 and codes that reach both 0 and 15 — so the converter recovers each weight exactly
//! (every tensor is `lossless_from_source`), and [`oracle_logits`], a textbook forward pass in f64
//! over the *source* checkpoint, is a reference for the engine that owes nothing to the converter's
//! row permutation or to any kernel.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::numerics::f32_to_bf16;
use sparkplug_core::RecipeId;

use super::{tekken_json, Rng, D, HIDDEN, VOCAB};
use crate::convert::dense::{rope_source_row, SourceLayout};
use crate::convert::safetensors::{self, Checkpoint};
use crate::convert::{convert, ConvertOptions, ConvertReport};
use crate::FormatError;

pub const LAYERS: usize = 3;
pub const Q_HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 16;
pub const ROPE_THETA: f64 = 10_000.0;
pub const NORM_EPS: f64 = 1e-5;
pub const MAX_POSITION: usize = 4096;

/// The rotation of a [`Variant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeKind {
    /// θ = 10,000, unscaled: also what a reader that misses the parameters falls back to, so this
    /// one cannot show whether they were read.
    #[default]
    Plain,
    /// θ = 1,000,000, unscaled.
    Theta1M,
    /// Llama 3.1's scaling (factor 8, frequency factors 1 and 4, an original context of 8192): of
    /// the 8 frequencies of a 16-wide head, 6 are kept, one is blended and one divided.
    Llama3,
    /// YaRN over θ = 1,000,000: factor 16 from an original context of 256, betas 4 and 1, and the
    /// attention factor those imply, `0.1 · ln 16 + 1`. Two frequencies are kept, one is blended.
    Yarn,
    /// The same without an attention factor (Mistral's `apply_scale: false`).
    YarnUnscaled,
}

impl RopeKind {
    pub fn theta(self) -> f64 {
        match self {
            RopeKind::Plain | RopeKind::Llama3 => ROPE_THETA,
            RopeKind::Theta1M | RopeKind::Yarn | RopeKind::YarnUnscaled => 1_000_000.0,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            RopeKind::Plain => "",
            RopeKind::Theta1M => "-theta1m",
            RopeKind::Llama3 => "-llama3",
            RopeKind::Yarn => "-yarn",
            RopeKind::YarnUnscaled => "-yarn-unscaled",
        }
    }

    /// The scaling in transformers' names; null without one.
    fn hf(self) -> Value {
        match self {
            RopeKind::Plain | RopeKind::Theta1M => Value::Null,
            RopeKind::Llama3 => {
                json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
            }
            RopeKind::Yarn => json!({"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 256, "beta_fast": 4.0, "beta_slow": 1.0}),
            // As Ministral 3 writes it: the two mscales cancel.
            RopeKind::YarnUnscaled => json!({"rope_type": "yarn", "type": "yarn", "factor": 16.0, "original_max_position_embeddings": 256,
                "beta_fast": 4.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0}),
        }
    }
}

/// How a `config.json` spells the rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConfigStyle {
    /// transformers 4: `rope_theta` and `rope_scaling` at the top level.
    #[default]
    V4,
    /// transformers 5: both inside `rope_parameters`, nothing at the top level.
    V5,
}

/// Which checkpoint [`write_checkpoint`] writes. The same seed gives the same model in every
/// layout and spelling: all of them convert to the same payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Variant {
    /// Mistral's consolidated layout (interleaved RoPE rows) or Hugging Face's (rotate-half).
    pub layout: SourceLayout,
    /// The head is the embedding table: the checkpoint has no head tensor.
    pub tied: bool,
    pub rope: RopeKind,
    /// The spelling of `config.json`; a consolidated checkpoint has Mistral's own.
    pub style: ConfigStyle,
}

impl Variant {
    pub const NATIVE: Variant = Variant { layout: SourceLayout::Consolidated, tied: false, rope: RopeKind::Plain, style: ConfigStyle::V4 };
    pub const HF: Variant = Variant { layout: SourceLayout::Hf, ..Variant::NATIVE };

    /// The variant in the other layout.
    pub fn with_layout(self, layout: SourceLayout) -> Variant {
        Variant { layout, ..self }
    }

    /// A file-name tag, e.g. `hf-tied-llama3`.
    pub fn tag(&self) -> String {
        let layout = match (self.layout, self.style) {
            (SourceLayout::Consolidated, _) => "native",
            (SourceLayout::Hf, ConfigStyle::V4) => "hf",
            (SourceLayout::Hf, ConfigStyle::V5) => "hf5",
            (SourceLayout::MuseGlimmer | SourceLayout::MusePacked, _) => "muse",
        };
        format!("{layout}{}{}", if self.tied { "-tied" } else { "" }, self.rope.tag())
    }
}

/// Mean of `(code − zero point)²` over uniform codes and zero points in 6..=9: 21.25 + 2.25.
const STEP_VARIANCE: f32 = 23.5;

/// A `[n, k]` matrix on the INT4-g32 grid whose rows have a gain near `gain` (weights of standard
/// deviation about `gain / √k`).
pub(super) fn grid_matrix(rng: &mut Rng, n: usize, k: usize, gain: f32) -> Vec<f32> {
    let step = gain / (k as f32).sqrt() / STEP_VARIANCE.sqrt();
    let e = step.log2().round() as i32;
    let mut w = vec![0f32; n * k];
    for row in w.chunks_mut(k) {
        for group in row.chunks_mut(32) {
            let scale = 2f32.powi(e - (rng.next_u64() % 2) as i32);
            let zp = 6 + (rng.next_u64() % 4) as i32;
            let mut codes: [i32; 32] = std::array::from_fn(|_| (rng.next_u64() % 16) as i32);
            // The group spans exactly 15 steps, so the quantizer's scale is this one.
            let lo = (rng.next_u64() % 32) as usize;
            let hi = (lo + 1 + (rng.next_u64() % 31) as usize) % 32;
            (codes[lo], codes[hi]) = (0, 15);
            for (x, c) in group.iter_mut().zip(codes) {
                *x = (c - zp) as f32 * scale;
            }
        }
    }
    w
}

fn norm_weight(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| sparkplug_core::numerics::round_bf16(1.0 + 0.1 * rng.normal())).collect()
}

pub(super) fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect()
}

/// One block's weights in the artifact's convention (rotate-half q and k rows).
struct Block {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w1: Vec<f32>,
    w3: Vec<f32>,
    w2: Vec<f32>,
}

struct Model {
    blocks: Vec<Block>,
    norm: Vec<f32>,
    embed: Vec<f32>,
    head: Vec<f32>,
}

/// The model of `seed`, whatever the variant writes of it (the head is drawn even when tied, so
/// the other weights do not depend on the variant).
fn model(seed: u64) -> Model {
    let mut rng = Rng::new(seed ^ 0xDE45_E000);
    let (q, kv) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let blocks = (0..LAYERS)
        .map(|_| Block {
            attn_norm: norm_weight(&mut rng, D),
            wq: grid_matrix(&mut rng, q, D, 1.0),
            wk: grid_matrix(&mut rng, kv, D, 1.0),
            wv: grid_matrix(&mut rng, kv, D, 1.0),
            wo: grid_matrix(&mut rng, D, q, 1.0),
            ffn_norm: norm_weight(&mut rng, D),
            w1: grid_matrix(&mut rng, HIDDEN, D, 1.0),
            w3: grid_matrix(&mut rng, HIDDEN, D, 1.0),
            w2: grid_matrix(&mut rng, D, HIDDEN, 1.0),
        })
        .collect();
    let norm = norm_weight(&mut rng, D);
    // Unit-variance embeddings; a head with logits of standard deviation about 3.
    let embed = grid_matrix(&mut rng, VOCAB, D, (D as f32).sqrt());
    let head = grid_matrix(&mut rng, VOCAB, D, 3.0);
    Model { blocks, norm, embed, head }
}

/// The rows of `w` (`[heads · HEAD_DIM, k]`, rotate-half) in a consolidated checkpoint's order:
/// the inverse of the converter's permutation, so converting gives `w` back.
fn interleave(w: &[f32], k: usize) -> Vec<f32> {
    let rows = w.len() / k;
    let mut out = vec![0f32; w.len()];
    for r in 0..rows {
        let s = rope_source_row(r as u64, rows as u64, HEAD_DIM as u64) as usize;
        out[s * k..(s + 1) * k].copy_from_slice(&w[r * k..(r + 1) * k]);
    }
    out
}

pub fn params_json(v: Variant) -> String {
    let mut p = json!({
        "sparkplug_arch": "tiny_dense",
        "dim": D, "n_layers": LAYERS, "head_dim": HEAD_DIM, "hidden_dim": HIDDEN,
        "n_heads": Q_HEADS, "n_kv_heads": KV_HEADS, "norm_eps": NORM_EPS, "vocab_size": VOCAB,
        "rope_theta": v.rope.theta(), "max_position_embeddings": MAX_POSITION, "tied_embeddings": v.tied,
    });
    match v.rope {
        RopeKind::Plain | RopeKind::Theta1M => {}
        // Mistral has no name for it; the converter reads its own.
        RopeKind::Llama3 => p["rope_scaling"] = v.rope.hf(),
        // As Devstral 2 and Ministral 3 write it.
        RopeKind::Yarn | RopeKind::YarnUnscaled => {
            p["yarn"] = json!({"original_max_position_embeddings": 256, "factor": 16, "apply_scale": v.rope == RopeKind::Yarn, "beta": 4, "alpha": 1})
        }
    }
    serde_json::to_string_pretty(&p).unwrap()
}

pub fn config_json(v: Variant) -> String {
    let mut c = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "sparkplug_arch": "tiny_dense",
        "hidden_size": D, "num_hidden_layers": LAYERS, "head_dim": HEAD_DIM, "intermediate_size": HIDDEN,
        "num_attention_heads": Q_HEADS, "num_key_value_heads": KV_HEADS, "rms_norm_eps": NORM_EPS, "vocab_size": VOCAB,
        "max_position_embeddings": MAX_POSITION, "tie_word_embeddings": v.tied, "hidden_act": "silu",
        "attention_bias": false, "mlp_bias": false, "bos_token_id": 1, "eos_token_id": 2,
    });
    match v.style {
        ConfigStyle::V4 => {
            c["torch_dtype"] = json!("bfloat16");
            c["rope_theta"] = json!(v.rope.theta());
            c["rope_scaling"] = v.rope.hf();
        }
        ConfigStyle::V5 => {
            c["dtype"] = json!("bfloat16");
            let mut r = v.rope.hf();
            r["rope_theta"] = json!(v.rope.theta());
            if v.rope.hf().is_null() {
                r["rope_type"] = json!("default");
            }
            c["rope_parameters"] = r;
        }
    }
    serde_json::to_string_pretty(&c).unwrap()
}

/// Writes the checkpoint of `seed` in `variant` under `dir` (`tiny-dense-<tag>/`) and returns its
/// directory.
pub fn write_checkpoint(dir: &Path, seed: u64, variant: Variant) -> Result<PathBuf, FormatError> {
    if matches!(variant.layout, SourceLayout::MuseGlimmer | SourceLayout::MusePacked) {
        return Err(FormatError::Unsupported("Muse-Glimmer has a fixture of its own, fixture::muse".into()));
    }
    let ck = dir.join(format!("tiny-dense-{}", variant.tag()));
    std::fs::create_dir_all(&ck).map_err(|e| FormatError::io(ck.display(), e))?;
    let m = model(seed);
    let hf = variant.layout == SourceLayout::Hf;
    let mut list: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut put = |name: String, shape: &[usize], w: &[f32]| list.push((name, "BF16", shape.iter().map(|&x| x as u64).collect(), bf16_bytes(w)));
    let (q, kv) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for (l, b) in m.blocks.iter().enumerate() {
        let name = |consolidated: &str, hf_name: &str| if hf { format!("model.layers.{l}.{hf_name}") } else { format!("layers.{l}.{consolidated}") };
        let (wq, wk) = if hf { (b.wq.clone(), b.wk.clone()) } else { (interleave(&b.wq, D), interleave(&b.wk, D)) };
        put(name("attention_norm.weight", "input_layernorm.weight"), &[D], &b.attn_norm);
        put(name("attention.wq.weight", "self_attn.q_proj.weight"), &[q, D], &wq);
        put(name("attention.wk.weight", "self_attn.k_proj.weight"), &[kv, D], &wk);
        put(name("attention.wv.weight", "self_attn.v_proj.weight"), &[kv, D], &b.wv);
        put(name("attention.wo.weight", "self_attn.o_proj.weight"), &[D, q], &b.wo);
        put(name("ffn_norm.weight", "post_attention_layernorm.weight"), &[D], &b.ffn_norm);
        put(name("feed_forward.w1.weight", "mlp.gate_proj.weight"), &[HIDDEN, D], &b.w1);
        put(name("feed_forward.w3.weight", "mlp.up_proj.weight"), &[HIDDEN, D], &b.w3);
        put(name("feed_forward.w2.weight", "mlp.down_proj.weight"), &[D, HIDDEN], &b.w2);
    }
    let pick = |consolidated: &str, hf_name: &str| if hf { hf_name.to_string() } else { consolidated.to_string() };
    put(pick("norm.weight", "model.norm.weight"), &[D], &m.norm);
    put(pick("tok_embeddings.weight", "model.embed_tokens.weight"), &[VOCAB, D], &m.embed);
    if !variant.tied {
        put(pick("output.weight", "lm_head.weight"), &[VOCAB, D], &m.head);
    }
    let w = |p: &Path, b: &[u8]| std::fs::write(p, b).map_err(|e| FormatError::io(p.display(), e));
    let (shards, params, json) =
        if hf { ("model.safetensors", "config.json", config_json(variant)) } else { ("consolidated.safetensors", "params.json", params_json(variant)) };
    w(&ck.join(shards), &safetensors::encode(&list))?;
    w(&ck.join(params), json.as_bytes())?;
    w(&ck.join("tekken.json"), tekken_json().as_bytes())?;
    Ok(ck)
}

/// Generates the checkpoint of `seed` in `variant` under `dir` and converts it (recipe `int4`,
/// reproducible, verified). Returns the checkpoint directory and the report.
pub fn build_artifact(dir: &Path, seed: u64, variant: Variant) -> Result<(PathBuf, ConvertReport), FormatError> {
    let ck = write_checkpoint(dir, seed, variant)?;
    let mut o = ConvertOptions::new(&ck, dir.join(format!("tiny-dense-{}.splug", variant.tag())));
    o.recipe = RecipeId::INT4;
    o.reproducible = true;
    o.force = true;
    o.threads = Some(2);
    let report = convert(&o)?;
    Ok((ck, report))
}

pub(super) fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

pub(super) fn matvec(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// What the oracle needs to know of the model. It reads the checkpoint's own file with this reader
/// and no other: the converter's is what the oracle is there to check.
struct OracleConfig {
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    d: usize,
    vocab: usize,
    eps: f64,
    tied: bool,
    freqs: Vec<f64>,
    /// What `cos` and `sin` are multiplied by.
    rope_gain: f64,
}

impl OracleConfig {
    fn read(ck: &Checkpoint) -> Result<OracleConfig, FormatError> {
        let hf = ck.layout == SourceLayout::Hf;
        let file = if hf { "config.json" } else { "params.json" };
        let v: Value = serde_json::from_slice(&ck.file(file)?).map_err(|e| FormatError::Inventory(format!("{file}: {e}")))?;
        let int = |hf_name: &str, native: &str| -> Result<usize, FormatError> {
            let k = if hf { hf_name } else { native };
            v[k].as_u64().map(|x| x as usize).ok_or_else(|| FormatError::Inventory(format!("{file}: no {k}")))
        };
        let head_dim = int("head_dim", "head_dim")?;
        // The rotation stands in `rope_parameters` (transformers 5), else in `rope_theta` with
        // `rope_scaling`, else in `rope_theta` with Mistral's `yarn`.
        let v5 = &v["rope_parameters"];
        let (theta, scaling) = if v5.is_null() { (&v["rope_theta"], &v["rope_scaling"]) } else { (&v5["rope_theta"], v5) };
        let theta = theta.as_f64().ok_or_else(|| FormatError::Inventory(format!("{file}: no rope_theta")))?;
        let (freqs, rope_gain) = match (v["yarn"].as_object(), scaling["rope_type"].as_str()) {
            (Some(y), _) => {
                let factor = y["factor"].as_f64().unwrap();
                let gain = if y["apply_scale"].as_bool().unwrap() { 1.0 + 0.1 * factor.ln() } else { 1.0 };
                let n = |k: &str| y[k].as_f64().unwrap();
                (yarn_frequencies(head_dim, theta, factor, n("original_max_position_embeddings"), n("beta"), n("alpha")), gain)
            }
            (None, Some("yarn")) => {
                let n = |k: &str| scaling[k].as_f64();
                let factor = n("factor").unwrap();
                // mscale and mscale_all_dim are equal wherever the fixture writes them.
                let gain = if n("mscale").is_some() { 1.0 } else { 1.0 + 0.1 * factor.ln() };
                let old = n("original_max_position_embeddings").unwrap();
                (yarn_frequencies(head_dim, theta, factor, old, n("beta_fast").unwrap(), n("beta_slow").unwrap()), gain)
            }
            (None, Some("llama3")) => (llama3_frequencies(head_dim, theta, scaling), 1.0),
            (None, None | Some("default")) => ((0..head_dim / 2).map(|i| frequency(head_dim, theta, i)).collect(), 1.0),
            (None, Some(o)) => return Err(FormatError::Unsupported(format!("the oracle has no {o} RoPE"))),
        };
        Ok(OracleConfig {
            layers: int("num_hidden_layers", "n_layers")?,
            q_heads: int("num_attention_heads", "n_heads")?,
            kv_heads: int("num_key_value_heads", "n_kv_heads")?,
            head_dim,
            d: int("hidden_size", "dim")?,
            vocab: int("vocab_size", "vocab_size")?,
            eps: v[if hf { "rms_norm_eps" } else { "norm_eps" }].as_f64().unwrap(),
            tied: v[if hf { "tie_word_embeddings" } else { "tied_embeddings" }].as_bool().unwrap(),
            freqs,
            rope_gain,
        })
    }
}

pub(super) fn frequency(head_dim: usize, theta: f64, i: usize) -> f64 {
    theta.powf(-2.0 * i as f64 / head_dim as f64)
}

/// Llama 3.1's rule, by wavelength.
fn llama3_frequencies(head_dim: usize, theta: f64, p: &Value) -> Vec<f64> {
    let n = |k: &str| p[k].as_f64().unwrap();
    let (factor, lo, hi, ctx) = (n("factor"), n("low_freq_factor"), n("high_freq_factor"), n("original_max_position_embeddings"));
    let scale = |f: f64| {
        let wavelength = 2.0 * std::f64::consts::PI / f;
        if wavelength < ctx / hi {
            f
        } else if wavelength > ctx / lo {
            f / factor
        } else {
            let s = (ctx / wavelength - lo) / (hi - lo);
            (1.0 - s) * f / factor + s * f
        }
    };
    (0..head_dim / 2).map(|i| scale(frequency(head_dim, theta, i))).collect()
}

/// YaRN's rule, by rotations: pair `i` turns `ctx · f / 2π` times in the original context, which is
/// `beta` at pair `head_dim · ln(ctx / 2πβ) / 2 ln θ`.
fn yarn_frequencies(head_dim: usize, theta: f64, factor: f64, ctx: f64, fast: f64, slow: f64) -> Vec<f64> {
    let pair_at = |beta: f64| head_dim as f64 / 2.0 * (ctx / (std::f64::consts::TAU * beta)).ln() / theta.ln();
    let (from, to) = (pair_at(fast).floor().max(0.0), pair_at(slow).ceil().min(head_dim as f64 - 1.0));
    let scaled = |i: usize| if (i as f64) <= from { 0.0 } else { ((i as f64 - from) / (to - from)).min(1.0) };
    (0..head_dim / 2).map(|i| frequency(head_dim, theta, i) * (1.0 - scaled(i) + scaled(i) / factor)).collect()
}

/// Rotates one head by `pos`: pairs `(2i, 2i + 1)` (interleaved, a consolidated checkpoint's) or
/// `(i, i + head_dim / 2)` (rotate-half, Hugging Face's), with `cos` and `sin` times `gain`.
pub(super) fn rope(x: &mut [f64], pos: usize, freqs: &[f64], gain: f64, rotate_half: bool) {
    let half = x.len() / 2;
    for (i, f) in freqs.iter().enumerate() {
        let (s, c) = (pos as f64 * f).sin_cos();
        let (s, c) = (s * gain, c * gain);
        let (a, b) = if rotate_half { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x1, x2) = (x[a], x[b]);
        x[a] = x1 * c - x2 * s;
        x[b] = x2 * c + x1 * s;
    }
}

/// The logits after each of `tokens` (position `i` is `tokens[i]`), by a textbook forward pass
/// in f64 over the source checkpoint at `checkpoint`: RMSNorm, RoPE in the checkpoint's own
/// convention, causal grouped-query attention, the SwiGLU MLP (`silu(w1·x) ⊙ w3·x`), the final
/// norm and the head (the embeddings when tied). It shares nothing with the converter but the
/// SafeTensors reader: the parameters are read from the checkpoint's own file ([`OracleConfig`]).
pub fn oracle_logits(checkpoint: &Path, tokens: &[u32]) -> Result<Vec<Vec<f64>>, FormatError> {
    let ck = Checkpoint::open(checkpoint)?;
    let hf = ck.layout == SourceLayout::Hf;
    let c = OracleConfig::read(&ck)?;
    let (d, vocab, eps, hq, hkv, hd) = (c.d, c.vocab, c.eps, c.q_heads, c.kv_heads, c.head_dim);
    let t = |name: &str| -> Result<Vec<f64>, FormatError> { Ok(ck.read_f32(name)?.into_iter().map(f64::from).collect()) };
    let pick = |consolidated: &str, hf_name: &str| if hf { hf_name.to_string() } else { consolidated.to_string() };
    let mut blocks = Vec::new();
    for l in 0..c.layers {
        let name = |consolidated: &str, hf_name: &str| if hf { format!("model.layers.{l}.{hf_name}") } else { format!("layers.{l}.{consolidated}") };
        blocks.push([
            t(&name("attention_norm.weight", "input_layernorm.weight"))?,
            t(&name("attention.wq.weight", "self_attn.q_proj.weight"))?,
            t(&name("attention.wk.weight", "self_attn.k_proj.weight"))?,
            t(&name("attention.wv.weight", "self_attn.v_proj.weight"))?,
            t(&name("attention.wo.weight", "self_attn.o_proj.weight"))?,
            t(&name("ffn_norm.weight", "post_attention_layernorm.weight"))?,
            t(&name("feed_forward.w1.weight", "mlp.gate_proj.weight"))?,
            t(&name("feed_forward.w3.weight", "mlp.up_proj.weight"))?,
            t(&name("feed_forward.w2.weight", "mlp.down_proj.weight"))?,
        ]);
    }
    let final_norm = t(&pick("norm.weight", "model.norm.weight"))?;
    let embed = t(&pick("tok_embeddings.weight", "model.embed_tokens.weight"))?;
    let head = if c.tied { embed.clone() } else { t(&pick("output.weight", "lm_head.weight"))? };
    let (group, scale) = (hq / hkv, 1.0 / (hd as f64).sqrt());

    // Post-RoPE keys and values of every position, per block.
    let mut keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); blocks.len()];
    let mut values: Vec<Vec<Vec<f64>>> = vec![Vec::new(); blocks.len()];
    let mut out = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        let tok = tok as usize;
        if tok >= vocab {
            return Err(FormatError::Invalid(format!("token {tok} ≥ vocab {vocab}")));
        }
        let mut x = embed[tok * d..(tok + 1) * d].to_vec();
        for (l, [attn_norm, wq, wk, wv, wo, ffn_norm, w1, w3, w2]) in blocks.iter().enumerate() {
            let xn = rms_norm(&x, attn_norm, eps);
            let (mut q, mut k, v) = (matvec(wq, &xn), matvec(wk, &xn), matvec(wv, &xn));
            q.chunks_mut(hd).for_each(|h| rope(h, pos, &c.freqs, c.rope_gain, hf));
            k.chunks_mut(hd).for_each(|h| rope(h, pos, &c.freqs, c.rope_gain, hf));
            keys[l].push(k);
            values[l].push(v);
            let mut a = vec![0f64; hq * hd];
            for h in 0..hq {
                let (qh, g) = (&q[h * hd..(h + 1) * hd], h / group);
                let s: Vec<f64> = keys[l].iter().map(|k| qh.iter().zip(&k[g * hd..(g + 1) * hd]).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for (p, v) in e.iter().zip(&values[l]) {
                    for i in 0..hd {
                        a[h * hd + i] += p / z * v[g * hd + i];
                    }
                }
            }
            x.iter_mut().zip(matvec(wo, &a)).for_each(|(x, o)| *x += o);
            let xn = rms_norm(&x, ffn_norm, eps);
            let h: Vec<f64> = matvec(w1, &xn).into_iter().zip(matvec(w3, &xn)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            x.iter_mut().zip(matvec(w2, &h)).for_each(|(x, o)| *x += o);
        }
        out.push(matvec(&head, &rms_norm(&x, &final_norm, eps)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::int4;

    #[test]
    fn grid_weights_survive_the_int4_quantizer_exactly() {
        let mut rng = Rng::new(3);
        for (n, k, gain) in [(64, 64, 1.0), (16, 128, 1.0), (32, 64, 8.0)] {
            let w = grid_matrix(&mut rng, n, k, gain);
            let m = int4::quantize(&w, n, k);
            assert!((0..n * k).all(|i| m.value(i / k, i % k) == w[i]), "[{n}, {k}] gain {gain}");
            assert!(m.clipped.iter().all(|c| !c));
            let std = (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();
            let want = gain / (k as f32).sqrt();
            assert!(std > want / 2.5 && std < want * 2.5, "weights of standard deviation {std}, wanted about {want}");
        }
    }

    #[test]
    fn the_oracle_is_the_same_model_in_every_spelling() {
        let dir = tempfile::tempdir().unwrap();
        let tokens = [1, 300, 17, 42, 499, 2, 256];
        let logits = |v: Variant| oracle_logits(&write_checkpoint(dir.path(), 5, v).unwrap(), &tokens).unwrap();
        let apart = |a: &[Vec<f64>], b: &[Vec<f64>]| a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max);
        let mut seen: Vec<(RopeKind, Vec<Vec<f64>>)> = Vec::new();
        for rope in [RopeKind::Plain, RopeKind::Theta1M, RopeKind::Llama3, RopeKind::Yarn, RopeKind::YarnUnscaled] {
            let v = Variant { rope, tied: rope == RopeKind::Llama3, ..Variant::NATIVE };
            let a = logits(v);
            assert_eq!(a.len(), tokens.len());
            for style in [ConfigStyle::V4, ConfigStyle::V5] {
                let err = apart(&a, &logits(Variant { layout: SourceLayout::Hf, style, ..v }));
                assert!(err < 1e-9, "{v:?} and {style:?}: the spellings differ by {err}");
            }
            // Not a constant: positions see different contexts.
            assert!(a[3].iter().zip(&a[4]).any(|(x, y)| (x - y).abs() > 1e-3));
            // The rotations are different models, even over seven tokens.
            for (other, b) in &seen {
                assert!(apart(&a, b) > 0.01, "{rope:?} and {other:?} differ by {} only", apart(&a, b));
            }
            seen.push((rope, a));
        }
    }
}

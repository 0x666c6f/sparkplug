//! Dense GQA checkpoints (ADR-011's `dense` runtime profile): the Llama-3 / Mistral-dense family
//! in its two layouts.
//!
//! - **Consolidated** (Mistral's): `params.json`, `consolidated*.safetensors`, tensors named
//!   `layers.{i}.attention.wq.weight`, … `feed_forward.w{1,2,3}.weight`; RoPE pairs elements
//!   `(2i, 2i + 1)` of a head (interleaved).
//! - **Hugging Face**: `config.json`, `model*.safetensors`, tensors named
//!   `model.layers.{i}.self_attn.q_proj.weight`, … `mlp.{gate,up,down}_proj.weight`; RoPE pairs
//!   elements `(i, i + head_dim / 2)` (rotate-half).
//!
//! The artifact has one layout: rotate-half. The converter permutes the rows of each q and k head
//! of a consolidated checkpoint into it (the permutation Hugging Face's own conversion applies),
//! so both layouts of the same weights convert to the same payload. `META_PARAMS` holds the
//! canonical parameters ([`canonical_from_consolidated`], [`canonical_from_hf`]), whatever the
//! source's own file looked like.
use serde_json::{json, Value};
use sparkplug_core::ArchId;

use crate::FormatError;

/// The default context of a consolidated checkpoint whose `params.json` names none.
pub const DEFAULT_MAX_POSITION: u64 = 32_768;

/// A checkpoint's naming and RoPE convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceLayout {
    #[default]
    Consolidated,
    Hf,
}

/// RoPE frequency scaling, as the artifact applies it to the inverse frequencies.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    /// Every frequency divided by `factor`.
    Linear { factor: f64 },
    /// Llama 3.1's: long wavelengths divided by `factor`, short ones kept, a smooth blend between.
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_max_position_embeddings: f64 },
}

impl RopeScaling {
    fn from_json(v: &Value) -> Result<Option<RopeScaling>, FormatError> {
        if v.is_null() {
            return Ok(None);
        }
        let kind = v["rope_type"].as_str().or_else(|| v["type"].as_str()).unwrap_or("default");
        let num = |k: &str| v[k].as_f64().ok_or_else(|| FormatError::Inventory(format!("rope_scaling {kind}: missing {k}")));
        match kind {
            "default" => Ok(None),
            "linear" => Ok(Some(RopeScaling::Linear { factor: num("factor")? })),
            "llama3" => Ok(Some(RopeScaling::Llama3 {
                factor: num("factor")?,
                low_freq_factor: num("low_freq_factor")?,
                high_freq_factor: num("high_freq_factor")?,
                original_max_position_embeddings: num("original_max_position_embeddings")?,
            })),
            other => Err(FormatError::Unsupported(format!("rope_scaling of type {other:?} (default, linear and llama3 are)"))),
        }
    }

    fn to_json(&self) -> Value {
        match *self {
            RopeScaling::Linear { factor } => json!({"rope_type": "linear", "factor": factor}),
            RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_position_embeddings } => json!({
                "rope_type": "llama3", "factor": factor, "low_freq_factor": low_freq_factor,
                "high_freq_factor": high_freq_factor, "original_max_position_embeddings": original_max_position_embeddings,
            }),
        }
    }
}

/// What the dense inventory needs beyond the shared dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseDims {
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScaling>,
    /// The head is the embedding table (no `output.weight` / `lm_head.weight`).
    pub tied: bool,
    /// The source's layout: tensor names, and whether q and k rows are permuted. Not part of the
    /// artifact; set from the checkpoint being read.
    pub layout: SourceLayout,
}

impl DenseDims {
    /// Rows of the fused QKV projection, and the first of them that carry RoPE (q and k heads).
    pub fn qkv_rows(&self) -> (u64, u64) {
        let (q, kv) = (self.q_heads * self.head_dim, self.kv_heads * self.head_dim);
        (q + 2 * kv, q + kv)
    }
}

/// Whether a parsed `params.json` describes a dense model (no hybrid layer pattern, or a dense
/// `sparkplug_arch`).
pub fn is_dense(v: &Value) -> bool {
    matches!(v["sparkplug_arch"].as_str(), Some("tiny_dense" | "dense_gqa")) || (v["hybrid_layer_pattern"].is_null() && v["sparkplug_arch"].is_null())
}

fn int(v: &Value, k: &str, file: &str) -> Result<u64, FormatError> {
    v[k].as_u64().ok_or_else(|| FormatError::Inventory(format!("{file}: missing integer {k}")))
}

/// The context a model serves: its position limit, capped at a sliding window if it has one (the
/// artifact's attention is full, which is exact inside the window).
fn max_position(v: &Value, keys: &[&str], default: u64) -> u64 {
    let max = keys.iter().find_map(|k| v[*k].as_u64()).unwrap_or(default);
    match v["sliding_window"].as_u64() {
        Some(w) if w > 0 => max.min(w),
        _ => max,
    }
}

fn canonical(arch: &str, dims: [u64; 7], eps: f64, theta: f64, scaling: Option<RopeScaling>, max_pos: u64, tied: bool) -> Vec<u8> {
    let [dim, n_layers, head_dim, hidden_dim, n_heads, n_kv_heads, vocab_size] = dims;
    let v = json!({
        "sparkplug_arch": arch,
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "norm_eps": eps,
        "vocab_size": vocab_size,
        "rope_theta": theta,
        "rope_scaling": scaling.map(|s| s.to_json()),
        "max_position_embeddings": max_pos,
        "tied_embeddings": tied,
        "rope_layout": "rotate_half",
    });
    serde_json::to_vec_pretty(&v).expect("serialisable")
}

fn arch_name(v: &Value) -> Result<&'static str, FormatError> {
    match v["sparkplug_arch"].as_str() {
        Some("tiny_dense") => Ok("tiny_dense"),
        None | Some("dense_gqa") => Ok("dense_gqa"),
        Some(o) => Err(FormatError::Unsupported(format!("architecture {o} is not dense"))),
    }
}

/// The canonical parameters of a consolidated checkpoint's `params.json`.
pub fn canonical_from_consolidated(v: &Value) -> Result<Vec<u8>, FormatError> {
    let f = "params.json";
    for key in ["moe", "vision_encoder", "hybrid_layer_pattern"] {
        if !v[key].is_null() {
            return Err(FormatError::Unsupported(format!("{f}: `{key}`: a dense GQA checkpoint has none")));
        }
    }
    let (dim, n_heads) = (int(v, "dim", f)?, int(v, "n_heads", f)?);
    let dims = [
        dim,
        int(v, "n_layers", f)?,
        v["head_dim"].as_u64().unwrap_or(dim / n_heads.max(1)),
        int(v, "hidden_dim", f)?,
        n_heads,
        v["n_kv_heads"].as_u64().unwrap_or(n_heads),
        int(v, "vocab_size", f)?,
    ];
    let scaling = RopeScaling::from_json(&v["rope_scaling"])?;
    let max_pos = max_position(v, &["max_position_embeddings", "max_seq_len"], DEFAULT_MAX_POSITION);
    let tied = v["tied_embeddings"].as_bool().unwrap_or(false);
    Ok(canonical(arch_name(v)?, dims, v["norm_eps"].as_f64().unwrap_or(1e-5), v["rope_theta"].as_f64().unwrap_or(10_000.0), scaling, max_pos, tied))
}

/// The canonical parameters of a Hugging Face `config.json` (Llama and Mistral model types).
pub fn canonical_from_hf(json: &[u8]) -> Result<Vec<u8>, FormatError> {
    let f = "config.json";
    let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("{f}: {e}")))?;
    let model_type = v["model_type"].as_str().unwrap_or("");
    if !matches!(model_type, "llama" | "mistral") {
        return Err(FormatError::Unsupported(format!("{f}: model_type {model_type:?} (llama and mistral are dense GQA)")));
    }
    if v["attention_bias"].as_bool().unwrap_or(false) || v["mlp_bias"].as_bool().unwrap_or(false) {
        return Err(FormatError::Unsupported(format!("{f}: projection biases")));
    }
    let act = v["hidden_act"].as_str().unwrap_or("silu");
    if act != "silu" {
        return Err(FormatError::Unsupported(format!("{f}: hidden_act {act:?} (SwiGLU is silu)")));
    }
    let (dim, n_heads) = (int(&v, "hidden_size", f)?, int(&v, "num_attention_heads", f)?);
    let dims = [
        dim,
        int(&v, "num_hidden_layers", f)?,
        v["head_dim"].as_u64().unwrap_or(dim / n_heads.max(1)),
        int(&v, "intermediate_size", f)?,
        n_heads,
        v["num_key_value_heads"].as_u64().unwrap_or(n_heads),
        int(&v, "vocab_size", f)?,
    ];
    let scaling = RopeScaling::from_json(&v["rope_scaling"])?;
    let max_pos = max_position(&v, &["max_position_embeddings"], DEFAULT_MAX_POSITION);
    let tied = v["tie_word_embeddings"].as_bool().unwrap_or(false);
    Ok(canonical(arch_name(&v)?, dims, v["rms_norm_eps"].as_f64().unwrap_or(1e-5), v["rope_theta"].as_f64().unwrap_or(10_000.0), scaling, max_pos, tied))
}

/// `(arch, d_model, vocab, hidden, dense dims)` from canonical parameters.
pub fn parse(v: &Value) -> Result<(ArchId, u64, u64, u64, DenseDims), FormatError> {
    let f = "params.json";
    let arch = match arch_name(v)? {
        "tiny_dense" => ArchId::TINY_DENSE,
        _ => ArchId::DENSE_GQA,
    };
    let (dim, n_heads) = (int(v, "dim", f)?, int(v, "n_heads", f)?);
    let dd = DenseDims {
        layers: int(v, "n_layers", f)?,
        q_heads: n_heads,
        kv_heads: v["n_kv_heads"].as_u64().unwrap_or(n_heads),
        head_dim: v["head_dim"].as_u64().unwrap_or(dim / n_heads.max(1)),
        rope_theta: v["rope_theta"].as_f64().unwrap_or(10_000.0),
        rope_scaling: RopeScaling::from_json(&v["rope_scaling"])?,
        tied: v["tied_embeddings"].as_bool().unwrap_or(false),
        layout: SourceLayout::Consolidated,
    };
    if dd.layers == 0 || dd.kv_heads == 0 || dd.q_heads % dd.kv_heads != 0 || dd.head_dim % 2 != 0 || dd.layers > u16::MAX as u64 / 2 {
        return Err(FormatError::Inventory(format!("{f}: {} q heads over {} KV heads of {} in {} layers", dd.q_heads, dd.kv_heads, dd.head_dim, dd.layers)));
    }
    Ok((arch, dim, int(v, "vocab_size", f)?, int(v, "hidden_dim", f)?, dd))
}

/// The RoPE inverse frequencies `θ^(−2i / head_dim)`, scaled, in f64 rounded once to f32.
pub fn inv_freq(dd: &DenseDims) -> Vec<f32> {
    let hd = dd.head_dim as f64;
    (0..dd.head_dim / 2)
        .map(|i| {
            let f = 1.0 / dd.rope_theta.powf(2.0 * i as f64 / hd);
            let f = match dd.rope_scaling {
                None => f,
                Some(RopeScaling::Linear { factor }) => f / factor,
                Some(RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_position_embeddings: old }) => {
                    let (low_wavelen, high_wavelen) = (old / low_freq_factor, old / high_freq_factor);
                    let wavelen = 2.0 * std::f64::consts::PI / f;
                    if wavelen < high_wavelen {
                        f
                    } else if wavelen > low_wavelen {
                        f / factor
                    } else {
                        let smooth = (old / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                        (1.0 - smooth) * f / factor + smooth * f
                    }
                }
            };
            f as f32
        })
        .collect()
}

/// The source row of artifact row `row` of a consolidated checkpoint's stacked `[wq; wk; wv]`:
/// within each of the first `rope_rows` rows' heads, artifact row `j · head_dim/2 + i` is source
/// row `2i + j` (interleaved pairs to rotate-half); the v rows are in place.
pub fn rope_source_row(row: u64, rope_rows: u64, head_dim: u64) -> u64 {
    if row >= rope_rows {
        return row;
    }
    let (head, t, half) = (row / head_dim, row % head_dim, head_dim / 2);
    head * head_dim + 2 * (t % half) + t / half
}

/// Rows of the row-major `[n, k]` matrix `w` in artifact order (see [`rope_source_row`]).
pub fn permute_rope_rows(w: &[f32], k: usize, rope_rows: u64, head_dim: u64) -> Vec<f32> {
    let n = w.len() / k;
    let mut out = Vec::with_capacity(w.len());
    for r in 0..n as u64 {
        let s = rope_source_row(r, rope_rows, head_dim) as usize;
        out.extend_from_slice(&w[s * k..(s + 1) * k]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_pairs_become_rotate_half_pairs() {
        // head_dim 4: source rows (0, 1) and (2, 3) are pairs; in the artifact they are (0, 2), (1, 3).
        let rows: Vec<u64> = (0..8).map(|r| rope_source_row(r, 8, 4)).collect();
        assert_eq!(rows, vec![0, 2, 1, 3, 4, 6, 5, 7]);
        assert_eq!(rope_source_row(9, 8, 4), 9, "v rows stay");
        let w: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [6, 2]
        assert_eq!(permute_rope_rows(&w, 2, 4, 4), vec![0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 10., 11.]);
    }

    #[test]
    fn llama3_scaling_keeps_short_wavelengths_and_divides_long_ones() {
        let mut dd =
            DenseDims { layers: 1, q_heads: 1, kv_heads: 1, head_dim: 128, rope_theta: 500_000.0, rope_scaling: None, tied: false, layout: SourceLayout::Hf };
        let plain = inv_freq(&dd);
        dd.rope_scaling = Some(RopeScaling::Llama3 { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position_embeddings: 8192.0 });
        let scaled = inv_freq(&dd);
        assert_eq!(plain.len(), 64);
        assert_eq!(scaled[0], plain[0], "wavelength 2π < 2048: kept");
        assert!((scaled[63] - plain[63] / 8.0).abs() <= 1e-6 * plain[63], "the longest wavelength is divided by the factor");
        assert!(scaled.iter().zip(&plain).all(|(s, p)| s <= p && *s >= p / 8.0 * (1.0 - 1e-6)));
        dd.rope_scaling = Some(RopeScaling::Linear { factor: 2.0 });
        assert!((inv_freq(&dd)[5] - plain[5] / 2.0).abs() <= 1e-7);
    }

    #[test]
    fn both_layouts_of_one_model_have_one_canonical_form() {
        let native = json!({"dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2,
            "norm_eps": 1e-5, "vocab_size": 512, "rope_theta": 10000.0, "max_position_embeddings": 4096, "sparkplug_arch": "tiny_dense"});
        let hf = json!({"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2, "head_dim": 16, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 512, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "tie_word_embeddings": false, "hidden_act": "silu", "sparkplug_arch": "tiny_dense"});
        let a = canonical_from_consolidated(&native).unwrap();
        let b = canonical_from_hf(&serde_json::to_vec(&hf).unwrap()).unwrap();
        assert_eq!(a, b);
        let v: Value = serde_json::from_slice(&a).unwrap();
        let (arch, d, vocab, hidden, dd) = parse(&v).unwrap();
        assert_eq!((arch, d, vocab, hidden, dd.layers, dd.q_heads, dd.kv_heads, dd.head_dim, dd.tied), (ArchId::TINY_DENSE, 64, 512, 128, 2, 4, 2, 16, false));
        assert!(is_dense(&native) && is_dense(&v));
        // What the converter cannot represent is refused, not ignored.
        let mut bad = hf.clone();
        bad["attention_bias"] = json!(true);
        assert!(canonical_from_hf(&serde_json::to_vec(&bad).unwrap()).is_err());
        let mut bad = hf.clone();
        bad["model_type"] = json!("qwen2");
        assert!(canonical_from_hf(&serde_json::to_vec(&bad).unwrap()).is_err());
        let mut bad = hf.clone();
        bad["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0});
        assert!(matches!(canonical_from_hf(&serde_json::to_vec(&bad).unwrap()), Err(FormatError::Unsupported(_))));
        let mut moe = native.clone();
        moe["moe"] = json!({"num_experts": 8});
        assert!(canonical_from_consolidated(&moe).is_err());
        // A sliding window caps the context.
        let mut sw = hf;
        sw["sliding_window"] = json!(1024);
        let v: Value = serde_json::from_slice(&canonical_from_hf(&serde_json::to_vec(&sw).unwrap()).unwrap()).unwrap();
        assert_eq!(v["max_position_embeddings"], 1024);
    }
}

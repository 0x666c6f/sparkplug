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
use crate::convert::dense::{self as conv, rope_source_row, RopeScaling, SourceLayout};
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

/// Which checkpoint [`write_checkpoint`] writes. The same seed gives the same model in every
/// layout: the two layouts of one variant convert to the same payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Variant {
    /// Mistral's consolidated layout (interleaved RoPE rows) or Hugging Face's (rotate-half).
    pub layout: SourceLayout,
    /// The head is the embedding table: the checkpoint has no head tensor.
    pub tied: bool,
    /// Llama 3.1's RoPE scaling (factor 8, frequency factors 1 and 4, an original context of 8192):
    /// of the 8 frequencies of a 16-wide head, 6 are kept, one is blended and one divided.
    pub llama3_rope: bool,
}

impl Variant {
    pub const NATIVE: Variant = Variant { layout: SourceLayout::Consolidated, tied: false, llama3_rope: false };
    pub const HF: Variant = Variant { layout: SourceLayout::Hf, tied: false, llama3_rope: false };

    /// The variant in the other layout.
    pub fn with_layout(self, layout: SourceLayout) -> Variant {
        Variant { layout, ..self }
    }

    /// A file-name tag, e.g. `hf-tied-llama3`.
    pub fn tag(&self) -> String {
        let layout = match self.layout {
            SourceLayout::Consolidated => "native",
            SourceLayout::Hf => "hf",
        };
        format!("{layout}{}{}", if self.tied { "-tied" } else { "" }, if self.llama3_rope { "-llama3" } else { "" })
    }

    fn rope_scaling(&self) -> Value {
        if self.llama3_rope {
            json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
        } else {
            Value::Null
        }
    }
}

/// Mean of `(code − zero point)²` over uniform codes and zero points in 6..=9: 21.25 + 2.25.
const STEP_VARIANCE: f32 = 23.5;

/// A `[n, k]` matrix on the INT4-g32 grid whose rows have a gain near `gain` (weights of standard
/// deviation about `gain / √k`).
fn grid_matrix(rng: &mut Rng, n: usize, k: usize, gain: f32) -> Vec<f32> {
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

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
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
        "rope_theta": ROPE_THETA, "max_position_embeddings": MAX_POSITION, "tied_embeddings": v.tied,
    });
    if v.llama3_rope {
        p["rope_scaling"] = v.rope_scaling();
    }
    serde_json::to_string_pretty(&p).unwrap()
}

pub fn config_json(v: Variant) -> String {
    serde_json::to_string_pretty(&json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "sparkplug_arch": "tiny_dense",
        "hidden_size": D, "num_hidden_layers": LAYERS, "head_dim": HEAD_DIM, "intermediate_size": HIDDEN,
        "num_attention_heads": Q_HEADS, "num_key_value_heads": KV_HEADS, "rms_norm_eps": NORM_EPS,
        "vocab_size": VOCAB, "rope_theta": ROPE_THETA, "rope_scaling": v.rope_scaling(),
        "max_position_embeddings": MAX_POSITION, "tie_word_embeddings": v.tied, "hidden_act": "silu",
        "attention_bias": false, "mlp_bias": false, "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16",
    }))
    .unwrap()
}

/// Writes the checkpoint of `seed` in `variant` under `dir` (`tiny-dense-<tag>/`) and returns its
/// directory.
pub fn write_checkpoint(dir: &Path, seed: u64, variant: Variant) -> Result<PathBuf, FormatError> {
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

fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

fn matvec(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// RoPE frequencies in f64, scaled as Llama 3.1 (or linearly), written from the published rule.
fn frequencies(head_dim: usize, theta: f64, scaling: &Option<RopeScaling>) -> Vec<f64> {
    (0..head_dim / 2)
        .map(|i| {
            let f = theta.powf(-2.0 * i as f64 / head_dim as f64);
            match *scaling {
                None => f,
                Some(RopeScaling::Linear { factor }) => f / factor,
                Some(RopeScaling::Llama3 { factor, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: ctx }) => {
                    let wavelength = 2.0 * std::f64::consts::PI / f;
                    if wavelength < ctx / hi {
                        f
                    } else if wavelength > ctx / lo {
                        f / factor
                    } else {
                        let s = (ctx / wavelength - lo) / (hi - lo);
                        (1.0 - s) * f / factor + s * f
                    }
                }
            }
        })
        .collect()
}

/// Rotates one head by `pos`: pairs `(2i, 2i + 1)` (interleaved, a consolidated checkpoint's) or
/// `(i, i + head_dim / 2)` (rotate-half, Hugging Face's).
fn rope(x: &mut [f64], pos: usize, freqs: &[f64], rotate_half: bool) {
    let half = x.len() / 2;
    for (i, f) in freqs.iter().enumerate() {
        let (s, c) = (pos as f64 * f).sin_cos();
        let (a, b) = if rotate_half { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x1, x2) = (x[a], x[b]);
        x[a] = x1 * c - x2 * s;
        x[b] = x2 * c + x1 * s;
    }
}

/// The logits after each of `tokens` (position `i` is `tokens[i]`), by a textbook forward pass
/// in f64 over the source checkpoint at `checkpoint`: RMSNorm, RoPE in the checkpoint's own
/// convention, causal grouped-query attention, the SwiGLU MLP (`silu(w1·x) ⊙ w3·x`), the final
/// norm and the head (the embeddings when tied). It shares the parameter parsing with the
/// converter and nothing else.
pub fn oracle_logits(checkpoint: &Path, tokens: &[u32]) -> Result<Vec<Vec<f64>>, FormatError> {
    let ck = Checkpoint::open(checkpoint)?;
    let hf = ck.layout == SourceLayout::Hf;
    let canonical = if hf {
        conv::canonical_from_hf(&ck.file("config.json")?)?
    } else {
        let v: Value = serde_json::from_slice(&ck.file("params.json")?).map_err(|e| FormatError::Inventory(format!("params.json: {e}")))?;
        conv::canonical_from_consolidated(&v)?
    };
    let p: Value = serde_json::from_slice(&canonical).map_err(|e| FormatError::Invalid(e.to_string()))?;
    let (_, d, vocab, _, dd) = conv::parse(&p)?;
    let eps = p["norm_eps"].as_f64().unwrap_or(1e-5);
    let (hq, hkv, hd) = (dd.q_heads as usize, dd.kv_heads as usize, dd.head_dim as usize);
    let t = |name: &str| -> Result<Vec<f64>, FormatError> { Ok(ck.read_f32(name)?.into_iter().map(f64::from).collect()) };
    let pick = |consolidated: &str, hf_name: &str| if hf { hf_name.to_string() } else { consolidated.to_string() };
    let mut blocks = Vec::new();
    for l in 0..dd.layers as usize {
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
    let head = if dd.tied { embed.clone() } else { t(&pick("output.weight", "lm_head.weight"))? };
    let freqs = frequencies(hd, dd.rope_theta, &dd.rope_scaling);
    let (d, group, scale) = (d as usize, hq / hkv, 1.0 / (hd as f64).sqrt());

    // Post-RoPE keys and values of every position, per block.
    let mut keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); blocks.len()];
    let mut values: Vec<Vec<Vec<f64>>> = vec![Vec::new(); blocks.len()];
    let mut out = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        let tok = tok as usize;
        if tok >= vocab as usize {
            return Err(FormatError::Invalid(format!("token {tok} ≥ vocab {vocab}")));
        }
        let mut x = embed[tok * d..(tok + 1) * d].to_vec();
        for (l, [attn_norm, wq, wk, wv, wo, ffn_norm, w1, w3, w2]) in blocks.iter().enumerate() {
            let xn = rms_norm(&x, attn_norm, eps);
            let (mut q, mut k, v) = (matvec(wq, &xn), matvec(wk, &xn), matvec(wv, &xn));
            q.chunks_mut(hd).for_each(|h| rope(h, pos, &freqs, hf));
            k.chunks_mut(hd).for_each(|h| rope(h, pos, &freqs, hf));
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
    fn the_oracle_is_the_same_model_in_both_layouts() {
        let dir = tempfile::tempdir().unwrap();
        let tokens = [1, 300, 17, 42, 499, 2, 256];
        for v in [Variant::NATIVE, Variant { tied: true, llama3_rope: true, ..Variant::NATIVE }] {
            let a = oracle_logits(&write_checkpoint(dir.path(), 5, v).unwrap(), &tokens).unwrap();
            let b = oracle_logits(&write_checkpoint(dir.path(), 5, v.with_layout(SourceLayout::Hf)).unwrap(), &tokens).unwrap();
            assert_eq!(a.len(), tokens.len());
            let err = a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max);
            assert!(err < 1e-9, "{v:?}: the layouts differ by {err}");
            // Not a constant: positions see different contexts.
            assert!(a[3].iter().zip(&a[4]).any(|(x, y)| (x - y).abs() > 1e-3));
        }
    }
}

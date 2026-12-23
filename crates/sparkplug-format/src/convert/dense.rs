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
//! source's own file looked like. Muse-Glimmer is the same family with a block of its own and a
//! module of its own ([`super::muse`]).
//!
//! The readers are strict ([`Keys`]): a key they do not know is refused by name, and one that is
//! missing means what the reference implementation takes it to mean. RoPE has a module of its own
//! ([`Rope`]).
use serde_json::{json, Value};
use sparkplug_core::ArchId;

use super::dflash::{Drafter, Model};
use super::keys::Keys;
use super::muse::MuseBlock;
use super::rope::Rope;
use crate::FormatError;

/// The most layers of a dense model. A drafter's are numbered after them.
pub(super) const MOST_LAYERS: u64 = u16::MAX as u64 / 2;

/// The default context of a consolidated checkpoint whose `params.json` names none.
pub const DEFAULT_MAX_POSITION: u64 = 32_768;

/// A checkpoint's naming and RoPE convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceLayout {
    #[default]
    Consolidated,
    Hf,
    /// Hugging Face's for Muse-Glimmer: rotate-half too, the text model one level down.
    MuseGlimmer,
    /// The same names in its INT4 release, where a module has three tensors in the place of its
    /// `.weight` ([`super::muse_packed`]).
    MusePacked,
}

/// What the checkpoint calls the parts of one block. A list is stacked in its order.
pub struct BlockNames {
    pub attn_norm: Vec<String>,
    pub qkv: Vec<String>,
    pub wo: String,
    pub ffn_norm: Vec<String>,
    /// The SwiGLU gate.
    pub w1: String,
    /// The up projection.
    pub w3: String,
    pub w2: String,
}

/// What the checkpoint calls the tensors outside the blocks.
pub struct GlobalNames {
    pub norm: &'static str,
    pub embed: &'static str,
    pub head: &'static str,
}

impl SourceLayout {
    pub fn block(self, l: u64) -> BlockNames {
        let list = |prefix: &str, parts: &[&str]| parts.iter().map(|p| format!("{prefix}.{p}.weight")).collect::<Vec<_>>();
        match self {
            SourceLayout::Consolidated => {
                let p = format!("layers.{l}");
                BlockNames {
                    attn_norm: list(&p, &["attention_norm"]),
                    qkv: list(&p, &["attention.wq", "attention.wk", "attention.wv"]),
                    wo: format!("{p}.attention.wo.weight"),
                    ffn_norm: list(&p, &["ffn_norm"]),
                    w1: format!("{p}.feed_forward.w1.weight"),
                    w3: format!("{p}.feed_forward.w3.weight"),
                    w2: format!("{p}.feed_forward.w2.weight"),
                }
            }
            SourceLayout::Hf | SourceLayout::MuseGlimmer | SourceLayout::MusePacked => {
                let muse = self != SourceLayout::Hf;
                let p = if muse { format!("model.language_model.layers.{l}") } else { format!("model.layers.{l}") };
                let (q, k, v, g) = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj");
                BlockNames {
                    // The norm before a sublayer, then the one after it. In a Llama block
                    // `post_attention_layernorm` is the one before the MLP.
                    attn_norm: if muse { list(&p, &["input_layernorm", "post_attention_layernorm"]) } else { list(&p, &["input_layernorm"]) },
                    qkv: if muse { list(&p, &[q, k, v, g]) } else { list(&p, &[q, k, v]) },
                    wo: format!("{p}.self_attn.o_proj.weight"),
                    ffn_norm: if muse {
                        list(&p, &["pre_feedforward_layernorm", "post_feedforward_layernorm"])
                    } else {
                        list(&p, &["post_attention_layernorm"])
                    },
                    w1: format!("{p}.mlp.gate_proj.weight"),
                    w3: format!("{p}.mlp.up_proj.weight"),
                    w2: format!("{p}.mlp.down_proj.weight"),
                }
            }
        }
    }

    pub fn globals(self) -> GlobalNames {
        match self {
            SourceLayout::Consolidated => GlobalNames { norm: "norm.weight", embed: "tok_embeddings.weight", head: "output.weight" },
            SourceLayout::Hf => GlobalNames { norm: "model.norm.weight", embed: "model.embed_tokens.weight", head: "lm_head.weight" },
            SourceLayout::MuseGlimmer | SourceLayout::MusePacked => {
                GlobalNames { norm: "model.language_model.norm.weight", embed: "model.language_model.embed_tokens.weight", head: "lm_head.weight" }
            }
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
    /// ε of the RMSNorms.
    pub norm_eps: f64,
    pub rope: Rope,
    /// The head is the embedding table (no `output.weight` / `lm_head.weight`).
    pub tied: bool,
    /// Muse-Glimmer's block; `None` is the Llama block.
    pub block: Option<MuseBlock>,
    /// The drafter whose tensors the artifact has as well.
    pub drafter: Option<Drafter>,
    /// The source's layout: tensor names, and whether q and k rows are permuted. Not part of the
    /// artifact; set from the checkpoint being read.
    pub layout: SourceLayout,
}

impl DenseDims {
    /// Rows of the fused QKV projection, and the first of them that carry RoPE (q and k heads).
    /// The rows of a gate on the attention's output, one per element of it, come last.
    pub fn qkv_rows(&self) -> (u64, u64) {
        let (q, kv) = (self.q_heads * self.head_dim, self.kv_heads * self.head_dim);
        (q + 2 * kv + if self.block.is_some() { q } else { 0 }, q + kv)
    }

    /// The shape and the values of `ROPE_INV_FREQ`: `[head_dim / 2]`, and with layers that have no
    /// positions `[2, head_dim / 2]`, the second row the zeros that rotate by nothing.
    pub fn rope_table(&self) -> (Vec<u64>, Vec<f32>) {
        let (half, mut f) = (self.head_dim / 2, self.rope.inv_freq(self.head_dim));
        if !self.block.as_ref().is_some_and(MuseBlock::has_nope) {
            return (vec![half], f);
        }
        f.resize(2 * half as usize, 0.0);
        (vec![2, half], f)
    }

    /// What conversion does to the stacked q, k and v rows of the source.
    pub fn rope_rows(&self) -> RopeRows {
        RopeRows {
            rows: self.qkv_rows().1,
            head_dim: self.head_dim,
            interleaved: self.layout == SourceLayout::Consolidated,
            gain: self.rope.attention_factor() as f32,
        }
    }
}

/// The changes to the rows of a stacked q, k, v projection that RoPE asks for, to its first `rows`
/// rows (the q heads, then the k heads, `head_dim` rows each).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeRows {
    pub rows: u64,
    pub head_dim: u64,
    /// The source pairs elements `(2i, 2i + 1)` of a head: permuted to rotate-half.
    pub interleaved: bool,
    /// Multiplies every q and k row: YaRN's attention factor. The reference multiplies `cos` and
    /// `sin` by it, for q and k alike; the rotation is linear, so scaling what is rotated is the
    /// same function, and the kernels need no parameter for it.
    pub gain: f32,
}

impl RopeRows {
    /// The rows are the source's, as they are.
    pub fn is_identity(&self) -> bool {
        !self.interleaved && self.gain == 1.0
    }

    /// The source row of artifact row `row`, and what it is multiplied by.
    pub fn source(&self, row: u64) -> (u64, f32) {
        if row >= self.rows {
            return (row, 1.0);
        }
        (if self.interleaved { rope_source_row(row, self.rows, self.head_dim) } else { row }, self.gain)
    }

    /// The row-major `[n, k]` stack `w` as the artifact has it.
    pub fn apply(&self, w: &[f32], k: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w.len());
        for r in 0..(w.len() / k) as u64 {
            let (s, gain) = self.source(r);
            out.extend(w[s as usize * k..(s as usize + 1) * k].iter().map(|x| x * gain));
        }
        out
    }
}

/// Whether a parsed `params.json` describes a dense model (no hybrid layer pattern, or a dense
/// `sparkplug_arch`).
pub fn is_dense(v: &Value) -> bool {
    matches!(v["sparkplug_arch"].as_str(), Some("tiny_dense" | "dense_gqa")) || (v["hybrid_layer_pattern"].is_null() && v["sparkplug_arch"].is_null())
}

/// `[dim, n_layers, head_dim, hidden_dim, n_heads, n_kv_heads, vocab_size]`.
type Shape = [u64; 7];

pub(super) fn canonical(arch: &str, shape: Shape, eps: f64, rope: &Rope, max_pos: u64, tied: bool) -> Value {
    let [dim, n_layers, head_dim, hidden_dim, n_heads, n_kv_heads, vocab_size] = shape;
    json!({
        "sparkplug_arch": arch,
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "norm_eps": eps,
        "vocab_size": vocab_size,
        "rope_theta": rope.theta,
        "rope_scaling": rope.to_canonical(),
        "max_position_embeddings": max_pos,
        "tied_embeddings": tied,
        "rope_layout": "rotate_half",
    })
}

fn bytes(canonical: Value) -> Vec<u8> {
    serde_json::to_vec_pretty(&canonical).expect("serialisable")
}

pub(super) fn arch_name(k: &Keys) -> Result<&'static str, FormatError> {
    match k.str("sparkplug_arch")? {
        Some("tiny_dense") => Ok("tiny_dense"),
        None | Some("dense_gqa") => Ok("dense_gqa"),
        Some(o) => Err(FormatError::Unsupported(format!("architecture {o} is not dense"))),
    }
}

/// Refuses the keys of `why` a file sets: features with a name, and what they would need.
fn refuse_features(k: &Keys, why: &[(&str, &str)]) -> Result<(), FormatError> {
    match why.iter().find(|(key, _)| k.get(key).is_some()) {
        Some((key, why)) => k.refuse(format!("`{key}`: {why}")),
        None => Ok(()),
    }
}

/// The context a model serves: its position limit, capped at its shortest sliding window (the
/// artifact's attention is full, which is exact inside the window). Mistral's files give one
/// window, or a list to repeat over the layers in which `null` is a layer without one.
fn context(k: &Keys, max: u64, window_if_absent: Option<u64>) -> Result<u64, FormatError> {
    let windows: Vec<Option<u64>> = match k.get("sliding_window") {
        None if k.names().any(|n| n == "sliding_window") => vec![None],
        None => vec![window_if_absent],
        Some(Value::Array(a)) => {
            a.iter()
                .map(|w| {
                    if w.is_null() {
                        Ok(None)
                    } else {
                        w.as_u64().map(Some).ok_or_else(|| FormatError::Inventory(format!("{}: sliding_window {w}", k.what())))
                    }
                })
                .collect::<Result<_, _>>()?
        }
        Some(_) => vec![k.int("sliding_window")?],
    };
    match windows.into_iter().flatten().filter(|w| *w > 0).fold(max, u64::min) {
        0 => k.shape_error("a context of 0 tokens"),
        n => Ok(n),
    }
}

const QUANTIZED: &str = "the dense converter reads BF16 weights and quantizes them itself";

/// The canonical parameters of a consolidated checkpoint's `params.json`.
pub fn canonical_from_consolidated(v: &Value) -> Result<Vec<u8>, FormatError> {
    let k = Keys::of(v, "params.json")?;
    let none = "a dense GQA checkpoint has none";
    refuse_features(
        &k,
        &[
            ("moe", none),
            ("vision_encoder", none),
            ("hybrid_layer_pattern", none),
            ("llama_4_scaling", "attention scaled by position is not implemented"),
            ("quantization", QUANTIZED),
        ],
    )?;
    k.only(&[
        &["sparkplug_arch", "dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "norm_eps", "vocab_size"],
        &["rope_theta", "rope_scaling", "yarn", "max_position_embeddings", "max_seq_len", "tied_embeddings", "sliding_window"],
        &["model_type", "activation", "max_batch_size"],
    ])?;
    for (key, only) in [("model_type", "transformer"), ("activation", "silu")] {
        if let Some(o) = k.str(key)?.filter(|x| *x != only) {
            return k.refuse(format!("{key} {o:?} ({only} is dense GQA)"));
        }
    }
    let (dim, n_heads) = (k.need_int("dim")?, k.need_int("n_heads")?);
    let shape = [
        dim,
        k.need_int("n_layers")?,
        k.int("head_dim")?.unwrap_or(dim / n_heads.max(1)),
        k.need_int("hidden_dim")?,
        n_heads,
        k.int("n_kv_heads")?.unwrap_or(n_heads),
        k.need_int("vocab_size")?,
    ];
    let max = match k.int("max_position_embeddings")? {
        Some(m) => m,
        None => k.int("max_seq_len")?.unwrap_or(DEFAULT_MAX_POSITION),
    };
    let rope = Rope::from_consolidated(&k, max)?;
    let tied = k.flag("tied_embeddings")?.unwrap_or(false);
    Ok(bytes(canonical(arch_name(&k)?, shape, k.factor("norm_eps")?.unwrap_or(1e-5), &rope, context(&k, max, None)?, tied)))
}

/// What a `config.json` means when it leaves a key out: the defaults of transformers'
/// configuration class for its model type.
struct HfDefaults {
    eps: f64,
    max_position: u64,
    /// `None`: as many as there are q heads.
    kv_heads: Option<u64>,
    sliding_window: Option<u64>,
}

impl HfDefaults {
    fn of(model_type: &str) -> Option<HfDefaults> {
        Some(match model_type {
            "llama" => HfDefaults { eps: 1e-6, max_position: 2048, kv_heads: None, sliding_window: None },
            "mistral" => HfDefaults { eps: 1e-6, max_position: 131_072, kv_heads: Some(8), sliding_window: Some(4096) },
            // Mistral 3's text model: Mistral, with Llama-4 attention scaling that a file can switch off.
            "ministral3" => HfDefaults { eps: 1e-5, max_position: 262_144, kv_heads: Some(8), sliding_window: None },
            _ => return None,
        })
    }
}

/// Keys of a `config.json` that say how a model was trained, saved, or is to be sampled from.
pub(crate) const HF_INERT: [&str; 26] = [
    "architectures",
    "auto_map",
    "attention_dropout",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "initializer_range",
    "pretraining_tp",
    "torch_dtype",
    "dtype",
    "transformers_version",
    "use_cache",
    "max_sequence_length",
    "output_attentions",
    "output_hidden_states",
    "return_dict",
    "return_dict_in_generate",
    "id2label",
    "label2id",
    "max_length",
    "temperature",
    "top_k",
    "top_p",
    "do_sample",
    "unsloth_fixed",
    "unsloth_version",
];

/// The canonical parameters of a Hugging Face `config.json` (Llama and Mistral model types).
pub fn canonical_from_hf(json: &[u8]) -> Result<Vec<u8>, FormatError> {
    let f = "config.json";
    let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("{f}: {e}")))?;
    let k = Keys::of(&v, f)?;
    let model_type = k.str("model_type")?.unwrap_or("");
    let Some(absent) = HfDefaults::of(model_type) else {
        return k.refuse(format!("model_type {model_type:?} (llama, mistral and ministral3 are dense GQA)"));
    };
    if k.flag("attention_bias")?.unwrap_or(false) || k.flag("mlp_bias")?.unwrap_or(false) {
        return k.refuse("projection biases");
    }
    if let Some(act) = k.str("hidden_act")?.filter(|a| *a != "silu") {
        return k.refuse(format!("hidden_act {act:?} (SwiGLU is silu)"));
    }
    refuse_features(&k, &[("quantization_config", QUANTIZED), ("compression_config", QUANTIZED)])?;
    k.only(&[
        &["model_type", "sparkplug_arch", "hidden_size", "num_hidden_layers", "head_dim", "intermediate_size", "num_attention_heads"],
        &["num_key_value_heads", "vocab_size", "rms_norm_eps", "tie_word_embeddings", "hidden_act", "attention_bias", "mlp_bias"],
        &["rope_theta", "rope_scaling", "rope_parameters", "partial_rotary_factor", "original_max_position_embeddings"],
        &["max_position_embeddings", "sliding_window", "layer_types"],
        &HF_INERT,
    ])?;
    // Which layers have the window does not matter once the context is capped at it.
    if let Some(t) = k.list("layer_types")?.unwrap_or(&[]).iter().find(|t| !matches!(t.as_str(), Some("full_attention" | "sliding_attention"))) {
        return k.refuse(format!("layer type {t}"));
    }
    let (dim, n_heads) = (k.need_int("hidden_size")?, k.need_int("num_attention_heads")?);
    if model_type == "ministral3" {
        k.need_int("head_dim")?;
        if k.get("rope_parameters").is_none() && k.get("rope_scaling").is_none() {
            return k.refuse("ministral3 without `rope_parameters` means YaRN with Llama-4 attention scaling, which is not implemented");
        }
    }
    let shape = [
        dim,
        k.need_int("num_hidden_layers")?,
        k.int("head_dim")?.unwrap_or(dim / n_heads.max(1)),
        k.need_int("intermediate_size")?,
        n_heads,
        k.int("num_key_value_heads")?.or(absent.kv_heads).unwrap_or(n_heads),
        k.need_int("vocab_size")?,
    ];
    let max = k.int("max_position_embeddings")?.unwrap_or(absent.max_position);
    let rope = Rope::from_hf(&k, max)?;
    let tied = k.flag("tie_word_embeddings")?.unwrap_or(false);
    let context = context(&k, max, absent.sliding_window)?;
    Ok(bytes(canonical(arch_name(&k)?, shape, k.factor("rms_norm_eps")?.unwrap_or(absent.eps), &rope, context, tied)))
}

/// `(arch, d_model, vocab, hidden, dense dims)` from canonical parameters.
pub fn parse(v: &Value) -> Result<(ArchId, u64, u64, u64, DenseDims), FormatError> {
    let k = Keys::of(v, "params.json")?;
    let arch = match arch_name(&k)? {
        "tiny_dense" => ArchId::TINY_DENSE,
        _ => ArchId::DENSE_GQA,
    };
    k.only(&[
        &["sparkplug_arch", "dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "norm_eps", "vocab_size"],
        &["rope_theta", "rope_scaling", "rope_layout", "max_position_embeddings", "tied_embeddings"],
        &["block", "bos_token_id", "eos_token_ids", "drafter"],
    ])?;
    let (dim, n_heads) = (k.need_int("dim")?, k.need_int("n_heads")?);
    let (layers, vocab) = (k.need_int("n_layers")?, k.need_int("vocab_size")?);
    let block = k.object("block")?.map(|b| MuseBlock::from_canonical(&b, layers)).transpose()?;
    // Nothing here depends on these. A runtime has its own for what it cannot read, and they are another model's.
    k.int("bos_token_id")?;
    if let Some(id) = k.list("eos_token_ids")?.unwrap_or(&[]).iter().find(|id| !id.is_u64()) {
        return k.shape_error(format!("`eos_token_ids` holds {id}"));
    }
    if let Some(l) = k.str("rope_layout")?.filter(|l| *l != "rotate_half") {
        return k.refuse(format!("rope_layout {l:?} (the rows of an artifact are \"rotate_half\")"));
    }
    // The parameters of an artifact are read here too, and no converter has looked at those: a context of no token
    // is no model's, and neither is a norm that divides by the root of nothing.
    if k.int("max_position_embeddings")? == Some(0) {
        return k.shape_error("a context of 0 tokens");
    }
    let head_dim = k.int("head_dim")?.unwrap_or(dim / n_heads.max(1));
    let drafter = k.object("drafter")?.map(|r| Drafter::from_canonical(&r, Model { d: dim, vocab, layers, head_dim })).transpose()?;
    let dd = DenseDims {
        layers,
        q_heads: n_heads,
        kv_heads: k.int("n_kv_heads")?.unwrap_or(n_heads),
        head_dim,
        norm_eps: k.factor("norm_eps")?.unwrap_or(1e-5),
        rope: Rope::from_canonical(v)?,
        tied: k.flag("tied_embeddings")?.unwrap_or(false),
        layout: if block.is_some() { SourceLayout::MuseGlimmer } else { SourceLayout::Consolidated },
        block,
        drafter,
    };
    if dd.layers == 0 || dd.kv_heads == 0 || dd.q_heads % dd.kv_heads != 0 || dd.head_dim % 2 != 0 || dd.layers > MOST_LAYERS {
        return k.shape_error(format!("{} q heads over {} KV heads of {} in {} layers", dd.q_heads, dd.kv_heads, dd.head_dim, dd.layers));
    }
    Ok((arch, dim, vocab, k.need_int("hidden_dim")?, dd))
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

#[cfg(test)]
mod tests {
    use super::super::rope::RopeScaling;
    use super::*;

    #[test]
    fn interleaved_pairs_become_rotate_half_pairs() {
        // head_dim 4: source rows (0, 1) and (2, 3) are pairs; in the artifact they are (0, 2), (1, 3).
        let rows: Vec<u64> = (0..8).map(|r| rope_source_row(r, 8, 4)).collect();
        assert_eq!(rows, vec![0, 2, 1, 3, 4, 6, 5, 7]);
        assert_eq!(rope_source_row(9, 8, 4), 9, "v rows stay");
        let w: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [6, 2]
        let mut r = RopeRows { rows: 4, head_dim: 4, interleaved: true, gain: 1.0 };
        assert_eq!(r.apply(&w, 2), vec![0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 10., 11.]);
        // A gain is the q and k rows', whichever layout they come in.
        r.gain = 1.5;
        assert_eq!(r.apply(&w, 2), vec![0., 1.5, 6., 7.5, 3., 4.5, 9., 10.5, 8., 9., 10., 11.]);
        r.interleaved = false;
        assert_eq!(r.apply(&w, 2), vec![0., 1.5, 3., 4.5, 6., 7.5, 9., 10.5, 8., 9., 10., 11.]);
        assert!(!r.is_identity() && RopeRows { gain: 1.0, ..r }.is_identity());
    }

    fn native() -> Value {
        json!({"dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2,
            "norm_eps": 1e-5, "vocab_size": 512, "rope_theta": 10000.0, "max_position_embeddings": 4096, "sparkplug_arch": "tiny_dense"})
    }

    fn hf() -> Value {
        json!({"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2, "head_dim": 16, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 512, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "tie_word_embeddings": false, "hidden_act": "silu", "sparkplug_arch": "tiny_dense"})
    }

    /// `v` with `edits` made; a `null` edit removes the key.
    fn with(mut v: Value, edits: &[(&str, Value)]) -> Value {
        for (k, e) in edits {
            match e {
                Value::Null => drop(v.as_object_mut().unwrap().remove(*k)),
                e => v[*k] = e.clone(),
            }
        }
        v
    }

    fn from_hf(v: &Value) -> Result<Value, FormatError> {
        canonical_from_hf(&serde_json::to_vec(v).unwrap()).map(|b| serde_json::from_slice(&b).unwrap())
    }

    fn from_native(v: &Value) -> Result<Value, FormatError> {
        canonical_from_consolidated(v).map(|b| serde_json::from_slice(&b).unwrap())
    }

    /// The message of a refusal, which has to name `what`.
    fn refused(r: Result<Value, FormatError>, what: &str) {
        let m = r.map(|v| panic!("{what}: accepted as {v}")).unwrap_err().to_string();
        assert!(m.contains(what), "{what}: {m}");
    }

    #[test]
    fn both_layouts_of_one_model_have_one_canonical_form() {
        let a = canonical_from_consolidated(&native()).unwrap();
        let b = canonical_from_hf(&serde_json::to_vec(&hf()).unwrap()).unwrap();
        assert_eq!(a, b);
        let v: Value = serde_json::from_slice(&a).unwrap();
        let (arch, d, vocab, hidden, dd) = parse(&v).unwrap();
        assert_eq!((arch, d, vocab, hidden, dd.layers, dd.q_heads, dd.kv_heads, dd.head_dim, dd.tied), (ArchId::TINY_DENSE, 64, 512, 128, 2, 4, 2, 16, false));
        assert_eq!(dd.rope, Rope::plain(10_000.0));
        assert!(is_dense(&native()) && is_dense(&v));
    }

    /// Everything a file says is either in the artifact or an error.
    #[test]
    fn what_the_converter_does_not_know_is_refused_by_name() {
        for (key, value, says) in [
            ("attention_bias", json!(true), "biases"),
            ("mlp_bias", json!(true), "biases"),
            ("model_type", json!("qwen2"), "qwen2"),
            ("hidden_act", json!("gelu"), "gelu"),
            ("quantization_config", json!({"quant_method": "fp8"}), "quantization_config"),
            ("final_logit_softcapping", json!(30.0), "`final_logit_softcapping` is not known"),
            ("residual_multiplier", json!(0.22), "`residual_multiplier` is not known"),
            ("layer_types", json!(["full_attention", "linear_attention"]), "linear_attention"),
            // Values of the wrong type are not read as absent.
            ("rope_theta", json!("1e6"), "`rope_theta` is \"1e6\""),
            ("rms_norm_eps", json!("1e-5"), "`rms_norm_eps`"),
            ("num_key_value_heads", json!(2.5), "`num_key_value_heads`"),
        ] {
            refused(from_hf(&with(hf(), &[(key, value)])), says);
        }
        for (key, value, says) in [
            ("moe", json!({"num_experts": 8}), "`moe`"),
            ("vision_encoder", json!({"hidden_size": 8}), "`vision_encoder`"),
            ("quantization", json!({"qformat_weight": "fp8_e4m3"}), "`quantization`"),
            ("llama_4_scaling", json!({"beta": 0.1}), "`llama_4_scaling`"),
            ("q_lora_rank", json!(64), "`q_lora_rank` is not known"),
            ("model_type", json!("mamba"), "mamba"),
        ] {
            refused(from_native(&with(native(), &[(key, value)])), says);
        }
        // What only says how a model is trained, saved or sampled passes, and so does a null.
        let inert =
            [("architectures", json!(["LlamaForCausalLM"])), ("torch_dtype", json!("bfloat16")), ("_name_or_path", json!("x")), ("bos_token_id", json!(1))];
        let mut v = with(hf(), &inert);
        v["rope_scaling"] = Value::Null;
        v["ada_rms_norm"] = Value::Null;
        assert_eq!(from_hf(&v).unwrap(), from_hf(&hf()).unwrap());
        let nulls = with(native(), &[("head_dim", json!(16))]);
        let mut n = nulls.clone();
        n["kv_lora_rank"] = Value::Null;
        assert_eq!(from_native(&n).unwrap(), from_native(&nulls).unwrap());
    }

    /// A key a `config.json` leaves out has the value transformers gives it, not Mistral's.
    #[test]
    fn missing_keys_mean_what_transformers_takes_them_to_mean() {
        let bare = with(
            hf(),
            &[("rms_norm_eps", Value::Null), ("max_position_embeddings", Value::Null), ("num_key_value_heads", Value::Null), ("rope_theta", Value::Null)],
        );
        let v = from_hf(&bare).unwrap();
        assert_eq!((v["norm_eps"].as_f64(), v["max_position_embeddings"].as_u64(), v["n_kv_heads"].as_u64()), (Some(1e-6), Some(2048), Some(4)));
        assert_eq!(v["rope_theta"].as_f64(), Some(10_000.0));
        // Mistral's window is 4096 unless the file says otherwise, and null says otherwise.
        let mistral = with(bare, &[("model_type", json!("mistral")), ("num_key_value_heads", json!(2)), ("max_position_embeddings", json!(32768))]);
        assert_eq!(from_hf(&mistral).unwrap()["max_position_embeddings"], 4096);
        let mut open = mistral.clone();
        open["sliding_window"] = Value::Null;
        assert_eq!(from_hf(&open).unwrap()["max_position_embeddings"], 32768);
        // Mistral 3 without RoPE parameters is YaRN with position-dependent attention.
        refused(from_hf(&with(mistral, &[("model_type", json!("ministral3"))])), "ministral3");
    }

    /// The artifact's attention is full, so the context stops at the shortest window.
    #[test]
    fn sliding_windows_cap_the_context() {
        assert_eq!(from_hf(&with(hf(), &[("sliding_window", json!(1024))])).unwrap()["max_position_embeddings"], 1024);
        assert_eq!(from_hf(&with(hf(), &[("sliding_window", json!(1 << 20))])).unwrap()["max_position_embeddings"], 4096);
        // Ministral-8B's params.json: a pattern over the layers.
        let v = with(native(), &[("sliding_window", json!([null, 2048, 2048, 2048]))]);
        assert_eq!(from_native(&v).unwrap()["max_position_embeddings"], 2048);
        assert_eq!(from_native(&with(native(), &[("sliding_window", json!([null, null]))])).unwrap()["max_position_embeddings"], 4096);
        assert!(from_native(&with(native(), &[("sliding_window", json!(["x"]))])).is_err());
    }

    /// YaRN reaches the artifact twice: in the table and in the q and k rows.
    #[test]
    fn the_attention_factor_scales_the_rows_that_rotate() {
        let v = with(native(), &[("yarn", json!({"factor": 16, "original_max_position_embeddings": 256, "beta": 4, "alpha": 1}))]);
        let c = from_native(&v).unwrap();
        let dd = parse(&c).unwrap().4;
        assert!(matches!(dd.rope.scaling, Some(RopeScaling::Yarn { factor, .. }) if factor == 16.0));
        let r = dd.rope_rows();
        assert_eq!((r.rows, r.head_dim, r.interleaved), (96, 16, true));
        assert_eq!(r.gain, (0.1 * 16f64.ln() + 1.0) as f32);
        assert_eq!((r.source(1), r.source(96)), ((2, r.gain), (96, 1.0)));
    }
}

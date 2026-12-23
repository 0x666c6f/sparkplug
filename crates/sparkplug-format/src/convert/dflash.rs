//! Meta's DFlash-2 drafter for Muse-Glimmer (docs/MUSE_W7.md §4), as an optional part of the model's
//! artifact: in the 4-bit codes and the BF16 of its own INT4 release, unchanged.
//!
//! The drafter is a small transformer that proposes a block of tokens at once. It reads the output of a
//! few of the model's layers (`taps`), uses the model's embeddings and head, and has no table of its own
//! but the two of its selector. Its checkpoint is a directory of its own.
use serde_json::{json, Value};
use sparkplug_core::weights::{TensorFormat, TensorRole, LAYER_GLOBAL};

use super::dense::HF_INERT;
use super::inventory::{account, product, Builder, Dims, Planned, SecKey, Src};
use super::keys::Keys;
use super::muse_packed::{self, DRAFTER_RELEASE};
use super::rope::Rope;
use super::safetensors::Checkpoint;
use crate::FormatError;

/// `drafter.kind` of the canonical parameters.
pub const KIND: &str = "dflash2";

/// What the drafter has beyond the model's own dimensions, its vocabulary and its rotation.
#[derive(Debug, Clone, PartialEq)]
pub struct Drafter {
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub hidden: u64,
    /// ε of its norms.
    pub norm_eps: f64,
    /// By layer: the positions before a block that a row of it attends to, with its own; `None` is all.
    pub windows: Vec<Option<u64>>,
    /// The layers of the model whose outputs it reads, in the order its first matrix takes them. The last
    /// is never one: what transformers has in its place is the output of the norm behind it.
    pub taps: Vec<u64>,
    /// The token in the place of one that is not known yet.
    pub mask_token: u64,
    /// The most rows of a block it was trained for: the last token, and a mask for each draft.
    pub block: u64,
    /// Rows its convolutions reach back over, the current one included.
    pub conv_taps: u64,
    /// Groups of columns that share a weight of a row's own kernel.
    pub conv_groups: u64,
    pub selector_rank: u64,
    pub selector_top_k: u64,
}

const CANONICAL: [&str; 14] = [
    "kind",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "hidden_dim",
    "norm_eps",
    "layer_windows",
    "target_layers",
    "mask_token_id",
    "block_size",
    "conv_taps",
    "conv_groups",
    "selector",
];

impl Drafter {
    pub fn to_canonical(&self) -> Value {
        json!({
            "kind": KIND,
            "n_layers": self.layers,
            "n_heads": self.q_heads,
            "n_kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "hidden_dim": self.hidden,
            "norm_eps": self.norm_eps,
            "layer_windows": self.windows,
            "target_layers": self.taps,
            "mask_token_id": self.mask_token,
            "block_size": self.block,
            "conv_taps": self.conv_taps,
            "conv_groups": self.conv_groups,
            "selector": {"rank": self.selector_rank, "top_k": self.selector_top_k},
        })
    }

    /// Reads [`Drafter::to_canonical`]'s object, for a model of these dimensions.
    pub fn from_canonical(k: &Keys, model: Model) -> Result<Drafter, FormatError> {
        k.only(&[&CANONICAL])?;
        if k.str("kind")? != Some(KIND) {
            return k.refuse(format!("kind {} ({KIND} is the one there is)", k.get("kind").unwrap_or(&Value::Null)));
        }
        let Some(selector) = k.object("selector")? else { return k.shape_error("no `selector`") };
        selector.only(&[&["rank", "top_k"]])?;
        Drafter {
            layers: k.need_int("n_layers")?,
            q_heads: k.need_int("n_heads")?,
            kv_heads: k.need_int("n_kv_heads")?,
            head_dim: k.need_int("head_dim")?,
            hidden: k.need_int("hidden_dim")?,
            norm_eps: k.need_num("norm_eps")?,
            windows: k
                .list("layer_windows")?
                .unwrap_or(&[])
                .iter()
                .map(|v| if v.is_null() { Ok(None) } else { v.as_u64().map_or_else(|| k.shape_error(format!("layer_windows holds {v}")), |w| Ok(Some(w))) })
                .collect::<Result<_, _>>()?,
            taps: ints(k, "target_layers")?,
            mask_token: k.need_int("mask_token_id")?,
            block: k.need_int("block_size")?,
            conv_taps: k.need_int("conv_taps")?,
            conv_groups: k.need_int("conv_groups")?,
            selector_rank: selector.need_int("rank")?,
            selector_top_k: selector.need_int("top_k")?,
        }
        .checked(k, model)
    }

    /// The parameters in the `config.json` of the drafter's own checkpoint.
    fn from_config(json: &[u8], model: Model, rope: &Rope) -> Result<Drafter, FormatError> {
        let f = "the drafter's config.json";
        let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("{f}: {e}")))?;
        let c = Keys::of(&v, f)?;
        let named = c.list("architectures")?.unwrap_or(&[]);
        if named != [json!("DFlash2DraftModel")] {
            return c.refuse(format!("architectures {} (a drafter for Muse-Glimmer is a DFlash2DraftModel)", Value::from(named)));
        }
        c.only(&[
            &["model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim"],
            &["rms_norm_eps", "hidden_act", "attention_bias", "tie_word_embeddings", "vocab_size", "is_causal", "num_target_layers", "dflash_config"],
            &["rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings"],
            &["sliding_window", "use_sliding_window", "max_window_layers", "layer_types", "quantization_config"],
            &HF_INERT,
        ])?;
        if !muse_packed::declared(&c)? {
            return c.refuse(format!("no quantization_config: the drafter that goes with the INT4 release is the INT4 one, {DRAFTER_RELEASE}"));
        }
        if c.str("model_type")? != Some("qwen3") {
            return c.refuse(format!("model_type {}: its layers are qwen3's", v["model_type"]));
        }
        if let Some(act) = c.str("hidden_act")?.filter(|a| *a != "silu") {
            return c.refuse(format!("hidden_act {act:?} (SwiGLU is silu)"));
        }
        if c.flag("attention_bias")?.unwrap_or(false) || c.flag("tie_word_embeddings")?.unwrap_or(false) {
            return c.refuse("projection biases or tied embeddings");
        }
        // Left out, it means that a sliding layer is causal: another block.
        if c.flag("is_causal")? != Some(false) {
            return c.refuse("`is_causal` is not false: the rows of a block would not see those after them");
        }
        for (key, own, of_the_model) in [
            ("hidden_size", c.need_int("hidden_size")?, model.d),
            ("vocab_size", c.need_int("vocab_size")?, model.vocab),
            ("num_target_layers", c.need_int("num_target_layers")?, model.layers),
        ] {
            if own != of_the_model {
                return c.shape_error(format!("{key} is {own}, and the model's is {of_the_model}: this is another model's drafter"));
            }
        }
        let head_dim = c.need_int("head_dim")?;
        let max = c.int("max_position_embeddings")?.unwrap_or(0);
        if Rope::from_hf(&c, max)? != *rope || head_dim != model.head_dim {
            return c.refuse("it rotates its heads by other frequencies than the model does, and an artifact has one table of them");
        }
        let layers = c.need_int("num_hidden_layers")?;
        let window = if c.flag("use_sliding_window")?.unwrap_or(false) { c.int("sliding_window")? } else { None };
        let windows = c.list("layer_types")?.unwrap_or(&[]).iter().map(|t| match (t.as_str(), window) {
            (Some("full_attention"), _) => Ok(None),
            (Some("sliding_attention"), Some(w)) => Ok(Some(w)),
            (Some("sliding_attention"), None) => c.refuse("sliding_attention layers without a `sliding_window` in use"),
            _ => c.refuse(format!("layer type {t}")),
        });
        let windows = windows.collect::<Result<Vec<_>, _>>()?;

        let Some(own) = c.object("dflash_config")? else { return c.refuse("no `dflash_config`") };
        own.only(&[&["block_size", "mask_token_id", "target_layer_ids", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"]])?;
        let group = own.need_int("conv_group_size")?;
        if group == 0 || model.d % group != 0 {
            return own.shape_error(format!("conv_group_size {group} does not divide {} columns", model.d));
        }
        Drafter {
            layers,
            q_heads: c.need_int("num_attention_heads")?,
            kv_heads: c.need_int("num_key_value_heads")?,
            head_dim,
            hidden: c.need_int("intermediate_size")?,
            norm_eps: c.need_num("rms_norm_eps")?,
            windows,
            taps: ints(&own, "target_layer_ids")?,
            mask_token: own.need_int("mask_token_id")?,
            block: own.need_int("block_size")?,
            conv_taps: own.need_int("conv_kernel_size")?,
            conv_groups: model.d / group,
            selector_rank: own.need_int("selector_rank")?,
            selector_top_k: own.need_int("selector_top_k")?,
        }
        .checked(&own, model)
    }

    fn checked(self, k: &Keys, model: Model) -> Result<Drafter, FormatError> {
        let wrong = [
            (self.layers == 0 || self.layers > 64, format!("{} layers", self.layers)),
            (self.windows.len() as u64 != self.layers || self.windows.contains(&Some(0)), format!("windows {:?} for {} layers", self.windows, self.layers)),
            (
                self.kv_heads == 0 || self.q_heads % self.kv_heads != 0 || self.head_dim == 0 || self.head_dim % 2 != 0,
                format!("{} q heads over {} KV heads of {}", self.q_heads, self.kv_heads, self.head_dim),
            ),
            (
                self.taps.is_empty() || self.taps.windows(2).any(|w| w[0] >= w[1]) || self.taps.iter().any(|t| *t >= model.layers.saturating_sub(1)),
                format!("target layers {:?} of a model of {} layers", self.taps, model.layers),
            ),
            (self.mask_token >= model.vocab, format!("mask token {} in a vocabulary of {}", self.mask_token, model.vocab)),
            (self.block < 2, format!("a block of {} rows", self.block)),
            // A row then sees every row of its block, before it and after it.
            (self.windows.iter().flatten().any(|w| *w < self.block), format!("windows {:?} over blocks of {} rows", self.windows, self.block)),
            (
                self.conv_taps == 0 || self.conv_groups == 0 || model.d % self.conv_groups != 0,
                format!("{} taps in {} groups", self.conv_taps, self.conv_groups),
            ),
            (
                self.selector_rank == 0 || self.selector_top_k == 0 || self.selector_top_k > model.vocab,
                format!("a selector of rank {} over {} candidates", self.selector_rank, self.selector_top_k),
            ),
            // In the FP32 a kernel adds it in: a runtime refuses what is 0 or infinite there.
            (!((self.norm_eps as f32) > 0.0 && (self.norm_eps as f32).is_finite()), format!("a norm epsilon of {}", self.norm_eps)),
        ];
        if let Some((_, what)) = wrong.into_iter().find(|(wrong, _)| *wrong) {
            return k.shape_error(what);
        }
        // What the list of its tensors multiplies. The sides that come out of it are looked at there.
        for (what, factors) in [
            ("n_heads × head_dim", vec![self.q_heads, self.head_dim]),
            ("n_kv_heads × head_dim", vec![self.kv_heads, self.head_dim]),
            ("the rows of the kernels, 4 × conv_taps × conv_groups", vec![4, self.conv_taps, self.conv_groups]),
            ("target layers × the model's columns", vec![self.taps.len() as u64, model.d]),
        ] {
            product(&format!("{}: {what}", k.what()), &factors)?;
        }
        Ok(self)
    }

    /// Rows of the fused projection: the q heads, the k heads, the v heads.
    pub fn qkv_rows(&self) -> [u64; 3] {
        [self.q_heads, self.kv_heads, self.kv_heads].map(|h| h * self.head_dim)
    }

    /// The matrices its checkpoint holds as 4-bit codes.
    pub fn modules(&self) -> u64 {
        1 + 7 * self.layers
    }
}

/// The dimensions of the model that a drafter shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Model {
    pub d: u64,
    pub vocab: u64,
    pub layers: u64,
    pub head_dim: u64,
}

fn ints(k: &Keys, key: &str) -> Result<Vec<u64>, FormatError> {
    k.list(key)?.unwrap_or(&[]).iter().map(|v| v.as_u64().map_or_else(|| k.shape_error(format!("{key} holds {v}")), Ok)).collect()
}

/// The drafter in the checkpoint `ckpt`, for the model `dims`. Every tensor that its parameters ask for is
/// there, in its type and shape, no other is, and its codes make weights as the kernels do.
pub fn read(dims: &Dims, ckpt: &Checkpoint) -> Result<Drafter, FormatError> {
    let Some(dd) = dims.dense.as_ref().filter(|dd| dd.block.is_some()) else {
        return Err(FormatError::Unsupported("a DFlash-2 drafter is Muse-Glimmer's, and this is another model".into()));
    };
    let model = Model { d: dims.d, vocab: dims.vocab, layers: dd.layers, head_dim: dd.head_dim };
    let drafter = Drafter::from_config(&ckpt.file("config.json")?, model, &dd.rope)?;
    muse_packed::check_layout(ckpt, None, drafter.modules())?;
    let read = tensors(dims, &drafter, Some(ckpt))?.iter().flat_map(|p| p.src.dense_sources()).collect();
    account(ckpt, &read, "", &[])?;
    Ok(drafter)
}

/// The canonical parameters and the dimensions of a model, with its drafter's.
pub fn attach((params, mut dims): (Vec<u8>, Dims), drafter: &Drafter) -> Result<(Vec<u8>, Dims), FormatError> {
    let mut v: Value = serde_json::from_slice(&params).map_err(|e| FormatError::Invalid(format!("the model's parameters: {e}")))?;
    v["drafter"] = drafter.to_canonical();
    if let Some(dd) = dims.dense.as_mut() {
        dd.drafter = Some(drafter.clone());
        dims.has_mtp = true;
    }
    Ok((serde_json::to_vec_pretty(&v).expect("serialisable"), dims))
}

/// The drafter's tensors. `ckpt`, its own checkpoint, enables the source checks.
///
/// What a step applies in one launch is stacked, as the model's are; the norms and the tables of a
/// convolution before and after attention, then the MLP's.
pub fn tensors(dims: &Dims, drafter: &Drafter, ckpt: Option<&Checkpoint>) -> Result<Vec<Planned>, FormatError> {
    use TensorRole as R;
    let mut b = Builder { out: Vec::new(), ckpt };
    let (d, v, sec, r) = (dims.d, dims.vocab, SecKey::Mtp, drafter);
    let first = dims.dense.as_ref().map_or(0, |dd| dd.layers);
    let one = |name: &str, n: u64| vec![(name.to_string(), n)];
    b.packed("dflash.tap_proj".into(), R::DflashTapProj, LAYER_GLOBAL, sec, r.taps.len() as u64 * d, one("fc", d))?;
    b.raw("dflash.norms".into(), R::DflashNorms, LAYER_GLOBAL, sec, &[2, d], ["hidden_norm.weight", "norm.weight"].map(String::from).to_vec())?;
    for j in 0..r.layers {
        let (l, own) = ((first + j) as u16, |s: &str| format!("layers.{j}.{s}"));
        let n = |s: &str| format!("dflash.{j}.{s}");
        let [q, k, kv] = r.qkv_rows();
        let qkv = [("self_attn.q_proj", q), ("self_attn.k_proj", k), ("self_attn.v_proj", kv)].map(|(m, n)| (own(m), n)).to_vec();
        b.raw(n("norms"), R::DflashLayerNorms, l, sec, &[2, d], ["input_layernorm.weight", "post_attention_layernorm.weight"].map(own).to_vec())?;
        b.raw(n("conv.base"), R::DflashConvBase, l, sec, &[2, 2, r.conv_taps, d], ["attention_conv.base_kernel", "mlp_conv.base_kernel"].map(own).to_vec())?;
        let kernels = ["attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"].map(own).to_vec();
        b.raw(n("conv.kernels"), R::DflashConvProj, l, sec, &[4 * r.conv_taps * r.conv_groups, d], kernels)?;
        b.packed(n("attn.qkv"), R::DflashQkv, l, sec, d, qkv)?;
        let factors = Src::Widened(["self_attn.q_norm.weight", "self_attn.k_norm.weight"].map(own).to_vec());
        b.widened(n("attn.qk_norm"), R::DflashQkNorm, l, sec, &[2, r.head_dim], factors)?;
        b.packed(n("attn.o_proj"), R::DflashOproj, l, sec, q, vec![(own("self_attn.o_proj"), d)])?;
        b.packed(n("mlp.w1"), R::DflashW1, l, sec, d, vec![(own("mlp.gate_proj"), r.hidden)])?;
        b.packed(n("mlp.w3"), R::DflashW3, l, sec, d, vec![(own("mlp.up_proj"), r.hidden)])?;
        b.packed(n("mlp.w2"), R::DflashW2, l, sec, r.hidden, vec![(own("mlp.down_proj"), d)])?;
    }
    let selector = |s: &str| vec![format!("candidate_selector.{s}")];
    b.raw("dflash.select.hidden".into(), R::DflashSelHidden, LAYER_GLOBAL, sec, &[r.selector_rank, d], selector("hidden_projection.weight"))?;
    b.raw("dflash.select.before".into(), R::DflashSelBefore, LAYER_GLOBAL, sec, &[v, r.selector_rank], selector("predecessor_codebook"))?;
    b.raw("dflash.select.after".into(), R::DflashSelAfter, LAYER_GLOBAL, sec, &[v, r.selector_rank], selector("successor_codebook"))?;
    debug_assert_eq!(b.out.iter().filter(|p| p.format == TensorFormat::PackedInt4G256).map(|p| p.src.modules().len() as u64).sum::<u64>(), r.modules());
    Ok(b.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Muse-Glimmer-1.5-30B's.
    const MODEL: Model = Model { d: 6656, vocab: 202_048, layers: 52, head_dim: 128 };

    /// The public `config.json` of Muse-Glimmer-1.5-30B-INT4-assistant.
    fn released() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656, "intermediate_size": 19968,
            "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "vocab_size": 202048, "max_position_embeddings": 1048576,
            "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false, "is_causal": false, "num_target_layers": 52,
            "bos_token_id": 200000, "eos_token_id": [200001, 200008], "pad_token_id": 200018,
            "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2,
                "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
            "dtype": "bfloat16", "sliding_window": 2048, "use_sliding_window": true, "max_window_layers": 5,
            "layer_types": vec!["sliding_attention"; 5], "use_cache": false,
            "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256, "format": "packed",
                "packed_layout": "see packed_quant_config.json"},
        })
    }

    fn read(v: &Value) -> Result<Drafter, FormatError> {
        Drafter::from_config(v.to_string().as_bytes(), MODEL, &Rope::plain(500_000.0))
    }

    #[test]
    fn the_released_drafter() {
        let r = read(&released()).unwrap();
        assert_eq!((r.layers, r.q_heads, r.kv_heads, r.head_dim, r.hidden, r.norm_eps), (5, 32, 8, 128, 19968, 1e-5));
        assert_eq!((r.windows.clone(), r.taps.clone()), (vec![Some(2048); 5], vec![1, 13, 25, 37, 49]));
        assert_eq!((r.mask_token, r.block, r.conv_taps, r.conv_groups, r.selector_rank, r.selector_top_k), (201_818, 16, 2, 416, 256, 16));
        assert_eq!((r.qkv_rows(), r.modules()), ([4096, 1024, 1024], 36));
        let v = r.to_canonical();
        assert_eq!(Drafter::from_canonical(&Keys::of(&v, "drafter").unwrap(), MODEL).unwrap(), r);
        assert_eq!(v.as_object().unwrap().len(), CANONICAL.len());
    }

    #[test]
    fn a_drafter_the_program_would_get_wrong_is_refused_by_name() {
        let own = |key: &str, value: Value| {
            let mut v = released();
            v["dflash_config"][key] = value;
            v
        };
        let with = |key: &str, value: Value| {
            let mut v = released();
            v[key] = value;
            v
        };
        for (v, says) in [
            (with("architectures", json!(["DFlashDraftModel"])), "DFlash2DraftModel"),
            (with("quantization_config", Value::Null), "Muse-Glimmer-1.5-30B-INT4-assistant"),
            (with("model_type", json!("llama")), "model_type \"llama\""),
            (with("hidden_act", json!("gelu")), "gelu"),
            (with("attention_bias", json!(true)), "biases"),
            (with("is_causal", Value::Null), "`is_causal` is not false"),
            (with("is_causal", json!(true)), "`is_causal` is not false"),
            (with("hidden_size", json!(4096)), "hidden_size is 4096, and the model's is 6656"),
            (with("vocab_size", json!(1000)), "another model's drafter"),
            (with("num_target_layers", json!(50)), "num_target_layers is 50"),
            (with("rope_parameters", json!({"rope_theta": 10000.0, "rope_type": "default"})), "other frequencies"),
            (with("use_sliding_window", json!(false)), "without a `sliding_window`"),
            (with("layer_types", json!(["sliding_attention"])), "for 5 layers"),
            (with("input_embedding_scale", json!(2.0)), "`input_embedding_scale` is not known"),
            (own("final_logit_softcapping", json!(20.0)), "`final_logit_softcapping` is not known"),
            (own("target_layer_ids", json!([1, 13, 51])), "target layers [1, 13, 51] of a model of 52 layers"),
            (own("target_layer_ids", json!([13, 1])), "target layers [13, 1]"),
            (own("mask_token_id", json!(202048)), "mask token 202048"),
            (own("conv_group_size", json!(100)), "conv_group_size 100 does not divide 6656 columns"),
            (own("block_size", json!(1)), "a block of 1 rows"),
            (own("block_size", json!(4096)), "over blocks of 4096 rows"),
            (own("selector_top_k", json!(0)), "over 0 candidates"),
        ] {
            let m = read(&v).map(|r| panic!("{says}: accepted as {r:?}")).unwrap_err().to_string();
            assert!(m.contains(says), "{says}: {m}");
        }
        let mut v = read(&released()).unwrap().to_canonical();
        v["kind"] = json!("eagle3");
        assert!(Drafter::from_canonical(&Keys::of(&v, "drafter").unwrap(), MODEL).unwrap_err().to_string().contains("eagle3"));
    }
}

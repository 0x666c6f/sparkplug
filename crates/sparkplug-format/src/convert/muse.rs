//! Muse-Glimmer checkpoints (`model_type` `muse_glimmer`): the text backbone as a dense artifact.
//!
//! The model is a vision-language model. Its text side is dense GQA with a block of its own; with
//! `rms(x, ε) = x / √(mean(x²) + ε)`, per layer:
//!
//! ```text
//! h  = rms(embed[id], ε)                              the embeddings, normalised without a weight
//! xn = rms(h, ε) · (1 + w_in)
//! q, k, v, g = W_q·xn, W_k·xn, W_v·xn, W_g·xn
//! q, k = rms(q, ε) · q_scale, rms(k, ε)               per head, without a weight
//! q, k rotated by RoPE, or left alone (NoPE)          by layer
//! a  = attention over every position, or the last W   by layer
//! h += rms(W_o·(a ⊙ σ(g)), ε_post) · (1 + w_post)
//! m  = rms(h, ε) · (1 + w_pre_ffn)
//! h += rms(W_down·(silu(W_gate·m) ⊙ W_up·m), ε_post) · (1 + w_post_ffn)
//! logits = cap · tanh(W_head·(rms(h, ε) · w_final) · multiplier / cap)
//! ```
//!
//! The recipe `int4` folds into a table what a table can hold, so that the program launches ordinary
//! kernels: the norm weights are stored as `1 + w` ([`centered`]; the final norm's is not centred and is
//! copied), the embedding rows over their RMS ([`normed_rows`]), and the gate projection as the
//! last rows of `ATTN_QKV`. What is left for the program is the canonical `block` object
//! ([`MuseBlock`]).
//!
//! The model is released in BF16 and in INT4, and the INT4 release converts ([`check_recipe`]), with the
//! recipe `packed-int4`. That one computes nothing that BF16 would have to round: norm weights and
//! embeddings stay as they are released, and the program does the rest. What is different in the
//! release, [`muse_packed`] reads.
//!
//! The vision tower and its projector are not converted ([`VISION`]): the artifact is a text model.
use serde_json::{json, Value};
use sparkplug_core::RecipeId;

use super::dense::{arch_name, canonical, DenseDims, SourceLayout, HF_INERT, MOST_LAYERS};
use super::inventory::Dims;
use super::keys::{eos_ids, Keys};
use super::muse_packed;
use super::rope::Rope;
use crate::formats::raw::rounded_bf16;
use crate::FormatError;

/// Name prefixes of the vision tower, its adapter and its projection into the text model.
pub const VISION: [&str; 3] = ["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."];

/// `block.kind` of the canonical parameters.
pub const KIND: &str = "muse_glimmer";

/// What the block has beyond the shapes, the norm's ε and the rotation of every dense model.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseBlock {
    /// ε of the norms after attention and after the MLP.
    pub post_norm_eps: f64,
    /// Multiplies the normalised queries.
    pub q_scale: f64,
    /// By layer: the positions a query attends to, its own included; `None` is all of them.
    pub windows: Vec<Option<u64>>,
    /// By layer: whether q and k are rotated (`false` is NoPE).
    pub rotary: Vec<bool>,
    pub logit_multiplier: f64,
    pub logit_softcap: f64,
}

impl MuseBlock {
    /// Whether some layer has no positions: the artifact then stores a table of zeros for them.
    pub fn has_nope(&self) -> bool {
        self.rotary.iter().any(|r| !r)
    }

    pub fn to_canonical(&self) -> Value {
        json!({
            "kind": KIND,
            "post_norm_eps": self.post_norm_eps,
            "q_scale": self.q_scale,
            "layer_windows": self.windows,
            "layer_rotary": self.rotary,
            "logit_multiplier": self.logit_multiplier,
            "logit_softcap": self.logit_softcap,
        })
    }

    /// Reads [`MuseBlock::to_canonical`]'s object for a model of `layers` layers.
    pub fn from_canonical(b: &Keys, layers: u64) -> Result<MuseBlock, FormatError> {
        b.only(&[&["kind", "post_norm_eps", "q_scale", "layer_windows", "layer_rotary", "logit_multiplier", "logit_softcap"]])?;
        match b.str("kind")? {
            Some(KIND) => {}
            other => return b.refuse(format!("kind {other:?} ({KIND} is the one block there is besides the plain one)")),
        }
        let list = |key: &str| -> Result<&[Value], FormatError> {
            match b.list(key)?.unwrap_or(&[]) {
                l if l.len() as u64 == layers => Ok(l),
                l => b.shape_error(format!("{key} has {} entries for {layers} layers", l.len())),
            }
        };
        let window = |v: &Value| match (v, v.as_u64()) {
            (Value::Null, _) => Ok(None),
            (_, Some(w)) if w > 0 => Ok(Some(w)),
            _ => b.shape_error(format!("layer_windows holds {v}")),
        };
        MuseBlock {
            post_norm_eps: b.need_num("post_norm_eps")?,
            q_scale: b.need_num("q_scale")?,
            windows: list("layer_windows")?.iter().map(window).collect::<Result<_, _>>()?,
            rotary: list("layer_rotary")?
                .iter()
                .map(|v| v.as_bool().map_or_else(|| b.shape_error(format!("layer_rotary holds {v}")), Ok))
                .collect::<Result<_, _>>()?,
            logit_multiplier: b.need_num("logit_multiplier")?,
            logit_softcap: b.need_num("logit_softcap")?,
        }
        .checked(b)
    }

    fn checked(self, k: &Keys) -> Result<MuseBlock, FormatError> {
        let positive = [
            ("the post-norm epsilon", self.post_norm_eps),
            ("the query scale", self.q_scale),
            ("the output multiplier", self.logit_multiplier),
            ("the logit softcap", self.logit_softcap),
        ];
        // In the FP32 a kernel computes with: what is 0 or infinite there is as little a number to add, to divide
        // by or to multiply by.
        match positive.iter().find(|(_, x)| !((*x as f32) > 0.0 && (*x as f32).is_finite())) {
            Some((what, x)) => k.refuse(format!("{what} is {x} (a positive number in FP32)")),
            None => Ok(self),
        }
    }
}

/// Where the model's releases come together with a recipe. Muse-Glimmer is released in BF16 and in INT4,
/// and the INT4 codes were trained: another set of codes, made here from the BF16 weights, would be
/// another model. So the INT4 release converts, with the recipe that keeps its codes, and the BF16
/// release does not (docs/MUSE_W7.md §1). The test fixture may be quantized: nobody released it.
pub fn check_recipe(dims: &Dims, dd: &DenseDims, recipe: RecipeId) -> Result<(), FormatError> {
    let refuse = |why: String| Err(FormatError::Unsupported(why));
    match (dd.layout, recipe) {
        (SourceLayout::MusePacked, RecipeId::PACKED_INT4) => Ok(()),
        (SourceLayout::MusePacked, r) => {
            refuse(format!("recipe {} on Muse-Glimmer's INT4 release: its codes go into an artifact as they are, with the recipe packed-int4", r.name()))
        }
        (SourceLayout::MuseGlimmer, r) if r != RecipeId::INT4 || !dims.arch.is_test_fixture() => refuse(format!(
            "the checkpoint is Muse-Glimmer in BF16, and an artifact holds the model in the INT4 codes it was released with: convert the INT4 release \
             ({}). Quantizing it here would make another model",
            muse_packed::RELEASE
        )),
        (_, RecipeId::PACKED_INT4) => refuse("recipe packed-int4 keeps the codes of Muse-Glimmer's INT4 release, and this checkpoint has none".into()),
        _ => Ok(()),
    }
}

/// Whether a parsed `config.json` is Muse-Glimmer's.
pub fn is_muse(config: &Value) -> bool {
    config["model_type"].as_str().is_some_and(|t| t.starts_with("muse_glimmer"))
}

/// A number with the default transformers' `MuseGlimmerTextConfig` gives it. An explicit null is
/// not a missing key: the class refuses it, and here it could mean "without".
fn number(k: &Keys, key: &str, absent: f64) -> Result<f64, FormatError> {
    if k.get(key).is_none() && k.names().any(|n| n == key) {
        return k.refuse(format!("`{key}` is null, which the reference implementation does not accept"));
    }
    Ok(k.num(key)?.unwrap_or(absent))
}

/// A per-layer list of the file, or `absent(layer)` for each layer.
fn per_layer<T>(k: &Keys, key: &str, layers: u64, read: impl Fn(&Value) -> Option<T>, absent: impl Fn(u64) -> T) -> Result<Vec<T>, FormatError> {
    let Some(list) = k.list(key)? else { return Ok((0..layers).map(absent).collect()) };
    if list.len() as u64 != layers {
        return k.shape_error(format!("`{key}` has {} entries for {layers} layers", list.len()));
    }
    list.iter().map(|v| read(v).map_or_else(|| k.refuse(format!("`{key}` holds {v}")), Ok)).collect()
}

/// The canonical parameters of the text model of a Muse-Glimmer `config.json`, with the
/// `generation_config.json` next to it, if any.
pub fn canonical_from_config(json: &[u8], generation: Option<&[u8]>) -> Result<Vec<u8>, FormatError> {
    let f = "config.json";
    let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("{f}: {e}")))?;
    let c = Keys::of(&v, f)?;
    if c.str("model_type")? != Some("muse_glimmer") {
        return c.refuse(format!("model_type {} (muse_glimmer has the text model's parameters in text_config)", v["model_type"]));
    }
    c.only(&[
        &["model_type", "sparkplug_arch", "text_config", "tie_word_embeddings"],
        // Read by `muse_packed`: how the weights are stored, and not what the model computes.
        &["quantization_config"],
        // The vision tower's, which is left out.
        &["vision_config", "image_token_id", "video_token_id", "out_hidden_size", "projector_hidden_size", "projector_hidden_act"],
        &HF_INERT,
    ])?;
    let Some(t) = c.object("text_config")? else { return c.refuse("no `text_config`") };
    if let Some(m) = t.str("model_type")?.filter(|m| *m != "muse_glimmer_text") {
        return t.refuse(format!("model_type {m:?}"));
    }
    t.only(&[
        &["model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim"],
        &["hidden_activation", "attention_bias", "rms_norm_eps", "post_norm_eps", "max_position_embeddings", "tie_word_embeddings"],
        &["rope_parameters", "rope_scaling", "rope_theta", "layer_rope_theta", "sliding_window", "layer_types"],
        &["qk_scale_factor", "output_multiplier", "final_logit_softcapping"],
        &HF_INERT,
    ])?;
    if t.flag("attention_bias")?.unwrap_or(false) {
        return t.refuse("projection biases");
    }
    if let Some(act) = t.str("hidden_activation")?.filter(|a| *a != "silu") {
        return t.refuse(format!("hidden_activation {act:?} (SwiGLU is silu)"));
    }
    if t.flag("tie_word_embeddings")?.unwrap_or(false) || c.flag("tie_word_embeddings")?.unwrap_or(false) {
        return t.refuse("a tied head (no released Muse-Glimmer has one; the embeddings are normalised and a head's rows are not)");
    }

    let layers = t.need_int("num_hidden_layers")?;
    if layers > MOST_LAYERS {
        return t.shape_error(format!("{layers} layers"));
    }
    let shape = [
        t.need_int("hidden_size")?,
        layers,
        t.need_int("head_dim")?,
        t.need_int("intermediate_size")?,
        t.need_int("num_attention_heads")?,
        t.need_int("num_key_value_heads")?,
        t.need_int("vocab_size")?,
    ];
    let max = t.int("max_position_embeddings")?.unwrap_or(131_072);
    if max == 0 {
        return t.shape_error("a context of 0 tokens");
    }
    if t.get("rope_parameters").is_none() && t.get("rope_theta").is_none() {
        return t.refuse("no `rope_parameters`: the base of the rotation is not known");
    }
    let rope = Rope::from_hf(&t, max)?;
    if rope.attention_factor() != 1.0 {
        // Elsewhere it is folded into the q and k rows; here the norm of q and k would divide it out.
        return t.refuse("YaRN's attention factor on normalised queries and keys is not implemented");
    }

    // Every fourth layer, counted back from the last, attends to everything and has no positions.
    let global = |l: u64| (layers - 1 - l) % 4 == 0;
    let sliding = per_layer(
        &t,
        "layer_types",
        layers,
        |v| match v.as_str() {
            Some("sliding_attention") => Some(true),
            Some("full_attention") => Some(false),
            _ => None,
        },
        |l| !global(l),
    )?;
    let window = match t.int("sliding_window")? {
        Some(w) if w > 0 => Some(w),
        None if !t.names().any(|n| n == "sliding_window") => Some(2048),
        _ if sliding.contains(&true) => return t.refuse("sliding_attention layers without a `sliding_window`"),
        _ => None,
    };
    // The reference reads a layer's entry only as rotated or not, and rotates by the one base of
    // `rope_parameters`, though it documents the list as bases of their own.
    let bases = per_layer(&t, "layer_rope_theta", layers, Value::as_f64, |l| if global(l) { 0.0 } else { rope.theta })?;
    if let Some(b) = bases.iter().find(|b| **b != 0.0 && **b != rope.theta) {
        return t.refuse(format!("layer_rope_theta holds {b}, rope_parameters {}: the reference implementation rotates every layer by the latter", rope.theta));
    }
    let block = MuseBlock {
        post_norm_eps: number(&t, "post_norm_eps", 1e-8)?,
        q_scale: number(&t, "qk_scale_factor", 3.87)?,
        windows: sliding.iter().map(|s| window.filter(|_| *s)).collect(),
        rotary: bases.iter().map(|b| *b != 0.0).collect(),
        logit_multiplier: number(&t, "output_multiplier", 0.19611613513818404)?,
        logit_softcap: number(&t, "final_logit_softcapping", 20.0)?,
    }
    .checked(&t)?;

    let eps = number(&t, "rms_norm_eps", 1e-5)?;
    t.factor("rms_norm_eps")?;
    let mut p = canonical(arch_name(&c)?, shape, eps, &rope, max, false);
    p["block"] = block.to_canonical();
    p["bos_token_id"] = json!(t.int("bos_token_id")?.unwrap_or(200_000));
    p["eos_token_ids"] = json!(eos_ids(&t, generation)?);
    Ok(serde_json::to_vec_pretty(&p).expect("serialisable"))
}

/// Norm weights stored around zero, as the factors `1 + w` the model multiplies by. BF16 holds a
/// factor to within 2⁻⁸ of itself, like every activation it multiplies.
pub fn centered(w: &[f32]) -> (Vec<u8>, f32) {
    rounded_bf16(w.iter().map(|&x| 1.0 + x as f64))
}

/// Rows of `d` over their RMS: `x / √(mean(x²) + ε)`. The model normalises an embedding when it
/// looks it up and rounds the result to BF16, so the table it comes from can hold the result.
pub fn normed_rows(w: &[f32], d: usize, eps: f64) -> (Vec<u8>, f32) {
    rounded_bf16(w.chunks(d).flat_map(|row| {
        let ms = row.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / d as f64;
        let r = (ms + eps).sqrt().recip();
        row.iter().map(move |&x| x as f64 * r)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The public Muse-Glimmer-1.5-30B `config.json`, its vision tower shortened to what is read.
    fn released() -> Value {
        let layers = 0..52;
        json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"], "dtype": "bfloat16", "model_type": "muse_glimmer",
            "image_token_id": 200092, "video_token_id": 200091, "out_hidden_size": 6144, "projector_hidden_act": "gelu", "projector_hidden_size": 4096,
            "text_config": {
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 200000, "eos_token_id": 200001, "pad_token_id": 200018,
                "final_logit_softcapping": 20.0, "head_dim": 128, "hidden_activation": "silu", "hidden_size": 6656, "initializer_range": 0.02,
                "intermediate_size": 19968, "max_position_embeddings": 1048576, "model_type": "muse_glimmer_text",
                "layer_rope_theta": layers.clone().map(|i| if i % 4 == 3 { json!(0) } else { json!(500000.0) }).collect::<Vec<_>>(),
                "layer_types": layers.map(|i| if i % 4 == 3 { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
                "num_attention_heads": 32, "num_hidden_layers": 52, "num_key_value_heads": 2, "output_multiplier": 0.19611613513818404,
                "post_norm_eps": 1e-08, "qk_scale_factor": 3.87, "rms_norm_eps": 1e-05,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "sliding_window": 2048, "tie_word_embeddings": false,
                "use_cache": true, "vocab_size": 202048,
            },
            "transformers_version": "5.15.0.dev0", "vision_config": {"model_type": "muse_glimmer_vision", "num_hidden_layers": 50},
        })
    }

    fn read(v: &Value) -> Result<Value, FormatError> {
        canonical_from_config(&serde_json::to_vec(v).unwrap(), None).map(|b| serde_json::from_slice(&b).unwrap())
    }

    /// `released()` with edits to `text_config`; `None` removes the key.
    fn with(edits: &[(&str, Option<Value>)]) -> Value {
        let mut v = released();
        let t = v["text_config"].as_object_mut().unwrap();
        for (k, e) in edits {
            match e {
                None => drop(t.remove(*k)),
                Some(e) => drop(t.insert(k.to_string(), e.clone())),
            }
        }
        v
    }

    #[test]
    fn the_released_configuration() {
        let p = read(&released()).unwrap();
        let int = |k: &str| p[k].as_u64().unwrap();
        assert_eq!(["dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "vocab_size"].map(int), [6656, 52, 128, 19968, 32, 2, 202048]);
        assert_eq!((int("max_position_embeddings"), p["norm_eps"].as_f64(), p["rope_theta"].as_f64()), (1 << 20, Some(1e-5), Some(500_000.0)));
        assert_eq!((p["sparkplug_arch"].as_str(), p["tied_embeddings"].as_bool()), (Some("dense_gqa"), Some(false)));
        let (_, _, _, _, dd) = super::super::dense::parse(&p).unwrap();
        let b = dd.block.clone().unwrap();
        assert_eq!((b.post_norm_eps, b.q_scale, b.logit_multiplier, b.logit_softcap), (1e-8, 3.87, 0.19611613513818404, 20.0));
        for l in 0..52 {
            let global = l % 4 == 3;
            assert_eq!((b.windows[l], b.rotary[l]), (if global { None } else { Some(2048) }, !global), "layer {l}");
        }
        // q, k, v and the gate, 32 + 2 + 2 + 32 heads of 128; the rows of q and k are the source's.
        assert_eq!(dd.qkv_rows(), (8704, 4352));
        assert!(dd.rope_rows().is_identity() && b.has_nope());
        assert_eq!(MuseBlock::from_canonical(&Keys::of(&b.to_canonical(), "block").unwrap(), 52).unwrap(), b);
    }

    #[test]
    fn missing_keys_mean_what_the_reference_class_takes_them_to_mean() {
        let bare = with(&[
            ("layer_types", None),
            ("layer_rope_theta", None),
            ("sliding_window", None),
            ("post_norm_eps", None),
            ("qk_scale_factor", None),
            ("output_multiplier", None),
            ("final_logit_softcapping", None),
            ("rms_norm_eps", None),
            ("bos_token_id", None),
        ]);
        assert_eq!(read(&bare).unwrap(), read(&released()).unwrap());
        // The pattern counts back from the last layer: 50 layers begin with a global one.
        let p = read(&with(&[("layer_types", None), ("layer_rope_theta", None), ("num_hidden_layers", Some(json!(50)))])).unwrap();
        let rotary: Vec<bool> = p["block"]["layer_rotary"].as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect();
        assert_eq!((rotary[..6].to_vec(), rotary[49]), (vec![true, false, true, true, true, false], false));
        assert_eq!(read(&with(&[("max_position_embeddings", None)])).unwrap()["max_position_embeddings"], 131_072);
    }

    #[test]
    fn what_the_program_would_get_wrong_is_refused_by_name() {
        let mut layers = vec![json!(500000.0); 52];
        layers[7] = json!(10000.0);
        for (edits, says) in [
            (vec![("attention_bias", Some(json!(true)))], "biases"),
            (vec![("hidden_activation", Some(json!("gelu")))], "gelu"),
            (vec![("tie_word_embeddings", Some(json!(true)))], "tied head"),
            (vec![("layer_rope_theta", Some(json!(layers)))], "layer_rope_theta holds 10000"),
            (vec![("layer_rope_theta", Some(json!([500000.0])))], "1 entries for 52 layers"),
            (vec![("layer_types", Some(json!(vec!["linear_attention"; 52])))], "linear_attention"),
            (vec![("sliding_window", Some(Value::Null))], "without a `sliding_window`"),
            (vec![("final_logit_softcapping", Some(Value::Null))], "`final_logit_softcapping` is null"),
            (vec![("qk_scale_factor", Some(json!(0.0)))], "query scale is 0"),
            (vec![("rope_parameters", None)], "no `rope_parameters`"),
            (vec![("rope_parameters", Some(json!({"rope_theta": 5e5, "rope_type": "yarn", "factor": 8.0})))], "attention factor"),
            (vec![("eos_token_id", None)], "no eos_token_id"),
            (vec![("attn_temperature", Some(json!(1.5)))], "`attn_temperature` is not known"),
            (vec![("model_type", Some(json!("llama")))], "llama"),
        ] {
            let m = read(&with(&edits)).map(|v| panic!("{says}: accepted as {v}")).unwrap_err().to_string();
            assert!(m.contains(says), "{says}: {m}");
        }
        let mut v = released();
        v["speculator_config"] = json!({"layers": 2});
        assert!(read(&v).unwrap_err().to_string().contains("`speculator_config`"));
        v = released();
        v["model_type"] = json!("muse_glimmer_text");
        assert!(is_muse(&v) && read(&v).unwrap_err().to_string().contains("text_config"));
        // Without sliding layers no window is needed.
        let full = with(&[("sliding_window", Some(Value::Null)), ("layer_types", Some(json!(vec!["full_attention"; 52])))]);
        assert!(read(&full).unwrap()["block"]["layer_windows"].as_array().unwrap().iter().all(Value::is_null));
    }

    /// The released repository ends a chat turn on `<|eot|>`, which only its generation config names.
    #[test]
    fn generation_ends_where_the_generation_config_says() {
        let c = serde_json::to_vec(&released()).unwrap();
        let ids = |g: Option<&str>| {
            let p: Value = serde_json::from_slice(&canonical_from_config(&c, g.map(str::as_bytes)).unwrap()).unwrap();
            p["eos_token_ids"].clone()
        };
        assert_eq!(ids(Some(r#"{"eos_token_id": [200001, 200008], "temperature": 1.0}"#)), json!([200001, 200008]));
        assert_eq!(ids(Some(r#"{"eos_token_id": 200008}"#)), json!([200008]));
        assert_eq!((ids(Some("{}")), ids(None)), (json!([200001]), json!([200001])));
        assert!(canonical_from_config(&c, Some(br#"{"eos_token_id": ["x"]}"#)).is_err());
    }

    #[test]
    fn centred_weights_and_normed_rows() {
        // 1 + w is exact while w is a multiple of 2⁻⁷ (of 2⁻⁸ below 1), and rounds to that otherwise.
        let (b, err) = centered(&[0.0, 0.25, -0.5, 0.0078125, -0.00390625]);
        let v: Vec<f32> = b.chunks(2).map(|c| sparkplug_core::numerics::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        assert_eq!((v, err), (vec![1.0, 1.25, 0.5, 1.0078125, 0.99609375], 0.0));
        let (_, err) = centered(&[0.001, -0.3]);
        assert!(err > 0.0 && err <= 1.0 / 256.0, "{err}");
        // A row over its RMS, whatever its scale; ε keeps a zero row at zero.
        let (b, _) = normed_rows(&[3.0, -4.0, 0.03, -0.04, 0.0, 0.0], 2, 1e-12);
        let v: Vec<f32> = b.chunks(2).map(|c| sparkplug_core::numerics::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        assert_eq!(v[..2], v[2..4]);
        assert!((v[0] - 0.848_528_1).abs() < 0.003 && (v[1] + 1.131_370_9).abs() < 0.005 && v[4..] == [0.0, 0.0], "{v:?}");
    }
}

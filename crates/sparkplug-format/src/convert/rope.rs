//! RoPE parameters: the spellings checkpoints use, the one form an artifact keeps, and the inverse
//! frequencies it stands for.
//!
//! One rotation is written in at least three ways:
//!
//! - `config.json` of transformers 4: `rope_theta` and `rope_scaling` side by side;
//! - `config.json` of transformers 5: one `rope_parameters` object with the base inside, or one such
//!   object per layer type;
//! - Mistral's `params.json`: `rope_theta`, and a `yarn` object with names of its own (`beta` and
//!   `alpha` for `beta_fast` and `beta_slow`, `apply_scale`).
//!
//! All of them read as one [`Rope`]; [`Rope::to_canonical`] is what the artifact stores, and reads
//! back as the same value. A parameter that appears twice has to agree with itself, and what this
//! module cannot compute (dynamic NTK, LongRoPE, partial rotation, Llama-4 attention scaling) is
//! refused by name: a table built from the parameters that were understood would be the table of
//! another model.
//!
//! The formulae are transformers' (`modeling_rope_utils.py`), evaluated in f64 and rounded once to
//! f32; `tests/data/rope_tables.py` is an independent evaluation in decimal arithmetic.
use std::f64::consts::PI;

use serde_json::{json, Value};

use super::keys::Keys;
use crate::FormatError;

/// The base every implementation of the family falls back to when a file names none.
pub const DEFAULT_THETA: f64 = 10_000.0;

/// The most elements of a head that are read. Released models have a few hundred.
const WIDEST_HEAD: u64 = 1 << 16;

/// Refuses heads that are wider than any. The table of a rotation has an entry for each pair of a head's elements,
/// and is made before there is a tensor to hold it against.
pub(super) fn check_head(what: &str, elements: u64) -> Result<(), FormatError> {
    if elements > WIDEST_HEAD {
        return Err(FormatError::Inventory(format!("{what}: heads of {elements} elements, and at most {WIDEST_HEAD} are read")));
    }
    Ok(())
}

/// The rotation of a model: element pair `i` of a head turns by `position · inv_freq[i]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    /// The base θ.
    pub theta: f64,
    pub scaling: Option<RopeScaling>,
}

/// How the frequencies `θ^(−2i / head_dim)` are changed for a longer context.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    /// Every frequency divided by `factor`.
    Linear { factor: f64 },
    /// Llama 3.1's: long wavelengths divided by `factor`, short ones kept, a smooth blend between.
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_max_position_embeddings: f64 },
    /// YaRN: pairs that turn more than `beta_fast` times in the original context keep their
    /// frequency, pairs that turn less than `beta_slow` times have it divided by `factor`, a linear
    /// blend over the pairs between; and `cos` and `sin` are multiplied by `attention_factor`.
    Yarn {
        factor: f64,
        original_max_position_embeddings: f64,
        beta_fast: f64,
        beta_slow: f64,
        /// Round the ends of the blend outwards to whole pairs.
        truncate: bool,
        /// Resolved: the file's own, or the one its `mscale`s or `factor` imply.
        attention_factor: f64,
    },
}

const COMMON: [&str; 4] = ["rope_type", "type", "rope_theta", "partial_rotary_factor"];

/// `0.1 · mscale · ln(factor) + 1` (YaRN eq. 21), 1 when nothing is extended.
fn yarn_mscale(factor: f64, mscale: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * mscale * factor.ln() + 1.0
    }
}

/// A parameter that may stand inside a RoPE object and next to it. Readers differ in which one
/// wins, so two different values are an error.
fn agree(key: &str, inner: &Keys, outer: &Keys) -> Result<Option<f64>, FormatError> {
    match (inner.num(key)?, outer.num(key)?) {
        (Some(a), Some(b)) if a != b => outer.refuse(format!("`{key}` is {b} at the top level and {a} inside {}: which one holds?", inner.what())),
        (a, b) => Ok(a.or(b)),
    }
}

fn whole_heads(o: &Keys, partial: Option<f64>) -> Result<(), FormatError> {
    match partial {
        Some(p) if p != 1.0 => o.refuse(format!("partial_rotary_factor {p}: this family rotates whole heads")),
        _ => Ok(()),
    }
}

fn factor(o: &Keys) -> Result<f64, FormatError> {
    match o.need_num("factor")? {
        f if f >= 1.0 => Ok(f),
        f => o.refuse(format!("factor {f} (a context is extended by at least 1)")),
    }
}

impl Rope {
    pub fn plain(theta: f64) -> Rope {
        Rope { theta, scaling: None }
    }

    /// The rotation of a Hugging Face `config.json`, whichever version of transformers wrote it.
    /// `max_position` is its `max_position_embeddings`, which some scalings default to.
    pub fn from_hf(config: &Keys, max_position: u64) -> Result<Rope, FormatError> {
        let v4 = config.object("rope_scaling")?.map(|o| Rope::from_object(&o, config, max_position)).transpose()?;
        let v5 = config.object("rope_parameters")?.map(|o| Rope::from_parameters(&o, config, max_position)).transpose()?;
        match (v4, v5) {
            (Some(a), Some(b)) if a != b => config.refuse(format!("`rope_scaling` and `rope_parameters` describe different rotations: {a:?} and {b:?}")),
            (Some(r), _) | (None, Some(r)) => Ok(r),
            (None, None) => Rope::from_top_level(config),
        }
    }

    /// The rotation of a file with no RoPE object: the base alone.
    fn from_top_level(o: &Keys) -> Result<Rope, FormatError> {
        whole_heads(o, o.num("partial_rotary_factor")?)?;
        Rope::plain(o.num("rope_theta")?.unwrap_or(DEFAULT_THETA)).checked(o)
    }

    /// transformers 5's `rope_parameters`: one object, or one per layer type. The layers of this
    /// family share one table, so per-type objects have to describe the same rotation.
    fn from_parameters(o: &Keys, config: &Keys, max_position: u64) -> Result<Rope, FormatError> {
        const LAYER_TYPES: [&str; 2] = ["full_attention", "sliding_attention"];
        if !o.names().any(|k| LAYER_TYPES.contains(&k)) {
            return Rope::from_object(o, config, max_position);
        }
        o.only(&[&LAYER_TYPES])?;
        let mut one: Option<Rope> = None;
        for kind in o.names() {
            let Some(p) = o.object(kind)? else { return o.refuse(format!("`{kind}` has no RoPE parameters (layers without positions)")) };
            let r = Rope::from_object(&p, config, max_position)?;
            match &one {
                Some(first) if *first != r => return o.refuse(format!("the layer types rotate differently: {first:?} and {r:?}")),
                _ => one = Some(r),
            }
        }
        one.ok_or_else(|| FormatError::Inventory(format!("{}: empty", o.what())))
    }

    /// The rotation of Mistral's `params.json`.
    pub fn from_consolidated(params: &Keys, max_position: u64) -> Result<Rope, FormatError> {
        let Some(y) = params.object("yarn")? else {
            return match params.object("rope_scaling")? {
                Some(o) => Rope::from_object(&o, params, max_position),
                None => Rope::from_top_level(params),
            };
        };
        if params.get("rope_scaling").is_some() {
            return params.refuse("both `yarn` and `rope_scaling`");
        }
        y.only(&[&["factor", "original_max_position_embeddings", "beta", "alpha", "apply_scale"]])?;
        let factor = factor(&y)?;
        let scaling = RopeScaling::Yarn {
            factor,
            original_max_position_embeddings: y.need_num("original_max_position_embeddings")?,
            beta_fast: y.num("beta")?.unwrap_or(32.0),
            beta_slow: y.num("alpha")?.unwrap_or(1.0),
            truncate: true,
            attention_factor: if y.flag("apply_scale")?.unwrap_or(true) { yarn_mscale(factor, 1.0) } else { 1.0 },
        };
        Rope { theta: params.num("rope_theta")?.unwrap_or(DEFAULT_THETA), scaling: Some(scaling) }.checked(&y)
    }

    /// The rotation an artifact's canonical parameters describe ([`Rope::to_canonical`]).
    pub fn from_canonical(params: &Value) -> Result<Rope, FormatError> {
        let p = Keys::of(params, "params.json")?;
        Rope::from_consolidated(&p, p.int("max_position_embeddings")?.unwrap_or(0))
    }

    /// A RoPE object in transformers' names. `outer` is the file around it, whose top level may
    /// hold the base and the original context.
    fn from_object(o: &Keys, outer: &Keys, max_position: u64) -> Result<Rope, FormatError> {
        let kind = match (o.str("rope_type")?, o.str("type")?) {
            (Some(a), Some(b)) if a != b => return o.refuse(format!("rope_type {a:?} and type {b:?}")),
            (a, b) => a.or(b).unwrap_or("default"),
        };
        let theta = agree("rope_theta", o, outer)?.unwrap_or(DEFAULT_THETA);
        whole_heads(o, agree("partial_rotary_factor", o, outer)?)?;
        let original = || -> Result<f64, FormatError> { Ok(agree("original_max_position_embeddings", o, outer)?.unwrap_or(max_position as f64)) };
        let scaling = match kind {
            "default" => {
                o.only(&[&COMMON])?;
                None
            }
            "linear" => {
                o.only(&[&COMMON, &["factor"]])?;
                Some(RopeScaling::Linear { factor: factor(o)? })
            }
            "llama3" => {
                o.only(&[&COMMON, &["factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"]])?;
                Some(RopeScaling::Llama3 {
                    factor: factor(o)?,
                    low_freq_factor: o.need_num("low_freq_factor")?,
                    high_freq_factor: o.need_num("high_freq_factor")?,
                    original_max_position_embeddings: original()?,
                })
            }
            "yarn" => Some(yarn(o, original()?, max_position)?),
            other => return o.refuse(format!("rope_type {other:?} (default, linear, llama3 and yarn are converted)")),
        };
        Rope { theta, scaling }.checked(o)
    }

    /// The parameters are ones the formulae are defined for.
    fn checked(self, o: &Keys) -> Result<Rope, FormatError> {
        if self.theta <= 1.0 {
            return o.refuse(format!("rope_theta {} (a base above 1)", self.theta));
        }
        let bad = match self.scaling {
            Some(RopeScaling::Llama3 { low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: old, .. }) => {
                (lo <= 0.0 || hi <= lo || old <= 0.0).then(|| format!("frequency factors {lo} and {hi} over a context of {old}"))
            }
            Some(RopeScaling::Yarn { original_max_position_embeddings: old, beta_fast, beta_slow, attention_factor, .. }) => {
                // It multiplies rows in FP32, and two `mscale`s can make a zero, an infinity or no number of it.
                let gain = attention_factor as f32;
                (old <= 0.0 || beta_slow <= 0.0 || beta_fast < beta_slow || !gain.is_finite() || gain <= 0.0)
                    .then(|| format!("betas {beta_fast} and {beta_slow} over a context of {old}, attention factor {attention_factor}"))
            }
            Some(RopeScaling::Linear { .. }) | None => None,
        };
        match bad {
            Some(b) => o.refuse(b),
            None => Ok(self),
        }
    }

    /// `rope_scaling` of the canonical parameters (`rope_theta` stands next to it).
    pub fn to_canonical(&self) -> Value {
        match self.scaling {
            None => Value::Null,
            Some(RopeScaling::Linear { factor }) => json!({"rope_type": "linear", "factor": factor}),
            Some(RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_position_embeddings }) => json!({
                "rope_type": "llama3", "factor": factor, "low_freq_factor": low_freq_factor,
                "high_freq_factor": high_freq_factor, "original_max_position_embeddings": original_max_position_embeddings,
            }),
            Some(RopeScaling::Yarn { factor, original_max_position_embeddings, beta_fast, beta_slow, truncate, attention_factor }) => json!({
                "rope_type": "yarn", "factor": factor, "original_max_position_embeddings": original_max_position_embeddings,
                "beta_fast": beta_fast, "beta_slow": beta_slow, "truncate": truncate, "attention_factor": attention_factor,
            }),
        }
    }

    /// What `cos` and `sin` are multiplied by, for q and k alike: YaRN's attention factor, else 1.
    pub fn attention_factor(&self) -> f64 {
        match self.scaling {
            Some(RopeScaling::Yarn { attention_factor, .. }) => attention_factor,
            _ => 1.0,
        }
    }

    /// The inverse frequencies `θ^(−2i / head_dim)`, scaled, in f64 rounded once to f32.
    pub fn inv_freq(&self, head_dim: u64) -> Vec<f32> {
        let hd = head_dim as f64;
        let blend = match self.scaling {
            Some(RopeScaling::Yarn { original_max_position_embeddings, beta_fast, beta_slow, truncate, .. }) => {
                yarn_blend(self.theta, hd, original_max_position_embeddings, beta_fast, beta_slow, truncate)
            }
            _ => (0.0, 1.0),
        };
        (0..head_dim / 2)
            .map(|i| {
                let f = 1.0 / self.theta.powf(2.0 * i as f64 / hd);
                let f = match self.scaling {
                    None => f,
                    Some(RopeScaling::Linear { factor }) => f / factor,
                    Some(RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_position_embeddings: old }) => {
                        let wavelen = 2.0 * PI / f;
                        if wavelen < old / high_freq_factor {
                            f
                        } else if wavelen > old / low_freq_factor {
                            f / factor
                        } else {
                            let smooth = (old / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                            (1.0 - smooth) * f / factor + smooth * f
                        }
                    }
                    Some(RopeScaling::Yarn { factor, .. }) => {
                        let ramp = ((i as f64 - blend.0) / (blend.1 - blend.0)).clamp(0.0, 1.0);
                        f / factor * ramp + f * (1.0 - ramp)
                    }
                };
                f as f32
            })
            .collect()
    }
}

/// The pairs between which YaRN blends: a pair below the first keeps its frequency, one above the
/// second is scaled in full. Operation for operation the reference's `find_correction_range` and
/// `linear_ramp_factor`, whatever the parameters: the 0.001 keeps an empty blend a step, and an
/// original context too short for one rotation leaves a range that runs backwards and scales nothing.
fn yarn_blend(theta: f64, hd: f64, original: f64, beta_fast: f64, beta_slow: f64, truncate: bool) -> (f64, f64) {
    let pair = |rotations: f64| hd * (original / (rotations * 2.0 * PI)).ln() / (2.0 * theta.ln());
    let (mut low, mut high) = (pair(beta_fast), pair(beta_slow));
    if truncate {
        (low, high) = (low.floor(), high.ceil());
    }
    let (low, high) = (low.max(0.0), high.min(hd - 1.0));
    (low, if high == low { high + 0.001 } else { high })
}

/// YaRN in transformers' names.
fn yarn(o: &Keys, original: f64, max_position: u64) -> Result<RopeScaling, FormatError> {
    o.only(&[
        &COMMON,
        &["factor", "original_max_position_embeddings", "beta_fast", "beta_slow", "truncate", "attention_factor", "mscale", "mscale_all_dim"],
        // Written by some tools and read by none; the two that would matter are checked below.
        &["max_position_embeddings", "finetuned", "llama_4_scaling_beta"],
    ])?;
    if o.num("llama_4_scaling_beta")?.is_some_and(|b| b != 0.0) {
        return o.refuse("`llama_4_scaling_beta`: attention scaled by position is not implemented");
    }
    if o.flag("finetuned")? == Some(false) {
        return o.refuse("`finetuned: false`: YaRN that follows the sequence length is not implemented");
    }
    // A null factor is the ratio of the two contexts.
    let factor = match o.get("factor") {
        Some(_) => factor(o)?,
        None if original > 0.0 && max_position as f64 >= original => max_position as f64 / original,
        None => return o.refuse("no factor, and the contexts do not imply one"),
    };
    // Zero means unset for these four, as it does for the reference implementation.
    let set = |key: &str| -> Result<Option<f64>, FormatError> { Ok(o.num(key)?.filter(|x| *x != 0.0)) };
    let attention_factor = match (o.num("attention_factor")?, set("mscale")?, set("mscale_all_dim")?) {
        (Some(a), ..) => a,
        (None, Some(m), Some(all)) => yarn_mscale(factor, m) / yarn_mscale(factor, all),
        _ => yarn_mscale(factor, 1.0),
    };
    Ok(RopeScaling::Yarn {
        factor,
        original_max_position_embeddings: original,
        beta_fast: set("beta_fast")?.unwrap_or(32.0),
        beta_slow: set("beta_slow")?.unwrap_or(1.0),
        truncate: o.flag("truncate")?.unwrap_or(true),
        attention_factor,
    })
}

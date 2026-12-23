//! The rotation an artifact's canonical parameters describe (WEIGHT_FORMAT.md §5.1).
//!
//! The kernels rotate by the table the artifact stores (`ROPE_INV_FREQ`) and never see a base or a
//! scaling. The runtime reads the parameters all the same, computes the table they stand for and
//! compares: a table of another rotation has the right shape, loads, and generates fluent text of
//! a different model, so it is caught here or not at all. The converter's computation is not
//! shared: two readings of the same formulae have to agree.
//!
//! YaRN's attention factor is not in the table. The converter multiplies the q and k rows of
//! `ATTN_QKV` by it, so the program has nothing to do; [`RopeParams::attention_factor`] says what
//! was applied.
use std::f64::consts::PI;

use serde_json::Value;
use sparkplug_core::error::ArchError;

/// The base θ and what is done to the frequencies `θ^(−2i / head_dim)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    pub theta: f64,
    pub scaling: RopeScaling,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    None,
    Linear { factor: f64 },
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_context: f64 },
    Yarn { factor: f64, original_context: f64, beta_fast: f64, beta_slow: f64, truncate: bool, attention_factor: f64 },
}

fn bad<T>(what: impl std::fmt::Display) -> Result<T, ArchError> {
    Err(ArchError::BadShape(format!("params.json: {what}")))
}

fn number(v: &Value, key: &str) -> Result<f64, ArchError> {
    match v[key].as_f64() {
        Some(x) if x.is_finite() => Ok(x),
        _ => bad(format!("{key} is {}, expected a number", v[key])),
    }
}

impl RopeParams {
    /// Reads `rope_theta`, `rope_scaling` and `rope_layout`. A scaling this runtime does not know
    /// is an error, whatever the table next to it looks like.
    pub fn from_params(v: &Value) -> Result<RopeParams, ArchError> {
        let layout = &v["rope_layout"];
        if !layout.is_null() && layout != "rotate_half" {
            return Err(ArchError::Unsupported(format!("rope_layout {layout} (the kernels rotate halves)")));
        }
        let s = &v["rope_scaling"];
        let n = |key: &str| number(s, key);
        let scaling = match (s, s["rope_type"].as_str()) {
            (Value::Null, _) => RopeScaling::None,
            (_, Some("linear")) => RopeScaling::Linear { factor: n("factor")? },
            (_, Some("llama3")) => RopeScaling::Llama3 {
                factor: n("factor")?,
                low_freq_factor: n("low_freq_factor")?,
                high_freq_factor: n("high_freq_factor")?,
                original_context: n("original_max_position_embeddings")?,
            },
            (_, Some("yarn")) => RopeScaling::Yarn {
                factor: n("factor")?,
                original_context: n("original_max_position_embeddings")?,
                beta_fast: n("beta_fast")?,
                beta_slow: n("beta_slow")?,
                truncate: match s["truncate"].as_bool() {
                    Some(t) => t,
                    None => return bad("rope_scaling without truncate"),
                },
                attention_factor: n("attention_factor")?,
            },
            _ => return Err(ArchError::Unsupported(format!("rope_scaling {s}: not one this runtime knows"))),
        };
        let theta = number(v, "rope_theta")?;
        if theta <= 1.0 {
            return bad(format!("rope_theta {theta}"));
        }
        // Beyond these the formulae give frequencies that are negative, infinite or no numbers, and the table that
        // was made by them is the same.
        let defined = match scaling {
            RopeScaling::None => true,
            RopeScaling::Linear { factor } => factor >= 1.0,
            RopeScaling::Llama3 { factor, low_freq_factor: low, high_freq_factor: high, original_context: old } => {
                factor >= 1.0 && low > 0.0 && high > low && old > 0.0
            }
            RopeScaling::Yarn { factor, original_context: old, beta_fast, beta_slow, attention_factor, .. } => {
                factor >= 1.0 && old > 0.0 && beta_slow > 0.0 && beta_fast >= beta_slow && attention_factor > 0.0
            }
        };
        if !defined {
            return bad(format!("rope_scaling {s} is no rotation"));
        }
        Ok(RopeParams { theta, scaling })
    }

    /// What the q and k rows of the artifact were multiplied by.
    pub fn attention_factor(&self) -> f64 {
        match self.scaling {
            RopeScaling::Yarn { attention_factor, .. } => attention_factor,
            _ => 1.0,
        }
    }

    /// The inverse frequencies of a head of `head_dim`, in f64 rounded once to f32.
    pub fn inv_freq(&self, head_dim: u32) -> Vec<f32> {
        let dim = head_dim as f64;
        let scale: Box<dyn Fn(u32, f64) -> f64> = match self.scaling {
            RopeScaling::None => Box::new(|_, f| f),
            RopeScaling::Linear { factor } => Box::new(move |_, f| f / factor),
            RopeScaling::Llama3 { factor, low_freq_factor: low, high_freq_factor: high, original_context: old } => Box::new(move |_, f| {
                // The wavelength in positions, against the original context over each factor.
                let wavelength = 2.0 * PI / f;
                if wavelength < old / high {
                    return f;
                }
                if wavelength > old / low {
                    return f / factor;
                }
                let keep = (old / wavelength - low) / (high - low);
                (1.0 - keep) * f / factor + keep * f
            }),
            RopeScaling::Yarn { factor, original_context, beta_fast, beta_slow, truncate, .. } => {
                // The pair that turns `rotations` times over the original context.
                let pair = |rotations: f64| dim * (original_context / (rotations * 2.0 * PI)).ln() / (2.0 * self.theta.ln());
                let (first, last) = (pair(beta_fast), pair(beta_slow));
                let (first, last) = if truncate { (first.floor(), last.ceil()) } else { (first, last) };
                let (first, last) = (first.max(0.0), last.min(dim - 1.0));
                let last = if first == last { last + 0.001 } else { last };
                Box::new(move |i, f| {
                    let scaled = ((i as f64 - first) / (last - first)).clamp(0.0, 1.0);
                    f / factor * scaled + f * (1.0 - scaled)
                })
            }
        };
        (0..head_dim / 2).map(|i| scale(i, 1.0 / self.theta.powf(2.0 * i as f64 / dim)) as f32).collect()
    }

    /// Whether `stored` is this rotation's table. One unit in the last place is let through: `pow`
    /// and `ln` may differ by that much between the machine that converted and this one.
    pub fn check_table(&self, head_dim: u32, stored: &[f32]) -> Result<(), ArchError> {
        let want = self.inv_freq(head_dim);
        if stored.len() != want.len() {
            return bad(format!("ROPE_INV_FREQ has {} frequencies, a head of {head_dim} has {}", stored.len(), want.len()));
        }
        match stored.iter().zip(&want).position(|(a, b)| a.to_bits().abs_diff(b.to_bits()) > 1) {
            None => Ok(()),
            Some(i) => Err(ArchError::BadShape(format!(
                "ROPE_INV_FREQ is not the table of the artifact's own parameters ({self:?}): frequency {i} is {}, expected {}; convert the checkpoint again",
                stored[i], want[i]
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parameters_are_read_strictly() {
        let p = RopeParams::from_params(&json!({"rope_theta": 1e6, "rope_scaling": null, "rope_layout": "rotate_half"})).unwrap();
        assert_eq!((p, p.attention_factor()), (RopeParams { theta: 1e6, scaling: RopeScaling::None }, 1.0));
        let yarn = json!({"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 256.0, "beta_fast": 4.0, "beta_slow": 1.0,
            "truncate": true, "attention_factor": 1.25});
        let p = RopeParams::from_params(&json!({"rope_theta": 1e6, "rope_scaling": yarn})).unwrap();
        assert_eq!(p.attention_factor(), 1.25);
        for key in ["factor", "original_max_position_embeddings", "beta_fast", "beta_slow", "truncate", "attention_factor"] {
            let mut y = yarn.clone();
            y.as_object_mut().unwrap().remove(key);
            let e = RopeParams::from_params(&json!({"rope_theta": 1e6, "rope_scaling": y})).unwrap_err().to_string();
            assert!(e.contains(key), "{key}: {e}");
        }
        for v in [
            json!({"rope_scaling": null}),
            json!({"rope_theta": "1e6", "rope_scaling": null}),
            json!({"rope_theta": 1.0, "rope_scaling": null}),
            json!({"rope_theta": 1e6, "rope_scaling": {"rope_type": "longrope"}}),
            json!({"rope_theta": 1e6, "rope_scaling": {}}),
            json!({"rope_theta": 1e6, "rope_scaling": null, "rope_layout": "interleaved"}),
            json!({"rope_theta": 1e6, "rope_scaling": null, "rope_layout": ["interleaved"]}),
            json!({"rope_theta": 1e6, "rope_scaling": null, "rope_layout": 0}),
        ] {
            assert!(RopeParams::from_params(&v).is_err(), "{v}");
        }
    }

    /// Their formulae have a table too, and an artifact that was made by them has the same one.
    #[test]
    fn a_scaling_that_is_no_rotation_is_refused() {
        let read = |s: &Value| RopeParams::from_params(&json!({"rope_theta": 1e6, "rope_scaling": s})).map_err(|e| e.to_string());
        let linear = json!({"rope_type": "linear", "factor": 1.0});
        let llama3 = json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192.0});
        let yarn = json!({"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 256.0, "beta_fast": 4.0, "beta_slow": 1.0,
            "truncate": true, "attention_factor": 1.25});
        for (scaling, key, wrong) in [
            (&linear, "factor", [0.0, -2.0]),
            (&llama3, "factor", [0.0, 0.5]),
            (&llama3, "low_freq_factor", [0.0, 4.0]),
            (&llama3, "high_freq_factor", [-4.0, 1.0]),
            (&llama3, "original_max_position_embeddings", [0.0, -8192.0]),
            (&yarn, "factor", [0.0, -16.0]),
            (&yarn, "original_max_position_embeddings", [0.0, -256.0]),
            (&yarn, "beta_slow", [0.0, 8.0]),
            (&yarn, "beta_fast", [-4.0, 0.5]),
            (&yarn, "attention_factor", [0.0, -1.25]),
        ] {
            read(scaling).unwrap();
            for x in wrong {
                let mut s = scaling.clone();
                s[key] = json!(x);
                let said = read(&s);
                assert!(matches!(&said, Err(e) if e.contains("is no rotation")), "{key} = {x}: {said:?}");
            }
        }
    }

    #[test]
    fn a_table_of_another_rotation_is_refused() {
        let p = RopeParams { theta: 1e6, scaling: RopeScaling::None };
        let table = p.inv_freq(128);
        p.check_table(128, &table).unwrap();
        // Another libm's last bit is not another rotation; another base is.
        let mut near = table.clone();
        near[9] = f32::from_bits(near[9].to_bits() + 1);
        p.check_table(128, &near).unwrap();
        let other = RopeParams { theta: 1e4, ..p }.inv_freq(128);
        let e = p.check_table(128, &other).unwrap_err().to_string();
        assert!(e.contains("frequency 1 is 0.86596") && e.contains("expected 0.80584"), "{e}");
        assert!(p.check_table(64, &table).is_err());
    }
}

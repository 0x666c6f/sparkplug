//! The canonical parameters of a Qwen4 MoE model (docs/ADRs/ADR-014-muse-qwen4.md §4), as
//! `sparkplug_format::convert::qwen4` writes them.
use serde_json::{Map, Value};
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, TokenId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    DeltaNet,
    SparseAttention,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub arch: ArchId,
    pub vocab: usize,
    pub dim: usize,
    /// ε of every norm.
    pub eps: f32,
    pub max_position: usize,
    pub bos: Option<TokenId>,
    pub eos: Vec<TokenId>,
    /// By block.
    pub mixers: Vec<MixerKind>,
    /// Streams of the residual, and the rank of the matrices that mix them.
    pub branches: usize,
    pub rank: usize,
    pub delta_net: DeltaNetDims,
    pub attention: AttentionDims,
    pub moe: MoeDims,
    pub ngram: Option<NgramDims>,
    /// Whether the model has a draft layer.
    pub draft: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetDims {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Tokens the convolution sees, the current one included.
    pub conv: usize,
    pub gate: Gate,
}

/// The function of the gate on Gated DeltaNet's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    Sigmoid,
    Silu,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttentionDims {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Elements of a head that are rotated, from the first on.
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub index: IndexDims,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexDims {
    pub heads: usize,
    pub dim: usize,
    /// Consecutive tokens that share a key.
    pub group: usize,
    /// Tokens a query attends to in complete groups.
    pub budget: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeDims {
    pub experts: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub shared_hidden: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NgramDims {
    /// The block whose streams the features are added to.
    pub block: usize,
    pub embed_dim: usize,
    pub heads_per_n: usize,
    /// The longest n-gram.
    pub max_n: usize,
    /// Tokens the convolution sees, `max_n` apart.
    pub conv: usize,
    pub table_rows: u64,
    /// Constants of the hash ([`super::NgramHash`]).
    pub multipliers: Vec<u64>,
    pub head_rows: Vec<u64>,
    pub head_offsets: Vec<u64>,
    /// The token n-grams do not reach across.
    pub eos: TokenId,
}

impl NgramDims {
    /// Values of one row of the table.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.head_rows.len()
    }
}

fn bad<T>(why: String) -> Result<T, ArchError> {
    Err(ArchError::BadShape(format!("params.json: {why}")))
}

/// One object of the parameters. A key it does not list is a part of the model this code would
/// leave out, and is refused.
struct Object<'a> {
    name: &'a str,
    map: &'a Map<String, Value>,
}

impl<'a> Object<'a> {
    fn of(v: &'a Value, name: &'a str, keys: &[&str]) -> Result<Object<'a>, ArchError> {
        let Some(map) = v.as_object() else { return bad(format!("{name} is not an object")) };
        match map.keys().find(|k| !keys.contains(&k.as_str())) {
            Some(k) => Err(ArchError::Unsupported(format!("params.json: {name}: `{k}` is not known to this runtime"))),
            None => Ok(Object { name, map }),
        }
    }

    fn get(&self, key: &str) -> &'a Value {
        self.map.get(key).unwrap_or(&Value::Null)
    }

    fn int(&self, key: &str) -> Result<usize, ArchError> {
        match self.get(key).as_u64() {
            Some(n) if n > 0 => Ok(n as usize),
            _ => bad(format!("{}: `{key}` is {}, a positive integer is needed", self.name, self.get(key))),
        }
    }

    fn list<T>(&self, key: &str, read: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>, ArchError> {
        let list: Option<Vec<T>> = self.get(key).as_array().and_then(|l| l.iter().map(read).collect());
        list.map_or_else(|| bad(format!("{}: `{key}` is {}", self.name, self.get(key))), Ok)
    }

    fn num(&self, key: &str) -> Result<f64, ArchError> {
        match self.get(key).as_f64() {
            Some(x) if x > 0.0 => Ok(x),
            _ => bad(format!("{}: `{key}` is {}, a positive number is needed", self.name, self.get(key))),
        }
    }
}

fn token(v: &Value) -> Option<TokenId> {
    v.as_u64().and_then(|t| TokenId::try_from(t).ok())
}

impl Config {
    pub fn from_params(json: &[u8]) -> Result<Config, ArchError> {
        let v: Value = serde_json::from_slice(json).map_err(|e| ArchError::BadShape(format!("params.json: {e}")))?;
        let Some(arch) = [ArchId::QWEN4_MOE, ArchId::TINY_QWEN4].into_iter().find(|a| v["sparkplug_arch"] == a.name()) else {
            return Err(ArchError::Unsupported(format!("params.json: sparkplug_arch {} is not a Qwen4 MoE model", v["sparkplug_arch"])));
        };
        let p = Object::of(
            &v,
            "the model",
            &[
                "sparkplug_arch",
                "vocab_size",
                "dim",
                "norm_eps",
                "max_position_embeddings",
                "bos_token_id",
                "eos_token_ids",
                "mixers",
                "residual",
                "delta_net",
                "sparse_attention",
                "moe",
                "ngram",
                "draft",
            ],
        )?;
        let mixers = p.list("mixers", |m| match m.as_str() {
            Some("delta_net") => Some(MixerKind::DeltaNet),
            Some("sparse_attention") => Some(MixerKind::SparseAttention),
            _ => None,
        })?;
        let residual = Object::of(p.get("residual"), "residual", &["branches", "rank"])?;
        let d = Object::of(p.get("delta_net"), "delta_net", &["key_heads", "value_heads", "key_dim", "value_dim", "conv", "gate"])?;
        let a = Object::of(p.get("sparse_attention"), "sparse_attention", &["q_heads", "kv_heads", "head_dim", "rotary_dim", "rope_theta", "index"])?;
        let i = Object::of(a.get("index"), "index", &["heads", "dim", "group", "budget"])?;
        let m = Object::of(p.get("moe"), "moe", &["experts", "top_k", "hidden", "shared_hidden"])?;
        let c = Config {
            arch,
            vocab: p.int("vocab_size")?,
            dim: p.int("dim")?,
            eps: p.num("norm_eps")? as f32,
            max_position: p.int("max_position_embeddings")?,
            bos: token(p.get("bos_token_id")),
            eos: p.list("eos_token_ids", token)?,
            mixers,
            branches: residual.int("branches")?,
            rank: residual.int("rank")?,
            delta_net: DeltaNetDims {
                key_heads: d.int("key_heads")?,
                value_heads: d.int("value_heads")?,
                key_dim: d.int("key_dim")?,
                value_dim: d.int("value_dim")?,
                conv: d.int("conv")?,
                gate: match d.get("gate").as_str() {
                    Some("sigmoid") => Gate::Sigmoid,
                    Some("silu") => Gate::Silu,
                    _ => return bad(format!("delta_net: `gate` is {}", d.get("gate"))),
                },
            },
            attention: AttentionDims {
                q_heads: a.int("q_heads")?,
                kv_heads: a.int("kv_heads")?,
                head_dim: a.int("head_dim")?,
                rotary_dim: a.int("rotary_dim")?,
                rope_theta: a.num("rope_theta")?,
                index: IndexDims { heads: i.int("heads")?, dim: i.int("dim")?, group: i.int("group")?, budget: i.int("budget")? },
            },
            moe: MoeDims { experts: m.int("experts")?, top_k: m.int("top_k")?, hidden: m.int("hidden")?, shared_hidden: m.int("shared_hidden")? },
            ngram: if p.get("ngram").is_null() { None } else { Some(ngram(p.get("ngram"))?) },
            draft: p.get("draft").as_bool().map_or_else(|| bad(format!("`draft` is {}", p.get("draft"))), Ok)?,
        };
        c.checked()
    }

    fn checked(self) -> Result<Config, ArchError> {
        let (d, a, m) = (&self.delta_net, &self.attention, &self.moe);
        let wrong = [
            (self.mixers.is_empty(), "no blocks"),
            (d.value_heads % d.key_heads != 0, "value heads that key heads do not divide"),
            (a.q_heads % a.kv_heads != 0, "q heads that KV heads do not divide"),
            (a.rotary_dim % 2 != 0 || a.rotary_dim > a.head_dim.min(a.index.dim), "more rotated elements than a head has"),
            (a.index.budget % a.index.group != 0, "a budget that is not whole groups"),
            (m.top_k > m.experts, "more routes than experts"),
            (self.eos.is_empty() || self.eos.iter().chain(&self.bos).any(|&t| t as usize >= self.vocab), "special tokens outside the vocabulary"),
        ];
        if let Some((_, why)) = wrong.iter().find(|(w, _)| *w) {
            return bad(why.to_string());
        }
        if let Some(n) = &self.ngram {
            let inside = |(offset, rows): (&u64, &u64)| offset.checked_add(*rows).is_some_and(|end| end <= n.table_rows);
            // The reference multiplies ids in signed integers.
            let fits = |m: &u64| m.checked_mul(self.vocab as u64).is_some_and(|x| i64::try_from(x).is_ok());
            let ok = self.mixers.get(n.block) == Some(&MixerKind::DeltaNet)
                && n.max_n >= 2
                && n.multipliers.len() == n.max_n
                && n.multipliers.iter().all(fits)
                && n.head_rows.len() == (n.max_n - 1) * n.heads_per_n
                && n.head_offsets.len() == n.head_rows.len()
                && n.embed_dim % n.head_rows.len() == 0
                && n.head_offsets.iter().zip(&n.head_rows).all(inside)
                && (n.eos as usize) < self.vocab;
            if !ok {
                return bad(format!("ngram: these numbers do not describe one hash: {n:?}"));
            }
        }
        Ok(self)
    }

    /// Blocks whose mixer is the sparse attention.
    pub fn sparse_blocks(&self) -> usize {
        self.mixers.iter().filter(|m| **m == MixerKind::SparseAttention).count()
    }

    /// Bytes a token adds to a slot for good: K and V of every sparse-attention block and its share
    /// of an index key, BF16.
    pub fn token_bytes(&self) -> usize {
        let a = &self.attention;
        self.sparse_blocks() * (2 * a.kv_heads * a.head_dim * 2 + a.index.dim * 2 / a.index.group)
    }

    /// Bytes to keep for every position a slot may be rewound to ([`super::Checkpoint`]): recurrent
    /// states in f32; convolution windows and the keys of an unfinished group in BF16.
    pub fn checkpoint_bytes(&self) -> usize {
        let (d, a) = (&self.delta_net, &self.attention);
        let (k, v) = (d.key_heads * d.key_dim, d.value_heads * d.value_dim);
        let blocks: usize = self
            .mixers
            .iter()
            .map(|m| match m {
                MixerKind::DeltaNet => d.value_heads * d.value_dim * d.key_dim * 4 + (2 * k + v) * (d.conv - 1) * 2,
                MixerKind::SparseAttention => (a.index.group - 1) * a.index.dim * 2,
            })
            .sum();
        let ngram = |n: &NgramDims| (n.conv - 1) * n.max_n * self.branches * self.dim * 2 + (n.max_n - 1) * 4;
        blocks + self.ngram.as_ref().map_or(0, ngram)
    }
}

fn ngram(v: &Value) -> Result<NgramDims, ArchError> {
    let n = Object::of(v, "ngram", &["block", "embed_dim", "heads_per_n", "max_n", "conv", "table_rows", "multipliers", "head_rows", "head_offsets", "eos"])?;
    Ok(NgramDims {
        block: n.get("block").as_u64().map_or_else(|| bad(format!("ngram: `block` is {}", n.get("block"))), Ok)? as usize,
        embed_dim: n.int("embed_dim")?,
        heads_per_n: n.int("heads_per_n")?,
        max_n: n.int("max_n")?,
        conv: n.int("conv")?,
        table_rows: n.int("table_rows")? as u64,
        multipliers: n.list("multipliers", Value::as_u64)?,
        head_rows: n.list("head_rows", |r| r.as_u64().filter(|r| *r > 0))?,
        head_offsets: n.list("head_offsets", Value::as_u64)?,
        eos: token(n.get("eos")).map_or_else(|| bad(format!("ngram: `eos` is {}", n.get("eos"))), Ok)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn params() -> Value {
        json!({
            "sparkplug_arch": "qwen4_moe", "vocab_size": 8, "dim": 2, "norm_eps": 1e-6, "max_position_embeddings": 16, "bos_token_id": null, "eos_token_ids": [2],
            "mixers": ["delta_net", "sparse_attention"], "residual": {"branches": 2, "rank": 1}, "draft": false,
            "delta_net": {"key_heads": 1, "value_heads": 2, "key_dim": 2, "value_dim": 2, "conv": 2, "gate": "silu"},
            "sparse_attention": {
                "q_heads": 2, "kv_heads": 1, "head_dim": 2, "rotary_dim": 2, "rope_theta": 1e4, "index": {"heads": 1, "dim": 2, "group": 2, "budget": 4},
            },
            "moe": {"experts": 3, "top_k": 2, "hidden": 2, "shared_hidden": 2},
            "ngram": {
                "block": 0, "embed_dim": 4, "heads_per_n": 1, "max_n": 3, "conv": 2, "table_rows": 8, "eos": 2,
                "multipliers": [1, 3, 5], "head_rows": [3, 5], "head_offsets": [0, 3],
            },
        })
    }

    fn read(v: &Value) -> Result<Config, String> {
        Config::from_params(v.to_string().as_bytes()).map_err(|e| match e {
            ArchError::Unsupported(m) | ArchError::BadShape(m) => m,
            e => panic!("{e}"),
        })
    }

    #[test]
    fn parameters_are_read_or_refused() {
        let c = read(&params()).unwrap();
        assert_eq!((c.bos, c.eos.as_slice(), c.delta_net.gate, c.ngram.as_ref().unwrap().head_dim()), (None, &[2][..], Gate::Silu, 2));
        let mut tiny = params();
        tiny["sparkplug_arch"] = json!("tiny_qwen4");
        assert_eq!((c.arch, read(&tiny).unwrap()), (ArchId::QWEN4_MOE, Config { arch: ArchId::TINY_QWEN4, ..c }));
        for (path, value, why) in [
            ("/sparkplug_arch", json!("dense_gqa"), "\"dense_gqa\" is not a Qwen4 MoE model"),
            ("/residual", json!({"branches": 2, "rank": 1, "skip": 1}), "residual: `skip` is not known to this runtime"),
            ("/residual/rank", json!(0), "residual: `rank` is 0"),
            ("/norm_eps", json!("1e-6"), "`norm_eps` is \"1e-6\""),
            ("/mixers/1", json!("attention"), "`mixers` is"),
            ("/mixers", json!([]), "no blocks"),
            ("/eos_token_ids", json!([8]), "special tokens outside the vocabulary"),
            ("/delta_net/gate", json!("tanh"), "`gate` is \"tanh\""),
            ("/delta_net/key_heads", json!(3), "value heads"),
            ("/sparse_attention/rotary_dim", json!(4), "more rotated elements"),
            ("/sparse_attention/index/budget", json!(3), "not whole groups"),
            ("/moe/top_k", json!(4), "more routes than experts"),
            ("/draft", json!(1), "`draft` is 1"),
            ("/ngram/block", json!(1), "do not describe one hash"),
            ("/ngram/head_offsets", json!([0, 4]), "do not describe one hash"),
            ("/ngram/head_offsets", json!([0, u64::MAX]), "do not describe one hash"),
            ("/ngram/multipliers", json!([1, 3]), "do not describe one hash"),
            ("/ngram/multipliers", json!([1, 3, 1u64 << 60]), "do not describe one hash"),
        ] {
            let mut v = params();
            *v.pointer_mut(path).unwrap() = value;
            let m = read(&v).unwrap_err();
            assert!(m.contains(why), "{path}: {m}");
        }
    }
}

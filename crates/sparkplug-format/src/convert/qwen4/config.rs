//! The parameters of a Qwen4 MoE `config.json`, read strictly ([`Keys`]), and the canonical form an
//! artifact stores.
use serde_json::{json, Value};
use sparkplug_core::ArchId;

use super::hash::NgramHash;
use crate::convert::dense::HF_INERT;
use crate::convert::inventory::{check_shape, product, MOST_BLOCKS};
use crate::convert::keys::{eos_ids, Keys};
use crate::convert::rope::{check_head, Rope};
use crate::FormatError;

/// What mixes the positions of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaNet: a recurrent state (`linear_attention`).
    DeltaNet,
    /// Qwen Sparse Attention: the tokens an index picks (`full_attention`, `indexed_attention`).
    SparseAttention,
}

/// The text model, its n-gram layer and its draft layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// `QWEN4_MOE`, or `TINY_QWEN4` for the test fixture.
    pub arch: ArchId,
    pub vocab: u64,
    pub dim: u64,
    /// ε of every norm.
    pub norm_eps: f64,
    pub max_position: u64,
    pub bos: Option<u64>,
    /// The ids generation ends on. The n-gram hash has one of its own ([`Ngram::eos`]).
    pub eos: Vec<u64>,
    /// By block.
    pub mixers: Vec<Mixer>,
    /// Streams of the residual, and the rank of the matrices that mix them.
    pub branches: u64,
    pub rank: u64,
    pub delta_net: DeltaNet,
    pub attention: SparseAttention,
    pub moe: Moe,
    pub ngram: Option<Ngram>,
    /// Whether the checkpoint has the one-block draft model (`mtp.`).
    pub draft: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNet {
    pub key_heads: u64,
    /// Every key head serves `value_heads / key_heads` consecutive value heads.
    pub value_heads: u64,
    pub key_dim: u64,
    pub value_dim: u64,
    /// Tokens the convolution over q, k and v sees, the current one included.
    pub conv: u64,
    /// `sigmoid` or `silu`: the gate on the output.
    pub gate: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SparseAttention {
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// The first elements of a head, of the attention and of the index alike, that are rotated.
    pub rotary_dim: u64,
    pub rope_theta: f64,
    pub index_heads: u64,
    pub index_dim: u64,
    /// Consecutive tokens that share an index key.
    pub index_group: u64,
    /// Tokens a query attends to in complete groups.
    pub index_budget: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Moe {
    pub experts: u64,
    pub top_k: u64,
    pub hidden: u64,
    pub shared_hidden: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ngram {
    /// The block whose streams the n-gram features are added to, counted from 0.
    pub block: u64,
    /// Values of all heads of one token together.
    pub embed_dim: u64,
    pub heads_per_n: u64,
    /// The longest n-gram; the shortest has two tokens.
    pub max_n: u64,
    /// Tokens the convolution sees, `max_n` apart.
    pub conv: u64,
    /// Rows of the table: those of the hash, padded.
    pub table_rows: u64,
    pub hash: NgramHash,
    /// The token n-grams do not reach across: `config.json`'s end of text. A chat turn ends on
    /// another one (`generation_config.json`'s), which is a token like any other here.
    pub eos: u64,
    /// Tensors the checkpoint splits the table's rows into. An artifact has the table in one.
    pub parts: u64,
}

/// The heads of an n-gram table, `heads_per_n` for every length from two tokens to `max_n`. `None` is no head at all,
/// or more than there are numbers.
fn ngram_heads(max_n: u64, heads_per_n: u64) -> Option<u64> {
    max_n.checked_sub(1)?.checked_mul(heads_per_n).filter(|heads| *heads > 0)
}

impl Ngram {
    pub fn heads(&self) -> u64 {
        (self.max_n - 1) * self.heads_per_n
    }
    pub fn head_dim(&self) -> u64 {
        self.embed_dim / self.heads()
    }
}

/// Whether a parsed `config.json` is Qwen4 MoE's.
pub fn is_qwen4(config: &Value) -> bool {
    config["model_type"].as_str().is_some_and(|t| t.starts_with("qwen4_moe"))
}

/// The architecture canonical parameters are of, if it is Qwen4 MoE.
fn arch_named(name: &str) -> Option<ArchId> {
    [ArchId::QWEN4_MOE, ArchId::TINY_QWEN4].into_iter().find(|a| a.name() == name)
}

/// Whether parsed canonical parameters are Qwen4 MoE's.
pub fn is_canonical(params: &Value) -> bool {
    params["sparkplug_arch"].as_str().and_then(arch_named).is_some()
}

/// A number the reference class has a default for. A null is not a missing key: the class refuses it.
fn or_default(k: &Keys, key: &str, absent: u64) -> Result<u64, FormatError> {
    if k.names().any(|n| n == key) {
        positive(k, key)
    } else {
        Ok(absent)
    }
}

fn positive(k: &Keys, key: &str) -> Result<u64, FormatError> {
    match k.need_int(key)? {
        0 => k.refuse(format!("`{key}` is 0")),
        n => Ok(n),
    }
}

/// The mixer a layer type of the file names.
fn mixer(k: &Keys, v: &Value) -> Result<Mixer, FormatError> {
    match v.as_str() {
        Some("linear_attention") => Ok(Mixer::DeltaNet),
        // Released files call it full attention; it has an index all the same.
        Some("full_attention" | "indexed_attention") => Ok(Mixer::SparseAttention),
        _ => k.refuse(format!("layer type {v}")),
    }
}

impl Config {
    /// The parameters in `config.json`, with the `generation_config.json` next to it, if any.
    pub fn read(json: &[u8], generation: Option<&[u8]>) -> Result<Config, FormatError> {
        let f = "config.json";
        let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("{f}: {e}")))?;
        let c = Keys::of(&v, f)?;
        if c.str("model_type")? != Some("qwen4_moe") {
            return c.refuse(format!("model_type {} (qwen4_moe has the text model's parameters in text_config)", v["model_type"]));
        }
        let arch = match c.str("sparkplug_arch")? {
            None => ArchId::QWEN4_MOE,
            Some(a) => arch_named(a).map_or_else(|| c.refuse(format!("sparkplug_arch {a:?}")), Ok)?,
        };
        c.only(&[
            &["model_type", "sparkplug_arch", "text_config", "tie_word_embeddings", "quantization_config"],
            // The vision tower's, which is not read.
            &["vision_config", "language_model_only", "image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"],
            &HF_INERT,
        ])?;
        let Some(t) = c.object("text_config")? else { return c.refuse("no `text_config`") };
        if let Some(m) = t.str("model_type")?.filter(|m| *m != "qwen4_moe_text") {
            return t.refuse(format!("model_type {m:?}"));
        }
        t.only(&[
            &["model_type", "vocab_size", "hidden_size", "num_hidden_layers", "hidden_act", "rms_norm_eps", "max_position_embeddings", "tie_word_embeddings"],
            &["layer_types", "full_attention_interval", "hc_count", "hc_lowrank"],
            &["linear_conv_kernel_dim", "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads", "linear_num_value_heads", "output_gate_type"],
            &["num_attention_heads", "num_key_value_heads", "head_dim", "attention_bias", "rope_parameters", "partial_rotary_factor"],
            &["indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio"],
            &["num_experts", "num_experts_per_tok", "norm_topk_prob", "moe_intermediate_size", "shared_expert_intermediate_size"],
            &["ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram", "ngram_vocab_size_base"],
            &["make_ngram_vocab_size_divisible_by", "split_ngram_parts", "seed"],
            &["mtp", "mtp_num_hidden_layers", "num_mtp_layers", "mtp_layer_types", "mtp_use_dedicated_embeddings"],
            &["mamba_ssm_dtype", "output_router_logits", "router_aux_loss_coef"],
            &HF_INERT,
        ])?;
        if t.flag("attention_bias")?.unwrap_or(false) {
            return t.refuse("projection biases");
        }
        if t.flag("tie_word_embeddings")?.unwrap_or(false) || c.flag("tie_word_embeddings")?.unwrap_or(false) {
            return t.refuse("a tied head (no released Qwen4 MoE has one)");
        }
        if let Some(act) = t.str("hidden_act")?.filter(|a| *a != "silu") {
            return t.refuse(format!("hidden_act {act:?} (silu is the one implemented)"));
        }
        if !t.flag("norm_topk_prob")?.unwrap_or(true) {
            return t.refuse("routing weights that are not renormalised (`norm_topk_prob` false)");
        }

        let blocks = positive(&t, "num_hidden_layers")?;
        if blocks > MOST_BLOCKS as u64 {
            return t.shape_error(format!("{blocks} layers"));
        }
        let mixers = match t.list("layer_types")? {
            Some(l) if l.len() as u64 != blocks => return t.shape_error(format!("`layer_types` has {} entries for {blocks} layers", l.len())),
            Some(l) => l.iter().map(|v| mixer(&t, v)).collect::<Result<Vec<_>, _>>()?,
            None => {
                let every = or_default(&t, "full_attention_interval", 4)?;
                (1..=blocks).map(|i| if i % every == 0 { Mixer::SparseAttention } else { Mixer::DeltaNet }).collect()
            }
        };
        let branches = positive(&t, "hc_count")?;
        if branches < 2 {
            return t.refuse("`hc_count` is 1: the gated residual mixes at least two streams");
        }
        let attention = sparse_attention(&t)?;
        let vocab = positive(&t, "vocab_size")?;
        let dim = positive(&t, "hidden_size")?;
        Config {
            arch,
            vocab,
            dim,
            norm_eps: t.factor("rms_norm_eps")?.unwrap_or(1e-6),
            max_position: or_default(&t, "max_position_embeddings", 32_768)?,
            bos: t.int("bos_token_id")?,
            eos: eos_ids(&t, generation)?,
            branches,
            rank: positive(&t, "hc_lowrank")?,
            delta_net: delta_net(&t)?,
            moe: moe(&t)?,
            ngram: ngram(&t, vocab, dim, &mixers)?,
            draft: draft(&t, attention.rope_theta)?,
            attention,
            mixers,
        }
        .checked(&t)
    }

    /// A list of tensors is made of these numbers. Each is a side of one, or two of them multiplied are, and a side
    /// has 32 bits: what a list adds to that, or doubles, stays a number. So does the size of a table of rows. And a
    /// head has an entry for each element in tables that are made at once ([`Config::rope_table`]).
    fn checked(self, k: &Keys) -> Result<Config, FormatError> {
        let (d, a, m) = (&self.delta_net, &self.attention, &self.moe);
        let mut sides = vec![
            ("the vocabulary", [self.vocab, 1]),
            ("the streams of the residual", [self.branches, self.dim]),
            ("the rank of the residual", [self.rank, 1]),
            ("the rows of the key heads", [d.key_heads, d.key_dim]),
            ("the rows of the value heads", [d.value_heads, d.value_dim]),
            ("the tokens of a convolution", [d.conv, 1]),
            ("the rows of the q heads", [a.q_heads, a.head_dim]),
            ("the rows of the KV heads", [a.kv_heads, a.head_dim]),
            ("the rows of the index heads", [a.index_heads, a.index_dim]),
            ("the routed experts", [m.experts, 1]),
            ("the rows of a routed expert", [m.hidden, 1]),
            ("the rows of the shared expert", [m.shared_hidden, 1]),
        ];
        if let Some(n) = &self.ngram {
            sides.extend([
                ("the tokens of the n-gram convolution", [n.conv, 1]),
                ("the n-gram values of a token", [n.embed_dim, 1]),
                ("the rows of the n-gram table", [n.table_rows, 1]),
            ]);
        }
        for (what, factors) in sides {
            let what = format!("{}: {what}", k.what());
            check_shape(&what, &[product(&what, &factors)?])?;
        }
        check_head(k.what(), a.head_dim.max(a.index_dim))?;
        Ok(self)
    }

    /// What a program reads (`docs/ADRs/ADR-014-muse-qwen4.md` §4). Nothing in it depends on how the
    /// checkpoint stores its weights.
    pub fn to_canonical(&self) -> Value {
        let (d, a, m) = (&self.delta_net, &self.attention, &self.moe);
        json!({
            "sparkplug_arch": self.arch.name(),
            "vocab_size": self.vocab,
            "dim": self.dim,
            "norm_eps": self.norm_eps,
            "max_position_embeddings": self.max_position,
            "bos_token_id": self.bos,
            "eos_token_ids": self.eos,
            "mixers": self.mixers.iter().map(|m| match m { Mixer::DeltaNet => "delta_net", Mixer::SparseAttention => "sparse_attention" }).collect::<Vec<_>>(),
            "residual": {"branches": self.branches, "rank": self.rank},
            "delta_net": {
                "key_heads": d.key_heads, "value_heads": d.value_heads, "key_dim": d.key_dim, "value_dim": d.value_dim, "conv": d.conv, "gate": d.gate,
            },
            "sparse_attention": {
                "q_heads": a.q_heads, "kv_heads": a.kv_heads, "head_dim": a.head_dim, "rotary_dim": a.rotary_dim, "rope_theta": a.rope_theta,
                "index": {"heads": a.index_heads, "dim": a.index_dim, "group": a.index_group, "budget": a.index_budget},
            },
            "moe": {"experts": m.experts, "top_k": m.top_k, "hidden": m.hidden, "shared_hidden": m.shared_hidden},
            "ngram": self.ngram.as_ref().map(|n| json!({
                "block": n.block, "embed_dim": n.embed_dim, "heads_per_n": n.heads_per_n, "max_n": n.max_n, "conv": n.conv, "eos": n.eos,
                "table_rows": n.table_rows, "multipliers": n.hash.multipliers, "head_rows": n.hash.head_rows, "head_offsets": n.hash.head_offsets,
            })),
            "draft": self.draft,
        })
    }

    /// Reads what [`Config::to_canonical`] wrote: the parameters of an artifact, which its tensors are
    /// held to. The checks are those that a list of tensors needs; what the numbers mean is the
    /// runtime's to check (`sparkplug_models::qwen4::Config`).
    pub fn from_canonical(params: &Value) -> Result<Config, FormatError> {
        let p = Keys::of(params, "params.json")?;
        let Some(arch) = p.str("sparkplug_arch")?.and_then(arch_named) else {
            return p.refuse(format!("sparkplug_arch {} is not a Qwen4 MoE model", params["sparkplug_arch"]));
        };
        p.only(&[
            &["sparkplug_arch", "vocab_size", "dim", "norm_eps", "max_position_embeddings", "bos_token_id", "eos_token_ids"],
            &["mixers", "residual", "delta_net", "sparse_attention", "moe", "ngram", "draft"],
        ])?;
        let mixers = p.list("mixers")?.unwrap_or(&[]).iter().map(|m| match m.as_str() {
            Some("delta_net") => Ok(Mixer::DeltaNet),
            Some("sparse_attention") => Ok(Mixer::SparseAttention),
            _ => p.refuse(format!("a mixer of type {m}")),
        });
        let mixers = mixers.collect::<Result<Vec<_>, _>>()?;
        if mixers.is_empty() || mixers.len() > MOST_BLOCKS {
            return p.shape_error(format!("{} blocks", mixers.len()));
        }
        let residual = part(&p, "residual", &["branches", "rank"])?;
        let d = part(&p, "delta_net", &["key_heads", "value_heads", "key_dim", "value_dim", "conv", "gate"])?;
        let a = part(&p, "sparse_attention", &["q_heads", "kv_heads", "head_dim", "rotary_dim", "rope_theta", "index"])?;
        let i = part(&a, "index", &["heads", "dim", "group", "budget"])?;
        let m = part(&p, "moe", &["experts", "top_k", "hidden", "shared_hidden"])?;
        let attention = SparseAttention {
            q_heads: positive(&a, "q_heads")?,
            kv_heads: positive(&a, "kv_heads")?,
            head_dim: positive(&a, "head_dim")?,
            rotary_dim: positive(&a, "rotary_dim")?,
            rope_theta: a.need_num("rope_theta")?,
            index_heads: positive(&i, "heads")?,
            index_dim: positive(&i, "dim")?,
            index_group: positive(&i, "group")?,
            index_budget: positive(&i, "budget")?,
        };
        let turned = attention.rotary_dim;
        if turned % 2 != 0 || [attention.head_dim, attention.index_dim].iter().any(|h| h % 2 != 0 || turned > *h) {
            return a.shape_error(format!("{turned} elements turn, of heads of {} and {}", attention.head_dim, attention.index_dim));
        }
        Config {
            arch,
            vocab: positive(&p, "vocab_size")?,
            dim: positive(&p, "dim")?,
            // What a norm adds under its root: one that is not above 0 is no model's, whoever wrote the file.
            norm_eps: match p.factor("norm_eps")? {
                Some(eps) => eps,
                None => p.need_num("norm_eps")?,
            },
            max_position: positive(&p, "max_position_embeddings")?,
            bos: p.int("bos_token_id")?,
            eos: ints(&p, "eos_token_ids")?,
            branches: positive(&residual, "branches")?,
            rank: positive(&residual, "rank")?,
            delta_net: DeltaNet {
                key_heads: positive(&d, "key_heads")?,
                value_heads: positive(&d, "value_heads")?,
                key_dim: positive(&d, "key_dim")?,
                value_dim: positive(&d, "value_dim")?,
                conv: positive(&d, "conv")?,
                gate: d.str("gate")?.map_or_else(|| d.refuse("no `gate`"), |g| Ok(g.to_string()))?,
            },
            attention,
            moe: Moe {
                experts: positive(&m, "experts")?,
                top_k: positive(&m, "top_k")?,
                hidden: positive(&m, "hidden")?,
                shared_hidden: positive(&m, "shared_hidden")?,
            },
            ngram: p.object("ngram")?.map(|n| canonical_ngram(&n, &mixers)).transpose()?,
            draft: p.flag("draft")?.map_or_else(|| p.refuse("no `draft`"), Ok)?,
            mixers,
        }
        .checked(&p)
    }

    /// The inverse frequencies of the elements of a head that turn, then zeros for those that do not:
    /// half as many as the wider of an attention's and an index's heads has elements.
    pub fn rope_table(&self) -> (Vec<u64>, Vec<f32>) {
        let a = &self.attention;
        let mut f = Rope::plain(a.rope_theta).inv_freq(a.rotary_dim);
        f.resize((a.head_dim.max(a.index_dim) / 2) as usize, 0.0);
        (vec![f.len() as u64], f)
    }
}

/// The object `key`, which has the keys `known` and no others.
fn part<'a>(k: &Keys<'a>, key: &str, known: &[&str]) -> Result<Keys<'a>, FormatError> {
    let Some(o) = k.object(key)? else { return k.refuse(format!("no `{key}`")) };
    o.only(&[known])?;
    Ok(o)
}

fn ints(k: &Keys, key: &str) -> Result<Vec<u64>, FormatError> {
    let list = k.list(key)?.unwrap_or(&[]);
    list.iter().map(|v| v.as_u64().map_or_else(|| k.shape_error(format!("`{key}` holds {v}")), Ok)).collect()
}

fn canonical_ngram(n: &Keys, mixers: &[Mixer]) -> Result<Ngram, FormatError> {
    n.only(&[&["block", "embed_dim", "heads_per_n", "max_n", "conv", "table_rows", "multipliers", "head_rows", "head_offsets", "eos"]])?;
    let hash = NgramHash { multipliers: ints(n, "multipliers")?, head_rows: ints(n, "head_rows")?, head_offsets: ints(n, "head_offsets")? };
    let g = Ngram {
        block: n.need_int("block")?,
        embed_dim: positive(n, "embed_dim")?,
        heads_per_n: positive(n, "heads_per_n")?,
        max_n: positive(n, "max_n")?,
        conv: positive(n, "conv")?,
        table_rows: positive(n, "table_rows")?,
        eos: n.need_int("eos")?,
        parts: 1,
        hash,
    };
    let heads = ngram_heads(g.max_n, g.heads_per_n).filter(|heads| g.embed_dim % heads == 0);
    if heads != Some(g.hash.head_rows.len() as u64) {
        return n.shape_error(format!("{} heads for n-grams of up to {} tokens, {} values", g.hash.head_rows.len(), g.max_n, g.embed_dim));
    }
    if mixers.get(g.block as usize) != Some(&Mixer::DeltaNet) {
        return n.shape_error(format!("block {} is not a delta_net block", g.block));
    }
    Ok(g)
}

fn delta_net(t: &Keys) -> Result<DeltaNet, FormatError> {
    let d = DeltaNet {
        key_heads: positive(t, "linear_num_key_heads")?,
        value_heads: positive(t, "linear_num_value_heads")?,
        key_dim: positive(t, "linear_key_head_dim")?,
        value_dim: positive(t, "linear_value_head_dim")?,
        conv: or_default(t, "linear_conv_kernel_dim", 4)?,
        // Unset, the gate has the activation of the MLPs.
        gate: t.str("output_gate_type")?.unwrap_or("silu").to_string(),
    };
    if d.value_heads % d.key_heads != 0 {
        return t.shape_error(format!("{} value heads over {} key heads", d.value_heads, d.key_heads));
    }
    if !matches!(d.gate.as_str(), "sigmoid" | "silu") {
        return t.refuse(format!("output_gate_type {:?} (sigmoid or silu)", d.gate));
    }
    Ok(d)
}

fn sparse_attention(t: &Keys) -> Result<SparseAttention, FormatError> {
    let head_dim = positive(t, "head_dim")?;
    let (rope_theta, rotary_dim) = rotation(t, head_dim)?;
    let a = SparseAttention {
        q_heads: positive(t, "num_attention_heads")?,
        kv_heads: positive(t, "num_key_value_heads")?,
        head_dim,
        rotary_dim,
        rope_theta,
        index_heads: positive(t, "indexer_n_heads")?,
        index_dim: positive(t, "indexer_head_dim")?,
        index_group: positive(t, "indexer_compress_ratio")?,
        index_budget: positive(t, "indexer_budget")?,
    };
    if a.q_heads % a.kv_heads != 0 {
        return t.shape_error(format!("{} q heads over {} KV heads", a.q_heads, a.kv_heads));
    }
    if positive(t, "indexer_kv_heads")? != 1 {
        return t.refuse("`indexer_kv_heads` above 1: a group of tokens has one index key");
    }
    if a.index_budget % a.index_group != 0 {
        return t.shape_error(format!("a budget of {} tokens in groups of {}", a.index_budget, a.index_group));
    }
    if a.rotary_dim > a.index_dim {
        return t.shape_error(format!("{} rotated elements in an index head of {}", a.rotary_dim, a.index_dim));
    }
    Ok(a)
}

/// The base of the rotation, and how many elements of a head it turns.
fn rotation(t: &Keys, head_dim: u64) -> Result<(f64, u64), FormatError> {
    let Some(r) = t.object("rope_parameters")? else { return t.refuse("no `rope_parameters`: the base of the rotation is not known") };
    // The three axes of M-RoPE are one position for text, whatever elements each of them turns.
    r.only(&[&["rope_type", "rope_theta", "partial_rotary_factor", "mrope_section", "mrope_interleaved"]])?;
    if let Some(kind) = r.str("rope_type")?.filter(|k| *k != "default") {
        return r.refuse(format!("rope_type {kind:?} (no released Qwen4 MoE scales its rotation)"));
    }
    let part = r.num("partial_rotary_factor")?;
    match (part, t.num("partial_rotary_factor")?) {
        (inner, Some(outer)) if inner.unwrap_or(1.0) != outer => {
            return t.refuse(format!("`partial_rotary_factor` is {outer} at the top level and {inner:?} inside rope_parameters: which one holds?"));
        }
        _ => {}
    }
    let theta = r.need_num("rope_theta")?;
    let turned = head_dim as f64 * part.unwrap_or(1.0);
    if theta <= 1.0 || turned < 2.0 || turned > head_dim as f64 || turned % 2.0 != 0.0 {
        return r.refuse(format!("base {theta}, {turned} elements of a head of {head_dim}"));
    }
    Ok((theta, turned as u64))
}

fn moe(t: &Keys) -> Result<Moe, FormatError> {
    let m = Moe {
        experts: positive(t, "num_experts")?,
        top_k: positive(t, "num_experts_per_tok")?,
        hidden: positive(t, "moe_intermediate_size")?,
        shared_hidden: positive(t, "shared_expert_intermediate_size")?,
    };
    if m.top_k > m.experts {
        return t.shape_error(format!("{} of {} experts", m.top_k, m.experts));
    }
    Ok(m)
}

fn ngram(t: &Keys, vocab: u64, dim: u64, mixers: &[Mixer]) -> Result<Option<Ngram>, FormatError> {
    let id = match t.list("ple_layer_ids")? {
        None => return Ok(None),
        Some([id]) => id,
        Some(ids) => return t.refuse(format!("{} n-gram layers (`ple_layer_ids`; released models have one)", ids.len())),
    };
    // Counted from one.
    let block = match id.as_u64().and_then(|i| i.checked_sub(1)) {
        Some(b) if mixers.get(b as usize) == Some(&Mixer::DeltaNet) => b,
        _ => return t.refuse(format!("`ple_layer_ids` holds {id}, which is not a linear_attention layer (they are counted from 1)")),
    };
    let (max_n, heads_per_n) = (or_default(t, "ngram_size", 3)?, or_default(t, "heads_per_ngram", 8)?);
    let embed_dim = or_default(t, "ple_embed_dim", dim)?;
    let heads = match ngram_heads(max_n, heads_per_n) {
        Some(heads) if embed_dim % heads == 0 => heads,
        Some(heads) => return t.shape_error(format!("{embed_dim} n-gram values over {heads} heads")),
        None => return t.shape_error(format!("n-grams of up to {max_n} tokens with {heads_per_n} heads for each length")),
    };
    let seed = match t.names().any(|n| n == "seed") {
        true => t.need_int("seed")?,
        false => 1234,
    };
    // The heads have distinct numbers of rows, from this one on. So many of them are at least so many rows, and those of
    // a tensor have 32 bits. Above that nothing is searched: the search would be as long as the numbers say.
    let from = positive(t, "ngram_vocab_size_base")?;
    let least = heads.checked_mul(from).zip(heads.checked_mul(heads - 1)).and_then(|(rows, more)| rows.checked_add(more / 2));
    if least.is_none_or(|rows| rows > u32::MAX as u64) {
        return t.shape_error(format!("an n-gram table with {heads} heads of {from} rows or more each: the tensor table does not hold so many rows"));
    }
    let hash = NgramHash::derive(vocab, max_n, heads, from, seed);
    let parts = positive(t, "split_ngram_parts")?;
    let table_rows = hash.rows().next_multiple_of(or_default(t, "make_ngram_vocab_size_divisible_by", 128)?);
    if table_rows % parts != 0 {
        return t.shape_error(format!("{table_rows} n-gram rows in {parts} parts"));
    }
    let eos = match t.get("eos_token_id") {
        Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
        Some(v) => v.as_u64(),
        None => None,
    };
    let Some(eos) = eos else { return t.refuse("no eos_token_id: n-grams do not reach across the end of a text") };
    Ok(Some(Ngram { block, embed_dim, heads_per_n, max_n, conv: or_default(t, "ple_conv_kernel_size", 4)?, table_rows, hash, eos, parts }))
}

/// Whether there is a draft layer, and that it is the one vLLM and SGLang run: one block with sparse
/// attention, the target's embeddings and the target's rotation.
fn draft(t: &Keys, rope_theta: f64) -> Result<bool, FormatError> {
    let mtp = t.object("mtp")?;
    let mut counts = vec![t.int("mtp_num_hidden_layers")?, t.int("num_mtp_layers")?];
    let mut kinds: Vec<&Value> = t.list("mtp_layer_types")?.unwrap_or(&[]).iter().collect();
    if let Some(m) = &mtp {
        // No implementation reads `hybrid`.
        m.only(&[&["num_hidden_layers", "layer_types", "rope_theta", "hybrid"]])?;
        counts.push(m.int("num_hidden_layers")?);
        kinds.extend(m.list("layer_types")?.unwrap_or(&[]));
        if let Some(b) = m.num("rope_theta")?.filter(|b| *b != rope_theta) {
            return m.refuse(format!("rope_theta {b}, the text model's {rope_theta}"));
        }
    }
    if t.flag("mtp_use_dedicated_embeddings")?.unwrap_or(false) {
        return t.refuse("a draft layer with embeddings of its own (`mtp_use_dedicated_embeddings`)");
    }
    let counts: Vec<u64> = counts.into_iter().flatten().collect();
    if counts.iter().any(|n| *n != counts[0] || *n > 1) {
        return t.refuse(format!("draft layers: {counts:?} (one is read)"));
    }
    let draft = counts.first() == Some(&1);
    if draft {
        for k in kinds {
            if mixer(t, k)? != Mixer::SparseAttention {
                return t.refuse(format!("a draft layer of type {k}"));
            }
        }
    }
    Ok(draft)
}

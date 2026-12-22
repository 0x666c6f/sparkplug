//! The tensors a Qwen4 MoE checkpoint has, in the three forms it is released in.
use sparkplug_core::layouts::ExpertGeom;

use super::config::{Config, Mixer};
use crate::convert::safetensors::Checkpoint;

/// How the routed experts and the n-gram table are stored. Everything else is BF16 in all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Form {
    /// Two tensors for a block's experts together, BF16.
    Bf16,
    /// Three FP8 E4M3 tensors per expert, each with a scale per block of 128 × 128, and one scale
    /// for the whole table.
    Fp8,
    /// Three NVFP4 tensors per expert of a block, each with an E4M3 scale per 16 columns of a row and
    /// two numbers for all of it: a second scale, and that of the activations. The draft layer's
    /// experts are those of [`Form::Bf16`], and the table is that of [`Form::Fp8`].
    Nvfp4,
}

impl Form {
    /// The form of a checkpoint that passed [`super::check`]: its experts' own type says it.
    pub fn of(ckpt: &Checkpoint) -> Form {
        match ckpt.tensors.get(&format!("{LANGUAGE}.layers.0.mlp.experts.0.gate_proj.weight")).map(|t| t.dtype.as_str()) {
            Some("U8") => Form::Nvfp4,
            Some(_) => Form::Fp8,
            None => Form::Bf16,
        }
    }

    /// How the experts of a block, or those of the draft layer, are stored.
    pub(super) fn experts(self, draft: bool) -> Form {
        if draft && self == Form::Nvfp4 {
            Form::Bf16
        } else {
            self
        }
    }

    /// The type of the n-gram table, and of the one scale of its codes.
    pub(super) fn table(self) -> (&'static str, Option<&'static str>) {
        match self {
            Form::Bf16 => ("BF16", None),
            Form::Fp8 => ("F8_E4M3", Some("BF16")),
            Form::Nvfp4 => ("F8_E4M3", Some("F32")),
        }
    }
}

/// Rows and columns that share an FP8 expert's scale.
pub const FP8_BLOCK: u64 = sparkplug_core::layouts::FP8_BLOCK as u64;

/// The part of the model a tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Part {
    Embedding,
    Head,
    /// The gated residuals, the last mixer included.
    Residual,
    DeltaNet,
    SparseAttention,
    /// Routers, shared experts and their gates.
    Router,
    Experts,
    /// The n-gram layer without its table.
    Ngram,
    NgramTable,
    /// The draft layer: all of `mtp.`.
    Draft,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wanted {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<u64>,
    pub part: Part,
}

impl Wanted {
    pub fn elems(&self) -> u64 {
        self.shape.iter().product()
    }
    pub fn bytes(&self) -> u64 {
        self.elems()
            * match self.dtype {
                "F8_E4M3" | "U8" => 1,
                "BF16" => 2,
                "F32" => 4,
                _ => 8,
            }
    }
}

pub(super) const LANGUAGE: &str = "model.language_model";
pub(super) const DRAFT: &str = "mtp";

struct List {
    form: Form,
    out: Vec<Wanted>,
}

impl List {
    fn put(&mut self, part: Part, name: String, dtype: &'static str, shape: &[u64]) {
        self.out.push(Wanted { name, dtype, shape: shape.to_vec(), part });
    }

    fn weight(&mut self, part: Part, name: String, shape: &[u64]) {
        self.put(part, format!("{name}.weight"), "BF16", shape);
    }

    fn residual(&mut self, part: Part, p: &str, c: &Config, inject: bool) {
        let streams = c.branches * c.dim;
        self.weight(part, format!("{p}.hc_norm"), &[streams]);
        self.weight(part, format!("{p}.input_mix_weight_down"), &[c.rank, streams]);
        self.weight(part, format!("{p}.input_mix_weight_up"), &[streams, c.rank]);
        if inject {
            self.weight(part, format!("{p}.block_inject_weight"), &[c.branches, streams]);
        }
    }

    fn block(&mut self, p: &str, c: &Config, mixer: Mixer, draft: bool) {
        let of = |part: Part| if draft { Part::Draft } else { part };
        let d = c.dim;
        self.residual(of(Part::Residual), &format!("{p}.attn_hyper_connection"), c, true);
        self.residual(of(Part::Residual), &format!("{p}.mlp_hyper_connection"), c, true);
        match mixer {
            Mixer::DeltaNet => {
                let (part, p, n) = (of(Part::DeltaNet), format!("{p}.linear_attn"), &c.delta_net);
                let (k, v) = (n.key_heads * n.key_dim, n.value_heads * n.value_dim);
                self.put(part, format!("{p}.A_log"), "BF16", &[n.value_heads]);
                self.put(part, format!("{p}.dt_bias"), "BF16", &[n.value_heads]);
                self.weight(part, format!("{p}.conv1d"), &[2 * k + v, 1, n.conv]);
                self.weight(part, format!("{p}.in_proj_qkv"), &[2 * k + v, d]);
                self.weight(part, format!("{p}.in_proj_z"), &[v, d]);
                self.weight(part, format!("{p}.in_proj_a"), &[n.value_heads, d]);
                self.weight(part, format!("{p}.in_proj_b"), &[n.value_heads, d]);
                self.weight(part, format!("{p}.norm"), &[n.value_dim]);
                self.weight(part, format!("{p}.out_proj"), &[d, v]);
            }
            Mixer::SparseAttention => {
                let (part, p, a) = (of(Part::SparseAttention), format!("{p}.self_attn"), &c.attention);
                self.weight(part, format!("{p}.q_proj"), &[2 * a.q_heads * a.head_dim, d]);
                self.weight(part, format!("{p}.k_proj"), &[a.kv_heads * a.head_dim, d]);
                self.weight(part, format!("{p}.v_proj"), &[a.kv_heads * a.head_dim, d]);
                self.weight(part, format!("{p}.o_proj"), &[d, a.q_heads * a.head_dim]);
                self.weight(part, format!("{p}.q_norm"), &[a.head_dim]);
                self.weight(part, format!("{p}.k_norm"), &[a.head_dim]);
                self.weight(part, format!("{p}.indexer.index_qk_proj"), &[(a.index_heads + 1) * a.index_dim, d]);
                self.weight(part, format!("{p}.indexer.q_layernorm"), &[a.index_dim]);
                self.weight(part, format!("{p}.indexer.k_layernorm"), &[a.index_dim]);
            }
        }
        let (part, m) = (of(Part::Router), &c.moe);
        self.weight(part, format!("{p}.mlp.gate"), &[m.experts, d]);
        self.weight(part, format!("{p}.mlp.shared_expert_gate"), &[1, d]);
        self.weight(part, format!("{p}.mlp.shared_expert.gate_proj"), &[m.shared_hidden, d]);
        self.weight(part, format!("{p}.mlp.shared_expert.up_proj"), &[m.shared_hidden, d]);
        self.weight(part, format!("{p}.mlp.shared_expert.down_proj"), &[d, m.shared_hidden]);
        let part = of(Part::Experts);
        let matrices = [("gate_proj", m.hidden, d), ("up_proj", m.hidden, d), ("down_proj", d, m.hidden)];
        match self.form.experts(draft) {
            Form::Bf16 => {
                self.put(part, format!("{p}.mlp.experts.gate_up_proj"), "BF16", &[m.experts, 2 * m.hidden, d]);
                self.put(part, format!("{p}.mlp.experts.down_proj"), "BF16", &[m.experts, d, m.hidden]);
            }
            Form::Fp8 => {
                for e in 0..m.experts {
                    for (name, n, k) in matrices {
                        let name = format!("{p}.mlp.experts.{e}.{name}.weight");
                        self.put(part, format!("{name}_scale_inv"), "F32", &[n.div_ceil(FP8_BLOCK), k.div_ceil(FP8_BLOCK)]);
                        self.put(part, name, "F8_E4M3", &[n, k]);
                    }
                }
            }
            Form::Nvfp4 => {
                for e in 0..m.experts {
                    for (name, n, k) in matrices {
                        let name = format!("{p}.mlp.experts.{e}.{name}");
                        self.put(part, format!("{name}.weight"), "U8", &[n, k / 2]);
                        self.put(part, format!("{name}.weight_scale"), "F8_E4M3", &[n, k / ExpertGeom::NVFP4_GROUP as u64]);
                        self.put(part, format!("{name}.weight_scale_2"), "F32", &[]);
                        self.put(part, format!("{name}.input_scale"), "F32", &[]);
                    }
                }
            }
        }
    }
}

/// Every tensor of the text model and its draft layer.
pub fn inventory(c: &Config, form: Form) -> Vec<Wanted> {
    let mut l = List { form, out: vec![] };
    l.weight(Part::Embedding, format!("{LANGUAGE}.embed_tokens"), &[c.vocab, c.dim]);
    l.weight(Part::Head, "lm_head".into(), &[c.vocab, c.dim]);
    l.residual(Part::Residual, &format!("{LANGUAGE}.hyper_connection_mixer"), c, false);
    for (i, &mixer) in c.mixers.iter().enumerate() {
        l.block(&format!("{LANGUAGE}.layers.{i}"), c, mixer, false);
    }
    if let Some(n) = &c.ngram {
        let (p, streams) = (format!("{LANGUAGE}.layers.{}.ple", n.block), c.branches * c.dim);
        l.weight(Part::Ngram, format!("{p}.key_proj"), &[streams, n.embed_dim]);
        l.weight(Part::Ngram, format!("{p}.value_proj"), &[c.dim, n.embed_dim]);
        for norm in ["norm_key", "norm_query", "norm_conv"] {
            l.weight(Part::Ngram, format!("{p}.{norm}"), &[streams]);
        }
        l.weight(Part::Ngram, format!("{p}.conv1d"), &[streams, 1, n.conv]);
        let p = format!("{p}.ple_embedding");
        l.put(Part::Ngram, format!("{p}.layer_multipliers"), "I64", &[n.max_n]);
        l.put(Part::Ngram, format!("{p}.ngram_heads_vocab_sizes"), "I64", &[n.heads()]);
        l.put(Part::Ngram, format!("{p}.ngram_heads_offsets"), "I64", &[n.heads()]);
        let ((dtype, scale), table) = (form.table(), format!("{p}.ngram_embedding"));
        for i in 0..n.parts {
            l.put(Part::NgramTable, format!("{table}.shard_{i}.weight"), dtype, &[n.table_rows / n.parts, n.head_dim()]);
        }
        if let Some(scale) = scale {
            l.put(Part::NgramTable, format!("{table}.weight_scale"), scale, &[1]);
        }
    }
    if c.draft {
        for name in ["fc_embedding", "fc_hidden"] {
            l.weight(Part::Draft, format!("{DRAFT}.{name}"), &[c.dim, c.dim]);
        }
        l.weight(Part::Draft, format!("{DRAFT}.pre_fc_norm_embedding"), &[c.dim]);
        l.weight(Part::Draft, format!("{DRAFT}.pre_fc_norm_hidden"), &[c.branches * c.dim]);
        l.residual(Part::Draft, &format!("{DRAFT}.hyper_connection_mixer"), c, false);
        l.block(&format!("{DRAFT}.layers.0"), c, Mixer::SparseAttention, true);
    }
    l.out
}

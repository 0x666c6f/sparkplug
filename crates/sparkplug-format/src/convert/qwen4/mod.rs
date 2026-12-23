//! Qwen4 MoE checkpoints (`model_type` `qwen4_moe`, Qwen4-35B-A3B): the text model, its n-gram table
//! and its draft layer, checked, read and planned as an artifact (WEIGHT_FORMAT.md §4.6, ADR-014).
//!
//! - [`Config`]: the parameters, every key of `config.json` read or refused;
//! - [`check`]: every tensor of the checkpoint wanted with its type and shape, left out by name (the
//!   vision tower), or refused; the stored constants of the n-gram hash against their derivation;
//! - [`Weights`]: the weights as `f32`, by the names and in the row order a program wants them
//!   ([`Weights::read`]), from any of the released forms;
//! - [`Stored`]: how the artifact arranges them.
//!
//! **An artifact is made of a release whose experts are quantized**, Qwen's in FP8 or NVIDIA's in NVFP4.
//! They and the table go in as they are ([`expert_record`]); from the BF16 release they would have to be
//! quantized here ([`convertible`]).
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde_json::Value;
use sparkplug_core::layouts::{fp8_matrix_decode, ExpertGeom};
use sparkplug_core::numerics::{bf16_slice_to_f32, bf16_to_f32, e4m3_to_f32};

use super::inventory::{account, Dims, LeftOut};
use super::keys::Keys;
use super::safetensors::Checkpoint;
use crate::formats::{fp8, not_finite, nvfp4, raw};
use crate::FormatError;

mod config;
mod hash;
mod inventory;
mod plan;

pub use config::{is_canonical, is_qwen4, Config, DeltaNet, Mixer, Moe, Ngram, SparseAttention};
pub use hash::NgramHash;
pub use inventory::{inventory, Form, Part, Wanted, FP8_BLOCK};
pub use plan::{Rows, Stored};

pub(super) use plan::tensors;

use inventory::{DRAFT, LANGUAGE};

/// Name prefix of the vision tower.
pub const VISION: [&str; 1] = ["model.visual."];

/// The parameters in `config.json`, and the form it declares, which the tensors' own types are checked
/// against.
pub fn declared(config: &[u8], generation_config: Option<&[u8]>) -> Result<(Config, Form), FormatError> {
    let c = Config::read(config, generation_config)?;
    let form = form(config, &c)?;
    Ok((c, form))
}

fn form(json: &[u8], c: &Config) -> Result<Form, FormatError> {
    let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("config.json: {e}")))?;
    let Some(q) = Keys::of(&v, "config.json")?.object("quantization_config")? else { return Ok(Form::Bf16) };
    if q.str("quant_method")? == Some("modelopt") {
        return modelopt(&q, c);
    }
    q.only(&[
        &["quant_method", "weight_block_size"],
        // How an engine may quantize activations, and names that the tensors' types say again.
        &["activation_scheme", "act_per_tensor", "weight_per_tensor", "modules_to_convert", "modules_to_not_convert"],
    ])?;
    let block = q.list("weight_block_size")?.unwrap_or(&[]);
    if q.str("quant_method")? != Some("fp8") || block.len() != 2 || block.iter().any(|b| b.as_u64() != Some(FP8_BLOCK)) {
        return q.refuse(format!("{:?} with blocks of {block:?} (fp8 with a scale per {FP8_BLOCK} × {FP8_BLOCK} is read)", q.str("quant_method")?));
    }
    Ok(Form::Fp8)
}

/// The quantization ModelOpt declares, if it is that of NVIDIA's release: the experts of every block in
/// NVFP4, the n-gram table in FP8, and nothing else.
fn modelopt(q: &Keys, c: &Config) -> Result<Form, FormatError> {
    q.only(&[
        &["quant_method", "quant_algo", "quantized_layers"],
        // The same by number format, and the names it leaves in BF16, which the tensors' types say again.
        &["config_groups", "ignore", "producer"],
    ])?;
    let group = ExpertGeom::NVFP4_GROUP as u64;
    let algorithm = |name: &str, group: Option<u64>| group.map_or(name.to_string(), |g| format!("{name} in groups of {g}"));
    let experts = (0..c.mixers.len()).map(|b| (format!("{LANGUAGE}.layers.{b}.mlp.experts"), algorithm("NVFP4", Some(group))));
    let mut want: BTreeMap<String, String> = experts.chain(c.ngram.iter().map(|n| (ngram_table(n), algorithm("FP8", None)))).collect();
    if let Some(layers) = q.object("quantized_layers")? {
        for name in layers.names() {
            let Some(l) = layers.object(name)? else { continue };
            l.only(&[&["quant_algo", "group_size"]])?;
            let is = algorithm(l.str("quant_algo")?.unwrap_or("no format"), l.int("group_size")?);
            match want.remove(name) {
                Some(want) if want == is => {}
                Some(want) => return q.refuse(format!("{name} in {is} ({want} is read)")),
                None => return q.refuse(format!("{name} in {is} (only the routed experts and the n-gram table are read quantized)")),
            }
        }
    }
    if let Some((name, want)) = want.first_key_value() {
        return q.refuse(format!("{name} is not in {want}"));
    }
    if [c.dim, c.moe.hidden].iter().any(|side| side % group != 0) {
        return q.refuse(format!("NVFP4 experts of {} × {}, and a scale covers {group} columns", c.moe.hidden, c.dim));
    }
    Ok(Form::Nvfp4)
}

/// A checkpoint that is complete and understood: its parameters, its form, and what is left out.
pub fn check(ckpt: &Checkpoint) -> Result<(Config, Form, Option<LeftOut>), FormatError> {
    let (config, form) = declared(&ckpt.file("config.json")?, ckpt.file_if_any("generation_config.json")?.as_deref())?;
    // A routed expert, unless they are all in one, has tensors of its own, and so has a part of the n-gram table. They are
    // named one by one, for a checkpoint that can have them.
    let experts = if form == Form::Bf16 { 0 } else { config.moe.experts * config.mixers.len() as u64 };
    let parts = config.ngram.as_ref().map_or(0, |n| n.parts);
    if experts + parts > ckpt.tensors.len() as u64 {
        return Err(FormatError::Inventory(format!(
            "config.json: {} experts in each of {} layers and {parts} parts of an n-gram table, and the checkpoint has {} tensors",
            config.moe.experts,
            config.mixers.len(),
            ckpt.tensors.len()
        )));
    }
    let wanted = inventory(&config, form);
    for w in &wanted {
        ckpt.expect(&w.name, &w.shape, w.dtype)?;
    }
    let left_out = left_out(&config, form, ckpt)?;
    if let Some(n) = &config.ngram {
        let p = format!("{}.ple_embedding", ngram_layer(n));
        for (name, want) in
            [("layer_multipliers", &n.hash.multipliers), ("ngram_heads_vocab_sizes", &n.hash.head_rows), ("ngram_heads_offsets", &n.hash.head_offsets)]
        {
            let stored: Vec<u64> = ckpt.read(&format!("{p}.{name}"))?.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
            if stored != *want {
                return Err(FormatError::Inventory(format!(
                    "{p}.{name} holds {stored:?}, config.json implies {want:?}: the n-gram table was made with another hash"
                )));
            }
        }
    }
    Ok((config, form, left_out))
}

/// Accounts for every tensor of a checkpoint in `form`: read, or of the vision tower.
pub(super) fn left_out(c: &Config, form: Form, ckpt: &Checkpoint) -> Result<Option<LeftOut>, FormatError> {
    let read: HashSet<String> = inventory(c, form).into_iter().map(|w| w.name).collect();
    account(ckpt, &read, "the vision tower, left out", &VISION)
}

/// The parameters of a checkpoint that `sparkplug convert` can make an artifact of: one that passes
/// [`check`], in the form whose codes the artifact keeps.
pub fn convertible(ckpt: &Checkpoint) -> Result<Config, FormatError> {
    match check(ckpt)? {
        (config, Form::Fp8 | Form::Nvfp4, _) => Ok(config),
        (config, Form::Bf16, _) => Err(FormatError::Unsupported(format!(
            "Qwen4 MoE: the checkpoint is complete ({} tensors of the text model), but its experts and its n-gram table are BF16, and an artifact holds them \
             in the codes they were released with: convert the FP8 release (Qwen/Qwen4-35B-A3B-FP8), or NVIDIA's in NVFP4 (nvidia/Qwen4-35B-A3B-NVFP4). \
             Quantizing them here would make another model",
            inventory(&config, Form::Bf16).len()
        ))),
    }
}

/// The record of expert `e` of `experts`, their name before the number, as the release has it: codes and
/// scales, or in BF16 the gate, the up and the down projection, row by row.
pub(super) fn expert_record(ckpt: &Checkpoint, form: Form, experts: &str, g: ExpertGeom, e: u32) -> Result<Vec<u8>, FormatError> {
    let tensor = |part: &str| ckpt.read_finite(&format!("{experts}.{e}.{part}"));
    match form {
        Form::Bf16 => Ok([entry(ckpt, &format!("{experts}.gate_up_proj"), e as u64)?, entry(ckpt, &format!("{experts}.down_proj"), e as u64)?].concat()),
        Form::Fp8 => fp8::assemble(g, tensor),
        Form::Nvfp4 => nvfp4::assemble(g, tensor),
    }
}

/// Entry `e` of a BF16 tensor.
fn entry(ckpt: &Checkpoint, name: &str, e: u64) -> Result<Vec<u8>, FormatError> {
    let b = ckpt.read_rows(name, e, 1)?;
    match raw::first_non_finite(&b, 2) {
        Some((i, v)) => Err(FormatError::Inventory(not_finite(name, &ckpt.entry(name)?.shape, e as usize * b.len() / 2 + i, v))),
        None => Ok(b),
    }
}

/// The name of the n-gram layer in the checkpoint.
fn ngram_layer(n: &Ngram) -> String {
    format!("{LANGUAGE}.layers.{}.ple", n.block)
}

/// The name of the n-gram table, before the number of its part.
fn ngram_table(n: &Ngram) -> String {
    format!("{}.ple_embedding.ngram_embedding", ngram_layer(n))
}

/// The scale of all codes of an n-gram table in FP8.
pub(super) fn ngram_scale(ckpt: &Checkpoint, n: &Ngram) -> Result<f32, FormatError> {
    let name = format!("{}.weight_scale", ngram_table(n));
    match ckpt.read_f32(&name)?[..] {
        [s] if s > 0.0 => Ok(s),
        ref s => Err(FormatError::Inventory(format!("{name} holds {s:?}, a positive number is needed"))),
    }
}

/// Where a parameter comes from: tensors whose rows are stacked, and what is done to them.
struct Origin {
    tensors: Vec<String>,
    change: Change,
}

enum Change {
    None,
    /// The weight of a norm is stored as its distance from one.
    OnePlus,
    /// The first tensor holds, head by head, the rows of the query and then those of the output's
    /// gate: the gates of all heads go last, where [`super::muse`] has them.
    GatesLast,
    /// Entry `e` of tensors with one more dimension.
    Entry(u64),
}

/// A checkpoint that passed [`check`].
pub struct Source {
    pub config: Config,
    pub form: Form,
    pub left_out: Option<LeftOut>,
    ckpt: Checkpoint,
}

impl Source {
    pub fn open(dir: &Path) -> Result<Source, FormatError> {
        let ckpt = Checkpoint::open(dir)?;
        let (config, form, left_out) = check(&ckpt)?;
        Ok(Source { config, form, left_out, ckpt })
    }

    pub fn weights(&self) -> Weights<'_> {
        Weights { config: &self.config, form: self.form, ckpt: &self.ckpt }
    }

    /// [`Weights::read`].
    pub fn read(&self, name: &str) -> Result<Vec<f32>, FormatError> {
        self.weights().read(name)
    }

    /// [`Weights::tensors_of`].
    pub fn tensors_of(&self, name: &str) -> Result<Vec<String>, FormatError> {
        self.weights().tensors_of(name)
    }

    /// [`Weights::ngram_rows`].
    pub fn ngram_rows(&self, rows: &[u64]) -> Result<Vec<f32>, FormatError> {
        self.weights().ngram_rows(rows)
    }
}

/// The weights of a checkpoint that passed [`check`], by parameter.
#[derive(Clone, Copy)]
pub struct Weights<'a> {
    pub config: &'a Config,
    pub form: Form,
    pub ckpt: &'a Checkpoint,
}

impl<'a> Weights<'a> {
    /// The weights an artifact is made of: `ckpt` passed [`convertible`], which gave `dims`.
    pub(super) fn of(dims: &'a Dims, ckpt: &'a Checkpoint) -> Result<Weights<'a>, FormatError> {
        let config = dims.qwen4.as_ref().ok_or_else(|| FormatError::Invalid("parameters of a Qwen4 MoE model asked of another one".into()))?;
        Ok(Weights { config, form: Form::of(ckpt), ckpt })
    }

    /// The parameter `name`, row-major:
    ///
    /// | name | rows |
    /// |---|---|
    /// | `embed`, `head` | the vocabulary |
    /// | `final_residual.{norm,mix_in,mix_out}` | a residual without an injection |
    /// | `blocks.{i}.{mixer,ffn}_residual.{norm,mix_in,mix_out}` | `mix_in`: the low-rank rows, then one row per stream for the injection |
    /// | `blocks.{i}.delta_net.{input,decay_beta,conv,decay,norm,output}` | `input`: q, k, v, gate; `decay_beta`: decay, β; `decay`: `A_log`, `dt_bias` |
    /// | `blocks.{i}.sparse_attention.{input,q_norm,k_norm,output}` | `input`: q heads, k heads, v heads, gate |
    /// | `blocks.{i}.sparse_attention.index.{input,q_norm,k_norm}` | `input`: q heads, the key |
    /// | `blocks.{i}.moe.{router,shared_gate,shared_in,shared_out}` | `shared_in`: gate, up |
    /// | `blocks.{i}.moe.experts.{e}.{in,out}` | `in`: gate, up |
    /// | `blocks.{i}.ngram.{input,key_norm,query_norm,conv_norm,conv}` | `input`: a key per stream, the value |
    /// | `draft.{embed_norm,embed_proj,hidden_norm,hidden_proj}`, `draft.final_residual.…`, `draft.blocks.0.…` | |
    ///
    /// Norms are the factors the model multiplies by. A weight that is not finite is refused.
    pub fn read(&self, name: &str) -> Result<Vec<f32>, FormatError> {
        let o = self.origin(name)?;
        let mut w = Vec::new();
        for t in &o.tensors {
            match o.change {
                Change::Entry(e) => w.extend(bf16_slice_to_f32(&entry(self.ckpt, t, e)?)),
                _ => w.extend(self.values(t)?),
            }
        }
        match o.change {
            Change::OnePlus => w.iter_mut().for_each(|x| *x += 1.0),
            Change::GatesLast => w = self.gates_last(&w),
            Change::None | Change::Entry(_) => {}
        }
        Ok(w)
    }

    /// The tensors of the checkpoint [`Weights::read`] reads for `name`.
    pub fn tensors_of(&self, name: &str) -> Result<Vec<String>, FormatError> {
        let mut t = self.origin(name)?.tensors;
        let scales = t.iter().flat_map(|t| ["_scale_inv", "_scale", "_scale_2"].map(|s| format!("{t}{s}")));
        let scales: Vec<String> = scales.filter(|s| self.ckpt.tensors.contains_key(s)).collect();
        t.extend(scales);
        Ok(t)
    }

    /// Rows of the n-gram table, one after another. Each is read by itself: this is what a gather
    /// from the file costs.
    pub fn ngram_rows(&self, rows: &[u64]) -> Result<Vec<f32>, FormatError> {
        let Some(n) = &self.config.ngram else { return Err(FormatError::Inventory("the model has no n-gram table".into())) };
        let (table, per_part) = (ngram_table(n), n.table_rows / n.parts);
        let scale = match self.form {
            Form::Bf16 => 1.0,
            Form::Fp8 | Form::Nvfp4 => ngram_scale(self.ckpt, n)?,
        };
        let mut out = Vec::with_capacity(rows.len() * n.head_dim() as usize);
        for &r in rows {
            if r >= n.table_rows {
                return Err(FormatError::Invalid(format!("n-gram row {r} of {}", n.table_rows)));
            }
            let b = self.ckpt.read_rows(&format!("{table}.shard_{}.weight", r / per_part), r % per_part, 1)?;
            match self.form {
                Form::Bf16 => out.extend(b.chunks_exact(2).map(|x| bf16_to_f32(u16::from_le_bytes([x[0], x[1]])))),
                Form::Fp8 | Form::Nvfp4 => out.extend(b.iter().map(|&c| e4m3_to_f32(c) * scale)),
            }
        }
        Ok(out)
    }

    /// A tensor's values: BF16, F32, or codes times their scales, FP8 or NVFP4.
    fn values(&self, name: &str) -> Result<Vec<f32>, FormatError> {
        let e = self.ckpt.entry(name)?;
        let of = |suffix: &str| self.ckpt.read_finite(&format!("{name}{suffix}"));
        match e.dtype.as_str() {
            "F8_E4M3" => Ok(fp8_matrix_decode(&of("")?, &of("_scale_inv")?, e.shape[0] as usize, e.shape[1] as usize)),
            "U8" => {
                let scale_2 = format!("{name}_scale_2");
                let scale_2 = nvfp4::positive(&scale_2, self.ckpt.read_f32(&scale_2)?[0])?;
                Ok(ExpertGeom::nvfp4_matrix_decode(&of("")?, &of("_scale")?, scale_2))
            }
            _ => self.ckpt.read_f32(name),
        }
    }

    fn gates_last(&self, w: &[f32]) -> Vec<f32> {
        let a = &self.config.attention;
        let (head, d) = ((a.head_dim * self.config.dim) as usize, self.config.dim as usize);
        let (q, kv) = w.split_at(2 * a.q_heads as usize * head);
        debug_assert_eq!(kv.len(), 2 * (a.kv_heads * a.head_dim) as usize * d);
        let part = |p: usize| q.chunks(head).skip(p).step_by(2).flatten();
        part(0).chain(kv).chain(part(1)).copied().collect()
    }

    fn origin(&self, name: &str) -> Result<Origin, FormatError> {
        let unknown = || FormatError::Inventory(format!("no parameter {name}"));
        let (top, rest) = match name.strip_prefix("draft.") {
            Some(r) if self.config.draft => (DRAFT, r),
            Some(_) => return Err(unknown()),
            None => (LANGUAGE, name),
        };
        let of = |p: String, names: &[&str], change: Change| Ok(Origin { tensors: names.iter().map(|n| format!("{p}.{n}")).collect(), change });
        match (top, rest) {
            (LANGUAGE, "embed") => return of(LANGUAGE.into(), &["embed_tokens.weight"], Change::None),
            (LANGUAGE, "head") => return Ok(Origin { tensors: vec!["lm_head.weight".into()], change: Change::None }),
            (DRAFT, "embed_norm") => return of(DRAFT.into(), &["pre_fc_norm_embedding.weight"], Change::OnePlus),
            (DRAFT, "hidden_norm") => return of(DRAFT.into(), &["pre_fc_norm_hidden.weight"], Change::OnePlus),
            (DRAFT, "embed_proj") => return of(DRAFT.into(), &["fc_embedding.weight"], Change::None),
            (DRAFT, "hidden_proj") => return of(DRAFT.into(), &["fc_hidden.weight"], Change::None),
            _ => {}
        }
        if let Some(r) = rest.strip_prefix("final_residual.") {
            let p = format!("{top}.hyper_connection_mixer");
            return match r {
                "norm" => of(p, &["hc_norm.weight"], Change::OnePlus),
                "mix_in" => of(p, &["input_mix_weight_down.weight"], Change::None),
                "mix_out" => of(p, &["input_mix_weight_up.weight"], Change::None),
                _ => Err(unknown()),
            };
        }
        let (block, part) = rest.strip_prefix("blocks.").and_then(|r| r.split_once('.')).ok_or_else(unknown)?;
        let p = format!("{top}.layers.{block}");
        if let Some(r) = part.strip_prefix("moe.experts.") {
            let (e, which) = r.split_once('.').ok_or_else(unknown)?;
            let entry: u64 = e.parse().map_err(|_| unknown())?;
            return match (self.form.experts(top == DRAFT), which) {
                (Form::Bf16, "in") => of(p, &["mlp.experts.gate_up_proj"], Change::Entry(entry)),
                (Form::Bf16, "out") => of(p, &["mlp.experts.down_proj"], Change::Entry(entry)),
                (_, "in") => of(format!("{p}.mlp.experts.{entry}"), &["gate_proj.weight", "up_proj.weight"], Change::None),
                (_, "out") => of(format!("{p}.mlp.experts.{entry}"), &["down_proj.weight"], Change::None),
                _ => Err(unknown()),
            };
        }
        match part {
            "mixer_residual.norm" => of(p, &["attn_hyper_connection.hc_norm.weight"], Change::OnePlus),
            "mixer_residual.mix_in" => {
                of(p, &["attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight"], Change::None)
            }
            "mixer_residual.mix_out" => of(p, &["attn_hyper_connection.input_mix_weight_up.weight"], Change::None),
            "ffn_residual.norm" => of(p, &["mlp_hyper_connection.hc_norm.weight"], Change::OnePlus),
            "ffn_residual.mix_in" => {
                of(p, &["mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.block_inject_weight.weight"], Change::None)
            }
            "ffn_residual.mix_out" => of(p, &["mlp_hyper_connection.input_mix_weight_up.weight"], Change::None),
            "delta_net.input" => of(p, &["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"], Change::None),
            "delta_net.decay_beta" => of(p, &["linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"], Change::None),
            "delta_net.conv" => of(p, &["linear_attn.conv1d.weight"], Change::None),
            "delta_net.decay" => of(p, &["linear_attn.A_log", "linear_attn.dt_bias"], Change::None),
            // The one norm of the model whose weight is the factor itself.
            "delta_net.norm" => of(p, &["linear_attn.norm.weight"], Change::None),
            "delta_net.output" => of(p, &["linear_attn.out_proj.weight"], Change::None),
            "sparse_attention.input" => of(p, &["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"], Change::GatesLast),
            "sparse_attention.q_norm" => of(p, &["self_attn.q_norm.weight"], Change::OnePlus),
            "sparse_attention.k_norm" => of(p, &["self_attn.k_norm.weight"], Change::OnePlus),
            "sparse_attention.output" => of(p, &["self_attn.o_proj.weight"], Change::None),
            "sparse_attention.index.input" => of(p, &["self_attn.indexer.index_qk_proj.weight"], Change::None),
            "sparse_attention.index.q_norm" => of(p, &["self_attn.indexer.q_layernorm.weight"], Change::OnePlus),
            "sparse_attention.index.k_norm" => of(p, &["self_attn.indexer.k_layernorm.weight"], Change::OnePlus),
            "moe.router" => of(p, &["mlp.gate.weight"], Change::None),
            "moe.shared_gate" => of(p, &["mlp.shared_expert_gate.weight"], Change::None),
            "moe.shared_in" => of(p, &["mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"], Change::None),
            "moe.shared_out" => of(p, &["mlp.shared_expert.down_proj.weight"], Change::None),
            "ngram.input" => of(p, &["ple.key_proj.weight", "ple.value_proj.weight"], Change::None),
            "ngram.key_norm" => of(p, &["ple.norm_key.weight"], Change::OnePlus),
            "ngram.query_norm" => of(p, &["ple.norm_query.weight"], Change::OnePlus),
            "ngram.conv_norm" => of(p, &["ple.norm_conv.weight"], Change::OnePlus),
            "ngram.conv" => of(p, &["ple.conv1d.weight"], Change::None),
            _ => Err(unknown()),
        }
    }
}

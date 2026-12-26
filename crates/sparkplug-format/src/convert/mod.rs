//! `sparkplug convert` (WEIGHT_FORMAT.md §8): inventory → plan → transform + write → seal → verify →
//! publish.
pub mod dense;
pub mod dflash;
pub mod inspect;
pub mod inventory;
pub mod keys;
pub mod muse;
pub mod muse_packed;
pub mod plan;
pub mod qwen4;
pub mod rope;
pub mod safetensors;
pub mod staged;
pub mod tokenizer;
pub mod verify;
pub mod vision;
pub mod write;

use std::path::{Path, PathBuf};

use sparkplug_core::{ArchId, RecipeId};

pub use inventory::{Dims, LeftOut, Planned, SecKey, Src};
pub use plan::Plan;
pub use verify::{verify, verify_with_drafter, VerifyReport, VerifySources};
pub use write::{convert, stage, ConvertReport, Staged};

use crate::formats::raw::check_shortlist;
use crate::formats::w25::{W25Expect, W25File};
use crate::header::{ALIGN_TENSOR, MAX_INDEX_BYTES};
use crate::toktab::TokTab;
use crate::FormatError;
use safetensors::Checkpoint;

/// The deployed shortlist length (`--shortlist-rows` default of `tools/byte_budget.py`).
pub const DEFAULT_SHORTLIST_ROWS: u64 = 44_800;

#[derive(Debug, Clone)]
pub struct ConvertOptions {
    pub checkpoint: PathBuf,
    /// The checkpoint of the model's drafter, which then is a part of the artifact ([`dflash`]).
    pub drafter: Option<PathBuf>,
    pub w25: Option<PathBuf>,
    pub shortlist: Option<PathBuf>,
    /// Draft from the first N token IDs of a hybrid checkpoint's tokenizer.
    pub shortlist_first: Option<u64>,
    /// Plan-only stand-in for `--shortlist` (dry run); ignored when `shortlist` is given.
    pub shortlist_rows: Option<u64>,
    /// The hybrid's default if nobody sets it; [`default_recipe`] has that of a checkpoint.
    pub recipe: RecipeId,
    pub output: PathBuf,
    pub threads: Option<usize>,
    pub reproducible: bool,
    pub verify: bool,
    pub q2_screen: bool,
    /// Also write the image encoder's weights, in a section of their own ([`vision`]).
    pub vision: bool,
    pub force: bool,
    /// The commit the calling program was built from, for the provenance. This crate cannot know it:
    /// a build script sets variables for its own crate only.
    pub git_sha: String,
    /// Test hook: stop after the payload, before sealing (simulates a crash; CV-6).
    #[doc(hidden)]
    pub crash_before_seal: bool,
    /// Test hook: flip a payload byte of the sealed file, as a bad disk would, so that its
    /// verification fails.
    #[doc(hidden)]
    pub damage_before_verify: bool,
}

impl ConvertOptions {
    pub fn new(checkpoint: impl Into<PathBuf>, output: impl Into<PathBuf>) -> ConvertOptions {
        ConvertOptions {
            checkpoint: checkpoint.into(),
            drafter: None,
            w25: None,
            shortlist: None,
            shortlist_first: None,
            shortlist_rows: None,
            recipe: RecipeId::MXFP4,
            output: output.into(),
            threads: None,
            reproducible: false,
            verify: true,
            q2_screen: true,
            vision: false,
            force: false,
            git_sha: "unknown".into(),
            crash_before_seal: false,
            damage_before_verify: false,
        }
    }
}

/// What the engine takes from a hybrid's `params.json` besides the sides of its tensors. The artifact has the file
/// as it is, so that a number that is missing or is a text came up when the engine started, and one that has a
/// default did not come up at all.
fn check_hybrid(v: &serde_json::Value) -> Result<(), FormatError> {
    let k = keys::Keys::of(v, "params.json")?;
    let part = |key: &str| k.object(key)?.ok_or_else(|| FormatError::Inventory(format!("params.json: no `{key}`")));
    let (dsa, moe, gdp) = (part("dsa")?, part("moe")?, part("gdp")?);
    k.factor("norm_eps")?;
    k.factor("squared_relu_tanh_clamp_scale")?;
    moe.factor("routed_scale")?;
    if k.int("max_position_embeddings")? == Some(0) {
        return k.shape_error("a context of 0 tokens");
    }
    let (selected, taken, experts) = (dsa.need_int("topk")?, moe.need_int("num_experts_per_tok")?, moe.need_int("num_experts")?);
    if selected == 0 || (experts > 0 && !(1..=experts).contains(&taken)) {
        return k.shape_error(format!("{selected} positions of the index, and {taken} of {experts} experts for a token"));
    }
    let (qk, values, kv) = (gdp.need_int("n_qk_heads")?, gdp.need_int("n_v_heads")?, k.need_int("n_kv_heads")?);
    if qk != values || kv != 1 {
        return k.refuse(format!("{qk} q and k heads with {values} v heads in a GDP mixer, {kv} KV heads in an attention (as many, and one)"));
    }
    match k.object("mtp")?.map(|m| m.int("n_layers")).transpose()?.flatten() {
        Some(n) if n > 1 => k.refuse(format!("{n} draft layers (one is converted)")),
        _ => Ok(()),
    }
}

/// Everything the inventory read: checkpoint headers, metadata, W25 directory, shortlist.
pub struct Inputs {
    pub ckpt: Checkpoint,
    pub drafter: Option<Checkpoint>,
    pub dims: Dims,
    pub params: Vec<u8>,
    /// The checkpoint's tokenizer file, stored as it is, and the table made of it.
    pub tokenizer_json: Vec<u8>,
    pub toktab: TokTab,
    pub w25: Option<W25File>,
    pub shortlist: Option<Vec<u32>>,
}

impl Inputs {
    /// The checkpoint that a tensor of the plan comes from.
    fn source_of(&self, t: &Planned) -> &Checkpoint {
        self.drafter.as_ref().filter(|_| t.section == SecKey::Mtp).unwrap_or(&self.ckpt)
    }
}

/// Opens the W25 file with the routed experts of a hybrid model of these dimensions.
fn open_w25(path: &Path, dims: &Dims) -> Result<W25File, FormatError> {
    let f = W25File::open(path)?;
    f.validate(&W25Expect {
        num_experts: dims.experts as u32,
        n_mid: dims.expert_hidden as u32,
        k_lat: dims.expert_latent as u32,
        layers: dims.moe_sublayers(),
    })?;
    Ok(f)
}

pub fn read_shortlist(path: &Path) -> Result<Vec<u32>, FormatError> {
    let b = std::fs::read(path).map_err(|e| FormatError::io(path.display(), e))?;
    serde_json::from_slice(&b).map_err(|e| FormatError::Inventory(format!("{}: expected a JSON array of token ids: {e}", path.display())))
}

/// The parameters `META_PARAMS` stores, and the dimensions read from them: a hybrid checkpoint's
/// `params.json` verbatim; any other checkpoint's canonical parameters, from its `params.json` or its
/// Hugging Face `config.json` ([`dense`], [`muse`], [`qwen4`]).
fn read_params(ckpt: &Checkpoint) -> Result<(Vec<u8>, Dims), FormatError> {
    let (params, layout) = match ckpt.layout {
        dense::SourceLayout::Hf | dense::SourceLayout::MuseGlimmer | dense::SourceLayout::MusePacked => {
            let config = ckpt.file("config.json")?;
            let v = serde_json::from_slice(&config).unwrap_or_default();
            if qwen4::is_qwen4(&v) {
                let c = qwen4::convertible(ckpt)?;
                let params = serde_json::to_vec_pretty(&c.to_canonical()).expect("serialisable");
                // The canonical parameters do not say in how many parts the checkpoint has the table.
                let dims = Dims { qwen4: Some(c), ..Dims::from_params(&params)? };
                return Ok((params, dims));
            }
            if muse::is_muse(&v) {
                let generation = ckpt.file_if_any("generation_config.json")?;
                let packed = muse_packed::declared(&keys::Keys::of(&v, "config.json")?)?;
                let layout = if packed { dense::SourceLayout::MusePacked } else { dense::SourceLayout::MuseGlimmer };
                (muse::canonical_from_config(&config, generation.as_deref())?, layout)
            } else {
                (dense::canonical_from_hf(&config)?, dense::SourceLayout::Hf)
            }
        }
        dense::SourceLayout::Consolidated => {
            let raw = ckpt.file("params.json")?;
            let v: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| FormatError::Inventory(format!("params.json: {e}")))?;
            if !dense::is_dense(&v) {
                let dims = Dims::from_params(&raw)?;
                check_hybrid(&v)?;
                return Ok((raw, dims));
            }
            (dense::canonical_from_consolidated(&v)?, dense::SourceLayout::Consolidated)
        }
    };
    let mut dims = Dims::from_params(&params)?;
    if let Some(dd) = dims.dense.as_mut() {
        dd.layout = layout;
    }
    Ok((params, dims))
}

/// The recipe a checkpoint converts with when none is named: `int4` for a dense model (it has no
/// routed experts); `packed-int4` for Muse-Glimmer and `fp8` or `nvfp4` for Qwen4 MoE, which are the
/// releases as they are; for the hybrid `mxfp4`, whose routed experts are the checkpoint's own, or
/// `w25-int4-mxfp8` where there is a W25 file (`w25`), which holds the experts of that recipe and of no other (ADR-018).
pub fn default_recipe(checkpoint: &Path, w25: bool) -> Result<RecipeId, FormatError> {
    let ckpt = Checkpoint::open(checkpoint)?;
    let (_, dims) = read_params(&ckpt)?;
    Ok(match (&dims.dense, &dims.qwen4) {
        (Some(dd), _) => {
            let recipe = if dd.layout == dense::SourceLayout::MusePacked { RecipeId::PACKED_INT4 } else { RecipeId::INT4 };
            muse::check_recipe(&dims, dd, recipe)?;
            recipe
        }
        (_, Some(_)) if qwen4::Form::of(&ckpt) == qwen4::Form::Nvfp4 => RecipeId::NVFP4,
        (_, Some(_)) => RecipeId::FP8,
        _ if w25 => RecipeId::W25_INT4_MXFP8,
        _ => RecipeId::MXFP4,
    })
}

/// Inventory (§8.2 step 1) and plan (step 2). `dry` allows a missing W25 file and a
/// rows-only shortlist.
pub fn prepare(opts: &ConvertOptions, dry: bool) -> Result<(Inputs, Plan), FormatError> {
    let ckpt = Checkpoint::open(&opts.checkpoint)?;
    let (mut params, mut dims) = read_params(&ckpt)?;
    if let Some(dd) = &dims.dense {
        muse::check_recipe(&dims, dd, opts.recipe)?;
    }
    let drafter = opts.drafter.as_deref().map(Checkpoint::open).transpose()?;
    if let Some(d) = &drafter {
        let read = dflash::read(&dims, d)?;
        (params, dims) = dflash::attach((params, dims), &read)?;
    }
    if opts.w25.is_some() && !dims.is_hybrid() {
        let why = if dims.qwen4.is_some() { "a Qwen4 MoE artifact has the checkpoint's own" } else { "a dense checkpoint has none" };
        return Err(FormatError::Inventory(format!("--w25 holds routed experts; {why}")));
    }
    // The other families refuse it where they list their tensors. The hybrid's list has a shortlist in a dry run
    // without one, for the reference model, so that it cannot tell one that was asked for.
    if dims.is_hybrid() && !dims.has_mtp && (opts.shortlist.is_some() || opts.shortlist_rows.is_some() || opts.shortlist_first.is_some()) {
        return Err(FormatError::Inventory("a shortlist is the draft head's, and this checkpoint has no draft layer (`mtp.n_layers`)".into()));
    }
    let (tokenizer_json, toktab) = tokenizer::read(&ckpt, &dims, &params)?;
    let shortlist = if let Some(rows) = opts.shortlist_first {
        if opts.shortlist.is_some() || opts.shortlist_rows.is_some() {
            return Err(FormatError::Inventory("--shortlist-first conflicts with --shortlist and --shortlist-rows".into()));
        }
        if !dims.is_hybrid() {
            return Err(FormatError::Inventory("--shortlist-first needs a hybrid checkpoint with a draft layer".into()));
        }
        inventory::check_shortlist_rows(rows, toktab.vocab_size().into())?;
        Some((0..rows as u32).collect())
    } else {
        opts.shortlist.as_deref().map(read_shortlist).transpose()?
    };
    if let Some(ids) = &shortlist {
        check_shortlist(ids, dims.vocab as u32)?;
    }
    let rows = match (&shortlist, opts.shortlist_rows) {
        (Some(ids), _) => Some(ids.len() as u64),
        (None, Some(r)) if dry => Some(r),
        (None, Some(_)) => return Err(FormatError::Inventory("--shortlist-rows is a dry-run stand-in; pass --shortlist FILE.json".into())),
        // The reference model's dry run assumes the deployed shortlist, as byte_budget does.
        (None, None) if dry && dims.arch == ArchId::NEMOCHONK_NANO => Some(DEFAULT_SHORTLIST_ROWS),
        (None, None) => None,
    };
    let w25 = match (&opts.w25, opts.recipe) {
        (Some(p), RecipeId::W25_INT4_MXFP8) if dims.is_hybrid() => Some(p),
        (None, RecipeId::W25_INT4_MXFP8) if !dry && dims.is_hybrid() => {
            return Err(FormatError::Inventory("recipe w25-int4-mxfp8 needs --w25 FILE".into()));
        }
        (_, r)
            if ![RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4, RecipeId::INT4, RecipeId::INT4_FP8, RecipeId::FP8, RecipeId::PACKED_INT4, RecipeId::NVFP4]
                .contains(&r) =>
        {
            return Err(FormatError::Unsupported(format!("recipe id {}", r.0)));
        }
        _ => None,
    };
    let mut tensors = inventory::tensors(&dims, opts.recipe, rows, Some(&ckpt))?;
    // After the list, which refuses sizes that no file has: the W25 file is held to the same sizes, multiplied.
    let w25 = w25.map(|p| open_w25(p, &dims)).transpose()?;
    if !opts.q2_screen {
        tensors.retain(|t| !matches!(t.src, Src::Q2Codes | Src::Q2Params));
    }
    if opts.recipe == RecipeId::PACKED_INT4 {
        let modules = tensors.iter().filter(|t| t.section != SecKey::Mtp).map(|t| t.src.modules().len() as u64).sum();
        muse_packed::check_layout(&ckpt, Some("language_model"), modules)?;
    }
    if opts.vision {
        if !dims.is_hybrid() {
            return Err(FormatError::Inventory("--vision is for a hybrid checkpoint: the image encoder of this one is not converted".into()));
        }
        tensors.extend(vision::wanted(&params, Some(&ckpt))?);
    }
    let left_out = match (&dims.dense, &dims.qwen4) {
        (Some(dd), _) => inventory::left_out(dd, &tensors, &ckpt)?,
        (_, Some(c)) => qwen4::left_out(c, qwen4::Form::of(&ckpt), &ckpt)?,
        _ if opts.vision => None,
        _ => inventory::hybrid_left_out(&ckpt),
    };
    let meta = [params.len() as u64, tokenizer_json.len() as u64, toktab.encoded_len() as u64];
    let inputs = Inputs { ckpt, drafter, dims, params, tokenizer_json, toktab, w25, shortlist };
    let layout = |tensors| {
        let plan = Plan { left_out: left_out.clone(), ..Plan::layout(inputs.dims.clone(), opts.recipe, tensors, meta) };
        with_room(opts, plan, &inputs, meta)
    };
    let mut plan = layout(tensors)?;
    if inputs.dims.is_hybrid() && inputs.dims.has_mtp && inputs.shortlist.is_none() && rows.is_some() {
        // Removing the two tensors can also change the alignment of the index and later sections.
        let kept = plan.tensors.iter().filter(|t| !matches!(t.src, Src::DraftHead | Src::Shortlist)).cloned().collect();
        plan.without_shortlist_bytes = Some(layout(kept)?.file_bytes);
    }
    Ok((inputs, plan))
}

/// The plan with room for `META_PROVENANCE`, whose size is known when everything is converted and whose place
/// has to be known before.
fn with_room(opts: &ConvertOptions, plan: Plan, inputs: &Inputs, meta: [u64; 3]) -> Result<Plan, FormatError> {
    let [least, most] = write::provenance_sizes(opts, inputs, &plan)?;
    if least > plan::PROVENANCE_MAX {
        let most = plan::PROVENANCE_MAX;
        return Err(FormatError::Unsupported(format!(
            "the record of {} tensors and their sources takes {least} bytes, and META_PROVENANCE has {most}",
            plan.tensors.len()
        )));
    }
    let plan = if most > plan.provenance_capacity {
        Plan { left_out: plan.left_out, ..Plan::layout_with_room(plan.dims, plan.recipe, plan.tensors, meta, most) }
    } else {
        plan
    };
    readable(&plan)?;
    Ok(plan)
}

/// Refuses a plan that no reader would take, or whose sections no descriptor could name. The end of a conversion
/// is late to find out.
fn readable(plan: &Plan) -> Result<(), FormatError> {
    let index = plan.payload_offset - ALIGN_TENSOR;
    if index > MAX_INDEX_BYTES {
        return Err(FormatError::Unsupported(format!("the tables and the tokenizer take {index} bytes, and a reader takes {MAX_INDEX_BYTES}")));
    }
    if plan.sections.len() > usize::from(u16::MAX) + 1 {
        return Err(FormatError::Unsupported(format!("{} sections, and a tensor names one of 65,536", plan.sections.len())));
    }
    Ok(())
}

/// `convert --dry-run`: the plan, nothing written. Reads SafeTensors headers, the parameters, the
/// tokenizer file and the W25 header and directory only.
pub fn dry_run(opts: &ConvertOptions) -> Result<Plan, FormatError> {
    Ok(prepare(opts, true)?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_that_no_reader_takes_is_refused() {
        let params = crate::fixture::params_json();
        let plan = |meta| {
            let dims = Dims::from_params(params.as_bytes()).unwrap();
            let list = inventory::tensors(&dims, RecipeId::MXFP4, None, None).unwrap();
            Plan::layout(dims, RecipeId::MXFP4, list, meta)
        };
        // With the tables, the longest tokenizer that still has a reader.
        let room = MAX_INDEX_BYTES - (2 << 20);
        assert_eq!(readable(&plan([4096, room, 4096])), Ok(()));
        let r = readable(&plan([4096, MAX_INDEX_BYTES, 4096]));
        assert!(matches!(&r, Err(FormatError::Unsupported(m)) if m.contains("a reader takes 1073741824")), "{r:?}");

        let mut many = plan([4096; 3]);
        let last = many.sections.last().unwrap().clone();
        many.sections.resize(1 << 16, last.clone());
        assert_eq!(readable(&many), Ok(()));
        many.sections.push(last);
        let r = readable(&many);
        assert!(matches!(&r, Err(FormatError::Unsupported(m)) if m.starts_with("65537 sections")), "{r:?}");
    }
}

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
pub mod write;

use std::path::{Path, PathBuf};

use sparkplug_core::{ArchId, RecipeId};

pub use inventory::{Dims, LeftOut, Planned, SecKey, Src};
pub use plan::Plan;
pub use verify::{verify, verify_with_drafter, VerifyReport, VerifySources};
pub use write::{convert, stage, ConvertReport, Staged};

use crate::formats::raw::check_shortlist;
use crate::formats::w25::{W25Expect, W25File};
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
    /// Plan-only stand-in for `--shortlist` (dry run); ignored when `shortlist` is given.
    pub shortlist_rows: Option<u64>,
    pub recipe: RecipeId,
    pub output: PathBuf,
    pub threads: Option<usize>,
    pub reproducible: bool,
    pub verify: bool,
    pub q2_screen: bool,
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
            shortlist_rows: None,
            recipe: RecipeId::W25_INT4_MXFP8,
            output: output.into(),
            threads: None,
            reproducible: false,
            verify: true,
            q2_screen: true,
            force: false,
            git_sha: "unknown".into(),
            crash_before_seal: false,
            damage_before_verify: false,
        }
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
                let generation = ckpt.file("generation_config.json").ok();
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
/// releases as they are; `w25-int4-mxfp8` for the hybrid.
pub fn default_recipe(checkpoint: &Path) -> Result<RecipeId, FormatError> {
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
        _ => RecipeId::W25_INT4_MXFP8,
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
    let (tokenizer_json, toktab) = tokenizer::read(&ckpt, &dims, &params)?;
    let shortlist = match &opts.shortlist {
        Some(p) => {
            let ids = read_shortlist(p)?;
            check_shortlist(&ids, dims.vocab as u32)?;
            Some(ids)
        }
        None => None,
    };
    let rows = match (&shortlist, opts.shortlist_rows) {
        (Some(ids), _) => Some(ids.len() as u64),
        (None, Some(r)) if dry => Some(r),
        (None, Some(_)) => return Err(FormatError::Inventory("--shortlist-rows is a dry-run stand-in; pass --shortlist FILE.json".into())),
        // The reference model's dry run assumes the deployed shortlist, as byte_budget does.
        (None, None) if dry && dims.arch == ArchId::NEMOCHONK_NANO => Some(DEFAULT_SHORTLIST_ROWS),
        (None, None) => None,
    };
    let w25 = match (&opts.w25, opts.recipe) {
        (Some(p), RecipeId::W25_INT4_MXFP8) if dims.is_hybrid() => {
            let f = W25File::open(p)?;
            f.validate(&W25Expect {
                num_experts: dims.experts as u32,
                n_mid: dims.expert_hidden as u32,
                k_lat: dims.expert_latent as u32,
                layers: dims.moe_sublayers(),
            })?;
            Some(f)
        }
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
    if !opts.q2_screen {
        tensors.retain(|t| !matches!(t.src, Src::Q2Codes | Src::Q2Params));
    }
    if opts.recipe == RecipeId::PACKED_INT4 {
        let modules = tensors.iter().filter(|t| t.section != SecKey::Mtp).map(|t| t.src.modules().len() as u64).sum();
        muse_packed::check_layout(&ckpt, Some("language_model"), modules)?;
    }
    let left_out = match (&dims.dense, &dims.qwen4) {
        (Some(dd), _) => inventory::left_out(dd, &tensors, &ckpt)?,
        (_, Some(c)) => qwen4::left_out(c, qwen4::Form::of(&ckpt), &ckpt)?,
        _ => None,
    };
    let meta = [params.len() as u64, tokenizer_json.len() as u64, toktab.encoded_len() as u64];
    let plan = Plan { left_out, ..Plan::layout(dims.clone(), opts.recipe, tensors, meta) };
    Ok((Inputs { ckpt, drafter, dims, params, tokenizer_json, toktab, w25, shortlist }, plan))
}

/// `convert --dry-run`: the plan, nothing written. Reads SafeTensors headers, the parameters, the
/// tokenizer file and the W25 header and directory only.
pub fn dry_run(opts: &ConvertOptions) -> Result<Plan, FormatError> {
    Ok(prepare(opts, true)?.1)
}

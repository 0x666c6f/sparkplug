//! `sparkplug convert` (WEIGHT_FORMAT.md §8): inventory → plan → transform + write → seal → verify →
//! publish.
pub mod dense;
pub mod inspect;
pub mod inventory;
pub mod keys;
pub mod muse;
pub mod plan;
pub mod qwen4;
pub mod rope;
pub mod safetensors;
pub mod verify;
pub mod write;

use std::path::{Path, PathBuf};

use sparkplug_core::{ArchId, RecipeId};

pub use inventory::{Dims, LeftOut, Planned, SecKey, Src};
pub use plan::Plan;
pub use verify::{verify, VerifyReport, VerifySources};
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
            crash_before_seal: false,
            damage_before_verify: false,
        }
    }
}

/// Everything the inventory read: checkpoint headers, metadata, W25 directory, shortlist.
pub struct Inputs {
    pub ckpt: Checkpoint,
    pub dims: Dims,
    pub params: Vec<u8>,
    pub tekken_json: Vec<u8>,
    pub toktab: TokTab,
    pub w25: Option<W25File>,
    pub shortlist: Option<Vec<u32>>,
}

pub fn read_shortlist(path: &Path) -> Result<Vec<u32>, FormatError> {
    let b = std::fs::read(path).map_err(|e| FormatError::io(path.display(), e))?;
    serde_json::from_slice(&b).map_err(|e| FormatError::Inventory(format!("{}: expected a JSON array of token ids: {e}", path.display())))
}

/// The parameters `META_PARAMS` stores, and the dimensions read from them: a hybrid checkpoint's
/// `params.json` verbatim; a dense checkpoint's canonical parameters, from its `params.json` or its
/// Hugging Face `config.json` ([`dense`]).
fn read_params(ckpt: &Checkpoint) -> Result<(Vec<u8>, Dims), FormatError> {
    let (params, layout) = match ckpt.layout {
        dense::SourceLayout::Hf | dense::SourceLayout::MuseGlimmer => {
            let config = ckpt.file("config.json")?;
            let v = serde_json::from_slice(&config).unwrap_or_default();
            if qwen4::is_qwen4(&v) {
                return Err(qwen4::refusal(ckpt));
            }
            if muse::is_muse(&v) {
                let generation = ckpt.file("generation_config.json").ok();
                (muse::canonical_from_config(&config, generation.as_deref())?, dense::SourceLayout::MuseGlimmer)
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
/// routed experts), `w25-int4-mxfp8` for the hybrid.
pub fn default_recipe(checkpoint: &Path) -> Result<RecipeId, FormatError> {
    let (_, dims) = read_params(&Checkpoint::open(checkpoint)?)?;
    Ok(if dims.dense.is_some() { RecipeId::INT4 } else { RecipeId::W25_INT4_MXFP8 })
}

/// Inventory (§8.2 step 1) and plan (step 2). `dry` allows a missing W25 file and a
/// rows-only shortlist.
pub fn prepare(opts: &ConvertOptions, dry: bool) -> Result<(Inputs, Plan), FormatError> {
    let ckpt = Checkpoint::open(&opts.checkpoint)?;
    let (params, dims) = read_params(&ckpt)?;
    let tekken_json = ckpt.file("tekken.json").map_err(|e| match &dims.dense {
        Some(_) => FormatError::Inventory(format!(
            "a dense checkpoint converts with its Tekken tokenizer, tekken.json (a Hugging Face tokenizer.json is not read): {e}"
        )),
        None => e,
    })?;
    if dims.dense.is_some() && opts.w25.is_some() {
        return Err(FormatError::Inventory("--w25 holds routed experts; a dense checkpoint has none".into()));
    }
    let toktab = TokTab::from_tekken_json(&tekken_json)?;
    if (toktab.n_regular() + toktab.n_special()) as u64 != dims.vocab {
        return Err(FormatError::Inventory(format!(
            "tekken.json has {} + {} tokens, params.json vocab_size is {}",
            toktab.n_special(),
            toktab.n_regular(),
            dims.vocab
        )));
    }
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
        (Some(p), RecipeId::W25_INT4_MXFP8) if dims.dense.is_none() => {
            let f = W25File::open(p)?;
            f.validate(&W25Expect {
                num_experts: dims.experts as u32,
                n_mid: dims.expert_hidden as u32,
                k_lat: dims.expert_latent as u32,
                layers: dims.moe_sublayers(),
            })?;
            Some(f)
        }
        (None, RecipeId::W25_INT4_MXFP8) if !dry && dims.dense.is_none() => {
            return Err(FormatError::Inventory("recipe w25-int4-mxfp8 needs --w25 FILE".into()));
        }
        (_, r) if r != RecipeId::W25_INT4_MXFP8 && r != RecipeId::MXFP4 && r != RecipeId::INT4 => {
            return Err(FormatError::Unsupported(format!("recipe id {}", r.0)));
        }
        _ => None,
    };
    let mut tensors = inventory::tensors(&dims, opts.recipe, rows, Some(&ckpt))?;
    if !opts.q2_screen {
        tensors.retain(|t| !matches!(t.src, Src::Q2Codes | Src::Q2Params));
    }
    let left_out = dims.dense.as_ref().map(|dd| inventory::left_out(dd, &tensors, &ckpt)).transpose()?.flatten();
    let meta = [params.len() as u64, tekken_json.len() as u64, toktab.encoded_len() as u64];
    let plan = Plan { left_out, ..Plan::layout(dims.clone(), opts.recipe, tensors, meta) };
    Ok((Inputs { ckpt, dims, params, tekken_json, toktab, w25, shortlist }, plan))
}

/// `convert --dry-run`: the plan, nothing written. Reads SafeTensors headers, `params.json`,
/// `tekken.json` and the W25 header and directory only.
pub fn dry_run(opts: &ConvertOptions) -> Result<Plan, FormatError> {
    Ok(prepare(opts, true)?.1)
}

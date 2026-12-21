//! Kernel parity on the GB10 (CUDA_KERNELS.md §6.1, KP-01 … KP-14): the tiny fixture's real
//! program — prefill and decode — on the shadow backend, which runs every launch on the device
//! and on the reference backend over the same memory and holds each output to its family's
//! tolerance. Needs a CUDA device; without the `cuda` feature this file compiles to nothing.
#![cfg(feature = "cuda")]
mod common;

use common::*;
use sparkplug_core::ids::RecipeId;

/// Families whose CUDA kernels this build must have (grows as kernels land; the shadow backend
/// would otherwise silently keep using the reference result).
const IMPLEMENTED: &[&str] = &["K01", "K02", "K03", "K04", "K05", "K06", "K07", "K08", "K09", "K10", "K11", "K12", "K13", "K14"];

/// Runs the fixture's program on the shadow backend and holds every launch to its tolerance.
/// `expect`: the families this recipe and prompt shape must have launched on the device.
fn shadow_run(recipe: RecipeId, prompt_tokens: usize, new_tokens: u32, max_prefill_rows: u32, expect: &[&str]) {
    let r = rig(Which::Shadow, recipe, max_prefill_rows);
    let prompt = r.long_prompt(prompt_tokens);
    let out = r.greedy(&prompt, new_tokens);
    assert_eq!(out.len(), new_tokens as usize);
    let rep = r.parity.as_ref().unwrap().snapshot();
    eprintln!("{}", rep.table());
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    let missing: Vec<_> = rep.reference_only().into_iter().filter(|f| IMPLEMENTED.contains(f)).collect();
    assert!(missing.is_empty(), "families that ran on the reference backend only: {missing:?}");
    for fam in expect {
        assert!(IMPLEMENTED.contains(fam), "{fam} is expected but not listed as implemented");
        assert!(rep.families.get(fam).is_some_and(|f| f.launches > f.reference_only), "{fam} was never launched on the device");
    }
}

const COMMON: [&str; 11] = ["K01", "K02", "K03", "K04", "K05", "K09", "K10", "K11", "K12", "K13", "K14"];

fn with(extra: &[&'static str]) -> Vec<&'static str> {
    COMMON.iter().chain(extra).copied().collect()
}

#[test]
fn every_launch_of_a_tiny_generation_meets_its_tolerance_w25() {
    shadow_run(RecipeId::W25_INT4_MXFP8, 40, 12, 8_192, &with(&["K06", "K07"]));
}

#[test]
fn every_launch_of_a_tiny_generation_meets_its_tolerance_mxfp4() {
    shadow_run(RecipeId::MXFP4, 40, 12, 8_192, &with(&["K08"]));
}

#[test]
fn chunked_prefill_meets_its_tolerance() {
    shadow_run(RecipeId::W25_INT4_MXFP8, 150, 4, 64, &with(&["K06", "K07"]));
}

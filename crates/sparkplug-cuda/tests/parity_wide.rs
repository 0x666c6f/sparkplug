//! Kernel parity at the released model's widths (CUDA_KERNELS.md §6.1). A launcher picks its kernel by
//! shape, and the tiny fixture is too narrow for those the model runs on: `k_linear_u4`, and the expert
//! kernels `k_expert_line` and `k_expert_gemm`, never see it. The artifacts here have NemoChonk-Nano's
//! widths in four blocks of 16 experts, with random weights (WEIGHT_FORMAT.md §10).
//!
//! Needs a CUDA device; without the `cuda` feature this file compiles to nothing. The reference
//! backend takes about a second a token.
#![cfg(feature = "cuda")]
mod common;

use common::*;
use sparkplug_core::engine::{emitted_tokens, EngineConfig, GenerateRequest};
use sparkplug_core::ids::RecipeId;
use sparkplug_cuda::shadow::ShadowBackend;
use sparkplug_format::fixture::wide;

/// Runs a prompt and `new_tokens` more on the shadow backend: every launch has to meet its family's
/// tolerance, and no family may have run on the reference backend alone. The head has `vocab` rows.
fn shadow_run(recipe: RecipeId, vocab: u32, prompt_tokens: u32, new_tokens: u32, cfg: EngineConfig) {
    let mut params = wide::nemochonk(wide::BLOCKS);
    // An index leaves nothing out of a context within its budget.
    params["dsa"]["topk"] = 8.into();
    params["vocab_size"] = vocab.into();
    let (backend, parity) = ShadowBackend::new().expect("shadow backend");
    let r = rig_of(Box::new(backend), &wide::artifact(&params, recipe, 7).unwrap(), cfg);
    let prompt = (0..prompt_tokens).map(|i| 70 + (i * 37 + 11) % 300).collect();
    let ev = r.run(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, new_tokens) });
    assert_eq!(emitted_tokens(&ev).len(), new_tokens as usize, "{ev:?}");
    let rep = parity.snapshot();
    eprintln!("{}", rep.table());
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
    assert!(rep.reference_only().is_empty(), "families that ran on the reference backend only: {:?}", rep.reference_only());
}

#[test]
fn a_prompt_and_decoding_meet_their_tolerances_w25() {
    shadow_run(RecipeId::W25_INT4_MXFP8, 512, 24, 4, EngineConfig::default());
}

#[test]
fn a_prompt_and_decoding_meet_their_tolerances_mxfp4() {
    shadow_run(RecipeId::MXFP4, 512, 24, 4, EngineConfig::default());
}

/// Two drafts a step, and a prompt in passes of 16.
#[test]
fn windows_and_passes_meet_their_tolerances() {
    shadow_run(RecipeId::W25_INT4_MXFP8, 512, 24, 6, EngineConfig { default_k: 2, max_prefill_rows: 16, ..Default::default() });
}

/// A head of more tiles than the kernel's blocks take in one round (2,304), as the model's 262,144
/// rows are: the pass that ends a prompt reads the head in full.
#[test]
fn a_long_head_meets_its_tolerance() {
    shadow_run(RecipeId::W25_INT4_MXFP8, 40_960, 8, 4, EngineConfig::default());
}

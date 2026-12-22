//! K07's ring at seam S1: what the engine does with `EngineConfig::expert_ring`. The kernel is the device's
//! (sparkplug-cuda `tests/expert_ring.rs`); here the reference stands in for it, which computes such a
//! pass without keeping its hidden activations, and refuses a write past the scratch it was given.
mod common;

use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::backend::{ExpertRing, KernelCall};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::weights::{TensorFormat, TensorRole, WeightStore};
use sparkplug_format::MemStore;

/// A ring of `slots` slots for the W25 experts of the tiny artifact.
fn ring(slots: u32) -> ExpertRing {
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let t = store.tensors().iter().find(|t| t.role() == Some(TensorRole::MoeExperts) && t.format() == Some(TensorFormat::W25Q2)).unwrap();
    ExpertRing { n_mid: t.dims()[1], k_lat: t.dims()[2], slots }
}

/// The family, rows, chunk rows and routes a row of an expert call.
type Call = (&'static str, u32, u32, u32);

/// The tokens of a request, and its expert calls.
fn run(recipe: RecipeId, expert_ring: Option<ExpertRing>, prompt: &[TokenId]) -> (Vec<TokenId>, Vec<Call>) {
    let calls = Arc::new(Mutex::new(vec![]));
    let seen = calls.clone();
    let watch: CallFilter = Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::W25Decode(a) | KernelCall::W25Prefill(a) | KernelCall::Mxfp4Moe(a) = *c {
            seen.lock().unwrap().push((c.family(), a.rows, a.chunk_rows, a.top_k));
        }
        false
    });
    let r = rig_with(RigOptions { recipe, expert_ring, default_k: 2, max_prefill_rows: 32, pause_on: Some(watch), ..Default::default() });
    let tokens = r.greedy(prompt, 20);
    let calls = calls.lock().unwrap().clone();
    (tokens, calls)
}

/// A prefill pass of more rows than the scratch has slots for says so in `chunk_rows` and goes through
/// the ring; shorter ones, steps and the drafter keep a slot for every route. The tokens do not change.
#[test]
fn a_prefill_pass_through_the_ring_emits_the_same_tokens() {
    let prompt = long_prompt(&rig(), 70);
    let recipe = RecipeId::W25_INT4_MXFP8;
    let (want, plain) = run(recipe, None, &prompt);
    assert!(plain.iter().all(|&(_, rows, chunk_rows, _)| chunk_rows == rows));
    let top_k = plain[0].3;
    // Room for eleven rows and a slot, which is twelve.
    let (got, calls) = run(recipe, Some(ring(11 * top_k + 1)), &prompt);
    assert_eq!(got, want);
    assert_eq!(calls.len(), plain.len());
    let of = |family: &str| calls.iter().filter(|c| c.0 == family).map(|c| (c.1, c.2)).collect::<Vec<_>>();
    let passes = of("K07");
    assert!(passes.iter().any(|&(rows, _)| rows == 32), "{passes:?}");
    assert!(passes.iter().all(|&(rows, chunk_rows)| chunk_rows == rows.min(12)), "{passes:?}");
    assert!(of("K06").iter().chain(&of("K08")).all(|&(rows, chunk_rows)| chunk_rows == rows));
}

/// A ring for experts of another geometry, or in another format than the trunk's, is not used.
#[test]
fn a_ring_for_other_experts_is_not_used() {
    let prompt = long_prompt(&rig(), 70);
    let own = ring(8);
    for (recipe, r) in [(RecipeId::W25_INT4_MXFP8, ExpertRing { n_mid: 2 * own.n_mid, ..own }), (RecipeId::MXFP4, own)] {
        let (want, _) = run(recipe, None, &prompt);
        let (got, calls) = run(recipe, Some(r), &prompt);
        assert_eq!(got, want);
        assert!(calls.iter().all(|&(_, rows, chunk_rows, _)| chunk_rows == rows), "recipe {recipe:?}");
    }
}

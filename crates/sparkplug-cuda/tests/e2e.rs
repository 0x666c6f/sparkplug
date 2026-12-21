//! End to end on the device (feature `cuda`): the engine over `CudaBackend` alone — no reference
//! in the loop — emits the tokens the reference backend emits, and prefilling a prefix it
//! generated continues exactly like decoding it did (P-11 at token level).
#![cfg(feature = "cuda")]

mod common;

use common::{rig, Which};
use sparkplug_core::ids::RecipeId;

#[test]
fn greedy_generation_on_the_device_matches_the_reference_token_for_token() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let reference = rig(Which::Reference, recipe, 8_192);
        let prompt = reference.long_prompt(150);
        let want = reference.greedy(&prompt, 48);
        assert_eq!(want.len(), 48);
        // One prefill pass, and the same prompt in chunks of 64 rows (checkpoints, ring hand-over).
        for max_prefill_rows in [8_192, 64] {
            let got = rig(Which::Cuda, recipe, max_prefill_rows).greedy(&prompt, 48);
            assert_eq!(got, want, "{} with max_prefill_rows {max_prefill_rows}", recipe.name());
        }
    }
}

#[test]
fn p11_prefilling_a_generated_prefix_continues_like_decode_on_the_device() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let device = rig(Which::Cuda, recipe, 8_192);
        let prompt = device.long_prompt(90);
        let decoded = device.greedy(&prompt, 40);
        for split in [1, 17, 39] {
            let mut longer = prompt.clone();
            longer.extend_from_slice(&decoded[..split]);
            let rest = rig(Which::Cuda, recipe, 8_192).greedy(&longer, (40 - split) as u32);
            assert_eq!(rest, decoded[split..], "{}: prefill of {split} generated tokens then decode", recipe.name());
        }
    }
}

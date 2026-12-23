//! End to end on the device (feature `cuda`): the engine over `CudaBackend` alone — no reference
//! in the loop — emits the tokens the reference backend emits, and prefilling a prefix it
//! generated continues exactly like decoding it did (P-11 at token level). A request that computes
//! no numbers ends without the others beside it.
#![cfg(feature = "cuda")]

mod common;

use common::{artifact, rig, rig_of, rig_slots, Rig, Which};
use sparkplug_core::engine::{emitted_tokens, finish_reason, EngineConfig, Event, GenerateRequest, HeadConfig, KPolicy};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::{EngineError, Health, TensorRole, WeightStore};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::MemStore;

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

/// The tiny artifact with a NaN in the embedding of `token`: no text goes on behind it, and no other text is touched.
fn with_a_nan_at(recipe: RecipeId, token: TokenId) -> Vec<u8> {
    let mut bytes = artifact(recipe).to_vec();
    let row = {
        let store = MemStore::from_bytes(&bytes).unwrap();
        let embeddings = store.tensor(TensorRole::EmbedTok, None).unwrap().desc;
        (embeddings.offset + token as u64 * embeddings.stride_bytes) as usize
    };
    bytes[row..row + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    bytes
}

/// ARCHITECTURE.md §9.4: four requests side by side, and one token whose embedding is not a number. The second request has
/// it in its prompt, where prefill computes the rows that are none, or says it, and the step that is fed it does. That
/// request ends there, and nobody else, whatever the head and the drafts: the others say what the device says to each of them
/// alone, without the NaN. What the reference says is no measure of that. The two backends' logits agree to the kernels'
/// tolerances, not bit for bit, and the third request comes to two tokens that are closer than that, NaN or not.
#[test]
fn a_request_without_numbers_ends_alone_on_the_device() {
    let recipe = RecipeId::W25_INT4_MXFP8;
    let sound = rig(Which::Reference, recipe, 8_192);
    let (text, mut second) = (sound.long_prompt(300), vec![]);
    sound.tokenizer.encode("a completely different second request about foxes", &mut second);
    let ask = |prompt: &[TokenId]| GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), 40) };
    // None of them begins as another one does: nobody copies from anybody.
    let requests = [ask(&text[1..61]), ask(&second), ask(&text[105..138]), ask(&text[210..300])];
    let say = |r: &Rig, q: &GenerateRequest| emitted_tokens(&r.run(q.clone()));
    // What each of them says alone, without the NaN: on the device, and on the reference.
    let alone = |r: &Rig| requests.each_ref().map(|q| say(r, q));
    let (whole, reference) = (alone(&rig(Which::Cuda, recipe, 8_192)), alone(&sound));
    let no_numbers = |ev: &[Event]| matches!(ev.last(), Some(Event::Failed(EngineError::Numeric(_))));

    let full = HeadConfig { screen: false, ..Default::default() };
    for (head, k) in [(HeadConfig::default(), 0), (HeadConfig::default(), 2), (full, 0)] {
        let cfg = EngineConfig { head, default_k: k, k_policy: KPolicy::Fixed, ..Default::default() };
        // A token that the second request says after a while, and that no other one is ever fed, not as a draft either. The
        // reference finds it: what the device makes of a NaN has no say in where it gets one.
        let new = |j: usize| !second.contains(&whole[1][j]) && !whole[1][..j].contains(&whole[1][j]);
        let harmless = |bad: TokenId| {
            let r = rig_of(Box::new(ReferenceBackend::new()), &with_a_nan_at(recipe, bad), cfg.clone());
            [0, 2, 3].iter().all(|&i| !whole[i].contains(&bad) && say(&r, &requests[i]) == reference[i])
        };
        let (at, bad) = (4..30).map(|j| (j, whole[1][j])).find(|&(j, t)| new(j) && harmless(t)).unwrap();
        let mut inside = requests.clone();
        inside[1].prompt[5] = bad;

        for (asked, least, most) in [(&inside, 0, 0), (&requests, at + 1 - k as usize, at + 1)] {
            let what = format!("{:?}, K = {k}, token {bad} after {most}", cfg.head);
            let device = rig_slots(Box::new(CudaBackend::new().unwrap()), &with_a_nan_at(recipe, bad), 4, cfg.clone());
            let answers = asked.each_ref().map(|q| device.engine.submit(q.clone()).unwrap());
            let ev = answers.map(|answer| answer.collect_blocking());
            let said = emitted_tokens(&ev[1]);
            assert!(no_numbers(&ev[1]) && whole[1].starts_with(&said), "{what}: {:?}", ev[1]);
            assert!((least..=most).contains(&said.len()), "{what}: {} tokens", said.len());
            for i in [0, 2, 3] {
                assert_eq!((emitted_tokens(&ev[i]), finish_reason(&ev[i]).is_some()), (whole[i].clone(), true), "{what}: request {i}");
            }
            // Again: nothing was kept of it, and the engine still serves everybody else.
            let before = device.engine.stats().cached_tokens;
            assert!(no_numbers(&device.run(asked[1].clone())), "{what}");
            assert_eq!(device.engine.stats().cached_tokens, before, "{what}");
            assert_eq!(say(&device, &asked[2]), whole[2], "{what}");
            let s = device.engine.stats();
            assert_eq!((s.numeric_faults, s.failed, s.completed), (2, 2, 4), "{what}: {s:?}");
            assert_ne!(device.engine.health(), Health::Failed, "{what}");
        }
    }
}

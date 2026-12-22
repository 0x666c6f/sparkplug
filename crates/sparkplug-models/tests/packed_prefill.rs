//! Compare packed programs to isolated runs on the reference backend.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::dense::{same_bits, Seam};
use common::slots::{Options, Slots};
use common::*;
use sparkplug_core::backend::{KernelCall, SPK_DSA_APPEND};
use sparkplug_core::engine::{emitted_tokens, GenerateRequest};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::weights::TensorFormat;
use sparkplug_core::StatePool;
use sparkplug_format::fixture::{self, dense::Variant, parts::Parts, wide};
use sparkplug_format::MemStore;
use sparkplug_models::model_from_store;

fn prompt(i: usize, n: usize) -> Vec<TokenId> {
    (0..n).map(|p| ((37 * i + 13 * p) % 500 + 4) as TokenId).collect()
}

fn dense_slots(bytes: &[u8]) -> Slots {
    let weights = Arc::new(MemStore::from_bytes(bytes).unwrap());
    let arch = model_from_store(weights.as_ref(), &Default::default()).unwrap();
    Slots::open(weights, arch, Options::default())
}

/// Seam runs the original one-slot emit_prefill and a one-row window for the tail.
fn compare_dense(slots: &Slots, bytes: &[u8], requests: Vec<GenerateRequest>, restored: &[u64]) {
    let before = slots.engine.stats().prefill_passes;
    let done = slots.run_all(requests.clone());
    assert_eq!(slots.engine.stats().prefill_passes - before, 1);
    let mut used = std::collections::BTreeSet::new();
    for ((q, d), &start) in requests.iter().zip(done).zip(restored) {
        assert!(used.insert(d.seen.slot));
        assert_eq!(d.seen.restored, start);
        assert_eq!(d.seen.history, d.read(q));
        let mut single = Seam::new(bytes);
        let mut logits = vec![single.prefill(&q.prompt)];
        logits.extend(single.decode(q.prompt.len() as u64, &d.tokens[..d.tokens.len() - 1]));
        assert_eq!(d.seen.logits.len(), q.max_new_tokens as usize);
        assert!(logits.iter().zip(&d.seen.logits).all(|(a, b)| same_bits(a, b)));
        assert_eq!(d.seen.kv, single.kv_rows(0, d.seen.history.len() as u64));
    }
}

#[test]
fn one_to_four_dense_prompts_match_legacy_kv_and_every_logit_bit() {
    let bytes = dense_artifact(Variant::NATIVE);
    for n in 1..=4 {
        let slots = dense_slots(&bytes);
        let requests = (0..n).map(|i| fixed(&prompt(i, [19, 2, 33, 7][i]), 4)).collect();
        compare_dense(&slots, &bytes, requests, &vec![0; n]);
    }
}

#[test]
fn two_restored_dense_tails_and_a_cold_prompt_use_their_own_rope_positions() {
    let bytes = dense_artifact(Variant::NATIVE);
    let slots = dense_slots(&bytes);
    let requests: Vec<_> = (0..3).map(|i| fixed(&prompt(i, 93 + i), 4)).collect();
    for (i, end) in [17, 81].into_iter().enumerate() {
        slots.run(fixed(&requests[i].prompt[..end], 1));
    }
    compare_dense(&slots, &bytes, requests, &[17, 81, 0]);
}

#[test]
fn hybrid_shares_the_trunk_and_keeps_each_checkpoint_and_mtp_successor() {
    compare_hybrid(None, [2, 0, 2, 2], &[72, 67, 80]);
}

/// The drafter of an EAGLE-3 graft fuses three taps of each row. Its two runs begin inside the pack, each
/// behind a prompt without drafts, and read the taps of their own rows there.
#[test]
fn each_packed_run_of_a_three_tap_drafter_fuses_its_own_rows() {
    let mut params: serde_json::Value = serde_json::from_str(&fixture::params_json()).unwrap();
    (params["hybrid_layer_pattern"], params["n_layers"]) = ("M-M*E".into(), 5.into());
    let base = wide::artifact(&params, RecipeId::W25_INT4_MXFP8, 7).unwrap();
    let graft = Parts::of(&base).unwrap().with_three_taps(TensorFormat::Int4G32T16, [0, 1, 2]);
    compare_hybrid(Some(graft.seal().unwrap()), [0, 2, 2, 0], &[65, 80]);
}

/// Four prompts with these K in one pass, against each by itself. `mtp` are the rows of the drafter's segments.
fn compare_hybrid(artifact: Option<Vec<u8>>, ks: [u8; 4], mtp: &[u32]) {
    let options = || RigOptions { artifact: artifact.clone(), ..Default::default() };
    let on = Arc::new(AtomicBool::new(true));
    let script = DraftScript::default();
    let mut watch = script.hook();
    let launches = Arc::new(Mutex::new(Vec::new()));
    let log = launches.clone();
    let after = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn sparkplug_core::backend::Backend| {
        watch(call, backend);
        match call {
            KernelCall::EmbedGather(a) if a.ids != 0 && a.streams != 0 => log.lock().unwrap().push(("trunk", a.rows)),
            KernelCall::W25Prefill(a) => log.lock().unwrap().push(("experts", a.rows)),
            KernelCall::DsaIndex(a) if a.ctl == 0 && a.ops & SPK_DSA_APPEND != 0 => {
                log.lock().unwrap().push((if a.kv_layer == 0 { "kv" } else { "mtp" }, a.rows));
            }
            _ => {}
        }
    });
    let r = rig_with(RigOptions { slots: 5, step_batch: 1, pause_on: Some(armed(&on, decode_start())), after: Some(after), ..options() });
    let stream = r.engine.submit(fixed(&[3], 8)).unwrap();
    r.gate.wait_paused();
    let requests: Vec<_> = [73, 66, 81, 68]
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let mut q = fixed(&prompt(i, n), 4);
            q.k = Some(ks[i]);
            q
        })
        .collect();
    let running: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    stream.collect_blocking();
    for (q, g) in requests.iter().zip(running) {
        let got = emitted_tokens(&g.collect_blocking());
        let (single, own) = scripted_rig(0, options());
        assert_eq!(got, emitted_tokens(&single.run(q.clone())));
        let slot = (0..5).find(|&s| r.pool.history(s).starts_with(&q.prompt)).unwrap();
        assert_eq!(r.pool.history(slot), single.pool.history(0));
        for layer in 0..=usize::from(q.k != Some(0)) {
            let end = q.prompt.len() as u64 - 1;
            assert_eq!(r.kv(&script.view_of(slot), layer, end), single.kv(&own.view_of(0), layer, end));
        }
        for at in [64, q.prompt.len() as u64 - 1] {
            let (_, _, addr) = r.pool.checkpoints(slot).into_iter().find(|c| c.0 == at).unwrap();
            assert_eq!(r.backend.read_bytes(addr, r.recurrent_bytes as usize), checkpoint_bytes(&single, at));
        }
    }
    assert_eq!(r.engine.stats().prefill_passes, 1);
    let launches = launches.lock().unwrap();
    let rows = |name| launches.iter().filter_map(|&(op, n)| (op == name).then_some(n)).collect::<Vec<_>>();
    assert_eq!(rows("trunk"), [284]);
    assert_eq!(rows("experts"), [284]);
    assert_eq!(rows("kv"), [72, 65, 67, 80]);
    assert_eq!(rows("mtp"), mtp);
}

#[test]
fn restored_hybrid_tail_shares_a_pass_with_the_start_of_a_longer_prompt() {
    use sparkplug_core::telemetry::SpanKind;
    let on = Arc::new(AtomicBool::new(false));
    let r =
        rig_with(RigOptions { slots: 3, default_k: 2, interleaved_prefill_rows: Some(32), pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let (warm, cold) = (fixed(&prompt(1, 96), 7), fixed(&prompt(2, 53), 7));
    r.run(fixed(&warm.prompt[..75], 1));
    on.store(true, Ordering::SeqCst);
    let stream = r.engine.submit(fixed(&[3], 32)).unwrap();
    r.gate.wait_paused();
    let a = r.engine.submit(warm.clone()).unwrap();
    let b = r.engine.submit(cold.clone()).unwrap();
    let (aid, bid) = (a.id.0, b.id.0);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (a.collect_blocking(), b.collect_blocking());
    stream.collect_blocking();
    assert_eq!((usage_of(&ea).cached_tokens, usage_of(&eb).cached_tokens), (74, 0));
    assert_eq!(emitted_tokens(&ea), emitted_tokens(&rig().run(warm)));
    assert_eq!(emitted_tokens(&eb), emitted_tokens(&rig().run(cold)));
    let mut spans = vec![];
    r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
    let segments = spans.iter().filter(|s| s.kind == SpanKind::PrefillChunk && [aid, bid].contains(&s.request));
    let ranges = segments.map(|s| (s.request, s.args[0], s.args[1])).collect::<Vec<_>>();
    assert_eq!(ranges, [(aid, 74, 21), (bid, 0, 11), (bid, 11, 32), (bid, 43, 9)]);
    assert_eq!(r.engine.stats().prefill_passes, 4, "one warm-up pass and three interleaved passes");
}

#[test]
fn a_fifth_grid_checkpoint_waits_for_free_staging() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 6, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let stream = r.engine.submit(fixed(&[3], 10)).unwrap();
    r.gate.wait_paused();
    let requests: Vec<_> = (0..5).map(|i| fixed(&prompt(i, 70), 4)).collect();
    let running: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    stream.collect_blocking();
    for (q, g) in requests.iter().zip(running) {
        let single = rig();
        assert_eq!(emitted_tokens(&g.collect_blocking()), emitted_tokens(&single.run(q.clone())));
        let slot = (0..6).find(|&s| r.pool.history(s).starts_with(&q.prompt)).unwrap();
        let (_, _, addr) = r.pool.checkpoints(slot).into_iter().find(|c| c.0 == 64).unwrap();
        assert_eq!(r.backend.read_bytes(addr, r.recurrent_bytes as usize), checkpoint_bytes(&single, 64));
    }
    assert_eq!(r.engine.stats().prefill_passes, 2);
}

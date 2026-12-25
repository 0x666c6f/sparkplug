//! Compare packed programs to isolated runs on the reference backend.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::dense::{same_bits, Seam};
use common::slots::{Options, Slots};
use common::*;
use sparkplug_core::backend::{KernelCall, SPK_DSA_APPEND, SPK_EXPERT_PREFILL};
use sparkplug_core::engine::{emitted_tokens, GenerateRequest};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::state::KvPoolConfig;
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

/// A pass that is cut between the blocks, with a step of three streams after each part, leaves what a whole one leaves:
/// the rows and keys of every KV layer, the state at each checkpoint, and the tokens. The steps write over the first
/// rows of what the blocks hand on, of the update that waits for the next block, and of the drafter's taps.
#[test]
fn a_pass_in_parts_leaves_the_bits_of_a_whole_one() {
    let three_taps = || {
        let graft = Parts::of(&six_blocks(RecipeId::W25_INT4_MXFP8)).unwrap().with_three_taps(TensorFormat::Int4G32T16, [0, 2, 5]);
        graft.seal().unwrap()
    };
    let pool = Some(KvPoolConfig { quantum: 1, ..KvPoolConfig::of(20 * KvPoolConfig::PAGE) });
    for (artifact, k, kv_pool) in [
        (six_blocks(RecipeId::W25_INT4_MXFP8), 2, None),
        (six_blocks(RecipeId::MXFP4), 0, None),
        (six_blocks(RecipeId::MXFP4), 2, pool),
        (three_taps(), 2, None),
    ] {
        let options = || RigOptions { artifact: Some(artifact.clone()), default_k: k, ..Default::default() };
        let on = Arc::new(AtomicBool::new(true));
        let script = DraftScript::default();
        let mut watch = script.hook();
        let launches = Arc::new(Mutex::new(Vec::new()));
        let log = launches.clone();
        let after = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn sparkplug_core::backend::Backend| {
            watch(call, backend);
            match call {
                KernelCall::EmbedGather(a) if a.ids == 0 => log.lock().unwrap().push(("step", a.rows)),
                KernelCall::GdpPrefill(a) => log.lock().unwrap().push(("gdp", a.rows)),
                _ => {}
            }
        });
        let r = rig_with(RigOptions {
            slots: 5,
            interleaved_prefill_rows: Some(32),
            layered_prefill_rows: 512,
            pause_on: Some(armed(&on, decode_start())),
            after: Some(after),
            kv_pool,
            ..options()
        });
        // One token each: they decode from the first round on.
        let streams: Vec<_> = [3, 5, 7].map(|t| fixed(&[t], 24)).into();
        let mut running = vec![r.engine.submit(streams[0].clone()).unwrap()];
        r.gate.wait_paused();
        let prompts: Vec<_> = [73, 130].into_iter().enumerate().map(|(i, n)| fixed(&prompt(i, n), 4)).collect();
        running.extend(streams[1..].iter().chain(&prompts).map(|q| r.engine.submit(q.clone()).unwrap()));
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        let got: Vec<_> = running.into_iter().map(|g| emitted_tokens(&g.collect_blocking())).collect();
        for (q, got) in streams.iter().chain(&prompts).zip(&got) {
            let (single, own) = scripted_rig(k, options());
            assert_eq!(*got, emitted_tokens(&single.run(q.clone())), "K = {k}");
            if q.prompt.len() == 1 {
                continue;
            }
            let slot = (0..5).find(|&s| r.pool.history(s).starts_with(&q.prompt)).unwrap();
            let end = q.prompt.len() as u64 - 1;
            for layer in 0..2 + usize::from(k > 0) {
                assert_eq!(r.kv(&script.view_of(slot), layer, end), single.kv(&own.view_of(0), layer, end), "K = {k}, layer {layer}");
            }
            for at in [64, end] {
                let (_, _, addr) = r.pool.checkpoints(slot).into_iter().find(|c| c.0 == at).unwrap();
                assert_eq!(r.backend.read_bytes(addr, r.recurrent_bytes as usize), checkpoint_bytes(&single, at), "K = {k}, state at {at}");
            }
        }
        // One pass over both prompts; its four mixers with a state, a launch for each prompt, have steps between them.
        assert_eq!(r.engine.stats().prefill_passes, 1);
        let launches = launches.lock().unwrap();
        let mixers: Vec<_> = (0..launches.len()).filter(|&i| launches[i].0 == "gdp").collect();
        assert_eq!((mixers.len(), mixers.iter().map(|&i| launches[i].1).sum::<u32>()), (8, 4 * 201));
        let between = launches[mixers[0]..mixers[7]].iter().filter(|l| l.0 == "step").count();
        assert!(between >= 3, "{between} steps between the first and the last: {launches:?}");
    }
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

/// A row's bits must not depend on how many rows are read with it, and that is the neighbours' doing (I8). The device's
/// kernels sum the few rows of a step in another order than the many of a prefill, so every launch of a prefill says
/// that it is one, whatever its rows: K05 by the control block it is not given, K08 by a flag, and K12 gets no room
/// to split a row's sum. A step's launches do not.
#[test]
fn a_prefill_of_a_few_rows_asks_for_the_sums_of_a_long_one() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let calls = Arc::new(Mutex::new(vec![]));
        let (log, mut prefill) = (calls.clone(), false);
        let after = Box::new(move |call: &KernelCall<'_>, _: &mut dyn sparkplug_core::backend::Backend| {
            let marked = match call {
                KernelCall::EmbedGather(a) => {
                    prefill = a.ids != 0 && a.streams != 0;
                    return;
                }
                KernelCall::RouterTopk(a) => a.ctl == 0,
                KernelCall::Mxfp4Moe(a) => a.flags & SPK_EXPERT_PREFILL != 0,
                KernelCall::SmqaAttend(a) => a.parts == 0 && a.parts_floats == 0,
                KernelCall::LinearPrefill(_) | KernelCall::W25Prefill(_) => true,
                KernelCall::LinearDecode(_) | KernelCall::W25Decode(_) => false,
                _ => return,
            };
            log.lock().unwrap().push((prefill, marked, call.family()));
        });
        let r = rig_with(RigOptions { recipe, max_prefill_rows: 16, after: Some(after), ..Default::default() });
        // Passes of 16 and of 3 rows, then steps.
        r.run(fixed(&prompt(1, 20), 3));
        assert_eq!(r.engine.stats().prefill_passes, 2);
        let calls = calls.lock().unwrap();
        let experts = if recipe == RecipeId::MXFP4 { "K08" } else { "K07" };
        for family in ["K04", "K05", experts, "K12"] {
            assert!(calls.iter().any(|c| c.0 && c.2 == family), "{recipe:?}: no {family} in a prefill");
        }
        let wrong: Vec<_> = calls.iter().filter(|c| c.0 != c.1).collect();
        assert!(wrong.is_empty() && calls.iter().any(|c| !c.0), "{recipe:?}: (in a prefill, launched as one, family): {wrong:?}");
    }
}

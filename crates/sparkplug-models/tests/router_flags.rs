//! `--router-min-k`, `--router-cum-mass`, `--router-unpruned-blocks` and `--no-router-pruning` through a whole model at
//! seam S1. The tiny fixture's program keeps every route whatever the flags say, so its tests run no pruned router.
//! The artifact here is as small and has the id of the model, as many routes a token (ten) and two blocks with
//! experts.
//!
//! What a flag promises is in API_AND_CLI.md: how many routes a row keeps, and in which blocks. Pruning changes the
//! answers by design. Within one setting of the flags they depend on nothing else (ARCHITECTURE.md §7.2, I8): a row's
//! routes are its own, whoever computes it and whatever is computed beside it.
mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use common::Draft::{Right, Wrong};
use common::*;
use sparkplug_core::backend::{Backend, Dev, KernelCall};
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::telemetry::Mode;
use sparkplug_core::StatePool;
use sparkplug_format::fixture::{params_json, wide};

/// The routes of a token.
const ROUTES: usize = 10;
/// The blocks of the artifact that have experts.
const MOE: [u16; 2] = [1, 2];

/// The tiny fixture's widths in the blocks `M-`, `*E` and `ME` of the released model.
fn model() -> Vec<u8> {
    static MODEL: OnceLock<Vec<u8>> = OnceLock::new();
    let make = || {
        let mut params: serde_json::Value = serde_json::from_str(&params_json()).unwrap();
        params["sparkplug_arch"] = "nemochonk_nano".into();
        (params["hybrid_layer_pattern"], params["n_layers"]) = ("M-*EME".into(), 6.into());
        (params["moe"]["num_experts"], params["moe"]["num_experts_per_tok"]) = (16.into(), ROUTES.into());
        wide::artifact(&params, RecipeId::W25_INT4_MXFP8, 7).unwrap()
    };
    MODEL.get_or_init(make).clone()
}

fn router(min_k: u32, cum_mass: f32, unpruned_blocks: &[u16]) -> RouterConfig {
    RouterConfig { min_k, cum_mass, unpruned_blocks: unpruned_blocks.to_vec(), pruning: true }
}

fn prompt(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| 16 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 496).collect()
}

fn ask(prompt: &[TokenId], n: u32) -> GenerateRequest {
    GenerateRequest { logprobs: Some(5), ..fixed(prompt, n) }
}

/// The tokens of an answer, and for each the bits of its log-probability and of the likeliest five.
type Answer = (Vec<TokenId>, Vec<Vec<u32>>);

fn answer(ev: &[Event]) -> Answer {
    let mut scores = vec![];
    for e in ev {
        if let Event::Tokens { logprobs: Some(l), .. } = e {
            scores.extend(l.iter().map(|t| std::iter::once(t.logprob).chain(t.top.iter().map(|&(_, p)| p)).map(f32::to_bits).collect::<Vec<_>>()));
        }
    }
    assert!(matches!(ev.last(), Some(Event::Finished { .. })), "{ev:?}");
    (emitted_tokens(ev), scores)
}

/// The routes that every row kept: by the gate of the router, which is a block's, those of a prefill and of steps.
type Kept = BTreeMap<Dev, [Vec<usize>; 2]>;

/// An engine with these flags, and the routes its rows keep.
fn open(router: &RouterConfig, o: RigOptions) -> (Rig, DraftScript, Arc<Mutex<Kept>>) {
    let kept = Arc::new(Mutex::new(Kept::new()));
    let (log, script) = (kept.clone(), DraftScript::default());
    let mut drafts = script.hook();
    let after = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
        drafts(call, backend);
        if let KernelCall::RouterTopk(a) = call {
            assert_eq!(a.top_k as usize, ROUTES);
            let mut ids = vec![0u8; a.rows as usize * ROUTES * 4];
            backend.read(a.ids, &mut ids).unwrap();
            let ids: Vec<i32> = ids.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            // Of the trunk's routers, a step's counts in a control block.
            log.lock().unwrap().entry(a.gate.dev).or_default()[(a.ctl != 0) as usize]
                .extend(ids.chunks(ROUTES).map(|row| row.iter().filter(|&&e| e >= 0).count()));
        }
    });
    let r = rig_with(RigOptions { artifact: Some(model()), router: router.clone(), after: Some(after), ..o });
    (r, script, kept)
}

/// The answer to a prompt with these flags, how its run is tagged, and the routes kept in each block with experts.
fn run(router: &RouterConfig) -> (Answer, Mode, [Vec<usize>; 2]) {
    let (r, _, kept) = open(router, RigOptions::default());
    let ev = r.run(ask(&prompt(1, 40), 12));
    let kept = kept.lock().unwrap();
    // The gates lie in the order of the blocks. Nothing drafts here, so the drafter's is not among them.
    let blocks: Vec<Vec<usize>> = kept.values().map(|[prefill, steps]| [&prefill[..], steps].concat()).collect();
    assert!(kept.values().all(|[prefill, steps]| (prefill.len(), steps.len()) == (39, 12)));
    (answer(&ev), mode_of(&ev), blocks.try_into().expect("two blocks with experts"))
}

#[test]
fn a_row_keeps_the_routes_that_the_flags_give_it() {
    let (all, _, routes) = run(&RouterConfig { pruning: false, ..Default::default() });
    assert!(routes.iter().flatten().all(|&n| n == ROUTES));

    // Every way to say that no route goes is the same model, to the bit.
    for keep_all in [router(6, 1.0, &[]), router(ROUTES as u32, 0.1, &[]), router(1, 0.1, &MOE)] {
        let (got, mode, routes) = run(&keep_all);
        assert!(routes.iter().flatten().all(|&n| n == ROUTES), "{keep_all:?}");
        assert_eq!(got, all, "{keep_all:?}");
        assert_eq!(mode == Mode::Lossy, keep_all.is_lossy(), "{keep_all:?}");
    }

    // As released: six at least, and as many more as it takes to nine tenths of a row's weight.
    let (released, mode, routes) = run(&RouterConfig::default());
    for block in &routes {
        assert!(block.iter().all(|n| (6..=ROUTES).contains(n)) && block.iter().any(|&n| n < ROUTES), "{block:?}");
    }
    assert_eq!(mode, Mode::LosslessK0);
    assert_ne!(released.1, all.1, "no route went that counted");

    // No row reaches a hundredth of its weight before its first route: `min_k` alone decides.
    for min_k in [1, 3, 8] {
        let (got, mode, routes) = run(&router(min_k, 0.01, &[]));
        assert!(routes.iter().flatten().all(|&n| n == min_k as usize), "{min_k}: {routes:?}");
        assert_eq!(mode, Mode::Lossy);
        assert!(got.1 != all.1 && got.1 != released.1, "{min_k}");
    }
    // And here the mass does, with more routes for more of it.
    let mean = |mass: f32| run(&router(1, mass, &[])).2.concat().iter().sum::<usize>();
    let sums = [0.2, 0.5, 0.8].map(mean);
    assert!(sums.is_sorted() && sums[0] < sums[1] && sums[1] < sums[2], "{sums:?}");

    // A block is named by its number in the model, and only that one keeps its routes.
    for (i, block) in MOE.into_iter().enumerate() {
        let (_, _, routes) = run(&router(3, 0.01, &[block]));
        assert!(routes[i].iter().all(|&n| n == ROUTES) && routes[1 - i].iter().all(|&n| n == 3), "block {block}: {routes:?}");
    }
    // One without experts, or that is not there, exempts nothing.
    assert_eq!(run(&router(3, 0.01, &[0, 27])).0, run(&router(3, 0.01, &[])).0);
}

/// I8 with a pruned router: passes, neighbours and drafts change no route of a row. The drafter keeps all of its own.
#[test]
fn within_the_flags_an_answer_depends_on_nothing_else() {
    for flags in [RouterConfig::default(), router(1, 0.4, &[]), router(2, 0.3, &[2])] {
        let asks = [ask(&prompt(2, 70), 20), ask(&prompt(3, 31), 14), ask(&prompt(4, 9), 25)];
        let alone: Vec<Answer> = asks.iter().map(|q| answer(&open(&flags, RigOptions::default()).0.run(q.clone()))).collect();
        let states: Vec<Vec<u8>> = {
            let r = open(&flags, RigOptions::default()).0;
            r.run(asks[0].clone());
            r.pool.checkpoints(0).iter().filter(|c| c.0 <= 69).map(|&(_, _, dev)| r.backend.read_bytes(dev, r.recurrent_bytes as usize)).collect()
        };
        assert_eq!(states.len(), 2, "at 64 and at 69");

        // In passes of 13 rows, with two drafts a step of which one is right.
        let (r, script, kept) = open(&flags, RigOptions { max_prefill_rows: 13, default_k: 2, ..Default::default() });
        script.set(70, &alone[0].0, &[[Right, Wrong], [Right, Right], [Wrong, Right]]);
        assert_eq!(answer(&r.run(asks[0].clone())), alone[0], "{flags:?}, in passes and windows");
        assert!(script.rewritten().0 > 0 && r.engine.stats().prefill_passes == 6);
        for (i, &(at, _, dev)) in r.pool.checkpoints(0).iter().filter(|c| c.0 <= 69).enumerate() {
            assert!(r.backend.read_bytes(dev, r.recurrent_bytes as usize) == states[i], "{flags:?}: the state at {at}");
        }
        let kept = kept.lock().unwrap();
        // Its weights lie behind the trunk's.
        let drafter = kept.values().last().unwrap().concat();
        assert_eq!(kept.len(), MOE.len() + 1);
        assert!(!drafter.is_empty() && drafter.iter().all(|&n| n == ROUTES), "{flags:?}: the drafter's routes");

        // Beside each other.
        let on = Arc::new(AtomicBool::new(true));
        let hold = armed(&on, prefill_start());
        let (r, _, _) = open(&flags, RigOptions { slots: 3, pause_on: Some(hold), ..Default::default() });
        let running = start_together(&r, &on, &asks);
        assert!(!on.load(Ordering::SeqCst));
        for (i, g) in running.into_iter().enumerate() {
            let ev = g.collect_blocking();
            assert_eq!(answer(&ev), alone[i], "{flags:?}, request {i} among three");
            assert!(timings_of(&ev).max_batch > 1);
        }
    }
}

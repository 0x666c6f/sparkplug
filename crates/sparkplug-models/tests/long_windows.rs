//! Y-1…Y-5: windows of up to eight rows (K ≤ 7, `HybridArch::with_window`) at seam S1, on the tiny
//! fixture and the reference backend: the tokens of K = 0 whatever a window commits, and the three
//! bounds of a window — the state ring, the rows of a step program and the rows of a window the
//! backend computes exactly.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{KernelCall, EXACT_WINDOW_ROWS, SPK_STEP_ROWS};
use sparkplug_core::engine::{emitted_tokens, EngineConfig, EngineParts, Event, GenerateRequest};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::{Engine, HostStatePool, ModelArch, PoolConfig, SamplingParams};
use sparkplug_format::MemStore;
use sparkplug_models::arch_with_window;

/// Windows that commit 1, 2, … 1 + K rows in turn, then one of the drafter's own drafts.
fn ladder(k: u8) -> Vec<Vec<Draft>> {
    let first_right = |n: u8| (0..k).map(|j| if j < n { Right } else { Wrong }).collect();
    (0..=k).map(first_right).chain([vec![Natural]]).collect()
}

fn windows(k: u8) -> RigOptions {
    RigOptions { window: WindowLimits::for_k(k).unwrap(), ..Default::default() }
}

/// Tokens of each program: the first token, then the steps.
fn token_events(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

/// Y-1: at every K up to 7, windows that commit any number of their rows emit the tokens of K = 0,
/// greedy and sampled, for both recipes and on either side of the checkpoint grid; and what they
/// leave in the slot — KV rows, keys, the GDP state — is what K = 0 leaves.
#[test]
fn y1_windows_of_up_to_eight_rows_emit_the_tokens_of_k0() {
    for (recipe, len, k, sampling) in [
        (RecipeId::W25_INT4_MXFP8, 17, 3, SamplingParams::greedy()),
        (RecipeId::MXFP4, 62, 4, SamplingParams::greedy()),
        (RecipeId::W25_INT4_MXFP8, 63, 5, SamplingParams::greedy()),
        (RecipeId::W25_INT4_MXFP8, 65, 6, SamplingParams { temperature: 0.8, min_p: 0.01, seed: 5, ..SamplingParams::greedy() }),
        (RecipeId::MXFP4, 9, 7, SamplingParams { temperature: 0.6, min_p: 0.005, seed: 6, ..SamplingParams::greedy() }),
        (RecipeId::W25_INT4_MXFP8, 40, 7, SamplingParams::greedy()),
    ] {
        let at = format!("recipe {recipe:?}, prompt of {len}, K = {k}");
        let (base, base_script) = scripted_rig(0, RigOptions { recipe, ..Default::default() });
        let prompt = long_prompt(&base, len);
        let request = GenerateRequest { sampling, ..fixed(&prompt, 90) };
        let want = emitted_tokens(&base.run(request.clone()));
        let (r, script) = scripted_rig(k, RigOptions { recipe, ..windows(k) });
        assert_eq!(r.engine.info().max_k, k, "{at}");
        script.set(len, &want, &ladder(k));
        let ev = r.run(request);
        assert_eq!(emitted_tokens(&ev), want, "{at}");
        // The first token, then the ladder: one row more a window.
        let rungs: Vec<usize> = (1..=1 + k as usize).collect();
        assert_eq!(token_events(&ev)[1..=rungs.len()], rungs, "{at}");
        let (got, view, want_view) = (r.ctl(&script), r.slot_view(&script), base.slot_view(&base_script));
        assert_eq!((view.ring_entries, got.context_len), (k as u32 + 2, base.ctl(&base_script).context_len), "{at}");
        assert!(r.kv(&view, 0, got.context_len) == base.kv(&want_view, 0, got.context_len), "{at}: the trunk's KV rows and keys");
        assert!(r.gdp_state(&view, &got) == base.gdp_state(&want_view, &base.ctl(&base_script)), "{at}: the GDP state");
    }
}

/// Y-2: a step program has at most `SPK_STEP_ROWS` rows. Slots that ask for seven drafts get what
/// the rows hold — seven in a program of up to three slots, five in one of four, three in one of
/// five — as the company changes under them, and emit what they emit alone.
#[test]
fn y2_the_rows_of_a_program_bound_its_windows() {
    let base = rig();
    let prompts: Vec<Vec<TokenId>> = [90, 20, 33, 64, 7].iter().map(|&n| long_prompt(&base, n)).collect();
    // The later ones end first: programs of five entries, then four, three, two and one.
    let requests: Vec<GenerateRequest> = prompts.iter().zip([160, 120, 90, 60, 30]).map(|(p, n)| fixed(p, n)).collect();
    let want: Vec<Vec<TokenId>> = requests.iter().map(|q| emitted_tokens(&rig().run(q.clone()))).collect();
    // The rows of every step program, by its entries.
    let widest = Arc::new(Mutex::new([0u32; 6]));
    let (script, log) = (DraftScript::default(), widest.clone());
    let mut hook = script.hook();
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions {
        slots: 5,
        default_k: 7,
        // The reference backend itself takes more.
        program_rows: Some(SPK_STEP_ROWS),
        pause_on: Some(armed(&on, prefill_start())),
        after: Some(Box::new(move |c: &KernelCall<'_>, b| {
            if let (Some(entries), KernelCall::EmbedGather(a)) = (step_entries(c), c) {
                let most = &mut log.lock().unwrap()[entries as usize];
                *most = a.rows.max(*most);
            }
            hook(c, b)
        })),
        ..windows(7)
    });
    for i in 0..5 {
        script.set_slot(i as u32, prompts[i].len(), &want[i], &[[Right]]);
    }
    let first = r.engine.submit(requests[0].clone()).unwrap();
    r.gate.wait_paused();
    let rest: Vec<_> = requests[1..].iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let got: Vec<Vec<TokenId>> = std::iter::once(first).chain(rest).map(|g| emitted_tokens(&g.collect_blocking())).collect();
    assert_eq!(got, want);
    let widest = *widest.lock().unwrap();
    assert_eq!(widest, [0, 8, 16, 24, 24, 20], "rows of the widest program, by entries");
    assert!(widest.iter().all(|&rows| rows <= SPK_STEP_ROWS));
}

/// Y-3: a backend whose kernels compute fewer rows exactly gets windows of no more, whatever the
/// architecture and the request allow; one row turns speculation off.
#[test]
fn y3_the_rows_the_backend_computes_exactly_bound_a_window() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let want = emitted_tokens(&base.run(fixed(&prompt, 41)));
    for rows in [1, 2, EXACT_WINDOW_ROWS, 6] {
        let (r, script) = scripted_rig(7, RigOptions { window_rows: Some(rows), ..windows(7) });
        assert_eq!(r.engine.info().max_k as u32, rows - 1);
        script.set(prompt.len(), &want, &[[Right]]);
        let ev = r.run(fixed(&prompt, 41));
        assert_eq!(emitted_tokens(&ev), want, "{rows} rows");
        // Every draft is right: windows that commit all the rows they may have.
        let steps = token_events(&ev);
        assert_eq!((steps[0], steps[1..].iter().max()), (1, Some(&(rows as usize))), "{rows} rows: {steps:?}");
    }
}

/// Y-4: the windows of version 1 are those of `arch_from_store`, and a request's K never exceeds
/// the architecture's.
#[test]
fn y4_the_default_windows_are_version_ones() {
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let default = sparkplug_models::arch_from_store(&store, &Default::default()).unwrap();
    assert_eq!((default.window(), default.spec().max_k), (WindowLimits::V1, 2));
    let long = arch_with_window(&store, &Default::default(), WindowLimits::for_k(7).unwrap()).unwrap();
    assert_eq!((long.state_geometry().ring_entries, long.spec().max_k), (9, 7));
    let r = rig();
    let prompt = long_prompt(&r, 30);
    let want = emitted_tokens(&r.run(fixed(&prompt, 20)));
    assert_eq!(emitted_tokens(&r.run(GenerateRequest { k: Some(7), ..fixed(&prompt, 20) })), want);
    assert_eq!(r.engine.info().effective_k(7), 2);
}

/// Y-5: windows longer than the state ring holds are a configuration error, not other tokens: the
/// last rows would overwrite the state the window started from.
#[test]
fn y5_a_ring_too_short_for_the_windows_is_refused() {
    for (max_k, ring_entries, fits) in [(7, 9, true), (7, 8, false), (3, 4, false), (2, 4, true)] {
        let store = Arc::new(MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap());
        let arch = arch_with_window(store.as_ref(), &Default::default(), WindowLimits { max_k, ring_entries }).unwrap();
        let mut b = sparkplug_core::reference::ReferenceBackend::new();
        let pool_cfg = PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 2 };
        let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut b).unwrap();
        let cfg = EngineConfig { max_context: 1024, ..Default::default() };
        let e = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(b), pool: Box::new(pool) });
        assert_eq!(e.is_ok(), fits, "{max_k} drafts over {ring_entries} entries");
    }
}

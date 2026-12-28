//! Rows of one request in a packed prefill pass must not reach another one.
//! The rig is that of the integration tests.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use sparkplug_core::engine::{emitted_tokens, GenerateRequest};
use sparkplug_core::ids::{SlotId, TokenId};
use sparkplug_core::state::StatePool;

use crate::common::{armed, decode_start, fixed, scripted_rig, usage_of, DraftScript, Rig, RigOptions};

fn prompt(i: usize, n: usize) -> Vec<TokenId> {
    (0..n).map(|p| ((37 * i + 13 * p) % 500 + 4) as TokenId).collect()
}

/// The rows and index keys of the prompt of `q`: the trunk's and the drafter's.
fn kv(r: &Rig, script: &DraftScript, slot: SlotId, q: &GenerateRequest) -> [(Vec<u8>, Vec<u8>); 2] {
    [0, 1].map(|layer| r.kv(&script.view_of(slot), layer, q.prompt.len() as u64 - 1))
}

/// Two whole prompts and the tail of a third in one pass, each against a run by itself. The tokens can stay the same
/// when rows were mixed up, so the KV rows are compared too. What fails are the requests that differ, and only those.
#[test]
fn each_request_of_a_packed_pass_leaves_what_it_leaves_alone() {
    let requests = [14, 24, 19].into_iter().enumerate().map(|(i, n)| fixed(&prompt(i, n), 4)).collect::<Vec<_>>();
    let on = Arc::new(AtomicBool::new(false));
    let (r, script) = scripted_rig(2, RigOptions { slots: 4, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    r.run(fixed(&requests[1].prompt[..9], 1));
    on.store(true, Ordering::SeqCst);
    let stream = r.engine.submit(fixed(&[3], 8)).unwrap();
    r.gate.wait_paused();
    let before = r.engine.stats().prefill_passes;
    let running = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect::<Vec<_>>();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    stream.collect_blocking();
    let done = running.into_iter().map(|g| g.collect_blocking()).collect::<Vec<_>>();
    assert_eq!(done.iter().map(|e| usage_of(e).cached_tokens).collect::<Vec<_>>(), [0, 8, 0]);
    assert_eq!(r.engine.stats().prefill_passes - before, 1);

    let differs = |&i: &usize| {
        let q = &requests[i];
        let (single, own) = scripted_rig(2, RigOptions::default());
        let tokens = emitted_tokens(&single.run(q.clone()));
        let slot = (0..4).find(|&s| r.pool.history(s).starts_with(&q.prompt)).unwrap();
        emitted_tokens(&done[i]) != tokens || kv(&r, &script, slot, q) != kv(&single, &own, 0, q)
    };
    assert_eq!((0..requests.len()).filter(differs).collect::<Vec<_>>(), [0usize; 0], "requests that the pass changed");
}

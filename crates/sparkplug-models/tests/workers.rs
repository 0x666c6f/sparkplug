//! The threads that draw tokens beside the engine's thread, as the system counts them. In a process of its own, for the
//! engines of other tests have such threads, too.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use sparkplug_core::engine::{emitted_tokens, GenerateRequest, Generation};
use sparkplug_core::{CachePolicy, Health};

/// The names of the engine's thread and of a worker's, of which the system keeps 15 characters.
const ENGINE: &str = "sparkplug-engin";
const WORKER: &str = "sparkplug-draw";

fn threads(name: &str) -> usize {
    let name_of = |t: std::io::Result<std::fs::DirEntry>| std::fs::read_to_string(t.ok()?.path().join("comm")).ok();
    std::fs::read_dir("/proc/self/task").unwrap().filter_map(name_of).filter(|n| n.trim_end() == name).count()
}

/// Waits until there is neither an engine nor a worker: a thread that has ended is on the list for a moment longer.
fn all_are_gone(after: &str) {
    let t = Instant::now();
    while threads(ENGINE) + threads(WORKER) > 0 {
        assert!(t.elapsed() < Duration::from_secs(20), "{after}: {} workers are left", threads(WORKER));
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn tokens(g: Generation) -> usize {
    emitted_tokens(&g.collect_blocking()).len()
}

/// An engine has workers from the first step on in which they have something to do, and no more than such a step has use
/// for: of two slots that take equally long, its own thread draws both. They end with it: when it is told to stop, when
/// it is dropped amid its answers, and when it fails.
#[test]
fn an_engine_has_workers_when_it_needs_them_and_takes_them_with_it() {
    // Beside the engine's thread as many as there are processors for, and three at most.
    let most = std::thread::available_parallelism().map_or(0, |n| n.get() - 1).min(3);
    for ending in ["told to stop", "dropped", "failed"] {
        let (on, bang) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
        let (pause_on, fail_on) = (Some(armed(&on, prefill_start())), Some(armed(&bang, decode_start())));
        let r = rig_with(RigOptions { slots: 4, pause_on, fail_on, ..Default::default() });
        let start = |slots: usize, logprobs, n| {
            on.store(true, Ordering::SeqCst);
            // Without the prefix cache, by which a prompt that comes again has no prefill pass to be held in.
            let request = |i| GenerateRequest { logprobs, cache: CachePolicy::Bypass, ..fixed(&long_prompt(&r, 10 + i), n) };
            start_together(&r, &on, &(0..slots).map(request).collect::<Vec<_>>())
        };
        let workers_after = |slots, logprobs| {
            start(slots, logprobs, 12).into_iter().for_each(|g| assert_eq!(tokens(g), 12));
            threads(WORKER)
        };
        assert_eq!(threads(ENGINE), 1);
        assert_eq!([workers_after(1, Some(2)), workers_after(4, None)], [0, 0], "one slot of the host's, and four of K14's");
        assert_eq!([2, 3, 4, 2].map(|slots| workers_after(slots, Some(2))), [0, 2, 3, 3].map(|n| most.min(n)));
        if ending == "told to stop" {
            r.engine.drain(Duration::from_secs(20)).unwrap();
        } else {
            let running = start(4, Some(2), 900);
            if ending == "failed" {
                bang.store(true, Ordering::SeqCst);
                running.into_iter().for_each(|g| assert!(tokens(g) < 900));
                assert_eq!(r.engine.health(), Health::Failed);
            } else {
                drop(r);
            }
        }
        all_are_gone(ending);
    }
}

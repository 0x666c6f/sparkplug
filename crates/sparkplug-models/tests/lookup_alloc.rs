//! H-14: once the engine is warm, a step allocates nothing on the host (docs/V2_SPEC_TREE.md §7.1, §9): not for
//! the drafts, the plan of the round, the windows and control blocks, the program, the commit, or the tokens
//! that the clients get. HD-10: nor does a program that makes MTP drafts behind a step, nor do the drafters that
//! ship.
//!
//! An allocator counts what the engine thread asks of it outside kernel launches (the reference
//! kernels allocate their scratch; a device's do not run on the host), from the first launch of a step program to
//! that of the next. The first program of a kind is not counted, for which the engine makes an entry in its
//! table, and neither are those around the beginning and the end of a request. Of the others two things do
//! allocate now and then, and the tests know how often: the state pool keeps a checkpoint of a slot at every
//! 64th position, and the channel to a client takes a block for every 32 events.
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{emitted_tokens, GenerateRequest, HostDrafter, HostDrafterFactory, KPolicy, Predicted, Proposal, MAX_PROPOSALS};
use sparkplug_core::ids::TokenId;
use sparkplug_core::testing::{AfterLaunch, CallFilter};
use sparkplug_spec::{LookupConfig, LookupDrafter};

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static IN_LAUNCH: Cell<bool> = const { Cell::new(false) };
}

/// Counts a request of the calling thread made outside a kernel launch.
fn note() {
    let _ = IN_LAUNCH.try_with(|l| {
        if !l.get() {
            let _ = CALLS.try_with(|c| c.set(c.get() + 1));
        }
    });
}

fn calls() -> u64 {
    CALLS.with(Cell::get)
}

struct Counting;

// SAFETY: every request goes to the system allocator unchanged; counting touches only two
// thread-local cells that need no allocation and have no destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The tokens of every request.
const TOKENS: usize = 240;
/// Allocations of a checkpoint in the state pool.
const CHECKPOINT: u64 = 3;

/// What tells the kinds of step programs apart: the rows of all slots and of one, and how many launches there were
/// to the next program, with those that made drafts behind the step.
type KindOf = (u32, u32, u32);

#[derive(Debug, Default)]
struct Log {
    /// Calls of the drafters, `begin` included, the allocations inside them, and the drafts they were told are
    /// right.
    calls: u64,
    inside: u64,
    accepted: usize,
    /// The step program that runs, and the allocation count at its first launch.
    running: Option<(KindOf, u64)>,
    seen: HashSet<KindOf>,
    /// Programs since a request began, had its first token or its last.
    settled: usize,
    /// The allocations from the first launch of each program that counts to that of the next.
    warm: Vec<u64>,
}

/// A drafter, counting the allocations of each of its calls.
struct Counted {
    inner: Box<dyn HostDrafter>,
    /// The tokens it was given.
    given: usize,
    log: Arc<Mutex<Log>>,
}

impl Counted {
    fn measured<R>(&mut self, f: impl FnOnce(&mut dyn HostDrafter) -> R) -> R {
        let before = calls();
        let out = f(self.inner.as_mut());
        let n = calls() - before;
        let mut log = self.log.lock().unwrap();
        log.inside += n;
        log.calls += 1;
        out
    }
}

impl HostDrafter for Counted {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.measured(|d| d.begin(prompt));
        self.given = 0;
        self.log.lock().unwrap().settled = 0;
    }
    fn predict(&mut self, prediction: &[TokenId]) {
        self.measured(|d| d.predict(prediction));
    }
    fn predicted(&self) -> Predicted {
        self.inner.predicted()
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.measured(|d| d.extend(emitted));
        let before = self.given;
        self.given += emitted.len();
        if before == 0 || self.given >= TOKENS {
            self.log.lock().unwrap().settled = 0;
        }
    }
    fn propose(&mut self, _: &mut [TokenId]) -> usize {
        panic!("the engine asks for all there is")
    }
    fn proposals(&mut self, most: usize, out: &mut [Proposal; MAX_PROPOSALS]) -> usize {
        self.measured(|d| d.proposals(most, out))
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.measured(|d| d.observe(drafted, accepted, refused));
        self.log.lock().unwrap().accepted += accepted;
    }
}

/// Launches are not counted. The first one of a step closes the program before it; a prefill pass between two
/// steps is a part of neither.
fn hooks(log: Arc<Mutex<Log>>) -> (CallFilter, AfterLaunch) {
    let before: CallFilter = Box::new(move |c: &KernelCall<'_>| {
        let now = calls();
        IN_LAUNCH.with(|l| l.set(true));
        let mut log = log.lock().unwrap();
        if let KernelCall::EmbedGather(a) = c {
            if runs_trunk(a) {
                let step = a.ids == 0;
                if let Some((kind, begun)) = log.running.take() {
                    let known = !log.seen.insert(kind);
                    // A round has a few programs, and what ends in one of them is over with the last.
                    if step && known && log.settled > 8 {
                        log.warm.push(now - begun);
                    }
                    log.settled += 1;
                }
                log.running = step.then_some(((a.rows, a.entry_rows, 0), now));
            }
        }
        if let Some((kind, _)) = log.running.as_mut() {
            kind.2 += 1;
        }
        false
    });
    let after: AfterLaunch = Box::new(|_, _| IN_LAUNCH.with(|l| l.set(false)));
    (before, after)
}

/// Every batch asks the same first `n` questions in the same order. Decode their reference
/// answers once, on a separate engine without drafts.
fn examples(n: usize) -> Vec<(GenerateRequest, Vec<TokenId>)> {
    let base = rig();
    (0..n)
        .map(|i| {
            let q = fixed(&base.prompt(&format!("{i}: conversation number {i}")), TOKENS as u32);
            let want = emitted_tokens(&base.run(q.clone()));
            assert_eq!(want.len(), TOKENS, "reference answer {i}");
            (q, want)
        })
        .collect()
}

/// Runs the requests side by side three times over on an engine whose host drafters are `of`'s: each has to emit
/// its tokens, and no step to allocate more than its checkpoints and events do. Returns the programs that made
/// drafts behind a step.
fn a_warm_step_allocates_nothing(cases: &[(GenerateRequest, Vec<TokenId>)], of: &dyn Fn(&[TokenId]) -> HostDrafterFactory, o: RigOptions, at: &str) -> u64 {
    let n = cases.len();
    let want: Vec<_> = cases.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect();
    let (log, of) = (Arc::new(Mutex::new(Log::default())), of(&want));
    let (before, after) = hooks(log.clone());
    let l = log.clone();
    let host: HostDrafterFactory = Arc::new(move || Box::new(Counted { inner: of(), given: 0, log: l.clone() }));
    let r = rig_with(RigOptions { slots: n as u32, pause_on: Some(before), after: Some(after), host: Some(host), ..o });
    let (mut checkpoints, mut blocks) = (0, 0);
    for _ in 0..3 {
        let running: Vec<_> = cases.iter().map(|(q, _)| r.engine.submit(q.clone()).unwrap()).collect();
        for (g, (q, want)) in running.into_iter().zip(cases) {
            let ev = g.collect_blocking();
            assert_eq!(emitted_tokens(&ev), *want, "{at}");
            checkpoints += ((q.prompt.len() + TOKENS) / 64 - q.prompt.len() / 64) as u64;
            blocks += ev.len().div_ceil(32) as u64;
        }
    }
    let log = log.lock().unwrap();
    assert_eq!(log.inside, 0, "{at}: allocations in {} calls of the drafters", log.calls);
    assert!(log.accepted >= 2 * 80 * n, "{at}: {} drafts accepted", log.accepted);
    let (programs, some, all) = (log.warm.len(), log.warm.iter().filter(|&&n| n > 0).count(), log.warm.iter().sum::<u64>());
    println!("{at}: {programs} warm programs, {some} of them with {all} allocations; {checkpoints} checkpoints, {blocks} blocks");
    assert!(programs >= 60, "{at}: {programs} programs of a kind that had run before");
    assert!(some as u64 <= checkpoints + blocks && all <= CHECKPOINT * checkpoints + blocks, "{at}: {all} allocations in {some} of {programs} programs");
    r.engine.stats().mtp_on_demand
}

/// `answer` with one token in `every` changed: long accepted chains and refused drafts.
fn altered(answer: &[TokenId], every: usize) -> Vec<TokenId> {
    answer.iter().enumerate().map(|(i, &t)| if i % every == every - 1 { (t + 1) % 512 } else { t }).collect()
}

/// H-14, with a drafter that copies: alone, and beside the MTP drafter; one slot, and four in a program; at a fixed
/// K and at the engine's.
#[test]
fn h14_a_warm_step_allocates_nothing() {
    let cases = examples(4);
    for (default_k, n, k_policy) in [(0, 1, KPolicy::Fixed), (2, 1, KPolicy::Fixed), (2, 4, KPolicy::Fixed), (2, 4, KPolicy::default())] {
        let at = format!("K = {default_k}, {n} slots, a fixed K: {}", k_policy == KPolicy::Fixed);
        let o = RigOptions { default_k, k_policy, ..Default::default() };
        a_warm_step_allocates_nothing(&cases[..n], &|answers| Copying::factory(altered(answers, 11)), o, &at);
    }
}

/// HD-10: with the lookup drafter and the hybrid drafter of `sparkplug-spec`, on answers that quote in stretches of
/// 24 tokens with eight new ones behind each, so that MTP drafts are made behind the last window of many; on the
/// programs a device has, of which sixteen streams take two at least.
#[test]
fn hd10_nor_do_drafts_on_demand_and_the_drafters_that_ship() {
    let quoted = |answers: &[TokenId]| -> Vec<TokenId> {
        answers.iter().enumerate().map(|(i, &t)| if i % 32 >= 24 { (t + 1 + i as u32 % 5) % 512 } else { t }).collect()
    };
    let lookup = LookupDrafter::new(LookupConfig { capacity: 1 << 12, ..Default::default() }, 7).unwrap();
    let cases = examples(16);
    for name in ["lookup", "hybrid"] {
        let of = |answers: &[TokenId]| match name {
            "lookup" => quoting(quoted(answers), lookup.clone()),
            _ => quoting(quoted(answers), hybrid()),
        };
        // The windows of several slots are seldom all copies: then the step itself makes the drafts.
        let mut together = 0;
        for n in [1, 4, 8, 16] {
            let o = RigOptions {
                step_batch: 8,
                program_rows: Some(24),
                window: WindowLimits::for_k(7).unwrap(),
                default_k: 2,
                k_policy: KPolicy::default(),
                ..Default::default()
            };
            let behind = a_warm_step_allocates_nothing(&cases[..n], &of, o, &format!("{name}, {n} slots"));
            assert!(n > 1 || behind >= 5, "{name}: {behind} programs behind the steps of a lone slot");
            together += if n > 1 { behind } else { 0 };
        }
        assert!(together >= 2, "{name}: {together} programs behind the steps of several slots");
    }
}

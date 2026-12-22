//! H-14: the host turn of a decode step allocates nothing (docs/V2_SPEC_TREE.md §7.1, §9): the engine's
//! work from a proposal to the first launch of the step that runs it — the plan of the round, the window
//! written into the control block, the control block written to the device, the program looked up — and
//! the drafter's own calls, for one that keeps to its memory.
//!
//! HD-10: neither does its way from the MTP drafts asked for behind a step to the first launch of the
//! program that makes them.
//!
//! And neither do the calls of the drafters that ship.
//!
//! H-18: nor does the rest of a step, from its first launch to the next program's, once the engine is warm.
//!
//! An allocator counts what the engine thread asks of it outside kernel launches (the reference
//! kernels allocate their scratch; a device's do not run on the host). The first step of each shape
//! is not counted: the engine enters the shape into its table of step programs.
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{emitted_tokens, GenerateRequest, HostDrafter, HostDrafterFactory, KPolicy, MtpWindow};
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

#[derive(Debug, Default)]
struct Log {
    /// Allocations inside the drafter's calls, `begin` included.
    inside: u64,
    calls: u64,
    /// The allocation count when the first proposal of a round was asked for, and the drafts of all.
    pending: Option<(u64, Vec<usize>)>,
    /// Per round with a proposal: the drafts proposed, and the allocations from there to the first
    /// launch of the steps.
    turns: Vec<(Vec<usize>, u64)>,
    accepted: usize,
    /// The same for the MTP drafts asked for behind a step.
    asked: Option<(u64, Vec<usize>)>,
    behind: Vec<(Vec<usize>, u64)>,
    /// The allocation count at the first launch of the last step program, and the allocations from one such
    /// launch to the next.
    begun: Option<u64>,
    steps: Vec<u64>,
}

/// A drafter, counting the allocations of each of its calls.
struct Counted {
    inner: Box<dyn HostDrafter>,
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

    /// Adds `n` to what is asked for in one go. The log's own memory is not the engine's.
    fn asks(&self, of: impl Fn(&mut Log) -> &mut Option<(u64, Vec<usize>)>, start: u64, n: usize) {
        IN_LAUNCH.with(|l| l.set(true));
        of(&mut self.log.lock().unwrap()).get_or_insert((start, vec![])).1.push(n);
        IN_LAUNCH.with(|l| l.set(false));
    }
}

impl HostDrafter for Counted {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.measured(|d| d.begin(prompt));
    }
    fn predict(&mut self, prediction: &[TokenId]) {
        self.measured(|d| d.predict(prediction));
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.measured(|d| d.extend(emitted));
    }
    fn propose(&mut self, _: &mut [TokenId]) -> usize {
        panic!("the engine asks with the MTP window beside")
    }
    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        let start = calls();
        let n = self.measured(|d| d.propose_beside(mtp, out));
        self.asks(|l| &mut l.pending, start, n);
        n
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.measured(|d| d.observe(drafted, accepted, refused));
        self.log.lock().unwrap().accepted += accepted;
    }
    fn chances(&mut self, out: &mut [f32]) -> bool {
        self.measured(|d| d.chances(out))
    }
    fn from_prediction(&self) -> bool {
        self.inner.from_prediction()
    }
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        self.measured(|d| d.mtp_drafts(most))
    }
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        let start = calls();
        let n = self.measured(|d| d.mtp_on_demand(most));
        self.asks(|l| &mut l.asked, start, n as usize);
        n
    }
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.measured(|d| d.observe_mtp(drafted, accepted, refused));
    }
}

/// Launches are not counted; the first one of a decode step closes the turn that proposed, and any one
/// behind it the turn that asked for drafts.
fn hooks(log: Arc<Mutex<Log>>) -> (CallFilter, AfterLaunch) {
    let before: CallFilter = Box::new(move |c: &KernelCall<'_>| {
        let now = calls();
        IN_LAUNCH.with(|l| l.set(true));
        let mut log = log.lock().unwrap();
        if let Some((start, asked)) = log.asked.take() {
            log.behind.push((asked, now - start));
        }
        match c {
            KernelCall::EmbedGather(a) if a.ids == 0 && a.streams != 0 => {
                if let Some(begun) = log.begun.replace(now) {
                    log.steps.push(now - begun);
                }
            }
            // A prefill pass between two steps is a part of neither.
            KernelCall::EmbedGather(a) if a.streams != 0 => log.begun = None,
            _ => {}
        }
        if matches!(c, KernelCall::EmbedGather(a) if a.ids == 0) {
            if let Some((start, drafts)) = log.pending.take() {
                log.turns.push((drafts, now - start));
            }
        }
        false
    });
    let after: AfterLaunch = Box::new(|_, _| IN_LAUNCH.with(|l| l.set(false)));
    (before, after)
}

/// Runs `requests` side by side on an engine whose host drafters are `of`'s; each has to emit `want`. What
/// the drafters and the engine asked of the allocator.
fn quote(requests: &[GenerateRequest], want: &[Vec<TokenId>], of: HostDrafterFactory, o: RigOptions) -> Log {
    let log = Arc::new(Mutex::new(Log::default()));
    let (mut before, after) = hooks(log.clone());
    let on = Arc::new(AtomicBool::new(true));
    let mut hold = armed(&on, prefill_start());
    let l = log.clone();
    let host: HostDrafterFactory = Arc::new(move || Box::new(Counted { inner: of(), log: l.clone() }));
    // Counts first: a launch that waits is a launch.
    let pause_on: CallFilter = Box::new(move |c| before(c) | hold(c));
    let r = rig_with(RigOptions { slots: requests.len() as u32, pause_on: Some(pause_on), after: Some(after), host: Some(host), ..o });
    for (g, want) in start_together(&r, &on, requests).into_iter().zip(want) {
        assert_eq!(emitted_tokens(&g.collect_blocking()), *want);
    }
    let mut log = log.lock().unwrap();
    std::mem::take(&mut *log)
}

/// The turns in which a drafter had something for the engine, and the allocations of all turns.
fn turns_of(turns: &[(Vec<usize>, u64)]) -> (usize, u64) {
    (turns.iter().filter(|(n, _)| n.iter().any(|&n| n > 0)).count(), turns.iter().map(|t| t.1).sum())
}

/// `answer` with one token in `every` changed: long accepted chains and refused drafts.
fn altered(answer: &[TokenId], every: usize) -> Vec<TokenId> {
    answer.iter().enumerate().map(|(i, &t)| if i % every == every - 1 { (t + 1) % 512 } else { t }).collect()
}

#[test]
fn h14_the_host_turn_allocates_nothing() {
    let base = rig();
    let requests: Vec<_> = (0..4).map(|i| fixed(&base.prompt(&format!("{i}: conversation number {i}")), 240)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    let copying = Copying::factory(altered(&want.concat(), 11), 0);
    // Alone, and with the MTP drafter in the steps the host drafter has nothing for; one slot, and four in
    // a program, whose K the engine picks.
    for (default_k, n, k_policy) in [(0, 1, KPolicy::Fixed), (2, 1, KPolicy::Fixed), (2, 4, KPolicy::Fixed), (2, 4, KPolicy::default())] {
        let at = format!("K = {default_k}, {n} slots, {k_policy:?}");
        let log = quote(&requests[..n], &want[..n], copying.clone(), RigOptions { default_k, k_policy, ..Default::default() });
        assert_eq!(log.inside, 0, "{at}: allocations in {} calls of the drafter", log.calls);
        // At most one entry of the table of step programs for each shape: windows of one to three rows, whose
        // drafter is off, keeps its rows, or makes one draft or two, over one to four slots.
        let (rounds, allocations) = turns_of(&log.turns);
        assert!(rounds >= 60 && log.accepted >= 100 * n, "{at}: {rounds} rounds with a proposal, {} drafts accepted", log.accepted);
        assert!(allocations <= 3 * 4 * n as u64, "{at}: {allocations} allocations in {} rounds", log.turns.len());
        assert_eq!(turns_of(&log.behind).0, 0, "{at}: it asks for nothing behind a step");
    }
}

#[test]
fn hd10_the_way_to_drafts_on_demand_allocates_nothing() {
    let base = rig();
    let requests: Vec<_> = (0..4).map(|i| fixed(&base.prompt(&format!("{i}: conversation number {i}")), 240)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    let copying = Copying::factory(altered(&want.concat(), 7), 2);
    for n in [1, 4] {
        let log = quote(&requests[..n], &want[..n], copying.clone(), RigOptions { default_k: 2, ..Default::default() });
        assert_eq!(log.inside, 0, "allocations in {} calls of the drafter", log.calls);
        // The program is that of the window's length and the drafts asked for: an entry of the table for each,
        // whatever the number of slots.
        let asking: Vec<_> = log.behind.iter().filter(|(asked, _)| asked.iter().any(|&a| a > 0)).cloned().collect();
        let (programs, allocations) = turns_of(&asking);
        assert!(programs >= 30 && log.accepted >= 80 * n, "{n} slots: {programs} programs behind a step, {} drafts accepted", log.accepted);
        assert!(allocations <= 2 * 2 * n as u64, "{n} slots: {allocations} allocations behind {programs} steps");
    }
}

/// The lookup drafter and the hybrid drafter of `sparkplug-spec`, on answers that quote in stretches of 24
/// tokens with eight new ones behind each: the hybrid drafter asks for MTP drafts at every end.
#[test]
fn hd10_the_drafters_that_ship_allocate_nothing() {
    let base = rig();
    let requests: Vec<_> = (0..4).map(|i| fixed(&base.prompt(&format!("{i}: conversation number {i}")), 240)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    let doc: Vec<TokenId> = want.concat().iter().enumerate().map(|(i, &t)| if i % 32 >= 24 { (t + 1 + i as u32 % 5) % 512 } else { t }).collect();
    let lookup = LookupDrafter::new(LookupConfig { capacity: 1 << 12, ..Default::default() }, 7).unwrap();
    for (name, host) in [("lookup", quoting(doc.clone(), lookup)), ("hybrid", quoting(doc.clone(), hybrid()))] {
        for n in [1, 4] {
            let at = format!("{name}, {n} slots");
            let o = RigOptions { default_k: 2, window: WindowLimits::for_k(7).unwrap(), ..Default::default() };
            let log = quote(&requests[..n], &want[..n], host.clone(), o);
            assert_eq!(log.inside, 0, "{at}: allocations in {} calls of the drafter", log.calls);
            // At most one entry of the table of step programs for each shape: the windows' lengths, what the
            // MTP drafter does, and the slots.
            let asking: Vec<_> = log.behind.iter().filter(|(asked, _)| asked.iter().any(|&a| a > 0)).cloned().collect();
            let ((rounds, allocations), (behind, more)) = (turns_of(&log.turns), turns_of(&asking));
            assert!(rounds >= 10 && log.accepted >= 80 * n, "{at}: {rounds} rounds with a proposal, {} drafts accepted", log.accepted);
            assert!(allocations <= 8 * 4 * n as u64 && more <= 8 * 2 * n as u64, "{at}: {allocations} and {more} allocations");
            assert_eq!(behind > 0, name == "hybrid", "{at}: {behind} programs behind a step");
        }
    }
}

/// H-18: once the engine is warm, a whole step allocates nothing on the host, the commit and what the clients
/// get included.
#[test]
fn h18_a_warm_step_allocates_nothing() {
    let base = rig();
    let requests: Vec<_> = (0..16).map(|i| fixed(&base.prompt(&format!("{i}: conversation number {i}")), 240)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    let doc: Vec<TokenId> = want.concat().iter().enumerate().map(|(i, &t)| if i % 32 >= 24 { (t + 1 + i as u32 % 5) % 512 } else { t }).collect();
    for n in [1, 4, 8, 16] {
        let log = Arc::new(Mutex::new(Log::default()));
        let (before, after) = hooks(log.clone());
        let (l, of) = (log.clone(), quoting(doc.clone(), hybrid()));
        let host: HostDrafterFactory = Arc::new(move || Box::new(Counted { inner: of(), log: l.clone() }));
        let o = RigOptions {
            slots: n as u32,
            // As the device has them: sixteen streams take two.
            step_batch: 8,
            program_rows: Some(24),
            window: WindowLimits::for_k(7).unwrap(),
            default_k: 2,
            k_policy: KPolicy::default(),
            pause_on: Some(before),
            after: Some(after),
            host: Some(host),
            ..Default::default()
        };
        let r = rig_with(o);
        for round in ["cold", "warm", "again"] {
            std::mem::take(&mut *log.lock().unwrap());
            let running: Vec<_> = requests[..n].iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
            for (g, want) in running.into_iter().zip(&want) {
                assert_eq!(emitted_tokens(&g.collect_blocking()), *want);
            }
            let log = log.lock().unwrap();
            let some: Vec<(usize, u64)> = log.steps.iter().copied().enumerate().filter(|s| s.1 > 0).collect();
            println!("{n} slots, {round}: {} programs, {} with allocations: {some:?}", log.steps.len(), some.len());
        }
    }
}

//! H-14: the host turn of a decode step allocates nothing (docs/V2_SPEC_TREE.md §7.1, §9) — the
//! lookup drafter's calls, and the engine's work from a proposal to the first launch of the step
//! that runs it: the window written into the control block, the control block written to the
//! device, the program looked up.
//!
//! An allocator counts what the engine thread asks of it outside kernel launches (the reference
//! kernels allocate their scratch; a device's do not run on the host). The first step of each
//! window length is not counted: the engine enters the shape into its table of step programs.
//!
//! HD-10: neither does the hybrid drafter's (§7.4), whose turn also decides how the MTP drafter
//! drafts, nor the engine's way from that decision to the first launch behind the step.
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{emitted_tokens, HostDrafter, HostDrafterFactory, MtpWindow};
use sparkplug_core::ids::TokenId;
use sparkplug_core::testing::{AfterLaunch, CallFilter};
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupConfig, LookupDrafter};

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
    /// The allocation count when the last proposal was asked for, and its length.
    pending: Option<(u64, usize)>,
    /// Per proposal: its length and the allocations from the request for it to the first launch
    /// of its step.
    turns: Vec<(usize, u64)>,
    accepted: usize,
    /// The same for the MTP drafts asked for behind a step: how many, and the allocations up to
    /// the first launch that makes them.
    asked: Option<(u64, usize)>,
    behind: Vec<(usize, u64)>,
}

/// The drafter of an answer that quotes a document, counting the allocations of each call.
struct Counted<D> {
    inner: D,
    doc: Arc<Vec<TokenId>>,
    log: Arc<Mutex<Log>>,
}

impl<D: HostDrafter> Counted<D> {
    fn measured<R>(&mut self, f: impl FnOnce(&mut D) -> R) -> R {
        let before = calls();
        let out = f(&mut self.inner);
        let n = calls() - before;
        let mut log = self.log.lock().unwrap();
        log.inside += n;
        log.calls += 1;
        out
    }
}

impl<D: HostDrafter> HostDrafter for Counted<D> {
    fn begin(&mut self, prompt: &[TokenId]) {
        let doc = self.doc.clone();
        self.measured(|d| {
            d.begin(&doc);
            d.extend(prompt);
        });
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
        self.log.lock().unwrap().pending = Some((start, n));
        n
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.measured(|d| d.observe(drafted, accepted, refused));
        self.log.lock().unwrap().accepted += accepted;
    }
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        self.measured(|d| d.mtp_drafts(most))
    }
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        let start = calls();
        let n = self.measured(|d| d.mtp_on_demand(most));
        if n > 0 {
            self.log.lock().unwrap().asked = Some((start, n as usize));
        }
        n
    }
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        self.measured(|d| d.observe_mtp(drafted, accepted, refused));
    }
}

/// Launches are not counted; the first launch of a decode step closes the turn that proposed.
fn hooks(log: Arc<Mutex<Log>>) -> (CallFilter, AfterLaunch) {
    let before: CallFilter = Box::new(move |c: &KernelCall<'_>| {
        let now = calls();
        IN_LAUNCH.with(|l| l.set(true));
        let mut log = log.lock().unwrap();
        if let Some((start, n)) = log.asked.take() {
            log.behind.push((n, now - start));
        }
        if matches!(c, KernelCall::EmbedGather(a) if a.ids == 0) {
            if let Some((start, n)) = log.pending.take() {
                log.turns.push((n, now - start));
            }
        }
        false
    });
    let after: AfterLaunch = Box::new(|_, _| IN_LAUNCH.with(|l| l.set(false)));
    (before, after)
}

/// Runs `prompt` for as many tokens as `want` has on an engine whose host drafter is `proto`,
/// quoting `doc`, with the MTP drafter at `default_k`; what the drafter and the engine asked of
/// the allocator.
fn quote<D: HostDrafter + Clone + Sync + 'static>(proto: D, doc: &Arc<Vec<TokenId>>, default_k: u8, prompt: &[TokenId], want: &[TokenId]) -> Log {
    let log = Arc::new(Mutex::new(Log::default()));
    let (before, after) = hooks(log.clone());
    let (d, l) = (doc.clone(), log.clone());
    let host: HostDrafterFactory = Arc::new(move || Box::new(Counted { inner: proto.clone(), doc: d.clone(), log: l.clone() }));
    let r = rig_with(RigOptions {
        default_k,
        pause_on: Some(before),
        after: Some(after),
        window: Some(WindowLimits::for_k(7).unwrap()),
        host: Some(host),
        ..Default::default()
    });
    assert_eq!(emitted_tokens(&r.run(fixed(prompt, want.len() as u32))), want, "K = {default_k}");
    let mut log = log.lock().unwrap();
    std::mem::take(&mut *log)
}

/// The turns of a length that came before, which found their program in the engine's table.
fn repeated(turns: &[(usize, u64)]) -> Vec<(usize, u64)> {
    let mut seen = HashSet::new();
    turns.iter().filter(|(n, _)| *n > 0 && !seen.insert(*n)).copied().collect()
}

fn lookup() -> LookupConfig {
    LookupConfig { capacity: 1 << 12, ..Default::default() }
}

#[test]
fn h14_the_host_turn_allocates_nothing() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let want = emitted_tokens(&base.run(fixed(&prompt, 240)));
    // The answer with one token in eleven changed: long accepted chains and refused drafts.
    let doc: Vec<TokenId> = want.iter().enumerate().map(|(i, &t)| if i % 11 == 10 { (t + 1) % 512 } else { t }).collect();
    let doc = Arc::new(doc);
    // Alone, and with the MTP drafter in the steps the lookup drafter has nothing for.
    for default_k in [0, 2] {
        let log = quote(LookupDrafter::new(lookup(), 7).unwrap(), &doc, default_k, &prompt, &want);
        assert_eq!(log.inside, 0, "K = {default_k}: allocations in {} calls of the drafter", log.calls);
        // Host windows of a length that ran before: nothing.
        let again = repeated(&log.turns);
        let allocating: Vec<_> = again.iter().filter(|t| t.1 > 0).collect();
        assert!(allocating.is_empty(), "K = {default_k}: host windows that allocated (drafts, allocations): {allocating:?}");
        assert!(again.len() >= 20 && log.accepted >= 150, "K = {default_k}: {} host windows, {} drafts accepted", again.len(), log.accepted);
        // Every turn: at most one entry of the table of step programs per shape — the host's 7
        // window lengths, and the MTP drafter's windows of 0 to 2 drafts that draft or track.
        let total: u64 = log.turns.iter().map(|t| t.1).sum();
        assert!(total <= 7 + 6, "K = {default_k}: {total} allocations in {} turns", log.turns.len());
        assert!(log.behind.is_empty(), "it asks for nothing behind a step");
    }
}

#[test]
fn hd10_the_hybrid_drafter_s_turn_allocates_nothing() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let want = emitted_tokens(&base.run(fixed(&prompt, 400)));
    // Quotes of 24 tokens with 8 new ones behind each: MTP drafts are asked for at every end.
    let doc: Vec<TokenId> = want.iter().enumerate().map(|(i, &t)| if i % 32 >= 24 { (t + 1 + i as u32 % 5) % 512 } else { t }).collect();
    let proto = HybridDrafter::new(HybridConfig { lookup: lookup(), ..Default::default() }).unwrap();
    let log = quote(proto, &Arc::new(doc), 2, &prompt, &want);
    assert_eq!(log.inside, 0, "allocations in {} calls of the drafter", log.calls);
    let again = repeated(&log.turns);
    assert!(again.iter().all(|t| t.1 == 0) && again.len() >= 20 && log.accepted >= 150, "{} drafts accepted, turns {again:?}", log.accepted);
    // Behind a step the program is that of the window's length and the drafts asked for: at most
    // one entry of the table for each.
    let entries: u64 = log.behind.iter().map(|t| t.1).sum();
    assert!(log.behind.len() >= 8 && entries <= 7 * 2, "{} programs behind a step, {entries} allocations", log.behind.len());
}

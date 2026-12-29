//! Engines whose slots share a pool of KV pages (ADR-017, stage 2): who waits for pages, who begins, and who ends when
//! there are none.
use std::sync::atomic::AtomicU32;

use super::*;
use crate::state::KvPoolConfig;

mod residents;

const PAGE: u32 = KvPoolConfig::PAGE as u32;
const LONG: u32 = 16 * PAGE;

/// An engine with `slots` slots and a pool of `pages` pages, whose requests get one page beyond their prompt at a time.
/// It stops at its gate in front of every program that samples.
pub(super) fn paged(pages: u32, slots: u32) -> (Gate, GatedEngine) {
    paged_with_retry(pages, slots, false)
}

fn paged_with_retry(pages: u32, slots: u32, retry_shared_pages: bool) -> (Gate, GatedEngine) {
    let mut backend = InterposedBackend::new(SharedBackend::new()).pause_on(Box::new(|c| c.family() == "K14"));
    let gate = backend.gate.clone();
    let arch = Arc::new(Counting::new(LONG));
    let cfg = PoolConfig { slots, capacity_tokens: LONG as Position, checkpoint_budget: 0, turn_keep: 0 };
    let kv = KvPoolConfig { quantum: 1, ..KvPoolConfig::of((pages * PAGE) as u64) };
    let pool = Box::new(HostStatePool::shared(arch.state_geometry(), cfg, kv, &mut backend).unwrap());
    let cfg = EngineConfig { max_context: LONG, max_concurrency: slots, max_prefill_rows: 512, retry_shared_pages, ..config() };
    let e = Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool }).unwrap();
    (gate.clone(), GatedEngine::new(&gate, e))
}

/// `n` tokens that no other `id` begins with.
fn text(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| if i == 0 { id } else { (id * 7 + i) % 60 }).collect()
}

/// A request for `n` tokens behind `prompt`, whatever they are.
fn ask(prompt: Vec<TokenId>, n: u32) -> GenerateRequest {
    GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, n) }
}

/// What the model says behind `prompt`.
fn counted(prompt: &[TokenId], n: usize) -> Vec<TokenId> {
    (1..=n as u32).map(|i| (prompt[prompt.len() - 1] + i) % V).collect()
}

/// Waits until the engine says so.
fn until(e: &Engine, what: &str, so: impl Fn(&EngineStats) -> bool) {
    let waited = Instant::now();
    while !so(&e.stats()) {
        assert!(waited.elapsed() < Duration::from_secs(20), "{what}: {:?}", e.stats());
        std::thread::yield_now();
    }
}

/// Nobody runs: no page is promised, and every one in use belongs to a conversation that waits to go on.
fn settled(e: &Engine) {
    assert_eq!(at_rest(e), Health::Ready);
    let p = e.stats().kv_pages;
    assert_eq!((p.reserved, p.idle), (0, p.total - p.free), "{p:?}");
}

/// Five pages. The first request has three of them, the second needs three, and the third would be content with the
/// two that are left. It waits all the same, for it came after the second.
#[test]
fn a_request_without_pages_waits_and_keeps_its_turn() {
    let (gate, e) = paged(5, 4);
    let prompts = [text(1, 300), text(2, 300), text(3, 10)];
    let runs = e.submit(ask(prompts[0].clone(), 40)).unwrap();
    gate.wait_paused();
    let waits = [e.submit(ask(prompts[1].clone(), 3)).unwrap(), e.submit(ask(prompts[2].clone(), 3)).unwrap()];
    gate.release();
    until(&e, "the second request finds no pages", |s| s.waited_for_pages == 1);
    until(&e, "both wait for a slot", |s| (s.active, s.queued) == (1, 2));
    for _ in 0..5 {
        gate.wait_paused();
        gate.release();
    }
    let states = |g: &Generation| e.request_log(g.id);
    assert_eq!(states(&waits[0]), [RequestState::Queued, RequestState::Admitted, RequestState::Restoring], "it has asked, more than once by now");
    assert_eq!(states(&waits[1]), [RequestState::Queued, RequestState::Admitted], "nobody passes it");
    let ids = [waits[0].id, waits[1].id];
    gate.open();
    assert_eq!(emitted_tokens(&runs.collect_blocking()), counted(&prompts[0], 40));
    for (g, prompt) in waits.into_iter().zip(&prompts[1..]) {
        let ev = g.collect_blocking();
        assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), (counted(prompt, 3), Some(FinishReason::Length)));
    }
    let log = locked(&e.shared.log).all();
    let began = ids.map(|id| log.iter().position(|t| *t == (id, RequestState::Prefilling)).unwrap());
    assert!(began[0] < began[1], "{log:?}");
    let s = e.stats();
    assert_eq!((s.waited_for_pages, s.ended_for_pages, s.failed, s.out_of_memory), (1, 0, 0, 0));
    assert!(s.kv_pages.evicted > 0, "the first conversation went for the second: {:?}", s.kv_pages);
    settled(&e);
}

/// For whoever looks at the engine, a request that waits for pages is in the queue: it counts there, and its wait is not
/// one for its prompt.
#[test]
fn the_wait_for_pages_is_a_wait_in_the_queue() {
    const PAUSE: Duration = Duration::from_millis(200);
    let (gate, e) = paged(5, 4);
    let runs = e.submit(ask(text(1, 300), 40)).unwrap();
    gate.wait_paused();
    let waits = [e.submit(ask(text(2, 300), 3)).unwrap(), e.submit(ask(text(3, 10), 3)).unwrap(), e.submit(ask(text(4, 10), 3)).unwrap()];
    gate.release();
    until(&e, "the second request finds no pages", |s| s.waited_for_pages == 1);
    gate.wait_paused();
    let counts = |s: EngineStats| (s.active, s.queued);
    assert_eq!(counts(e.stats()), (1, 3));
    std::thread::sleep(PAUSE);
    assert_eq!(waits.each_ref().map(|g| e.is_queued(g.id)), [true; 3]);
    // One leaves without ever having had a slot.
    let [second, third, leaves] = waits;
    leaves.cancel();
    gate.release();
    let left = timings(&leaves.collect_blocking());
    gate.wait_paused();
    assert_eq!(counts(e.stats()), (1, 2));
    let ids = [&runs, &second, &third].map(|g| g.id.0);
    gate.open();
    runs.collect_blocking();
    for t in [timings(&second.collect_blocking()), timings(&third.collect_blocking()), left] {
        assert!(t.queue_wait >= PAUSE, "{t:?}");
    }
    let mut spans = vec![];
    e.telemetry().ring.read_from(&mut 0, &mut spans);
    let queued = ids
        .map(|id| spans.iter().filter(|s| s.request == id && s.kind == SpanKind::QueueWait).map(|s| s.dur_us >= PAUSE.as_micros() as u64).collect::<Vec<_>>());
    assert_eq!(queued, [vec![false], vec![true], vec![true]], "one span each");
    settled(&e);
    assert_eq!(counts(e.stats()), (0, 0));
}

/// A client that leaves takes its turn with it.
#[test]
fn a_request_that_is_cancelled_while_it_waits_lets_the_next_one_begin() {
    let (gate, e) = paged(5, 4);
    let runs = e.submit(ask(text(1, 300), 400)).unwrap();
    gate.wait_paused();
    let waits = e.submit(ask(text(2, 700), 3)).unwrap();
    let next = e.submit(ask(text(3, 10), 3)).unwrap();
    gate.release();
    until(&e, "no pages for it", |s| s.waited_for_pages == 1);
    waits.cancel();
    gate.open();
    assert_eq!(finish_reason(&waits.collect_blocking()), Some(FinishReason::Cancelled));
    assert_eq!(emitted_tokens(&next.collect_blocking()), counted(&text(3, 10), 3));
    runs.cancel();
    runs.collect_blocking();
    settled(&e);
}

/// Two answers without an end share four pages. One of them gets the last page, and the other ends there, with all it
/// has said and as an answer that reached the end of the context does. The one that goes on has the pool to itself.
#[test]
fn an_answer_ends_where_the_pool_does() {
    let (gate, e) = paged(4, 2);
    assert_eq!(e.info().max_context, 4 * PAGE, "no conversation is longer than the pool");
    let prompts = [text(1, 10), text(2, 10)];
    let runs = prompts.clone().map(|p| e.submit(ask(p, LONG)).unwrap());
    gate.open();
    let mut said = vec![];
    for (g, prompt) in runs.into_iter().zip(&prompts) {
        let ev = g.collect_blocking();
        let tokens = emitted_tokens(&ev);
        assert_eq!((finish_reason(&ev), &tokens), (Some(FinishReason::Length), &counted(prompt, tokens.len())));
        said.push(tokens.len() as u32 + 10);
    }
    said.sort_unstable();
    assert!(said[0] > PAGE && said[0] <= 3 * PAGE, "{said:?}");
    assert_eq!(said[1], 4 * PAGE + 1, "and the token that has no row any more: {said:?}");
    let s = e.stats();
    assert_eq!((s.ended_for_pages, s.completed, s.failed), (1, 2, 0));
    settled(&e);
}

/// Each of two answers has the pages for all it may say, and says it, though there is none for a window behind its last rows.
#[test]
fn an_answer_goes_on_to_the_last_row_it_has_a_page_for() {
    let (gate, e) = paged(4, 2);
    let prompts = [text(1, 10), text(2, 10)];
    // The last token has no row.
    let all = 2 * PAGE - 10 + 1;
    let first = e.submit(ask(prompts[0].clone(), all)).unwrap();
    gate.wait_paused();
    let second = e.submit(ask(prompts[1].clone(), all)).unwrap();
    gate.open();
    for (g, prompt) in [first, second].into_iter().zip(&prompts) {
        assert_eq!(emitted_tokens(&g.collect_blocking()), counted(prompt, all as usize));
    }
    assert_eq!(e.stats().ended_for_pages, 0);
    settled(&e);
}

/// The CLI's full 16-page quantum. Each prompt needs one more page for itself. With 33 pages the
/// second request waits. With 34 both start, and neither can write row 4352 until one gives up its
/// pages. The first sample uses row 253, so both can still finish a budget of exactly 4099.
#[test]
fn the_initial_4096_positions_do_not_bound_the_answer() {
    for (pages, budget, waits, short) in [(33, 4100, 1, 0), (34, 4099, 0, 0), (34, 4100, 0, 1)] {
        let mut backend = InterposedBackend::new(SharedBackend::new()).pause_on(Box::new(|c| c.family() == "K14"));
        let gate = backend.gate.clone();
        let arch = Arc::new(Counting::new(8192));
        let cfg = PoolConfig { slots: 2, capacity_tokens: 8192, checkpoint_budget: 0, turn_keep: 0 };
        let kv = KvPoolConfig::of(pages * KvPoolConfig::PAGE);
        let pool = Box::new(HostStatePool::shared(arch.state_geometry(), cfg, kv, &mut backend).unwrap());
        let cfg = EngineConfig { max_context: 8192, max_concurrency: 2, max_prefill_rows: 512, ..config() };
        let e = Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool }).unwrap();
        let e = GatedEngine::new(&gate, e);
        let first = e.submit(bypass(1, 254, budget)).unwrap();
        gate.wait_paused();
        let second = e.submit(bypass(2, 254, budget)).unwrap();
        gate.open();
        // Drain both event queues as they run. Neither answer fits in one queue.
        let both = std::thread::scope(|s| [first, second].map(|g| s.spawn(move || g.collect_blocking())).map(|t| t.join().unwrap()));
        settled(&e);
        let stats = e.stats();
        assert_eq!((stats.waited_for_pages, stats.ended_for_pages, stats.completed, stats.failed), (waits, short, 2, 0));
        let mut lengths = vec![];
        for (events, id) in both.iter().zip([1, 2]) {
            assert_eq!(finish_reason(events), Some(FinishReason::Length));
            let ids = emitted_tokens(events);
            assert_eq!(ids, counted(&text(id, 254), ids.len()));
            lengths.push(ids.len() as u32);
        }
        lengths.sort_unstable();
        assert_eq!(lengths, [budget - short as u32, budget]);
    }
}

/// Only the first sample after the reader stops goes to the gate. The host can look two drafts ahead,
/// so a step at position p asks for rows through p + 7 (exclusive).
fn stalled_with(kv_grow_ready_only: bool, on_ensure: impl Fn(u32, Position) + Send + Sync + 'static) -> (Gate, GatedEngine, Generation, Arc<AtomicU32>) {
    let rows = Arc::new(AtomicU32::new(0));
    let seen = rows.clone();
    let mut samples = 0;
    let mut backend = InterposedBackend::new(SharedBackend::new()).pause_on(Box::new(move |c| {
        let KernelCall::SampleVerify(args) = c else { return false };
        samples += 1;
        seen.store(args.rows, Ordering::Relaxed);
        samples == 4_094
    }));
    let gate = backend.gate.clone();
    let arch = Arc::new(Counting::new(16_384));
    let cfg = PoolConfig { slots: 4, capacity_tokens: 16_384, checkpoint_budget: 0, turn_keep: 0 };
    let kv = KvPoolConfig::of(84 * PAGE as u64);
    let mut pool = crate::testing::SharedPool::new(HostStatePool::shared(arch.state_geometry(), cfg, kv, &mut backend).unwrap());
    pool.on_ensure = Some(Arc::new(on_ensure));
    let cfg = EngineConfig {
        max_context: 16_384,
        max_concurrency: 4,
        kv_grow_ready_only,
        max_prefill_rows: 512,
        interleaved_prefill_rows: 512,
        host_drafts: HostDraftConfig { max_k: 2 },
        ..config()
    };
    let e = Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool: Box::new(pool) }).unwrap();
    let e = GatedEngine::new(&gate, e);
    assert_eq!(e.info().max_host_k, 2);
    let first = e.submit(bypass(1, 254, 9_000)).unwrap();
    until(&e, "the reader fills its stream", |_| first.events.len() == 4_094);
    (gate, e, first, rows)
}

fn stalled(on_ensure: impl Fn(u32, Position) + Send + Sync + 'static) -> (Gate, GatedEngine, Generation, Arc<AtomicU32>) {
    stalled_with(true, on_ensure)
}

fn bypass(id: u32, len: usize, n: u32) -> GenerateRequest {
    GenerateRequest { k: Some(0), cache: crate::state::CachePolicy::Bypass, ..ask(text(id, len), n) }
}

#[test]
fn by_default_a_paused_reader_still_renews_its_quantum() {
    let calls = Arc::new(AtomicU32::new(0));
    let seen = calls.clone();
    let (gate, e, first, _) = stalled_with(EngineConfig::default().kv_grow_ready_only, move |slot, _| {
        if slot == 0 {
            seen.fetch_add(1, Ordering::Relaxed);
        }
    });
    assert!(!e.config().kv_grow_ready_only);
    let second = e.submit(bypass(2, 254, 4_560)).unwrap();
    gate.wait_paused();
    let other = [second, e.submit(bypass(3, 1, 4_224)).unwrap(), e.submit(bypass(4, 1, 4_224)).unwrap()];
    gate.open();
    let answers = std::thread::scope(|s| other.map(|g| s.spawn(move || g.collect_blocking())).map(|t| t.join().unwrap()));
    assert!(calls.load(Ordering::Relaxed) > 4_094);
    let p = e.stats().kv_pages;
    assert_eq!((p.total - p.free - p.idle, p.reserved), (18, 15));
    assert_eq!(finish_reason(&answers[0]), Some(FinishReason::Length));
    assert_eq!(emitted_tokens(&answers[0]), counted(&text(2, 254), 4_099));
    for (ev, (id, n)) in answers[1..].iter().zip([(3, 4_224), (4, 4_224)]) {
        assert_eq!(finish_reason(ev), Some(FinishReason::Length));
        assert_eq!(emitted_tokens(ev), counted(&text(id, 1), n));
    }
    assert_eq!(e.stats().ended_for_pages, 1);
    let first = first.collect_blocking();
    settled(&e);
    assert_eq!(finish_reason(&first), Some(FinishReason::Length));
    assert_eq!(emitted_tokens(&first), counted(&text(1, 254), 9_000));
}

#[test]
fn a_paused_reader_leaves_the_last_pages_for_the_one_that_reads() {
    let calls = Arc::new(AtomicU32::new(0));
    let seen = calls.clone();
    let (gate, e, first, _) = stalled(move |slot, _| {
        if slot == 0 {
            seen.fetch_add(1, Ordering::Relaxed);
        }
    });
    let second = e.submit(bypass(2, 254, 4_560)).unwrap();
    gate.wait_paused();
    let other = [second, e.submit(bypass(3, 1, 4_224)).unwrap(), e.submit(bypass(4, 1, 4_224)).unwrap()];
    gate.open();
    let answers = std::thread::scope(|s| other.map(|g| s.spawn(move || g.collect_blocking())).map(|t| t.join().unwrap()));
    // A prefill and 4,093 steps. The other requests have ended, so only this one has pages that are not idle.
    assert_eq!((calls.load(Ordering::Relaxed), first.events.len()), (4_094, 4_094));
    let p = e.stats().kv_pages;
    assert_eq!(p.total - p.free - p.idle + p.reserved, 17);
    let first = first.collect_blocking();
    settled(&e);
    let expected = [(1, 254, 9_000), (2, 254, 4_560), (3, 1, 4_224), (4, 1, 4_224)];
    for (ev, (id, len, n)) in std::iter::once(&first).chain(&answers).zip(expected) {
        assert_eq!(finish_reason(ev), Some(FinishReason::Length));
        assert_eq!(emitted_tokens(ev), counted(&text(id, len), n));
    }
    assert_eq!(e.stats().ended_for_pages, 0);
}

/// Read an event during the other request's growth. This round has no pages for the reader's next step.
#[test]
fn a_reader_that_resumes_during_growth_waits_until_its_own_slot_can_grow() {
    let reader = Arc::new(Mutex::new(None::<Generation>));
    let during = reader.clone();
    let (gate, e, first, rows) = stalled(move |slot, _| {
        if slot == 1 {
            let mut first = during.lock().unwrap();
            assert!(matches!(first.as_mut().unwrap().events.try_recv(), Ok(Event::Started { .. })));
        }
    });
    *reader.lock().unwrap() = Some(first);
    let other = e.submit(bypass(2, 1, 1)).unwrap();
    gate.wait_paused();
    assert_eq!(rows.load(Ordering::Relaxed), 1);
    gate.open();
    assert_eq!(emitted_tokens(&other.collect_blocking()), counted(&[2], 1));
    let first = reader.lock().unwrap().take().unwrap();
    assert_eq!(emitted_tokens(&first.collect_blocking()), counted(&text(1, 254), 9_000));
    settled(&e);
}

#[test]
fn a_paused_reader_can_still_cancel_or_disconnect() {
    for cancel in [false, true] {
        let (_gate, e, first, _) = stalled(|_, _| {});
        if cancel {
            first.cancel();
            until(&e, "the paused request is cancelled", |s| s.cancelled == 1);
            assert_eq!(finish_reason(&first.collect_blocking()), Some(FinishReason::Cancelled));
        } else {
            drop(first);
            until(&e, "the paused reader is gone", |s| s.cancelled == 1);
        }
        settled(&e);
    }
}

/// What the pool could not hold if it were empty is refused at once, as what is longer than the context is.
#[test]
fn a_prompt_longer_than_the_pool_is_refused() {
    let (gate, e) = paged(2, 2);
    gate.open();
    let refused = e.submit(ask(text(1, 2 * PAGE as usize), 1)).map(|_| ());
    assert_eq!(refused, Err(Rejected::TooLong { prompt: 2 * PAGE as usize, max_context: 2 * PAGE }));
    // The longest that fits says as much as in a slot of that length. (The last token has no row.)
    let prompt = text(1, 2 * PAGE as usize - 1);
    let ends = |e: &Engine| {
        let ev = e.submit(ask(prompt.clone(), 9)).unwrap().collect_blocking();
        (emitted_tokens(&ev), finish_reason(&ev))
    };
    let mut backend = SharedBackend::new();
    let arch = Arc::new(Counting::new(2 * PAGE));
    let cfg = PoolConfig { slots: 1, capacity_tokens: 2 * PAGE as Position, checkpoint_budget: 0, turn_keep: 0 };
    let pool = Box::new(HostStatePool::new(arch.state_geometry(), cfg, &mut backend).unwrap());
    let cfg = EngineConfig { max_context: 2 * PAGE, ..config() };
    let flat = Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool }).unwrap();
    assert_eq!(ends(&e), ends(&flat));
    assert_eq!(ends(&e), (counted(&prompt, 2), Some(FinishReason::Length)));
    settled(&e);
}

/// No large model or full KV rows needed. Exercise real request validation, pass boundaries, page
/// growth and the last decode step on the same positions a long conversation reaches.
#[test]
fn the_native_window_needs_pages_and_reserves_the_last_token() {
    const N: u32 = 1_048_576;
    let open = |max_context: u32, positions: u64| {
        let mut backend = SharedBackend::new();
        let arch = Arc::new(Counting::new(N));
        let cfg = PoolConfig { slots: 1, capacity_tokens: N as Position, checkpoint_budget: 0, turn_keep: 0 };
        let pool = match positions {
            0 => HostStatePool::new(arch.state_geometry(), cfg, &mut backend),
            n => HostStatePool::shared(arch.state_geometry(), cfg, KvPoolConfig::of(n), &mut backend),
        };
        let cfg = EngineConfig { max_context, max_prefill_rows: 8192, ..config() };
        Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool: Box::new(pool.unwrap()) })
    };
    for (limit, positions) in [(524_352, 0), (N, 0), (524_289, N as u64), (N + 64, N as u64)] {
        assert!(matches!(open(limit, positions), Err(EngineError::Config(_))), "{limit}, {positions}");
    }
    for (limit, positions, effective) in [(524_288, 0, 524_288), (524_352, N as u64, 524_352), (N, 524_289, 524_544)] {
        assert_eq!(open(limit, positions).unwrap().info().max_context, effective);
    }
    let engine = open(N, N as u64).unwrap();
    assert_eq!(engine.info().max_context, N);
    for len in [600_000, N as usize - 1] {
        let prompt = text(1, len);
        let expected = counted(&prompt, 1);
        let events = engine.submit(ask(prompt, 1)).unwrap().collect_blocking();
        assert_eq!((emitted_tokens(&events), finish_reason(&events)), (expected, Some(FinishReason::Length)));
    }
    let refused = engine.submit(ask(text(1, N as usize), 1)).map(|_| ());
    assert_eq!(refused, Err(Rejected::TooLong { prompt: N as usize, max_context: N }));
    settled(&engine);
}

struct Flat(Counting);

impl ModelArch for Flat {
    fn id(&self) -> ArchId {
        self.0.id()
    }
    fn spec(&self) -> &ArchSpec {
        self.0.spec()
    }
    fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq> {
        self.0.required_tensors(recipe)
    }
    fn state_geometry(&self) -> StateGeometry {
        self.0.state_geometry()
    }
    fn scratch_plan(&self, l: &Limits) -> ScratchPlan {
        self.0.scratch_plan(l)
    }
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        self.0.bind(weights, scratch, recipe)
    }
}

/// Kernels that take a position for a row would read another conversation's.
#[test]
fn a_program_that_reads_no_page_tables_gets_no_shared_pool() {
    let open = |arch: Arc<dyn ModelArch>| {
        let mut backend = SharedBackend::new();
        let cfg = PoolConfig { slots: 1, capacity_tokens: LONG as Position, checkpoint_budget: 0, turn_keep: 0 };
        let pool = Box::new(HostStatePool::shared(arch.state_geometry(), cfg, KvPoolConfig::of(LONG as u64), &mut backend).unwrap());
        let cfg = EngineConfig { max_context: LONG, ..config() };
        Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool }).map(|_| ())
    };
    assert_eq!(open(Arc::new(Counting::new(LONG))), Ok(()));
    let refused = open(Arc::new(Flat(Counting::new(LONG))));
    assert!(matches!(&refused, Err(EngineError::Config(why)) if why.contains("page table")), "{refused:?}");
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as u32
    }
}

/// Many clients, a pool that is far too small for all of them, prompts that begin alike, answers of any length, and
/// clients that leave. Everybody hears an end, every answer is the model's, and no page is lost.
#[test]
fn whoever_asks_a_small_pool_for_much_gets_an_answer() {
    for (seed, pages, slots) in [(1, 6, 4), (2, 9, 8), (3, 3, 2), (4, 16, 16)] {
        let (gate, e) = paged(pages, slots);
        gate.open();
        let e = &e;
        let run = |client: u32| {
            let mut r = Rng((seed * 100 + client) as u64);
            let mut said = text(1 + client % 3, 40);
            for _ in 0..12 {
                // On with the conversation, or another one.
                if r.below(3) == 0 || said.len() as u32 > pages * PAGE / 2 {
                    said = text(1 + r.below(5), 1 + r.below(pages * PAGE / 2) as usize);
                }
                let n = 1 + r.below(300);
                let g = loop {
                    match e.submit(ask(said.clone(), n)) {
                        Ok(g) => break g,
                        Err(Rejected::QueueFull) => std::thread::yield_now(),
                        Err(other) => panic!("{other:?}"),
                    }
                };
                if r.below(6) == 0 {
                    g.cancel();
                }
                let ev = g.collect_blocking();
                let tokens = emitted_tokens(&ev);
                assert_eq!(tokens, counted(&said, tokens.len()), "seed {seed}, client {client}");
                assert!(finish_reason(&ev).is_some(), "{:?}", ev.last());
                said.extend(tokens);
            }
        };
        std::thread::scope(|s| (0..2 * slots).for_each(|client| drop(s.spawn(move || run(client)))));
        let s = e.stats();
        assert_eq!((s.failed, s.out_of_memory, s.completed + s.cancelled), (0, 0, 24 * slots as u64), "{s:?}");
        assert!(s.waited_for_pages > 0 && s.kv_pages.evicted > 0, "seed {seed}: {s:?}");
        settled(e);
    }
}

/// Both extensions queue before warmup releases its slot. Each needs two prompt pages
/// and one page beyond. The first extension fills a shared page, so five pages suffice
/// for both leases. A longer answer could still compete for growth and must wait.
#[test]
fn a_new_shared_page_can_wake_the_queue_head() {
    for (pages, retry, budgets, join) in
        [(5, false, [8, 8], false), (5, true, [8, 8], true), (4, true, [8, 8], false), (5, true, [513, 8], false), (5, true, [8, 513], false)]
    {
        let (gate, e) = paged_with_retry(pages, 2, retry);
        let prompt = text(8, 257);
        let first = e.submit(ask(prompt[..193].to_vec(), 1)).unwrap();
        gate.wait_paused();
        let [a, b] = budgets.map(|n| e.submit(ask(prompt.clone(), n)).unwrap());
        gate.release();
        first.collect_blocking();
        gate.wait_paused();
        assert_eq!(e.is_queued(b.id), !join, "{pages} pages, retry {retry}, budgets {budgets:?}");
        gate.open();
        for (g, n) in [a, b].into_iter().zip(budgets) {
            let ev = g.collect_blocking();
            assert_eq!(emitted_tokens(&ev), counted(&prompt, n as usize));
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
        }
        let s = e.stats();
        assert_eq!((s.waited_for_pages, s.ended_for_pages, s.failed), (1, 0, 0));
        settled(&e);
    }
}

/// The new page saves the head one page, but it still needs three and only
/// two are free. The shorter request must wait until the head cancels.
#[test]
fn a_failed_page_retry_keeps_the_queue_in_order() {
    let (gate, e) = paged_with_retry(5, 3, true);
    let prompt = text(8, 513);
    let first = e.submit(ask(prompt[..193].to_vec(), 1)).unwrap();
    gate.wait_paused();
    let reader = e.submit(ask(prompt[..257].to_vec(), 8)).unwrap();
    let head = e.submit(ask(prompt, 8)).unwrap();
    let next = e.submit(ask(text(2, 10), 3)).unwrap();
    gate.release();
    first.collect_blocking();
    gate.wait_paused();
    assert!(e.is_queued(head.id) && e.is_queued(next.id));
    head.cancel();
    gate.release();
    gate.wait_paused();
    assert!(!e.is_queued(next.id));
    gate.open();
    assert_eq!(finish_reason(&head.collect_blocking()), Some(FinishReason::Cancelled));
    assert_eq!(emitted_tokens(&reader.collect_blocking()), counted(&text(8, 257), 8));
    assert_eq!(emitted_tokens(&next.collect_blocking()), counted(&text(2, 10), 3));
    assert_eq!(e.stats().waited_for_pages, 1);
    settled(&e);
}

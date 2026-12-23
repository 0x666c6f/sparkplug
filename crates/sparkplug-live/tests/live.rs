//! The crate as a server uses it: an engine, its page of `/metrics`, and nothing that is not public.
//!
//! The engine is the small model on the reference backend. Where a test needs a certain load, it writes the spans of that load itself,
//! as the engine's thread would. They may lie ahead: what is known goes as far as the last of them.
use std::sync::mpsc::channel;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use serde_json::Value;
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::{DraftSource, Mode, SpanKind, StepShapeWord};
use sparkplug_core::weights::WeightStore;
use sparkplug_core::{HostStatePool, Limits, ModelArch, PoolConfig, RecipeId, TokenId};
use sparkplug_format::MemStore;
use sparkplug_live::schema::{EngineFacts, Frame, Phase, Request, RequestDetail, Snapshot, Weights};
use sparkplug_live::{Live, LiveConfig, MemoryPlan, Sources};

const SLOTS: u32 = 4;
const CONTEXT: u32 = 1024;
const ROWS: u32 = 64;
const PATIENCE: Duration = Duration::from_secs(20);

fn store() -> Arc<MemStore> {
    static ARTIFACT: OnceLock<Vec<u8>> = OnceLock::new();
    let artifact = ARTIFACT.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = sparkplug_format::fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
        std::fs::read(report.output).unwrap()
    });
    Arc::new(MemStore::from_bytes(artifact).unwrap())
}

fn arch() -> Arc<dyn ModelArch> {
    sparkplug_models::arch_from_store(store().as_ref(), &RouterConfig::default()).unwrap()
}

fn engine() -> Arc<Engine> {
    let head = HeadConfig { screen: false, ..Default::default() };
    let cfg = EngineConfig { max_context: CONTEXT, max_concurrency: SLOTS, max_prefill_rows: ROWS, default_k: 2, head, ..Default::default() };
    let (arch, mut backend) = (arch(), ReferenceBackend::new());
    let pool = PoolConfig { slots: SLOTS, capacity_tokens: CONTEXT.into(), checkpoint_budget: 8 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    Arc::new(Engine::open(cfg, EngineParts { arch, weights: store(), backend: Box::new(backend), pool: Box::new(pool) }).unwrap())
}

fn sources(engine: &Arc<Engine>) -> Sources {
    let (store, arch) = (store(), arch());
    let (geometry, spec) = (arch.state_geometry(), arch.spec().clone());
    let max_step_rows = 1 + spec.max_k as u32;
    let limits = Limits { max_prefill_rows: ROWS, max_step_rows, max_step_entries: SLOTS, max_program_rows: SLOTS * max_step_rows, max_context: CONTEXT };
    let telemetry = engine.telemetry().clone();
    Sources {
        engine: engine.clone(),
        exposition: Box::new(move |out| telemetry.render_prometheus(out)),
        facts: EngineFacts::of(engine.info(), engine.config(), &geometry, SLOTS, store.tensors(), spec.n_blocks, 2),
        weights: Weights::of(store.tensors(), spec.n_blocks, store.total_bytes()),
        plan: MemoryPlan::new(arch, store.total_bytes(), false, SLOTS, 8 << 20, limits),
    }
}

fn quick() -> LiveConfig {
    LiveConfig { frame_every: Duration::from_millis(20), idle_every: Duration::from_millis(50), ..Default::default() }
}

fn until<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let t = Instant::now();
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(t.elapsed() < PATIENCE, "{what}");
        std::thread::sleep(Duration::from_millis(3));
    }
}

fn frame(live: &Live) -> Frame {
    serde_json::from_str::<Snapshot>(&live.snapshot()).unwrap().frame
}

/// Writes the spans of one request.
struct Written<'a> {
    engine: &'a Engine,
    request: u64,
    slot: u32,
}

impl Written<'_> {
    fn span(&self, kind: SpanKind, start: Instant, dur: Duration, args: [u64; 4]) {
        self.engine.telemetry().span(kind, Mode::Speculative, self.request, self.slot, start, dur, args);
    }

    /// It comes at `at` and has its slot at once.
    fn begin(&self, at: Instant, prompt: u64) {
        self.span(SpanKind::Submitted, at, Duration::ZERO, [prompt, 5_000, 1, 0]);
        self.span(SpanKind::QueueWait, at, Duration::ZERO, [prompt, 0, 0, 0]);
        self.span(SpanKind::Restore, at, Duration::ZERO, [0, 0, prompt, 0]);
    }
}

/// The ends of several prompts are read in one pass, which has a span for each of them: all from its beginning, and each until its
/// own rows were taken over.
#[test]
fn a_pass_over_several_prompts_does_not_make_reading_slower() {
    const PASS: Duration = Duration::from_millis(250);
    for prompts in [1, 4] {
        let engine = engine();
        let live = Live::start(quick(), sources(&engine)).unwrap();
        let (begin, rows) = (Instant::now(), 1_000 / prompts);
        let them: Vec<Written> = (0..prompts).map(|i| Written { engine: &engine, request: 1_000 + i, slot: i as u32 }).collect();
        them.iter().for_each(|r| r.begin(begin, 100_000));
        for pass in 0..10 {
            let start = begin + (PASS + Duration::from_millis(1)) * pass as u32;
            for (i, r) in them.iter().enumerate() {
                r.span(SpanKind::PrefillChunk, start, PASS + Duration::from_micros(40 * i as u64), [pass * rows, rows, pass, 0]);
            }
        }
        let f = until("the passes in a frame", || Some(frame(&live)).filter(|f| f.prefill.computed_total == 10_000));
        let speed = f.prefill.tokens_per_s.mean60.unwrap();
        assert!((speed / 4_000.0 - 1.0).abs() < 1e-3, "{speed} rows a second with {prompts} prompts to a pass");
        let busy = f.prefill.busy_ratio;
        assert!(busy > 0.0 && busy < 1.0, "{busy}, with a millisecond between two passes");
    }
}

/// A stream alone on NemoChonk-Nano as `w25-int4-mxfp8` takes a step every 18.2 ms.
#[test]
fn a_stream_of_short_steps_has_a_rate_on_every_page_that_shows_it() {
    const STEP: Duration = Duration::from_micros(18_200);
    let engine = engine();
    let live = Live::start(quick(), sources(&engine)).unwrap();
    let (begin, r) = (Instant::now(), Written { engine: &engine, request: 1_000, slot: 2 });
    r.begin(begin, 101);
    r.span(SpanKind::PrefillChunk, begin, Duration::from_millis(30), [0, 100, 0, 0]);
    r.span(SpanKind::FirstToken, begin + Duration::from_millis(30), STEP, [100, 0, 0, 0]);
    let word = StepShapeWord { batch: 1, graph_batch: 1, k: 1, rows: 2, n_emit: 2, n_acc: 1 }.pack();
    for i in 0..300 {
        let start = begin + Duration::from_millis(30) + STEP * (i + 1);
        r.span(SpanKind::DecodeStep, start, STEP, [101 + 2 * i as u64, word, 0, DraftSource::Mtp as u64]);
    }
    let mut watch = live.token_watch(r.request);
    watch.tokens(&[7; 200]);

    let marked = |r: &Request| r.output_tokens == 601 && r.flags.iter().any(|f| f == "repeats");
    let row = until("the stream in a frame", || frame(&live).requests.into_iter().find(marked));
    let near = |rate: Option<f64>| (rate.unwrap_or(0.0) * STEP.as_secs_f64() / 2.0 - 1.0).abs() < 1e-3;
    assert!(near(row.tokens_per_s), "{:?} tokens a second", row.tokens_per_s);
    assert_eq!((row.state, row.slot, row.prompt_tokens, row.itl_p95_us), (Phase::Decoding, Some(2), 101, Some(18_200)));

    let detail: RequestDetail = serde_json::from_str(&live.request(r.request).unwrap()).unwrap();
    assert_eq!((detail.request.tokens_per_s, detail.request.flags), (row.tokens_per_s, row.flags.clone()));
    assert_eq!(detail.spans.iter().map(|s| s.tokens).sum::<u32>(), 601);
    let table: Value = serde_json::from_str(&live.requests()).unwrap();
    assert_eq!((&table["open"][0]["tokens_per_s"], table["open"].as_array().unwrap().len()), (&row.tokens_per_s.into(), 1));
}

/// The snapshot of whoever comes while a tick is under way does not have what that tick brings. So they have to hear of it, though
/// nobody was looking when it began.
#[test]
fn a_viewer_that_comes_in_the_middle_of_a_tick_misses_nothing() {
    let engine = engine();
    let prompt: Vec<TokenId> = (0..40).map(|t| 3 + t * 7 % 500).collect();
    let running = engine.submit(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, 8) }).unwrap();
    let id = running.id.0;
    running.collect_blocking();
    until("the last span", || (engine.stats().active == 0).then_some(()));

    let mut src = sources(&engine);
    let ((give, live), (tell, come)) = (channel::<Arc<Live>>(), channel());
    src.exposition = Box::new(move |_| {
        // The first tick has read the spans, and told nobody yet.
        if let Ok(live) = live.recv() {
            let _ = tell.send((live.subscribe(), live.snapshot()));
        }
    });
    let live = Arc::new(Live::start(quick(), src).unwrap());
    give.send(live.clone()).unwrap();
    drop(give);
    let (mut viewer, snapshot) = come.recv_timeout(PATIENCE).unwrap();
    assert_eq!(serde_json::from_str::<Snapshot>(&snapshot).unwrap().recent, []);
    let done: Request = until("the end of the request", || {
        let e = viewer.events.try_recv().ok().filter(|e| e.name == "done")?;
        Some(serde_json::from_str(&e.data).unwrap())
    });
    assert_eq!((done.id, done.output_tokens, done.finish.as_deref()), (id, 8, Some("length")));
}

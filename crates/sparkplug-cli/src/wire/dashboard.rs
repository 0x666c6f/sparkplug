//! `--dashboard`: the live page of `sparkplug-dashboard` over the numbers of `sparkplug-live` (ADR-007).
//!
//! Without the flag [`Page::open`] is a look at that flag, and the server is made of the routes it always had. With it
//! there is one thread more, a nice one, that reads what the engine records anyway: the engine's thread does nothing
//! new. The page answers on threads apart from those that serve the API, one question at a time; its viewers are
//! counted, and so is what is on the way to them. A server that stops says goodbye to them and waits a quarter of a
//! second, not for those who do not read.
use std::convert::Infallible;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use serde_json::json;
use sparkplug_core::engine::{Engine, KPolicy};
use sparkplug_core::telemetry::Telemetry;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::{Drafter, Health};
use sparkplug_dashboard as dash;
use sparkplug_diag::{host_parts, part, trace, Meta, Part, Reason, Redactor};
use sparkplug_live::schema::{EngineFacts, Integrity, Weights};
use sparkplug_live::{FileRow, Live, LiveConfig, MemoryPlan, Resolution, Sources, GB10_PEAK_BYTES_PER_S, GB10_SUSTAINED_BYTES_PER_S};
use sparkplug_server::{metrics, AppState, Aside, Guard};
use tokio::runtime::Runtime;
use tokio::sync::Mutex;

use crate::cli::ServeArgs;
use crate::fail::{Fail, Result, IO, UNCLASSIFIED};
use crate::flags::shortest;
use crate::model::Loaded;

/// Viewers of a server that stops have this long to take the last event. Then their connections are closed.
const GOODBYE: Duration = Duration::from_millis(250);

/// After that, a page that is being made has this long to be finished, and so has the thread to end.
const LAST_WORK: Duration = Duration::from_millis(250);

/// Refuses flags that do not go together.
pub fn check(a: &ServeArgs) -> Result<()> {
    if a.dashboard_allow_other_machines && !a.dashboard {
        return Err(Fail::usage("--dashboard-allow-other-machines says who may see the page of --dashboard, which is not on"));
    }
    Ok(())
}

/// The page of a server, for as long as it runs.
pub struct Page {
    live: Arc<Live>,
    aside: Aside,
    src: Arc<Wired>,
    access: dash::Access,
    counters: Arc<dash::Counters>,
}

impl Page {
    /// `None` without `--dashboard`. `available_before` is what the machine had free before the model was opened.
    pub fn open(m: &Loaded, a: &ServeArgs, state: &AppState, available_before: Option<u64>) -> Result<Option<Page>> {
        if !a.dashboard {
            return Ok(None);
        }
        let live = Live::start(LiveConfig::default(), sources(m, a, state, available_before)?);
        let live = Arc::new(live.map_err(|e| Fail::new(UNCLASSIFIED, format!("--dashboard: {e}")))?);
        let counters = Arc::<dash::Counters>::default();
        let telemetry = m.engine.telemetry();
        telemetry.add_source(Box::new(live.series()));
        let counted = counters.clone();
        telemetry.add_source(Box::new(move |out| counted.render_prometheus(out)));
        let access = dash::Access { key: a.api_key.clone(), other_machines: a.dashboard_allow_other_machines, ..dash::Access::default() };
        if access.other_machines && access.key.is_none() {
            tracing::warn!("--dashboard-allow-other-machines without --api-key: whoever reaches {}:{} sees the page and all its numbers", a.host, a.port);
        }
        let src = Arc::new(Wired {
            live: live.clone(),
            state: state.clone(),
            settings: settings(m, a),
            key: a.api_key.clone(),
            packing: Arc::default(),
            profile: m.engine.info().runtime_profile.resolved.name(),
        });
        Ok(Some(Page { live, aside: Aside::default(), src, access, counters }))
    }

    /// What `serve` has beside the API.
    pub fn routes(&self) -> axum::Router<AppState> {
        self.aside.routes(dash::router_counted(self.src.clone(), self.access.clone(), self.counters.clone()))
    }

    /// For a server whose connections are closing: says goodbye to the viewers, and after a moment closes the
    /// connections of those who have not left. To be awaited beside the end of the server.
    pub async fn leave(&self) -> Infallible {
        // The next frame is the last one, and a `bye` comes behind it: the engine has ended, or it runs on and is not to be trusted.
        if self.src.state.guard().health() == Health::Failed {
            self.live.give_up();
        } else {
            self.live.look_now();
        }
        tokio::time::sleep(GOODBYE).await;
        self.aside.break_off();
        std::future::pending().await
    }

    /// Ends the thread, and with `rt` what is still being made for a viewer. Neither is waited for longer than that is
    /// worth: a library of the driver that hangs would hold up the exit.
    pub fn end(self, rt: Runtime) {
        rt.shutdown_timeout(LAST_WORK);
        let (ended, end) = mpsc::channel::<()>();
        let ending = std::thread::Builder::new().name("sparkplug-page".into()).spawn(move || {
            drop(self);
            drop(ended);
        });
        if ending.is_ok() {
            let _ = end.recv_timeout(LAST_WORK);
        }
    }
}

/// What the live numbers are made from.
fn sources(m: &Loaded, a: &ServeArgs, state: &AppState, available_before: Option<u64>) -> Result<Sources> {
    let artifact = a.artifact.as_deref().expect("clap requires it of serve");
    let file_bytes = std::fs::metadata(artifact).map_err(|e| Fail::new(IO, format!("--dashboard: {}: {e}", artifact.display())))?.len();
    // Once more, as for the plan of the start: the engine has the first one.
    let (arch, ..) = crate::model::architecture(m.store(), &a.engine, a.kv_pool)?;
    let (engine, tensors, n_blocks) = (&m.engine, m.artifact().tensors(), arch.spec().n_blocks);
    let (slots, on_device) = (a.slots.unwrap_or(a.max_concurrency), !m.plan.comes_with_use);
    let facts = EngineFacts {
        artifact_uuid: m.uuid_hex.clone(),
        residency: m.residency.into(),
        runtime_profile: engine.info().runtime_profile.resolved.name().into(),
        checkpoint_bytes: a.checkpoint_budget,
        draft_row_ms: draft_row_ms(engine).filter(|_| on_device),
        peak_bytes_per_s: on_device.then_some(GB10_PEAK_BYTES_PER_S),
        sustained_bytes_per_s: on_device.then_some(GB10_SUSTAINED_BYTES_PER_S),
        ..EngineFacts::of(engine.info(), engine.config(), &m.geometry, slots, tensors, n_blocks, routes(m.artifact()))
    };
    let mut weights = Weights::of(tensors, n_blocks, file_bytes);
    if !a.verify_payload {
        weights.integrity = Integrity::default();
    }
    let mut plan = MemoryPlan::new(arch, m.payload_bytes(), on_device, slots, a.checkpoint_budget, m.limits);
    (plan.kv_pool, plan.available_before) = (a.kv_pool, available_before);
    // `m.plan.vision` is all of it in one sum. What there is of pictures lies in the process, and comes with use.
    if let Some((encoder, pictures)) = a.engine.vision.memory(m.store()) {
        (plan.image_encoder, plan.pictures) = (encoder, Some(pictures));
    }
    plan.files.push(FileRow { id: "artifact_cache".into(), path: artifact.into(), range: 0..file_bytes });
    let state = state.clone();
    Ok(Sources { engine: engine.clone(), exposition: Box::new(move |out| out.push_str(&metrics::render(&state))), facts, weights, plan })
}

/// What a further row of a window costs, by the table that the engine goes by; `None` if it goes by none.
fn draft_row_ms(engine: &Engine) -> Option<f64> {
    match &engine.config().k_policy {
        KPolicy::Priced(costs) => Some(costs.program_ms(1, 3, Drafter::Track) - costs.program_ms(1, 2, Drafter::Track)),
        KPolicy::Fixed => None,
    }
}

/// Routes of a row through the experts. The page shows the number, and nothing is worked out from it.
fn routes(artifact: &dyn WeightStore) -> u32 {
    let params = artifact.metadata(MetaKind::Params).and_then(|json| serde_json::from_slice::<serde_json::Value>(json).ok());
    params.and_then(|p| p["moe"]["num_experts_per_tok"].as_u64()).unwrap_or(0) as u32
}

/// The settings in force and what every flag was given, for `/debug/config` and the bundle. No path, no name of a machine
/// and no key.
fn settings(m: &Loaded, a: &ServeArgs) -> String {
    let (cfg, info, e, set) = (m.engine.config(), m.engine.info(), &a.engine, |given: bool| given.then_some("set"));
    json!({
        "schema": 1,
        "version": env!("CARGO_PKG_VERSION"),
        "git_sha": env!("SPARKPLUG_GIT_SHA"),
        "model": {
            "arch": info.arch.name(), "recipe": info.recipe.name(), "artifact_uuid": m.uuid_hex,
            "backend": info.backend, "residency": m.residency, "runtime_profile": info.runtime_profile.resolved.name(),
            "verify_payload": a.verify_payload,
        },
        "engine": {
            "max_context": info.max_context, "max_concurrency": cfg.max_concurrency, "slots": a.slots.unwrap_or(a.max_concurrency),
            "kv_pool": a.kv_pool, "step_batch": cfg.step_batch, "mtp_k": info.effective_k(cfg.default_k), "k_policy": if info.auto_k { "auto" } else { "fixed" },
            "mtp_full_batch": cfg.full_k_batch, "host_drafts": cfg.host_drafts.max_k,
            "max_prefill_rows": cfg.max_prefill_rows, "interleaved_prefill_rows": cfg.interleaved_prefill_rows,
            "layered_prefill_rows": cfg.layered_prefill_rows, "kv_grow_ready_only": cfg.kv_grow_ready_only,
            "dual_stream": cfg.dual_stream, "reuse_draft_selection": cfg.reuse_draft_selection, "packed_scales": cfg.packed_scales, "expert_ring": cfg.expert_ring,
            "w2_columns": cfg.w2_columns, "prefill_fp8": e.prefill_fp8.to_string(), "on_demand_kv": e.on_demand_kv,
            "head_screen": !e.no_head_screen, "draft_screen": !e.no_draft_screen, "head_audit": e.head_audit,
            "router_pruning": !e.no_router_pruning, "router_min_k": e.router_min_k, "router_cum_mass": shortest(e.router_cum_mass),
            "telemetry": cfg.telemetry.enabled,
        },
        "cache": {
            "checkpoint_budget": a.checkpoint_budget, "anchor_interval": a.anchor_interval, "turn_keep": a.turn_keep,
            "fork_threshold": shortest(a.fork_threshold), "retention_max_s": a.cache_retention_max, "ram_tier": e.ram_tier,
            "ssd_cache": set(m.ssd.is_some()),
        },
        "vision": e.vision.vision.then(|| json!({
            "max_pixels": e.vision.vision_max_pixels, "cache_budget": e.vision.vision_cache_budget,
            "max_new_pictures": e.vision.vision_max_new_pictures, "request_budget": e.vision.vision_request_budget,
        })),
        "server": {
            "queue_capacity": a.queue_capacity, "queue_timeout_s": a.guard.queue_timeout, "client_timeout_s": a.client_timeout,
            "shutdown_grace_s": a.shutdown_grace, "max_body_bytes": a.max_body_bytes, "strict_requests": a.strict_requests,
            "api_key": set(a.api_key.is_some()),
            "dashboard_allow_other_machines": a.dashboard_allow_other_machines,
        },
        "flags": a.flags,
    })
    .to_string()
}

/// How a `Live` answers the page.
struct Wired {
    live: Arc<Live>,
    state: AppState,
    settings: String,
    key: Option<String>,
    /// Held while a bundle is packed, also one whose viewer has left.
    packing: Arc<Mutex<()>>,
    profile: &'static str,
}

impl dash::Source for Wired {
    fn snapshot(&self) -> Arc<str> {
        self.live.snapshot()
    }

    fn subscribe(&self) -> dash::Subscription {
        let v = self.live.subscribe();
        let events = dash::Event::passed_on(v.events, |e| dash::Event { name: e.name, data: e.data });
        dash::Subscription { frames: v.frames, events, guard: v.guard }
    }

    fn history(&self, res: dash::Resolution) -> Arc<str> {
        self.live.history(match res {
            dash::Resolution::Second => Resolution::Second,
            dash::Resolution::Minute => Resolution::Minute,
        })
    }

    fn experts(&self, q: dash::ExpertQuery) -> Option<Arc<str>> {
        self.live.experts(q.prefill, q.window_s)
    }

    fn debug(&self, what: dash::DebugPage) -> Option<String> {
        match what {
            dash::DebugPage::Requests => Some(self.live.requests()),
            dash::DebugPage::Request(id) => self.live.request(id),
            dash::DebugPage::Memory => Some(self.live.ledger()),
            dash::DebugPage::Config => Some(self.settings.clone()),
            dash::DebugPage::Anomalies => Some(self.live.rules()),
        }
    }

    fn ready(&self) -> dash::Readiness {
        let stats = self.state.engine().stats();
        let reasons = reasons(self.state.guard(), self.live.not_ready());
        dash::Readiness { ready: reasons.is_empty(), reasons, queued: stats.queued, active: stats.active }
    }

    /// No report of the doctor is in it: that one looks at a machine before a server starts.
    fn bundle(&self) -> Pin<Box<dyn Future<Output = io::Result<Vec<u8>>> + Send>> {
        let (live, state, settings, key, profile) = (self.live.clone(), self.state.clone(), self.settings.clone(), self.key.clone(), self.profile);
        let packing = self.packing.clone();
        Box::pin(async move {
            let one = packing.lock_owned().await;
            let packed = tokio::task::spawn_blocking(move || {
                let _one = one;
                pack(&live, &state, settings, key.as_deref(), profile)
            });
            packed.await.unwrap_or_else(|e| Err(io::Error::other(e)))
        })
    }
}

/// Why this server should get no requests. The engine does not know that the server is closing, or that it was condemned.
fn reasons(guard: &Guard, mut of_the_engine: Vec<String>) -> Vec<String> {
    let closed = match guard.health() {
        Health::Draining => "draining",
        Health::Failed => "failed",
        _ => return of_the_engine,
    };
    if !of_the_engine.iter().any(|reason| reason == closed) {
        of_the_engine.insert(0, closed.into());
    }
    of_the_engine
}

/// The diagnostic bundle: what the page shows, `/metrics`, the last spans, and what the kernel says of the machine.
fn pack(live: &Live, state: &AppState, settings: String, key: Option<&str>, profile: &str) -> io::Result<Vec<u8>> {
    let part = |path, text: &str| Part { path, bytes: text.into() };
    let mut parts = vec![
        part(part::METRICS, &metrics::render(state)),
        part(part::SNAPSHOT, &live.snapshot()),
        part(part::HISTORY, &live.history(Resolution::Second)),
        part(part::CONFIG, &settings),
    ];
    parts.extend(host_parts());
    let telemetry: &Telemetry = state.engine().telemetry();
    // Last, and the time right behind it: a trace that ended long before says that the engine is stuck.
    parts.push(trace(telemetry, &[("runtime_profile", profile)]));
    let meta = Meta::now(Reason::Asked, env!("CARGO_PKG_VERSION"), env!("SPARKPLUG_GIT_SHA"));
    let redactor = key.into_iter().fold(Redactor::of_this_process(), Redactor::secret);
    let mut out = vec![];
    sparkplug_diag::write(&parts, &meta, &redactor, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    use clap::Parser;
    use sparkplug_core::telemetry::{DraftSource, Mode, RequestRecord, SpanKind, StepShapeWord};
    use sparkplug_core::RecipeId;

    use super::*;
    use crate::cli::{Cli, Command};
    use crate::model;

    struct Counting;

    thread_local! {
        /// Calls of this thread that asked for memory.
        static ASKED: Cell<u64> = const { Cell::new(0) };
    }

    fn asked() {
        let _ = ASKED.try_with(|n| n.set(n.get() + 1));
    }

    // SAFETY: every call goes to the system's allocator as it came.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            asked();
            System.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            System.dealloc(p, l)
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            asked();
            System.alloc_zeroed(l)
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
            asked();
            System.realloc(p, l, size)
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    /// A server with the tiny model that does not serve yet.
    struct Rig {
        m: Loaded,
        a: ServeArgs,
        state: AppState,
        _dir: tempfile::TempDir,
    }

    fn rig(flags: &[&str]) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let recipe = RecipeId::W25_INT4_MXFP8;
        sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
        let artifact = dir.path().join(format!("tiny-{}.splug", recipe.name()));
        let argv = ["sparkplug", "serve", artifact.to_str().unwrap(), "--max-context", "1024", "--checkpoint-budget", "64MiB", "--max-concurrency", "16"];
        let Command::Serve(a) = Cli::try_parse_from(argv.iter().chain(flags)).unwrap().command else { unreachable!() };
        let m = model::open_ready(&artifact, &a.engine, &crate::serve::pool_args(&a)).unwrap();
        let guard = Arc::new(Guard::new(m.engine.clone()));
        let state = AppState::guarded(guard, Arc::new(m.tokenizer.clone()), crate::serve::server_config(&a));
        Rig { m, a, state, _dir: dir }
    }

    /// CPU time in ns of the threads of this process, by their names.
    fn cpu() -> BTreeMap<String, u64> {
        let mut sums = BTreeMap::new();
        for task in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
            let read = |file: &str| std::fs::read_to_string(task.path().join(file));
            // One that has ended in the meantime.
            let (Ok(name), Ok(stat)) = (read("comm"), read("schedstat")) else { continue };
            let ns: u64 = stat.split(' ').next().and_then(|n| n.parse().ok()).unwrap_or(0);
            *sums.entry(name.trim_end().to_owned()).or_default() += ns;
        }
        sums
    }

    /// Without the flag nothing of the page exists: not a thread, not a series, and this thread has not even asked for memory.
    #[test]
    fn a_server_without_the_flag_makes_nothing_for_the_page() {
        let r = rig(&[]);
        let before = metrics::render(&r.state);
        let count = ASKED.get();
        let page = Page::open(&r.m, &r.a, &r.state, Some(1 << 30)).unwrap();
        assert_eq!(ASKED.get(), count, "asked for memory");
        assert!(page.is_none());
        let names = |page: &str| page.lines().filter(|l| l.starts_with("# TYPE ")).map(String::from).collect::<Vec<_>>();
        assert_eq!(names(&metrics::render(&r.state)), names(&before));
        // With the flag the same count moves, and so does the page of metrics.
        let r = rig(&["--dashboard"]);
        let count = ASKED.get();
        let page = Page::open(&r.m, &r.a, &r.state, Some(1 << 30)).unwrap().expect("a page");
        assert!(ASKED.get() > count);
        assert!(names(&metrics::render(&r.state)).len() > names(&before).len());
        page.end(Runtime::new().unwrap());
    }

    /// The bundle at the edge of what `sparkplug-diag` takes is the ring of spans when it is full.
    #[test]
    fn a_full_ring_fits_into_a_bundle() {
        let r = rig(&["--dashboard"]);
        let page = Page::open(&r.m, &r.a, &r.state, None).unwrap().unwrap();
        let made = MadeUp { telemetry: r.m.engine.telemetry(), streams: 16, first: 1_000 };
        made.begin(Instant::now());
        for step in 0..1_200 {
            made.step(Instant::now(), Duration::from_millis(20), step);
        }
        let ring = &r.m.engine.telemetry().ring;
        assert!(ring.written() > ring.capacity() as u64);
        let bytes = pack(&page.live, &r.state, page.src.settings.clone(), None, "moe").unwrap();
        let bundle = sparkplug_diag::read(&bytes[..]).unwrap();
        let trace = String::from_utf8_lossy(bundle.part(part::TRACE).unwrap()).into_owned();
        assert!(trace.lines().count() >= ring.capacity(), "{}", trace.lines().count());
        page.end(Runtime::new().unwrap());
    }

    /// An engine that is made up: it writes what the real one records while `streams` streams decode, and computes nothing.
    struct MadeUp<'a> {
        telemetry: &'a Telemetry,
        streams: u32,
        /// The number of its first request.
        first: u64,
    }

    impl MadeUp<'_> {
        fn begin(&self, at: Instant) {
            for i in 0..self.streams {
                let span = |kind, args| self.telemetry.span(kind, Mode::Speculative, self.first + i as u64, i, at, Duration::ZERO, args);
                span(SpanKind::Submitted, [500, 5_000, 2, 1]);
                span(SpanKind::QueueWait, [500, 0, 0, 0]);
                span(SpanKind::Restore, [0, 0, 500, 0]);
                span(SpanKind::PrefillChunk, [0, 499, 0, 0]);
                span(SpanKind::FirstToken, [499, 0, 0, 0]);
            }
        }

        /// The `n`-th step of these requests: two of three drafts' worth of tokens for each stream.
        fn step(&self, start: Instant, dur: Duration, n: u64) {
            let shape = StepShapeWord { batch: self.streams as u8, graph_batch: self.streams as u8, k: 1, rows: 2, n_emit: 2, n_acc: 1 };
            for i in 0..self.streams {
                self.telemetry.step_from(DraftSource::Mtp, Mode::Speculative, self.first + i as u64, i, start, dur, 500 + 2 * n, shape, 0);
            }
            self.telemetry.batch(start, dur, self.streams, self.streams, 1);
        }

        fn end(&self, tokens: u64) {
            for i in 0..self.streams {
                let request = self.first + i as u64;
                self.telemetry.span(SpanKind::Finished, Mode::Speculative, request, i, Instant::now(), Duration::ZERO, [1, tokens, 0, 0]);
                let record = RequestRecord { request, slot: i, prompt_tokens: 500, completion_tokens: tokens as u32, finish: "length", ..Default::default() };
                self.telemetry.finish_request(record);
            }
        }
    }

    /// Whoever goes on until it is over ends also when an assertion has failed.
    struct Over<'a>(&'a AtomicBool);

    impl Drop for Over<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }

    /// Looks at the page as a browser does: the stream, and every two seconds what keeps the server from being faster. Returns the
    /// frames and the bytes it got.
    fn look(addr: SocketAddr, over: &AtomicBool) -> (u64, u64) {
        let ask = |path: &str| {
            let mut s = TcpStream::connect(addr).unwrap();
            write!(s, "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").unwrap();
            s
        };
        let mut stream = ask("/v1/telemetry/stream");
        stream.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let (mut frames, mut bytes, mut next, mut buf) = (0, 0, Instant::now(), vec![0; 256 << 10]);
        // The end of what came last: an event may be cut there.
        let mut tail = vec![];
        while !over.load(Relaxed) {
            if Instant::now() >= next {
                next += Duration::from_secs(2);
                let mut all = vec![];
                let mut s = ask("/v1/telemetry/bottlenecks");
                s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
                s.read_to_end(&mut all).unwrap();
                assert!(all.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&all));
            }
            let Ok(n) = stream.read(&mut buf) else { continue };
            assert!(n > 0, "the stream ended");
            bytes += n as u64;
            tail.extend_from_slice(&buf[..n]);
            const FRAME: &[u8] = b"event: frame\n";
            frames += tail.windows(FRAME.len()).filter(|w| *w == FRAME).count() as u64;
            tail.drain(..tail.len().saturating_sub(FRAME.len() - 1));
        }
        (frames, bytes)
    }

    /// What the page costs beside the engine: a server with its page, an engine that is made up and writes its records at the rate
    /// of a real one, and viewers. By itself this is a short run that says whether all of them get their frames. With
    /// `SPARKPLUG_PAGE_COST=SECONDS` it takes that long for each row of a table and prints it (with `--release --nocapture`):
    /// percent of one CPU, by thread, and the memory of the process. `SECONDS/N` is only the `N`-th row: what the rows before have
    /// left in memory does not count then.
    #[test]
    #[allow(clippy::print_stdout)]
    fn viewers_get_their_frames_at_the_rate_of_a_real_engine() {
        let cost = std::env::var("SPARKPLUG_PAGE_COST").ok();
        let (seconds, only) = match cost.as_deref().map(|cost| cost.split_once('/').unwrap_or((cost, ""))) {
            Some((seconds, only)) => (Some(seconds.parse::<u64>().unwrap()), only.parse::<usize>().ok()),
            None => (None, None),
        };
        // Steps a second, streams, viewers. `None` is a server without a page.
        let rows: Vec<(u64, u32, Option<usize>)> = match seconds {
            None => vec![(150, 16, Some(8))],
            Some(_) => [(50, 16), (54, 1), (100, 8), (150, 16)]
                .into_iter()
                .flat_map(|(rate, streams)| [None, Some(0), Some(1), Some(8)].map(|v| (rate, streams, v)))
                .collect(),
        };
        let time = Duration::from_secs(seconds.unwrap_or(3));
        println!("| steps/s | streams | viewers | sparkplug-live | HTTP threads | made-up engine | RssAnon MiB | frames per viewer | KiB/s per viewer |");
        for (_, (rate, streams, viewers)) in rows.into_iter().enumerate().filter(|(i, _)| only.is_none_or(|only| *i == only)) {
            let r = rig(if viewers.is_some() { &["--dashboard"] } else { &[] });
            let page = Page::open(&r.m, &r.a, &r.state, Some(1 << 36)).unwrap();
            let beside = page.as_ref().map_or_else(axum::Router::new, Page::routes);
            let rt = Runtime::new().unwrap();
            let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
            let addr = listener.local_addr().unwrap();
            rt.spawn(sparkplug_server::serve_with(listener, r.state.clone(), beside, std::future::pending()));
            let (over, steps) = (AtomicBool::new(false), AtomicU64::new(0));
            let (used, looked, rss) = std::thread::scope(|s| {
                let _over = Over(&over);
                let engine = std::thread::Builder::new().name("made-up".into()).spawn_scoped(s, || {
                    let (start, period) = (Instant::now(), Duration::from_secs(1) / rate as u32);
                    let mut first = 1_000;
                    let mut n = 0u64;
                    while !over.load(Relaxed) {
                        let made = MadeUp { telemetry: r.m.engine.telemetry(), streams, first };
                        made.begin(Instant::now());
                        // A request in some ten seconds for each stream.
                        for step in 0..10 * rate {
                            let begins = start + period * n as u32;
                            std::thread::sleep((begins + period).saturating_duration_since(Instant::now()));
                            made.step(begins, period, step);
                            n += 1;
                            if over.load(Relaxed) {
                                break;
                            }
                        }
                        made.end(1 + 20 * rate);
                        first += streams as u64;
                    }
                    steps.store(n, Relaxed);
                });
                let engine = engine.unwrap();
                let look = |i| std::thread::Builder::new().name(format!("viewer-{i}")).spawn_scoped(s, || look(addr, &over)).unwrap();
                let lookers: Vec<_> = (0..viewers.unwrap_or(0)).map(look).collect();
                // The start is not what it costs to run.
                std::thread::sleep(Duration::from_secs(1));
                let (before, since) = (cpu(), Instant::now());
                std::thread::sleep(time);
                let (after, took) = (cpu(), since.elapsed().as_nanos() as f64);
                let status = std::fs::read_to_string("/proc/self/status").unwrap();
                let rss: f64 = status.lines().find_map(|l| l.strip_prefix("RssAnon:")).unwrap().trim().trim_end_matches(" kB").parse().unwrap();
                over.store(true, Relaxed);
                let percent = |name: &str| {
                    let of = |all: &BTreeMap<String, u64>| all.iter().filter(|(n, _)| n.starts_with(name)).map(|(_, ns)| *ns).sum::<u64>();
                    100.0 * of(&after).saturating_sub(of(&before)) as f64 / took
                };
                let used = ["sparkplug-live", "tokio-r", "made-up"].map(percent);
                let looked: Vec<(u64, u64)> = lookers.into_iter().map(|t| t.join().unwrap()).collect();
                engine.join().unwrap();
                (used, looked, rss / 1024.0)
            });
            let watched = 1.0 + time.as_secs_f64();
            let per_viewer = |of: fn(&(u64, u64)) -> u64| looked.iter().map(of).sum::<u64>() as f64 / looked.len().max(1) as f64;
            println!(
                "| {rate} | {streams} | {} | {:.2} % | {:.2} % | {:.2} % | {rss:.1} | {:.0} in {watched:.0} s | {:.0} |",
                viewers.map_or("no page".into(), |v| v.to_string()),
                used[0],
                used[1],
                used[2],
                per_viewer(|v| v.0),
                per_viewer(|v| v.1) / 1024.0 / watched
            );
            if let Some(page) = &page {
                // All of it came through, whoever looked.
                let seen: serde_json::Value = serde_json::from_str(&page.live.snapshot()).unwrap();
                assert!(seen["frame"]["decode"]["tokens_total"].as_u64().unwrap() > 0, "{}", seen["frame"]["decode"]);
                assert!(looked.iter().all(|v| v.0 >= 4), "{looked:?}");
            }
            assert!(steps.load(Relaxed) > rate, "the engine that is made up stood still");
            match page {
                Some(page) => page.end(rt),
                None => rt.shutdown_background(),
            }
        }
    }
}

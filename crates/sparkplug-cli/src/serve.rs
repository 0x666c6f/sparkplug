//! `sparkplug serve` (API_AND_CLI.md §2): start-up against the cold-start budget, the HTTP
//! contract, and the lifecycle of API_AND_CLI.md §1.3 — the first SIGINT or SIGTERM drains (the
//! active requests get `--shutdown-grace` seconds, then are cancelled; what arrives meanwhile is
//! told 503, and the socket closes when the drain is over), the second exits at once with 130 or
//! 143. With `--ssd-cache`, the conversations in the slots are saved between the last request and
//! the end of the engine. A fault of the engine ends the process with exit code 9 as soon as the requests it failed
//! are answered: there is no recovery inside the process (ARCHITECTURE.md §7.1), so whatever
//! supervises it has to see it end. An engine that hangs, or that gives wrong answers, does not say
//! so itself; the server's guard finds out, and the process ends the same way. A request whose logits are not
//! numbers ends alone (§9.4): the known answers then tell whether the server may go on, at once and also while it
//! drains.
use std::convert::Infallible;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::telemetry::{MemInfo, PanicSite, Telemetry};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::{EngineError, RetentionLimits};
use sparkplug_diag::Where;
use sparkplug_server::{Checked, EffortNone, Guard, KnownAnswer, Memory, ReasoningEffort, ReasoningField, ServerConfig, StreamGranularity};
use tokio::net::TcpSocket;
use tokio::signal::unix::{signal, Signal, SignalKind};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::chat_format;
use crate::cli::{EffortNoneArg, ReasoningEffortArg, ReasoningFieldArg, ServeArgs, StreamGranularityArg};
use crate::export_taps::{compared, Parity};
use crate::fail::{leave, message_of, say, Fail, Result, DEVICE_FAULT, IO, OK, UNCLASSIFIED};
use crate::memory;
use crate::model::{self, next_event, Loaded, PoolArgs};
use crate::selfcheck;
use crate::wire::dashboard::{self, Page};
use crate::wire::drafter::KPolicyArg;
use crate::wire::telemetry::{export_traces, EXPORT_GRACE};

/// Connections the kernel completes before the server accepts them.
const BACKLOG: u32 = 1024;

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

/// After the engine has drained or failed, every stream has had its last event; connections get this
/// long to flush and close before the process exits anyway.
const CLOSE_GRACE: Duration = Duration::from_secs(2);

/// A process whose engine has failed ends within this time, whatever state the device is in.
const FAULT_EXIT: Duration = Duration::from_secs(10);

/// An engine that has to stop has this long for it after the grace of the drain, in which it ended or
/// cancelled every request. After that it hangs.
const DRAIN_OVERRUN: Duration = Duration::from_secs(10);

/// The SSD prefix cache has this long, and what is left of the grace, to take what is in the slots. That is plenty for
/// a drive nobody else uses. Beside a few builds one flush can take a second, and every restore point has two.
const SAVE_GRACE: Duration = Duration::from_secs(20);

/// The self-check that vouches for it has at least this long.
const CHECK_GRACE: Duration = Duration::from_secs(5);

/// The SSD prefix cache of a server whose self-check has failed has this long to forget what is in doubt.
const DISTRUST_TIMEOUT: Duration = Duration::from_secs(5);

/// How often what found no room on the drive of `--ssd-cache` is tried again: soon after somebody has made
/// room it is safe, and until then a try costs an idle engine a few milliseconds.
const ROOM_RETRY: Duration = Duration::from_secs(30);

/// How often a server on `--backend shadow` looks at what that backend has compared.
const PARITY_LOOK: Duration = Duration::from_secs(5);

/// The end of a server that may not go on: exit code 9, which a supervisor restarts. Starts the clock
/// on [`FAULT_EXIT`] as well: closing connections, the flight record and the device's own teardown
/// are done long before it, unless the device no longer answers.
fn device_fault(why: impl Into<String>) -> Fail {
    let fault = Fail::new(DEVICE_FAULT, why);
    let unsaid = fault.clone();
    std::thread::spawn(move || {
        std::thread::sleep(FAULT_EXIT);
        // Said last of all otherwise, which it does not come to here.
        unsaid.say();
        say(format_args!("sparkplug: the device did not shut down within {} s of its fault", FAULT_EXIT.as_secs()));
        leave(DEVICE_FAULT);
    });
    fault
}

fn engine_failed(context: &str, e: &EngineError) -> Fail {
    device_fault(format!("{context}: {}", message_of(e)))
}

/// Counts the panics of this process from here on. `sparkplug_panics_total` gets those of the HTTP runtime and of
/// every other thread; the engine counts its own, and those of the threads that draw for it go on on its thread.
/// `sparkplug_diag::panics` has what and where the last ones were, whoever they were. A panic is printed as before.
fn count_panics(telemetry: &Arc<Telemetry>) {
    let telemetry = telemetry.clone();
    sparkplug_diag::count_panics(move |place| match place {
        Where::Engine => {}
        Where::Http => telemetry.panicked(PanicSite::Http),
        Where::Background => telemetry.panicked(PanicSite::Background),
    });
}

/// `--warmup`: one decode step before ready, so that the first request does not pay for what the
/// device loads lazily. The prompt is one token no request starts with (requests start with
/// `<s>`), so the slot it leaves behind shares no prefix with any of them.
fn warm_up(m: &Loaded) -> Result<()> {
    let t: &dyn Tokenizer = &m.tokenizer;
    let bos = m.engine.info().bos;
    let id = ["<pad>", "</s>", "<unk>"].iter().filter_map(|s| t.special(s)).find(|&id| id != bos).unwrap_or(0);
    let req = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(vec![id], 1) };
    let mut g = m.engine.submit(req).map_err(|e| Fail::from(e).of("warm-up step:"))?;
    loop {
        match next_event(g.next_blocking()) {
            Event::Finished { .. } => return Ok(()),
            Event::Failed(e) => return Err(engine_failed("warm-up step", &e)),
            _ => {}
        }
    }
}

async fn next_signal(int: &mut Signal, term: &mut Signal) -> i32 {
    tokio::select! {
        _ = int.recv() => SIGINT,
        _ = term.recv() => SIGTERM,
    }
}

/// What the flags say about the HTTP surface; what the model adds to it is known once it is open.
pub fn server_config(a: &ServeArgs) -> ServerConfig {
    ServerConfig {
        served_model_names: a.served_model_name.clone(),
        api_key: a.api_key.clone(),
        max_body_bytes: a.max_body_bytes as usize,
        parallel_encode: a.parallel_encode,
        picture_budget: a.engine.vision.vision_request_budget,
        git_sha: env!("SPARKPLUG_GIT_SHA").into(),
        ordered_choice_roles: a.ordered_choice_roles,
        tcp_nodelay: !a.no_tcp_nodelay,
        max_concurrency: a.max_concurrency,
        openai_effort_aliases: a.openai_effort_aliases,
        default_temperature: a.default_temperature,
        default_top_p: a.default_top_p,
        default_min_p: a.default_min_p,
        default_reasoning_effort: Some(match a.default_reasoning_effort {
            ReasoningEffortArg::None => ReasoningEffort::None,
            ReasoningEffortArg::Low => ReasoningEffort::Low,
            ReasoningEffortArg::High => ReasoningEffort::High,
            ReasoningEffortArg::Max => ReasoningEffort::Max,
        }),
        effort_none: match a.effort_none {
            EffortNoneArg::Ask => EffortNone::Ask,
            EffortNoneArg::Hold => EffortNone::Hold,
        },
        reasoning_field: match a.reasoning_field {
            ReasoningFieldArg::Reasoning => ReasoningField::Reasoning,
            ReasoningFieldArg::ReasoningContent => ReasoningField::ReasoningContent,
            ReasoningFieldArg::Both => ReasoningField::Both,
        },
        stream_granularity: match a.stream_granularity {
            StreamGranularityArg::Step => StreamGranularity::Step,
            StreamGranularityArg::Token => StreamGranularity::Token,
        },
        instruction_updates: a.instruction_updates,
        strict_requests: a.strict_requests,
        fork_sub_agents: a.fork_sub_agents,
        cache_grammars: a.cache_grammars,
        client_timeout: (a.client_timeout > 0).then(|| Duration::from_secs(a.client_timeout)),
        queue_timeout: (a.guard.queue_timeout > 0).then(|| Duration::from_secs(a.guard.queue_timeout)),
        ..ServerConfig::default()
    }
}

/// Binds the first address of `host` that can be bound, without listening on it: the port is this
/// server's, or known to be another's, before the model is read. Of two servers that start at the same
/// time both may get this far; the second then fails when it is ready to listen.
fn take_port(host: &str, port: u16) -> std::io::Result<TcpSocket> {
    let bind = |addr: SocketAddr| {
        let socket = if addr.is_ipv4() { TcpSocket::new_v4()? } else { TcpSocket::new_v6()? };
        // As every listener has it: the last connections of the server before this one do not hold the port.
        socket.set_reuseaddr(true)?;
        socket.bind(addr)?;
        Ok(socket)
    };
    let mut failed = std::io::Error::new(std::io::ErrorKind::InvalidInput, "the name has no address");
    for addr in (host, port).to_socket_addrs()? {
        match bind(addr) {
            Ok(socket) => return Ok(socket),
            Err(e) => failed = e,
        }
    }
    Err(failed)
}

/// The slots, the queue and the passes as the flags set them.
pub fn pool_args(a: &ServeArgs) -> PoolArgs {
    PoolArgs {
        slots: a.slots.unwrap_or(a.max_concurrency),
        kv_pool: a.kv_pool,
        max_concurrency: a.max_concurrency,
        checkpoint_budget: a.checkpoint_budget,
        turn_keep: a.turn_keep,
        anchor_interval: a.anchor_interval,
        fork_threshold: a.fork_threshold,
        retention: RetentionLimits { max_ttl: Duration::from_secs(a.cache_retention_max), ..RetentionLimits::default() },
        queue_capacity: a.queue_capacity,
        kv_grow_ready_only: a.kv_grow_ready_only,
        max_prefill_rows: a.max_prefill_rows,
        interleaved_prefill_rows: a.interleaved_prefill_rows,
        layered_prefill_rows: a.layered_prefill_rows,
        k_policy: KPolicyArg::Auto,
        profile: false,
        verify_payload: a.verify_payload,
    }
}

/// What stands between the server and the engine of `m`: the known answers, and the memory of the machine
/// where requests take some.
fn guard(m: &Loaded, a: &ServeArgs, known: Vec<KnownAnswer>, reserve: u64) -> Arc<Guard> {
    let guard = Guard::new(m.engine.clone());
    let guard =
        if m.plan.comes_with_use && reserve > 0 { guard.with_memory(Memory::new(&m.geometry, a.anchor_interval, a.checkpoint_budget, reserve)) } else { guard };
    let ssd = m.ssd.clone();
    Arc::new(guard.with_known_answers(known, move || ssd.as_ref()?.mark()))
}

/// Resolves when the server may not go on, with the reason: somebody has condemned it, or its engine has
/// got nowhere for as long as `stall` allows.
async fn doomed(guard: &Guard, stall: Option<Duration>) -> String {
    let hangs = async {
        match stall {
            Some(limit) => guard.stalled(limit).await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        why = guard.condemned() => return why,
        why = hangs => guard.condemn(why),
    }
    guard.condemned().await
}

/// A self-check every `interval`, if there are any answers to check.
async fn check_at_intervals(guard: &Guard, interval: Option<Duration>) -> Infallible {
    match interval.filter(|_| guard.known_answers() > 0) {
        Some(interval) => guard.check_every(interval).await,
        None => std::future::pending().await,
    }
}

/// What a server on `--backend shadow` has to say of `parity` when more comparisons are out of tolerance than the `told`
/// it has spoken of.
fn parity_news(parity: &Parity, told: &mut u64) -> Option<String> {
    if parity.failed <= *told {
        return None;
    }
    *told = parity.failed;
    let first = parity.failures.first().map_or_else(String::new, |f| format!(", the first: {f}"));
    Some(format!(
        "--backend shadow: {} comparisons out of tolerance{first}; the answers are the device's all the same, and the table comes at the end",
        parity.failed
    ))
}

/// `--backend shadow` counts a comparison that is out of tolerance and goes on with the device's result, and so does
/// the server: it is run to find such kernels, and a supervisor that restarts it would find nothing. It warns when
/// there are more of them than before. On any other backend there is nothing to look at.
async fn watch_parity(m: &Loaded) -> Infallible {
    let mut told = 0;
    while let Some(parity) = compared(&m.parity) {
        if let Some(news) = parity_news(&parity, &mut told) {
            tracing::warn!("{news}");
        }
        tokio::time::sleep(PARITY_LOOK).await;
    }
    std::future::pending().await
}

/// The self-check of a server that is not ready yet: the seconds it took.
async fn check_at_start(m: &Loaded, guard: &Guard, a: &ServeArgs, stall: Option<Duration>) -> Result<f64> {
    if guard.known_answers() == 0 {
        return Ok(0.0);
    }
    tokio::select! {
        checked = guard.self_check(a.max_concurrency as usize) => match checked {
            Checked::Passed { took, .. } => Ok(took.as_secs_f64()),
            Checked::Wrong(how) => Err(device_fault(format!("self-check: {how}"))),
            Checked::NotRun => {
                let fault = tokio::time::timeout(CLOSE_GRACE, m.engine.failed()).await;
                Err(engine_failed("self-check", &fault.unwrap_or(EngineError::Stopped)))
            }
        },
        why = doomed(guard, stall) => Err(device_fault(format!("self-check: {why}"))),
    }
}

/// Looks until it is so, or until the time is up: whether it is so.
async fn becomes(so: impl Fn() -> bool, up: Instant) -> bool {
    while !so() {
        if Instant::now() >= up {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    true
}

/// When an engine that had to end its requests by the end of the grace hangs; `None` if a step may take any time.
fn given_up(grace_ends: Instant, stall: Option<Duration>) -> Option<Instant> {
    stall.map(|limit| grace_ends + limit.min(DRAIN_OVERRUN))
}

/// The next server finds the conversations of this one on the SSD: what is in the slots is saved as soon as
/// the requests have ended, which is at the end of the grace at the latest.
///
/// Then the engine gets a last look, if anything is there that no self-check has vouched for: whoever restarts a
/// server because of its answers must not get them back from the drive. In this order, because a check takes
/// slots like any request, and what it evicts before it is saved is lost.
async fn save(m: &Loaded, guard: &Guard, a: &ServeArgs, grace_ends: Instant, stall: Option<Duration>) {
    // The engine saves only while it has nothing else to do, and nothing before a self-check has looked into a fault.
    let idle = || {
        let now = m.engine.stats();
        now.active + now.queued == 0 && !guard.owes_a_check()
    };
    let Some(ssd) = &m.ssd else {
        // An engine that is told to stop takes no request any more, and a self-check is made of requests.
        if guard.known_answers() > 0 {
            becomes(idle, grace_ends).await;
        }
        return;
    };
    // Nobody else is served any more.
    ssd.set_write_rate(0);
    if !becomes(idle, grace_ends).await {
        guard.cut_off();
    }
    // What found no room when it was refused may find some now.
    ssd.retry_now();
    let time_is_up = grace_ends + SAVE_GRACE;
    if !becomes(idle, given_up(grace_ends, stall).unwrap_or(time_is_up)).await {
        // It hangs, or takes its time, and will save nothing. The drain finds out.
        return;
    }
    let tried = becomes(|| !ssd.has_work(), time_is_up).await;
    let unsaved = ssd.stats().map_or(0, |stats| stats.unsaved_slots);
    if unsaved > 0 {
        let why = if tried { "the drive takes no more" } else { "the drive has not taken it in time" };
        tracing::warn!("--ssd-cache: what {unsaved} of the slots hold is not saved: {why}");
    }
    if guard.known_answers() == 0 || (tried && ssd.mark() == guard.trusted()) {
        return;
    }
    let check = guard.self_check(a.max_concurrency as usize);
    if tokio::time::timeout_at((time_is_up + CHECK_GRACE).into(), check).await.is_err() {
        tracing::warn!("self-check: no time for it before the end; what was saved since the last one is unchecked");
    }
}

/// Stops the engine: the requests it has get the rest of the grace to finish. If it hangs, nobody waits for it.
async fn drain(m: &Loaded, guard: &Guard, grace_ends: Instant, stall: Option<Duration>) -> Result<u8> {
    let engine = m.engine.clone();
    let drained = tokio::task::spawn_blocking(move || engine.drain(grace_ends.saturating_duration_since(Instant::now())));
    let hangs = async {
        match given_up(grace_ends, stall) {
            // Saving may have used up that time.
            Some(overrun) => tokio::time::sleep_until(overrun.max(Instant::now() + CLOSE_GRACE).into()).await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        d = drained => match d {
            Ok(Ok(())) => Ok(OK),
            Ok(Err(fault)) => Err(engine_failed("the engine failed while draining", &fault)),
            Err(e) => Err(Fail::new(UNCLASSIFIED, format!("drain: {e}"))),
        },
        () = hangs => {
            guard.condemn("the engine hangs: it has not stopped at the end of the drain");
            Err(device_fault(guard.condemned().await))
        }
    }
}

/// What the engine has computed since it was last known to be right does not outlive this process.
pub(crate) fn forget_what_is_in_doubt(m: &Loaded, since: Option<u64>) {
    let (Some(ssd), Some(since)) = (&m.ssd, since) else { return };
    match ssd.distrust(since, DISTRUST_TIMEOUT) {
        Ok(n) => tracing::warn!("--ssd-cache: {n} records deleted, all that were saved since the engine was last known to be right"),
        Err(e) => tracing::error!("--ssd-cache: {e}. Delete that directory before the next start"),
    }
}

/// Refuses the file of `--trace-out` if `serve` could not write it, or reads it.
pub fn check_trace(a: &ServeArgs) -> Result<()> {
    let known = a.artifact.as_deref().and_then(|artifact| selfcheck::file(&a.guard.self_check, artifact));
    model::check_trace(&a.engine, [("the artifact", a.artifact.as_deref()), ("--self-check", known.as_deref())])
}

/// Lets the responses out and closes the connections, within [`CLOSE_GRACE`]. Those of the page have less.
async fn close(stop: oneshot::Sender<()>, server: &mut JoinHandle<std::io::Result<()>>, page: Option<&Page>) {
    let _ = stop.send(());
    let page = async {
        match page {
            Some(page) => page.leave().await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        _ = tokio::time::timeout(CLOSE_GRACE, server) => {}
        never = page => match never {},
    }
}

pub fn run(a: ServeArgs) -> Result<u8> {
    let machine = MemInfo::read();
    let reserve = memory::reserve(a.guard.memory_reserve, machine.as_ref().map_or(0, |machine| machine.total));
    let pool = pool_args(&a);
    // What can be known to be wrong is said now, and not when the model has been read.
    let cfg = server_config(&a);
    cfg.validate().map_err(Fail::usage)?;
    dashboard::check(&a)?;
    check_trace(&a).map_err(|f| f.of("--trace-out"))?;
    if a.guard.self_check_record {
        return selfcheck::record(&a, &pool, reserve);
    }
    let artifact = a.artifact.as_deref().expect("clap requires it of serve");
    let bind_failed = |e: std::io::Error| Fail::new(IO, format!("bind {}:{}: {e}", a.host, a.port));
    let socket = take_port(&a.host, a.port).map_err(bind_failed)?;
    let known = selfcheck::find(&a.guard.self_check, artifact)?;
    let mut m = model::open(artifact, &a.engine, &pool, &mut |plan| memory::check(plan, reserve))?;
    // As soon as there is something to count them in, and before the engine has run a step: nothing was counted.
    count_panics(m.engine.telemetry());
    if let Some(ssd) = &m.ssd {
        ssd.set_write_rate(a.guard.ssd_cache_write_rate);
        ssd.retry_every(ROOM_RETRY);
    }
    let guard = guard(&m, &a, selfcheck::answers_for(&m, &a, known)?, reserve);
    // The reference backend may take longer than any limit for a step.
    let stall = a.guard.stall_limit(m.plan.comes_with_use);
    let t_warm = Instant::now();
    if a.warmup {
        warm_up(&m)?;
    }
    let traces = match &a.otlp_endpoint {
        Some(collector) => Some(export_traces(&m, collector.clone())?),
        None => None,
    };
    let cfg = ServerConfig {
        artifact_uuid: m.uuid_hex.clone(),
        residency: m.residency.into(),
        mtp_k: m.engine.info().effective_k(a.engine.mtp_k),
        format: chat_format::of(m.artifact()),
        end_tokens: chat_format::end_tokens(m.artifact()),
        ..cfg
    };
    let state = sparkplug_server::AppState::guarded(guard.clone(), Arc::new(m.tokenizer.clone()), cfg);
    let page = Page::open(&m, &a, &state, machine.map(|machine| machine.available))?;
    let beside = page.as_ref().map_or_else(axum::Router::new, Page::routes);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| Fail::new(UNCLASSIFIED, format!("tokio runtime: {e}")))?;
    let grace = Duration::from_secs(a.shutdown_grace);
    let ended = rt.block_on(async {
        // Until it has passed whoever connects is refused, as if there were no server yet.
        m.startup.self_check_s = check_at_start(&m, &guard, &a, stall).await?;
        let listener = socket.listen(BACKLOG).map_err(bind_failed)?;
        let addr = listener.local_addr().map_err(|e| Fail::new(IO, e.to_string()))?;
        let sig = |kind| signal(kind).map_err(|e| Fail::new(UNCLASSIFIED, format!("signal handler: {e}")));
        let (mut int, mut term) = (sig(SignalKind::interrupt())?, sig(SignalKind::terminate())?);
        // Ready: the warm-up stage is whatever came between the engine and the bound socket.
        m.ready(t_warm.elapsed().as_secs_f64() - m.startup.self_check_s);
        say(format_args!("listening on {addr}"));
        if page.is_some() {
            tracing::info!("dashboard at http://{addr}/dashboard, for {} machine", if a.dashboard_allow_other_machines { "any" } else { "this" });
        }
        m.report_huge_pages();
        let (stop, stopped) = oneshot::channel::<()>();
        // A task of its own: it accepts and answers whatever this one is waiting for.
        let mut server = tokio::spawn(sparkplug_server::serve_with(listener, state, beside, async move {
            let _ = stopped.await;
        }));
        let failed = tokio::select! {
            r = &mut server => return match r {
                Ok(r) => r.map(|()| OK).map_err(|e| Fail::new(IO, format!("server: {e}"))),
                Err(e) => Err(Fail::new(UNCLASSIFIED, format!("server: {e}"))),
            },
            _ = next_signal(&mut int, &mut term) => None,
            fault = m.engine.failed() => Some(engine_failed("the engine failed", &fault)),
            why = doomed(&guard, stall) => Some(device_fault(why)),
            never = check_at_intervals(&guard, a.guard.check_interval()) => match never {},
            never = guard.check_after_faults() => match never {},
            never = watch_parity(&m) => match never {},
        };
        if let Some(failed) = failed {
            // The requests it had are getting their errors: let the responses out, then go.
            close(stop, &mut server, page.as_ref()).await;
            return Err(failed);
        }
        say(format_args!("draining (up to {} s; a second signal exits at once)", grace.as_secs()));
        let grace_ends = Instant::now() + grace;
        guard.close();
        let finish = async {
            tokio::select! {
                () = save(&m, &guard, &a, grace_ends, stall) => {}
                // Nothing of it is worth saving. What has happened is said below.
                _ = guard.condemned() => {}
                _ = m.engine.failed() => {}
                never = guard.check_after_faults() => match never {},
            }
            let ended = match guard.verdict() {
                Some(why) => Err(device_fault(why)),
                None => drain(&m, &guard, grace_ends, stall).await,
            };
            // Only now: until here the server has told whoever came that it is shutting down.
            close(stop, &mut server, page.as_ref()).await;
            ended
        };
        tokio::select! {
            second = next_signal(&mut int, &mut term) => {
                say("second signal: exiting");
                leave((128 + second) as u8);
            }
            ended = finish => ended,
        }
    });
    if let Some(page) = page {
        page.end(rt);
    }
    if guard.is_wrong() {
        forget_what_is_in_doubt(&m, guard.trusted());
    }
    if let Some(t) = traces {
        t.finish(EXPORT_GRACE);
    }
    // The flight record is complete however the server ended; the fault matters more than a record
    // that could not be written.
    let traced = m.finish_trace();
    // What `--backend shadow` compared, however the server ended: the table of `bench --suite parity` and its verdict.
    if let Some(parity) = compared(&m.parity) {
        parity.say();
    }
    if let (Err(f), Some(_)) = (&ended, guard.verdict()) {
        // Its engine hangs, or would only save what is wrong: nobody waits for it.
        f.say();
        leave(f.code);
    }
    let code = ended?;
    traced?;
    say("stopped");
    Ok(code)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use clap::Parser;
    use sparkplug_core::RecipeId;

    use super::*;
    use crate::cli::{Cli, Command};

    /// The page of `/metrics`, once the server on `port` answers.
    fn metrics(port: u16) -> Option<String> {
        let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
        s.write_all(b"GET /metrics HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n").ok()?;
        let mut page = String::new();
        s.set_read_timeout(Some(Duration::from_secs(60))).ok()?;
        s.read_to_string(&mut page).ok()?;
        page.starts_with("HTTP/1.1 200").then_some(page)
    }

    /// A server on `--backend shadow` said nothing of a comparison out of tolerance, while it ran or when it stopped.
    #[test]
    fn a_shadow_server_warns_when_more_comparisons_are_out_of_tolerance() {
        let mut told = 0;
        let mut parity = Parity { launches: 40, ..Default::default() };
        assert_eq!(parity_news(&parity, &mut told), None, "nothing is wrong");
        (parity.failed, parity.failures) = (2, vec!["K13 logits: rel 3.1e-2 > 2.0e-3".into()]);
        let news = parity_news(&parity, &mut told).expect("two are new");
        assert!(news.starts_with("--backend shadow: 2 comparisons out of tolerance, the first: K13 logits: rel 3.1e-2 > 2.0e-3; "), "{news}");
        assert_eq!((parity_news(&parity, &mut told), told), (None, 2), "said once");
        parity.failed = 3;
        assert!(parity_news(&parity, &mut told).is_some_and(|news| news.contains(": 3 comparisons")));
    }

    fn panics(page: &str, place: &str) -> u64 {
        let series = format!("sparkplug_panics_total{{where=\"{place}\"}} ");
        page.lines().find_map(|line| line.strip_prefix(&series)).unwrap_or_else(|| panic!("no {series}in {page}")).trim().parse().unwrap()
    }

    /// `serve` as the program starts it, in this process, until a signal ends it. Nothing in the program called
    /// `sparkplug_diag::count_panics`: `sparkplug_panics_total` stayed at 0 for every panic but the engine's own, and
    /// what a diagnostic bundle is to say of panics was empty.
    #[test]
    fn serve_counts_the_panics_beside_its_engine_and_they_are_printed_as_before() {
        const MESSAGE: &str = "a thread beside the engine gave up";
        // What a panic did before `serve` came: here that counts it, and goes on to what the test harness does.
        static PRINTED: AtomicU64 = AtomicU64::new(0);
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if info.payload().downcast_ref::<&str>() == Some(&MESSAGE) {
                PRINTED.fetch_add(1, Relaxed);
            }
            before(info)
        }));
        let dir = tempfile::tempdir().unwrap();
        let recipe = RecipeId::W25_INT4_MXFP8;
        sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
        let artifact = dir.path().join(format!("tiny-{}.splug", recipe.name()));
        // A free port, and none of those that the system gives to whoever asks for any, as other tests do.
        let mut ports = (0..20_000).map(|n| 10_000 + (std::process::id() + n) % 20_000);
        let port = ports.find(|&port| TcpListener::bind(("127.0.0.1", port as u16)).is_ok()).unwrap().to_string();
        let small = ["--max-context", "1024", "--checkpoint-budget", "64MiB", "--cpu-affinity", "off", "--shutdown-grace", "5"];
        let argv = ["sparkplug", "serve", artifact.to_str().unwrap(), "--host", "127.0.0.1", "--port", &port].into_iter().chain(small);
        let Command::Serve(args) = Cli::try_parse_from(argv).unwrap().command else { unreachable!() };
        let port: u16 = port.parse().unwrap();
        // What this process does on the signals that the server takes for itself, to put it back afterwards.
        // SAFETY: `sigaction` fills in the record it is given, for which zero is a value, and changes nothing.
        let disposition = |signal| unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            assert_eq!(libc::sigaction(signal, std::ptr::null(), &mut old), 0);
            old
        };
        let dispositions = [libc::SIGINT, libc::SIGTERM].map(|signal| (signal, disposition(signal)));
        let server = std::thread::spawn(move || run(args));
        let up = Instant::now() + Duration::from_secs(120);
        let page = loop {
            if let Some(page) = metrics(port) {
                break page;
            }
            assert!(!server.is_finished() && Instant::now() < up, "the server did not come up");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!((panics(&page, "engine"), panics(&page, "http")), (0, 0));
        let background = panics(&page, "background");

        // The runtime's threads have this name. Any other thread is in the background.
        for name in ["tokio-runtime-worker", "sparkplug-test"] {
            let thread = std::thread::Builder::new().name(name.into()).spawn(|| std::panic::panic_any(MESSAGE)).unwrap();
            assert!(thread.join().is_err());
        }
        let page = metrics(port).unwrap();
        assert_eq!((panics(&page, "engine"), panics(&page, "http")), (0, 1), "the engine counts its own");
        // Another test of this binary may panic meanwhile, on a thread of its own name.
        assert!(panics(&page, "background") > background);
        assert_eq!(PRINTED.load(Relaxed), 2, "what a panic did before is still done");
        let noted = sparkplug_diag::panics().last;
        assert!(noted.iter().any(|note| note.place == Where::Http && note.thread == "tokio-runtime-worker" && note.message == MESSAGE), "{noted:?}");

        // SAFETY: the server has its handler for this signal since before it listened, so nothing else happens to the process.
        assert_eq!(unsafe { libc::kill(libc::getpid(), libc::SIGTERM) }, 0);
        let ends = Instant::now() + Duration::from_secs(120);
        while !server.is_finished() {
            assert!(Instant::now() < ends, "the server does not end");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(server.join().unwrap().map_err(|f| f.message), Ok(OK));
        // The runtime leaves its handlers in the process, and nobody would listen to them: a ^C is to end these tests again.
        for (signal, old) in dispositions {
            // SAFETY: the record is the one that `sigaction` filled in above.
            assert_eq!(unsafe { libc::sigaction(signal, &old, std::ptr::null_mut()) }, 0);
        }
    }
}

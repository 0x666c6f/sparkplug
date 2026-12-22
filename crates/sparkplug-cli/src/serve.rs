//! `sparkplug serve` (API_AND_CLI.md §2): start-up against the cold-start budget, the HTTP
//! contract, and the lifecycle of API_AND_CLI.md §1.3 — the first SIGINT or SIGTERM drains (the
//! active requests get `--shutdown-grace` seconds, then are cancelled; what arrives meanwhile is
//! told 503, and the socket closes when the drain is over), the second exits at once with 130 or
//! 143. A fault of the engine ends the process with exit code 9 as soon as the requests it failed
//! are answered: there is no recovery inside the process (ARCHITECTURE.md §7.1), so whatever
//! supervises it has to see it end.
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::EngineError;
use sparkplug_server::{ReasoningEffort, ReasoningField, ServerConfig, StreamGranularity};
use tokio::net::TcpSocket;
use tokio::signal::unix::{signal, Signal, SignalKind};

use crate::chat_format;
use crate::cli::{ReasoningEffortArg, ReasoningFieldArg, ServeArgs, StreamGranularityArg};
use crate::fail::{Fail, Result, DEVICE_FAULT, IO, OK, UNCLASSIFIED, USAGE};
use crate::model::{self, Loaded, PoolArgs};
use crate::wire::drafter::{stated_k, KPolicyArg};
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

/// The end of a server whose engine has failed: exit code 9, which a supervisor restarts. Starts the
/// clock on [`FAULT_EXIT`] as well: closing connections, the flight record and the device's own
/// teardown are done long before it, unless the device that faulted no longer answers.
fn engine_failed(context: &str, e: &EngineError) -> Fail {
    std::thread::spawn(|| {
        std::thread::sleep(FAULT_EXIT);
        eprintln!("sparkplug: the device did not shut down within {} s of its fault", FAULT_EXIT.as_secs());
        std::process::exit(DEVICE_FAULT.into());
    });
    let reason = match e {
        EngineError::Device(m) => m.clone(),
        other => other.to_string(),
    };
    Fail::new(DEVICE_FAULT, format!("{context}: {reason}"))
}

/// `--warmup`: one decode step before ready, so that the first request does not pay for what the
/// device loads lazily. The prompt is one token no request starts with (requests start with
/// `<s>`), so the slot it leaves behind shares no prefix with any of them.
fn warm_up(m: &Loaded) -> Result<()> {
    let t: &dyn Tokenizer = &m.tokenizer;
    let bos = m.engine.info().bos;
    let id = ["<pad>", "</s>", "<unk>"].iter().filter_map(|s| t.special(s)).find(|&id| id != bos).unwrap_or(0);
    let req = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(vec![id], 1) };
    let mut g = m.engine.submit(req).map_err(|e| Fail::new(USAGE, format!("warm-up step: {e}")))?;
    loop {
        match g.next_blocking() {
            Some(Event::Finished { .. }) => return Ok(()),
            Some(Event::Failed(e)) => return Err(engine_failed("warm-up step", &e)),
            Some(_) => {}
            None => return Err(engine_failed("warm-up step", &EngineError::Stopped)),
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
        git_sha: env!("SPARKPLUG_GIT_SHA").into(),
        tcp_nodelay: !a.no_tcp_nodelay,
        max_concurrency: a.max_concurrency,
        default_temperature: a.default_temperature,
        default_top_p: a.default_top_p,
        default_min_p: a.default_min_p,
        default_reasoning_effort: Some(match a.default_reasoning_effort {
            ReasoningEffortArg::None => ReasoningEffort::None,
            ReasoningEffortArg::Low => ReasoningEffort::Low,
            ReasoningEffortArg::High => ReasoningEffort::High,
            ReasoningEffortArg::Max => ReasoningEffort::Max,
        }),
        reasoning_field: match a.reasoning_field {
            ReasoningFieldArg::Reasoning => ReasoningField::Reasoning,
            ReasoningFieldArg::ReasoningContent => ReasoningField::ReasoningContent,
            ReasoningFieldArg::Both => ReasoningField::Both,
        },
        stream_granularity: match a.stream_granularity {
            StreamGranularityArg::Step => StreamGranularity::Step,
            StreamGranularityArg::Token => StreamGranularity::Token,
        },
        strict_requests: a.strict_requests,
        client_timeout: (a.client_timeout > 0).then(|| Duration::from_secs(a.client_timeout)),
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

pub fn run(a: ServeArgs) -> Result<u8> {
    let pool = PoolArgs {
        slots: a.slots.unwrap_or(a.max_concurrency),
        max_concurrency: a.max_concurrency,
        checkpoint_budget: a.checkpoint_budget,
        turn_keep: a.turn_keep,
        anchor_interval: a.anchor_interval,
        fork_threshold: a.fork_threshold,
        queue_capacity: a.queue_capacity,
        max_prefill_rows: a.max_prefill_rows,
        interleaved_prefill_rows: a.interleaved_prefill_rows,
        k_policy: KPolicyArg::Auto,
        profile: false,
        verify_payload: a.verify_payload,
    };
    // What can be known to be wrong is said now, and not when the model has been read.
    let cfg = server_config(&a);
    cfg.validate().map_err(Fail::usage)?;
    if let Some(trace) = &a.engine.trace_out {
        let writable = std::fs::OpenOptions::new().append(true).create(true).open(trace);
        writable.map_err(|e| Fail::new(IO, format!("--trace-out {}: {e}", trace.display())))?;
    }
    let bind_failed = |e: std::io::Error| Fail::new(IO, format!("bind {}:{}: {e}", a.host, a.port));
    let socket = take_port(&a.host, a.port).map_err(bind_failed)?;
    let artifact = a.artifact.as_deref().expect("clap requires it of serve");
    let mut m = model::open(artifact, &a.engine, &pool)?;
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
        mtp_k: stated_k(m.engine.config(), m.engine.info().effective_k(a.engine.mtp_k)),
        format: chat_format::of(m.artifact()),
        end_tokens: chat_format::end_tokens(m.artifact()),
        ..cfg
    };
    let state = sparkplug_server::AppState::new(m.engine.clone(), Arc::new(m.tokenizer.clone()), cfg);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| Fail::new(UNCLASSIFIED, format!("tokio runtime: {e}")))?;
    let grace = Duration::from_secs(a.shutdown_grace);
    let ended = rt.block_on(async {
        // Until here whoever connects is refused, as if there were no server yet.
        let listener = socket.listen(BACKLOG).map_err(bind_failed)?;
        let addr = listener.local_addr().map_err(|e| Fail::new(IO, e.to_string()))?;
        let sig = |kind| signal(kind).map_err(|e| Fail::new(UNCLASSIFIED, format!("signal handler: {e}")));
        let (mut int, mut term) = (sig(SignalKind::interrupt())?, sig(SignalKind::terminate())?);
        // Ready: the warm-up stage is whatever came between the engine and the bound socket.
        m.ready(t_warm.elapsed().as_secs_f64());
        eprintln!("listening on {addr}");
        m.report_huge_pages();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        // A task of its own: it accepts and answers whatever this one is waiting for.
        let mut server = tokio::spawn(sparkplug_server::serve(listener, state, async move {
            let _ = stopped.await;
        }));
        tokio::select! {
            r = &mut server => return match r {
                Ok(r) => r.map(|()| OK).map_err(|e| Fail::new(IO, format!("server: {e}"))),
                Err(e) => Err(Fail::new(UNCLASSIFIED, format!("server: {e}"))),
            },
            _ = next_signal(&mut int, &mut term) => {}
            fault = m.engine.failed() => {
                // The requests it had are getting their errors: let the responses out, then go.
                let failed = engine_failed("the engine failed", &fault);
                let _ = stop.send(());
                let _ = tokio::time::timeout(CLOSE_GRACE, &mut server).await;
                return Err(failed);
            }
        }
        eprintln!("draining (up to {} s; a second signal exits at once)", grace.as_secs());
        let engine = m.engine.clone();
        let drained = tokio::task::spawn_blocking(move || engine.drain(grace));
        let finish = async {
            let d = drained.await;
            // Only now: until here the server has told whoever came that it is shutting down.
            let _ = stop.send(());
            let _ = tokio::time::timeout(CLOSE_GRACE, &mut server).await;
            d
        };
        tokio::select! {
            second = next_signal(&mut int, &mut term) => {
                eprintln!("second signal: exiting");
                std::process::exit(128 + second);
            }
            d = finish => match d {
                Ok(Ok(())) => Ok(OK),
                Ok(Err(fault)) => Err(engine_failed("the engine failed while draining", &fault)),
                Err(e) => Err(Fail::new(UNCLASSIFIED, format!("drain: {e}"))),
            },
        }
    });
    if let Some(t) = traces {
        t.finish(EXPORT_GRACE);
    }
    // The flight record is complete however the server ended; the fault matters more than a record
    // that could not be written.
    let traced = m.finish_trace();
    let code = ended?;
    traced?;
    eprintln!("stopped");
    Ok(code)
}

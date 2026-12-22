//! `sparkplug serve` (API_AND_CLI.md §2): start-up against the cold-start budget, the HTTP
//! contract, and the lifecycle of API_AND_CLI.md §1.3 — the first SIGINT or SIGTERM drains (the
//! active requests get `--shutdown-grace` seconds, then are cancelled; what arrives meanwhile is
//! told 503, and the socket closes when the drain is over), the second exits at once with 130 or
//! 143. A fault of the engine ends the process with exit code 9 as soon as the requests it failed
//! are answered: there is no recovery inside the process (ARCHITECTURE.md §7.1), so whatever
//! supervises it has to see it end.
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::EngineError;
use sparkplug_server::{ReasoningEffort, ReasoningField, StreamGranularity};
use tokio::signal::unix::{signal, Signal, SignalKind};

use crate::cli::{ReasoningEffortArg, ReasoningFieldArg, ServeArgs, StreamGranularityArg};
use crate::fail::{Fail, Result, DEVICE_FAULT, IO, OK, UNCLASSIFIED, USAGE};
use crate::model::{self, Loaded, PoolArgs};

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
        profile: false,
        verify_payload: a.verify_payload,
    };
    let mut m = model::open(&a.artifact, &a.engine, &pool)?;
    let t_warm = Instant::now();
    if a.warmup {
        warm_up(&m)?;
    }
    let cfg = sparkplug_server::ServerConfig {
        served_model_names: a.served_model_name.clone(),
        api_key: a.api_key.clone(),
        max_body_bytes: a.max_body_bytes as usize,
        artifact_uuid: m.uuid_hex.clone(),
        residency: m.residency.into(),
        mtp_k: m.engine.info().effective_k(a.engine.mtp_k),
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
        ..sparkplug_server::ServerConfig::default()
    };
    let state = sparkplug_server::AppState::new(m.engine.clone(), Arc::new(m.tokenizer.clone()), cfg);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| Fail::new(UNCLASSIFIED, format!("tokio runtime: {e}")))?;
    let grace = Duration::from_secs(a.shutdown_grace);
    let ended = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port)).await.map_err(|e| Fail::new(IO, format!("bind {}:{}: {e}", a.host, a.port)))?;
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
    // The flight record is complete however the server ended; the fault matters more than a record
    // that could not be written.
    let traced = m.finish_trace();
    let code = ended?;
    traced?;
    eprintln!("stopped");
    Ok(code)
}

//! `sparkplug serve` (API_AND_CLI.md §2).
use std::sync::Arc;

use sparkplug_server::{ReasoningEffort, ReasoningField, StreamGranularity};

use crate::cli::{ReasoningEffortArg, ReasoningFieldArg, ServeArgs, StreamGranularityArg};
use crate::fail::{Fail, Result, IO, OK, UNCLASSIFIED};
use crate::model::{self, PoolArgs};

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
        profile: false,
    };
    let mut m = model::open(&a.artifact, &a.engine, &pool)?;
    let cfg = sparkplug_server::ServerConfig {
        served_model_names: a.served_model_name.clone(),
        api_key: a.api_key.clone(),
        max_body_bytes: a.max_body_bytes as usize,
        artifact_uuid: m.uuid_hex.clone(),
        residency: m.residency.into(),
        mtp_k: 0,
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
        ..sparkplug_server::ServerConfig::default()
    };
    let state = sparkplug_server::AppState::new(m.engine.clone(), Arc::new(m.tokenizer.clone()), cfg);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| Fail::new(UNCLASSIFIED, format!("tokio runtime: {e}")))?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port)).await.map_err(|e| Fail::new(IO, format!("bind {}:{}: {e}", a.host, a.port)))?;
        let addr = listener.local_addr().map_err(|e| Fail::new(IO, e.to_string()))?;
        eprintln!("listening on {addr}");
        let shutdown = async {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async { match term.as_mut() { Some(t) => { t.recv().await; } None => std::future::pending::<()>().await } } => {}
            }
            eprintln!("draining");
        };
        sparkplug_server::serve(listener, state, shutdown).await.map_err(|e| Fail::new(IO, format!("server: {e}")))
    })?;
    m.finish_trace()?;
    Ok(OK)
}

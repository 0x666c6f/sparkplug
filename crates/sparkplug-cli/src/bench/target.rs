//! What a suite measures — the in-process engine or a server behind `--url` — and one generation
//! against it, timed the same way on both: wall time from the request to its end, time to the
//! first token, and the gap between consecutive events as the client sees them.
use std::array;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use serde_json::{json, Value};
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest};
use sparkplug_core::ids::TokenId;
use sparkplug_core::telemetry::{GapTracker, Quantiles, Telemetry, MTP_POSITIONS};
use sparkplug_core::SamplingParams;

use super::http::{Endpoint, HttpError, SseEnd};
use super::k::K;
use super::report::TargetInfo;
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, IO, UNCLASSIFIED, USAGE};
use crate::model::{next_event, Loaded};
use crate::run::failed;

/// The default user message of the decode suite.
pub const BENCH_PROMPT: &str = "Write a detailed, step-by-step explanation of how a hybrid state-space and attention language model \
generates text one token at a time, including what is cached between steps and why.";

/// The model card's `min_p`, applied when a suite samples.
pub const DEFAULT_MIN_P: f32 = 0.005;

/// The benchmark prompt and where it came from: `--prompt`, `--prompt-file`, or the built-in text.
pub fn bench_prompt(a: &BenchArgs) -> Result<(String, String)> {
    match (&a.prompt, &a.prompt_file) {
        (Some(p), _) => Ok((p.clone(), "flag".into())),
        (None, Some(f)) => {
            let text = std::fs::read_to_string(f).map_err(|e| Fail::new(IO, format!("--prompt-file {}: {e}", f.display())))?;
            Ok((text, format!("file:{}", f.display())))
        }
        (None, None) => Ok((BENCH_PROMPT.to_string(), "builtin".into())),
    }
}

/// The first 16 hex digits of a text's BLAKE3: two reports name the same prompt or visibly do not.
pub fn fingerprint(text: &str) -> String {
    sparkplug_format::checksum::hex(&sparkplug_format::checksum::blake3(text.as_bytes())[..8])
}

pub fn local_info(m: &Loaded, artifact: &Path) -> TargetInfo {
    let backend = m.engine.info().backend.clone();
    let served = m.engine.info().runtime_profile;
    TargetInfo {
        kind: "local",
        judged: !backend.starts_with("reference"),
        backend,
        residency: Some(m.residency.to_string()),
        artifact_path: Some(artifact.display().to_string()),
        artifact_uuid: Some(m.uuid_hex.clone()),
        arch: Some(m.artifact_kind.0.to_string()),
        recipe: Some(m.artifact_kind.1.clone()),
        url: None,
        model: None,
        runtime_profile: Some(served.resolved.name().to_string()),
        runtime_profile_requested: Some(served.requested.name().to_string()),
        git_sha: None,
    }
}

/// A server behind `--url`.
pub struct Remote {
    pub ep: Endpoint,
    pub model: String,
    pub info: TargetInfo,
    /// `max_model_len`, when the server says.
    pub max_context: Option<u64>,
    /// `x_sparkplug.mtp_k`: the K a sparkplug server runs a request at that names none, or `auto` where
    /// its engine chooses. `None` for any other server.
    pub k: Option<K>,
    /// It names itself a sparkplug server (`x_sparkplug`): it knows `ignore_eos`, and the first event of its stream,
    /// which has the role and no text, comes with the first token.
    pub sparkplug: bool,
    /// How long one request may stay silent.
    pub timeout: Duration,
    /// `x_sparkplug.max_concurrency`: requests that a sparkplug server decodes at once.
    pub max_concurrency: Option<u64>,
}

fn remote_fail(url: &str, e: HttpError) -> Fail {
    let code = match &e {
        HttpError::Connect(_) | HttpError::Io(_) => IO,
        HttpError::Status { status: 401, .. } => USAGE,
        _ => UNCLASSIFIED,
    };
    Fail::new(code, format!("bench --url {url}: {e}"))
}

impl Remote {
    /// Asks `/v1/models` which model to measure and, of a sparkplug server, what it runs.
    pub fn connect(a: &BenchArgs) -> Result<Remote> {
        let url = a.url.as_deref().ok_or_else(|| Fail::usage("bench needs --url here"))?;
        let ep = Endpoint::parse(url, a.api_key.clone()).map_err(|e| Fail::usage(format!("--url {e}")))?;
        let r = ep.get("/v1/models", Duration::from_secs(10)).map_err(|e| remote_fail(&ep.url(), e))?;
        if r.status != 200 {
            return Err(remote_fail(&ep.url(), HttpError::Status { status: r.status, body: r.text() }));
        }
        let v: Value =
            serde_json::from_slice(&r.body).map_err(|e| Fail::new(UNCLASSIFIED, format!("bench --url {}: /v1/models is not JSON: {e}", ep.url())))?;
        let empty = vec![];
        let data = v["data"].as_array().unwrap_or(&empty);
        let names: Vec<&str> = data.iter().filter_map(|d| d["id"].as_str()).collect();
        let entry = match &a.model {
            Some(name) => {
                data.iter().find(|d| d["id"] == name.as_str()).ok_or_else(|| Fail::usage(format!("--model {name}: {} serves {names:?}", ep.url())))?
            }
            None => data.first().ok_or_else(|| Fail::new(UNCLASSIFIED, format!("bench --url {}: /v1/models lists no model", ep.url())))?,
        };
        let model = entry["id"].as_str().unwrap_or_default().to_string();
        let x = &entry["x_sparkplug"];
        let text = |k: &str| x[k].as_str().map(str::to_string);
        let residency = text("residency");
        // The reference backend has one residency, and no other backend has it.
        let reference = residency.as_deref() == Some("host");
        let backend = match (x.is_object(), reference) {
            (true, true) => "reference (CPU FP32), over HTTP",
            (true, false) => "sparkplug, over HTTP",
            (false, _) => "external server, over HTTP",
        };
        let info = TargetInfo {
            kind: "url",
            backend: backend.into(),
            residency,
            artifact_path: None,
            artifact_uuid: text("artifact_uuid"),
            arch: text("arch"),
            recipe: text("recipe"),
            url: Some(ep.url()),
            model: Some(model.clone()),
            runtime_profile: text("runtime_profile"),
            runtime_profile_requested: text("runtime_profile_requested"),
            git_sha: None,
            judged: !reference,
        };
        let sparkplug = x.is_object();
        let (max_context, k, timeout) = (entry["max_model_len"].as_u64(), K::from_json(&x["mtp_k"]), Duration::from_secs(600));
        let max_concurrency = x["max_concurrency"].as_u64();
        let mut server = Remote { ep, model, info, max_context, k, sparkplug, timeout, max_concurrency };
        if sparkplug {
            server.info.git_sha = server.metrics().as_deref().and_then(built_from);
        }
        Ok(server)
    }

    /// Whether a request to this server can run at `k`.
    pub fn takes(&self, k: K) -> Result<()> {
        let why = match (k, self.k) {
            (K::Fixed(_), Some(_)) | (K::Auto, Some(K::Auto)) => return Ok(()),
            (K::Fixed(_), None) => "only a sparkplug server takes a K from a request".to_string(),
            (K::Auto, own) => format!("the server does not choose K: a request that names none runs at K = {}", super::k::show(own)),
        };
        Err(Fail::usage(format!("{} on {}: {why}", super::k::AXIS, self.ep.url())))
    }

    /// The Prometheus exposition, if the server has one.
    pub fn metrics(&self) -> Option<String> {
        self.ep.get("/metrics", Duration::from_secs(10)).ok().filter(|r| r.status == 200).map(|r| r.text())
    }

    pub fn fail(&self, e: HttpError) -> Fail {
        remote_fail(&self.ep.url(), e)
    }
}

/// The commit in a sparkplug server's `/metrics`, if it knows its own.
fn built_from(metrics: &str) -> Option<String> {
    let labels = metrics.lines().find_map(|l| l.strip_prefix("sparkplug_build_info{"))?;
    let sha = labels.split_once("git_sha=\"")?.1.split('"').next()?;
    (sha != "unknown").then(|| sha.to_string())
}

/// The value of one series (name and labels as exposed) in a Prometheus exposition.
pub fn metric(text: &str, series: &str) -> Option<f64> {
    text.lines().find_map(|l| l.strip_prefix(series)?.strip_prefix(' ')?.trim().parse().ok())
}

/// The decode steps of a run, and the drafts verified and accepted in them, by position in the step: a
/// server's between two scrapes of its `/metrics`, or an engine's since it opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drafts {
    pub steps: u64,
    pub drafted: [u64; MTP_POSITIONS],
    pub accepted: [u64; MTP_POSITIONS],
}

impl Drafts {
    /// `None` for an engine that took no step, or whose telemetry is off.
    pub fn of(tel: &Telemetry) -> Option<Drafts> {
        let steps = tel.decode_step.snapshot().count;
        (steps > 0).then(|| Drafts { steps, drafted: array::from_fn(|p| tel.mtp_drafted(p)), accepted: array::from_fn(|p| tel.mtp_accepted(p)) })
    }

    pub fn per_step(&self) -> f64 {
        self.drafted.iter().sum::<u64>() as f64 / self.steps as f64
    }

    /// The K the steps ran at: the furthest position that was drafted.
    pub fn k(&self) -> u8 {
        self.drafted.iter().rposition(|n| *n > 0).map_or(0, |p| p as u8 + 1)
    }

    /// Up to the furthest position that was drafted, and the first two in every report.
    pub fn to_json(self) -> Value {
        let n = usize::from(self.k()).max(2);
        let rate = |p: usize| if self.drafted[p] > 0 { json!(self.accepted[p] as f64 / self.drafted[p] as f64) } else { Value::Null };
        json!({"steps": self.steps, "drafted": self.drafted[..n], "accepted": self.accepted[..n],
               "acceptance_by_position": (0..n).map(rate).collect::<Vec<_>>(), "drafts_per_step": self.per_step()})
    }
}

/// `None` for a server that does not count its steps: without telemetry a sparkplug server still
/// exports these series, and they stand still.
pub fn drafts_between(before: Option<&str>, after: Option<&str>) -> Option<Drafts> {
    let (before, after) = (before?, after?);
    let count = |series: &str| Some((metric(after, series)? - metric(before, series).unwrap_or(0.0)).max(0.0) as u64);
    let steps = count("sparkplug_decode_step_seconds_count").filter(|n| *n > 0)?;
    let by_position = |what: &str| {
        let at = |p: usize| count(&format!("sparkplug_mtp_{what}_total{{position=\"{p}\"}}"));
        at(0)?;
        // An older server counts fewer positions: it drafts no further than those.
        Some(array::from_fn(|p| at(p).unwrap_or(0)))
    };
    Some(Drafts { steps, drafted: by_position("drafted")?, accepted: by_position("accepted")? })
}

/// The experts a row of a decode step went to in a MoE block of the trunk, on average: the routes its routers kept
/// over the rows they routed (`router_routes_total` ÷ `router_rows_total`). `None` where no row was counted: the
/// telemetry is off, the model has no routed experts, or no step ran.
pub fn mean_active_k(routes: u64, rows: u64) -> Option<f64> {
    (rows > 0).then(|| routes as f64 / rows as f64)
}

/// [`mean_active_k`] of the steps a server ran between two scrapes of its `/metrics`; `None` for one that does
/// not count its routes.
pub fn mean_active_k_between(before: Option<&str>, after: Option<&str>) -> Option<f64> {
    let (before, after) = (before?, after?);
    let count = |series: &str| Some((metric(after, series)? - metric(before, series).unwrap_or(0.0)).max(0.0) as u64);
    mean_active_k(count("sparkplug_router_routes_total")?, count("sparkplug_router_rows_total")?)
}

/// The tokens a decode step committed on average between two scrapes. What a server exports is the mean over all the
/// steps it ever ran (`mean_accepted_tokens`), those of other requests included.
pub fn mean_a_between(before: Option<&str>, after: Option<&str>) -> Option<f64> {
    let of = |text: &str| Some((metric(text, "sparkplug_mean_accepted_tokens")?, metric(text, "sparkplug_decode_step_seconds_count")?));
    let ((mean, steps), (mean_before, steps_before)) = (of(after?)?, before.and_then(of).unwrap_or_default());
    (steps > steps_before).then(|| (mean * steps - mean_before * steps_before) / (steps - steps_before))
}

/// The modes of the requests a server finished between two scrapes of its `/metrics`, each once; none
/// for a server that does not count requests by mode.
pub fn modes_between(before: Option<&str>, after: Option<&str>) -> Vec<String> {
    let (Some(b), Some(a)) = (before, after) else { return vec![] };
    let ran = |m: &&str| {
        let series = format!("sparkplug_requests_by_mode_total{{mode=\"{m}\"}}");
        metric(a, &series).unwrap_or(0.0) > metric(b, &series).unwrap_or(0.0)
    };
    ["lossless_k0", "speculative", "lossy"].into_iter().filter(ran).map(String::from).collect()
}

/// The one tag of a run: its mode, `mixed` for several, `external` for a target that does not say.
pub fn mode_of(modes: &[String]) -> String {
    match modes {
        [] => "external".into(),
        [one] => one.clone(),
        _ => "mixed".into(),
    }
}

/// [`mode_of`] the requests between two scrapes.
pub fn mode_between(before: Option<&str>, after: Option<&str>) -> String {
    mode_of(&modes_between(before, after))
}

/// One generation, as the client timed it and as the target described it.
#[derive(Debug, Clone, Default)]
pub struct Pass {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub ttft_s: f64,
    /// No event of a stream over HTTP said when the first token came, as when all it had was a token without text:
    /// `ttft_s` is then the time to the end of the answer.
    pub ttft_unseen: bool,
    pub total_s: f64,
    /// Client-side gap between consecutive token events, µs.
    pub gap: Quantiles,
    /// Engine-side inter-token latency, µs (in-process only).
    pub itl: Option<Quantiles>,
    pub mode: Option<String>,
    pub mean_a: Option<f64>,
    pub cache: Option<String>,
    pub finish: String,
    /// Engine-side prefill and queue wait, seconds (in-process only).
    pub prefill_s: Option<f64>,
    pub queue_wait_s: Option<f64>,
    /// False when a server sent no usage: the token counts are then the events seen.
    pub counted: bool,
    /// Programs whose tokens the host sampled — a request K14 does not sample, or a step it
    /// handed back (in-process only).
    pub host_steps: Option<u64>,
    /// Step graphs captured during the pass, the time their captures took (µs) and the programs
    /// that ran as the replay of a graph (in-process only).
    pub graphs: Option<(u64, u64, u64)>,
    pub decode_evidence: Option<DecodeEvidence>,
}

#[derive(Debug, Clone)]
pub struct DecodeEvidence {
    pub ids: Vec<TokenId>,
    pub window_unix_ns: [Option<u64>; 2],
}

fn unix_ns() -> Option<u64> {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).ok()?.as_nanos().try_into().ok()
}

impl Pass {
    /// Tokens ÷ wall time, as the baseline's harness computes it.
    pub fn tok_s_incl_ttft(&self) -> f64 {
        if self.total_s > 0.0 {
            self.completion_tokens as f64 / self.total_s
        } else {
            0.0
        }
    }

    /// Tokens after the first ÷ time after the first.
    pub fn decode_tok_s(&self) -> f64 {
        let decode_s = self.total_s - self.ttft_s;
        if decode_s > 0.0 {
            self.completion_tokens.saturating_sub(1) as f64 / decode_s
        } else {
            0.0
        }
    }
}

pub fn quantiles_json(q: &Quantiles) -> Value {
    json!({"count": q.count, "p50": q.p50, "p95": q.p95, "p99": q.p99, "max": q.max, "mean": q.mean})
}

/// Greedy at temperature 0; otherwise the model card's sampling with the given seed.
pub fn sampling(temperature: f32, seed: u64) -> SamplingParams {
    if temperature > 0.0 {
        SamplingParams { temperature, min_p: DEFAULT_MIN_P, seed, ..SamplingParams::greedy() }
    } else {
        SamplingParams::greedy()
    }
}

/// One request through the in-process engine. `ignore_eos`: every pass emits exactly `max_tokens`.
pub fn generate_local(m: &Loaded, prompt: &[TokenId], max_tokens: u32, temperature: f32, seed: u64) -> Result<Pass> {
    generate_local_with_evidence(m, prompt, max_tokens, temperature, seed, false)
}

pub fn generate_local_with_evidence(m: &Loaded, prompt: &[TokenId], max_tokens: u32, temperature: f32, seed: u64, record: bool) -> Result<Pass> {
    let mut ids_observed = record.then(|| Vec::with_capacity(max_tokens.min(256) as usize));
    let mut first_ns = None;
    let req = GenerateRequest { ignore_eos: true, sampling: sampling(temperature, seed), ..GenerateRequest::greedy(prompt.to_vec(), max_tokens) };
    let before = m.engine.stats();
    let host_before = before.host_sampler_steps;
    let t0 = Instant::now();
    let mut g = m.engine.submit(req)?;
    let (mut gaps, mut ttft, mut n, mut cached) = (GapTracker::new(), None, 0u64, 0u32);
    let (reason, t) = loop {
        match next_event(g.next_blocking()) {
            Event::Started { cached_tokens, .. } => cached = cached_tokens,
            Event::Tokens { ids, .. } => {
                gaps.event();
                ttft.get_or_insert_with(|| {
                    if record {
                        first_ns = unix_ns();
                    }
                    t0.elapsed()
                });
                if let Some(recorded) = &mut ids_observed {
                    recorded.extend_from_slice(&ids);
                }
                n += ids.len() as u64;
            }
            Event::Finished { reason, timings, .. } => break (reason, timings),
            Event::Failed(e) => return Err(failed(&e)),
        }
    };
    let total_s = t0.elapsed().as_secs_f64();
    let decode_evidence = ids_observed.map(|ids| DecodeEvidence { ids, window_unix_ns: [first_ns, unix_ns()] });
    let after = m.engine.stats();
    Ok(Pass {
        prompt_tokens: prompt.len() as u64,
        cached_tokens: cached as u64,
        completion_tokens: n,
        ttft_s: ttft.map_or(total_s, |d| d.as_secs_f64()),
        decode_evidence,
        ttft_unseen: false,
        total_s,
        gap: gaps.summary(),
        itl: Some(t.itl),
        mode: Some(t.mode.name().to_string()),
        mean_a: Some(t.mean_a),
        cache: Some(t.cache.name().to_string()),
        finish: match reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
        .into(),
        prefill_s: Some(t.prefill.as_secs_f64()),
        queue_wait_s: Some(t.queue_wait.as_secs_f64()),
        counted: true,
        host_steps: Some(after.host_sampler_steps - host_before),
        graphs: Some((after.step_graphs - before.step_graphs, after.graph_capture_us - before.graph_capture_us, after.graph_programs - before.graph_programs)),
    })
}

/// Whether a streamed delta carries generated text: content, reasoning or a tool call. The role
/// chunk does not — some servers send it before the first token exists. A sparkplug server sends it with
/// that token ([`Remote::sparkplug`]).
pub fn delta_has_text(delta: &Value) -> bool {
    ["content", "reasoning", "reasoning_content"].iter().any(|k| delta[*k].as_str().is_some_and(|s| !s.is_empty()))
        || delta["tool_calls"].as_array().is_some_and(|a| !a.is_empty())
}

/// One streamed chat completion over HTTP, with usage. It asks for `k`, where that is a number: the
/// server's own K, or its engine's choice, is what a request gets that names none. A sparkplug server is asked
/// for `ignore_eos` as well, as the engine in process is: others may not know the field.
///
/// The first token of a model that reasons is a mark without text. A sparkplug server says all the same when it
/// comes, by its role chunk. Of any other one the first event with text is the first that is certain.
pub fn generate_remote(r: &Remote, user: &str, max_tokens: u32, temperature: f32, seed: u64, k: Option<K>) -> Result<Pass> {
    let mut body = json!({
        "model": r.model, "messages": [{"role": "user", "content": user}], "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
    });
    if let Some(k) = k.and_then(K::field) {
        body["x_mtp_k"] = json!(k);
    }
    if r.sparkplug {
        body["ignore_eos"] = json!(true);
    }
    stream_remote(r, body, &mut |_, _| true)
}

/// Streams the chat completion of `body`. `on_text` gets every delta that carries text and when it arrived; once it
/// returns `false` the client hangs up, and `finish` is `cancelled`.
pub fn stream_remote(r: &Remote, mut body: Value, on_text: &mut dyn FnMut(&Value, Instant) -> bool) -> Result<Pass> {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let (mut gaps, mut ttft, mut events, mut usage, mut finish, mut bad) = (GapTracker::new(), None, 0u64, None, None, None);
    let t0 = Instant::now();
    let end =
        r.ep.post_sse("/v1/chat/completions", &body.to_string(), r.timeout, &mut |data, at| {
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                bad = Some(format!("an event that is not JSON: {}", data.chars().take(120).collect::<String>()));
                return false;
            };
            if let Some(e) = v.get("error") {
                bad = Some(format!("the stream carried an error: {e}"));
                return false;
            }
            if v["usage"].is_object() {
                usage = Some(v["usage"].clone());
            }
            if let Some(c) = v["choices"].get(0) {
                if let Some(f) = c["finish_reason"].as_str() {
                    finish = Some(f.to_string());
                }
                if r.sparkplug && c["delta"]["role"].is_string() {
                    ttft.get_or_insert_with(|| at.duration_since(t0));
                }
                if delta_has_text(&c["delta"]) {
                    gaps.event_at(at);
                    ttft.get_or_insert_with(|| at.duration_since(t0));
                    events += 1;
                    return on_text(&c["delta"], at);
                }
            }
            true
        })
        .map_err(|e| r.fail(e))?;
    let total_s = t0.elapsed().as_secs_f64();
    if let Some(b) = bad {
        return Err(Fail::new(UNCLASSIFIED, format!("bench --url {}: {b}", r.ep.url())));
    }
    match end {
        SseEnd::Done => {}
        SseEnd::HungUp => finish = Some("cancelled".into()),
        SseEnd::Closed => return Err(Fail::new(UNCLASSIFIED, format!("bench --url {}: the stream ended without [DONE]", r.ep.url()))),
    }
    let u = usage.unwrap_or(Value::Null);
    Ok(Pass {
        prompt_tokens: u["prompt_tokens"].as_u64().unwrap_or(0),
        cached_tokens: u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0),
        completion_tokens: u["completion_tokens"].as_u64().unwrap_or(events),
        ttft_s: ttft.map_or(total_s, |d: Duration| d.as_secs_f64()),
        ttft_unseen: ttft.is_none(),
        total_s,
        gap: gaps.summary(),
        finish: finish.unwrap_or_else(|| "unknown".into()),
        counted: u.is_object(),
        ..Pass::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_of_a_remote_run_is_read_from_the_request_counters() {
        let scrape = |k0: u64, spec: u64| {
            format!(
                "# TYPE sparkplug_requests_by_mode_total counter\nsparkplug_requests_by_mode_total{{mode=\"lossless_k0\"}} {k0}\n\
                 sparkplug_requests_by_mode_total{{mode=\"speculative\"}} {spec}\nsparkplug_requests_by_mode_total{{mode=\"lossy\"}} 0\n"
            )
        };
        assert_eq!(metric(&scrape(3, 0), "sparkplug_requests_by_mode_total{mode=\"lossless_k0\"}"), Some(3.0));
        assert_eq!(metric(&scrape(3, 0), "sparkplug_requests_by_mode_total"), None, "a series is named with its labels");
        assert_eq!(mode_between(Some(&scrape(3, 0)), Some(&scrape(9, 0))), "lossless_k0");
        assert_eq!(mode_between(Some(&scrape(3, 1)), Some(&scrape(3, 7))), "speculative");
        assert_eq!(mode_between(Some(&scrape(3, 1)), Some(&scrape(4, 7))), "mixed");
        assert_eq!(mode_between(Some(&scrape(3, 1)), Some(&scrape(3, 1))), "external", "nothing counted: not a server that says");
        assert_eq!(mode_between(None, Some(&scrape(1, 1))), "external");
        assert_eq!(modes_between(Some(&scrape(3, 1)), Some(&scrape(4, 7))), ["lossless_k0", "speculative"], "what is mixed is not lost");
    }

    #[test]
    fn mean_a_is_of_the_steps_between_two_scrapes_and_not_of_the_servers_life() {
        let scrape = |mean: f64, steps: u64| format!("sparkplug_mean_accepted_tokens {mean}\nsparkplug_decode_step_seconds_count {steps}\n");
        let between = |before: &str, after: &str| mean_a_between(Some(before), Some(after));
        // 9,000 steps of one token, then 1,000 of 2.5.
        let of = between(&scrape(1.0, 9_000), &scrape(1.15, 10_000)).unwrap();
        assert!((of - 2.5).abs() < 1e-9, "{of}");
        assert_eq!(between("", &scrape(2.25, 100)), Some(2.25), "a server that had counted nothing yet");
        assert_eq!(between(&scrape(2.25, 100), &scrape(2.25, 100)), None, "no step ran");
        assert_eq!((between("", ""), mean_a_between(None, None)), (None, None));
    }

    #[test]
    fn mean_active_k_is_routes_over_rows_of_what_ran_between_two_scrapes() {
        assert_eq!((mean_active_k(0, 0), mean_active_k(7, 0)), (None, None), "no row was routed");
        assert_eq!((mean_active_k(0, 4), mean_active_k(34, 4)), (Some(0.0), Some(8.5)));
        let scrape = |routes: u64, rows: u64| format!("sparkplug_router_routes_total {routes}\nsparkplug_router_rows_total {rows}\n");
        let between = |before: &str, after: &str| mean_active_k_between(Some(before), Some(after));
        assert_eq!(between(&scrape(1000, 100), &scrape(1070, 110)), Some(7.0), "of these steps, not of all the server ever ran");
        assert_eq!(between("", &scrape(84, 12)), Some(7.0), "a server that had counted nothing yet");
        assert_eq!(between(&scrape(84, 12), &scrape(84, 12)), None, "the counters stood still");
        assert_eq!(between(&scrape(84, 12), "sparkplug_router_rows_total 20\n"), None, "an older server");
        assert_eq!((mean_active_k_between(None, Some(&scrape(84, 12))), mean_active_k_between(Some(""), None)), (None, None));
    }

    #[test]
    fn the_k_of_a_remote_run_is_read_from_the_draft_counters() {
        let scrape = |steps: u64, drafted: &[u64], accepted: &[u64]| {
            let line = |what: &str, p: usize, n: u64| format!("sparkplug_mtp_{what}_total{{position=\"{p}\"}} {n}\n");
            let drafts: String = (0..drafted.len()).map(|p| line("drafted", p, drafted[p]) + &line("accepted", p, accepted[p])).collect();
            format!("sparkplug_decode_step_seconds_count {steps}\n{drafts}")
        };
        let ran = |before: &str, after: &str| drafts_between(Some(before), Some(after));
        let two = ran(&scrape(10, &[10, 10], &[7, 4]), &scrape(110, &[110, 110], &[77, 44])).unwrap();
        assert_eq!((two.k(), two.steps, two.drafted, two.accepted), (2, 100, [100, 100, 0, 0, 0, 0, 0], [70, 40, 0, 0, 0, 0, 0]));
        assert_eq!(two.to_json()["acceptance_by_position"], json!([0.7, 0.4]));
        assert_eq!((two.per_step(), &two.to_json()["drafts_per_step"]), (2.0, &json!(2.0)));
        assert_eq!(ran(&scrape(10, &[10, 10], &[7, 4]), &scrape(110, &[110, 10], &[77, 4])).unwrap().k(), 1);
        // Drafts of earlier requests are not this run's.
        let none = ran(&scrape(10, &[10, 10], &[7, 4]), &scrape(90, &[10, 10], &[7, 4])).unwrap();
        assert_eq!((none.k(), none.to_json()["acceptance_by_position"].clone()), (0, json!([null, null])));
        // A server that drafts further than two says so, up to where its drafts ended.
        let wide = ran(&scrape(10, &[0; 7], &[0; 7]), &scrape(20, &[10, 10, 10, 10, 5, 0, 0], &[9, 8, 6, 4, 1, 0, 0])).unwrap();
        assert_eq!((wide.k(), wide.per_step()), (5, 4.5));
        assert_eq!(wide.to_json()["accepted"], json!([9, 8, 6, 4, 1]));
        assert_eq!(wide.to_json()["acceptance_by_position"], json!([0.9, 0.8, 0.6, 0.4, 0.2]));
        // Nothing moved: --no-telemetry, which is not K = 0.
        assert_eq!(ran(&scrape(0, &[0, 0], &[0, 0]), &scrape(0, &[0, 0], &[0, 0])), None);
        assert_eq!(ran("sparkplug_other 1\n", "sparkplug_other 2\n"), None, "a server that does not count them");
        assert_eq!(drafts_between(None, Some(&scrape(1, &[1, 1], &[1, 1]))), None);
    }

    #[test]
    fn a_role_chunk_is_not_a_token() {
        assert!(!delta_has_text(&json!({"role": "assistant", "content": ""})));
        assert!(!delta_has_text(&json!({})));
        assert!(delta_has_text(&json!({"content": "The"})));
        assert!(delta_has_text(&json!({"reasoning": "Let me"})));
        assert!(delta_has_text(&json!({"reasoning_content": "Let me"})));
        assert!(delta_has_text(&json!({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]})));
    }

    #[test]
    fn rates_follow_the_baseline_harness() {
        let p = Pass { completion_tokens: 256, ttft_s: 0.5, total_s: 2.5, ..Pass::default() };
        assert_eq!(p.tok_s_incl_ttft(), 102.4);
        assert_eq!(p.decode_tok_s(), 127.5);
        assert_eq!(Pass::default().decode_tok_s(), 0.0);
        assert_eq!(fingerprint("abc").len(), 16);
        assert_ne!(fingerprint("abc"), fingerprint("abd"));
    }
}

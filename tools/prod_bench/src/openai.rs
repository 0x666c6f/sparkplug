//! The OpenAI-compatible surface every runner drives: which model a server serves and what it says
//! about itself (`GET /v1/models`), one non-streaming chat completion, and the counters of
//! `GET /metrics` that the reports read — MTP acceptance as vLLM and sparkplug each expose it, and
//! sparkplug's mode tag.
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::http::{Endpoint, HttpError};
use crate::k::K;

/// What kind of server answered, as far as `/v1/models` tells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerKind {
    /// The entry carries `x_sparkplug`.
    Sparkplug,
    /// `owned_by: "vllm"`.
    Vllm,
    /// Anything else, by its `owned_by`.
    Other(String),
}

impl ServerKind {
    pub fn name(&self) -> String {
        match self {
            ServerKind::Sparkplug => "sparkplug".into(),
            ServerKind::Vllm => "vllm".into(),
            ServerKind::Other(o) if o.is_empty() => "unknown".into(),
            ServerKind::Other(o) => o.clone(),
        }
    }
}

/// A server and the model on it that a run measures.
#[derive(Debug, Clone)]
pub struct Target {
    pub ep: Endpoint,
    pub model: String,
    pub kind: ServerKind,
    /// The `/v1/models` entry of the model, as served.
    pub entry: Value,
    /// How long one request may stay silent.
    pub timeout: Duration,
}

/// The fields of a chat request that the runners fill in or have a flag for, and that flag:
/// `--extra-body` may not name them, or a run would measure something else than its report says.
pub const PROTOCOL_FIELDS: [(&str, &str); 9] = [
    ("model", "--model"),
    ("messages", "the protocol's prompts"),
    ("max_tokens", "--max-tokens"),
    ("max_completion_tokens", "--max-tokens"),
    ("temperature", "--temperatures"),
    ("seed", "--seeds"),
    ("stream", "the runner"),
    ("stream_options", "the runner"),
    ("ignore_eos", "--no-ignore-eos"),
];

/// Refuses an `--extra-body` that names a field of the protocol.
pub fn check_extra_body(extra: &Map<String, Value>) -> Result<(), String> {
    match PROTOCOL_FIELDS.iter().find(|(field, _)| extra.contains_key(*field)) {
        Some((field, setter)) => Err(format!("`{field}` is part of the protocol, set by {setter}, not by extra fields")),
        None => Ok(()),
    }
}

/// One non-streaming chat completion.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatReply {
    pub content: String,
    /// `reasoning_content`, else `reasoning`: servers name the field differently.
    pub reasoning: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub latency_s: f64,
}

impl Target {
    /// Asks `/v1/models` which model to measure: `model` if given (it must be listed), else the first.
    pub fn connect(url: &str, api_key: Option<String>, model: Option<&str>, timeout: Duration) -> Result<Target, String> {
        let ep = Endpoint::parse(url, api_key)?;
        let r = ep.get("/v1/models", Duration::from_secs(30)).map_err(|e| format!("{}/v1/models: {e}", ep.url()))?;
        if r.status != 200 {
            return Err(format!("{}/v1/models: {}", ep.url(), HttpError::Status { status: r.status, body: r.text() }));
        }
        let v: Value = serde_json::from_slice(&r.body).map_err(|e| format!("{}/v1/models is not JSON: {e}", ep.url()))?;
        let data = v["data"].as_array().cloned().unwrap_or_default();
        let names: Vec<&str> = data.iter().filter_map(|d| d["id"].as_str()).collect();
        let entry = match model {
            Some(name) => data.iter().find(|d| d["id"] == name).ok_or_else(|| format!("--model {name}: {} serves {names:?}", ep.url()))?,
            None => data.first().ok_or_else(|| format!("{}/v1/models lists no model", ep.url()))?,
        }
        .clone();
        let Some(model) = entry["id"].as_str().filter(|id| !id.is_empty()).map(str::to_string) else {
            return Err(format!("{}/v1/models lists a model without an id: {entry}", ep.url()));
        };
        let kind = if entry["x_sparkplug"].is_object() {
            ServerKind::Sparkplug
        } else if entry["owned_by"] == "vllm" {
            ServerKind::Vllm
        } else {
            ServerKind::Other(entry["owned_by"].as_str().unwrap_or_default().to_string())
        };
        Ok(Target { ep, model, kind, entry, timeout })
    }

    /// The K a sparkplug server runs a request at that names none (`x_sparkplug.mtp_k`); `None` for
    /// any other server.
    pub fn mtp_k(&self) -> Option<K> {
        K::from_json(&self.entry["x_sparkplug"]["mtp_k"])
    }

    /// Whether requests can be run at each of `ks`: a K is a field of sparkplug's, and the engine's
    /// choice is there only on a server that makes one.
    pub fn takes(&self, ks: &[K]) -> Result<(), String> {
        if ks.is_empty() {
            return Ok(());
        }
        if self.kind != ServerKind::Sparkplug {
            return Err(format!("only a sparkplug server takes a K from a request, and this one is {}", self.kind.name()));
        }
        match self.mtp_k() {
            Some(K::Auto) => Ok(()),
            own if ks.contains(&K::Auto) => {
                let own = own.map_or("does not say which K it runs".into(), |k| format!("runs K = {k}"));
                Err(format!("auto is the engine's own choice, and this server {own} when a request names none (x_sparkplug.mtp_k)"))
            }
            _ => Ok(()),
        }
    }

    /// The Prometheus exposition, if the server has one.
    pub fn metrics(&self) -> Option<String> {
        self.ep.get("/metrics", Duration::from_secs(30)).ok().filter(|r| r.status == 200).map(|r| r.text())
    }

    /// What reports say about the target: never the API key.
    pub fn describe(&self) -> Value {
        let build = self.metrics().map(|m| build_info(&m)).unwrap_or_default();
        json!({
            "url": self.ep.url(),
            "model": self.model,
            "server": self.kind.name(),
            "max_model_len": self.entry["max_model_len"],
            "mtp_k": self.mtp_k().map(K::json),
            "x_sparkplug": self.entry["x_sparkplug"],
            "build_info": build,
        })
    }

    /// A chat request: `extra` at the top level, under the model and the runner's own `fields`,
    /// which nothing in `extra` replaces.
    pub fn body(&self, fields: Value, extra: &Map<String, Value>) -> Value {
        let mut b = extra.clone();
        b.insert("model".into(), json!(self.model));
        if let Value::Object(f) = fields {
            b.extend(f);
        }
        Value::Object(b)
    }

    /// One non-streaming chat completion; any status but 200 is an error carrying the body. So is a 200 that is not an answer
    /// ([`failure`], or no message in it): an `Ok` without text is one that the model left empty.
    pub fn chat(&self, body: &Value) -> Result<ChatReply, String> {
        let t0 = Instant::now();
        let r = self.ep.post_json("/v1/chat/completions", &body.to_string(), self.timeout).map_err(|e| e.to_string())?;
        let latency_s = t0.elapsed().as_secs_f64();
        if r.status != 200 {
            return Err(HttpError::Status { status: r.status, body: r.text() }.to_string());
        }
        let v: Value = serde_json::from_slice(&r.body).map_err(|e| format!("the answer is not JSON: {e}"))?;
        if let Some(why) = failure(&v) {
            return Err(why);
        }
        let choice = &v["choices"][0];
        let msg = &choice["message"];
        if !msg.is_object() {
            return Err(format!("the answer has no message: {}", v.to_string().chars().take(160).collect::<String>()));
        }
        let text = |k: &str| msg[k].as_str().unwrap_or_default().to_string();
        let reasoning = Some(text("reasoning_content")).filter(|s| !s.is_empty()).unwrap_or_else(|| text("reasoning"));
        let u = &v["usage"];
        Ok(ChatReply {
            content: text("content"),
            reasoning,
            finish_reason: choice["finish_reason"].as_str().map(str::to_string),
            prompt_tokens: u["prompt_tokens"].as_u64(),
            completion_tokens: u["completion_tokens"].as_u64(),
            cached_tokens: u["prompt_tokens_details"]["cached_tokens"].as_u64(),
            latency_s,
        })
    }
}

/// What is wrong with an answer, or with one event of a stream, that came with HTTP 200: it carries an error, or the server
/// gave the request up. The status can't tell. That of a stream is sent before its first token, and vLLM ends the requests
/// it still has when it shuts down as it ends any other: 200, the text so far, `finish_reason` `abort`.
///
/// An error is a field of that name, or the whole answer is one: `{"object": "error", "message": …}`.
pub fn failure(answer: &Value) -> Option<String> {
    let whole = || Some(answer).filter(|a| a["object"] == "error");
    if let Some(e) = answer.get("error").filter(|e| !e.is_null()).or_else(whole) {
        return Some(format!("the answer carries an error: {e}"));
    }
    let reason = answer["choices"][0]["finish_reason"].as_str().filter(|r| gave_up(r))?;
    Some(format!("the server gave the request up (finish_reason `{reason}`)"))
}

/// Whether a `finish_reason` is the server's doing, and not that of the model or of its budget: `abort`, as vLLM and SGLang
/// say it, or `error`, as the engine of vLLM and the study's harness do.
pub fn gave_up(finish_reason: &str) -> bool {
    matches!(finish_reason, "abort" | "error")
}

/// The samples of one metric family: `(labels, value)` for every line `name{labels} value` or
/// `name value` (an optional timestamp after the value is ignored).
pub fn samples<'a>(text: &'a str, name: &'a str) -> impl Iterator<Item = (&'a str, f64)> + 'a {
    text.lines().filter_map(move |l| {
        let rest = l.strip_prefix(name)?;
        let (labels, tail) = if let Some(inner) = rest.strip_prefix('{') {
            // The closing brace outside any quoted label value.
            let (mut quoted, mut escaped, mut end) = (false, false, None);
            for (i, c) in inner.char_indices() {
                match c {
                    _ if escaped => escaped = false,
                    '\\' if quoted => escaped = true,
                    '"' => quoted = !quoted,
                    '}' if !quoted => {
                        end = Some(i);
                        break;
                    }
                    _ => {}
                }
            }
            let end = end?;
            (&inner[..end], &inner[end + 1..])
        } else if rest.starts_with([' ', '\t']) {
            ("", rest)
        } else {
            // Another family whose name starts with this one.
            return None;
        };
        let value = tail.split_whitespace().next()?;
        let v = match value {
            "+Inf" => f64::INFINITY,
            "-Inf" => f64::NEG_INFINITY,
            other => other.parse().ok()?,
        };
        Some((labels, v))
    })
}

/// The sum of a family over all its label sets; `None` when the family is absent.
pub fn sum_samples(text: &str, name: &str) -> Option<f64> {
    let mut found = false;
    let total = samples(text, name).fold(0.0, |acc, (_, v)| {
        found = true;
        acc + v
    });
    found.then_some(total)
}

/// The value of one label in a `{k="v",…}` label set, without the escapes of the format (`\\`, `\"` and `\n`).
pub fn label(labels: &str, key: &str) -> Option<String> {
    let mut rest = labels;
    loop {
        let (name, quoted) = rest.split_once('"')?;
        let name = name.trim().trim_start_matches(',').trim_start().strip_suffix('=')?.trim_end();
        let (mut value, mut chars) = (String::new(), quoted.char_indices());
        let end = loop {
            match chars.next()? {
                (end, '"') => break end,
                (_, '\\') => value.push(chars.next().map(|(_, c)| if c == 'n' { '\n' } else { c })?),
                (_, c) => value.push(c),
            }
        };
        if name == key {
            return Some(value);
        }
        rest = &quoted[end + 1..];
    }
}

/// Draft tokens over a span of a server's life: since it started, or between two scrapes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpecCounters {
    pub accepted: f64,
    pub drafted: f64,
    /// The steps the drafts were verified in, when the server counts them.
    pub steps: Option<f64>,
}

impl SpecCounters {
    pub fn since(self, before: SpecCounters) -> SpecCounters {
        let steps = self.steps.zip(before.steps).map(|(a, b)| a - b);
        SpecCounters { accepted: self.accepted - before.accepted, drafted: self.drafted - before.drafted, steps }
    }

    pub fn plus(self, o: SpecCounters) -> SpecCounters {
        SpecCounters { accepted: self.accepted + o.accepted, drafted: self.drafted + o.drafted, steps: self.steps.zip(o.steps).map(|(a, b)| a + b) }
    }

    pub fn acceptance(self) -> Option<f64> {
        (self.drafted > 0.0).then(|| self.accepted / self.drafted)
    }

    /// The K that ran, as a mean over the steps: 2 at K = 2, a little less where a stream's last
    /// steps had no use for two drafts.
    pub fn drafts_per_step(self) -> Option<f64> {
        self.steps.filter(|s| *s > 0.0).map(|s| self.drafted / s)
    }

    pub fn json(self) -> Value {
        json!({"accepted": self.accepted, "drafted": self.drafted, "steps": self.steps, "acceptance": self.acceptance(), "drafts_per_step": self.drafts_per_step()})
    }
}

/// The draft counters since the server started, summed over their labels: vLLM's
/// `vllm:spec_decode_num_{accepted_tokens,draft_tokens,drafts}_total` (the study's source) or
/// sparkplug's `sparkplug_mtp_{accepted,drafted}_total` and the count of its decode steps.
pub fn spec_counters(text: &str) -> Option<SpecCounters> {
    let read = |a: &str, d: &str, s: &str| Some(SpecCounters { accepted: sum_samples(text, a)?, drafted: sum_samples(text, d)?, steps: sum_samples(text, s) });
    read("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_drafts_total")
        .or_else(|| read("sparkplug_mtp_accepted_total", "sparkplug_mtp_drafted_total", "sparkplug_decode_step_seconds_count"))
}

/// sparkplug's finished requests by mode tag (`lossless_k0`, `speculative`, `lossy`).
pub fn mode_counts(text: &str) -> BTreeMap<String, f64> {
    samples(text, "sparkplug_requests_by_mode_total").filter_map(|(labels, v)| Some((label(labels, "mode")?, v))).collect()
}

/// The modes whose counters grew between two scrapes.
pub fn modes_between(before: &BTreeMap<String, f64>, after: &BTreeMap<String, f64>) -> Vec<String> {
    after.iter().filter(|(m, v)| **v > before.get(*m).copied().unwrap_or(0.0)).map(|(m, _)| m.clone()).collect()
}

/// The labels of `sparkplug_build_info` (version, git sha, artifact), when the server has them.
pub fn build_info(text: &str) -> BTreeMap<String, String> {
    let Some((labels, _)) = samples(text, "sparkplug_build_info").next() else { return BTreeMap::new() };
    ["version", "git_sha", "arch", "recipe", "artifact_uuid"].iter().filter_map(|k| Some((k.to_string(), label(labels, k)?))).collect()
}

/// Whether a streamed delta carries generated text: content, reasoning or a tool call. The role
/// chunk does not — servers send it before the first token exists.
pub fn delta_has_text(delta: &Value) -> bool {
    ["content", "reasoning", "reasoning_content"].iter().any(|k| delta[*k].as_str().is_some_and(|s| !s.is_empty()))
        || delta["tool_calls"].as_array().is_some_and(|a| !a.is_empty())
}

/// The generated text of a delta: its reasoning, under whichever name (some servers send both), and its content.
pub fn delta_text(delta: &Value) -> (&str, &str) {
    let reasoning = delta["reasoning_content"].as_str().filter(|s| !s.is_empty()).or(delta["reasoning"].as_str());
    (reasoning.unwrap_or_default(), delta["content"].as_str().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::http::testing::{serve, sized};

    const VLLM: &str = "# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens.\n\
        # TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
        vllm:spec_decode_num_accepted_tokens_total{engine=\"0\",model_name=\"spark\"} 465.0\n\
        vllm:spec_decode_num_accepted_tokens_total_created{engine=\"0\"} 1.7e9\n\
        vllm:spec_decode_num_drafts_total{engine=\"0\",model_name=\"spark\"} 500.0\n\
        vllm:spec_decode_num_draft_tokens_total{engine=\"0\",model_name=\"spark\"} 1000.0\n";

    const SPARKPLUG: &str =
        "sparkplug_build_info{version=\"0.1.0\",git_sha=\"31ab06254fc4\",arch=\"nemochonk_nano\",recipe=\"w25-int4-mxfp8\",artifact_uuid=\"ab12\"} 1\n\
        sparkplug_decode_step_seconds_bucket{le=\"+Inf\"} 604\nsparkplug_decode_step_seconds_sum 12.1\nsparkplug_decode_step_seconds_count 604\n\
        sparkplug_mtp_drafted_total{position=\"0\"} 602\nsparkplug_mtp_drafted_total{position=\"1\"} 598\n\
        sparkplug_mtp_accepted_total{position=\"0\"} 390\nsparkplug_mtp_accepted_total{position=\"1\"} 242\n\
        sparkplug_requests_by_mode_total{mode=\"lossless_k0\"} 3\nsparkplug_requests_by_mode_total{mode=\"speculative\"} 12\n\
        sparkplug_requests_by_mode_total{mode=\"lossy\"} 0\nsparkplug_queue_depth 0 1700000000000\n";

    #[test]
    fn counters_are_summed_over_labels_and_names_are_matched_whole() {
        let vllm = SpecCounters { accepted: 465.0, drafted: 1000.0, steps: Some(500.0) };
        assert_eq!(spec_counters(VLLM), Some(vllm), "the _created series is another family");
        assert_eq!(spec_counters(SPARKPLUG), Some(SpecCounters { accepted: 632.0, drafted: 1200.0, steps: Some(604.0) }));
        assert_eq!(spec_counters("other_metric 1\n"), None);
        assert_eq!(sum_samples(SPARKPLUG, "sparkplug_queue_depth"), Some(0.0), "a timestamp after the value is ignored");
        assert_eq!(sum_samples(SPARKPLUG, "sparkplug_queue"), None);
        assert_eq!(samples("x{a=\"}\\\"\"} 2\n", "x").collect::<Vec<_>>(), [("a=\"}\\\"\"", 2.0)], "a brace inside a quoted value");
        assert_eq!(samples("h_bucket{le=\"+Inf\"} +Inf\n", "h_bucket").next().map(|s| s.1), Some(f64::INFINITY));
    }

    #[test]
    fn the_k_that_ran_is_drafts_per_step_between_two_scrapes() {
        let c = |accepted: f64, drafted: f64, steps: Option<f64>| SpecCounters { accepted, drafted, steps };
        let pass = c(632.0, 1200.0, Some(604.0)).since(c(500.0, 960.0, Some(483.0)));
        assert_eq!(pass, c(132.0, 240.0, Some(121.0)));
        assert_eq!(pass.acceptance(), Some(0.55));
        assert_eq!(pass.drafts_per_step().unwrap().round(), 2.0);
        assert_eq!(c(0.0, 0.0, Some(255.0)).drafts_per_step(), Some(0.0), "K = 0 is known, not unknown");
        assert_eq!((c(0.0, 0.0, None).drafts_per_step(), c(0.0, 0.0, None).acceptance()), (None, None));
        assert_eq!(pass.plus(pass), c(264.0, 480.0, Some(242.0)));
        assert_eq!(pass.plus(c(1.0, 2.0, None)).steps, None, "one uncounted part leaves the sum uncounted");
    }

    #[test]
    fn modes_and_build_info_are_read_from_sparkplug_series() {
        let before = mode_counts(SPARKPLUG);
        assert_eq!(before.get("speculative"), Some(&12.0));
        let after = mode_counts(&SPARKPLUG.replace("{mode=\"speculative\"} 12", "{mode=\"speculative\"} 17"));
        assert_eq!(modes_between(&before, &after), ["speculative"]);
        assert!(modes_between(&before, &before).is_empty());
        let b = build_info(SPARKPLUG);
        assert_eq!((b["git_sha"].as_str(), b["recipe"].as_str()), ("31ab06254fc4", "w25-int4-mxfp8"));
        assert!(build_info(VLLM).is_empty());
        assert_eq!(label("a=\"1\",mode=\"lossy\"", "mode").as_deref(), Some("lossy"));
        assert_eq!(label("a=\"1\"", "mode"), None);
    }

    #[test]
    fn a_server_says_which_k_it_runs_and_takes_no_other_auto() {
        let target = |kind: ServerKind, mtp_k: Value| Target {
            ep: Endpoint::parse("http://h:1", None).unwrap(),
            model: "m".into(),
            kind,
            entry: json!({"x_sparkplug": {"mtp_k": mtp_k}}),
            timeout: Duration::from_secs(1),
        };
        let ours = |mtp_k: Value| target(ServerKind::Sparkplug, mtp_k);
        assert_eq!([json!(2), json!("auto"), json!(null)].map(|k| ours(k).mtp_k()), [Some(K::Fixed(2)), Some(K::Auto), None]);
        let (fixed, auto) = ([K::Fixed(0), K::Fixed(2)], [K::Fixed(0), K::Auto]);
        assert_eq!((ours(json!(2)).takes(&fixed), ours(json!("auto")).takes(&auto)), (Ok(()), Ok(())));
        assert!(ours(json!(2)).takes(&auto).unwrap_err().contains("this server runs K = 2 when a request names none"));
        assert!(ours(json!(null)).takes(&auto).unwrap_err().contains("does not say which K it runs"));
        let vllm = target(ServerKind::Vllm, json!(null));
        assert_eq!((vllm.takes(&[]), vllm.takes(&fixed).unwrap_err().contains("this one is vllm")), (Ok(()), true));
    }

    #[test]
    fn extra_fields_add_to_a_request_and_never_replace_its_own() {
        let ep = Endpoint::parse("http://h:1", None).unwrap();
        let t = Target { ep, model: "spark".into(), kind: ServerKind::Vllm, entry: Value::Null, timeout: Duration::from_secs(1) };
        let extra = |v: Value| v.as_object().unwrap().clone();
        let b = t.body(json!({"max_tokens": 256, "temperature": 0.0}), &extra(json!({"max_tokens": 8, "model": "x", "top_p": 1.0})));
        assert_eq!(b, json!({"model": "spark", "max_tokens": 256, "temperature": 0.0, "top_p": 1.0}));
        assert_eq!(check_extra_body(&extra(json!({"top_p": 1.0, "min_p": 0.005, "x_mtp_k": 2, "min_tokens": 256}))), Ok(()));
        for (field, _) in PROTOCOL_FIELDS {
            let e = check_extra_body(&Map::from_iter([(field.to_string(), json!(1))])).unwrap_err();
            assert!(e.starts_with(&format!("`{field}` is part of the protocol")), "{e}");
        }
    }

    #[test]
    fn a_status_of_200_does_not_make_an_answer() {
        // The server sends back what it was sent, so a test asks with the answer it wants.
        let url = serve(|req, mut s| s.write_all(sized(200, "application/json", &req.body).as_bytes()).unwrap());
        let ep = Endpoint::parse(&url, None).unwrap();
        let t = Target { ep, model: "m".into(), kind: ServerKind::Vllm, entry: Value::Null, timeout: Duration::from_secs(5) };
        let ended = |reason: Value| t.chat(&json!({"error": null, "choices": [{"message": {"content": "#### 4"}, "finish_reason": reason}]}));
        for reason in [json!("stop"), json!("length"), json!("tool_calls"), json!("content_filter"), Value::Null] {
            let reply = ended(reason.clone()).unwrap();
            assert_eq!((reply.content.as_str(), reply.finish_reason.as_deref()), ("#### 4", reason.as_str()));
        }
        for reason in ["abort", "error"] {
            assert_eq!(ended(json!(reason)), Err(format!("the server gave the request up (finish_reason `{reason}`)")), "whatever its text says");
        }
        // The model may have nothing to say. The server may not.
        let empty = t.chat(&json!({"choices": [{"message": {"content": null}, "finish_reason": "stop"}]})).unwrap();
        assert_eq!((empty.content.as_str(), empty.finish_reason.as_deref()), ("", Some("stop")));
        for (none, why) in [
            (json!({"error": {"code": 500}, "choices": []}), r#"the answer carries an error: {"code":500}"#),
            (json!({"choices": []}), r#"the answer has no message: {"choices":[]}"#),
            (json!({"choices": [{"finish_reason": "stop"}]}), "the answer has no message: "),
            (json!({"detail": "x".repeat(500)}), "the answer has no message: "),
        ] {
            let e = t.chat(&none).unwrap_err();
            assert!(e.starts_with(why) && e.len() < 200, "{e}");
        }
    }

    #[test]
    fn a_role_chunk_is_not_a_token() {
        assert!(!delta_has_text(&json!({"role": "assistant", "content": ""})));
        assert!(!delta_has_text(&json!({})));
        assert!(delta_has_text(&json!({"content": "The"})));
        assert!(delta_has_text(&json!({"reasoning": "Let me"})));
        assert!(delta_has_text(&json!({"reasoning_content": "Let me"})));
        assert!(delta_has_text(&json!({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]})));
        assert_eq!(delta_text(&json!({"reasoning": "abc", "reasoning_content": "abc"})), ("abc", ""), "a server that sends both is read once");
        assert_eq!(delta_text(&json!({"reasoning": "ab", "content": "é!"})), ("ab", "é!"));
        assert_eq!(delta_text(&json!({"role": "assistant"})), ("", ""));
    }

    #[test]
    fn a_label_is_found_by_its_whole_name_and_read_without_its_escapes() {
        let labels = r#"submode="x",mode="y", path = "C:\\dir \"q\",mode=\"z\"",empty="",last="a\nb","#;
        let read = |key: &str| label(labels, key);
        assert_eq!(read("mode"), Some("y".into()), "`submode` only ends like it");
        assert_eq!(read("path"), Some("C:\\dir \"q\",mode=\"z\"".into()));
        assert_eq!((read("empty"), read("last"), read("mod"), read("z")), (Some(String::new()), Some("a\nb".into()), None, None));
        assert_eq!(mode_counts("sparkplug_requests_by_mode_total{submode=\"lossy\",mode=\"speculative\"} 3\n"), BTreeMap::from([("speculative".into(), 3.0)]));
        assert_eq!(build_info("sparkplug_build_info{version=\"1\",recipe=\"a \\\"b\\\" c\"} 1\n")["recipe"], "a \"b\" c");
    }

    #[test]
    fn an_error_need_not_be_a_field_of_that_name() {
        let bare = json!({"object": "error", "message": "boom", "type": "InternalServerError", "code": 500});
        assert!(failure(&bare).is_some_and(|why| why.starts_with("the answer carries an error: {") && why.contains("boom")), "{:?}", failure(&bare));
        assert_eq!(failure(&json!({"object": "chat.completion.chunk", "error": null, "choices": []})), None);
    }

    #[test]
    fn a_model_without_a_name_cannot_be_asked_for() {
        let listed = |data: &'static str| {
            let url = serve(move |_, mut s| s.write_all(sized(200, "application/json", data).as_bytes()).unwrap());
            Target::connect(&url, None, None, Duration::from_secs(5)).map(|t| t.model)
        };
        assert_eq!(listed(r#"{"data": [{"id": "m"}]}"#), Ok("m".into()));
        for data in [r#"{"data": [{"object": "model"}]}"#, r#"{"data": [{"id": 7}]}"#, r#"{"data": [{"id": ""}]}"#] {
            assert!(listed(data).is_err_and(|why| why.contains("without an id")), "{data}: {:?}", listed(data));
        }
        assert!(listed(r#"{"data": []}"#).is_err_and(|why| why.contains("lists no model")));
    }
}

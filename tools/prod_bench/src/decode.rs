//! The decode benchmark, W25 v3 protocol: for each concurrency c (1, 4, 8) and temperature, one
//! discarded warm-up pass, then N warm passes (5, seeds 42–46). A pass sends c streaming chat
//! completions at once — connected first, released together by a barrier — each asking for
//! `max_tokens` 256 with `ignore_eos`, on the 5,633-token bench prompt that the warm-up pass has
//! put in the server's prefix cache. Settings are interleaved pass by pass (every setting's pass
//! p runs before any setting's pass p + 1), as the study's sweep was, so drift lands on all of them.
//!
//! Per pass, from the arrival time of every content-bearing SSE chunk of every stream:
//!
//! - **decode tok/s** = Σᵢ (nᵢ − 1) ÷ (t_last − t_first), with t_first the first token of any
//!   stream and t_last the last token of any stream: `255 · c ÷ (t_last − t_first)` when every
//!   stream emits 256 tokens. Prefill and the first token are outside the window.
//! - **tok/s incl. TTFT** = Σᵢ nᵢ ÷ (last stream end − first request sent): the study's
//!   `tokens ÷ elapsed`, the metric of its historical table and of SPEC gate G-D1.
//! - **TTFT** per stream: request written → first content-bearing chunk (the role chunk excluded),
//!   HTTP included, as the study measured it.
//! - **ITL**: the gaps between consecutive content-bearing chunks of a stream. A server streaming
//!   one chunk per step with MTP sends up to 1 + K tokens per chunk; `tokens/chunk` is reported
//!   next to it so the two kinds of server can be read side by side.
//! - **TPOT** per stream: (last − first chunk) ÷ (n − 1).
//!
//! nᵢ is `usage.completion_tokens` (`stream_options.include_usage`); a server that sends no usage
//! has its chunks counted instead, and the pass says so. Every pass checks the protocol: each
//! stream emitted exactly `max_tokens` tokens and finished on `length`, the prompt has the
//! expected token count, and the prompt was served from the prefix cache when the server says.
use std::collections::BTreeSet;
use std::sync::Barrier;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::openai::{self, Target};
use crate::prompts;
use crate::stats::{self, Dist};

/// Which prompt each stream of a pass sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSet {
    /// Every stream sends the same prompt: the bench prompt, or `--prompt-file`.
    Same,
    /// Stream i sends suite prompt i mod 8: the study's historical sweep (`measure(c)`).
    Suite,
}

impl PromptSet {
    pub fn name(&self) -> &'static str {
        match self {
            PromptSet::Same => "same",
            PromptSet::Suite => "suite",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodeConfig {
    pub concurrency: Vec<usize>,
    pub temperatures: Vec<f64>,
    pub warmup_passes: usize,
    pub warm_passes: usize,
    pub seeds: Vec<u64>,
    pub max_tokens: u64,
    pub ignore_eos: bool,
    pub prompts: PromptSet,
    /// `--prompt-file`: replaces the bench prompt for `PromptSet::Same`.
    pub prompt_text: Option<(String, String)>,
    /// `usage.prompt_tokens` every stream must report; `None` skips the check.
    pub expect_prompt_tokens: Option<u64>,
    pub extra_body: Map<String, Value>,
    /// Scrape `/metrics` around each pass (MTP acceptance, mode tag).
    pub scrape_metrics: bool,
}

impl DecodeConfig {
    /// The W25 v3 protocol: c1/c4/c8, temperature 0, 1 + 5 passes, seeds 42–46, 256 tokens, `ignore_eos`.
    pub fn protocol() -> DecodeConfig {
        DecodeConfig {
            concurrency: vec![1, 4, 8],
            temperatures: vec![0.0],
            warmup_passes: 1,
            warm_passes: 5,
            seeds: vec![42, 43, 44, 45, 46],
            max_tokens: 256,
            ignore_eos: true,
            prompts: PromptSet::Same,
            prompt_text: None,
            expect_prompt_tokens: Some(prompts::BENCH_PROMPT_TOKENS),
            extra_body: Map::new(),
            scrape_metrics: true,
        }
    }

    /// The prompt of stream `i`, and its index among the suite prompts when it is one.
    fn prompt(&self, i: usize) -> (String, Option<usize>) {
        match (&self.prompts, &self.prompt_text) {
            (PromptSet::Same, Some((text, _))) => (text.clone(), None),
            (PromptSet::Same, None) => (prompts::bench_prompt(), Some(prompts::BENCH_PROMPT_INDEX)),
            (PromptSet::Suite, _) => (prompts::suite_prompt(i % prompts::TASKS.len()), Some(i % prompts::TASKS.len())),
        }
    }

    pub fn prompt_source(&self) -> String {
        match (&self.prompts, &self.prompt_text) {
            (PromptSet::Same, Some((_, source))) => source.clone(),
            (PromptSet::Same, None) => format!("builtin: W25 v3 bench prompt (suite prompt {})", prompts::BENCH_PROMPT_INDEX),
            (PromptSet::Suite, _) => "builtin: W25 v3 suite prompts, stream i sends prompt i mod 8".into(),
        }
    }

    pub fn json(&self) -> Value {
        let (text, _) = self.prompt(0);
        json!({
            "concurrency": self.concurrency, "temperatures": self.temperatures, "warmup_passes": self.warmup_passes,
            "warm_passes": self.warm_passes, "seeds": self.seeds, "max_tokens": self.max_tokens, "ignore_eos": self.ignore_eos,
            "prompts": self.prompts.name(), "prompt_source": self.prompt_source(), "prompt_blake3_16": prompts::fingerprint(&text),
            "prompt_chars": text.chars().count(), "expect_prompt_tokens": self.expect_prompt_tokens, "extra_body": self.extra_body,
            "scrape_metrics": self.scrape_metrics, "order": "interleaved",
        })
    }
}

/// `usage` of a stream, when the server sent one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
}

/// One stream of a pass, timed by the client. Times are seconds since the pass's epoch.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stream {
    pub index: usize,
    pub prompt: Option<usize>,
    pub sent: f64,
    /// Arrival of every content-bearing chunk.
    pub chunks: Vec<f64>,
    pub end: f64,
    pub usage: Option<Usage>,
    pub finish_reason: Option<String>,
    pub text_chars: usize,
    pub error: Option<String>,
}

impl Stream {
    /// `usage.completion_tokens`, else the content-bearing chunks seen.
    pub fn tokens(&self) -> u64 {
        self.usage.as_ref().and_then(|u| u.completion_tokens).unwrap_or(self.chunks.len() as u64)
    }

    pub fn ttft_ms(&self) -> Option<f64> {
        self.chunks.first().map(|f| (f - self.sent) * 1e3)
    }

    pub fn gaps_ms(&self) -> impl Iterator<Item = f64> + '_ {
        self.chunks.windows(2).map(|w| (w[1] - w[0]) * 1e3)
    }

    pub fn tpot_ms(&self) -> Option<f64> {
        let (first, last) = (self.chunks.first()?, self.chunks.last()?);
        (self.tokens() > 1 && last > first).then(|| (last - first) * 1e3 / (self.tokens() - 1) as f64)
    }

    fn json(&self) -> Value {
        let u = self.usage.clone().unwrap_or_default();
        let round = |x: f64| (x * 1e6).round() / 1e6;
        json!({
            "stream": self.index, "prompt": self.prompt, "sent_s": round(self.sent), "first_s": self.chunks.first().map(|x| round(*x)),
            "last_s": self.chunks.last().map(|x| round(*x)), "end_s": round(self.end), "ttft_ms": self.ttft_ms(), "tpot_ms": self.tpot_ms(),
            "completion_tokens": u.completion_tokens, "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
            "usage_reported": self.usage.is_some(), "finish_reason": self.finish_reason, "content_chunks": self.chunks.len(),
            "text_chars": self.text_chars, "error": self.error,
            // Raw evidence: every chunk's arrival after the request was written, ms.
            "chunk_offsets_ms": self.chunks.iter().map(|t| ((t - self.sent) * 1e6).round() / 1e3).collect::<Vec<f64>>(),
        })
    }
}

/// What one pass measured.
#[derive(Debug, Clone, PartialEq)]
pub struct PassStats {
    /// Σ (nᵢ − 1).
    pub decode_tokens: u64,
    /// Last token of any stream − first token of any stream.
    pub decode_window_s: f64,
    pub decode_tok_s: Option<f64>,
    /// Σ nᵢ.
    pub completion_tokens: u64,
    /// Last stream end − first request sent.
    pub wall_s: f64,
    pub tok_s_incl_ttft: Option<f64>,
    pub ttft_ms: Vec<f64>,
    pub itl_ms: Vec<f64>,
    pub tpot_ms: Vec<f64>,
    pub content_chunks: u64,
}

/// The pass metrics of the module documentation, from the streams alone.
pub fn pass_stats(streams: &[Stream]) -> PassStats {
    let firsts = streams.iter().filter_map(|s| s.chunks.first().copied());
    let lasts = streams.iter().filter_map(|s| s.chunks.last().copied());
    let t_first = firsts.fold(f64::INFINITY, f64::min);
    let t_last = lasts.fold(f64::NEG_INFINITY, f64::max);
    let decode_tokens: u64 = streams.iter().map(|s| s.tokens().saturating_sub(1)).sum();
    let decode_window_s = if t_last > t_first { t_last - t_first } else { 0.0 };
    let completion_tokens: u64 = streams.iter().map(Stream::tokens).sum();
    let t_sent = streams.iter().map(|s| s.sent).fold(f64::INFINITY, f64::min);
    let t_end = streams.iter().map(|s| s.end).fold(f64::NEG_INFINITY, f64::max);
    let wall_s = if t_end > t_sent { t_end - t_sent } else { 0.0 };
    PassStats {
        decode_tokens,
        decode_window_s,
        decode_tok_s: (decode_window_s > 0.0 && decode_tokens > 0).then(|| decode_tokens as f64 / decode_window_s),
        completion_tokens,
        wall_s,
        tok_s_incl_ttft: (wall_s > 0.0 && completion_tokens > 0).then(|| completion_tokens as f64 / wall_s),
        ttft_ms: streams.iter().filter_map(Stream::ttft_ms).collect(),
        itl_ms: streams.iter().flat_map(Stream::gaps_ms).collect(),
        tpot_ms: streams.iter().filter_map(Stream::tpot_ms).collect(),
        content_chunks: streams.iter().map(|s| s.chunks.len() as u64).sum(),
    }
}

/// Whether a set of streams followed the protocol.
#[derive(Debug, Clone, PartialEq)]
pub struct Conformance {
    /// Every stream emitted exactly `max_tokens` tokens.
    pub exact_tokens: bool,
    pub usage_reported: bool,
    pub finish_length: bool,
    /// The distinct `usage.prompt_tokens` seen.
    pub prompt_tokens: BTreeSet<u64>,
    /// The expected prompt length was seen on every stream (`None`: not checked).
    pub prompt_tokens_ok: Option<bool>,
    /// Smallest `cached_tokens ÷ prompt_tokens` over the streams that report it.
    pub min_cached_ratio: Option<f64>,
    pub notes: Vec<String>,
}

impl Conformance {
    pub fn of(streams: &[&Stream], max_tokens: u64, expect_prompt_tokens: Option<u64>) -> Conformance {
        let exact_tokens = streams.iter().all(|s| s.tokens() == max_tokens);
        let usage_reported = streams.iter().all(|s| s.usage.as_ref().is_some_and(|u| u.completion_tokens.is_some()));
        let finish_length = streams.iter().all(|s| s.finish_reason.as_deref() == Some("length"));
        let prompt_tokens: BTreeSet<u64> = streams.iter().filter_map(|s| s.usage.as_ref()?.prompt_tokens).collect();
        let prompt_tokens_ok = expect_prompt_tokens.map(|want| streams.iter().all(|s| s.usage.as_ref().and_then(|u| u.prompt_tokens) == Some(want)));
        let ratios: Vec<f64> = streams
            .iter()
            .filter_map(|s| {
                let u = s.usage.as_ref()?;
                Some(u.cached_tokens? as f64 / u.prompt_tokens.filter(|&p| p > 0)? as f64)
            })
            .collect();
        let min_cached_ratio = (!ratios.is_empty()).then(|| ratios.iter().copied().fold(f64::INFINITY, f64::min));
        let mut notes = vec![];
        if !exact_tokens {
            let seen: BTreeSet<u64> = streams.iter().map(|s| s.tokens()).collect();
            notes.push(format!(
                "not every stream emitted {max_tokens} tokens (seen {seen:?}): the server stopped early or ignored ignore_eos; rates are not comparable"
            ));
        }
        if !usage_reported {
            notes.push("no usage on some streams: tokens counted as content chunks, a lower bound when a chunk carries several tokens".into());
        }
        if exact_tokens && !finish_length {
            notes.push("not every stream finished on `length`".into());
        }
        if prompt_tokens_ok == Some(false) {
            notes.push(format!(
                "prompt tokens {prompt_tokens:?}, expected {}: not the protocol's prompt as this server tokenizes it",
                expect_prompt_tokens.unwrap_or_default()
            ));
        }
        Conformance { exact_tokens, usage_reported, finish_length, prompt_tokens, prompt_tokens_ok, min_cached_ratio, notes }
    }

    /// Fit for the throughput numbers: the exact token count and the expected prompt.
    pub fn ok(&self) -> bool {
        self.exact_tokens && self.prompt_tokens_ok != Some(false)
    }

    fn json(&self) -> Value {
        json!({
            "ok": self.ok(), "exact_tokens": self.exact_tokens, "usage_reported": self.usage_reported, "finish_length": self.finish_length,
            "prompt_tokens": self.prompt_tokens, "prompt_tokens_ok": self.prompt_tokens_ok, "min_cached_ratio": self.min_cached_ratio,
            "notes": self.notes,
        })
    }
}

/// One pass and what was scraped around it.
#[derive(Debug, Clone)]
pub struct Pass {
    pub number: usize,
    pub warmup: bool,
    pub seed: u64,
    pub streams: Vec<Stream>,
    /// Δ `(accepted, drafted)` over the pass.
    pub spec: Option<(f64, f64)>,
    pub modes: Vec<String>,
}

impl Pass {
    fn json(&self, max_tokens: u64, expect_prompt_tokens: Option<u64>) -> Value {
        let s = pass_stats(&self.streams);
        let refs: Vec<&Stream> = self.streams.iter().collect();
        json!({
            "pass": self.number, "kind": if self.warmup { "warmup" } else { "warm" }, "seed": self.seed,
            "decode_tok_s": s.decode_tok_s, "decode_tokens": s.decode_tokens, "decode_window_s": s.decode_window_s,
            "tok_s_incl_ttft": s.tok_s_incl_ttft, "completion_tokens": s.completion_tokens, "wall_s": s.wall_s,
            "content_chunks": s.content_chunks,
            "ttft_ms": Dist::of(&s.ttft_ms).map(|d| d.json()), "itl_ms": Dist::of(&s.itl_ms).map(|d| d.json()),
            "spec": self.spec.map(|(a, d)| json!({"accepted": a, "drafted": d, "acceptance": if d > 0.0 { Some(a / d) } else { None }})),
            "modes": self.modes,
            "conformance": Conformance::of(&refs, max_tokens, expect_prompt_tokens).json(),
            "streams": self.streams.iter().map(Stream::json).collect::<Vec<_>>(),
        })
    }
}

/// The streamed request body of one stream.
fn stream_body(t: &Target, cfg: &DecodeConfig, prompt: &str, temperature: f64, seed: u64) -> String {
    let mut fields = json!({
        "messages": [{"role": "user", "content": prompt}], "max_tokens": cfg.max_tokens, "temperature": temperature, "seed": seed,
        "stream": true, "stream_options": {"include_usage": true},
    });
    if cfg.ignore_eos {
        fields["ignore_eos"] = json!(true);
    }
    t.body(fields, &cfg.extra_body).to_string()
}

/// One stream: connect, wait at the barrier, write, read every event.
fn run_stream(t: &Target, index: usize, prompt: Option<usize>, body: &str, epoch: Instant, barrier: &Barrier) -> Stream {
    let mut s = Stream { index, prompt, ..Stream::default() };
    let conn = t.ep.connect(t.timeout);
    // Every stream reaches the barrier, connected or not, so that none waits forever.
    barrier.wait();
    let conn = match conn {
        Ok(c) => c,
        Err(e) => {
            s.error = Some(e.to_string());
            s.end = epoch.elapsed().as_secs_f64();
            return s;
        }
    };
    let since = |at: Instant| at.saturating_duration_since(epoch).as_secs_f64();
    let mut bad = None;
    let out = conn.post_sse("/v1/chat/completions", body, &mut |data, at| {
        let v: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => {
                bad = Some(format!("an event that is not JSON: {}", data.chars().take(160).collect::<String>()));
                return false;
            }
        };
        if let Some(e) = v.get("error") {
            bad = Some(format!("the stream carried an error: {e}"));
            return false;
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            s.usage = Some(Usage {
                prompt_tokens: u["prompt_tokens"].as_u64(),
                completion_tokens: u["completion_tokens"].as_u64(),
                cached_tokens: u["prompt_tokens_details"]["cached_tokens"].as_u64(),
            });
        }
        if let Some(c) = v["choices"].get(0) {
            if openai::delta_has_text(&c["delta"]) {
                s.chunks.push(since(at));
                s.text_chars += openai::delta_chars(&c["delta"]);
            }
            if let Some(f) = c["finish_reason"].as_str() {
                s.finish_reason = Some(f.to_string());
            }
        }
        true
    });
    s.end = epoch.elapsed().as_secs_f64();
    match out {
        Ok(o) => {
            s.sent = since(o.sent);
            if let Some(b) = bad {
                s.error = Some(b);
            } else if o.end != crate::http::SseEnd::Done {
                s.error = Some("the stream ended without [DONE]".into());
            }
        }
        Err(e) => s.error = Some(e.to_string()),
    }
    s
}

/// One pass of c concurrent streams.
pub fn run_pass(t: &Target, cfg: &DecodeConfig, c: usize, temperature: f64, seed: u64, number: usize, warmup: bool) -> Result<Pass, String> {
    let before = cfg.scrape_metrics.then(|| t.metrics()).flatten();
    let prompts: Vec<(String, Option<usize>)> = (0..c).map(|i| cfg.prompt(i)).collect();
    let bodies: Vec<String> = prompts.iter().map(|(p, _)| stream_body(t, cfg, p, temperature, seed)).collect();
    let barrier = Barrier::new(c);
    let epoch = Instant::now();
    let streams: Vec<Stream> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..c)
            .map(|i| {
                let (body, prompt, barrier) = (&bodies[i], prompts[i].1, &barrier);
                scope.spawn(move || run_stream(t, i, prompt, body, epoch, barrier))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Stream { error: Some("the stream's thread panicked".into()), ..Stream::default() })).collect()
    });
    if let Some(s) = streams.iter().find(|s| s.error.is_some()) {
        return Err(format!("c{c} temperature {temperature} pass {number}: stream {} failed: {}", s.index, s.error.as_deref().unwrap_or_default()));
    }
    let after = cfg.scrape_metrics.then(|| t.metrics()).flatten();
    let (spec, modes) = match (before.as_deref(), after.as_deref()) {
        (Some(b), Some(a)) => (
            openai::spec_counters(b).zip(openai::spec_counters(a)).map(|((ab, db), (aa, da))| (aa - ab, da - db)),
            openai::modes_between(&openai::mode_counts(b), &openai::mode_counts(a)),
        ),
        _ => (None, vec![]),
    };
    Ok(Pass { number, warmup, seed, streams, spec, modes })
}

/// `c1_t0`, `c4_t0.6`: the study's names for a setting.
pub fn setting_key(c: usize, temperature: f64) -> String {
    format!("c{c}_t{temperature}")
}

/// One (concurrency, temperature) setting and its passes.
#[derive(Debug, Clone)]
pub struct Setting {
    pub concurrency: usize,
    pub temperature: f64,
    pub passes: Vec<Pass>,
}

impl Setting {
    /// The warm passes' numbers and the protocol checks over all of them.
    pub fn summary(&self, cfg: &DecodeConfig) -> Value {
        let warm: Vec<&Pass> = self.passes.iter().filter(|p| !p.warmup).collect();
        let stats: Vec<PassStats> = warm.iter().map(|p| pass_stats(&p.streams)).collect();
        let decode: Vec<f64> = stats.iter().filter_map(|s| s.decode_tok_s).collect();
        let incl: Vec<f64> = stats.iter().filter_map(|s| s.tok_s_incl_ttft).collect();
        let pooled = |f: fn(&PassStats) -> &Vec<f64>| stats.iter().flat_map(|s| f(s).iter().copied()).collect::<Vec<f64>>();
        let (ttft, itl, tpot) = (pooled(|s| &s.ttft_ms), pooled(|s| &s.itl_ms), pooled(|s| &s.tpot_ms));
        let tokens: u64 = stats.iter().map(|s| s.completion_tokens).sum();
        let chunks: u64 = stats.iter().map(|s| s.content_chunks).sum();
        let (accepted, drafted) = warm.iter().filter_map(|p| p.spec).fold((0.0, 0.0), |(a, d), (x, y)| (a + x, d + y));
        let have_spec = warm.iter().any(|p| p.spec.is_some());
        let modes: BTreeSet<&str> = warm.iter().flat_map(|p| p.modes.iter().map(String::as_str)).collect();
        let streams: Vec<&Stream> = warm.iter().flat_map(|p| p.streams.iter()).collect();
        let conformance = Conformance::of(&streams, cfg.max_tokens, cfg.expect_prompt_tokens);
        let series = |v: &[f64]| json!({"values": v, "mean": stats::mean(v), "sd": stats::sample_sd(v), "dist": Dist::of(v).map(|d| d.json())});
        json!({
            "warm_passes": warm.len(),
            "decode_tok_s": series(&decode),
            "tok_s_incl_ttft": series(&incl),
            "ttft_ms": Dist::of(&ttft).map(|d| d.json()),
            "itl_ms": Dist::of(&itl).map(|d| d.json()),
            "tpot_ms": Dist::of(&tpot).map(|d| d.json()),
            "tokens_per_chunk": if chunks > 0 { Some(tokens as f64 / chunks as f64) } else { None },
            "acceptance": if have_spec && drafted > 0.0 { Some(accepted / drafted) } else { None },
            "spec": have_spec.then(|| json!({"accepted": accepted, "drafted": drafted})),
            "modes": modes,
            "conformance": conformance.json(),
        })
    }

    pub fn json(&self, cfg: &DecodeConfig) -> Value {
        json!({
            "key": setting_key(self.concurrency, self.temperature),
            "concurrency": self.concurrency,
            "temperature": self.temperature,
            "summary": self.summary(cfg),
            "passes": self.passes.iter().map(|p| p.json(cfg.max_tokens, cfg.expect_prompt_tokens)).collect::<Vec<_>>(),
        })
    }
}

/// The whole sweep: every warm-up pass first, then warm pass p of every setting before pass p + 1.
pub fn run(t: &Target, cfg: &DecodeConfig, log: &mut dyn FnMut(String)) -> Result<Vec<Setting>, String> {
    if cfg.seeds.is_empty() || cfg.concurrency.is_empty() || cfg.temperatures.is_empty() {
        return Err("decode needs at least one seed, one concurrency and one temperature".into());
    }
    if cfg.concurrency.contains(&0) {
        return Err("a concurrency of 0 sends nothing".into());
    }
    let mut settings: Vec<Setting> = vec![];
    for &temperature in &cfg.temperatures {
        for &c in &cfg.concurrency {
            settings.push(Setting { concurrency: c, temperature, passes: vec![] });
        }
    }
    let total = cfg.warmup_passes + cfg.warm_passes;
    for number in 0..total {
        let warmup = number < cfg.warmup_passes;
        let seed = if warmup { cfg.seeds[0] } else { cfg.seeds[(number - cfg.warmup_passes) % cfg.seeds.len()] };
        for s in settings.iter_mut() {
            let p = run_pass(t, cfg, s.concurrency, s.temperature, seed, number, warmup)?;
            let st = pass_stats(&p.streams);
            log(format!(
                "{} pass {number}/{} ({}) seed {seed}: decode {:.2} tok/s · incl. TTFT {:.2} tok/s · TTFT p50 {:.1} ms · {} tokens",
                setting_key(s.concurrency, s.temperature),
                total - 1,
                if warmup { "warm-up" } else { "warm" },
                st.decode_tok_s.unwrap_or(0.0),
                st.tok_s_incl_ttft.unwrap_or(0.0),
                stats::percentile(&st.ttft_ms, 50.0).unwrap_or(0.0),
                st.completion_tokens
            ));
            s.passes.push(p);
        }
    }
    Ok(settings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(sent: f64, chunks: Vec<f64>, tokens: u64, end: f64) -> Stream {
        Stream {
            sent,
            chunks,
            end,
            usage: Some(Usage { prompt_tokens: Some(5633), completion_tokens: Some(tokens), cached_tokens: Some(5632) }),
            finish_reason: Some("length".into()),
            ..Stream::default()
        }
    }

    #[test]
    fn decode_rate_is_255_c_over_the_token_window() {
        // c1: first token at 0.5 s, the 256th at 3.05 s -> 255 / 2.55 = 100 tok/s.
        let chunks: Vec<f64> = (0..256).map(|i| 0.5 + 0.01 * i as f64).collect();
        let s = pass_stats(&[stream(0.0, chunks, 256, 3.06)]);
        assert_eq!(s.decode_tokens, 255);
        assert!((s.decode_window_s - 2.55).abs() < 1e-9);
        assert!((s.decode_tok_s.unwrap() - 100.0).abs() < 1e-9);
        assert!((s.tok_s_incl_ttft.unwrap() - 256.0 / 3.06).abs() < 1e-9);
        assert!((s.ttft_ms[0] - 500.0).abs() < 1e-9);
        assert_eq!(s.itl_ms.len(), 255);
        assert!((s.tpot_ms[0] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn concurrent_streams_share_one_window_from_the_first_first_token_to_the_last_last_token() {
        // c4, 3 tokens a chunk: the window opens at the earliest first chunk and closes at the latest last chunk.
        let mk = |start: f64| stream(0.0, (0..86).map(|i| start + 0.03 * i as f64).collect(), 256, start + 2.6);
        let streams = [mk(0.20), mk(0.21), mk(0.25), mk(0.22)];
        let s = pass_stats(&streams);
        assert_eq!((s.decode_tokens, s.completion_tokens, s.content_chunks), (4 * 255, 4 * 256, 4 * 86));
        let window = (0.25 + 0.03 * 85.0) - 0.20;
        assert!((s.decode_window_s - window).abs() < 1e-9);
        assert!((s.decode_tok_s.unwrap() - 1020.0 / window).abs() < 1e-6);
        assert!((s.wall_s - 2.85).abs() < 1e-9, "from the first request sent to the last stream's end");
        assert_eq!(s.ttft_ms.len(), 4);
        // Without usage, tokens are the chunks seen.
        let mut bare = mk(0.2);
        bare.usage = None;
        assert_eq!(bare.tokens(), 86);
        assert_eq!(pass_stats(&[]).decode_tok_s, None);
    }

    #[test]
    fn conformance_flags_early_stops_missing_usage_and_a_foreign_prompt() {
        let good = stream(0.0, vec![0.1, 0.2], 256, 0.3);
        let c = Conformance::of(&[&good, &good], 256, Some(5633));
        assert!(c.ok() && c.notes.is_empty(), "{:?}", c.notes);
        assert_eq!(c.min_cached_ratio, Some(5632.0 / 5633.0));
        let short = stream(0.0, vec![0.1], 200, 0.2);
        let c = Conformance::of(&[&good, &short], 256, Some(5633));
        assert!(!c.ok() && c.notes[0].contains("not every stream emitted 256 tokens"), "{:?}", c.notes);
        let mut foreign = good.clone();
        foreign.usage.as_mut().unwrap().prompt_tokens = Some(5640);
        let c = Conformance::of(&[&foreign], 256, Some(5633));
        assert_eq!((c.ok(), c.prompt_tokens_ok), (false, Some(false)));
        assert!(Conformance::of(&[&foreign], 256, None).ok(), "no expectation, no check");
        let mut bare = good.clone();
        bare.usage = None;
        let c = Conformance::of(&[&bare], 2, None);
        assert!(c.exact_tokens && !c.usage_reported && c.min_cached_ratio.is_none());
    }

    #[test]
    fn settings_are_named_as_the_study_named_them() {
        assert_eq!(setting_key(1, 0.0), "c1_t0");
        assert_eq!(setting_key(4, 0.6), "c4_t0.6");
        let cfg = DecodeConfig::protocol();
        assert_eq!(cfg.prompt(3), (prompts::bench_prompt(), Some(2)));
        let suite = DecodeConfig { prompts: PromptSet::Suite, ..DecodeConfig::protocol() };
        assert_eq!(suite.prompt(3).1, Some(3));
        assert_eq!(suite.prompt(9).1, Some(1));
        let file = DecodeConfig { prompt_text: Some(("hi".into(), "file:x".into())), ..DecodeConfig::protocol() };
        assert_eq!((file.prompt(0), file.prompt_source()), (("hi".to_string(), None), "file:x".to_string()));
    }
}

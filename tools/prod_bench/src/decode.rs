//! The decode benchmark, by the protocol of the baseline study (vLLM fork at commit f3884eb): for each concurrency c (1, 4, 8) and temperature, one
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
//! A pass with a stream that brought its tokens in one piece has no decode tok/s: nothing says when
//! they were made.
//!
//! **Batches.** Streams that share the bench prompt share its tokens, so they say little about a
//! server with c users. With [`PromptSet::Suite`] stream i sends suite prompt i, as the study's own
//! sweep did, at c4, c8 and c16. At temperature 0 every prompt first runs alone (one discarded pass,
//! then the reference), and each stream of a batch is held against the text its prompt got alone:
//! a server that hands one conversation the state of another is fast and wrong.
//!
//! **K.** A sweep can ask for several K ([`DecodeConfig::k`]): every setting then runs at each of
//! them, interleaved like everything else. The prompts run alone at the first. Speculation changes no
//! token at temperature 0, so that one reference holds for all of them.
//!
//! A request at K = 0 writes no KV rows of the drafter. One that drafts and goes on from its prefix has drafts
//! like no user of the server gets, and so has whatever goes on from that. The prompts alone at K = 0 therefore
//! leave the prefix cache as it is, and a sweep ends where the server resumes a request with drafts from what only
//! K = 0 has computed ([`Undrafted`]).
//!
//! **Kinds of text.** With [`PromptSet::Kinds`] one stream decodes each of five kinds of text
//! ([`prompts::KINDS`]), from a file copied with two edits to code that was never written.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Barrier;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::http::{Connection, HttpError, SseEnd};
use crate::k::K;
use crate::openai::{self, ServerKind, SpecCounters, Target};
use crate::prompts::{self, KINDS};
use crate::report;
use crate::stats::{self, Dist};

/// Which prompt each stream of a pass sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSet {
    /// Every stream sends the same prompt: the bench prompt, or `--prompt-file`.
    Same,
    /// Stream i sends suite prompt i: up to c8 the study's historical sweep (`measure(c)`).
    Suite,
    /// One stream, once for each kind of text of [`prompts::KINDS`].
    Kinds,
}

impl PromptSet {
    pub fn name(&self) -> &'static str {
        match self {
            PromptSet::Same => "same",
            PromptSet::Suite => "suite",
            PromptSet::Kinds => "kinds",
        }
    }
}

/// What one stream sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub text: String,
    /// The first characters of the answer, given with the question.
    pub start: Option<&'static str>,
    /// Its index among the suite prompts, when it is one.
    pub suite: Option<usize>,
    /// The `usage.prompt_tokens` the server must report for it; `None` skips the check.
    pub tokens: Option<u64>,
}

impl Prompt {
    /// The fingerprint of all that is sent.
    pub fn fingerprint(&self) -> String {
        prompts::fingerprint(&format!("{}{}", self.text, self.start.unwrap_or_default()))
    }
}

/// The `usage.prompt_tokens` every stream must report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectTokens {
    /// What a suite prompt counts as on the study's server; another prompt is not checked.
    Protocol,
    Exactly(u64),
    Unchecked,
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
    /// The K to measure, each in every setting. Empty: the server's own, whatever that is.
    pub k: Vec<K>,
    /// `--prompt-file`: replaces the bench prompt for `PromptSet::Same`.
    pub prompt_text: Option<(String, String)>,
    pub expect_tokens: ExpectTokens,
    pub extra_body: Map<String, Value>,
    /// Scrape `/metrics` around each pass (MTP acceptance, mode tag).
    pub scrape_metrics: bool,
}

impl DecodeConfig {
    /// The protocol of the baseline study (vLLM fork at commit f3884eb): c1/c4/c8, temperature 0, 1 + 5 passes, seeds 42–46, 256 tokens, `ignore_eos`.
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
            k: vec![],
            prompt_text: None,
            expect_tokens: ExpectTokens::Protocol,
            extra_body: Map::new(),
            scrape_metrics: true,
        }
    }

    /// The prompt of stream `i`, or of kind `i` of text.
    fn prompt(&self, i: usize) -> Prompt {
        let suite = |i: usize| (prompts::suite_prompt(i), None, Some(i), Some(prompts::SUITE_PROMPT_TOKENS[i]));
        let (text, start, suite, protocol) = match (&self.prompts, &self.prompt_text) {
            (PromptSet::Same, Some((text, _))) => (text.clone(), None, None, None),
            (PromptSet::Same, None) => suite(prompts::BENCH_PROMPT_INDEX),
            (PromptSet::Suite, _) => suite(i % prompts::SUITE_PROMPTS),
            (PromptSet::Kinds, _) => (KINDS[i].prompt().into(), Some(KINDS[i].start), None, Some(KINDS[i].tokens)),
        };
        let tokens = match self.expect_tokens {
            ExpectTokens::Protocol => protocol,
            ExpectTokens::Exactly(n) => Some(n),
            ExpectTokens::Unchecked => None,
        };
        Prompt { text, start, suite, tokens }
    }

    /// The K of the settings, in order; `None` asks for none.
    fn axis(&self) -> Vec<Option<K>> {
        if self.k.is_empty() {
            vec![None]
        } else {
            self.k.iter().copied().map(Some).collect()
        }
    }

    /// What a pass of the sweep measures, in its order.
    fn settings(&self) -> Vec<Setting> {
        let mut all = vec![];
        for &temperature in &self.temperatures {
            for k in self.axis() {
                let key = |c: usize, of: &str| setting_key(c, temperature, of, k);
                match self.prompts {
                    PromptSet::Kinds => {
                        all.extend(KINDS.iter().enumerate().map(|(i, kind)| Setting::new(key(1, kind.name), vec![self.prompt(i)], temperature, k)));
                    }
                    PromptSet::Same => {
                        all.extend(self.concurrency.iter().map(|&c| Setting::new(key(c, ""), vec![self.prompt(0); c], temperature, k)));
                    }
                    PromptSet::Suite => {
                        let own = |c: usize| (0..c).map(|i| self.prompt(i)).collect();
                        all.extend(self.concurrency.iter().map(|&c| Setting::new(key(c, "suite"), own(c), temperature, k)));
                    }
                }
            }
        }
        all
    }

    /// The keys of what a pass of the sweep measures.
    pub fn keys(&self) -> Vec<String> {
        self.settings().into_iter().map(|s| s.key).collect()
    }

    /// How many suite prompts run alone first: those a batch at temperature 0 is held against.
    pub(crate) fn solo_prompts(&self) -> usize {
        let largest = self.concurrency.iter().copied().max().unwrap_or(0);
        if self.prompts == PromptSet::Suite && self.temperatures.contains(&0.0) && largest > 1 {
            largest.min(prompts::SUITE_PROMPTS)
        } else {
            0
        }
    }

    pub fn prompt_source(&self) -> String {
        match (&self.prompts, &self.prompt_text) {
            (PromptSet::Same, Some((_, source))) => source.clone(),
            (PromptSet::Same, None) => {
                format!("builtin: bench prompt of the baseline study, vLLM fork at commit f3884eb (suite prompt {})", prompts::BENCH_PROMPT_INDEX)
            }
            (PromptSet::Suite, _) => "builtin: suite prompts of the baseline study, vLLM fork at commit f3884eb; stream i sends prompt i".into(),
            (PromptSet::Kinds, _) => "builtin: five kinds of text, one setting for each".into(),
        }
    }

    pub fn json(&self) -> Value {
        let first = self.prompt(0);
        json!({
            "concurrency": self.concurrency, "k": self.k.iter().map(|k| k.json()).collect::<Vec<_>>(),
            "temperatures": self.temperatures, "warmup_passes": self.warmup_passes,
            "warm_passes": self.warm_passes, "seeds": self.seeds, "max_tokens": self.max_tokens, "ignore_eos": self.ignore_eos,
            "prompts": self.prompts.name(), "prompt_source": self.prompt_source(), "prompt_blake3_16": first.fingerprint(),
            "prompt_chars": first.text.chars().count(), "extra_body": self.extra_body,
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
    /// The suite prompt it sent, if it was one, and the prompt tokens the server had to count.
    pub prompt: Option<usize>,
    pub expect_prompt_tokens: Option<u64>,
    pub sent: f64,
    /// Arrival of every content-bearing chunk.
    pub chunks: Vec<f64>,
    pub end: f64,
    pub usage: Option<Usage>,
    pub finish_reason: Option<String>,
    pub reasoning: String,
    pub content: String,
    pub error: Option<String>,
    /// The status the server answered with, where that was all it answered.
    pub status: Option<u16>,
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

    /// Whether its tokens came all at once, as through a proxy that holds an answer back until it is whole: they have an end
    /// then, and no rate.
    fn in_one_piece(&self) -> bool {
        self.tokens() > 1 && self.chunks.len() < 2
    }

    /// What is wrong with an answer whose `usage` counts tokens of which no text came: nothing says that they were made, or
    /// when. Taken as it is, its tokens are in a pass's tok/s incl. TTFT, and the stream is missing from the TTFT of the pass,
    /// having none.
    fn counted_without_text(&self) -> Option<String> {
        (self.chunks.is_empty() && self.tokens() > 0).then(|| format!("the server counted {} tokens and sent no text", self.tokens()))
    }

    /// Writes the request on an open connection and reads every event of the answer.
    pub(crate) fn ask(&mut self, conn: Result<Connection, HttpError>, body: &str, epoch: Instant) {
        let since = |at: Instant| at.saturating_duration_since(epoch).as_secs_f64();
        let mut bad = None;
        let mut event = |data: &str, at: Instant| {
            let v: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => {
                    bad = Some(format!("an event that is not JSON: {}", data.chars().take(160).collect::<String>()));
                    return false;
                }
            };
            if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                self.usage = Some(Usage {
                    prompt_tokens: u["prompt_tokens"].as_u64(),
                    completion_tokens: u["completion_tokens"].as_u64(),
                    cached_tokens: u["prompt_tokens_details"]["cached_tokens"].as_u64(),
                });
            }
            if let Some(c) = v["choices"].get(0) {
                if openai::delta_has_text(&c["delta"]) {
                    self.chunks.push(since(at));
                    let (reasoning, content) = openai::delta_text(&c["delta"]);
                    self.reasoning.push_str(reasoning);
                    self.content.push_str(content);
                }
                if let Some(f) = c["finish_reason"].as_str() {
                    self.finish_reason = Some(f.to_string());
                }
            }
            bad = openai::failure(&v);
            bad.is_none()
        };
        let out = conn.and_then(|c| c.post_sse("/v1/chat/completions", body, &mut event));
        self.end = epoch.elapsed().as_secs_f64();
        match out {
            Ok(o) => {
                self.sent = since(o.sent);
                self.error = bad.or_else(|| (o.end != SseEnd::Done).then(|| "the stream ended without [DONE]".into()));
            }
            Err(e) => {
                self.error = Some(e.to_string());
                if let HttpError::Status { status, .. } = e {
                    self.status = Some(status);
                }
            }
        }
    }

    /// What was generated: the reasoning, then the answer.
    pub fn text(&self) -> String {
        format!("{}{}", self.reasoning, self.content)
    }

    /// Where the text leaves the one its prompt got alone, among the `solo` texts.
    fn leaves_solo_at(&self, solo: &Solo) -> Option<usize> {
        leaves_at(solo.get(&self.prompt?)?, &self.text())
    }

    fn json(&self, solo: &Solo) -> Value {
        let u = self.usage.clone().unwrap_or_default();
        let round = |x: f64| (x * 1e6).round() / 1e6;
        let (text, leaves) = (self.text(), self.leaves_solo_at(solo));
        json!({
            "stream": self.index, "prompt": self.prompt, "sent_s": round(self.sent), "first_s": self.chunks.first().map(|x| round(*x)),
            "last_s": self.chunks.last().map(|x| round(*x)), "end_s": round(self.end), "ttft_ms": self.ttft_ms(), "tpot_ms": self.tpot_ms(),
            "completion_tokens": u.completion_tokens, "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
            "usage_reported": self.usage.is_some(), "finish_reason": self.finish_reason, "content_chunks": self.chunks.len(),
            "text_chars": text.chars().count(), "text_blake3_16": prompts::fingerprint(&text), "error": self.error,
            // The text itself only as the evidence of a stream that did not get what its prompt gets alone.
            "leaves_solo_at": leaves, "text": leaves.map(|_| text),
            // Raw evidence: every chunk's arrival after the request was written, ms.
            "chunk_offsets_ms": self.chunks.iter().map(|t| ((t - self.sent) * 1e6).round() / 1e3).collect::<Vec<f64>>(),
        })
    }
}

/// The text each suite prompt got when it ran alone, by the prompt's index.
pub type Solo = BTreeMap<usize, String>;

/// The first character where `text` is not `alone` any more; `None` when it is the same text.
pub fn leaves_at(alone: &str, text: &str) -> Option<usize> {
    (alone != text).then(|| alone.chars().zip(text.chars()).take_while(|(a, b)| a == b).count())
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
    // Between streams of one piece each lies only how far apart they were answered: a window without the decode in it.
    let timed = decode_window_s > 0.0 && !streams.iter().any(Stream::in_one_piece);
    PassStats {
        decode_tokens,
        decode_window_s,
        decode_tok_s: (timed && decode_tokens > 0).then(|| decode_tokens as f64 / decode_window_s),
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
    /// Every stream reported the prompt length expected of it (`None`: not checked).
    pub prompt_tokens_ok: Option<bool>,
    /// Smallest `cached_tokens ÷ prompt_tokens` over the streams that report it.
    pub min_cached_ratio: Option<f64>,
    pub notes: Vec<String>,
}

impl Conformance {
    pub fn of(streams: &[&Stream], max_tokens: u64) -> Conformance {
        let exact_tokens = streams.iter().all(|s| s.tokens() == max_tokens);
        let usage_reported = streams.iter().all(|s| s.usage.as_ref().is_some_and(|u| u.completion_tokens.is_some()));
        let finish_length = streams.iter().all(|s| s.finish_reason.as_deref() == Some("length"));
        let prompt_tokens: BTreeSet<u64> = streams.iter().filter_map(|s| s.usage.as_ref()?.prompt_tokens).collect();
        let expected: Option<BTreeSet<u64>> = streams.iter().map(|s| s.expect_prompt_tokens).collect();
        let as_expected = |s: &&Stream| s.usage.as_ref().and_then(|u| u.prompt_tokens) == s.expect_prompt_tokens;
        let prompt_tokens_ok = expected.as_ref().map(|_| streams.iter().all(as_expected));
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
                "prompt tokens {prompt_tokens:?}, expected {:?}: not the protocol's prompt as this server tokenizes it",
                expected.unwrap_or_default()
            ));
        }
        let whole = streams.iter().filter(|s| s.in_one_piece()).count();
        if whole > 0 {
            notes.push(format!("{whole} of {} streams brought their tokens in one piece: a pass with one of them has no decode tok/s", streams.len()));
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
    /// The draft counters' growth over the pass.
    pub spec: Option<SpecCounters>,
    pub modes: Vec<String>,
}

impl Pass {
    fn json(&self, max_tokens: u64, solo: &Solo) -> Value {
        let s = pass_stats(&self.streams);
        let refs: Vec<&Stream> = self.streams.iter().collect();
        json!({
            "pass": self.number, "kind": if self.warmup { "warmup" } else { "warm" }, "seed": self.seed,
            "decode_tok_s": s.decode_tok_s, "decode_tokens": s.decode_tokens, "decode_window_s": s.decode_window_s,
            "tok_s_incl_ttft": s.tok_s_incl_ttft, "completion_tokens": s.completion_tokens, "wall_s": s.wall_s,
            "content_chunks": s.content_chunks,
            "ttft_ms": Dist::of(&s.ttft_ms).map(|d| d.json()), "itl_ms": Dist::of(&s.itl_ms).map(|d| d.json()),
            "spec": self.spec.map(SpecCounters::json),
            "modes": self.modes,
            "conformance": Conformance::of(&refs, max_tokens).json(),
            "streams": self.streams.iter().map(|s| s.json(solo)).collect::<Vec<_>>(),
        })
    }
}

/// The streamed request body of one stream.
pub(crate) fn stream_body(t: &Target, cfg: &DecodeConfig, prompt: &Prompt, temperature: f64, seed: u64, k: Option<K>) -> String {
    let mut messages = vec![json!({"role": "user", "content": prompt.text})];
    messages.extend(prompt.start.map(|start| json!({"role": "assistant", "content": start})));
    let mut fields = json!({
        "messages": messages, "max_tokens": cfg.max_tokens, "temperature": temperature, "seed": seed,
        "stream": true, "stream_options": {"include_usage": true},
    });
    if cfg.ignore_eos {
        fields["ignore_eos"] = json!(true);
    }
    if prompt.start.is_some() {
        fields["continue_final_message"] = json!(true);
        if t.kind != ServerKind::Sparkplug {
            // vLLM's default is true, which it refuses together with a message to continue.
            fields["add_generation_prompt"] = json!(false);
        }
    }
    if let Some(k) = k.and_then(K::field) {
        fields["x_mtp_k"] = json!(k);
    }
    t.body(fields, &cfg.extra_body).to_string()
}

/// One stream: connect, wait at the barrier, write, read every event.
fn run_stream(t: &Target, index: usize, prompt: &Prompt, body: &str, epoch: Instant, barrier: &Barrier) -> Stream {
    let mut s = Stream { index, prompt: prompt.suite, expect_prompt_tokens: prompt.tokens, ..Stream::default() };
    let conn = t.ep.connect(t.timeout);
    // Every stream reaches the barrier, connected or not, so that none waits forever.
    barrier.wait();
    s.ask(conn, body, epoch);
    s.error = s.error.take().or_else(|| s.counted_without_text());
    s
}

/// `c1_t0`, `c4_t0.6`: the study's names for a setting. `of` says what the streams send when it is not
/// the bench prompt (`c4_t0_suite`, `c1_t0_edit`), and `_k1` or `_kauto` which K was asked for.
pub fn setting_key(c: usize, temperature: f64, of: &str, k: Option<K>) -> String {
    let of = if of.is_empty() { String::new() } else { format!("_{of}") };
    format!("c{c}_t{temperature}{of}{}", k.map(|k| format!("_k{k}")).unwrap_or_default())
}

/// One measurement: what its streams send at once, and its passes.
#[derive(Debug, Clone)]
pub struct Setting {
    pub key: String,
    /// The prompt of each stream.
    pub prompts: Vec<Prompt>,
    pub temperature: f64,
    /// The K its requests ask for; `None`: they name none.
    pub k: Option<K>,
    pub passes: Vec<Pass>,
}

impl Setting {
    pub fn new(key: String, prompts: Vec<Prompt>, temperature: f64, k: Option<K>) -> Setting {
        Setting { key, prompts, temperature, k, passes: vec![] }
    }

    /// Runs one pass and keeps it: every stream at once.
    pub fn run_pass(&mut self, t: &Target, cfg: &DecodeConfig, seed: u64, number: usize, warmup: bool) -> Result<PassStats, String> {
        let before = cfg.scrape_metrics.then(|| t.metrics()).flatten();
        let bodies: Vec<String> = self.prompts.iter().map(|p| stream_body(t, cfg, p, self.temperature, seed, self.k)).collect();
        let barrier = Barrier::new(bodies.len());
        let epoch = Instant::now();
        let streams: Vec<Stream> = std::thread::scope(|scope| {
            let handles: Vec<_> = bodies
                .iter()
                .zip(&self.prompts)
                .enumerate()
                .map(|(i, (body, prompt))| {
                    let barrier = &barrier;
                    scope.spawn(move || run_stream(t, i, prompt, body, epoch, barrier))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Stream { error: Some("the stream's thread panicked".into()), ..Stream::default() }))
                .collect()
        });
        if let Some(s) = streams.iter().find(|s| s.error.is_some()) {
            return Err(format!("{} pass {number}: stream {} failed: {}", self.key, s.index, s.error.as_deref().unwrap_or_default()));
        }
        let after = cfg.scrape_metrics.then(|| t.metrics()).flatten();
        let (spec, modes) = match (before.as_deref(), after.as_deref()) {
            (Some(b), Some(a)) => (
                openai::spec_counters(b).zip(openai::spec_counters(a)).map(|(b, a)| a.since(b)),
                openai::modes_between(&openai::mode_counts(b), &openai::mode_counts(a)),
            ),
            _ => (None, vec![]),
        };
        let stats = pass_stats(&streams);
        self.passes.push(Pass { number, warmup, seed, streams, spec, modes });
        Ok(stats)
    }

    /// Every stream of every pass, the warm-up included, held against the text its prompt got alone;
    /// null without a reference.
    fn as_solo(&self, solo: &Solo) -> Value {
        let streams: Vec<(&Pass, &Stream)> = self.passes.iter().flat_map(|p| p.streams.iter().map(move |s| (p, s))).collect();
        if !streams.iter().all(|(_, s)| s.prompt.is_some_and(|i| solo.contains_key(&i))) {
            return Value::Null;
        }
        let differing: Vec<String> = streams
            .iter()
            .filter_map(|(p, s)| {
                Some(format!("pass {} stream {} leaves the text of its prompt alone at character {}", p.number, s.index, s.leaves_solo_at(solo)?))
            })
            .collect();
        json!({"streams": streams.len(), "differing": differing.len(), "first": differing.first()})
    }

    /// The warm passes' numbers and the protocol checks over all of them.
    pub fn summary(&self, cfg: &DecodeConfig, solo: &Solo) -> Value {
        let warm: Vec<&Pass> = self.passes.iter().filter(|p| !p.warmup).collect();
        let stats: Vec<PassStats> = warm.iter().map(|p| pass_stats(&p.streams)).collect();
        let decode: Vec<f64> = stats.iter().filter_map(|s| s.decode_tok_s).collect();
        let incl: Vec<f64> = stats.iter().filter_map(|s| s.tok_s_incl_ttft).collect();
        let pooled = |f: fn(&PassStats) -> &Vec<f64>| stats.iter().flat_map(|s| f(s).iter().copied()).collect::<Vec<f64>>();
        let (ttft, itl, tpot) = (pooled(|s| &s.ttft_ms), pooled(|s| &s.itl_ms), pooled(|s| &s.tpot_ms));
        let tokens: u64 = stats.iter().map(|s| s.completion_tokens).sum();
        let chunks: u64 = stats.iter().map(|s| s.content_chunks).sum();
        let spec = warm.iter().filter_map(|p| p.spec).reduce(SpecCounters::plus);
        let modes: BTreeSet<&str> = warm.iter().flat_map(|p| p.modes.iter().map(String::as_str)).collect();
        let streams: Vec<&Stream> = warm.iter().flat_map(|p| p.streams.iter()).collect();
        let conformance = Conformance::of(&streams, cfg.max_tokens);
        let series = |v: &[f64]| json!({"values": v, "mean": stats::mean(v), "sd": stats::sample_sd(v), "dist": Dist::of(v).map(|d| d.json())});
        json!({
            "warm_passes": warm.len(),
            "decode_tok_s": series(&decode),
            "tok_s_incl_ttft": series(&incl),
            "ttft_ms": Dist::of(&ttft).map(|d| d.json()),
            "itl_ms": Dist::of(&itl).map(|d| d.json()),
            "tpot_ms": Dist::of(&tpot).map(|d| d.json()),
            "tokens_per_chunk": if chunks > 0 { Some(tokens as f64 / chunks as f64) } else { None },
            "acceptance": spec.and_then(SpecCounters::acceptance),
            "drafts_per_step": spec.and_then(SpecCounters::drafts_per_step),
            "spec": spec.map(SpecCounters::json),
            "modes": modes,
            "as_solo": self.as_solo(solo),
            "conformance": conformance.json(),
        })
    }

    pub fn json(&self, cfg: &DecodeConfig, solo: &Solo) -> Value {
        json!({
            "key": self.key,
            "concurrency": self.prompts.len(),
            "temperature": self.temperature,
            "k": self.k.map(K::json),
            "prompts_blake3_16": self.prompts.iter().map(Prompt::fingerprint).collect::<Vec<_>>(),
            "summary": self.summary(cfg, solo),
            "passes": self.passes.iter().map(|p| p.json(cfg.max_tokens, solo)).collect::<Vec<_>>(),
        })
    }
}

/// What a sweep measured.
#[derive(Debug, Clone)]
pub struct Sweep {
    /// Each suite prompt alone at temperature 0, when a batch is held against it.
    pub solo: Vec<Setting>,
    pub settings: Vec<Setting>,
    /// Settings measured once more ([`Sweep::measure_again`]).
    pub again: Vec<Setting>,
}

impl Sweep {
    /// Measures some of the settings once more, by key, and keeps both measurements.
    pub fn measure_again(&mut self, t: &Target, cfg: &DecodeConfig, keys: &[String], log: &mut dyn FnMut(String)) -> Result<(), String> {
        self.again = cfg.settings().into_iter().filter(|s| keys.contains(&s.key)).collect();
        interleaved(t, cfg, &mut self.again, log)
    }

    pub fn json(&self, cfg: &DecodeConfig) -> Value {
        let (none, mut texts) = (Solo::new(), Solo::new());
        let mut solo = vec![];
        for s in &self.solo {
            let mut j = s.json(cfg, &none);
            // An empty text is no reference: any number of streams can agree on nothing.
            let alone = s.passes.last().and_then(|p| p.streams.first()).and_then(|s| Some((s.prompt?, s.text())));
            if let Some((i, text)) = alone.filter(|(_, text)| !text.is_empty()) {
                j["text"] = json!(text);
                texts.insert(i, text);
            }
            solo.push(j);
        }
        // The reference is greedy: it says nothing of a sampled text.
        let json = |s: &Setting| {
            let mut j = s.json(cfg, if s.temperature == 0.0 { &texts } else { &none });
            // A kind of text is read, not taken for granted: the last pass's is kept.
            if let (PromptSet::Kinds, Some(last)) = (&cfg.prompts, s.passes.last().and_then(|p| p.streams.first())) {
                let text = last.text();
                let (copied, repeated) = prompts::origin(&s.prompts[0].text, &text).unzip();
                (j["text"], j["copied"], j["repeated"]) = (json!(text), json!(copied), json!(repeated));
            }
            j
        };
        let mut results = json!({"solo": solo, "settings": self.settings.iter().map(json).collect::<Vec<_>>()});
        if !self.again.is_empty() {
            results["again"] = self.again.iter().map(json).collect();
        }
        results
    }
}

/// The prompts that only requests at K = 0 have computed since a sweep began, and how much of each the server had
/// cached before that. A request with drafts that finds more of one goes on from KV rows its drafter never wrote.
#[derive(Default)]
struct Undrafted(BTreeMap<String, Option<u64>>);

impl Undrafted {
    /// Takes note of the last pass of a setting, or says what is wrong with it.
    fn check(&mut self, s: &Setting) -> Result<(), String> {
        let Some(pass) = s.passes.last() else { return Ok(()) };
        // Streams with one prompt may go on from each other, so the one that found the least counts.
        let mut found: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for (prompt, stream) in s.prompts.iter().zip(&pass.streams) {
            let Some((cached, tokens)) = stream.usage.as_ref().and_then(|u| u.cached_tokens.zip(u.prompt_tokens)) else { continue };
            let least = found.entry(prompt.fingerprint()).or_insert((cached, tokens));
            least.0 = least.0.min(cached);
        }
        for (prompt, (cached, tokens)) in found {
            if s.k == Some(K::Fixed(0)) {
                self.0.entry(prompt).or_insert(Some(cached));
                continue;
            }
            // Two prompts may begin alike, with the template or the task: that much of one may come from the other.
            let before = self.0.insert(prompt, None).flatten();
            if before.is_some_and(|before| cached > before) && 2 * cached > tokens {
                return Err(format!(
                    "{} pass {}: {cached} of {tokens} prompt tokens came from what a request at K = 0 left in the prefix cache. \
                     The drafter's KV rows are not among it, so this server's drafts cannot be measured after K = 0",
                    s.key, pass.number
                ));
            }
        }
        Ok(())
    }
}

/// One pass of a setting, and a line of progress.
fn logged_pass(
    t: &Target,
    cfg: &DecodeConfig,
    s: &mut Setting,
    seed: u64,
    (number, last): (usize, usize),
    warmup: bool,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let st = s.run_pass(t, cfg, seed, number, warmup)?;
    log(format!(
        "{} pass {number}/{last} ({}) seed {seed}: decode {} tok/s · incl. TTFT {} tok/s · TTFT p50 {} ms · {} tokens",
        s.key,
        if warmup { "warm-up" } else { "warm" },
        report::num(st.decode_tok_s, 2),
        report::num(st.tok_s_incl_ttft, 2),
        report::num(stats::percentile(&st.ttft_ms, 50.0), 1),
        st.completion_tokens
    ));
    Ok(())
}

/// Every warm-up pass, then warm pass p of every setting before pass p + 1.
fn interleaved(t: &Target, cfg: &DecodeConfig, settings: &mut [Setting], log: &mut dyn FnMut(String)) -> Result<(), String> {
    let total = cfg.warmup_passes + cfg.warm_passes;
    let mut undrafted = Undrafted::default();
    for number in 0..total {
        let warmup = number < cfg.warmup_passes;
        let seed = if warmup { cfg.seeds[0] } else { cfg.seeds[(number - cfg.warmup_passes) % cfg.seeds.len()] };
        for s in settings.iter_mut() {
            logged_pass(t, cfg, s, seed, (number, total - 1), warmup, log)?;
            undrafted.check(s)?;
        }
    }
    Ok(())
}

/// The whole sweep: the prompts alone, then the passes of every setting, interleaved.
pub fn run(t: &Target, cfg: &DecodeConfig, log: &mut dyn FnMut(String)) -> Result<Sweep, String> {
    if cfg.seeds.is_empty() || cfg.concurrency.is_empty() || cfg.temperatures.is_empty() {
        return Err("decode needs at least one seed, one concurrency and one temperature".into());
    }
    if cfg.concurrency.contains(&0) {
        return Err("a concurrency of 0 sends nothing".into());
    }
    let first = cfg.axis()[0];
    let mut solo: Vec<Setting> = (0..cfg.solo_prompts()).map(|i| Setting::new(format!("solo_p{i}"), vec![cfg.prompt(i)], 0.0, first)).collect();
    let mut alone = cfg.clone();
    if first == Some(K::Fixed(0)) {
        alone.extra_body.insert("x_cache".into(), json!("bypass"));
    }
    for s in solo.iter_mut() {
        logged_pass(t, &alone, s, cfg.seeds[0], (0, 1), true, log)?;
        logged_pass(t, &alone, s, cfg.seeds[0], (1, 1), false, log)?;
    }
    let mut settings = cfg.settings();
    // `_suite` names a prompt of its own for each stream. Beyond the last suite prompt the first ones are sent again.
    for s in settings.iter().filter(|s| cfg.prompts == PromptSet::Suite && s.prompts.len() > prompts::SUITE_PROMPTS) {
        log(format!(
            "{}: {} streams on {} suite prompts: some of them share one, and with it its tokens. This is not the rate of {} texts",
            s.key,
            s.prompts.len(),
            prompts::SUITE_PROMPTS,
            s.prompts.len()
        ));
    }
    interleaved(t, cfg, &mut settings, log)?;
    Ok(Sweep { solo, settings, again: vec![] })
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::time::Duration;

    use super::*;
    use crate::http::testing::{chunked, serve};
    use crate::http::Endpoint;

    fn stream(sent: f64, chunks: Vec<f64>, tokens: u64, end: f64) -> Stream {
        Stream {
            sent,
            chunks,
            end,
            usage: Some(Usage { prompt_tokens: Some(5633), completion_tokens: Some(tokens), cached_tokens: Some(5632) }),
            expect_prompt_tokens: Some(5633),
            finish_reason: Some("length".into()),
            ..Stream::default()
        }
    }

    #[test]
    fn a_stream_has_failed_if_the_server_gave_it_up_or_broke_off() {
        let ask = |events: &[&Value], end: &str| {
            let wire: String = events.iter().map(|e| format!("data: {e}\n\n")).chain([end.to_string()]).collect();
            let url = serve(move |_, mut s| {
                let _ = s.write_all(chunked("text/event-stream", &[&wire]).as_bytes());
            });
            let mut stream = Stream::default();
            stream.ask(Endpoint::parse(&url, None).unwrap().connect(Duration::from_secs(5)), "{}", Instant::now());
            stream
        };
        let event = |delta: Value, reason: Value| json!({"error": null, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]});
        let (text, usage) = (event(json!({"content": "four"}), Value::Null), json!({"choices": [], "usage": {"completion_tokens": 3}}));
        let (ended, aborted) = (event(json!({}), json!("length")), event(json!({"content": " or"}), json!("abort")));
        const DONE: &str = "data: [DONE]\n\n";

        let whole = ask(&[&text, &ended, &usage], DONE);
        assert_eq!((whole.error, whole.finish_reason.as_deref(), whole.usage.and_then(|u| u.completion_tokens)), (None, Some("length"), Some(3)));
        // It ends as a whole one does. What there was of it stays in the result.
        let gone = ask(&[&text, &aborted, &usage], DONE);
        assert_eq!(gone.error.as_deref(), Some("the server gave the request up (finish_reason `abort`)"));
        assert_eq!((gone.finish_reason.as_deref(), gone.content.as_str(), gone.chunks.len()), (Some("abort"), "four or", 2));
        let error = json!({"error": {"code": "device_fault"}});
        assert_eq!(ask(&[&text, &error], "").error.as_deref(), Some(r#"the answer carries an error: {"code":"device_fault"}"#));
        assert_eq!(ask(&[&text, &ended], "").error.as_deref(), Some("the stream ended without [DONE]"));
        // An error that ends like an answer: what came before it is not all there was to be.
        let bare = json!({"object": "error", "message": "out of memory", "code": 500});
        assert!(ask(&[&text, &bare], DONE).error.is_some_and(|why| why.contains("out of memory")));
    }

    #[test]
    fn tokens_that_are_counted_and_never_sent_fail_the_stream() {
        let ask = |events: Vec<Value>| {
            let wire: String = events.iter().map(|e| format!("data: {e}\n\n")).chain(["data: [DONE]\n\n".to_string()]).collect();
            let url = serve(move |_, mut s| {
                let _ = s.write_all(chunked("text/event-stream", &[&wire]).as_bytes());
            });
            let t = Target {
                ep: Endpoint::parse(&url, None).unwrap(),
                model: "m".into(),
                kind: ServerKind::Vllm,
                entry: Value::Null,
                timeout: Duration::from_secs(5),
            };
            run_stream(&t, 0, &DecodeConfig::protocol().prompt(0), "{}", Instant::now(), &Barrier::new(1))
        };
        let event = |delta: Value, reason: Value| json!({"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]});
        let usage = |n: u64| json!({"choices": [], "usage": {"completion_tokens": n}});
        let empty = ask(vec![event(json!({"role": "assistant"}), Value::Null), event(json!({}), json!("length")), usage(256)]);
        assert_eq!(empty.error.as_deref(), Some("the server counted 256 tokens and sent no text"));
        let told = ask(vec![event(json!({"content": "four"}), Value::Null), event(json!({}), json!("length")), usage(256)]);
        assert_eq!((told.error, told.chunks.len()), (None, 1));
        // An answer of no tokens claims nothing: it is a stream that stopped early, which the protocol check names.
        assert_eq!(ask(vec![event(json!({}), json!("stop")), usage(0)]).error, None);

        // What such a stream did to a pass when it was taken as an answer: one stream decodes 256 tokens in 2.8 s, the
        // other is answered after 10 ms with a count and no text.
        let steady = stream(0.0, (0..256).map(|i| 0.25 + 0.01 * f64::from(i)).collect(), 256, 2.81);
        let s = pass_stats(&[steady.clone(), stream(0.0, vec![], 256, 0.01)]);
        let alone = pass_stats(&[steady]);
        assert!((s.tok_s_incl_ttft.unwrap() - 512.0 / 2.81).abs() < 1e-9 && (alone.tok_s_incl_ttft.unwrap() - 256.0 / 2.81).abs() < 1e-9);
        assert_eq!((s.ttft_ms.len(), s.decode_tok_s), (1, None), "one TTFT for two streams");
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
        let c = Conformance::of(&[&good, &good], 256);
        assert!(c.ok() && c.notes.is_empty(), "{:?}", c.notes);
        assert_eq!(c.min_cached_ratio, Some(5632.0 / 5633.0));
        let short = stream(0.0, vec![0.1], 200, 0.2);
        let c = Conformance::of(&[&good, &short], 256);
        assert!(!c.ok() && c.notes[0].contains("not every stream emitted 256 tokens"), "{:?}", c.notes);
        let mut foreign = good.clone();
        foreign.usage.as_mut().unwrap().prompt_tokens = Some(5640);
        let c = Conformance::of(&[&good, &foreign], 256);
        assert_eq!((c.ok(), c.prompt_tokens_ok), (false, Some(false)));
        assert!(c.notes[0].contains("prompt tokens {5633, 5640}, expected {5633}"), "{:?}", c.notes);
        // Each stream is held to its own prompt.
        foreign.expect_prompt_tokens = Some(5640);
        assert_eq!(Conformance::of(&[&good, &foreign], 256).prompt_tokens_ok, Some(true));
        foreign.expect_prompt_tokens = None;
        let c = Conformance::of(&[&foreign], 256);
        assert_eq!((c.ok(), c.prompt_tokens_ok), (true, None), "no expectation, no check");
        let bare = Stream { usage: None, expect_prompt_tokens: None, ..good.clone() };
        let c = Conformance::of(&[&bare], 2);
        assert!(c.exact_tokens && !c.usage_reported && c.min_cached_ratio.is_none());
    }

    #[test]
    fn settings_are_named_as_the_study_named_them() {
        let keys = |cfg: DecodeConfig| cfg.settings().into_iter().map(|s| s.key).collect::<Vec<_>>();
        let cfg = DecodeConfig::protocol();
        assert_eq!(keys(DecodeConfig { temperatures: vec![0.0, 0.6], ..cfg.clone() }), ["c1_t0", "c4_t0", "c8_t0", "c1_t0.6", "c4_t0.6", "c8_t0.6"]);
        let four = DecodeConfig { concurrency: vec![4], prompts: PromptSet::Suite, ..cfg.clone() };
        assert_eq!(keys(four), ["c4_t0_suite"], "not the setting of the bench prompt four times over");
        assert_eq!(cfg.prompt(3), Prompt { text: prompts::bench_prompt(), start: None, suite: Some(2), tokens: Some(5633) });
        let suite = |expect_tokens| DecodeConfig { prompts: PromptSet::Suite, expect_tokens, ..DecodeConfig::protocol() };
        let sent = |i| (suite(ExpectTokens::Protocol).prompt(i).suite, suite(ExpectTokens::Protocol).prompt(i).tokens);
        assert_eq!((sent(9), sent(16)), ((Some(9), Some(5293)), (Some(0), Some(4973))), "sixteen prompts, then again from the first");
        assert_eq!((suite(ExpectTokens::Unchecked).prompt(9).tokens, suite(ExpectTokens::Exactly(7)).prompt(9).tokens), (None, Some(7)));
        let file = DecodeConfig { prompt_text: Some(("hi".into(), "file:x".into())), ..DecodeConfig::protocol() };
        assert_eq!((file.prompt(0), file.prompt_source()), (Prompt { text: "hi".into(), start: None, suite: None, tokens: None }, "file:x".to_string()));
    }

    #[test]
    fn k_and_the_kind_of_text_are_axes_of_a_sweep() {
        let ks = vec![K::Fixed(0), K::Fixed(2), K::Auto];
        let grid = DecodeConfig { prompts: PromptSet::Suite, concurrency: vec![1, 16], k: ks.clone(), ..DecodeConfig::protocol() };
        let settings = grid.settings();
        let keys: Vec<&str> = settings.iter().map(|s| s.key.as_str()).collect();
        assert_eq!(keys, ["c1_t0_suite_k0", "c16_t0_suite_k0", "c1_t0_suite_k2", "c16_t0_suite_k2", "c1_t0_suite_kauto", "c16_t0_suite_kauto"]);
        assert_eq!((settings[1].prompts.len(), settings[1].k, settings[5].k), (16, Some(K::Fixed(0)), Some(K::Auto)));
        assert_eq!(grid.json()["k"], json!([0, 2, "auto"]));
        assert_eq!((DecodeConfig::protocol().json()["k"].clone(), DecodeConfig::protocol().settings()[0].k), (json!([]), None));

        let kinds = DecodeConfig { prompts: PromptSet::Kinds, concurrency: vec![1], k: ks[..2].to_vec(), ..DecodeConfig::protocol() };
        let settings = kinds.settings();
        assert_eq!((settings.len(), settings[0].key.as_str(), settings[9].key.as_str()), (10, "c1_t0_edit_k0", "c1_t0_code_k2"));
        assert_eq!(settings.iter().map(|s| s.prompts[0].fingerprint()).collect::<Vec<_>>()[..5], KINDS.each_ref().map(|k| k.blake3_16.to_string()));
        assert_eq!((settings[1].prompts[0].tokens, kinds.solo_prompts()), (Some(481), 0));
    }

    #[test]
    fn a_request_names_its_k_and_the_start_of_its_answer() {
        let target = |kind: ServerKind| Target {
            ep: Endpoint::parse("http://h:1", None).unwrap(),
            model: "m".into(),
            kind,
            entry: Value::Null,
            timeout: Duration::from_secs(1),
        };
        let cfg = DecodeConfig::protocol();
        let body =
            |kind: ServerKind, prompt: &Prompt, k: Option<K>| -> Value { serde_json::from_str(&stream_body(&target(kind), &cfg, prompt, 0.0, 42, k)).unwrap() };
        let plain = body(ServerKind::Sparkplug, &cfg.prompt(0), None);
        for field in ["x_mtp_k", "continue_final_message", "add_generation_prompt"] {
            assert!(plain.get(field).is_none(), "{field}");
        }
        assert_eq!(body(ServerKind::Sparkplug, &cfg.prompt(0), Some(K::Fixed(0)))["x_mtp_k"], 0);
        assert!(body(ServerKind::Sparkplug, &cfg.prompt(0), Some(K::Auto)).get("x_mtp_k").is_none(), "the engine's choice is had by asking for nothing");
        let json = DecodeConfig { prompts: PromptSet::Kinds, ..cfg.clone() }.prompt(1);
        let ours = body(ServerKind::Sparkplug, &json, Some(K::Fixed(2)));
        assert_eq!(ours["messages"], json!([{"role": "user", "content": KINDS[1].prompt()}, {"role": "assistant", "content": "["}]));
        assert_eq!((&ours["continue_final_message"], ours.get("add_generation_prompt")), (&json!(true), None));
        let theirs = body(ServerKind::Vllm, &json, None);
        assert_eq!((&theirs["continue_final_message"], &theirs["add_generation_prompt"]), (&json!(true), &json!(false)));
    }

    #[test]
    fn a_batch_is_held_against_its_prompts_alone() {
        let suite = |concurrency: &[usize], temperatures: &[f64]| DecodeConfig {
            prompts: PromptSet::Suite,
            concurrency: concurrency.to_vec(),
            temperatures: temperatures.to_vec(),
            ..DecodeConfig::protocol()
        };
        assert_eq!(suite(&[4, 16], &[0.6, 0.0]).solo_prompts(), 16);
        assert_eq!(suite(&[32], &[0.0]).solo_prompts(), 16);
        assert_eq!((suite(&[1], &[0.0]).solo_prompts(), suite(&[4], &[0.6]).solo_prompts()), (0, 0), "nothing to hold against anything");
        assert_eq!(DecodeConfig::protocol().solo_prompts(), 0);

        assert_eq!((leaves_at("a b", "a b"), leaves_at("é b", "é c"), leaves_at("abc", "ab")), (None, Some(2), Some(2)));
        let with = |index: usize, text: &str| Stream { index, prompt: Some(index), content: text.into(), ..stream(0.0, vec![0.1, 0.2], 256, 0.3) };
        let pass = |number: usize, texts: [&str; 2]| Pass {
            number,
            warmup: number == 0,
            seed: 42,
            streams: vec![with(0, texts[0]), with(1, texts[1])],
            spec: None,
            modes: vec![],
        };
        let batch = Setting {
            key: "c2_t0_suite".into(),
            prompts: ["p0", "p1"].iter().enumerate().map(|(i, p)| Prompt { text: p.to_string(), start: None, suite: Some(i), tokens: None }).collect(),
            temperature: 0.0,
            k: None,
            passes: vec![pass(0, ["zero", "one"]), pass(1, ["zero", "ozero"])],
        };
        let solo = Solo::from([(0, "zero".into()), (1, "one".into())]);
        assert_eq!(batch.as_solo(&solo), json!({"streams": 4, "differing": 1, "first": "pass 1 stream 1 leaves the text of its prompt alone at character 1"}));
        assert!(batch.as_solo(&Solo::from([(0, "zero".into())])).is_null(), "a prompt without a reference");
        let j = batch.json(&suite(&[2], &[0.0]), &solo);
        let streams = &j["passes"][1]["streams"];
        assert_eq!((&streams[1]["leaves_solo_at"], &streams[1]["text"]), (&json!(1), &json!("ozero")), "the evidence stays in the result");
        assert_eq!((&streams[0]["leaves_solo_at"], &streams[0]["text"]), (&Value::Null, &Value::Null));
        assert_eq!(j["prompts_blake3_16"], json!([prompts::fingerprint("p0"), prompts::fingerprint("p1")]));
    }

    #[test]
    fn tokens_that_came_in_one_piece_have_no_decode_rate() {
        // Something between the two holds each answer back until it is whole. All that lies between the first and the last token
        // is then how far apart the four answers came.
        let piece = |at: f64| stream(0.0, vec![at], 256, at + 0.001);
        let held = [piece(2.0), piece(2.0001), piece(2.0003), piece(2.0005)];
        let s = pass_stats(&held);
        assert_eq!((s.decode_tok_s, s.decode_tokens), (None, 1020), "not 1020 tokens in half a millisecond");
        assert!((s.tok_s_incl_ttft.unwrap() - 1024.0 / 2.0015).abs() < 1e-6, "from the first request to the last answer it is a rate like any other");
        let steady = |tokens: u64| stream(0.0, (0..86).map(|i| 0.2 + 0.03 * f64::from(i)).collect(), tokens, 2.8);
        assert_eq!(pass_stats(&[steady(256), piece(2.0)]).decode_tok_s, None, "one such stream is enough: its tokens are in the sum");
        // A stream of one token, or of none, puts nothing in it.
        for few in [stream(0.0, vec![0.3], 1, 0.4), stream(0.0, vec![], 0, 0.4)] {
            assert!((pass_stats(&[steady(256), few]).decode_tok_s.unwrap() - 255.0 / 2.55).abs() < 1e-6);
        }
        let refs: Vec<&Stream> = held.iter().collect();
        let c = Conformance::of(&refs, 256);
        assert!(c.ok() && c.notes.len() == 1 && c.notes[0].contains("no decode tok/s"), "{:?}", c.notes);
        let short = Conformance::of(&refs[..1], 300);
        assert!(short.notes[0].contains("not every stream emitted 300 tokens") && short.notes.len() == 2, "{:?}", short.notes);
    }
}

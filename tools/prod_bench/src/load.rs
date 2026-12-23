//! Requests that arrive at random: `prod-bench load`.
//!
//! Every other command keeps a fixed number of requests open and sends the next one when one is
//! answered. Such a client waits for the server: one that falls behind is asked less, and the wait for a
//! free slot never shows. Here requests come as users do, by a clock of their own: so many a second on
//! average, whatever the server makes of them.
//!
//! **Arrivals.** A Poisson process. Of n requests at a rate r each arrives at a moment drawn evenly from
//! n ÷ r seconds, which is what such a process is once the number of its requests is known. They bunch
//! and pause as real traffic does, and their average is the rate that was asked for.
//!
//! **Requests.** Prompts of several lengths, as many of each as the mix says, in random order. A share of
//! them begins with one of a few shared texts, as the requests of an application do. All of it is drawn
//! from the seed, so two servers get the same requests at the same moments. Every rate has new texts, and
//! otherwise the same lengths in the same order: what differs between two rates is the rate.
//!
//! **What counts.** The first and the last requests of a rate find a server that is still filling, or
//! already emptying. They are sent and not counted ([`LoadConfig::edge`]).
//!
//! - **TTFT**: from the moment a request was due to its first token. If the client itself is late, that is
//!   in it, and it is reported on its own.
//! - **Time between tokens**: the gaps between the chunks of a stream, as in [`crate::decode`].
//! - **Served**: requests answered, and tokens received, a second, between the arrival of the first request that counts
//!   and of the first after those that do.
//! - **Refused**: answered with HTTP 429 or 503. Whatever else goes wrong is a failure, and so is an answer that the server
//!   gave up: none of its times count.
//!
//! **Limits.** With a limit for the TTFT and one for the time between tokens, a rate keeps them if a
//! percentile of both does and every request was answered. [`next_rate`] then looks for the highest such
//! rate.
//!
//! **A server that dies.** The search goes up until something breaks, and that may be the server. A rate at which every
//! request fails ends the run, and what was measured before it is still a result ([`cut_short`]).
use std::fmt::{self, Write as _};
use std::str::FromStr;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::decode::{stream_body, DecodeConfig, Prompt, Stream};
use crate::openai::Target;
use crate::prompts::{self, TASKS};
use crate::report;
use crate::stats::{self, Dist};

/// Rates tried beyond the given ones, at most.
const MOST_SEARCHED: usize = 12;
/// The search ends when the lowest rate that broke a limit is this close above the highest that kept them.
const CLOSE: f64 = 1.1;
/// With fewer requests open on average, nearly all of them had the server to themselves.
const ALONE: f64 = 0.1;

/// Sizes in tokens, and how often each is to come.
#[derive(Debug, Clone, PartialEq)]
pub struct Mix(pub Vec<(u64, f64)>);

impl FromStr for Mix {
    type Err = String;

    /// `256:4,1024:3,8192`: tokens and their weight, 1 where there is none.
    fn from_str(s: &str) -> Result<Mix, String> {
        let one = |part: &str| {
            let (tokens, weight) = part.split_once(':').unwrap_or((part, "1"));
            let tokens = tokens.trim().parse::<u64>().ok().filter(|t| *t > 0)?;
            let weight = weight.trim().parse::<f64>().ok().filter(|w| w.is_finite() && *w > 0.0)?;
            Some((tokens, weight))
        };
        let parts: Option<Vec<(u64, f64)>> = s.split(',').map(one).collect();
        parts.map(Mix).ok_or_else(|| format!("{s:?} is not a mix: tokens and weights like 256:4,1024:3, all above 0"))
    }
}

impl fmt::Display for Mix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts: Vec<String> = self.0.iter().map(|(tokens, weight)| format!("{tokens}:{weight}")).collect();
        f.write_str(&parts.join(","))
    }
}

impl Mix {
    fn weights(&self) -> Vec<f64> {
        self.0.iter().map(|(_, w)| *w).collect()
    }

    fn largest(&self) -> u64 {
        self.0.iter().map(|(tokens, _)| *tokens).max().unwrap_or(0)
    }
}

/// What a rate has to keep to.
#[derive(Debug, Clone, PartialEq)]
pub struct Limits {
    pub ttft_ms: f64,
    pub itl_ms: f64,
    /// The percentile of each that must keep its limit.
    pub at: f64,
}

#[derive(Debug, Clone)]
pub struct LoadConfig {
    /// Requests a second; each is measured in turn.
    pub rates: Vec<f64>,
    /// Requests that count at each rate.
    pub requests: usize,
    /// Requests sent before those, and again after them.
    pub edge: usize,
    pub prompts: Mix,
    pub answers: Mix,
    /// The part of the requests, 0 to 1, that begins with a shared text; how many of these texts there are, and the tokens
    /// of each. They come on top of a request's own.
    pub shared: f64,
    pub prefixes: usize,
    pub prefix_tokens: u64,
    pub temperature: f64,
    pub seed: u64,
    pub ignore_eos: bool,
    pub limits: Option<Limits>,
    /// Look for the highest rate that keeps the limits, beyond the given ones and between them.
    pub search: bool,
    pub extra_body: Map<String, Value>,
}

impl LoadConfig {
    pub fn json(&self) -> Value {
        json!({
            "rates": self.rates, "requests": self.requests, "edge": self.edge, "prompt_tokens": self.prompts.to_string(),
            "max_tokens": self.answers.to_string(), "shared": self.shared, "prefixes": self.prefixes, "prefix_tokens": self.prefix_tokens,
            "temperature": self.temperature, "seed": self.seed, "ignore_eos": self.ignore_eos,
            "limits": self.limits.as_ref().map(|l| json!({"ttft_ms": l.ttft_ms, "itl_ms": l.itl_ms, "at": l.at})),
            "search": self.search, "extra_body": self.extra_body,
        })
    }

    /// What cannot be measured, said before the first request.
    pub fn check(&self) -> Result<(), String> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if self.rates.is_empty() || !self.rates.iter().all(|r| positive(*r)) {
            return Err("--rate: one or more rates above 0".into());
        }
        if self.requests < 2 {
            return Err("--requests: at least 2".into());
        }
        let Some(sent) = self.edge.checked_mul(2).and_then(|edge| edge.checked_add(self.requests)) else {
            return Err("--edge-requests: more requests than can be counted".into());
        };
        if let Some(rate) = self.rates.iter().find(|r| Duration::try_from_secs_f64(sent as f64 / **r).is_err()) {
            return Err(format!("--rate: {sent} requests at {rate} a second take longer than a clock can count"));
        }
        if !(0.0..=1.0).contains(&self.shared) || (self.shared > 0.0 && self.prefixes == 0) {
            return Err("--shared: a percentage, of at least one shared text (--prefixes)".into());
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("--temperature: at least 0".into());
        }
        let Some(l) = &self.limits else { return Ok(()) };
        if !positive(l.ttft_ms) || !positive(l.itl_ms) || !(l.at > 0.0 && l.at < 100.0) {
            return Err("--limit-ttft-ms and --limit-itl-ms: above 0, at a percentile between 0 and 100 (--limit-at)".into());
        }
        // Of too few requests none lies beyond the percentile, and one slow one decides. 100 − 99.9 is a little less than 0.1
        // here, and must not cost a request more.
        let needed = (100.0 / (100.0 - l.at) * (1.0 - 1e-9)).ceil() as usize;
        if self.requests < needed {
            return Err(format!("--limit-at {} says nothing about {} requests: it takes {needed}", l.at, self.requests));
        }
        Ok(())
    }

    /// The tokens of the longest request, its answer included.
    pub fn longest(&self) -> u64 {
        let shared = if self.shared > 0.0 { self.prefix_tokens } else { 0 };
        self.prompts.largest().saturating_add(self.answers.largest()).saturating_add(shared)
    }
}

/// 64 bits that depend on the seed, on what they are drawn for and on which draw it is. Nothing is drawn in
/// a sequence, so an option that changes one thing leaves the draws of the others alone.
fn bits(seed: u64, what: &str, i: usize) -> u64 {
    let hash = blake3::hash(format!("{seed} {what} {i}").as_bytes());
    hash.as_bytes()[..8].iter().fold(0, |all, byte| all << 8 | u64::from(*byte))
}

/// `n` picks among kinds of these weights: as many of each as its weight says, in random order.
fn deal(weights: &[f64], n: usize, seed: u64, what: &str) -> Vec<usize> {
    let total: f64 = weights.iter().sum();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_cached_key(|i| bits(seed, what, *i));
    let kind = |i: usize| {
        // The kinds side by side on a line, as long as their weights, and `n` marks at equal distances.
        let mark = (i as f64 + 0.5) / n as f64 * total;
        let mut end = 0.0;
        let hit = weights.iter().position(|w| {
            end += w;
            mark < end
        });
        hit.unwrap_or(weights.len().saturating_sub(1))
    };
    order.into_iter().map(kind).collect()
}

/// A request before it is sent.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Request {
    /// When it arrives, in seconds from the start of its rate.
    pub due: f64,
    /// The length of its own text, as the mix has it.
    pub tokens: u64,
    /// The shared text it begins with.
    pub prefix: Option<usize>,
    pub text: String,
    pub max_tokens: u64,
}

/// The requests of the `round`-th rate, in the order they arrive.
pub fn plan(cfg: &LoadConfig, round: usize, rate: f64) -> Vec<Request> {
    let n = cfg.requests + 2 * cfg.edge;
    let part = |i: usize| (bits(cfg.seed, "arrival", i) >> 11) as f64 / (1u64 << 53) as f64;
    let mut due: Vec<f64> = (0..n).map(|i| part(i) * n as f64 / rate).collect();
    due.sort_by(f64::total_cmp);
    // The requests that count have exactly the mix, and so have the others among themselves.
    let dealt = |weights: &[f64], what: &str| {
        let mut all = deal(weights, 2 * cfg.edge, cfg.seed, &format!("{what} at the edge"));
        all.splice(cfg.edge..cfg.edge, deal(weights, cfg.requests, cfg.seed, what));
        all
    };
    let (lengths, answers) = (dealt(&cfg.prompts.weights(), "prompt"), dealt(&cfg.answers.weights(), "answer"));
    let (alone, prefixes) = (dealt(&[cfg.shared, 1.0 - cfg.shared], "shared"), dealt(&vec![1.0; cfg.prefixes.max(1)], "prefix"));
    let tasks = dealt(&[1.0; TASKS.len()], "task");
    let name = |what: &str, i: usize| prompts::fingerprint(&format!("{} {round} {what} {i}", cfg.seed))[..8].to_string();
    let shared: Vec<String> = (0..cfg.prefixes).map(|p| prompts::export(&name("shared", p), p, cfg.prefix_tokens)).collect();
    let request = |(i, due): (usize, f64)| {
        let prefix = (alone[i] == 0).then_some(prefixes[i]);
        let (tokens, task) = (cfg.prompts.0[lengths[i]].0, TASKS[tasks[i]].1);
        // The task and the server's own framing are some 35 tokens.
        let own = prompts::export(&name("own", i), 100 + i % 900, tokens.saturating_sub(35));
        let text = format!("{}{own}{task}", prefix.map_or("", |p| &shared[p]));
        Request { due, tokens, prefix, text, max_tokens: cfg.answers.0[answers[i]].0 }
    };
    due.into_iter().enumerate().map(request).collect()
}

/// A request and what came of it.
#[derive(Debug, Clone, Default)]
pub struct Sent {
    pub request: Request,
    /// Seconds between the moment it was due and the moment the client began to send it.
    pub late: f64,
    /// Its times count from the start of the rate, as `request.due` does.
    pub stream: Stream,
}

impl Sent {
    fn answered(&self) -> bool {
        self.stream.error.is_none()
    }

    fn refused(&self) -> bool {
        matches!(self.stream.status, Some(429 | 503))
    }

    fn ttft_ms(&self) -> Option<f64> {
        self.stream.chunks.first().filter(|_| self.answered()).map(|first| (first - self.request.due) * 1e3)
    }

    fn json(&self) -> Value {
        let (r, s) = (&self.request, &self.stream);
        let u = s.usage.clone().unwrap_or_default();
        let round = |x: f64| (x * 1e6).round() / 1e6;
        json!({
            "due_s": round(r.due), "late_ms": round(self.late * 1e3), "end_s": round(s.end), "tokens": r.tokens, "prefix": r.prefix,
            "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens, "completion_tokens": u.completion_tokens,
            "ttft_ms": self.ttft_ms(), "tpot_ms": s.tpot_ms(), "longest_gap_ms": s.gaps_ms().fold(None, |most: Option<f64>, g| Some(most.map_or(g, |m| m.max(g)))),
            "finish_reason": s.finish_reason, "status": s.status, "error": s.error,
        })
    }
}

/// Sends every request when it is due. No answer is waited for before the next request, whose time comes
/// by the clock alone. One that this machine has no thread for is a failed request, and not the end of the run.
fn send(t: &Target, cfg: &LoadConfig, plan: Vec<Request>) -> Vec<Sent> {
    let body = |r: &Request| {
        let request = DecodeConfig { max_tokens: r.max_tokens, ignore_eos: cfg.ignore_eos, extra_body: cfg.extra_body.clone(), ..DecodeConfig::protocol() };
        stream_body(t, &request, &Prompt { text: r.text.clone(), start: None, suite: None, tokens: None }, cfg.temperature, cfg.seed, None)
    };
    let bodies: Vec<String> = plan.iter().map(body).collect();
    let epoch = Instant::now();
    let answers: Vec<(f64, Stream)> = std::thread::scope(|scope| {
        let mut open = vec![];
        for (due, body) in plan.iter().map(|r| r.due).zip(&bodies) {
            // The search may halve a rate until its requests are due beyond what a clock can count.
            std::thread::sleep(Duration::try_from_secs_f64(due).unwrap_or(Duration::MAX).saturating_sub(epoch.elapsed()));
            let ask = move || {
                let late = epoch.elapsed().as_secs_f64() - due;
                let mut stream = Stream::default();
                stream.ask(t.ep.connect(t.timeout), body, epoch);
                if stream.error.is_none() && stream.chunks.is_empty() {
                    stream.error = Some("the answer had no text".into());
                }
                (late, stream)
            };
            open.push((due, std::thread::Builder::new().spawn_scoped(scope, ask)));
        }
        // Over when it was due: such a request was never open.
        let never = |due: f64, why: String| (0.0, Stream { error: Some(why), end: due, ..Stream::default() });
        let answer = |(due, request): (f64, std::io::Result<std::thread::ScopedJoinHandle<(f64, Stream)>>)| match request.map(|r| r.join()) {
            Ok(Ok(answer)) => answer,
            Ok(Err(_)) => never(due, "the request's thread panicked".into()),
            Err(e) => never(due, format!("no thread to send it: {e}")),
        };
        open.into_iter().map(answer).collect()
    });
    plan.into_iter().zip(answers).map(|(request, (late, stream))| Sent { request, late, stream }).collect()
}

/// A rate and what came of its requests.
#[derive(Debug, Clone)]
pub struct Round {
    pub rate: f64,
    pub edge: usize,
    /// In the order they arrived.
    pub sent: Vec<Sent>,
}

impl Round {
    /// The requests that count.
    fn counted(&self) -> &[Sent] {
        &self.sent[self.edge..self.sent.len() - self.edge]
    }

    /// From the arrival of the first request that counts to that of the first one after them.
    fn window(&self) -> (f64, f64) {
        let all = (0.0, self.sent.len() as f64 / self.rate);
        let due = |i: usize| self.sent[i].request.due;
        if self.edge == 0 {
            all
        } else {
            (due(self.edge), due(self.sent.len() - self.edge))
        }
    }

    pub fn refused(&self) -> usize {
        self.sent.iter().filter(|s| s.refused()).count()
    }

    pub fn failed(&self) -> usize {
        self.sent.iter().filter(|s| !s.answered() && !s.refused()).count()
    }

    fn ttft_ms(&self) -> Vec<f64> {
        self.counted().iter().filter_map(Sent::ttft_ms).collect()
    }

    fn gaps_ms(&self) -> Vec<f64> {
        self.counted().iter().filter(|s| s.answered()).flat_map(|s| s.stream.gaps_ms()).collect()
    }

    /// Requests answered and tokens received a second while the requests that count arrived.
    fn served(&self) -> (f64, f64) {
        let (from, to) = self.window();
        let inside = |at: f64| from <= at && at < to;
        let (mut requests, mut tokens) = (0.0, 0.0);
        for s in self.sent.iter().filter(|s| s.answered()).map(|s| &s.stream) {
            requests += f64::from(u8::from(inside(s.end)));
            tokens += s.tokens() as f64 * s.chunks.iter().filter(|at| inside(**at)).count() as f64 / s.chunks.len().max(1) as f64;
        }
        (requests / (to - from), tokens / (to - from))
    }

    /// Requests open at once in that time, waiting or running: on average, and at most.
    fn in_flight(&self) -> (f64, usize) {
        let (from, to) = self.window();
        let open = |s: &Sent| (s.stream.end.min(to) - s.request.due.max(from)).max(0.0);
        let mean = self.sent.iter().map(open).sum::<f64>() / (to - from);
        let mut events: Vec<(f64, bool)> = self.sent.iter().flat_map(|s| [(s.request.due, true), (s.stream.end, false)]).collect();
        // At the same moment one ends before another begins.
        events.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut now, mut most) = (0usize, 0);
        for (at, begins) in events {
            now = if begins { now + 1 } else { now.saturating_sub(1) };
            if from <= at && at < to {
                most = most.max(now);
            }
        }
        (mean, most)
    }

    /// What it broke of the limits; nothing if it kept them.
    pub fn broken(&self, l: &Limits) -> Vec<String> {
        let mut why = vec![];
        for (what, all, limit) in [("TTFT", self.ttft_ms(), l.ttft_ms), ("time between tokens", self.gaps_ms(), l.itl_ms)] {
            match stats::percentile(&all, l.at) {
                Some(x) if x <= limit => {}
                Some(x) => why.push(format!("{what} p{} {x:.0} ms", l.at)),
                None => why.push(format!("no {what} to measure")),
            }
        }
        for (n, what) in [(self.refused(), "refused"), (self.failed(), "failed")] {
            if n > 0 {
                why.push(format!("{n} {what}"));
            }
        }
        why
    }

    /// TTFT by what was sent: the length of a request's own text, and whether a shared one was before it.
    fn by_prompt(&self) -> Vec<Value> {
        let mut kinds: Vec<(bool, u64)> = self.counted().iter().map(|s| (s.request.prefix.is_some(), s.request.tokens)).collect();
        kinds.sort_unstable();
        kinds.dedup();
        let of = |(shared, tokens): (bool, u64)| {
            let group = || self.counted().iter().filter(move |s| s.answered() && (s.request.prefix.is_some(), s.request.tokens) == (shared, tokens));
            let mean = |f: fn(&crate::decode::Usage) -> Option<u64>| {
                stats::mean(&group().filter_map(|s| f(s.stream.usage.as_ref()?)).map(|n| n as f64).collect::<Vec<_>>())
            };
            json!({
                "tokens": tokens, "shared": shared, "answered": group().count(), "prompt_tokens": mean(|u| u.prompt_tokens),
                "cached_tokens": mean(|u| u.cached_tokens), "ttft_ms": Dist::of(&group().filter_map(Sent::ttft_ms).collect::<Vec<_>>()).map(|d| d.json()),
            })
        };
        kinds.into_iter().map(of).collect()
    }

    fn json(&self, limits: Option<&Limits>) -> Value {
        let dist = |xs: Vec<f64>| Dist::of(&xs).map(|d| d.json());
        let ((from, to), (requests, tokens), (mean, most)) = (self.window(), self.served(), self.in_flight());
        let (early, later) = self.counted().split_at(self.counted().len() / 2);
        let halves = [early, later].map(|half| stats::percentile(&half.iter().filter_map(Sent::ttft_ms).collect::<Vec<_>>(), 50.0));
        let answers: Vec<f64> = self.counted().iter().filter(|s| s.answered()).map(|s| s.stream.tokens() as f64).collect();
        let asked: Vec<f64> = self.counted().iter().map(|s| s.request.max_tokens as f64).collect();
        json!({
            "rate": self.rate, "sent": self.sent.len(), "counted": self.counted().len(), "refused": self.refused(), "failed": self.failed(),
            "first_error": self.sent.iter().filter(|s| !s.refused()).find_map(|s| s.stream.error.as_ref()),
            "window_s": to - from, "arrived_per_s": self.counted().len() as f64 / (to - from), "served_per_s": requests, "tok_s": tokens,
            "in_flight": {"mean": mean, "max": most}, "ttft_ms": dist(self.ttft_ms()), "ttft_p50_ms_by_half": halves, "itl_ms": dist(self.gaps_ms()),
            "tpot_ms": dist(self.counted().iter().filter(|s| s.answered()).filter_map(|s| s.stream.tpot_ms()).collect()),
            "late_ms": dist(self.sent.iter().map(|s| s.late * 1e3).collect()), "answer_tokens": stats::mean(&answers), "max_tokens": stats::mean(&asked),
            "by_prompt": self.by_prompt(), "broken": limits.map(|l| self.broken(l)), "requests": self.sent.iter().map(Sent::json).collect::<Vec<_>>(),
        })
    }
}

/// The highest rate that kept the limits, and the lowest that did not. A rate that kept them above one
/// that did not was lucky, and does not count.
fn bracket(tried: &[(f64, bool)]) -> (Option<f64>, Option<f64>) {
    let lowest_broken = tried.iter().filter(|(_, kept)| !kept).map(|(rate, _)| *rate).min_by(f64::total_cmp);
    let below = |rate: &f64| lowest_broken.is_none_or(|b| *rate < b);
    (tried.iter().filter(|(_, kept)| *kept).map(|(rate, _)| *rate).filter(below).max_by(f64::total_cmp), lowest_broken)
}

/// Where to look for the highest rate that keeps the limits, after what `tried` says of others: twice the
/// highest that did, half the lowest that did not, or between the two until they are within 10 %.
pub fn next_rate(tried: &[(f64, bool)]) -> Option<f64> {
    let next = match bracket(tried) {
        (None, None) => return None,
        (Some(kept), None) => kept * 2.0,
        (None, Some(broken)) => broken / 2.0,
        (Some(kept), Some(broken)) if broken / kept > CLOSE => (kept * broken).sqrt(),
        _ => return None,
    };
    // Three digits, so that a rate can be typed again.
    format!("{next:.2e}").parse().ok()
}

/// Measures every rate, then looks for the highest that keeps the limits, if there are limits. It ends at a rate at which
/// every request fails: that says nothing about the rate, and the next one would go the same way. If it is the first, there
/// is no result.
pub fn run(t: &Target, cfg: &LoadConfig, log: &mut dyn FnMut(String)) -> Result<Value, String> {
    let (mut rounds, mut tried): (Vec<Value>, Vec<(f64, bool)>) = (vec![], vec![]);
    let (mut alone, mut cut_short) = (false, Value::Null);
    loop {
        let round = rounds.len();
        let searches = cfg.limits.is_some() && cfg.search && !alone && round < cfg.rates.len() + MOST_SEARCHED;
        let Some(rate) = cfg.rates.get(round).copied().or_else(|| next_rate(&tried).filter(|_| searches)) else { break };
        let plan = plan(cfg, round, rate);
        log(format!("load: {rate} a second: {} requests in {:.0} s", plan.len(), plan.len() as f64 / rate));
        let r = Round { rate, edge: cfg.edge, sent: send(t, cfg, plan) };
        if r.failed() == r.sent.len() {
            let error = r.sent.iter().find_map(|s| s.stream.error.as_deref()).unwrap_or("?");
            if rounds.is_empty() {
                return Err(all_failed(rate, error));
            }
            cut_short = json!({"rate": rate, "error": error});
            break;
        }
        let broken = cfg.limits.as_ref().map(|l| r.broken(l));
        let p95 = |xs: Vec<f64>| report::num(stats::percentile(&xs, 95.0), 0);
        log(format!(
            "load: {rate} a second: TTFT p95 {} ms, between tokens p95 {} ms, {} refused, {} failed{}",
            p95(r.ttft_ms()),
            p95(r.gaps_ms()),
            r.refused(),
            r.failed(),
            match &broken {
                Some(why) if why.is_empty() => " · keeps the limits".into(),
                Some(why) => format!(" · breaks the limits: {}", why.join(", ")),
                None => String::new(),
            }
        ));
        if let Some(why) = broken {
            tried.push((rate, why.is_empty()));
            // At a lower rate the requests would have the server to themselves just the same.
            alone = !why.is_empty() && r.in_flight().0 < ALONE;
        }
        rounds.push(r.json(cfg.limits.as_ref()));
    }
    let (kept, broken) = bracket(&tried);
    Ok(json!({"rates": rounds, "highest": cfg.limits.as_ref().map(|_| json!({"kept": kept, "broken": broken})), "cut_short": cut_short}))
}

fn all_failed(rate: f64, error: &str) -> String {
    format!("at {rate} a second every request failed: {error}")
}

/// Where a run ended before its time, and why; `None` if it measured all it set out to.
pub fn cut_short(e: &Value) -> Option<String> {
    let cut = &e["results"]["cut_short"];
    Some(all_failed(cut["rate"].as_f64()?, cut["error"].as_str()?))
}

/// The rates of a result, from the lowest.
fn rates(e: &Value) -> Vec<&Value> {
    let mut all: Vec<&Value> = e["results"]["rates"].as_array().into_iter().flatten().collect();
    all.sort_by(|a, b| a["rate"].as_f64().unwrap_or(0.0).total_cmp(&b["rate"].as_f64().unwrap_or(0.0)));
    all
}

/// The highest rate that kept the limits, where some were set.
pub fn highest(e: &Value) -> Option<f64> {
    e["results"]["highest"]["kept"].as_f64()
}

/// What to know before believing a rate's numbers.
fn notes(e: &Value) -> Vec<String> {
    let mut notes = vec![];
    let f = |v: &Value| v.as_f64().unwrap_or(0.0);
    for r in rates(e) {
        let rate = plain(&r["rate"]);
        let [first, second] = [0, 1].map(|half| r["ttft_p50_ms_by_half"][half].as_f64());
        // Where a half or all of the requests were refused, there is no TTFT to grow or to compare with.
        let grew = first.zip(second).filter(|(first, second)| *second > 1.5 * first);
        if let Some((first, second)) = grew.filter(|_| f(&r["served_per_s"]) < 0.9 * f(&r["arrived_per_s"])) {
            notes.push(format!(
                "At {rate} the server fell behind: {:.2} requests a second arrived and {:.2} were answered. The TTFT p50 was {first:.0} ms in the first half \
                 of them and {second:.0} ms in the second, and more requests would have made it longer still.",
                f(&r["arrived_per_s"]),
                f(&r["served_per_s"])
            ));
        } else if f(&r["in_flight"]["mean"]) > f(&e["config"]["edge"]) {
            notes.push(format!(
                "At {rate} the server was still filling when the first request that counts arrived: {:.0} were open on average, and {} came before it. \
                 Take more (`--edge-requests`).",
                f(&r["in_flight"]["mean"]),
                e["config"]["edge"]
            ));
        }
        if r["ttft_ms"]["p50"].as_f64().is_some_and(|ttft| f(&r["late_ms"]["p95"]) > 0.1 * ttft) {
            notes.push(format!("At {rate} the client itself was late, p95 {:.1} ms. That is part of the TTFT.", f(&r["late_ms"]["p95"])));
        }
        let own: Vec<&Value> = r["by_prompt"].as_array().into_iter().flatten().filter(|k| k["shared"] == false).collect();
        let of = |field: &str| own.iter().map(|k| f(&k[field]) * f(&k["answered"])).sum::<f64>();
        if of("cached_tokens") > 0.1 * of("prompt_tokens") {
            notes.push(format!(
                "At {rate} the server had {:.0} % of the unshared prompts in its cache: it was asked with this seed before. Take another one (`--seed`).",
                100.0 * of("cached_tokens") / of("prompt_tokens")
            ));
        }
        if f(&r["answer_tokens"]) < 0.95 * f(&r["max_tokens"]) && r["answer_tokens"].is_number() {
            notes.push(format!(
                "At {rate} an answer had {:.0} tokens on average and not {:.0}: the server ended some early.",
                f(&r["answer_tokens"]),
                f(&r["max_tokens"])
            ));
        }
        if let Some(error) = r["first_error"].as_str() {
            notes.push(format!("At {rate} a request failed: {}", report::cell(error, 200)));
        }
    }
    notes
}

/// A number as it was typed: 1 and not 1.0.
fn plain(v: &Value) -> String {
    v.as_f64().map_or("?".into(), |x| x.to_string())
}

/// The limits in words.
fn limits_text(l: &Value) -> String {
    let [at, ttft, itl] = ["at", "ttft_ms", "itl_ms"].map(|k| plain(&l[k]));
    format!("TTFT p{at} ≤ {ttft} ms, time between tokens p{at} ≤ {itl} ms")
}

pub fn markdown(e: &Value) -> String {
    let c = &e["config"];
    let mut md = String::from("## Load — requests that arrive at random\n\n");
    let _ = writeln!(md, "Target: {}\n", report::target_line(e));
    let shared = match c["shared"].as_f64() {
        Some(s) if s > 0.0 => format!(", {:.0} % of them behind one of {} shared texts of {} tokens", 100.0 * s, c["prefixes"], c["prefix_tokens"]),
        _ => String::new(),
    };
    let text = |v: &Value| v.as_str().unwrap_or("?").to_string();
    let _ = writeln!(
        md,
        "Prompts of {} tokens (tokens:weight){shared}. Answers of {} tokens, temperature {}, seed {}. At each rate {} requests count; \
         {} before them and {} after them only load the server. Refused and failed are of all.\n",
        text(&c["prompt_tokens"]),
        text(&c["max_tokens"]),
        plain(&c["temperature"]),
        c["seed"],
        c["requests"],
        c["edge"],
        c["edge"]
    );
    let _ = writeln!(
        md,
        "| requests/s | served/s | tok/s | open mean / max | TTFT ms p50 / p95 / p99 | between tokens ms p50 / p95 / p99 | refused | failed | limits |"
    );
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    let three = |d: &Value, decimals: usize| ["p50", "p95", "p99"].map(|p| report::num(d[p].as_f64(), decimals)).join(" / ");
    for r in rates(e) {
        let limits = match r["broken"].as_array() {
            None => "—".to_string(),
            Some(why) if why.is_empty() => "kept".into(),
            Some(why) => format!("**broken**: {}", why.iter().map(text).collect::<Vec<_>>().join(", ")),
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} / {} | {} | {} | {} | {} | {limits} |",
            plain(&r["rate"]),
            report::num(r["served_per_s"].as_f64(), 2),
            report::num(r["tok_s"].as_f64(), 1),
            report::num(r["in_flight"]["mean"].as_f64(), 1),
            r["in_flight"]["max"],
            three(&r["ttft_ms"], 0),
            three(&r["itl_ms"], 1),
            r["refused"],
            r["failed"]
        );
    }
    let h = &e["results"]["highest"];
    if h.is_object() {
        let limits = limits_text(&c["limits"]);
        let _ = match (h["kept"].as_f64(), h["broken"].as_f64()) {
            (Some(kept), Some(broken)) => {
                writeln!(md, "\n**Highest rate within the limits: {kept} requests a second** ({limits}). The next one tried, {broken}, is beyond.")
            }
            (Some(kept), None) => writeln!(md, "\n**{kept} requests a second are within the limits** ({limits}), and no higher rate was measured."),
            _ => writeln!(md, "\n**No rate that was tried is within the limits** ({limits})."),
        };
    }
    if let Some(why) = cut_short(e) {
        let _ = writeln!(md, "\n**The run was cut short**: {}. What is here was measured before that.", report::cell(&why, 300));
    }
    // The TTFT of a mix is mostly the length of the prompts, so each kind has its own.
    let kinds = |r: &Value| -> Vec<(bool, u64)> {
        r["by_prompt"].as_array().into_iter().flatten().map(|k| (k["shared"] == true, k["tokens"].as_u64().unwrap_or(0))).collect()
    };
    let all: std::collections::BTreeSet<(bool, u64)> = rates(e).into_iter().flat_map(kinds).collect();
    if all.len() > 1 {
        let head: Vec<String> = all.iter().map(|(shared, tokens)| if *shared { format!("shared + {tokens}") } else { tokens.to_string() }).collect();
        let _ =
            writeln!(md, "\nTTFT p50 / p95 in ms, by the tokens of the prompt:\n\n| requests/s | {} |\n|---:|{}", head.join(" | "), "---:|".repeat(all.len()));
        for r in rates(e) {
            let cell = |(shared, tokens): &(bool, u64)| {
                let k = r["by_prompt"].as_array().into_iter().flatten().find(|k| k["shared"] == *shared && k["tokens"] == *tokens);
                k.map_or("—".into(), |k| ["p50", "p95"].map(|p| report::num(k["ttft_ms"][p].as_f64(), 0)).join(" / "))
            };
            let _ = writeln!(md, "| {} | {} |", plain(&r["rate"]), all.iter().map(cell).collect::<Vec<String>>().join(" | "));
        }
    }
    for note in notes(e) {
        let _ = writeln!(md, "\n- {note}");
    }
    md
}

/// Two results side by side at the rates both have, what they do not have in common, and the numbers.
pub fn comparison(control: &Value, candidate: &Value) -> (String, Vec<String>, Value) {
    let mut md = String::from("| requests/s | served/s control | candidate | TTFT p95 ms ctl / cand | between tokens p95 ms ctl / cand | refused ctl / cand | failed ctl / cand |\n|---:|---:|---:|---:|---:|---:|---:|\n");
    let mut rows = vec![];
    for y in rates(candidate) {
        let Some(x) = rates(control).into_iter().find(|x| x["rate"] == y["rate"]) else { continue };
        let both = |f: &dyn Fn(&Value) -> String| format!("{} / {}", f(x), f(y));
        let served = |r: &Value| report::num(r["served_per_s"].as_f64(), 2);
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {} |",
            plain(&y["rate"]),
            served(x),
            served(y),
            both(&|r| report::num(r["ttft_ms"]["p95"].as_f64(), 0)),
            both(&|r| report::num(r["itl_ms"]["p95"].as_f64(), 1)),
            both(&|r| r["refused"].to_string()),
            both(&|r| r["failed"].to_string())
        );
        let side = |r: &Value| json!({"served_per_s": r["served_per_s"], "ttft_ms": r["ttft_ms"], "itl_ms": r["itl_ms"], "refused": r["refused"], "failed": r["failed"]});
        rows.push(json!({"rate": y["rate"], "control": side(x), "candidate": side(y)}));
    }
    let limits = &candidate["config"]["limits"];
    if limits.is_object() && *limits == control["config"]["limits"] {
        let of = |e: &Value| highest(e).map_or("none".into(), |r| r.to_string());
        let _ = writeln!(md, "\nHighest rate within the limits ({}): control {}, candidate {}.", limits_text(limits), of(control), of(candidate));
    }
    let same = ["requests", "edge", "prompt_tokens", "max_tokens", "shared", "prefixes", "prefix_tokens", "temperature", "seed", "ignore_eos", "limits"];
    let warning = |field: &&str| {
        let (x, y) = (&control["config"][*field], &candidate["config"][*field]);
        (x != y).then(|| format!("load: `{field}` differs ({x} against {y}): not the same requests"))
    };
    let mut warnings: Vec<String> = same.iter().filter_map(warning).collect();
    for (side, e) in [("control", control), ("candidate", candidate)] {
        warnings.extend(cut_short(e).map(|why| format!("load: the {side}'s run was cut short, {why}")));
    }
    let j = json!({"rates": rows, "highest": {"control": highest(control), "candidate": highest(candidate)}});
    (md, warnings, j)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Usage;
    use crate::mock::prompt_tokens;

    fn config() -> LoadConfig {
        LoadConfig {
            rates: vec![2.0],
            requests: 100,
            edge: 10,
            prompts: "256:4,1024:3,4096:2,8192:1".parse().unwrap(),
            answers: "128".parse().unwrap(),
            shared: 0.5,
            prefixes: 4,
            prefix_tokens: 2048,
            temperature: 0.0,
            seed: 42,
            ignore_eos: true,
            limits: None,
            search: true,
            extra_body: Map::new(),
        }
    }

    #[test]
    fn a_mix_is_tokens_and_weights() {
        let m: Mix = "256:4, 1024:0.5,8192".parse().unwrap();
        assert_eq!(m, Mix(vec![(256, 4.0), (1024, 0.5), (8192, 1.0)]));
        assert_eq!((m.to_string().as_str(), m.largest()), ("256:4,1024:0.5,8192:1", 8192));
        assert_eq!(m.to_string().parse::<Mix>().unwrap(), m);
        for bad in ["", "256:", "256:0", "256:-1", "0:1", "x", "256:4,,8", "256:inf"] {
            assert!(bad.parse::<Mix>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_seed_is_the_same_requests_at_the_same_moments() {
        let cfg = config();
        let p = plan(&cfg, 0, 2.0);
        assert_eq!(p, plan(&cfg, 0, 2.0));
        let shape = |p: &[Request]| p.iter().map(|r| (r.tokens, r.prefix, r.max_tokens)).collect::<Vec<_>>();
        // Another rate: the same requests, closer together, with texts of their own.
        let faster = plan(&cfg, 1, 4.0);
        assert_eq!(shape(&p), shape(&faster));
        assert!(p.iter().zip(&faster).all(|(a, b)| (a.due - 2.0 * b.due).abs() < 1e-9 && a.text != b.text));
        // An option changes what it is about.
        let unshared = plan(&LoadConfig { shared: 0.0, ..config() }, 0, 2.0);
        assert!(unshared.iter().all(|r| r.prefix.is_none()));
        assert!(p.iter().zip(&unshared).all(|(a, b)| (a.due, a.tokens) == (b.due, b.tokens)));
        let other = plan(&LoadConfig { seed: 43, ..config() }, 0, 2.0);
        assert!(p.iter().zip(&other).all(|(a, b)| a.due != b.due && a.text != b.text) && shape(&p) != shape(&other));
    }

    #[test]
    fn requests_arrive_at_random_and_at_the_rate_asked_for() {
        let p = plan(&LoadConfig { requests: 20_000, edge: 0, prompts: "1".parse().unwrap(), shared: 0.0, ..config() }, 0, 5.0);
        let gaps: Vec<f64> = p.windows(2).map(|w| w[1].due - w[0].due).collect();
        assert!(gaps.iter().all(|g| *g >= 0.0) && p[0].due >= 0.0 && p.last().unwrap().due < 4000.0);
        // The gaps of a Poisson process are exponential: their deviation is their mean, and one in e is longer than it.
        let (mean, sd) = (stats::mean(&gaps).unwrap(), stats::sample_sd(&gaps).unwrap());
        assert!((mean - 0.2).abs() < 0.002, "{mean}");
        assert!((sd / mean - 1.0).abs() < 0.03, "{sd}");
        let longer = gaps.iter().filter(|g| **g > mean).count() as f64 / gaps.len() as f64;
        assert!((longer - (-1.0f64).exp()).abs() < 0.015, "{longer}");
        // And the requests of a second vary as much as there are of them.
        let mut seconds = vec![0.0f64; 4000];
        p.iter().for_each(|r| seconds[r.due as usize] += 1.0);
        let spread = stats::sample_sd(&seconds).unwrap().powi(2) / stats::mean(&seconds).unwrap();
        assert!((spread - 1.0).abs() < 0.1, "{spread}");
    }

    #[test]
    fn the_requests_that_count_have_the_mix_exactly_and_about_its_tokens() {
        let cfg = config();
        let p = plan(&cfg, 0, 2.0);
        let counted = &p[10..110];
        let of = |tokens: u64| counted.iter().filter(|r| r.tokens == tokens).count();
        assert_eq!([256, 1024, 4096, 8192].map(of), [40, 30, 20, 10]);
        assert_eq!(counted.iter().filter(|r| r.prefix.is_some()).count(), 50);
        assert!((0..4).all(|t| counted.iter().any(|r| r.prefix == Some(t))));
        for r in &p {
            let (own, shared) = (r.tokens as f64, if r.prefix.is_some() { 2048.0 } else { 0.0 });
            let counted = prompt_tokens(&r.text) as f64;
            assert!((counted - own - shared).abs() < 60.0 + 0.03 * own, "{own} + {shared}: {counted}");
        }
        // Whatever begins with the same text shares all of it, and nothing else shares more than a few words.
        let common = |a: &str, b: &str| prompt_tokens(&a[..a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()]);
        for (i, a) in p.iter().enumerate() {
            for b in &p[..i] {
                let n = common(&a.text, &b.text);
                assert!(if a.prefix.is_some() && a.prefix == b.prefix { (1990..2110).contains(&n) } else { n < 16 }, "{n}");
            }
        }
    }

    #[test]
    fn what_cannot_be_measured_is_refused() {
        let limits = |at: f64| Some(Limits { ttft_ms: 1000.0, itl_ms: 50.0, at });
        assert_eq!(config().check(), Ok(()));
        assert_eq!(LoadConfig { limits: limits(99.0), ..config() }.check(), Ok(()));
        assert_eq!((config().longest(), LoadConfig { shared: 0.0, ..config() }.longest()), (8192 + 2048 + 128, 8192 + 128));
        let off = [
            (LoadConfig { rates: vec![], ..config() }, "--rate"),
            (LoadConfig { rates: vec![1.0, 0.0], ..config() }, "--rate"),
            (LoadConfig { requests: 1, ..config() }, "--requests"),
            (LoadConfig { shared: 1.2, ..config() }, "--shared"),
            (LoadConfig { prefixes: 0, ..config() }, "--prefixes"),
            (LoadConfig { temperature: -1.0, ..config() }, "--temperature"),
            (LoadConfig { limits: limits(100.0), ..config() }, "--limit-at"),
            (LoadConfig { limits: limits(95.0), requests: 19, ..config() }, "it takes 20"),
            (LoadConfig { limits: Some(Limits { ttft_ms: 0.0, itl_ms: 50.0, at: 95.0 }), ..config() }, "--limit-ttft-ms"),
        ];
        for (cfg, why) in off {
            let e = cfg.check().unwrap_err();
            assert!(e.contains(why), "{why}: {e}");
        }
    }

    /// A request answered with four tokens, a chunk each: the first `ttft` seconds after it was due, then one every `gap`.
    fn answered(due: f64, ttft: f64, gap: f64) -> Sent {
        let chunks: Vec<f64> = (0..4).map(|i| due + ttft + f64::from(i) * gap).collect();
        let usage = Some(Usage { prompt_tokens: Some(256), completion_tokens: Some(4), cached_tokens: Some(0) });
        let stream = Stream { end: chunks[3], chunks, usage, finish_reason: Some("length".into()), ..Stream::default() };
        Sent { request: Request { due, tokens: 256, max_tokens: 4, ..Request::default() }, late: 0.0, stream }
    }

    fn failed(due: f64, status: Option<u16>) -> Sent {
        let stream = Stream { end: due + 0.01, error: Some("HTTP 429: full".into()), status, ..Stream::default() };
        Sent { stream, ..answered(due, 0.0, 0.0) }
    }

    fn round(sent: Vec<Sent>, edge: usize) -> Round {
        Round { rate: 1.0, edge, sent }
    }

    /// Ten requests, one a second, each 0.5 s long.
    fn steady() -> Vec<Sent> {
        (0..10).map(|i| answered(f64::from(i), 0.2, 0.1)).collect()
    }

    #[test]
    fn a_rate_is_what_happened_while_the_requests_that_count_arrived() {
        let r = round(steady(), 2);
        assert_eq!((r.counted().len(), r.window()), (6, (2.0, 8.0)));
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let (requests, tokens) = r.served();
        assert!(near(requests, 1.0) && near(tokens, 4.0), "{requests} {tokens}");
        let (mean, most) = r.in_flight();
        assert!(near(mean, 0.5) && most == 1, "{mean} {most}");
        let j = r.json(None);
        assert!(near(j["ttft_ms"]["p95"].as_f64().unwrap(), 200.0) && near(j["itl_ms"]["p50"].as_f64().unwrap(), 100.0), "{j}");
        assert_eq!((j["sent"].as_u64(), j["counted"].as_u64(), j["itl_ms"]["n"].as_u64()), (Some(10), Some(6), Some(18)));
        assert!(j["broken"].is_null() && j["requests"].as_array().unwrap().len() == 10);

        // A server that takes each request a second later than the one before: half as many end while they arrive.
        let slow = round((0..10).map(|i| answered(f64::from(i), 0.2 + f64::from(i), 0.1)).collect(), 2);
        assert!(near(slow.served().0, 0.5), "{:?}", slow.served());
        assert_eq!(slow.in_flight().1, 4, "when 7 arrives, 4 to 6 are still open; 8 comes after the window");
        // No edge: from the start to the time the requests were to arrive in.
        assert_eq!(round(steady(), 0).window(), (0.0, 10.0));
    }

    #[test]
    fn a_rate_keeps_the_limits_or_says_what_it_broke() {
        let l = Limits { ttft_ms: 250.0, itl_ms: 150.0, at: 95.0 };
        assert!(round(steady(), 2).broken(&l).is_empty());
        let broken = |change: &dyn Fn(&mut Vec<Sent>)| {
            let mut all = steady();
            change(&mut all);
            round(all, 2).broken(&l)
        };
        assert_eq!(broken(&|all| all[5] = answered(5.0, 0.9, 0.1)), ["TTFT p95 725 ms"]);
        assert_eq!(broken(&|all| all[5] = answered(5.0, 0.2, 0.3)), ["time between tokens p95 300 ms"]);
        assert_eq!(broken(&|all| all[5] = failed(5.0, Some(429))), ["1 refused"]);
        assert_eq!(broken(&|all| all[5] = failed(5.0, Some(500))), ["1 failed"]);
        assert_eq!(broken(&|all| all[0] = failed(0.0, Some(503))), ["1 refused"], "whether it counts or not");
        assert_eq!(broken(&|all| all[0] = answered(0.0, 9.0, 9.0)), Vec::<String>::new(), "one that does not count is slow");
        let whole = |all: &mut Vec<Sent>| all.iter_mut().for_each(|s| s.stream.chunks.truncate(1));
        assert_eq!(broken(&whole), ["no time between tokens to measure"], "an answer in one piece says nothing");
    }

    #[test]
    fn the_search_encloses_the_highest_rate_within_ten_percent() {
        for (capacity, first) in [(0.07, 1.0), (0.9, 1.0), (3.1, 1.0), (40.0, 1.0), (5.0, 5.0), (5.0, 80.0)] {
            let mut tried = vec![(first, first <= capacity)];
            while let Some(rate) = next_rate(&tried) {
                tried.push((rate, rate <= capacity));
                assert!(tried.len() <= 1 + MOST_SEARCHED, "{capacity}: {tried:?}");
            }
            let (Some(kept), Some(broken)) = bracket(&tried) else { panic!("{tried:?}") };
            assert!(kept <= capacity && capacity < broken && broken / kept <= CLOSE, "{capacity}: {tried:?}");
        }
        assert_eq!(next_rate(&[]), None);
        assert_eq!(next_rate(&[(1.0, true), (2.0, false)]), Some(1.41), "three digits");
        assert_eq!(bracket(&[(1.0, true), (2.0, false), (4.0, true)]), (Some(1.0), Some(2.0)), "4 was lucky");
        assert_eq!(next_rate(&[(1.0, false), (2.0, true)]), Some(0.5));
    }

    /// The result of these rounds.
    fn result(rounds: &[Round], limits: Option<Limits>) -> Value {
        let cfg = LoadConfig { limits, edge: 2, requests: 6, ..config() };
        let tried: Vec<(f64, bool)> = cfg.limits.iter().flat_map(|l| rounds.iter().map(|r| (r.rate, r.broken(l).is_empty()))).collect();
        let highest = cfg.limits.as_ref().map(|_| json!({"kept": bracket(&tried).0, "broken": bracket(&tried).1}));
        let rates: Vec<Value> = rounds.iter().map(|r| r.json(cfg.limits.as_ref())).collect();
        json!({"kind": "load", "label": "x", "target": {"url": "http://h:1", "model": "m", "server": "vllm"}, "config": cfg.json(),
               "results": {"rates": rates, "highest": highest}})
    }

    #[test]
    fn the_report_names_the_highest_rate_and_what_to_know_about_the_others() {
        let limits = Some(Limits { ttft_ms: 250.0, itl_ms: 150.0, at: 95.0 });
        let slow = Round { rate: 2.0, edge: 2, sent: (0..10).map(|i| answered(f64::from(i) / 2.0, 0.2 + f64::from(i), 0.1)).collect() };
        // The rates are shown from the lowest, whatever their order was.
        let md = markdown(&result(&[slow.clone(), round(steady(), 2)], limits.clone()));
        let rows: Vec<&str> = md.lines().filter(|l| l.starts_with("| 1 |") || l.starts_with("| 2 |")).collect();
        assert_eq!(rows[0], "| 1 | 1.00 | 4.0 | 0.5 / 1 | 200 / 200 / 200 | 100.0 / 100.0 / 100.0 | 0 | 0 | kept |", "{md}");
        assert!(rows[1].ends_with("| 0 | 0 | **broken**: TTFT p95 6950 ms |"), "{}", rows[1]);
        assert!(md.contains("**Highest rate within the limits: 1 requests a second** (TTFT p95 ≤ 250 ms, time between tokens p95 ≤ 150 ms). The next one tried, 2, is beyond."), "{md}");
        assert!(md.contains("- At 2 the server fell behind: 2.00 requests a second arrived and"), "{md}");
        assert!(!md.contains("- At 1 "), "nothing to say about the other: {md}");
        assert!(!md.contains("by the tokens of the prompt"), "one kind of prompt needs no table: {md}");

        assert!(markdown(&result(&[slow], limits.clone())).contains("**No rate that was tried is within the limits**"));
        // One that every request failed at was tried as well, and tells nothing about the rates.
        let mut cut = result(&[round(steady(), 2)], limits);
        cut["results"]["cut_short"] = json!({"rate": 2.0, "error": "cannot connect: h:1"});
        let md = markdown(&cut);
        assert!(
            md.contains(
                "**1 requests a second are within the limits** (TTFT p95 ≤ 250 ms, time between tokens p95 ≤ 150 ms), and no higher rate was measured."
            ),
            "{md}"
        );
        assert!(
            md.contains("**The run was cut short**: at 2 a second every request failed: cannot connect: h:1. What is here was measured before that."),
            "{md}"
        );
        let free = markdown(&result(&[round(steady(), 2)], None));
        assert!(!free.contains("within the limits") && free.contains("| 0 | 0 | — |"), "{free}");
    }

    #[test]
    fn notes_say_when_the_numbers_are_not_what_they_seem() {
        let note = |change: &dyn Fn(&mut Sent)| {
            let mut all = steady();
            all.iter_mut().for_each(change);
            markdown(&result(&[round(all, 2)], None))
        };
        assert!(note(&|s| s.late = 0.03).contains("- At 1 the client itself was late, p95 30.0 ms."));
        let cached = note(&|s| s.stream.usage.as_mut().unwrap().cached_tokens = Some(128));
        assert!(cached.contains("- At 1 the server had 50 % of the unshared prompts in its cache"), "{cached}");
        let behind_a_shared_text = note(&|s| {
            s.request.prefix = Some(0);
            s.stream.usage.as_mut().unwrap().cached_tokens = Some(128);
        });
        assert!(!behind_a_shared_text.contains("in its cache"), "there it belongs: {behind_a_shared_text}");
        assert!(note(&|s| s.request.max_tokens = 8).contains("- At 1 an answer had 4 tokens on average and not 8"));
        assert!(note(&|s| s.stream.end += 5.0).contains("- At 1 the server was still filling"));
        let error = note(&|s| {
            if s.request.due == 5.0 {
                *s = failed(5.0, Some(500));
            }
        });
        assert!(error.contains("- At 1 a request failed: HTTP 429: full"), "{error}");
        assert!(note(&|s| if s.request.tokens == 256 && s.request.due > 4.0 {
            s.request.tokens = 1024
        })
        .contains("| requests/s | 256 | 1024 |"));
    }

    #[test]
    fn two_servers_are_put_side_by_side_at_the_rates_both_had() {
        let limits = Some(Limits { ttft_ms: 250.0, itl_ms: 150.0, at: 95.0 });
        let a = result(&[round(steady(), 2)], limits.clone());
        let slow = Round { rate: 1.0, edge: 2, sent: (0..10).map(|i| answered(f64::from(i), 0.4, 0.1)).collect() };
        let mut b = result(&[slow, Round { rate: 3.0, ..round(steady(), 2) }], limits);
        let (md, warnings, j) = comparison(&a, &b);
        assert!(md.contains("| 1 | 1.00 | 1.00 | 200 / 400 | 100.0 / 100.0 | 0 / 0 | 0 / 0 |"), "{md}");
        assert!(!md.contains("| 3 |") && md.contains("control 1, candidate none."), "{md}");
        assert_eq!((warnings.len(), j["rates"].as_array().unwrap().len(), j["highest"]["control"].as_f64()), (0, 1, Some(1.0)));
        b["config"]["seed"] = json!(43);
        assert_eq!(comparison(&a, &b).1, ["load: `seed` differs (42 against 43): not the same requests"]);

        // The numbers of a server that fails some and answers the others in time look as good as any.
        let mut sent = steady();
        (sent[3], sent[4], sent[5]) = (failed(3.0, None), failed(4.0, Some(429)), failed(5.0, None));
        let mut c = result(&[round(sent, 2)], None);
        c["results"]["cut_short"] = json!({"rate": 2.0, "error": "cannot connect: h:1"});
        let (md, warnings, _) = comparison(&a, &c);
        assert!(md.contains("| 1 | 1.00 | 0.50 | 200 / 200 | 100.0 / 100.0 | 0 / 1 | 0 / 2 |"), "{md}");
        assert!(warnings.contains(&"load: the candidate's run was cut short, at 2 a second every request failed: cannot connect: h:1".into()), "{warnings:?}");
    }

    #[test]
    fn counts_and_rates_that_fit_no_clock_are_refused() {
        let refused = |cfg: LoadConfig| cfg.check().expect_err("refused");
        assert!(refused(LoadConfig { rates: vec![1.0, 1e-20], ..config() }).contains("--rate"), "its requests would take longer than a clock can count");
        assert!(refused(LoadConfig { edge: usize::MAX / 2 + 1, ..config() }).contains("--edge-requests"));
        assert_eq!(LoadConfig { rates: vec![1e-3, 1e6], ..config() }.check(), Ok(()));
        let limits = Some(Limits { ttft_ms: 1000.0, itl_ms: 50.0, at: 99.9 });
        assert_eq!(LoadConfig { limits: limits.clone(), requests: 1000, ..config() }.check(), Ok(()), "one of a thousand lies beyond p99.9");
        assert!(refused(LoadConfig { limits, requests: 999, ..config() }).contains("it takes 1000"));
        let endless = LoadConfig { prompts: u64::MAX.to_string().parse().unwrap(), ..config() };
        assert_eq!(endless.longest(), u64::MAX, "longer than any context, and not wrapped round to a short one");
    }

    #[test]
    fn nothing_is_said_of_a_ttft_that_was_not_measured() {
        let with_refused = |which: std::ops::Range<usize>| {
            let mut all = steady();
            all[which].iter_mut().for_each(|s| *s = Sent { late: 0.002, ..failed(s.request.due, Some(429)) });
            markdown(&result(&[round(all, 2)], None))
        };
        // All that count were refused, and only those before and after them were answered.
        let md = with_refused(2..8);
        assert!(md.contains("| 1 | 0.00 | ") && !md.contains("the client itself was late"), "{md}");
        // The first half of them was: that its TTFT was 0 ms and grew from there is not known.
        let md = with_refused(2..5);
        assert!(md.contains("| 1 | 0.50 | ") && !md.contains("fell behind"), "{md}");
    }
}

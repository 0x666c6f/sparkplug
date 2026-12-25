//! The dashboard without a server: a made-up engine whose numbers fit each other, to look at and to test the page.
//!
//! ```text
//! cargo run -p sparkplug-dashboard --example mock -- [c8] [--port 8099] [--key KEY] [--experts]
//! ```
//!
//! | Play | What it shows |
//! |---|---|
//! | `idle` | nobody has asked for anything for a while |
//! | `c1` | one client, one answer after the other |
//! | `c8` | eleven clients for eight slots, so three wait |
//! | `rush` | so many clients that the queue is full and some are refused |
//! | `low-memory` | another program has taken most of the memory |
//! | `failed` | the engine has given up after a day of work |
//! | `dense` | a model without experts and drafts, on a GPU with a memory of its own |
//! | `no-telemetry` | two clients of a server that records nothing |
//!
//! `GET /mock/<play>` goes on with another one, as if the server had been stopped and started, and `GET /mock/fail` lets
//! the engine of the running one fail. **All numbers are invented**; the speeds are near those of docs/M2_NOTES.md.
//! Before it answers, the mock plays the last day.
use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use base64::Engine as _;
use serde_json::json;
use sparkplug_dashboard::{router_counted, Access, Counters, DebugPage, Event, ExpertQuery, Readiness, Resolution, Source, Subscription};
use tokio::sync::{broadcast, watch};

#[path = "../tests/common/schema.rs"]
mod schema;
use schema::*;

const GIB: f64 = 1_073_741_824.0;
const MINUTE: f64 = 60_000.0;
const DAY: f64 = 1_440.0 * MINUTE;
/// KV of a position, and the recurrent state of a slot.
const KV: u64 = 5_940;
const RING: u64 = 113_639_424;
/// Prompt tokens a second.
const READING: f64 = 3_570.0;
/// Requests that may wait.
const QUEUE: usize = 128;
/// Of the 40 blocks of NemoChonk-Nano: those with experts, those with a plain MLP, and those that mix by DSA. Its
/// drafter counts as block 40.
const MOE: [u32; 28] = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37];
const MLP: [u32; 4] = [0, 1, 38, 39];
const DSA: [u32; 8] = [3, 7, 12, 17, 22, 27, 32, 36];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Play {
    Idle,
    C1,
    C8,
    Rush,
    LowMemory,
    Failed,
    Dense,
    NoTelemetry,
}

impl Play {
    const ALL: [(&'static str, Play); 8] = [
        ("idle", Play::Idle),
        ("c1", Play::C1),
        ("c8", Play::C8),
        ("rush", Play::Rush),
        ("low-memory", Play::LowMemory),
        ("failed", Play::Failed),
        ("dense", Play::Dense),
        ("no-telemetry", Play::NoTelemetry),
    ];

    fn named(name: &str) -> Option<Play> {
        Play::ALL.iter().find(|(n, _)| *n == name).map(|&(_, play)| play)
    }

    /// The clients, and how long one of them waits before it asks again, in ms.
    fn clients(self) -> (usize, f64) {
        match self {
            Play::Idle => (1, 45.0 * MINUTE),
            Play::C1 => (1, 1_500.0),
            Play::C8 | Play::Failed => (11, 700.0),
            Play::Rush => (140, 4_000.0),
            Play::LowMemory | Play::NoTelemetry => (2, 2_500.0),
            Play::Dense => (3, 1_200.0),
        }
    }
}

/// Chance that comes out the same every time.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.roll()
    }

    /// Mostly small, sometimes large.
    fn skewed(&mut self, lo: f64, hi: f64) -> f64 {
        lo * (hi / lo).powf(self.roll().powf(1.4))
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.roll().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * self.roll()).cos()
    }

    fn one_of<T: Copy>(&mut self, of: &[(f64, T)]) -> T {
        let mut at = self.roll() * of.iter().map(|(w, _)| w).sum::<f64>();
        for &(w, what) in of {
            at -= w;
            if at < 0.0 {
                return what;
            }
        }
        of[of.len() - 1].1
    }
}

/// How the times of a step scatter: ms away from the usual, and how often.
const SPREAD: [(f64, f64); 9] = [(-0.7, 0.10), (-0.3, 0.25), (0.0, 0.25), (0.4, 0.18), (0.9, 0.12), (1.7, 0.06), (3.2, 0.025), (6.5, 0.011), (14.0, 0.004)];

/// The step for so many streams: drafts for each, ms, tokens for each.
fn step(play: Play, streams: usize) -> (u32, f64, f64) {
    let n = streams.clamp(1, 8);
    if play == Play::Dense {
        return (0, 11.0 + 0.9 * n as f64, 1.0);
    }
    let ms = [18.15, 25.5, 28.6, 29.8, 32.0, 34.1, 36.0, 37.7][n - 1];
    // The first draft is right in 71 of 100 cases, the second one behind it in 56.
    if n <= 3 {
        (2, ms, 1.0 + 0.71 + 0.71 * 0.56)
    } else {
        (1, ms, 1.71)
    }
}

fn acceptance(k: u32) -> Option<f64> {
    match k {
        0 => None,
        1 => Some(0.71),
        _ => Some((0.71 + 0.71 * 0.56) / 2.0),
    }
}

/// What happened in one tick.
#[derive(Clone, Copy, Default)]
struct Tick {
    ms: f64,
    streams: usize,
    writing_ms: f64,
    reading_ms: f64,
    tokens: f64,
    read: f64,
}

/// A row of the history for each second or minute.
struct Past {
    size: usize,
    rows: VecDeque<[Option<f64>; 24]>,
}

const COLUMNS: [&str; 24] = [
    "decode_tokens_per_s",
    "prefill_tokens_per_s",
    "restored_tokens_per_s",
    "decode_busy_ratio",
    "prefill_busy_ratio",
    "acceptance",
    "tokens_per_step",
    "streams_per_step",
    "active",
    "queued",
    "ttft_p50_us",
    "ttft_p95_us",
    "itl_p50_us",
    "itl_p95_us",
    "itl_p99_us",
    "available_bytes",
    "kv_used_bytes",
    "host_anon_bytes",
    "page_cache_bytes",
    "bandwidth_bytes_per_s",
    "temperature_c",
    "power_w",
    "sm_clock_mhz",
    "utilization",
];

impl Past {
    fn add(&mut self, row: [Option<f64>; 24]) {
        if self.rows.len() == self.size {
            self.rows.pop_front();
        }
        self.rows.push_back(row);
    }

    fn json(&self, res_s: u32, end_unix_ms: f64) -> String {
        // As a sampler has it that keeps 32 bits.
        let column = |i: usize| self.rows.iter().map(|r| r[i].map(|v| v as f32)).collect::<Vec<_>>();
        let columns: BTreeMap<_, _> = COLUMNS.iter().enumerate().map(|(i, name)| (*name, column(i))).collect();
        json!({"schema": SCHEMA, "res_s": res_s, "end_unix_ms": end_unix_ms as u64, "columns": columns}).to_string()
    }
}

struct Client {
    /// When it asks again; `None` while it waits for an answer.
    next: Option<f64>,
    /// How long its conversation is by now.
    position: u32,
}

/// A request on its way through the server.
struct Running {
    r: Request,
    client: usize,
    /// How much it is going to write, and how it is going to end.
    wants: f64,
    ends: &'static str,
    written: f64,
    /// From when it had its slot until its first token.
    reading: f64,
    /// Of the last two seconds: how long, and how many tokens.
    lately: VecDeque<(f64, f64)>,
}

struct World {
    play: Play,
    dice: Dice,
    started: f64,
    now: f64,
    seq: u64,
    asked: u64,
    clients: Vec<Client>,
    queue: VecDeque<Running>,
    slots: Vec<Option<Running>>,
    /// What a free slot keeps for a next turn: of which request, and how many positions.
    kept: Vec<Option<(u64, u32)>>,
    recent: VecDeque<Request>,
    /// The last minute.
    ticks: VecDeque<Tick>,
    first_tokens: VecDeque<(f64, String, f64)>,
    prefill_ewma: Option<f64>,
    anomalies: Vec<Anomaly>,
    counters: BTreeMap<String, f64>,
    seconds: Past,
    minutes: Past,
    minute: Vec<[Option<f64>; 24]>,
    /// How many seconds a row stands for, the last second that has one, and how many tokens had been restored until then.
    row_every: f64,
    second_at: f64,
    restored_until: f64,
    /// How far the host memory has grown, and how hard everything works, both slowly changing.
    host: f64,
    heat: f64,
    /// The ones that ended, for the viewers.
    done: Vec<Request>,
    experts: bool,
    failed: bool,
}

impl World {
    /// The server as it is now, after a day of work.
    fn played(play: Play, experts: bool, now: f64) -> World {
        let (clients, every) = play.clients();
        let mut dice = Dice(0x5eed_0000_0000_0001 + play as u64);
        let clients = (0..clients).map(|_| Client { next: Some(now - DAY + dice.between(0.0, every)), position: 0 }).collect();
        let mut w = World {
            play,
            dice,
            started: now - DAY - 5.3 * 3_600_000.0,
            now: now - DAY,
            seq: 0,
            asked: 0,
            clients,
            queue: VecDeque::new(),
            slots: (0..8).map(|_| None).collect(),
            kept: vec![None; 8],
            recent: VecDeque::new(),
            ticks: VecDeque::new(),
            first_tokens: VecDeque::new(),
            prefill_ewma: None,
            anomalies: vec![],
            counters: BTreeMap::new(),
            seconds: Past { size: 600, rows: VecDeque::new() },
            minutes: Past { size: 1_440, rows: VecDeque::new() },
            minute: vec![],
            row_every: 5.0,
            second_at: 0.0,
            restored_until: 0.0,
            host: 0.0,
            heat: 0.0,
            done: vec![],
            experts,
            failed: false,
        };
        // A second is short enough for a free slot to be filled soon, and a row for every fifth one says enough about a minute.
        while w.now < now - 10.5 * MINUTE {
            w.tick(1_000.0);
        }
        w.row_every = 1.0;
        while w.now < now {
            if play == Play::Failed && !w.failed && w.now >= now - 2.0 * MINUTE {
                w.fail();
            }
            w.tick(250.0);
        }
        w.end_of_the_day();
        w.done.clear();
        w
    }

    /// What the play is about.
    fn end_of_the_day(&mut self) {
        let ago = |minutes: f64| (self.now - minutes * MINUTE) as u64;
        let anomaly = |kind: &str, severity, since: f64, ended: Option<f64>, request, value, limit, text: &str| Anomaly {
            kind: kind.into(),
            severity,
            since_unix_ms: ago(since),
            ended_unix_ms: ended.map(ago),
            request,
            value,
            limit,
            text: text.into(),
        };
        // The number of a request so many minutes ago, if they always came as fast as the last 256.
        let then = |minutes: f64| {
            let (new, old) = (self.recent.front()?, self.recent.back()?);
            let each = (new.submitted_unix_ms - old.submitted_unix_ms) as f64 / MINUTE / (new.id - old.id) as f64;
            Some(new.id - (minutes / each) as u64)
        };
        self.anomalies = match self.play {
            Play::Idle | Play::Rush | Play::Dense | Play::NoTelemetry => vec![],
            Play::C1 => vec![anomaly(
                "step_stall",
                Severity::Info,
                192.0,
                Some(191.8),
                then(192.0),
                Some(3.4),
                Some(3.0),
                "A step of 1 stream with 2 drafts took 70.4 ms; 20.7 ms are usual.",
            )],
            Play::C8 => vec![
                anomaly(
                    "output_repeats",
                    Severity::Info,
                    0.4,
                    None,
                    self.slots[2].as_ref().map(|s| s.r.id),
                    None,
                    None,
                    &format!("The answer to request {} repeats itself.", self.slots[2].as_ref().map_or(0, |s| s.r.id)),
                ),
                anomaly(
                    "stream_stalled",
                    Severity::Info,
                    31.0,
                    Some(30.2),
                    then(31.0),
                    Some(3.0),
                    None,
                    "A client did not read its stream (3 since the start).",
                ),
                anomaly(
                    "step_slow",
                    Severity::Warning,
                    340.0,
                    Some(322.0),
                    None,
                    Some(1.36),
                    Some(1.3),
                    "Steps of 8 streams with 1 draft take 51.7 ms, 1.36 times their best median of 38.0 ms.",
                ),
            ],
            Play::LowMemory => vec![
                anomaly("memory_low", Severity::Warning, 3.2, None, None, Some(0.031), Some(0.05), "Only 3.8 GiB of 121.6 GiB are available."),
                anomaly(
                    "started_under_pressure",
                    Severity::Warning,
                    1_758.0,
                    None,
                    None,
                    Some(6.3e10),
                    Some(6.6e10),
                    "The server started with 58.7 GiB free and needs 61.5 GiB, a reserve included.",
                ),
            ],
            Play::Failed => vec![
                failure(self.now - 2.0 * MINUTE),
                anomaly(
                    "step_slow",
                    Severity::Warning,
                    340.0,
                    Some(322.0),
                    None,
                    Some(1.36),
                    Some(1.3),
                    "Steps of 8 streams with 1 draft take 51.7 ms, 1.36 times their best median of 38.0 ms.",
                ),
            ],
        };
    }

    /// The engine falls over, and everybody in it with it. The machine is still there, and so are its sensors.
    fn fail(&mut self) {
        self.failed = true;
        let all: Vec<_> = self.slots.iter_mut().filter_map(Option::take).chain(self.queue.drain(..)).collect();
        for s in all {
            self.finish(s, "failed", self.now);
        }
        self.kept.fill(None);
    }

    /// Without telemetry only the server goes on counting, and not the engine.
    fn count(&mut self, name: &str, n: f64) {
        let servers = ["requests_total", "generation_tokens_total", "prefix_cache_re", "ram_tier_", "ssd_prefix_cache_"];
        let counts = self.play != Play::NoTelemetry || servers.iter().any(|own| name.starts_with(own));
        *self.counters.entry(format!("sparkplug_{name}")).or_default() += if counts { n } else { 0.0 };
    }

    fn tick(&mut self, ms: f64) {
        let start = self.now;
        self.now += ms;
        self.seq += 1;
        if !self.failed {
            self.ask(start);
            self.admit(start);
        }
        let mut t = Tick { ms, ..Tick::default() };
        let reading = READING * (1.0 + 0.03 * (self.now / 13_000.0).sin() + 0.012 * self.dice.normal());
        // Prompts are read one after the other, and between steps if somebody is being answered.
        let decoding = |w: &World| w.slots.iter().flatten().filter(|s| s.r.state == Phase::Decoding).count();
        let share = if decoding(self) > 0 { 0.45 } else { 1.0 };
        // How far into this tick each slot had nothing to write yet.
        let mut from = vec![0.0; self.slots.len()];
        let mut order: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].as_ref().is_some_and(|s| s.r.state == Phase::Prefilling)).collect();
        order.sort_by_key(|&i| self.slots[i].as_ref().unwrap().r.id);
        for i in order {
            let s = self.slots[i].as_mut().unwrap();
            let left = f64::from(s.r.prompt_tokens - s.r.prefilled_tokens);
            let took = (left / reading * 1_000.0).min(share * ms - t.reading_ms);
            t.reading_ms += took;
            t.read += took * reading / 1_000.0;
            s.r.prefilled_tokens = (s.r.prefilled_tokens + (took * reading / 1_000.0).ceil() as u32).min(s.r.prompt_tokens);
            // The steps and the prompts of others in between are a part of its time.
            let whole = s.r.prefilled_tokens == s.r.prompt_tokens;
            from[i] = if whole { t.reading_ms / share } else { ms };
            s.r.prefill_ms += took;
            s.reading += from[i];
            if whole {
                s.r.state = Phase::Decoding;
                let first = s.r.queue_ms + s.r.restore_ms + s.reading + 0.6;
                s.r.ttft_ms = Some(first);
                s.written = 1.0;
                let kind = s.r.cache.clone().unwrap_or_default();
                self.first_tokens.push_back((self.now, kind, first));
            }
        }
        while self.first_tokens.front().is_some_and(|f| f.0 < self.now - 5.0 * MINUTE) {
            self.first_tokens.pop_front();
        }
        let n = decoding(self);
        let (k, step_ms, each) = step(self.play, n);
        if n > 0 {
            t.streams = n;
            t.writing_ms = ms - t.reading_ms;
        }
        let steps = t.writing_ms / step_ms;
        for i in 0..self.slots.len() {
            let Some(s) = self.slots[i].as_mut().filter(|s| s.r.state == Phase::Decoding) else { continue };
            // Text differs in how well it can be guessed.
            let luck = if k > 0 { 0.94 + 0.12 * ((s.r.id * 37 % 100) as f64 / 100.0) } else { 1.0 };
            let left = ms - from[i];
            let most = t.writing_ms.min(left) / step_ms * each * luck;
            let wrote = most.min(s.wants - s.written).max(0.0);
            s.written += wrote;
            t.tokens += wrote;
            s.r.output_tokens = s.written as u32;
            // It may have been ready before the tick was over.
            let done = s.written >= s.wants;
            let end = if done && most > 0.0 { self.now - (1.0 - wrote / most) * left } else { self.now };
            s.r.decode_ms = (end - s.r.submitted_unix_ms as f64 - s.r.ttft_ms.unwrap_or(0.0)).max(1.0);
            s.r.k = k;
            s.lately.push_back((left, wrote));
            while s.lately.iter().skip(1).map(|(ms, _)| ms).sum::<f64>() >= 2_000.0 {
                s.lately.pop_front();
            }
            let (time, tokens) = s.lately.iter().fold((0.0, 0.0), |(time, tokens), (ms, n)| (time + ms, tokens + n));
            s.r.tokens_per_s = (time >= 1.0).then(|| 1_000.0 * tokens / time);
            s.r.acceptance = acceptance(k).map(|a| a * luck);
            s.r.itl_p95_us = Some((1_000.0 * (step_ms + 1.7)) as u32);
            s.r.kv_bytes = KV * u64::from(s.r.prompt_tokens + s.r.output_tokens);
            if done {
                let s = self.slots[i].take().unwrap();
                self.kept[i] = (s.ends != "cancelled").then_some((s.r.id, s.r.prompt_tokens + s.r.output_tokens));
                let ends = s.ends;
                self.finish(s, ends, end);
            }
        }
        for s in self.slots.iter_mut().flatten().chain(&mut self.queue) {
            s.r.age_ms = (self.now - s.r.submitted_unix_ms as f64).max(0.0) as u64;
            if s.r.state == Phase::Queued {
                s.r.queue_ms = s.r.age_ms as f64;
            }
        }
        self.tally(&t, steps, k);
        self.ticks.push_back(t);
        let mut all: f64 = self.ticks.iter().map(|t| t.ms).sum();
        while all > MINUTE && self.ticks.len() > 1 {
            all -= self.ticks.pop_front().unwrap().ms;
        }
        if t.reading_ms > 0.0 {
            let speed = 1_000.0 * t.read / t.reading_ms * self.dice.between(0.97, 1.03);
            let old = self.prefill_ewma.unwrap_or(speed);
            self.prefill_ewma = Some(old + (1.0 - (-ms / 10_000.0f64).exp()) * (speed - old));
        }
        let work = (t.writing_ms + t.reading_ms) / ms;
        self.heat += (work - self.heat) * (1.0 - (-ms / 40_000.0f64).exp());
        self.host = 0.9995 * self.host + self.dice.normal() * 1.2e5 * (ms / 250.0).sqrt();
        self.remember();
    }

    /// Clients whose time has come send their next request, at the beginning of the tick.
    fn ask(&mut self, start: f64) {
        for i in 0..self.clients.len() {
            if self.clients[i].next.is_none_or(|at| at > self.now) {
                continue;
            }
            self.clients[i].next = None;
            self.asked += 1;
            // Where the memory is short, one of them asks on and on about a text that hardly fits its slot.
            let long = self.play == Play::LowMemory && i == 0;
            let d = &mut self.dice;
            // Most ask on in a conversation, some begin another one, and a few send the same again.
            let old = if long { 118_400 } else { self.clients[i].position };
            let cache = if long {
                "continuation"
            } else if old == 0 || old > 24_000 {
                "miss"
            } else {
                d.one_of(&[(0.74, "continuation"), (0.08, "repeat"), (0.18, "miss")])
            };
            let (prompt, cached) = match cache {
                "continuation" => (old + d.skewed(20.0, 900.0) as u32, old / 128 * 128),
                "repeat" => (old, old.saturating_sub(1) / 128 * 128),
                _ => (d.skewed(300.0, 9_000.0) as u32, 0),
            };
            let mut flags = vec![];
            for (name, often) in [("stream", 0.9), ("constrained", 0.12), ("logprobs", 0.03)] {
                if d.roll() < often {
                    flags.push(name.to_owned());
                }
            }
            let max_new_tokens = d.one_of(&[(1.0, 512), (2.0, 1_024), (3.0, 2_048), (1.0, 4_096)]);
            let ends = d.one_of(&[(0.83, "stop"), (0.07, "length"), (0.085, "cancelled"), (0.015, "failed")]);
            let wants = if ends == "length" { f64::from(max_new_tokens) } else { d.skewed(60.0, 1_800.0).min(f64::from(max_new_tokens) - 1.0) };
            let r = Request {
                id: self.asked,
                state: Phase::Queued,
                slot: None,
                submitted_unix_ms: start as u64,
                age_ms: 0,
                prompt_tokens: prompt.max(1),
                cached_tokens: cached,
                prefilled_tokens: 0,
                output_tokens: 0,
                max_new_tokens,
                k: if self.play == Play::Dense { 0 } else { 2 },
                mode: if self.play == Play::Dense { "lossless_k0" } else { "speculative" }.into(),
                cache: Some(cache.into()),
                cache_loss: (cache != "miss").then(|| Loss {
                    reason: "no_checkpoint".into(),
                    at: old.min(prompt),
                    tokens: old.min(prompt.saturating_sub(1)).saturating_sub(cached),
                }),
                flags,
                tokens_per_s: None,
                acceptance: None,
                ttft_ms: None,
                itl_p95_us: None,
                kv_bytes: 0,
                ring_bytes: 0,
                queue_ms: 0.1,
                restore_ms: 0.0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                finish: None,
                pauses: vec![],
            };
            let s = Running { r, client: i, wants, ends, written: 0.0, reading: 0.0, lately: VecDeque::new() };
            if self.queue.len() < QUEUE {
                self.queue.push_back(s);
            } else {
                self.finish(s, "rejected", start);
            }
        }
    }

    /// Whoever has waited longest gets the next free slot.
    fn admit(&mut self, start: f64) {
        while let Some(i) = self.slots.iter().position(Option::is_none) {
            let Some(mut s) = self.queue.pop_front() else { return };
            s.r.queue_ms = (start - s.r.submitted_unix_ms as f64).max(0.1);
            s.r.slot = Some(i as u32);
            s.r.state = Phase::Prefilling;
            s.r.prefilled_tokens = s.r.cached_tokens;
            s.r.restore_ms = if s.r.cached_tokens > 0 { self.dice.between(1.8, 6.0) } else { 0.0 };
            s.r.kv_bytes = KV * u64::from(s.r.prompt_tokens);
            s.r.ring_bytes = RING;
            self.kept[i] = None;
            let kind = s.r.cache.clone().unwrap();
            self.count(&format!("prefix_cache_lookups_total{{result=\"{kind}\"}}"), 1.0);
            self.count("prefix_cache_restored_tokens_total", f64::from(s.r.cached_tokens));
            self.count("prefix_cache_recomputed_tokens_total", f64::from(s.r.prompt_tokens - s.r.cached_tokens));
            let lost = s.r.cache_loss.as_ref().map_or(0, |l| l.tokens);
            self.count("prefix_cache_read_tokens_total{reason=\"no_checkpoint\"}", f64::from(lost));
            self.count("prefix_cache_losses_total{reason=\"no_checkpoint\"}", f64::from(u8::from(lost > 0)));
            self.count("prefix_cache_read_tokens_total{reason=\"never_seen\"}", f64::from((s.r.prompt_tokens - s.r.cached_tokens).saturating_sub(lost + 1)));
            // What a tier counts is what it adds to the places before it.
            let helped = self.dice.roll();
            if self.play == Play::Dense {
                // It has none.
            } else if s.r.cached_tokens > 0 && helped < 0.05 {
                self.count("ssd_prefix_cache_lookups_total", 1.0);
                self.count("ssd_prefix_cache_lookup_hits_total", 1.0);
                self.count("ssd_prefix_cache_restores_total", 1.0);
                self.count("ssd_prefix_cache_restored_tokens_total", 0.9 * f64::from(s.r.cached_tokens));
            } else if s.r.cached_tokens > 0 && helped < 0.35 {
                self.count("ram_tier_restores_total", 1.0);
                self.count("ram_tier_restored_tokens_total", 0.8 * f64::from(s.r.cached_tokens));
            }
            if kind == "miss" && self.play != Play::Dense {
                self.count("ssd_prefix_cache_lookups_total", 1.0);
                self.count("ram_tier_evicted_total", 2.0);
                // There is room on the SSD.
                self.count("ssd_prefix_cache_evicted_checkpoints_total", 0.0);
            }
            self.slots[i] = Some(s);
        }
    }

    fn finish(&mut self, mut s: Running, how: &str, at: f64) {
        s.r.finish = Some(how.into());
        s.r.age_ms = (at - s.r.submitted_unix_ms as f64).max(1.0) as u64;
        if s.r.state == Phase::Queued {
            s.r = Request { queue_ms: s.r.age_ms as f64, ..seen(&s.r) };
        }
        s.r.state = Phase::Done;
        s.r.slot = None;
        let more = f64::from(s.r.output_tokens) - 1.0;
        s.r.tokens_per_s = (more > 0.0).then(|| 1_000.0 * more / s.r.decode_ms);
        let outcome = if how == "stop" && s.r.id % 9 == 0 { "tool_calls" } else { how };
        self.count(&format!("requests_total{{outcome=\"{outcome}\"}}"), 1.0);
        let (_, every) = self.play.clients();
        let wait = every * self.dice.between(0.4, 1.8);
        let c = &mut self.clients[s.client];
        c.next = Some(at + wait);
        let refused = |r: &Request| r.finish.as_deref() == Some("rejected");
        c.position = match how {
            "failed" | "cancelled" => 0,
            "rejected" => c.position,
            _ => s.r.prompt_tokens + s.r.output_tokens,
        };
        if self.play == Play::NoTelemetry {
            return;
        }
        if refused(&s.r) && self.recent.iter().filter(|r| refused(r)).count() == 64 {
            self.recent.remove(self.recent.iter().rposition(refused).unwrap());
        }
        self.recent.push_front(s.r.clone());
        self.recent.truncate(256);
        self.done.push(s.r);
    }

    /// The counters of `/metrics`.
    fn tally(&mut self, t: &Tick, steps: f64, k: u32) {
        let n = t.streams as f64;
        self.count("generation_tokens_total", t.tokens);
        self.count("decode_tokens_total", t.tokens);
        self.count("prefill_rows_total", t.read);
        // A pass reads up to 1,024 positions.
        for (le, below) in [("0.1", 0.06), ("0.25", 0.16), ("0.3", 0.86), ("0.35", 0.97), ("0.5", 0.995), ("1", 1.0), ("+Inf", 1.0)] {
            self.count(&format!("prefill_chunk_seconds_bucket{{le=\"{le}\"}}"), below * t.read / 1_024.0);
        }
        if t.streams == 0 {
            return;
        }
        let all = steps * n;
        self.count("telemetry_spans_total", all + steps);
        if self.play != Play::Dense {
            self.count("head_steps_total{mode=\"screen\"}", steps * 0.9994);
            self.count("head_screen_fallback_total{reason=\"overflow\"}", steps * 0.0005);
            self.count("head_screen_fallback_total{reason=\"audit\"}", steps * 0.0001);
            self.count("head_rescore_candidates_total", steps * 31.0 * n);
            self.count("head_audits_total", steps * 0.001);
            self.count("head_audit_disagreements_total", 0.0);
            for (position, share) in (0..k).zip([0.71, 0.4]) {
                let labels = format!("{{streams=\"{}\",k=\"{k}\",source=\"mtp\",position=\"{position}\"}}", t.streams);
                self.count(&format!("draft_tokens_total{labels}"), all);
                self.count(&format!("draft_tokens_accepted_total{labels}"), all * share);
            }
        }
        self.count("sampler_steps_total{site=\"graph\"}", all * 0.93);
        self.count("sampler_steps_total{site=\"host\"}", all * 0.07);
        self.count("constraint_masks_total", all * 0.12);
        self.count("constraint_mask_seconds_total", all * 0.12 * 38e-6);
        // One in forty of the tokens of a fixed form was not allowed at first.
        self.count("constraint_redrawn_total", all * 0.12 * 0.025);
        self.count("trace_export_spans_total{result=\"accepted\"}", all);
        self.count("trace_export_spans_total{result=\"rejected\"}", 0.0);
        self.count("trace_export_spans_total{result=\"dropped\"}", 0.0);
        let (_, usual, _) = step(self.play, t.streams);
        for le in ["0.0125", "0.015", "0.0175", "0.02", "0.0225", "0.025", "0.03", "0.035", "0.04", "0.045", "0.05", "0.06", "0.1", "0.25", "1", "+Inf"] {
            let bound = le.parse::<f64>().unwrap_or(f64::INFINITY) * 1_000.0;
            // Sending takes a little longer than writing.
            let below: f64 = SPREAD.iter().filter(|(away, _)| usual + away * 1.3 + 0.3 <= bound).map(|(_, often)| often).sum();
            self.count(&format!("sse_event_gap_seconds_bucket{{le=\"{le}\"}}"), all * below);
        }
    }

    /// The minute of the history that a time belongs to. A server counts them from its start, so they end at any second.
    fn minute_of(&self, t: f64) -> f64 {
        ((t - self.started) / MINUTE).floor()
    }

    /// Keeps a row for each second, and one for each minute: the mean of its seconds, and of a percentile the last value.
    fn remember(&mut self) {
        let second = (self.now / 1_000.0).floor();
        if second < self.second_at + self.row_every {
            return;
        }
        let restored = self.counter("prefix_cache_restored_tokens_total");
        let row = self.row((restored - self.restored_until) / (second - self.second_at));
        let minute = self.minute_of(self.now) > self.minute_of(self.second_at * 1_000.0);
        (self.second_at, self.restored_until) = (second, restored);
        self.seconds.add(row);
        if minute && !self.minute.is_empty() {
            let whole = |i: usize| {
                let known: Vec<f64> = self.minute.iter().filter_map(|r| r[i]).collect();
                let percentile = COLUMNS[i].ends_with("_us");
                known.last().map(|last| if percentile { *last } else { known.iter().sum::<f64>() / known.len() as f64 })
            };
            let row = std::array::from_fn(whole);
            self.minutes.add(row);
            self.minute.clear();
        }
        self.minute.push(row);
    }

    fn row(&self, restored_per_s: f64) -> [Option<f64>; 24] {
        let f = self.frame();
        let used = |id: &str| f.memory.rows.iter().find(|r| r.id == id).and_then(|r| r.used_bytes).map(|b| b as f64);
        let (first, between, gpu) = (f.latency.ttft_us.get("all"), f.latency.itl_us.as_ref(), f.gpu.as_ref());
        [
            f.decode.tokens_per_s.now,
            f.prefill.tokens_per_s.now,
            Some(restored_per_s),
            Some(f.decode.busy_ratio),
            Some(f.prefill.busy_ratio),
            f.decode.acceptance,
            f.decode.tokens_per_step,
            f.load.streams_per_step,
            Some(f64::from(f.load.active)),
            Some(f64::from(f.load.queued)),
            first.map(|d| f64::from(d.p50)),
            first.map(|d| f64::from(d.p95)),
            between.map(|d| f64::from(d.p50)),
            between.map(|d| f64::from(d.p95)),
            between.map(|d| f64::from(d.p99)),
            Some(f.memory.available_bytes as f64),
            used("kv"),
            used("host_anon"),
            Some(f.memory.page_cache_bytes as f64),
            f.bandwidth.as_ref().map(|b| b.bytes_per_s),
            gpu.and_then(|g| g.temperature_c),
            gpu.and_then(|g| g.power_w),
            gpu.and_then(|g| g.sm_clock_mhz).map(f64::from),
            gpu.and_then(|g| g.utilization),
        ]
    }

    /// The ticks of the last `ms`, and how long they are.
    fn lately(&self, ms: f64) -> (Tick, f64) {
        let mut sum = Tick::default();
        for t in self.ticks.iter().rev() {
            if sum.ms >= ms - 1.0 {
                break;
            }
            sum.ms += t.ms;
            sum.writing_ms += t.writing_ms;
            sum.reading_ms += t.reading_ms;
            sum.tokens += t.tokens;
            sum.read += t.read;
        }
        (sum, sum.ms.max(1.0))
    }

    fn frame(&self) -> Frame {
        let active = self.slots.iter().flatten().count() as u32;
        let (two, two_ms) = self.lately(2_000.0);
        let (ten, ten_ms) = self.lately(10_000.0);
        let (all, all_ms) = self.lately(MINUTE);
        let speed = |t: &Tick| (t.reading_ms > 0.0).then(|| 1_000.0 * t.read / t.reading_ms);
        // Which shapes the steps of the last minute had: (streams, steps of a stream).
        let mut shapes: BTreeMap<usize, f64> = BTreeMap::new();
        for t in self.ticks.iter().filter(|t| t.streams > 0) {
            *shapes.entry(t.streams).or_default() += t.writing_ms / step(self.play, t.streams).1 * t.streams as f64;
        }
        let shapes: Vec<(usize, f64)> = shapes.into_iter().filter(|(_, n)| *n >= 1.0).collect();
        // Everything drifts a little, and the slow steps are not always as slow.
        let drift = 1.0 + 0.012 * self.wave(0.0);
        let unrest = 1.0 + 0.5 * self.wave(1.0);
        let times = |of: &[(usize, f64)]| -> Vec<(f64, f64)> {
            let mut v: Vec<(f64, f64)> = of
                .iter()
                .flat_map(|&(n, steps)| SPREAD.iter().map(move |&(away, often)| ((step(self.play, n).1 + away * unrest) * drift, steps * often)))
                .collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            v
        };
        let itl = times(&shapes);
        let shape = |&(n, steps): &(usize, f64)| {
            let (k, ms, each) = step(self.play, n);
            let us = dist(&times(&[(n, steps)]), 60);
            ShapeDist {
                streams: n as u32,
                k,
                source: if k > 0 { "mtp" } else { "none" }.into(),
                mean_us: (1_000.0 * (ms + 0.41) * drift) as u32,
                best_p50_us: Some((990.0 * ms) as u32),
                us,
                tokens_per_step: each,
                acceptance: acceptance(k),
            }
        };
        let steps: f64 = shapes.iter().map(|(_, n)| n).sum();
        let mean_streams = (steps > 0.0).then(|| steps / shapes.iter().map(|&(n, s)| s / n as f64).sum::<f64>());
        let k = mean_streams.map(|n| step(self.play, n.round() as usize).0);
        let mut ttft_us = BTreeMap::new();
        for kind in ["all", "miss", "repeat", "continuation"] {
            let mut of: Vec<(f64, f64)> = self.first_tokens.iter().filter(|f| kind == "all" || f.1 == kind).map(|f| (f.2, 1.0)).collect();
            of.sort_by(|a, b| a.0.total_cmp(&b.0));
            if !of.is_empty() {
                ttft_us.insert(kind.to_owned(), dist(&of, 300));
            }
        }
        let now = 1_000.0 * two.tokens / two_ms;
        let step_bytes = if self.play == Play::Dense { 9.1e9 } else { 3.55e9 + 0.42e9 * mean_streams.unwrap_or(1.0) };
        let bandwidth = mean_streams.filter(|_| two.tokens > 0.0).map(|n| {
            let bytes_per_s = step_bytes / step(self.play, n.round() as usize).1 * 1_000.0 / drift;
            Bandwidth {
                step_bytes: step_bytes as u64,
                bytes_per_s,
                of_peak: self.peak().map(|p| bytes_per_s / p),
                basis: if self.experts { Basis::Counted } else { Basis::Estimated },
            }
        });
        let state = if self.failed {
            EngineState::Failed
        } else if active > 0 {
            EngineState::Busy
        } else {
            EngineState::Ready
        };
        let frame = Frame {
            seq: self.seq,
            unix_ms: self.now as u64,
            state,
            uptime_s: (self.now - self.started) / 1_000.0,
            load: Load { active, queued: self.queue.len() as u32, max_concurrency: 8, slots: 8, slots_leased: active, streams_per_step: mean_streams },
            decode: Decode {
                tokens_per_s: Rate { now: Some(now), ewma10: Some(1_000.0 * ten.tokens / ten_ms), mean60: Some(1_000.0 * all.tokens / all_ms) },
                tokens_total: self.counter("generation_tokens_total") as u64,
                tokens_per_step: mean_streams.map(|n| step(self.play, n.round() as usize).2),
                busy_ratio: ten.writing_ms / ten_ms,
                acceptance: k.and_then(acceptance).map(|a| a * (1.0 + 0.04 * self.wave(2.0))),
                pays_above: (self.play != Play::Dense && all.tokens > 0.0).then(|| all.tokens / all_ms * 1.3),
                by_source: match k {
                    Some(k) if k > 0 => BTreeMap::from([
                        (
                            "mtp".into(),
                            Drafts { drafted: (steps * f64::from(k) * 0.96) as u64, accepted: (steps * f64::from(k) * 0.96 * acceptance(k).unwrap()) as u64 },
                        ),
                        ("lookup".into(), Drafts { drafted: (steps * 0.04) as u64, accepted: (steps * 0.04 * 0.83) as u64 }),
                    ]),
                    _ => BTreeMap::new(),
                },
            },
            prefill: Prefill {
                tokens_per_s: Rate { now: speed(&two), ewma10: self.prefill_ewma, mean60: speed(&all) },
                busy_ratio: ten.reading_ms / ten_ms,
                computed_total: self.counter("prefix_cache_recomputed_tokens_total") as u64,
                restored_total: self.counter("prefix_cache_restored_tokens_total") as u64,
            },
            latency: Latency {
                itl_us: (steps >= 1.0).then(|| dist(&itl, 60)),
                tpot_us: (steps >= 1.0).then(|| {
                    let each = mean_streams.map_or(1.0, |n| step(self.play, n.round() as usize).2);
                    let mut d = dist(&itl, 300);
                    for v in [&mut d.p50, &mut d.p95, &mut d.p99, &mut d.max] {
                        *v = (f64::from(*v) / each) as u32;
                    }
                    d
                }),
                ttft_us,
                itl_columns: (steps >= 1.0).then(|| columns(&itl)),
                steps: shapes.iter().map(shape).collect(),
                // Every stream but the one whose prompt it is waits for a pass.
                by_streams: (shapes.iter().filter(|(_, n)| *n >= 1.0))
                    .map(|&(n, steps)| StreamsDist {
                        streams: n as u32,
                        us: dist(&times(&[(n, steps)]), 60),
                        tokens_per_piece: step(self.play, n).2,
                        fairness: (n > 1).then_some(0.93),
                    })
                    .collect(),
                stability: self.stability(),
                pauses: mean_streams.map(|n| {
                    let lost = (n - 1.0).max(0.0) * all.reading_ms;
                    let lost_ms = BTreeMap::from([("prompt".into(), lost), ("restore_ram".into(), 0.03 * lost), ("unknown".into(), 0.01 * lost)]);
                    PauseSplit { n: (lost / 290.0) as u32, lost_ms, written_ms: n * all_ms, window_s: 60 }
                }),
            },
            memory: self.memory(),
            bandwidth,
            gpu: Some(self.gpu()),
            experts: (self.experts && self.play != Play::Dense).then_some(ExpertLine {
                distinct_per_step: 22.4,
                effective_min: 118.0,
                effective_median: 203.0,
                silent: 41,
            }),
            requests: self.slots.iter().flatten().chain(&self.queue).take(64).map(|s| seen(&s.r)).collect(),
            anomalies_open: self.anomalies.iter().filter(|a| a.ended_unix_ms.is_none()).count() as u32,
            spans_lost: 0,
        };
        if self.play == Play::NoTelemetry {
            unrecorded(frame)
        } else {
            frame
        }
    }

    /// Something between -1 and 1 that moves slowly and trembles, another way for each `of`.
    fn wave(&self, of: f64) -> f64 {
        let second = (self.now / 1_000.0).floor();
        let chance = ((second * 12.9898 + 78.233 * of).sin() * 43_758.545_3).fract();
        0.6 * (self.now / 171_000.0 + of).sin() + 0.3 * (self.now / 47_000.0 + 2.0 * of).sin() + 0.1 * chance
    }

    fn counter(&self, name: &str) -> f64 {
        self.counters.get(&format!("sparkplug_{name}")).copied().unwrap_or(0.0)
    }

    fn peak(&self) -> Option<f64> {
        Some(if self.play == Play::Dense { 1_008e9 } else { 273e9 })
    }

    fn memory(&self) -> Memory {
        let row = |id: &str, place, reserved: f64, used: Option<f64>| MemoryRow {
            id: id.into(),
            place,
            reserved_bytes: reserved as u64,
            used_bytes: used.map(|b| b as u64),
        };
        let kv: u64 = self.slots.iter().zip(&self.kept).map(|(s, kept)| s.as_ref().map_or(KV * kept.map_or(0, |k| u64::from(k.1)), |s| s.r.kv_bytes)).sum();
        let leased = self.slots.iter().flatten().count() as f64;
        let host = 4.12e8 + self.host.abs();
        let dense = self.play == Play::Dense;
        let checkpoints = if dense { 1.61e9 } else { 4_289_888_256.0 };
        let mut rows = if dense {
            vec![
                row("weights", Place::Device, 8.94e9, Some(8.94e9)),
                row("kv", Place::Device, 6.44e9, Some(kv as f64)),
                row("checkpoints", Place::Device, checkpoints, Some(checkpoints * 0.62)),
                row("scratch", Place::Device, 0.94e9, Some(0.94e9)),
            ]
        } else {
            vec![
                row("weights", Place::Device, 31_757_172_736.0, Some(31_754_837_438.0)),
                row("kv", Place::Device, 6_228_541_440.0, Some(kv as f64)),
                row("rings", Place::Device, 909_115_392.0, Some(leased * RING as f64)),
                row("checkpoints", Place::Device, checkpoints, Some(checkpoints * 0.87)),
                row("pass_records", Place::Device, 142_049_280.0, Some(142_049_280.0)),
                row("scratch", Place::Device, 2.58e9, Some(2.58e9)),
                row("control", Place::Device, 39_252.0, Some(39_252.0)),
                row("shim", Place::Device, 8_131_088.0, Some(8_131_088.0)),
                row("staging", Place::Host, 16_777_216.0, Some(16_777_216.0)),
                // Taken whole at the start, with the slots.
                row("prefix_ram", Place::Device, 8.0 * GIB, Some(self.series_of("ram_tier_used_bytes"))),
                row("image_encoder", Place::Device, 3.04 * GIB, Some(3.04 * GIB)),
            ]
        };
        let device: f64 = rows.iter().map(|r| r.reserved_bytes as f64).sum();
        if !dense {
            rows.push(row("picture_rows", Place::Host, 0.25 * GIB, Some(self.series_of("picture_cache_bytes"))));
            rows.push(row("picture_requests", Place::Host, 0.513 * GIB, Some(self.series_of("picture_request_bytes"))));
        }
        rows.push(row("step_graphs", Place::Host, 0.0, Some(self.series_of("step_graph_host_bytes"))));
        rows.push(row("host_anon", Place::Host, 0.0, Some(host)));
        rows.push(row("artifact_cache", Place::PageCache, if dense { 8.99e9 } else { 31_794_925_568.0 }, None));
        if !dense {
            rows.push(row("prefix_ssd", Place::Ssd, 200.0 * GIB, Some(self.series_of("ssd_prefix_cache_live_bytes"))));
        }
        let total = if dense { 67_100_000_000.0 } else { 130_594_021_376.0 };
        let breath = 4e8 * (self.now / 300_000.0).sin() + 1.5e8 * (self.now / 41_000.0).sin();
        let (available, taken) = match self.play {
            Play::LowMemory => {
                // It went down within a few minutes, a quarter of an hour ago.
                let gone = 1.0 / (1.0 + ((self.now - self.started - DAY - 5.3 * 3_600_000.0 + 13.0 * MINUTE) / -45_000.0).exp());
                (4.08e9 + 0.12 * breath + (1.0 - gone) * 5.6e10, gone * 5.6e10)
            }
            Play::Dense => (5.2e10 + breath, 0.0),
            _ => (total - device - host - 7.6e9 - 0.9e9 + breath, 0.0),
        };
        let page_cache = if self.play == Play::LowMemory {
            available * 0.72
        } else if dense {
            2.1e10
        } else {
            3.61e10
        };
        Memory {
            total_bytes: total as u64,
            available_bytes: available as u64,
            page_cache_bytes: page_cache.min(available * 0.97) as u64,
            dirty_bytes: 1_048_576,
            swap_free_bytes: if self.play == Play::LowMemory { 9_100_000_000 } else { 17_179_860_992 },
            pressure_avg10: Some(if self.play == Play::LowMemory { 7.4 } else { 0.0 }),
            rows,
            slots: self
                .slots
                .iter()
                .zip(&self.kept)
                .map(|(s, kept)| match s {
                    Some(s) => SlotUse { request: Some(s.r.id), active: true, kv_bytes: s.r.kv_bytes },
                    None => SlotUse { request: kept.map(|k| k.0), active: false, kv_bytes: KV * kept.map_or(0, |k| u64::from(k.1)) },
                })
                .collect(),
            unexplained_bytes: Some((9.03e8 + taken) as i64),
            host_trend_bytes_per_h: Some(if self.play == Play::LowMemory { 5.4e6 } else { 1.2e5 }),
            vram: dense.then_some(Vram { total_bytes: 25_757_220_864, used_bytes: 18_420_000_000, free_bytes: 7_337_220_864 }),
        }
    }

    /// One stream, four and eight, since the engine started: a little slower with the hours.
    fn stability(&self) -> Vec<Stability> {
        let periods = ((self.now - self.started) / (10.0 * MINUTE)) as u32;
        let course = |first: f64, by: f64| Course { first, now: first * by, change: by - 1.0, spread: 1.6 * (by - 1.0).abs() };
        let row = |streams: usize| {
            let (k, ms, tokens) = step(self.play, streams);
            Stability {
                streams: streams as u32,
                k,
                periods: periods.min(144),
                first_unix_ms: (self.started + 10.0 * MINUTE) as u64,
                now_unix_ms: (self.started + f64::from(periods) * 10.0 * MINUTE) as u64,
                tokens_per_s: course(streams as f64 * tokens * 1000.0 / ms, 0.983),
                pause_p50_us: course(ms * 1000.0, 1.012),
                pause_p99_us: course(ms * 1400.0, 1.07),
            }
        };
        if periods < 2 {
            vec![]
        } else {
            [1, 4, 8].map(row).into()
        }
    }

    fn gpu(&self) -> Gpu {
        let dense = self.play == Play::Dense;
        let wave = self.wave(3.0);
        let (two, two_ms) = self.lately(2_000.0);
        let busy = (two.reading_ms + two.writing_ms) / two_ms;
        Gpu {
            name: if dense { "NVIDIA GeForce RTX 4090" } else { "NVIDIA GB10" }.into(),
            temperature_c: Some((43.0 + 21.0 * self.heat + 1.6 * self.wave(4.0)).round()),
            power_w: Some(if dense { 28.0 + 290.0 * self.heat + 9.0 * wave } else { 11.5 + 50.0 * self.heat + 3.0 * wave }),
            utilization: Some(busy * (0.95 + 0.03 * self.wave(5.0))),
            sm_clock_mhz: Some(((if busy > 0.05 { 2_410.0 } else { 1_220.0 }) + 40.0 * self.wave(6.0)) as u32),
            sm_clock_max_mhz: Some(if dense { 3_105 } else { 2_500 }),
            memory_clock_mhz: dense.then_some(10_501),
            throttle: dense.then(Vec::new),
            other_processes: Some(u32::from(self.play == Play::LowMemory)),
        }
    }

    fn series_of(&self, name: &str) -> f64 {
        match name {
            "ram_tier_used_bytes" => 6.71 * GIB,
            "ssd_prefix_cache_live_bytes" => 58.3 * GIB,
            "picture_cache_bytes" => 14.0 * 8_411_136.0,
            "picture_request_bytes" => 1_843_200.0,
            "step_graph_host_bytes" => 333_447_168.0,
            _ => 0.0,
        }
    }

    /// Every sample of `/metrics`.
    fn series(&self, counters: &Counters) -> BTreeMap<String, f64> {
        let mut all: BTreeMap<String, f64> =
            self.counters.iter().map(|(name, n)| (name.clone(), if name.contains("seconds_total") { *n } else { n.floor() })).collect();
        let mut set = |name: &str, v: f64| all.insert(format!("sparkplug_{name}"), v);
        let f = self.frame();
        let e = self.engine();
        set(
            &format!("build_info{{version=\"0.1.0\",git_sha=\"6d795e7\",arch=\"{}\",recipe=\"{}\",artifact_uuid=\"{}\"}}", e.arch, e.recipe, e.artifact_uuid),
            1.0,
        );
        for (name, state) in [
            ("starting", EngineState::Starting),
            ("ready", EngineState::Ready),
            ("busy", EngineState::Busy),
            ("draining", EngineState::Draining),
            ("stopped", EngineState::Stopped),
            ("failed", EngineState::Failed),
        ] {
            set(&format!("engine_state{{state=\"{name}\"}}"), f64::from(u8::from(f.state == state)));
        }
        set("queue_depth", f64::from(f.load.queued));
        set("active_requests", f64::from(f.load.active));
        set("max_concurrency", 8.0);
        set("streams_stalled_total", 1.0);
        set("step_graphs", 56.0);
        set("step_graph_host_bytes", self.series_of("step_graph_host_bytes"));
        let (restored, computed) = (self.counter("prefix_cache_restored_tokens_total"), self.counter("prefix_cache_recomputed_tokens_total"));
        set("prefix_cache_token_hit_ratio", restored / (restored + computed).max(1.0));
        let records = self.play != Play::NoTelemetry;
        // What the rows of the memory say, and nothing of it if nothing is recorded.
        let row = |id: &str| f.memory.rows.iter().find(|r| records && r.id == id).map_or((0, 0), |r| (r.reserved_bytes, r.used_bytes.unwrap_or(0)));
        for (kind, bytes) in [("kv_used", row("kv").1), ("kv_reserved", row("kv").0), ("gdp_ring", row("rings").0), ("checkpoints", row("checkpoints").1)] {
            set(&format!("state_bytes{{kind=\"{kind}\"}}"), bytes as f64);
        }
        for (kind, n) in [("tail", 8.0), ("turn", 96.0), ("anchor", 27.0)] {
            set(&format!("checkpoints{{kind=\"{kind}\"}}"), n);
        }
        if self.play != Play::Dense {
            set("ram_tier_budget_bytes", 8.0 * GIB);
            set("ram_tier_used_bytes", self.series_of("ram_tier_used_bytes"));
            set("ssd_prefix_cache_budget_bytes", 200.0 * GIB);
            set("ssd_prefix_cache_live_bytes", self.series_of("ssd_prefix_cache_live_bytes"));
            set("pictures_encoded_total", 14.0);
            set("picture_cache_hits_total", 9.0);
            set("picture_cache_misses_total", 14.0);
            set("picture_cache_bytes", self.series_of("picture_cache_bytes"));
            set("picture_cache_budget_bytes", 0.25 * GIB);
            set("picture_request_bytes", self.series_of("picture_request_bytes"));
            set("picture_request_budget_bytes", 0.5 * GIB);
            set("picture_max_pixels", 1_073_296.0);
            set("picture_max_new", 100.0);
        }
        set("telemetry_enabled", f64::from(u8::from(records)));
        set("telemetry_records_dropped_total", 0.0);
        set("dashboard_viewers", counters.viewers() as f64);
        set("dashboard_frames_skipped_total", counters.frames_skipped() as f64);
        set("memory_headroom_bytes{swap=\"excluded\"}", f.memory.available_bytes as f64);
        for (kind, d) in &f.latency.ttft_us {
            set(&format!("ttft_seconds_count{{cache=\"{kind}\"}}"), f64::from(d.n));
        }
        all
    }

    fn engine(&self) -> EngineFacts {
        let dense = self.play == Play::Dense;
        EngineFacts {
            model: if dense { "Invented-Dense-8B" } else { "NemoChonk-Nano-95B-A7B-Preview" }.into(),
            arch: if dense { "dense" } else { "nemochonk_nano" }.into(),
            recipe: if dense { "int8" } else { "w25-int4-mxfp8" }.into(),
            artifact_uuid: "3f9a1c2e-7b40-4c55-9d2e-0a61f2b8c7d3".into(),
            backend: "cuda".into(),
            residency: "device".into(),
            runtime_profile: if dense { "discrete" } else { "unified" }.into(),
            slots: 8,
            max_concurrency: 8,
            queue_capacity: 64,
            max_context: 131_072,
            mtp_k: if dense { 0 } else { 2 },
            kv_bytes_per_token: KV,
            kv_bytes_per_slot: 778_567_680,
            ring_bytes_per_slot: if dense { 0 } else { RING },
            checkpoint_bytes: if dense { 1_610_612_736 } else { 4_294_967_296 },
            moe: (!dense).then(|| MoeFacts { blocks: MOE.into(), experts: 512, top_k: 8, expert_bytes: 1_769_472 }),
            draft_row_ms: (!dense).then_some(1.3),
            peak_bytes_per_s: self.peak(),
            sustained_bytes_per_s: (!dense).then_some(233e9),
        }
    }

    fn weights(&self) -> Weights {
        let mut parts = vec![];
        // The bytes are those in each block. What is in none belongs to the model as a whole.
        let mut add = |component: &str, blocks: &[u32], format: &str, tensors: u32, bytes: u64| {
            let whole = if blocks.is_empty() { &[None][..] } else { &[] };
            for block in blocks.iter().copied().map(Some).chain(whole.iter().copied()) {
                parts.push(WeightPart { component: component.into(), block, format: format.into(), tensors, bytes });
            }
        };
        if self.play == Play::Dense {
            let all: Vec<u32> = (0..32).collect();
            add("embedding", &[], "RAW_BF16", 1, 1_050_000_000);
            add("lm_head", &[], "MXFP8_T16", 1, 525_000_000);
            add("dense_mlp", &all, "MXFP8_T16", 3, 160_000_000);
            add("attention", &all, "MXFP8_T16", 4, 70_000_000);
            add("norms", &all, "RAW_F32", 2, 156_250);
        } else {
            // As in the index of the NemoChonk-Nano artifact of recipe `w25-int4-mxfp8`.
            let gdp: Vec<u32> = (0..40).filter(|b| !DSA.contains(b)).collect();
            add("experts", &MOE, "W25Q2", 1, 905_969_664);
            add("drafter_experts", &[40], "MXFP4", 1, 1_711_276_032);
            add("embedding", &[], "RAW_BF16", 1, 1_610_612_736);
            add("gdp", &gdp, "INT4G32_T16", 2, 35_463_168);
            add("gdp", &gdp, "RAW_BF16", 4, 728_160);
            add("lm_head", &[], "INT4G32_T16", 1, 465_567_744);
            add("shared_experts", &MOE, "INT4G32_T16", 2, 14_548_992);
            add("head_screen", &[], "Q2G64_CODES", 1, 201_326_592);
            add("head_screen", &[], "Q2G64_PARAMS", 1, 50_331_648);
            add("dsa", &DSA, "MXFP8_T16", 3, 29_196_288);
            add("dsa", &DSA, "RAW_BF16", 3, 823_808);
            add("dense_mlp", &MLP, "INT4G32_T16", 2, 43_646_976);
            add("drafter", &[40], "INT4G32_T16", 4, 105_025_536);
            add("drafter", &[40], "MXFP8_T16", 5, 34_062_336);
            add("drafter", &[40], "RAW_BF16", 5, 4_007_936);
            add("drafter", &[40], "RAW_U32", 1, 179_200);
            add("drafter", &[40], "RAW_F32", 1, 2_048);
            add("latent", &MOE, "MXFP8_T16", 2, 4_866_048);
            add("latent", &MOE, "RAW_BF16", 1, 1_536);
            add("routers", &MOE, "RAW_BF16", 1, 3_145_728);
            add("routers", &MOE, "RAW_F32", 1, 2_048);
            add("norms", &MOE, "RAW_BF16", 5, 18_474);
            add("norms", &MLP, "RAW_BF16", 4, 12_324);
            add("norms", &[2, 6, 11, 16, 21, 26, 31, 35], "RAW_BF16", 2, 6_162);
            add("norms", &[], "RAW_BF16", 1, 6_150);
        }
        let bytes = parts.iter().map(|p| p.bytes).sum();
        let tensors = parts.iter().map(|p| p.tensors).sum();
        Weights {
            file_bytes: bytes + 40_088_130,
            bytes,
            tensors,
            parts,
            integrity: Integrity { matched_at_start: tensors, mismatches: 0, passes: 0, last_pass_unix_ms: None },
        }
    }

    fn snapshot(&self, counters: &Counters) -> Snapshot {
        Snapshot {
            schema: SCHEMA,
            build: Build { version: "0.1.0".into(), git_sha: "6d795e7c0b1d".into(), started_unix_ms: self.started as u64 },
            engine: self.engine(),
            weights: self.weights(),
            frame: self.frame(),
            recent: self.recent.iter().cloned().collect(),
            anomalies: self.anomalies.clone(),
            series: self.series(counters),
        }
    }

    /// How often each expert was used. Each block has its favourites, and one conversation knows fewer than eight do.
    fn experts(&self, q: ExpertQuery) -> Option<String> {
        if !self.experts || self.play == Play::Dense {
            return None;
        }
        let seconds = f64::from(q.window_s.unwrap_or(86_400));
        let (blocks, experts) = (MOE, 512usize);
        let lately = self.ticks.iter().map(|t| if q.prefill { t.reading_ms } else { t.writing_ms }).sum::<f64>() / MINUTE;
        let busy = if q.window_s.is_some() { lately } else { 0.3 };
        let streams = self.slots.iter().flatten().count().max(1) as f64;
        let rows = (seconds * busy * if q.prefill { READING } else { 55.0 * 3.0 * streams.sqrt() }).round();
        let launches = if q.prefill { rows / 1_024.0 } else { rows / (3.0 * streams.sqrt()) };
        let uneven = if q.window_s.is_none() {
            0.95
        } else if q.prefill {
            1.2
        } else {
            1.95 - 0.08 * streams
        };
        let mut counts = Vec::with_capacity(blocks.len() * experts * 4);
        for &b in &blocks {
            let mut d = Dice(0xb10c + 7_919 * u64::from(b));
            let mut weights: Vec<f64> = (0..experts).map(|_| (uneven * d.normal()).exp()).collect();
            // One that is always asked, one of fourteen that never is.
            weights[(b as usize * 91) % experts] *= 6.0;
            let sum: f64 = weights.iter().sum();
            for w in weights {
                let mean = rows * 8.0 * w / sum;
                let n = (mean + mean.sqrt() * d.normal()).round().max(0.0) as u32;
                counts.extend_from_slice(&n.to_le_bytes());
            }
        }
        let each = |v: f64| vec![v.round(); blocks.len()];
        Some(
            json!({"schema": SCHEMA, "phase": if q.prefill { "prefill" } else { "decode" }, "window_s": q.window_s, "blocks": blocks, "experts": experts,
                "rows": each(rows), "launches": each(launches), "distinct": each(launches * if q.prefill { 391.0 } else { 22.2 * streams.sqrt() }),
                "counts_b64": base64::engine::general_purpose::STANDARD.encode(counts)})
            .to_string(),
        )
    }

    fn request(&self, id: u64) -> Option<RequestDetail> {
        let running = self.slots.iter().flatten().chain(&self.queue).map(|s| seen(&s.r)).find(|r| r.id == id);
        let request = running.or_else(|| self.recent.iter().find(|r| r.id == id).cloned())?;
        // The ring goes back about a minute.
        let old = self.now - (request.submitted_unix_ms + request.age_ms) as f64 > 70_000.0;
        let spans = if old { vec![] } else { self.spans(&request) };
        Some(RequestDetail { request, spans })
    }

    fn spans(&self, r: &Request) -> Vec<SpanRow> {
        let mut d = Dice(r.id * 0x9e37_79b9 + 1);
        let mut at = 0.0;
        // Not everything that is written down about a request is work on it.
        let mark = |kind: &str, ms: f64, tokens: u32| SpanRow { kind: kind.into(), at_ms: 0.0, ms, rows: 0, tokens, streams: 0 };
        let mut spans = vec![mark("submitted", 0.0, 0)];
        if r.id % 3 == 0 {
            spans.push(mark("trace_parent", 0.0, 0));
        }
        // After `pause` ms in which the engine worked for others.
        let mut add = |pause: f64, kind: &str, ms: f64, rows: u32, tokens: u32, streams: u32| {
            spans.push(SpanRow { kind: kind.into(), at_ms: at + pause, ms, rows, tokens, streams });
            at += pause + ms;
        };
        add(0.0, "queue_wait", r.queue_ms, 0, 0, 0);
        if r.restore_ms > 0.0 {
            add(0.0, "restore", r.restore_ms, 0, 0, 0);
        }
        let mut left = r.prefilled_tokens - r.cached_tokens.min(r.prefilled_tokens);
        let all = left.max(1);
        // Others have their turn after each pass.
        let until = r.ttft_ms.map_or(r.age_ms as f64, |first| first - 0.6);
        let pause = (until - r.queue_ms - r.restore_ms - r.prefill_ms).max(0.0) / f64::from(all.div_ceil(1_024));
        while left > 0 {
            let rows = left.min(1_024);
            add(pause, "prefill_chunk", r.prefill_ms * f64::from(rows) / f64::from(all), rows, 0, 0);
            left -= rows;
        }
        if r.ttft_ms.is_some() {
            add(0.0, "first_token", 0.6, 0, 1, 0);
            let streams = if self.play == Play::C8 { 8 } else { 1 };
            let (k, usual, each) = step(self.play, streams);
            let steps = (f64::from(r.output_tokens) / each).ceil().max(1.0) as u32;
            // Whatever the steps do not take went to the passes for others, which come now and then. The last step ends
            // with the request.
            let pace = r.decode_ms / f64::from(steps);
            let usual = usual.min(pace - 0.5);
            let mut spare = 0.0;
            for i in 1..=steps {
                let ms = usual + d.one_of(&SPREAD.map(|(away, often)| (often, away)));
                spare += pace - ms;
                let pause = if spare > 280.0 || (i == steps && spare > 0.0) { std::mem::take(&mut spare) } else { 0.0 };
                add(pause, "decode_step", ms, k + 1, 1 + (d.roll() * f64::from(k + 1)) as u32, streams as u32);
            }
        }
        if r.finish.is_some() {
            spans.push(mark("finished", r.age_ms as f64, r.output_tokens));
        }
        // The last 512 of them.
        let over = spans.len().saturating_sub(512);
        spans.drain(..over);
        spans
    }
}

/// What is left of a frame if the engine records nothing: what its statistics and the machine say. The real one, too, has
/// zeros where the schema has no word for "not known".
fn unrecorded(f: Frame) -> Frame {
    let never = || Rate { now: None, ewma10: None, mean60: None };
    let used = |r: &MemoryRow| r.used_bytes.filter(|_| !["kv", "checkpoints"].contains(&r.id.as_str()));
    let rows = f.memory.rows.into_iter().map(|r| MemoryRow { used_bytes: used(&r), ..r }).collect();
    let slots = vec![SlotUse { request: None, active: false, kv_bytes: 0 }; f.memory.slots.len()];
    Frame {
        load: Load { streams_per_step: None, ..f.load },
        decode: Decode {
            tokens_per_s: never(),
            tokens_per_step: None,
            busy_ratio: 0.0,
            acceptance: None,
            pays_above: None,
            by_source: BTreeMap::new(),
            ..f.decode
        },
        prefill: Prefill { tokens_per_s: never(), busy_ratio: 0.0, ..f.prefill },
        latency: Latency {
            itl_us: None,
            tpot_us: None,
            ttft_us: BTreeMap::new(),
            itl_columns: None,
            steps: vec![],
            pauses: None,
            by_streams: vec![],
            stability: vec![],
        },
        memory: Memory { rows, slots, ..f.memory },
        bandwidth: None,
        requests: vec![],
        ..f
    }
}

/// A request as others see it: while it waits, nobody knows what of it is in the cache.
fn seen(r: &Request) -> Request {
    let mut r = r.clone();
    if r.state == Phase::Queued {
        r.cache = None;
        r.cached_tokens = 0;
    }
    r
}

/// The quantiles of values with weights, sorted, in ms.
fn dist(v: &[(f64, f64)], window_s: u32) -> Dist {
    let all: f64 = v.iter().map(|(_, w)| w).sum();
    let at = |q: f64| {
        let mut sum = 0.0;
        let found = v.iter().find(|(_, w)| {
            sum += w;
            sum >= q * all - 1e-9
        });
        (found.unwrap_or(&v[v.len() - 1]).0 * 1_000.0) as u32
    };
    Dist { p50: at(0.5), p95: at(0.95), p99: at(0.99), max: (v[v.len() - 1].0 * 1_000.0) as u32, n: all.round() as u32, window_s }
}

/// Columns of one ms, at most 48 of them; the last one has all that is longer.
fn columns(v: &[(f64, f64)]) -> Columns {
    let from = v[0].0.floor();
    let n = ((v[v.len() - 1].0 - from).ceil() as usize + 1).clamp(1, 24);
    let mut out = vec![0.0; n];
    for &(ms, w) in v {
        // Around each value lie others.
        for (away, part) in [(-0.6, 0.2), (0.0, 0.6), (0.6, 0.2)] {
            out[((ms + away - from).max(0.0) as usize).min(n - 1)] += w * part;
        }
    }
    Columns { from_us: (from * 1_000.0) as u32, width_us: 1_000, n: out.into_iter().map(|n: f64| n.round() as u32).collect() }
}

struct Mock {
    world: Mutex<World>,
    frames: watch::Sender<Arc<str>>,
    events: broadcast::Sender<Event>,
    counters: Arc<Counters>,
    viewers: Arc<AtomicUsize>,
    /// The samples that the viewers have.
    sent: Mutex<BTreeMap<String, f64>>,
}

struct Guard(Arc<AtomicUsize>);

impl Drop for Guard {
    fn drop(&mut self) {
        println!("a page has gone, {} left", self.0.fetch_sub(1, Relaxed) - 1);
    }
}

fn text(v: &impl serde::Serialize) -> String {
    serde_json::to_string(v).expect("numbers and texts")
}

impl Mock {
    fn say(&self, name: &'static str, data: String) {
        let _ = self.events.send(Event { name, data: data.into() });
    }

    /// Four times a second.
    fn beat(&self, n: u64) {
        let mut w = self.world.lock().unwrap();
        // By the clock, so that a computer that slept does not leave a gap.
        let ms = (unix_ms() - w.now).clamp(1.0, 5_000.0);
        w.tick(ms);
        self.frames.send_replace(text(&w.frame()).into());
        for r in std::mem::take(&mut w.done) {
            self.say("done", text(&r));
        }
        if n % 8 == 0 {
            let all = w.series(&self.counters);
            let mut sent = self.sent.lock().unwrap();
            let changed: BTreeMap<&String, f64> = all.iter().filter(|(name, v)| sent.get(*name) != Some(v)).map(|(name, v)| (name, *v)).collect();
            self.say("series", text(&changed));
            *sent = all;
        }
        // In the play with a queue something comes and goes.
        if w.play == Play::C8 && !w.failed && n % 480 == 240 {
            let a = Anomaly {
                kind: "stream_stalled".into(),
                severity: Severity::Info,
                since_unix_ms: w.now as u64,
                ended_unix_ms: Some(w.now as u64 + 10_000),
                request: w.recent.front().map(|r| r.id),
                value: None,
                limit: None,
                text: "A client did not read its stream, so the stream was broken off.".into(),
            };
            self.say("anomaly", text(&a));
            w.anomalies.push(a);
            let over = w.anomalies.len().saturating_sub(64);
            w.anomalies.drain(1..1 + over);
        }
    }
}

impl Source for Mock {
    fn snapshot(&self) -> Arc<str> {
        text(&self.world.lock().unwrap().snapshot(&self.counters)).into()
    }

    fn subscribe(&self) -> Subscription {
        println!("a page looks, {} now", self.viewers.fetch_add(1, Relaxed) + 1);
        Subscription { frames: self.frames.subscribe(), events: self.events.subscribe(), guard: Box::new(Guard(self.viewers.clone())) }
    }

    fn history(&self, res: Resolution) -> Arc<str> {
        let w = self.world.lock().unwrap();
        match res {
            Resolution::Second => w.seconds.json(1, w.now),
            Resolution::Minute => w.minutes.json(60, w.started + w.minute_of(w.now) * MINUTE),
        }
        .into()
    }

    fn experts(&self, q: ExpertQuery) -> Option<Arc<str>> {
        self.world.lock().unwrap().experts(q).map(Arc::from)
    }

    fn debug(&self, what: DebugPage) -> Option<String> {
        let w = self.world.lock().unwrap();
        Some(match what {
            DebugPage::Requests => json!({"schema": SCHEMA, "open": w.frame().requests, "recent": w.recent}).to_string(),
            DebugPage::Request(id) => text(&w.request(id)?),
            DebugPage::Memory => text(&w.memory()),
            DebugPage::Config => json!({"mock": true, "api_key": null}).to_string(),
            DebugPage::Anomalies => text(&w.anomalies),
        })
    }

    fn ready(&self) -> Readiness {
        let f = self.world.lock().unwrap().frame();
        let ready = f.state != EngineState::Failed;
        Readiness { ready, reasons: if ready { vec![] } else { vec!["engine_failed".into()] }, queued: f.load.queued, active: f.load.active }
    }

    fn bundle(&self) -> Pin<Box<dyn Future<Output = io::Result<Vec<u8>>> + Send>> {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            // gzip of nothing.
            Ok(vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        })
    }
}

/// The finding that an engine has failed.
fn failure(at: f64) -> Anomaly {
    Anomaly {
        kind: "engine_failed".into(),
        severity: Severity::Critical,
        since_unix_ms: at as u64,
        ended_unix_ms: None,
        request: None,
        value: None,
        limit: None,
        text: "The engine has failed: it takes no more requests, and only a new process brings it back.".into(),
    }
}

fn unix_ms() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() * 1_000.0
}

async fn switch(State(mock): State<Arc<Mock>>, Path(name): Path<String>) -> (StatusCode, String) {
    if name == "fail" {
        let mut w = mock.world.lock().unwrap();
        w.fail();
        let a = failure(w.now);
        mock.say("anomaly", text(&a));
        w.anomalies.insert(0, a);
        return (StatusCode::OK, "the engine has failed\n".into());
    }
    let Some(play) = Play::named(&name) else {
        return (StatusCode::NOT_FOUND, format!("There is no {name}, but: {}\n", Play::ALL.map(|(name, _)| name).join(", ")));
    };
    let experts = mock.world.lock().unwrap().experts;
    let world = tokio::task::spawn_blocking(move || World::played(play, experts, unix_ms())).await.expect("plays to the end");
    mock.say("bye", r#"{"reason":"stopped"}"#.into());
    *mock.world.lock().unwrap() = world;
    println!("now playing {name}");
    (StatusCode::OK, format!("now playing {name}\n"))
}

#[tokio::main]
async fn main() {
    let (mut play, mut port, mut key, mut experts) = (Play::C8, 8099u16, None, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => port = args.next().and_then(|p| p.parse().ok()).expect("--port NUMBER"),
            "--key" => key = Some(args.next().expect("--key KEY")),
            "--experts" => experts = true,
            name => play = Play::named(name).unwrap_or_else(|| panic!("{name}? One of {}", Play::ALL.map(|(name, _)| name).join(", "))),
        }
    }
    let counters = Arc::<Counters>::default();
    let world = World::played(play, experts, unix_ms());
    let mock = Arc::new(Mock {
        frames: watch::channel(text(&world.frame()).into()).0,
        world: Mutex::new(world),
        events: broadcast::channel(256).0,
        counters: counters.clone(),
        viewers: Arc::default(),
        sent: Mutex::default(),
    });
    let app = Router::new()
        .route("/mock/{play}", get(switch))
        .merge(router_counted(mock.clone(), Access { key, ..Access::default() }, counters))
        .with_state(mock.clone());
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.expect("a free port");
    println!("http://127.0.0.1:{port}/dashboard");
    let beats = mock.clone();
    tokio::spawn(async move {
        let mut clock = tokio::time::interval(Duration::from_millis(250));
        clock.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut n = 0;
        loop {
            clock.tick().await;
            beats.beat(n);
            n += 1;
        }
    });
    let stop = async move {
        let _ = tokio::signal::ctrl_c().await;
        mock.say("bye", r#"{"reason":"stopped"}"#.into());
    };
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>()).with_graceful_shutdown(stop).await.expect("serves");
}

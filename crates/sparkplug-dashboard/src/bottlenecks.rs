//! `GET /v1/telemetry/bottlenecks`: what keeps the server from being faster.
//!
//! All other numbers say how fast it is. These say where the time goes:
//!
//! | Answer | Which time | Its parts |
//! |---|---|---|
//! | `throughput` | the last 10 s of the engine | [`Work`] |
//! | `first_token` | what requests waited for their first token in the last 5 min | [`Wait`] |
//! | `pauses` | what streams lost in long pauses between two tokens in the last 60 s | [`Cause`] |
//!
//! The engine runs one program at a time, and a request does one thing at a time. So the parts add up to all of the
//! time, and the largest one is the limit. No threshold is needed for that: if a part takes the share `s`, all work on
//! it makes the whole at most `1 / (1 - s)` times as fast, and work on any other part less.
//!
//! Nothing is measured here. It is worked out from a `Snapshot`, and where that does not know enough, the answer says
//! so instead of guessing.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Of the answer.
const SCHEMA: u32 = 1;
/// The time that the busy shares of a frame are over, in s. For a younger engine it is the time since its start.
const BUSY_S: f64 = 10.0;
/// The time that a frame's percentiles of the first token are over, in s.
const FIRST_TOKENS_S: f64 = 300.0;
/// The time that a frame's pauses are over, in s.
const PAUSES_S: f64 = 60.0;
/// Longer than any request has waited, in ms: three thousand years. Sums of such times and shares of them are numbers still.
const LONGEST_WAIT_MS: f64 = 1e14;
/// The most rows of prompts that one pass can have (`--max-prefill-rows`).
const PASS_ROWS: u64 = 8_192;
/// The most requests that can run at a time (`--max-concurrency`).
const MOST_AT_A_TIME: u32 = 16;
/// The most streams that share a step (`--step-batch`). Up to here more streams get more tokens in all: eight had three
/// times the rate of one, and sixteen, in two programs, a hundredth more than eight (CHANGELOG.md, 0.1.0).
const MOST_IN_A_STEP: u32 = 8;

const NOT_RECORDED: &str = "The server was started with --no-telemetry and does not record where the time goes.";

#[derive(Debug, PartialEq, Serialize)]
pub(crate) struct Bottlenecks {
    schema: u32,
    /// When the snapshot was made.
    unix_ms: u64,
    throughput: Finding<Work>,
    first_token: FirstToken,
    pauses: Pauses,
}

/// Where a time went.
#[derive(Debug, PartialEq, Serialize)]
struct Finding<K> {
    /// The largest part. Null if nobody can say, and then `text` says why.
    limit: Option<K>,
    text: String,
    /// What would make that part smaller, if the server can tell.
    advice: Option<String>,
    window_s: f64,
    /// All parts, in the order in which they are shown, or none.
    parts: Vec<Part<K>>,
}

/// A part and its share of the time, from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
struct Part<K> {
    id: K,
    share: f64,
}

/// What the time of the engine goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Work {
    /// Nothing: no request was there.
    Idle,
    /// Requests were there, but no program ran.
    Host,
    /// Passes over prompts.
    Prompts,
    /// Decode steps: the time that their reads need at the best rate this memory has shown.
    Memory,
    /// Decode steps: the rest of them.
    Compute,
    /// Decode steps, where nobody knows what they read.
    Steps,
}

/// What the time of a request until its first token goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Wait {
    /// It is not let in yet.
    Queue,
    /// What the cache has of its prompt is brought back.
    Restore,
    /// Passes over its own prompt.
    Prompt,
    /// The step that writes the token, and the turns of others before it.
    Others,
}

impl Wait {
    const ALL: [Wait; 4] = [Wait::Queue, Wait::Restore, Wait::Prompt, Wait::Others];
}

/// What the engine did while a stream stood still. The names are those of `sparkplug_stream_pauses_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Cause {
    /// It read the prompts of others.
    Prompt,
    /// It gave a request a slot, out of the slots or with nothing in it.
    Slot,
    RestoreRam,
    RestoreSsd,
    /// It captured a step program as a graph.
    Graph,
    /// A step took longer than usual.
    SlowStep,
    /// It ran the usual steps of streams in other programs.
    OtherSteps,
    /// The client had not read what was there.
    Client,
    /// Nobody knows, or this version has no name for it.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, PartialEq, Serialize)]
struct Pauses {
    #[serde(flatten)]
    finding: Finding<Cause>,
    /// How many long pauses there were: 0.1 s or more, at least half of it lost.
    pauses: u32,
    /// The time lost in them, over all streams, and its share of the time in which these wrote.
    lost_ms: f64,
    of_writing: Option<f64>,
}

#[derive(Debug, PartialEq, Serialize)]
struct FirstToken {
    #[serde(flatten)]
    finding: Finding<Wait>,
    /// Those whose time this is. One that is still in the queue counts with what it has waited so far.
    requests: usize,
    /// How many of them are still in the queue.
    waiting: usize,
    /// How many more were refused.
    refused: usize,
    /// What one of them waited on average.
    mean_ms: Option<f64>,
}

/// What holds the server back, by one of its snapshots.
pub(crate) fn find(snapshot: &str) -> serde_json::Result<Bottlenecks> {
    let s: Snapshot = serde_json::from_str(snapshot)?;
    Ok(Bottlenecks { schema: SCHEMA, unix_ms: s.frame.unix_ms, throughput: throughput(&s), first_token: first_token(&s), pauses: pauses(&s) })
}

fn throughput(s: &Snapshot) -> Finding<Work> {
    let f = &s.frame;
    let window_s = f.uptime_s.map_or(BUSY_S, |up| up.clamp(0.001, BUSY_S));
    let busy = match f.state.as_str() {
        "starting" => Err("The engine is still starting."),
        "stopped" => Err("The engine has stopped."),
        "failed" => Err("The engine has failed and writes nothing any more."),
        _ if !s.records() => Err(NOT_RECORDED),
        _ => f.decode.busy_ratio.zip(f.prefill.busy_ratio).ok_or("The server does not say how busy it is."),
    };
    let (decode, prefill) = match busy {
        Ok(busy) => busy,
        Err(why) => return Finding::unknown(window_s, why),
    };

    let steps = decode.clamp(0.0, 1.0);
    let passes = prefill.clamp(0.0, 1.0 - steps);
    let rest = 1.0 - steps - passes;
    let idle = rest.min(1.0 - s.occupied(1_000.0 * window_s));
    let under_way = (s.under_way_s() / window_s).min(rest - idle);
    let mut times = vec![(Work::Idle, idle), (Work::Host, rest - idle - under_way), (Work::Prompts, passes + under_way)];
    let reads = s.reads();
    match &reads {
        Some(r) => times.extend([(Work::Memory, steps * r.share()), (Work::Compute, steps * (1.0 - r.share()))]),
        None => times.push((Work::Steps, steps)),
    }

    let (parts, most) = divide(&times);
    let share = percent(most.share);
    let last = format!("the last {:.0} s", window_s.max(1.0));
    let stepped = format!("Steps took {} of {last}", percent(steps));
    let rate = reads.as_ref().map(Reads::text).unwrap_or_default();
    let (mut text, advice) = match most.id {
        Work::Idle if most.share > 0.995 => (format!("No request was there in {last}."), None),
        Work::Idle => (format!("For {share} of {last} no request was there."), None),
        Work::Host => {
            let doing = "the engine brought prefixes back, sampled on the CPU, or waited for clients that do not read their streams";
            (format!("For {share} of {last} requests were there, but no program ran: {doing}."), None)
        }
        Work::Prompts => (format!("Reading prompts took {share} of {last}, and no stream goes on during a pass."), s.more_cache()),
        Work::Memory => (format!("{stepped}, and most of a step is reading memory: {rate}."), s.more_streams()),
        Work::Compute => (format!("{stepped}, and less than half of a step is reading memory: {rate}. The rest is computing."), s.more_streams()),
        Work::Steps => (format!("{stepped}. What a step reads is not known, so neither is whether the memory holds it back."), s.more_streams()),
    };
    if let Some(why) = s.throttled().filter(|_| !matches!(most.id, Work::Idle | Work::Host)) {
        text += &format!(" The GPU runs slower than it can ({why}), and so does all of this.");
    }
    Finding { limit: Some(most.id), text, advice, window_s, parts }
}

fn first_token(s: &Snapshot) -> FirstToken {
    let since = s.now() - 1_000.0 * FIRST_TOKENS_S;
    let waits = s.requests().filter(|r| !r.refused()).filter_map(|r| Some((r, r.wait()?)));
    let waits: Vec<Waited> = waits.filter(|(r, w)| r.submitted() + w.iter().sum::<f64>() >= since).collect();
    let times = Wait::ALL.map(|id| (id, waits.iter().map(|(_, w)| w[id as usize]).sum::<f64>()));
    let mean_ms = (!waits.is_empty()).then(|| times.iter().map(|t| t.1).sum::<f64>() / waits.len() as f64);
    FirstToken {
        finding: match mean_ms {
            _ if !s.records() => Finding::unknown(FIRST_TOKENS_S, NOT_RECORDED),
            Some(mean_ms) if mean_ms > 0.0 => longest_wait(s, &waits, &times, mean_ms),
            _ => Finding::unknown(FIRST_TOKENS_S, "No request got its first token in the last 5 min."),
        },
        requests: waits.len(),
        waiting: waits.iter().filter(|(r, _)| r.ttft_ms.is_none() && r.state != "done").count(),
        refused: s.recent.iter().filter(|r| r.refused() && r.ended() >= since).count(),
        mean_ms,
    }
}

fn pauses(s: &Snapshot) -> Pauses {
    let nothing = |window_s, why| Pauses { finding: Finding::unknown(window_s, why), pauses: 0, lost_ms: 0.0, of_writing: None };
    let split = match &s.frame.latency.pauses {
        _ if !s.records() => return nothing(PAUSES_S, NOT_RECORDED),
        None => return nothing(PAUSES_S, "No stream wrote in the last 60 s."),
        Some(split) => split,
    };
    // One that is not a time, or less than none, is none.
    let times: Vec<(Cause, f64)> = split.lost_ms.iter().map(|(&c, &ms)| (c, ms.clamp(0.0, LONGEST_WAIT_MS))).collect();
    let lost_ms: f64 = times.iter().map(|t| t.1).sum();
    let of_writing = (split.written_ms > 0.0).then(|| (lost_ms / split.written_ms).min(1.0));
    let finding = match of_writing {
        Some(of) if lost_ms > 0.0 => longest_pause(s, split.n, of, &times),
        _ => Finding { parts: vec![], ..Finding::unknown(PAUSES_S, "No stream paused for 0.1 s or more in the last 60 s.") },
    };
    Pauses { finding, pauses: split.n, lost_ms, of_writing }
}

fn longest_pause(s: &Snapshot, n: u32, of_writing: f64, times: &[(Cause, f64)]) -> Finding<Cause> {
    let (parts, most) = divide(times);
    let (what, advice) = match most.id {
        Cause::Prompt => (
            "the engine read prompts of other requests",
            Some("With fewer --interleaved-prefill-rows each of these pauses is shorter, and there are more of them: a prompt then takes more passes."),
        ),
        Cause::Slot => ("the engine gave other requests a slot", None),
        Cause::RestoreRam => ("the engine brought prefixes back from RAM", None),
        Cause::RestoreSsd => (
            "the engine brought prefixes back from the SSD",
            on(s.series.ssd_cache).then_some("What is in RAM comes back sooner than what is on the SSD: a larger --ram-tier keeps more there."),
        ),
        Cause::Graph => ("the engine captured programs as graphs, which happens once for each shape of a step", None),
        Cause::SlowStep => ("their own steps took longer than usual", None),
        Cause::OtherSteps => ("the engine ran steps of other streams", None),
        Cause::Client => ("their clients did not read what was there", None),
        Cause::Unknown => ("no record says what the engine did", None),
    };
    let pauses = if n == 1 { "one long pause".into() } else { format!("{n} long pauses") };
    let text = format!("Streams lost {} of their writing time in {pauses}. For {} of that {what}.", percent(of_writing), percent(most.share));
    Finding { limit: Some(most.id), text, advice: advice.map(Into::into), window_s: PAUSES_S, parts }
}

/// A request and what it waited for, in ms, in the order of [`Wait::ALL`].
type Waited<'a> = (&'a Request, [f64; 4]);

fn longest_wait(s: &Snapshot, waits: &[Waited], times: &[(Wait, f64)], mean_ms: f64) -> Finding<Wait> {
    let (parts, most) = divide(times);
    let part_ms = most.share * mean_ms;
    let average = format!("On average, {} of the {} until the first token go to", time(part_ms), time(mean_ms));
    let (text, advice) = match most.id {
        Wait::Queue if s.crowded(waits) => {
            let taken = match s.places() {
                1 => "the only place was taken".into(),
                n => format!("all {n} places were taken"),
            };
            (format!("{average} the queue: {taken}."), s.more_places(MOST_AT_A_TIME, "Requests would begin sooner, and each would be written more slowly."))
        }
        // Nobody records what each of them waited for.
        Wait::Queue if on(s.series.kv_pool) && on(s.series.kv_waits) => (
            format!(
                "{average} the queue, although places were free: a request gets in when the pass or step under way has ended and the pool of KV memory has \
                 room for its prompt. {:.0} have waited for that room since the start.",
                s.series.kv_waits.unwrap_or(0.0)
            ),
            Some("A larger --kv-pool has room for more prompts at a time.".into()),
        ),
        Wait::Queue => (
            format!("{average} the queue, although places were free: a request gets in when the pass or step under way has ended."),
            Some("With fewer --max-prefill-rows a pass ends sooner, and prompts are read a little more slowly.".into()),
        ),
        Wait::Restore => (
            format!("{average} bringing back what the cache had of the prompt."),
            on(s.series.ssd_cache).then(|| "What is in RAM comes back sooner than what is on the SSD: a larger --ram-tier keeps more there.".into()),
        ),
        Wait::Prompt => {
            // One without a slot has not looked into the cache.
            let read = waits.iter().filter(|(r, _)| r.cache.is_some());
            let (prompt, cached) = read.fold((0, 0), |(p, c), (r, _)| (p + u64::from(r.prompt_tokens), c + u64::from(r.cached_tokens.min(r.prompt_tokens))));
            let computed = 1.0 - cached as f64 / prompt.max(1) as f64;
            let text = format!("{average} reading the prompt; {} of the prompt tokens had to be computed.", percent(computed));
            // If the cache had almost all of them, more of it changes nothing.
            (text, s.more_cache().filter(|_| computed > 0.1))
        }
        Wait::Others => {
            // A step or two are the least that it takes. If it took longer, others were read or written in between.
            let long = s.frame.latency.itl_us.as_ref().is_some_and(|gap| part_ms > 2.0 * f64::from(gap.p50) / 1_000.0);
            let advice = "With more --interleaved-prefill-rows a prompt needs fewer turns while others write, and they pause longer for each.";
            (format!("{average} the step that writes it and the turns of others before it."), long.then(|| advice.into()))
        }
    };
    Finding { limit: Some(most.id), text, advice, window_s: FIRST_TOKENS_S, parts }
}

/// Times as shares of all of them, which is more than nothing, and the largest of these. They are rounded to a millionth:
/// what is left of 1 after two shares is often not 0 but a trace of the arithmetic, and nobody should read that as time.
fn divide<K: Copy>(times: &[(K, f64)]) -> (Vec<Part<K>>, Part<K>) {
    let all: f64 = times.iter().map(|t| t.1).sum();
    let parts: Vec<Part<K>> = times.iter().map(|&(id, time)| Part { id, share: (1e6 * time / all).round() / 1e6 }).collect();
    let most = parts.iter().copied().reduce(|most, p| if p.share > most.share { p } else { most }).expect("a time has parts");
    (parts, most)
}

impl<K> Finding<K> {
    /// Nobody can say, and this is why.
    fn unknown(window_s: f64, why: &str) -> Finding<K> {
        Finding { limit: None, text: why.into(), advice: None, window_s, parts: vec![] }
    }
}

/// How fast steps read memory, in bytes per second.
struct Reads {
    rate: f64,
    /// The most this memory has shown, or else the most it is made for.
    best: f64,
    measured: bool,
    /// How many experts a step reads was not counted.
    about: bool,
}

impl Reads {
    /// The least share of a step that goes to them.
    fn share(&self) -> f64 {
        (self.rate / self.best).clamp(0.0, 1.0)
    }

    fn text(&self) -> String {
        let (rate, best) = (self.rate / 1e9, self.best / 1e9);
        let most = if self.measured { "the most that was measured is" } else { "the memory can do" };
        format!("{}{rate:.0} GB/s, where {most} {best:.0} GB/s", if self.about { "about " } else { "" })
    }
}

impl Request {
    fn submitted(&self) -> f64 {
        self.submitted_unix_ms as f64
    }

    /// Its end, or now.
    fn ended(&self) -> f64 {
        self.submitted() + self.age_ms as f64
    }

    fn refused(&self) -> bool {
        self.finish.as_deref() == Some("rejected")
    }

    /// Its time until the first token, in ms, in the order of [`Wait::ALL`]; `None` as long as nobody can tell. While its
    /// prompt is read, the pass of this moment is not on record, and would look like a turn of others. Before it has a slot
    /// nothing is done for it, so what it has waited for is known at any time, also if it gives up.
    fn wait(&self) -> Option<[f64; 4]> {
        let until = self.ttft_ms.or(self.cache.is_none().then_some(self.age_ms as f64))?;
        let others = until - self.queue_ms - self.restore_ms - self.prefill_ms;
        Some([self.queue_ms, self.restore_ms, self.prefill_ms, others].map(|ms| ms.clamp(0.0, LONGEST_WAIT_MS)))
    }
}

impl Snapshot {
    /// All requests that the snapshot has, those that are over included.
    fn requests(&self) -> impl Iterator<Item = &Request> {
        self.frame.requests.iter().chain(&self.recent)
    }

    fn records(&self) -> bool {
        self.series.telemetry != Some(0.0)
    }

    /// The time in ms, by the clock that the times of the requests are from. It has run since the engine started, and does
    /// not jump when somebody sets the clock of the machine.
    fn now(&self) -> f64 {
        match self.build.started_unix_ms.zip(self.frame.uptime_s) {
            Some((started, uptime_s)) => started as f64 + 1_000.0 * uptime_s,
            None => self.frame.unix_ms as f64,
        }
    }

    /// For which share of the last `window` ms a request was there, waiting or running.
    fn occupied(&self, window: f64) -> f64 {
        let now = self.now();
        let from = now - window;
        let stays = self.requests().map(|r| (r.submitted().max(from), r.ended().min(now)));
        let mut stays: Vec<(f64, f64)> = stays.filter(|(came, left)| came < left).collect();
        stays.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut occupied, mut until) = (0.0, from);
        for (came, left) in stays {
            occupied += (left - came.max(until)).max(0.0);
            until = until.max(left);
        }
        (occupied / window).min(1.0)
    }

    /// How long the pass of this moment can have run already, in s. It goes on record when it ends, and until then its time
    /// looks as if nothing ran: more than two of the ten seconds, for the longest passes.
    fn under_way_s(&self) -> f64 {
        let read = self.frame.requests.iter().filter(|r| r.state == "prefilling");
        let left: u64 = read.map(|r| u64::from(r.prompt_tokens.saturating_sub(r.prefilled_tokens))).sum();
        match self.frame.prefill.tokens_per_s.ewma10 {
            _ if left == 0 => 0.0,
            Some(rows_per_s) if rows_per_s > 0.0 => left.min(PASS_ROWS) as f64 / rows_per_s,
            // The first pass ever: nobody knows how long one takes.
            _ => f64::INFINITY,
        }
    }

    fn reads(&self) -> Option<Reads> {
        let b = self.frame.bandwidth.as_ref()?;
        let measured = self.engine.sustained_bytes_per_s;
        let best = measured.or(self.engine.peak_bytes_per_s).filter(|best| *best > 0.0)?;
        Some(Reads { rate: b.bytes_per_s, best, measured: measured.is_some(), about: b.basis == "estimated" })
    }

    /// Why the GPU is slower than it could be. Its software power limit does not count: many GPUs reach it under full load.
    fn throttled(&self) -> Option<String> {
        let why = self.frame.gpu.as_ref()?.throttle.as_ref()?;
        let why: Vec<&str> = why.iter().map(String::as_str).filter(|why| *why != "sw_power_cap").collect();
        (!why.is_empty()).then(|| why.join(", ").replace('_', " "))
    }

    /// How many requests can run at a time.
    fn places(&self) -> u32 {
        self.engine.max_concurrency.min(self.engine.slots).max(1)
    }

    /// Whether the time in the queue was a wait for a place, and not for the end of a pass, before which the engine lets nobody
    /// in. In the middle of a wait for a place, all of them are taken.
    fn crowded(&self, waits: &[Waited]) -> bool {
        // One that is still in the queue, or never left it, has run for no time.
        let taken = |at: f64| self.requests().filter(|r| r.submitted() + r.queue_ms <= at && at < r.ended()).count();
        let (mut full, mut all) = (0.0, 0.0);
        for (r, _) in waits {
            all += r.queue_ms;
            if taken(r.submitted() + r.queue_ms / 2.0) >= self.places() as usize {
                full += r.queue_ms;
            }
        }
        2.0 * full >= all
    }

    /// How more requests could run at a time, `most` at most, and what comes of it. `None` if as many can already.
    fn more_places(&self, most: u32, then: &str) -> Option<String> {
        let (e, m, places) = (&self.engine, &self.frame.memory, self.places());
        if places >= most {
            return None;
        }
        // The page reckons the same way: a twentieth of the memory stays free.
        let (total, free) = m.vram.as_ref().map_or((m.total_bytes, m.available_bytes), |v| (v.total_bytes, v.free_bytes));
        // Slots that share one pool of KV memory (--kv-pool) have none of their own.
        let pool = on(self.series.kv_pool);
        let kv = if pool { 0 } else { e.kv_bytes_per_slot };
        let more = free.saturating_sub(total / 20).checked_div(kv.saturating_add(e.ring_bytes_per_slot))?;
        let fit = u64::from(most).min(more.saturating_add(e.slots.into()));
        Some(if fit > places.into() {
            format!("The memory has room for {fit} requests at a time instead of {places} (--max-concurrency, --slots). {then}")
        } else if pool {
            "The memory has no room for another slot. A smaller --kv-pool leaves room for some.".into()
        } else {
            "The memory has no room for another slot. A smaller --max-context makes each of them smaller.".into()
        })
    }

    /// How steps could get more done.
    fn more_streams(&self) -> Option<String> {
        let streams = self.frame.load.streams_per_step?;
        let could = self.places().min(MOST_IN_A_STEP);
        if streams + 1.0 > could.into() {
            return self.more_places(MOST_IN_A_STEP, "A step reads the weights once for all of them.");
        }
        let why = "A step reads the weights once for all its streams, so more requests at a time get more tokens in all.";
        Some(format!("{why} It has {streams:.1} on average and could have {could}."))
    }

    /// What keeps more of the prompts that were read. `None` if all of that is switched on.
    fn more_cache(&self) -> Option<String> {
        // A model without recurrent state does not use the SSD.
        let (ram, ssd) = (!on(self.series.ram_tier), !on(self.series.ssd_cache) && self.engine.ring_bytes_per_slot > 0);
        let flags = match (ram, ssd) {
            (true, true) => "--ram-tier and --ssd-cache",
            (true, false) => "--ram-tier",
            (false, true) => "--ssd-cache",
            (false, false) => return None,
        };
        Some(format!("If prompts begin alike: with {flags} the server keeps more of what it has read, and does not read it again."))
    }
}

/// Whether a tier of the prefix cache is switched on, or something else that has a size: it has more than none.
fn on(budget: Option<f64>) -> bool {
    budget.is_some_and(|bytes| bytes > 0.0)
}

fn percent(share: f64) -> String {
    format!("{:.0} %", 100.0 * share)
}

/// Milliseconds as the page writes them: 41.0 ms, 1.41 s, 3.3 min.
fn time(ms: f64) -> String {
    let (v, unit) = if ms < 999.5 {
        (ms, "ms")
    } else if ms < 59_950.0 {
        (ms / 1_000.0, "s")
    } else {
        (ms / 60_000.0, "min")
    };
    let digits = match v {
        v if v >= 99.95 => 0,
        v if v >= 9.995 || unit == "min" => 1,
        _ => 2,
    };
    format!("{v:.digits$} {unit}")
}

/// Structs with those fields of the schema that count here. One that is missing is not known, or nothing. One of another
/// type is an error: whoever wrote it means something else by it.
macro_rules! read {
    ($($name:ident { $($(#[$attribute:meta])* $field:ident: $type:ty),* $(,)? })*) => {$(
        #[derive(Default, Deserialize)]
        #[serde(default)]
        struct $name { $($(#[$attribute])* $field: $type),* }
    )*};
}

read! {
    Snapshot { build: Build, engine: Engine, frame: Frame, recent: Vec<Request>, series: Series }
    Build { started_unix_ms: Option<u64> }
    Engine {
        slots: u32, max_concurrency: u32, kv_bytes_per_slot: u64, ring_bytes_per_slot: u64,
        peak_bytes_per_s: Option<f64>, sustained_bytes_per_s: Option<f64>,
    }
    Frame {
        unix_ms: u64, state: String, uptime_s: Option<f64>, load: Load, decode: Decode, prefill: Prefill, latency: Latency,
        memory: Memory, bandwidth: Option<Bandwidth>, gpu: Option<Gpu>, requests: Vec<Request>,
    }
    Load { streams_per_step: Option<f64> }
    Decode { busy_ratio: Option<f64> }
    Prefill { busy_ratio: Option<f64>, tokens_per_s: Rate }
    Rate { ewma10: Option<f64> }
    Latency { itl_us: Option<Gap>, pauses: Option<PauseSplit> }
    PauseSplit { n: u32, lost_ms: BTreeMap<Cause, f64>, written_ms: f64 }
    Gap { p50: u32 }
    Memory { total_bytes: u64, available_bytes: u64, vram: Option<Vram> }
    Vram { total_bytes: u64, free_bytes: u64 }
    Bandwidth { bytes_per_s: f64, basis: String }
    Gpu { throttle: Option<Vec<String>> }
    Request {
        state: String, submitted_unix_ms: u64, age_ms: u64, prompt_tokens: u32, cached_tokens: u32, prefilled_tokens: u32,
        cache: Option<String>, ttft_ms: Option<f64>, queue_ms: f64, restore_ms: f64, prefill_ms: f64, finish: Option<String>,
    }
    Series {
        #[serde(rename = "sparkplug_telemetry_enabled")] telemetry: Option<f64>,
        #[serde(rename = "sparkplug_ram_tier_budget_bytes")] ram_tier: Option<f64>,
        #[serde(rename = "sparkplug_ssd_prefix_cache_budget_bytes")] ssd_cache: Option<f64>,
        #[serde(rename = "sparkplug_kv_pool_pages")] kv_pool: Option<f64>,
        #[serde(rename = "sparkplug_kv_pool_waits_total")] kv_waits: Option<f64>,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;

    const NOW: u64 = 1_797_926_400_000;

    /// A server with eight places that has been up for an hour and has nothing to do. Its steps read at four fifths of the best
    /// rate, and it reads as many rows in a second as half a pass has.
    fn quiet() -> Value {
        json!({
            "build": {"started_unix_ms": NOW - 3_600_000},
            "engine": {
                "slots": 8, "max_concurrency": 8, "kv_bytes_per_slot": 780, "ring_bytes_per_slot": 220,
                "peak_bytes_per_s": 273e9, "sustained_bytes_per_s": 233e9,
            },
            "frame": {
                "unix_ms": NOW, "state": "busy", "uptime_s": 3_600.0, "load": {"streams_per_step": 8.0},
                "decode": {"busy_ratio": 0.0}, "prefill": {"busy_ratio": 0.0, "tokens_per_s": {"ewma10": 4_096.0}},
                "latency": {"itl_us": {"p50": 25_000}},
                "memory": {"total_bytes": 100_000, "available_bytes": 50_000, "vram": null},
                "bandwidth": {"bytes_per_s": 186.4e9, "basis": "counted"}, "gpu": {"throttle": null}, "requests": [],
            },
            "recent": [],
            "series": {"sparkplug_telemetry_enabled": 1.0, "sparkplug_ram_tier_budget_bytes": null, "sparkplug_ssd_prefix_cache_budget_bytes": null,
                "sparkplug_kv_pool_pages": 0.0, "sparkplug_kv_pool_waits_total": 0.0},
        })
    }

    /// The quiet server with some things changed, each at its place in the JSON.
    fn with(changes: &[(&str, Value)]) -> Bottlenecks {
        let mut v = quiet();
        for (at, value) in changes {
            *v.pointer_mut(at).unwrap_or_else(|| panic!("nothing is at {at}")) = value.clone();
        }
        find(&v.to_string()).unwrap()
    }

    /// `v` with some of its fields changed.
    fn but(mut v: Value, changes: &[(&str, Value)]) -> Value {
        changes.iter().for_each(|(name, value)| v[*name] = value.clone());
        v
    }

    /// A request that came `ago` ms before now, stayed for `age` ms, and had its first token after `ttft` ms: so long for the
    /// queue, the cache and its own passes, and the rest for others.
    fn request(ago: u64, age: u64, ttft: f64, [queue, restore, passes]: [f64; 3]) -> Value {
        json!({
            "state": "done", "submitted_unix_ms": NOW - ago, "age_ms": age, "prompt_tokens": 1_000, "cached_tokens": 200, "prefilled_tokens": 1_000,
            "cache": "continuation", "ttft_ms": ttft, "queue_ms": queue, "restore_ms": restore, "prefill_ms": passes, "finish": "stop",
        })
    }

    /// One that has been there for a minute and still writes.
    fn running() -> Value {
        but(request(60_000, 60_000, 50.0, [0.0, 0.0, 25.0]), &[("state", json!("decoding")), ("finish", Value::Null)])
    }

    /// One that has waited in the queue for `ago` ms and is still there.
    fn queued(ago: u64) -> Value {
        let nothing = [("state", json!("queued")), ("cache", Value::Null), ("ttft_ms", Value::Null), ("finish", Value::Null)];
        but(request(ago, ago, 0.0, [ago as f64, 0.0, 0.0]), &nothing)
    }

    fn shares<K: Copy>(f: &Finding<K>) -> Vec<f64> {
        f.parts.iter().map(|p| p.share).collect()
    }

    #[test]
    fn the_time_of_the_engine_is_divided_without_a_rest_and_its_largest_part_is_the_limit() {
        let ratios = [-0.2, 0.0, 0.1, 0.35, 0.5, 0.65, 0.9, 1.0, 1.3];
        let bandwidths = [Value::Null, json!({"bytes_per_s": 0.0}), json!({"bytes_per_s": 90e9}), json!({"bytes_per_s": 900e9})];
        let requests = [json!([]), json!([running()]), json!([but(running(), &[("state", json!("prefilling")), ("prefilled_tokens", json!(10))])])];
        for (decode, prefill) in ratios.into_iter().flat_map(|d| ratios.map(|p| (d, p))) {
            for (bandwidth, requests) in bandwidths.iter().flat_map(|b| requests.iter().map(move |r| (b, r))) {
                let at = [("/frame/decode/busy_ratio", json!(decode)), ("/frame/prefill/busy_ratio", json!(prefill))];
                let t = with(&[&at[..], &[("/frame/bandwidth", bandwidth.clone()), ("/frame/requests", requests.clone())]].concat()).throughput;
                let sum: f64 = t.parts.iter().map(|p| p.share).sum();
                assert!((sum - 1.0).abs() < 1e-5 && t.parts.iter().all(|p| (0.0..=1.0).contains(&p.share)), "{decode} {prefill} {t:?}");
                let limit = t.parts.iter().find(|p| Some(p.id) == t.limit).unwrap();
                assert!(t.parts.iter().all(|p| p.share <= limit.share), "{decode} {prefill} {t:?}");
            }
        }
    }

    #[test]
    fn each_part_of_the_engines_time_can_be_the_limit_and_is_put_into_words() {
        let here = json!([running()]);
        for (decode, prefill, bytes_per_s, requests, limit, parts, text) in [
            (0.0, 0.0, json!(186.4e9), json!([]), Work::Idle, vec![1.0, 0.0, 0.0, 0.0, 0.0], "No request was there in the last 10 s."),
            (0.2, 0.1, json!(186.4e9), json!([]), Work::Idle, vec![0.7, 0.0, 0.1, 0.16, 0.04], "For 70 % of the last 10 s no request was there."),
            (
                0.3,
                0.1,
                json!(186.4e9),
                here.clone(),
                Work::Host,
                vec![0.0, 0.6, 0.1, 0.24, 0.06],
                "For 60 % of the last 10 s requests were there, but no program ran: the engine brought prefixes back, sampled on the CPU, or waited for \
                 clients that do not read their streams.",
            ),
            (
                0.4,
                0.55,
                json!(186.4e9),
                here.clone(),
                Work::Prompts,
                vec![0.0, 0.05, 0.55, 0.32, 0.08],
                "Reading prompts took 55 % of the last 10 s, and no stream goes on during a pass.",
            ),
            (
                0.9,
                0.1,
                json!(186.4e9),
                here.clone(),
                Work::Memory,
                vec![0.0, 0.0, 0.1, 0.72, 0.18],
                "Steps took 90 % of the last 10 s, and most of a step is reading memory: 186 GB/s, where the most that was measured is 233 GB/s.",
            ),
            (
                0.9,
                0.1,
                json!(46.6e9),
                here,
                Work::Compute,
                vec![0.0, 0.0, 0.1, 0.18, 0.72],
                "Steps took 90 % of the last 10 s, and less than half of a step is reading memory: 47 GB/s, where the most that was measured is 233 GB/s. \
                 The rest is computing.",
            ),
        ] {
            let at = [("/frame/decode/busy_ratio", json!(decode)), ("/frame/prefill/busy_ratio", json!(prefill))];
            let t = with(&[&at[..], &[("/frame/bandwidth/bytes_per_s", bytes_per_s), ("/frame/requests", requests)]].concat()).throughput;
            assert_eq!((t.limit, shares(&t), t.text.as_str(), t.window_s), (Some(limit), parts, text, 10.0));
        }
    }

    /// Two streams that wrote for a minute lost 6 s of 120 in 20 long pauses, 4.5 s of it to prompts.
    #[test]
    fn the_long_pauses_of_the_streams_are_divided_by_what_the_engine_did() {
        let split = |lost: Value| json!({"itl_us": {"p50": 25_000}, "pauses": {"n": 20, "lost_ms": lost, "written_ms": 120_000.0, "window_s": 60}});
        let p = with(&[("/frame/latency", split(json!({"prompt": 4_500.0, "restore_ram": 900.0, "unknown": 600.0})))]).pauses;
        assert_eq!((p.pauses, p.lost_ms, p.of_writing, p.finding.limit), (20, 6_000.0, Some(0.05), Some(Cause::Prompt)));
        assert_eq!(p.finding.parts.iter().map(|p| p.id).collect::<Vec<_>>(), [Cause::Prompt, Cause::RestoreRam, Cause::Unknown]);
        assert_eq!(shares(&p.finding), [0.75, 0.15, 0.1]);
        assert_eq!(p.finding.text, "Streams lost 5 % of their writing time in 20 long pauses. For 75 % of that the engine read prompts of other requests.");
        assert!(p.finding.advice.unwrap().contains("--interleaved-prefill-rows"));
        for cause in ["prompt", "slot", "restore_ram", "restore_ssd", "graph", "slow_step", "other_steps", "client", "unknown"] {
            let p = with(&[("/frame/latency", split(json!({ cause: 100.0 })))]).pauses;
            assert_eq!(serde_json::to_value(p.finding.limit).unwrap(), cause);
        }
        // A cause that a later version has.
        let p = with(&[("/frame/latency", split(json!({"moon": 100.0})))]).pauses;
        assert_eq!(p.finding.limit, Some(Cause::Unknown));
        let none = with(&[("/frame/latency", split(json!({})))]).pauses;
        assert_eq!(
            (none.finding.limit, none.finding.text.as_str(), none.of_writing),
            (None, "No stream paused for 0.1 s or more in the last 60 s.", Some(0.0))
        );
        let quiet = with(&[]).pauses;
        assert_eq!((quiet.finding.text.as_str(), quiet.of_writing), ("No stream wrote in the last 60 s.", None));
        let off = with(&[("/series/sparkplug_telemetry_enabled", json!(0.0))]).pauses;
        assert_eq!(off.finding.text, NOT_RECORDED);
    }

    #[test]
    fn time_without_a_request_is_told_from_time_that_requests_had_to_wait() {
        for (stays, idle) in [
            (vec![], 1.0),
            // All the time; for a while; since before the ten seconds; until before them.
            (vec![(60_000, 60_000)], 0.0),
            (vec![(4_000, 3_000)], 0.7),
            (vec![(12_000, 3_000)], 0.9),
            (vec![(30_000, 20_000)], 1.0),
            // Two that overlap, one within the other, and one after the other in no order.
            (vec![(8_000, 4_000), (6_000, 4_000)], 0.4),
            (vec![(9_000, 6_000), (8_000, 1_000)], 0.4),
            (vec![(2_000, 1_000), (9_000, 2_000), (5_000, 1_000)], 0.6),
        ] {
            let requests: Vec<Value> = stays.iter().map(|&(ago, age)| request(ago, age, 10.0, [0.0; 3])).collect();
            let t = with(&[("/recent", json!(requests))]).throughput;
            assert_eq!(shares(&t)[..2], [idle, ((1.0 - idle) * 1e6f64).round() / 1e6], "{stays:?}");
        }
        // What the engine did is known better than who was there: 256 short requests are remembered, and no more.
        let t = with(&[("/frame/decode/busy_ratio", json!(0.8))]).throughput;
        assert_eq!(shares(&t), [0.2, 0.0, 0.0, 0.64, 0.16]);
    }

    #[test]
    fn a_pass_that_is_not_over_yet_counts_as_reading() {
        let reading = |left: u32| {
            json!([but(running(), &[("state", json!("prefilling")), ("prompt_tokens", json!(50_000)), ("prefilled_tokens", json!(50_000 - left))])])
        };
        for (left, rows_per_s, passes, prompts) in [
            (2_048, json!(4_096.0), 0.0, 0.05),
            // A pass has 8,192 rows at most, however long the prompt is.
            (40_000, json!(4_096.0), 0.0, 0.2),
            (40_000, json!(4_096.0), 0.7, 0.9),
            (40_000, json!(4_096.0), 0.95, 1.0),
            // Nothing is left to read, so something else takes the time.
            (0, json!(4_096.0), 0.3, 0.3),
            // The first pass since the start. Nobody knows how fast it is.
            (100, Value::Null, 0.0, 1.0),
            (100, json!(0.0), 0.0, 1.0),
        ] {
            let at = [("/frame/requests", reading(left)), ("/frame/prefill/tokens_per_s/ewma10", rows_per_s), ("/frame/prefill/busy_ratio", json!(passes))];
            assert_eq!(shares(&with(&at).throughput)[..3], [0.0, ((1.0 - prompts) * 1e6f64).round() / 1e6, prompts], "{left} {passes}");
        }
    }

    #[test]
    fn what_a_step_reads_is_held_against_the_best_that_is_known_of_the_memory() {
        let steps = ("/frame/decode/busy_ratio", json!(1.0));
        let (peak, measured) = ("/engine/peak_bytes_per_s", "/engine/sustained_bytes_per_s");
        let t = with(&[steps.clone(), ("/frame/bandwidth/basis", json!("estimated"))]).throughput;
        assert!(t.text.contains("memory: about 186 GB/s"), "{}", t.text);
        // A discrete GPU, which nobody has measured.
        let t = with(&[steps.clone(), (measured, Value::Null), (peak, json!(372.8e9))]).throughput;
        assert_eq!((t.limit, shares(&t)), (Some(Work::Memory), vec![0.0, 0.0, 0.0, 0.5, 0.5]));
        assert!(t.text.ends_with("186 GB/s, where the memory can do 373 GB/s."), "{}", t.text);
        // Faster than anybody has measured.
        let t = with(&[steps.clone(), ("/frame/bandwidth/bytes_per_s", json!(250e9))]).throughput;
        assert_eq!(shares(&t), [0.0, 0.0, 0.0, 1.0, 0.0]);
        // Without one of the two there is nothing to compare, and nobody claims to know.
        for unknown in [vec![("/frame/bandwidth", Value::Null)], vec![(measured, Value::Null), (peak, Value::Null)], vec![(measured, json!(0.0))]] {
            let t = with(&[std::slice::from_ref(&steps), &unknown[..]].concat()).throughput;
            assert_eq!((t.limit, t.parts.len(), shares(&t)[3]), (Some(Work::Steps), 4, 1.0), "{unknown:?}");
            assert_eq!(t.text, "Steps took 100 % of the last 10 s. What a step reads is not known, so neither is whether the memory holds it back.");
        }
    }

    #[test]
    fn what_cannot_be_known_is_said_and_not_guessed() {
        let off = ("/series/sparkplug_telemetry_enabled", json!(0.0));
        let recent = ("/recent", json!([request(5_000, 1_000, 500.0, [400.0, 0.0, 50.0])]));
        for (change, why) in [
            (off.clone(), NOT_RECORDED),
            (("/frame/state", json!("starting")), "The engine is still starting."),
            (("/frame/state", json!("stopped")), "The engine has stopped."),
            (("/frame/state", json!("failed")), "The engine has failed and writes nothing any more."),
            (("/frame/decode/busy_ratio", Value::Null), "The server does not say how busy it is."),
            (("/frame/prefill/busy_ratio", Value::Null), "The server does not say how busy it is."),
        ] {
            let t = with(&[change, recent.clone()]).throughput;
            assert_eq!((t.limit, t.text.as_str(), t.advice, t.parts), (None, why, None, vec![]));
        }
        // One that stops still does its work.
        assert_eq!(with(&[("/frame/state", json!("draining"))]).throughput.limit, Some(Work::Idle));
        // What requests have waited is as true after the engine's end as before.
        assert_eq!(with(&[("/frame/state", json!("failed")), recent]).first_token.finding.limit, Some(Wait::Queue));

        let first = with(&[off]).first_token;
        assert_eq!((first.finding.limit, first.finding.text.as_str(), first.mean_ms), (None, NOT_RECORDED, None));
        let nobody = with(&[]).first_token;
        assert_eq!((nobody.finding.limit, nobody.requests, nobody.mean_ms), (None, 0, None));
        assert_eq!(nobody.finding.text, "No request got its first token in the last 5 min.");
        // An empty snapshot says nothing at all.
        let empty = find("{}").unwrap();
        assert_eq!((empty.throughput.limit, empty.first_token.finding.limit), (None, None));
    }

    #[test]
    fn a_young_engine_is_judged_by_the_time_it_has_had() {
        let since = |up_ms: u64| [("/build/started_unix_ms", json!(NOW - up_ms)), ("/frame/uptime_s", json!(up_ms as f64 / 1_000.0))];
        let t = with(&[&since(4_000)[..], &[("/frame/requests", json!([queued(1_000)]))]].concat()).throughput;
        assert_eq!((t.window_s, shares(&t)[..2].to_vec(), t.text.as_str()), (4.0, vec![0.75, 0.25], "For 75 % of the last 4 s no request was there."));
        // Nothing is divided by the nothing that is there at first.
        let t = with(&since(0)).throughput;
        assert_eq!((t.limit, t.text.as_str()), (Some(Work::Idle), "No request was there in the last 1 s."));
    }

    #[test]
    fn a_gpu_that_is_slowed_down_is_named_where_it_matters() {
        let steps = ("/frame/decode/busy_ratio", json!(1.0));
        let text = |throttle: Value, steps: &[(&str, Value)]| with(&[&[("/frame/gpu/throttle", throttle)], steps].concat()).throughput.text;
        let slowed = text(json!(["sw_power_cap", "hw_thermal", "power_brake"]), std::slice::from_ref(&steps));
        assert!(slowed.ends_with(" The GPU runs slower than it can (hw thermal, power brake), and so does all of this."), "{slowed}");
        // Many GPUs reach their power limit whenever they work.
        for well in [Value::Null, json!([]), json!(["sw_power_cap"])] {
            assert!(!text(well.clone(), std::slice::from_ref(&steps)).contains("The GPU"), "{well}");
        }
        // A GPU without work has a low clock, and nobody waits for it.
        assert_eq!(text(json!(["low_clock"]), &[]), "No request was there in the last 10 s.");
    }

    #[test]
    fn more_streams_are_advised_only_as_far_as_they_get_more_done() {
        let advice = |streams: Value, places: u32, slots: u32, available: u64| {
            let engine = [("/engine/max_concurrency", json!(places)), ("/engine/slots", json!(slots)), ("/frame/memory/available_bytes", json!(available))];
            with(&[&engine[..], &[("/frame/decode/busy_ratio", json!(1.0)), ("/frame/load/streams_per_step", streams)]].concat()).throughput.advice
        };
        let share = "A step reads the weights once for all its streams, so more requests at a time get more tokens in all. ";
        assert_eq!(advice(json!(1.04), 8, 8, 50_000), Some(format!("{share}It has 1.0 on average and could have 8.")));
        assert_eq!(advice(json!(1.0), 2, 2, 50_000), Some(format!("{share}It has 1.0 on average and could have 2.")));
        // A step takes eight, and sixteen streams are two steps.
        assert_eq!(advice(json!(5.0), 16, 16, 50_000), Some(format!("{share}It has 5.0 on average and could have 8.")));
        for full in [7.5, 8.0, 16.0] {
            assert_eq!(advice(json!(full), 16, 16, 50_000), None, "{full}");
        }
        assert_eq!(advice(json!(8.0), 8, 8, 50_000), None);
        // All places are taken, and a step could have more. A slot takes 1,000 bytes here, and 5,000 stay free.
        let room = |n: u32| {
            Some(format!(
                "The memory has room for {n} requests at a time instead of 2 (--max-concurrency, --slots). A step reads the weights once for all of them."
            ))
        };
        assert_eq!(advice(json!(2.0), 2, 2, 50_000), room(8));
        assert_eq!(advice(json!(2.0), 2, 2, 8_999), room(5));
        // Slots that are there already need no more memory.
        assert_eq!(advice(json!(2.0), 2, 4, 5_000), room(4));
        let none = Some("The memory has no room for another slot. A smaller --max-context makes each of them smaller.".into());
        assert_eq!(advice(json!(2.0), 2, 2, 5_999), none);
        assert_eq!(advice(json!(2.0), 2, 2, 0), none);
        assert_eq!(advice(Value::Null, 2, 2, 50_000), None);
        // On a discrete GPU it is its own memory that counts.
        let vram = json!({"total_bytes": 20_000, "free_bytes": 4_000});
        let at =
            [("/engine/max_concurrency", json!(2)), ("/engine/slots", json!(2)), ("/frame/load/streams_per_step", json!(2.0)), ("/frame/memory/vram", vram)];
        assert_eq!(with(&[&at[..], &[("/frame/decode/busy_ratio", json!(1.0))]].concat()).throughput.advice, room(5));
    }

    /// `--kv-pool`: a further slot takes its recurrent state, 220 bytes here, and shares what KV memory there is.
    #[test]
    fn a_slot_of_a_shared_pool_needs_no_kv_of_its_own() {
        let advice = |pages: f64, available: u64| {
            let two = [("/engine/max_concurrency", json!(2)), ("/engine/slots", json!(2)), ("/frame/load/streams_per_step", json!(2.0))];
            let now = [
                ("/series/sparkplug_kv_pool_pages", json!(pages)),
                ("/frame/memory/available_bytes", json!(available)),
                ("/frame/decode/busy_ratio", json!(1.0)),
            ];
            with(&[&two[..], &now].concat()).throughput.advice.unwrap()
        };
        assert!(advice(0.0, 6_000).contains("room for 3 requests at a time instead of 2"), "{}", advice(0.0, 6_000));
        assert!(advice(512.0, 6_000).contains("room for 6 requests at a time instead of 2"), "{}", advice(512.0, 6_000));
        assert_eq!(advice(512.0, 5_219), "The memory has no room for another slot. A smaller --kv-pool leaves room for some.");
        assert_eq!(advice(0.0, 5_219), "The memory has no room for another slot. A smaller --max-context makes each of them smaller.");
    }

    #[test]
    fn a_queue_beside_free_places_may_be_one_for_the_shared_pool() {
        let waited = json!([request(15_000, 9_000, 2_060.0, [2_000.0, 0.0, 30.0])]);
        let first = |pages: f64, waits: f64| {
            let pool =
                [("/series/sparkplug_kv_pool_pages", json!(pages)), ("/series/sparkplug_kv_pool_waits_total", json!(waits)), ("/recent", waited.clone())];
            with(&pool).first_token.finding
        };
        let full = first(512.0, 7.0);
        assert!(full.limit == Some(Wait::Queue) && full.text.ends_with("room for its prompt. 7 have waited for that room since the start."), "{}", full.text);
        assert_eq!(full.advice.as_deref(), Some("A larger --kv-pool has room for more prompts at a time."));
        // No pool, or one that nobody has waited for.
        for other in [first(0.0, 0.0), first(512.0, 0.0)] {
            assert!(
                other.text.ends_with("when the pass or step under way has ended.") && other.advice.unwrap().contains("--max-prefill-rows"),
                "{}",
                other.text
            );
        }
    }

    #[test]
    fn a_larger_cache_is_advised_where_it_is_not_switched_on_and_could_help() {
        let (ram, ssd) = ("/series/sparkplug_ram_tier_budget_bytes", "/series/sparkplug_ssd_prefix_cache_budget_bytes");
        let read = ("/recent", json!([request(5_000, 2_000, 1_000.0, [0.0, 0.0, 900.0])]));
        let say = |flags: &str| Some(format!("If prompts begin alike: with {flags} the server keeps more of what it has read, and does not read it again."));
        for (changes, advice) in [
            (vec![], say("--ram-tier and --ssd-cache")),
            (vec![(ram, json!(8e9)), (ssd, json!(0.0))], say("--ssd-cache")),
            (vec![(ssd, json!(2e11))], say("--ram-tier")),
            (vec![(ram, json!(8e9)), (ssd, json!(2e11))], None),
            // A dense model has no state that the SSD would keep.
            (vec![("/engine/ring_bytes_per_slot", json!(0))], say("--ram-tier")),
            (vec![("/engine/ring_bytes_per_slot", json!(0)), (ram, json!(8e9))], None),
        ] {
            let found = with(&[&changes[..], &[read.clone(), ("/frame/prefill/busy_ratio", json!(1.0))]].concat());
            assert_eq!((found.throughput.limit, found.throughput.advice), (Some(Work::Prompts), advice.clone()), "{changes:?}");
            assert_eq!((found.first_token.finding.limit, found.first_token.finding.advice), (Some(Wait::Prompt), advice), "{changes:?}");
        }
        // The cache had nearly all of them.
        let cached = but(request(5_000, 2_000, 1_000.0, [0.0, 0.0, 900.0]), &[("cached_tokens", json!(950))]);
        let first = with(&[("/recent", json!([cached]))]).first_token.finding;
        assert!(first.advice.is_none() && first.text.ends_with("; 5 % of the prompt tokens had to be computed."), "{first:?}");
    }

    #[test]
    fn the_wait_for_the_first_token_is_divided_without_a_rest() {
        let requests = json!([request(9_000, 5_000, 1_000.0, [100.0, 50.0, 600.0]), request(5_000, 5_000, 3_000.0, [500.0, 0.0, 1_400.0])]);
        let first = with(&[("/recent", requests)]).first_token;
        assert_eq!((first.requests, first.waiting, first.refused, first.mean_ms), (2, 0, 0, Some(2_000.0)));
        assert_eq!((first.finding.limit, shares(&first.finding), first.finding.window_s), (Some(Wait::Prompt), vec![0.15, 0.0125, 0.5, 0.3375], 300.0));
        assert_eq!(
            first.finding.text,
            "On average, 1.00 s of the 2.00 s until the first token go to reading the prompt; 80 % of the prompt tokens had to be computed."
        );
        // Times that say more than there was are no negative turn of others.
        let first = with(&[("/recent", json!([request(9_000, 5_000, 100.0, [80.0, 0.0, 40.0])]))]).first_token;
        assert_eq!((shares(&first.finding), first.mean_ms), (vec![0.666667, 0.0, 0.333333, 0.0], Some(120.0)));
    }

    #[test]
    fn those_count_whose_wait_is_known() {
        let done = |ago, ttft| request(ago, 20_000, ttft, [0.0, 0.0, ttft]);
        let gave_up = but(queued(7_000), &[("state", json!("done")), ("finish", json!("cancelled")), ("submitted_unix_ms", json!(NOW - 20_000))]);
        let refused = but(queued(0), &[("state", json!("done")), ("finish", json!("rejected")), ("submitted_unix_ms", json!(NOW - 20_000))]);
        let old = |r: &Value| but(r.clone(), &[("submitted_unix_ms", json!(NOW - 400_000))]);
        // The pass that runs now is on no record yet: it would look like a turn of others.
        let being_read = but(running(), &[("state", json!("prefilling")), ("ttft_ms", Value::Null)]);
        let open = json!([being_read, queued(3_000), queued(1_000)]);
        // Of a first token it matters when it came, and not when its request did.
        let recent = json!([done(10_000, 500.0), done(300_400, 500.0), done(300_600, 500.0), gave_up, old(&gave_up), refused, refused, old(&refused)]);
        let first = with(&[("/frame/requests", open), ("/recent", recent)]).first_token;
        assert_eq!((first.requests, first.waiting, first.refused), (5, 2, 2));
        assert_eq!((shares(&first.finding), first.mean_ms), (vec![0.916667, 0.0, 0.083333, 0.0], Some(2_400.0)));
        // One that has come this very moment has not waited yet.
        let first = with(&[("/frame/requests", json!([queued(0)]))]).first_token;
        assert_eq!((first.finding.limit, first.requests, first.waiting, first.mean_ms), (None, 1, 1, Some(0.0)));
    }

    #[test]
    fn a_queue_is_long_because_all_places_are_taken_or_because_a_pass_runs() {
        let two = [("/engine/max_concurrency", json!(2)), ("/engine/slots", json!(3))];
        let first = |changes: &[(&str, Value)]| with(&[&two[..], changes].concat()).first_token.finding;
        let taken = first(&[("/frame/requests", json!([running(), running(), queued(4_000)]))]);
        assert_eq!(taken.limit, Some(Wait::Queue));
        assert_eq!(taken.text, "On average, 1.33 s of the 1.37 s until the first token go to the queue: all 2 places were taken.");
        let more =
            "The memory has room for 16 requests at a time instead of 2 (--max-concurrency, --slots). Requests would begin sooner, and each would be written more slowly.";
        assert_eq!(taken.advice.as_deref(), Some(more));
        // By now the two have gone, and those who had to wait for them are being answered.
        let before = json!([
            request(20_000, 10_000, 50.0, [0.0, 0.0, 25.0]),
            request(20_000, 10_000, 50.0, [0.0, 0.0, 25.0]),
            request(15_000, 9_000, 5_060.0, [5_000.0, 0.0, 30.0])
        ]);
        assert!(first(&[("/recent", before)]).text.ends_with("all 2 places were taken."));
        // Only one other was there: it was the end of a pass that this one waited for.
        let free = first(&[("/frame/requests", json!([running()])), ("/recent", json!([request(15_000, 9_000, 2_060.0, [2_000.0, 0.0, 30.0])]))]);
        assert!(free.limit == Some(Wait::Queue) && free.text.contains("although places were free"), "{}", free.text);
        assert!(free.advice.unwrap().contains("--max-prefill-rows"));
        let one = [("/engine/max_concurrency", json!(1)), ("/frame/requests", json!([running(), queued(4_000)]))];
        assert!(with(&one).first_token.finding.text.ends_with("the only place was taken."));
        // As many run as can.
        let all = [
            ("/engine/max_concurrency", json!(16)),
            ("/engine/slots", json!(16)),
            ("/frame/requests", json!([vec![running(); 16], vec![queued(60_000)]].concat())),
        ];
        let full = with(&all).first_token.finding;
        assert_eq!((full.advice, full.text.ends_with("all 16 places were taken.")), (None, true));
    }

    #[test]
    fn the_other_waits_come_with_what_can_be_done_about_them() {
        let first = |r: Value, changes: &[(&str, Value)]| with(&[&[("/recent", json!([r]))], changes].concat()).first_token.finding;
        let restored = || request(5_000, 2_000, 1_000.0, [0.0, 800.0, 100.0]);
        let back = first(restored(), &[]);
        assert_eq!((back.limit, back.advice), (Some(Wait::Restore), None));
        assert_eq!(back.text, "On average, 800 ms of the 1.00 s until the first token go to bringing back what the cache had of the prompt.");
        assert!(first(restored(), &[("/series/sparkplug_ssd_prefix_cache_budget_bytes", json!(2e11))]).advice.unwrap().contains("--ram-tier"));

        let turns = first(request(5_000, 2_000, 1_000.0, [0.0, 0.0, 200.0]), &[]);
        assert_eq!(turns.limit, Some(Wait::Others));
        assert_eq!(turns.text, "On average, 800 ms of the 1.00 s until the first token go to the step that writes it and the turns of others before it.");
        assert!(turns.advice.unwrap().contains("--interleaved-prefill-rows"));
        // It cannot be faster than the step that writes it, and that takes 25 ms here.
        let quick = || request(5_000, 2_000, 60.0, [0.0, 0.0, 14.0]);
        assert_eq!(first(quick(), &[]).advice, None);
        // Nobody has written for a minute, so nobody knows how long a step takes.
        assert_eq!(first(quick(), &[("/frame/latency/itl_us", Value::Null)]).advice, None);
    }

    #[test]
    fn a_clock_that_was_set_later_does_not_move_the_requests() {
        let requests = ("/frame/requests", json!([queued(5_000)]));
        for hours in [-3.0, 0.0, 3.0] {
            let unix_ms = (NOW as f64 + 3_600_000.0 * hours) as u64;
            let found = with(&[("/frame/unix_ms", json!(unix_ms)), requests.clone()]);
            assert_eq!((found.unix_ms, shares(&found.throughput)[0], found.first_token.requests), (unix_ms, 0.5, 1), "{hours}");
        }
        // A source that does not tell of its start.
        let found = with(&[("/build/started_unix_ms", Value::Null), requests]);
        assert_eq!((shares(&found.throughput)[0], found.first_token.requests), (0.5, 1));
    }

    #[test]
    fn times_are_written_as_the_page_writes_them() {
        for (ms, text) in [
            (0.1, "0.10 ms"),
            (9.994, "9.99 ms"),
            (9.996, "10.0 ms"),
            (41.04, "41.0 ms"),
            (99.96, "100 ms"),
            (999.4, "999 ms"),
            (999.6, "1.00 s"),
            (12_345.0, "12.3 s"),
            (59_940.0, "59.9 s"),
            (60_000.0, "1.0 min"),
            (7_260_000.0, "121 min"),
        ] {
            assert_eq!(time(ms), text);
        }
    }

    /// The node tests of the page do not run with these, so this one looks after both.
    #[test]
    fn the_page_has_a_name_for_every_part() {
        let page = include_str!("../assets/app.js");
        let work = [Work::Idle, Work::Host, Work::Prompts, Work::Memory, Work::Compute, Work::Steps].map(|id| json!(id));
        for id in work.into_iter().chain(Wait::ALL.map(|id| json!(id))) {
            let id = id.as_str().unwrap();
            assert!(page.contains(&format!(" {id}: ['")), "{id}");
        }
    }

    /// One of a list after the other in no order, but in the same one each time (SplitMix64).
    struct Pick(u64);

    impl Pick {
        fn from(&mut self, list: &[Value]) -> Value {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            list[((z ^ (z >> 31)) % list.len() as u64) as usize].clone()
        }
    }

    #[test]
    fn whatever_numbers_a_snapshot_has_the_answer_has_none_that_is_not_one() {
        let float = [0.0, -0.0, 5e-324, 0.3, 1.0, 4_000.0, 1e300, 1.7e308, -7.0, -1.7e308].map(|v| json!(v));
        let whole = [0, 1, 4_000, NOW - 4_000, NOW, u64::MAX].map(|v| json!(v));
        let short = [0, 1, 4_000, u32::MAX].map(|v| json!(v));
        let mut pick = Pick(0);
        let mut found_limits = 0;
        for round in 0..4_000 {
            let mut request = || {
                let mut r = json!({
                    "state": pick.from(&["queued", "prefilling", "decoding", "done"].map(|v| json!(v))),
                    "cache": pick.from(&[Value::Null, json!("miss")]), "finish": pick.from(&[Value::Null, json!("stop"), json!("rejected")]),
                });
                for (names, list) in [
                    (&["submitted_unix_ms", "age_ms"][..], &whole[..]),
                    (&["prompt_tokens", "cached_tokens", "prefilled_tokens"], &short),
                    (&["queue_ms", "restore_ms", "prefill_ms"], &float),
                    (&["ttft_ms"], &[&float[..], &[Value::Null]].concat()),
                ] {
                    names.iter().for_each(|name| r[*name] = pick.from(list));
                }
                r
            };
            let mut changes = vec![("/recent", json!([request(), request(), request()])), ("/frame/requests", json!([request(), request()]))];
            for (places, list) in [
                (
                    &[
                        "/build/started_unix_ms",
                        "/engine/kv_bytes_per_slot",
                        "/engine/ring_bytes_per_slot",
                        "/frame/unix_ms",
                        "/frame/memory/total_bytes",
                        "/frame/memory/available_bytes",
                    ][..],
                    &whole[..],
                ),
                (&["/engine/slots", "/engine/max_concurrency", "/frame/latency/itl_us/p50"], &short),
                (
                    &[
                        "/engine/peak_bytes_per_s",
                        "/engine/sustained_bytes_per_s",
                        "/frame/uptime_s",
                        "/frame/load/streams_per_step",
                        "/frame/decode/busy_ratio",
                        "/frame/prefill/busy_ratio",
                        "/frame/prefill/tokens_per_s/ewma10",
                        "/frame/bandwidth/bytes_per_s",
                    ],
                    &float,
                ),
            ] {
                changes.extend(places.iter().map(|at| (*at, pick.from(list))));
            }
            let Bottlenecks { throughput: t, first_token: f, .. } = with(&changes);
            assert!(t.window_s > 0.0 && t.window_s <= 10.0 && f.mean_ms.is_none_or(|ms| ms.is_finite() && ms >= 0.0), "{round}: {t:?} {f:?}");
            for (limit, shares, text) in [(t.limit.is_some(), shares(&t), &t.text), (f.finding.limit.is_some(), shares(&f.finding), &f.finding.text)] {
                let whole = shares.iter().all(|share| (0.0..=1.0).contains(share)) && (shares.iter().sum::<f64>() - 1.0).abs() < 1e-5;
                assert!(if limit { whole } else { shares.is_empty() }, "{round}: {shares:?} {changes:?}");
                assert!(!text.contains("NaN") && !text.contains("inf"), "{round}: {text}");
                found_limits += u32::from(limit);
            }
        }
        assert!(found_limits > 5_000, "most of them have something to say: {found_limits}");
    }

    #[test]
    fn a_snapshot_of_another_form_is_an_error() {
        for text in ["", "null", "7", r#"{"frame": 7}"#, r#"{"frame": {"decode": {"busy_ratio": "high"}}}"#, r#"{"recent": [{"queue_ms": null}]}"#] {
            assert!(find(text).is_err(), "{text}");
        }
        // New fields may come at any time.
        assert!(find(r#"{"schema": 1, "new": {"a": [1]}, "frame": {"decode": {"new": 1}}}"#).is_ok());
    }
}

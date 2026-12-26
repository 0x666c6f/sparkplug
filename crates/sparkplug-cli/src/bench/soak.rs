//! `bench --suite soak` (API_AND_CLI.md §4, gate G-S1): continuous mixed traffic for
//! `--duration` from closed-loop clients — short and long prompts, sampled requests, conversations
//! extended turn by turn, stops, cancellations, dropped handles, bursts past the queue — while a
//! ledger holds every answer against the invariants a server must keep under load:
//!
//! * the same request gives the same tokens, whatever ran beside it and whatever the prefix cache
//!   held (I8), and a shorter answer is a prefix of a longer one. What the cache held may decide between
//!   two tokens that are as good as equally likely ([`UNDECIDED`]), and nothing else;
//! * a stream is `Started`, tokens, one terminal event, nothing after; usage counts what was sent;
//! * a stop ends the answer at its first occurrence; a cancel ends it within a few tokens;
//! * a full queue refuses and nothing else does; nothing is lost: at rest, every submitted
//!   request is accounted for as completed, cancelled, failed or refused, no slot is leased;
//! * the engine never runs more requests than `--max-concurrency`, never holds more than those and
//!   its queue's capacity, waiting ones included, nor more checkpoints than its budget.
//!
//! The schedule is a fixed cycle per client, not a random draw, so the traffic of the last window
//! is the traffic of the first and their tok/s can be held against each other (G-S1: within 2 %).
//!
//! Memory is watched from two sides: what the process holds in anonymous memory, and what the
//! machine has left, the only place a leak in device memory shows ([`memory_clause`]).
//!
//! In-process the clients speak tokens to the engine. With `--url` they speak HTTP: streaming and
//! not, stop strings, a tool, disconnects mid-stream.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use sparkplug_core::engine::{Engine, Event, FinishReason, GenerateRequest, Generation, Health, TokenLogprobs, DEFAULT_INTERLEAVED_PREFILL_ROWS};
use sparkplug_core::error::Rejected;
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::{CachePolicy, RetentionLimits};

use super::http::{HttpError, SseEnd};
use super::k::{self, K};
use super::report::{Cmp, Criterion, Gate, Held, Section, Table, TargetInfo, Why};
use super::room::Room;
use super::target::{self, Remote};
use super::{off_default, Rng, DEFAULT_CHECKPOINT_BUDGET, DEFAULT_CONCURRENCY, WORDS};
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, USAGE};
use crate::model::PoolArgs;
use crate::wire::drafter::KPolicyArg;

/// G-S1 is a soak of this length at the default configuration.
const GATE_DURATION_S: u64 = 1800;
/// The gate's first and last five minutes are the first and the last window. A longer soak has more
/// windows of that length, a shorter one [`WINDOWS`] shorter ones.
const WINDOW_S: u64 = 300;
pub const WINDOWS: usize = (GATE_DURATION_S / WINDOW_S) as usize;
/// G-S1: tok/s of the last window within this of the first.
const DRIFT_LIMIT_PCT: f64 = 2.0;
/// What the process may gain in anonymous memory after its first request, beside state it had yet to
/// use: step graphs, the driver's buffers, what the clients keep of the answers.
const MEMORY_SLACK: u64 = 256 << 20;
/// And over the second half of the soak, when everything has been used once: a warm-up is over by
/// then, a leak is not.
const LATE_SLACK: u64 = 64 << 20;
/// How far the machine's available memory may move over the second half, beside what the process
/// gained, and still show that nothing leaks outside its anonymous memory.
const MACHINE_SLACK: u64 = 512 << 20;
/// A stream silent for this long is reported as hung.
const EVENT_DEADLINE: Duration = Duration::from_secs(120);
/// How long past the end the clients may take to finish what they started.
const WIND_DOWN: Duration = Duration::from_secs(60);
const LINES_KEPT: usize = 20;
/// Two tokens whose log-probabilities are at most this far apart are as good as equally likely. The row that a decode
/// step computed and the row that a prefill computes at the same position agree to the kernels' tolerance (I8), so a
/// prompt that finds the one or the other in the cache has slightly other probabilities. On the GB10 those of the three
/// likeliest tokens moved by 0.13 at most in 90 % of the cases and by 0.33 in 99 %. The answers that differed for it
/// parted at tokens 0.002 to 0.028 apart.
const UNDECIDED: f64 = 0.25;
/// How many tokens a server is asked for in the place of each it chose.
const INSTEAD: u8 = 20;

const TOPICS: usize = 6;
const SHORT_NEW: u32 = 24;
const LONG_NEW: u32 = 4;
const TURN_NEW: u32 = 12;
const TURNS: u32 = 3;
const BURST_NEW: u32 = 2;
/// A request that is cancelled asks for this many tokens and is cancelled after [`CANCEL_AFTER`].
const CANCEL_NEW: u32 = 200;
const CANCEL_AFTER: usize = 3;
/// Tokens that may still arrive after a cancel: the steps already under way.
const CANCEL_SLACK: usize = 8;
/// Which token of the short answer the stop scenario stops at.
const STOP_AT: usize = 8;
const QUEUE_CAPACITY: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Short,
    Long,
    Sampled,
    Turn,
    Stop,
    Cancel,
    Drop,
    Burst,
    Tools,
    Plain,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Short => "short",
            Kind::Long => "long",
            Kind::Sampled => "sampled",
            Kind::Turn => "turn",
            Kind::Stop => "stop",
            Kind::Cancel => "cancel",
            Kind::Drop => "drop",
            Kind::Burst => "burst",
            Kind::Tools => "tools",
            Kind::Plain => "plain",
        }
    }
}

/// One client's schedule in-process; client `c` starts `3 c` steps in.
const LOCAL_CYCLE: [Kind; 20] = [
    Kind::Short,
    Kind::Turn,
    Kind::Sampled,
    Kind::Short,
    Kind::Cancel,
    Kind::Long,
    Kind::Turn,
    Kind::Stop,
    Kind::Short,
    Kind::Drop,
    Kind::Sampled,
    Kind::Turn,
    Kind::Short,
    Kind::Stop,
    Kind::Cancel,
    Kind::Long,
    Kind::Short,
    Kind::Turn,
    Kind::Burst,
    Kind::Sampled,
];

/// One client's schedule over HTTP.
const REMOTE_CYCLE: [Kind; 16] = [
    Kind::Short,
    Kind::Turn,
    Kind::Sampled,
    Kind::Plain,
    Kind::Cancel,
    Kind::Long,
    Kind::Turn,
    Kind::Stop,
    Kind::Short,
    Kind::Tools,
    Kind::Sampled,
    Kind::Turn,
    Kind::Plain,
    Kind::Stop,
    Kind::Cancel,
    Kind::Short,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    Cancelled,
    Rejected,
    Failed,
}

/// One request as the windows see it. Times are seconds since the soak began.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Done {
    pub kind: Kind,
    pub outcome: Outcome,
    /// When its first token arrived (its end, if none did).
    pub t_first: f64,
    pub t_end: f64,
    pub tokens: u64,
}

#[derive(Default)]
struct Inner {
    done: Vec<Done>,
    /// The tokens of each request, and whether the prefix cache had a part of its prompt.
    references: HashMap<u64, (Vec<u32>, bool)>,
    /// What each request was answered over HTTP, once for every `max_tokens` it was asked with.
    answers: HashMap<u64, Vec<Answer>>,
    violations: u64,
    violation_lines: Vec<String>,
    errors: u64,
    error_lines: Vec<String>,
    modes: BTreeSet<&'static str>,
}

/// Everything the clients report: finished requests, errors, and the invariant checks.
pub struct Ledger {
    t0: Instant,
    inner: Mutex<Inner>,
    checks: AtomicU64,
    /// Answers held against an earlier one to the same request, and those of them that differ.
    compared: AtomicU64,
    differing: AtomicU64,
    /// Those that went another way at a token the model held as likely as the other one: no violation.
    undecided: AtomicU64,
    /// Turns of the stop scenario over HTTP that had no answer to cut a stop string from.
    no_stop: AtomicU64,
    /// Streams that came to their end without `usage`.
    uncounted: AtomicU64,
}

impl Ledger {
    pub fn new() -> Ledger {
        let [checks, compared, differing, undecided, no_stop, uncounted] = Default::default();
        Ledger { t0: Instant::now(), inner: Mutex::default(), checks, compared, differing, undecided, no_stop, uncounted }
    }

    pub fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    pub fn done(&self, kind: Kind, outcome: Outcome, t_first: Option<f64>, tokens: u64) {
        let t_end = self.now();
        self.inner.lock().unwrap().done.push(Done { kind, outcome, t_first: t_first.unwrap_or(t_end), t_end, tokens });
    }

    /// A request that failed, a transport that broke, a server that hung.
    pub fn error(&self, msg: String) {
        let mut i = self.inner.lock().unwrap();
        i.errors += 1;
        if i.error_lines.len() < LINES_KEPT {
            i.error_lines.push(msg);
        }
    }

    /// One invariant check; a failed one is a violation. Returns `ok`.
    pub fn check(&self, ok: bool, msg: impl FnOnce() -> String) -> bool {
        self.checks.fetch_add(1, Ordering::Relaxed);
        if !ok {
            let mut i = self.inner.lock().unwrap();
            i.violations += 1;
            if i.violation_lines.len() < LINES_KEPT {
                let line = msg();
                i.violation_lines.push(line);
            }
        }
        ok
    }

    /// Holds `out` against what the request `key` answered before: the two must agree on their
    /// common prefix (the same request gives the same tokens; a shorter answer is a prefix of a
    /// longer one). Keeps the longer as the reference and returns it.
    pub fn reference(&self, key: u64, what: &str, out: &[u32]) -> Vec<u32> {
        self.reference_or(key, what, (out, false), |_| None)
    }

    /// The same for an answer of which it is known whether the prefix cache had a part of the prompt. `alone` makes the
    /// first tokens once more without the cache, and says how likely each was: see [`UNDECIDED`].
    fn reference_or(&self, key: u64, what: &str, (out, cached): (&[u32], bool), alone: impl FnOnce(usize) -> Option<Vec<TokenLogprobs>>) -> Vec<u32> {
        let previous = {
            let mut i = self.inner.lock().unwrap();
            match i.references.get(&key) {
                Some(r) => Some(r.clone()),
                None => {
                    i.references.insert(key, (out.to_vec(), cached));
                    None
                }
            }
        };
        let Some((prev, prev_cached)) = previous else { return out.to_vec() };
        let common = prev.len().min(out.len());
        let agree = prev[..common] == out[..common];
        if !agree && (cached || prev_cached) && alone(common).is_some_and(|a| allowed(&a, &prev) && allowed(&a, out)) {
            self.undecided.fetch_add(1, Ordering::Relaxed);
            self.agreed(true, String::new);
            return prev;
        }
        self.agreed(agree, || {
            let at = prev.iter().zip(out).position(|(a, b)| a != b).unwrap_or(common);
            format!("{what}: the same request answered differently from position {at} ({:?} then, {:?} now)", prev.get(at), out.get(at))
        });
        if agree && out.len() > prev.len() {
            self.inner.lock().unwrap().references.insert(key, (out.to_vec(), cached));
            return out.to_vec();
        }
        prev
    }

    pub fn known(&self, key: u64) -> Option<Vec<u32>> {
        self.inner.lock().unwrap().references.get(&key).map(|r| r.0.clone())
    }

    /// One answer held against the earlier ones.
    fn agreed(&self, ok: bool, msg: impl FnOnce() -> String) -> bool {
        self.compared.fetch_add(1, Ordering::Relaxed);
        self.differing.fetch_add(u64::from(!ok), Ordering::Relaxed);
        self.check(ok, msg)
    }

    /// Holds `now` against every answer the request `key` got before, however many tokens each was asked for
    /// ([`Answer::departs`]), and keeps it as the one of its `max_tokens` if that has none yet. `alone` asks for up to so
    /// many tokens once more without the prefix cache: see [`UNDECIDED`].
    fn hold(&self, key: u64, what: &str, now: Answer, alone: impl FnOnce(u32) -> Option<Alone>) {
        let departs = {
            let mut i = self.inner.lock().unwrap();
            let earlier = i.answers.entry(key).or_default();
            let departs = earlier.iter().find_map(|then| then.departs(&now).map(|how| (then.clone(), now.clone(), how)));
            let first = earlier.is_empty();
            match earlier.iter_mut().find(|then| then.limit == now.limit) {
                _ if departs.is_some() => {}
                None => earlier.push(now),
                // Of those a client left, the one that got further.
                Some(then) if then.finish.is_none() && now.text.len() > then.text.len() => *then = now,
                Some(_) => {}
            }
            if first {
                return;
            }
            departs
        };
        let Some((then, now, how)) = departs else {
            self.agreed(true, String::new);
            return;
        };
        let undecided = (then.cached || now.cached) && alone(then.limit.min(now.limit)).is_some_and(|a| a.allows(&then) && a.allows(&now));
        self.undecided.fetch_add(u64::from(undecided), Ordering::Relaxed);
        self.agreed(undecided, || format!("{what}: the same request answered differently {how}"));
    }

    /// The answer to the request `key` for up to `limit` tokens, if there was one.
    fn answer(&self, key: u64, limit: u32) -> Option<Answer> {
        self.inner.lock().unwrap().answers.get(&key)?.iter().find(|a| a.limit == limit).cloned()
    }

    fn mode(&self, mode: &'static str) {
        self.inner.lock().unwrap().modes.insert(mode);
    }
}

/// FNV-1a over the words that identify a request.
fn key_of(parts: &[&[u32]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (i, part) in parts.iter().enumerate() {
        for w in part.iter().chain(&[0xffff_ffff, i as u32]) {
            for b in w.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

fn chars(s: &str) -> Vec<u32> {
    s.chars().map(|c| c as u32).collect()
}

/// The two parts of an answer over HTTP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Reasoning,
    Content,
}

/// What a server answered over HTTP, and how it came to its end. Every character is kept with the part it belongs to: an
/// answer that is cut within its reasoning says nothing about where the reasoning ends.
#[derive(Debug, Clone, Default, PartialEq)]
struct Answer {
    text: Vec<(Part, char)>,
    /// A stream shows in which order the parts came, an answer in one piece does not.
    in_order: bool,
    /// The `finish_reason`; `None` if the client left before.
    finish: Option<String>,
    /// The `max_tokens` of the request.
    limit: u32,
    /// Whether the prefix cache had a part of the prompt, or may have had: the client left before it was told.
    cached: bool,
}

impl Answer {
    fn part(&self, part: Part) -> impl Iterator<Item = char> + '_ {
        self.text.iter().filter(move |t| t.0 == part).map(|t| t.1)
    }

    fn content(&self) -> String {
        self.part(Part::Content).collect()
    }

    /// Whether the server ended it at `max_tokens`, and not where the model was done.
    fn at_its_limit(&self) -> bool {
        self.finish.as_deref() == Some("length")
    }

    /// Where `now` cannot be an answer to the same request as `self`, whose prompt, temperature and seed are the same and
    /// whose `max_tokens` may not be. Both show the one text the model has for it, each as far as it goes: with the same
    /// limit, or once the model was done, the two are equal to the end. Cut at a lower limit, or left by the client, one
    /// is the beginning of the other.
    fn departs(&self, now: &Answer) -> Option<String> {
        let (short, long) = if self.limit <= now.limit { (self, now) } else { (now, self) };
        let left = short.finish.is_none() || long.finish.is_none();
        let whole = !left && !(short.at_its_limit() && short.limit < long.limit);
        // Which of them may end where the other goes on. A model that was done has nothing to add.
        let open = |a: &Answer| !whole && (a.finish.is_none() || (a.at_its_limit() && (left || std::ptr::eq(a, short))));
        let (then, new) = (self.shown(!whole), now.shown(!whole));
        let (in_order, mut at) = (self.in_order && now.in_order, None);
        if in_order {
            at = parting(&then, &new, open(self), open(now)).map(|i| (i, then.get(i).or(new.get(i)).map_or(Part::Content, |t| t.0)));
            // As a place in its part.
            at = at.map(|(i, part)| (then.iter().take(i).filter(|t| t.0 == part).count(), part));
        } else {
            for part in [Part::Reasoning, Part::Content] {
                let of = |text: &[(Part, char)]| text.iter().filter(|t| t.0 == part).copied().collect::<Vec<_>>();
                at = at.or(parting(&of(&then), &of(&new), open(self), open(now)).map(|i| (i, part)));
            }
        }
        if let Some((i, part)) = at {
            let name = if part == Part::Reasoning { "reasoning" } else { "content" };
            let from = |a: &Answer| a.part(part).skip(i).take(24).collect::<String>();
            return Some(format!("from character {i} of the {name}: {:?} then, {:?} now (max_tokens {} and {})", from(self), from(now), self.limit, now.limit));
        }
        (whole && self.finish != now.finish).then(|| {
            let name = |a: &Answer| a.finish.clone().unwrap_or_default();
            format!("at its end: finish_reason {:?} then, {:?} now (max_tokens {} and {})", name(self), name(now), self.limit, now.limit)
        })
    }

    /// The text without what only the cut made: the bytes of a character whose last ones were not generated any more
    /// are a U+FFFD at the end, where a longer answer has the character.
    fn shown(&self, compared_with_longer: bool) -> Vec<(Part, char)> {
        let mut text = self.text.clone();
        if compared_with_longer && self.at_its_limit() && text.last().is_some_and(|t| t.1 == char::REPLACEMENT_CHARACTER) {
            text.pop();
        }
        text
    }
}

/// Whether `ids` goes another way than an answer without the prefix cache only at a token that was as likely.
fn allowed(alone: &[TokenLogprobs], ids: &[u32]) -> bool {
    let Some((a, id)) = alone.iter().zip(ids).find(|(a, id)| a.token != **id) else { return true };
    a.top.iter().find(|x| x.0 == *id).is_some_and(|x| f64::from(a.logprob - x.1) <= UNDECIDED)
}

/// A token's text and its log-probability.
type Likely = (String, f64);

/// What a server answers over HTTP without the prefix cache, with how likely the model held each token and others in
/// its place.
struct Alone {
    answer: Answer,
    tokens: Vec<(Likely, Vec<Likely>)>,
}

impl Alone {
    /// From a completion in one response, asked for up to `limit` tokens. `None` without the probabilities.
    fn of(v: &Value, limit: u32) -> Option<Alone> {
        let (choice, m) = (&v["choices"][0], &v["choices"][0]["message"]);
        let mut reply = Reply { finish: choice["finish_reason"].as_str().map(str::to_string), ..Reply::default() };
        reply.wrote(Part::Reasoning, reasoning_of(m));
        reply.wrote(Part::Content, m["content"].as_str().unwrap_or(""));
        let one = |t: &Value| Some((t["token"].as_str()?.to_string(), t["logprob"].as_f64()?));
        let tokens = choice["logprobs"]["content"].as_array()?.iter();
        let tokens = tokens.map(|t| Some((one(t)?, t["top_logprobs"].as_array()?.iter().filter_map(one).collect())));
        Some(Alone { answer: Answer { in_order: false, ..reply.answer(limit) }, tokens: tokens.collect::<Option<_>>()? })
    }

    /// Whether `other`, an answer to the same request, is this one, or goes another way at a token that was as likely.
    fn allows(&self, other: &Answer) -> bool {
        if self.answer.departs(other).is_none() {
            return true;
        }
        let text = |a: &Answer| a.part(Part::Reasoning).chain(a.part(Part::Content)).collect::<String>();
        let (mine, theirs) = (text(&self.answer), text(other));
        let (mut mine, mut theirs) = (mine.as_str(), theirs.as_str());
        // Whether a token before this one may have been a longer one: "It" goes on from "I" as well.
        let mut longer = false;
        for ((token, logprob), instead) in &self.tokens {
            // One that is no text is passed over, such as the mark that opens the reasoning.
            let Some(rest) = mine.strip_prefix(token.as_str()).filter(|_| !token.is_empty()) else { continue };
            let as_likely = |least: usize| instead.iter().any(|(t, p)| t.len() >= least && theirs.starts_with(t.as_str()) && logprob - p <= UNDECIDED);
            let Some(also) = theirs.strip_prefix(token.as_str()) else { return longer || as_likely(1) };
            longer |= as_likely(token.len() + 1);
            (mine, theirs) = (rest, also);
        }
        false
    }
}

/// The first place at which two texts are not the same, where each that is `open` may end before the other does.
fn parting<T: PartialEq>(a: &[T], b: &[T], a_open: bool, b_open: bool) -> Option<usize> {
    let common = a.len().min(b.len());
    let differs = a.iter().zip(b).position(|(x, y)| x != y);
    let ended = (a.len() < b.len() && !a_open) || (b.len() < a.len() && !b_open);
    differs.or(ended.then_some(common))
}

/// One of [`WINDOWS`] equal spans of the soak.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Window {
    pub start_s: f64,
    pub end_s: f64,
    pub requests: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub rejected: u64,
    pub failed: u64,
    pub tokens: f64,
}

impl Window {
    pub fn tok_s(&self) -> f64 {
        if self.end_s > self.start_s {
            self.tokens / (self.end_s - self.start_s)
        } else {
            0.0
        }
    }
}

/// A request is counted in the window it ended in; its tokens are spread over the time they were
/// emitted in, so a window's tok/s is what was produced in it, not what happened to end in it.
/// What ends after the last window is counted in none.
pub fn windows(done: &[Done], duration_s: f64, n: usize) -> Vec<Window> {
    let w = duration_s / n as f64;
    let mut out: Vec<Window> = (0..n).map(|i| Window { start_s: i as f64 * w, end_s: (i + 1) as f64 * w, ..Window::default() }).collect();
    for d in done {
        if let Some(win) = out.get_mut((d.t_end / w) as usize) {
            // A refused request is tried again, and counted by how that ends.
            win.requests += u64::from(d.outcome != Outcome::Rejected);
            match d.outcome {
                Outcome::Completed => win.completed += 1,
                Outcome::Cancelled => win.cancelled += 1,
                Outcome::Rejected => win.rejected += 1,
                Outcome::Failed => win.failed += 1,
            }
        }
        if d.tokens == 0 {
            continue;
        }
        let (a, b) = (d.t_first.min(d.t_end), d.t_end);
        if b <= a {
            if let Some(win) = out.get_mut((a / w) as usize) {
                win.tokens += d.tokens as f64;
            }
            continue;
        }
        for win in &mut out {
            let overlap = (b.min(win.end_s) - a.max(win.start_s)).max(0.0);
            win.tokens += d.tokens as f64 * overlap / (b - a);
        }
    }
    out
}

/// The change of tok/s from the first window to the last, in percent.
pub fn drift_pct(w: &[Window]) -> Option<f64> {
    let (first, last) = (w.first()?.tok_s(), w.last()?.tok_s());
    (w.len() >= 2 && first > 0.0).then(|| (last - first) / first * 100.0)
}

/// What a sampler saw at one moment.
#[derive(Debug, Clone, Copy, Default)]
struct Sample {
    t: f64,
    /// Anonymous resident memory of the measured process, when it can be read.
    rss_anon: Option<u64>,
    kv_used: u64,
    checkpoint_bytes: u64,
    mem_available: Option<u64>,
    steps: u64,
    step_time_s: f64,
}

/// `RssAnon` of this process.
fn rss_anon() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status.lines().find_map(|l| l.strip_prefix("RssAnon:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kb * 1024)
}

/// `n` words that only the seed decides.
pub fn words_text(seed: u64, n: usize) -> String {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| WORDS[rng.below(WORDS.len() as u64) as usize]).collect::<Vec<_>>().join(" ")
}

// ---------------------------------------------------------------------------------------------
// In-process: tokens to the engine.

struct Local<'a> {
    engine: &'a Engine,
    ledger: &'a Ledger,
    stop: &'a AtomicBool,
    hard_stop: Instant,
    short: Vec<Vec<TokenId>>,
    long: Vec<Vec<TokenId>>,
    follow: Vec<Vec<TokenId>>,
    max_context: usize,
    max_concurrency: u32,
}

/// One request to the engine: greedy unless a temperature is set.
#[derive(Clone, Copy)]
struct Ask<'a> {
    prompt: &'a [TokenId],
    max_new: u32,
    temperature: f32,
    seed: u64,
    stops: &'a [TokenId],
}

impl<'a> Ask<'a> {
    fn greedy(prompt: &'a [TokenId], max_new: u32) -> Ask<'a> {
        Ask { prompt, max_new, temperature: 0.0, seed: 0, stops: &[] }
    }

    /// What identifies the answer: the prompt and how it is sampled.
    fn key(&self) -> u64 {
        key_of(&[self.prompt, &[self.temperature.to_bits(), self.seed as u32]])
    }
}

/// What one stream delivered.
#[derive(Default)]
struct Got {
    ids: Vec<u32>,
    /// Of a request that asked for them.
    logprobs: Vec<TokenLogprobs>,
    prompt_tokens: u32,
    cached: u32,
    finish: Option<FinishReason>,
    usage: Option<sparkplug_core::engine::Usage>,
    t_first: Option<f64>,
    /// Tokens the engine sent after the cancel. Those that waited for the client at that moment do not
    /// count: a client that got no CPU for a while finds many, however soon the engine stops.
    after_cancel: usize,
    hung: bool,
    failed: Option<String>,
}

/// A conversation one client extends turn by turn.
#[derive(Default)]
struct Conversation {
    prompt: Vec<TokenId>,
    turns: u32,
    topic: usize,
}

impl Local<'_> {
    fn request(&self, ask: &Ask) -> GenerateRequest {
        GenerateRequest {
            ignore_eos: true,
            sampling: target::sampling(ask.temperature, ask.seed),
            stop_token_ids: ask.stops.iter().copied().collect(),
            ..GenerateRequest::greedy(ask.prompt.to_vec(), ask.max_new)
        }
    }

    /// A full queue is backpressure — the burst scenario fills it on purpose — so the client waits
    /// and tries again; any other refusal is an error.
    fn submit(&self, kind: Kind, req: &GenerateRequest) -> Option<Generation> {
        let mut refused = false;
        loop {
            match self.engine.submit(req.clone()) {
                Ok(g) => return Some(g),
                Err(Rejected::QueueFull) => {
                    // Counted once per request, however long it waits.
                    if !std::mem::replace(&mut refused, true) {
                        self.ledger.done(kind, Outcome::Rejected, None, 0);
                    }
                    if Instant::now() > self.hard_stop {
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    self.ledger.error(format!("{}: the engine refused a valid request: {e}", kind.name()));
                    return None;
                }
            }
        }
    }

    /// Reads a stream to its end, checking its shape. `cancel_after`: cancel once that many tokens
    /// arrived and keep reading. `leave_after`: stop reading there, as a client that went away.
    fn collect(&self, rt: &tokio::runtime::Runtime, kind: Kind, g: &mut Generation, cancel_after: Option<usize>, leave_after: Option<usize>) -> Got {
        let (l, name) = (self.ledger, kind.name());
        let (mut started, mut terminal) = (0u32, false);
        // Once cancelled: the events that waited then and have not been read yet.
        let mut waiting = None::<usize>;
        let mut got = Got::default();
        loop {
            let ev = match rt.block_on(async { tokio::time::timeout(EVENT_DEADLINE, g.events.recv()).await }) {
                Ok(Some(ev)) => ev,
                Ok(None) => break,
                Err(_) => {
                    l.error(format!("{name}: no event for {} s — the engine hung or lost the request", EVENT_DEADLINE.as_secs()));
                    got.hung = true;
                    return got;
                }
            };
            l.check(!terminal, || format!("{name}: an event after the terminal one"));
            match ev {
                Event::Started { prompt_tokens, cached_tokens, .. } => {
                    started += 1;
                    l.check(started == 1 && got.ids.is_empty(), || format!("{name}: Started twice, or after tokens"));
                    (got.prompt_tokens, got.cached) = (prompt_tokens, cached_tokens);
                }
                Event::Tokens { ids, logprobs, .. } => {
                    l.check(started == 1, || format!("{name}: tokens before Started"));
                    l.check(!ids.is_empty(), || format!("{name}: a Tokens event without tokens"));
                    got.t_first.get_or_insert_with(|| l.now());
                    got.ids.extend(ids.iter().copied());
                    got.logprobs.extend(logprobs.into_iter().flatten());
                    match &mut waiting {
                        None if cancel_after.is_some_and(|n| got.ids.len() >= n) => {
                            g.cancel();
                            waiting = Some(g.events.len());
                        }
                        None => {}
                        Some(0) => got.after_cancel += ids.len(),
                        Some(n) => *n -= 1,
                    }
                    if leave_after.is_some_and(|n| got.ids.len() >= n) {
                        return got;
                    }
                }
                Event::Finished { reason, usage, timings } => {
                    terminal = true;
                    (got.finish, got.usage) = (Some(reason), Some(usage));
                    l.mode(timings.mode.name());
                }
                Event::Failed(e) => {
                    terminal = true;
                    got.failed = Some(e.to_string());
                }
            }
        }
        l.check(terminal, || format!("{name}: the stream closed without a terminal event"));
        got
    }

    /// Whether the stream ended as a stream should; a failure or a hang is an error and is recorded.
    fn sound(&self, kind: Kind, got: &Got) -> bool {
        if let Some(e) = &got.failed {
            self.ledger.error(format!("{}: the generation failed: {e}", kind.name()));
        }
        if got.failed.is_some() || got.hung {
            self.ledger.done(kind, Outcome::Failed, got.t_first, got.ids.len() as u64);
            return false;
        }
        true
    }

    fn check_usage(&self, kind: Kind, got: &Got, prompt_len: usize) {
        let (l, name) = (self.ledger, kind.name());
        let Some(u) = got.usage else { return };
        l.check(u.completion_tokens as usize == got.ids.len(), || {
            format!("{name}: usage counts {} completion tokens, {} were sent", u.completion_tokens, got.ids.len())
        });
        l.check(u.prompt_tokens as usize == prompt_len && got.prompt_tokens as usize == prompt_len, || {
            format!("{name}: a prompt of {prompt_len} tokens reported as {} (Started) and {} (usage)", got.prompt_tokens, u.prompt_tokens)
        });
        l.check(u.cached_tokens == got.cached && (got.cached as usize) < prompt_len, || {
            format!("{name}: {} cached tokens at Started, {} in usage, of a prompt of {prompt_len}", got.cached, u.cached_tokens)
        });
    }

    /// The first `n` tokens of a greedy answer once more, without the prefix cache.
    fn alone(&self, rt: &tokio::runtime::Runtime, kind: Kind, ask: &Ask, n: usize) -> Option<Vec<TokenLogprobs>> {
        if ask.temperature > 0.0 {
            return None;
        }
        let again = self.request(&Ask::greedy(ask.prompt, n as u32));
        let mut g = self.submit(kind, &GenerateRequest { cache: CachePolicy::Bypass, logprobs: Some(INSTEAD), ..again })?;
        let got = self.collect(rt, kind, &mut g, None, None);
        self.sound(kind, &got).then_some(got.logprobs)
    }

    /// One request run to its end and held against every earlier answer to it.
    fn fixed(&self, rt: &tokio::runtime::Runtime, kind: Kind, ask: Ask) -> Option<Got> {
        let mut g = self.submit(kind, &self.request(&ask))?;
        let got = self.collect(rt, kind, &mut g, None, None);
        drop(g);
        if !self.sound(kind, &got) {
            return None;
        }
        self.check_usage(kind, &got, ask.prompt.len());
        if ask.stops.is_empty() {
            self.ledger.check(got.finish == Some(FinishReason::Length) && got.ids.len() == ask.max_new as usize, || {
                format!("{}: asked for {} tokens with ignore_eos, got {} and {:?}", kind.name(), ask.max_new, got.ids.len(), got.finish)
            });
        }
        self.ledger.reference_or(ask.key(), kind.name(), (&got.ids, got.cached > 0), |n| self.alone(rt, kind, &ask, n));
        self.ledger.done(kind, Outcome::Completed, got.t_first, got.ids.len() as u64);
        Some(got)
    }

    fn turn(&self, rt: &tokio::runtime::Runtime, topic: usize, conv: &mut Conversation) {
        if conv.turns == 0 || conv.turns >= TURNS || conv.prompt.len() + 128 > self.max_context / 2 {
            *conv = Conversation { prompt: self.short[topic].clone(), turns: 0, topic };
        }
        match self.fixed(rt, Kind::Turn, Ask::greedy(&conv.prompt, TURN_NEW)) {
            // The next turn is this prompt, its answer, and more: what the prefix cache is for.
            Some(got) => {
                conv.prompt.extend(&got.ids);
                conv.prompt.extend(&self.follow[(conv.topic + conv.turns as usize) % self.follow.len()]);
                conv.turns += 1;
            }
            None => conv.turns = 0,
        }
    }

    fn stop_token(&self, rt: &tokio::runtime::Runtime, topic: usize) {
        let prompt = &self.short[topic];
        let known = || self.ledger.known(Ask::greedy(prompt, 0).key()).filter(|r| r.len() > STOP_AT);
        if known().is_none() {
            // The answer to stop inside is not known yet: learn it first.
            self.fixed(rt, Kind::Short, Ask::greedy(prompt, SHORT_NEW));
        }
        let Some(reference) = known() else { return };
        let stop = reference[STOP_AT];
        let first = reference.iter().position(|&t| t == stop).unwrap_or(STOP_AT);
        let Some(got) = self.fixed(rt, Kind::Stop, Ask { stops: &[stop], ..Ask::greedy(prompt, SHORT_NEW) }) else { return };
        self.ledger.check(got.finish == Some(FinishReason::Stop) && got.ids == reference[..=first], || {
            format!("stop: the answer must end with the first stop token, at {} tokens; it has {} and finished {:?}", first + 1, got.ids.len(), got.finish)
        });
    }

    fn cancel(&self, rt: &tokio::runtime::Runtime, topic: usize) {
        let prompt = &self.short[topic];
        let Some(mut g) = self.submit(Kind::Cancel, &self.request(&Ask::greedy(prompt, CANCEL_NEW))) else { return };
        let got = self.collect(rt, Kind::Cancel, &mut g, Some(CANCEL_AFTER), None);
        drop(g);
        if !self.sound(Kind::Cancel, &got) {
            return;
        }
        let l = self.ledger;
        l.check(got.finish == Some(FinishReason::Cancelled), || {
            format!("cancel: cancelled after {CANCEL_AFTER} of {CANCEL_NEW} tokens, finished {:?}", got.finish)
        });
        l.check(got.after_cancel <= CANCEL_SLACK, || format!("cancel: {} tokens arrived after the cancel", got.after_cancel));
        self.check_usage(Kind::Cancel, &got, prompt.len());
        l.reference(Ask::greedy(prompt, 0).key(), "cancel", &got.ids);
        l.done(Kind::Cancel, Outcome::Cancelled, got.t_first, got.ids.len() as u64);
    }

    /// The client goes away mid-stream: the handle is dropped, as the HTTP layer drops it on a
    /// disconnect. What the engine made of it shows in the accounting at rest.
    fn drop_handle(&self, rt: &tokio::runtime::Runtime, topic: usize) {
        let prompt = &self.short[topic];
        let Some(mut g) = self.submit(Kind::Drop, &self.request(&Ask::greedy(prompt, CANCEL_NEW))) else { return };
        let got = self.collect(rt, Kind::Drop, &mut g, None, Some(2));
        drop(g);
        if got.hung || got.failed.is_some() {
            self.sound(Kind::Drop, &got);
            return;
        }
        self.ledger.done(Kind::Drop, Outcome::Cancelled, got.t_first, got.ids.len() as u64);
    }

    /// More requests at once than the engine admits and queues: each is accepted or refused with
    /// `QueueFull`, and every accepted one runs to its end.
    fn burst(&self, rt: &tokio::runtime::Runtime, topic: usize) {
        let prompt = &self.short[topic];
        let req = self.request(&Ask::greedy(prompt, BURST_NEW));
        let mut accepted = vec![];
        for _ in 0..QUEUE_CAPACITY + self.max_concurrency as usize + 4 {
            match self.engine.submit(req.clone()) {
                Ok(g) => accepted.push(g),
                Err(Rejected::QueueFull) => self.ledger.done(Kind::Burst, Outcome::Rejected, None, 0),
                Err(e) => self.ledger.error(format!("burst: the engine refused a valid request: {e}")),
            }
        }
        for mut g in accepted {
            let got = self.collect(rt, Kind::Burst, &mut g, None, None);
            drop(g);
            if !self.sound(Kind::Burst, &got) {
                continue;
            }
            self.ledger.check(got.finish == Some(FinishReason::Length) && got.ids.len() == BURST_NEW as usize, || {
                format!("burst: asked for {BURST_NEW} tokens, got {} and {:?}", got.ids.len(), got.finish)
            });
            self.ledger.reference(Ask::greedy(prompt, 0).key(), "burst", &got.ids);
            self.ledger.done(Kind::Burst, Outcome::Completed, got.t_first, got.ids.len() as u64);
        }
    }

    fn client(&self, client: usize) {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_time().build() else {
            self.ledger.error("a client could not start its timer".into());
            return;
        };
        let mut conv = Conversation::default();
        let mut i = client * 3;
        while !self.stop.load(Ordering::Relaxed) {
            let topic = (client + i) % TOPICS;
            match LOCAL_CYCLE[i % LOCAL_CYCLE.len()] {
                Kind::Short => drop(self.fixed(&rt, Kind::Short, Ask::greedy(&self.short[topic], SHORT_NEW))),
                Kind::Long => drop(self.fixed(&rt, Kind::Long, Ask::greedy(&self.long[topic % self.long.len()], LONG_NEW))),
                Kind::Sampled => {
                    drop(self.fixed(&rt, Kind::Sampled, Ask { temperature: 0.6, seed: 1000 + topic as u64, ..Ask::greedy(&self.short[topic], SHORT_NEW) }))
                }
                Kind::Turn => self.turn(&rt, topic, &mut conv),
                Kind::Stop => self.stop_token(&rt, topic),
                Kind::Cancel => self.cancel(&rt, topic),
                Kind::Drop => self.drop_handle(&rt, topic),
                Kind::Burst => self.burst(&rt, topic),
                Kind::Tools | Kind::Plain => {}
            }
            i += 1;
        }
    }

    /// The limits the engine must keep at every moment.
    fn sample(&self, slots: u32, checkpoint_budget: u64) -> Sample {
        let (st, state, l) = (self.engine.stats(), self.engine.telemetry().state(), self.ledger);
        l.check(st.active <= self.max_concurrency, || format!("{} requests active with --max-concurrency {}", st.active, self.max_concurrency));
        // A slot that is free, and that the engine has not got round to filling, is one more place to wait.
        l.check((st.active + st.queued) as usize <= self.max_concurrency as usize + QUEUE_CAPACITY, || {
            format!("{} requests active and {} queued on {} slots with a queue of {QUEUE_CAPACITY}", st.active, st.queued, self.max_concurrency)
        });
        l.check(state.slots_leased <= slots as u64, || format!("{} slots leased of {slots}", state.slots_leased));
        l.check(state.kv_used <= state.kv_reserved, || format!("{} KV bytes used of {} reserved", state.kv_used, state.kv_reserved));
        l.check(state.checkpoints <= checkpoint_budget, || format!("{} checkpoint bytes held with a budget of {checkpoint_budget}", state.checkpoints));
        l.check(matches!(self.engine.health(), Health::Ready | Health::Busy), || format!("the engine is {:?} under load", self.engine.health()));
        Sample {
            t: l.now(),
            rss_anon: rss_anon(),
            kv_used: state.kv_used,
            checkpoint_bytes: state.checkpoints,
            mem_available: sparkplug_core::telemetry::MemInfo::read().map(|m| m.available),
            steps: st.steps,
            step_time_s: st.step_time_total_s,
        }
    }

    /// At rest: nothing active, nothing queued, no slot leased, and every request accounted for.
    fn settle(&self) -> Value {
        let idle = |e: &Engine| {
            let s = e.stats();
            s.active == 0 && s.queued == 0
        };
        let t = Instant::now();
        while !idle(self.engine) && t.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let (s, l) = (self.engine.stats(), self.ledger);
        l.check(s.active == 0 && s.queued == 0, || format!("at rest the engine still has {} active and {} queued requests", s.active, s.queued));
        l.check(s.submitted == s.completed + s.cancelled + s.failed + s.rejected_queue_full, || {
            format!(
                "{} requests submitted, but {} completed + {} cancelled + {} failed + {} refused",
                s.submitted, s.completed, s.cancelled, s.failed, s.rejected_queue_full
            )
        });
        l.check(s.max_active <= self.max_concurrency, || {
            format!("{} requests were active at once with --max-concurrency {}", s.max_active, self.max_concurrency)
        });
        // The lease gauge is published as each request ends; the last one may still be on its way.
        let t = Instant::now();
        while self.engine.telemetry().state().slots_leased != 0 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let leased = self.engine.telemetry().state().slots_leased;
        l.check(leased == 0, || format!("at rest {leased} slots are still leased"));
        l.check(s.failed == 0, || format!("the engine counts {} failed requests", s.failed));
        json!({"submitted": s.submitted, "admitted": s.admitted, "completed": s.completed, "cancelled": s.cancelled, "failed": s.failed,
               "rejected_queue_full": s.rejected_queue_full, "max_active": s.max_active, "prompt_tokens": s.prompt_tokens, "cached_tokens": s.cached_tokens,
               "generated_tokens": s.generated_tokens, "prefill_passes": s.prefill_passes, "steps": s.steps, "step_time_total_s": s.step_time_total_s})
    }
}

/// What a soak measured, whatever it ran against.
struct Measured {
    info: TargetInfo,
    mode: String,
    /// The K that ran, when the target says.
    k: Option<K>,
    clients: usize,
    samples: Vec<Sample>,
    /// State bytes the start-up plan reserved (in-process only).
    plan_bytes: Option<u64>,
    extra: Map<String, Value>,
    notes: Vec<String>,
    lost: Option<Fail>,
}

/// Runs `client(i)` on `clients` threads until `duration` has passed, with `sample` called at a
/// steady tick on another.
fn drive(
    ledger: &Ledger,
    stop: &AtomicBool,
    duration: Duration,
    clients: usize,
    client: &(dyn Fn(usize) + Sync),
    sample: &(dyn Fn() -> Sample + Sync),
) -> Vec<Sample> {
    let tick = (duration / 120).clamp(Duration::from_millis(50), Duration::from_secs(5));
    let samples = Mutex::new(vec![sample()]);
    let sampler_done = AtomicBool::new(false);
    std::thread::scope(|sc| {
        for c in 0..clients {
            let _ = std::thread::Builder::new().name(format!("soak-client-{c}")).spawn_scoped(sc, move || client(c));
        }
        let sampler = sc.spawn(|| {
            while !sampler_done.load(Ordering::Relaxed) {
                std::thread::sleep(tick);
                samples.lock().unwrap().push(sample());
            }
        });
        while ledger.t0.elapsed() < duration {
            std::thread::sleep(Duration::from_millis(20).min(duration.saturating_sub(ledger.t0.elapsed())));
        }
        stop.store(true, Ordering::Relaxed);
        sampler_done.store(true, Ordering::Relaxed);
        let _ = sampler.join();
    });
    samples.into_inner().unwrap()
}

fn local(a: &BenchArgs, ledger: &Ledger, duration: Duration, room: &mut Room) -> Result<Measured> {
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench needs an artifact or --url"))?;
    let mc = a.max_concurrency;
    let pool = PoolArgs {
        slots: mc,
        kv_pool: 0,
        max_concurrency: mc,
        checkpoint_budget: a.checkpoint_budget,
        turn_keep: 8,
        anchor_interval: 4096,
        fork_threshold: 0.5,
        retention: RetentionLimits::default(),
        queue_capacity: QUEUE_CAPACITY,
        kv_grow_ready_only: false,
        max_prefill_rows: 8192,
        interleaved_prefill_rows: DEFAULT_INTERLEAVED_PREFILL_ROWS,
        layered_prefill_rows: 0,
        k_policy: KPolicyArg::Fixed,
        profile: false,
        verify_payload: false,
    };
    let mut m = room.open(artifact, &a.engine, &pool)?;
    let info = target::local_info(&m, artifact);
    let t: &dyn Tokenizer = &m.tokenizer;
    let max_context = m.engine.info().max_context as usize;
    // Long enough to cross prefill chunks on the device, short enough that prefill does not crowd out decode.
    let long_tokens = (max_context / 16).clamp(16, 2048);
    let short = (0..TOPICS).map(|i| crate::chat::render(t, None, &words_text(100 + i as u64, 12), None)).collect();
    let long = (0..3).map(|i| super::prefill::never_seen(t, long_tokens, &mut Rng::new(200 + i))).collect();
    let follow = (0..TOPICS)
        .map(|i| {
            let mut ids = vec![];
            t.encode(&format!(" {}", words_text(300 + i as u64, 6)), &mut ids);
            ids
        })
        .collect();
    let stop = AtomicBool::new(false);
    let clients = mc as usize + 2;
    let cx = Local {
        engine: &m.engine,
        ledger,
        stop: &stop,
        hard_stop: Instant::now() + duration + WIND_DOWN,
        short,
        long,
        follow,
        max_context,
        max_concurrency: mc,
    };
    let samples = drive(ledger, &stop, duration, clients, &|c| cx.client(c), &|| cx.sample(mc, a.checkpoint_budget));
    let engine_stats = cx.settle();
    let mut samples = samples;
    samples.push(cx.sample(mc, a.checkpoint_budget));
    // A drain with nothing left to do: the engine stops, and says so.
    let t = Instant::now();
    let drained = m.engine.drain(Duration::from_secs(10));
    ledger.check(drained.is_ok() && m.engine.health() == Health::Stopped, || {
        format!("the drain at the end returned {drained:?} and left the engine {:?}", m.engine.health())
    });
    let drain_s = t.elapsed().as_secs_f64();
    let lost = m.finish_trace().err();
    let k = K::of(&a.engine).on(m.engine.info().max_k);
    let modes = ledger.inner.lock().unwrap().modes.clone();
    let mode = match modes.len() {
        0 => "none".to_string(),
        1 => modes.iter().next().unwrap().to_string(),
        _ => "mixed".into(),
    };
    let mut extra = Map::new();
    extra.insert("engine".into(), engine_stats);
    extra.insert("drain_s".into(), json!(drain_s));
    extra.insert("slots".into(), json!(mc));
    extra.insert("queue_capacity".into(), json!(QUEUE_CAPACITY));
    extra.insert("long_prompt_tokens".into(), json!(long_tokens));
    let notes = vec![format!("in-process: {clients} clients on an engine of {mc} slots and a queue of {QUEUE_CAPACITY}; long prompts of {long_tokens} tokens")];
    Ok(Measured { info, mode, k: Some(k), clients, samples, plan_bytes: Some(m.state_plan_bytes), extra, notes, lost })
}

// ---------------------------------------------------------------------------------------------
// Over HTTP.

struct Http<'a> {
    r: &'a Remote,
    ledger: &'a Ledger,
    stop: &'a AtomicBool,
    hard_stop: Instant,
    short: Vec<String>,
    long: Vec<String>,
    follow: Vec<String>,
}

/// What one streamed completion delivered.
#[derive(Default)]
struct Reply {
    /// What the model wrote, as the deltas brought it.
    text: Vec<(Part, char)>,
    events: u64,
    usage: Option<Value>,
    finish: Option<String>,
    t_first: Option<f64>,
    end: Option<SseEnd>,
}

impl Reply {
    fn tokens(&self) -> u64 {
        self.usage.as_ref().and_then(|u| u["completion_tokens"].as_u64()).unwrap_or(self.events)
    }
    fn wrote(&mut self, part: Part, text: &str) {
        self.text.extend(text.chars().map(|c| (part, c)));
    }
    fn content(&self) -> String {
        self.text.iter().filter(|t| t.0 == Part::Content).map(|t| t.1).collect()
    }
    /// It as the answer to a request for up to `limit` tokens.
    fn answer(&self, limit: u32) -> Answer {
        let cached = self.usage.as_ref().is_none_or(|u| u["prompt_tokens_details"]["cached_tokens"] != 0);
        Answer { text: self.text.clone(), in_order: true, finish: self.finish.clone(), limit, cached }
    }
}

/// The reasoning in a message or a delta, by either of the names servers have for it.
fn reasoning_of(v: &Value) -> &str {
    v["reasoning"].as_str().or(v["reasoning_content"].as_str()).unwrap_or("")
}

impl Http<'_> {
    fn body(&self, messages: Value, max_tokens: u32, temperature: f32, seed: u64) -> Value {
        json!({"model": self.r.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": seed})
    }

    /// 429 is backpressure: wait, try again. A request is counted as refused once.
    fn backoff(&self, kind: Kind, refused: &mut bool) -> bool {
        if !std::mem::replace(refused, true) {
            self.ledger.done(kind, Outcome::Rejected, None, 0);
        }
        std::thread::sleep(Duration::from_millis(50));
        Instant::now() <= self.hard_stop
    }

    fn check_usage(&self, kind: Kind, u: &Value, finish: Option<&str>, max_tokens: u32) {
        let (l, name) = (self.ledger, kind.name());
        let n = |k: &str| u[k].as_u64();
        l.check(n("prompt_tokens").is_some() && n("completion_tokens").is_some(), || format!("{name}: usage without token counts: {u}"));
        let (p, c) = (n("prompt_tokens").unwrap_or(0), n("completion_tokens").unwrap_or(0));
        l.check(c <= max_tokens as u64, || format!("{name}: {c} completion tokens with max_tokens {max_tokens}"));
        l.check(finish != Some("length") || c >= max_tokens as u64, || format!("{name}: finish_reason \"length\" at {c} tokens with max_tokens {max_tokens}"));
        l.check(n("total_tokens").is_none_or(|t| t == p + c), || format!("{name}: total_tokens is not prompt + completion: {u}"));
        l.check(u["prompt_tokens_details"]["cached_tokens"].as_u64().is_none_or(|x| x <= p), || format!("{name}: more cached than prompt tokens: {u}"));
    }

    /// A streamed completion. `hang_up_after`: close the connection after that many text events.
    fn stream(&self, kind: Kind, mut body: Value, hang_up_after: Option<u64>) -> Option<Reply> {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let max_tokens = body["max_tokens"].as_u64().unwrap_or(0) as u32;
        let mut refused = false;
        loop {
            let (mut reply, mut bad) = (Reply::default(), None::<String>);
            let l = self.ledger;
            let res = self.r.ep.post_sse("/v1/chat/completions", &body.to_string(), EVENT_DEADLINE, &mut |data, _| {
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    bad = Some(format!("an event that is not JSON: {}", data.chars().take(120).collect::<String>()));
                    return false;
                };
                if let Some(e) = v.get("error") {
                    bad = Some(format!("an error in the stream: {e}"));
                    return false;
                }
                if v["usage"].is_object() {
                    reply.usage = Some(v["usage"].clone());
                }
                let Some(c) = v["choices"].get(0) else { return true };
                let d = &c["delta"];
                reply.wrote(Part::Reasoning, reasoning_of(d));
                reply.wrote(Part::Content, d["content"].as_str().unwrap_or(""));
                if let Some(f) = c["finish_reason"].as_str() {
                    reply.finish = Some(f.to_string());
                }
                if target::delta_has_text(d) {
                    reply.events += 1;
                    reply.t_first.get_or_insert_with(|| l.now());
                    if hang_up_after.is_some_and(|n| reply.events >= n) {
                        return false;
                    }
                }
                true
            });
            match res {
                Err(HttpError::Status { status: 429, .. }) => {
                    if !self.backoff(kind, &mut refused) {
                        return None;
                    }
                }
                Err(e) => {
                    l.error(format!("{}: {e}", kind.name()));
                    l.done(kind, Outcome::Failed, None, 0);
                    return None;
                }
                Ok(_) if bad.is_some() => {
                    l.error(format!("{}: {}", kind.name(), bad.unwrap_or_default()));
                    l.done(kind, Outcome::Failed, reply.t_first, reply.events);
                    return None;
                }
                Ok(end) => {
                    reply.end = Some(end);
                    if end != SseEnd::HungUp {
                        l.check(end == SseEnd::Done, || format!("{}: the stream ended without [DONE]", kind.name()));
                        l.check(reply.finish.is_some(), || format!("{}: no finish_reason in the stream", kind.name()));
                        match &reply.usage {
                            Some(u) => self.check_usage(kind, u, reply.finish.as_deref(), max_tokens),
                            None => _ = l.uncounted.fetch_add(1, Ordering::Relaxed),
                        }
                    }
                    return Some(reply);
                }
            }
        }
    }

    /// A completion in one response.
    fn post(&self, kind: Kind, body: &Value) -> Option<Value> {
        let mut refused = false;
        loop {
            match self.r.ep.post("/v1/chat/completions", &body.to_string(), EVENT_DEADLINE) {
                Ok(r) if r.status == 200 => match serde_json::from_slice::<Value>(&r.body) {
                    Ok(v) => return Some(v),
                    Err(e) => {
                        self.ledger.error(format!("{}: a 200 whose body is not JSON: {e}", kind.name()));
                        self.ledger.done(kind, Outcome::Failed, None, 0);
                        return None;
                    }
                },
                Ok(r) if r.status == 429 => {
                    if !self.backoff(kind, &mut refused) {
                        return None;
                    }
                }
                Ok(r) => {
                    self.ledger.error(format!("{}: HTTP {}: {}", kind.name(), r.status, r.text().chars().take(200).collect::<String>()));
                    self.ledger.done(kind, Outcome::Failed, None, 0);
                    return None;
                }
                Err(e) => {
                    self.ledger.error(format!("{}: {e}", kind.name()));
                    self.ledger.done(kind, Outcome::Failed, None, 0);
                    return None;
                }
            }
        }
    }

    fn user(text: &str) -> Value {
        json!([{"role": "user", "content": text}])
    }

    /// What identifies the answer: the messages and how it is sampled. Not `max_tokens`, which says how much of it comes.
    fn key(messages: &Value, temperature: f32, seed: u64) -> u64 {
        key_of(&[&chars(&messages.to_string()), &[temperature.to_bits(), seed as u32]])
    }

    /// The answer to a request at temperature 0 once more, without the prefix cache and with the probabilities. Only a
    /// sparkplug server is asked: it is the one that says what the cache may change.
    fn alone(&self, kind: Kind, messages: &Value, temperature: f32, limit: u32) -> Option<Alone> {
        if !self.r.sparkplug || temperature > 0.0 {
            return None;
        }
        let mut body = self.body(messages.clone(), limit, 0.0, 1);
        (body["x_cache"], body["logprobs"], body["top_logprobs"]) = (json!("bypass"), json!(true), json!(INSTEAD));
        Alone::of(&self.post(kind, &body)?, limit)
    }

    /// A streamed request run to its end and held against every earlier answer to it.
    fn fixed(&self, kind: Kind, messages: Value, max_tokens: u32, temperature: f32, seed: u64) -> Option<Reply> {
        let key = Self::key(&messages, temperature, seed);
        let reply = self.stream(kind, self.body(messages.clone(), max_tokens, temperature, seed), None)?;
        self.ledger.hold(key, kind.name(), reply.answer(max_tokens), |n| self.alone(kind, &messages, temperature, n));
        self.ledger.done(kind, Outcome::Completed, reply.t_first, reply.tokens());
        Some(reply)
    }

    fn turn(&self, topic: usize, conv: &mut (Vec<Value>, u32)) {
        if conv.1 == 0 || conv.1 >= TURNS {
            *conv = (vec![json!({"role": "user", "content": self.short[topic]})], 0);
        }
        match self.fixed(Kind::Turn, Value::Array(conv.0.clone()), TURN_NEW, 0.0, 1) {
            Some(reply) => {
                conv.0.push(json!({"role": "assistant", "content": reply.content()}));
                conv.0.push(json!({"role": "user", "content": self.follow[(topic + conv.1 as usize) % self.follow.len()]}));
                conv.1 += 1;
            }
            None => conv.1 = 0,
        }
    }

    /// A stop string taken from the middle of the known answer: the new answer is the old one up
    /// to where the string first occurs, and the string itself is not returned.
    fn stop_string(&self, topic: usize) {
        let messages = Self::user(&self.short[topic]);
        // A stop string is matched on the content alone.
        let known = || self.ledger.answer(Self::key(&messages, 0.0, 1), SHORT_NEW).map(|a| a.content());
        if known().is_none() {
            // Learn the answer first.
            self.fixed(Kind::Short, messages.clone(), SHORT_NEW, 0.0, 1);
        }
        let Some(reference) = known() else { return };
        // An answer too short to cut a stop string from is left alone.
        if reference.chars().count() < 9 {
            self.ledger.no_stop.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let all: Vec<char> = reference.chars().collect();
        let stop: String = all[all.len() / 3..all.len() / 3 + 3].iter().collect();
        let expected = &reference[..reference.find(&stop).unwrap_or(reference.len())];
        let mut body = self.body(messages, SHORT_NEW, 0.0, 1);
        body["stop"] = json!([stop]);
        let Some(reply) = self.stream(Kind::Stop, body, None) else { return };
        let content = reply.content();
        self.ledger.check(content == expected && reply.finish.as_deref() == Some("stop"), || {
            format!("stop: with stop {stop:?} the content must be {expected:?} and finish \"stop\"; got {content:?} and {:?}", reply.finish)
        });
        self.ledger.done(Kind::Stop, Outcome::Completed, reply.t_first, reply.tokens());
    }

    fn disconnect(&self, topic: usize) {
        let messages = Self::user(&self.short[topic]);
        let key = Self::key(&messages, 0.0, 1);
        let body = self.body(messages.clone(), CANCEL_NEW, 0.0, 1);
        let Some(reply) = self.stream(Kind::Cancel, body, Some(CANCEL_AFTER as u64)) else { return };
        self.ledger.hold(key, "cancel", reply.answer(CANCEL_NEW), |n| self.alone(Kind::Cancel, &messages, 0.0, n));
        // A short answer may end before the client hangs up; that is a completion.
        let outcome = if reply.end == Some(SseEnd::HungUp) { Outcome::Cancelled } else { Outcome::Completed };
        self.ledger.done(Kind::Cancel, outcome, reply.t_first, reply.events);
    }

    /// The non-streaming answer to the request the `short` scenario streams: the same text.
    fn plain(&self, topic: usize) {
        let messages = Self::user(&self.short[topic]);
        let key = Self::key(&messages, 0.0, 1);
        let Some(v) = self.post(Kind::Plain, &self.body(messages.clone(), SHORT_NEW, 0.0, 1)) else { return };
        let (l, m) = (self.ledger, &v["choices"][0]["message"]);
        l.check(v["object"] == "chat.completion" && m["role"] == "assistant", || {
            format!("plain: not a chat.completion with an assistant message: {}", excerpt(&v))
        });
        l.check(v["choices"][0]["finish_reason"].is_string(), || format!("plain: no finish_reason: {}", excerpt(&v)));
        self.check_usage(Kind::Plain, &v["usage"], v["choices"][0]["finish_reason"].as_str(), SHORT_NEW);
        let usage = Some(v["usage"].clone());
        let mut reply = Reply { usage, finish: v["choices"][0]["finish_reason"].as_str().map(str::to_string), ..Reply::default() };
        reply.wrote(Part::Reasoning, reasoning_of(m));
        reply.wrote(Part::Content, m["content"].as_str().unwrap_or(""));
        l.hold(key, "plain", Answer { in_order: false, ..reply.answer(SHORT_NEW) }, |n| self.alone(Kind::Plain, &messages, 0.0, n));
        l.done(Kind::Plain, Outcome::Completed, None, v["usage"]["completion_tokens"].as_u64().unwrap_or(0));
    }

    /// A request that offers a tool: the answer is content or well-formed tool calls.
    fn tools(&self) {
        let mut body = self.body(Self::user("What is the weather in Paris right now? Use the tool."), 64, 0.0, 1);
        body["tools"] = json!([{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        body["tool_choice"] = json!("auto");
        let Some(v) = self.post(Kind::Tools, &body) else { return };
        let (l, choice) = (self.ledger, &v["choices"][0]);
        let m = &choice["message"];
        match m["tool_calls"].as_array() {
            Some(calls) if !calls.is_empty() => {
                let well_formed = calls.iter().all(|c| {
                    c["type"] == "function"
                        && c["id"].is_string()
                        && c["function"]["name"].as_str().is_some_and(|n| !n.is_empty())
                        && c["function"]["arguments"].is_string()
                });
                l.check(well_formed, || format!("tools: a malformed tool call: {}", excerpt(&v)));
                l.check(choice["finish_reason"] == "tool_calls", || format!("tools: tool calls with finish_reason {}", choice["finish_reason"]));
            }
            _ => {
                // One that is cut within its reasoning has no content, and some servers send null for that.
                let said = m["content"].is_string() || !reasoning_of(m).is_empty();
                l.check(said, || format!("tools: neither content nor tool calls: {}", excerpt(&v)));
            }
        }
        self.check_usage(Kind::Tools, &v["usage"], choice["finish_reason"].as_str(), 64);
        l.done(Kind::Tools, Outcome::Completed, None, v["usage"]["completion_tokens"].as_u64().unwrap_or(0));
    }

    fn client(&self, client: usize) {
        let mut conv = (vec![], 0u32);
        let mut i = client * 3;
        while !self.stop.load(Ordering::Relaxed) {
            let topic = (client + i) % TOPICS;
            match REMOTE_CYCLE[i % REMOTE_CYCLE.len()] {
                Kind::Short => drop(self.fixed(Kind::Short, Self::user(&self.short[topic]), SHORT_NEW, 0.0, 1)),
                Kind::Long => drop(self.fixed(Kind::Long, Self::user(&self.long[topic % self.long.len()]), LONG_NEW, 0.0, 1)),
                Kind::Sampled => drop(self.fixed(Kind::Sampled, Self::user(&self.short[topic]), SHORT_NEW, 0.6, 1000 + topic as u64)),
                Kind::Turn => self.turn(topic, &mut conv),
                Kind::Stop => self.stop_string(topic),
                Kind::Cancel => self.disconnect(topic),
                Kind::Plain => self.plain(topic),
                Kind::Tools => self.tools(),
                Kind::Drop | Kind::Burst => {}
            }
            i += 1;
        }
    }

    fn sample(&self) -> Sample {
        let l = self.ledger;
        match self.r.ep.get("/healthz", Duration::from_secs(10)) {
            Ok(h) if h.status == 200 || h.status == 404 => {}
            Ok(h) => l.error(format!("/healthz answered {} under load", h.status)),
            Err(e) => l.error(format!("/healthz: {e}")),
        }
        let text = self.r.metrics().unwrap_or_default();
        let m = |series: &str| target::metric(&text, series);
        Sample {
            t: l.now(),
            rss_anon: m("process_resident_memory_bytes").map(|v| v as u64),
            kv_used: m("sparkplug_state_bytes{kind=\"kv_used\"}").unwrap_or(0.0) as u64,
            checkpoint_bytes: m("sparkplug_state_bytes{kind=\"checkpoints\"}").unwrap_or(0.0) as u64,
            mem_available: m("sparkplug_unified_memory_bytes{kind=\"available\"}").map(|v| v as u64),
            steps: 0,
            step_time_s: 0.0,
        }
    }

    /// At rest a sparkplug server reports nothing active and nothing queued.
    fn settle(&self) {
        let t = Instant::now();
        loop {
            let Ok(h) = self.r.ep.get("/healthz", Duration::from_secs(10)) else {
                self.ledger.error("/healthz does not answer after the soak".into());
                return;
            };
            let v: Value = serde_json::from_slice(&h.body).unwrap_or(Value::Null);
            let (Some(active), Some(queued)) = (v["active"].as_u64(), v["queue_depth"].as_u64()) else { return };
            if (active == 0 && queued == 0) || t.elapsed() > Duration::from_secs(30) {
                self.ledger.check(active == 0 && queued == 0, || format!("at rest the server still has {active} active and {queued} queued requests"));
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn excerpt(v: &Value) -> String {
    v.to_string().chars().take(240).collect()
}

fn remote(a: &BenchArgs, ledger: &Ledger, duration: Duration) -> Result<Measured> {
    let r = Remote::connect(a)?;
    let before = r.metrics();
    let stop = AtomicBool::new(false);
    let clients = a.max_concurrency as usize;
    let cx = Http {
        r: &r,
        ledger,
        stop: &stop,
        hard_stop: Instant::now() + duration + WIND_DOWN,
        short: (0..TOPICS).map(|i| words_text(100 + i as u64, 12)).collect(),
        // About 1,600 tokens where the context allows; a sixteenth of a smaller one.
        long: (0..3).map(|i| words_text(200 + i, r.max_context.map_or(1200, |c| (c as usize / 16).clamp(12, 1200)))).collect(),
        follow: (0..TOPICS).map(|i| words_text(300 + i as u64, 6)).collect(),
    };
    let mut samples = drive(ledger, &stop, duration, clients, &|c| cx.client(c), &|| cx.sample());
    cx.settle();
    samples.push(cx.sample());
    let after = r.metrics();
    let failed = |t: &Option<String>| t.as_deref().and_then(|t| target::metric(t, "sparkplug_requests_total{outcome=\"failed\"}"));
    if let (Some(b), Some(x)) = (failed(&before), failed(&after)) {
        ledger.check(x <= b, || format!("the server counts {} requests failed during the soak", x - b));
    }
    let mode = target::mode_between(before.as_deref(), after.as_deref());
    // The K the server drafted at during the soak, where it counts its steps, else the K it says it runs.
    let drafts = target::drafts_between(before.as_deref(), after.as_deref());
    let mut extra = Map::new();
    if let Some(d) = drafts {
        extra.insert("mtp".into(), d.to_json());
    }
    let notes = vec![format!("over HTTP: {clients} client streams (--max-concurrency); a client does not see the server's memory plan")];
    let k = k::of_run(r.k, drafts.map(|d| d.k()), a.max_concurrency);
    Ok(Measured { info: r.info.clone(), mode, k, clients, samples, plan_bytes: None, extra, notes, lost: None })
}

// ---------------------------------------------------------------------------------------------

/// The sample nearest to `t`.
fn at(samples: &[Sample], t: f64) -> Option<&Sample> {
    samples.iter().min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs()))
}

fn in_mib(bytes: i64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// What the samples saw of memory, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Memory {
    /// Anonymous memory of the process at the first request and at the end.
    first: Option<u64>,
    last: Option<u64>,
    /// What the process gained in it: at its peak since the first request, and from halfway to the end.
    gained: Option<i64>,
    gained_late: Option<i64>,
    /// How the machine's available memory changed since the first request and since halfway: a loss
    /// is negative.
    machine: Option<i64>,
    machine_late: Option<i64>,
}

impl Memory {
    fn of(samples: &[Sample], duration_s: f64) -> Memory {
        let half = at(samples, duration_s / 2.0);
        let change = |from: Option<u64>, to: Option<u64>| Some(to? as i64 - from? as i64);
        let rss: Vec<u64> = samples.iter().filter_map(|x| x.rss_anon).collect();
        let left: Vec<u64> = samples.iter().filter_map(|x| x.mem_available).collect();
        let (first, last) = (rss.first().copied(), rss.last().copied());
        Memory {
            first,
            last,
            gained: change(first, rss.iter().max().copied()),
            gained_late: change(half.and_then(|x| x.rss_anon), last),
            machine: change(left.first().copied(), left.last().copied()),
            machine_late: change(half.and_then(|x| x.mem_available), left.last().copied()),
        }
    }

    /// What the machine lost (positive) or got back over the second half that is not this process's
    /// anonymous memory: device memory, or another process.
    fn beside_late(&self) -> Option<i64> {
        Some(-self.machine_late? - self.gained_late?)
    }

    /// A line on the process and one on the machine, of each what the target says.
    fn notes(&self, plan_bytes: Option<u64>) -> Vec<String> {
        let plan = plan_bytes.map_or(String::new(), |p| format!(" (the plan reserves {:.1} MiB of state)", in_mib(p as i64)));
        let process = self.gained.zip(self.gained_late).map(|(all, late)| {
            format!("anonymous memory: +{:.1} MiB at its peak since the first request, {:+.1} MiB over the second half{plan}", in_mib(all), in_mib(late))
        });
        let machine = self.machine.zip(self.machine_late).map(|(all, late)| {
            format!("available on the machine: {:+.1} MiB since the first request, {:+.1} MiB over the second half", in_mib(all), in_mib(late))
        });
        process.into_iter().chain(machine).collect()
    }
}

/// What the process may gain in anonymous memory after its first request; `None` for a server, whose
/// memory a client does not see. On the device the state is device memory, all of it allocated before
/// that request: none of its plan excuses a gain, or a leak of the size of the state would pass. The
/// reference backend keeps its state in host memory, whose pages may count only once they are used:
/// what of the plan the process did not hold at its first request, it may still gain.
fn growth_limit(info: &TargetInfo, plan_bytes: Option<u64>, first: Option<u64>) -> Option<u64> {
    let unused = |plan: u64| if info.judged { 0 } else { plan.saturating_sub(first.unwrap_or(0)) };
    plan_bytes.map(|plan| unused(plan) + MEMORY_SLACK)
}

/// G-S1's "no growth of committed memory beyond the start-up plan", in the three parts a soak can
/// see: what the process gained since its first request, what it still gained in the second half,
/// and what the machine lost beside it. The last one is where a leak in device memory shows, and
/// where any other process does: it leaves the gate open and fails nothing.
fn memory_clause(m: &Memory, limit: Option<u64>, outside: &Option<Why>) -> Vec<Criterion> {
    let bound = |what: &str, value: Option<i64>, limit: u64| Criterion::new(what, value.map_or(f64::NAN, in_mib), Cmp::AtMost, in_mib(limit as i64), "MiB");
    let gained = bound("anonymous memory gained since the first request", m.gained, limit.unwrap_or(MEMORY_SLACK));
    let late = bound("anonymous memory gained over the second half", m.gained_late, LATE_SLACK);
    let beside = bound("available memory moved over the second half, beside the process's", m.beside_late().map(i64::abs), MACHINE_SLACK);
    if limit.is_none() {
        let unseen = Why::Protocol("a client does not see what memory a server holds: the memory clause is judged in-process".into());
        let why = outside.clone().filter(|w| *w == Why::Backend).unwrap_or(unseen);
        return [gained, late, beside].map(|c| c.withheld(Some(why.clone()))).into();
    }
    let open = (beside.held == Held::No).then(|| match m.beside_late() {
        Some(b) => Why::Protocol(format!(
            "over the second half the machine {} {:.0} MiB that this process's anonymous memory does not explain: a leak in device memory, or another process; soak on a machine with nothing else running",
            if b > 0 { "lost" } else { "got back" },
            in_mib(b.abs())
        )),
        None => Why::Protocol("the machine does not say what memory it has left".into()),
    });
    vec![gained.withheld_if_held(outside.clone()), late.withheld(outside.clone()), beside.withheld(outside.clone().or(open))]
}

/// What the run did that G-S1 does not: a shorter soak, or another configuration than the default.
/// The mode tells nothing here: requests too short to draft count as `lossless_k0`, so a soak at
/// K = 2 is `mixed`.
fn off_protocol(a: &BenchArgs, k: Option<K>) -> Vec<String> {
    let mut off = vec![];
    if a.duration < GATE_DURATION_S {
        off.push(format!("G-S1 is a soak of {GATE_DURATION_S} s; this one ran {} s", a.duration));
    }
    if a.url.is_none() {
        let pool = [("--max-concurrency", a.max_concurrency != DEFAULT_CONCURRENCY), ("--checkpoint-budget", a.checkpoint_budget != DEFAULT_CHECKPOINT_BUDGET)];
        off.extend(off_default(&a.engine, &[], &pool));
    } else if a.max_concurrency != DEFAULT_CONCURRENCY {
        off.push(format!("the gate's soak has {DEFAULT_CONCURRENCY} client streams (--max-concurrency), this one {}", a.max_concurrency));
    }
    match k {
        None => off.push("the server does not say which K it runs".into()),
        Some(k) if !k.is_gated() => off.push(format!("the gate's soak drafts at the default K = {}, this one ran at K = {k}", k::GATE_K)),
        Some(_) => {}
    }
    off
}

pub fn run(a: &BenchArgs, room: &mut Room) -> Result<Section> {
    let duration = Duration::from_secs(a.duration);
    let ledger = Ledger::new();
    let m = if a.url.is_some() { remote(a, &ledger, duration)? } else { local(a, &ledger, duration, room)? };
    let elapsed_s = ledger.now();
    let checks = ledger.checks.load(Ordering::Relaxed);
    let (compared, differing) = (ledger.compared.load(Ordering::Relaxed), ledger.differing.load(Ordering::Relaxed));
    let undecided = ledger.undecided.load(Ordering::Relaxed);
    let (no_stop, uncounted) = (ledger.no_stop.load(Ordering::Relaxed), ledger.uncounted.load(Ordering::Relaxed));
    let inner = ledger.inner.into_inner().unwrap();
    let win = windows(&inner.done, duration.as_secs_f64(), WINDOWS.max((a.duration / WINDOW_S) as usize));
    let drift = drift_pct(&win);
    let mut s = Section { name: "soak".into(), target: m.info.clone(), mode: m.mode.clone(), k: m.k, lost: m.lost.clone(), ..Section::default() };
    s.headline = format!(
        "sparkplug bench · suite soak · {} · mode {} · k {} · {} clients · max_concurrency {} · {} s",
        m.info.describe(),
        m.mode,
        k::show(m.k),
        m.clients,
        a.max_concurrency,
        a.duration
    );
    let mib = |b: u64| format!("{:.1}", in_mib(b as i64));
    let mut wt = Table::new(
        "",
        &[
            "window",
            "from_s",
            "to_s",
            "requests",
            "completed",
            "cancelled",
            "refused",
            "failed",
            "tokens",
            "tok_s",
            "engine_steps_per_s",
            "rss_anon_MiB",
            "kv_used_MiB",
        ],
    );
    let mut windows_json = vec![];
    for (i, w) in win.iter().enumerate() {
        let (from, to) = (at(&m.samples, w.start_s), at(&m.samples, w.end_s));
        let step_rate = match (from, to) {
            (Some(f), Some(t)) if t.step_time_s > f.step_time_s => Some((t.steps - f.steps) as f64 / (t.step_time_s - f.step_time_s)),
            _ => None,
        };
        let rss = to.and_then(|x| x.rss_anon);
        wt.push(vec![
            i.to_string(),
            format!("{:.1}", w.start_s),
            format!("{:.1}", w.end_s),
            w.requests.to_string(),
            w.completed.to_string(),
            w.cancelled.to_string(),
            w.rejected.to_string(),
            w.failed.to_string(),
            format!("{:.0}", w.tokens),
            format!("{:.1}", w.tok_s()),
            step_rate.map_or("—".to_string(), |r| format!("{r:.1}")),
            rss.map_or("—".to_string(), mib),
            to.map_or("—".to_string(), |x| mib(x.kv_used)),
        ]);
        windows_json.push(json!({
            "window": i, "start_s": w.start_s, "end_s": w.end_s, "requests": w.requests, "completed": w.completed, "cancelled": w.cancelled,
            "rejected": w.rejected, "failed": w.failed, "tokens": w.tokens, "tok_s": w.tok_s(), "engine_steps_per_s": step_rate,
            "rss_anon_bytes": rss, "kv_used_bytes": to.map(|x| x.kv_used), "checkpoint_bytes": to.map(|x| x.checkpoint_bytes),
            "mem_available_bytes": to.and_then(|x| x.mem_available),
        }));
    }
    s.tables.push(wt);
    let mut by_kind: BTreeMap<Kind, [u64; 5]> = BTreeMap::new();
    for d in &inner.done {
        let e = by_kind.entry(d.kind).or_default();
        e[match d.outcome {
            Outcome::Completed => 0,
            Outcome::Cancelled => 1,
            Outcome::Rejected => 2,
            Outcome::Failed => 3,
        }] += 1;
        e[4] += d.tokens;
    }
    let mut kt = Table::new("", &["scenario", "completed", "cancelled", "refused", "failed", "tokens"]);
    let mut kinds_json = Map::new();
    for (kind, c) in &by_kind {
        kt.push(vec![kind.name().into(), c[0].to_string(), c[1].to_string(), c[2].to_string(), c[3].to_string(), c[4].to_string()]);
        kinds_json.insert(kind.name().into(), json!({"completed": c[0], "cancelled": c[1], "rejected": c[2], "failed": c[3], "tokens": c[4]}));
    }
    s.tables.push(kt);
    s.notes = m.notes.clone();
    let requests = inner.done.iter().filter(|d| d.outcome != Outcome::Rejected).count();
    let tokens: u64 = inner.done.iter().map(|d| d.tokens).sum();
    s.notes.push(format!(
        "{requests} requests, {tokens} tokens in {elapsed_s:.1} s · {} errors · {} invariant violations in {checks} checks",
        inner.errors, inner.violations
    ));
    s.notes.push(format!("{compared} answers held against an earlier one to the same request · {differing} of them differ"));
    if undecided > 0 {
        s.notes.push(format!(
            "{undecided} more went another way where the model holds two tokens for equally likely, within {UNDECIDED} in log-probability: what the prefix cache had of the prompt decides between those, and that is no violation"
        ));
    }
    if uncounted > 0 {
        s.notes
            .push(format!("{uncounted} streams came without usage: their tokens are counted as stream events, a lower bound when one event carries several"));
    }
    if no_stop > 0 {
        s.notes.push(format!(
            "the stop scenario had nothing to stop in {no_stop} of its turns: that answer has no content of 9 characters within {SHORT_NEW} tokens, as with a model that reasons first"
        ));
    }
    s.notes.extend(inner.error_lines.iter().map(|l| format!("error: {l}")));
    s.notes.extend(inner.violation_lines.iter().map(|l| format!("violation: {l}")));
    let memory = Memory::of(&m.samples, duration.as_secs_f64());
    s.notes.extend(memory.notes(m.plan_bytes));
    let (first_tok_s, last_tok_s) = (win[0].tok_s(), win[win.len() - 1].tok_s());
    if let Some(d) = drift {
        s.notes.push(format!("tok/s: {first_tok_s:.1} in the first window, {last_tok_s:.1} in the last: {d:+.2} %"));
    }
    // G-S1.
    let limit = growth_limit(&m.info, m.plan_bytes, memory.first);
    let outside = m.info.withheld_in_either_recipe(off_protocol(a, m.k));
    let mut criteria = vec![
        Criterion::new("errors", inner.errors as f64, Cmp::AtMost, 0.0, "").withheld_if_held(outside.clone()),
        Criterion::new("invariant violations", inner.violations as f64, Cmp::AtMost, 0.0, "").withheld_if_held(outside.clone()),
    ];
    criteria.extend(memory_clause(&memory, limit, &outside));
    let change = Criterion::new("tok/s change, last window against the first", drift.map_or(f64::NAN, f64::abs), Cmp::AtMost, DRIFT_LIMIT_PCT, "%");
    criteria.push(change.withheld(outside));
    s.gates.push(Gate::new("G-S1", "30-minute soak: no error, no invariant violation, no memory growth beyond the plan, tok/s within 2 %", criteria));
    s.metric("errors", inner.errors as f64);
    s.metric("invariant_violations", inner.violations as f64);
    s.metric("requests", requests as f64);
    s.metric("tokens", tokens as f64);
    s.metric("tok_s_first_window", first_tok_s);
    s.metric("tok_s_last_window", last_tok_s);
    if let Some(d) = drift {
        s.metric("drift_pct", d);
    }
    if let Some(g) = memory.gained {
        s.metric("rss_anon_growth_bytes", g as f64);
    }
    let b = &mut s.body;
    b.insert("duration_s".into(), json!(a.duration));
    b.insert("elapsed_s".into(), json!(elapsed_s));
    b.insert("clients".into(), json!(m.clients));
    b.insert("max_concurrency".into(), json!(a.max_concurrency));
    b.insert("requests".into(), json!(requests));
    b.insert("tokens".into(), json!(tokens));
    b.insert("errors".into(), json!(inner.errors));
    b.insert("error_lines".into(), json!(inner.error_lines));
    b.insert("invariant_violations".into(), json!(inner.violations));
    b.insert("violation_lines".into(), json!(inner.violation_lines));
    b.insert("invariant_checks".into(), json!(checks));
    b.insert("answers_compared".into(), json!(compared));
    b.insert("answers_differing".into(), json!(differing));
    b.insert("answers_undecided".into(), json!(undecided));
    b.insert("windows".into(), json!(windows_json));
    b.insert("scenarios".into(), Value::Object(kinds_json));
    b.insert("drift_pct".into(), json!(drift));
    b.insert(
        "memory".into(),
        json!({"rss_anon_first_bytes": memory.first, "rss_anon_last_bytes": memory.last, "rss_anon_peak_growth_bytes": memory.gained,
               "rss_anon_second_half_growth_bytes": memory.gained_late, "growth_limit_bytes": limit, "second_half_limit_bytes": LATE_SLACK,
               "available_change_bytes": memory.machine, "available_second_half_change_bytes": memory.machine_late,
               "state_plan_bytes": m.plan_bytes, "slack_bytes": MEMORY_SLACK, "samples": m.samples.len()}),
    );
    for (key, v) in m.extra {
        b.insert(key, v);
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::report::Verdict;

    fn done(kind: Kind, outcome: Outcome, t_first: f64, t_end: f64, tokens: u64) -> Done {
        Done { kind, outcome, t_first, t_end, tokens }
    }

    #[test]
    fn tokens_are_counted_in_the_windows_they_were_emitted_in() {
        let d = [
            done(Kind::Short, Outcome::Completed, 1.0, 2.0, 10),
            // Emitted evenly from 8 s to 12 s: half before the boundary at 10 s, half after.
            done(Kind::Long, Outcome::Completed, 8.0, 12.0, 40),
            done(Kind::Cancel, Outcome::Cancelled, 15.0, 15.0, 3),
            done(Kind::Burst, Outcome::Rejected, 25.0, 25.0, 0),
            done(Kind::Short, Outcome::Failed, 29.0, 29.5, 0),
            // Ended after the soak: counted in no window, its tokens up to the end are.
            done(Kind::Turn, Outcome::Completed, 29.0, 31.0, 20),
        ];
        let w = windows(&d, 30.0, 3);
        assert_eq!(w.iter().map(|w| (w.start_s, w.end_s)).collect::<Vec<_>>(), [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]);
        // One that was refused comes again, and is counted when it has an answer: as in the total of the soak.
        assert_eq!(w.iter().map(|w| w.requests).collect::<Vec<_>>(), [1, 2, 1]);
        assert_eq!((w[0].completed, w[1].completed, w[1].cancelled, w[2].rejected, w[2].failed), (1, 1, 1, 1, 1));
        assert_eq!(w.iter().map(|w| w.tokens).collect::<Vec<_>>(), [30.0, 23.0, 10.0]);
        assert_eq!(w[0].tok_s(), 3.0);
        assert!((drift_pct(&w).unwrap() + 66.666).abs() < 0.01);
        assert_eq!(drift_pct(&windows(&[], 30.0, 3)), None, "nothing in the first window: no ratio");
    }

    #[test]
    fn the_ledger_holds_an_answer_against_the_earlier_ones() {
        let l = Ledger::new();
        assert_eq!(l.reference(7, "short", &[1, 2, 3]), [1, 2, 3]);
        // A shorter answer that is a prefix, then a longer one that extends it: both agree.
        assert_eq!(l.reference(7, "cancel", &[1, 2]), [1, 2, 3]);
        assert_eq!(l.reference(7, "short", &[1, 2, 3, 4]), [1, 2, 3, 4]);
        assert_eq!(l.known(7), Some(vec![1, 2, 3, 4]));
        assert_eq!(l.known(8), None);
        assert_eq!(l.inner.lock().unwrap().violations, 0);
        // The same request, another token: a violation, and the reference stays.
        assert_eq!(l.reference(7, "short", &[1, 9, 3, 4, 5]), [1, 2, 3, 4]);
        let i = l.inner.lock().unwrap();
        assert_eq!((i.violations, i.errors), (1, 0));
        assert!(i.violation_lines[0].contains("from position 1 (Some(2) then, Some(9) now)"), "{:?}", i.violation_lines);
        drop(i);
        assert!(l.check(true, || unreachable!()));
        assert!(!l.check(false, || "queue over capacity".into()));
        l.error("boom".into());
        assert_eq!(l.checks.load(Ordering::Relaxed), 5);
        let i = l.inner.lock().unwrap();
        assert_eq!((i.violations, i.errors, i.error_lines.len()), (2, 1, 1));
    }

    /// `r` is reasoning, a `|` stands where the content begins; `finish` as the server says it, or "" if the client left.
    fn answered(text: &str, finish: &str, limit: u32) -> Answer {
        let (reasoning, content) = text.split_once('|').unwrap_or((text, ""));
        let mut r = Reply { finish: (!finish.is_empty()).then(|| finish.to_string()), ..Reply::default() };
        r.wrote(Part::Reasoning, reasoning);
        r.wrote(Part::Content, content);
        r.answer(limit)
    }

    #[test]
    fn a_cut_answer_is_the_beginning_of_a_longer_one_in_either_part() {
        let whole = answered("abcdef|ghijkl", "stop", 24);
        let same = |a: &Answer, b: &Answer| {
            assert_eq!(a.departs(b), None, "{a:?} {b:?}");
            assert_eq!(b.departs(a), None, "{b:?} {a:?}");
        };
        // Cut at 12 tokens within the reasoning, right behind it, before the first of the content, and in the content.
        for short in ["", "a", "abc", "abcdef", "abcdef|", "abcdef|g", "abcdef|ghijkl"] {
            same(&answered(short, "length", 12), &whole);
            same(&answered(short, "length", 12), &answered("abcdef|ghijklmn", "length", 24));
            same(&answered(short, "", 200), &whole);
            same(&answered(short, "", 200), &answered("abc", "length", 12));
        }
        // A character of which not every byte was generated.
        for (short, long) in [("ab\u{FFFD}", "abé|x"), ("ab|c\u{FFFD}", "ab|c€"), ("ab\u{FFFD}", "ab|x"), ("ab\u{FFFD}", "ab\u{FFFD}|x")] {
            same(&answered(short, "length", 12), &answered(long, "length", 24));
        }
        // A model that is done is done, whatever it was allowed.
        same(&whole, &answered("abcdef|ghijkl", "stop", 200));
        // One in one piece does not say in which order its parts came: this model thought twice.
        let piece = Answer { in_order: false, ..answered("abcd|xy", "stop", 24) };
        let text = [(Part::Reasoning, "ab"), (Part::Content, "x"), (Part::Reasoning, "cd"), (Part::Content, "y")];
        let mut twice = Reply { finish: Some("stop".into()), ..Reply::default() };
        text.iter().for_each(|(part, text)| twice.wrote(*part, text));
        same(&piece, &twice.answer(24));
        twice.text.truncate(3);
        twice.finish = Some("length".into());
        same(&piece, &twice.answer(12));
    }

    #[test]
    fn an_answer_that_is_another_one_is_told_from_one_that_is_cut() {
        let whole = answered("abcdef|ghijkl", "stop", 24);
        let from = |a: &Answer, b: &Answer| {
            let (one, other) = (a.departs(b), b.departs(a));
            assert_eq!(one.is_some(), other.is_some(), "{a:?} {b:?}");
            one.unwrap_or_else(|| panic!("{a:?} and {b:?} are no answers to one request"))
        };
        for (other, finish, limit, place) in [
            // At the first token, inside the reasoning, at its end, and in the content.
            ("xbcdef|ghijkl", "stop", 24, "from character 0 of the reasoning"),
            ("xb", "length", 12, "from character 0 of the reasoning"),
            ("abx", "length", 12, "from character 2 of the reasoning"),
            ("abc|def", "length", 12, "from character 3 of the reasoning"),
            ("abcdefg", "length", 12, "from character 0 of the content"),
            ("abcdefg|hijkl", "stop", 24, "from character 0 of the content"),
            ("abcdef|gx", "length", 12, "from character 1 of the content"),
            ("abcdef|gx", "", 200, "from character 1 of the content"),
            // It never thought.
            ("|ghijkl", "stop", 24, "from character 0 of the reasoning"),
            ("|abc", "length", 12, "from character 0 of the reasoning"),
            // As many tokens allowed, and fewer given.
            ("abcdef|gh", "stop", 24, "from character 2 of the content"),
            ("abcdef|gh", "length", 24, "from character 2 of the content"),
            // Done at 24 tokens, and not at 200.
            ("abcdef|ghijkl", "length", 200, "at its end: finish_reason \"stop\" then, \"length\" now"),
            ("abcdef|ghijkl", "length", 24, "at its end: finish_reason \"stop\" then, \"length\" now"),
            ("abcdef|ghijkl\u{FFFD}", "length", 24, "from character 6 of the content"),
            // Done at 12 tokens, and not at 24.
            ("abcdef|gh", "stop", 12, "from character 2 of the content"),
        ] {
            let says = from(&whole, &answered(other, finish, limit));
            assert!(says.starts_with(place), "{other:?} {finish:?} {limit}: {says}");
            let piece = Answer { in_order: false, ..whole.clone() };
            if limit == 24 {
                assert!(piece.departs(&answered(other, finish, limit)).is_some(), "in one piece, against {other:?} {finish:?} {limit}");
            }
        }
        let says = from(&whole, &answered("abc|def", "length", 12));
        assert_eq!(says, "from character 3 of the reasoning: \"def\" then, \"\" now (max_tokens 24 and 12)");
    }

    #[test]
    fn every_answer_is_held_against_all_the_earlier_ones_to_its_request() {
        let l = Ledger::new();
        let so_far = || (l.compared.load(Ordering::Relaxed), l.differing.load(Ordering::Relaxed), l.inner.lock().unwrap().violations);
        l.hold(7, "turn", answered("abc", "length", 12), |_| None);
        assert_eq!(so_far(), (0, 0, 0), "there was nothing to hold it against");
        l.hold(7, "short", answered("abcdef|gh", "length", 24), |_| None);
        l.hold(7, "turn", answered("abc", "length", 12), |_| None);
        l.hold(7, "cancel", answered("a", "", 200), |_| None);
        l.hold(7, "cancel", answered("abcdef|ghij", "", 200), |_| None);
        l.hold(8, "short", answered("xyz", "length", 24), |_| None);
        assert_eq!(so_far(), (4, 0, 0));
        assert_eq!(l.answer(7, 24).map(|a| a.content()), Some("gh".into()));
        assert!(l.answer(7, 200).is_some_and(|a| a.content() == "ghij") && l.answer(9, 24).is_none(), "of those that were left the longest");
        // Another one is a violation, and does not become what the next are held against.
        l.hold(7, "short", answered("abcdef|gx", "length", 24), |_| None);
        l.hold(7, "turn", answered("abd", "length", 12), |_| None);
        l.hold(7, "short", answered("abcdef|gh", "length", 24), |_| None);
        assert_eq!(so_far(), (7, 2, 2));
        let i = l.inner.lock().unwrap();
        assert!(
            i.violation_lines[0].starts_with("short: the same request answered differently from character 1 of the content: \"h\""),
            "{:?}",
            i.violation_lines
        );
        assert_eq!(i.answers[&7].len(), 3, "one for each max_tokens");
    }

    #[test]
    fn what_the_cache_had_decides_between_tokens_as_likely_and_nothing_else() {
        // " gib" by a hair before "." after the mark that opens the reasoning, as a server says it.
        let token = |t: &str, p: f64| json!({"token": t, "logprob": p});
        let one = |all: &[(&str, f64)]| {
            let mut first = token(all[0].0, all[0].1);
            first["top_logprobs"] = all.iter().map(|x| token(x.0, x.1)).collect();
            first
        };
        let alone = |gap: f64, limit: u32| {
            let content =
                [one(&[("[THINK]", -0.1)]), one(&[("I", -0.1), ("It", -0.2)]), one(&[(" gib", -1.0), (".", -1.0 - gap), (" g", -9.0)]), one(&[("ber", -0.1)])];
            let choice = json!({"message": {"reasoning": "I gibber", "content": ""}, "finish_reason": "length", "logprobs": {"content": content}});
            Alone::of(&json!({"choices": [choice]}), limit).unwrap()
        };
        let other = |text: &str| answered(text, "length", 4);
        for (text, near, far) in [
            ("I gibber", true, true),
            // As likely, and then its own way.
            ("I. Should", true, false),
            // Not at that token, at one that the server did not name, and one that ends where nothing says so.
            ("It gibber", true, true),
            ("I should", false, false),
            ("Oh", false, false),
            ("", false, false),
        ] {
            assert_eq!((alone(0.02, 4).allows(&other(text)), alone(0.6, 4).allows(&other(text))), (near, far), "{text:?}");
        }
        assert!(!alone(0.02, 4).allows(&answered("I", "stop", 4)), "a model that was done is not cut");
        assert!(alone(0.02, 4).allows(&answered("I", "length", 2)) && alone(0.02, 4).allows(&answered("I gibberish", "length", 9)));
        assert!(Alone::of(&json!({"choices": [{"message": {"content": "I"}, "logprobs": null}]}), 4).is_none());

        let so_far = |l: &Ledger| [&l.compared, &l.differing, &l.undecided].map(|n| n.load(Ordering::Relaxed));
        let with = |cached: bool, text: &str| Answer { cached, ..other(text) };
        for (cached, gap, counts) in [(true, 0.02, [1, 0, 1]), (true, 0.6, [1, 1, 0]), (false, 0.02, [1, 1, 0])] {
            let l = Ledger::new();
            l.hold(7, "turn", with(false, "I gibber"), |_| panic!("nothing differs"));
            l.hold(7, "turn", with(cached, "I. Should"), |n| Some(alone(gap, n)));
            assert_eq!(so_far(&l), counts, "{cached} {gap}");
            assert_eq!(l.inner.lock().unwrap().violations, counts[1]);
        }
        // The same of tokens in-process.
        let one = |token: u32, instead: u32, gap: f32| TokenLogprobs { token, logprob: -1.0, top: vec![(token, -1.0), (instead, -1.0 - gap)] };
        for (cached, gap, out, counts) in
            [(true, 0.02, [1, 9, 4], [1, 0, 1]), (true, 0.6, [1, 9, 4], [1, 1, 0]), (true, 0.02, [1, 8, 3], [1, 1, 0]), (false, 0.02, [1, 9, 4], [1, 1, 0])]
        {
            let l = Ledger::new();
            l.reference_or(7, "turn", (&[1, 2, 3], false), |_| panic!("nothing differs"));
            let kept = l.reference_or(7, "turn", (&out, cached), |n| Some([one(1, 5, 0.0), one(2, 9, gap), one(3, 5, 0.0)][..n].to_vec()));
            assert_eq!((kept, so_far(&l)), (vec![1, 2, 3], counts), "{cached} {gap} {out:?}");
        }
    }
    #[test]
    fn only_the_first_lines_are_kept_and_every_one_is_counted() {
        let l = Ledger::new();
        for n in 0..LINES_KEPT + 30 {
            l.check(false, || format!("violation {n}"));
            l.error(format!("error {n}"));
        }
        let i = l.inner.lock().unwrap();
        assert_eq!(
            (i.violations as usize, i.violation_lines.len(), i.errors as usize, i.error_lines.len()),
            (LINES_KEPT + 30, LINES_KEPT, LINES_KEPT + 30, LINES_KEPT)
        );
    }

    #[test]
    fn a_request_is_identified_by_all_of_its_parts() {
        let k = key_of(&[&[1, 2, 3], &[0, 7]]);
        assert_eq!(k, key_of(&[&[1, 2, 3], &[0, 7]]));
        for other in [key_of(&[&[1, 2], &[3, 0, 7]]), key_of(&[&[1, 2, 3], &[0, 8]]), key_of(&[&[1, 2, 3, 0, 7]]), key_of(&[&[1, 2, 3], &[0, 7], &[]])] {
            assert_ne!(k, other);
        }
    }

    #[test]
    fn the_schedules_cover_every_scenario_of_their_target() {
        let has = |cycle: &[Kind], k: Kind| cycle.contains(&k);
        for k in [Kind::Short, Kind::Long, Kind::Sampled, Kind::Turn, Kind::Stop, Kind::Cancel, Kind::Drop, Kind::Burst] {
            assert!(has(&LOCAL_CYCLE, k), "{k:?}");
        }
        for k in [Kind::Short, Kind::Long, Kind::Sampled, Kind::Turn, Kind::Stop, Kind::Cancel, Kind::Tools, Kind::Plain] {
            assert!(has(&REMOTE_CYCLE, k), "{k:?}");
        }
        assert!(!has(&LOCAL_CYCLE, Kind::Tools) && !has(&REMOTE_CYCLE, Kind::Burst));
    }

    const MIB: u64 = 1 << 20;

    /// A soak of 1,800 s by a process of 2,000 MiB on a machine with 51,200 MiB available: what the
    /// process gained by halfway and by the end, and what the machine lost beside it by the end, in MiB.
    fn memory(halfway: u64, end: u64, beside: i64) -> Memory {
        let sample = |t: f64, gained: u64, beside: i64| Sample {
            t,
            rss_anon: Some((2_000 + gained) * MIB),
            mem_available: Some((51_200 - gained as i64 - beside) as u64 * MIB),
            ..Sample::default()
        };
        Memory::of(&[sample(0.0, 0, 0), sample(5.0, halfway, 0), sample(900.0, halfway, 0), sample(1800.1, end, beside)], 1800.0)
    }

    /// The memory clause on this target, with a start-up plan of 11,700 MiB of state.
    fn clause(info: &TargetInfo, m: &Memory) -> Gate {
        Gate::new("G-S1", "soak", memory_clause(m, growth_limit(info, Some(11_700 * MIB), m.first), &info.withheld(vec![])))
    }

    #[test]
    fn memory_is_watched_from_both_sides() {
        let m = memory(100, 120, 30);
        let mib = |b: Option<i64>| b.map(|b| b / MIB as i64);
        assert_eq!((mib(m.gained), mib(m.gained_late)), (Some(120), Some(20)));
        assert_eq!((mib(m.machine), mib(m.machine_late), mib(m.beside_late())), (Some(-150), Some(-50), Some(30)));
        // What the process gave back is not lost to the machine, and its peak still counts.
        let back = memory(300, 100, 0);
        assert_eq!((mib(back.gained), mib(back.gained_late), mib(back.beside_late())), (Some(300), Some(-200), Some(0)));
        assert_eq!(back.notes(None)[0], "anonymous memory: +300.0 MiB at its peak since the first request, -200.0 MiB over the second half");
        // A target that says nothing of its memory, and one that says only what is left (a server).
        let silent = Memory::of(&[Sample::default(), Sample { t: 2.0, ..Sample::default() }], 2.0);
        assert!(silent == Memory::default() && silent.notes(None).is_empty());
        let left = |t: f64, mib: u64| Sample { t, mem_available: Some(mib * MIB), ..Sample::default() };
        let server = Memory::of(&[left(0.0, 900), left(1.0, 800), left(2.0, 750)], 2.0);
        assert_eq!(server.notes(None), ["available on the machine: -150.0 MiB since the first request, -50.0 MiB over the second half"]);
        assert_eq!(server.beside_late(), None);
    }

    #[test]
    fn a_leak_the_size_of_the_state_fails_the_gate_on_the_device() {
        let device = TargetInfo::of_the_gates();
        let fine = clause(&device, &memory(100, 120, 30));
        assert_eq!((fine.verdict(), fine.criteria.len()), (Verdict::Pass, 3), "{}", fine.line());
        // A tenth of the state: the plan is device memory, and does not excuse what the process gained.
        let leak = clause(&device, &memory(1_010, 1_024, 0));
        assert_eq!(leak.verdict(), Verdict::Fail);
        assert!(leak.line().ends_with("FAIL (anonymous memory gained since the first request 1024 MiB ≤ 256)"), "{}", leak.line());
        // Little so far, and still growing after a quarter of an hour.
        let slow = clause(&device, &memory(100, 200, 0));
        assert!(slow.line().ends_with("FAIL (anonymous memory gained over the second half 100 MiB ≤ 64)"), "{}", slow.line());
        // The reference backend keeps its state in host memory. It held 2,000 of the 11,700 MiB at the
        // first request: using the rest is no leak, and more than the rest is one there too.
        let reference = TargetInfo { judged: false, ..TargetInfo::of_the_gates() };
        let used = clause(&reference, &memory(8_000, 9_900, 0));
        assert_eq!((used.verdict(), used.why()), (Verdict::NotJudged, Some(Why::Backend)), "{}", used.line());
        assert_eq!(clause(&reference, &memory(8_000, 10_000, 0)).verdict(), Verdict::Fail);
        assert_eq!(growth_limit(&reference, Some(64 * MIB), Some(70 * MIB)), Some(MEMORY_SLACK), "a small state is all in use from the start");
    }

    #[test]
    fn a_loss_the_process_does_not_explain_leaves_the_gate_open() {
        let device = TargetInfo::of_the_gates();
        for (beside, says) in [(8_192, "the machine lost 8192 MiB"), (-8_192, "the machine got back 8192 MiB")] {
            let g = clause(&device, &memory(100, 120, beside));
            assert!(
                g.verdict() == Verdict::NotJudged && g.line().contains(says) && g.line().contains("a leak in device memory, or another process"),
                "{}",
                g.line()
            );
        }
        // It hides no failure.
        assert_eq!(clause(&device, &memory(1_000, 1_024, 8_192)).verdict(), Verdict::Fail);
        let unseen = clause(&device, &Memory { machine_late: None, ..memory(100, 120, 0) });
        assert!(unseen.verdict() == Verdict::NotJudged && unseen.line().contains("does not say what memory it has left"), "{}", unseen.line());
        // Over HTTP nothing of the process is seen, whatever a server's metrics say.
        for m in [Memory::default(), memory(100, 120, 0), memory(1_000, 1_024, 0)] {
            let g = Gate::new("G-S1", "soak", memory_clause(&m, growth_limit(&device, None, m.first), &None));
            assert!(g.verdict() == Verdict::NotJudged && g.line().contains("the memory clause is judged in-process"), "{}", g.line());
        }
    }

    #[test]
    fn a_soak_is_judged_at_the_gates_length_and_configuration() {
        use clap::Parser;
        let off = |extra: &[&str], k: Option<u8>| {
            let argv = ["sparkplug", "bench", "--suite", "soak"].iter().chain(extra);
            let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv).command else { unreachable!() };
            off_protocol(&a, k.map(K::Fixed))
        };
        assert!(off(&["x.splug"], Some(2)).is_empty(), "the suite's defaults are the gate's protocol");
        assert!(off(&["x.splug", "--duration", "7200"], Some(2)).is_empty(), "a longer soak holds more");
        assert_eq!(off(&["x.splug", "--duration", "60"], Some(2)), ["G-S1 is a soak of 1800 s; this one ran 60 s"]);
        let lighter = off(&["x.splug", "--max-concurrency", "1", "--checkpoint-budget", "64MiB", "--max-context", "4096"], Some(2));
        assert!(lighter.len() == 1 && lighter[0].ends_with("changed --max-context, --max-concurrency, --checkpoint-budget"), "{lighter:?}");
        assert_eq!(off(&["x.splug"], Some(0)), ["the gate's soak drafts at the default K = 2, this one ran at K = 0"], "an artifact without a drafter");
        let default = crate::cli::Cli::parse_from(["sparkplug", "bench", "--suite", "soak", "x.splug"]).command;
        assert!(matches!(default, crate::cli::Command::Bench(a) if off_protocol(&a, Some(K::Auto)).is_empty()), "nor does the engine's choice change it");
        let http = off(&["--url", "http://x:1", "--max-concurrency", "4"], None);
        assert_eq!(http, ["the gate's soak has 8 client streams (--max-concurrency), this one 4", "the server does not say which K it runs"]);
    }

    #[test]
    fn an_error_fails_the_gate_anywhere_and_a_clean_short_run_proves_nothing() {
        let gate = |errors: f64, outside: Option<Why>| {
            Gate::new(
                "G-S1",
                "soak",
                vec![
                    Criterion::new("errors", errors, Cmp::AtMost, 0.0, "").withheld_if_held(outside.clone()),
                    Criterion::new("drift", 0.5, Cmp::AtMost, 2.0, "%").withheld(outside),
                ],
            )
        };
        let short = Some(Why::Protocol("60 s".into()));
        assert_eq!(gate(1.0, short.clone()).verdict(), Verdict::Fail);
        assert_eq!(gate(1.0, Some(Why::Backend)).verdict(), Verdict::Fail);
        assert_eq!(gate(0.0, short).verdict(), Verdict::NotJudged);
        assert_eq!(gate(0.0, None).verdict(), Verdict::Pass);
    }
}

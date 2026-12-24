//! `bench --suite smoothness` (API_AND_CLI.md §4): how evenly a server writes while other requests come, and what
//! its prompt cache makes of them. It needs `--url`.
//!
//! The run has a stage for each number of `--streams`. In a stage that many clients write without a pause of their
//! own, and beside them one *visitor* after the other sends a request: never-seen prompts of four lengths, the turns
//! of a conversation that grows, and a prompt whose beginning is another one each time. The next visitor comes when
//! the one before has its answer and each stream has written [`PACE`] more pieces of text on average. So a seed
//! stands for one list of requests in one order, however fast the server is, and two runs can be compared.
//!
//! A pause is the time between two pieces of text of a stream, as the client sees them arrive. What took it, how
//! many tokens the streams got each, and why the cache lost what it had known is the server's to say: it is the
//! difference of its `/metrics` from the beginning of a stage to its end.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use sparkplug_core::telemetry::{CacheOutcome, Quantiles};

use super::report::{num, Section, Table};
use super::soak::words_text;
use super::target::{self, Pass, Remote};
use super::{k, Rng};
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, UNCLASSIFIED};

/// Words of the prompt of a stream, and the tokens of its answers. The stream hangs up when the stage is over.
const WRITER_WORDS: usize = 64;
const WRITER_NEW: u64 = 4096;
/// Pieces of text of each stream between two visitors.
const PACE: u64 = 32;
/// Words of the never-seen prompts. Each length comes twice.
const NEW_WORDS: [usize; 4] = [256, 1024, 4096, 8192];
/// The conversation that grows: words of its first turn, of each later one, and how many there are.
const FIRST_WORDS: usize = 512;
const TURN_WORDS: usize = 64;
const TURNS: usize = 6;
/// The prompt whose beginning changes: the words that stay before the change, those that change and those after it.
const EDITED_WORDS: [usize; 3] = [128, 8, 1024];
const EDITS: usize = 4;
/// On a server with less context than this, in tokens, all texts are shorter in proportion: the longest prompt takes
/// an eighth of the context if a word is a token.
const FULL_CONTEXT: u64 = 65_536;
/// Tokens of an answer to a visitor.
const VISITOR_NEW: u32 = 32;
/// A server works the causes out of a record of its last steps when its page is read, so it is read this often.
const LOOK: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    New,
    Turn,
    Edited,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::New, Kind::Turn, Kind::Edited];

    fn name(self) -> &'static str {
        match self {
            Kind::New => "new",
            Kind::Turn => "turn",
            Kind::Edited => "edited",
        }
    }
}

/// A request that comes while the streams write.
#[derive(Debug, Clone, PartialEq)]
struct Visitor {
    kind: Kind,
    /// What it adds to the messages before it, if it is a turn, else all it says.
    says: String,
}

/// Words of a text of this many on a server with this context, if it says: in proportion below [`FULL_CONTEXT`].
fn scaled(words: usize, context: Option<u64>) -> usize {
    let context = context.map_or(FULL_CONTEXT, |c| c.min(FULL_CONTEXT));
    ((words as u64 * context / FULL_CONTEXT) as usize).max(1)
}

/// The visitors of a stage in their order, for a server with this context.
fn visitors(seed: u64, streams: u32, context: Option<u64>) -> Vec<Visitor> {
    let mut rng = Rng::new(seed ^ (u64::from(streams) << 32));
    let mut new = [NEW_WORDS, NEW_WORDS].concat();
    let mut order = [vec![Kind::New; new.len()], vec![Kind::Turn; TURNS], vec![Kind::Edited; EDITS]].concat();
    rng.shuffle(&mut new);
    rng.shuffle(&mut order);
    let mut text = |words| words_text(rng.next(), scaled(words, context));
    let [before, _, after] = EDITED_WORDS.map(&mut text);
    let (mut new, mut turns) = (new.into_iter(), [FIRST_WORDS].into_iter().chain([TURN_WORDS; TURNS - 1]));
    let says = |kind| match kind {
        Kind::New => new.next().map(&mut text),
        Kind::Turn => turns.next().map(&mut text),
        Kind::Edited => Some(format!("{before} {} {after}", text(EDITED_WORDS[1]))),
    };
    order.iter().copied().zip(order.iter().copied().filter_map(says)).map(|(kind, says)| Visitor { kind, says }).collect()
}

/// What became of a visitor.
#[derive(Debug, Clone)]
struct Visit {
    kind: Kind,
    pass: Pass,
}

impl Visit {
    fn outcome(&self) -> CacheOutcome {
        let (prompt, cached) = (self.pass.prompt_tokens, self.pass.cached_tokens);
        // The last token of a prompt is always read.
        CacheOutcome::classify(cached, if cached + 1 >= prompt { prompt } else { cached }, prompt)
    }
}

/// A stage while it runs.
struct Stage<'a> {
    r: &'a Remote,
    a: &'a BenchArgs,
    streams: u32,
    seed: u64,
    /// Streams that have begun to write.
    writing: AtomicUsize,
    /// When all of them had.
    from: OnceLock<Instant>,
    /// Pieces of text since then.
    pieces: AtomicU64,
    over: AtomicBool,
    failed: Mutex<Option<Fail>>,
}

impl Stage<'_> {
    fn body(&self, messages: &Value, max_tokens: u64) -> Value {
        json!({"model": self.r.model, "messages": messages, "max_tokens": max_tokens, "temperature": self.a.temperature, "seed": self.seed,
               "ignore_eos": true})
    }

    /// One stream. Returns the pauses between its pieces of text, in µs, and how many of these there were.
    fn write(&self, stream: u32) -> Result<(Vec<u64>, u64)> {
        let mut rng = Rng::new(self.seed ^ (u64::from(self.streams) << 32) ^ (u64::from(stream + 1) << 40));
        let max_tokens = self.r.max_context.map_or(WRITER_NEW, |c| WRITER_NEW.min(c / 2));
        let (mut pauses, mut pieces, mut begun) = (vec![], 0, false);
        while !self.over.load(Ordering::SeqCst) {
            let messages = json!([{"role": "user", "content": words_text(rng.next(), scaled(WRITER_WORDS, self.r.max_context))}]);
            let mut last = None::<Instant>;
            target::stream_remote(self.r, self.body(&messages, max_tokens), &mut |_, at| {
                if self.over.load(Ordering::SeqCst) {
                    return false;
                }
                if !std::mem::replace(&mut begun, true) {
                    self.writing.fetch_add(1, Ordering::SeqCst);
                }
                if let Some(from) = self.from.get() {
                    pauses.extend(last.filter(|last| last >= from).map(|last| at.duration_since(last).as_micros() as u64));
                    pieces += 1;
                    self.pieces.fetch_add(1, Ordering::SeqCst);
                }
                last = Some(at);
                true
            })?;
        }
        Ok((pauses, pieces))
    }

    /// Waits until the streams have come so far.
    fn wait(&self, done: impl Fn() -> bool) -> Result<()> {
        let since = Instant::now();
        while !done() {
            if let Some(f) = self.failed.lock().unwrap().take() {
                return Err(f);
            }
            if since.elapsed() > self.r.timeout {
                let why = format!("bench --url {}: {} streams do not write for {} s", self.r.ep.url(), self.streams, self.r.timeout.as_secs());
                return Err(Fail::new(UNCLASSIFIED, why));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }

    /// Waits for as much text as there is between two visitors.
    fn pace(&self) -> Result<()> {
        let enough = self.pieces.load(Ordering::SeqCst) + PACE * u64::from(self.streams);
        self.wait(|| self.pieces.load(Ordering::SeqCst) >= enough)
    }

    fn visit(&self, v: Visitor, conversation: &mut Vec<Value>) -> Result<Visit> {
        let mut alone = vec![];
        let messages = if v.kind == Kind::Turn { conversation } else { &mut alone };
        messages.push(json!({"role": "user", "content": v.says}));
        let mut answer = String::new();
        let body = self.body(&json!(messages), VISITOR_NEW.into());
        let pass = target::stream_remote(self.r, body, &mut |delta, _| {
            answer.push_str(delta["content"].as_str().unwrap_or(""));
            true
        })?;
        messages.push(json!({"role": "assistant", "content": answer}));
        Ok(Visit { kind: v.kind, pass })
    }

    /// The visitors, one after the other, the seconds that took, and the server's page before the first and after the last.
    fn receive(&self, visitors: Vec<Visitor>) -> Result<(Vec<Visit>, f64, [Option<String>; 2])> {
        self.wait(|| self.writing.load(Ordering::SeqCst) == self.streams as usize)?;
        let before = self.r.metrics();
        let from = *self.from.get_or_init(Instant::now);
        let (mut visits, mut conversation) = (vec![], vec![]);
        for v in visitors {
            self.pace()?;
            visits.push(self.visit(v, &mut conversation)?);
        }
        // What the last one held up ends in the stage too.
        self.pace()?;
        Ok((visits, from.elapsed().as_secs_f64(), [before, self.r.metrics()]))
    }

    fn look(&self) {
        let mut last = Instant::now();
        while !self.over.load(Ordering::SeqCst) {
            if last.elapsed() >= LOOK {
                self.r.metrics();
                last = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn run(self) -> Result<Measured> {
        let visitors = visitors(self.seed, self.streams, self.r.max_context);
        let stage = &self;
        let (received, wrote) = std::thread::scope(|s| {
            let write = |stream| {
                move || {
                    stage.write(stream).map_err(|f| {
                        stage.failed.lock().unwrap().get_or_insert(f);
                    })
                }
            };
            let streams: Vec<_> = (0..stage.streams).map(|stream| s.spawn(write(stream))).collect();
            s.spawn(|| stage.look());
            let received = stage.receive(visitors);
            stage.over.store(true, Ordering::SeqCst);
            (received, streams.into_iter().map(|t| t.join().expect("a stream does not panic")).collect::<Vec<_>>())
        });
        let (visits, seconds, [before, after]) = received?;
        if let Some(f) = self.failed.into_inner().unwrap() {
            return Err(f);
        }
        let (pauses, pieces): (Vec<_>, Vec<_>) = wrote.into_iter().flatten().unzip();
        let told = before.zip(after).and_then(|(before, after)| Told::between(&before, &after));
        Ok(Measured { streams: self.streams, seconds, pauses: Quantiles::of(&pauses.concat()), pieces, visits, told })
    }
}

/// The value of each series of `name`, by its one label and in the order of the page.
fn by_label(page: &str, name: &str) -> Vec<(String, f64)> {
    let value = |line: &str| {
        let (label, value) = line.strip_prefix("sparkplug_")?.strip_prefix(name)?.strip_prefix('{')?.split_once("} ")?;
        Some((label.split('"').nth(1)?.to_string(), value.trim().parse().ok()?))
    };
    page.lines().filter_map(value).collect()
}

/// What a server's `/metrics` say of a stage.
#[derive(Debug, Clone, PartialEq)]
struct Told {
    /// Long pauses, and the seconds that the streams lost in them, by cause.
    pauses: Vec<(String, f64)>,
    lost: Vec<(String, f64)>,
    /// Steps that the server forgot before its page was read.
    missed: f64,
    /// Seconds between two pieces of text, summed over all streams: the time they wrote.
    wrote: f64,
    tokens_per_piece: f64,
    /// Windows of ten seconds in which streams were compared, and the mean of slowest ÷ median in them.
    fairness: Option<(f64, f64)>,
    /// Requests that read again what the cache had known, and the tokens that were read, by reason.
    losses: Vec<(String, f64)>,
    read: Vec<(String, f64)>,
}

impl Told {
    /// `None` for a server that does not record its streams, or not any more.
    fn between(before: &str, after: &str) -> Option<Told> {
        let count = |name: &str| -> Vec<(String, f64)> {
            let earlier = by_label(before, name);
            let since = |(label, now): (String, f64)| {
                let was = earlier.iter().find(|(l, _)| *l == label).map_or(0.0, |(_, v)| *v);
                (label, (now - was).max(0.0))
            };
            by_label(after, name).into_iter().map(since).collect()
        };
        let sum = |name: &str| count(name).iter().map(|(_, v)| v).sum::<f64>();
        let (gaps, windows) = (sum("stream_gap_seconds_count"), sum("stream_fairness_ratio_count"));
        let missed = "sparkplug_stream_pause_spans_missed_total";
        (gaps > 0.0).then(|| Told {
            pauses: count("stream_pauses_total"),
            lost: count("stream_pause_lost_seconds_total"),
            missed: target::metric(after, missed).unwrap_or(0.0) - target::metric(before, missed).unwrap_or(0.0),
            wrote: sum("stream_gap_seconds_sum"),
            tokens_per_piece: sum("stream_piece_tokens_total") / gaps,
            fairness: (windows > 0.0).then(|| (windows, sum("stream_fairness_ratio_sum") / windows)),
            losses: count("prefix_cache_losses_total"),
            read: count("prefix_cache_read_tokens_total"),
        })
    }

    /// Of the time that the streams wrote, in percent.
    fn share(&self, lost: f64) -> f64 {
        100.0 * lost / self.wrote
    }

    fn lost_in_all(&self) -> f64 {
        self.lost.iter().map(|(_, s)| s).sum()
    }

    fn to_json(&self) -> Value {
        let object = |v: &[(String, f64)]| v.iter().map(|(name, n)| (name.clone(), json!(n))).collect::<Map<_, _>>();
        let shares: Vec<_> = self.lost.iter().map(|(cause, s)| (cause.clone(), self.share(*s))).collect();
        json!({"long_pauses": object(&self.pauses), "lost_s": object(&self.lost), "lost_pct": object(&shares), "written_s": self.wrote,
               "spans_missed": self.missed, "tokens_per_piece": self.tokens_per_piece,
               "fairness": self.fairness.map(|(windows, mean)| json!({"windows": windows, "mean": mean})),
               "losses": object(&self.losses), "read_tokens": object(&self.read)})
    }
}

/// A stage that is over.
struct Measured {
    streams: u32,
    seconds: f64,
    /// Between two pieces of text of a stream, µs.
    pauses: Quantiles,
    /// Pieces that each stream got.
    pieces: Vec<u64>,
    visits: Vec<Visit>,
    told: Option<Told>,
}

/// The least ÷ the median, which of an even number is the mean of the middle two.
fn least_of_median(pieces: &[u64]) -> Option<f64> {
    let v: Vec<f64> = pieces.iter().map(|&n| n as f64).collect();
    super::min_median_max(&v).filter(|_| v.len() > 1).map(|(least, median, _)| least / median)
}

impl Measured {
    /// Requests, prompt tokens and cached tokens of a kind of visitor.
    fn cache(&self, kind: Kind) -> [u64; 3] {
        let of = self.visits.iter().filter(|v| v.kind == kind);
        of.fold([0; 3], |[n, prompt, cached], v| [n + 1, prompt + v.pass.prompt_tokens, cached + v.pass.cached_tokens])
    }

    fn cached_ratio(&self) -> f64 {
        let [_, prompt, cached] = Kind::ALL.iter().fold([0; 3], |sum, k| std::array::from_fn(|i| sum[i] + self.cache(*k)[i]));
        cached as f64 / prompt.max(1) as f64
    }

    /// Time to the first text by what the cache had of the prompt, µs.
    fn first_text(&self) -> Vec<(&'static str, Quantiles)> {
        let of = |o: CacheOutcome| self.visits.iter().filter(move |v| v.outcome() == o).map(|v| (v.pass.ttft_s * 1e6) as u64).collect::<Vec<_>>();
        CacheOutcome::ALL.iter().map(|o| (o.name(), Quantiles::of(&of(*o)))).filter(|(_, q)| q.count > 0).collect()
    }

    fn to_json(&self) -> Value {
        let visit = |v: &Visit| {
            json!({"kind": v.kind.name(), "cache": v.outcome().name(), "prompt_tokens": v.pass.prompt_tokens, "cached_tokens": v.pass.cached_tokens,
                   "ttft_s": v.pass.ttft_s, "total_s": v.pass.total_s})
        };
        let cache = |k: &Kind| {
            let [requests, prompt, cached] = self.cache(*k);
            (k.name().to_string(), json!({"requests": requests, "prompt_tokens": prompt, "cached_tokens": cached}))
        };
        let first: Map<_, _> = self.first_text().iter().map(|(o, q)| (o.to_string(), target::quantiles_json(q))).collect();
        json!({"streams": self.streams, "seconds": self.seconds, "pause_us": target::quantiles_json(&self.pauses), "pieces": self.pieces,
               "pieces_least_of_median": least_of_median(&self.pieces), "cached_ratio": self.cached_ratio(),
               "cache": Kind::ALL.iter().map(cache).collect::<Map<_, _>>(), "ttft_us": first, "visitors": self.visits.iter().map(visit).collect::<Vec<_>>(),
               "server": self.told.as_ref().map(Told::to_json)})
    }

    fn metrics(&self, s: &mut Section) {
        let mut metric = |name: &str, value: f64| s.metric(&format!("c{}.{name}", self.streams), value);
        let ms = |us: u64| us as f64 / 1e3;
        for (name, us) in [("p50", self.pauses.p50), ("p95", self.pauses.p95), ("p99", self.pauses.p99), ("max", self.pauses.max)] {
            metric(&format!("pause_{name}_ms"), ms(us));
        }
        metric("pieces_least_of_median", least_of_median(&self.pieces).unwrap_or(f64::NAN));
        metric("cached_ratio", self.cached_ratio());
        for (outcome, q) in self.first_text() {
            metric(&format!("ttft_{outcome}_p50_ms"), ms(q.p50));
            metric(&format!("ttft_{outcome}_max_ms"), ms(q.max));
        }
        let Some(told) = &self.told else { return };
        metric("fairness", told.fairness.map_or(f64::NAN, |(_, mean)| mean));
        metric("lost_pct", told.share(told.lost_in_all()));
        told.lost.iter().for_each(|(cause, lost)| metric(&format!("lost_pct.{cause}"), told.share(*lost)));
        told.read.iter().for_each(|(reason, tokens)| metric(&format!("read_tokens.{reason}"), *tokens));
    }
}

/// The five tables of a report, each with all stages.
fn tables(stages: &[Measured]) -> Vec<Table> {
    let ms = |us: u64| format!("{:.1}", us as f64 / 1e3);
    let or_none = |v: Option<f64>| v.map_or("—".to_string(), |v| format!("{v:.3}"));
    let mut pauses = Table::new(
        "Pauses between two pieces of text of a stream",
        &["streams", "seconds", "pauses", "p50_ms", "p95_ms", "p99_ms", "max_ms", "fairness", "pieces_least_of_median", "tokens_per_piece"],
    );
    let mut lost = Table::new("Time that the streams lost in long pauses", &["streams", "cause", "pauses", "lost_s", "% of the time they wrote"]);
    let mut cache = Table::new("Prompts that came meanwhile", &["streams", "prompt", "requests", "prompt_tokens", "cached_tokens", "cached %"]);
    let mut first = Table::new("Time to the first text, by what the cache had of the prompt", &["streams", "cache", "requests", "p50_ms", "p95_ms", "max_ms"]);
    let mut read = Table::new("Prompt tokens that were read, by why", &["streams", "reason", "requests", "tokens"]);
    for m in stages {
        let (streams, q, told) = (m.streams.to_string(), &m.pauses, m.told.as_ref());
        pauses.push(vec![
            streams.clone(),
            format!("{:.1}", m.seconds),
            q.count.to_string(),
            ms(q.p50),
            ms(q.p95),
            ms(q.p99),
            ms(q.max),
            or_none(told.and_then(|t| t.fairness).map(|(_, mean)| mean)),
            or_none(least_of_median(&m.pieces)),
            or_none(told.map(|t| t.tokens_per_piece)),
        ]);
        for kind in Kind::ALL {
            let [requests, prompt, cached] = m.cache(kind);
            let percent = 100.0 * cached as f64 / prompt.max(1) as f64;
            cache.push(vec![streams.clone(), kind.name().into(), requests.to_string(), prompt.to_string(), cached.to_string(), format!("{percent:.1}")]);
        }
        for (outcome, q) in m.first_text() {
            first.push(vec![streams.clone(), outcome.into(), q.count.to_string(), ms(q.p50), ms(q.p95), ms(q.max)]);
        }
        let Some(told) = told else { continue };
        for (cause, seconds) in &told.lost {
            let pauses = told.pauses.iter().find(|(c, _)| c == cause).map_or(0.0, |(_, n)| *n);
            if pauses > 0.0 || *seconds > 0.0 {
                lost.push(vec![streams.clone(), cause.clone(), num(pauses), format!("{seconds:.3}"), format!("{:.2}", told.share(*seconds))]);
            }
        }
        lost.push(vec![
            streams.clone(),
            "all".into(),
            num(told.pauses.iter().map(|(_, n)| n).sum()),
            format!("{:.3}", told.lost_in_all()),
            format!("{:.2}", told.share(told.lost_in_all())),
        ]);
        for (reason, tokens) in told.read.iter().filter(|(_, tokens)| *tokens > 0.0) {
            let requests = told.losses.iter().find(|(r, _)| r == reason).map_or("—".into(), |(_, n)| num(*n));
            read.push(vec![streams.clone(), reason.clone(), requests, num(*tokens)]);
        }
    }
    [pauses, lost, cache, first, read].into_iter().filter(|t| !t.rows.is_empty()).collect()
}

/// What a reader has to know of these numbers.
fn notes(stages: &[Measured], context: Option<u64>) -> Vec<String> {
    let mut notes = vec![];
    let new =
        |known: bool| stages.iter().flat_map(|m| &m.visits).filter(move |v| v.kind == Kind::New && (!known || 2 * v.pass.cached_tokens > v.pass.prompt_tokens));
    if new(true).count() > 0 {
        notes.push(format!(
            "the server knew {} of the {} new prompts: a run with this seed has been there before. Start the server again, or take another seed (--seeds)",
            new(true).count(),
            new(false).count()
        ));
    }
    if let Some(context) = context.filter(|&c| c < FULL_CONTEXT) {
        notes.push(format!("the server's context is {context} tokens and not {FULL_CONTEXT} or more: every prompt is shorter in proportion"));
    }
    if stages.iter().any(|m| m.told.is_none()) {
        notes.push("the server does not say what its streams waited for: its /metrics have no sparkplug_stream_gap_seconds that moves".into());
    }
    let missed: f64 = stages.iter().filter_map(|m| m.told.as_ref()).map(|t| t.missed).sum();
    if missed > 0.0 {
        notes.push(format!("the server forgot {} spans before its page was read: long pauses among them are not in the table", num(missed)));
    }
    notes
}

/// Waits until the server has noticed that the streams of a stage hung up, where it says how many it runs.
fn settle(r: &Remote) {
    let since = Instant::now();
    while since.elapsed() < Duration::from_secs(30) {
        let health = r.ep.get("/healthz", Duration::from_secs(10)).ok().and_then(|h| serde_json::from_slice::<Value>(&h.body).ok());
        if health.is_none_or(|h| h["active"].as_u64().unwrap_or(0) == 0) {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

pub fn run(a: &BenchArgs) -> Result<Section> {
    if a.url.is_none() {
        return Err(Fail::usage("bench --suite smoothness measures a running server: it needs --url"));
    }
    let r = Remote::connect(a)?;
    let most = a.streams.iter().copied().max().unwrap_or(0);
    if let Some(at_once) = r.max_concurrency.filter(|&n| n <= u64::from(most)) {
        return Err(Fail::usage(format!(
            "bench --suite smoothness: {} decodes {at_once} requests at once, and {most} streams beside a new prompt are {}. \
             Start it with --max-concurrency {}, or ask for fewer (--streams)",
            r.ep.url(),
            most + 1,
            most + 1
        )));
    }
    let (before, seed, mut stages) = (r.metrics(), a.seeds[0], vec![]);
    for &streams in &a.streams {
        let stage = Stage {
            r: &r,
            a,
            streams,
            seed,
            writing: AtomicUsize::new(0),
            from: OnceLock::new(),
            pieces: AtomicU64::new(0),
            over: AtomicBool::new(false),
            failed: Mutex::new(None),
        };
        stages.push(stage.run().map_err(super::during(&format!("{streams} streams")))?);
        settle(&r);
    }
    let after = r.metrics();
    let drafts = target::drafts_between(before.as_deref(), after.as_deref());
    let mut s =
        Section { name: "smoothness".into(), target: r.info.clone(), mode: target::mode_between(before.as_deref(), after.as_deref()), ..Section::default() };
    s.k = k::of_run(r.k, drafts.map(|d| d.k()), most);
    let streams = a.streams.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    s.headline = format!("sparkplug bench · suite smoothness · {} · mode {} · k {} · streams {streams} · seed {seed}", r.info.describe(), s.mode, k::show(s.k));
    s.tables = tables(&stages);
    s.notes = notes(&stages, r.max_context);
    stages.iter().for_each(|m| m.metrics(&mut s));
    if let Some(d) = drafts {
        s.body.insert("mtp".into(), d.to_json());
    }
    s.body.insert("seed".into(), json!(seed));
    s.body.insert("max_context".into(), json!(r.max_context));
    s.body.insert("stages".into(), stages.iter().map(Measured::to_json).collect());
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(v: &Visitor) -> usize {
        v.says.split_whitespace().count()
    }

    #[test]
    fn a_seed_is_one_list_of_requests() {
        let all = visitors(42, 4, None);
        assert_eq!((all.len(), &all), (18, &visitors(42, 4, Some(131_072))));
        assert_ne!(all, visitors(43, 4, None));
        assert_ne!(all, visitors(42, 8, None), "a stage never sends the prompts of another");
        let of = |kind| all.iter().filter(move |v| v.kind == kind);
        let mut new: Vec<usize> = of(Kind::New).map(words).collect();
        new.sort_unstable();
        assert_eq!(new, [256, 256, 1024, 1024, 4096, 4096, 8192, 8192]);
        assert_eq!(of(Kind::Turn).map(words).collect::<Vec<_>>(), [512, 64, 64, 64, 64, 64]);
        // The edited ones have the first 128 words and the last 1,024 in common, and nothing between them.
        let edited: Vec<Vec<&str>> = of(Kind::Edited).map(|v| v.says.split(' ').collect()).collect();
        assert_eq!(edited.len(), 4);
        for (a, b) in edited.iter().zip(&edited[1..]) {
            assert!(a.len() == 1160 && a[..128] == b[..128] && a[128..136] != b[128..136] && a[136..] == b[136..]);
        }
        // A sixteenth of the context, a sixteenth of the words.
        let small = visitors(42, 4, Some(4096));
        assert_eq!(small.iter().zip(&all).filter(|(s, a)| s.kind == a.kind).count(), 18);
        assert_eq!(small.iter().map(words).max(), Some(512));
        assert_eq!((scaled(64, Some(100)), scaled(8192, Some(65_535))), (1, 8191));
    }

    #[test]
    fn the_outcome_of_a_visit_is_what_the_cache_had() {
        let of = |prompt_tokens, cached_tokens| Visit { kind: Kind::New, pass: Pass { prompt_tokens, cached_tokens, ..Pass::default() } }.outcome().name();
        assert_eq!([of(100, 0), of(100, 64), of(100, 99), of(100, 100)], ["miss", "continuation", "repeat", "repeat"]);
    }

    #[test]
    fn the_slowest_stream_is_held_against_the_median() {
        assert_eq!((least_of_median(&[]), least_of_median(&[7])), (None, None), "nobody to be compared with");
        assert_eq!(least_of_median(&[50, 100, 100, 200]), Some(0.5));
        assert_eq!(least_of_median(&[90, 30, 60]), Some(0.5));
    }

    /// Two looks at a page. Between them four streams wrote for 200 s in 1,000 pieces of 2.5 tokens on average.
    fn page(second: bool) -> String {
        let at = |first: f64, then: f64| if second { then } else { first };
        format!(
            "# TYPE sparkplug_stream_pauses_total counter\n\
             sparkplug_stream_pauses_total{{cause=\"prompt\"}} {}\nsparkplug_stream_pauses_total{{cause=\"unknown\"}} 3\n\
             sparkplug_stream_pause_lost_seconds_total{{cause=\"prompt\"}} {}\nsparkplug_stream_pause_lost_seconds_total{{cause=\"unknown\"}} 0.5\n\
             sparkplug_stream_pause_spans_missed_total {}\n\
             sparkplug_stream_gap_seconds_bucket{{streams=\"4\",le=\"0.05\"}} 9\n\
             sparkplug_stream_gap_seconds_sum{{streams=\"4\"}} {}\nsparkplug_stream_gap_seconds_count{{streams=\"4\"}} {}\n\
             sparkplug_stream_gap_seconds_sum{{streams=\"8\"}} {}\nsparkplug_stream_gap_seconds_count{{streams=\"8\"}} {}\n\
             sparkplug_stream_piece_tokens_total{{streams=\"4\"}} {}\nsparkplug_stream_piece_tokens_total{{streams=\"8\"}} {}\n\
             sparkplug_stream_fairness_ratio_sum{{streams=\"4\"}} {}\nsparkplug_stream_fairness_ratio_count{{streams=\"4\"}} {}\n\
             sparkplug_prefix_cache_losses_total{{reason=\"differs\"}} {}\n\
             sparkplug_prefix_cache_read_tokens_total{{reason=\"differs\"}} {}\nsparkplug_prefix_cache_read_tokens_total{{reason=\"never_seen\"}} 70\n",
            at(1.0, 9.0),
            at(0.25, 10.25),
            at(0.0, 12.0),
            at(5.0, 155.0),
            at(100.0, 900.0),
            at(1.0, 51.0),
            at(10.0, 210.0),
            at(300.0, 2_300.0),
            at(20.0, 520.0),
            at(0.9, 3.3),
            at(1.0, 4.0),
            at(2.0, 5.0),
            at(40.0, 1_064.0),
        )
    }

    #[test]
    fn what_a_server_says_of_a_stage_is_the_difference_of_two_pages() {
        let told = Told::between(&page(false), &page(true)).unwrap();
        let named = |name: &str, n: f64| (name.to_string(), n);
        assert_eq!(told.pauses, [named("prompt", 8.0), named("unknown", 0.0)]);
        assert_eq!(told.lost, [named("prompt", 10.0), named("unknown", 0.0)]);
        assert_eq!((told.missed, told.wrote, told.tokens_per_piece), (12.0, 200.0, 2.5));
        // 10 s of 200.
        assert_eq!((told.lost_in_all(), told.share(10.0)), (10.0, 5.0));
        let (windows, mean) = told.fairness.unwrap();
        assert!(windows == 3.0 && (mean - 0.8).abs() < 1e-9, "{mean}");
        assert_eq!((told.losses, told.read), (vec![named("differs", 3.0)], vec![named("differs", 1024.0), named("never_seen", 0.0)]));
        // Nothing moved, or no such series: a server without telemetry, or another one.
        assert_eq!((Told::between(&page(true), &page(true)), Told::between("", "sparkplug_other 1\n")), (None, None));
    }
}

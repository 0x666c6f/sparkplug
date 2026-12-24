//! The table of requests, from their spans: who waits, who runs, how the last ones went.
//!
//! The first span of a request opens a row and its last one closes it. When spans were lost, or the engine does not write that last
//! span, the engine's own count of its requests says that a row is left over, and its log how the request ended.
use std::collections::{BTreeMap, VecDeque};

use sparkplug_core::telemetry::{CacheOutcome, DraftSource, Ending, LossNote, Mode};

use crate::dist::dist;
use crate::events::{Event, Step, What, CONSTRAINED, IGNORE_EOS, LOGPROBS, STREAM};
use crate::pauses::Worst;
use crate::rates::SECOND;
use crate::schema::{Dist, Loss, Phase, Request, SlotUse};

/// Open rows in a frame, and rows that the engine is asked about in one second.
const SHOWN: usize = 64;
/// Open rows at all. Of more, those that wait are not listed before it is their turn: then there is a place for each slot besides.
const OPEN: usize = 4096;
/// Finished requests that are kept, and how many of them may be refused ones: a client that tries again and again must not push out
/// everything else.
const RECENT: usize = 256;
const REFUSED: usize = 64;
/// Times between tokens that a row keeps, the last ones.
const GAPS: usize = 4096;
/// Points of a row's output over time, and the least time between two: they cover the two seconds of its rate.
const POINTS: usize = 128;
const POINT_EVERY: u64 = 20_000;
/// A stream that takes no step for this long while others do has a client that does not read.
const STALLED: u64 = SECOND;
/// First tokens and answers whose times are kept, for this long.
const WAITS: usize = 4096;
const WAITS_S: u64 = 300;

/// The course of one answer. Reused, because a new one for every request would be 18 kB each.
struct Trail {
    gaps: Vec<u32>,
    next: usize,
    points: VecDeque<(u64, u32)>,
}

impl Trail {
    fn new() -> Trail {
        Trail { gaps: Vec::with_capacity(GAPS), next: 0, points: VecDeque::with_capacity(POINTS) }
    }

    fn clear(&mut self) {
        self.gaps.clear();
        self.points.clear();
        self.next = 0;
    }

    fn gap(&mut self, us: u32) {
        if self.gaps.len() < GAPS {
            self.gaps.push(us);
        } else {
            self.gaps[self.next] = us;
            self.next = (self.next + 1) % GAPS;
        }
    }

    /// The newest point is always the newest step. It stays once it is far enough from the one before it: steps that are shorter than
    /// that would otherwise replace each other for ever.
    fn point(&mut self, at: u64, output: u32) {
        let n = self.points.len();
        if n > 1 && self.points[n - 1].0 < self.points[n - 2].0 + POINT_EVERY {
            self.points.pop_back();
        } else if n == POINTS {
            self.points.pop_front();
        }
        self.points.push_back((at, output));
    }

    /// Tokens per second over the two seconds before `until`.
    fn rate(&self, until: u64) -> Option<f64> {
        let last = self.points.back()?;
        let until = until.max(last.0);
        let first = self.points.iter().find(|p| p.0 + 2 * SECOND >= until).unwrap_or(last);
        let (tokens, time) = (last.1.saturating_sub(first.1), until.saturating_sub(first.0));
        match time {
            0 => None,
            _ if first.0 == last.0 => Some(0.0),
            _ => Some(tokens as f64 * SECOND as f64 / time as f64),
        }
    }
}

struct Row {
    id: u64,
    phase: Phase,
    slot: Option<u32>,
    mode: Mode,
    cache: Option<CacheOutcome>,
    loss: Option<LossNote>,
    flags: u64,
    prompt: u32,
    cached: u32,
    /// Position reached in the prompt.
    reached: u32,
    max_new: u32,
    k: u32,
    output: u32,
    /// Tokens that were seen, which are fewer after a loss.
    counted: u32,
    /// Without the forced drafts, as in the figure of the whole server.
    drafted: u32,
    accepted: u32,
    steps: u32,
    /// Positions that its slot holds.
    positions: u32,
    /// When it came. Until a span has told that, only since when it is known: after a loss a row may begin in the middle.
    submitted: u64,
    came: bool,
    admitted: Option<u64>,
    first: Option<u64>,
    /// End of its last token, and whether spans were lost since: then it may have had others.
    last: u64,
    unsure: bool,
    /// Its last sign of life.
    seen: u64,
    restore: u64,
    prefill: u64,
    itl_p95: Option<u32>,
    trail: Option<Trail>,
}

impl Row {
    fn new(id: u64, at: u64) -> Row {
        Row {
            id,
            phase: Phase::Queued,
            slot: None,
            mode: Mode::default(),
            cache: None,
            loss: None,
            flags: 0,
            prompt: 0,
            cached: 0,
            reached: 0,
            max_new: 0,
            k: 0,
            output: 0,
            counted: 0,
            drafted: 0,
            accepted: 0,
            steps: 0,
            positions: 0,
            submitted: at,
            came: false,
            admitted: None,
            first: None,
            last: at,
            unsure: false,
            seen: at,
            restore: 0,
            prefill: 0,
            itl_p95: None,
            trail: None,
        }
    }
}

/// What a request had to wait for, and when.
#[derive(Clone, Copy)]
struct Wait {
    at: u64,
    us: u32,
    cache: CacheOutcome,
}

/// A slot of the pool, which keeps its positions for a next turn when its request is over.
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    request: Option<u64>,
    active: bool,
    positions: u32,
}

/// Bytes that do not change while the server runs.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Sizes {
    pub kv_per_position: u64,
    pub ring_per_slot: u64,
    pub epoch_unix_us: u64,
}

impl Sizes {
    /// The time of day of a time on the engine's clock.
    fn unix_ms(&self, at: u64) -> u64 {
        self.epoch_unix_us.saturating_add(at) / 1000
    }
}

pub(crate) struct Table {
    sizes: Sizes,
    /// By their numbers, and so in the order in which they came.
    open: VecDeque<Row>,
    /// Some that wait or run may have no row: there was no place for it, or nobody saw it come.
    partial: bool,
    /// The last one that [`Table::reconcile`] has asked about, until it is through.
    asked: Option<u64>,
    recent: VecDeque<Request>,
    /// For the next call of [`Table::done`].
    done: Vec<Request>,
    slots: Vec<Slot>,
    spare: Vec<Trail>,
    first_tokens: VecDeque<Wait>,
    answers: VecDeque<Wait>,
    /// End of the last step of any stream.
    stepped: u64,
    /// Tokens of finished requests that no span told.
    missed: i64,
    restored: u64,
    /// The long pauses of the open rows.
    pub worst: Worst,
    scratch: Vec<u32>,
}

impl Table {
    pub fn new(sizes: Sizes, slots: usize) -> Table {
        Table {
            sizes,
            open: VecDeque::with_capacity(SHOWN),
            partial: false,
            asked: None,
            recent: VecDeque::with_capacity(RECENT),
            done: Vec::new(),
            slots: vec![Slot::default(); slots],
            spare: Vec::new(),
            first_tokens: VecDeque::with_capacity(WAITS),
            answers: VecDeque::with_capacity(WAITS),
            stepped: 0,
            missed: 0,
            restored: 0,
            worst: Worst::default(),
            scratch: Vec::with_capacity(GAPS),
        }
    }

    /// Takes in what happened to a request. For a token after another one: how long after.
    pub fn apply(&mut self, e: &Event) -> Option<u32> {
        if e.what == What::Tick {
            return None;
        }
        if let What::Finished { finish, tokens, cached, kv_bytes } = e.what {
            self.finish(e, finish, [tokens, cached], kv_bytes);
            return None;
        }
        let Some(i) = self.row(e) else {
            self.late(e);
            return None;
        };
        let r = &mut self.open[i];
        r.seen = r.seen.max(e.end);
        r.mode = e.mode;
        let mut gap = None;
        match e.what {
            What::Submitted { prompt, max_new, k, flags } => {
                (r.prompt, r.max_new, r.k, r.flags, r.submitted, r.came) = (prompt, max_new, k, flags, e.start, true);
            }
            What::Admitted { prompt } => {
                (r.prompt, r.submitted, r.came, r.admitted, r.phase) = (prompt, e.start, true, Some(e.end), Phase::Restoring);
            }
            What::Restored { cached, prompt, cache, loss } => {
                (r.prompt, r.cached, r.reached, r.positions, r.cache, r.loss) = (prompt, cached, cached, cached, Some(cache), loss);
                r.restore += e.end - e.start;
                r.phase = Phase::Prefilling;
                self.restored += cached as u64;
            }
            What::Prefilled { reached, .. } => {
                (r.reached, r.positions, r.phase) = (reached, reached, Phase::Prefilling);
                r.prefill += e.end - e.start;
            }
            What::First { positions } => {
                (r.reached, r.positions, r.phase, r.output) = (positions, positions, Phase::Decoding, 1);
                r.prompt = r.prompt.max(positions);
                r.counted += 1;
                (r.first, r.last, r.unsure) = (Some(e.end), e.end, false);
                let cache = r.cache.unwrap_or_default();
                r.trail.get_or_insert_with(|| self.spare.pop().unwrap_or_else(Trail::new)).point(e.end, 1);
                self.stepped = self.stepped.max(e.end);
                let us = micros(e.end - r.submitted.min(e.end));
                if r.came {
                    keep(&mut self.first_tokens, Wait { at: e.end, us, cache });
                }
            }
            What::Step(s) => gap = Some(self.step(i, e, &s)),
            What::Tick | What::Finished { .. } => {}
        }
        let positions = self.open[i].positions;
        if let Some(slot) = self.slot(e) {
            *slot = Slot { request: Some(e.request), active: true, positions };
            self.open[i].slot = Some(e.slot);
        }
        gap
    }

    /// A step of a request that the engine's log has closed already. Its tokens are part of the answer: its last span says how many
    /// there were in all, and what the row lacks of them is what no step told.
    fn late(&mut self, e: &Event) {
        let tokens = match e.what {
            What::First { .. } => 1,
            What::Step(s) => s.emitted,
            _ => return,
        };
        if let Some(r) = self.recent.iter_mut().find(|r| r.id == e.request) {
            r.output_tokens = r.output_tokens.saturating_add(tokens);
        }
    }

    /// Spans are missing before those that come next.
    pub fn lost(&mut self) {
        self.open.iter_mut().for_each(|r| r.unsure = true);
        (self.partial, self.asked) = (true, None);
    }

    fn step(&mut self, i: usize, e: &Event, s: &Step) -> u32 {
        let r = &mut self.open[i];
        r.phase = Phase::Decoding;
        r.positions = s.position.saturating_add(s.emitted);
        // A prompt of `n` tokens and an answer of `m` hold n + m − 1 positions: the last token is not in the slot yet. So the position
        // says how long the answer is, also after some of its steps were lost.
        r.output = match r.prompt {
            0 => r.output.saturating_add(s.emitted),
            prompt => s.position.saturating_add(1).saturating_sub(prompt).saturating_add(s.emitted),
        };
        r.counted += s.emitted;
        r.k = r.k.max(s.drafted);
        r.steps += 1;
        if s.source != DraftSource::Forced {
            (r.drafted, r.accepted) = (r.drafted + s.drafted, r.accepted + s.accepted);
        }
        // After a loss nobody knows when the token before it was: at least as long ago as this step took.
        let before = if std::mem::take(&mut r.unsure) { e.start } else { r.last };
        let gap = micros(e.end.saturating_sub(before));
        r.last = e.end;
        let trail = r.trail.get_or_insert_with(|| self.spare.pop().unwrap_or_else(Trail::new));
        trail.gap(gap);
        trail.point(e.end, r.output);
        self.stepped = self.stepped.max(e.end);
        gap
    }

    /// The slot that `e` is about. Spans of a request that has none yet, and those from before it had one, say nothing about it.
    fn slot(&mut self, e: &Event) -> Option<&mut Slot> {
        match e.what {
            What::Restored { .. } | What::Prefilled { .. } | What::First { .. } | What::Step(_) => self.slots.get_mut(e.slot as usize),
            _ => None,
        }
    }

    /// Where the row of a request is, or where it would be.
    fn place(&self, id: u64) -> Result<usize, usize> {
        self.open.binary_search_by_key(&id, |r| r.id)
    }

    /// The row of the request that `e` is about. One that nobody knows gets a row, unless it is known to be over.
    fn row(&mut self, e: &Event) -> Option<usize> {
        let at = match self.place(e.request) {
            Ok(i) => return Some(i),
            Err(at) => at,
        };
        if self.recent.iter().any(|r| r.id == e.request) {
            return None;
        }
        let waits = matches!(e.what, What::Submitted { .. });
        if self.open.len() >= OPEN + if waits { 0 } else { self.slots.len() } {
            return None;
        }
        self.open.insert(at, Row::new(e.request, e.start));
        Some(at)
    }

    fn finish(&mut self, e: &Event, finish: &'static str, [tokens, cached]: [u32; 2], kv_bytes: u64) {
        let i = match self.place(e.request) {
            Ok(i) => i,
            Err(at) => {
                // Closed already, by the engine's log: its own last word is better, also for those who have heard of the end.
                if let Some(r) = self.recent.iter_mut().find(|r| r.id == e.request) {
                    self.missed += tokens as i64 - r.output_tokens as i64;
                    (r.output_tokens, r.cached_tokens, r.kv_bytes, r.finish) = (tokens, cached, kv_bytes, Some(finish.into()));
                    (r.submitted_unix_ms, r.age_ms, r.mode) = (self.sizes.unix_ms(e.start), (e.end - e.start) / 1000, e.mode.name().into());
                    r.cache_loss = r.cache_loss.take().filter(|_| finish != Ending::Rejected.name());
                    let done = r.clone();
                    self.tell(done);
                    return;
                }
                // Nobody has seen anything else of it: not whether it ran, nor when.
                self.open.insert(at, Row { phase: Phase::Done, ..Row::new(e.request, e.start) });
                at
            }
        };
        let r = &mut self.open[i];
        if tokens > r.output {
            r.last = r.last.max(e.end); // nobody saw the last ones: they came until its end
        }
        (r.output, r.cached, r.submitted, r.came, r.mode) = (tokens, cached, e.start, true, e.mode);
        // As in the engine's record: one that is refused has lost nothing.
        r.loss = r.loss.filter(|_| finish != Ending::Rejected.name());
        if let Some(positions) = kv_bytes.checked_div(self.sizes.kv_per_position) {
            r.positions = u32::try_from(positions).unwrap_or(u32::MAX);
        }
        self.close(i, e.end, Some(finish));
    }

    /// Row `i` is over since `at`; `None` if nobody knows how it ended.
    fn close(&mut self, i: usize, at: u64, finish: Option<&'static str>) {
        self.p95(i);
        let Some(row) = self.open.remove(i) else { return };
        self.missed += row.output as i64 - row.counted as i64;
        if let Some(first) = row.first.filter(|&first| row.output > 1 && row.last > first) {
            let us = micros((row.last - first) / (row.output as u64 - 1));
            keep(&mut self.answers, Wait { at, us, cache: row.cache.unwrap_or_default() });
        }
        let mut done = self.show(&row, at, at, false);
        (done.state, done.finish) = (Phase::Done, finish.map(Into::into));
        self.worst.forget(row.id);
        if let Some(slot) = row.slot.and_then(|s| self.slots.get_mut(s as usize)).filter(|s| s.request == Some(row.id)) {
            (slot.active, slot.positions) = (false, row.positions);
        }
        if let Some(mut t) = row.trail {
            t.clear();
            self.spare.push(t);
        }
        if refused(&done) && self.recent.iter().filter(|r| refused(r)).count() == REFUSED {
            self.recent.remove(self.recent.iter().rposition(refused).unwrap_or(0));
        }
        self.recent.truncate(RECENT - 1);
        self.recent.push_front(done.clone());
        self.tell(done);
    }

    /// Puts an end down for the next call of [`Table::done`], each request once. Of more than [`RECENT`] a refused one makes room for
    /// one that is not.
    fn tell(&mut self, done: Request) {
        if let Some(same) = self.done.iter_mut().find(|r| r.id == done.id) {
            *same = done;
            return;
        }
        if self.done.len() == RECENT {
            let Some(i) = self.done.iter().position(refused).filter(|_| !refused(&done)) else { return };
            self.done.remove(i);
        }
        self.done.push(done);
    }

    /// Closes rows that the engine does not know as waiting or active any more. `active` and `queued` are its counts, taken after the
    /// spans were read; `ending` asks it how a request ended: `None` while it waits or runs, `Some(None)` if it does not wait and the
    /// log does not go back that far.
    pub fn reconcile(&mut self, now: u64, [active, queued]: [u32; 2], lost: bool, ending: &dyn Fn(u64) -> Option<Option<&'static str>>) {
        // A request that has just ended may still have a span on its way.
        let quiet = |r: &Row| lost || r.seen + SECOND < now;
        let mut forgotten = vec![];
        // On from where the last call stopped, so that everyone in a long queue has a turn. Where some are missing, the number of rows
        // may be right though others are left over.
        let (mut i, mut asked) = (self.open.partition_point(|r| Some(r.id) <= self.asked), 0);
        while i < self.open.len() && asked < SHOWN && (self.partial || self.open.len() > (active + queued) as usize) {
            let r = &self.open[i];
            let (id, seen, waits) = (r.id, r.seen, r.phase == Phase::Queued);
            if quiet(r) {
                (self.asked, asked) = (Some(id), asked + 1);
                match ending(id) {
                    Some(Some(finish)) => {
                        self.close(i, seen, Some(finish));
                        continue;
                    }
                    Some(None) => forgotten.push((seen, id, waits)),
                    None => {}
                }
            }
            i += 1;
        }
        // Through with all of them, or with nobody left to look for.
        let through = asked < SHOWN;
        self.asked = self.asked.filter(|_| !through);
        // The log has forgotten requests that run for long as well: of those that do not wait, as many as are active. The others are
        // over, and those are the ones without a sign of life for the longest. A row more than the engine counts is no reason alone:
        // it leaves out whoever has left the queue, before their last span.
        let mut running = self.counts()[0] as usize + forgotten.iter().filter(|(.., waits)| *waits).count();
        forgotten.sort_unstable();
        for (seen, id, _) in forgotten {
            if running <= active as usize {
                break;
            }
            if let Ok(i) = self.place(id) {
                self.close(i, seen, None);
                running -= 1;
            }
        }
        // Fewer than the engine has are not all. As many may still be the wrong ones after a loss, until all were asked about.
        let [runs, waits] = self.counts();
        self.partial = runs < active || waits < queued || self.partial && !through;
    }

    fn p95(&mut self, i: usize) {
        let r = &mut self.open[i];
        if let Some(t) = &r.trail {
            self.scratch.clear();
            self.scratch.extend_from_slice(&t.gaps);
            r.itl_p95 = dist(&mut self.scratch, 0).map(|d| d.p95);
        }
    }

    /// The percentiles of the open rows. Once a second is often enough.
    pub fn percentiles(&mut self) {
        (0..self.open.len()).for_each(|i| self.p95(i));
        let open = &self.open;
        self.worst.keep(|id| open.binary_search_by_key(&id, |r| r.id).is_ok());
    }

    fn show(&self, r: &Row, now: u64, known: u64, repeats: bool) -> Request {
        let ms = |us: u64| us as f64 / 1000.0;
        let now = now.max(r.submitted);
        let stalled = r.phase == Phase::Decoding && r.last + STALLED < now && r.last + STALLED < self.stepped;
        let queued = match r.admitted {
            Some(admitted) => admitted - r.submitted.min(admitted),
            None if r.phase == Phase::Queued => now - r.submitted,
            None => 0,
        };
        let flags = [
            (r.flags & STREAM != 0, "stream"),
            (r.flags & CONSTRAINED != 0, "constrained"),
            (r.flags & LOGPROBS != 0, "logprobs"),
            (r.flags & IGNORE_EOS != 0, "ignore_eos"),
            (stalled, "stalled"),
            (repeats, "repeats"),
        ];
        Request {
            id: r.id,
            state: r.phase,
            slot: r.slot,
            submitted_unix_ms: self.sizes.unix_ms(r.submitted),
            age_ms: (now - r.submitted) / 1000,
            prompt_tokens: r.prompt,
            cached_tokens: r.cached,
            prefilled_tokens: r.reached,
            output_tokens: r.output,
            max_new_tokens: r.max_new,
            k: r.k,
            mode: r.mode.name().into(),
            cache: r.cache.map(|c| c.name().into()),
            cache_loss: r.loss.map(|l| Loss { reason: l.reason.name().into(), at: l.at as u32, tokens: l.tokens as u32 }),
            flags: flags.iter().filter(|(on, _)| *on).map(|(_, name)| name.to_string()).collect(),
            tokens_per_s: r.trail.as_ref().and_then(|t| t.rate(known)),
            acceptance: (r.drafted > 0).then(|| r.accepted as f64 / r.drafted as f64),
            ttft_ms: r.first.filter(|_| r.came).map(|first| ms(first - r.submitted.min(first))),
            itl_p95_us: r.itl_p95,
            kv_bytes: r.positions as u64 * self.sizes.kv_per_position,
            ring_bytes: r.slot.map_or(0, |_| self.sizes.ring_per_slot),
            queue_ms: ms(queued),
            restore_ms: ms(r.restore),
            prefill_ms: ms(r.prefill),
            decode_ms: r.first.map_or(0.0, |first| ms(now.max(first) - first)),
            finish: None,
            pauses: self.worst.show(r.id, r.submitted),
        }
    }

    /// Waiting and active requests, the oldest first. `known` is up to when it is known which steps ran; `repeats` says whose text
    /// goes in circles.
    pub fn open(&self, now: u64, known: u64, repeats: impl Fn(u64) -> bool) -> Vec<Request> {
        self.open.iter().take(SHOWN).map(|r| self.show(r, now, known, repeats(r.id))).collect()
    }

    /// Finished requests, newest first.
    pub fn recent(&self) -> impl Iterator<Item = &Request> {
        self.recent.iter()
    }

    /// The requests that ended since the last call, or of whose end more is known since.
    pub fn done(&mut self) -> impl Iterator<Item = Request> + '_ {
        self.done.drain(..)
    }

    /// One request: as [`Table::open`] shows it, or as it ended.
    pub fn find(&self, id: u64, now: u64, known: u64, repeats: bool) -> Option<Request> {
        match self.place(id) {
            Ok(i) => Some(self.show(&self.open[i], now, known, repeats)),
            Err(_) => self.recent.iter().find(|r| r.id == id).cloned(),
        }
    }

    #[cfg(test)]
    pub fn request(&self, id: u64, now: u64) -> Option<Request> {
        self.find(id, now, now, false)
    }

    /// One entry per slot.
    pub fn slots(&self) -> Vec<SlotUse> {
        let of = |s: &Slot| SlotUse { request: s.request, active: s.active, kv_bytes: s.positions as u64 * self.sizes.kv_per_position };
        self.slots.iter().map(of).collect()
    }

    /// Requests that run, and requests that wait.
    pub fn counts(&self) -> [u32; 2] {
        let queued = self.open.iter().filter(|r| r.phase == Phase::Queued).count();
        [(self.open.len() - queued) as u32, queued as u32]
    }

    /// Prompt tokens that did not have to be read again.
    pub fn restored(&self) -> u64 {
        self.restored
    }

    /// Tokens of finished requests that no span of a step told: those of a loss, and the end of an answer that its constraint cut.
    pub fn missed(&self) -> i64 {
        self.missed
    }

    pub fn rows(&self) -> usize {
        self.open.len()
    }

    /// Whether there may be requests without a row.
    pub fn partial(&self) -> bool {
        self.partial
    }

    /// Whether some request that runs could only be waiting for the engine. One whose answer has gone on for `events` steps may be
    /// waiting for its own client: that many the engine holds for it, and then it stops.
    pub fn waits_for_the_engine(&self, events: u32) -> bool {
        self.open.iter().filter(|r| r.phase != Phase::Queued).any(|r| r.phase != Phase::Decoding || r.steps < events)
    }

    /// Times to the first token of the last five minutes, by what the cache had.
    pub fn first_tokens(&mut self, now: u64) -> BTreeMap<String, Dist> {
        expire(&mut self.first_tokens, now);
        let window_s = window_s(&self.first_tokens, now);
        let mut out = BTreeMap::new();
        for class in [None, Some(CacheOutcome::Miss), Some(CacheOutcome::Repeat), Some(CacheOutcome::Continuation)] {
            self.scratch.clear();
            self.scratch.extend(self.first_tokens.iter().filter(|w| class.is_none_or(|c| c == w.cache)).map(|w| w.us));
            if let Some(d) = dist(&mut self.scratch, window_s) {
                out.insert(class.map_or("all", CacheOutcome::name).to_string(), d);
            }
        }
        out
    }

    /// Mean times per token of the answers of the last five minutes.
    pub fn tokens(&mut self, now: u64) -> Option<Dist> {
        expire(&mut self.answers, now);
        self.scratch.clear();
        self.scratch.extend(self.answers.iter().map(|w| w.us));
        dist(&mut self.scratch, window_s(&self.answers, now))
    }
}

/// Whether the engine did not take it.
fn refused(r: &Request) -> bool {
    r.finish.as_deref() == Some("rejected")
}

fn micros(us: u64) -> u32 {
    us.min(u32::MAX as u64) as u32
}

fn keep(waits: &mut VecDeque<Wait>, w: Wait) {
    if waits.len() == WAITS {
        waits.pop_front();
    }
    waits.push_back(w);
}

/// How far back a list goes: five minutes, or less where it is full, because then older ones had to make room.
fn window_s(waits: &VecDeque<Wait>, now: u64) -> u32 {
    let oldest = waits.front().filter(|_| waits.len() == WAITS);
    oldest.map_or(WAITS_S, |w| (now.saturating_sub(w.at) / SECOND).clamp(1, WAITS_S)) as u32
}

fn expire(waits: &mut VecDeque<Wait>, now: u64) {
    while waits.front().is_some_and(|w| w.at + WAITS_S * SECOND < now) {
        waits.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use sparkplug_core::telemetry::LossReason;

    use super::*;
    use crate::testing::Dice;

    const EPOCH: u64 = 1_797_926_400_000_000;
    const MS: u64 = 1_000;

    fn table() -> Table {
        Table::new(Sizes { kv_per_position: 10, ring_per_slot: 700, epoch_unix_us: EPOCH }, 4)
    }

    fn event(request: u64, slot: u32, [start, end]: [u64; 2], what: What) -> Event {
        Event { request, slot, mode: Mode::Speculative, start: start * MS, end: end * MS, what }
    }

    fn step(position: u32, emitted: u32) -> What {
        What::Step(Step { position, streams: 1, rows: 3, drafted: 2, emitted, accepted: emitted - 1, ..Default::default() })
    }

    /// Of the 100 tokens of [`begin`], ten were cached and could not be resumed.
    const LOSS: Option<LossNote> = Some(LossNote { reason: LossReason::NoCheckpoint, at: 50, tokens: 10 });

    /// From its arrival to its first token: 100 tokens of prompt, 40 of them cached. It came at `at` ms and got its token 30 ms later.
    fn begin(t: &mut Table, id: u64, slot: u32, at: u64) {
        let cache = CacheOutcome::Continuation;
        t.apply(&event(id, 0, [at, at], What::Submitted { prompt: 100, max_new: 500, k: 2, flags: STREAM | LOGPROBS }));
        t.apply(&event(id, slot, [at, at + 5], What::Admitted { prompt: 100 }));
        t.apply(&event(id, slot, [at + 5, at + 7], What::Restored { cached: 40, prompt: 100, cache, loss: LOSS }));
        t.apply(&event(id, slot, [at + 7, at + 20], What::Prefilled { reached: 100, rows: 60 }));
        t.apply(&event(id, slot, [at + 20, at + 30], What::First { positions: 100 }));
    }

    /// It comes at `at` ms, and waits.
    fn wait(t: &mut Table, id: u64, at: u64) {
        t.apply(&event(id, 0, [at, at], What::Submitted { prompt: 100, max_new: 500, k: 2, flags: STREAM }));
    }

    fn row(t: &Table, id: u64, now: u64) -> Request {
        t.request(id, now * MS).unwrap()
    }

    #[test]
    fn what_a_constraint_was_certain_of_was_not_guessed() {
        let mut t = table();
        begin(&mut t, 7, 2, 10);
        let forced = Step { position: 100, streams: 1, rows: 5, drafted: 4, accepted: 4, emitted: 5, source: DraftSource::Forced, graph: false };
        t.apply(&event(7, 2, [50, 60], What::Step(forced)));
        let r = row(&t, 7, 60);
        assert_eq!((r.output_tokens, r.k, r.acceptance), (6, 4, None));
        t.apply(&event(7, 2, [60, 70], step(105, 2)));
        assert_eq!((row(&t, 7, 70).output_tokens, row(&t, 7, 70).acceptance), (8, Some(0.5)));
    }

    #[test]
    fn a_row_follows_its_request_from_the_queue_to_its_end() {
        let mut t = table();
        t.apply(&event(7, 0, [10, 10], What::Submitted { prompt: 100, max_new: 500, k: 2, flags: STREAM | CONSTRAINED }));
        let r = row(&t, 7, 60);
        assert_eq!((r.state, r.slot, r.age_ms, r.queue_ms, r.prompt_tokens, r.max_new_tokens, r.k), (Phase::Queued, None, 50, 50.0, 100, 500, 2));
        assert_eq!((r.flags, r.cache, r.ring_bytes, r.submitted_unix_ms), (vec!["stream".into(), "constrained".into()], None, 0, EPOCH / 1000 + 10));
        assert_eq!(t.counts(), [0, 1]);

        begin(&mut t, 7, 2, 10);
        let r = row(&t, 7, 45);
        assert_eq!((r.state, r.slot, r.cached_tokens, r.prefilled_tokens, r.output_tokens), (Phase::Decoding, Some(2), 40, 100, 1));
        assert_eq!((r.queue_ms, r.restore_ms, r.prefill_ms, r.decode_ms, r.ttft_ms), (5.0, 2.0, 13.0, 5.0, Some(30.0)));
        assert_eq!((r.cache.as_deref(), r.kv_bytes, r.ring_bytes, r.mode.as_str()), (Some("continuation"), 1000, 700, "speculative"));
        assert_eq!(r.cache_loss, Some(Loss { reason: "no_checkpoint".into(), at: 50, tokens: 10 }));
        assert_eq!((t.counts(), t.restored()), ([1, 0], 40));

        // The gap runs from the end of the token before, whatever the engine did in between.
        assert_eq!(t.apply(&event(7, 2, [50, 60], step(100, 3))), Some(20_000));
        assert_eq!(t.apply(&event(7, 2, [61, 71], step(103, 1))), Some(11_000));
        t.percentiles();
        let r = row(&t, 7, 71);
        assert_eq!((r.output_tokens, r.kv_bytes, r.acceptance, r.itl_p95_us, r.finish.clone()), (5, 1040, Some(0.5), Some(20_000), None));
        assert_eq!(t.slots()[2], SlotUse { request: Some(7), active: true, kv_bytes: 1040 });

        t.apply(&event(7, 2, [10, 72], What::Finished { finish: "stop", tokens: 5, cached: 40, kv_bytes: 1040 }));
        assert_eq!((t.rows(), t.counts(), t.missed()), (0, [0, 0], 0));
        let done: Vec<Request> = t.done().collect();
        assert_eq!((done.len(), done[0].state, done[0].finish.as_deref(), done[0].age_ms, done[0].output_tokens), (1, Phase::Done, Some("stop"), 62, 5));
        assert_eq!((t.done().count(), row(&t, 7, 5_000)), (0, done[0].clone()), "it does not get older");
        assert_eq!(t.slots()[2], SlotUse { request: Some(7), active: false, kv_bytes: 1040 }, "held for the next turn");
        assert_eq!(t.first_tokens(100 * MS)["continuation"].p50, 30_000);
        assert_eq!(t.tokens(100 * MS).unwrap().p50, 31_000 / 4, "31 ms for the four tokens after the first");
        assert!(t.first_tokens(400 * SECOND).is_empty() && t.tokens(400 * SECOND).is_none(), "five minutes later");
    }

    /// It ran and found no memory, or its constraint allowed no token. Whether the row is still open or not.
    #[test]
    fn a_request_that_was_refused_lost_nothing() {
        for (finish, lost) in [("stop", true), ("failed", true), ("rejected", false)] {
            for closed in [false, true] {
                let mut t = table();
                begin(&mut t, 7, 2, 10);
                assert!(row(&t, 7, 45).cache_loss.is_some());
                if closed {
                    let row = t.place(7).unwrap();
                    t.close(row, 60 * MS, None);
                }
                t.apply(&event(7, 2, [10, 60], What::Finished { finish, tokens: 1, cached: 40, kv_bytes: 1_000 }));
                let r = row(&t, 7, 100);
                assert_eq!((r.finish.as_deref(), r.cache_loss.is_some()), (Some(finish), lost), "closed before: {closed}");
            }
        }
    }

    #[test]
    fn a_request_that_never_ran_has_a_row_and_an_end() {
        let mut t = table();
        t.apply(&event(1, 0, [0, 0], What::Submitted { prompt: 9, max_new: 5, k: 0, flags: 0 }));
        t.apply(&event(1, 0, [0, 90], What::Finished { finish: "cancelled", tokens: 0, cached: 0, kv_bytes: 0 }));
        let r = row(&t, 1, 100);
        assert_eq!((r.finish.as_deref(), r.queue_ms, r.decode_ms, r.ttft_ms, r.slot), (Some("cancelled"), 90.0, 0.0, None, None));
        assert!(t.tokens(MS).is_none() && t.slots().iter().all(|s| s.request.is_none()));
    }

    /// An engine that writes neither the first span nor the last: its log closes the row.
    #[test]
    fn the_log_of_the_engine_closes_what_no_span_does() {
        let mut t = table();
        t.apply(&event(3, 1, [0, 5], What::Admitted { prompt: 100 }));
        t.apply(&event(3, 1, [20, 30], What::First { positions: 100 }));
        t.apply(&event(3, 1, [30, 40], step(100, 2)));
        let over = |id: u64| (id == 3).then_some(Some("length"));
        t.reconcile(900 * MS, [0, 0], false, &over);
        assert_eq!(t.rows(), 1, "its last span may still be on its way");
        t.reconcile(1_100 * MS, [1, 0], false, &over);
        assert_eq!(t.rows(), 1, "the engine counts one that runs");
        t.reconcile(1_100 * MS, [0, 0], false, &over);
        let r = row(&t, 3, 2_000);
        assert_eq!((t.rows(), r.finish.as_deref(), r.output_tokens, r.age_ms), (0, Some("length"), 3, 40));
        // Its own last word comes later after all, and knows better.
        t.apply(&event(3, 1, [0, 45], What::Finished { finish: "stop", tokens: 4, cached: 0, kv_bytes: 1030 }));
        let r = row(&t, 3, 2_000);
        assert_eq!((t.rows(), r.finish.as_deref(), r.output_tokens, r.age_ms, t.missed()), (0, Some("stop"), 4, 45, 1));
        t.apply(&event(3, 1, [40, 44], step(102, 1)));
        assert_eq!(t.rows(), 0, "a straggler opens nothing");
    }

    #[test]
    fn after_a_loss_the_position_says_how_long_the_answer_is() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        t.apply(&event(1, 0, [30, 40], step(100, 1)));
        // 50 tokens that nobody saw.
        t.apply(&event(1, 0, [600, 610], step(151, 2)));
        assert_eq!(row(&t, 1, 610).output_tokens, 54);
        t.apply(&event(1, 0, [0, 611], What::Finished { finish: "length", tokens: 54, cached: 40, kv_bytes: 1530 }));
        assert_eq!(t.missed(), 50);
    }

    #[test]
    fn after_a_loss_only_requests_without_a_sign_of_life_are_dropped() {
        let mut t = table();
        // 1 is over by the log. 2 runs. 3 and 4 the log has forgotten: 4 runs, and has been heard of last.
        for (id, seen) in [(1, 500), (2, 100), (3, 200), (4, 900)] {
            begin(&mut t, id, id as u32 - 1, 0);
            t.apply(&event(id, id as u32 - 1, [seen - 10, seen], step(100, 1)));
        }
        let log = |id: u64| match id {
            1 => Some(Some("cancelled")),
            2 => None,
            _ => Some(None),
        };
        t.reconcile(901 * MS, [2, 0], true, &log);
        assert_eq!(t.open(901 * MS, 901 * MS, |_| false).iter().map(|r| r.id).collect::<Vec<_>>(), [2, 4]);
        assert_eq!(t.recent().map(|r| (r.id, r.finish.as_deref())).collect::<Vec<_>>(), [(3, None), (1, Some("cancelled"))]);
        t.reconcile(901 * MS, [2, 0], true, &|_| panic!("the numbers agree: nobody is asked"));
    }

    #[test]
    fn a_client_that_tries_again_and_again_does_not_push_out_the_others() {
        let mut t = table();
        for id in 0..100 {
            begin(&mut t, id, 0, id);
            t.apply(&event(id, 0, [id, id + 40], What::Finished { finish: "length", tokens: 1, cached: 0, kv_bytes: 1000 }));
        }
        for id in 100..2_000 {
            t.apply(&event(id, 0, [id, id], What::Submitted { prompt: 9, max_new: 5, k: 0, flags: 0 }));
            t.apply(&event(id, 0, [id, id], What::Finished { finish: "rejected", tokens: 0, cached: 0, kv_bytes: 0 }));
        }
        assert_eq!((t.recent().count(), t.recent().filter(|r| r.finish.as_deref() == Some("length")).count()), (164, 100));
        assert_eq!(t.recent().next().unwrap().id, 1_999);
        assert_eq!(t.done().count(), RECENT, "nobody took them");
        for id in 5_000..5_300 {
            begin(&mut t, id, 0, id);
            t.apply(&event(id, 0, [id, id + 40], What::Finished { finish: "stop", tokens: 1, cached: 0, kv_bytes: 1000 }));
        }
        assert_eq!((t.recent().count(), t.first_tokens(6 * SECOND)["all"].n), (256, 400));
    }

    #[test]
    fn a_stream_whose_client_does_not_read_is_shown_as_stalled() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        begin(&mut t, 2, 1, 0);
        let mut position = 100;
        for ms in (40..3_000).step_by(20) {
            t.apply(&event(2, 1, [ms - 20, ms], step(position, 2)));
            position += 2;
        }
        let shown = t.open(3_000 * MS, 2_980 * MS, |id| id == 2);
        assert_eq!(shown.iter().map(|r| r.flags.last().unwrap().as_str()).collect::<Vec<_>>(), ["stalled", "repeats"]);
        assert_eq!((shown[0].tokens_per_s, shown[1].tokens_per_s), (Some(0.0), Some(100.0)));
        assert!(t.waits_for_the_engine(200) && !t.waits_for_the_engine(0), "an answer of so many steps may wait for its client");
        // Nobody else gets anything either: that is the engine.
        let alone = t.open(9_000 * MS, 9_000 * MS, |_| false);
        assert!(alone[1].flags.iter().all(|f| f != "stalled"));
    }

    #[test]
    fn a_long_answer_keeps_its_last_gaps() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        let mut at = 30;
        for i in 0..6_000u32 {
            let gap = if i < 1_000 { 90 } else { 20 };
            t.apply(&event(1, 0, [at, at + gap], step(100 + i, 1)));
            at += gap;
        }
        t.percentiles();
        assert_eq!(row(&t, 1, at).itl_p95_us, Some(20_000), "the slow beginning is out of sight");
        assert_eq!(row(&t, 1, at).tokens_per_s, Some(50.0));
    }

    /// A stream alone takes a step every 18 ms, which is less than the time between two points of its course.
    #[test]
    fn the_rate_of_an_answer_does_not_depend_on_how_long_its_steps_are() {
        for every in [1, 3, 18, 19, 20, 21, 45, 300] {
            let mut t = table();
            begin(&mut t, 1, 0, 0);
            let (mut at, mut position) = (30, 100);
            while at < 9_000 {
                t.apply(&event(1, 0, [at, at + every], step(position, 2)));
                (at, position) = (at + every, position + 2);
                let (got, want) = (row(&t, 1, at).tokens_per_s.unwrap(), 2_000.0 / every as f64);
                assert!((got / want - 1.0).abs() < 1e-9, "{got} is not {want}: a step every {every} ms, at {at} ms");
            }
            assert!(t.open[0].trail.as_ref().unwrap().points.len() <= POINTS);
        }
    }

    /// Two seconds of the shortest steps have to fit, and older ones must not count.
    #[test]
    fn the_rate_of_an_answer_is_that_of_its_last_two_seconds() {
        for every in [2, 18] {
            let mut t = table();
            begin(&mut t, 1, 0, 0);
            let (mut at, mut position) = (30, 100);
            // Eight tokens a step for five seconds, and then one.
            while at < 7_500 {
                let tokens = if at < 5_000 { 8 } else { 1 };
                t.apply(&event(1, 0, [at, at + every], step(position, tokens)));
                (at, position) = (at + every, position + tokens);
            }
            let got = row(&t, 1, at).tokens_per_s.unwrap();
            assert!((got * every as f64 / 1_000.0 - 1.0).abs() < 1e-9, "{got} tokens a second in steps of {every} ms");
        }
    }

    /// Whoever closes the row: the tokens that no span told are not forgotten.
    #[test]
    fn tokens_that_were_lost_count_whether_the_log_or_a_span_ends_the_request() {
        let lossy = |ends: &dyn Fn(&mut Table)| {
            let mut t = table();
            begin(&mut t, 1, 0, 0);
            t.apply(&event(1, 0, [30, 40], step(100, 1)));
            t.apply(&event(1, 0, [600, 610], step(151, 2))); // 50 tokens that nobody saw
            ends(&mut t);
            assert_eq!((t.rows(), row(&t, 1, 5_000).output_tokens), (0, 54));
            t.missed()
        };
        let last = |t: &mut Table| _ = t.apply(&event(1, 0, [0, 611], What::Finished { finish: "length", tokens: 54, cached: 40, kv_bytes: 1530 }));
        let log = |t: &mut Table| t.reconcile(700 * MS, [0, 0], true, &|_| Some(Some("length")));
        assert_eq!([lossy(&last), lossy(&log)], [50, 50]);
        assert_eq!(lossy(&|t| (log(t), last(t)).0), 50, "the last span comes after all, and says the same");
    }

    /// After a loss, or where the ring does not go back far enough, a request may turn up in the middle of its answer.
    #[test]
    fn nobody_knows_how_long_a_request_waited_whose_beginning_was_lost() {
        let mut t = table();
        t.apply(&event(1, 0, [500, 600], What::Prefilled { reached: 100, rows: 60 }));
        t.apply(&event(1, 0, [600, 610], What::First { positions: 100 }));
        t.apply(&event(1, 0, [610, 620], step(100, 1)));
        let r = row(&t, 1, 2_000);
        assert_eq!((r.state, r.ttft_ms, r.queue_ms, r.prefill_ms), (Phase::Decoding, None, 0.0, 100.0));
        assert!(t.first_tokens(2 * SECOND).is_empty(), "110 ms would be a guess");
        // Its last span says when it came.
        t.apply(&event(1, 0, [20, 630], What::Finished { finish: "stop", tokens: 2, cached: 0, kv_bytes: 1010 }));
        assert_eq!((row(&t, 1, 2_000).ttft_ms, row(&t, 1, 2_000).age_ms), (Some(590.0), 610));
        // One whose place in the queue is on record is known, whoever told of it.
        t.apply(&event(2, 1, [700, 730], What::Admitted { prompt: 100 }));
        t.apply(&event(2, 1, [740, 750], What::First { positions: 100 }));
        let r = row(&t, 2, 2_000);
        assert_eq!((r.ttft_ms, r.queue_ms, t.first_tokens(2 * SECOND)["all"].p50), (Some(50.0), 30.0, 50_000));
    }

    /// What ran before a loss says nothing about how long a token took that came after it.
    #[test]
    fn the_time_of_a_loss_is_no_time_between_tokens() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        begin(&mut t, 2, 1, 0);
        assert_eq!(t.apply(&event(1, 0, [40, 50], step(100, 1))), Some(20_000));
        t.lost();
        assert_eq!(t.apply(&event(1, 0, [9_000, 9_010], step(400, 1))), Some(10_000), "at least as long as the step itself");
        assert_eq!(t.apply(&event(1, 0, [9_015, 9_025], step(401, 1))), Some(15_000), "and the next one is known again");
        // The first token of a request ends the doubt as well.
        begin(&mut t, 2, 1, 9_000);
        assert_eq!(t.apply(&event(2, 1, [9_040, 9_050], step(100, 1))), Some(20_000));
        t.percentiles();
        assert_eq!(row(&t, 1, 9_050).itl_p95_us, Some(20_000));
    }

    #[test]
    fn a_position_beyond_its_range_does_not_wrap() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        t.apply(&event(1, 0, [30, 40], step(u32::MAX, 3)));
        let r = row(&t, 1, 40);
        assert_eq!((r.output_tokens, r.kv_bytes), (u32::MAX - 100 + 3, u32::MAX as u64 * 10));
        t.apply(&event(1, 0, [0, 50], What::Finished { finish: "stop", tokens: 5, cached: 0, kv_bytes: u64::MAX }));
        assert_eq!(row(&t, 1, 50).kv_bytes, u32::MAX as u64 * 10);
    }

    /// More first tokens than are kept: the figures say how far back they go.
    #[test]
    fn a_full_list_of_waits_says_how_short_its_window_is() {
        let mut t = table();
        let answer = |t: &mut Table, id: u64| {
            let at = id * 10;
            begin(t, id, 0, at);
            t.apply(&event(id, 0, [at + 30, at + 40], step(100, 1)));
            t.apply(&event(id, 0, [at, at + 41], What::Finished { finish: "stop", tokens: 2, cached: 40, kv_bytes: 1010 }));
        };
        (0..1_000).for_each(|id| answer(&mut t, id));
        let windows =
            |t: &mut Table, now: u64| (t.first_tokens(now)["all"].window_s, t.first_tokens(now)["continuation"].window_s, t.tokens(now).unwrap().window_s);
        assert_eq!(windows(&mut t, 11 * SECOND), (300, 300, 300), "there is room for five minutes");
        (1_000..10_000).for_each(|id| answer(&mut t, id));
        let now = 100 * SECOND;
        assert_eq!((t.first_tokens(now)["all"].n, t.tokens(now).unwrap().n), (WAITS as u32, WAITS as u32));
        assert_eq!(windows(&mut t, now), (40, 40, 40), "4,096 of them, one every 10 ms");
    }

    /// The last steps of an answer were lost: its last token came at its end and not at the last step that somebody saw.
    #[test]
    fn an_answer_whose_end_was_lost_was_not_written_faster() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        t.apply(&event(1, 0, [30, 50], step(100, 1)));
        t.lost();
        // 101 tokens, one every 20 ms.
        t.apply(&event(1, 0, [0, 2_030], What::Finished { finish: "length", tokens: 101, cached: 40, kv_bytes: 2_000 }));
        assert_eq!(t.tokens(3 * SECOND).unwrap().p50, 20_000);
    }

    /// Refused ones do not push out the end of a request that ran, whichever comes first.
    #[test]
    fn a_flood_of_refused_requests_hides_no_end_of_another() {
        let refuse = |t: &mut Table, ids: std::ops::Range<u64>| {
            for id in ids {
                t.apply(&event(id, 0, [id, id], What::Finished { finish: "rejected", tokens: 0, cached: 0, kv_bytes: 0 }));
            }
        };
        let mut t = table();
        for id in 1_000..1_400 {
            t.apply(&event(id, 0, [id, id], What::Submitted { prompt: 9, max_new: 5, k: 0, flags: 0 }));
        }
        refuse(&mut t, 1_000..1_400);
        begin(&mut t, 7, 0, 2_000);
        t.apply(&event(7, 0, [2_000, 2_040], What::Finished { finish: "length", tokens: 1, cached: 40, kv_bytes: 1000 }));
        let told: Vec<Request> = t.done().collect();
        assert_eq!((told.len(), told.iter().filter(|r| r.id == 7).count()), (RECENT, 1));
    }

    /// The log closes a request while its last steps are on their way. They count once, whether as steps or as what no step told.
    #[test]
    fn steps_that_come_after_the_log_closed_their_request_count_once() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        assert!(t.apply(&event(1, 0, [30, 40], step(100, 3))).is_some());
        t.lost();
        t.reconcile(50 * MS, [0, 0], true, &|_| Some(Some("length")));
        assert_eq!((t.rows(), row(&t, 1, 50).output_tokens), (0, 4));
        let mut seen = 1 + 3;
        for (position, tokens) in [(103, 2), (105, 3)] {
            t.apply(&event(1, 0, [50, 60], step(position, tokens)));
            seen += tokens as i64;
        }
        assert_eq!((t.rows(), row(&t, 1, 60).output_tokens), (0, 9), "they are part of its answer");
        t.apply(&event(1, 0, [0, 61], What::Finished { finish: "length", tokens: 9, cached: 40, kv_bytes: 1_080 }));
        assert_eq!(seen + t.missed(), 9);
    }

    /// The table learned of the request in the middle, and the log closed it. Its last span says when it came.
    #[test]
    fn the_last_word_of_a_request_says_when_it_came() {
        let mut t = table();
        t.apply(&event(3, 1, [500, 510], step(100, 2)));
        t.reconcile(2_000 * MS, [0, 0], true, &|_| Some(Some("length")));
        t.apply(&Event { mode: Mode::Lossy, ..event(3, 1, [100, 520], What::Finished { finish: "stop", tokens: 4, cached: 0, kv_bytes: 1030 }) });
        let r = row(&t, 3, 2_000);
        assert_eq!((r.submitted_unix_ms, r.age_ms, r.mode.as_str()), (EPOCH / 1000 + 100, 420, "lossy"));
        assert_eq!(t.done().collect::<Vec<_>>(), [r], "once, as it is known now");
    }

    /// Those who watch have been told of an end by the log. What the request itself says later they hear as well.
    #[test]
    fn an_end_that_turns_out_otherwise_is_told_again() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        t.reconcile(50 * MS, [0, 0], true, &|_| Some(Some("length")));
        let told = |t: &mut Table| t.done().map(|r| (r.id, r.output_tokens, r.finish)).collect::<Vec<_>>();
        assert_eq!(told(&mut t), [(1, 1, Some("length".into()))]);
        t.apply(&event(1, 0, [50, 60], step(100, 3)));
        assert_eq!(told(&mut t), []);
        t.apply(&event(1, 0, [0, 61], What::Finished { finish: "stop", tokens: 4, cached: 40, kv_bytes: 1_030 }));
        assert_eq!(told(&mut t), [(1, 4, Some("stop".into()))]);
        assert_eq!(t.recent().count(), 1);
    }

    #[test]
    fn no_more_than_64_rows_are_shown_and_4096_are_kept() {
        let mut t = table();
        (0..5_000).for_each(|id| wait(&mut t, id, 0));
        assert_eq!((t.rows(), t.open(SECOND, SECOND, |_| false).len()), (OPEN, SHOWN));
    }

    /// The numbers of the rows that are shown, in their order.
    fn shown(t: &Table) -> Vec<u64> {
        t.open(0, 0, |_| false).iter().map(|r| r.id).collect()
    }

    /// More wait than there are rows, and for every one that ends another one comes. Each has a row while it runs, ahead of those that
    /// wait, and an end.
    #[test]
    fn a_request_that_runs_has_a_row_however_many_wait() {
        let mut t = table();
        (0..5_000).for_each(|id| wait(&mut t, id, id));
        for id in 0..6_000 {
            let at = 5_000 + id * 50;
            t.apply(&event(id, 1, [id, at], What::Admitted { prompt: 100 }));
            t.apply(&event(id, 1, [at, at + 30], What::First { positions: 100 }));
            assert_eq!(t.open(0, 0, |_| false).first().map(|r| (r.id, r.state)), Some((id, Phase::Decoding)));
            t.apply(&event(id, 1, [id, at + 40], What::Finished { finish: "length", tokens: 1, cached: 0, kv_bytes: 1_000 }));
            assert_eq!(t.recent().next().map(|r| (r.id, r.finish.as_deref())), Some((id, Some("length"))));
            wait(&mut t, 5_000 + id, at + 45);
            assert!(t.rows() <= OPEN);
        }
        assert_eq!(t.missed(), 0);
    }

    /// After a loss a request may turn up while others wait already that came after it.
    #[test]
    fn the_oldest_comes_first_whenever_it_was_first_seen() {
        let mut t = table();
        (100..200).for_each(|id| wait(&mut t, id, id));
        t.apply(&event(7, 2, [300, 310], step(400, 1)));
        assert_eq!(shown(&t)[..3], [7, 100, 101]);
    }

    /// Clients leave while many others wait, and their last spans are lost. The engine is not asked about all of them at once, but
    /// everyone has a turn, and then another one.
    #[test]
    fn a_request_that_is_over_is_found_behind_a_long_queue() {
        let mut t = table();
        (0..500).for_each(|id| wait(&mut t, id, id));
        for (seconds, over) in [(10..18, 400), (18..26, 0), (26..34, 10), (34..42, 499)] {
            let left = t.rows() as u32 - 1;
            for second in seconds {
                let asked = Cell::new(0);
                let log = |id: u64| {
                    asked.set(asked.get() + 1);
                    (id == over).then_some(Some("cancelled"))
                };
                t.reconcile(second * SECOND, [0, left], false, &log);
                assert!(asked.get() <= SHOWN, "{} questions in one second", asked.get());
            }
            assert_eq!((t.rows() as u32, t.recent().next().map(|r| r.id)), (left, Some(over)));
        }
    }

    /// With a few requests nobody has to wait for a turn: whoever is over is found the next time.
    #[test]
    fn among_a_few_requests_every_end_is_found_at_once() {
        let mut t = table();
        (0..4).for_each(|id| begin(&mut t, id, id as u32, 0));
        for (second, over) in [(2, 2), (3, 0), (4, 3), (5, 1)] {
            let left = t.rows() as u32 - 1;
            t.reconcile(second * SECOND, [left, 0], false, &|id| (id == over).then_some(Some("stop")));
            assert_eq!((t.rows() as u32, t.recent().next().map(|r| r.id)), (left, Some(over)));
        }
    }

    /// After a loss there are as many rows as requests, and still one that is over stands for one that nobody saw come.
    #[test]
    fn one_that_is_over_does_not_stand_for_one_that_is_missing() {
        let mut t = table();
        let log = |id: u64| (id == 1).then_some(Some("stop"));
        begin(&mut t, 1, 0, 0);
        wait(&mut t, 2, 100);
        t.reconcile(150, [1, 1], false, &|_| panic!("the numbers agree: nobody is asked"));
        assert!(!t.partial());
        // 1 has ended, 2 runs, 3 has come and waits.
        t.lost();
        t.apply(&event(2, 1, [900, 910], step(130, 1)));
        t.reconcile(950, [1, 1], true, &log);
        assert_eq!((shown(&t), t.recent().map(|r| r.id).collect::<Vec<_>>(), t.partial()), (vec![2], vec![1], true));
        t.apply(&event(2, 1, [100, 990], What::Finished { finish: "stop", tokens: 9, cached: 0, kv_bytes: 1_080 }));
        begin(&mut t, 3, 1, 1_000);
        t.reconcile(2_000, [1, 0], false, &log);
        assert_eq!((shown(&t), t.partial()), (vec![3], false));
        // One that comes while the engine is asked is no loss, but nobody has a row for it yet.
        t.reconcile(3_000, [1, 1], false, &log);
        assert!(t.partial());
        wait(&mut t, 4, 2_999);
        t.reconcile(4_000, [1, 1], false, &log);
        assert_eq!((shown(&t), t.partial()), (vec![3, 4], false));
    }

    /// Whoever leaves the queue is not counted any more, but its last span comes only when the engine gets to it. Until then no other
    /// one is taken for over, though its client has not read for long and the log has forgotten it.
    #[test]
    fn one_that_has_left_the_queue_ends_no_other() {
        let mut t = table();
        begin(&mut t, 1, 0, 0);
        wait(&mut t, 2, 100);
        t.reconcile(5 * SECOND, [1, 0], false, &|id| (id == 1).then_some(None));
        assert_eq!((shown(&t), t.recent().count()), (vec![1, 2], 0));
        t.apply(&event(2, 0, [100, 6_000], What::Finished { finish: "cancelled", tokens: 0, cached: 0, kv_bytes: 0 }));
        t.apply(&event(1, 0, [6_000, 6_020], step(100, 1)));
        assert_eq!((row(&t, 1, 6_020).state, t.counts()), (Phase::Decoding, [1, 0]));
        // One that nobody waits for, that the log does not know and that has no place among the active ones either is over.
        wait(&mut t, 3, 6_100);
        t.apply(&event(1, 0, [6_200, 6_220], step(101, 1)));
        t.reconcile(6_300 * MS, [1, 0], true, &|_| Some(None));
        assert_eq!((shown(&t), t.recent().map(|r| (r.id, r.finish.as_deref())).next()), (vec![1], Some((3, None))));
    }

    /// An engine with a queue, as far as the table sees it: what it records, counts and remembers.
    struct Server {
        now: u64,
        dice: Dice,
        ids: u64,
        /// With the time they came, and whether their client has left since.
        queue: VecDeque<(u64, u64, bool)>,
        /// Its number, when it came, its slot, its position and the tokens that it still gets.
        active: Vec<(u64, u64, u32, u32, u32)>,
        /// What is no end is there as well, as in the engine's.
        log: VecDeque<(u64, Option<&'static str>)>,
        remembers: usize,
        spans: Vec<Event>,
        /// The tokens of each request that is over.
        ended: BTreeMap<u64, u32>,
    }

    impl Server {
        const PROMPT: u32 = 100;

        fn new(seed: u64, remembers: usize) -> Server {
            let (queue, active, log) = (VecDeque::new(), vec![], VecDeque::new());
            Server { now: 0, dice: Dice(seed), ids: 0, queue, active, log, remembers, spans: vec![], ended: BTreeMap::new() }
        }

        fn note(&mut self, id: u64, end: Option<&'static str>) {
            self.log.push_back((id, end));
            self.log.drain(..self.log.len().saturating_sub(self.remembers));
        }

        fn span(&mut self, request: u64, slot: u32, start: u64, what: What) {
            self.spans.push(Event { request, slot, mode: Mode::Speculative, start, end: self.now, what });
        }

        fn end(&mut self, (id, came, slot): (u64, u64, u32), finish: &'static str, position: Option<u32>) {
            let tokens = position.map_or(0, |p| p + 1 - Self::PROMPT);
            self.span(id, slot, came, What::Finished { finish, tokens, cached: 0, kv_bytes: position.map_or(0, |p| p as u64 * 10) });
            self.note(id, Some(finish));
            self.ended.insert(id, tokens);
        }

        /// 20 ms: some come and some leave, a free slot gets the next one, and those with a slot get up to three tokens.
        fn round(&mut self, comes: bool) {
            self.now += 20 * MS;
            for _ in 0..if comes { self.dice.roll(3) } else { 0 } {
                let id = self.ids;
                self.ids += 1;
                self.span(id, 0, self.now, What::Submitted { prompt: Self::PROMPT, max_new: 99, k: 2, flags: 0 });
                if self.queue.len() == 150 {
                    self.span(id, 0, self.now, What::Finished { finish: "rejected", tokens: 0, cached: 0, kv_bytes: 0 });
                    self.ended.insert(id, 0);
                    continue;
                }
                self.note(id, None);
                self.queue.push_back((id, self.now, false));
            }
            // Whoever has left ends when the engine gets to it, which may be long after.
            if self.dice.roll(3) == 0 && !self.queue.is_empty() {
                let i = self.dice.roll(self.queue.len() as u64) as usize;
                self.queue[i].2 = true;
            }
            if self.dice.roll(60) == 0 {
                let (gone, stay): (Vec<_>, _) = self.queue.drain(..).partition(|q| q.2);
                self.queue = stay.into();
                gone.into_iter().for_each(|(id, came, _)| self.end((id, came, 0), "cancelled", None));
            }
            for slot in 0..4 {
                if self.dice.roll(4) > 0 || self.active.iter().any(|a| a.2 == slot) {
                    continue;
                }
                let Some((id, came, left)) = self.queue.pop_front() else { break };
                if left {
                    self.end((id, came, 0), "cancelled", None);
                    continue;
                }
                self.span(id, slot, came, What::Admitted { prompt: Self::PROMPT });
                self.span(id, slot, self.now, What::First { positions: Self::PROMPT });
                (0..4).for_each(|_| self.note(id, None));
                // One in eight has a long answer.
                let long = [30, 3_000][(self.dice.roll(8) == 0) as usize];
                self.active.push((id, came, slot, Self::PROMPT, 1 + self.dice.roll(long) as u32));
            }
            let mut i = 0;
            while i < self.active.len() {
                let (id, came, slot, position, left) = self.active[i];
                let emitted = (1 + self.dice.roll(3) as u32).min(left);
                let start = self.now - 18 * MS;
                self.span(id, slot, start, step(position, emitted));
                (self.active[i].3, self.active[i].4) = (position + emitted, left - emitted);
                if left > emitted {
                    i += 1;
                    continue;
                }
                self.active.remove(i);
                self.end((id, came, slot), "length", Some(position + emitted));
            }
        }

        fn counts(&self) -> [u32; 2] {
            [self.active.len() as u32, self.queue.iter().filter(|q| !q.2).count() as u32]
        }

        fn ending(&self, id: u64) -> Option<Option<&'static str>> {
            match self.log.iter().rfind(|(of, _)| *of == id) {
                None => (!self.queue.iter().any(|q| q.0 == id)).then_some(None),
                Some((_, end)) => end.map(Some),
            }
        }
    }

    /// The reader falls behind now and then, and then everything up to some moment is lost: beginnings, steps and ends. No row stays
    /// that the engine does not have, none goes that it has, and no token counts twice.
    #[test]
    fn after_any_loss_the_table_finds_back_to_what_the_engine_has() {
        let mut losses = 0;
        // The engine's log forgets nobody, or most of those that wait and those with long answers.
        for (seed, remembers) in (1..=30).flat_map(|seed| [(seed, usize::MAX), (seed, 400)]) {
            let (mut t, mut s) = (table(), Server::new(seed * 0x9E37_79B9, remembers));
            let mut dice = Dice(seed);
            let (mut told, mut tokens) = (BTreeMap::new(), 0i64);
            let (mut lost, mut open) = (false, 0);
            for second in 1..=60 {
                (0..50).for_each(|_| s.round(second < 40));
                let mut spans = std::mem::take(&mut s.spans);
                // The last twenty seconds are without a loss.
                if second < 40 && dice.roll(6) == 0 {
                    spans.drain(..dice.roll(spans.len() as u64 + 1) as usize);
                    t.lost();
                    (lost, losses) = (true, losses + 1);
                }
                for e in &spans {
                    t.apply(e);
                    tokens += match e.what {
                        What::First { .. } => 1,
                        What::Step(s) => s.emitted as i64,
                        _ => 0,
                    };
                }
                t.reconcile(s.now, s.counts(), std::mem::take(&mut lost), &|id| s.ending(id));
                for r in t.done() {
                    assert!(s.ended.contains_key(&r.id), "request {} goes on, seed {seed}, second {second}", r.id);
                    told.insert(r.id, r);
                }
                let has = |id: u64| s.active.iter().any(|a| a.0 == id) || s.queue.iter().any(|q| q.0 == id);
                open = t.open.iter().filter(|r| !has(r.id)).count();
                // The engine does not count those that have left the queue and are still on their way out.
                let left = s.queue.iter().filter(|q| q.2).count() as u32;
                let ([active, queued], [runs, waits]) = (s.counts(), t.counts());
                let all = runs == active && (queued..=queued + left).contains(&waits);
                assert!(t.partial() || all, "{runs} and {waits}, not {active} and {queued}: seed {seed}, second {second}");
            }
            assert_eq!((open, t.partial()), (0, false), "seed {seed}: rows of requests that are over");
            // What the rows say, those that are open included, is what was counted.
            let rows = told.values().map(|r| r.output_tokens as i64).sum::<i64>() + t.open.iter().map(|r| r.output as i64).sum::<i64>();
            let unseen: i64 = t.open.iter().map(|r| r.output as i64 - r.counted as i64).sum();
            assert_eq!(tokens + t.missed() + unseen, rows, "seed {seed}");
            assert!(told.len() > 100 && told.values().all(|r| r.output_tokens <= s.ended[&r.id]), "seed {seed}: {}", told.len());
        }
        assert!(losses > 100, "{losses} losses");
    }

    /// Everything else was overwritten before anybody read it. When it ran is not known, but how it ended and how long it took is.
    #[test]
    fn a_request_of_which_only_the_end_was_seen_has_ended_all_the_same() {
        let mut t = table();
        t.apply(&event(5, 2, [100, 900], What::Finished { finish: "stop", tokens: 40, cached: 64, kv_bytes: 1_390 }));
        let r = t.request(5, SECOND).expect("the request in the table");
        assert_eq!((r.state, r.finish.as_deref(), r.output_tokens, r.cached_tokens, r.kv_bytes), (Phase::Done, Some("stop"), 40, 64, 1_390));
        assert_eq!((r.mode.as_str(), r.submitted_unix_ms, r.age_ms), ("speculative", EPOCH / 1000 + 100, 800));
        assert_eq!((r.queue_ms, r.decode_ms, r.ttft_ms, r.slot), (0.0, 0.0, None, None));
        assert_eq!((t.rows(), t.missed(), t.done().collect::<Vec<_>>()), (0, 40, vec![r]));
    }

    /// Whether a request had drafts is known once it has had one. If those steps were lost, its last span still says so.
    #[test]
    fn the_last_span_says_how_the_request_ran() {
        let mut t = table();
        let plain = |what, at| Event { mode: Mode::LosslessK0, ..event(1, 0, at, what) };
        t.apply(&plain(What::Submitted { prompt: 100, max_new: 500, k: 2, flags: 0 }, [0, 0]));
        t.apply(&plain(What::First { positions: 100 }, [20, 30]));
        t.apply(&event(1, 0, [0, 900], What::Finished { finish: "stop", tokens: 40, cached: 0, kv_bytes: 1_390 }));
        assert_eq!(row(&t, 1, 900).mode, "speculative");
    }
}

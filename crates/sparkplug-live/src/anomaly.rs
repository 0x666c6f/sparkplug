//! The rules: which numbers mean that something is wrong.
//!
//! A rule opens once its condition has held for its time, and ends after ten seconds without it. Every limit is an estimate until the
//! rules have run against real traffic.
use std::collections::VecDeque;

use serde::Serialize;

use crate::dist::Pace;
use crate::gpu::Load;
use crate::host::Machine;
use crate::ledger::Leak;
use crate::rates::SECOND;
use crate::schema::{Anomaly, EngineState, Gpu, Severity, SCHEMA};
use crate::watch;

use Severity::{Critical, Info, Serious, Warning};

macro_rules! kinds {
    ($($kind:ident $name:literal $unit:literal $condition:literal,)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum Kind { $($kind),* }

        impl Kind {
            pub const ALL: [Kind; COUNT] = [$(Kind::$kind),*];

            pub fn name(self) -> &'static str {
                match self { $(Kind::$kind => $name),* }
            }
            /// What `value` and `limit` count.
            fn unit(self) -> &'static str {
                match self { $(Kind::$kind => $unit),* }
            }
            fn condition(self) -> &'static str {
                match self { $(Kind::$kind => $condition),* }
            }
        }
    };
}

const COUNT: usize = 17;
kinds! {
    EngineFailed "engine_failed" "" "The engine has failed.",
    EngineStuck "engine_stuck" "seconds" "A request waits for the engine, which has recorded nothing for 10 s; for 60 s where every answer has 4,096 steps behind it, because then the engine may wait for clients that do not read.",
    StepSlow "step_slow" "times the best" "The median step of 10 s takes 1.15 times the sum of the best median of its shape and twice the time that its context should take; 1.30 times with several streams.",
    StepStall "step_stall" "times the median" "One step takes more than 3 times the median of its shape, and no graph was captured.",
    DraftsWasted "drafts_wasted" "ratio" "At least 500 drafts in 60 s, and 3 points fewer are right than would pay for their rows.",
    MemoryLow "memory_low" "ratio" "Less than 5 % of the memory is available for a minute, or programs wait for memory more than 10 % of the time; critical below 2 %.",
    MemoryLeak "memory_leak" "bytes" "The process grows by 64 MiB in 30 minutes with four of five pairs of minutes rising, or by 256 MiB since the first request; or 512 MiB of the machine go, minute by minute, that nothing explains.",
    GpuThrottled "gpu_throttled" "" "The GPU slows down for heat or power for 5 s, or its clock is below 80 % of its best for 10 s while it works. Its software power limit does not count: many GPUs reach it under full load.",
    StartedUnderPressure "started_under_pressure" "bytes" "At the start less memory was free than the plan and 5 % need; or other programs have had more than 13 % of the GPU, and no step has been timed without them yet. It ends when they have ended, or stopped while the server had no work. Where the driver does not say what they compute, it is a note until steps have been timed.",
    HeadScreenWrong "head_screen_wrong" "audits" "The full head disagrees with the screen about a token. After three of them within a minute the warning stays until the server is started again.",
    Panic "panic" "panics" "The engine, a handler or a background task has panicked.",
    StreamStalled "stream_stalled" "streams" "A client does not read its stream.",
    OutputRepeats "output_repeats" "requests" "The last 128 tokens of an answer are a loop of at most 64 tokens that went round 4 times.",
    OutputCollapsed "output_collapsed" "requests" "Fewer than 8 different tokens are among the last 128 of an answer.",
    OutputUnreadable "output_unreadable" "requests" "More than 5 % of the last 256 characters of an answer are U+FFFD.",
    SpansLost "spans_lost" "spans" "The sampler or a reader of the records missed something.",
    WeightsDamaged "weights_damaged" "tensors" "A tensor in memory does not match its checksum.",
}

/// How long the condition of an open rule has to be gone.
const ENDS_AFTER: u64 = 10 * SECOND;
/// So many wrong tokens of the head screen within [`WRONG_HEADS_IN`] are no accident: that warning does not end, and `/readyz` says 503
/// until the server is started again.
const WRONG_HEADS: f64 = 3.0;
const WRONG_HEADS_IN: u64 = 60 * SECOND;
/// How many times its best median a step of a single stream may take.
const SLOW: f64 = 1.15;
/// With so much of the GPU's time others make a difference: a step that has the rest takes 1 / (1 - share)
/// times as long, and from 13 % on that is more than [`SLOW`]. A best median that was taken beside them would hide it from that rule.
/// Less is what the rule lets pass anyway.
const DISTURBS: f64 = 1.0 - 1.0 / SLOW;
/// A look a second, over the time that a best median is taken of. What the driver of a GB10 says is an average already, over some 13 s
/// `[MEASURED]`, so that three of them are enough where the first request comes early.
const LOOKS: usize = 10;
const FEWEST_LOOKS: usize = 3;
/// Rules that have ended and are kept.
const ENDED: usize = 64;

/// The one step that took the longest against the median of its shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Stall {
    pub streams: u32,
    pub k: u32,
    pub took: u32,
    pub usual: u32,
}

impl Stall {
    pub fn times(&self) -> f64 {
        self.took as f64 / self.usual.max(1) as f64
    }
}

/// Totals whose rise is a sign, in the units of their series. Not a number is one that nobody knows yet: what it is found to be has not
/// risen.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Totals {
    pub head_wrong: f64,
    pub panics: f64,
    pub stalled: f64,
    /// Spans that the sampler missed, and records that a reader of theirs missed.
    pub lost: f64,
    pub dropped: f64,
}

/// What the rules look at.
#[derive(Debug, Clone, Default)]
pub(crate) struct Signs<'a> {
    pub state: Option<EngineState>,
    /// Microseconds that the engine has recorded nothing while there was a request.
    pub silent: Option<u64>,
    /// Every answer is so long that the engine may be waiting for its client. Behind the server that does not last a minute.
    pub unread: bool,
    pub paces: &'a [Pace],
    pub stall: Option<Stall>,
    /// Drafts of the last minute that could be wrong, how many of them were right, and how many have to be.
    pub drafts: Option<(u64, f64, f64)>,
    pub machine: Option<Machine>,
    pub leak: Leak,
    pub gpu: Option<&'a Gpu>,
    /// What other programs have lately computed on it; `None` if the driver does not say.
    pub beside: Option<Load>,
    /// The other programs that have memory of it, as long as it matters what they compute.
    pub programs: &'a [u32],
    /// There is a request, or steps ran in the last ten seconds.
    pub works: bool,
    /// Memory that was free at the start and that was needed, where it was too little.
    pub tight_start: Option<(u64, u64)>,
    pub totals: Totals,
    pub damaged: f64,
    /// Requests with the verdicts of the token watch.
    pub verdicts: &'a [(u64, u8)],
}

/// What a rule says now.
#[derive(Debug, Clone, Default)]
struct Reading {
    value: Option<f64>,
    limit: Option<f64>,
    /// Its condition holds: how bad that is, the seconds it has to go on for, and the sentence.
    holds: Option<(Severity, u64, String)>,
}

impl Reading {
    fn new(value: impl Into<Option<f64>>, limit: impl Into<Option<f64>>) -> Reading {
        Reading { value: value.into(), limit: limit.into(), holds: None }
    }

    fn when(mut self, holds: bool, severity: Severity, after_s: u64, text: impl FnOnce() -> String) -> Reading {
        if holds {
            self.holds = Some((severity, after_s, text()));
        }
        self
    }
}

struct Case {
    kind: Kind,
    /// When the condition was first seen and last seen.
    since: u64,
    seen: u64,
    open: bool,
    anomaly: Anomaly,
}

#[derive(Default)]
pub(crate) struct Rules {
    cases: Vec<Case>,
    ended: VecDeque<Anomaly>,
    /// Those that opened, ended or got worse since the last call of [`Rules::news`].
    news: Vec<Anomaly>,
    total: [u64; COUNT],
    /// The last value and limit of each.
    readings: [(Option<f64>, Option<f64>); COUNT],
    before: Option<Totals>,
    /// When the head screen was wrong of late, and about how many tokens.
    wrong_heads: VecDeque<(u64, f64)>,
    /// It was wrong about [`WRONG_HEADS`] of them within [`WRONG_HEADS_IN`].
    head_distrusted: bool,
    /// What other programs had of the GPU in each of the last seconds, as far as the driver says, until `timed`.
    beside: VecDeque<Option<Load>>,
    /// Ten seconds of steps have been timed while no other program was seen to compute. The best medians hold from then on, and those
    /// from before are put right by the first ten seconds of their shape: a best median is the least of all, and it is taken before a
    /// step is compared with it.
    timed: bool,
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn mib(bytes: f64) -> String {
    format!("{:.0} MiB", bytes / (1u64 << 20) as f64)
}

fn ms(us: u32) -> String {
    format!("{:.1} ms", us as f64 / 1000.0)
}

fn shape(streams: u32, k: u32) -> String {
    format!("{streams} stream{} with {k} draft{}", if streams == 1 { "" } else { "s" }, if k == 1 { "" } else { "s" })
}

impl Rules {
    /// Judges the last second.
    pub fn second(&mut self, now: u64, unix_ms: u64, s: &Signs) {
        self.look_beside(s);
        let before = self.before.replace(s.totals).unwrap_or(s.totals);
        self.count_wrong_heads(now, s.totals.head_wrong - before.head_wrong);
        for kind in Kind::ALL {
            match kind {
                Kind::OutputRepeats => self.outputs(kind, now, unix_ms, s.verdicts, watch::REPEATS, "repeats itself"),
                Kind::OutputCollapsed => self.outputs(kind, now, unix_ms, s.verdicts, watch::COLLAPSED, "has come down to fewer than 8 different tokens"),
                Kind::OutputUnreadable => self.outputs(kind, now, unix_ms, s.verdicts, watch::UNREADABLE, "has many characters that cannot be shown"),
                _ => {
                    let r = self.read(kind, s, &before);
                    self.readings[kind as usize] = (r.value, r.limit);
                    self.judge(kind, None, now, unix_ms, r);
                }
            }
        }
        self.end(now, unix_ms);
    }

    fn count_wrong_heads(&mut self, now: u64, more: f64) {
        self.wrong_heads.retain(|(at, _)| at + WRONG_HEADS_IN > now);
        if more > 0.0 {
            self.wrong_heads.push_back((now, more));
        }
        self.head_distrusted |= self.wrong_heads.iter().map(|(_, n)| n).sum::<f64>() >= WRONG_HEADS;
    }

    fn look_beside(&mut self, s: &Signs) {
        if self.timed {
            return;
        }
        // While this server computes, the driver counts too little for others, or nothing at all: see [`Load`]. Of a program that is
        // still there, less than before is no news then.
        let share = self.share_beside();
        let less = s.beside.is_none_or(|l| l.share < share);
        if s.works && less && share > DISTURBS && self.most().is_some_and(|most| s.programs.contains(&most)) {
            return;
        }
        self.beside.truncate(LOOKS - 1);
        self.beside.push_front(s.beside);
        self.timed = self.beside.len() == LOOKS && self.share_beside() <= DISTURBS && !s.paces.is_empty();
    }

    /// What others had of the GPU over the last [`LOOKS`], or as many as there are.
    fn share_beside(&self) -> f64 {
        self.beside.iter().flatten().map(|l| l.share).sum::<f64>() / self.beside.len().max(FEWEST_LOOKS) as f64
    }

    /// The process that had the most of it, the last time that one had any.
    fn most(&self) -> Option<u32> {
        self.beside.iter().flatten().find(|l| l.share > 0.0).map(|l| l.most)
    }

    /// Whether it matters what others compute: until steps have been timed without them. Asking the driver takes time.
    pub fn looks_beside(&self) -> bool {
        !self.timed
    }

    fn read(&self, kind: Kind, s: &Signs, before: &Totals) -> Reading {
        let rise = |total: f64, more: bool, severity, text: &str| {
            Reading::new(total, None).when(more, severity, 0, || format!("{text} ({} since the start).", total as u64))
        };
        let now = &s.totals;
        match kind {
            Kind::EngineFailed => Reading::default().when(s.state == Some(EngineState::Failed), Critical, 0, || {
                "The engine has failed: it takes no more requests, and only a new process brings it back.".into()
            }),
            Kind::EngineStuck => {
                let silent = s.silent.map(|us| us as f64 / SECOND as f64);
                let limit = if s.unread { 60.0 } else { 10.0 };
                Reading::new(silent, limit).when(silent.is_some_and(|s| s >= limit), Critical, 0, || {
                    format!("A request waits for the engine, which has given no sign of life for {:.0} s.", silent.unwrap_or(0.0))
                })
            }
            Kind::StepSlow => self.slow(s.paces),
            Kind::StepStall => {
                let hit = s.stall.filter(|x| x.times() > 3.0);
                Reading::new(s.stall.map(|x| x.times()), 3.0).when(hit.is_some(), Info, 0, || {
                    let x = s.stall.expect("it was just looked at");
                    format!("A step of {} took {}; {} are usual.", shape(x.streams, x.k), ms(x.took), ms(x.usual))
                })
            }
            Kind::DraftsWasted => {
                let Some((n, right, pays)) = s.drafts else { return Reading::default() };
                Reading::new(right, pays).when(n >= 500 && right < pays - 0.03, Warning, 0, || {
                    format!(
                        "{:.0} % of the last minute's drafts were right; at this speed a draft pays for its row above {:.0} %.",
                        100.0 * right,
                        100.0 * pays
                    )
                })
            }
            Kind::MemoryLow => {
                let Some(m) = s.machine.filter(|m| m.total > 0) else { return Reading::default() };
                let share = m.available as f64 / m.total as f64;
                let waits = m.pressure.filter(|p| *p > 10.0);
                let severity = if share < 0.02 { Critical } else { Warning };
                let after = if share < 0.02 || waits.is_some() { 0 } else { 60 };
                Reading::new(share, 0.05).when(share < 0.05 || waits.is_some(), severity, after, || match waits {
                    Some(p) if share >= 0.05 => format!("Programs waited for memory during {p:.0} % of the last ten seconds."),
                    _ => format!("Only {} of {} are available.", gib(m.available), gib(m.total)),
                })
            }
            Kind::MemoryLeak => self.leak(&s.leak),
            Kind::GpuThrottled => {
                // Many discrete GPUs work at their power limit under full load. `/metrics` and the page say so all the same.
                let why = s.gpu.and_then(|g| g.throttle.as_ref()).into_iter().flatten().map(String::as_str);
                let why: Vec<&str> = why.filter(|w| *w != "sw_power_cap").collect();
                let guessed = why.contains(&"low_clock");
                Reading::default().when(!why.is_empty(), Serious, if guessed { 10 } else { 5 }, || match s.gpu.and_then(|g| g.sm_clock_mhz) {
                    Some(mhz) if guessed => format!("The GPU works at {mhz} MHz, less than 80 % of the best clock it has had."),
                    _ => format!("The GPU has lowered its clock: {}.", why.join(", ")),
                })
            }
            Kind::StartedUnderPressure => match s.tight_start {
                Some((free, needed)) => Reading::new(free as f64, needed as f64)
                    .when(true, Warning, 0, || format!("The server started with {} free and needs {}, a reserve included.", gib(free), gib(needed))),
                None => self.disturbed(s),
            },
            Kind::HeadScreenWrong if self.head_distrusted => {
                let wrong = now.head_wrong;
                Reading::new(wrong, None).when(true, Critical, 0, || {
                    format!("The full head did not confirm {wrong} tokens that the screen let through, {WRONG_HEADS} or more of them within a minute. The server counts as not ready until it is started again.")
                })
            }
            Kind::HeadScreenWrong => {
                let more = now.head_wrong > before.head_wrong;
                rise(now.head_wrong, more, Critical, "The full head did not confirm a token that the screen let through")
            }
            Kind::Panic => rise(now.panics, now.panics > before.panics, Serious, "A part of the server has panicked; the log says where"),
            Kind::StreamStalled => rise(now.stalled, now.stalled > before.stalled, Info, "A client did not read its stream"),
            Kind::SpansLost => {
                let more = now.lost > before.lost || now.dropped > before.dropped;
                let all = now.lost + now.dropped.max(0.0);
                rise(all, more, Info, "Records were overwritten before they were read, so some live numbers have a gap")
            }
            Kind::WeightsDamaged => Reading::new(s.damaged, None)
                .when(s.damaged > 0.0, Critical, 0, || format!("{} of the tensors in memory do not match their checksums.", s.damaged as u64)),
            Kind::OutputRepeats | Kind::OutputCollapsed | Kind::OutputUnreadable => Reading::default(), // one for each request
        }
    }

    /// Others compute on the GPU, and no step has been timed without them. What they cost after that is for [`Rules::slow`] to see. A
    /// program that only holds memory, such as an idle remote desktop, takes no time from a step.
    fn disturbed(&self, s: &Signs) -> Reading {
        let share = self.share_beside();
        let others = s.gpu.and_then(|g| g.other_processes).unwrap_or(0);
        let r = Reading::default();
        match self.most() {
            _ if self.timed => r,
            Some(most) if share > DISTURBS => r.when(true, Warning, 0, || {
                format!(
                    "Other programs have had at least {:.0} % of the GPU, process {most} the most of it. Steps take longer beside them, and no step has been timed without them yet to say by how much. Whether they have stopped shows when they end, or when this server has no work for half a minute.",
                    100.0 * share
                )
            }),
            // One answer that did not come says nothing.
            None if self.beside.iter().all(Option::is_none) => r.when(others > 0, Info, 5, || {
                let (who, compute, do_so) = match others {
                    1 => ("Another program has".into(), "it computes", "it does"),
                    n => (format!("{n} other programs have"), "they compute", "they do"),
                };
                format!("{who} memory on the GPU, and this server cannot tell whether {compute}. If {do_so}, steps take longer, and the times that are measured now are too high.")
            }),
            _ => r,
        }
    }

    /// The shape that is the furthest above its limit. The mix of prompts alone makes the same shape of several streams up to 1.15
    /// times as slow; the best median is the measure because a server that starts beside a build would learn a slow normal. How fast
    /// a context is read is known less well than how long it is: it may be half as fast.
    fn slow(&self, paces: &[Pace]) -> Reading {
        let limit = |p: &Pace| if p.streams == 1 { SLOW } else { 1.30 };
        let took = |p: &Pace| p.median.saturating_add(p.keys);
        let fair = |p: &Pace| p.best.max(1).saturating_add(p.keys.saturating_mul(2));
        let times = |p: &Pace| took(p) as f64 / fair(p) as f64;
        let Some(worst) = paces.iter().max_by(|a, b| (times(a) / limit(a)).total_cmp(&(times(b) / limit(b)))) else { return Reading::default() };
        Reading::new(times(worst), limit(worst)).when(times(worst) > limit(worst), Warning, 0, || {
            let (of, took, fair) = (shape(worst.streams, worst.k), ms(took(worst)), ms(fair(worst)));
            format!("Steps of {of} take {took}, {:.2} times the {fair} that their best median and their context allow.", times(worst))
        })
    }

    fn leak(&self, l: &Leak) -> Reading {
        if let Some((grown, true)) = l.half_hour.filter(|(grown, _)| *grown >= Leak::HALF_HOUR) {
            return Reading::new(grown, Leak::HALF_HOUR)
                .when(true, Warning, 0, || format!("The memory of the server has grown by {} in half an hour.", mib(grown)));
        }
        if let Some(grown) = l.since_first.filter(|grown| *grown >= Leak::SINCE_FIRST) {
            return Reading::new(grown, Leak::SINCE_FIRST)
                .when(true, Warning, 0, || format!("The memory of the server has grown by {} since the first request.", mib(grown)));
        }
        if let Some(gone) = l.machine.filter(|gone| *gone >= Leak::MACHINE) {
            return Reading::new(gone, Leak::MACHINE).when(true, Warning, 0, || {
                format!("The machine has {} less than at the first request, and nothing that the server knows of explains it.", mib(gone))
            });
        }
        Reading::new(l.half_hour.map(|h| h.0), Leak::HALF_HOUR)
    }

    /// One case for every request with that verdict.
    fn outputs(&mut self, kind: Kind, now: u64, unix_ms: u64, verdicts: &[(u64, u8)], bit: u8, text: &str) {
        let mut n = 0;
        for &(id, _) in verdicts.iter().filter(|(_, v)| v & bit != 0) {
            n += 1;
            self.judge(kind, Some(id), now, unix_ms, Reading::default().when(true, Info, 0, || format!("The answer to request {id} {text}.")));
        }
        self.readings[kind as usize] = (Some(n as f64), None);
    }

    fn judge(&mut self, kind: Kind, request: Option<u64>, now: u64, unix_ms: u64, r: Reading) {
        let i = self.cases.iter().position(|c| c.kind == kind && c.anomaly.request == request);
        let Some((severity, after_s, text)) = r.holds else {
            // Its time has not come, and has to begin anew.
            if let Some(i) = i.filter(|&i| !self.cases[i].open) {
                self.cases.swap_remove(i);
            }
            return;
        };
        let new = || Case {
            kind,
            since: now,
            seen: now,
            open: false,
            anomaly: Anomaly {
                kind: kind.name().into(),
                severity,
                since_unix_ms: unix_ms,
                ended_unix_ms: None,
                request,
                value: None,
                limit: None,
                text: String::new(),
            },
        };
        let i = i.unwrap_or_else(|| {
            self.cases.push(new());
            self.cases.len() - 1
        });
        let c = &mut self.cases[i];
        let worse = severity > c.anomaly.severity;
        c.seen = now;
        (c.anomaly.severity, c.anomaly.value, c.anomaly.limit, c.anomaly.text) = (severity, r.value, r.limit, text);
        let opens = !c.open && now - c.since >= after_s * SECOND;
        if opens {
            c.open = true;
            self.total[kind as usize] += 1;
        }
        if opens || c.open && worse {
            self.news.push(c.anomaly.clone());
        }
    }

    fn end(&mut self, now: u64, unix_ms: u64) {
        let (news, ended) = (&mut self.news, &mut self.ended);
        self.cases.retain_mut(|c| {
            if c.seen + ENDS_AFTER > now {
                return true;
            }
            c.anomaly.ended_unix_ms = Some(unix_ms);
            news.push(c.anomaly.clone());
            ended.truncate(ENDED - 1);
            ended.push_front(c.anomaly.clone());
            false
        });
    }

    /// Those that opened, ended or got worse since the last call.
    pub fn news(&mut self) -> std::vec::Drain<'_, Anomaly> {
        self.news.drain(..)
    }

    pub fn is_open(&self, kind: Kind) -> bool {
        self.active(kind) > 0
    }

    pub fn active(&self, kind: Kind) -> u32 {
        self.cases.iter().filter(|c| c.open && c.kind == kind).count() as u32
    }

    /// How often it has opened.
    pub fn total(&self, kind: Kind) -> u64 {
        self.total[kind as usize]
    }

    pub fn open(&self) -> u32 {
        self.cases.iter().filter(|c| c.open).count() as u32
    }

    /// The open ones, the worst first, and then the last ones that ended.
    pub fn all(&self) -> Vec<Anomaly> {
        let mut open: Vec<Anomaly> = self.cases.iter().filter(|c| c.open).map(|c| c.anomaly.clone()).collect();
        open.sort_by_key(|a| (std::cmp::Reverse(a.severity), a.since_unix_ms));
        open.extend(self.ended.iter().cloned());
        open
    }

    /// `/debug/anomalies`: every rule with its value of now.
    pub fn json(&self) -> String {
        #[derive(Serialize)]
        struct Rule {
            kind: &'static str,
            condition: &'static str,
            unit: Option<&'static str>,
            value: Option<f64>,
            limit: Option<f64>,
            active: u32,
            total: u64,
        }
        #[derive(Serialize)]
        struct Page {
            schema: u32,
            rules: Vec<Rule>,
            anomalies: Vec<Anomaly>,
        }
        let rule = |kind: Kind| {
            let (value, limit) = self.readings[kind as usize];
            let unit = Some(kind.unit()).filter(|u| !u.is_empty());
            Rule { kind: kind.name(), condition: kind.condition(), unit, value, limit, active: self.active(kind), total: self.total(kind) }
        };
        serde_json::to_string(&Page { schema: SCHEMA, rules: Kind::ALL.map(rule).into(), anomalies: self.all() }).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::telemetry::DraftSource;

    const T: u64 = 1_797_926_400_000;

    /// The seconds after which a rule is open that sees the same signs from second 0 on (1 for one that opens at once), or `None` within
    /// two minutes.
    fn opens(kind: Kind, s: &Signs) -> Option<u64> {
        let mut rules = Rules::default();
        rules.second(0, T, &Signs { totals: Totals::default(), ..s.clone() });
        for i in 1..120 {
            rules.second(i * SECOND, T + 1000 * i, s);
            if rules.is_open(kind) {
                assert_eq!((rules.open(), rules.total(kind)), (1, 1), "{kind:?} alone: {:?}", rules.all());
                let a = &rules.all()[0];
                assert!(a.kind == kind.name() && a.text.ends_with('.') && a.ended_unix_ms.is_none(), "{a:?}");
                return Some(i);
            }
        }
        assert_eq!(rules.open(), 0, "{:?}", rules.all());
        None
    }

    fn pace(streams: u32, median: u32) -> Pace {
        Pace { streams, k: 1, source: DraftSource::Mtp, median, best: 10_000, keys: 0, usual: median }
    }

    fn gpu(throttle: &[&str], others: u32) -> Gpu {
        Gpu {
            name: "NVIDIA GB10".into(),
            temperature_c: Some(88.0),
            power_w: None,
            utilization: Some(1.0),
            sm_clock_mhz: Some(1_200),
            sm_clock_max_mhz: None,
            memory_clock_mhz: None,
            throttle: Some(throttle.iter().map(|w| w.to_string()).collect()),
            other_processes: Some(others),
        }
    }

    fn machine(percent: u64, pressure: f64) -> Option<Machine> {
        Some(Machine { total: 100 << 30, available: percent << 30, pressure: Some(pressure), ..Default::default() })
    }

    #[test]
    fn every_rule_opens_on_its_case_and_on_nothing_less() {
        let s = Signs::default();
        let state = |state| Signs { state: Some(state), ..s.clone() };
        assert_eq!(opens(Kind::EngineFailed, &state(EngineState::Failed)), Some(1));
        assert_eq!(opens(Kind::EngineFailed, &state(EngineState::Stopped)), None);

        let silent = |seconds: u64| Signs { silent: Some(seconds * SECOND), ..s.clone() };
        assert_eq!((opens(Kind::EngineStuck, &silent(10)), opens(Kind::EngineStuck, &silent(9))), (Some(1), None));
        let unread = |seconds: u64| Signs { unread: true, ..silent(seconds) };
        assert_eq!((opens(Kind::EngineStuck, &unread(60)), opens(Kind::EngineStuck, &unread(59))), (Some(1), None));

        for (streams, limit) in [(1, 11_500), (8, 13_000)] {
            let (slow, fine) = ([pace(streams, limit + 1)], [pace(streams, limit)]);
            let paces = |paces| Signs { paces, ..Signs::default() };
            assert_eq!((opens(Kind::StepSlow, &paces(&slow)), opens(Kind::StepSlow, &paces(&fine))), (Some(1), None));
        }

        let stall = |took| Signs { stall: Some(Stall { streams: 1, k: 2, took, usual: 18_000 }), ..s.clone() };
        assert_eq!((opens(Kind::StepStall, &stall(54_001)), opens(Kind::StepStall, &stall(54_000))), (Some(1), None));

        let drafts = |n, right, pays| Signs { drafts: Some((n, right, pays)), ..s.clone() };
        assert_eq!(opens(Kind::DraftsWasted, &drafts(500, 0.41, 0.45)), Some(1));
        assert_eq!((opens(Kind::DraftsWasted, &drafts(499, 0.0, 0.45)), opens(Kind::DraftsWasted, &drafts(900, 0.43, 0.45))), (None, None));

        let memory = |percent, pressure| Signs { machine: machine(percent, pressure), ..s.clone() };
        assert_eq!((opens(Kind::MemoryLow, &memory(4, 0.0)), opens(Kind::MemoryLow, &memory(5, 10.0))), (Some(60), None));
        assert_eq!((opens(Kind::MemoryLow, &memory(50, 10.1)), opens(Kind::MemoryLow, &memory(1, 0.0))), (Some(1), Some(1)));

        let leak = |leak| Signs { leak, ..s.clone() };
        let none = Leak::default();
        assert_eq!(opens(Kind::MemoryLeak, &leak(Leak { half_hour: Some((Leak::HALF_HOUR, true)), ..none })), Some(1));
        assert_eq!(opens(Kind::MemoryLeak, &leak(Leak { half_hour: Some((9.0 * Leak::HALF_HOUR, false)), ..none })), None);
        assert_eq!(opens(Kind::MemoryLeak, &leak(Leak { half_hour: Some((Leak::HALF_HOUR - 1.0, true)), ..none })), None);
        assert_eq!(opens(Kind::MemoryLeak, &leak(Leak { since_first: Some(Leak::SINCE_FIRST), ..none })), Some(1));
        assert_eq!(opens(Kind::MemoryLeak, &leak(Leak { machine: Some(Leak::MACHINE), ..none })), Some(1));

        let with = |kind, throttle: &[&str], others| opens(kind, &Signs { gpu: Some(&gpu(throttle, others)), ..Signs::default() });
        for why in ["hw_slowdown", "sw_thermal", "hw_thermal", "power_brake"] {
            assert_eq!(with(Kind::GpuThrottled, &[why], 0), Some(5), "{why}");
            assert_eq!(with(Kind::GpuThrottled, &["sw_power_cap", why], 0), Some(5), "{why} beside the power limit");
        }
        assert_eq!(with(Kind::GpuThrottled, &["low_clock"], 0), Some(10));
        assert_eq!((with(Kind::GpuThrottled, &[], 0), with(Kind::GpuThrottled, &["sw_power_cap"], 0)), (None, None));
        let beside = |others, share: f64| Signs { gpu: Some(others), beside: Some(Load { share, most: 7 }), ..Signs::default() };
        let (nobody, two) = (gpu(&[], 0), gpu(&[], 2));
        assert_eq!(opens(Kind::StartedUnderPressure, &beside(&two, 1.0)), Some(1), "from the first look on: a third of three");
        assert_eq!(opens(Kind::StartedUnderPressure, &beside(&two, 0.14)), Some(2));
        assert_eq!((opens(Kind::StartedUnderPressure, &beside(&two, 0.13)), opens(Kind::StartedUnderPressure, &beside(&nobody, 0.0))), (None, None));
        assert_eq!((with(Kind::StartedUnderPressure, &[], 2), with(Kind::StartedUnderPressure, &[], 0)), (Some(5), None), "the driver does not say");
        assert_eq!(opens(Kind::StartedUnderPressure, &Signs { tight_start: Some((1 << 30, 2 << 30)), ..s.clone() }), Some(1));

        let totals = |totals| Signs { totals, ..s.clone() };
        let zero = Totals::default();
        assert_eq!(opens(Kind::HeadScreenWrong, &totals(Totals { head_wrong: 1.0, ..zero })), Some(1));
        assert_eq!(opens(Kind::Panic, &totals(Totals { panics: 1.0, ..zero })), Some(1));
        assert_eq!(opens(Kind::StreamStalled, &totals(Totals { stalled: 1.0, ..zero })), Some(1));
        assert_eq!(opens(Kind::SpansLost, &totals(Totals { lost: 500.0, ..zero })), Some(1));
        assert_eq!(opens(Kind::WeightsDamaged, &Signs { damaged: 1.0, ..s.clone() }), Some(1));

        for (kind, bit) in [(Kind::OutputRepeats, watch::REPEATS), (Kind::OutputCollapsed, watch::COLLAPSED), (Kind::OutputUnreadable, watch::UNREADABLE)] {
            assert_eq!(opens(kind, &Signs { verdicts: &[(812, bit)], ..Signs::default() }), Some(1));
        }
    }

    #[test]
    fn a_rule_ends_ten_seconds_after_its_condition() {
        let mut rules = Rules::default();
        let bad = Signs { silent: Some(12 * SECOND), ..Default::default() };
        let names = |r: &mut Rules| r.news().map(|a| (a.kind, a.since_unix_ms, a.ended_unix_ms)).collect::<Vec<_>>();
        rules.second(5 * SECOND, T, &bad);
        assert_eq!(names(&mut rules), [("engine_stuck".to_string(), T, None)]);
        for i in 6..15 {
            rules.second(i * SECOND, T + 1000 * (i - 5), &Signs::default());
        }
        assert!(rules.is_open(Kind::EngineStuck) && names(&mut rules).is_empty());
        rules.second(15 * SECOND, T + 10_000, &Signs::default());
        assert_eq!(names(&mut rules), [("engine_stuck".to_string(), T, Some(T + 10_000))]);
        assert_eq!((rules.open(), rules.total(Kind::EngineStuck), rules.all().len()), (0, 1, 1));
        rules.second(16 * SECOND, T + 11_000, &bad);
        assert_eq!((rules.active(Kind::EngineStuck), rules.total(Kind::EngineStuck), rules.all().len()), (1, 2, 2));
    }

    #[test]
    fn a_head_screen_that_was_wrong_three_times_in_a_minute_stays_in_doubt() {
        // The seconds at which one more token was wrong; whether the warning is open at 19, 20 and 1,000 s.
        for (wrong, open) in [
            (&[10][..], [true, false, false]),
            (&[10, 11], [true, true, false]),
            (&[10, 30, 70, 90, 130], [true, false, false]),
            (&[10, 30, 69], [true, false, true]),
            (&[10, 10, 10], [true, true, true]),
        ] {
            let mut rules = Rules::default();
            let mut seen = vec![];
            for i in 0..=1_000 {
                let head_wrong = wrong.iter().filter(|at| **at <= i).count() as f64;
                rules.second(i * SECOND, T + 1000 * i, &Signs { totals: Totals { head_wrong, ..Totals::default() }, ..Signs::default() });
                if [19, 20, 1_000].contains(&i) {
                    seen.push(rules.is_open(Kind::HeadScreenWrong));
                }
            }
            assert_eq!(seen, open, "wrong at {wrong:?}");
        }
    }

    #[test]
    fn a_condition_that_breaks_off_begins_anew() {
        let mut rules = Rules::default();
        let (low, fine) = (Signs { machine: machine(4, 0.0), ..Default::default() }, Signs::default());
        for i in 0..200 {
            rules.second(i * SECOND, T, if i % 50 == 49 { &fine } else { &low });
        }
        assert_eq!(rules.total(Kind::MemoryLow), 0);
    }

    #[test]
    fn a_warning_that_gets_worse_is_told_again() {
        let mut rules = Rules::default();
        for (i, percent) in (0..70).map(|i| (i, 4)).chain([(70, 1), (71, 1)]) {
            rules.second(i * SECOND, T, &Signs { machine: machine(percent, 0.0), ..Default::default() });
        }
        assert_eq!(rules.news().map(|a| a.severity).collect::<Vec<_>>(), [Warning, Critical]);
        assert_eq!(rules.total(Kind::MemoryLow), 1);
    }

    #[test]
    fn each_request_has_a_case_of_its_own_and_64_ended_ones_are_kept() {
        let mut rules = Rules::default();
        let both = [(1, watch::REPEATS | watch::COLLAPSED), (2, watch::REPEATS)];
        rules.second(0, T, &Signs { verdicts: &both, state: Some(EngineState::Failed), ..Default::default() });
        assert_eq!([Kind::OutputRepeats, Kind::OutputCollapsed, Kind::OutputUnreadable].map(|k| rules.active(k)), [2, 1, 0]);
        assert_eq!(rules.all()[0].kind, "engine_failed", "the worst first");
        for i in 0..100u64 {
            rules.second((20 * i + 20) * SECOND, T, &Signs { verdicts: &[(i, watch::REPEATS)], ..Default::default() });
        }
        assert_eq!((rules.open(), rules.all().len()), (1, 65));
    }

    #[test]
    fn the_debug_page_has_every_rule_with_its_value() {
        let mut rules = Rules::default();
        rules.second(0, T, &Signs { silent: Some(3 * SECOND), machine: machine(40, 0.0), ..Default::default() });
        let v: serde_json::Value = serde_json::from_str(&rules.json()).unwrap();
        let list = v["rules"].as_array().unwrap();
        assert_eq!((list.len(), v["anomalies"].as_array().unwrap().len(), &v["schema"]), (17, 0, &1.into()));
        let stuck = list.iter().find(|r| r["kind"] == "engine_stuck").unwrap();
        assert_eq!((&stuck["value"], &stuck["limit"], &stuck["unit"], &stuck["active"]), (&3.0.into(), &10.0.into(), &"seconds".into(), &0.into()));
        assert!(list.iter().all(|r| r["condition"].as_str().unwrap().ends_with('.')));
    }
}

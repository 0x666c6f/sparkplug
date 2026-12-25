//! The sampler: what the engine has recorded since the last tick goes in, a frame comes out.
//!
//! It has no thread and no clock. Whoever runs it fills an [`Input`] first, so nothing is asked of the system while the numbers are
//! locked. Every tick takes in the events and brings the rates up to date; percentiles, memory, rules and history follow once a second.
use std::collections::BTreeMap;

use sparkplug_core::backend::SPK_MAX_ENTRIES;
use sparkplug_core::telemetry::{DraftSource, Fairness, Pause};

use crate::anomaly::{Kind, Rules, Signs, Stall, Totals};
use crate::dist::{Minute, Sample, Steps};
use crate::events::{Event, What};
use crate::gpu::Sensors;
use crate::history::{History, Past, Resolution, Second};
use crate::host::{Machine, Process};
use crate::ledger::{Ledger, MemoryPlan, Readings};
use crate::model::{Program, StepModel};
use crate::pauses::{Lately, Together};
use crate::prom::{label, Page};
use crate::rates::{Decoding, Prompts, Run, Speed, SECOND};
use crate::requests::{Sizes, Table};
use crate::schema::*;
use crate::stability::{Periods, Piece};
use crate::watch::REPEATS;

/// The spans of one program are written one after the other: this long after its end all of them are there.
const LATE: u64 = 5_000;
/// Events that the engine holds for a client that does not read; then its stream stands still.
const HELD_FOR_A_CLIENT: u32 = 4096;
/// Programs of a shape within a minute that make a usual time, which another one can be too long for.
const USUAL: u32 = 16;
/// The totals of `/metrics` whose rise is a sign, in the order of [`Totals`].
const WATCHED: [&str; 4] =
    ["sparkplug_head_audit_disagreements_total", "sparkplug_panics_total", "sparkplug_streams_stalled_total", "sparkplug_telemetry_records_dropped_total"];

/// What was gathered for one tick.
pub(crate) struct Input {
    pub unix_ms: u64,
    pub state: EngineState,
    pub events: Vec<Event>,
    /// The long ones among the pauses that the same spans tell of.
    pub pauses: Vec<Pause>,
    /// How the streams compare that wrote together, for each window that they say is over.
    pub fairness: Vec<Fairness>,
    /// Spans that were overwritten before they were read.
    pub lost: u64,
    /// Whether this is the first tick of a second: what follows is of now.
    pub second: bool,
    pub sensed: Sensed,
    /// The text of `/metrics`, where it was read this time, and otherwise the room for it.
    pub page: Option<String>,
    pub room: String,
    /// Bytes in memory of the plan's files, and the mappings of the process, where they were counted.
    pub mapped: Option<Mapped>,
}

impl Input {
    pub fn new() -> Input {
        let events = Vec::with_capacity(1024);
        let (sensed, room) = (Sensed::default(), String::new());
        Input {
            unix_ms: 0,
            state: EngineState::Starting,
            events,
            pauses: vec![],
            fairness: vec![],
            lost: 0,
            second: false,
            sensed,
            page: None,
            room,
            mapped: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Mapped {
    pub files: Vec<Option<u64>>,
    pub process: Vec<(String, u64)>,
}

/// What is asked once a second.
#[derive(Debug, Clone, Default)]
pub(crate) struct Sensed {
    pub active: u32,
    pub queued: u32,
    /// Step programs that were captured as graphs so far.
    pub graphs: u64,
    pub checkpoints: u64,
    pub leased: u32,
    /// Tokens written, computed and restored, as an engine that records nothing still counts them: those written at the end of each
    /// request, and with the last token of each prompt among the computed.
    pub totals: [u64; 3],
    /// Those of [`WATCHED`] that the engine's telemetry counts, as they are now: `/metrics` is read less often, and may not be there.
    pub watched: [Option<u64>; 4],
    pub machine: Machine,
    pub process: Process,
    pub sensors: Option<Sensors>,
    pub verdicts: Vec<(u64, u8)>,
}

/// How a request ended, by the engine's log: see [`Table::reconcile`].
pub(crate) type Ending<'a> = dyn Fn(u64) -> Option<Option<&'static str>> + 'a;

/// What does not change while the server runs.
pub(crate) struct Fixed {
    pub facts: EngineFacts,
    pub weights: Weights,
    pub plan: MemoryPlan,
    /// Whether the engine records anything (`--no-telemetry`).
    pub records: bool,
    pub epoch_unix_us: u64,
}

/// The steps that one program made for its streams.
#[derive(Default)]
struct Pending {
    start: u64,
    end: u64,
    tokens: u64,
    shape: Program,
    samples: Vec<Sample>,
    /// It captured its graph.
    graph: bool,
}

pub(crate) struct Sampler {
    build: Build,
    facts: EngineFacts,
    weights: Weights,
    records: bool,
    model: StepModel,
    ledger: Ledger,
    rules: Rules,
    table: Table,
    program: Pending,
    /// Bytes that the last program read.
    step_bytes: Option<u64>,
    decoding: Decoding,
    prompts: Prompts,
    steps: Steps,
    paused: Lately,
    together: Together,
    periods: Periods,
    history: History,
    page: Page,

    seq: u64,
    now: u64,
    unix_ms: u64,
    state: EngineState,
    lost: u64,
    /// Spans were lost, and the table has not been compared with the engine since.
    unsure: bool,
    /// The engine tells of requests that wait.
    tells_waiting: bool,
    /// When its thread last recorded something, and since when a request has been there for it to work on.
    heard: u64,
    work_since: Option<u64>,
    /// How long it has recorded nothing since, as far as somebody was there to see it, and when that was last.
    silence: u64,
    looked: u64,
    worked: bool,
    decode: Speed,
    prefill: Speed,
    /// Up to when it is known which programs ran.
    known: u64,
    /// Totals of tokens and rows: written, read, and restored.
    totals: [u64; 3],

    sensed: Sensed,
    mapped: Mapped,
    minute: Minute,
    pauses: Option<PauseSplit>,
    stability: Vec<Stability>,
    first_tokens: BTreeMap<String, Dist>,
    per_token: Option<Dist>,
    /// The longest step of this second and of the one before, and the graphs at the end of the last two.
    stalls: [Option<Stall>; 2],
    graphs: [u64; 2],
    /// When the last column was made, and the restored tokens until then.
    restored_before: Option<(u64, u64)>,
    /// [`WATCHED`], each as it was last known: not a number before that.
    told: [f64; 4],
}

impl Sampler {
    pub fn new(f: Fixed) -> Sampler {
        let Fixed { mut facts, weights, plan, records, epoch_unix_us } = f;
        // One that is no speed is an unknown one: at zero any step would take for ever.
        for speed in [&mut facts.peak_bytes_per_s, &mut facts.sustained_bytes_per_s] {
            *speed = speed.filter(|v| v.is_finite() && *v > 0.0);
        }
        let geometry = plan.geometry();
        let sizes = Sizes { kv_per_position: facts.kv_bytes_per_token, ring_per_slot: facts.ring_bytes_per_slot, epoch_unix_us };
        let build = Build { version: env!("CARGO_PKG_VERSION").into(), git_sha: String::new(), started_unix_ms: epoch_unix_us / 1000 };
        Sampler {
            build,
            model: StepModel::new(&facts, &weights, &geometry),
            ledger: Ledger::new(plan, &facts, &weights),
            table: Table::new(sizes, facts.slots as usize),
            facts,
            weights,
            records,
            rules: Rules::default(),
            program: Pending::default(),
            step_bytes: None,
            decoding: Decoding::default(),
            prompts: Prompts::default(),
            steps: Steps::default(),
            paused: Lately::default(),
            together: Together::default(),
            periods: Periods::default(),
            history: History::default(),
            page: Page::default(),
            seq: 0,
            now: 0,
            unix_ms: 0,
            state: EngineState::Starting,
            lost: 0,
            unsure: false,
            tells_waiting: false,
            heard: 0,
            work_since: None,
            silence: 0,
            looked: 0,
            worked: false,
            decode: Speed::default(),
            prefill: Speed::default(),
            known: 0,
            totals: [0; 3],
            sensed: Sensed::default(),
            mapped: Mapped::default(),
            minute: Minute::default(),
            pauses: None,
            stability: vec![],
            first_tokens: BTreeMap::new(),
            per_token: None,
            stalls: [None; 2],
            graphs: [0; 2],
            restored_before: None,
            told: [f64::NAN; 4],
        }
    }

    /// Takes in what was gathered at `now`, in microseconds since the epoch of the engine's telemetry.
    pub fn tick(&mut self, now: u64, input: &mut Input, ending: &Ending) {
        self.seq += 1;
        (self.now, self.unix_ms, self.state) = (now, input.unix_ms, input.state);
        if input.lost > 0 {
            self.table.lost();
        }
        // Before the events: the last of them closes the row that shows them.
        for p in &input.pauses {
            self.table.worst.take(p);
            self.paused.take(p);
        }
        input.fairness.iter().for_each(|f| self.together.take(*f));
        input.events.iter().for_each(|e| self.take(&e.read_at(now)));
        if self.program.end + LATE < now {
            self.flush();
        }
        self.lost += input.lost;
        self.unsure |= input.lost > 0;
        let idle = self.table.rows() == 0;
        self.known = self.decoding.track.known_until(now, idle);
        self.decode = self.decoding.read(now, idle);
        self.prefill = self.prompts.read(now);
        if let Some(text) = &input.page {
            self.page.read(text);
            self.read_page();
        }
        self.mapped = input.mapped.take().unwrap_or_else(|| std::mem::take(&mut self.mapped));
        self.add_up();
        if input.second {
            self.sensed.clone_from(&input.sensed);
            self.second(ending);
        }
    }

    fn take(&mut self, e: &Event) {
        let gap = self.table.apply(e);
        if e.of_the_engine() {
            self.heard = self.heard.max(e.end);
        }
        match e.what {
            What::Submitted { .. } => self.tells_waiting = true,
            What::Prefilled { rows, .. } => {
                self.flush();
                self.prompts.track.push(Run { start: e.start, end: e.end, amount: rows as u64, bytes: 0 });
            }
            What::First { positions } => self.step(e, positions.saturating_sub(1), 1, 1),
            What::Step(s) => {
                self.step(e, s.position, s.rows, s.emitted);
                if s.source == DraftSource::Mtp {
                    self.program.shape.drafts = s.rows.saturating_sub(1);
                }
                self.program.graph |= s.graph;
                let small = |v: u32| v.min(u8::MAX as u32) as u8;
                let took = (e.end - e.start).min(u32::MAX as u64) as u32;
                self.program.samples.push(Sample {
                    end: e.end,
                    gap: gap.unwrap_or(took), // a request without a row: at least that long
                    took,
                    keys: 0,
                    streams: small(s.streams),
                    rows: small(s.rows),
                    source: s.source as u8,
                    drafted: small(s.drafted),
                    accepted: small(s.accepted),
                    emitted: small(s.emitted),
                });
            }
            _ => {}
        }
    }

    /// One stream's part of a program: the parts of one have the same beginning and end.
    fn step(&mut self, e: &Event, position: u32, rows: u32, tokens: u32) {
        if (self.program.start, self.program.end) != (e.start, e.end) {
            self.flush();
            (self.program.start, self.program.end) = (e.start, e.end);
        }
        let p = &mut self.program;
        p.tokens += tokens as u64;
        p.shape.entries += 1;
        p.shape.window = p.shape.window.max(rows);
        p.shape.positions += position as u64;
    }

    /// Puts the last program on record.
    fn flush(&mut self) {
        let p = &mut self.program;
        if p.shape.entries == 0 {
            return;
        }
        self.step_bytes = self.model.bytes(&p.shape);
        self.decoding.track.push(Run { start: p.start, end: p.end, amount: p.tokens, bytes: self.step_bytes.unwrap_or(0) });
        let keys = self.model.context_us(&p.shape, p.end - p.start, self.facts.sustained_bytes_per_s);
        let (parts, captured) = (p.samples.len() as f64, std::mem::take(&mut p.graph));
        for s in p.samples.drain(..) {
            let (streams, k) = (s.streams as u32, s.rows.saturating_sub(1) as u32);
            if !captured {
                self.periods.push(Piece { streams: s.streams, k: k as u8, tokens: s.emitted, time: s.took as f64 / parts, gap: s.gap });
            }
            let usual = self.minute.shapes.iter().find(|x| x.streams == streams && x.k == k && x.source == DraftSource::ALL[s.source as usize].name());
            if let Some(usual) = usual.filter(|x| x.us.n >= USUAL * streams.min(SPK_MAX_ENTRIES)) {
                // A longer context than those of the last minute takes its time as well.
                let explained = usual.best_p50_us.unwrap_or(usual.us.p50).saturating_add(keys);
                let stall = Stall { streams, k, took: s.took, usual: usual.us.p50.max(explained) };
                self.stalls[0] = Some(self.stalls[0].filter(|x| x.times() >= stall.times()).unwrap_or(stall));
            }
            self.steps.push(Sample { keys, ..s });
        }
        (p.tokens, p.shape) = (0, Program::default());
    }

    /// The labels and the checks of the weights that `/metrics` tells of.
    fn read_page(&mut self) {
        if let Some(key) = self.page.key("sparkplug_build_info") {
            let of = |name| label(key, name).filter(|v| !v.is_empty());
            self.build.version = of("version").unwrap_or(std::mem::take(&mut self.build.version));
            self.build.git_sha = of("git_sha").unwrap_or(std::mem::take(&mut self.build.git_sha));
        }
        let integrity = &mut self.weights.integrity;
        if let Some(n) = self.page.sum("sparkplug_weight_scrub_mismatches_total") {
            integrity.mismatches = n as u32;
        }
        if let Some(at) = self.page.get("sparkplug_weight_scrub_last_pass_timestamp_seconds").filter(|at| *at > 0.0) {
            integrity.last_pass_unix_ms = Some((at * 1000.0) as u64);
        }
    }

    /// The totals of the spans and those of `/metrics`: each may be ahead of the other, and neither goes back.
    fn add_up(&mut self) {
        let of = |name: &str| self.page.get(name).unwrap_or(0.0) as u64;
        let written = (self.decoding.track.total() as i64 + self.table.missed()).max(0) as u64;
        let now = [
            written.max(of("sparkplug_decode_tokens_total")).max(of("sparkplug_generation_tokens_total")),
            self.prompts.track.total().max(of("sparkplug_prefill_rows_total")),
            self.table.restored().max(of("sparkplug_prompt_tokens_cached_total")),
        ];
        self.totals = std::array::from_fn(|i| self.totals[i].max(now[i]).max(self.sensed.totals[i]));
    }

    fn readings<'a>(records: bool, sensed: &Sensed, table: &Table, page: &'a Page, mapped: &'a Mapped) -> Readings<'a> {
        Readings {
            records,
            machine: sensed.machine,
            process: sensed.process,
            vram: sensed.sensors.as_ref().and_then(|s| s.vram),
            page,
            checkpoints: sensed.checkpoints,
            leased: sensed.leased,
            slots: table.slots(),
            cached: &mapped.files,
        }
    }

    fn memory(&self) -> Memory {
        self.ledger.memory(Self::readings(self.records, &self.sensed, &self.table, &self.page, &self.mapped))
    }

    fn second(&mut self, ending: &Ending) {
        let now = self.now;
        let running = (self.sensed.active + self.sensed.queued) as usize;
        self.table.reconcile(now, [self.sensed.active, self.sensed.queued], std::mem::take(&mut self.unsure), ending);
        self.table.percentiles();
        self.minute = self.steps.minute(now);
        self.pauses = self.paused.split(now, self.minute.written_us);
        self.together.show(now, &mut self.minute.by_streams);
        if self.periods.second(now) {
            let started = self.build.started_unix_ms;
            self.stability = self.periods.show(|at| started + at / 1000);
        }
        self.first_tokens = self.table.first_tokens(now);
        self.per_token = self.table.tokens(now);
        self.add_up();

        let work = running > 0 || self.table.rows() > 0;
        self.worked |= work;
        self.work_since = self.work_since.or(Some(now)).filter(|_| work);
        self.ledger.second(now, &Self::readings(self.records, &self.sensed, &self.table, &self.page, &self.mapped), self.worked);
        self.judge(running);
        let column = self.column();
        self.history.push(&column, self.unix_ms);
    }

    /// Hands the last second to the rules.
    fn judge(&mut self, running: usize) {
        let runs = matches!(self.state, EngineState::Ready | EngineState::Busy | EngineState::Draining);
        // Where the whole process stood still, the engine did not do so alone: of the time since the last look two seconds count.
        let looked = std::mem::replace(&mut self.looked, self.now);
        let silent = self.work_since.filter(|_| self.records && runs && running > 0).map(|since| self.now.saturating_sub(since.max(self.heard)));
        let silent = silent.map(|longest| longest.min(self.silence + self.now.saturating_sub(looked).min(2 * SECOND)));
        self.silence = silent.unwrap_or(0);
        // One that waits for a place waits for the engine as long as there is one, and then for the clients of those that run.
        let [active, queued] = self.counts();
        let full = active >= self.facts.max_concurrency.min(self.facts.slots);
        let unread = active > 0 && (queued == 0 || full) && !self.table.waits_for_the_engine(HELD_FOR_A_CLIENT);
        // A graph that was captured in the same second explains a long step, and is counted once the step is on record.
        let captured = self.sensed.graphs > self.graphs[1];
        self.graphs = [self.sensed.graphs, self.graphs[0]];
        let [this, before] = self.stalls;
        self.stalls = [None, this];
        let stall = before.filter(|_| !captured);
        // One that is missing this time has not gone back, and does not rise when it is there again. One that no page had before is
        // zero as soon as there is a page with others of them.
        let page = WATCHED.map(|name| self.page.sum(name));
        let some = page.iter().any(Option::is_some);
        for ((told, page), own) in self.told.iter_mut().zip(page).zip(self.sensed.watched) {
            let last = if some { told.max(0.0) } else { *told };
            *told = page.unwrap_or(last).max(own.map_or(f64::NAN, |n| n as f64));
        }
        let [head_wrong, panics, stalled, dropped] = self.told;
        let totals = Totals { head_wrong, panics, stalled, lost: self.lost as f64, dropped };
        let drafted = DraftSource::ALL.iter().zip(&self.minute.by_source).filter(|(s, _)| **s != DraftSource::Forced).map(|(_, d)| d.drafted).sum();
        let vram = self.sensed.sensors.as_ref().and_then(|s| s.vram);
        let signs = Signs {
            state: Some(self.state),
            silent,
            unread,
            paces: self.steps.paces(),
            stall,
            drafts: self.minute.acceptance.zip(self.pays_above()).map(|(right, pays)| (drafted, right, pays)),
            machine: Some(self.sensed.machine),
            leak: self.ledger.leak(),
            gpu: self.sensed.sensors.as_ref().map(|s| &s.gpu),
            beside: self.sensed.sensors.as_ref().and_then(|s| s.beside),
            programs: self.sensed.sensors.as_ref().map_or(&[], |s| &s.programs),
            works: running > 0 || !self.steps.paces().is_empty(),
            // The memory of the machine says nothing about a GPU that has its own.
            tight_start: self.ledger.tight_start(self.sensed.machine.total, &self.page).filter(|_| vram.is_none()),
            totals,
            damaged: self.weights.integrity.mismatches as f64,
            verdicts: &self.sensed.verdicts,
        };
        self.rules.second(self.now, self.unix_ms, &signs);
    }

    fn column(&mut self) -> Second {
        let m = self.memory();
        let used = |id: &str| m.rows.iter().find(|r| r.id == id).and_then(|r| r.used_bytes).map(|b| b as f64);
        let restored = self.totals[2];
        let (at, before) = self.restored_before.replace((self.now, restored)).unwrap_or((self.now, restored));
        let restored_per_s = (restored - before) as f64 * SECOND as f64 / self.now.saturating_sub(at).max(1) as f64;
        let us = |d: Option<&Dist>, of: fn(&Dist) -> u32| d.map(|d| of(d) as f64);
        let (ttft, itl) = (self.first_tokens.get("all"), self.minute.itl.as_ref());
        let gpu = self.sensed.sensors.as_ref().map(|s| &s.gpu);
        let load = self.load();
        let recorded = |v: f64| self.records.then_some(v);
        let known = m.total_bytes > 0;
        Second {
            decode_tokens_per_s: self.decode.rate.now.filter(|_| self.records),
            prefill_tokens_per_s: self.prefill.rate.now,
            restored_tokens_per_s: recorded(restored_per_s),
            decode_busy_ratio: recorded(self.decode.busy_ratio),
            prefill_busy_ratio: recorded(self.prefill.busy_ratio),
            acceptance: self.minute.acceptance,
            tokens_per_step: self.minute.tokens_per_step,
            streams_per_step: self.minute.streams_per_step,
            active: Some(load.active as f64),
            queued: Some(load.queued as f64),
            ttft_p50_us: us(ttft, |d| d.p50),
            ttft_p95_us: us(ttft, |d| d.p95),
            itl_p50_us: us(itl, |d| d.p50),
            itl_p95_us: us(itl, |d| d.p95),
            itl_p99_us: us(itl, |d| d.p99),
            available_bytes: known.then_some(m.available_bytes as f64),
            kv_used_bytes: used("kv"),
            host_anon_bytes: used("host_anon").filter(|b| *b > 0.0),
            page_cache_bytes: known.then_some(m.page_cache_bytes as f64),
            bandwidth_bytes_per_s: self.bandwidth().map(|b| b.bytes_per_s),
            temperature_c: gpu.and_then(|g| g.temperature_c),
            power_w: gpu.and_then(|g| g.power_w),
            sm_clock_mhz: gpu.and_then(|g| g.sm_clock_mhz).map(f64::from),
            utilization: gpu.and_then(|g| g.utilization),
        }
    }

    /// Tokens per second of the time in programs, times what a row takes: a draft that is right more often than this makes the stream
    /// faster. It is the scheduler's rule for one more draft.
    fn pays_above(&self) -> Option<f64> {
        let w = self.decode.now;
        (w.time > 0.0).then(|| w.amount / w.time * 1000.0).zip(self.facts.draft_row_ms).map(|(per_ms, row_ms)| per_ms * row_ms)
    }

    fn bandwidth(&self) -> Option<Bandwidth> {
        let w = self.decode.now;
        let step_bytes = self.step_bytes.filter(|_| w.time > 0.0)?;
        let bytes_per_s = w.bytes * SECOND as f64 / w.time;
        let basis = if self.facts.moe.is_some() { Basis::Estimated } else { Basis::Counted };
        Some(Bandwidth { step_bytes, bytes_per_s, of_peak: self.facts.peak_bytes_per_s.map(|peak| bytes_per_s / peak), basis })
    }

    /// Requests that run, and requests that wait. An engine that tells of none before it runs still counts those that wait, and so it
    /// does where the table does not have them all.
    fn counts(&self) -> [u32; 2] {
        if self.tells_waiting && !self.table.partial() {
            self.table.counts()
        } else {
            [self.sensed.active, self.sensed.queued]
        }
    }

    fn load(&self) -> Load {
        let ([active, queued], f) = (self.counts(), &self.facts);
        let streams_per_step = self.minute.streams_per_step;
        Load { active, queued, max_concurrency: f.max_concurrency, slots: f.slots, slots_leased: self.sensed.leased, streams_per_step }
    }

    pub fn frame(&self) -> Frame {
        let recorded = |r: Rate| if self.records { r } else { Rate::default() };
        let by_source = DraftSource::ALL.iter().zip(&self.minute.by_source).filter(|(_, d)| d.drafted > 0);
        Frame {
            seq: self.seq,
            unix_ms: self.unix_ms,
            state: self.state,
            uptime_s: self.now as f64 / SECOND as f64,
            load: self.load(),
            decode: Decode {
                tokens_per_s: recorded(self.decode.rate),
                tokens_total: self.totals[0],
                tokens_per_step: self.minute.tokens_per_step,
                busy_ratio: self.decode.busy_ratio,
                acceptance: self.minute.acceptance,
                pays_above: self.pays_above(),
                by_source: by_source.map(|(s, d)| (s.name().to_string(), *d)).collect(),
            },
            prefill: Prefill {
                tokens_per_s: recorded(self.prefill.rate),
                busy_ratio: self.prefill.busy_ratio,
                computed_total: self.totals[1],
                restored_total: self.totals[2],
            },
            latency: Latency {
                itl_us: self.minute.itl,
                tpot_us: self.per_token,
                ttft_us: self.first_tokens.clone(),
                itl_columns: self.minute.columns.clone(),
                steps: self.minute.shapes.clone(),
                pauses: self.pauses.clone(),
                by_streams: self.minute.by_streams.clone(),
                stability: self.stability.clone(),
            },
            memory: self.memory(),
            bandwidth: self.bandwidth(),
            gpu: self.sensed.sensors.as_ref().map(|s| s.gpu.clone()),
            experts: None, // nothing counts them yet
            requests: self.open(),
            anomalies_open: self.rules.open(),
            spans_lost: self.lost,
        }
    }

    fn repeats(&self, id: u64) -> bool {
        self.sensed.verdicts.iter().any(|(r, v)| *r == id && v & REPEATS != 0)
    }

    fn open(&self) -> Vec<Request> {
        self.table.open(self.now, self.known, |id| self.repeats(id))
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            schema: SCHEMA,
            build: self.build.clone(),
            engine: self.facts.clone(),
            weights: self.weights.clone(),
            frame: self.frame(),
            recent: self.table.recent().cloned().collect(),
            anomalies: self.rules.all(),
            series: self.page.all(),
        }
    }

    /// Samples of `/metrics` that have changed since the last call.
    pub fn changed(&mut self) -> BTreeMap<&str, f64> {
        self.page.changed()
    }

    /// Whether the next look at the GPU should say what other programs compute.
    pub fn looks_beside(&self) -> bool {
        self.rules.looks_beside()
    }

    /// Warnings that opened, ended or got worse, and requests that ended, since the last call.
    pub fn news(&mut self) -> (Vec<Anomaly>, Vec<Request>) {
        (self.rules.news().collect(), self.table.done().collect())
    }

    pub fn past(&self, res: Resolution) -> Past {
        self.history.past(res)
    }

    pub fn request(&self, id: u64) -> Option<Request> {
        self.table.find(id, self.now, self.known, self.repeats(id))
    }

    /// Open and finished requests.
    pub fn requests(&self) -> (Vec<Request>, Vec<Request>) {
        (self.open(), self.table.recent().cloned().collect())
    }

    pub fn ledger(&self) -> String {
        self.ledger.json(&self.memory(), &self.mapped.process)
    }

    pub fn rules(&self) -> String {
        self.rules.json()
    }

    pub fn is_open(&self, kind: Kind) -> bool {
        self.rules.is_open(kind)
    }

    /// The series of `/metrics` that move and only the sampler has.
    pub fn export(&self, out: &mut String) {
        crate::export::render(out, &self.memory(), self.sensed.sensors.as_ref(), &self.sensed.process, &self.rules);
    }
}

#[cfg(test)]
mod tests;

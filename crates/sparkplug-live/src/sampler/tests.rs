//! The sampler on an engine that is made up, second by second, and on the reference backend.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::engine::{Constraint, Engine, GenerateRequest, Generation};
use sparkplug_core::telemetry::{PauseCause, Pauses, Shares, Span, SpanKind, StepShapeWord};
use sparkplug_core::TokenId;

use super::*;
use crate::events::Step;
use crate::gpu::Load;
use crate::host::Host;
use crate::ledger::tests::nano_plan;
use crate::model::tests::{facts, weights};
use crate::testing::{engine, engine_with, heap, holding, request, sources, Dice, Fake};
use crate::watch::{Verdicts, COLLAPSED};
use crate::{Probe, Sources};

const EPOCH: u64 = 1_797_926_400_000_000;

/// The sampler of a made-up engine that serves NemoChonk-Nano.
struct Bench {
    s: Sampler,
    fake: Fake,
    input: Input,
    now: u64,
    /// Requests that run, and requests that wait.
    active: u32,
    queued: u32,
    /// The kinds of all warnings that have opened.
    opened: Vec<String>,
}

impl Bench {
    fn new() -> Bench {
        let facts = EngineFacts { slots: Fake::SLOTS, max_concurrency: Fake::SLOTS, ..facts() };
        let s = Sampler::new(Fixed { facts, weights: weights(), plan: nano_plan(Fake::SLOTS), records: true, epoch_unix_us: EPOCH });
        let mut input = Input::new();
        input.state = EngineState::Busy;
        input.sensed.machine = Machine { total: 128 << 30, available: 60 << 30, page_cache: 32 << 30, dirty: 0, swap_free: 0, pressure: Some(0.0) };
        input.sensed.process = Process { resident: 1 << 30, anonymous: 400 << 20, ..Default::default() };
        Bench { s, fake: Fake::new(), input, now: 0, active: 0, queued: 0, opened: vec![] }
    }

    /// One tick at `now`, for which the engine has worked by `work` until then.
    fn tick(&mut self, now: u64, work: &mut dyn FnMut(&mut Fake)) {
        while self.fake.now < now {
            work(&mut self.fake);
        }
        self.fake.until(now, &mut self.input.events);
        for e in &self.input.events {
            match e.what {
                What::Submitted { .. } => self.queued += 1,
                What::Admitted { .. } => (self.active, self.queued) = (self.active + 1, self.queued - 1),
                What::Finished { .. } => self.active -= 1,
                _ => {}
            }
        }
        let sensed = &mut self.input.sensed;
        (sensed.active, sensed.queued, sensed.leased) = (self.active, self.queued, self.active);
        self.input.second = now / SECOND != self.now / SECOND;
        self.input.unix_ms = (EPOCH + now) / 1000;
        self.now = now;
        self.s.tick(now, &mut self.input, &|_| None);
        self.opened.extend(self.s.news().0.into_iter().filter(|a| a.ended_unix_ms.is_none()).map(|a| a.kind));
    }

    /// Ticks every `every` µs for so many seconds.
    fn run(&mut self, seconds: u64, every: u64, work: &mut dyn FnMut(&mut Fake)) {
        let end = self.now + seconds * SECOND;
        while self.now < end {
            self.tick((self.now / every + 1) * every, work);
        }
    }
}

/// The steps of NemoChonk-Nano by how many streams run and how many of them a program has: 18.2 ms for one, 37.7 ms for eight.
fn took(streams: usize, entries: usize) -> u64 {
    if streams == 1 {
        18_200
    } else {
        17_400 + 2_540 * entries as u64
    }
}

/// `n` streams all the time, with prompts and answers of all lengths.
fn busy(n: usize) -> impl FnMut(&mut Fake) {
    move |f: &mut Fake| {
        while f.streams() < n {
            let (prompt, tokens) = (100 + f.dice.roll(6_000) as u32, 20 + f.dice.roll(900) as u32);
            f.begin(prompt, tokens);
        }
        f.round(2, took);
    }
}

#[test]
fn the_frame_says_what_the_engine_did() {
    let mut b = Bench::new();
    b.run(1, SECOND, &mut |f| f.rest(SECOND));
    let before = b.s.frame();
    assert_eq!((before.decode.tokens_per_s.now, before.decode.busy_ratio, before.bandwidth), (Some(0.0), 0.0, None));
    // Eight streams that go on for a minute: no prompts in between.
    (0..8).for_each(|_| _ = b.fake.begin(1_000, 100_000));
    b.run(80, 250_000, &mut |f| f.round(2, took));
    let f = b.s.frame();
    assert_eq!((f.load.active, f.load.queued, f.load.slots_leased, f.requests.len()), (8, 0, 8, 8));
    let near = |got: Option<f64>, want: f64, by: f64| assert!((got.unwrap() / want - 1.0).abs() < by, "{got:?}, not {want}");
    // 8 × 1.7 tokens in 37.72 ms and the 60 µs behind them.
    let per_s = 8.0 * 1.7 / 0.03778;
    near(f.decode.tokens_per_s.mean60, per_s, 0.01);
    near(f.decode.tokens_per_s.now, per_s, 0.07);
    near(f.decode.tokens_per_step, 1.7, 0.01);
    near(f.decode.acceptance, 0.7, 0.01);
    near(f.load.streams_per_step, 8.0, 1e-9);
    near(f.decode.pays_above, per_s * 1.3 / 1000.0, 0.07);
    assert!(f.decode.busy_ratio > 0.99 && f.prefill.tokens_per_s.now.is_none());
    assert_eq!(f.prefill.computed_total, 8_000);
    assert_eq!(f.decode.by_source.keys().collect::<Vec<_>>(), ["mtp"]);
    let step = &f.latency.steps[0];
    assert_eq!((step.streams, step.k, step.source.as_str(), step.us.p50, f.latency.steps.len()), (8, 1, "mtp", 37_720, 1));
    assert_eq!(f.latency.itl_us.unwrap().p99, 37_780);
    let w = f.bandwidth.unwrap();
    assert!((6.9e9..7.2e9).contains(&(w.step_bytes as f64)) && (0.6..0.8).contains(&w.of_peak.unwrap()), "{w:?}");
    assert_eq!(w.basis, Basis::Estimated);
    let kv = f.memory.rows.iter().find(|r| r.id == "kv").unwrap().used_bytes.unwrap();
    assert_eq!(kv, f.requests.iter().map(|r| r.kv_bytes).sum::<u64>());
    let r = &f.requests[0];
    assert_eq!((r.state, r.prompt_tokens, r.k, r.flags.clone()), (Phase::Decoding, 1_000, 1, vec!["stream".to_string()]));
    near(r.tokens_per_s, 1.7 / 0.03778, 0.25);
    assert_eq!(b.opened, Vec::<String>::new());
    b.run(1, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.s.frame().decode.tokens_total, b.fake.written);
}

#[test]
fn a_program_that_is_read_in_two_halves_counts_once() {
    let run = |cut: bool| {
        let mut b = Bench::new();
        (0..8).for_each(|_| _ = b.fake.begin(1_000, 100_000));
        for i in 1..200u64 {
            b.fake.round(2, took);
            let end = b.fake.now - 60;
            if cut {
                // Half of its spans are there 1 ms after its end, the others at the next tick.
                let half = b.fake.events.len() - 5;
                let rest = b.fake.events.split_off(half);
                b.fake.until(end + 1_000, &mut b.input.events);
                b.input.second = false;
                b.s.tick(end + 1_000, &mut b.input, &|_| None);
                b.fake.events = rest;
            }
            let now = end + if i % 2 == 0 { 1_500 } else { 9_000 };
            b.fake.until(now, &mut b.input.events);
            b.input.second = i % 20 == 0;
            b.s.tick(now, &mut b.input, &|_| None);
        }
        let f = b.s.frame();
        (f.decode.tokens_total, f.decode.busy_ratio, f.latency.steps.clone(), f.bandwidth.unwrap().step_bytes)
    };
    assert_eq!(run(true), run(false));
}

/// The requirement: under a load that changes all the time, where the mix of the prompts makes the same program take up to 1.15 times
/// as long, no rule opens. That is with several streams; a stream alone has no mix, and its prompt moves its steps by 1.10.
#[test]
fn half_an_hour_of_changing_prompts_opens_no_rule() {
    let mut b = Bench::new();
    let mut dice = Dice(7);
    let (mut streams, mut until, mut mix, mut worst) = (1, 0, 1.0, 0.0f64);
    for minute in 0..30 {
        b.run(60, SECOND, &mut |f| {
            if f.now > until {
                // Every 5 to 45 s others come and go, and with them the mix.
                until = f.now + (5 + dice.roll(40)) * SECOND;
                streams = [1, 1, 2, 4, 8, 8, 12, 16][dice.roll(8) as usize];
                mix = 1.0 + dice.share() * if streams == 1 { 0.10 } else { 0.15 };
                while f.streams() > streams {
                    f.end(0, "cancelled");
                }
                if dice.roll(6) == 0 {
                    // Nobody asks for a while.
                    while f.streams() > 0 {
                        f.end(0, "stop");
                    }
                    f.rest(dice.roll(20) * SECOND);
                }
            }
            while f.streams() < streams {
                let (prompt, tokens) = (100 + dice.roll(8_000) as u32, 20 + dice.roll(1_500) as u32);
                f.begin(prompt, tokens);
            }
            f.right = 0.5 + 0.3 * (mix - 1.0) / 0.15;
            let noise = 1.0 + 0.02 * (dice.share() - 0.5);
            f.round(if streams == 1 { 3 } else { 2 }, |n, entries| (took(n, entries) as f64 * mix * noise) as u64);
        });
        // The memory of the process and of the machine goes up and down.
        let (a, m) = (dice.roll(20), dice.roll(300));
        (b.input.sensed.process.anonymous, b.input.sensed.machine.available) = ((400 + a) << 20, (60 << 30) - (m << 20));
        assert_eq!(b.opened, Vec::<String>::new(), "in minute {minute}");
        let v: serde_json::Value = serde_json::from_str(&b.s.rules()).unwrap();
        assert_eq!(v["rules"][2]["kind"], "step_slow");
        worst = v["rules"][2]["value"].as_f64().map_or(worst, |x| worst.max(x));
    }
    println!("the slowest shape took {worst:.3} times its best median");
    assert!(worst > 1.05, "the rule had something to judge: {worst}");
}

#[test]
fn slow_steps_a_stall_and_an_engine_that_is_stuck_are_seen() {
    let mut b = Bench::new();
    b.run(30, 250_000, &mut busy(8));
    assert_eq!(b.opened, Vec::<String>::new());
    b.fake.round(2, |_, _| 130_000);
    b.run(3, 250_000, &mut busy(8));
    assert_eq!(b.opened, ["step_stall"]);
    // The same, while a graph was captured.
    b.input.sensed.graphs = 1;
    b.fake.round(2, |_, _| 130_000);
    b.run(20, 250_000, &mut busy(8));
    assert_eq!(b.opened, ["step_stall"]);

    b.run(20, 250_000, &mut |f| {
        while f.streams() < 8 {
            f.begin(500, 300);
        }
        f.round(2, |n, entries| took(n, entries) * 14 / 10);
    });
    assert_eq!(b.opened, ["step_stall", "step_slow"]);

    // It records nothing any more, though its requests are still there.
    let last = b.fake.now;
    b.run(9, 250_000, &mut |f| f.rest(SECOND));
    assert!(!b.s.is_open(Kind::EngineStuck) && b.now < last + 10 * SECOND);
    b.run(3, 250_000, &mut |f| f.rest(SECOND));
    assert!(b.s.is_open(Kind::EngineStuck));
    assert_eq!(b.opened, ["step_stall", "step_slow", "engine_stuck"]);
    let f = b.s.frame();
    assert!(f.decode.tokens_per_s.now == Some(0.0) && f.anomalies_open >= 1, "{f:?}");
}

/// One record that ends beyond all measure. The speed goes on as without it, and an engine that does nothing any more is still seen.
#[test]
fn no_record_stops_the_clock_of_the_others() {
    let run = |odd: bool| {
        let (mut b, mut work) = (Bench::new(), busy(2));
        b.run(20, 250_000, &mut work);
        if odd {
            let what = What::Step(Step { position: 50, streams: 2, rows: 1, emitted: 1, ..Default::default() });
            b.input.events = vec![Event { request: 9_999, slot: 9, mode: Default::default(), start: b.now, end: u64::MAX, what }];
            b.input.second = false;
            b.s.tick(b.now, &mut b.input, &|_| None);
        }
        b.run(30, 250_000, &mut work);
        let speed = b.s.frame().decode.tokens_per_s;
        b.run(12, 250_000, &mut |f| f.rest(SECOND));
        ([speed.now, speed.ewma10], b.opened)
    };
    let ((speed, opened), (usual, _)) = (run(true), run(false));
    let same = speed.iter().zip(&usual).all(|(odd, usual)| (odd.unwrap() / usual.unwrap() - 1.0).abs() < 0.02);
    assert!(same && opened == ["engine_stuck"], "{speed:?} instead of {usual:?}, and {opened:?}");
}

#[test]
fn an_idle_engine_is_not_stuck_and_neither_is_one_that_has_just_got_work() {
    let mut b = Bench::new();
    b.run(3, SECOND, &mut busy(2));
    while b.fake.streams() > 0 {
        b.fake.end(0, "cancelled");
    }
    b.run(300, SECOND, &mut |f| f.rest(SECOND));
    b.fake.begin(100, 50);
    b.run(9, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, Vec::<String>::new());
    b.run(4, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, ["engine_stuck"]);
}

/// The engine holds 4,096 events for a client that does not read, and then waits for it. After a minute it is not that.
#[test]
fn with_nothing_but_very_long_answers_a_stuck_engine_is_seen_after_a_minute() {
    let mut b = Bench::new();
    b.run(100, SECOND, &mut |f| {
        if f.streams() == 0 {
            f.begin(100, 100_000);
        }
        f.round(2, took);
    });
    b.run(58, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, Vec::<String>::new());
    b.run(4, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, ["engine_stuck"]);
}

/// Every place is taken by an answer whose client does not read, and one more request waits for a place. The engine may do nothing
/// but wait for those clients, as long as no place is free. It is the same if nobody saw that request come.
#[test]
fn a_request_behind_clients_that_do_not_read_does_not_wait_for_the_engine() {
    let queued = |places: u32, seen: bool| {
        let mut b = Bench::new();
        b.s.facts.max_concurrency = places;
        b.run(100, SECOND, &mut |f| {
            if f.streams() == 0 {
                f.begin(100, 100_000);
            }
            f.round(2, took);
        });
        let (at, what) = (b.fake.now, What::Submitted { prompt: 50, max_new: 10, k: 1, flags: 0 });
        if seen {
            b.fake.events.push(Event { request: 77, slot: 0, mode: Default::default(), start: at, end: at, what });
        } else {
            b.queued = 1;
        }
        b.run(9, SECOND, &mut |f| f.rest(SECOND));
        assert_eq!((b.s.frame().load.active, b.s.frame().load.queued, b.opened.len()), (1, 1, 0));
        b.run(20, SECOND, &mut |f| f.rest(SECOND));
        let early = b.opened.clone();
        b.run(35, SECOND, &mut |f| f.rest(SECOND));
        (early, b.opened)
    };
    let stuck = vec!["engine_stuck".to_string()];
    for seen in [true, false] {
        // A minute of that is too long all the same: the server gives up on such a client before.
        assert_eq!(queued(1, seen), (vec![], stuck.clone()));
        assert_eq!(queued(2, seen), (stuck.clone(), stuck.clone()), "it has a place for it, and does not take it");
    }
}

/// The scan of the index keys makes the steps of a long context slower, and that is no fault.
#[test]
fn long_contexts_are_not_slow_steps() {
    let mut b = Bench::new();
    let long = |tokens: u32| {
        move |f: &mut Fake| {
            while f.streams() < 8 {
                f.begin(tokens, 100_000);
            }
            // 9 scans of 132 B for each position, at 233 GB/s.
            let keys = 9 * 132 * 8 * tokens as u64 / 233_000;
            f.round(2, |_, _| 37_000 + keys);
        }
    };
    b.run(60, SECOND, &mut long(500));
    while b.fake.streams() > 0 {
        b.fake.end(0, "stop");
    }
    // The prompts take 5 minutes to read.
    b.run(400, SECOND, &mut long(125_000));
    let steps = b.s.frame().latency.steps;
    assert!(steps[0].us.p50 > 41_900 && steps[0].best_p50_us.unwrap() < 37_300, "{steps:?}");
    assert_eq!(b.opened, Vec::<String>::new());
}

/// A model without an index reads the keys and values of all positions in every step. With long contexts that takes longer than the
/// step itself.
#[test]
fn without_an_index_long_contexts_are_not_slow_steps_either() {
    let mut b = Bench::new();
    let row = 204_800;
    let geometry =
        sparkplug_core::StateGeometry { kv_layers: 1, kv_row_bytes: row, index_key_bytes: 0, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 0 };
    b.s.model = StepModel::new(&EngineFacts { moe: None, ..facts() }, &weights(), &geometry);
    let answers = |prompt: u32| {
        let mut position = prompt as u64; // of each stream: without drafts a step is one token
        move |f: &mut Fake| {
            while f.streams() < 8 {
                f.begin(prompt, 100_000);
            }
            f.round(1, |_, _| 20_000 + row as u64 * 8 * position / 233_000);
            position += 1;
        }
    };
    b.run(60, SECOND, &mut answers(500));
    while b.fake.streams() > 0 {
        b.fake.end(0, "stop");
    }
    b.run(120, SECOND, &mut answers(15_000));
    let steps = b.s.frame().latency.steps;
    assert!(steps[0].us.p50 > 125_000 && steps[0].best_p50_us.unwrap() < 21_000, "{steps:?}");
    assert!(!b.s.steps.paces().is_empty(), "it runs often enough to be judged");
    assert_eq!(b.opened, Vec::<String>::new());
}

/// How fast a context is read is an estimate, and for most machines nobody has made one. Contexts that are read more slowly than that,
/// or faster, are no fault, and leave no wrong measure behind for short ones.
#[test]
fn a_context_may_be_read_slower_or_faster_than_expected() {
    const ROW: u32 = 204_800;
    for (expected, real) in [(Some(233), 140), (Some(233), 203), (Some(233), 268), (None, 150), (None, 233), (None, 3_000)] {
        let mut b = Bench::new();
        let geometry =
            sparkplug_core::StateGeometry { kv_layers: 1, kv_row_bytes: ROW, index_key_bytes: 0, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 0 };
        b.s.model = StepModel::new(&EngineFacts { moe: None, ..facts() }, &weights(), &geometry);
        b.s.facts.sustained_bytes_per_s = expected.map(|gb: u32| gb as f64 * 1e9);
        let answers = |b: &mut Bench, seconds: u64, prompt: u32, times: u64| {
            while b.fake.streams() > 0 {
                b.fake.end(0, "stop");
            }
            let mut position = prompt as u64;
            b.run(seconds, SECOND, &mut |f| {
                while f.streams() < 8 {
                    f.begin(prompt, 100_000);
                }
                f.round(1, |_, _| times * (20_000 + ROW as u64 * 8 * position / (real * 1_000)));
                position += 1;
            });
            assert!(!b.s.steps.paces().is_empty(), "they run often enough to be judged");
            b.opened.clone()
        };
        for (seconds, prompt) in [(20, 100), (90, 10_000), (30, 100)] {
            assert_eq!(answers(&mut b, seconds, prompt, 1), Vec::<String>::new(), "expected {expected:?}, real {real}, {prompt} tokens");
        }
        assert_eq!(answers(&mut b, 20, 100, 2), ["step_slow"], "expected {expected:?}, real {real}: twice as long is a fault");
    }
}

/// The time that a step took is measured against many others, and not against the one before it.
#[test]
fn a_shape_that_has_hardly_run_has_no_usual_time() {
    let mut b = Bench::new();
    (0..8).for_each(|_| _ = b.fake.begin(100, 100_000));
    let steps = |b: &mut Bench, n: usize, us: u64| {
        (0..n).for_each(|_| b.fake.round(2, |_, _| us));
        b.run(3, SECOND, &mut |f| f.rest(SECOND));
        b.opened.clone()
    };
    steps(&mut b, 4, 10_000);
    assert_eq!(steps(&mut b, 1, 50_000), Vec::<String>::new(), "three programs of eight streams are no measure");
    steps(&mut b, 16, 10_000);
    assert_eq!(steps(&mut b, 1, 50_000), ["step_stall"]);
}

/// The whole process may stand still, in a container that is paused or under a debugger. Nobody was there to see the engine do nothing.
#[test]
fn an_engine_is_not_stuck_because_the_whole_process_stood_still() {
    let mut b = Bench::new();
    let pause = |b: &mut Bench| b.tick(b.now + 60 * SECOND, &mut |f| f.rest(SECOND));
    b.run(20, 250_000, &mut busy(2));
    pause(&mut b);
    b.run(5, 250_000, &mut busy(2));
    assert_eq!(b.opened, Vec::<String>::new());
    // This time it does not go on afterwards.
    pause(&mut b);
    b.run(6, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, Vec::<String>::new());
    b.run(3, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, ["engine_stuck"]);
}

/// 300 ms of a stream's second go to the prompt of somebody else. The frame says so for a minute, the row of the request as long
/// as there is one, and nobody else's row.
#[test]
fn a_long_pause_is_on_the_row_of_its_request_and_in_the_frame() {
    let mut b = Bench::new();
    let (a, c) = (b.fake.begin(100, 5_000), b.fake.begin(100, 100_000));
    b.run(2, 250_000, &mut |f| f.round(2, took));
    let quiet = b.s.frame().latency.pauses.unwrap();
    assert_eq!((quiet.n, quiet.lost_ms.len(), quiet.window_s), (0, 0, 60));
    assert!(quiet.written_ms > 1_000.0, "two streams for most of a second: {quiet:?}");
    let mut by = [0; PauseCause::COUNT];
    by[PauseCause::Prompt as usize] = 300_000;
    b.input.pauses = vec![Pause { request: a, end_us: b.now, gap_us: 320_000, by, rows: 4_096, streams: 2 }];
    b.run(1, SECOND, &mut |f| f.round(2, took));
    b.input.pauses.clear();
    b.run(1, SECOND, &mut |f| f.round(2, took));
    let f = b.s.frame();
    let split = f.latency.pauses.clone().unwrap();
    assert_eq!((split.n, split.lost_ms), (1, BTreeMap::from([("prompt".to_string(), 300.0)])));
    let shown = &f.requests[0].pauses;
    assert_eq!((shown.len(), shown[0].ms, shown[0].cause.as_str(), shown[0].rows), (1, 320.0, "prompt", 4_096));
    assert_eq!((b.s.request(a).unwrap().pauses, b.s.request(c).unwrap().pauses.len()), (shown.clone(), 0));
    b.fake.end(0, "stop");
    b.run(1, SECOND, &mut |f| f.round(2, took));
    assert_eq!(b.s.requests().1[0].pauses, *shown, "also when it is over");
    b.run(60, SECOND, &mut |f| f.round(2, took));
    assert_eq!(b.s.frame().latency.pauses.unwrap().n, 0, "a minute later");
}

#[test]
fn how_unequal_the_streams_were_stands_beside_their_pauses() {
    let mut b = Bench::new();
    b.fake.begin(100, 100_000);
    b.fake.begin(100, 100_000);
    b.run(2, 250_000, &mut |f| f.round(2, took));
    let rows = b.s.frame().latency.by_streams;
    assert_eq!((rows.len(), rows[0].streams, rows[0].fairness), (1, 2, None), "nobody has written for ten seconds yet");
    assert!(rows[0].us.n > 10 && rows[0].tokens_per_piece >= 1.0, "{rows:?}");
    b.input.fairness = vec![Fairness { end_us: b.now, streams: 2, ratio: 0.75 }];
    b.run(1, SECOND, &mut |f| f.round(2, took));
    b.input.fairness.clear();
    b.run(1, SECOND, &mut |f| f.round(2, took));
    assert_eq!(b.s.frame().latency.by_streams[0].fairness, Some(0.75));
}

/// One stream without drafts writes a token every 18.2 ms for ten minutes, and then every 36.4 ms for as long: half as fast as at
/// first. A step that captured its graph for ten seconds is no part of it.
#[test]
fn an_engine_that_got_slower_is_held_against_its_own_beginning() {
    let mut b = Bench::new();
    b.fake.begin(100, 1_000_000);
    b.run(300, SECOND, &mut |f| f.round(1, took));
    let what = What::Step(Step { position: 100, streams: 1, rows: 1, emitted: 1, graph: true, ..Default::default() });
    b.input.events = vec![Event { request: 9_999, slot: 9, mode: Default::default(), start: b.now, end: b.now + 10 * SECOND, what }];
    b.input.second = false;
    b.s.tick(b.now, &mut b.input, &|_| None);
    b.run(300, SECOND, &mut |f| f.round(1, took));
    assert_eq!(b.s.frame().latency.stability, [], "one period has nothing to be held against");
    b.run(600, SECOND, &mut |f| f.round(1, |n, entries| 2 * took(n, entries)));
    let of = b.s.frame().latency.stability;
    let [one] = &of[..] else { panic!("{of:?}") };
    let start = EPOCH / 1000;
    assert_eq!((one.streams, one.k, one.periods, one.first_unix_ms, one.now_unix_ms), (1, 0, 2, start + 600_000, start + 1_200_000));
    let near = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 0.01, "{a}, not {b}: {one:?}");
    let Course { first, now, change, spread } = one.tokens_per_s;
    near(first, 1e6 / 18_200.0);
    near(now, 1e6 / 36_400.0);
    near(change, -0.5);
    // 27.47 apart, around a median of 41.21.
    near(spread, 2.0 / 3.0);
    for pause in [one.pause_p50_us, one.pause_p99_us] {
        near(pause.first, 18_260.0);
        near(pause.now, 36_460.0);
    }
}

/// Whoever asks for one request gets the row that the frame has.
#[test]
fn the_page_of_a_request_and_the_table_say_the_same() {
    let mut b = Bench::new();
    let (a, c) = (b.fake.begin(100, 5_000), b.fake.begin(100, 5_000));
    b.input.sensed.verdicts = vec![(a, REPEATS)];
    // Ticks fall anywhere into a program, whose tokens are not on record yet.
    b.run(5, 250_000, &mut |f| f.round(2, took));
    let f = b.s.frame();
    assert_eq!(f.requests.iter().map(|r| r.id).collect::<Vec<_>>(), [a, c]);
    assert!(b.s.known < b.s.now && f.requests[0].flags.contains(&"repeats".to_string()));
    assert_eq!([a, c].map(|id| b.s.request(id).unwrap()), f.requests[..]);
    assert_eq!(b.s.requests(), (f.requests, vec![]));
    b.fake.end(0, "stop");
    b.run(1, SECOND, &mut |f| f.round(2, took));
    assert_eq!(b.s.request(a), b.s.requests().1.pop());
    assert_eq!(b.s.request(99), None);
}

/// Ten requests come while nobody reads, and wait. The engine counts them, and so does the frame, until each has a row.
#[test]
fn requests_that_nobody_saw_come_are_counted() {
    let mut b = Bench::new();
    b.fake.begin(100, 100_000);
    b.run(2, SECOND, &mut |f| f.round(2, took));
    let load = |b: &Bench| (b.s.frame().load.active, b.s.frame().load.queued, b.s.frame().requests.len());
    assert_eq!(load(&b), (1, 0, 1));
    (b.input.lost, b.queued) = (10, 10);
    b.run(1, SECOND, &mut |f| f.round(2, took));
    b.input.lost = 0;
    b.run(3, SECOND, &mut |f| f.round(2, took));
    assert_eq!(load(&b), (1, 10, 1));
    // They run, and the table has them all.
    b.queued = 0;
    (0..10).for_each(|_| _ = b.fake.begin(100, 100_000));
    b.run(2, SECOND, &mut |f| f.round(2, took));
    assert_eq!(load(&b), (11, 0, 11));
    // Now it is the table that is asked: it knows who comes before the engine is asked again.
    b.fake.begin(100, 100_000);
    b.tick(b.now + 250_000, &mut |f| f.round(2, took));
    assert_eq!((load(&b), b.s.sensed.active), ((12, 0, 12), 11));
}

#[test]
fn a_row_shows_what_the_token_watch_saw() {
    let mut b = Bench::new();
    let (a, _) = (b.fake.begin(100, 5_000), b.fake.begin(100, 5_000));
    b.input.sensed.verdicts = vec![(a, REPEATS | COLLAPSED)];
    b.run(2, SECOND, &mut |f| f.round(2, took));
    let flags: Vec<_> = b.s.frame().requests.iter().map(|r| r.flags.clone()).collect();
    assert_eq!(flags, [vec!["stream", "repeats"], vec!["stream"]]);
    assert_eq!(b.opened, ["output_repeats", "output_collapsed"]);
}

#[test]
fn metrics_fill_in_what_no_span_says() {
    let mut b = Bench::new();
    let page = "sparkplug_build_info{version=\"0.9.1\",git_sha=\"abc123\",arch=\"x\"} 1\nsparkplug_generation_tokens_total 5000\n\
        sparkplug_prompt_tokens_cached_total 70\nsparkplug_weight_scrub_mismatches_total 2\nsparkplug_weight_scrub_last_pass_timestamp_seconds 1797926400.5\n";
    b.input.page = Some(page.into());
    b.run(1, SECOND, &mut |f| f.rest(SECOND));
    let s = b.s.snapshot();
    assert_eq!((s.build.version.as_str(), s.build.git_sha.as_str(), s.build.started_unix_ms), ("0.9.1", "abc123", EPOCH / 1000));
    assert_eq!((s.frame.decode.tokens_total, s.frame.prefill.restored_total, s.series.len()), (5_000, 70, 5));
    assert_eq!((s.weights.integrity.mismatches, s.weights.integrity.last_pass_unix_ms), (2, Some(1_797_926_400_500)));
    assert!(b.opened == ["weights_damaged"] && b.s.is_open(Kind::WeightsDamaged));
}

/// A total that is missing for once, and there again at the next reading, has not risen.
#[test]
fn a_series_that_is_missing_for_once_raises_no_alarm() {
    let mut b = Bench::new();
    let of = |wrong: u32, panics: u32| {
        format!("sparkplug_head_audit_disagreements_total {wrong}\nsparkplug_panics_total{{where=\"engine\"}} {panics}\nsparkplug_streams_stalled_total 5\n")
    };
    for page in [of(7, 2), String::new(), of(7, 2), "sparkplug_streams_stalled_total 5\n".into(), of(7, 2)] {
        b.input.page = Some(page);
        b.run(2, SECOND, &mut |f| f.rest(SECOND));
    }
    assert_eq!(b.opened, Vec::<String>::new());
    // One that has risen meanwhile is heard of.
    b.input.page = Some(String::new());
    b.run(2, SECOND, &mut |f| f.rest(SECOND));
    b.input.page = Some(of(8, 2));
    b.run(2, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, ["head_screen_wrong"]);
}

/// The first pages may be empty, or have no series but our own. What the totals are then found to be has not just happened.
#[test]
fn totals_that_nobody_knew_before_have_not_risen() {
    let mut b = Bench::new();
    let mut read = |page: &str| {
        b.input.page = Some(page.into());
        b.run(2, SECOND, &mut |f| f.rest(SECOND));
        (b.opened.clone(), b.s.is_open(Kind::HeadScreenWrong))
    };
    let old = "sparkplug_head_audit_disagreements_total 7\nsparkplug_panics_total{where=\"http\"} 2\nsparkplug_telemetry_records_dropped_total 9\n";
    for page in ["", "sparkplug_memory_pressure_ratio 0\n", old] {
        assert_eq!(read(page), (vec![], false), "{page}");
    }
    // One that is missing beside the others has counted nothing yet.
    assert_eq!(read(&format!("{old}sparkplug_streams_stalled_total 1\n")).0, ["stream_stalled"]);
    assert_eq!(read(&old.replace("total 7", "total 8")), (vec!["stream_stalled".into(), "head_screen_wrong".into()], true));
}

/// Whoever lists the weights, the files and the machine may be wrong. That gives odd figures, and no server that does not start.
#[test]
fn facts_that_contradict_each_other_break_nothing() {
    let mut b = Bench::new();
    let mut plan = nano_plan(Fake::SLOTS);
    plan.files.push(crate::FileRow { id: "artifact_cache".into(), path: "/nowhere".into(), range: std::ops::Range { start: 9, end: 3 } });
    let facts = EngineFacts { peak_bytes_per_s: Some(0.0), sustained_bytes_per_s: Some(f64::NAN), ..b.s.facts.clone() };
    let table = WeightPart { component: "ngram_table".into(), block: None, format: "INT8".into(), tensors: 1, bytes: 1 << 40 };
    let weights = Weights { bytes: 1, parts: weights().parts.into_iter().chain([table]).collect(), ..weights() };
    b.s = Sampler::new(Fixed { facts, weights, plan, records: true, epoch_unix_us: EPOCH });
    b.run(30, SECOND, &mut busy(4));
    let f = b.s.frame();
    let row = |id: &str| f.memory.rows.iter().find(|r| r.id == id).map(|r| (r.reserved_bytes, r.used_bytes));
    assert_eq!((row("artifact_cache"), row("weights").unwrap().1), (Some((0, None)), Some(0)));
    let w = f.bandwidth.unwrap();
    assert!(w.of_peak.is_none() && w.bytes_per_s.is_finite() && w.step_bytes > 0, "{w:?}");
    assert_eq!(b.opened, Vec::<String>::new());
}

/// The column goes on where the frames' own figure does: tokens per second, however long the sampler was away.
#[test]
fn restored_tokens_count_for_the_time_in_which_they_came() {
    let mut b = Bench::new();
    let mut at = |second: u64, restored: u32| {
        b.input.page = Some(format!("sparkplug_prompt_tokens_cached_total {restored}\n"));
        b.tick(second * SECOND, &mut |f| f.rest(SECOND));
    };
    at(1, 100);
    at(2, 600);
    at(12, 5_600); // it slept for ten seconds
    at(13, 5_600);
    let v: serde_json::Value = serde_json::from_str(&b.s.past(Resolution::Second).json()).unwrap();
    let gap = std::iter::repeat_n(None, 9);
    let want: Vec<Option<f64>> = [Some(0.0), Some(500.0)].into_iter().chain(gap).chain([Some(500.0), Some(0.0)]).collect();
    let got: Vec<Option<f64>> = v["columns"]["restored_tokens_per_s"].as_array().unwrap().iter().map(serde_json::Value::as_f64).collect();
    assert_eq!(got, want);
}

/// A sampler that missed ten seconds does not say that a token took ten seconds.
#[test]
fn a_loss_is_no_time_between_tokens() {
    let mut b = Bench::new();
    let mut work = |f: &mut Fake| {
        if f.streams() == 0 {
            f.begin(100, 100_000);
        }
        f.round(2, took);
    };
    b.run(5, SECOND, &mut work);
    let back = b.fake.now + 10 * SECOND;
    while b.fake.now < back {
        work(&mut b.fake);
    }
    (b.input.lost, b.now) = (b.fake.events.len() as u64, back / SECOND * SECOND);
    b.fake.events.clear();
    b.run(1, SECOND, &mut work);
    b.input.lost = 0;
    b.run(5, SECOND, &mut work);
    let f = b.s.frame();
    assert!(f.spans_lost > 500 && f.latency.itl_us.unwrap().n > 500, "{f:?}");
    assert_eq!((f.latency.itl_us.unwrap().max, f.requests[0].itl_p95_us), (18_260, Some(18_260)));
}

/// A card with memory of its own holds what the engine takes. How much the machine had free at the start does not matter then.
#[test]
fn a_machine_with_less_memory_than_its_gpu_does_not_start_under_pressure() {
    let start = |vram| {
        let mut b = Bench::new();
        let mut plan = nano_plan(Fake::SLOTS);
        plan.available_before = Some(30 << 30);
        b.s.ledger = Ledger::new(plan, &b.s.facts, &b.s.weights);
        let fake = crate::gpu::tests::gb10();
        b.input.sensed.sensors = Some(Sensors { vram, ..crate::gpu::tests::sensor(&fake).read(true) });
        b.run(3, SECOND, &mut |f| f.rest(SECOND));
        b.opened
    };
    assert_eq!(start(None), ["started_under_pressure"], "one memory for both");
    assert_eq!(start(Some(Vram { total_bytes: 80 << 30, used_bytes: 60 << 30, free_bytes: 20 << 30 })), Vec::<String>::new());
}

/// What the driver says of others: that they had so much of the GPU, or nothing at all; and how many have memory of it.
fn beside(others: u32, share: Option<f64>) -> Option<Sensors> {
    let fake = crate::gpu::tests::gb10();
    let mut sensors = crate::gpu::tests::sensor(&fake).read(false);
    sensors.gpu.other_processes = Some(others);
    sensors.beside = share.map(|share| Load { share, most: 4242 });
    sensors.programs = (0..others).map(|i| 4242 + i).collect();
    Some(sensors)
}

/// Eight streams whose steps take `times` as long as they do alone.
fn slowed(times: f64) -> impl FnMut(&mut Fake) {
    move |f: &mut Fake| {
        while f.streams() < 8 {
            f.begin(500, 300);
        }
        f.round(2, |n, entries| (took(n, entries) as f64 * times) as u64);
    }
}

/// A remote desktop has memory of the GPU for as long as the machine is up. While it does nothing, there is nothing to say.
#[test]
fn a_program_that_only_holds_memory_is_no_load() {
    for (others, share) in [(2, 0.0), (1, 0.13), (0, 0.0)] {
        let mut b = Bench::new();
        b.input.sensed.sensors = beside(others, Some(share));
        b.run(60, SECOND, &mut |f| f.rest(SECOND));
        b.run(60, 250_000, &mut slowed(1.0));
        assert_eq!(b.opened, Vec::<String>::new(), "{others} with {share}");
        assert!(!b.s.looks_beside(), "the driver is not asked for ever");
    }
}

/// The steps that were timed beside another program are no measure. The warning is there for as long as that goes on, and when it is
/// over the best medians are those of steps that had the GPU to themselves.
#[test]
fn a_busy_program_is_told_until_steps_have_been_timed_without_it() {
    let mut b = Bench::new();
    b.input.sensed.sensors = beside(3, Some(0.4));
    b.run(90, 250_000, &mut slowed(1.0 / 0.6));
    assert_eq!(b.opened, ["started_under_pressure"], "that all steps are slow is not to be seen in the steps");
    let text = b.s.snapshot().anomalies[0].text.clone();
    assert!(text.contains("40 % of the GPU") && text.contains("process 4242") && text.contains("no step has been timed without them"), "{text}");

    b.input.sensed.sensors = beside(2, Some(0.0));
    b.input.sensed.sensors.as_mut().unwrap().programs = vec![1, 2]; // it has ended
    b.run(25, 250_000, &mut slowed(1.0));
    let of = |b: &Bench| b.s.snapshot().anomalies.iter().map(|a| (a.kind.clone(), a.ended_unix_ms.is_some())).collect::<Vec<_>>();
    assert_eq!(of(&b), [("started_under_pressure".to_string(), true)]);
    assert!(!b.s.looks_beside());

    // Beside the best median of the first minute, 1.67 times too long, this would pass for a good speed.
    b.input.sensed.sensors = beside(3, Some(0.4));
    b.run(20, 250_000, &mut slowed(1.5));
    assert_eq!(b.opened, ["started_under_pressure", "step_slow"], "from now on the steps tell");
}

/// Beside a server that computes, the driver of a GB10 counts too little for others: one with 40 % of its time was shown with nothing.
/// So less than before says nothing until the server has no work, or the program is gone.
#[test]
fn a_busy_program_is_not_over_because_the_server_computes_too() {
    // Two seconds before the first request, twenty before it.
    for alone in [2, 20] {
        let hidden = || {
            let mut b = Bench::new();
            b.input.sensed.sensors = beside(3, Some(0.4));
            b.run(alone, SECOND, &mut |f| f.rest(SECOND));
            b.input.sensed.sensors = beside(3, Some(0.0));
            b.run(120, 250_000, &mut slowed(1.0 / 0.6));
            assert!(b.s.is_open(Kind::StartedUnderPressure) && b.s.looks_beside(), "{alone} s: it computes as before");
            b
        };
        let mut b = hidden();
        while b.fake.streams() > 0 {
            b.fake.end(0, "stop");
        }
        b.run(30, SECOND, &mut |f| f.rest(SECOND));
        assert!(!b.s.is_open(Kind::StartedUnderPressure), "{alone} s: the server has no work, and nobody computes");
        assert!(b.s.looks_beside(), "but no step has been timed since");
        assert_eq!(b.opened, ["started_under_pressure"]);

        let mut b = hidden();
        b.input.sensed.sensors = beside(2, Some(0.0));
        b.input.sensed.sensors.as_mut().unwrap().programs = vec![1, 2];
        b.run(25, 250_000, &mut slowed(1.0));
        assert!(!b.s.is_open(Kind::StartedUnderPressure) && !b.s.looks_beside(), "{alone} s: the program has ended");
        assert_eq!(b.opened, ["started_under_pressure"]);
    }
}

/// One that computes all the time is seen beside the server too, if with less than it has. Steps beside it are no measure, however many.
#[test]
fn what_is_seen_of_others_beside_the_servers_steps_counts() {
    let mut b = Bench::new();
    for second in 0..30 {
        b.input.sensed.sensors = beside(3, Some(0.17 + 0.01 * second as f64));
        b.run(1, 250_000, &mut slowed(1.5));
    }
    assert_eq!(b.opened, ["started_under_pressure"]);
    assert!(b.s.is_open(Kind::StartedUnderPressure) && b.s.looks_beside());
}

/// Ten seconds of steps make a best median. One that comes before they are over spoils it.
#[test]
fn a_program_that_comes_while_the_first_steps_are_timed_is_told() {
    let mut b = Bench::new();
    b.input.sensed.sensors = beside(2, Some(0.0));
    b.run(1, SECOND, &mut |f| f.rest(SECOND));
    b.run(4, 250_000, &mut slowed(1.0));
    assert!(!b.s.steps.paces().is_empty() && b.s.looks_beside() && b.opened.is_empty());
    b.input.sensed.sensors = beside(3, Some(0.4));
    b.run(6, 250_000, &mut slowed(1.0));
    assert_eq!(b.opened, ["started_under_pressure"]);
}

/// Nobody asked it anything while the other program ran, so nothing was timed beside it.
#[test]
fn a_busy_program_that_ends_before_the_first_request_leaves_nothing_behind() {
    let mut b = Bench::new();
    b.input.sensed.sensors = beside(1, Some(0.9));
    b.run(30, SECOND, &mut |f| f.rest(SECOND));
    assert!(b.s.is_open(Kind::StartedUnderPressure));
    b.input.sensed.sensors = beside(0, Some(0.0));
    b.run(20, SECOND, &mut |f| f.rest(SECOND));
    assert!(!b.s.is_open(Kind::StartedUnderPressure) && b.s.looks_beside(), "nothing has been timed yet");
    // It comes back, and there is still no measure for a step.
    b.input.sensed.sensors = beside(1, Some(0.9));
    b.run(5, SECOND, &mut |f| f.rest(SECOND));
    assert!(b.s.is_open(Kind::StartedUnderPressure));
}

/// Two seconds of work are a picture that is drawn, not a load. The driver of a GB10 spreads them over 13.
#[test]
fn a_moment_of_work_is_no_load() {
    let mut b = Bench::new();
    for _ in 0..12 {
        b.input.sensed.sensors = beside(1, Some(0.8 * 2.0 / 13.0));
        b.run(13, 250_000, &mut slowed(1.0));
        b.input.sensed.sensors = beside(1, Some(0.0));
        b.run(10, 250_000, &mut slowed(1.0));
    }
    assert_eq!(b.opened, Vec::<String>::new());
}

/// The driver may not answer for a moment.
#[test]
fn an_answer_that_does_not_come_is_no_news() {
    let mut b = Bench::new();
    for _ in 0..5 {
        b.input.sensed.sensors = beside(2, Some(0.0));
        b.run(3, SECOND, &mut |f| f.rest(SECOND));
        b.input.sensed.sensors = beside(2, None);
        b.run(7, SECOND, &mut |f| f.rest(SECOND));
    }
    assert_eq!(b.opened, Vec::<String>::new());
}

/// A driver that does not say what a program computes. Then it is a note, which says so, and it ends with the first steps.
#[test]
fn what_the_driver_does_not_say_is_told_as_such() {
    let mut b = Bench::new();
    b.input.sensed.sensors = beside(2, None);
    b.run(30, SECOND, &mut |f| f.rest(SECOND));
    let a = b.s.snapshot().anomalies[0].clone();
    assert!(
        a.severity == Severity::Info && a.text.starts_with("2 other programs have memory on the GPU, and this server cannot tell whether they compute."),
        "{a:?}"
    );
    b.run(25, 250_000, &mut slowed(1.0));
    assert!(!b.s.is_open(Kind::StartedUnderPressure));
    assert_eq!(b.opened, ["started_under_pressure"]);
    let mut b = Bench::new();
    b.input.sensed.sensors = beside(0, None);
    b.run(30, SECOND, &mut |f| f.rest(SECOND));
    assert_eq!(b.opened, Vec::<String>::new(), "there is nobody");
}

#[test]
fn what_nobody_records_is_unknown_and_not_zero() {
    let mut b = Bench::new();
    b.s.records = false;
    // It has a request, and says nothing.
    b.active = 1;
    b.run(20, SECOND, &mut |f| f.rest(SECOND));
    let f = b.s.frame();
    assert_eq!((f.decode.tokens_per_s, f.prefill.tokens_per_s, f.latency.itl_us), (Rate::default(), Rate::default(), None));
    let unknown = |id: &str| f.memory.rows.iter().find(|r| r.id == id).is_some_and(|r| r.reserved_bytes > 0 && r.used_bytes.is_none());
    assert!(["kv", "checkpoints"].into_iter().all(unknown) && f.memory.available_bytes > 0, "{:?}", f.memory);
    assert_eq!(b.opened, Vec::<String>::new(), "nobody can say that it is stuck");
}

/// The time that this thread has had on a CPU: what a computation costs, whatever else the machine does.
fn cpu_time() -> Duration {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` outlives the call that writes it.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) }, 0);
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

/// The requirement: a tick at sixteen streams with a viewer takes less than 2 ms on this machine. And its memory does not grow.
///
/// Other work on the machine can make most ticks longer, but no tick cheaper: the median counts on the CPU, and by the clock
/// the shortest.
#[test]
fn a_tick_with_a_viewer_is_short_and_the_memory_stays() {
    // What a real engine serves after one request and after two, in turns, every two seconds as the thread reads it.
    let engine = engine();
    let mut pages: VecDeque<String> = (0..2)
        .map(|i| {
            engine.submit(request(i, 50, 40)).unwrap().collect_blocking();
            let mut text = String::new();
            engine.telemetry().render_prometheus(&mut text);
            text
        })
        .collect();

    let mut b = Bench::new();
    let (mut work, mut longest, mut shortest) = (busy(16), 0, [f64::MAX; 3]);
    let mut watched = |b: &mut Bench, seconds: u64, times: &mut [Vec<f64>; 3]| {
        let end = b.now + seconds * SECOND;
        while b.now < end {
            let next = b.now + 250_000;
            while b.fake.now < next {
                work(&mut b.fake);
            }
            let reads = next % (2 * SECOND) == 0;
            b.input.page = if reads { pages.pop_front() } else { None };
            let (t, cpu) = (Instant::now(), cpu_time());
            b.tick(next, &mut |_| {});
            let changed = if reads { serde_json::to_string(&b.s.changed()).unwrap().len() } else { usize::MAX };
            longest = longest.max(serde_json::to_string(&b.s.frame()).unwrap().len());
            let kind = if reads { 2 } else { b.input.second as usize };
            times[kind].push((cpu_time() - cpu).as_secs_f64() * 1e3);
            shortest[kind] = shortest[kind].min(t.elapsed().as_secs_f64() * 1e3);
            assert!(changed > 1_000, "{changed} B of changes");
            pages.extend(b.input.page.take());
        }
    };
    let mut times = [vec![], vec![], vec![]];
    watched(&mut b, 900, &mut times);
    assert_eq!(b.s.table.recent().count(), 256);
    let before = heap();
    times.iter_mut().for_each(Vec::clear);
    times.iter_mut().for_each(|t| t.reserve(4_000));
    let reserved = heap() - before;
    watched(&mut b, 900, &mut times);
    let grown = heap() - before - reserved;
    let medians = times.each_mut().map(|t| {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    });
    let [tick, second, with_page] = medians;
    println!("a tick at c16 with a viewer: {tick:.3} ms, once a second {second:.3} ms, with /metrics every other second {with_page:.3} ms");
    println!("the longest frame has {longest} B; the heap has grown by {grown} B in 15 minutes");
    assert!(medians.iter().chain(&shortest).all(|ms| *ms < 2.0), "{medians:?}, by the clock at least {shortest:?}");
    assert!(grown.abs() < 64 << 10, "{grown} B in 15 simulated minutes");
}

/// Somebody opens the page when the server has run for an hour: they get no more than whoever came after half of it, and nothing
/// of that hour is missing in its totals and in its minutes.
#[test]
fn whoever_comes_after_an_hour_sees_the_hour_and_gets_no_more_than_others() {
    let mut b = Bench::new();
    let mut work = busy(16);
    let pages = |b: &Bench| [serde_json::to_string(&b.s.snapshot()).unwrap(), b.s.past(Resolution::Second).json(), b.s.past(Resolution::Minute).json()];
    b.run(1_800, SECOND, &mut work);
    let early = pages(&b).map(|page| page.len());
    b.run(1_800, SECOND, &mut work);
    let late = pages(&b);
    let sizes = late.each_ref().map(String::len);
    println!("B of a snapshot, ten minutes by the second and the time by the minute: {early:?} after half an hour, {sizes:?} after an hour");
    // The minutes are still filling up: a day has room.
    assert!((0..2).all(|i| sizes[i] < early[i] * 11 / 10) && sizes[2] < 3 * early[2], "{early:?} {sizes:?}");
    let read = |page: &str| serde_json::from_str::<serde_json::Value>(page).unwrap();
    let [snapshot, seconds, minutes] = late.each_ref().map(|page| read(page));
    assert_eq!(snapshot["recent"].as_array().unwrap().len(), 256);
    let written = snapshot["frame"]["decode"]["tokens_total"].as_u64().unwrap();
    // What the last step wrote may not be read yet.
    assert!(written <= b.fake.written && written + 32 >= b.fake.written, "{written} of {}", b.fake.written);
    let rates = |page: &serde_json::Value| page["columns"]["decode_tokens_per_s"].as_array().unwrap().iter().map(|v| v.as_f64()).collect::<Vec<_>>();
    // Each of them is known. In a second in which only prompts were read the rate is 0.
    for (rates, all) in [(rates(&seconds), 600), (rates(&minutes), 60)] {
        let known: Vec<f64> = rates.into_iter().flatten().collect();
        assert!(known.len() == all && known.iter().filter(|rate| **rate > 0.0).count() * 100 > 98 * all, "{known:?}");
    }
}

/// The sampler of a running engine, without the thread: a tick when the test asks for one.
struct Watching {
    s: Sampler,
    probe: Probe,
    input: Input,
}

impl Watching {
    fn new(engine: &Arc<Engine>) -> Watching {
        let Sources { exposition, facts, weights, plan, .. } = sources(engine);
        let telemetry = engine.telemetry();
        let fixed = Fixed { facts, weights, plan, records: telemetry.enabled(), epoch_unix_us: telemetry.epoch_unix_us() };
        let probe = Probe {
            engine: engine.clone(),
            exposition,
            series: Arc::default(),
            sensor: None,
            host: Host::new("/".into()),
            files: vec![],
            profile_mem: false,
            cursor: 0,
            spans: vec![],
            pauses: Pauses::default(),
            shares: Shares::default(),
            looks_beside: true,
            given_up: Arc::default(),
            at: None,
        };
        Watching { s: Sampler::new(fixed), probe, input: Input::new() }
    }

    /// The first tick of a new second, whatever the clock says.
    fn tick(&mut self) {
        self.probe.at = None;
        let now = self.probe.gather(&mut self.input, true, &Verdicts::default());
        self.s.tick(now, &mut self.input, &|id| self.probe.ending(id));
    }

    /// Ticks until the engine has nothing to do and no row is open. An engine that writes no last span closes them a second later.
    fn settle(&mut self) {
        let t = Instant::now();
        while self.s.table.rows() > 0 || self.probe.engine.stats().active + self.probe.engine.stats().queued > 0 {
            assert!(t.elapsed() < Duration::from_secs(30), "{:?}", self.s.frame().requests);
            std::thread::sleep(Duration::from_millis(20));
            self.tick();
        }
        // The spans of the last program.
        std::thread::sleep(Duration::from_millis(6));
        self.tick();
    }
}

/// The requirement: requests that start, end and are cancelled at random; the tokens of the spans are those of the records.
#[test]
fn live_tokens_are_those_of_the_records_and_no_row_stays_open() {
    for seed in 1..=3u64 {
        let engine = Arc::new(engine());
        let records = engine.telemetry().attach_exporter(64).unwrap();
        let mut w = Watching::new(&engine);
        // Nothing but the spans.
        w.probe.exposition = Box::new(|_| {});
        let mut dice = Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut running = vec![];
        for i in 0..16 {
            running.push(engine.submit(request(i, 10 + dice.roll(150) as u32, 1 + dice.roll(60) as u32)).unwrap());
            std::thread::sleep(Duration::from_millis(dice.roll(12)));
            if dice.roll(3) == 0 {
                drop(running.swap_remove(dice.roll(running.len() as u64) as usize));
                // which cancels it
            }
            w.tick();
        }
        running.into_iter().for_each(|g| _ = g.collect_blocking());
        w.settle();
        let records: BTreeMap<u64, (u32, u32, String)> =
            records.try_iter().map(|r| (r.request, (r.completion_tokens, r.cached_tokens, r.finish.to_string()))).collect();
        assert!(records.len() > 8, "{records:?}");
        let f = w.s.frame();
        assert_eq!(f.decode.tokens_total, records.values().map(|r| r.0 as u64).sum::<u64>(), "seed {seed}");
        assert_eq!((w.s.table.missed(), f.spans_lost, f.requests.len()), (0, 0, 0));
        // One by one as well. A request that was cancelled before it ran has no record.
        let of = |r: &Request| (r.id, (r.output_tokens, r.cached_tokens, r.finish.clone().unwrap()));
        let rows: BTreeMap<u64, _> = w.s.table.recent().filter(|r| records.contains_key(&r.id)).map(of).collect();
        assert_eq!(rows, records, "seed {seed}");
        assert!(w.s.table.recent().filter(|r| !records.contains_key(&r.id)).all(|r| r.output_tokens == 0 && r.finish.as_deref() == Some("cancelled")));
        assert!(f.memory.slots.iter().all(|s| !s.active));
    }
}

/// The engine's log may end a request before its last spans are read, and steps may be lost at any time. Every token counts once all the
/// same, and every row ends with as many as its request had.
#[test]
fn every_token_counts_once_whatever_is_lost_and_whoever_ends_a_request() {
    let mut early = 0;
    for seed in 1..=10u64 {
        let (mut b, mut dice) = (Bench::new(), Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        b.fake.dice = Dice(seed);
        let (mut tokens, mut came, mut ended) = (BTreeMap::new(), 0, false);
        while b.now < 45 * SECOND {
            // The engine is always ahead of its reader. After 40 seconds nobody asks for anything more, and the reader catches up.
            let (before, now) = (b.now, b.now + 1 + dice.roll(600_000));
            while b.fake.now < now + SECOND {
                if b.now < 40 * SECOND {
                    while b.fake.streams() < 4 {
                        let (prompt, answer) = (100 + b.fake.dice.roll(300) as u32, 1 + b.fake.dice.roll(60) as u32);
                        b.fake.begin(prompt, answer);
                    }
                    b.fake.round(2, took);
                } else {
                    while b.fake.streams() > 0 {
                        b.fake.end(0, "cancelled");
                    }
                    (ended, _) = (true, b.fake.rest(SECOND));
                }
            }
            b.fake.until(now, &mut b.input.events);
            for e in &b.input.events {
                match e.what {
                    What::Submitted { .. } => came += 1,
                    What::Finished { tokens: n, .. } => _ = tokens.insert(e.request, n),
                    _ => {}
                }
            }
            let all = b.input.events.len();
            if dice.roll(2) == 0 {
                b.input.events.retain(|e| !matches!(e.what, What::Step(_)) || dice.roll(3) > 0);
            }
            b.input.lost = (all - b.input.events.len()) as u64;
            // The engine is asked for its requests a moment after its spans were read, and some have come and gone since.
            let asked = now + dice.roll(300_000);
            let since = || b.fake.events.iter().take_while(|e| e.end <= asked);
            let over: Vec<u64> = since().filter(|e| matches!(e.what, What::Finished { .. })).map(|e| e.request).collect();
            let new = since().filter(|e| matches!(e.what, What::Submitted { .. })).count();
            b.input.sensed.active = (came + new - tokens.len() - over.len()) as u32;
            b.input.second = now / SECOND != before / SECOND;
            (b.now, b.input.unix_ms) = (now, (EPOCH + now) / 1000);
            let ending = |id: u64| (over.contains(&id) || tokens.contains_key(&id)).then_some(Some("length"));
            b.s.tick(now, &mut b.input, &ending);
            early += b.s.table.recent().filter(|r| over.contains(&r.id)).count();
        }
        assert!(ended && tokens.len() > 100, "{} requests", tokens.len());
        assert_eq!((b.s.table.rows(), b.s.frame().decode.tokens_total), (0, b.fake.written), "seed {seed}");
        for r in b.s.table.recent() {
            assert_eq!(r.output_tokens, tokens[&r.id], "request {} of seed {seed}", r.id);
        }
    }
    assert!(early > 10, "the log was ahead of the spans {early} times");
}

/// Spans with any arguments in any order, losses, a log that says anything, and pages that are cut anywhere: the numbers may be odd then,
/// but they are numbers, and whoever reads a page can read it.
#[test]
fn whatever_is_recorded_every_page_can_be_read() {
    const KINDS: [SpanKind; 9] = {
        use SpanKind::*;
        [QueueWait, Restore, PrefillChunk, FirstToken, DecodeStep, BatchStep, TraceParent, Submitted, Finished]
    };
    const ODD: [u64; 10] = [0, 1, 2, 5, 64, 4_096, 131_072, u32::MAX as u64, u64::MAX - 1, u64::MAX];
    const LINES: [&str; 12] = [
        "sparkplug_build_info{version=\"é\\\"\\n\",git_sha=\"\"} 1",
        "sparkplug_decode_tokens_total 1e300",
        "sparkplug_prefill_rows_total -5",
        "sparkplug_prompt_tokens_cached_total NaN",
        "sparkplug_ram_tier_budget_bytes 1e300",
        "sparkplug_ram_tier_used_bytes -1e300",
        "sparkplug_ssd_prefix_cache_budget_bytes 9e18",
        "sparkplug_weight_scrub_mismatches_total 1e12",
        "sparkplug_weight_scrub_last_pass_timestamp_seconds 1e300",
        "sparkplug_head_audit_disagreements_total 1e300",
        "sparkplug_panics_total{where=\"é\"} +Inf",
        "# TYPE é \u{fffd}",
    ];
    for seed in 1..=12u64 {
        let (mut b, mut dice) = (Bench::new(), Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut now = 0;
        for _ in 0..150 {
            now += [1, 5_000, 250_000, SECOND, 3 * SECOND, 90 * SECOND][dice.roll(6) as usize];
            b.input.events.clear();
            for _ in 0..dice.roll(60) {
                let mut args = [0; 4].map(|_: u64| ODD[dice.roll(10) as usize]);
                if dice.roll(2) == 0 {
                    args[1] = StepShapeWord { batch: dice.roll(18) as u8, graph_batch: 1, k: 1, rows: 2, n_emit: dice.roll(3) as u8, n_acc: 1 }.pack();
                }
                let (start_us, dur_us) = (now - dice.roll(now.min(2 * SECOND) + 1), [0, 1, 18_000, 3 * SECOND][dice.roll(4) as usize]);
                let (kind, mode, slot) = (KINDS[dice.roll(9) as usize], dice.roll(5) as u8, [0, 1, 15, 16, u32::MAX][dice.roll(5) as usize]);
                b.input.events.extend(crate::events::event(&Span { kind, mode, slot, request: dice.roll(40), start_us, dur_us, args }));
            }
            b.input.lost = if dice.roll(5) == 0 { dice.roll(1_000) } else { 0 };
            b.input.page = (dice.roll(3) == 0).then(|| {
                let mut page: String = (0..dice.roll(9)).map(|_| LINES[dice.roll(12) as usize].to_string() + "\n").collect();
                let cut = dice.roll(page.len() as u64 + 1) as usize;
                page.truncate((0..=cut).rev().find(|i| page.is_char_boundary(*i)).unwrap_or(0));
                page
            });
            b.input.second = dice.roll(3) > 0;
            (b.input.sensed.active, b.input.sensed.queued, b.input.sensed.leased) = (dice.roll(9) as u32, dice.roll(9) as u32, dice.roll(99) as u32);
            b.input.sensed.verdicts = (0..dice.roll(3)).map(|_| (dice.roll(40), dice.roll(8) as u8)).collect();
            b.input.unix_ms = [EPOCH / 1000 + now / 1000, dice.roll(EPOCH)][(dice.roll(20) == 0) as usize];
            b.s.tick(now, &mut b.input, &|id| [None, Some(None), Some(Some("stop"))][(id % 3) as usize]);

            let (snapshot, mut text) = (b.s.snapshot(), String::new());
            let json = serde_json::to_string(&snapshot).unwrap();
            let read: Snapshot = serde_json::from_str(&json).unwrap_or_else(|e| panic!("{e}, seed {seed}: {json}"));
            assert_eq!((read.recent.len(), read.series.len()), (snapshot.recent.len(), snapshot.series.len()));
            for page in [b.s.ledger(), b.s.rules(), b.s.past(Resolution::Second).json(), serde_json::to_string(&b.s.changed()).unwrap()] {
                serde_json::from_str::<serde_json::Value>(&page).unwrap_or_else(|e| panic!("{e}, seed {seed}: {page}"));
            }
            b.s.export(&mut text);
            for line in text.lines().filter(|l| !l.starts_with('#')) {
                assert!(crate::prom::sample(line).is_some_and(|(_, v)| v.is_finite()), "{line}");
            }
            let (_, done) = b.s.news();
            assert!(done.iter().all(|r| b.s.request(r.id).is_some_and(|now| now.id == r.id)) && done.len() <= 256);
        }
    }
}

/// The engine reads the ends of several prompts in one pass, and writes a span for each of them.
#[test]
fn passes_count_as_the_engine_counts_them_however_many_prompts_they_read() {
    let engine = Arc::new(engine());
    let mut w = Watching::new(&engine);
    w.probe.exposition = Box::new(|_| {});
    let chunks = || {
        let (telemetry, mut spans) = (engine.telemetry(), vec![]);
        telemetry.ring.read_from(&mut 0, &mut spans);
        spans.iter().filter(|s| s.kind == SpanKind::PrefillChunk).count() as u64
    };
    // Once more if every prompt had passes of its own.
    let packed = (0..20).any(|round| {
        let running: Vec<_> = (0..4).map(|i| engine.submit(request(4 * round + i, 150, 2)).unwrap()).collect();
        running.into_iter().for_each(|g| _ = g.collect_blocking());
        w.settle();
        chunks() > engine.stats().prefill_passes
    });
    assert!(packed, "a pass over more than one prompt");
    let (stats, track) = (engine.stats(), &w.s.prompts.track);
    assert_eq!((track.runs(), track.total()), (stats.prefill_passes, w.s.frame().prefill.computed_total));
}

/// A program whose spans came in two parts, further apart than the sampler waits, ran once.
#[test]
fn a_program_that_is_read_late_counts_its_time_once() {
    let run = |late: bool| {
        let mut b = Bench::new();
        (0..8).for_each(|_| _ = b.fake.begin(1_000, 100_000));
        for i in 1..200u64 {
            b.fake.round(2, took);
            let end = b.fake.now - 60;
            if late {
                let half = b.fake.events.len() - 5;
                let rest = b.fake.events.split_off(half);
                b.fake.until(end + 1_000, &mut b.input.events);
                b.input.second = false;
                b.s.tick(end + 1_000, &mut b.input, &|_| None);
                // Nothing for longer than that, so that the first half goes on record.
                b.input.events.clear();
                b.s.tick(end + 1_000 + 2 * LATE, &mut b.input, &|_| None);
                b.fake.events = rest;
            }
            let now = end + 15_000;
            b.fake.until(now, &mut b.input.events);
            b.input.second = i % 20 == 0;
            b.s.tick(now, &mut b.input, &|_| None);
        }
        let f = b.s.frame();
        (f.decode.tokens_total, f.decode.busy_ratio, f.decode.tokens_per_s.now, f.decode.pays_above)
    };
    assert_eq!(run(true), run(false));
}

/// A name that changes in the engine must not go unnoticed here.
#[test]
fn the_engines_page_has_the_series_that_are_read_here() {
    let engine = engine();
    engine.submit(request(1, 40, 8)).unwrap().collect_blocking();
    let mut text = String::new();
    engine.telemetry().render_prometheus(&mut text);
    let mut page = Page::default();
    page.read(&text);
    // Those that stall the server counts.
    for name in WATCHED.into_iter().filter(|name| !name.contains("stalled")).chain(["sparkplug_decode_tokens_total", "sparkplug_prefill_rows_total"]) {
        assert!(page.sum(name).is_some(), "{name}");
    }
}

/// Some source of `/metrics` panics. The spans are read all the same, the series are those of the page before, and the warning about a
/// panic does not need the page to say so.
#[test]
fn a_page_that_cannot_be_read_takes_nothing_with_it() {
    let engine = Arc::new(engine());
    let mut w = Watching::new(&engine);
    let (telemetry, breaks) = (engine.telemetry().clone(), Arc::new(AtomicBool::new(false)));
    let broken = breaks.clone();
    w.probe.exposition = Box::new(move |out| {
        out.push_str("sparkplug_half_a_page 1\n");
        if broken.load(SeqCst) {
            std::panic::resume_unwind(Box::new("a source of the page")); // as a panic does, without its message
        }
        telemetry.render_prometheus(out);
    });
    w.tick();
    let series = w.s.snapshot().series;
    assert!(series.len() > 100 && !w.s.is_open(Kind::Panic));

    breaks.store(true, SeqCst);
    engine.telemetry().panicked(sparkplug_core::telemetry::PanicSite::Http);
    engine.submit(request(1, 40, 8)).unwrap().collect_blocking();
    w.settle();
    let s = w.s.snapshot();
    assert_eq!((s.series, s.frame.decode.tokens_total, s.recent.len()), (series, 8, 1));
    assert!(w.s.is_open(Kind::Panic));

    breaks.store(false, SeqCst);
    w.tick();
    let s = w.s.snapshot();
    assert_eq!(s.series["sparkplug_panics_total{where=\"http\"}"], 1.0);
    assert_eq!(s.anomalies.iter().filter(|a| a.kind == "panic").count(), 1, "the page has no news of it");
}

/// The text of `/metrics` is 100 kB and more, and it is read every other second.
#[test]
fn the_room_for_the_page_is_kept_from_one_reading_to_the_next() {
    let engine = Arc::new(engine());
    let mut w = Watching::new(&engine);
    let (tell, room) = std::sync::mpsc::channel();
    let telemetry = engine.telemetry().clone();
    w.probe.exposition = Box::new(move |out| {
        tell.send((out.len(), out.capacity())).unwrap();
        telemetry.render_prometheus(out);
    });
    w.tick();
    let text = w.input.page.as_ref().unwrap().len();
    // Ticks of the same second, which have no page.
    (0..3).for_each(|_| _ = w.probe.gather(&mut w.input, true, &Verdicts::default()));
    w.tick();
    let room: Vec<_> = room.try_iter().collect();
    let last = room.last().unwrap();
    assert!(room.len() >= 2 && last.0 == 0 && last.1 >= text, "{room:?} for {text} B");
}

/// Four slots, two places in the queue, seven requests. Submission and terminal spans show the requests that wait,
/// those cancelled before they ran and those refused.
#[test]
fn requests_that_wait_are_counted_and_where_the_engine_tells_of_them_shown() {
    let engine = Arc::new(engine_with(|c| (c.queue_capacity, c.default_k) = (2, 1)));
    let mut w = Watching::new(&engine);
    let mut i = 0;
    let mut submit = |prompt, tokens| {
        i += 1;
        engine.submit(request(i, prompt, tokens))
    };
    // Once more if the machine was so slow that the four were done before the sampler looked.
    let (f, running, waits, leaves) = (0..20)
        .find_map(|_| {
            // One after the other: how many may come at once is the queue's affair.
            let begun = |mut g: Generation| {
                g.next_blocking().expect("generation ended before the first event");
                g
            };
            let running: Vec<_> = (0..4).map(|_| begun(submit(20, 1_000).unwrap())).collect();
            let (waits, leaves, refused) = (submit(30, 7), submit(40, 9), submit(50, 11));
            // A concurrent writer may temporarily hide a submission behind an unfinished span.
            let submitted = engine.telemetry().ring.written();
            w.tick();
            let stats = engine.stats();
            if w.probe.cursor >= submitted && (stats.active, stats.queued, refused.is_err()) == (4, 2, true) {
                return Some((w.s.frame(), running, waits.unwrap(), leaves.unwrap()));
            }
            drop((running, waits, leaves, refused));
            w.settle();
            None
        })
        .expect("a moment in which two requests wait");

    assert!(w.s.tells_waiting, "missing submission spans");
    assert_eq!((f.load.active, f.load.queued, f.requests.len()), (4, 2, 6));
    let (waited, left) = (waits.id.0, leaves.id.0);
    for (id, prompt, tokens) in [(waited, 30, 7), (left, 40, 9)] {
        let r = f.requests.iter().find(|r| r.id == id).unwrap_or_else(|| panic!("missing queued request {id}"));
        assert_eq!((r.state, r.slot, r.cache.as_deref(), r.kv_bytes, r.ring_bytes), (Phase::Queued, None, None, 0, 0));
        assert_eq!((r.prompt_tokens, r.max_new_tokens, r.k, r.flags.join(" ").as_str()), (prompt, tokens, 1, "ignore_eos"));
    }
    drop((leaves, running));
    waits.collect_blocking();
    w.settle();
    let ended = |id: u64| w.s.table.recent().find(|r| r.id == id).and_then(|r| r.finish.as_deref());
    assert_eq!((ended(waited), ended(left)), (Some("length"), Some("cancelled")));
    let refused: Vec<_> = w.s.table.recent().filter(|r| r.finish.as_deref() == Some("rejected")).map(|r| (r.prompt_tokens, r.output_tokens, r.slot)).collect();
    assert_eq!(refused.last().copied(), Some((50, 0, None)), "{refused:?}");
}

/// The engine's log keeps its last 4,096 entries. What it has forgotten goes on all the same, whether it runs or waits, and though one
/// of those that have left the queue is still on its way out.
#[test]
fn requests_that_the_log_has_forgotten_go_on() {
    let engine = Arc::new(engine_with(|c| (c.max_concurrency, c.queue_capacity) = (1, 2)));
    let mut w = Watching::new(&engine);
    let (first, hold) = holding();
    let runs = engine.submit(first).unwrap();
    let t = Instant::now();
    while engine.stats().active == 0 {
        assert!(t.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(1));
    }
    let waits = engine.submit(request(1, 20, 4)).unwrap();
    // Each of them comes and leaves at once, which is two entries.
    let last = (0..2_100).fold(waits.id, |_, i| engine.submit(request(2 + i, 10, 1)).unwrap().id);
    assert_eq!([runs.id, waits.id].map(|id| engine.request_log(id).len()), [0, 0]);
    assert_eq!(([waits.id, last].map(|id| engine.is_queued(id)), engine.stats().queued), ([true; 2], 1));

    assert_eq!([waits.id, last].map(|id| w.probe.ending(id.0)), [None; 2]);
    w.s.unsure = true; // so that nobody has to have been quiet for a second
    w.tick();
    let rows: Vec<u64> = w.s.frame().requests.iter().map(|r| r.id).collect();
    assert_eq!(rows, [runs.id, waits.id, last].map(|id| id.0));
    drop(hold);
    drop(runs.collect_blocking());
    waits.collect_blocking();
    w.settle();
}

/// Whoever has lost the last span of a request asks the engine's log how it ended. One that the engine had to refuse has not
/// failed, there as in its spans.
#[test]
fn a_refused_request_is_no_failed_one_where_its_last_span_is_lost() {
    /// Allows no token.
    #[derive(Debug, Clone)]
    struct Nothing;
    impl Constraint for Nothing {
        fn masks(&mut self, _: &[TokenId], _: &mut [u64]) {}
        fn draft(&mut self, _: &mut [TokenId], _: usize) -> usize {
            0
        }
        fn commit(&mut self, _: &[TokenId]) {}
        fn boxed(&self) -> Box<dyn Constraint> {
            Box::new(Nothing)
        }
    }
    let engine = Arc::new(engine());
    let w = Watching::new(&engine);
    let refused = engine.submit(GenerateRequest { constraint: Some(Box::new(Nothing)), ignore_eos: false, ..request(1, 20, 4) }).unwrap();
    let id = refused.id.0;
    refused.collect_blocking();
    assert_eq!(w.probe.ending(id), Some(Some("rejected")));
}

/// `--no-telemetry`: the engine still counts its requests and their tokens, and each request that runs holds one slot.
#[test]
fn an_engine_that_records_nothing_still_counts() {
    let engine = Arc::new(engine_with(|c| c.telemetry.enabled = false));
    let mut w = Watching::new(&engine);
    (0..2).for_each(|_| _ = engine.submit(request(1, 40, 8)).unwrap().collect_blocking());
    w.settle();
    let f = w.s.frame();
    assert_eq!((f.decode.tokens_total, f.prefill.computed_total + f.prefill.restored_total), (16, 80));
    assert_eq!(f.prefill.restored_total, engine.stats().cached_tokens);
    assert_eq!((f.load.slots_leased, f.requests.len(), f.decode.tokens_per_s), (0, 0, Rate::default()));
    // Once more if the machine was so slow that the request was done before the sampler looked.
    let seen = (0..20).any(|_| {
        let mut g = engine.submit(request(2, 40, 1_000)).unwrap();
        g.next_blocking().expect("generation ended before the first event");
        w.tick();
        let f = w.s.frame();
        let rings = f.memory.rows.iter().find(|r| r.id == "rings").unwrap();
        assert_eq!((f.load.slots_leased, rings.used_bytes), (f.load.active, Some(f.load.active as u64 * w.s.facts.ring_bytes_per_slot)));
        f.load.active == 1
    });
    assert!(seen, "a moment in which one request runs");
}

/// The requirement: a reader that falls a whole ring behind says so, and shows no request that is over.
#[test]
fn a_reader_a_whole_ring_behind_reports_the_loss_and_has_no_ghosts() {
    let engine = Arc::new(engine_with(|c| c.telemetry.ring_capacity = 64));
    // Once more if the machine was so slow that the first look came too late, or the last request was over before the second.
    let (mut w, id, last) = (0..20).find_map(|_| falls_behind(&engine)).expect("a reader that is in time once");
    let f = w.s.frame();
    assert!(f.spans_lost > 64, "{}", f.spans_lost);
    let open: Vec<u64> = f.requests.iter().map(|r| r.id).collect();
    assert_eq!(open, [last.id.0], "the one that runs, and no ghost of those that do not");
    assert_eq!(w.s.table.recent().find(|r| r.id == id).and_then(|r| r.finish.clone()).as_deref(), Some("length"));
    drop(last);
    w.settle();
    assert!(w.s.is_open(Kind::SpansLost));
}

/// A sampler that saw a request begin, missed its end and all of four others, and looks again while a last one runs: with the id of the
/// first and the last one itself.
fn falls_behind(engine: &Arc<Engine>) -> Option<(Watching, u64, Generation)> {
    let mut w = Watching::new(engine);
    w.probe.cursor = engine.telemetry().ring.written();
    let mut first = engine.submit(request(1, 100, 400)).unwrap();
    let id = first.id.0;
    first.next_blocking().expect("generation ended before the first event");
    w.tick();
    let in_time = (w.s.table.rows(), w.s.frame().spans_lost) == (1, 0);
    first.collect_blocking();
    (2..6).for_each(|i| _ = engine.submit(request(i, 50, 60)).unwrap().collect_blocking());
    let mut last = engine.submit(request(9, 80, 800)).unwrap();
    for _ in 0..4 {
        last.next_blocking();
    }
    w.tick();
    (in_time && engine.stats().active == 1).then_some((w, id, last))
}

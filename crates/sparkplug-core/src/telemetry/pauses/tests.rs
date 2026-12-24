//! Every scenario is a hand-written course of spans whose answer can be added up on paper. Times in µs.
use super::*;
use crate::telemetry::{CacheOutcome, DraftSource, Ending, Telemetry, TelemetryConfig};
use PauseCause::*;

/// An engine's thread that does one thing after the other, and writes its spans as it goes.
struct Engine {
    now: u64,
    spans: Vec<Span>,
}

impl Engine {
    fn new() -> Engine {
        Engine { now: 1_000, spans: vec![] }
    }

    fn span(&mut self, kind: SpanKind, request: u64, dur: u64, args: [u64; 4]) {
        self.spans.push(Span { kind, mode: 0, slot: 0, request, start_us: self.now, dur_us: dur, args });
    }

    /// One pass over the prompts of `segments`: request and rows.
    fn pass(&mut self, dur: u64, segments: &[(u64, u64)]) {
        // The span of a later segment ends later: the engine puts it down after the one before it.
        let n = segments.len() as u64;
        segments.iter().zip(1..).for_each(|(&(request, rows), i)| self.span(SpanKind::PrefillChunk, request, dur - 10 * (n - i), [0, rows, 0, 0]));
        self.now += dur;
    }

    fn restore(&mut self, request: u64, dur: u64, from: RestoreSource) {
        let cache = CacheOutcome::Continuation;
        self.span(SpanKind::Restore, request, dur, [64, 64, 100, RestoreNote { cache, from, loss: None }.pack()]);
        self.now += dur;
    }

    fn program(&mut self, kind: SpanKind, requests: &[u64], batch: u8, dur: u64, note: StepNote) {
        let shape = StepShapeWord { batch, graph_batch: requests.len() as u8, k: 0, rows: 1, n_emit: 1, n_acc: 0 };
        requests.iter().for_each(|&r| self.span(kind, r, dur, [0, shape.pack(), 0, note.pack()]));
        self.now += dur;
    }

    fn first(&mut self, request: u64) {
        self.program(SpanKind::FirstToken, &[request], 1, 20_000, StepNote::default());
    }

    fn step(&mut self, requests: &[u64], dur: u64) {
        self.program(SpanKind::DecodeStep, requests, requests.len() as u8, dur, StepNote::default());
    }

    fn pauses(&self) -> Vec<Pause> {
        let mut p = Pauses::default();
        self.spans.iter().filter_map(|s| p.apply(s)).collect()
    }

    fn last(&self) -> Pause {
        *self.pauses().last().unwrap()
    }
}

/// The parts that are not nothing.
fn parts(p: &Pause) -> Vec<(PauseCause, u64)> {
    PauseCause::ALL.into_iter().map(|c| (c, p.by[c as usize])).filter(|(_, us)| *us > 0).collect()
}

/// A stream that writes a token every 20 ms, and between two of them the engine reads 4,096 rows of another prompt in 300 ms.
#[test]
fn a_prompt_read_between_two_tokens_is_the_cause_of_the_pause() {
    let mut e = Engine::new();
    e.first(1);
    e.step(&[1], 20_000);
    e.pass(300_000, &[(2, 4_096)]);
    e.step(&[1], 20_000);
    let all = e.pauses();
    assert_eq!(all.len(), 2, "one gap for every token after the first");
    assert_eq!((all[0].gap_us, all[0].lost_us(), all[0].is_long()), (20_000, 0, false));
    let p = all[1];
    assert_eq!((p.request, p.gap_us, p.lost_us(), p.rows, p.streams), (1, 320_000, 300_000, 4_096, 1));
    assert_eq!((parts(&p), p.cause(), p.is_long()), (vec![(Prompt, 300_000)], Prompt, true));
    assert_eq!(p.end_us, 1_000 + 3 * 20_000 + 300_000);
}

#[test]
fn a_pass_over_two_prompts_takes_its_time_once_and_its_rows_all() {
    let mut e = Engine::new();
    e.first(1);
    e.pass(200_000, &[(2, 1_000), (3, 24)]);
    e.step(&[1], 20_000);
    assert_eq!((parts(&e.last()), e.last().rows), (vec![(Prompt, 200_000)], 1_024));
}

/// Two streams in one program wait the same time for the same thing, and neither counts the other's part of the program.
#[test]
fn streams_of_one_program_lose_the_same() {
    let mut e = Engine::new();
    e.first(1);
    e.first(2);
    e.step(&[1, 2], 30_000);
    e.pass(150_000, &[(3, 2_048)]);
    e.step(&[1, 2], 30_000);
    let all = e.pauses();
    for p in &all[2..] {
        assert_eq!((p.gap_us, parts(p), p.streams), (180_000, vec![(Prompt, 150_000)], 2));
    }
    // The first gap of stream 1 has the first token of stream 2 in it, which was a program of its own.
    assert_eq!((all[0].gap_us, parts(&all[0])), (50_000, vec![(OtherSteps, 20_000)]));
    assert_eq!((all[1].gap_us, parts(&all[1])), (30_000, vec![]));
}

#[test]
fn a_restore_is_told_by_where_it_read() {
    for (from, cause) in [(RestoreSource::Nothing, Slot), (RestoreSource::Slot, Slot), (RestoreSource::Ram, Ram), (RestoreSource::Ssd, Ssd)] {
        let mut e = Engine::new();
        e.first(1);
        e.restore(2, 400_000, from);
        e.pass(50_000, &[(2, 100)]);
        e.step(&[1], 20_000);
        let mut want = vec![(Prompt, 50_000), (cause, 400_000)];
        want.sort_unstable();
        assert_eq!((parts(&e.last()), e.last().cause()), (want, cause));
    }
}

/// A step that captured its graph took that long more; what is left of it is judged like any other step.
#[test]
fn a_captured_graph_and_a_slow_step_are_told_apart() {
    let mut e = Engine::new();
    e.first(1);
    (0..20).for_each(|_| e.step(&[1], 20_000));
    e.program(SpanKind::DecodeStep, &[1], 1, 620_000, StepNote { graph_us: 600_000, ..Default::default() });
    assert_eq!((parts(&e.last()), e.last().cause()), (vec![(Graph, 600_000)], Graph));
    e.step(&[1], 170_000);
    let p = e.last();
    assert_eq!((p.gap_us, parts(&p), p.cause(), p.is_long()), (170_000, vec![(SlowStep, 150_000)], SlowStep, true));
}

/// Sixteen streams may take 120 ms for every step: slow, but no pause.
#[test]
fn a_shape_that_always_takes_long_does_not_pause() {
    let mut e = Engine::new();
    e.program(SpanKind::FirstToken, &[1], 1, 120_000, StepNote::default());
    (0..20).for_each(|_| e.step(&[1], 120_000));
    assert!(e.pauses().iter().all(|p| p.lost_us() == 0 && !p.is_long()));
}

#[test]
fn a_client_that_does_not_read_is_waited_for_whatever_else_went_on() {
    let mut e = Engine::new();
    e.first(1);
    e.first(2);
    (0..10).for_each(|_| e.step(&[2], 20_000));
    e.pass(300_000, &[(3, 4_096)]);
    e.program(SpanKind::DecodeStep, &[1, 2], 2, 20_000, StepNote { waited: true, ..Default::default() });
    let all = e.pauses();
    let of_1 = all.iter().find(|p| p.request == 1).unwrap();
    // Everything since the token of stream 1 but the step that ended it: the first token and ten steps of stream 2, and the pass.
    assert_eq!((of_1.gap_us, parts(of_1), of_1.cause()), (540_000, vec![(Client, 520_000)], Client));
}

#[test]
fn time_that_no_span_covers_is_unknown() {
    let mut e = Engine::new();
    e.first(1);
    e.now += 250_000;
    e.pass(100_000, &[(2, 1_024)]);
    e.step(&[1], 20_000);
    assert_eq!((parts(&e.last()), e.last().cause()), (vec![(Prompt, 100_000), (Unknown, 250_000)], Unknown));
}

/// The parts of a gap and its own step are the gap, in a course that has some of everything.
#[test]
fn nothing_is_counted_twice_or_left_out() {
    let mut e = Engine::new();
    e.first(1);
    e.first(2);
    e.first(3);
    for i in 0..50 {
        if i % 7 == 0 {
            e.restore(4, 3_000 + i, RestoreSource::Ram);
        }
        if i % 5 == 0 {
            e.pass(70_000 + i, &[(4, 512), (5, 512)]);
        }
        e.now += i % 3;
        e.step(&[1, 2], 20_000 + 900 * (i % 11));
        e.program(SpanKind::DecodeStep, &[3], 3, 15_000, StepNote::default());
    }
    let all = e.pauses();
    assert_eq!(all.len(), 150);
    for stream in 1..=3 {
        let sum = |of: fn(&Pause) -> u64| all.iter().filter(|p| p.request == stream).map(of).sum::<u64>();
        let ends = |kind| e.spans.iter().filter(move |s| s.request == stream && s.kind == kind).map(|s| s.start_us + s.dur_us);
        let (first, last) = (ends(SpanKind::FirstToken).next().unwrap(), ends(SpanKind::DecodeStep).next_back().unwrap());
        assert_eq!(sum(|p| p.gap_us), last - first);
        assert!(all.iter().all(|p| p.lost_us() < p.gap_us));
    }
}

/// The engine reads a prompt for five seconds, and then there is no memory for its request nor for the next step of stream
/// 1; a fourth request is refused at once. What follows no token was no pause, and stream 2 has the only one.
#[test]
fn a_refusal_is_no_pause() {
    let mut e = Engine::new();
    e.first(1);
    e.first(2);
    e.step(&[1, 2], 20_000);
    e.pass(5_000_000, &[(3, 4_096)]);
    for refused in [3, 1, 4] {
        e.span(SpanKind::Finished, refused, 0, [Ending::Rejected as u64, 0, 0, 0]);
    }
    e.step(&[2], 20_000);
    let long: Vec<_> = e.pauses().into_iter().filter(Pause::is_long).collect();
    assert_eq!(long.iter().map(|p| (p.request, p.rows, parts(p))).collect::<Vec<_>>(), [(2, 4_096, vec![(Prompt, 5_000_000)])]);
}

#[test]
fn a_request_that_is_over_leaves_nothing_behind_and_a_loss_makes_no_gap() {
    let mut e = Engine::new();
    e.first(1);
    e.span(SpanKind::Finished, 1, 0, [0; 4]);
    let mut p = Pauses::default();
    e.spans.iter().for_each(|s| assert!(p.apply(s).is_none()));
    assert!(p.streams.is_empty());
    // Nobody saw the tokens between: the gap is not told, and the next one is again.
    let mut e = Engine::new();
    e.first(2);
    p.apply(&e.spans[0]);
    p.lost();
    e.now += 5_000_000;
    e.step(&[2], 20_000);
    e.step(&[2], 20_000);
    assert_eq!(p.apply(&e.spans[1]), None);
    assert_eq!(p.apply(&e.spans[2]).map(|p| p.gap_us), Some(20_000));
}

/// Spans that no engine writes: nothing overflows.
#[test]
fn numbers_beyond_their_range_do_no_harm() {
    let mut p = Pauses::default();
    for kind in [SpanKind::FirstToken, SpanKind::DecodeStep, SpanKind::Restore, SpanKind::PrefillChunk, SpanKind::DecodeStep] {
        for (start_us, dur_us) in [(u64::MAX, u64::MAX), (0, u64::MAX), (5, 0)] {
            p.apply(&Span { kind, mode: 9, slot: 0, request: 1, start_us, dur_us, args: [u64::MAX; 4] });
        }
    }
}

/// The page has the pauses that the ring had, each once, and says what it missed.
#[test]
fn the_page_counts_each_long_pause_once() {
    let t = Telemetry::new(TelemetryConfig { ring_capacity: 64, ..Default::default() });
    let mut e = Engine::new();
    e.first(1);
    e.restore(2, 100_000, RestoreSource::Ssd);
    e.pass(300_000, &[(2, 4_096)]);
    e.step(&[1], 20_000);
    e.step(&[1], 20_000);
    e.pass(110_500, &[(2, 1_000)]);
    e.step(&[1], 20_000);
    e.spans.iter().for_each(|s| t.ring.push(s));
    let page = || {
        let mut out = String::new();
        t.render_prometheus(&mut out);
        out
    };
    let has = |page: &str, line: &str| assert!(page.lines().any(|l| l == line), "{line}\n{page}");
    for _ in 0..2 {
        let p = page();
        has(&p, "sparkplug_stream_pauses_total{cause=\"prompt\"} 2");
        has(&p, "sparkplug_stream_pauses_total{cause=\"restore_ssd\"} 0");
        has(&p, "sparkplug_stream_pause_lost_seconds_total{cause=\"prompt\"} 0.4105");
        has(&p, "sparkplug_stream_pause_lost_seconds_total{cause=\"restore_ssd\"} 0.1");
        has(&p, "sparkplug_stream_pause_lost_seconds_total{cause=\"unknown\"} 0");
        has(&p, "sparkplug_stream_pause_spans_missed_total 0");
    }
    // The ring goes round before the next scrape.
    (0..70).for_each(|_| e.step(&[1], 20_000));
    e.spans[7..].iter().for_each(|s| t.ring.push(s));
    has(&page(), "sparkplug_stream_pause_spans_missed_total 6");
}

#[test]
fn every_source_of_drafts_is_a_step() {
    for source in DraftSource::ALL {
        let mut e = Engine::new();
        e.first(1);
        e.program(SpanKind::DecodeStep, &[1], 1, 20_000, StepNote { source, ..Default::default() });
        assert_eq!(e.pauses().len(), 1);
    }
}

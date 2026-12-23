//! Random step programs, the same ones on every run. What `check`, `sources` and `schedule` say of each is held to what
//! comes out when its streams run, in orders that the events allow, and to what follows from the time model.
use std::collections::BTreeSet;

use sparkplug_dualstream::ir::{NodeId, StreamId};
use sparkplug_dualstream::validate::MOST;
use sparkplug_dualstream::{
    check, estimate, schedule, sources, try_estimate, validate, well_formed, Estimate, HazardKind, Node, Op, Program, Range, Rejected, Report, Schedule,
    Source, TimeModel, Violation, ORIGIN,
};

/// xorshift64*: the same numbers every time.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// One of `0..n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 32) as usize % n
    }
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

const PROGRAMS: usize = 4_000;
/// Bytes of a resource: few, so that launches meet.
const BYTES: u64 = 6;

/// A program of up to three streams, each let in and waited for, with some events between them that may or may not
/// order what has to be ordered.
fn program(rng: &mut Rng) -> Program {
    let mut p = Program::new();
    let resources: Vec<_> = (0..1 + rng.below(4)).map(|i| p.resource(&format!("r{i}"), BYTES)).collect();
    let sides: Vec<StreamId> = (0..rng.below(3)).map(|_| p.stream()).collect();
    let launch = |p: &mut Program, rng: &mut Rng, s: StreamId| {
        let mut n = Node::new(&format!("n{}", p.nodes.len()), "K00");
        for _ in 0..rng.below(4) {
            let start = rng.below(BYTES as usize) as u64;
            let r = p.range(resources[rng.below(resources.len())], start, 1 + rng.below((BYTES - start) as usize) as u64);
            n = if rng.one_in(3) { n.writes(r) } else { n.reads(r) };
        }
        // Some launches move no bytes, some take no time, and some move more than their time alone allows.
        let bytes = if rng.one_in(4) { 0 } else { rng.below(4_000_000) as u64 };
        n = n.cost(bytes, if rng.one_in(8) { 0.0 } else { rng.below(20_000) as f64 / 1e3 });
        p.launch(s, if rng.one_in(3) { n.no_pdl() } else { n });
    };
    (0..rng.below(3)).for_each(|_| launch(&mut p, rng, ORIGIN));
    for &s in &sides {
        p.edge(ORIGIN, s);
    }
    for _ in 0..2 + rng.below(12) {
        let s = rng.below(p.streams);
        if !rng.one_in(4) {
            launch(&mut p, rng, s);
            continue;
        }
        // A new event, an old one that is recorded again, or one more wait for one.
        let (to, again) = (rng.below(p.streams), rng.below(6));
        if p.events > 0 && again < 3 {
            let e = rng.below(p.events);
            if again > 0 {
                p.record(s, e);
            }
            if again < 2 {
                p.wait(to, e);
            }
        } else {
            p.edge(s, to);
        }
    }
    for &s in &sides {
        p.edge(s, ORIGIN);
    }
    (0..rng.below(2)).for_each(|_| launch(&mut p, rng, ORIGIN));
    p
}

fn programs() -> impl Iterator<Item = (usize, Program)> {
    let mut rng = Rng(0x5EED);
    (0..PROGRAMS).map(move |i| (i, program(&mut rng)))
}

/// The record that each wait is for: the last one of its event that was issued before it.
fn records(p: &Program) -> Vec<Option<usize>> {
    let of = |i: usize, e| p.ops[..i].iter().rposition(|&(_, op)| op == Op::Record(e));
    p.ops.iter().enumerate().map(|(i, &(_, op))| if let Op::Wait(e) = op { of(i, e) } else { None }).collect()
}

/// Runs the streams of `p` side by side: again and again the next op of one that is not held back, which one is up to
/// `pick`. Each byte is known by the launch that wrote it. What every launch finds in the bytes it reads.
fn run(p: &Program, mut pick: impl FnMut(usize) -> usize) -> Vec<Vec<Option<NodeId>>> {
    let records = records(p);
    let mut memory = vec![[None; BYTES as usize]; p.resources.len()];
    let mut done = vec![false; p.ops.len()];
    let mut found = vec![vec![]; p.nodes.len()];
    let mut left: Vec<Vec<usize>> = (0..p.streams).map(|s| (0..p.ops.len()).rev().filter(|&i| p.ops[i].0 == s).collect()).collect();
    loop {
        let ready = |ops: &Vec<usize>| ops.last().is_some_and(|&i| records[i].is_none_or(|r| done[r]));
        let ready: Vec<StreamId> = (0..p.streams).filter(|&s| ready(&left[s])).collect();
        if ready.is_empty() {
            assert!(left.iter().all(|ops| ops.is_empty()), "the streams wait for each other");
            return found;
        }
        let i = left[ready[pick(ready.len())]].pop().unwrap();
        done[i] = true;
        if let Op::Launch(n) = p.ops[i].1 {
            for r in &p.nodes[n].reads {
                found[n].extend(&memory[r.res][r.start as usize..r.end as usize]);
            }
            for r in &p.nodes[n].writes {
                memory[r.res][r.start as usize..r.end as usize].fill(Some(n));
            }
        }
    }
}

/// A program that passes gives every launch the same bytes in every order that its events allow, and those are the ones
/// that `sources` names. Of one that does not, some order gives other bytes.
#[test]
fn a_checked_program_computes_the_same_in_every_order() {
    let mut rng = Rng(0xD1CE);
    let (mut passed, mut raced, mut seen) = (0, 0, 0);
    for (i, p) in programs() {
        assert_eq!(well_formed(&p), Ok(()));
        // The first stream that can go on goes on, and that is only one of the orders.
        let orders: Vec<_> = (0..12).map(|_| run(&p, |n| rng.below(n))).collect();
        match sources(&p) {
            Ok(s) => {
                let spelled = |s: &Vec<Source>| s.iter().flat_map(|s| vec![s.writer; (s.at.end - s.at.start) as usize]).collect::<Vec<_>>();
                let s: Vec<_> = s.iter().map(spelled).collect();
                assert!(orders.iter().all(|o| *o == s), "program {i}:\n{p}");
                passed += 1;
            }
            Err(Rejected::Unsafe(_)) => {
                assert!(validate(&p).violations.iter().all(|v| matches!(v, Violation::Hazard { .. })), "program {i}:\n{p}");
                raced += 1;
                seen += orders.iter().any(|o| *o != orders[0]) as usize;
            }
            Err(why) => panic!("program {i}: {why}\n{p}"),
        }
    }
    // Neither verdict is rare. A race between two writers need not show in what is read, and one order in twelve may
    // not be the one that shows it.
    assert!(passed > PROGRAMS / 4 && raced > PROGRAMS / 4, "{passed} passed, {raced} raced");
    assert!(seen > raced / 2, "{seen} of {raced}");
}

/// The ranges that `sources` gives for a read are that read, cut into parts.
#[test]
fn the_sources_of_a_read_add_up_to_it() {
    for (i, p) in programs() {
        let Ok(found) = sources(&p) else { continue };
        for (n, found) in p.nodes.iter().zip(&found) {
            let mut parts = found.iter();
            for read in &n.reads {
                let mut at = read.start;
                while at < read.end {
                    let s = parts.next().unwrap_or_else(|| panic!("program {i}: {read:?} ends at {at}"));
                    assert_eq!((s.at.res, s.at.start), (read.res, at), "program {i}");
                    at = s.at.end;
                }
                assert_eq!(at, read.end, "program {i}");
            }
            assert_eq!(parts.next(), None, "program {i}");
        }
    }
}

/// The same by definition: all the writes before the launch, the last one first, and of each what the later ones left
/// open.
fn looked_up(p: &Program) -> Vec<Vec<Source>> {
    let mut found = vec![vec![]; p.nodes.len()];
    let mut written: Vec<(Range, NodeId)> = vec![];
    for (_, node) in p.launches() {
        for &read in &p.nodes[node].reads {
            let (mut parts, mut open) = (vec![], vec![read]);
            for &(w, writer) in written.iter().rev() {
                let mut left = vec![];
                for o in open {
                    if !o.overlaps(&w) {
                        left.push(o);
                        continue;
                    }
                    let at = Range { start: o.start.max(w.start), end: o.end.min(w.end), ..o };
                    parts.push(Source { at, writer: Some(writer) });
                    left.extend([Range { end: at.start, ..o }, Range { start: at.end, ..o }].into_iter().filter(|r| r.start < r.end));
                }
                open = left;
            }
            parts.extend(open.into_iter().map(|at| Source { at, writer: None }));
            parts.sort_by_key(|s| s.at.start);
            found[node].extend(parts);
        }
        written.extend(p.nodes[node].writes.iter().map(|&w| (w, node)));
    }
    found
}

/// Long programs of ranges that begin and end at the same few places, at the start of a resource and at the end of the
/// address space.
#[test]
fn a_read_is_cut_where_a_look_through_all_the_writes_cuts_it() {
    let mut rng = Rng(0xF10);
    let mut parts = 0;
    for i in 0..300 {
        let mut p = Program::new();
        let resources = [p.resource("memory", u64::MAX), p.resource("state", u64::MAX)];
        for n in 0..1 + rng.below(80) {
            let mut node = Node::new(&format!("n{n}"), "K00");
            for _ in 0..rng.below(5) {
                let (a, b) = (rng.below(16), rng.below(16));
                let (start, end) = (a.min(b) as u64 * 32, a.max(b) as u64 * 32 + 1 + rng.below(32) as u64);
                let from = if rng.one_in(2) { 0 } else { u64::MAX - 512 };
                let at = Range { res: resources[rng.below(2)], start: from + start, end: from + end };
                node = match rng.below(4) {
                    0 => node.reads(at),
                    1 => node.updates(at),
                    _ => node.writes(at),
                };
            }
            p.launch(ORIGIN, node);
        }
        let s = sources(&p).unwrap();
        assert_eq!(s, looked_up(&p), "program {i}");
        parts += s.iter().flatten().count();
    }
    assert!(parts > 20_000, "{parts}");
    for (i, p) in programs().filter(|(_, p)| check(p).is_ok()) {
        assert_eq!(sources(&p).unwrap(), looked_up(&p), "program {i}:\n{p}");
    }
}

/// Two launches race over bytes that one of them writes if there is no way from the one to the other along the streams and
/// from records to their waits. The validator finds every such pair, and no other.
#[test]
fn the_hazards_are_the_launches_that_no_way_leads_between() {
    let mut raced = 0;
    for (i, p) in programs() {
        let records = records(&p);
        let mut before: Vec<BTreeSet<usize>> = vec![];
        for (op, &(s, _)) in p.ops.iter().enumerate() {
            let last = p.ops[..op].iter().rposition(|o| o.0 == s);
            let ways = [last, records[op]].into_iter().flatten().flat_map(|from| before[from].iter().copied().chain([from]).collect::<Vec<_>>());
            before.push(ways.collect());
        }
        let meet = |xs: &[Range], ys: &[Range]| xs.iter().any(|x| ys.iter().any(|y| x.overlaps(y)));
        let launches: Vec<(usize, NodeId)> =
            p.ops.iter().enumerate().filter_map(|(op, &(_, what))| if let Op::Launch(n) = what { Some((op, n)) } else { None }).collect();
        let mut found = vec![];
        for (x, &(at, a)) in launches.iter().enumerate() {
            for &(_, b) in launches[x + 1..].iter().filter(|(later, _)| !before[*later].contains(&at)) {
                let (first, second) = (&p.nodes[a], &p.nodes[b]);
                let kinds = [
                    (HazardKind::Raw, meet(&first.writes, &second.reads)),
                    (HazardKind::War, meet(&first.reads, &second.writes)),
                    (HazardKind::Waw, meet(&first.writes, &second.writes)),
                ];
                found.extend(kinds.into_iter().filter(|(_, met)| *met).map(|(kind, _)| (kind, a, b)));
            }
        }
        assert_eq!(validate(&p).hazards(), found, "program {i}:\n{p}");
        raced += !found.is_empty() as usize;
    }
    assert!(raced > PROGRAMS / 4, "{raced}");
}

const MODEL: TimeModel = TimeModel { gb_s: 233.0, edge_us: 2.75, pdl_us: 2.5 };

/// The same but for rounding. An infinite time is near no other.
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().min(b.abs()))
}

/// How long a launch takes when it is the only one.
fn alone(n: &Node, m: &TimeModel) -> f64 {
    n.us.max(n.bytes as f64 / (m.gb_s * 1e3))
}

#[test]
fn a_schedule_lies_between_the_bounds_and_one_launch_at_a_time() {
    for (i, p) in programs().filter(|(_, p)| check(p).is_ok()) {
        let mut one = p.clone();
        one.ops.iter_mut().for_each(|op| op.0 = ORIGIN);
        // From a byte in a millisecond to no end of them. Two launches ask the last but one for more than an `f64` can say.
        for gb_s in [1e-6, 1.0, MODEL.gb_s, 1.7e305, f64::INFINITY] {
            let m = TimeModel { gb_s, ..MODEL };
            let (s, e) = (schedule(&p, &m).unwrap(), estimate(&p, &m));
            assert!(s.us >= e.us || near(s.us, e.us), "program {i} at {gb_s} GB/s: {s:?} {e:?}");
            // One after the other, with every edge and every lost PDL edge, nothing takes longer.
            let edges = check(&p).unwrap().cross_edges as f64 * m.edge_us;
            let sum: f64 = p.nodes.iter().map(|n| alone(n, &m)).sum();
            let longest = sum + p.nodes.len() as f64 * m.pdl_us + edges;
            assert!(s.us <= longest || near(s.us, longest), "program {i} at {gb_s} GB/s: {} > {longest}", s.us);
            // With no end to the bandwidth only the longest path is left.
            assert!(gb_s < 1e300 || near(s.us, e.critical_us), "program {i} at {gb_s} GB/s: {s:?} {e:?}");
            // And on one stream, one after the other.
            assert!(near(schedule(&one, &m).unwrap().us, sum) && near(e.serial_us, sum), "program {i} at {gb_s} GB/s");
        }
    }
}

/// No launch begins before what the events hold it back for is over, none is faster than alone, and the device never
/// moves more bytes than it can. What the lanes are said to do is what the spans show.
#[test]
fn a_schedule_keeps_the_order_and_the_bandwidth() {
    for (i, p) in programs().filter(|(_, p)| check(p).is_ok()) {
        let s = schedule(&p, &MODEL).unwrap();
        // When each op is over, taking the ends of the launches from the schedule.
        let records = records(&p);
        let (mut free, mut over) = (vec![0.0f64; p.streams], vec![0.0; p.ops.len()]);
        for (op, &(on, what)) in p.ops.iter().enumerate() {
            match (what, records[op]) {
                (Op::Launch(n), _) => {
                    let span = s.spans[n];
                    assert_eq!(span.stream, on, "program {i}");
                    assert!(span.start_us >= free[on] || near(span.start_us, free[on]), "program {i}: {n} begins at {} and not {}", span.start_us, free[on]);
                    let took = span.end_us - span.start_us;
                    assert!(took >= alone(&p.nodes[n], &MODEL) || near(took, alone(&p.nodes[n], &MODEL)), "program {i}: {n} took {took}");
                    free[on] = span.end_us;
                }
                (Op::Wait(_), Some(r)) if p.ops[r].0 != on => free[on] = free[on].max(over[r] + MODEL.edge_us),
                _ => {}
            }
            over[op] = free[on];
        }
        assert!(near(free.iter().copied().fold(0.0, f64::max), s.us), "program {i}");
        // From one begin or end to the next, the same launches run.
        let mut times: Vec<f64> = s.spans.iter().flat_map(|x| [x.start_us, x.end_us]).collect();
        times.sort_by(f64::total_cmp);
        let (mut busy, mut alone_us) = (vec![0.0; p.streams], vec![0.0; p.streams]);
        for t in times.windows(2) {
            let running: Vec<StreamId> = s.spans.iter().filter(|x| x.start_us <= t[0] && x.end_us >= t[1] && t[0] < t[1]).map(|x| x.stream).collect();
            running.iter().for_each(|&on| busy[on] += t[1] - t[0]);
            if let [on] = running[..] {
                alone_us[on] += t[1] - t[0];
            }
        }
        for (on, lane) in s.lanes.iter().enumerate() {
            assert!(
                near(lane.busy_us, busy[on]) && near(lane.alone_us, alone_us[on]),
                "program {i}, stream {on}: {lane:?}, not {} and {}",
                busy[on],
                alone_us[on]
            );
            assert!(lane.wait_us >= 0.0 && lane.busy_us + lane.wait_us <= s.us * (1.0 + 1e-9), "program {i}, stream {on}: {lane:?} of {}", s.us);
        }
        // Up to any moment no more has been moved than the bandwidth allows. A launch that shares it runs unevenly, so
        // only those that are over count.
        for &t in &times {
            let moved: u64 = p.nodes.iter().zip(&s.spans).filter(|(_, x)| x.end_us <= t).map(|(n, _)| n.bytes).sum();
            let most = t * MODEL.gb_s * 1e3;
            assert!(moved as f64 <= most * (1.0 + 1e-9) + 1e-3, "program {i}: {moved} bytes by {t} µs");
        }
    }
}

/// The host issues the ops of all streams one after the other. Which of two on different streams comes first makes no
/// difference, unless both name the same event.
#[test]
fn the_order_of_issue_across_streams_makes_no_difference() {
    let mut rng = Rng(0x0DD);
    let mut moved = 0;
    for (i, p) in programs().filter(|(_, p)| check(p).is_ok() && p.streams > 1) {
        let mut q = p.clone();
        let event = |op: Op| if let Op::Record(e) | Op::Wait(e) = op { Some(e) } else { None };
        for _ in 0..4 * q.ops.len() {
            let at = 1 + rng.below(q.ops.len() - 1);
            let ((s, a), (t, b)) = (q.ops[at - 1], q.ops[at]);
            if s != t && (event(a).is_none() || event(a) != event(b)) {
                q.ops.swap(at - 1, at);
            }
        }
        moved += (q.ops != p.ops) as usize;
        let edges = |r: Report| (r.cross_edges, r.launches, r.warnings.len());
        assert_eq!(check(&q).map(edges), check(&p).map(edges), "program {i}:\n{p}\n{q}");
        assert_eq!(sources(&q), sources(&p), "program {i}:\n{p}\n{q}");
        let (e, f) = (estimate(&p, &MODEL), estimate(&q, &MODEL));
        assert!(near(e.us, f.us) && near(e.critical_us, f.critical_us) && near(e.serial_us, f.serial_us), "program {i}: {e:?} {f:?}");
        let times = |s: Schedule| {
            let spans = s.spans.into_iter().flat_map(|x| [x.stream as f64, x.start_us, x.end_us]);
            spans.chain(s.lanes.into_iter().flat_map(|l| [l.busy_us, l.alone_us, l.wait_us])).chain([s.us]).collect::<Vec<f64>>()
        };
        let (s, t) = (times(schedule(&p, &MODEL).unwrap()), times(schedule(&q, &MODEL).unwrap()));
        assert!(s.len() == t.len() && s.iter().zip(&t).all(|(a, b)| near(*a, *b)), "program {i}:\n{p}\n{q}");
    }
    assert!(moved > PROGRAMS / 5, "{moved}");
}

/// No answer depends on what was asked before, or is being asked elsewhere.
#[test]
fn threads_that_share_a_program_get_the_same_answers() {
    type Answers = (Result<Report, Rejected>, Result<Estimate, Rejected>, Result<Schedule, Rejected>, Result<Vec<Vec<Source>>, Rejected>);
    let all: Vec<Program> = programs().take(500).map(|(_, p)| p).collect();
    let ask = |p: &Program| -> Answers { (check(p), try_estimate(p, &MODEL), schedule(p, &MODEL), sources(p)) };
    let alone: Vec<Answers> = all.iter().map(ask).collect();
    std::thread::scope(|s| {
        // Each begins somewhere else.
        let threads: Vec<_> = (0..4)
            .map(|t| {
                s.spawn({
                    let (all, alone) = (&all, &alone);
                    move || (0..all.len()).map(|i| (i + t * 125) % all.len()).all(|i| ask(&all[i]) == alone[i])
                })
            })
            .collect();
        assert!(threads.into_iter().all(|t| t.join().unwrap()));
    });
}

/// One mistake of form in a sound program, of every kind and anywhere: it is found, and nothing panics or answers.
#[test]
fn no_mistake_of_form_gets_an_answer() {
    let mut rng = Rng(0xBAD);
    let mut made = [0; 11];
    for (i, sound) in programs().filter(|(_, p)| check(p).is_ok() && !p.nodes.is_empty()) {
        let mut p = sound.clone();
        let (op, node) = (rng.below(p.ops.len()), rng.below(p.nodes.len()));
        let far = [0, 1, 1 << 20][rng.below(3)];
        let kind = rng.below(made.len());
        let range = Range { res: rng.below(p.resources.len()), start: rng.below(BYTES as usize) as u64, end: BYTES };
        let ranges = if rng.one_in(2) { &mut p.nodes[node].reads } else { &mut p.nodes[node].writes };
        match kind {
            0 => p.streams = 0,
            1 => p.ops[op].0 = p.streams + far,
            2 => p.ops[op].1 = if rng.one_in(2) { Op::Record(p.events + far) } else { Op::Wait(p.events + far) },
            3 => p.ops[op].1 = Op::Launch(p.nodes.len() + far),
            4 => p.ops.insert(op, (ORIGIN, Op::Launch(node))),
            5 => p.ops.retain(|x| x.1 != Op::Launch(node)),
            6 => ranges.push(Range { res: p.resources.len() + far, ..range }),
            7 => ranges.push(
                [Range { end: range.start, ..range }, Range { end: BYTES + 1 + far as u64, ..range }, Range { start: range.end, end: range.start, ..range }]
                    [rng.below(3)],
            ),
            8 => p.nodes[node].us = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-9][rng.below(4)],
            9 => p.streams = [MOST + 1, usize::MAX - far][rng.below(2)],
            _ => p.events = [MOST + 1, usize::MAX - far][rng.below(2)],
        }
        made[kind] += 1;
        assert!(well_formed(&p).is_err(), "program {i}, mistake {kind}:\n{sound}");
        assert!(matches!(check(&p), Err(Rejected::Malformed(_))));
        assert!(matches!(try_estimate(&p, &MODEL), Err(Rejected::Malformed(_))));
        assert!(matches!(schedule(&p, &MODEL), Err(Rejected::Malformed(_))));
        assert!(matches!(sources(&p), Err(Rejected::Malformed(_))));
    }
    assert!(made.iter().all(|&n| n > 50), "{made:?}");
}

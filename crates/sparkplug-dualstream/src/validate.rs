//! What a step program has to be before anything is said about it, the validator, and a bandwidth-bounded
//! time model of a program it accepts.
//!
//! The validator is `sparkplug_core::backend::lanes::validate`: the crate that emits the step programs
//! cannot depend on this one, and has each fork judged by it before it launches the lanes. The rules, and
//! what each finding means, are documented there.
//!
//! It takes the form of a program for granted. It looks up streams, events and nodes as the ops name them, keeps
//! one place in the order for each node, and compares ranges as they are. So a program made by hand can make it
//! panic, or pass with a race in it. [`check`] looks at the form first ([`well_formed`]), and whatever this
//! crate derives from a program ([`try_estimate`], [`schedule`](crate::schedule()), [`sources`](crate::sources()))
//! it derives from one that has passed.
pub use sparkplug_core::backend::lanes::validate::{validate, HazardKind, Report, Violation, Warning};

use std::fmt;

use crate::ir::{EventId, Node, NodeId, Op, Program, Range, StreamId};

/// The most streams, events and ops that a program may have. The validator keeps a place for each stream and each event,
/// whether an op names it or not, and a bit for every two ops, which is 8 MiB for as many ops as this. A trunk of 28 blocks
/// has some 530.
pub const MOST: usize = 1 << 13;

/// What is wrong with the form of a program.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Malformed {
    /// It has no stream, so no origin either: [`Program::default`], where [`Program::new`] was meant.
    NoOrigin,
    /// It has more than [`MOST`] streams, events or ops. The first two are only counts, and the validator would ask for memory
    /// for whatever they say.
    TooMany { what: &'static str, is: usize },
    /// An op is on a stream that the program does not have.
    NoStream { op: usize, stream: StreamId },
    /// An op records or waits for an event that the program does not have.
    NoEvent { op: usize, event: EventId },
    /// An op launches a node that the program does not have.
    NoNode { op: usize, node: NodeId },
    /// An op launches a node that was launched before. The validator would know the later launch alone, and
    /// miss what races the earlier one.
    Relaunched { op: usize, node: NodeId },
    /// No op launches the node. Its time and its bytes would count all the same.
    NotLaunched { node: NodeId },
    /// A node uses a resource that the program does not have.
    NoResource { node: NodeId, at: Range },
    /// A node uses a range that has no bytes, or some that its resource does not have. An empty range conflicts
    /// with one around it, and one that ends before it starts with none.
    BadRange { node: NodeId, at: Range },
    /// The time of a node is negative, infinite or not a number.
    BadTime { node: NodeId, us: f64 },
}

impl fmt::Display for Malformed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Malformed::NoOrigin => f.write_str("the program has no stream"),
            Malformed::TooMany { what, is } => write!(f, "the program has {is} {what}, and {MOST} is the most"),
            Malformed::NoStream { op, stream } => write!(f, "op {op} is on stream {stream}, which the program does not have"),
            Malformed::NoEvent { op, event } => write!(f, "op {op} names event {event}, which the program does not have"),
            Malformed::NoNode { op, node } => write!(f, "op {op} launches node {node}, which the program does not have"),
            Malformed::Relaunched { op, node } => write!(f, "op {op} launches node {node} a second time"),
            Malformed::NotLaunched { node } => write!(f, "nothing launches node {node}"),
            Malformed::NoResource { node, at } => write!(f, "node {node} uses resource {}, which the program does not have", at.res),
            Malformed::BadRange { node, at } => write!(f, "node {node} uses [{:#x}, {:#x}) of resource {}, which are no bytes of it", at.start, at.end, at.res),
            Malformed::BadTime { node, us } => write!(f, "node {node} takes {us} µs"),
        }
    }
}

impl std::error::Error for Malformed {}

/// Whether [`validate`] can judge `p`: there are no more streams, events and ops than it has room for, every index names
/// something, every node is launched once, every range has bytes and lies in its resource, and every time is one. The first
/// thing that is wrong, in the order of the counts, the ops and then the nodes.
pub fn well_formed(p: &Program) -> Result<(), Malformed> {
    if p.streams == 0 {
        return Err(Malformed::NoOrigin);
    }
    for (what, is) in [("streams", p.streams), ("events", p.events), ("ops", p.ops.len())] {
        if is > MOST {
            return Err(Malformed::TooMany { what, is });
        }
    }
    let mut launched = vec![false; p.nodes.len()];
    for (op, &(stream, what)) in p.ops.iter().enumerate() {
        if stream >= p.streams {
            return Err(Malformed::NoStream { op, stream });
        }
        match what {
            Op::Record(event) | Op::Wait(event) if event >= p.events => return Err(Malformed::NoEvent { op, event }),
            Op::Record(_) | Op::Wait(_) => {}
            Op::Launch(node) => match launched.get_mut(node) {
                None => return Err(Malformed::NoNode { op, node }),
                Some(true) => return Err(Malformed::Relaunched { op, node }),
                Some(first) => *first = true,
            },
        }
    }
    for (node, n) in p.nodes.iter().enumerate() {
        if !launched[node] {
            return Err(Malformed::NotLaunched { node });
        }
        for &at in n.reads.iter().chain(&n.writes) {
            let Some(res) = p.resources.get(at.res) else { return Err(Malformed::NoResource { node, at }) };
            if at.start >= at.end || at.end > res.bytes {
                return Err(Malformed::BadRange { node, at });
            }
        }
        if !is_time(n.us) {
            return Err(Malformed::BadTime { node, us: n.us });
        }
    }
    Ok(())
}

fn is_time(us: f64) -> bool {
    us.is_finite() && us >= 0.0
}

/// Why this crate says nothing about a program.
#[derive(Debug, Clone, PartialEq)]
pub enum Rejected {
    Malformed(Malformed),
    /// What [`validate`] found, in words: the first [`MOST`] findings, and behind them how many more there are.
    Unsafe(Vec<String>),
    /// The time model has no bandwidth, or a cost that is no time; or the times are too large to add up.
    Model(TimeModel),
}

impl fmt::Display for Rejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Rejected::Malformed(why) => write!(f, "malformed: {why}"),
            Rejected::Unsafe(found) => write!(f, "unsafe: {}", found.join("; ")),
            Rejected::Model(TimeModel { gb_s, edge_us, pdl_us }) => write!(f, "{gb_s} GB/s, {edge_us} µs an edge and {pdl_us} µs a lost PDL edge give no time"),
        }
    }
}

impl std::error::Error for Rejected {}

impl From<Malformed> for Rejected {
    fn from(why: Malformed) -> Rejected {
        Rejected::Malformed(why)
    }
}

/// The verdict on a whole program: its form ([`well_formed`]), then [`validate`]. The report of one that passes has
/// no violations; its warnings are the caller's to weigh.
///
/// Of one that fails, the first [`MOST`] findings are put into words. Every two launches of a program can race, three ways
/// each: 3 · 4,094² findings of [`MOST`] ops on two streams, and a sentence takes more room and more time than a finding.
pub fn check(p: &Program) -> Result<Report, Rejected> {
    well_formed(p)?;
    let r = validate(p);
    if r.ok() {
        return Ok(r);
    }
    let mut found: Vec<String> = r.violations.iter().take(MOST).map(|v| v.explain(p)).collect();
    // The validator keeps no more than its own number of them, and counts the others.
    if let Some(more @ 1..) = r.found().checked_sub(MOST) {
        found.push(format!("and {more} more"));
    }
    Err(Rejected::Unsafe(found))
}

/// A time model for a validated program `[ESTIMATE]`: each launch takes its `us` alone, or what its
/// bytes take at full bandwidth if that is longer; launches on different streams overlap, but device
/// memory is one resource, so the program cannot beat its bytes ÷ bandwidth. Cross-stream event edges
/// cost `edge_us` each; a PDL launch after a cross-stream wait loses `pdl_us` of overlap with its
/// predecessor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeModel {
    /// Above zero. Infinite leaves the times of the launches and the edges.
    pub gb_s: f64,
    pub edge_us: f64,
    pub pdl_us: f64,
}

impl TimeModel {
    /// Whether times come out of it: a bandwidth above zero, and costs that are neither negative nor infinite.
    pub fn check(&self) -> Result<(), Rejected> {
        // A NaN is not above zero either.
        if self.gb_s > 0.0 && is_time(self.edge_us) && is_time(self.pdl_us) {
            return Ok(());
        }
        Err(Rejected::Model(*self))
    }

    pub(crate) fn bytes_per_us(&self) -> f64 {
        self.gb_s * 1e3
    }

    /// How long `n` takes when no other launch runs.
    pub(crate) fn alone(&self, n: &Node) -> f64 {
        n.us.max(n.bytes as f64 / self.bytes_per_us())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// The launches one after the other: the program on one stream.
    pub serial_us: f64,
    /// Longest path through stream order and event edges.
    pub critical_us: f64,
    /// Σ bytes ÷ bandwidth.
    pub floor_us: f64,
    /// `max(critical, floor)`.
    pub us: f64,
}

/// [`try_estimate`], for a program and a model that are known to be sound.
///
/// # Panics
/// With the reason, if they are not.
pub fn estimate(p: &Program, m: &TimeModel) -> Estimate {
    try_estimate(p, m).unwrap_or_else(|why| panic!("no estimate: {why}"))
}

/// What no order of the launches can beat. What this one order takes is [`schedule`](crate::schedule())'s to say.
pub fn try_estimate(p: &Program, m: &TimeModel) -> Result<Estimate, Rejected> {
    check(p)?;
    m.check()?;
    let n = p.ops.len();
    let mut finish = vec![0f64; n];
    let mut last_on: Vec<Option<usize>> = vec![None; p.streams];
    let mut recorded: Vec<Option<(StreamId, usize)>> = vec![None; p.events];
    let mut cross_pending = vec![false; p.streams];
    let mut serial_us = 0.0;
    for (i, &(s, op)) in p.ops.iter().enumerate() {
        let start = last_on[s].map_or(0.0, |j| finish[j]);
        finish[i] = match op {
            Op::Record(e) => {
                recorded[e] = Some((s, i));
                start
            }
            Op::Wait(e) => match recorded[e] {
                Some((rs, j)) if rs != s => {
                    cross_pending[s] = true;
                    start.max(finish[j] + m.edge_us)
                }
                Some((_, j)) => start.max(finish[j]),
                None => start,
            },
            Op::Launch(nd) => {
                let lost = if p.nodes[nd].pdl && cross_pending[s] { m.pdl_us } else { 0.0 };
                cross_pending[s] = false;
                let alone = m.alone(&p.nodes[nd]);
                serial_us += alone;
                start + alone + lost
            }
        };
        last_on[s] = Some(i);
    }
    let critical_us = finish.iter().cloned().fold(0.0, f64::max);
    // Not `sum`, which makes −0 of nothing.
    let floor_us = p.nodes.iter().fold(0.0, |sum, x| sum + x.bytes as f64) / m.bytes_per_us();
    let us = critical_us.max(floor_us);
    if !(serial_us + us).is_finite() {
        return Err(Rejected::Model(*m));
    }
    Ok(Estimate { serial_us, critical_us, floor_us, us })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Node, ORIGIN};

    const PLAIN: TimeModel = TimeModel { gb_s: 233.0, edge_us: 0.0, pdl_us: 0.0 };

    /// A writes x and B reads it behind an edge, beside a launch of the origin's: sound as it stands.
    fn fork() -> Program {
        let mut p = Program::new();
        let (x, y) = (p.resource("x", 64), p.resource("y", 64));
        let side = p.stream();
        p.launch(ORIGIN, Node::new("a", "K02").writes(p.all(x)).cost(1_000, 10.0));
        p.edge(ORIGIN, side);
        p.launch(side, Node::new("b", "K03").reads(p.all(x)).cost(1_000, 10.0));
        p.launch(ORIGIN, Node::new("c", "K03").reads(p.all(x)).writes(p.all(y)).cost(1_000, 10.0));
        p.edge(side, ORIGIN);
        p
    }

    #[test]
    fn overlap_is_bounded_by_the_bandwidth_floor() {
        let mut p = Program::new();
        let side = p.stream();
        p.edge(ORIGIN, side);
        // Two streaming kernels of 23.3 MB each (100 µs at 233 GB/s alone) and a latency-bound one.
        p.launch(side, Node::new("stream a", "K06").cost(23_300_000, 100.0));
        p.launch(ORIGIN, Node::new("stream b", "K03").cost(23_300_000, 100.0));
        p.launch(ORIGIN, Node::new("scan", "K09").cost(100_000, 24.0));
        p.edge(side, ORIGIN);
        let e = estimate(&p, &PLAIN);
        assert!((e.serial_us - 224.0).abs() < 1e-9);
        assert!((e.critical_us - 124.0).abs() < 1e-9);
        assert!((e.floor_us - 200.43).abs() < 0.01);
        assert!((e.us - e.floor_us).abs() < 1e-9, "two streams of DRAM traffic do not halve it");
    }

    /// Each mistake of form, made in a program that is sound without it.
    #[test]
    fn each_malformed_program_is_named_and_not_judged() {
        let r = |res, start, end| Range { res, start, end };
        type Break = fn(&mut Program);
        let mistakes: [(Break, Malformed, &str); 13] = [
            (|p| *p = Program::default(), Malformed::NoOrigin, "the program has no stream"),
            (|p| p.ops[2].0 = 2, Malformed::NoStream { op: 2, stream: 2 }, "op 2 is on stream 2, which the program does not have"),
            (|p| p.ops[1].1 = Op::Record(2), Malformed::NoEvent { op: 1, event: 2 }, "op 1 names event 2, which the program does not have"),
            (|p| p.ops[6].1 = Op::Wait(9), Malformed::NoEvent { op: 6, event: 9 }, "op 6 names event 9, which the program does not have"),
            (|p| p.ops[4].1 = Op::Launch(3), Malformed::NoNode { op: 4, node: 3 }, "op 4 launches node 3, which the program does not have"),
            (|p| p.ops[4].1 = Op::Launch(0), Malformed::Relaunched { op: 4, node: 0 }, "op 4 launches node 0 a second time"),
            (|p| p.ops.retain(|o| o.1 != Op::Launch(2)), Malformed::NotLaunched { node: 2 }, "nothing launches node 2"),
            (|p| p.nodes[2].writes[0].res = 2, Malformed::NoResource { node: 2, at: r(2, 0, 64) }, "node 2 uses resource 2, which the program does not have"),
            (
                |p| p.nodes[1].reads[0].end = 65,
                Malformed::BadRange { node: 1, at: r(0, 0, 65) },
                "node 1 uses [0x0, 0x41) of resource 0, which are no bytes of it",
            ),
            (
                |p| p.nodes[1].reads[0] = Range { res: 0, start: 5, end: 5 },
                Malformed::BadRange { node: 1, at: r(0, 5, 5) },
                "node 1 uses [0x5, 0x5) of resource 0, which are no bytes of it",
            ),
            (
                |p| p.nodes[1].reads[0] = Range { res: 0, start: 9, end: 6 },
                Malformed::BadRange { node: 1, at: r(0, 9, 6) },
                "node 1 uses [0x9, 0x6) of resource 0, which are no bytes of it",
            ),
            (|p| p.nodes[0].us = -1.0, Malformed::BadTime { node: 0, us: -1.0 }, "node 0 takes -1 µs"),
            (|p| p.nodes[2].us = f64::INFINITY, Malformed::BadTime { node: 2, us: f64::INFINITY }, "node 2 takes inf µs"),
        ];
        assert_eq!(well_formed(&fork()), Ok(()));
        assert!(check(&fork()).is_ok_and(|r| r.cross_edges == 2 && r.launches == 3));
        for (make, found, words) in mistakes {
            let mut p = fork();
            make(&mut p);
            assert_eq!(well_formed(&p), Err(found));
            assert_eq!(found.to_string(), words);
            let why = Rejected::Malformed(found);
            assert_eq!(why.to_string(), format!("malformed: {words}"));
            assert_eq!(check(&p), Err(why.clone()));
            assert_eq!(try_estimate(&p, &PLAIN), Err(why.clone()));
            assert_eq!(crate::schedule(&p, &PLAIN), Err(why.clone()));
            assert_eq!(crate::sources(&p), Err(why));
        }
        // Not a number is equal to nothing, itself included.
        let mut p = fork();
        p.nodes[0].us = f64::NAN;
        assert!(matches!(well_formed(&p), Err(Malformed::BadTime { node: 0, us }) if us.is_nan()));
    }

    /// The two mistakes of form that the validator passes a race for, and one that it sees a race in: why
    /// [`well_formed`] comes first.
    #[test]
    fn the_validator_alone_can_miss_a_race_in_a_malformed_program() {
        // The side reads x while the origin writes it; then the same reader is launched again behind the join.
        let mut p = Program::new();
        let x = p.resource("x", 64);
        let side = p.stream();
        p.edge(ORIGIN, side);
        let reader = p.launch(side, Node::new("reader", "K03").reads(p.all(x)));
        p.launch(ORIGIN, Node::new("writer", "K02").writes(p.all(x)));
        p.edge(side, ORIGIN);
        assert_eq!(validate(&p).hazards(), [(HazardKind::War, 0, 1)]);
        p.ops.push((ORIGIN, Op::Launch(reader)));
        assert!(validate(&p).ok(), "one place in the order for two launches");
        assert_eq!(well_formed(&p), Err(Malformed::Relaunched { op: 6, node: reader }));
        // The two ends of a range the wrong way round: the same bytes, and no conflict.
        p.ops.pop();
        p.nodes[reader].reads[0] = Range { res: x, start: 64, end: 0 };
        assert!(validate(&p).ok());
        assert_eq!(well_formed(&p), Err(Malformed::BadRange { node: reader, at: Range { res: x, start: 64, end: 0 } }));
        // No bytes at all, and a conflict.
        p.nodes[reader].reads[0] = Range { res: x, start: 32, end: 32 };
        assert!(!validate(&p).ok());
        assert!(matches!(well_formed(&p), Err(Malformed::BadRange { .. })));
    }

    /// Two of the counts are numbers that anyone can write down. The validator panicked over them, or asked for all the memory there is.
    #[test]
    fn a_count_that_no_program_has_is_refused_before_there_is_a_place_for_each() {
        let refused = |p: &Program, what, is| {
            let why = Malformed::TooMany { what, is };
            assert_eq!(well_formed(p), Err(why));
            assert_eq!(why.to_string(), format!("the program has {is} {what}, and 8192 is the most"));
            let why = Rejected::Malformed(why);
            assert_eq!(check(p), Err(why.clone()));
            assert_eq!(try_estimate(p, &PLAIN), Err(why.clone()));
            assert_eq!(crate::schedule(p, &PLAIN), Err(why.clone()));
            assert_eq!(crate::sources(p), Err(why));
        };
        for is in [MOST + 1, 1 << 40, usize::MAX] {
            refused(&Program { streams: is, ..fork() }, "streams", is);
            refused(&Program { events: is, ..fork() }, "events", is);
        }
        // As many as there may be, of streams and events that no op names and of ops.
        let mut p = Program { streams: MOST, events: MOST, ..fork() };
        (p.ops.len()..MOST).for_each(|_| p.record(ORIGIN, 0));
        assert!(check(&p).is_ok_and(|r| r.cross_edges == 2));
        assert_eq!(crate::schedule(&p, &PLAIN).unwrap().lanes.len(), MOST);
        assert_eq!(estimate(&p, &PLAIN), estimate(&fork(), &PLAIN));
        p.record(ORIGIN, 0);
        refused(&p, "ops", MOST + 1);
    }

    /// The schedule had such a launch take as long as its bytes do, and the estimate as long as it says: 100 µs here, for a
    /// program that takes 200.
    #[test]
    fn a_launch_takes_no_less_than_its_bytes_do() {
        let mut p = Program::new();
        p.launch(ORIGIN, Node::new("computes", "K05").cost(0, 100.0));
        // 100 µs at 233 GB/s.
        p.launch(ORIGIN, Node::new("streams", "K03").cost(23_300_000, 1.0));
        let e = estimate(&p, &PLAIN);
        assert_eq!((e.serial_us, e.critical_us, e.floor_us, e.us), (200.0, 200.0, 100.0, 200.0));
        assert_eq!(crate::schedule(&p, &PLAIN).unwrap().us, 200.0);
    }

    #[test]
    fn a_program_without_launches_takes_the_time_of_its_edges() {
        let m = TimeModel { edge_us: 2.75, ..PLAIN };
        let mut p = Program::new();
        // In words, where a 0 below zero shows.
        assert_eq!(format!("{:?}", estimate(&p, &m)), "Estimate { serial_us: 0.0, critical_us: 0.0, floor_us: 0.0, us: 0.0 }");
        assert_eq!(crate::schedule(&p, &m), Ok(crate::Schedule { spans: vec![], lanes: vec![crate::Lane::default()], us: 0.0 }));
        assert_eq!(crate::sources(&p), Ok(vec![]));
        let side = p.stream();
        p.edge(ORIGIN, side);
        p.edge(side, ORIGIN);
        let e = estimate(&p, &m);
        assert_eq!((e.serial_us, e.critical_us, e.floor_us, e.us), (0.0, 5.5, 0.0, 5.5));
        let s = crate::schedule(&p, &m).unwrap();
        assert_eq!((s.us, s.lanes[ORIGIN].wait_us, s.lanes[side].wait_us), (5.5, 5.5, 2.75));
    }

    #[test]
    fn a_program_that_fails_the_validator_has_no_estimate() {
        let mut p = fork();
        // Without the wait of the side for the origin.
        p.ops.remove(2);
        let Err(Rejected::Unsafe(found)) = check(&p) else { panic!("a side stream outside the capture") };
        assert!(found.contains(&"op 2 is on stream 1, which has not joined the capture".to_string()), "{found:?}");
        assert!(found.contains(&"b reads x [0x0, 0x40), which a writes, and nothing orders the two".to_string()), "{found:?}");
        let why = Rejected::Unsafe(found.clone());
        assert_eq!(why.to_string(), format!("unsafe: {}", found.join("; ")));
        assert_eq!(try_estimate(&p, &PLAIN), Err(why.clone()));
        assert_eq!(crate::schedule(&p, &PLAIN), Err(why.clone()));
        assert_eq!(crate::sources(&p), Err(why));
    }

    /// Two lanes of launches that all update the same bytes. `check` had a sentence for each of the three ways that every two
    /// of them race: 3,000,000 of them in 320 MB for a program of 2,004 ops, which took 474 ms and takes 58 `[MEASURED-CPU]`.
    #[test]
    fn a_program_that_races_everywhere_is_told_so_in_no_more_words_than_it_has_ops() {
        let racing = |each: usize| {
            let mut p = Program::new();
            let x = p.resource("x", 64);
            let side = p.stream();
            p.edge(ORIGIN, side);
            for i in 0..each {
                p.launch(side, Node::new(&format!("s{i}"), "K05").updates(p.all(x)));
                p.launch(ORIGIN, Node::new(&format!("o{i}"), "K09").updates(p.all(x)));
            }
            p.edge(side, ORIGIN);
            p
        };
        let words = |p: &Program| match check(p) {
            Err(Rejected::Unsafe(found)) => found,
            other => panic!("{other:?}"),
        };
        // Every launch of the one lane against every launch of the other: RAW, WAR and WAW.
        for (each, more) in [(52, None), (53, Some(3 * 53 * 53 - MOST)), (100, Some(30_000 - MOST))] {
            let p = racing(each);
            let (all, found) = (validate(&p).violations, words(&p));
            assert_eq!(all.len(), 3 * each * each);
            let spelled = all.len().min(MOST);
            assert_eq!(found[..spelled], all[..spelled].iter().map(|v| v.explain(&p)).collect::<Vec<_>>()[..]);
            assert_eq!(found[spelled..], more.map(|n| format!("and {n} more")).into_iter().collect::<Vec<_>>()[..], "{each} launches a lane");
            assert_eq!(try_estimate(&p, &PLAIN), Err(Rejected::Unsafe(found.clone())));
            assert_eq!(crate::sources(&p), Err(Rejected::Unsafe(found)));
        }
        assert_eq!(words(&racing(100)).last().unwrap(), "and 21808 more");
        // More than the validator keeps of them: the ones that it only counted are among the others as well. They were not,
        // and 67,500 findings were said to be 65,536.
        let p = racing(150);
        let r = validate(&p);
        assert_eq!((r.violations.len(), r.more, r.found()), (65_536, 3 * 150 * 150 - 65_536, 67_500));
        let found = words(&p);
        assert_eq!((found.len(), found.last().unwrap().as_str()), (MOST + 1, "and 59308 more"));
        // As many findings as there are words for, and one more: waits for what nothing records, which come first.
        for (waits, more) in [(MOST - 3 * 52 * 52, None), (MOST + 1 - 3 * 52 * 52, Some("and 1 more"))] {
            let mut p = racing(52);
            let never = p.event();
            (0..waits).for_each(|_| p.wait(ORIGIN, never));
            let found = words(&p);
            assert_eq!(found[0], "stream 0 waits for event 2, which nothing has recorded");
            assert_eq!((found.len(), found.get(MOST).map(|s| &s[..])), (MOST + more.is_some() as usize, more));
        }
    }

    #[test]
    #[should_panic(expected = "no estimate: malformed: op 2 is on stream 7")]
    fn an_estimate_of_no_program_panics_with_the_reason() {
        let mut p = fork();
        p.ops[2].0 = 7;
        estimate(&p, &PLAIN);
    }

    /// A bandwidth of NaN or below zero used to drop the floor, and leave a time that no device reaches.
    #[test]
    fn a_time_model_without_a_time_is_refused() {
        let p = fork();
        let with = |gb_s, edge_us, pdl_us| TimeModel { gb_s, edge_us, pdl_us };
        for m in [
            with(f64::NAN, 0.0, 0.0),
            with(0.0, 0.0, 0.0),
            with(-0.0, 0.0, 0.0),
            with(-233.0, 0.0, 0.0),
            with(f64::NEG_INFINITY, 0.0, 0.0),
            with(233.0, f64::NAN, 0.0),
            with(233.0, -1.0, 0.0),
            with(233.0, f64::INFINITY, 0.0),
            with(233.0, 0.0, f64::NAN),
            with(233.0, 0.0, -1e-9),
            with(233.0, 0.0, f64::INFINITY),
        ] {
            assert!(matches!(m.check(), Err(Rejected::Model(_))), "{m:?}");
            assert!(matches!(try_estimate(&p, &m), Err(Rejected::Model(_))), "{m:?}");
            assert!(matches!(crate::schedule(&p, &m), Err(Rejected::Model(_))), "{m:?}");
        }
        assert_eq!(Rejected::Model(with(0.0, 2.75, 2.5)).to_string(), "0 GB/s, 2.75 µs an edge and 2.5 µs a lost PDL edge give no time");
        // An infinite bandwidth is one: nothing is left of the floor.
        let e = estimate(&p, &with(f64::INFINITY, 1.0, 0.5));
        assert_eq!((e.serial_us, e.critical_us, e.floor_us, e.us), (30.0, 22.5, 0.0, 22.5));
        // Times that are numbers one by one and not together.
        let mut p = p;
        p.nodes.iter_mut().for_each(|n| n.us = f64::MAX);
        assert!(matches!(try_estimate(&p, &PLAIN), Err(Rejected::Model(_))));
        assert!(matches!(crate::schedule(&p, &PLAIN), Err(Rejected::Model(_))));
        // A bandwidth so low that the bytes take for ever.
        let slowest = with(1e-320, 0.0, 0.0);
        assert!(matches!(try_estimate(&fork(), &slowest), Err(Rejected::Model(_))));
        assert!(matches!(crate::schedule(&fork(), &slowest), Err(Rejected::Model(_))));
        // An edge that takes a time, and two of them that take none that is a number.
        let longest = with(233.0, f64::MAX, 0.0);
        assert_eq!(longest.check(), Ok(()));
        assert!(matches!(try_estimate(&fork(), &longest), Err(Rejected::Model(_))));
        assert!(matches!(crate::schedule(&fork(), &longest), Err(Rejected::Model(_))));
    }
}

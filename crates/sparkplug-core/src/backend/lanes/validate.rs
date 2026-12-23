//! What makes a multi-stream capture correct, checked on CPU:
//!
//! 1. **Capture structure** (CUDA stream capture): every stream other than the origin joins the
//!    capture by waiting on an event recorded inside it before it does anything else (else its
//!    work runs outside the graph); every wait binds to an event already recorded in the capture
//!    (else it is a no-op and the dependency silently vanishes); every forked stream rejoins the
//!    origin before the capture ends (`cudaErrorStreamCaptureUnjoined`).
//! 2. **Data**: two launches that touch overlapping bytes, at least one writing, must be ordered by
//!    happens-before — stream order plus record → wait edges. Unordered pairs are reported as
//!    RAW / WAR / WAW hazards with the bytes involved.
//! 3. **PDL**: a launch with the programmatic attribute that follows a cross-stream wait gets a
//!    full dependency on the other stream, not a programmatic one (its overlap with that kernel is
//!    lost); if it also follows a kernel on its own stream it mixes a programmatic and an event
//!    in-edge, which stream capture's handling of is `[UNVERIFIED]` on CUDA 13. Both are warnings.
use super::ir::{NodeId, Op, Program, Range, StreamId, ORIGIN};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HazardKind {
    /// The second reads what the first writes.
    Raw,
    /// The second writes what the first reads.
    War,
    Waw,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Violation {
    /// A stream did work before joining the capture.
    Uncaptured {
        stream: StreamId,
        op: usize,
    },
    /// A wait on an event not recorded earlier in the capture.
    WaitBeforeRecord {
        stream: StreamId,
        event: usize,
    },
    /// A stream's last work does not reach the origin's end.
    Unjoined {
        stream: StreamId,
    },
    Hazard {
        kind: HazardKind,
        first: NodeId,
        second: NodeId,
        at: Range,
    },
}

impl Violation {
    /// In words, with the names of `p`, the program it was found in.
    pub fn explain(&self, p: &Program) -> String {
        match *self {
            Violation::Uncaptured { stream, op } => format!("op {op} is on stream {stream}, which has not joined the capture"),
            Violation::WaitBeforeRecord { stream, event } => format!("stream {stream} waits for event {event}, which nothing has recorded"),
            Violation::Unjoined { stream } => format!("nothing waits for stream {stream}"),
            Violation::Hazard { kind, first, second, at } => {
                let (does, did) = match kind {
                    HazardKind::Raw => ("reads", "writes"),
                    HazardKind::War => ("writes", "reads"),
                    HazardKind::Waw => ("writes", "writes"),
                };
                let (first, second) = (&p.nodes[first].name, &p.nodes[second].name);
                format!("{second} {does} {} [{:#x}, {:#x}), which {first} {did}, and nothing orders the two", p.resources[at.res].name, at.start, at.end)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Warning {
    /// A PDL launch after a cross-stream wait: the edge from the other stream is a full dependency.
    PdlAfterWait { node: NodeId },
    /// A PDL launch with in-edges from its own stream's kernel and from another stream.
    MixedInEdges { node: NodeId },
}

/// The violations a [`Report`] keeps. A program of `n` launches can have `3 · n² / 2` hazards; the ones
/// beyond these are counted ([`Report::more`]).
pub const KEPT: usize = 1 << 16;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// The first [`KEPT`] that were found.
    pub violations: Vec<Violation>,
    /// The violations found beyond those.
    pub more: usize,
    pub warnings: Vec<Warning>,
    /// Record → wait edges between different streams.
    pub cross_edges: usize,
    pub launches: usize,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
    /// All the violations found, those that were not kept included.
    pub fn found(&self) -> usize {
        self.violations.len() + self.more
    }
    fn violation(&mut self, v: Violation) {
        if self.violations.len() < KEPT {
            self.violations.push(v);
        } else {
            self.more += 1;
        }
    }
    pub fn hazards(&self) -> Vec<(HazardKind, NodeId, NodeId)> {
        self.violations
            .iter()
            .filter_map(|v| if let Violation::Hazard { kind, first, second, .. } = v { Some((*kind, *first, *second)) } else { None })
            .collect()
    }
}

/// Happens-before over ops: `reach[i]` holds every op `j` with `j → i`.
struct Order {
    reach: Vec<Vec<u64>>,
}

impl Order {
    fn new(n: usize) -> Order {
        Order { reach: vec![vec![0u64; n.div_ceil(64)]; n] }
    }
    fn add(&mut self, from: usize, to: usize) {
        let src = self.reach[from].clone();
        let dst = &mut self.reach[to];
        for (d, s) in dst.iter_mut().zip(&src) {
            *d |= *s;
        }
        dst[from / 64] |= 1 << (from % 64);
    }
    fn before(&self, a: usize, b: usize) -> bool {
        self.reach[b][a / 64] >> (a % 64) & 1 == 1
    }
}

/// Validates `p`. Ops are processed in issue order, which is how capture builds the graph: an
/// op's predecessors are all issued before it.
pub fn validate(p: &Program) -> Report {
    let n = p.ops.len();
    let mut r = Report { launches: p.nodes.len(), ..Default::default() };
    let mut ord = Order::new(n);
    let mut last_on: Vec<Option<usize>> = vec![None; p.streams];
    let mut joined = vec![false; p.streams];
    joined[ORIGIN] = true;
    let mut recorded: Vec<Option<(StreamId, usize)>> = vec![None; p.events];
    // A cross-stream wait since the stream's last launch, and whether it has launched at all.
    let mut cross_pending = vec![false; p.streams];
    let mut launched = vec![false; p.streams];
    let mut op_of_node = vec![0usize; p.nodes.len()];
    for (i, &(s, op)) in p.ops.iter().enumerate() {
        if let Some(prev) = last_on[s] {
            ord.add(prev, i);
        }
        if let Op::Launch(node) = op {
            op_of_node[node] = i;
        }
        match op {
            Op::Wait(e) => match recorded[e] {
                Some((rs, at)) => {
                    ord.add(at, i);
                    if rs != s {
                        r.cross_edges += 1;
                        cross_pending[s] = true;
                    }
                    joined[s] = joined[s] || joined[rs];
                }
                None => r.violation(Violation::WaitBeforeRecord { stream: s, event: e }),
            },
            _ if !joined[s] => r.violation(Violation::Uncaptured { stream: s, op: i }),
            Op::Record(e) => recorded[e] = Some((s, i)),
            Op::Launch(node) => {
                if p.nodes[node].pdl && cross_pending[s] {
                    r.warnings.push(Warning::PdlAfterWait { node });
                    if launched[s] {
                        r.warnings.push(Warning::MixedInEdges { node });
                    }
                }
                cross_pending[s] = false;
                launched[s] = true;
            }
        }
        last_on[s] = Some(i);
    }
    // Every stream's last op must happen before the origin's last op.
    if let Some(end) = last_on[ORIGIN] {
        for (s, last) in last_on.iter().enumerate().skip(1) {
            if let Some(l) = last {
                if !ord.before(*l, end) {
                    r.violation(Violation::Unjoined { stream: s });
                }
            }
        }
    }
    // Data hazards between unordered launches.
    let launches: Vec<(usize, NodeId)> = p.launches().map(|(_, nd)| (op_of_node[nd], nd)).collect();
    for (x, &(oa, a)) in launches.iter().enumerate() {
        for &(ob, b) in &launches[x + 1..] {
            if ord.before(oa, ob) || ord.before(ob, oa) {
                continue;
            }
            let (na, nb) = (&p.nodes[a], &p.nodes[b]);
            let clash = |xs: &[Range], ys: &[Range]| {
                xs.iter().find_map(|u| ys.iter().find(|v| u.overlaps(v)).map(|v| Range { res: u.res, start: u.start.max(v.start), end: u.end.min(v.end) }))
            };
            for (kind, at) in [
                (HazardKind::Raw, clash(&na.writes, &nb.reads)),
                (HazardKind::War, clash(&na.reads, &nb.writes)),
                (HazardKind::Waw, clash(&na.writes, &nb.writes)),
            ] {
                if let Some(at) = at {
                    r.violation(Violation::Hazard { kind, first: a, second: b, at });
                }
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::lanes::ir::Node;

    #[test]
    fn a_fork_and_join_orders_what_it_must_and_nothing_else() {
        let mut p = Program::new();
        let (x, y, z) = (p.resource("x", 64), p.resource("y", 64), p.resource("z", 64));
        let side = p.stream();
        p.launch(ORIGIN, Node::new("produce x", "K02").writes(p.all(x)));
        p.edge(ORIGIN, side);
        p.launch(side, Node::new("x → y", "K03").reads(p.all(x)).writes(p.all(y)));
        p.launch(ORIGIN, Node::new("x → z", "K03").reads(p.all(x)).writes(p.all(z)));
        p.edge(side, ORIGIN);
        p.launch(ORIGIN, Node::new("y + z", "K03").reads(p.all(y)).reads(p.all(z)).writes(p.all(x)));
        let r = validate(&p);
        assert!(r.ok(), "{r:?}");
        assert_eq!(r.cross_edges, 2);
        // The first launch on the side stream and the join's consumer follow waits.
        assert_eq!(r.warnings.iter().filter(|w| matches!(w, Warning::PdlAfterWait { .. })).count(), 2);
        assert!(r.warnings.contains(&Warning::MixedInEdges { node: 3 }));
    }

    #[test]
    fn missing_edges_are_hazards_and_structure_errors() {
        let mut p = Program::new();
        let x = p.resource("x", 64);
        let side = p.stream();
        let e = p.event();
        p.wait(side, e); // before its record: a no-op wait
        p.record(ORIGIN, e);
        p.launch(ORIGIN, Node::new("w", "K02").writes(p.range(x, 0, 32)));
        p.launch(side, Node::new("r", "K03").reads(p.range(x, 16, 32)));
        let r = validate(&p);
        assert!(r.violations.contains(&Violation::WaitBeforeRecord { stream: side, event: e }));
        assert!(r.violations.iter().any(|v| matches!(v, Violation::Uncaptured { stream, .. } if *stream == side)));
        assert!(r.violations.contains(&Violation::Unjoined { stream: side }));
        assert!(r.violations.contains(&Violation::Hazard { kind: HazardKind::Raw, first: 0, second: 1, at: Range { res: x, start: 16, end: 32 } }));
        // Disjoint byte ranges of one buffer do not conflict.
        let mut q = Program::new();
        let c = q.resource("ctl", 512);
        let s = q.stream();
        q.edge(ORIGIN, s);
        q.launch(ORIGIN, Node::new("a", "K09").updates(q.range(c, 0, 8)));
        q.launch(s, Node::new("b", "K05").updates(q.range(c, 8, 4)));
        q.edge(s, ORIGIN);
        assert!(validate(&q).ok());
    }

    /// `each` launches on either stream of a fork, all of which update the same bytes.
    fn racing(each: usize) -> Program {
        let mut p = Program::new();
        let x = p.resource("x", 64);
        let side = p.stream();
        p.edge(ORIGIN, side);
        for s in [side, ORIGIN] {
            for _ in 0..each {
                p.launch(s, Node::new("update", "K02").updates(p.all(x)));
            }
        }
        p.edge(side, ORIGIN);
        p
    }

    #[test]
    fn a_report_keeps_so_many_violations_and_counts_the_others() {
        // Every pair across the streams is a hazard of each kind. As many as 30,000 are all kept.
        for each in [1, 52, 100] {
            let r = validate(&racing(each));
            assert_eq!((r.violations.len(), r.more, r.found()), (3 * each * each, 0, 3 * each * each));
        }
        let each = 148;
        let r = validate(&racing(each));
        assert_eq!((r.violations.len(), r.more), (KEPT, 3 * each * each - KEPT));
        assert_eq!(r.found(), 3 * each * each);
        assert!(!r.ok() && r.more > 0);
        assert_eq!(r.hazards().len(), KEPT);
    }
}

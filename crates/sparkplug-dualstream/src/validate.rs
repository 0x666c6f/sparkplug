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
use crate::ir::{NodeId, Op, Program, Range, StreamId, ORIGIN};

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

#[derive(Debug, Clone, PartialEq)]
pub enum Warning {
    /// A PDL launch after a cross-stream wait: the edge from the other stream is a full dependency.
    PdlAfterWait { node: NodeId },
    /// A PDL launch with in-edges from its own stream's kernel and from another stream.
    MixedInEdges { node: NodeId },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    pub violations: Vec<Violation>,
    pub warnings: Vec<Warning>,
    /// Record → wait edges between different streams.
    pub cross_edges: usize,
    pub launches: usize,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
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
                None => r.violations.push(Violation::WaitBeforeRecord { stream: s, event: e }),
            },
            _ if !joined[s] => r.violations.push(Violation::Uncaptured { stream: s, op: i }),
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
                    r.violations.push(Violation::Unjoined { stream: s });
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
                    r.violations.push(Violation::Hazard { kind, first: a, second: b, at });
                }
            }
        }
    }
    r
}

/// A time model for a validated program `[ESTIMATE]`: each launch takes its `us` alone; launches
/// on different streams overlap, but device memory is one resource, so the program cannot beat
/// its bytes ÷ bandwidth. Cross-stream event edges cost `edge_us` each; a PDL launch after a
/// cross-stream wait loses `pdl_us` of overlap with its predecessor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeModel {
    pub gb_s: f64,
    pub edge_us: f64,
    pub pdl_us: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// Σ us: the program on one stream.
    pub serial_us: f64,
    /// Longest path through stream order and event edges.
    pub critical_us: f64,
    /// Σ bytes ÷ bandwidth.
    pub floor_us: f64,
    /// `max(critical, floor)`.
    pub us: f64,
}

pub fn estimate(p: &Program, m: &TimeModel) -> Estimate {
    let n = p.ops.len();
    let mut finish = vec![0f64; n];
    let mut last_on: Vec<Option<usize>> = vec![None; p.streams];
    let mut recorded: Vec<Option<(StreamId, usize)>> = vec![None; p.events];
    let mut cross_pending = vec![false; p.streams];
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
                start + p.nodes[nd].us + lost
            }
        };
        last_on[s] = Some(i);
    }
    let serial_us: f64 = p.nodes.iter().map(|x| x.us).sum();
    let critical_us = finish.iter().cloned().fold(0.0, f64::max);
    let floor_us = p.nodes.iter().map(|x| x.bytes as f64).sum::<f64>() / (m.gb_s * 1e3);
    Estimate { serial_us, critical_us, floor_us, us: critical_us.max(floor_us) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Node;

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
        let e = estimate(&p, &TimeModel { gb_s: 233.0, edge_us: 0.0, pdl_us: 0.0 });
        assert!((e.serial_us - 224.0).abs() < 1e-9);
        assert!((e.critical_us - 124.0).abs() < 1e-9);
        assert!((e.floor_us - 200.43).abs() < 0.01);
        assert!((e.us - e.floor_us).abs() < 1e-9, "two streams of DRAM traffic do not halve it");
    }
}

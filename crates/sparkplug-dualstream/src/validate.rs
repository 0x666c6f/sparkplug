//! The validator, and a bandwidth-bounded time model of a program it accepts.
//!
//! The validator is `sparkplug_core::backend::lanes::validate`: the crate that emits the step programs
//! cannot depend on this one, and has each fork judged by it before it launches the lanes. The rules, and
//! what each finding means, are documented there.
pub use sparkplug_core::backend::lanes::validate::{validate, HazardKind, Report, Violation, Warning};

use crate::ir::{Op, Program, StreamId};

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
    use crate::ir::{Node, ORIGIN};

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

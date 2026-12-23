//! When each launch of a program runs, by the time model `[ESTIMATE]`.
//!
//! [`estimate`](crate::estimate) gives two bounds: the longest path, and the time of the bytes at full bandwidth. A
//! program can miss both. While one lane runs alone, the device moves what that one launch asks for, and a lane
//! that waits for the other asks for nothing. So of two splits of the same launches [`estimate`](crate::estimate) says
//! the same whenever the bytes decide, and a schedule tells which one leaves a lane idle, and for how long.
//!
//! In the model a launch that moves bytes asks for `bytes ÷ time alone` of the bandwidth. While the running launches
//! ask for more than there is, those that move bytes all run slower, by the same factor. Shader cores are not in it:
//! two kernels that share them both run as if alone, as long as the memory keeps up.
//!
//! Take it for which lane waits, and not for the last tenth of a millisecond. For a K = 2 block it says 440 µs with a GDP
//! mixer and 415 µs with an attention mixer; the device took 447 and 463 (docs/M2_NOTES.md §9 `[MEASURED]`). It says
//! that [`Split::DUAL`](crate::moe::Split::DUAL) saves 0.24 ms of a step over
//! [`Split::EPILOGUE`](crate::moe::Split::EPILOGUE), which on the device was within noise.
//!
//! The more rows a step has, the more it leaves out: the costs of [`moe`](crate::moe) are those of the bytes, and none of
//! what a kernel computes for a row. In a GDP block of eight entries with two rows each the mixer's lane waits 294 µs for
//! the experts here, and about 100 µs on the device (docs/M2_NOTES.md §10 `[MEASURED]`).
use std::collections::VecDeque;

use crate::ir::{Node, NodeId, Op, Program, StreamId};
use crate::validate::{check, Rejected, TimeModel};

/// When a launch runs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Span {
    pub stream: StreamId,
    pub start_us: f64,
    pub end_us: f64,
}

/// What a stream does with the time of the program.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lane {
    /// A launch of its own runs.
    pub busy_us: f64,
    /// The part of `busy_us` in which no other stream runs one: what a better split would fill.
    pub alone_us: f64,
    /// It has come to a wait for another stream, and what it waits for is not there yet. The cost of the edge is in it.
    pub wait_us: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// By node.
    pub spans: Vec<Span>,
    /// By stream.
    pub lanes: Vec<Lane>,
    /// When the last op is over.
    pub us: f64,
}

/// What a stream is doing.
#[derive(Clone, Copy)]
enum Doing {
    /// Between launches: at a wait for a record that has not been reached, or at its end.
    Nothing,
    /// The launch begins when the stream is free.
    Due(NodeId),
    /// So many µs of the launch are left, as it runs alone.
    Running(NodeId, f64),
}

struct Stream {
    ops: VecDeque<usize>,
    /// When its last op is over.
    free: f64,
    /// It has waited for another stream since its last launch.
    crossed: bool,
    doing: Doing,
}

/// Runs `p` by the time model: every launch as soon as its stream and its waits let it.
///
/// The time is at least [`Estimate::us`](crate::Estimate::us), and at most what the launches take one after the other,
/// with every edge and every lost PDL edge.
pub fn schedule(p: &Program, m: &TimeModel) -> Result<Schedule, Rejected> {
    check(p)?;
    m.check()?;
    let bandwidth = m.bytes_per_us();
    let alone = |n: &Node| n.us.max(n.bytes as f64 / bandwidth);
    // Nothing below exceeds this sum, so every time is a number.
    let longest: f64 = p.nodes.iter().map(|n| alone(n) + m.pdl_us).sum::<f64>() + p.ops.len() as f64 * m.edge_us;
    if !longest.is_finite() {
        return Err(Rejected::Model(*m));
    }

    let mut streams: Vec<Stream> = (0..p.streams).map(|_| Stream { ops: VecDeque::new(), free: 0.0, crossed: false, doing: Doing::Nothing }).collect();
    // The record that a wait is for: the last one of its event issued before it.
    let mut record_of = vec![0; p.ops.len()];
    let mut recorded = vec![0; p.events];
    for (i, &(s, op)) in p.ops.iter().enumerate() {
        match op {
            Op::Record(e) => recorded[e] = i,
            Op::Wait(e) => record_of[i] = recorded[e],
            Op::Launch(_) => {}
        }
        streams[s].ops.push_back(i);
    }

    let mut reached: Vec<Option<f64>> = vec![None; p.ops.len()];
    let mut spans = vec![Span::default(); p.nodes.len()];
    let mut lanes = vec![Lane::default(); p.streams];
    let mut now = 0.0;
    loop {
        // Every stream goes on to its next launch, or to a wait for a record that has not been reached.
        let mut moved = true;
        while std::mem::take(&mut moved) {
            for (s, x) in streams.iter_mut().enumerate() {
                while let (Doing::Nothing, Some(&i)) = (x.doing, x.ops.front()) {
                    match p.ops[i].1 {
                        Op::Record(_) => reached[i] = Some(x.free),
                        Op::Wait(_) => {
                            let Some(at) = reached[record_of[i]] else { break };
                            if p.ops[record_of[i]].0 != s {
                                let open = x.free.max(at + m.edge_us);
                                lanes[s].wait_us += open - x.free;
                                (x.free, x.crossed) = (open, true);
                            }
                        }
                        Op::Launch(n) => {
                            if p.nodes[n].pdl && x.crossed {
                                x.free += m.pdl_us;
                            }
                            (x.crossed, x.doing) = (false, Doing::Due(n));
                        }
                    }
                    x.ops.pop_front();
                    moved = true;
                }
            }
        }
        for (s, x) in streams.iter_mut().enumerate() {
            if let Doing::Due(n) = x.doing {
                if x.free <= now {
                    spans[n] = Span { stream: s, start_us: now, end_us: now };
                    x.doing = Doing::Running(n, alone(&p.nodes[n]));
                }
            }
        }

        let running = || streams.iter().filter_map(|x| if let Doing::Running(n, _) = x.doing { Some(&p.nodes[n]) } else { None });
        // What they ask for, as a part of the bandwidth: at most all of it each, whatever its size.
        let parts = running().map(|n| (n.bytes as f64 / bandwidth, alone(n))).filter(|&(_, us)| us > 0.0).map(|(at_least, us)| at_least / us);
        let slowed = 1.0 / parts.sum::<f64>().max(1.0);
        let rate = |n: &Node| if n.bytes > 0 { slowed } else { 1.0 };
        let next_of = |x: &Stream| match x.doing {
            Doing::Nothing => None,
            Doing::Due(_) => Some(x.free),
            Doing::Running(n, left) => Some(now + left / rate(&p.nodes[n])),
        };
        // The next launch to begin or to end.
        let Some(next) = streams.iter().filter_map(next_of).min_by(f64::total_cmp) else { break };
        let together = running().count();
        for (s, x) in streams.iter_mut().enumerate() {
            let ends = next_of(x) == Some(next);
            let Doing::Running(n, left) = x.doing else { continue };
            lanes[s].busy_us += next - now;
            if together == 1 {
                lanes[s].alone_us += next - now;
            }
            if ends {
                spans[n].end_us = next;
                (x.free, x.doing) = (next, Doing::Nothing);
            } else {
                x.doing = Doing::Running(n, (left - (next - now) * rate(&p.nodes[n])).max(0.0));
            }
        }
        now = next;
    }
    let us = streams.iter().map(|x| x.free).fold(0.0, f64::max);
    Ok(Schedule { spans, lanes, us })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ORIGIN;

    /// Worked out by hand: at 233 GB/s a stream of 23.3 MB takes 100 µs, and one that takes 200 asks for half of the
    /// bandwidth.
    #[test]
    fn launches_that_move_bytes_share_the_memory_and_the_others_run_as_if_alone() {
        let mut p = Program::new();
        let (side, third) = (p.stream(), p.stream());
        p.edge(ORIGIN, side);
        p.edge(ORIGIN, third);
        let half = p.launch(ORIGIN, Node::new("half", "K03").cost(23_300_000, 200.0));
        let all = p.launch(side, Node::new("all", "K06").cost(23_300_000, 100.0).no_pdl());
        let none = p.launch(third, Node::new("none", "K05").cost(0, 30.0).no_pdl());
        p.edge(side, ORIGIN);
        p.edge(third, ORIGIN);
        let last = p.launch(ORIGIN, Node::new("last", "K02").cost(0, 10.0));
        let s = schedule(&p, &TimeModel { gb_s: 233.0, edge_us: 2.0, pdl_us: 1.0 }).unwrap();

        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let span = |n: NodeId, stream, start, end| s.spans[n].stream == stream && near(s.spans[n].start_us, start) && near(s.spans[n].end_us, end);
        // One and a half times the bandwidth is asked for, so from 2 to 152 both streams go at two thirds.
        assert!(span(all, side, 2.0, 152.0) && span(half, ORIGIN, 0.0, 2.0 + 150.0 + 98.0), "{s:?}");
        // What moves no bytes is not slowed.
        assert!(span(none, third, 2.0, 32.0), "{s:?}");
        // The waits are long over. The launch behind them has lost its PDL edge all the same.
        assert!(span(last, ORIGIN, 251.0, 261.0) && near(s.us, 261.0), "{s:?}");
        for (lane, busy, alone, wait) in [(ORIGIN, 260.0, 2.0 + 98.0 + 10.0, 0.0), (side, 150.0, 0.0, 2.0), (third, 30.0, 0.0, 2.0)] {
            let l = s.lanes[lane];
            assert!(near(l.busy_us, busy) && near(l.alone_us, alone) && near(l.wait_us, wait), "{lane}: {l:?}");
        }
    }
}

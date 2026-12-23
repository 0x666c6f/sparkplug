//! A step program as stream capture records it: launches on streams, event records and waits, in
//! issue order. Each launch declares the byte ranges it reads and writes, so ordering can be checked
//! against data rather than against intent.
use std::fmt;

pub type ResId = usize;
pub type NodeId = usize;
pub type StreamId = usize;
pub type EventId = usize;

/// The stream the capture begins on.
pub const ORIGIN: StreamId = 0;

/// A device allocation (a scratch buffer, the control block, a weight tensor).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resource {
    pub name: String,
    pub bytes: u64,
}

/// Bytes `[start, end)` of a resource. One that ends before it starts holds no byte, and overlaps none of the
/// ranges that hold its start: whoever makes a range from a start and a length must not let the sum wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub res: ResId,
    pub start: u64,
    pub end: u64,
}

impl Range {
    pub fn overlaps(&self, o: &Range) -> bool {
        self.res == o.res && self.start < o.end && o.start < self.end
    }
}

/// One kernel launch.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub name: String,
    /// The kernel family (`K03`, …).
    pub family: &'static str,
    pub reads: Vec<Range>,
    pub writes: Vec<Range>,
    /// Launched with the programmatic-stream-serialization attribute (PDL).
    pub pdl: bool,
    /// Device-memory bytes the launch streams.
    pub bytes: u64,
    /// Duration alone on the device, µs (measured or estimated).
    pub us: f64,
}

impl Node {
    pub fn new(name: &str, family: &'static str) -> Node {
        Node { name: name.to_string(), family, reads: vec![], writes: vec![], pdl: true, bytes: 0, us: 0.0 }
    }
    pub fn reads(mut self, r: Range) -> Node {
        self.reads.push(r);
        self
    }
    pub fn writes(mut self, r: Range) -> Node {
        self.writes.push(r);
        self
    }
    /// Read and written (read-modify-write).
    pub fn updates(self, r: Range) -> Node {
        self.reads(r).writes(r)
    }
    pub fn cost(mut self, bytes: u64, us: f64) -> Node {
        self.bytes = bytes;
        self.us = us;
        self
    }
    pub fn no_pdl(mut self) -> Node {
        self.pdl = false;
        self
    }
}

/// What a stream does, in issue order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Launch(NodeId),
    /// `cudaEventRecord(event, stream)`.
    Record(EventId),
    /// `cudaStreamWaitEvent(stream, event)`.
    Wait(EventId),
}

/// A captured program: resources, launches, and the ops of every stream in issue order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Program {
    pub resources: Vec<Resource>,
    pub nodes: Vec<Node>,
    pub ops: Vec<(StreamId, Op)>,
    pub streams: usize,
    pub events: usize,
}

impl Program {
    pub fn new() -> Program {
        Program { streams: 1, ..Default::default() }
    }

    pub fn resource(&mut self, name: &str, bytes: u64) -> ResId {
        self.resources.push(Resource { name: name.to_string(), bytes });
        self.resources.len() - 1
    }

    /// The whole of a resource.
    pub fn all(&self, r: ResId) -> Range {
        Range { res: r, start: 0, end: self.resources[r].bytes }
    }

    pub fn range(&self, r: ResId, start: u64, len: u64) -> Range {
        // A sum that wrapped would be a low address, inside any resource.
        let end = start.checked_add(len).filter(|end| *end <= self.resources[r].bytes);
        let end = end.unwrap_or_else(|| panic!("{}: [{start}, +{len}) outside {} bytes", self.resources[r].name, self.resources[r].bytes));
        Range { res: r, start, end }
    }

    pub fn stream(&mut self) -> StreamId {
        self.streams += 1;
        self.streams - 1
    }

    pub fn event(&mut self) -> EventId {
        self.events += 1;
        self.events - 1
    }

    pub fn launch(&mut self, s: StreamId, n: Node) -> NodeId {
        self.nodes.push(n);
        let id = self.nodes.len() - 1;
        self.ops.push((s, Op::Launch(id)));
        id
    }

    pub fn record(&mut self, s: StreamId, e: EventId) {
        self.ops.push((s, Op::Record(e)));
    }

    pub fn wait(&mut self, s: StreamId, e: EventId) {
        self.ops.push((s, Op::Wait(e)));
    }

    /// `to` waits for everything issued on `from` so far (a fresh event).
    pub fn edge(&mut self, from: StreamId, to: StreamId) -> EventId {
        let e = self.event();
        self.record(from, e);
        self.wait(to, e);
        e
    }

    /// Launches in issue order.
    pub fn launches(&self) -> impl Iterator<Item = (StreamId, NodeId)> + '_ {
        self.ops.iter().filter_map(|&(s, op)| if let Op::Launch(n) = op { Some((s, n)) } else { None })
    }
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (s, op) in &self.ops {
            match op {
                Op::Launch(n) => writeln!(f, "s{s} {:<5} {}", self.nodes[*n].family, self.nodes[*n].name)?,
                Op::Record(e) => writeln!(f, "s{s} record e{e}")?,
                Op::Wait(e) => writeln!(f, "s{s} wait   e{e}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In 64 bits these four bytes end at 2, which is inside any resource.
    #[test]
    #[should_panic(expected = "outside 64 bytes")]
    fn a_range_that_ends_beyond_the_last_address_is_outside_its_resource() {
        let mut p = Program::new();
        let x = p.resource("x", 64);
        p.range(x, u64::MAX - 1, 4);
    }
}

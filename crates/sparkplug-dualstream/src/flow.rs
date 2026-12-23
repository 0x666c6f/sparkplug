//! Where the bytes that a launch reads come from.
//!
//! The validator finds launches that nothing orders. It has nothing against two that are ordered the wrong way
//! round: a `shared_w2` that adds `lat_up` before `latent_up` has written it adds the last block's, on one stream as
//! on two, and there is no race in that. [`sources`] names the launch behind every byte read. So a program can
//! be held to what it is there to compute, or to the one-stream program that it was split from.
use std::collections::BTreeMap;

use crate::ir::{NodeId, Program, Range};
use crate::validate::{check, Rejected};

/// Bytes that a launch reads, and the launch that left them there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Source {
    pub at: Range,
    /// `None` for bytes that no launch of the program has written before.
    pub writer: Option<NodeId>,
}

/// What each launch of `p`, by its node, finds in the ranges it reads: their parts in order, each with the last
/// launch that wrote it.
///
/// That is the last one in issue order. In a program that passes [`check`] every two launches that touch the same
/// bytes, and do not both only read them, are ordered, and never against the order of issue. So it is the last one
/// in whatever order the streams run.
pub fn sources(p: &Program) -> Result<Vec<Vec<Source>>, Rejected> {
    check(p)?;
    let mut found = vec![vec![]; p.nodes.len()];
    let mut written = vec![Written::default(); p.resources.len()];
    for (_, node) in p.launches() {
        let n = &p.nodes[node];
        for &at in &n.reads {
            written[at.res].read(at, &mut found[node]);
        }
        for &at in &n.writes {
            written[at.res].write(at, node);
        }
    }
    Ok(found)
}

/// Who wrote the bytes of a resource last: ranges that do not overlap, by their starts, each with its end and its launch.
/// A byte in none of them has not been written.
#[derive(Clone, Default)]
struct Written(BTreeMap<u64, (u64, NodeId)>);

impl Written {
    /// The parts of `at`, in order.
    fn read(&self, at: Range, parts: &mut Vec<Source>) {
        // Of the ranges that start before `at` only the last can reach into it.
        let before = self.0.range(..at.start).next_back().filter(|(_, (end, _))| *end > at.start);
        let mut open = at.start;
        for (&start, &(end, writer)) in before.into_iter().chain(self.0.range(at.start..at.end)) {
            let part = Range { start: start.max(at.start), end: end.min(at.end), ..at };
            if open < part.start {
                parts.push(Source { at: Range { start: open, end: part.start, ..at }, writer: None });
            }
            parts.push(Source { at: part, writer: Some(writer) });
            open = part.end;
        }
        if open < at.end {
            parts.push(Source { at: Range { start: open, ..at }, writer: None });
        }
    }

    /// `at` is `writer`'s from now on. The ranges that it overlaps keep what lies outside it.
    fn write(&mut self, at: Range, writer: NodeId) {
        let mut last = None;
        if let Some((_, (end, by))) = self.0.range_mut(..at.start).next_back().filter(|(_, (end, _))| *end > at.start) {
            last = Some((*end, *by));
            *end = at.start;
        }
        while let Some((&start, &inside)) = self.0.range(at.start..at.end).next() {
            self.0.remove(&start);
            last = Some(inside);
        }
        // Only the last of them can reach beyond `at`.
        if let Some((end, by)) = last.filter(|&(end, _)| end > at.end) {
            self.0.insert(at.end, (end, by));
        }
        self.0.insert(at.start, (at.end, writer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Node, Op, ORIGIN};

    #[test]
    fn a_read_is_cut_where_its_writers_change() {
        let mut p = Program::new();
        let (x, y) = (p.resource("x", 100), p.resource("y", 100));
        let side = p.stream();
        let whole = p.launch(ORIGIN, Node::new("whole", "K02").writes(p.range(x, 10, 80)));
        let middle = p.launch(ORIGIN, Node::new("middle", "K03").writes(p.range(x, 40, 20)).writes(p.all(y)));
        p.edge(ORIGIN, side);
        let on_side = p.launch(side, Node::new("on the side", "K05").updates(p.range(x, 85, 5)));
        p.edge(side, ORIGIN);
        let reader = p.launch(ORIGIN, Node::new("reader", "K03").reads(p.all(x)).reads(p.range(y, 5, 5)));
        let of = |start, end, writer| Source { at: Range { res: x, start, end }, writer };
        let s = sources(&p).unwrap();
        assert_eq!((s[whole].len(), s[middle].len()), (0, 0));
        // An update finds what was there before it.
        assert_eq!(s[on_side], [of(85, 90, Some(whole))]);
        let of_y = Source { at: p.range(y, 5, 5), writer: Some(middle) };
        #[rustfmt::skip]
        assert_eq!(s[reader], [
            of(0, 10, None), of(10, 40, Some(whole)), of(40, 60, Some(middle)), of(60, 85, Some(whole)), of(85, 90, Some(on_side)), of(90, 100, None), of_y,
        ]);
    }

    /// What the validator cannot see: on one stream everything is ordered, whatever the order.
    #[test]
    fn a_launch_that_comes_too_early_reads_what_was_there_before() {
        let mut p = Program::new();
        let (lat_up, upd) = (p.resource("lat_up", 64), p.resource("upd", 64));
        for block in ["first", "second"] {
            p.launch(ORIGIN, Node::new(&format!("{block} latent_up"), "K03").writes(p.all(lat_up)));
            p.launch(ORIGIN, Node::new(&format!("{block} shared_w2"), "K03").reads(p.all(lat_up)).writes(p.all(upd)));
        }
        let adds = |p: &Program| [1, 3].map(|n| sources(p).unwrap()[n][0].writer);
        assert_eq!(adds(&p), [Some(0), Some(2)]);
        p.ops.swap(2, 3);
        assert_eq!(p.ops[2].1, Op::Launch(3));
        assert!(check(&p).is_ok());
        assert_eq!(adds(&p), [Some(0), Some(0)], "the second block adds the first one's experts");
    }
}

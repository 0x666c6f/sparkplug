//! The prefix tree (ADR-006): every token prefix the pool has state for, in strips of 64 tokens.
//!
//! A node stands for one token prefix, the strips from the root down to it, and says who holds the
//! KV rows of its last strip: the slots whose history contains the prefix, and the RAM tier. One
//! walk along a prompt therefore finds the longest cached prefix whoever computed it, and a prefix
//! several conversations share is one path, however many of them there are.
//!
//! A node is a whole strip and ends on the checkpoint grid. The only exception is a leaf of the RAM
//! tier: a prompt ends anywhere, and the state before its last token is worth keeping, so the strip
//! that leads there may have 1 to 63 tokens. Nothing hangs below such a leaf. (The SSD prefix cache
//! names its nodes by the same rule, ADR-008.)
//!
//! The tree is an index. It copies nothing and decides nothing: slots change under the pool's
//! rules, and what the RAM tier holds under those of [`super::tier`].
use std::ops::{Index, IndexMut, Range};

use crate::ids::{Position, SlotId, TokenId};

use super::loss::{extend, LostPrefixes, Place, Trail};

/// Tokens of a whole strip: the spacing of the checkpoint grid.
pub(super) const STRIP: usize = 64;

pub(super) type NodeId = u32;

/// The empty prefix. It is always there, and nobody holds anything of it.
pub(super) const ROOT: NodeId = 0;

pub(super) struct Node {
    pub parent: NodeId,
    /// Tokens of the prefix.
    pub end: Position,
    /// Its last strip.
    pub tokens: Box<[TokenId]>,
    /// The fingerprint of the prefix.
    mark: u64,
    pub children: Vec<NodeId>,
    /// How many slots have the prefix in their history.
    pub slots: u32,
    /// The frame of the RAM tier with the KV rows of the strip.
    pub frame: Option<u32>,
    /// Whether that frame has the drafter's KV rows too. If so, the frames of all strips before have them.
    pub drafted: bool,
    /// Set where a request can resume from the RAM tier.
    pub point: Option<Point>,
}

/// A restore point of the RAM tier.
pub(super) struct Point {
    /// The frames its GDP state lies in; none on an architecture without one.
    pub state: Vec<Range<u32>>,
    /// The tier's inflation when the point was last used, and the tick of that use
    /// ([`super::tier`], "Eviction").
    pub base: f64,
    pub used: u64,
    /// The hint of the request whose slot it came from, if that had one ([`super::retain`]).
    pub kept: Option<super::retain::Kept>,
}

pub(super) struct Tree {
    /// `None` is a free entry, listed in `free`.
    nodes: Vec<Option<Node>>,
    free: Vec<NodeId>,
    /// The nodes of every slot's history, whole strip by whole strip, as of its last `sync`.
    paths: Vec<Vec<NodeId>>,
    /// Fingerprints of what was here and is not any more.
    lost: LostPrefixes,
}

impl Index<NodeId> for Tree {
    type Output = Node;
    fn index(&self, n: NodeId) -> &Node {
        self.nodes[n as usize].as_ref().expect("a node in use")
    }
}

impl IndexMut<NodeId> for Tree {
    fn index_mut(&mut self, n: NodeId) -> &mut Node {
        self.nodes[n as usize].as_mut().expect("a node in use")
    }
}

/// Leading tokens two sequences have in common.
pub(super) fn common(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Tree {
    pub fn new(slots: usize) -> Tree {
        let lost = LostPrefixes::default();
        let root =
            Node { parent: ROOT, end: 0, tokens: Box::default(), mark: lost.root(), children: vec![], slots: 0, frame: None, drafted: false, point: None };
        Tree { nodes: vec![Some(root)], free: vec![], paths: vec![vec![]; slots], lost }
    }

    /// The child of `parent` whose strip is exactly `strip`.
    pub fn child(&self, parent: NodeId, strip: &[TokenId]) -> Option<NodeId> {
        self[parent].children.iter().copied().find(|&c| *self[c].tokens == *strip)
    }

    /// The child of `parent` for `strip`, made if there is none. Whoever makes it gives it a holder.
    pub fn child_or_new(&mut self, parent: NodeId, strip: &[TokenId]) -> NodeId {
        if let Some(c) = self.child(parent, strip) {
            return c;
        }
        debug_assert!((1..=STRIP).contains(&strip.len()) && self[parent].end % STRIP as Position == 0);
        let end = self[parent].end + strip.len() as Position;
        let mark = extend(self[parent].mark, strip);
        let node = Node { parent, end, tokens: strip.into(), mark, children: vec![], slots: 0, frame: None, drafted: false, point: None };
        let id = match self.free.pop() {
            Some(id) => {
                self.nodes[id as usize] = Some(node);
                id
            }
            None => {
                self.nodes.push(Some(node));
                (self.nodes.len() - 1) as NodeId
            }
        };
        self[parent].children.push(id);
        id
    }

    /// The nodes along `tokens`, one per whole strip, as far as the tree has them.
    pub fn walk(&self, tokens: &[TokenId]) -> Vec<NodeId> {
        let mut at = ROOT;
        tokens
            .chunks_exact(STRIP)
            .map_while(|strip| {
                at = self.child(at, strip)?;
                Some(at)
            })
            .collect()
    }

    /// The tokens of a prefix.
    pub fn prefix(&self, node: NodeId) -> Vec<TokenId> {
        let mut strips = vec![];
        let mut at = node;
        while at != ROOT {
            strips.push(at);
            at = self[at].parent;
        }
        strips.iter().rev().flat_map(|&n| self[n].tokens.iter().copied()).collect()
    }

    // ---- the slots -----------------------------------------------------------------------------

    /// Brings a slot's path up to date with its history, which has only grown since the last call
    /// or the last [`Tree::cut`]. Done before a lookup and not at each commit: a decode step does
    /// not wait for the index.
    pub fn sync(&mut self, slot: SlotId, history: &[TokenId]) {
        let mut path = std::mem::take(&mut self.paths[slot as usize]);
        let mut at = path.last().copied().unwrap_or(ROOT);
        for strip in history[path.len() * STRIP..].chunks_exact(STRIP) {
            at = self.child_or_new(at, strip);
            self[at].slots += 1;
            path.push(at);
        }
        self.paths[slot as usize] = path;
    }

    /// A slot's history now ends at `upto`. `stored` is the part of it that was there for others: of that, what
    /// goes is noted as lost.
    pub fn cut(&mut self, slot: SlotId, upto: Position, stored: &[TokenId]) {
        // First what no node stands for: an end within a strip, and what came since the last `sync`.
        let path = &self.paths[slot as usize];
        let (mut end, mut mark) = (path.len() * STRIP, self[path.last().copied().unwrap_or(ROOT)].mark);
        for strip in stored.get(end..).unwrap_or_default().chunks(STRIP) {
            (end, mark) = (end + strip.len(), extend(mark, strip));
            if end as Position > upto {
                self.lost.note(mark, Place::Slot, strip.len() < STRIP);
            }
        }
        let keep = upto as usize / STRIP;
        while self.paths[slot as usize].len() > keep {
            let n = self.paths[slot as usize].pop().expect("longer than `keep`");
            self[n].slots -= 1;
            let there = self[n].end <= stored.len() as Position;
            self.prune(n, there.then_some(Place::Slot));
        }
    }

    /// What was lost of a prompt after its first whole strips, whose nodes are `path`.
    pub fn lost_after(&self, path: &[NodeId], prompt: &[TokenId]) -> Trail {
        self.lost.follow(self[path.last().copied().unwrap_or(ROOT)].mark, &prompt[path.len() * STRIP..])
    }

    /// Whether a text goes on with the second strip of a prompt after another first one.
    pub fn alike_after_first(&self, prompt: &[TokenId]) -> bool {
        let second = prompt.get(STRIP..2 * STRIP);
        second.is_some_and(|strip| self[ROOT].children.iter().any(|&c| self.child(c, strip).is_some()))
    }

    /// The history of `from` is that of `to` from now on, which had none, and the other way round.
    pub fn carry(&mut self, from: SlotId, to: SlotId) {
        self.paths.swap(from as usize, to as usize);
    }

    /// The nodes of a slot's history.
    pub fn path(&self, slot: SlotId) -> &[NodeId] {
        &self.paths[slot as usize]
    }

    /// How many whole strips a slot's history shares with the walk `along`. A node has one path to
    /// the root, so two paths that meet at a strip agree on every strip before it.
    pub fn shared_strips(&self, slot: SlotId, along: &[NodeId]) -> usize {
        let path = self.path(slot);
        let (mut lo, mut hi) = (0, path.len().min(along.len()));
        while lo < hi {
            let mid = (lo + hi) / 2;
            if path[mid] == along[mid] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Removes a node nobody holds. Its parent is held by whoever held it, so there is nothing to do
    /// further up until that one lets go too. `from` is the place that held it last, if it was there for others.
    pub fn prune(&mut self, node: NodeId, from: Option<Place>) {
        let n = &self[node];
        if node == ROOT || n.slots > 0 || n.frame.is_some() || !n.children.is_empty() {
            return;
        }
        let (mark, short) = (n.mark, n.tokens.len() < STRIP);
        if let Some(place) = from {
            self.lost.note(mark, place, short);
        }
        let n = &self[node];
        let parent = n.parent;
        self[parent].children.retain(|&c| c != node);
        self.nodes[node as usize] = None;
        self.free.push(node);
    }

    /// Where a request can resume from the RAM tier.
    pub fn restore_points(&self) -> impl Iterator<Item = NodeId> + '_ {
        (0..).zip(&self.nodes).filter(|(_, n)| n.as_ref().is_some_and(|n| n.point.is_some())).map(|(id, _)| id)
    }

    /// The strips the RAM tier holds.
    pub fn held(&self) -> impl Iterator<Item = NodeId> + '_ {
        (0..).zip(&self.nodes).filter(|(_, n)| n.as_ref().is_some_and(|n| n.frame.is_some())).map(|(id, _)| id)
    }

    /// Every node but the root.
    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.nodes.iter().enumerate().skip(1).filter_map(|(i, n)| Some((i as NodeId, n.as_ref()?)))
    }

    /// Checks the tree from scratch, against the histories it indexes.
    #[cfg(test)]
    pub fn check(&self, histories: &[Vec<TokenId>]) {
        assert_eq!(self.paths.len(), histories.len());
        let mut refs = vec![0u32; self.nodes.len()];
        for (path, history) in self.paths.iter().zip(histories) {
            assert!(path.len() * STRIP <= history.len(), "a path no longer than its history");
            for (i, &n) in path.iter().enumerate() {
                refs[n as usize] += 1;
                assert_eq!(self.prefix(n), history[..(i + 1) * STRIP], "a path names the prefixes of its history");
            }
        }
        let mut seen = std::collections::HashSet::new();
        for (id, n) in self.iter() {
            let up = &self[n.parent];
            assert_eq!(n.slots, refs[id as usize], "node {id}: slots that hold it");
            assert!(n.slots > 0 || n.frame.is_some(), "node {id} is held by nobody");
            assert_eq!(up.children.iter().filter(|&&c| c == id).count(), 1, "node {id} is its parent's child, once");
            assert_eq!(n.end, up.end + n.tokens.len() as Position);
            assert_eq!(n.mark, extend(up.mark, &n.tokens));
            assert!(up.end % STRIP as Position == 0, "nothing hangs below a short strip");
            assert!((1..=STRIP).contains(&n.tokens.len()));
            assert!(n.tokens.len() == STRIP || n.slots == 0 && n.children.is_empty(), "only a leaf of the RAM tier is short");
            assert!(n.point.is_none() || n.frame.is_some(), "a restore point has its KV rows");
            assert!(n.frame.is_none() || n.parent == ROOT || up.frame.is_some(), "node {id}: the RAM tier holds the whole path");
            assert!(!n.drafted || n.frame.is_some() && (n.parent == ROOT || up.drafted), "node {id}: the drafter's rows have no gap");
            assert!(seen.insert(self.prefix(id)), "node {id}: one node per prefix");
        }
        let in_use = self.nodes.iter().filter(|n| n.is_some()).count();
        assert_eq!(in_use + self.free.len(), self.nodes.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(id: u32, n: usize) -> Vec<TokenId> {
        (0..n as u32).map(|i| id * 100_000 + i).collect()
    }

    fn cat(parts: &[&[TokenId]]) -> Vec<TokenId> {
        parts.concat()
    }

    #[test]
    fn histories_that_share_a_prefix_share_its_nodes() {
        let (sys, a, b) = (seq(1, 200), seq(2, 100), seq(3, 100));
        let histories = vec![cat(&[&sys, &a]), cat(&[&sys, &b]), vec![]];
        let mut t = Tree::new(3);
        for (slot, h) in histories.iter().enumerate() {
            t.sync(slot as SlotId, h);
        }
        t.check(&histories);
        // Three strips of 200 tokens are the same in both; each has one of its own.
        assert_eq!((t.path(0).len(), t.path(1).len(), t.iter().count()), (4, 4, 5));
        assert_eq!(t.path(0)[..3], t.path(1)[..3]);
        assert_eq!(t[t.path(0)[2]].slots, 2);
        // A prompt that goes on from the shared prefix walks exactly its strips.
        let along = t.walk(&cat(&[&sys, &seq(4, 300)]));
        assert_eq!(along, t.path(0)[..3]);
        assert_eq!((t.shared_strips(0, &along), t.shared_strips(1, &along), t.shared_strips(2, &along)), (3, 3, 0));
        let along = t.walk(&histories[1]);
        assert_eq!((t.shared_strips(0, &along), t.shared_strips(1, &along)), (3, 4));
    }

    #[test]
    fn a_path_follows_its_history_as_it_grows_and_is_cut() {
        let mut h = vec![seq(1, 70), seq(1, 300)];
        let mut t = Tree::new(2);
        t.sync(0, &h[0]);
        t.sync(1, &h[1]);
        assert_eq!((t.path(0).len(), t.path(1).len(), t.iter().count()), (1, 4, 4));
        // It grows by less than a strip, then past the next one.
        h[0].extend(70..127);
        t.sync(0, &h[0]);
        assert_eq!(t.path(0).len(), 1);
        h[0].extend(seq(7, 80));
        t.sync(0, &h[0]);
        assert_eq!((t.path(0).len(), t.iter().count()), (3, 6));
        t.check(&h);
        // Cut off the grid: the strip the cut falls into is no longer whole.
        h[0].truncate(100);
        t.cut(0, 100, &[]);
        assert_eq!((t.path(0).len(), t.iter().count()), (1, 4));
        t.check(&h);
        // What both held is there until the last one lets go.
        h[1].clear();
        t.cut(1, 0, &[]);
        assert_eq!(t.iter().count(), 1);
        h[0].clear();
        t.cut(0, 0, &[]);
        assert_eq!(t.iter().count(), 0);
        t.check(&h);
        // Its place is taken again.
        h[1] = seq(9, 128);
        t.sync(1, &h[1]);
        t.check(&h);
        assert_eq!(t.nodes.len(), 7);
    }

    #[test]
    fn a_node_the_ram_tier_holds_outlives_its_slots() {
        let h = seq(1, 128);
        let mut t = Tree::new(1);
        t.sync(0, &h);
        let first = t.path(0)[0];
        t[first].frame = Some(3);
        t.cut(0, 0, &[]);
        t.check(&[vec![]]);
        assert_eq!((t.walk(&h), t.prefix(first)), (vec![first], h[..64].to_vec()));
        t[first].frame = None;
        t.prune(first, None);
        assert!(t.walk(&h).is_empty() && t.iter().next().is_none());
    }
}

//! The index: the radix tree of prefix nodes in RAM, its LRU order, and its two invariants.
//!
//! Its nodes lie on the grid, one stride apart. A node that lies between two grid positions is an
//! *end*: a prompt ended there. It hangs from the last node on the grid before it, and nothing hangs
//! from it.
//!
//! *Prefix-closed*: a node exists only if its parent does. *Checkpoint-terminated*: every leaf
//! holds a GDP checkpoint (or is pinned by a transaction about to hang one below it), so every
//! node has a restore point at or below it. Every operation here keeps both; the manifest is the
//! durable form of this structure and replays into it.
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use sparkplug_core::state::{LostPrefixes, Place, Trace};

use crate::format::{strip_start, Kind, Loc, Op};
use crate::key::Key;

/// Prefix keys are SHA-256 output: their first eight bytes are already a perfect hash.
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.0 = self.0.rotate_left(5) ^ u64::from_le_bytes(b);
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

pub(crate) type KeyMap<V> = HashMap<Key, V, BuildHasherDefault<KeyHasher>>;

/// One record of a node: where it is and the sequence number that makes it unique.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rec {
    pub loc: Loc,
    pub seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ckpt {
    pub rec: Rec,
    /// Logical time of the last use; the smallest is evicted first.
    pub tick: u64,
    /// A read of it failed: no lookup returns it, the writer deletes it.
    quarantined: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub parent: Key,
    pub position: u64,
    /// The KV strip of the positions since the parent's; `None` only at the root.
    pub kv: Option<Rec>,
    pub ckpt: Option<Ckpt>,
    /// The nodes one stride further on.
    pub children: Vec<Key>,
    /// The ends less than a stride further on, with their positions, the deepest first.
    pub ends: Vec<(u64, Key)>,
    /// Restores and transactions that need this node to stay.
    pub pins: u32,
    /// A read of the KV strip failed: no lookup gets here or past here, the writer deletes the node with
    /// all that hangs from it.
    quarantined: bool,
}

impl Node {
    fn new(parent: Key, position: u64, kv: Option<Rec>) -> Node {
        Node { parent, position, kv, ckpt: None, children: vec![], ends: vec![], pins: 0, quarantined: false }
    }

    pub fn is_leaf(&self) -> bool {
        self.children.is_empty() && self.ends.is_empty()
    }

    /// The GDP checkpoint, if a lookup may use it.
    pub fn restore_point(&self) -> Option<Rec> {
        self.ckpt.filter(|c| !c.quarantined).map(|c| c.rec)
    }

    /// What tells this node from any other that has or had its key: the number of its KV strip. The root, which never
    /// goes, has none.
    fn number(&self) -> u64 {
        self.kv.map_or(0, |r| r.seq)
    }

    /// Whether nothing needs this node: neither what hangs from it nor a GDP checkpoint nor a pin.
    fn leads_nowhere(&self) -> bool {
        self.is_leaf() && self.ckpt.is_none() && self.pins == 0
    }
}

/// A claim on a node, which is not evicted as long as there is one. Damage takes it all the same, and another node may
/// come in its place before the claim is given up: it is a claim on the one that was there.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Pin {
    pub key: Key,
    number: u64,
}

/// A record that left the index: what a `Del` names and what is punched afterwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Removed {
    pub kind: Kind,
    pub key: Key,
    pub loc: Loc,
}

impl Removed {
    /// What the manifest says about it.
    pub fn op(&self) -> Op {
        Op::Del { kind: self.kind, key: self.key, loc: self.loc }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InsertError {
    Exists,
    NoParent,
    NoNode,
    Position,
}

pub(crate) struct Index {
    root: Key,
    stride: u64,
    nodes: KeyMap<Node>,
    /// tick → node, for every node with a GDP checkpoint.
    lru: BTreeMap<u64, Key>,
    /// How many GDP checkpoints there are at each position that has any.
    positions: HashMap<u64, u32>,
    clock: u64,
    live_bytes: u64,
    strips: u64,
    checkpoints: u64,
    /// Fingerprints of the nodes that were removed.
    lost: LostPrefixes,
}

/// What tells a prefix from another among those that were lost: SHA-256 output again.
fn mark(key: &Key) -> u64 {
    u64::from_le_bytes(key.0[..8].try_into().expect("eight bytes"))
}

impl Index {
    pub fn new(root: Key, stride: u64) -> Index {
        let mut nodes = KeyMap::default();
        nodes.insert(root, Node::new(root, 0, None));
        let (lru, positions, lost) = (BTreeMap::new(), HashMap::new(), LostPrefixes::default());
        Index { root, stride, nodes, lru, positions, clock: 0, live_bytes: 0, strips: 0, checkpoints: 0, lost }
    }

    /// Whether there was a node `key` that went.
    pub fn lost(&self, key: &Key) -> Trace {
        self.lost.trace(mark(key))
    }

    /// A node went.
    fn gone(&mut self, key: &Key, position: u64) {
        self.lost.note(mark(key), Place::Ssd, position % self.stride != 0);
    }

    pub fn root(&self) -> Key {
        self.root
    }

    pub fn get(&self, key: &Key) -> Option<&Node> {
        self.nodes.get(key)
    }

    /// A node a lookup may use. Its GDP checkpoint is another question: [`Node::restore_point`].
    pub fn usable(&self, key: &Key) -> Option<&Node> {
        self.nodes.get(key).filter(|n| !n.quarantined)
    }

    /// Whether the record of `kind` under `key` is this very one.
    pub fn holds(&self, kind: Kind, key: &Key, rec: &Rec) -> bool {
        self.nodes.get(key).is_some_and(|n| match kind {
            Kind::Kv => n.kv == Some(*rec),
            Kind::Checkpoint => n.ckpt.is_some_and(|c| c.rec == *rec),
        })
    }

    pub fn strips(&self) -> u64 {
        self.strips
    }

    pub fn checkpoints(&self) -> u64 {
        self.checkpoints
    }

    /// Whether any prefix of exactly `position` tokens can be resumed.
    pub fn has_checkpoint_at(&self, position: u64) -> bool {
        self.positions.contains_key(&position)
    }

    /// Stored bytes of every live record.
    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    #[cfg(test)]
    pub fn clock(&self) -> u64 {
        self.clock
    }

    pub fn next_tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Makes room for this many more KV strips at once: a map that grows as it is filled moves all
    /// it holds each time it doubles.
    pub fn reserve(&mut self, strips: usize) {
        self.nodes.reserve(strips);
    }

    /// Every node but the root.
    pub fn nodes(&self) -> impl Iterator<Item = (&Key, &Node)> {
        self.nodes.iter().filter(|(k, _)| **k != self.root)
    }

    pub fn insert_kv(&mut self, key: Key, parent: Key, position: u64, rec: Rec) -> Result<(), InsertError> {
        if self.nodes.contains_key(&key) {
            return Err(InsertError::Exists);
        }
        let p = self.nodes.get_mut(&parent).ok_or(InsertError::NoParent)?;
        // An end is no parent: a strip starts on the grid.
        if position == 0 || p.position != strip_start(position, self.stride) {
            return Err(InsertError::Position);
        }
        if position % self.stride == 0 {
            // Nearly every node has one child, and a vector starts with room for four.
            if p.children.is_empty() {
                p.children.reserve_exact(1);
            }
            p.children.push(key);
        } else {
            let at = p.ends.partition_point(|e| e.0 > position);
            p.ends.insert(at, (position, key));
        }
        self.nodes.insert(key, Node::new(parent, position, Some(rec)));
        self.live_bytes += rec.loc.stored_bytes;
        self.strips += 1;
        Ok(())
    }

    pub fn set_ckpt(&mut self, key: Key, rec: Rec, tick: u64) -> Result<(), InsertError> {
        if key == self.root {
            return Err(InsertError::NoNode);
        }
        let n = self.nodes.get_mut(&key).ok_or(InsertError::NoNode)?;
        if n.ckpt.is_some() {
            return Err(InsertError::Exists);
        }
        // Ticks are unique: a replayed tick that is already taken moves to a fresh one.
        let tick = if tick == 0 || self.lru.contains_key(&tick) { self.clock + 1 } else { tick };
        n.ckpt = Some(Ckpt { rec, tick, quarantined: false });
        *self.positions.entry(n.position).or_default() += 1;
        self.lru.insert(tick, key);
        self.clock = self.clock.max(tick);
        self.live_bytes += rec.loc.stored_bytes;
        self.checkpoints += 1;
        Ok(())
    }

    /// Marks the GDP checkpoint of `key` as used at `tick`. Returns whether there is one.
    pub fn touch(&mut self, key: &Key, tick: u64) -> bool {
        let Some(c) = self.nodes.get_mut(key).and_then(|n| n.ckpt.as_mut()) else { return false };
        if tick > c.tick && !self.lru.contains_key(&tick) {
            self.lru.remove(&c.tick);
            c.tick = tick;
            self.lru.insert(tick, *key);
            self.clock = self.clock.max(tick);
        }
        true
    }

    /// Pins the node `key`, if there is one and nothing is wrong with it.
    pub fn pin(&mut self, key: &Key) -> Option<Pin> {
        let n = self.nodes.get_mut(key).filter(|n| !n.quarantined)?;
        n.pins += 1;
        Some(Pin { key: *key, number: n.number() })
    }

    /// Gives up a claim. Returns whether the node is now a leaf with no GDP checkpoint and no pin:
    /// one the writer has to prune.
    pub fn unpin(&mut self, pin: Pin) -> bool {
        match self.nodes.get_mut(&pin.key) {
            Some(n) if n.number() == pin.number => {
                debug_assert!(n.pins > 0, "a claim is given up once");
                n.pins = n.pins.saturating_sub(1);
                pin.key != self.root && n.leads_nowhere()
            }
            _ => false,
        }
    }

    /// Hides the record `rec` from every lookup, and with a KV strip what hangs from it. Returns whether this
    /// call did: another reader may have been faster, or another record may have come in its place since.
    pub fn quarantine(&mut self, kind: Kind, key: &Key, rec: &Rec) -> bool {
        let Some(n) = self.nodes.get_mut(key) else { return false };
        let hidden = match (kind, &mut n.ckpt) {
            (Kind::Kv, _) if n.kv == Some(*rec) => &mut n.quarantined,
            (Kind::Checkpoint, Some(c)) if c.rec == *rec => &mut c.quarantined,
            _ => return false,
        };
        !std::mem::replace(hidden, true)
    }

    /// The node whose GDP checkpoint was used least recently and that nothing pins.
    pub fn lru_victim(&self) -> Option<Key> {
        self.lru.values().find(|k| self.nodes.get(k).is_some_and(|n| n.pins == 0)).copied()
    }

    /// Removes `key`, then its ancestors, while each is a leaf with no GDP checkpoint and no pin.
    pub fn prune_from(&mut self, mut key: Key, out: &mut Vec<Removed>) {
        while key != self.root {
            if !self.nodes.get(&key).is_some_and(Node::leads_nowhere) {
                return;
            }
            let n = self.nodes.remove(&key).unwrap();
            let rec = n.kv.expect("every node but the root has a KV strip");
            out.push(Removed { kind: Kind::Kv, key, loc: rec.loc });
            self.live_bytes -= rec.loc.stored_bytes;
            self.strips -= 1;
            self.unlink(&n.parent, &key);
            self.gone(&key, n.position);
            key = n.parent;
        }
    }

    /// Takes a node that was removed off the list of the one it hung from.
    fn unlink(&mut self, parent: &Key, key: &Key) {
        if let Some(p) = self.nodes.get_mut(parent) {
            p.children.retain(|c| c != key);
            p.ends.retain(|e| e.1 != *key);
        }
    }

    fn take_ckpt(&mut self, key: &Key, out: &mut Vec<Removed>) -> bool {
        let Some((c, position)) = self.nodes.get_mut(key).and_then(|n| Some((n.ckpt.take()?, n.position))) else { return false };
        self.lru.remove(&c.tick);
        if let Entry::Occupied(mut here) = self.positions.entry(position) {
            *here.get_mut() -= 1;
            if *here.get() == 0 {
                here.remove();
            }
        }
        self.live_bytes -= c.rec.loc.stored_bytes;
        self.checkpoints -= 1;
        out.push(Removed { kind: Kind::Checkpoint, key: *key, loc: c.rec.loc });
        true
    }

    /// Removes the GDP checkpoint of `key`, and with it every KV strip that no remaining GDP
    /// checkpoint (or pin) lies at or below.
    pub fn remove_ckpt(&mut self, key: &Key, out: &mut Vec<Removed>) -> bool {
        if !self.take_ckpt(key, out) {
            return false;
        }
        self.prune_from(*key, out);
        true
    }

    /// Removes `key` and everything below it, whatever pins it, then whatever above it that no
    /// longer leads to a GDP checkpoint.
    pub fn remove_subtree(&mut self, key: &Key, out: &mut Vec<Removed>) -> bool {
        let Some(parent) = self.cut(key, out) else { return false };
        self.prune_from(parent, out);
        true
    }

    /// Removes `key` and everything below it, and nothing above it. Returns the node it hung from.
    fn cut(&mut self, key: &Key, out: &mut Vec<Removed>) -> Option<Key> {
        if *key == self.root {
            return None;
        }
        let parent = self.nodes.get(key)?.parent;
        let mut stack = vec![*key];
        while let Some(k) = stack.pop() {
            self.take_ckpt(&k, out);
            let Some(n) = self.nodes.remove(&k) else { continue };
            self.gone(&k, n.position);
            if let Some(rec) = n.kv {
                out.push(Removed { kind: Kind::Kv, key: k, loc: rec.loc });
                self.live_bytes -= rec.loc.stored_bytes;
                self.strips -= 1;
            }
            stack.extend(n.children);
            stack.extend(n.ends.into_iter().map(|e| e.1));
        }
        self.unlink(&parent, key);
        Some(parent)
    }

    /// Removes the record a replayed `Del` names, if the index still holds exactly that record.
    ///
    /// A KV strip takes what hangs below it, but nothing above it. The writer left the nodes above
    /// alone if an open transaction pinned one of them, and a later frame then hangs records from
    /// it; the replay cannot know. Every strip the writer did prune has a `Del` of its own, and
    /// [`Index::prune_unanchored`] removes what leads nowhere once every frame is replayed.
    pub fn remove_exact(&mut self, kind: Kind, key: &Key, loc: &Loc, out: &mut Vec<Removed>) -> bool {
        self.remove_if(kind, key, |rec| rec.loc == *loc, out)
    }

    /// Removes the record that is in the way of a replayed `Put` with the number `seq`, if it is an older one.
    ///
    /// The writer names nothing twice: it has deleted the older one before, and the `Del` was in a part of the
    /// manifest that is lost. What hung below a KV strip had to go with it.
    pub fn supersede(&mut self, kind: Kind, key: &Key, seq: u64, out: &mut Vec<Removed>) -> bool {
        self.remove_if(kind, key, |rec| rec.seq < seq, out)
    }

    /// Removes a record if it is `the_one`, a KV strip with all that hangs below it, and nothing above it.
    fn remove_if(&mut self, kind: Kind, key: &Key, the_one: impl Fn(Rec) -> bool, out: &mut Vec<Removed>) -> bool {
        let Some(n) = self.nodes.get(key) else { return false };
        match kind {
            Kind::Checkpoint => n.ckpt.is_some_and(|c| the_one(c.rec)) && self.take_ckpt(key, out),
            Kind::Kv => n.kv.is_some_and(the_one) && self.cut(key, out).is_some(),
        }
    }

    /// Restores checkpoint-termination after a replay: removes every leaf without a GDP checkpoint.
    pub fn prune_unanchored(&mut self, out: &mut Vec<Removed>) {
        let leaves: Vec<Key> = self.nodes.iter().filter(|(k, n)| **k != self.root && n.is_leaf() && n.ckpt.is_none()).map(|(k, _)| *k).collect();
        for k in leaves {
            self.prune_from(k, out);
        }
    }

    /// Both tree invariants and every counter, from scratch (tests, and a debug check after a replay).
    pub fn check(&self) -> Result<(), String> {
        self.check_but(&[])
    }

    /// As [`Index::check`], but the nodes `waiting` may lead nowhere: the writer knows, and has still to prune them.
    pub fn check_but(&self, waiting: &[Key]) -> Result<(), String> {
        let (mut bytes, mut strips, mut ckpts) = (0u64, 0u64, 0u64);
        let mut positions: HashMap<u64, u32> = HashMap::new();
        for (k, n) in &self.nodes {
            if *k == self.root {
                if n.kv.is_some() || n.ckpt.is_some() || n.position != 0 {
                    return Err("the root holds a record".into());
                }
            } else {
                let p = self.nodes.get(&n.parent).ok_or_else(|| format!("{k:?} has no parent: not prefix-closed"))?;
                if n.position == 0 || p.position != strip_start(n.position, self.stride) {
                    return Err(format!("{k:?} at {} hangs below a node at {}", n.position, p.position));
                }
                let listed = if n.position % self.stride == 0 {
                    p.children.iter().filter(|c| *c == k).count()
                } else {
                    p.ends.iter().filter(|e| **e == (n.position, *k)).count()
                };
                if listed != 1 {
                    return Err(format!("{k:?} is not listed once by its parent"));
                }
                let rec = n.kv.ok_or_else(|| format!("{k:?} has no KV strip"))?;
                bytes += rec.loc.stored_bytes;
                strips += 1;
                if n.leads_nowhere() && !waiting.contains(k) {
                    return Err(format!("leaf {k:?} at {} has no GDP checkpoint: not checkpoint-terminated", n.position));
                }
            }
            for c in n.children.iter().chain(n.ends.iter().map(|e| &e.1)) {
                if self.nodes.get(c).map(|x| x.parent) != Some(*k) {
                    return Err(format!("{k:?} lists a child that is not its child"));
                }
            }
            if !n.ends.is_sorted_by_key(|e| std::cmp::Reverse(e.0)) {
                return Err(format!("the ends below {k:?} are not in order"));
            }
            if let Some(c) = n.ckpt {
                bytes += c.rec.loc.stored_bytes;
                ckpts += 1;
                *positions.entry(n.position).or_default() += 1;
                if self.lru.get(&c.tick) != Some(k) {
                    return Err(format!("{k:?} is missing from the LRU order at tick {}", c.tick));
                }
            }
        }
        if positions != self.positions {
            return Err("the positions of the GDP checkpoints drifted".into());
        }
        if (bytes, strips, ckpts) != (self.live_bytes, self.strips, self.checkpoints) || self.lru.len() as u64 != ckpts {
            return Err(format!(
                "counters drifted: {} B / {} strips / {} checkpoints / {} LRU entries, counted {bytes} / {strips} / {ckpts}",
                self.live_bytes,
                self.strips,
                self.checkpoints,
                self.lru.len()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> Key {
        let mut k = [n; 32];
        k[0] = n.wrapping_mul(37);
        Key(k)
    }

    fn rec(seq: u64, bytes: u64) -> Rec {
        Rec { loc: Loc { segment: 1, offset: seq * 4096, stored_bytes: bytes }, seq }
    }

    /// root ─ 1 ─ 2 ─ 3*          (* = GDP checkpoint)
    ///             └─ 4 ─ 5*
    fn tree() -> Index {
        let mut ix = Index::new(key(0), 64);
        ix.insert_kv(key(1), key(0), 64, rec(1, 10)).unwrap();
        ix.insert_kv(key(2), key(1), 128, rec(2, 10)).unwrap();
        ix.insert_kv(key(3), key(2), 192, rec(3, 10)).unwrap();
        ix.insert_kv(key(4), key(2), 192, rec(4, 10)).unwrap();
        ix.insert_kv(key(5), key(4), 256, rec(5, 10)).unwrap();
        let t = ix.next_tick();
        ix.set_ckpt(key(3), rec(6, 100), t).unwrap();
        let t = ix.next_tick();
        ix.set_ckpt(key(5), rec(7, 100), t).unwrap();
        ix.check().unwrap();
        ix
    }

    #[test]
    fn inserts_keep_the_tree_prefix_closed_and_counted() {
        let mut ix = tree();
        assert_eq!((ix.strips(), ix.checkpoints(), ix.live_bytes()), (5, 2, 250));
        assert_eq!(ix.insert_kv(key(9), key(8), 64, rec(9, 10)), Err(InsertError::NoParent));
        assert_eq!(ix.insert_kv(key(1), key(0), 64, rec(9, 10)), Err(InsertError::Exists));
        assert_eq!(ix.insert_kv(key(9), key(1), 64, rec(9, 10)), Err(InsertError::Position));
        assert_eq!(ix.set_ckpt(key(9), rec(9, 10), 50), Err(InsertError::NoNode));
        assert_eq!(ix.set_ckpt(key(3), rec(9, 10), 50), Err(InsertError::Exists));
        assert_eq!(ix.set_ckpt(key(0), rec(9, 10), 50), Err(InsertError::NoNode), "the root holds nothing");
        ix.check().unwrap();
    }

    #[test]
    fn an_end_hangs_from_the_grid_position_before_it_and_nothing_hangs_from_an_end() {
        let mut ix = tree();
        // Below node 2, at 128: ends at 130, 191 and, of another prompt, 130 again. Below the root: 7.
        for (k, parent, at) in [(10, 2, 130), (11, 2, 191), (12, 2, 130), (13, 0, 7)] {
            ix.insert_kv(key(k), key(parent), at, rec(k as u64, 10)).unwrap();
            let tick = ix.next_tick();
            ix.set_ckpt(key(k), rec(20 + k as u64, 100), tick).unwrap();
        }
        ix.check().unwrap();
        let ends: Vec<u64> = ix.get(&key(2)).unwrap().ends.iter().map(|e| e.0).collect();
        assert_eq!(ends, [191, 130, 130], "the deepest first");
        assert_eq!((ix.strips(), ix.checkpoints()), (9, 6));

        // One position too far, on the wrong side of the grid position, below another end, nowhere.
        assert_eq!(ix.insert_kv(key(14), key(1), 129, rec(9, 10)), Err(InsertError::Position));
        assert_eq!(ix.insert_kv(key(14), key(2), 127, rec(9, 10)), Err(InsertError::Position));
        assert_eq!(ix.insert_kv(key(14), key(10), 131, rec(9, 10)), Err(InsertError::Position));
        assert_eq!(ix.insert_kv(key(14), key(11), 192, rec(9, 10)), Err(InsertError::Position));
        assert_eq!(ix.insert_kv(key(14), key(0), 0, rec(9, 10)), Err(InsertError::Position));
        ix.check().unwrap();

        // An end goes with its GDP checkpoint. The path stays for what else hangs from it.
        let mut out = vec![];
        assert!(ix.remove_ckpt(&key(10), &mut out));
        assert_eq!(out.iter().map(|r| (r.kind, r.key)).collect::<Vec<_>>(), [(Kind::Checkpoint, key(10)), (Kind::Kv, key(10))]);
        assert_eq!(ix.get(&key(2)).unwrap().ends.len(), 2);
        ix.check().unwrap();
        // The two conversations below node 2 end. What is left leads to the two ends, and then to one.
        for k in [3, 5, 11] {
            assert!(ix.remove_ckpt(&key(k), &mut out));
            ix.check().unwrap();
        }
        assert!(ix.get(&key(2)).is_some_and(|n| n.children.is_empty()) && ix.get(&key(12)).is_some());
        // The last end takes the path with it; the one below the root needs none.
        assert!(ix.remove_ckpt(&key(12), &mut out));
        assert_eq!((ix.strips(), ix.checkpoints()), (1, 1));
        ix.check().unwrap();
        assert!(ix.remove_ckpt(&key(13), &mut out));
        assert_eq!((ix.strips(), ix.checkpoints(), ix.live_bytes()), (0, 0, 0));
        ix.check().unwrap();
    }

    #[test]
    fn a_subtree_goes_with_the_ends_below_it() {
        let mut ix = tree();
        for (k, parent, at) in [(10, 2, 130), (11, 5, 300)] {
            ix.insert_kv(key(k), key(parent), at, rec(k as u64, 10)).unwrap();
            let tick = ix.next_tick();
            ix.set_ckpt(key(k), rec(20 + k as u64, 100), tick).unwrap();
        }
        let mut out = vec![];
        assert!(ix.remove_subtree(&key(4), &mut out));
        assert!(ix.get(&key(11)).is_none() && ix.get(&key(10)).is_some());
        ix.check().unwrap();
        // Without its checkpoint, an end is as good as absent after a replay.
        let loc = ix.get(&key(10)).unwrap().ckpt.unwrap().rec.loc;
        assert!(ix.remove_exact(Kind::Checkpoint, &key(10), &loc, &mut out));
        assert!(ix.check().is_err());
        ix.prune_unanchored(&mut out);
        assert!(ix.get(&key(10)).is_none() && ix.get(&key(3)).is_some());
        ix.check().unwrap();
    }

    #[test]
    fn evicting_a_checkpoint_takes_only_the_strips_nothing_else_needs() {
        let mut ix = tree();
        assert_eq!(ix.lru_victim(), Some(key(3)), "the least recently used");
        let mut out = vec![];
        assert!(ix.remove_ckpt(&key(3), &mut out));
        // Node 3 goes with its checkpoint; 2 and 1 stay because the checkpoint at 5 needs them.
        let gone: Vec<(Kind, Key)> = out.iter().map(|r| (r.kind, r.key)).collect();
        assert_eq!(gone, vec![(Kind::Checkpoint, key(3)), (Kind::Kv, key(3))]);
        assert!(ix.get(&key(2)).is_some() && ix.get(&key(1)).is_some());
        ix.check().unwrap();
        // The last checkpoint takes the whole path with it, leaf first.
        out.clear();
        assert!(ix.remove_ckpt(&key(5), &mut out));
        let gone: Vec<Key> = out.iter().filter(|r| r.kind == Kind::Kv).map(|r| r.key).collect();
        assert_eq!(gone, vec![key(5), key(4), key(2), key(1)]);
        assert_eq!((ix.strips(), ix.checkpoints(), ix.live_bytes()), (0, 0, 0));
        assert_eq!(ix.lru_victim(), None);
        ix.check().unwrap();
        assert!(!ix.remove_ckpt(&key(5), &mut out), "nothing left to remove");
    }

    #[test]
    fn an_inner_checkpoint_is_evicted_without_touching_what_hangs_below() {
        let mut ix = tree();
        let t = ix.next_tick();
        ix.set_ckpt(key(2), rec(8, 100), t).unwrap();
        let mut out = vec![];
        assert!(ix.remove_ckpt(&key(2), &mut out));
        assert_eq!(out.len(), 1, "only the checkpoint record: node 2 still leads to 3 and 5");
        ix.check().unwrap();
    }

    #[test]
    fn touching_moves_a_checkpoint_to_the_young_end_and_pins_protect() {
        let mut ix = tree();
        let t = ix.next_tick();
        assert!(ix.touch(&key(3), t));
        assert_eq!(ix.lru_victim(), Some(key(5)));
        assert!(!ix.touch(&key(4), t + 1), "no checkpoint there");
        let five = ix.pin(&key(5)).unwrap();
        assert_eq!(ix.lru_victim(), Some(key(3)), "a pinned checkpoint is not a victim");
        let three = ix.pin(&key(3)).unwrap();
        assert_eq!(ix.lru_victim(), None);
        assert!(!ix.unpin(five), "it still has its checkpoint");
        assert_eq!(ix.lru_victim(), Some(key(5)));
        ix.unpin(three);
        ix.check().unwrap();
    }

    #[test]
    fn a_pinned_node_without_a_checkpoint_survives_until_it_is_unpinned() {
        let mut ix = tree();
        let pin = ix.pin(&key(3)).unwrap();
        let mut out = vec![];
        // Its checkpoint cannot be chosen, but a forced removal of the checkpoint record leaves the node.
        assert!(ix.take_ckpt(&key(3), &mut out));
        ix.prune_from(key(3), &mut out);
        assert!(ix.get(&key(3)).is_some(), "pinned: a transaction is about to hang records below it");
        ix.check().unwrap();
        assert!(ix.unpin(pin), "nothing leads through it any more");
        ix.prune_from(key(3), &mut out);
        assert!(ix.get(&key(3)).is_none());
        ix.check().unwrap();
    }

    /// Damage takes a node whoever holds it, and another one can come in its place while they do.
    #[test]
    fn a_claim_is_on_the_node_that_was_there_and_not_on_its_name() {
        let mut ix = tree();
        let before = ix.pin(&key(5)).unwrap();
        ix.remove_subtree(&key(4), &mut vec![]);
        ix.insert_kv(key(4), key(2), 192, rec(20, 10)).unwrap();
        ix.insert_kv(key(5), key(4), 256, rec(21, 10)).unwrap();
        let tick = ix.next_tick();
        ix.set_ckpt(key(5), rec(22, 100), tick).unwrap();
        let after = ix.pin(&key(5)).unwrap();
        assert_ne!(before, after);
        assert!(!ix.unpin(before));
        assert_eq!(ix.get(&key(5)).unwrap().pins, 1, "it was another one's");
        ix.unpin(after);
        assert_eq!(ix.get(&key(5)).unwrap().pins, 0);
        // The root has no record to be known by, and never goes.
        let root = ix.pin(&key(0)).unwrap();
        assert!(!ix.unpin(root));
        ix.check().unwrap();
    }

    /// Two records under one name: the manifest has lost the deletion of the first.
    #[test]
    fn a_later_record_takes_the_place_of_an_older_one_and_of_what_hung_from_it() {
        let mut ix = tree();
        let mut out = vec![];
        // Neither the same record again nor one from before is in anybody's way.
        for seq in [1, 4] {
            assert!(!ix.supersede(Kind::Kv, &key(4), seq, &mut out));
        }
        assert!(!ix.supersede(Kind::Checkpoint, &key(4), 99, &mut out), "it has none");
        assert!(!ix.supersede(Kind::Kv, &key(9), 99, &mut out) && !ix.supersede(Kind::Kv, &key(0), 99, &mut out));
        assert!(out.is_empty());
        assert!(ix.supersede(Kind::Kv, &key(4), 5, &mut out));
        assert_eq!(out.iter().map(|r| (r.kind, r.key)).collect::<Vec<_>>(), [(Kind::Kv, key(4)), (Kind::Checkpoint, key(5)), (Kind::Kv, key(5))]);
        assert!([1, 2, 3].iter().all(|k| ix.get(&key(*k)).is_some()), "what leads there stays, and its neighbour does");
        ix.check().unwrap();
        ix.insert_kv(key(4), key(2), 192, rec(20, 10)).unwrap();
        // A GDP checkpoint goes alone.
        out.clear();
        assert!(ix.supersede(Kind::Checkpoint, &key(3), 99, &mut out));
        assert_eq!((out.len(), ix.get(&key(3)).is_some_and(|n| n.ckpt.is_none())), (1, true));
    }

    #[test]
    fn removing_a_subtree_removes_everything_below_and_what_led_only_there() {
        let mut ix = tree();
        let mut out = vec![];
        assert!(ix.remove_subtree(&key(4), &mut out));
        let mut gone: Vec<(Kind, Key)> = out.iter().map(|r| (r.kind, r.key)).collect();
        gone.sort();
        assert_eq!(gone, vec![(Kind::Kv, key(4)), (Kind::Kv, key(5)), (Kind::Checkpoint, key(5))]);
        ix.check().unwrap();
        assert!(ix.get(&key(3)).is_some());
        // Removing the first strip removes the whole tree.
        out.clear();
        assert!(ix.remove_subtree(&key(1), &mut out));
        assert_eq!((ix.strips(), ix.checkpoints(), ix.live_bytes()), (0, 0, 0));
        assert!(!ix.remove_subtree(&key(0), &mut out), "the root stays");
        ix.check().unwrap();
    }

    #[test]
    fn a_replayed_del_removes_only_the_record_it_names() {
        let mut ix = tree();
        let mut out = vec![];
        let wrong = Loc { segment: 9, offset: 0, stored_bytes: 100 };
        assert!(!ix.remove_exact(Kind::Checkpoint, &key(3), &wrong, &mut out));
        let right = ix.get(&key(3)).unwrap().ckpt.unwrap().rec.loc;
        assert!(ix.remove_exact(Kind::Checkpoint, &key(3), &right, &mut out));
        assert!(!ix.remove_exact(Kind::Checkpoint, &key(3), &right, &mut out), "idempotent");
        // The replay removes the checkpoint record only; the frame's own KV Dels follow.
        assert!(ix.get(&key(3)).is_some());
        let kv = ix.get(&key(3)).unwrap().kv.unwrap().loc;
        assert!(ix.remove_exact(Kind::Kv, &key(3), &kv, &mut out));
        ix.check().unwrap();
    }

    #[test]
    fn a_replayed_del_leaves_what_is_above_it_for_the_puts_that_follow() {
        // The writer evicted both GDP checkpoints while a transaction held node 2, and then hung
        // node 6 from it.
        let mut ix = tree();
        let mut out = vec![];
        let ckpt = |ix: &Index, k: u8| ix.get(&key(k)).unwrap().ckpt.unwrap().rec.loc;
        let kv = |ix: &Index, k: u8| ix.get(&key(k)).unwrap().kv.unwrap().loc;
        for k in [3, 5] {
            let loc = ckpt(&ix, k);
            assert!(ix.remove_exact(Kind::Checkpoint, &key(k), &loc, &mut out));
        }
        for k in [3, 5, 4] {
            let loc = kv(&ix, k);
            assert!(ix.remove_exact(Kind::Kv, &key(k), &loc, &mut out));
        }
        assert!(ix.get(&key(2)).is_some() && ix.get(&key(1)).is_some(), "the replay does not know what was held");
        ix.insert_kv(key(6), key(2), 192, rec(8, 10)).unwrap();
        ix.set_ckpt(key(6), rec(9, 100), 9).unwrap();
        ix.check().unwrap();
        // Frames may name a parent before its children: whatever hangs below it goes with it.
        let loc = kv(&ix, 2);
        assert!(ix.remove_exact(Kind::Kv, &key(2), &loc, &mut out));
        assert!(ix.get(&key(6)).is_none() && ix.get(&key(1)).is_some());
        // What leads nowhere once every frame is replayed goes then.
        ix.prune_unanchored(&mut out);
        assert_eq!((ix.strips(), ix.checkpoints(), ix.live_bytes()), (0, 0, 0));
        ix.check().unwrap();
    }

    #[test]
    fn pruning_restores_checkpoint_termination() {
        let mut ix = Index::new(key(0), 64);
        ix.insert_kv(key(1), key(0), 64, rec(1, 10)).unwrap();
        ix.insert_kv(key(2), key(1), 128, rec(2, 10)).unwrap();
        ix.insert_kv(key(3), key(2), 192, rec(3, 10)).unwrap();
        ix.insert_kv(key(4), key(1), 128, rec(4, 10)).unwrap();
        ix.set_ckpt(key(2), rec(5, 100), 1).unwrap();
        assert!(ix.check().is_err(), "3 and 4 lead to no checkpoint");
        let mut out = vec![];
        ix.prune_unanchored(&mut out);
        let mut gone: Vec<Key> = out.iter().map(|r| r.key).collect();
        gone.sort();
        assert_eq!(gone, vec![key(3), key(4)]);
        ix.check().unwrap();
    }

    #[test]
    fn replayed_ticks_stay_unique() {
        let mut ix = tree();
        ix.insert_kv(key(6), key(1), 128, rec(9, 10)).unwrap();
        // The same tick as an existing checkpoint, and no tick at all: both get fresh ones.
        ix.set_ckpt(key(6), rec(10, 100), 1).unwrap();
        ix.set_ckpt(key(4), rec(11, 100), 0).unwrap();
        ix.check().unwrap();
        assert!(ix.clock() >= 4);
    }

    #[test]
    fn a_quarantined_strip_is_invisible_to_lookups_but_still_there() {
        let mut ix = tree();
        assert!(ix.quarantine(Kind::Kv, &key(4), &rec(4, 10)));
        assert!(!ix.quarantine(Kind::Kv, &key(4), &rec(4, 10)), "once is enough");
        assert!(ix.usable(&key(4)).is_none());
        assert!(ix.get(&key(4)).is_some());
        assert!(ix.pin(&key(4)).is_none());
        assert!(ix.usable(&key(5)).is_some(), "the walk never gets here, but the flag is per node");
        // Its neighbour below the same node is as good as ever.
        assert!(ix.usable(&key(3)).is_some_and(|n| n.restore_point() == Some(rec(6, 100))));
    }

    #[test]
    fn a_quarantined_checkpoint_does_not_stand_in_the_way_of_what_hangs_below() {
        let mut ix = tree();
        let tick = ix.next_tick();
        ix.set_ckpt(key(4), rec(8, 100), tick).unwrap();
        assert_eq!(ix.usable(&key(4)).unwrap().restore_point(), Some(rec(8, 100)));
        assert!(ix.quarantine(Kind::Checkpoint, &key(4), &rec(8, 100)));
        assert!(!ix.quarantine(Kind::Checkpoint, &key(4), &rec(8, 100)), "once is enough");
        let node = ix.usable(&key(4)).expect("a lookup gets past it");
        assert!(node.ckpt.is_some() && node.restore_point().is_none());
        let pin = ix.pin(&key(4)).expect("a transaction can still hang something from it");
        ix.unpin(pin);
        ix.check().unwrap();
        // The quarantine goes with the record: the next one is another.
        let mut out = vec![];
        assert!(ix.remove_ckpt(&key(4), &mut out));
        ix.set_ckpt(key(4), rec(9, 100), tick + 1).unwrap();
        assert_eq!(ix.usable(&key(4)).unwrap().restore_point(), Some(rec(9, 100)));
        ix.check().unwrap();
    }

    #[test]
    fn only_the_very_record_that_was_read_is_quarantined() {
        let mut ix = tree();
        // The same place and another number, the same number in another place, another kind, another node.
        let elsewhere = Rec { loc: Loc { segment: 2, ..rec(4, 10).loc }, seq: 4 };
        for (kind, k, rec) in
            [(Kind::Kv, 4, Rec { seq: 9, ..rec(4, 10) }), (Kind::Kv, 4, elsewhere), (Kind::Checkpoint, 4, rec(4, 10)), (Kind::Kv, 9, rec(4, 10))]
        {
            assert!(!ix.quarantine(kind, &key(k), &rec), "{kind:?} {rec:?} under {k}");
        }
        assert!(!ix.quarantine(Kind::Kv, &key(0), &rec(4, 10)), "the root holds nothing");
        assert!(!ix.quarantine(Kind::Checkpoint, &key(3), &rec(7, 100)));
        assert!([3, 4, 5].iter().all(|k| ix.usable(&key(*k)).is_some()));
        assert!([3, 5].iter().all(|k| ix.get(&key(*k)).unwrap().restore_point().is_some()));
    }
}

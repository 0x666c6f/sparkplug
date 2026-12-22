//! The index: the radix tree of prefix nodes in RAM, its LRU order, and its two invariants.
//!
//! *Prefix-closed*: a node exists only if its parent does. *Checkpoint-terminated*: every leaf
//! holds a GDP checkpoint (or is pinned by a transaction about to hang one below it), so every
//! node has a restore point at or below it. Every operation here keeps both; the manifest is the
//! durable form of this structure and replays into it.
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use crate::format::{Kind, Loc};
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
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub parent: Key,
    pub position: u64,
    /// The KV strip of `[position − stride, position)`; `None` only at the root.
    pub kv: Option<Rec>,
    pub ckpt: Option<Ckpt>,
    pub children: Vec<Key>,
    /// Restores and transactions that need this node to stay.
    pub pins: u32,
    /// A read of this node failed verification: no lookup returns it, the writer deletes it.
    pub quarantined: bool,
}

/// A record that left the index: what a `Del` names and what is punched afterwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Removed {
    pub kind: Kind,
    pub key: Key,
    pub loc: Loc,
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
    clock: u64,
    live_bytes: u64,
    strips: u64,
    checkpoints: u64,
}

impl Index {
    pub fn new(root: Key, stride: u64) -> Index {
        let mut nodes = KeyMap::default();
        nodes.insert(root, Node { parent: root, position: 0, kv: None, ckpt: None, children: vec![], pins: 0, quarantined: false });
        Index { root, stride, nodes, lru: BTreeMap::new(), clock: 0, live_bytes: 0, strips: 0, checkpoints: 0 }
    }

    pub fn root(&self) -> Key {
        self.root
    }

    pub fn get(&self, key: &Key) -> Option<&Node> {
        self.nodes.get(key)
    }

    /// A node a lookup may use.
    pub fn usable(&self, key: &Key) -> Option<&Node> {
        self.nodes.get(key).filter(|n| !n.quarantined)
    }

    pub fn strips(&self) -> u64 {
        self.strips
    }

    pub fn checkpoints(&self) -> u64 {
        self.checkpoints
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

    /// Every node but the root.
    pub fn nodes(&self) -> impl Iterator<Item = (&Key, &Node)> {
        self.nodes.iter().filter(|(k, _)| **k != self.root)
    }

    pub fn insert_kv(&mut self, key: Key, parent: Key, position: u64, rec: Rec) -> Result<(), InsertError> {
        if self.nodes.contains_key(&key) {
            return Err(InsertError::Exists);
        }
        let p = self.nodes.get_mut(&parent).ok_or(InsertError::NoParent)?;
        if p.position + self.stride != position {
            return Err(InsertError::Position);
        }
        p.children.push(key);
        self.nodes.insert(key, Node { parent, position, kv: Some(rec), ckpt: None, children: vec![], pins: 0, quarantined: false });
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
        n.ckpt = Some(Ckpt { rec, tick });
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

    pub fn pin(&mut self, key: &Key) -> bool {
        match self.nodes.get_mut(key) {
            Some(n) if !n.quarantined => {
                n.pins += 1;
                true
            }
            _ => false,
        }
    }

    /// Releases one pin. Returns whether the node is now a leaf with no GDP checkpoint and no pin:
    /// one the writer has to prune.
    pub fn unpin(&mut self, key: &Key) -> bool {
        let root = self.root;
        match self.nodes.get_mut(key) {
            Some(n) => {
                n.pins = n.pins.saturating_sub(1);
                *key != root && n.pins == 0 && n.children.is_empty() && n.ckpt.is_none()
            }
            None => false,
        }
    }

    pub fn quarantine(&mut self, key: &Key) {
        if let Some(n) = self.nodes.get_mut(key) {
            n.quarantined = true;
        }
    }

    /// The node's bad record is gone and the node survived it: lookups may use it again.
    pub fn release_quarantine(&mut self, key: &Key) {
        if let Some(n) = self.nodes.get_mut(key) {
            n.quarantined = false;
        }
    }

    /// The node whose GDP checkpoint was used least recently and that nothing pins.
    pub fn lru_victim(&self) -> Option<Key> {
        self.lru.values().find(|k| self.nodes.get(k).is_some_and(|n| n.pins == 0)).copied()
    }

    /// Removes `key`, then its ancestors, while each is a leaf with no GDP checkpoint and no pin.
    pub fn prune_from(&mut self, mut key: Key, out: &mut Vec<Removed>) {
        while key != self.root {
            match self.nodes.get(&key) {
                Some(n) if n.children.is_empty() && n.ckpt.is_none() && n.pins == 0 => {}
                _ => return,
            }
            let n = self.nodes.remove(&key).unwrap();
            let rec = n.kv.expect("every node but the root has a KV strip");
            out.push(Removed { kind: Kind::Kv, key, loc: rec.loc });
            self.live_bytes -= rec.loc.stored_bytes;
            self.strips -= 1;
            if let Some(p) = self.nodes.get_mut(&n.parent) {
                p.children.retain(|c| *c != key);
            }
            key = n.parent;
        }
    }

    fn take_ckpt(&mut self, key: &Key, out: &mut Vec<Removed>) -> bool {
        let Some(c) = self.nodes.get_mut(key).and_then(|n| n.ckpt.take()) else { return false };
        self.lru.remove(&c.tick);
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
        let Some(parent) = self.cut_subtree(key, out) else { return false };
        self.prune_from(parent, out);
        true
    }

    /// Removes `key` and everything below it, whatever pins it, and nothing above it. Returns the
    /// parent it hung from, or `None` if there was nothing to remove.
    fn cut_subtree(&mut self, key: &Key, out: &mut Vec<Removed>) -> Option<Key> {
        if *key == self.root || !self.nodes.contains_key(key) {
            return None;
        }
        let parent = self.nodes[key].parent;
        let mut stack = vec![*key];
        while let Some(k) = stack.pop() {
            self.take_ckpt(&k, out);
            let Some(n) = self.nodes.remove(&k) else { continue };
            if let Some(rec) = n.kv {
                out.push(Removed { kind: Kind::Kv, key: k, loc: rec.loc });
                self.live_bytes -= rec.loc.stored_bytes;
                self.strips -= 1;
            }
            stack.extend(n.children);
        }
        if let Some(p) = self.nodes.get_mut(&parent) {
            p.children.retain(|c| c != key);
        }
        Some(parent)
    }

    /// Removes the record a replayed `Del` names, if the index still holds exactly that record.
    ///
    /// Its ancestors stay, even one that leads to no GDP checkpoint now: a transaction may have
    /// held that node when this was recorded, and hung its own records there in a later frame.
    /// Every strip that did go with it has a `Del` of its own, and [`Index::prune_unanchored`]
    /// clears what still leads nowhere once every frame has been replayed.
    pub fn remove_exact(&mut self, kind: Kind, key: &Key, loc: &Loc, out: &mut Vec<Removed>) -> bool {
        let Some(n) = self.nodes.get(key) else { return false };
        match kind {
            Kind::Checkpoint if n.ckpt.is_some_and(|c| c.rec.loc == *loc) => self.take_ckpt(key, out),
            Kind::Kv if n.kv.is_some_and(|r| r.loc == *loc) => self.cut_subtree(key, out).is_some(),
            _ => false,
        }
    }

    /// Restores checkpoint-termination after a replay: removes every leaf without a GDP checkpoint.
    pub fn prune_unanchored(&mut self, out: &mut Vec<Removed>) {
        let leaves: Vec<Key> = self.nodes.iter().filter(|(k, n)| **k != self.root && n.children.is_empty() && n.ckpt.is_none()).map(|(k, _)| *k).collect();
        for k in leaves {
            self.prune_from(k, out);
        }
    }

    /// Both tree invariants and every counter, from scratch (tests, and a debug check after a replay).
    pub fn check(&self) -> Result<(), String> {
        let (mut bytes, mut strips, mut ckpts) = (0u64, 0u64, 0u64);
        for (k, n) in &self.nodes {
            if *k == self.root {
                if n.kv.is_some() || n.ckpt.is_some() || n.position != 0 {
                    return Err("the root holds a record".into());
                }
            } else {
                let p = self.nodes.get(&n.parent).ok_or_else(|| format!("{k:?} has no parent: not prefix-closed"))?;
                if p.position + self.stride != n.position {
                    return Err(format!("{k:?} at {} hangs below a node at {}", n.position, p.position));
                }
                if p.children.iter().filter(|c| *c == k).count() != 1 {
                    return Err(format!("{k:?} is not listed once by its parent"));
                }
                let rec = n.kv.ok_or_else(|| format!("{k:?} has no KV strip"))?;
                bytes += rec.loc.stored_bytes;
                strips += 1;
                if n.children.is_empty() && n.ckpt.is_none() && n.pins == 0 {
                    return Err(format!("leaf {k:?} at {} has no GDP checkpoint: not checkpoint-terminated", n.position));
                }
            }
            for c in &n.children {
                if self.nodes.get(c).map(|x| x.parent) != Some(*k) {
                    return Err(format!("{k:?} lists a child that is not its child"));
                }
            }
            if let Some(c) = n.ckpt {
                bytes += c.rec.loc.stored_bytes;
                ckpts += 1;
                if self.lru.get(&c.tick) != Some(k) {
                    return Err(format!("{k:?} is missing from the LRU order at tick {}", c.tick));
                }
            }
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
        assert!(ix.pin(&key(5)));
        assert_eq!(ix.lru_victim(), Some(key(3)), "a pinned checkpoint is not a victim");
        assert!(ix.pin(&key(3)));
        assert_eq!(ix.lru_victim(), None);
        ix.unpin(&key(5));
        assert_eq!(ix.lru_victim(), Some(key(5)));
        ix.check().unwrap();
    }

    #[test]
    fn a_pinned_node_without_a_checkpoint_survives_until_it_is_unpinned() {
        let mut ix = tree();
        assert!(ix.pin(&key(3)));
        let mut out = vec![];
        // Its checkpoint cannot be chosen, but a forced removal of the checkpoint record leaves the node.
        assert!(ix.take_ckpt(&key(3), &mut out));
        ix.prune_from(key(3), &mut out);
        assert!(ix.get(&key(3)).is_some(), "pinned: a transaction is about to hang records below it");
        ix.check().unwrap();
        ix.unpin(&key(3));
        ix.prune_from(key(3), &mut out);
        assert!(ix.get(&key(3)).is_none());
        ix.check().unwrap();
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

    /// What the manifest records when a transaction holds node 2 while everything below it is
    /// evicted, and then hangs its own records there. The live index kept 2 (and 1) because of the
    /// pin; a replay knows of no pins and has to keep them until it has seen every frame.
    #[test]
    fn a_replayed_del_leaves_the_ancestors_a_later_put_hangs_from() {
        let mut ix = tree();
        let loc = |ix: &Index, k: Key, kind: Kind| match kind {
            Kind::Kv => ix.get(&k).unwrap().kv.unwrap().loc,
            Kind::Checkpoint => ix.get(&k).unwrap().ckpt.unwrap().rec.loc,
        };
        let mut out = vec![];
        for (kind, k) in [(Kind::Checkpoint, 3), (Kind::Kv, 3), (Kind::Checkpoint, 5), (Kind::Kv, 5), (Kind::Kv, 4)] {
            let at = loc(&ix, key(k), kind);
            assert!(ix.remove_exact(kind, &key(k), &at, &mut out));
        }
        assert_eq!(out.len(), 5, "exactly the records the Dels named");
        assert!(ix.get(&key(2)).is_some() && ix.get(&key(1)).is_some(), "nothing above them");
        ix.insert_kv(key(6), key(2), 192, rec(8, 10)).unwrap();
        ix.set_ckpt(key(6), rec(9, 100), 9).unwrap();
        ix.check().unwrap();
        // Had no transaction followed, the end of the replay would have cleared the two away.
        let at = loc(&ix, key(6), Kind::Checkpoint);
        assert!(ix.remove_exact(Kind::Checkpoint, &key(6), &at, &mut out));
        out.clear();
        ix.prune_unanchored(&mut out);
        assert_eq!(out.iter().map(|r| r.key).collect::<Vec<_>>(), vec![key(6), key(2), key(1)]);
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
    fn quarantined_nodes_are_invisible_to_lookups_but_still_there() {
        let mut ix = tree();
        ix.quarantine(&key(4));
        assert!(ix.usable(&key(4)).is_none());
        assert!(ix.get(&key(4)).is_some());
        assert!(!ix.pin(&key(4)));
        assert!(ix.usable(&key(5)).is_some(), "the walk never gets here, but the flag is per node");
    }
}

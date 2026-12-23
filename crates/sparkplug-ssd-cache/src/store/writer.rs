//! The writer thread: the only code that writes, flushes, evicts or changes the structure of the
//! index (ADR-008, "The commit protocol").
//!
//! For one transaction: make room (durably) → append its chunks → `fdatasync` the log segments →
//! one manifest frame, `fdatasync`ed (the commit point) → publish to the index. A crash before
//! the commit point leaves bytes nothing names; a crash after it leaves a whole transaction.
//!
//! After any write or flush error the writer stops writing for the life of the process and never
//! retries: a second `fsync` can succeed over pages the kernel already dropped.
use std::collections::HashSet;
use std::io;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::manifest::{snapshot_bytes, snapshot_ops, write_generation, Manifest};
use super::recover::{foreign_namespaces, Recovered};
use super::{add, set, Chunk, ChunkRec, IoMode, Msg, Promise, Segment, Shared};
use crate::format::{
    manifest_file_name, parse_manifest_file_name, parse_segment_file_name, segment_file_name, Kind, Loc, Op, RecordHeader, LOCK_FILE, MAX_FRAME_BODY,
    RECORD_HEADER_BYTES, TMP_SUFFIX,
};
use crate::index::{KeyMap, Rec, Removed};
use crate::key::Key;
use crate::vfs::OpenOpts;
use crate::{is_full, SsdCacheError};

/// How stale the count of other namespaces' bytes may be while this one is within its budget.
const FOREIGN_SCAN_INTERVAL: Duration = Duration::from_secs(1);

/// A record of the open transaction: written, not yet named.
struct Put {
    kind: Kind,
    key: Key,
    parent: Key,
    position: u64,
    rec: Rec,
}

struct OpenTxn {
    id: u64,
    /// The existing node the transaction hangs its first new node below (or, when it only adds a
    /// GDP checkpoint, that node itself); pinned while the transaction is open.
    parent: Key,
    pinned: bool,
    /// Nothing more of it is written and it will not commit.
    doomed: bool,
    puts: Vec<Put>,
    bytes: u64,
    /// Log segments holding its records, to flush before the commit.
    dirty: Vec<u32>,
    /// Answers its owner, at the latest when this is dropped.
    promise: Promise,
}

/// How a transaction that does not commit ended.
enum Fate {
    /// Its bytes are named by nothing and go back to the filesystem.
    Aborted,
    /// The index already held everything it carried.
    Duplicate,
    /// Its manifest frame may or may not have reached the drive: its bytes must stay as they are.
    Unknown,
}

pub(crate) struct Writer {
    sh: Arc<Shared>,
    rx: Receiver<Msg>,
    manifest: Manifest,
    /// Not rewritten before it is longer than this: the last time there was no room for a new one.
    rewrite_past: u64,
    /// The log segment appended to. A new one is started after every open.
    active: Option<u32>,
    next_seq: u64,
    next_segment: u32,
    txn: Option<OpenTxn>,
    dead_bytes: u64,
    foreign_bytes: u64,
    /// When the other namespaces were last counted; `None` if one of them could not be looked at.
    foreign_scanned: Option<Instant>,
    scratch: Vec<u8>,
}

/// Where the records are, in the order [`Writer::punch_all`] wants.
fn locs_of(removed: &[Removed]) -> Vec<Loc> {
    let mut locs: Vec<Loc> = removed.iter().map(|r| r.loc).collect();
    locs.sort_unstable_by_key(|l| (l.segment, l.offset));
    locs
}

impl Writer {
    pub fn new(sh: Arc<Shared>, rx: Receiver<Msg>, r: Recovered) -> Writer {
        let mut manifest = r.manifest;
        manifest.hold_room(sh.sizes.manifest_slack);
        Writer {
            sh,
            rx,
            manifest,
            rewrite_past: 0,
            active: None,
            next_seq: r.next_seq,
            next_segment: r.next_segment,
            txn: None,
            dead_bytes: r.dead_bytes,
            foreign_bytes: r.report.foreign_bytes,
            foreign_scanned: r.foreign_counted.then(Instant::now),
            scratch: vec![],
        }
    }

    pub fn run(mut self) {
        while let Ok(msg) = self.rx.recv() {
            let mut waiter = None;
            match msg {
                Msg::Begin { txn, parent, promise } => self.begin(txn, parent, promise),
                Msg::Data { txn, chunk } => self.data(txn, chunk),
                Msg::Commit { txn } => self.commit(txn),
                Msg::Abort { txn } => {
                    if self.txn.as_ref().is_some_and(|t| t.id == txn) {
                        let t = self.txn.take().unwrap();
                        self.discard(t, Fate::Aborted);
                    }
                }
                Msg::Wake => {}
                Msg::Distrust { since, done } => {
                    let gone = self.distrust(since);
                    // Whoever asked for it looks at the counts next.
                    self.publish_gauges();
                    let _ = done.send(gone);
                }
                Msg::Barrier(reply) => waiter = Some(reply),
                Msg::Shutdown => break,
            }
            self.housekeeping();
            self.publish_gauges();
            if let Some(reply) = waiter {
                let _ = reply.send(());
            }
        }
        if let Some(t) = self.txn.take() {
            self.discard(t, Fate::Aborted);
        }
        self.housekeeping();
        // The LRU order of this run, for the next one.
        let touches = self.take_touches();
        if !touches.is_empty() && !self.disabled() && self.manifest.hold() {
            if let Err(e) = self.manifest.append(touches, self.next_seq, self.next_segment, &mut self.scratch) {
                self.fail("saving the LRU order", &e);
            }
        }
        self.publish_gauges();
    }

    fn disabled(&self) -> bool {
        self.sh.writes_disabled.load(Ordering::Relaxed)
    }

    /// Whether what the engine computes is in doubt: nothing commits any more. Deletions still do.
    fn distrusted(&self) -> bool {
        self.sh.distrusted.load(Ordering::Relaxed)
    }

    /// A write or flush failed: stop writing, for good.
    fn fail(&mut self, what: &str, e: &io::Error) {
        add(&self.sh.counters.write_errors, 1);
        if !self.sh.writes_disabled.swap(true, Ordering::SeqCst) {
            tracing::error!(error = %e, "SSD prefix cache: {what} failed; nothing more is written until restart (restores keep working)");
        }
        if let Some(t) = self.txn.as_mut() {
            t.doomed = true;
        }
    }

    pub fn publish_gauges(&self) {
        self.sh.next_record.store(self.next_seq, Ordering::Release);
        let c = &self.sh.counters;
        let st = self.sh.lock();
        set(&c.live_bytes, st.index.live_bytes());
        set(&c.live_strips, st.index.strips());
        set(&c.live_checkpoints, st.index.checkpoints());
        set(&c.segments, st.segments.len() as u64);
        drop(st);
        set(&c.dead_bytes, self.dead_bytes);
        set(&c.foreign_bytes, self.foreign_bytes);
        set(&c.manifest_bytes, self.manifest.len);
        set(&c.manifest_generation, self.manifest.generation);
    }

    /// Work that waits for the end of a message: deleting what readers found corrupt, pruning what
    /// they left behind, rewriting a manifest that is mostly history.
    fn housekeeping(&mut self) {
        self.process_drops();
        if self.txn.is_none() && !self.disabled() {
            let records = {
                let st = self.sh.lock();
                st.index.strips() + st.index.checkpoints()
            };
            if self.manifest.len > self.rewrite_past.max(self.sh.sizes.manifest_slack + 2 * snapshot_bytes(records)) {
                self.rewrite_manifest();
            }
        }
    }

    /// Enforces the budget on what recovery found (it may have been lowered since the last run).
    pub fn settle(&mut self) {
        if !self.make_room(0) {
            tracing::warn!("SSD prefix cache: over the budget or too little free on the filesystem, and nothing more to give up: nothing is saved for now");
        }
    }

    // ---- transactions -------------------------------------------------------------------------

    fn begin(&mut self, id: u64, parent: Key, promise: Promise) {
        if let Some(old) = self.txn.take() {
            // Its owner went away without committing or aborting.
            self.discard(old, Fate::Aborted);
        }
        let doomed = self.disabled() || self.distrusted();
        let mut t = OpenTxn { id, parent, pinned: false, doomed, puts: vec![], bytes: 0, dirty: vec![], promise };
        if !t.doomed {
            // The parent may have been evicted since the caller looked: then there is nothing to hang from.
            t.pinned = self.sh.lock().index.pin(&parent);
            t.doomed = !t.pinned;
        }
        self.txn = Some(t);
    }

    fn data(&mut self, id: u64, mut chunk: Chunk) {
        let distrusted = self.distrusted();
        match self.txn.as_mut() {
            Some(t) if t.id == id && !t.doomed => t.doomed = distrusted,
            _ => return,
        }
        if distrusted {
            return;
        }
        let need = chunk.bytes();
        if !self.make_room(need) {
            tracing::debug!(need, "SSD prefix cache: no room within the budget; transaction refused");
            add(&self.sh.counters.txns_refused, 1);
            self.txn.as_mut().unwrap().doomed = true;
            return;
        }
        if self.disabled() {
            return;
        }
        let segment = match self.segment_for(need) {
            Ok(s) => s,
            Err(e) => return self.fail("creating a log segment", &e),
        };
        let (file, offset) = {
            let st = self.sh.lock();
            let s = &st.segments[&segment];
            (s.file.clone(), s.len)
        };
        // Finish the records: BLAKE3 of every payload, then the headers that say where they live.
        let sh = self.sh.clone();
        let layout = sh.layout;
        let (buf, recs, used) = chunk.parts();
        let digests: Vec<[u8; 32]> = {
            let data: &[u8] = buf;
            let payload = |r: &ChunkRec| &data[r.at + RECORD_HEADER_BYTES..r.at + RECORD_HEADER_BYTES + layout.payload_bytes(r.kind) as usize];
            sh.hash_pool.install(|| recs.par_iter().map(|r| sh.hash(payload(r))).collect())
        };
        let mut puts = Vec::with_capacity(recs.len());
        for (r, payload_blake3) in recs.iter().zip(digests) {
            let loc = Loc { segment, offset: offset + r.at as u64, stored_bytes: layout.stored_bytes(r.kind) };
            let seq = self.next_seq;
            self.next_seq += 1;
            let header = RecordHeader {
                kind: r.kind,
                segment,
                offset: loc.offset,
                stored_bytes: loc.stored_bytes,
                payload_bytes: layout.payload_bytes(r.kind),
                seq,
                position: r.position,
                namespace: sh.ns.key(),
                key: r.key,
                parent: r.parent,
                payload_blake3,
                stride: layout.stride,
            };
            header.encode(&mut buf[r.at..r.at + RECORD_HEADER_BYTES]);
            puts.push(Put { kind: r.kind, key: r.key, parent: r.parent, position: r.position, rec: Rec { loc, seq } });
        }
        if let Err(e) = file.write_at(offset, &buf[..used]) {
            return self.fail("appending to a log segment", &e);
        }
        {
            let mut st = self.sh.lock();
            let s = st.segments.get_mut(&segment).unwrap();
            s.len += used as u64;
            s.pending += puts.len() as u32;
        }
        let t = self.txn.as_mut().unwrap();
        t.bytes += used as u64;
        if !t.dirty.contains(&segment) {
            t.dirty.push(segment);
        }
        t.puts.extend(puts);
    }

    /// The log segment the next `need` bytes go to, creating one if the active one is full.
    fn segment_for(&mut self, need: u64) -> io::Result<u32> {
        if let Some(id) = self.active {
            if self.sh.lock().segments[&id].len + need <= self.sh.sizes.segment {
                return Ok(id);
            }
            self.active = None;
            self.reap(id);
        }
        let id = self.next_segment;
        self.next_segment += 1;
        let sh = &self.sh;
        let file = sh.vfs.open(&sh.dir.join(segment_file_name(id)), OpenOpts::CREATE.direct(sh.io != IoMode::Buffered))?;
        // The directory entry is durable before any record in the segment can be named.
        sh.vfs.sync_dir(&sh.dir)?;
        sh.lock().segments.insert(id, Segment { file, live: 0, pending: 0, dead_bytes: 0, len: 0 });
        self.active = Some(id);
        Ok(id)
    }

    fn commit(&mut self, id: u64) {
        if self.txn.as_ref().is_none_or(|t| t.id != id) {
            return;
        }
        let t = self.txn.take().unwrap();
        if t.doomed || t.puts.is_empty() || self.disabled() || self.distrusted() {
            return self.discard(t, Fate::Aborted);
        }
        // The data is durable before anything names it.
        for segment in &t.dirty {
            let file = self.sh.lock().segments[segment].file.clone();
            if let Err(e) = file.sync_data() {
                self.fail("flushing a log segment", &e);
                return self.discard(t, Fate::Aborted);
            }
            if !file.is_direct() {
                file.drop_cache(0, 0);
            }
        }

        // What of it is new, and whether the tree stays prefix-closed and checkpoint-terminated
        // with it. Nothing but this thread changes the tree, so what holds here holds at publish.
        // A record on its path that a reader has just found bad is about to go, and what hangs from
        // it too: then the transaction is refused, and its author plans another.
        let layout = self.sh.layout;
        let mut st = self.sh.lock();
        let mut fresh: KeyMap<u64> = KeyMap::default();
        let mut with_ckpt: HashSet<Key> = HashSet::new();
        let mut keep = vec![false; t.puts.len()];
        let mut valid = st.reachable(&t.parent);
        for (i, p) in t.puts.iter().enumerate() {
            let existing = st.index.get(&p.key);
            match p.kind {
                // What is there already is not kept twice.
                Kind::Kv if existing.is_some() => valid &= st.index.usable(&p.key).is_some(),
                Kind::Kv if fresh.contains_key(&p.key) => {}
                Kind::Kv => {
                    let above = st.index.get(&p.parent).map(|n| n.position).or_else(|| fresh.get(&p.parent).copied());
                    valid &= p.position > 0 && above == Some(layout.strip_start(p.position));
                    fresh.insert(p.key, p.position);
                    keep[i] = true;
                }
                Kind::Checkpoint if existing.is_some_and(|n| n.ckpt.is_some()) => valid &= existing.is_some_and(|n| n.restore_point().is_some()),
                Kind::Checkpoint if with_ckpt.contains(&p.key) => {}
                Kind::Checkpoint => {
                    let at = existing.map(|n| n.position).or_else(|| fresh.get(&p.key).copied());
                    valid &= at == Some(p.position) && p.key != st.index.root();
                    with_ckpt.insert(p.key);
                    keep[i] = true;
                }
            }
        }
        // Every new node must end up with a GDP checkpoint at or below it.
        let mut anchored = with_ckpt;
        for p in t.puts.iter().rev().filter(|p| p.kind == Kind::Kv && fresh.contains_key(&p.key)) {
            if anchored.contains(&p.key) {
                anchored.insert(p.parent);
            } else {
                valid = false;
            }
        }
        let mut ops = Vec::with_capacity(t.puts.len());
        let mut ticks = vec![0u64; t.puts.len()];
        if valid {
            for (i, p) in t.puts.iter().enumerate().filter(|(i, _)| keep[*i]) {
                if p.kind == Kind::Checkpoint {
                    ticks[i] = st.index.next_tick();
                }
                let payload_bytes = self.sh.layout.payload_bytes(p.kind);
                ops.push(Op::Put {
                    kind: p.kind,
                    key: p.key,
                    parent: p.parent,
                    position: p.position,
                    seq: p.rec.seq,
                    loc: p.rec.loc,
                    payload_bytes,
                    tick: ticks[i],
                });
            }
        }
        drop(st);
        let frame_bytes: usize = ops.iter().map(Op::encoded_len).sum();
        if !valid || frame_bytes > MAX_FRAME_BODY / 2 {
            tracing::debug!(txn = t.id, valid, "SSD prefix cache: transaction does not fit the tree; discarded");
            return self.discard(t, Fate::Aborted);
        }
        if ops.is_empty() {
            t.promise.keep();
            return self.discard(t, Fate::Duplicate);
        }
        ops.extend(self.take_touches());

        // The commit point.
        if let Err(e) = self.manifest.append(ops, self.next_seq, self.next_segment, &mut self.scratch) {
            self.fail("committing to the manifest", &e);
            return self.discard(t, Fate::Unknown);
        }

        // Publish: indexed implies durable.
        let mut st = self.sh.lock();
        let mut named = Vec::with_capacity(t.puts.len());
        let mut duplicates = vec![];
        let (mut strips, mut ckpts, mut bytes) = (0u64, 0u64, 0u64);
        for (i, p) in t.puts.iter().enumerate() {
            let s = st.segments.get_mut(&p.rec.loc.segment).unwrap();
            s.pending -= 1;
            if !keep[i] {
                duplicates.push(p.rec.loc);
                continue;
            }
            s.live += 1;
            let done = match p.kind {
                Kind::Kv => st.index.insert_kv(p.key, p.parent, p.position, p.rec),
                Kind::Checkpoint => st.index.set_ckpt(p.key, p.rec, ticks[i]),
            };
            debug_assert!(done.is_ok(), "validated above: {done:?}");
            match p.kind {
                Kind::Kv => strips += 1,
                Kind::Checkpoint => ckpts += 1,
            }
            bytes += p.rec.loc.stored_bytes;
            named.push((p.kind, p.key));
        }
        let mut orphaned = vec![];
        if st.index.unpin(&t.parent) {
            st.index.prune_from(t.parent, &mut orphaned);
        }
        drop(st);
        let c = &self.sh.counters;
        add(&c.txns_committed, 1);
        add(&c.spilled_strips, strips);
        add(&c.spilled_checkpoints, ckpts);
        add(&c.spilled_bytes, bytes);
        add(&c.duplicate_records, duplicates.len() as u64);
        if let Some(o) = &self.sh.observer {
            o.committed(&named);
        }
        // The frame can take a while to reach the drive. If a reader has found the path bad meanwhile, all this
        // goes next, and the author must not count on it.
        let restorable = {
            let st = self.sh.lock();
            t.puts.iter().filter(|p| p.kind == Kind::Checkpoint).all(|p| st.restorable(&p.key))
        };
        if restorable {
            t.promise.keep();
        }
        self.punch_all(&duplicates);
        self.delete(orphaned, false);
    }

    /// Ends a transaction that does not commit.
    fn discard(&mut self, t: OpenTxn, fate: Fate) {
        let mut orphaned = vec![];
        {
            let mut st = self.sh.lock();
            for p in &t.puts {
                if let Some(s) = st.segments.get_mut(&p.rec.loc.segment) {
                    s.pending = s.pending.saturating_sub(1);
                }
            }
            // Unpinned, the parent may be a leaf with no GDP checkpoint (its own was dropped while
            // it was held): then it goes, like any other KV strip that leads nowhere.
            if t.pinned && st.index.unpin(&t.parent) {
                st.index.prune_from(t.parent, &mut orphaned);
            }
        }
        let locs: Vec<Loc> = t.puts.iter().map(|p| p.rec.loc).collect();
        match fate {
            Fate::Duplicate => add(&self.sh.counters.duplicate_records, locs.len() as u64),
            Fate::Aborted | Fate::Unknown => add(&self.sh.counters.txns_aborted, 1),
        }
        if matches!(fate, Fate::Unknown) || self.disabled() {
            self.account_dead(&locs);
        } else {
            self.punch_all(&locs);
        }
        self.delete(orphaned, false);
    }

    // ---- space --------------------------------------------------------------------------------

    /// Returns the bytes of deleted or never-named records to the filesystem, neighbours in one
    /// call, and unlinks log segments left with nothing. `locs` is sorted by segment and offset.
    fn punch_all(&mut self, locs: &[Loc]) {
        let mut segments: Vec<u32> = vec![];
        let mut i = 0;
        while i < locs.len() {
            let (segment, start) = (locs[i].segment, locs[i].offset);
            let mut end = locs[i].end();
            let mut j = i + 1;
            while j < locs.len() && locs[j].segment == segment && locs[j].offset == end {
                end = locs[j].end();
                j += 1;
            }
            let file = self.sh.lock().segments.get(&segment).map(|s| s.file.clone());
            if let Some(file) = file {
                let punched = match file.punch(start, end - start) {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::warn!(error = %e, segment, "SSD prefix cache: punching a hole failed; the bytes stay until their log segment empties");
                        false
                    }
                };
                if !punched {
                    self.account_dead(&locs[i..j]);
                }
            }
            if !segments.contains(&segment) {
                segments.push(segment);
            }
            i = j;
        }
        for s in segments {
            self.reap(s);
        }
    }

    /// Bytes that no record names and that were not returned to the filesystem.
    fn account_dead(&mut self, locs: &[Loc]) {
        let mut st = self.sh.lock();
        for loc in locs {
            if let Some(s) = st.segments.get_mut(&loc.segment) {
                s.dead_bytes += loc.stored_bytes;
                self.dead_bytes += loc.stored_bytes;
            }
        }
    }

    /// Unlinks a log segment that holds no record. The one being appended to is kept while it
    /// costs nothing: only bytes that could not be punched justify starting another.
    fn reap(&mut self, id: u32) {
        if self.disabled() {
            return;
        }
        let active = self.active == Some(id);
        let gone = {
            let mut st = self.sh.lock();
            match st.segments.get(&id) {
                Some(s) if s.live == 0 && s.pending == 0 && (!active || s.dead_bytes > 0) => st.segments.remove(&id),
                _ => None,
            }
        };
        if let Some(s) = gone {
            if active {
                self.active = None;
            }
            self.dead_bytes -= s.dead_bytes.min(self.dead_bytes);
            // Not flushed: if the unlink is lost, the next open finds a segment nothing names.
            if let Err(e) = self.sh.vfs.remove_file(&self.sh.dir.join(segment_file_name(id))) {
                tracing::warn!(error = %e, segment = id, "SSD prefix cache: removing an empty log segment failed");
            }
        }
    }

    /// The new LRU ticks of GDP checkpoints used since the last frame.
    fn take_touches(&mut self) -> Vec<Op> {
        let mut st = self.sh.lock();
        let mut keys = std::mem::take(&mut st.touched);
        keys.sort_unstable();
        keys.dedup();
        keys.iter().filter_map(|k| st.index.get(k).and_then(|n| n.ckpt).map(|c| Op::Touch { key: *k, tick: c.tick })).collect()
    }

    /// Makes records that already left the index cease to exist on disk: durable `Del`s first,
    /// the punches after. A crash in between costs a redone punch, never an entry that reads as
    /// zeros.
    fn delete(&mut self, removed: Vec<Removed>, evicted: bool) {
        if removed.is_empty() {
            return;
        }
        if evicted {
            let c = &self.sh.counters;
            add(&c.evicted_checkpoints, removed.iter().filter(|r| r.kind == Kind::Checkpoint).count() as u64);
            add(&c.evicted_strips, removed.iter().filter(|r| r.kind == Kind::Kv).count() as u64);
            add(&c.evicted_bytes, removed.iter().map(|r| r.loc.stored_bytes).sum());
        }
        if self.disabled() {
            // Nothing can be made durable any more: the records stay on disk and come back at the next open.
            return self.leave(&removed);
        }
        if let Some(o) = &self.sh.observer {
            o.deleting(&removed.iter().map(|r| (r.kind, r.key)).collect::<Vec<_>>());
        }
        let mut ops: Vec<Op> = removed.iter().map(Removed::op).collect();
        ops.extend(self.take_touches());
        // Every deletion is durable on its own, so a long list may be split.
        let mut named = &removed[..];
        for frame in ops.chunks(self.sh.sizes.del_frame) {
            if let Err(e) = self.manifest.append(frame.to_vec(), self.next_seq, self.next_segment, &mut self.scratch) {
                self.fail("recording deletions in the manifest", &e);
                return self.leave(named);
            }
            let (gone, rest) = named.split_at(frame.len().min(named.len()));
            named = rest;
            self.release(gone);
            // At once: on a full filesystem the next frame needs what this one gives back.
            self.punch_all(&locs_of(gone));
            self.manifest.hold();
        }
    }

    /// Their log segments do not have to stay for these records any longer.
    fn release(&mut self, removed: &[Removed]) {
        let mut st = self.sh.lock();
        for r in removed {
            if let Some(s) = st.segments.get_mut(&r.loc.segment) {
                s.live = s.live.saturating_sub(1);
            }
        }
    }

    /// Records that left the index and stay on disk.
    fn leave(&mut self, removed: &[Removed]) {
        self.release(removed);
        self.account_dead(&locs_of(removed));
    }

    /// Evicts least-recently-used GDP checkpoints, and the KV strips only they needed, until
    /// `target` bytes left the index. Returns the bytes that did.
    fn evict(&mut self, target: u64) -> u64 {
        let mut removed = vec![];
        let mut freed = 0u64;
        {
            let mut st = self.sh.lock();
            while freed < target {
                let Some(victim) = st.index.lru_victim() else { break };
                let before = removed.len();
                st.index.remove_ckpt(&victim, &mut removed);
                freed += removed[before..].iter().map(|r| r.loc.stored_bytes).sum::<u64>();
            }
        }
        self.delete(removed, true);
        freed
    }

    /// Ensures `need` more bytes fit within the budget and above the free-space reserve, evicting
    /// if they do not. `false` if they cannot be made to fit, or if nothing can be recorded for now.
    fn make_room(&mut self, need: u64) -> bool {
        let sizes = self.sh.sizes;
        // Other namespaces are counted from a listing at most this old while there is room, and
        // from a fresh one before anything is evicted on their account.
        let mut fresh = false;
        loop {
            if !fresh && self.foreign_scanned.is_none_or(|at| at.elapsed() > FOREIGN_SCAN_INTERVAL) {
                self.scan_foreign();
                fresh = true;
            }
            // Before anything is counted: it may take some of what is free.
            let recordable = self.disabled() || self.manifest.hold();
            let live = self.sh.lock().index.live_bytes();
            let open = self.txn.as_ref().map_or(0, |t| t.bytes);
            let used = live + open + self.dead_bytes + self.foreign_bytes + self.manifest.len;
            let over = (used + need).saturating_sub(sizes.budget);
            // A filesystem that cannot say how much is free is not a reason to stop.
            let free = self.sh.vfs.free_bytes(&self.sh.dir).unwrap_or(u64::MAX);
            let short = sizes.min_free.saturating_add(need).saturating_sub(free);
            if over == 0 && short == 0 && recordable {
                return true;
            }
            if self.disabled() {
                return false;
            }
            if !fresh {
                self.scan_foreign();
                fresh = true;
                continue;
            }
            if self.foreign_bytes > 0 && self.remove_stale_namespace() {
                continue;
            }
            // A little more than asked, so that the next chunks do not each pay a manifest flush.
            let headroom = if over > 0 { (sizes.budget / 32).min(sizes.segment) } else { 0 };
            if !recordable || self.evict(over.max(short) + headroom) == 0 {
                return false;
            }
        }
    }

    fn scan_foreign(&mut self) {
        let others = foreign_namespaces(&self.sh.vfs, &self.sh.root_dir, &self.sh.ns.dir_name());
        // What could not be looked at is not gone: it counts as it did, and is counted again next time.
        self.foreign_bytes = if others.complete { others.bytes() } else { others.bytes().max(self.foreign_bytes) };
        self.foreign_scanned = others.complete.then(Instant::now);
    }

    /// Empties the stalest other namespace that no process holds, to make room. Only files of
    /// this format are removed. Returns whether storage was freed.
    ///
    /// The namespace's directory and lock file stay: a lock file that is unlinked while another
    /// process is about to lock it would let two processes serve one namespace.
    fn remove_stale_namespace(&mut self) -> bool {
        let sh = self.sh.clone();
        let mut others = foreign_namespaces(&sh.vfs, &sh.root_dir, &sh.ns.dir_name()).namespaces;
        others.retain(|f| f.bytes > 0);
        others.sort_by_key(|f| f.modified);
        let mut removed = false;
        for other in others {
            let dir = sh.root_dir.join(&other.name);
            let Ok(lock) = sh.vfs.open(&dir.join(LOCK_FILE), OpenOpts::CREATE) else { continue };
            // Held while its files go: a process that starts on it meanwhile is refused.
            if !lock.try_lock().unwrap_or(false) {
                continue;
            }
            let Ok(files) = sh.vfs.list(&dir) else { continue };
            let mut freed = 0u64;
            // Manifests sort before log segments: a crash half-way leaves an empty namespace.
            for f in files.iter().filter(|f| !f.is_dir) {
                let stem = f.name.strip_suffix(TMP_SUFFIX).unwrap_or(&f.name);
                let ours = parse_segment_file_name(&f.name).is_some() || parse_manifest_file_name(stem).is_some();
                if ours && sh.vfs.remove_file(&dir.join(&f.name)).is_ok() {
                    freed += f.allocated;
                }
            }
            if freed > 0 {
                add(&sh.counters.stale_namespaces_removed, 1);
                tracing::info!(namespace = %other.name, bytes = freed, "SSD prefix cache: emptied a stale namespace to make room");
                removed = true;
                break;
            }
        }
        self.scan_foreign();
        removed
    }

    // ---- readers' findings --------------------------------------------------------------------

    /// Deletes what readers found corrupt — a KV strip takes everything below it, a GDP checkpoint
    /// only itself and the strips nothing else needs — and prunes the nodes they left unpinned. No lookup
    /// finds any of it, so it can wait until it can be recorded.
    fn process_drops(&mut self) {
        let mut removed = vec![];
        let none = {
            let st = self.sh.lock();
            st.drops.is_empty() && st.prune.is_empty()
        };
        if none || !(self.disabled() || self.manifest.hold()) {
            return;
        }
        {
            let mut st = self.sh.lock();
            for (kind, key) in std::mem::take(&mut st.drops) {
                match kind {
                    Kind::Kv => {
                        st.index.remove_subtree(&key, &mut removed);
                    }
                    Kind::Checkpoint => {
                        st.index.remove_ckpt(&key, &mut removed);
                    }
                }
            }
            for key in std::mem::take(&mut st.prune) {
                st.index.prune_from(key, &mut removed);
            }
            // A transaction whose parent just went has nothing to hang from.
            if let Some(t) = self.txn.as_mut() {
                if st.index.get(&t.parent).is_none() {
                    t.doomed = true;
                    t.pinned = false;
                }
            }
        }
        self.delete(removed, false);
    }

    // ---- state in doubt -----------------------------------------------------------------------

    /// Deletes the records from number `since` on, with everything that hangs from them, for this process
    /// and every later one. Returns how many there were.
    ///
    /// A record's number says when it was written, and state is written after it was computed: what was
    /// computed since a moment is in the records since that moment. What hangs from a node was written after
    /// it, so nothing goes that is not in doubt itself.
    fn distrust(&mut self, since: u64) -> Result<u64, SsdCacheError> {
        if let Some(t) = self.txn.take() {
            self.discard(t, Fate::Aborted);
        }
        // Once a write has failed, a manifest frame may be on the drive that the index does not show, and
        // no other can take it back.
        let unknown = self.disabled() && self.next_seq > since;
        let mut removed = vec![];
        {
            let mut st = self.sh.lock();
            let in_doubt = |rec: &Rec| rec.seq >= since;
            let nodes: Vec<(Key, bool)> = st
                .index
                .nodes()
                .filter_map(|(key, n)| {
                    let strip = n.kv.as_ref().is_some_and(in_doubt);
                    (strip || n.ckpt.is_some_and(|c| in_doubt(&c.rec))).then_some((*key, strip))
                })
                .collect();
            for (key, strip) in nodes {
                if strip {
                    st.index.remove_subtree(&key, &mut removed);
                } else {
                    st.index.remove_ckpt(&key, &mut removed);
                }
            }
        }
        let n = removed.len() as u64;
        self.delete(removed, false);
        if unknown || (n > 0 && self.disabled()) {
            self.forget_all()?;
        }
        Ok(n)
    }

    /// The last resort, for a drive that takes no write: removing a file needs no room. Without a manifest
    /// the namespace is empty for the next open, which deletes the rest.
    fn forget_all(&mut self) -> Result<(), SsdCacheError> {
        let sh = &self.sh;
        let failed = |e| SsdCacheError::io(format!("records that are in doubt may still be in {}", sh.dir.display()), e);
        for f in sh.vfs.list(&sh.dir).map_err(failed)? {
            let stem = f.name.strip_suffix(TMP_SUFFIX).unwrap_or(&f.name);
            if !f.is_dir && parse_manifest_file_name(stem).is_some() {
                sh.vfs.remove_file(&sh.dir.join(&f.name)).map_err(failed)?;
            }
        }
        sh.vfs.sync_dir(&sh.dir).map_err(failed)
    }

    // ---- the manifest -------------------------------------------------------------------------

    /// Replaces a manifest that is mostly history by a snapshot of the live index.
    fn rewrite_manifest(&mut self) {
        let (ops, touched) = {
            let mut st = self.sh.lock();
            // Their ticks are in the snapshot.
            let touched = std::mem::take(&mut st.touched);
            (snapshot_ops(&st.index), touched)
        };
        let sh = self.sh.clone();
        let old = self.manifest.generation;
        match write_generation(&sh.vfs, &sh.dir, sh.ns.key(), sh.layout, old + 1, self.manifest.next_txn, self.next_seq, self.next_segment, ops) {
            Ok(m) => {
                self.manifest = m;
                // Not flushed: if the unlink is lost, the next open finds two generations and takes the newer.
                let _ = sh.vfs.remove_file(&sh.dir.join(manifest_file_name(old)));
                self.manifest.hold_room(sh.sizes.manifest_slack);
                self.rewrite_past = 0;
                add(&sh.counters.manifest_rewrites, 1);
            }
            // The old one is as it was. It gets longer, and there may be room when it has grown by as much again.
            Err(e) if is_full(&e) => {
                sh.lock().touched.extend(touched);
                self.rewrite_past = self.manifest.len + sh.sizes.manifest_slack;
            }
            Err(e) => self.fail("rewriting the manifest", &e),
        }
    }
}

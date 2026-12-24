//! The store: keys, token ids and bytes in; verified bytes out (ADR-008).
//!
//! Three parties share one [`Shared`]:
//!
//! - the **caller's thread** (the engine thread, through `SsdStatePool`): walks the index, reads
//!   and verifies records for a restore, and fills chunks with records to spill;
//! - the **writer thread** ([`writer`]): the only one that writes, flushes, evicts, or changes the
//!   structure of the index. It owns the commit protocol;
//! - **recovery** ([`recover`]), once, before either exists.
//!
//! The index mutex is never held across file I/O.
mod manifest;
mod recover;
#[cfg(test)]
mod tests;
mod writer;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use sparkplug_core::state::{LostPrefixes, Trace};

use crate::format::{align_up, Kind, Layout, Loc, RecordError, RecordHeader, BLOCK, DEL_BYTES, EMPTY_FRAME_BYTES, RECORD_HEADER_BYTES};
use crate::index::{Index, Node, Pin, Rec};
use crate::key::{Key, Name, Namespace};
use crate::vfs::{AlignedBuf, VFile, Vfs};
use crate::SsdCacheError;

/// Sees what the writer makes durable (tests check acknowledgements against it).
pub trait Observer: Send + Sync {
    /// The records of a transaction whose manifest frame is durable: acknowledged.
    fn committed(&self, _records: &[(Kind, Key)]) {}
    /// Records about to be deleted (evicted, or dropped as corrupt): they may be gone from now on.
    fn deleting(&self, _records: &[(Kind, Key)]) {}
    /// Those of them that stay on the drive, because that could not be recorded: a later open may find them again.
    fn left(&self, _records: &[(Kind, Key)]) {}
}

/// How log segments are opened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IoMode {
    /// `O_DIRECT` where the filesystem grants it, buffered otherwise.
    #[default]
    Auto,
    /// `O_DIRECT` or refuse to open.
    Direct,
    Buffered,
}

#[derive(Clone)]
pub struct SsdCacheConfig {
    /// Bytes the SSD prefix cache directory may occupy (`--ssd-cache-budget`).
    pub budget_bytes: u64,
    /// No chunk is written that would leave the filesystem with less than this.
    pub min_free_bytes: u64,
    /// A log segment is closed once it holds this much.
    pub segment_bytes: u64,
    /// The size of one chunk: a block-aligned buffer of consecutive records, the unit of writing.
    pub chunk_bytes: u64,
    /// Chunks allocated at open. With none free, a spill waits; the engine never does.
    pub chunks: usize,
    /// The buffer one restore reads into.
    pub read_buffer_bytes: u64,
    /// Threads of the BLAKE3 pool.
    pub hash_threads: usize,
    /// The manifest is rewritten as a snapshot once it exceeds twice a snapshot's size by this much. It
    /// also holds storage for that much more, on top of the budget: a filesystem that has nothing left
    /// must still take the frame that says what is deleted, or nothing could ever be given back. With 0 it
    /// holds none, and the first frame that finds no room ends the writing.
    pub manifest_slack_bytes: u64,
    /// Deletions the manifest records at a time. Their storage goes back before the next ones are recorded.
    /// At most as many as fit into a quarter of `manifest_slack_bytes`, 56 B each: without that much in hand
    /// nothing is deleted.
    pub deletions_per_frame: usize,
    pub io: IoMode,
    pub observer: Option<Arc<dyn Observer>>,
    /// Tokens a restore must save over the prefix cache in RAM to be worth reading the drive. One that
    /// leaves nothing to prefill always is.
    pub min_gain: u64,
    /// The engine has to be idle this long before a slot is written: longer than a client takes to
    /// send the request that follows.
    pub idle_delay: Duration,
    /// Host memory KV strips pass through on their way between a slot and a record. As many as fit
    /// are copied in one unit of idle work.
    pub staging_bytes: u64,
    /// Bytes a second that idle work may hand to the drive, 0 for as many as it can: the drive has other
    /// users. A unit goes out whole, and the next one waits until the rate has caught up with it.
    /// [`crate::SsdMonitor::set_write_rate`] changes it in a running engine.
    pub write_rate: u64,
}

impl Default for SsdCacheConfig {
    fn default() -> Self {
        SsdCacheConfig {
            budget_bytes: 64 << 30,
            min_free_bytes: 16 << 30,
            segment_bytes: 256 << 20,
            chunk_bytes: 32 << 20,
            chunks: 3,
            read_buffer_bytes: 32 << 20,
            hash_threads: 4,
            manifest_slack_bytes: 1 << 20,
            deletions_per_frame: 1 << 12,
            io: IoMode::Auto,
            observer: None,
            min_gain: 128,
            idle_delay: Duration::from_millis(20),
            staging_bytes: 8 << 20,
            write_rate: 0,
        }
    }
}

impl std::fmt::Debug for SsdCacheConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SsdCacheConfig")
            .field("budget_bytes", &self.budget_bytes)
            .field("min_free_bytes", &self.min_free_bytes)
            .field("segment_bytes", &self.segment_bytes)
            .field("chunk_bytes", &self.chunk_bytes)
            .field("chunks", &self.chunks)
            .field("read_buffer_bytes", &self.read_buffer_bytes)
            .field("hash_threads", &self.hash_threads)
            .field("manifest_slack_bytes", &self.manifest_slack_bytes)
            .field("deletions_per_frame", &self.deletions_per_frame)
            .field("io", &self.io)
            .field("min_gain", &self.min_gain)
            .field("idle_delay", &self.idle_delay)
            .field("staging_bytes", &self.staging_bytes)
            .field("write_rate", &self.write_rate)
            .finish_non_exhaustive()
    }
}

impl SsdCacheConfig {
    /// Host memory of the buffers that a store of these sizes and the pool before it hold from the open on: the
    /// chunks, the two read buffers of a restore, the staging of KV strips and the fingerprints of what the drive gave
    /// up. The system gives their pages when they are first written to. The index is not in it: that has the size of
    /// what is on the drive.
    pub fn buffer_bytes(&self, layout: &Layout) -> u64 {
        let (chunk, read_buffer) = Sizes::buffers(self, layout);
        let (chunk, read_buffer) = (AlignedBuf::allocation(chunk), AlignedBuf::allocation(read_buffer));
        let staging = staging_strips(self.staging_bytes, layout.strip_bytes).saturating_mul(layout.strip_bytes);
        let buffers = chunk.saturating_mul(self.chunks as u64).saturating_add(read_buffer.saturating_mul(2));
        buffers.saturating_add(staging).saturating_add(LostPrefixes::BYTES)
    }
}

/// The KV strips of `strip_bytes` that a staging buffer of `bytes` has room for: one at least.
pub(crate) fn staging_strips(bytes: u64, strip_bytes: u64) -> u64 {
    (bytes / strip_bytes.max(1)).max(1)
}

/// The configuration with every size made to fit the namespace's records.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sizes {
    pub budget: u64,
    pub min_free: u64,
    pub segment: u64,
    pub chunk: u64,
    pub read_buffer: u64,
    pub manifest_slack: u64,
    pub del_frame: usize,
}

impl Sizes {
    /// The bytes of a chunk and of a read buffer: each holds at least the largest record.
    fn buffers(cfg: &SsdCacheConfig, layout: &Layout) -> (u64, u64) {
        let fit = |bytes: u64| align_up(bytes, BLOCK).max(layout.max_stored_bytes());
        (fit(cfg.chunk_bytes), fit(cfg.read_buffer_bytes))
    }

    fn resolve(cfg: &SsdCacheConfig, layout: &Layout) -> Result<Sizes, SsdCacheError> {
        if cfg.chunks == 0 || cfg.hash_threads == 0 {
            return Err(SsdCacheError::Config("at least one chunk and one hash thread are needed".into()));
        }
        // One transaction is at least one KV strip and one GDP checkpoint.
        let floor = layout.stored_bytes(Kind::Kv) + layout.stored_bytes(Kind::Checkpoint);
        if cfg.budget_bytes < floor {
            return Err(SsdCacheError::Config(format!("a budget of {} B cannot hold one restore point ({floor} B)", cfg.budget_bytes)));
        }
        let (chunk, read_buffer) = Sizes::buffers(cfg, layout);
        // What the manifest has in hand at least when it is to record deletions. Without any it holds nothing for them.
        let in_hand = match cfg.manifest_slack_bytes / 4 {
            0 => usize::MAX,
            quarter => (quarter as usize).saturating_sub(EMPTY_FRAME_BYTES) / DEL_BYTES,
        };
        Ok(Sizes {
            budget: cfg.budget_bytes,
            min_free: cfg.min_free_bytes,
            segment: align_up(cfg.segment_bytes, BLOCK).max(chunk),
            chunk,
            read_buffer,
            manifest_slack: cfg.manifest_slack_bytes,
            del_frame: cfg.deletions_per_frame.min(in_hand).max(1),
        })
    }
}

macro_rules! counters {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        #[derive(Default)]
        pub(crate) struct Counters {
            $(pub $name: AtomicU64,)*
        }

        /// The store's counters and gauges at one instant (`sparkplug_ssd_prefix_cache_*`).
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub struct Stats {
            $($(#[$doc])* pub $name: u64,)*
            /// A write or flush failed, or what the engine computes is in doubt: nothing is written for the
            /// rest of the process's life.
            pub writes_disabled: bool,
            pub budget_bytes: u64,
        }

        impl Counters {
            fn snapshot(&self) -> Stats {
                Stats { $($name: self.$name.load(Ordering::Relaxed),)* writes_disabled: false, budget_bytes: 0 }
            }
        }
    };
}

counters! {
    /// Index walks.
    lookups,
    /// Walks that found a restore point worth restoring from.
    lookup_hits,
    /// Restores that delivered a restore point, every record of it verified.
    restores,
    /// Those of them that lost a record on the way and delivered an earlier restore point than the
    /// lookup had found.
    shortened_restores,
    /// Restores that delivered none.
    restore_failures,
    restored_strips,
    restored_bytes,
    spilled_strips,
    spilled_checkpoints,
    /// Stored bytes of records made durable.
    spilled_bytes,
    txns_committed,
    /// Transactions that did not commit: aborted by the caller, refused for want of room, left
    /// without a parent by an eviction or a damaged record, malformed, or stopped by a write error.
    txns_aborted,
    /// Transactions refused for want of room: none could be made within the budget and above the
    /// free-space reserve, or the filesystem took no more.
    txns_refused,
    /// Records a transaction carried that the index already held.
    duplicate_records,
    evicted_checkpoints,
    evicted_strips,
    evicted_bytes,
    /// Records dropped because they failed verification on read, or because the drive did not return
    /// them.
    corrupt_records,
    /// Reads that failed. What a second one returned was used.
    read_errors,
    write_errors,
    manifest_rewrites,
    stale_namespaces_removed,
    /// Stored bytes of every live record.
    live_bytes,
    live_strips,
    live_checkpoints,
    /// Bytes of deleted records that could not be returned to the filesystem yet.
    dead_bytes,
    /// Bytes of other namespaces in the same directory.
    foreign_bytes,
    manifest_bytes,
    manifest_generation,
    segments,
}

pub(crate) fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn set(c: &AtomicU64, n: u64) {
    c.store(n, Ordering::Relaxed);
}

/// One log segment as the running store knows it.
pub(crate) struct Segment {
    pub file: Arc<dyn VFile>,
    /// Records the index names.
    pub live: u32,
    /// Records of the open transaction.
    pub pending: u32,
    /// Bytes of deleted records still allocated (the filesystem cannot punch holes).
    pub dead_bytes: u64,
    pub len: u64,
}

pub(crate) struct State {
    pub index: Index,
    pub segments: HashMap<u32, Segment>,
    /// Records a reader found corrupt; the writer deletes them.
    pub drops: Vec<(Kind, Key)>,
    /// GDP checkpoints used since a manifest frame last said so (their new LRU ticks are not durable yet).
    pub touched: Vec<Key>,
    /// Nodes a reader unpinned that may now lead nowhere; the writer prunes them.
    pub prune: Vec<Key>,
}

/// More unsaved LRU touches than this are forgotten: losing one only ages an entry early.
const MAX_TOUCHED: usize = 4096;

impl State {
    /// Whether a lookup gets to the node `key`: nothing between the root and it waits to be deleted.
    fn reachable(&self, key: &Key) -> bool {
        // A quarantined record is in `drops` until it is deleted, and there is hardly ever one.
        if self.drops.is_empty() {
            return self.index.get(key).is_some();
        }
        let mut at = *key;
        while at != self.index.root() {
            let Some(n) = self.index.usable(&at) else { return false };
            at = n.parent;
        }
        true
    }

    /// Whether a lookup finds the restore point `key`.
    fn restorable(&self, key: &Key) -> bool {
        self.index.get(key).is_some_and(|n| n.restore_point().is_some()) && self.reachable(key)
    }

    fn touch(&mut self, key: &Key) {
        let tick = self.index.next_tick();
        if self.index.touch(key, tick) && self.touched.len() < MAX_TOUCHED {
            self.touched.push(*key);
        }
    }

    /// How many restore points are in `touched`, now that each is there once, and none that is gone.
    fn count_touched(&mut self) -> usize {
        self.touched.sort_unstable();
        self.touched.dedup();
        let index = &self.index;
        self.touched.retain(|key| index.get(key).is_some_and(|n| n.ckpt.is_some()));
        self.touched.len()
    }

    /// Pins the restore point `key`, which counts as used now.
    fn hold(&mut self, key: &Key) -> Option<Pin> {
        let pin = self.index.pin(key)?;
        self.touch(key);
        Some(pin)
    }
}

pub(crate) struct ChunkRec {
    pub kind: Kind,
    pub key: Key,
    pub parent: Key,
    pub position: u64,
    /// Offset of the record in the chunk.
    pub at: usize,
}

pub(crate) struct ChunkBuf {
    pub buf: AlignedBuf,
    pub recs: Vec<ChunkRec>,
}

pub(crate) struct Shared {
    pub vfs: Arc<dyn Vfs>,
    /// The SSD prefix cache directory (`--ssd-cache DIR`).
    pub root_dir: PathBuf,
    /// This namespace's directory under it.
    pub dir: PathBuf,
    pub ns: Namespace,
    pub layout: Layout,
    pub sizes: Sizes,
    pub io: IoMode,
    pub observer: Option<Arc<dyn Observer>>,
    pub state: Mutex<State>,
    pub counters: Counters,
    pub free_chunks: Mutex<Vec<ChunkBuf>>,
    /// Two: a restore verifies the records in one while the drive fills the other.
    pub read_bufs: Mutex<[AlignedBuf; 2]>,
    pub hash_pool: rayon::ThreadPool,
    /// A write or flush failed.
    pub writes_disabled: AtomicBool,
    /// [`SsdPrefixCache::distrust`]: nothing is committed any more.
    pub distrusted: AtomicBool,
    pub next_txn: AtomicU64,
    /// The number the next record gets, as the writer last said. Never more than it is.
    pub next_record: AtomicU64,
    /// Held for the life of the store: one process per namespace.
    pub _lock: Arc<dyn VFile>,
}

impl Shared {
    pub fn lock(&self) -> MutexGuard<'_, State> {
        // A panic while the index was locked cannot leave it half-updated in a way a reader would
        // trust: every byte is verified on the way out. Carry on with the state as it is.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// BLAKE3 of a payload, large ones in parallel on the store's pool.
    pub fn hash(&self, payload: &[u8]) -> [u8; 32] {
        if payload.len() >= 1 << 20 {
            let mut h = blake3::Hasher::new();
            h.update_rayon(payload);
            *h.finalize().as_bytes()
        } else {
            *blake3::hash(payload).as_bytes()
        }
    }

    /// Walks the index along `tokens` to the deepest restore point from `enough` up to `limit`. Returns
    /// its records: the KV strips that reach above `floor`, in ascending order, and its GDP checkpoint.
    fn walk(&self, st: &State, tokens: Name, floor: u64, limit: u64, enough: u64) -> Option<Vec<Planned>> {
        let stride = self.layout.stride as u64;
        let mut key = self.ns.key();
        let mut position = 0u64;
        // The records above the floor, down to where the prompt leaves the index. `best` is the
        // deepest restore point so far: how many of them lead to it, and its GDP checkpoint.
        let mut plan: Vec<Planned> = vec![];
        let mut best: Option<(usize, Planned)> = None;
        let record = |kind, key: Key, node: &Node, rec: Rec| {
            let file = st.segments.get(&rec.loc.segment)?.file.clone();
            Some(Planned { kind, key, parent: node.parent, position: node.position, rec, file })
        };
        // The nodes on the way with ends below them, and how many of the records lead to each.
        let mut forks: Vec<(&Node, Key, usize)> = st.index.get(&key).filter(|root| !root.ends.is_empty()).map(|root| (root, key, 0)).into_iter().collect();
        // The keys are made a few links ahead of the probes. In a large index every probe waits for
        // memory, and probes that do not depend on each other wait at the same time. The first
        // batch is one link: that is all a miss costs.
        const BATCH: usize = 16;
        let mut keys = [key; BATCH];
        let mut ahead = 1;
        let mut strips = (0..limit / stride).map(|i| (i * stride) as usize..((i + 1) * stride) as usize);
        'walk: loop {
            let mut n = 0;
            for (k, strip) in keys[..ahead].iter_mut().zip(strips.by_ref()) {
                key = tokens.link(&key, strip);
                *k = key;
                n += 1;
            }
            if n == 0 {
                break;
            }
            // At first only where the nodes are: the shorter the loop, the more of its probes are
            // under way at once. It counts when the GPU keeps the memory busy.
            let mut nodes = [None; BATCH];
            for (node, k) in nodes.iter_mut().zip(&keys[..n]) {
                *node = st.index.usable(k);
            }
            for (k, node) in keys[..n].iter().zip(nodes) {
                position += stride;
                let Some(node) = node.filter(|n| n.position == position) else { break 'walk };
                if position > floor {
                    let Some(strip) = node.kv.and_then(|rec| record(Kind::Kv, *k, node, rec)) else { break 'walk };
                    plan.push(strip);
                }
                if position >= enough {
                    if let Some(checkpoint) = node.restore_point().and_then(|rec| record(Kind::Checkpoint, *k, node, rec)) {
                        best = Some((plan.len(), checkpoint));
                    }
                }
                if !node.ends.is_empty() {
                    forks.push((node, *k, plan.len()));
                }
            }
            ahead = (2 * ahead).min(BATCH);
        }
        // Then the ends, where an earlier prompt ended and this one may go on. Only one that lies
        // deeper is of interest, and the first that fits is the deepest: from the last node upwards,
        // and below each node from the longest strip to the shortest.
        let on_grid = best.as_ref().map_or(0, |(_, checkpoint)| checkpoint.position);
        'ends: for &(node, above, strips) in forks.iter().rev().take_while(|(node, ..)| node.position >= on_grid) {
            let mut made = (0, above);
            for &(at, end) in node.ends.iter().skip_while(|(at, _)| *at > limit).take_while(|(at, _)| *at >= enough) {
                if made.0 != at {
                    made = (at, tokens.link(&above, node.position as usize..at as usize));
                }
                let Some(leaf) = Some(end).filter(|end| *end == made.1).and_then(|end| st.index.usable(&end)) else { continue };
                let (Some(kv), Some(ckpt)) = (leaf.kv, leaf.restore_point()) else { continue };
                if let (Some(strip), Some(checkpoint)) = (record(Kind::Kv, end, leaf, kv), record(Kind::Checkpoint, end, leaf, ckpt)) {
                    plan.truncate(strips);
                    if at > floor {
                        plan.push(strip);
                    }
                    best = Some((plan.len(), checkpoint));
                    break 'ends;
                }
            }
        }
        let (strips, checkpoint) = best?;
        plan.truncate(strips);
        plan.push(checkpoint);
        Some(plan)
    }
}

pub(crate) enum Msg {
    Begin {
        txn: u64,
        parent: Key,
        bytes: u64,
        promise: Promise,
    },
    Data {
        txn: u64,
        chunk: Chunk,
    },
    Commit {
        txn: u64,
    },
    Abort {
        txn: u64,
    },
    /// Readers left work for the writer (corrupt records to delete).
    Wake,
    /// The records from number `since` on hold state nobody may use.
    Distrust {
        since: u64,
        done: std::sync::mpsc::Sender<Result<u64, SsdCacheError>>,
    },
    Barrier(std::sync::mpsc::Sender<()>),
    Shutdown,
}

/// The way to the writer thread, and what it shares with everybody else. It does not keep the store open.
pub(crate) struct Link {
    sh: Arc<Shared>,
    tx: SyncSender<Msg>,
}

/// Keeps the store open: the last one who lets go of it stops the writer thread, and waits for it.
struct Handle {
    link: Arc<Link>,
    writer: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        let _ = self.link.tx.send(Msg::Shutdown);
        if let Some(t) = self.writer.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = t.join();
        }
    }
}

/// What the SSD prefix cache knows of a prompt ([`SsdPrefixCache::held`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    /// Leading tokens it has, whether a request can resume there or not.
    pub there: u64,
    /// Whether anything it has goes on from there. The prompt does not go the same way, or not for a whole strip.
    pub goes_on: bool,
    /// Leading tokens it had once, if more than it has.
    pub lost: u64,
    /// It never had the strip that comes after those, as far as it knows.
    pub sure: bool,
}

/// What opening found and did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpenReport {
    /// The manifest generation written by this open.
    pub generation: u64,
    /// The generation replayed, if there was one.
    pub replayed_generation: Option<u64>,
    pub replayed_frames: u64,
    /// Frames of the replayed manifest that have been damaged since they were written. What they said is lost,
    /// with everything that hangs from it, unless the generation before was still there to say it.
    pub lost_frames: u64,
    /// The replayed manifest ended in bytes that were not a valid frame.
    pub torn_tail: bool,
    pub strips: u64,
    pub checkpoints: u64,
    pub live_bytes: u64,
    /// Records the manifest named that were dropped: their log segment was missing or short, or
    /// they no longer led from the root to a GDP checkpoint.
    pub dropped_records: u64,
    /// Log segments no live record named.
    pub orphan_segments: u64,
    /// Bytes truncated or punched because no live record covered them.
    pub reclaimed_bytes: u64,
    /// Bytes other namespaces occupy in the same directory.
    pub foreign_bytes: u64,
    /// Whether log segments are written with `O_DIRECT`.
    pub direct_io: bool,
    pub open_micros: u64,
}

/// A record as the index holds it (tools and tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub kind: Kind,
    pub key: Key,
    pub parent: Key,
    pub position: u64,
    pub loc: Loc,
    pub seq: u64,
    /// LRU tick of a GDP checkpoint; 0 for a KV strip.
    pub tick: u64,
}

/// Why a restore delivered no restore point. The engine's answer to each is the same: prefill instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestoreError {
    /// A record failed a check; it has been quarantined and will be deleted.
    Corrupt { kind: Kind, position: u64, error: RecordError },
    /// The drive did not return a record.
    Io(String),
    /// The sink refused the bytes (a backend error: not the store's to judge).
    Sink(String),
}

impl std::fmt::Display for RestoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RestoreError::Corrupt { kind, position, error } => write!(f, "{} at position {position}: {error}", kind.name()),
            RestoreError::Io(s) => write!(f, "read failed: {s}"),
            RestoreError::Sink(s) => write!(f, "sink: {s}"),
        }
    }
}

/// Where restored bytes go. KV strips arrive in ascending order; the GDP checkpoint arrives last,
/// only after every record that leads to it has been verified.
pub trait RestoreSink {
    /// The state bytes of the KV strip that ends at `position`. It starts at the grid position before
    /// that ([`Layout::strip_start`]); if it is shorter than a stride, it is the last one, and `state`
    /// is padded to the size of a whole strip.
    fn strip(&mut self, position: u64, state: &[u8]) -> Result<(), String>;
    /// The GDP state after exactly the tokens before `position`. The strips may reach further: a restore
    /// that lost a record ends at an earlier restore point than it set out for.
    fn checkpoint(&mut self, position: u64, state: &[u8]) -> Result<(), String>;
}

/// How many restore points one restore tries. A turn leaves up to three of them, next to each other on
/// the drive, and the fourth is another turn's. Each that is lost can cost two reads that fail, and a drive
/// may take seconds over one of those.
const TRIES: usize = 4;

#[derive(Clone)]
struct Planned {
    kind: Kind,
    key: Key,
    parent: Key,
    position: u64,
    rec: Rec,
    file: Arc<dyn VFile>,
}

/// A record that a restore came to and cannot use.
struct Lost {
    position: u64,
    error: RestoreError,
}

/// A restore point found by [`SsdPrefixCache::find`], pinned until this is dropped.
pub struct Restore {
    sh: Arc<Shared>,
    tx: SyncSender<Msg>,
    /// An earlier restore point is worth going back to from this position on.
    enough: u64,
    /// The caller has the KV rows before this position: the floor of the lookup, and then what was
    /// delivered.
    have: u64,
    /// KV strips in ascending order, then the GDP checkpoint.
    plan: Vec<Planned>,
    /// Keeps the node of that one, until this is dropped.
    pin: Option<Pin>,
}

impl Restore {
    /// The position the restore resumes at, unless it loses a record on the way.
    pub fn position(&self) -> u64 {
        self.plan.last().map_or(0, |checkpoint| checkpoint.position)
    }

    /// Stored bytes the restore will read.
    pub fn bytes(&self) -> u64 {
        self.plan.iter().map(|p| p.rec.loc.stored_bytes).sum()
    }

    /// Reads, verifies and delivers the KV strips that reach above the floor of the lookup, and then
    /// the GDP checkpoint. `tokens` is the prompt the restore point was found for. Returns the position to
    /// resume at.
    ///
    /// That is [`Restore::position`], or less if a record on the way is damaged or the drive does not
    /// return it. Such a record is dropped with everything that hangs from it, and the restore goes on from
    /// the deepest restore point before it that is worth it: all it takes is another GDP checkpoint.
    pub fn run<'a>(mut self, tokens: impl Into<Name<'a>>, sink: &mut dyn RestoreSink) -> Result<u64, RestoreError> {
        let found = self.position();
        let reached = self.run_inner(tokens.into(), sink);
        let c = &self.sh.counters;
        match &reached {
            Ok(at) => {
                add(&c.restores, 1);
                add(&c.shortened_restores, (*at < found) as u64);
            }
            Err(_) => add(&c.restore_failures, 1),
        }
        reached
    }

    fn run_inner(&mut self, tokens: Name, sink: &mut dyn RestoreSink) -> Result<u64, RestoreError> {
        let mut first = None;
        let mut tried = 0;
        while let Some(lost) = self.deliver(tokens, sink)? {
            let first = first.get_or_insert(lost.error);
            tried += 1;
            if tried == TRIES || !self.fall_back(tokens, lost.position) {
                return Err(first.clone());
            }
        }
        Ok(self.position())
    }

    /// Reads, verifies and delivers the plan in order, up to the first record that cannot be used. The
    /// drive reads the run after the one that is being verified meanwhile: the thread of the request
    /// waits for the drive and for the hashes at once, not for one and then the other.
    fn deliver(&mut self, tokens: Name, sink: &mut dyn RestoreSink) -> Result<Option<Lost>, RestoreError> {
        let sh = self.sh.clone();
        let token_bytes = sh.layout.token_bytes() as usize;
        let mut bufs = sh.read_bufs.lock().unwrap_or_else(|e| e.into_inner());
        let [buf, spare] = &mut *bufs;
        let (mut buf, mut spare) = (buf, spare);
        let mut i = 0;
        // The records before this one are read one at a time.
        let mut singly = 0;
        // Counted where the drive is asked: nobody may look at what was read ahead.
        let read_run = |run: &[Planned], buf: &mut [u8]| read_run(run, buf).inspect_err(|_| add(&sh.counters.read_errors, 1));
        // The run at `i` was read ahead, into `buf`: where it ends, and what the drive said.
        let mut ahead: Option<(usize, std::io::Result<()>)> = None;
        while i < self.plan.len() {
            let first = &self.plan[i];
            let (j, read) = ahead.take().unwrap_or_else(|| {
                let j = run_end(&self.plan, i, singly, buf.len());
                (j, read_run(&self.plan[i..j], buf))
            });
            if let Err(error) = read {
                if i >= singly {
                    // Which of the records the drive could not return it does not say, and the first of
                    // them may be one that every conversation begins with. Nor is it known to fail again.
                    tracing::warn!(position = first.position, records = j - i, %error, "SSD prefix cache: a read failed; trying again, one record at a time");
                    singly = j;
                    continue;
                }
                // Without memory the kernel did not ask the drive, which says nothing about the record.
                let dropped = error.kind() != std::io::ErrorKind::OutOfMemory;
                if dropped {
                    self.quarantine(first);
                }
                tracing::warn!(kind = first.kind.name(), position = first.position, key = %first.key.short(), %error, dropped, "SSD prefix cache: record could not be read");
                let error = RestoreError::Io(format!("{} at position {}: {error}", first.kind.name(), first.position));
                return Ok(Some(Lost { position: first.position, error }));
            }
            let base = first.rec.loc.offset;
            let data: &[u8] = &buf[..(self.plan[j - 1].rec.loc.end() - base) as usize];
            let check = |p: &Planned| {
                let at = (p.rec.loc.offset - base) as usize;
                let bytes = &data[at..at + p.rec.loc.stored_bytes as usize];
                let strip = (p.kind == Kind::Kv).then(|| &tokens.ids()[sh.layout.strip_start(p.position) as usize..p.position as usize]);
                verify(&sh, p, bytes, strip)
            };
            let records = &self.plan[i..j];
            let next = (j < self.plan.len()).then(|| run_end(&self.plan, j, singly, spare.len()));
            let read_next = || next.map(|end| read_run(&self.plan[j..end], spare));
            let (verdicts, read): (Vec<Result<(), RecordError>>, _) = sh
                .hash_pool
                .install(|| rayon::join(|| if records.len() > 1 { records.par_iter().map(check).collect() } else { vec![check(first)] }, read_next));
            for (p, verdict) in records.iter().zip(verdicts) {
                if let Err(error) = verdict {
                    self.quarantine(p);
                    tracing::warn!(kind = p.kind.name(), position = p.position, key = %p.key.short(), %error, "SSD prefix cache: record failed verification, dropped");
                    return Ok(Some(Lost { position: p.position, error: RestoreError::Corrupt { kind: p.kind, position: p.position, error } }));
                }
                let at = (p.rec.loc.offset - base) as usize + RECORD_HEADER_BYTES;
                let payload = &data[at..at + sh.layout.payload_bytes(p.kind) as usize];
                match p.kind {
                    Kind::Kv => {
                        sink.strip(p.position, &payload[token_bytes..]).map_err(RestoreError::Sink)?;
                        self.have = p.position;
                        add(&sh.counters.restored_strips, 1);
                    }
                    Kind::Checkpoint => sink.checkpoint(p.position, payload).map_err(RestoreError::Sink)?,
                }
                add(&sh.counters.restored_bytes, p.rec.loc.stored_bytes);
            }
            ahead = next.zip(read);
            std::mem::swap(&mut buf, &mut spare);
            i = j;
        }
        Ok(None)
    }

    /// Plans to go on from the deepest restore point before the record at `lost`, if one is worth it. What
    /// was delivered is not read again: the strips before `lost` are there, whichever restore point they
    /// were read for.
    fn fall_back(&mut self, tokens: Name, lost: u64) -> bool {
        let sh = self.sh.clone();
        let mut st = sh.lock();
        let Some(plan) = sh.walk(&st, tokens, self.have, lost - 1, self.enough) else { return false };
        let Some(pin) = plan.last().and_then(|checkpoint| st.hold(&checkpoint.key)) else { return false };
        self.plan = plan;
        let before = self.pin.replace(pin);
        self.let_go(st, before);
        true
    }

    /// Hides a record that cannot be used from every lookup and leaves it to the writer to delete.
    fn quarantine(&self, p: &Planned) {
        let mut st = self.sh.lock();
        if st.index.quarantine(p.kind, &p.key, &p.rec) {
            st.drops.push((p.kind, p.key));
            drop(st);
            add(&self.sh.counters.corrupt_records, 1);
            let _ = self.tx.try_send(Msg::Wake);
        }
    }

    /// Unpins a restore point.
    fn let_go(&self, mut st: MutexGuard<'_, State>, pin: Option<Pin>) {
        let Some(pin) = pin else { return };
        let key = pin.key;
        // It may have been dropped as corrupt while this held the node: readers do not change the tree,
        // so the node is handed to the writer.
        if st.index.unpin(pin) {
            st.prune.push(key);
            drop(st);
            let _ = self.tx.try_send(Msg::Wake);
        }
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        let pin = self.pin.take();
        self.let_go(self.sh.lock(), pin);
    }
}

/// Where the run that begins with record `i` ends: neighbours in one log segment, as much as a read
/// buffer of `room` bytes holds. The records before `singly` are read one at a time.
fn run_end(plan: &[Planned], i: usize, singly: usize, room: usize) -> usize {
    let mut run = plan[i].rec.loc.stored_bytes as usize;
    let mut j = i + 1;
    while i >= singly && j < plan.len() {
        let (prev, next) = (&plan[j - 1].rec.loc, &plan[j].rec.loc);
        if next.segment != prev.segment || next.offset != prev.end() || run + next.stored_bytes as usize > room {
            break;
        }
        run += next.stored_bytes as usize;
        j += 1;
    }
    j
}

/// One read of a run of neighbours, into the start of `buf`.
fn read_run(run: &[Planned], buf: &mut [u8]) -> std::io::Result<()> {
    let (first, last) = (&run[0], &run[run.len() - 1]);
    let bytes = last.rec.loc.end() - first.rec.loc.offset;
    first.file.read_at(first.rec.loc.offset, &mut buf[..bytes as usize])?;
    if !first.file.is_direct() {
        first.file.drop_cache(first.rec.loc.offset, bytes);
    }
    Ok(())
}

/// Every check a record passes before one of its bytes is used (ADR-008, "Reading"). `tokens` are
/// those of a KV strip.
fn verify(sh: &Shared, want: &Planned, bytes: &[u8], tokens: Option<&[u32]>) -> Result<(), RecordError> {
    let h = RecordHeader::decode(bytes)?;
    let layout = &sh.layout;
    let same = |ok: bool, field: &'static str| if ok { Ok(()) } else { Err(RecordError::Mismatch(field)) };
    same(h.kind == want.kind, "kind")?;
    same(h.namespace == sh.ns.key(), "namespace")?;
    same(h.key == want.key, "key")?;
    same(h.parent == want.parent, "parent")?;
    same(h.position == want.position, "position")?;
    same(h.seq == want.rec.seq, "sequence number")?;
    same(h.segment == want.rec.loc.segment, "segment")?;
    same(h.offset == want.rec.loc.offset, "offset")?;
    same(h.stored_bytes == want.rec.loc.stored_bytes && h.stored_bytes == layout.stored_bytes(h.kind), "stored length")?;
    same(h.payload_bytes == layout.payload_bytes(h.kind), "payload length")?;
    same(h.stride == layout.stride, "stride")?;
    let payload = &bytes[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + h.payload_bytes as usize];
    if sh.hash(payload) != h.payload_blake3 {
        return Err(RecordError::Payload);
    }
    if let Some(tokens) = tokens {
        let stored = payload[..layout.token_bytes() as usize].chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        // A short strip has zeros where it has no tokens.
        if !stored.eq(tokens.iter().copied().chain(std::iter::repeat(0)).take(layout.stride as usize)) {
            return Err(RecordError::Tokens);
        }
    }
    Ok(())
}

/// A block-aligned buffer of consecutive records being filled: the unit the writer appends with
/// one write. Returned to the store's pool when dropped.
pub struct Chunk {
    inner: Option<ChunkBuf>,
    used: usize,
    sh: Arc<Shared>,
}

impl Chunk {
    /// How many more records of `kind` fit.
    pub fn room(&self, kind: Kind) -> usize {
        ((self.sh.sizes.chunk - self.used as u64) / self.sh.layout.stored_bytes(kind)) as usize
    }

    /// Whether one more record of `kind` fits.
    pub fn fits(&self, kind: Kind) -> bool {
        self.room(kind) > 0
    }

    /// Reserves the next record and returns its payload to fill: for a KV strip, the token ids
    /// (little-endian) and then the strip's state bytes; for a GDP checkpoint, the GDP state. A KV
    /// strip that ends off the grid is shorter than its record: its payload comes zeroed, and what
    /// it has no positions for stays zero. `None` if the record does not fit.
    pub fn push(&mut self, kind: Kind, key: Key, parent: Key, position: u64) -> Option<&mut [u8]> {
        if !self.fits(kind) {
            return None;
        }
        let layout = self.sh.layout;
        let (stored, payload) = (layout.stored_bytes(kind) as usize, layout.payload_bytes(kind) as usize);
        let at = self.used;
        let inner = self.inner.as_mut().unwrap();
        inner.recs.push(ChunkRec { kind, key, parent, position, at });
        self.used += stored;
        let rec = &mut inner.buf[at..at + stored];
        // The buffer is reused: what nobody fills must not carry bytes of an earlier record.
        let short = kind == Kind::Kv && position % layout.stride as u64 != 0;
        rec[RECORD_HEADER_BYTES + if short { 0 } else { payload }..].fill(0);
        Some(&mut rec[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + payload])
    }

    pub fn records(&self) -> usize {
        self.inner.as_ref().map_or(0, |c| c.recs.len())
    }

    pub fn is_empty(&self) -> bool {
        self.used == 0
    }

    /// Stored bytes of the records pushed so far.
    pub fn bytes(&self) -> u64 {
        self.used as u64
    }

    pub(crate) fn parts(&mut self) -> (&mut AlignedBuf, &[ChunkRec], usize) {
        let inner = self.inner.as_mut().unwrap();
        (&mut inner.buf, &inner.recs, self.used)
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        if let Some(mut c) = self.inner.take() {
            c.recs.clear();
            self.sh.free_chunks.lock().unwrap_or_else(|e| e.into_inner()).push(c);
        }
    }
}

/// The writer's side of a [`Receipt`]. The first answer counts. Dropped without one, the answer is no.
pub(crate) struct Promise(Arc<OnceLock<bool>>);

impl Promise {
    pub fn keep(&self) {
        let _ = self.0.set(true);
    }

    pub fn refuse(&self) {
        let _ = self.0.set(false);
    }
}

impl Drop for Promise {
    fn drop(&mut self) {
        self.refuse();
    }
}

/// What became of a transaction that was handed to the writer.
#[derive(Clone, Debug)]
pub struct Receipt(Arc<OnceLock<bool>>);

impl Receipt {
    /// `None` while the writer is not done with it. `Some(true)` once everything the transaction
    /// carried is durable and in the index. `Some(false)` if it is not and will not be: there was no
    /// room for it, the node it was to hang from has gone or goes next, or writing has stopped.
    pub fn committed(&self) -> Option<bool> {
        self.0.get().copied()
    }

    /// Whether the answer is no.
    pub fn refused(&self) -> bool {
        self.committed() == Some(false)
    }
}

/// One transaction being spilled: chunks, then `commit`. Dropped uncommitted, it is aborted and
/// its bytes are punched. Nothing here waits for the writer or the drive.
pub struct SpillTxn {
    id: u64,
    tx: SyncSender<Msg>,
    receipt: Receipt,
    open: bool,
    /// A chunk could not be handed over: the transaction must not commit without it.
    broken: bool,
}

impl SpillTxn {
    /// Whether the writer has given it up already. Then whatever else is copied for it is copied for nothing.
    pub fn refused(&self) -> bool {
        self.receipt.refused()
    }

    /// Hands a filled chunk to the writer.
    pub fn submit(&mut self, chunk: Chunk) {
        if !chunk.is_empty() && !self.broken && self.tx.try_send(Msg::Data { txn: self.id, chunk }).is_err() {
            self.broken = true;
        }
    }

    /// Asks the writer to make the transaction durable and then publish it. `None` if its queue is
    /// full: the transaction is aborted.
    pub fn commit(mut self) -> Option<Receipt> {
        if !self.broken {
            self.open = self.tx.try_send(Msg::Commit { txn: self.id }).is_err();
        }
        (!self.open).then(|| self.receipt.clone())
    }
}

impl Drop for SpillTxn {
    fn drop(&mut self) {
        if self.open {
            // If even this cannot be queued, the writer discards the transaction at the next one.
            let _ = self.tx.try_send(Msg::Abort { txn: self.id });
        }
    }
}

/// For whoever watches a store that is not theirs. What they get is no handle: with the last one of these goes the wait
/// for the writer, which is for the thread that closes the store and not for the one that reads its counters.
#[derive(Clone)]
pub(crate) struct WeakSsdPrefixCache(std::sync::Weak<Link>);

impl WeakSsdPrefixCache {
    /// `None` once the store is closed.
    pub fn upgrade(&self) -> Option<Arc<Link>> {
        self.0.upgrade()
    }
}

impl Link {
    /// [`SsdPrefixCache::writes_enabled`].
    fn writes_enabled(&self) -> bool {
        !self.sh.writes_disabled.load(Ordering::Relaxed) && !self.sh.distrusted.load(Ordering::Relaxed)
    }

    /// [`SsdPrefixCache::stats`].
    pub fn stats(&self) -> Stats {
        let mut s = self.sh.counters.snapshot();
        s.writes_disabled = !self.writes_enabled();
        s.budget_bytes = self.sh.sizes.budget;
        s
    }

    /// [`SsdPrefixCache::mark`].
    pub fn mark(&self) -> u64 {
        self.sh.next_record.load(Ordering::Acquire)
    }

    /// [`SsdPrefixCache::distrust`].
    pub fn distrust(&self, mark: u64, timeout: Duration) -> Result<u64, SsdCacheError> {
        let sh = &self.sh;
        // What is on its way to the writer does not commit.
        sh.distrusted.store(true, Ordering::SeqCst);
        let failed = |why: &str| SsdCacheError::Io(format!("{why}; records that are in doubt may still be in {}", sh.dir.display()));
        self.ask(|done| Msg::Distrust { since: mark, done }, timeout).unwrap_or_else(|why| Err(failed(why)))
    }

    /// Hands the writer a question and waits for the answer, but for no longer than `timeout`: the writer may be stuck
    /// in a write, and its queue full.
    fn ask<T>(&self, question: impl FnOnce(std::sync::mpsc::Sender<T>) -> Msg, timeout: Duration) -> Result<T, &'static str> {
        const LATE: &str = "the writer did not get to it in time";
        const GONE: &str = "the writer is gone";
        let started = Instant::now();
        let (done, answer) = std::sync::mpsc::channel();
        let mut msg = question(done);
        while let Err(refused) = self.tx.try_send(msg) {
            msg = match refused {
                TrySendError::Full(msg) if started.elapsed() < timeout => msg,
                TrySendError::Full(_) => return Err(LATE),
                TrySendError::Disconnected(_) => return Err(GONE),
            };
            std::thread::sleep(Duration::from_millis(1));
        }
        answer.recv_timeout(timeout.saturating_sub(started.elapsed())).map_err(|e| if e == RecvTimeoutError::Timeout { LATE } else { GONE })
    }
}

/// The SSD prefix cache of one namespace. Clones share the store; the last one dropped stops the
/// writer thread after it has finished everything handed to it.
#[derive(Clone)]
pub struct SsdPrefixCache {
    inner: Arc<Handle>,
}

impl SsdPrefixCache {
    /// Opens (creating it if needed) the namespace `ns` of the SSD prefix cache directory `dir`.
    #[cfg(unix)]
    pub fn open(dir: &Path, ns: &Namespace, cfg: SsdCacheConfig) -> Result<(SsdPrefixCache, OpenReport), SsdCacheError> {
        SsdPrefixCache::open_on(Arc::new(crate::os::OsVfs), dir, ns, cfg)
    }

    /// As [`SsdPrefixCache::open`], on any filesystem (the simulation, in tests).
    pub fn open_on(vfs: Arc<dyn Vfs>, dir: &Path, ns: &Namespace, cfg: SsdCacheConfig) -> Result<(SsdPrefixCache, OpenReport), SsdCacheError> {
        let started = Instant::now();
        let layout = ns.layout();
        let sizes = Sizes::resolve(&cfg, &layout)?;
        let hash_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.hash_threads)
            .thread_name(|i| format!("spk-ssd-hash-{i}"))
            .build()
            .map_err(|e| SsdCacheError::Config(format!("hash pool: {e}")))?;
        let (recovered, state) = recover::recover(&vfs, dir, ns, cfg.io)?;
        let mut report = recovered.report.clone();
        let free_chunks = (0..cfg.chunks).map(|_| ChunkBuf { buf: AlignedBuf::new(sizes.chunk as usize), recs: Vec::with_capacity(64) }).collect();
        let sh = Arc::new(Shared {
            vfs,
            root_dir: dir.to_path_buf(),
            dir: dir.join(ns.dir_name()),
            ns: ns.clone(),
            layout,
            sizes,
            io: cfg.io,
            observer: cfg.observer.clone(),
            state: Mutex::new(state),
            counters: Counters::default(),
            free_chunks: Mutex::new(free_chunks),
            read_bufs: Mutex::new([AlignedBuf::new(sizes.read_buffer as usize), AlignedBuf::new(sizes.read_buffer as usize)]),
            hash_pool,
            writes_disabled: AtomicBool::new(false),
            distrusted: AtomicBool::new(false),
            next_txn: AtomicU64::new(1),
            next_record: AtomicU64::new(recovered.next_seq),
            _lock: recovered.lock.clone(),
        });
        // Every chunk can be in flight at once, each with its transaction's control messages.
        let (tx, rx) = sync_channel(cfg.chunks * 4 + 16);
        let mut w = writer::Writer::new(sh.clone(), rx, recovered);
        // A budget lowered since the last run is enforced before the first request.
        w.settle();
        w.publish_gauges();
        {
            let st = sh.lock();
            report.strips = st.index.strips();
            report.checkpoints = st.index.checkpoints();
            report.live_bytes = st.index.live_bytes();
        }
        report.generation = sh.counters.manifest_generation.load(Ordering::Relaxed);
        let writer =
            std::thread::Builder::new().name("spk-ssd-writer".into()).spawn(move || w.run()).map_err(|e| SsdCacheError::io("spawning the writer thread", e))?;
        report.open_micros = started.elapsed().as_micros() as u64;
        Ok((SsdPrefixCache { inner: Arc::new(Handle { link: Arc::new(Link { sh, tx }), writer: Mutex::new(Some(writer)) }) }, report))
    }

    fn link(&self) -> &Arc<Link> {
        &self.inner.link
    }

    fn sh(&self) -> &Arc<Shared> {
        &self.link().sh
    }

    /// A reference that does not keep the store open.
    pub(crate) fn downgrade(&self) -> WeakSsdPrefixCache {
        WeakSsdPrefixCache(Arc::downgrade(self.link()))
    }

    pub fn namespace(&self) -> &Namespace {
        &self.sh().ns
    }

    pub fn layout(&self) -> Layout {
        self.sh().layout
    }

    /// `key(0)` of this namespace.
    pub fn root(&self) -> Key {
        self.sh().ns.key()
    }

    /// Walks the index along `tokens` and returns the deepest restore point `p ≤ limit`, pinned and
    /// ready to be read, if it is worth it. `floor` is the position the caller already has state for:
    /// only the KV strips that reach above it are read. It is worth it with `p ≥ floor + min_gain`, or
    /// if `p` is the limit itself, which leaves the caller nothing to compute. No file I/O, and no walk
    /// either if neither is possible.
    pub fn find<'a>(&self, tokens: impl Into<Name<'a>>, floor: u64, limit: u64, min_gain: u64) -> Option<Restore> {
        let (sh, tokens) = (self.sh(), tokens.into());
        let limit = limit.min(tokens.ids().len() as u64);
        let enough = floor.saturating_add(min_gain.max(1));
        let mut st = sh.lock();
        // Most turns of a conversation the caller has in RAM end here: they gain too little, unless
        // it is this very prompt again.
        if limit < enough && !(limit > floor && st.index.has_checkpoint_at(limit)) {
            return None;
        }
        add(&sh.counters.lookups, 1);
        // The limit itself is worth it, however little that gains.
        let plan = sh.walk(&st, tokens, floor, limit, enough.min(limit))?;
        let pin = st.hold(&plan.last()?.key)?;
        drop(st);
        add(&sh.counters.lookup_hits, 1);
        Some(Restore { sh: sh.clone(), tx: self.link().tx.clone(), enough, have: floor, plan, pin: Some(pin) })
    }

    /// What the index has of `tokens`, and what it had of them, by whole strips: to say why a prompt is read. No
    /// restore point is looked for, and nothing counts as used.
    pub fn held<'a>(&self, tokens: impl Into<Name<'a>>) -> Held {
        let sh = self.sh();
        let stride = sh.layout.stride as u64;
        let st = sh.lock();
        let mut held = Held { there: 0, goes_on: false, lost: 0, sure: true };
        for (key, end) in tokens.into().chain(sh.ns.key(), stride as usize).zip((1..).map(|n| n * stride)) {
            if let Some(node) = st.index.usable(&key).filter(|_| held.lost == 0) {
                (held.there, held.goes_on) = (end, !node.is_leaf());
                continue;
            }
            match st.index.lost(&key) {
                Trace::Lost { .. } => held.lost = end,
                trace => {
                    // One that is there and cannot be read is no news either.
                    held.sure = trace == Trace::Never && st.index.get(&key).is_none();
                    break;
                }
            }
        }
        held
    }

    /// How many of `keys` — `key(stride)`, `key(2·stride)`, … of one path — are nodes, counted
    /// from the first. A spill starts after them.
    pub fn present(&self, keys: &[Key]) -> usize {
        let st = self.sh().lock();
        keys.iter().take_while(|k| st.index.usable(k).is_some()).count()
    }

    /// Whether the node `key` holds a GDP checkpoint a lookup can get to; if so it counts as used
    /// now.
    pub fn has_checkpoint(&self, key: &Key) -> bool {
        let mut st = self.sh().lock();
        let has = st.restorable(key);
        if has {
            st.touch(key);
        }
        has
    }

    /// Whether the store still writes. It stops for good at the first write or flush error, and with
    /// [`SsdPrefixCache::distrust`]. A lack of room is no such error, unless the filesystem holds no storage for
    /// the manifest.
    pub fn writes_enabled(&self) -> bool {
        self.link().writes_enabled()
    }

    /// A mark in the order of the writes: every record handed over from now on has this number or a
    /// higher one.
    pub fn mark(&self) -> u64 {
        self.link().mark()
    }

    /// The state in the records written since `mark` is in doubt: whoever computed it turned out to compute
    /// wrong things. No byte of a record says so, therefore the records go, with everything that hangs from
    /// them, and nothing more is written. Returns how many went, once no later open can find one of them.
    ///
    /// An error means that a later open can: the drive took nothing any more, or did not answer within
    /// `timeout`. Then the namespace has to be deleted by hand.
    pub fn distrust(&self, mark: u64, timeout: Duration) -> Result<u64, SsdCacheError> {
        self.link().distrust(mark, timeout)
    }

    /// A free chunk to fill, if there is one. With none, the writer is behind: try again later.
    pub fn chunk(&self) -> Option<Chunk> {
        let sh = self.sh();
        let inner = sh.free_chunks.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
        Some(Chunk { inner: Some(inner), used: 0, sh: sh.clone() })
    }

    /// Starts a transaction whose first new node hangs below `parent` (an existing node, or
    /// [`SsdPrefixCache::root`]). `None` once writes are disabled.
    pub fn begin(&self, parent: Key) -> Option<SpillTxn> {
        self.begin_sized(parent, 0)
    }

    /// As [`SsdPrefixCache::begin`], for a transaction whose records take `bytes` on the drive. If they cannot fit,
    /// whatever is evicted for them, it is refused before anything is.
    pub fn begin_sized(&self, parent: Key, bytes: u64) -> Option<SpillTxn> {
        if !self.writes_enabled() {
            return None;
        }
        let id = self.sh().next_txn.fetch_add(1, Ordering::Relaxed);
        let tx = self.link().tx.clone();
        // A full queue means the writer is far behind: the caller tries again later.
        let answer = Arc::new(OnceLock::new());
        tx.try_send(Msg::Begin { txn: id, parent, bytes, promise: Promise(answer.clone()) }).ok()?;
        Some(SpillTxn { id, tx, receipt: Receipt(answer), open: true, broken: false })
    }

    /// Whether the whole path to `position` — every KV strip from the root and one GDP checkpoint —
    /// fits the budget at all. A spill that cannot fit is not worth starting.
    pub fn fits_path(&self, position: u64) -> bool {
        let sh = self.sh();
        sh.layout.path_bytes(0, position) <= sh.sizes.budget
    }

    /// Returns once the writer has finished everything handed to it before this call. `false` if
    /// it did not within `timeout`.
    pub fn flush(&self, timeout: Duration) -> bool {
        self.link().ask(Msg::Barrier, timeout).is_ok()
    }

    pub fn stats(&self) -> Stats {
        self.link().stats()
    }

    /// Every record the index holds, in no particular order.
    pub fn entries(&self) -> Vec<Entry> {
        let st = self.sh().lock();
        let mut out = Vec::with_capacity((st.index.strips() + st.index.checkpoints()) as usize);
        for (key, n) in st.index.nodes() {
            if let Some(r) = n.kv {
                out.push(Entry { kind: Kind::Kv, key: *key, parent: n.parent, position: n.position, loc: r.loc, seq: r.seq, tick: 0 });
            }
            if let Some(c) = n.ckpt {
                out.push(Entry { kind: Kind::Checkpoint, key: *key, parent: n.parent, position: n.position, loc: c.rec.loc, seq: c.rec.seq, tick: c.tick });
            }
        }
        out
    }

    /// Checks both tree invariants and the index's counters from scratch.
    pub fn check(&self) -> Result<(), String> {
        let st = self.sh().lock();
        st.index.check_but(&st.prune)
    }

    /// How many deletions readers have asked the writer for that it has not come to. After a [`SsdPrefixCache::flush`]
    /// there is none, unless there is no storage to record it.
    pub fn waiting_deletions(&self) -> usize {
        let st = self.sh().lock();
        st.drops.len() + st.prune.len()
    }

    /// Reads and verifies one record and returns its payload (tools and tests; a restore goes
    /// through [`SsdPrefixCache::find`]).
    pub fn read(&self, kind: Kind, key: &Key) -> Result<Vec<u8>, RestoreError> {
        let sh = self.sh();
        let planned = {
            let st = sh.lock();
            let missing = || RestoreError::Io(format!("no {} under {key:?}", kind.name()));
            let n = st.index.get(key).ok_or_else(missing)?;
            let rec = match kind {
                Kind::Kv => n.kv,
                Kind::Checkpoint => n.ckpt.map(|c| c.rec),
            }
            .ok_or_else(missing)?;
            let file = st.segments.get(&rec.loc.segment).ok_or_else(missing)?.file.clone();
            Planned { kind, key: *key, parent: n.parent, position: n.position, rec, file }
        };
        let mut buf = AlignedBuf::new(planned.rec.loc.stored_bytes as usize);
        planned.file.read_at(planned.rec.loc.offset, &mut buf).map_err(|e| RestoreError::Io(e.to_string()))?;
        verify(sh, &planned, &buf, None).map_err(|error| RestoreError::Corrupt { kind, position: planned.position, error })?;
        Ok(buf[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + sh.layout.payload_bytes(kind) as usize].to_vec())
    }
}

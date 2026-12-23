//! Opening: from whatever a crash left to a consistent store (ADR-008, "Opening").
//!
//! The manifest is the only source of truth. Nothing in a log segment is read here: an entry the
//! manifest names is kept if its segment is long enough to hold it, and proven byte for byte only
//! when a restore reads it. The result is written as a new manifest generation, and then whatever
//! no live entry covers is truncated, punched or unlinked, before the store accepts any work. What
//! the drive does not give back stays for the next open, and counts as dead until then.
//!
//! In that order, because what is read here need not be durable: a deletion whose flush failed, or
//! whose process was killed before it, is in the page cache and nowhere else. If its bytes went
//! first and then the power, the manifest on the drive would still name them.
//!
//! Every look at the filesystem is a decision about what to delete. "Not there" and "could not
//! look" are therefore never the same answer: an error other than `NotFound` fails the open before
//! anything is deleted, and the next open finds everything where it was.
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use super::manifest::{read_all, replay, resume_generation, snapshot_ops, write_generation, Manifest, Replayed};
use super::{IoMode, OpenReport, Segment, State};
use crate::format::{
    manifest_file_name, parse_manifest_file_name, parse_segment_file_name, segment_file_name, Kind, Loc, ManifestHeader, Op, BLOCK, LOCK_FILE, MARKER_FILE,
    TMP_SUFFIX,
};
use crate::index::{Index, InsertError, Rec};
use crate::key::Namespace;
use crate::vfs::{DirEntry, OpenOpts, VFile, Vfs};
use crate::{is_full, SsdCacheError};

/// What recovery hands to the writer, besides the state it shares with the readers.
pub(crate) struct Recovered {
    pub manifest: Manifest,
    pub next_seq: u64,
    pub next_segment: u32,
    /// Allocated bytes no live record covers and no punch could return.
    pub dead_bytes: u64,
    /// Whether the report's `foreign_bytes` are all of them.
    pub foreign_counted: bool,
    pub lock: Arc<dyn VFile>,
    pub report: OpenReport,
}

pub(crate) fn is_namespace_dir(name: &str) -> bool {
    name.strip_prefix("ns-").is_some_and(|h| h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Another namespace in the same SSD prefix cache directory, with the storage it occupies.
pub(crate) struct Foreign {
    pub name: String,
    pub bytes: u64,
    pub modified: u64,
}

pub(crate) struct Others {
    pub namespaces: Vec<Foreign>,
    /// Whether every other namespace could be looked at. One that could not is missing above, and
    /// its bytes are unknown, not zero.
    pub complete: bool,
}

impl Others {
    pub fn bytes(&self) -> u64 {
        self.namespaces.iter().map(|f| f.bytes).sum()
    }
}

/// The other namespaces of `root`.
pub(crate) fn foreign_namespaces(vfs: &Arc<dyn Vfs>, root: &Path, own: &str) -> Others {
    let mut others = Others { namespaces: vec![], complete: true };
    let Ok(entries) = vfs.list(root) else { return Others { complete: false, ..others } };
    for e in entries.into_iter().filter(|e| e.is_dir && is_namespace_dir(&e.name) && e.name != own) {
        match vfs.list(&root.join(&e.name)) {
            Ok(files) => others.namespaces.push(Foreign {
                bytes: files.iter().map(|f| f.allocated).sum(),
                modified: files.iter().map(|f| f.modified).max().unwrap_or(0),
                name: e.name,
            }),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(_) => others.complete = false,
        }
    }
    others
}

/// Makes the entry of `root` durable in the directory above it, and so on up to the top: what is flushed in a new
/// directory is gone after a power cut if the directory is.
fn sync_above(vfs: &Arc<dyn Vfs>, root: &Path) -> io::Result<()> {
    use io::ErrorKind::{InvalidInput, PermissionDenied, ReadOnlyFilesystem, Unsupported};
    for above in root.ancestors().skip(1) {
        // A relative path begins in the working directory.
        let above = if above.as_os_str().is_empty() { Path::new(".") } else { above };
        match vfs.sync_dir(above) {
            // One that this process may not even open was made by somebody else, and so was one on a filesystem that
            // takes no writes or flushes no directories.
            Err(e) if matches!(e.kind(), PermissionDenied | ReadOnlyFilesystem | InvalidInput | Unsupported) => {}
            done => done?,
        }
    }
    Ok(())
}

pub(crate) fn recover(vfs: &Arc<dyn Vfs>, root: &Path, ns: &Namespace, io: IoMode) -> Result<(Recovered, State), SsdCacheError> {
    let layout = ns.layout();
    let own = ns.dir_name();
    let at = |what: &str| format!("{what} in {}", root.display());
    let mut report = OpenReport::default();

    // The directory and its marker: a directory that holds anything else is never adopted. The root
    // of a freshly made ext filesystem is empty but for `lost+found`.
    vfs.create_dir_all(root).map_err(|e| SsdCacheError::io(at("creating the directory"), e))?;
    let listing = vfs.list(root).map_err(|e| SsdCacheError::io(at("listing"), e))?;
    if !listing.iter().any(|e| e.name == MARKER_FILE && !e.is_dir) {
        if let Some(stranger) = listing.iter().find(|e| !(e.is_dir && (is_namespace_dir(&e.name) || e.name == "lost+found"))) {
            return Err(SsdCacheError::NotACacheDir(format!(
                "{} holds {:?} and has no {MARKER_FILE} marker; point --ssd-cache at an empty directory",
                root.display(),
                stranger.name
            )));
        }
        // Which of the directories are new nobody can say: whoever made them may have been stopped before this. Once the
        // marker is there, they are safe.
        sync_above(vfs, root).map_err(|e| SsdCacheError::io(at("flushing the directories above"), e))?;
        let marker = vfs.open(&root.join(MARKER_FILE), OpenOpts::CREATE).map_err(|e| SsdCacheError::io(at("creating the marker"), e))?;
        marker
            .write_at(0, b"sparkplug SSD prefix cache (ADR-008)\n")
            .and_then(|_| marker.sync_data())
            .and_then(|_| vfs.sync_dir(root))
            .map_err(|e| SsdCacheError::io(at("writing the marker"), e))?;
    }

    // The namespace and its lock.
    let dir = root.join(&own);
    let io_err = |what: &str, e: io::Error| SsdCacheError::io(format!("{what} in {}", dir.display()), e);
    vfs.create_dir_all(&dir).map_err(|e| io_err("creating the namespace", e))?;
    let lock = vfs.open(&dir.join(LOCK_FILE), OpenOpts::CREATE).map_err(|e| io_err("opening the lock", e))?;
    if !lock.try_lock().map_err(|e| io_err("locking", e))? {
        return Err(SsdCacheError::Locked(format!("another process serves this namespace from {}", dir.display())));
    }
    let direct = io != IoMode::Buffered;
    // A filesystem without direct I/O grants a buffered handle; an error here is something else.
    report.direct_io = direct && vfs.open(&dir.join(LOCK_FILE), OpenOpts::READ.direct(true)).map_err(|e| io_err("probing direct I/O", e))?.is_direct();
    if io == IoMode::Direct && !report.direct_io {
        return Err(SsdCacheError::Unsupported(format!("the filesystem of {} refuses O_DIRECT", root.display())));
    }

    // What is there.
    let mut generations: Vec<u64> = vec![];
    let mut leftovers: Vec<String> = vec![];
    let mut on_disk: HashMap<u32, DirEntry> = HashMap::new();
    for e in vfs.list(&dir).map_err(|e| io_err("listing", e))? {
        if e.is_dir {
            continue;
        }
        if let Some(g) = parse_manifest_file_name(&e.name) {
            generations.push(g);
        } else if e.name.strip_suffix(TMP_SUFFIX).is_some_and(|stem| parse_manifest_file_name(stem).is_some()) {
            leftovers.push(e.name);
        } else if let Some(id) = parse_segment_file_name(&e.name) {
            on_disk.insert(id, e);
        }
    }
    generations.sort_unstable_by(|a, b| b.cmp(a));
    if generations.is_empty() {
        // The namespace is new, or was when an open was stopped before this. What is saved in it is as safe as the
        // entry that it has itself, so there is no manifest before that is.
        vfs.sync_dir(root).map_err(|e| io_err("flushing the directory above", e))?;
    }

    // The highest generation that is ours. If its snapshot is damaged, the generation before it still says what that did,
    // where it could not be removed: the snapshot was taken at its end. Then its frames come first.
    let mut chosen: Option<Replayed> = None;
    for &g in &generations {
        let name = manifest_file_name(g);
        let bytes = match read_all(vfs, &dir.join(&name)) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            // It names entries this open would otherwise take for orphans and delete.
            Err(e) => return Err(io_err(&format!("reading {name} (nothing was changed; if it stays unreadable, delete the namespace to start empty)"), e)),
        };
        let own = ManifestHeader { generation: g, namespace: ns.key(), layout, snapshot_frames: 0, first_txn: 0 };
        let Some(r) = replay(&bytes, &own) else { continue };
        if let Some(newest) = &mut chosen {
            // One from further back would bring back all that has been deleted since. That is only better than nothing.
            if !r.is_damaged() && (g + 1 == newest.header.generation || newest.frames.is_empty()) {
                newest.frames.splice(..0, r.frames);
            }
            break;
        }
        let complete = r.complete;
        chosen = Some(r);
        if complete {
            break;
        }
    }
    match &chosen {
        None if !generations.is_empty() => {
            tracing::warn!(dir = %dir.display(), generations = generations.len(), "SSD prefix cache: no manifest is valid; starting empty");
        }
        Some(r) if r.is_damaged() => {
            let (generation, frames, lost) = (r.header.generation, r.frames.len(), r.lost_frames);
            tracing::warn!(dir = %dir.display(), generation, frames, lost, "SSD prefix cache: the manifest is damaged; what the lost frames said is gone, with all that hangs from it, unless an older one says it too");
        }
        _ => {}
    }

    // Replay.
    let mut index = Index::new(ns.key(), layout.stride as u64);
    let (mut next_seq, mut next_segment, mut next_txn) = (1u64, 1u32, 1u64);
    let mut dropped = 0u64;
    let mut gone = vec![];
    if let Some(r) = &chosen {
        report.replayed_generation = Some(r.header.generation);
        report.replayed_frames = r.frames.len() as u64;
        report.lost_frames = r.lost_frames;
        report.torn_tail = r.torn_tail;
        next_txn = r.next_txn;
        let snapshot = r.frames.iter().take(r.header.snapshot_frames as usize).flat_map(|f| &f.ops);
        index.reserve(snapshot.filter(|op| matches!(op, Op::Put { kind: Kind::Kv, .. })).count());
        let sane = |kind: Kind, loc: &Loc| loc.offset % BLOCK == 0 && loc.stored_bytes == layout.stored_bytes(kind);
        for frame in &r.frames {
            next_seq = next_seq.max(frame.next_seq);
            next_segment = next_segment.max(frame.next_segment);
            for op in &frame.ops {
                match op {
                    Op::Put { kind, key, parent, position, seq, loc, tick, .. } => {
                        next_seq = next_seq.max(seq + 1);
                        let rec = Rec { loc: *loc, seq: *seq };
                        let put = |index: &mut Index| match kind {
                            Kind::Kv => index.insert_kv(*key, *parent, *position, rec),
                            Kind::Checkpoint => index.set_ckpt(*key, rec, *tick),
                        };
                        let done = sane(*kind, loc)
                            && match put(&mut index) {
                                // A snapshot repeats what the generation before it says.
                                Err(InsertError::Exists) if index.holds(*kind, key, &rec) => true,
                                Err(InsertError::Exists) => index.supersede(*kind, key, *seq, &mut gone) && put(&mut index).is_ok(),
                                done => done.is_ok(),
                            };
                        dropped += !done as u64;
                    }
                    Op::Del { kind, key, loc } => {
                        index.remove_exact(*kind, key, loc, &mut gone);
                    }
                    Op::Touch { key, tick } => {
                        index.touch(key, *tick);
                    }
                }
            }
        }
    }
    gone.clear();

    // An entry whose log segment is missing or too short to hold it does not exist.
    let mut homeless: Vec<(Kind, crate::key::Key)> = vec![];
    for (key, n) in index.nodes() {
        let lost = |loc: &Loc| on_disk.get(&loc.segment).is_none_or(|e| e.len < loc.end());
        if n.kv.is_some_and(|r| lost(&r.loc)) {
            homeless.push((Kind::Kv, *key));
        } else if n.ckpt.is_some_and(|c| lost(&c.rec.loc)) {
            homeless.push((Kind::Checkpoint, *key));
        }
    }
    for (kind, key) in homeless {
        match kind {
            Kind::Kv => index.remove_subtree(&key, &mut gone),
            Kind::Checkpoint => index.remove_ckpt(&key, &mut gone),
        };
    }
    // Every remaining node must lead to a GDP checkpoint.
    index.prune_unanchored(&mut gone);
    report.dropped_records = dropped + gone.len() as u64;
    debug_assert_eq!(index.check(), Ok(()));

    // The result becomes a new generation; only then does anything go that it does not name.
    let mut ids: Vec<u32> = on_disk.keys().copied().collect();
    ids.sort_unstable();
    next_segment = next_segment.max(ids.last().map_or(0, |last| last + 1));
    let generation = generations.first().copied().unwrap_or(0) + 1;
    let manifest = match (write_generation(vfs, &dir, ns.key(), layout, generation, next_txn, next_seq, next_segment, snapshot_ops(&index)), &chosen) {
        (Ok(manifest), _) => manifest,
        // The one that is there says the same, but for what was found to be lost.
        (Err(e), Some(old)) if is_full(&e) && old.complete => {
            tracing::warn!(dir = %dir.display(), "SSD prefix cache: the filesystem is full; going on with the manifest that is there");
            resume_generation(vfs, &dir, old, &gone, next_seq, next_segment).map_err(|e| io_err("going on with the manifest", e))?
        }
        (Err(e), _) => return Err(io_err("writing the manifest", e)),
    };
    report.generation = manifest.generation;
    for g in generations.into_iter().filter(|&g| g != manifest.generation) {
        let _ = vfs.remove_file(&dir.join(manifest_file_name(g)));
    }
    for name in leftovers {
        let _ = vfs.remove_file(&dir.join(name));
    }

    // Log segments: unlink the ones nothing names; in the others keep exactly the live records.
    let mut extents: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
    for (_, n) in index.nodes() {
        for loc in n.kv.iter().map(|r| r.loc).chain(n.ckpt.iter().map(|c| c.rec.loc)) {
            extents.entry(loc.segment).or_default().push((loc.offset, loc.stored_bytes));
        }
    }
    // A drive that does not take that is no reason to go without the cache. What stays is counted as dead, and the next
    // open tries again.
    let stays = |error: &io::Error, id: u32| {
        tracing::warn!(%error, dir = %dir.display(), segment = id, "SSD prefix cache: what no live record covers could not be given back; it stays until the next start");
    };
    // A record counts as live again if the frame that deleted it is lost, and it may have no storage any more. If that was
    // the last frame, it looks like one that a crash has torn.
    let phantoms = chosen.as_ref().is_some_and(|r| r.is_damaged() || r.torn_tail);
    let mut segments = HashMap::new();
    let mut dead_bytes = 0u64;
    for id in ids {
        let entry = &on_disk[&id];
        let path = dir.join(segment_file_name(id));
        let Some(live) = extents.get_mut(&id) else {
            report.orphan_segments += 1;
            match vfs.remove_file(&path) {
                Ok(()) => report.reclaimed_bytes += entry.allocated,
                Err(e) => {
                    stays(&e, id);
                    dead_bytes += entry.allocated;
                }
            }
            continue;
        };
        live.sort_unstable();
        let file = vfs.open(&path, OpenOpts::WRITE.direct(direct)).map_err(|e| io_err("opening a log segment", e))?;
        let end = live.last().map_or(0, |(o, l)| o + l);
        let live_bytes: u64 = live.iter().map(|(_, l)| l).sum();
        let reclaim = || -> io::Result<()> {
            if entry.len > end {
                file.set_len(end)?;
            }
            if file.allocated()? > live_bytes || phantoms {
                // Something between the live records still holds storage: an aborted transaction,
                // or a deletion whose punch a crash prevented.
                let mut at = 0;
                for (offset, len) in live.iter() {
                    if *offset > at && !file.punch(at, offset - at)? {
                        break;
                    }
                    at = offset + len;
                }
            }
            Ok(())
        };
        if let Err(e) = reclaim() {
            stays(&e, id);
        }
        let allocated = file.allocated().map_err(|e| io_err("looking at a log segment", e))?;
        report.reclaimed_bytes += entry.allocated.saturating_sub(allocated);
        let dead = allocated.saturating_sub(live_bytes);
        dead_bytes += dead;
        segments.insert(id, Segment { file, live: live.len() as u32, pending: 0, dead_bytes: dead, len: end });
    }

    let others = foreign_namespaces(vfs, root, &own);
    report.foreign_bytes = others.bytes();
    let state = State { index, segments, drops: vec![], touched: vec![], prune: vec![] };
    Ok((Recovered { manifest, next_seq, next_segment, dead_bytes, foreign_counted: others.complete, lock, report }, state))
}

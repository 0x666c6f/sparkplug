//! The manifest file: writing a generation, appending a frame, and reading one back.
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::format::{align_up, manifest_file_name, Frame, Kind, Layout, ManifestHeader, Op, BLOCK, MANIFEST_HEADER_BYTES, TMP_SUFFIX};
use crate::index::{Index, Removed};
use crate::is_full;
use crate::key::Key;
use crate::vfs::{OpenOpts, VFile, Vfs};

/// Operations per frame of a snapshot: bounds what one damaged frame can cost.
const SNAPSHOT_FRAME_OPS: usize = 4096;

/// The manifest generation this process appends to. It wrote every byte of it, unless there was no room for a
/// generation of its own ([`resume_generation`]).
pub(crate) struct Manifest {
    pub file: Arc<dyn VFile>,
    pub len: u64,
    pub generation: u64,
    /// The transaction number of the next frame.
    pub next_txn: u64,
    /// The storage it takes at a time for the frames to come, and up to where it has some.
    room: u64,
    held: u64,
}

impl Manifest {
    fn new(file: Arc<dyn VFile>, len: u64, generation: u64, next_txn: u64) -> Manifest {
        Manifest { file, len, generation, next_txn, room: 0, held: 0 }
    }

    /// Holds storage for the frames to come from here on: `room` bytes at a time, and more when half of it is
    /// used. A filesystem that has nothing left then still takes the frame that says what is deleted, and the
    /// deletion gives it storage back.
    pub fn hold_room(&mut self, room: u64) {
        self.room = room;
        self.hold();
    }

    /// Looks after that storage. Returns whether a quarter of `room` is there at least, or this filesystem
    /// holds none for anybody: whether the next deletions can be recorded.
    pub fn hold(&mut self) -> bool {
        let end = align_up(self.len, BLOCK);
        // On a full filesystem there may be as much as the last process has left.
        for part in [self.room, self.room / 2, self.room / 4] {
            if self.room == 0 || self.held >= end + self.room / 2 {
                break;
            }
            match self.file.reserve(end, part) {
                Ok(true) => self.held = self.held.max(end + part),
                Err(e) if is_full(&e) => {}
                // It never will.
                _ => self.room = 0,
            }
        }
        self.room == 0 || self.held >= end + self.room / 4
    }

    /// Appends one frame and makes it durable: the commit point of whatever `ops` say. On an
    /// error nothing may be assumed about the frame; the caller stops writing for good.
    ///
    /// The frame starts on the next block boundary. Appending into the block that holds the end
    /// of the last durable frame would rewrite that block, and a drive that tears a block during
    /// a power cut could take an acknowledged transaction with it; past the boundary, only bytes
    /// nothing depends on yet are ever in flight.
    pub fn append(&mut self, ops: Vec<Op>, next_seq: u64, next_segment: u32, scratch: &mut Vec<u8>) -> io::Result<()> {
        scratch.clear();
        Frame { txn: self.next_txn, next_seq, next_segment, ops }.encode(scratch);
        let at = align_up(self.len, BLOCK);
        self.file.write_at(at, scratch)?;
        self.file.sync_data()?;
        self.len = at + scratch.len() as u64;
        self.next_txn += 1;
        self.hold();
        Ok(())
    }
}

/// The live index as `Put`s that replay into it: KV strips parents first, then GDP checkpoints.
///
/// Opening a store waits for this, and so does a lookup while the writer holds the index: what the
/// order goes by is copied out first, because a comparison that follows two references costs more
/// than all the rest.
pub(crate) fn snapshot_ops(index: &Index) -> Vec<Op> {
    let mut nodes: Vec<_> = index.nodes().map(|(k, n)| (n.position, *k, n)).collect();
    nodes.sort_unstable_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    let mut ops = Vec::with_capacity((index.strips() + index.checkpoints()) as usize);
    for &(_, key, n) in &nodes {
        if let Some(r) = n.kv {
            ops.push(Op::Put { kind: Kind::Kv, key, parent: n.parent, position: n.position, seq: r.seq, loc: r.loc, payload_bytes: 0, tick: 0 });
        }
    }
    for &(_, key, n) in &nodes {
        if let Some(c) = n.ckpt {
            ops.push(Op::Put {
                kind: Kind::Checkpoint,
                key,
                parent: n.parent,
                position: n.position,
                seq: c.rec.seq,
                loc: c.rec.loc,
                payload_bytes: 0,
                tick: c.tick,
            });
        }
    }
    ops
}

/// What a snapshot of this many records occupies, to decide when a manifest is mostly history.
pub(crate) fn snapshot_bytes(records: u64) -> u64 {
    MANIFEST_HEADER_BYTES as u64 + records * 120 + (records / SNAPSHOT_FRAME_OPS as u64 + 1) * 40
}

/// Writes generation `generation` holding `ops` as its snapshot: to a temporary file, flushed,
/// renamed into place, and the directory flushed. Only then does the generation exist.
///
/// If it fails for want of room ([`is_full`]), everything is as it was before.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_generation(
    vfs: &Arc<dyn Vfs>,
    dir: &Path,
    namespace: Key,
    layout: Layout,
    generation: u64,
    first_txn: u64,
    next_seq: u64,
    next_segment: u32,
    ops: Vec<Op>,
) -> io::Result<Manifest> {
    let frames = ops.len().div_ceil(SNAPSHOT_FRAME_OPS);
    let header = ManifestHeader { generation, namespace, layout, snapshot_frames: frames as u32, first_txn };
    let mut buf = Vec::with_capacity(snapshot_bytes(ops.len() as u64) as usize);
    buf.extend_from_slice(&header.encode());
    // The payload length is implied by the kind and the namespace; store it for a reader without either.
    let mut ops = ops.into_iter().map(|mut op| {
        if let Op::Put { kind, payload_bytes, .. } = &mut op {
            *payload_bytes = layout.payload_bytes(*kind);
        }
        op
    });
    let mut txn = first_txn;
    for _ in 0..frames {
        let ops = ops.by_ref().take(SNAPSHOT_FRAME_OPS).collect();
        Frame { txn, next_seq, next_segment, ops }.encode(&mut buf);
        txn += 1;
    }
    let name = manifest_file_name(generation);
    let (tmp, path) = (dir.join(format!("{name}{TMP_SUFFIX}")), dir.join(&name));
    let write = || {
        let file = vfs.open(&tmp, OpenOpts::CREATE)?;
        if file.size()? != 0 {
            // Left by a crash in the middle of an earlier rewrite.
            file.set_len(0)?;
        }
        file.write_at(0, &buf)?;
        file.sync_data()?;
        vfs.rename(&tmp, &path)?;
        Ok(file)
    };
    let file = write().inspect_err(|e| {
        if is_full(e) {
            // What there is of it takes room that others need.
            let _ = vfs.remove_file(&tmp);
        }
    })?;
    // From here on it may be there after a crash, or not. That is no question of room, whatever the error says.
    vfs.sync_dir(dir).map_err(io::Error::other)?;
    Ok(Manifest::new(file, buf.len() as u64, generation, txn))
}

/// Goes on with the whole generation `old` where the last process left it, because there is no room for a new
/// one. `gone` is what it names and the index does not hold.
///
/// A torn tail stays until the next frame is written over it: to cut it off would give away the storage that the
/// last process held behind it.
pub(crate) fn resume_generation(vfs: &Arc<dyn Vfs>, dir: &Path, old: &Replayed, gone: &[Removed], next_seq: u64, next_segment: u32) -> io::Result<Manifest> {
    let path = dir.join(manifest_file_name(old.header.generation));
    let file = vfs.open(&path, OpenOpts::WRITE)?;
    // What was read is not all on the drive if the last process was killed before a flush, or if one failed: then
    // the frame stays in memory, and no later flush takes it along. That can be the last frame only, and it lies
    // in blocks of its own. The snapshot was flushed before it got its name.
    let mut scratch = vec![];
    if let Some(last) = old.frames[old.header.snapshot_frames as usize..].last() {
        last.encode(&mut scratch);
        let at = old.end - scratch.len() as u64;
        // A frame that the drive has is left alone. Somebody may have been told of it, and a drive can lose the
        // block that it is writing when the power goes. Where nobody can say, that is the smaller risk: it lasts
        // for one flush, and a frame that never gets there would take every later one with it.
        if !vfs.on_drive(&path, at, &scratch) {
            file.write_at(at, &scratch)?;
        }
    }
    file.sync_data()?;
    vfs.sync_dir(dir)?;
    let mut manifest = Manifest::new(file, old.end, old.header.generation, old.header.first_txn + old.frames.len() as u64);
    if !gone.is_empty() {
        manifest.append(gone.iter().map(Removed::op).collect(), next_seq, next_segment, &mut scratch)?;
    }
    Ok(manifest)
}

/// A manifest generation as read back.
pub(crate) struct Replayed {
    pub header: ManifestHeader,
    /// The valid frames, in order, up to the first that is not.
    pub frames: Vec<Frame>,
    /// Where the last of them ends.
    pub end: u64,
    /// Whether every frame of the snapshot was among them.
    pub complete: bool,
    /// Whether bytes followed the last valid frame.
    pub torn_tail: bool,
}

/// Reads a manifest: its header, then frames while marker, length, CRC and transaction number
/// hold. `None` if the header itself is not valid.
pub(crate) fn replay(bytes: &[u8]) -> Option<Replayed> {
    let header = ManifestHeader::decode(bytes).ok()?;
    let mut at = MANIFEST_HEADER_BYTES;
    let mut frames = vec![];
    let mut txn = header.first_txn;
    loop {
        // A frame follows the one before it directly (a snapshot) or on the next block boundary,
        // after zeros (an appended one).
        let next = Frame::decode(&bytes[at..]).map(|f| (at, f)).or_else(|| {
            let aligned = (align_up(at as u64, BLOCK) as usize).min(bytes.len());
            (aligned > at && bytes[at..aligned].iter().all(|&b| b == 0)).then(|| Frame::decode(&bytes[aligned..]).map(|f| (aligned, f))).flatten()
        });
        let Some((start, (frame, n))) = next else { break };
        if frame.txn != txn {
            break;
        }
        txn += 1;
        at = start + n;
        frames.push(frame);
    }
    let complete = frames.len() >= header.snapshot_frames as usize;
    Some(Replayed { header, frames, end: at as u64, complete, torn_tail: at < bytes.len() })
}

/// Reads a whole file.
pub(crate) fn read_all(vfs: &Arc<dyn Vfs>, path: &Path) -> io::Result<Vec<u8>> {
    let file = vfs.open(path, OpenOpts::READ)?;
    let mut buf = vec![0u8; file.size()? as usize];
    file.read_at(0, &mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Loc;
    use crate::index::Rec;
    use crate::sim::SimFs;
    use std::path::PathBuf;

    fn key(n: u8) -> Key {
        Key([n; 32])
    }

    fn layout() -> Layout {
        Layout { stride: 64, strip_bytes: 1000, checkpoint_bytes: 3000 }
    }

    fn rec(seq: u64) -> Rec {
        Rec { loc: Loc { segment: 1, offset: seq * BLOCK, stored_bytes: BLOCK }, seq }
    }

    fn index() -> Index {
        let mut ix = Index::new(key(0), 64);
        ix.insert_kv(key(1), key(0), 64, rec(1)).unwrap();
        ix.insert_kv(key(2), key(1), 128, rec(2)).unwrap();
        ix.set_ckpt(key(2), rec(3), 5).unwrap();
        ix
    }

    fn setup() -> (Arc<dyn Vfs>, SimFs, PathBuf) {
        let sim = SimFs::new();
        let dir = PathBuf::from("/c/ns");
        sim.create_dir_all(&dir).unwrap();
        (Arc::new(sim.clone()), sim, dir)
    }

    #[test]
    fn a_generation_replays_into_the_index_it_was_written_from() {
        let (vfs, _sim, dir) = setup();
        let ix = index();
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 3, 10, 4, 2, snapshot_ops(&ix)).unwrap();
        assert_eq!((m.generation, m.next_txn), (3, 11));
        m.append(vec![Op::Touch { key: key(2), tick: 9 }], 4, 2, &mut vec![]).unwrap();
        let bytes = read_all(&vfs, &dir.join(manifest_file_name(3))).unwrap();
        assert_eq!(bytes.len() as u64, m.len);
        let r = replay(&bytes).unwrap();
        assert!(r.complete && !r.torn_tail);
        assert_eq!((r.header.generation, r.header.snapshot_frames, r.header.first_txn), (3, 1, 10));
        assert_eq!(r.frames.len(), 2);
        assert_eq!(r.frames[0].ops.len(), 3);
        // Parents come before children, KV strips before GDP checkpoints.
        let kinds: Vec<(Kind, u64)> =
            r.frames[0].ops.iter().map(|op| if let Op::Put { kind, position, .. } = op { (*kind, *position) } else { unreachable!() }).collect();
        assert_eq!(kinds, vec![(Kind::Kv, 64), (Kind::Kv, 128), (Kind::Checkpoint, 128)]);
        assert!(matches!(r.frames[0].ops[2], Op::Put { payload_bytes: 3000, tick: 5, .. }));
    }

    #[test]
    fn a_torn_tail_ends_the_replay_and_a_cut_snapshot_is_incomplete() {
        let (vfs, _sim, dir) = setup();
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 1, 1, 4, 2, snapshot_ops(&index())).unwrap();
        let snapshot_end = m.len as usize;
        m.append(vec![Op::Touch { key: key(2), tick: 9 }], 4, 2, &mut vec![]).unwrap();
        let bytes = read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap();
        assert_eq!(bytes.len(), BLOCK as usize + 88, "an appended frame starts on a block boundary");
        // Any cut inside the appended frame: the snapshot is whole, the tail is torn.
        for cut in BLOCK as usize + 1..bytes.len() {
            let r = replay(&bytes[..cut]).unwrap();
            assert!(r.complete && r.torn_tail && r.frames.len() == 1, "cut at {cut}");
        }
        // Any cut inside the snapshot: incomplete.
        for cut in [MANIFEST_HEADER_BYTES, MANIFEST_HEADER_BYTES + 1, snapshot_end - 1] {
            let r = replay(&bytes[..cut]).unwrap();
            assert!(!r.complete && r.frames.is_empty(), "cut at {cut}");
        }
        assert!(replay(&bytes[..MANIFEST_HEADER_BYTES - 1]).is_none(), "no header, no manifest");
        // A frame with the wrong transaction number is not this manifest's next frame.
        let mut wrong = bytes[..snapshot_end].to_vec();
        Frame { txn: 7, next_seq: 4, next_segment: 2, ops: vec![] }.encode(&mut wrong);
        let r = replay(&wrong).unwrap();
        assert!(r.torn_tail && r.frames.len() == 1);
    }

    #[test]
    fn appended_frames_never_share_a_block_with_a_durable_one() {
        let (vfs, sim, dir) = setup();
        let path = dir.join(manifest_file_name(1));
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 1, 1, 4, 2, snapshot_ops(&index())).unwrap();
        for tick in 0..3 {
            m.append(vec![Op::Touch { key: key(2), tick }], 4, 2, &mut vec![]).unwrap();
        }
        // The next frame is in flight when the power goes, and the drive garbles the blocks it
        // was writing: every frame acknowledged before it is still there.
        let durable = sim.read_file(&path).unwrap();
        let mut torn = durable.clone();
        torn.resize(align_up(m.len, BLOCK) as usize, 0);
        torn.extend((0..BLOCK).map(|i| (i * 131 + 7) as u8));
        let r = replay(&torn).unwrap();
        assert!(r.complete && r.torn_tail);
        assert_eq!(r.frames.len(), 4, "the snapshot and three appended frames");
        assert_eq!(r.frames.iter().map(|f| f.txn).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
        // Zeros between frames are not a torn tail; anything else in them ends the replay.
        assert!(!replay(&durable).unwrap().torn_tail);
        let mut stray = durable.clone();
        stray[m.len as usize - 89] = 1;
        assert!(replay(&stray).unwrap().frames.len() < 4);
    }

    #[test]
    fn an_empty_index_is_a_complete_generation_with_no_frames() {
        let (vfs, _sim, dir) = setup();
        let m = write_generation(&vfs, &dir, key(0), layout(), 1, 1, 1, 1, vec![]).unwrap();
        assert_eq!(m.len, MANIFEST_HEADER_BYTES as u64);
        let r = replay(&read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap()).unwrap();
        assert!(r.complete && r.frames.is_empty() && !r.torn_tail);
    }

    #[test]
    fn a_large_snapshot_is_split_into_frames_with_consecutive_numbers() {
        let (vfs, _sim, dir) = setup();
        let ops: Vec<Op> = (0..10_000u64).map(|i| Op::Touch { key: key((i % 251) as u8), tick: i }).collect();
        let m = write_generation(&vfs, &dir, key(0), layout(), 1, 100, 1, 1, ops.clone()).unwrap();
        assert_eq!(m.next_txn, 103);
        let r = replay(&read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap()).unwrap();
        assert!(r.complete);
        assert_eq!(r.frames.iter().map(|f| f.ops.len()).collect::<Vec<_>>(), vec![4096, 4096, 1808]);
        assert_eq!(r.frames.iter().map(|f| f.txn).collect::<Vec<_>>(), vec![100, 101, 102]);
        assert_eq!(r.frames.into_iter().flat_map(|f| f.ops).collect::<Vec<_>>(), ops, "every operation, in order");
    }

    #[test]
    fn a_generation_is_invisible_until_its_rename_is_durable() {
        use crate::sim::OpKind;
        let (vfs, sim, dir) = setup();
        // Crash at every operation of writing a generation: afterwards either no manifest of that
        // name exists, or a complete one does.
        let total = {
            let before = sim.ops();
            write_generation(&vfs, &dir, key(0), layout(), 1, 1, 4, 2, snapshot_ops(&index())).unwrap();
            sim.ops() - before
        };
        for at in 0..total {
            let sim = SimFs::new();
            sim.create_dir_all(&dir).unwrap();
            let vfs: Arc<dyn Vfs> = Arc::new(sim.clone());
            sim.crash_at(at);
            assert!(write_generation(&vfs, &dir, key(0), layout(), 1, 1, 4, 2, snapshot_ops(&index())).is_err());
            let image = sim.crash_image().unwrap();
            for (bytes, dirs) in image.variants(4) {
                let after = image.materialize(bytes, dirs);
                if let Some(m) = after.read_file(&dir.join(manifest_file_name(1))) {
                    let r = replay(&m);
                    // A torn rename target can only come from bytes that were never flushed before the
                    // rename; the function flushes first, so what is visible is whole.
                    assert!(r.is_some_and(|r| r.complete && !r.torn_tail), "crash at op {at} ({:?}), {bytes:?} {dirs:?}", image.interrupted);
                }
            }
        }
        assert!(sim.trace().iter().any(|(k, _)| *k == OpKind::Rename));
    }
}

//! The manifest file: writing a generation, appending a frame, and reading one back.
use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::format::{
    align_up, manifest_file_name, Frame, Kind, Layout, ManifestHeader, Op, RecordError, BLOCK, EMPTY_FRAME_BYTES, MANIFEST_HEADER_BYTES, TMP_SUFFIX,
};
use crate::index::{Index, Node, Rec, Removed};
use crate::is_full;
use crate::key::Key;
use crate::vfs::{OpenOpts, VFile, Vfs};

/// Operations per frame of a snapshot, about as many as a block holds. A frame is valid as a whole or not at all: the
/// shorter it is, the less goes with a block that has gone bad.
const SNAPSHOT_FRAME_OPS: usize = 32;

/// Deletions per frame of what an open found to be lost. A frame of any length would do, but not above the format's limit.
const GONE_FRAME_OPS: usize = 4096;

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
        // On a full filesystem there may be as much as the last process has left.
        self.held >= self.end() + self.room / 2 || [self.room, self.room / 2, self.room / 4].into_iter().any(|part| self.holds(part))
    }

    /// Whether there is storage for the next `bytes`, after taking what is missing, or this filesystem holds none for
    /// anybody.
    pub fn holds(&mut self, bytes: u64) -> bool {
        let end = self.end();
        if self.room > 0 && self.held < end + bytes {
            match self.file.reserve(end, bytes) {
                Ok(true) => self.held = end + bytes,
                Err(e) if is_full(&e) => return false,
                // It never will.
                _ => self.room = 0,
            }
        }
        true
    }

    /// Where the next frame goes.
    fn end(&self) -> u64 {
        align_up(self.len, BLOCK)
    }

    /// Appends one frame and makes it durable: the commit point of whatever `ops` say. `false` if there is no
    /// storage for it, and nothing has been written. On an error nothing may be assumed about the frame; the
    /// caller stops writing for good.
    ///
    /// The frame starts on the next block boundary. Appending into the block that holds the end
    /// of the last durable frame would rewrite that block, and a drive that tears a block during
    /// a power cut could take an acknowledged transaction with it; past the boundary, only bytes
    /// nothing depends on yet are ever in flight.
    pub fn append(&mut self, ops: Vec<Op>, next_seq: u64, next_segment: u32, scratch: &mut Vec<u8>) -> io::Result<bool> {
        scratch.clear();
        Frame { txn: self.next_txn, next_seq, next_segment, ops }.encode(scratch);
        if !self.holds(scratch.len() as u64) {
            return Ok(false);
        }
        let at = self.end();
        self.file.write_at(at, scratch)?;
        self.file.sync_data()?;
        self.len = at + scratch.len() as u64;
        self.next_txn += 1;
        self.hold();
        Ok(true)
    }
}

/// The live index as `Put`s that replay into it, in the order the records were written in: whatever a record hangs from
/// was there before it. Neighbours are mostly records of one conversation then, so a bad block of the snapshot costs
/// those few conversations it has records of. In an order by position it would cost nearly all of them a KV strip.
///
/// Opening a store waits for this, and so does a lookup while the writer holds the index: what the
/// order goes by is copied out first, because a comparison that follows two references costs more
/// than all the rest.
pub(crate) fn snapshot_ops(index: &Index) -> Vec<Op> {
    let mut records = Vec::with_capacity((index.strips() + index.checkpoints()) as usize);
    for (key, n) in index.nodes() {
        records.extend(n.kv.map(|rec| (rec, Kind::Kv, 0, key, n)));
        records.extend(n.ckpt.map(|c| (c.rec, Kind::Checkpoint, c.tick, key, n)));
    }
    records.sort_unstable_by_key(|(rec, ..)| rec.seq);
    let put = |(rec, kind, tick, key, n): (Rec, Kind, u64, &Key, &Node)| Op::Put {
        kind,
        key: *key,
        parent: n.parent,
        position: n.position,
        seq: rec.seq,
        loc: rec.loc,
        payload_bytes: 0,
        tick,
    };
    records.into_iter().map(put).collect()
}

/// How many frames a snapshot of this many operations has. One at least: the next free numbers are in the frames, and
/// a store that is empty must not begin to count again. By its numbers a record is told from any other.
fn snapshot_frames(ops: usize) -> usize {
    ops.div_ceil(SNAPSHOT_FRAME_OPS).max(1)
}

/// What a snapshot of this many records occupies, to decide when a manifest is mostly history.
pub(crate) fn snapshot_bytes(records: u64) -> u64 {
    MANIFEST_HEADER_BYTES as u64 + records * 120 + (snapshot_frames(records as usize) * EMPTY_FRAME_BYTES) as u64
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
    let frames = snapshot_frames(ops.len());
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
    if let Some(last) = old.frames.last().filter(|f| f.txn >= old.header.after_snapshot()) {
        last.encode(&mut scratch);
        let at = old.last_at;
        // A frame that the drive has is left alone. Somebody may have been told of it, and a drive can lose the
        // block that it is writing when the power goes. Where nobody can say, that is the smaller risk: it lasts
        // for one flush, and what hangs from a frame that never gets there would be lost for good. Where the look
        // fails, and fails again, nothing is written: the next open may get an answer.
        let there = vfs.on_drive(&path, at, &scratch).or_else(|_| vfs.on_drive(&path, at, &scratch))?;
        if there != Some(true) {
            file.write_at(at, &scratch)?;
        }
    }
    file.sync_data()?;
    vfs.sync_dir(dir)?;
    let mut manifest = Manifest::new(file, old.end, old.header.generation, old.next_txn);
    for some in gone.chunks(GONE_FRAME_OPS) {
        // It holds no storage yet: if there is none, that is an error here.
        manifest.append(some.iter().map(Removed::op).collect(), next_seq, next_segment, &mut scratch)?;
    }
    Ok(manifest)
}

/// A manifest generation as read back.
pub(crate) struct Replayed {
    pub header: ManifestHeader,
    /// The valid frames, in the order of their numbers.
    pub frames: Vec<Frame>,
    /// Where the last of them is.
    pub last_at: u64,
    /// Where nothing valid lies any more.
    pub end: u64,
    /// The transaction number of the frame that comes after them.
    pub next_txn: u64,
    /// How many frames before that one are not valid any more.
    pub lost_frames: u64,
    /// Whether the header is valid, and every frame of the snapshot.
    pub complete: bool,
    /// Whether bytes follow the last valid frame.
    pub torn_tail: bool,
}

impl Replayed {
    /// Whether some of what the manifest said is lost.
    pub fn is_damaged(&self) -> bool {
        self.lost_frames > 0 || !self.complete
    }
}

/// Reads the manifest that `own` is the header of, but for the numbers of the frames. `None` if it is another
/// manifest, or if there is no saying which.
///
/// Every valid frame counts, wherever it lies, in the order of the numbers. A crash can tear the last frame only,
/// because nothing is written behind a frame before its flush has returned. So where bytes are no frame and there is a
/// later one, they have been one that was acknowledged and has been damaged since; or they are what a shorter frame has
/// left of a torn one ([`resume_generation`]). Either way every transaction can be replayed without the others, and one
/// that hangs from what is lost is seen to do so by the tree.
pub(crate) fn replay(bytes: &[u8], own: &ManifestHeader) -> Option<Replayed> {
    let header = match ManifestHeader::decode(bytes) {
        Ok(h) if (h.generation, h.namespace, &h.layout) == (own.generation, own.namespace, &own.layout) => Some(h),
        // It is damaged. All that is missing then is the number of the first frame, and how many the snapshot has.
        Err(RecordError::Crc) => None,
        _ => return None,
    };
    // A frame from before the first one is of an earlier generation: the drive has lost a write to where that was.
    let first_txn = header.as_ref().map_or(0, |h| h.first_txn);
    let mut found: BTreeMap<u64, (usize, Frame)> = BTreeMap::new();
    let (mut at, mut end) = (MANIFEST_HEADER_BYTES, MANIFEST_HEADER_BYTES);
    while at < bytes.len() {
        match Frame::decode(&bytes[at..]) {
            Some((frame, n)) if frame.txn >= first_txn => {
                found.entry(frame.txn).or_insert((at, frame));
                at += n;
                end = at;
            }
            // Every part of a manifest is a multiple of eight bytes long.
            _ => at += 8,
        }
    }
    let intact = header.is_some();
    let header = match header {
        Some(h) => h,
        None => ManifestHeader { first_txn: *found.keys().next()?, snapshot_frames: 0, ..own.clone() },
    };
    let complete = intact && found.range(..header.after_snapshot()).count() == header.snapshot_frames as usize;
    // Of the snapshot it is known how many there were.
    let next_txn = found.keys().next_back().map_or(0, |last| last.saturating_add(1)).max(header.after_snapshot());
    let lost_frames = (next_txn - header.first_txn).saturating_sub(found.len() as u64);
    let last_at = found.values().next_back().map_or(end, |(at, _)| *at) as u64;
    let frames = found.into_values().map(|(_, frame)| frame).collect();
    Some(Replayed { header, frames, last_at, end: end as u64, next_txn, lost_frames, complete, torn_tail: end < bytes.len() })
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

    /// Replays a manifest of the generation `generation` that this module wrote.
    fn replay_of(generation: u64, bytes: &[u8]) -> Option<Replayed> {
        replay(bytes, &ManifestHeader { generation, namespace: key(0), layout: layout(), snapshot_frames: 0, first_txn: 0 })
    }

    fn setup() -> (Arc<dyn Vfs>, SimFs, PathBuf) {
        let dir = PathBuf::from("/c/ns");
        let sim = SimFs::with_dir(&dir);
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
        let r = replay_of(3, &bytes).unwrap();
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
            let r = replay_of(1, &bytes[..cut]).unwrap();
            assert!(r.complete && r.torn_tail && r.frames.len() == 1, "cut at {cut}");
        }
        // Any cut inside the snapshot: incomplete.
        for cut in [MANIFEST_HEADER_BYTES, MANIFEST_HEADER_BYTES + 1, snapshot_end - 1] {
            let r = replay_of(1, &bytes[..cut]).unwrap();
            assert!(!r.complete && r.frames.is_empty(), "cut at {cut}");
        }
        assert!(replay_of(1, &bytes[..MANIFEST_HEADER_BYTES - 1]).is_none(), "no header, no manifest");
        // A frame with a number from before this generation is none of its frames.
        let mut wrong = bytes[..snapshot_end].to_vec();
        Frame { txn: 0, next_seq: 4, next_segment: 2, ops: vec![] }.encode(&mut wrong);
        let r = replay_of(1, &wrong).unwrap();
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
        let r = replay_of(1, &torn).unwrap();
        assert!(r.complete && r.torn_tail);
        assert_eq!(r.frames.len(), 4, "the snapshot and three appended frames");
        assert_eq!(r.frames.iter().map(|f| f.txn).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
        // Zeros between frames are not a torn tail, and neither is anything else in them.
        assert!(!replay_of(1, &durable).unwrap().torn_tail);
        let mut stray = durable.clone();
        stray[m.len as usize - 89] = 1;
        let r = replay_of(1, &stray).unwrap();
        assert_eq!((r.frames.len(), r.lost_frames, r.torn_tail), (4, 0, false));
    }

    /// The numbers of the records and of the log segments go on after an empty index: a record is known by them.
    #[test]
    fn an_empty_index_is_a_complete_generation_that_keeps_the_numbers() {
        let (vfs, _sim, dir) = setup();
        let m = write_generation(&vfs, &dir, key(0), layout(), 1, 1, 70, 9, vec![]).unwrap();
        assert_eq!(m.len, snapshot_bytes(0));
        let r = replay_of(1, &read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap()).unwrap();
        assert!(r.complete && !r.torn_tail);
        assert_eq!(r.frames, [Frame { txn: 1, next_seq: 70, next_segment: 9, ops: vec![] }]);
        assert_eq!((m.next_txn, r.next_txn, r.lost_frames), (2, 2, 0));
    }

    /// Earlier builds put 4,096 operations into a frame of the snapshot, and wrote none for an empty index.
    #[test]
    fn a_generation_of_an_earlier_build_is_whole() {
        let header = |snapshot_frames| ManifestHeader { generation: 1, namespace: key(0), layout: layout(), snapshot_frames, first_txn: 5 };
        let frame = |txn, ops| Frame { txn, next_seq: 9, next_segment: 2, ops: (0..ops).map(|tick| Op::Touch { key: key(2), tick }).collect() };
        let mut empty = header(0).encode().to_vec();
        let mut full = header(2).encode().to_vec();
        frame(5, 4096).encode(&mut full);
        frame(6, 10).encode(&mut full);
        for (bytes, frames) in [(&mut empty, 0), (&mut full, 2)] {
            let r = replay_of(1, bytes).unwrap();
            assert_eq!((r.complete, r.frames.len(), r.lost_frames, r.torn_tail), (true, frames, 0, false));
            assert_eq!((r.next_txn, r.end), (5 + frames as u64, bytes.len() as u64));
            // And what was committed after it.
            bytes.resize(align_up(bytes.len() as u64, BLOCK) as usize, 0);
            frame(r.next_txn, 3).encode(bytes);
            let r = replay_of(1, bytes).unwrap();
            assert_eq!((r.complete, r.frames.len(), r.lost_frames, r.torn_tail), (true, frames + 1, 0, false));
        }
    }

    /// A generation with a snapshot of three frames and four appended ones, one of them longer than a block, and
    /// where the bytes are that each of them has to answer for: the four that pad its end are nobody's.
    fn seven_frames() -> (Vec<u8>, Vec<Frame>, Vec<std::ops::Range<usize>>) {
        let (vfs, _sim, dir) = setup();
        let touches = |n: u64| (0..n).map(|tick| Op::Touch { key: key((tick % 251) as u8), tick }).collect::<Vec<Op>>();
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 1, 10, 4, 2, touches(2 * SNAPSHOT_FRAME_OPS as u64 + 5)).unwrap();
        for n in [1, 200, 3, 2] {
            m.append(touches(n), 4, 2, &mut vec![]).unwrap();
        }
        let bytes = read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap();
        let (mut frames, mut places, mut at) = (vec![], vec![], MANIFEST_HEADER_BYTES);
        while at < bytes.len() {
            if frames.len() >= 3 {
                at = align_up(at as u64, BLOCK) as usize;
            }
            let (frame, n) = Frame::decode(&bytes[at..]).unwrap();
            places.push(at..at + n - 4);
            frames.push(frame);
            at += n;
        }
        assert_eq!(frames.iter().map(|f| f.txn).collect::<Vec<_>>(), (10..17).collect::<Vec<_>>());
        (bytes, frames, places)
    }

    /// Whatever goes bad in a manifest costs the frames it touches. The ones behind them were acknowledged as well.
    #[test]
    fn damage_costs_the_frames_it_touches_and_none_behind_them() {
        let (bytes, frames, places) = seven_frames();
        let check = |bad: &[u8], hit: std::ops::Range<usize>| {
            let touched = |i: usize| places[i].start < hit.end && hit.start < places[i].end;
            let left: Vec<&Frame> = (0..7).filter(|&i| !touched(i)).map(|i| &frames[i]).collect();
            let r = replay_of(1, bad).unwrap();
            assert_eq!(r.frames.iter().map(|f| f.txn).collect::<Vec<_>>(), left.iter().map(|f| f.txn).collect::<Vec<_>>(), "bytes {hit:?}");
            assert!(r.frames.iter().eq(left.iter().copied()));
            // What is missing before a frame that is there has been there once. Behind the last of them it may also
            // be the end of a run that was cut short, unless it is the snapshot.
            let last = r.frames.last().unwrap().txn.max(12);
            assert_eq!((r.next_txn, r.lost_frames), (last + 1, last + 1 - 10 - r.frames.len() as u64), "bytes {hit:?}");
            assert_eq!((r.complete, r.torn_tail), (!(0..3).any(touched), touched(6)), "bytes {hit:?}");
        };
        check(&bytes, 0..0);
        for at in (MANIFEST_HEADER_BYTES..bytes.len()).step_by(37) {
            let mut bad = bytes.clone();
            bad[at] ^= 0x10;
            check(&bad, at..at + 1);
        }
        // With a bad header all of them are there, and nobody can say that these are all.
        for at in [9, 70, MANIFEST_HEADER_BYTES - 1] {
            let mut bad = bytes.clone();
            bad[at] ^= 0x10;
            let r = replay_of(1, &bad).unwrap();
            assert!(!r.complete && r.frames == frames, "byte {at}");
            assert_eq!((r.next_txn, r.lost_frames, r.torn_tail), (17, 0, false), "byte {at}");
        }
        // A whole block that the drive never wrote, or wrote something else to. The first one has the header.
        for block in (BLOCK as usize..bytes.len()).step_by(BLOCK as usize) {
            let place = block..(block + BLOCK as usize).min(bytes.len());
            for noise in [0u8, 0xA5] {
                let mut bad = bytes.clone();
                bad[place.clone()].iter_mut().enumerate().for_each(|(i, b)| *b = noise.wrapping_mul(i as u8));
                check(&bad, place.clone());
            }
        }
    }

    /// A drive can write a block to the wrong place. The frame in it counts all the same, and once, and as many
    /// others are lost as it has hit.
    #[test]
    fn a_frame_counts_where_its_number_says_and_not_where_it_lies() {
        let (vfs, _sim, dir) = setup();
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 1, 5, 4, 2, snapshot_ops(&index())).unwrap();
        for tick in 0..8 {
            m.append(vec![Op::Touch { key: key(2), tick }], 4, 2, &mut vec![]).unwrap();
        }
        let bytes = read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap();
        let block = |i: usize| i * BLOCK as usize..((i + 1) * BLOCK as usize).min(bytes.len());
        let all = replay_of(1, &bytes).unwrap().frames;
        // Block `i` has the frame with the number 5 + `i`.
        for from in 1..9 {
            for to in (1..9).filter(|&to| to != from) {
                for lost in [false, true] {
                    let mut bad = bytes.clone();
                    let n = block(from).len().min(block(to).len());
                    bad.copy_within(block(from).start..block(from).start + n, block(to).start);
                    if lost {
                        // It has never got to its own.
                        bad[block(from)].fill(0);
                    }
                    let r = replay_of(1, &bad).unwrap();
                    let left: Vec<&Frame> = all.iter().filter(|f| f.txn != 5 + to as u64).collect();
                    assert!(r.frames.iter().eq(left), "block {from} at the place of {to}, lost: {lost}");
                    assert!(r.end as usize <= bytes.len() && r.next_txn == if to == 8 { 13 } else { 14 });
                }
            }
        }
        // A number from before this generation is what the drive had there before.
        for (txn, frames, next_txn, lost_frames) in [(4, 1, 6, 0), (5, 1, 6, 0), (6, 2, 7, 0), (9, 2, 10, 3), (u64::MAX, 2, u64::MAX, u64::MAX - 7)] {
            let mut m = bytes[..block(0).end].to_vec();
            Frame { txn, next_seq: 9, next_segment: 2, ops: vec![] }.encode(&mut m);
            let r = replay_of(1, &m).unwrap();
            assert_eq!((r.frames.len(), r.next_txn, r.lost_frames), (frames, next_txn, lost_frames), "number {txn}");
        }
    }

    /// On a full filesystem a process goes on where a crash tore the last frame, and what it writes there may be
    /// shorter. What is left of the torn one lies between two frames that were acknowledged.
    #[test]
    fn a_frame_that_there_is_no_storage_for_is_not_written() {
        let (vfs, sim, dir) = setup();
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 1, 1, 9, 2, snapshot_ops(&index())).unwrap();
        m.hold_room(4 * BLOCK);
        sim.fill();
        let mut scratch = vec![];
        let mut touch = |m: &mut Manifest| m.append(vec![Op::Touch { key: key(1), tick: 1 }], 9, 2, &mut scratch).unwrap();
        let written = (0..9).filter(|_| touch(&mut m)).count();
        assert_eq!(written, 4, "one for every block that it holds");
        let r = replay_of(1, &read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap()).unwrap();
        assert_eq!((r.frames.len(), r.torn_tail, r.end, r.next_txn), (1 + 4, false, m.len, m.next_txn));
        // With room again it goes on where it was.
        sim.set_capacity(u64::MAX);
        assert!(touch(&mut m));
        let r = replay_of(1, &read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap()).unwrap();
        assert_eq!((r.frames.len(), r.lost_frames), (1 + 5, 0));
    }

    #[test]
    fn the_rest_of_a_torn_frame_does_not_hide_the_ones_written_after_it() {
        let (vfs, sim, dir) = setup();
        let path = dir.join(manifest_file_name(1));
        let read = || replay_of(1, &read_all(&vfs, &path).unwrap()).unwrap();
        let touch = |tick| vec![Op::Touch { key: key(2), tick }];
        let mut m = write_generation(&vfs, &dir, key(0), layout(), 1, 1, 4, 2, snapshot_ops(&index())).unwrap();
        m.append(touch(1), 4, 2, &mut vec![]).unwrap();
        let torn = align_up(m.len, BLOCK) as usize;
        m.append((0..300).map(|tick| Op::Touch { key: key(1), tick }).collect(), 4, 2, &mut vec![]).unwrap();
        let mut bytes = sim.read_file(&path).unwrap();
        bytes[torn..torn + 100].fill(0);
        sim.overwrite(&path, bytes);
        let old = read();
        assert_eq!((old.frames.len(), old.torn_tail, old.next_txn), (2, true, 3));
        let mut m = resume_generation(&vfs, &dir, &old, &[], 4, 2).unwrap();
        for tick in 2..8 {
            m.append(touch(tick), 4, 2, &mut vec![]).unwrap();
            let r = read();
            assert_eq!(r.frames.iter().map(|f| f.txn).collect::<Vec<_>>(), (1..=tick + 1).collect::<Vec<_>>());
            assert_eq!((r.end, r.next_txn, r.lost_frames), (m.len, m.next_txn, 0));
        }
        assert!(!read().torn_tail, "it is all overwritten by now");
    }

    #[test]
    fn a_large_snapshot_is_split_into_frames_with_consecutive_numbers() {
        let (vfs, _sim, dir) = setup();
        const N: usize = SNAPSHOT_FRAME_OPS;
        let ops: Vec<Op> = (0..2 * N as u64 + 9).map(|i| Op::Touch { key: key((i % 251) as u8), tick: i }).collect();
        let m = write_generation(&vfs, &dir, key(0), layout(), 1, 100, 1, 1, ops.clone()).unwrap();
        assert_eq!(m.next_txn, 103);
        let r = replay_of(1, &read_all(&vfs, &dir.join(manifest_file_name(1))).unwrap()).unwrap();
        assert!(r.complete);
        assert_eq!(r.frames.iter().map(|f| f.ops.len()).collect::<Vec<_>>(), vec![N, N, 9]);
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
            let sim = SimFs::with_dir(&dir);
            let vfs: Arc<dyn Vfs> = Arc::new(sim.clone());
            sim.crash_at(at);
            assert!(write_generation(&vfs, &dir, key(0), layout(), 1, 1, 4, 2, snapshot_ops(&index())).is_err());
            let image = sim.crash_image().unwrap();
            for (bytes, dirs) in image.variants(4) {
                let after = image.materialize(bytes, dirs);
                if let Some(m) = after.read_file(&dir.join(manifest_file_name(1))) {
                    let r = replay_of(1, &m);
                    // A torn rename target can only come from bytes that were never flushed before the
                    // rename; the function flushes first, so what is visible is whole.
                    assert!(r.is_some_and(|r| r.complete && !r.torn_tail), "crash at op {at} ({:?}), {bytes:?} {dirs:?}", image.interrupted);
                }
            }
        }
        assert!(sim.trace().iter().any(|(k, _)| *k == OpKind::Rename));
    }
}

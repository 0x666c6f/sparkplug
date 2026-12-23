//! Random damage of the manifest (ADR-008, "Opening"): it costs the transactions that it hits, with what hangs from
//! them, and nothing else.
//!
//! Every case lets a few processes save conversations that branch off each other, under a budget that makes them evict,
//! so that the manifest at the end has a snapshot and then commits, deletions and touches in an order that nobody
//! thought of. Then the drive spoils it: a bit flips, blocks are lost or hold noise, one lands in the place of another,
//! the end is cut off. What the next open has to find is written down here a second time ([`Model`]), from the frames
//! whose bytes are still somewhere, without a tree and without a word on how a manifest is read. Sometimes the generation
//! before it is still there, because it could not be removed: then that says what a damaged snapshot does not any more.
//!
//! - every record they name that leads from the root to a restore point is there, and no other one;
//! - a deletion that is lost brings back what it deleted. That can be unreadable, and nothing else can;
//! - every byte of the log is of a record that can be read, or counts as dead;
//! - no restore delivers a wrong byte, and each comes to what is left (`testing::expected`);
//! - the store goes on: what is saved now is there at the next open, and after a power cut.
//!
//! In some cases the filesystem is full, and there is no room for another manifest: then the damaged one goes on, or
//! the open says that it needs room and has changed nothing.
//!
//! A case is a function of its seed. A failure prints it; `SPARKPLUG_SSD_SEED=n` runs that case alone,
//! `SPARKPLUG_SSD_HISTORIES=n` runs more of them.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sparkplug_ssd_cache::format::{
    align_up, manifest_file_name, parse_manifest_file_name, segment_file_name, Frame, Loc, ManifestHeader, Op, BLOCK, MANIFEST_HEADER_BYTES,
};
use sparkplug_ssd_cache::sim::{DirOps, Fault, OpKind, SimFs, Unsynced};
use sparkplug_ssd_cache::testing::{audit_except, exact, exact_up_to, expected, prompt, replay_histories, restore, spill, Rng};
use sparkplug_ssd_cache::vfs::Vfs;
use sparkplug_ssd_cache::{Entry, Key, Kind, Namespace, NamespaceBuilder, OpenReport, SsdCacheConfig, SsdCacheError, SsdPrefixCache};

const STRIDE: u64 = 8;
const WAIT: Duration = Duration::from_secs(30);
const B: usize = BLOCK as usize;

/// Cases per run: about two seconds of work on four threads.
const CASES: u64 = 1000;

type Checked = Result<(), String>;

macro_rules! ensure {
    ($cond:expr, $($why:tt)+) => {
        if !$cond {
            return Err(format!($($why)+));
        }
    };
}

/// How often what the cases are for happened.
#[derive(Default)]
struct Tally {
    /// Frames that were hit, and records that were lost for it.
    frames: AtomicU64,
    records: AtomicU64,
    /// Records that had been deleted and were back, and those of them that could not be read.
    back: AtomicU64,
    unreadable: AtomicU64,
    /// Cases with a header, or a frame of the snapshot, that was hit, and those where the generation before made up for it.
    headers: AtomicU64,
    snapshots: AtomicU64,
    made_up_for: AtomicU64,
    /// Openings on a full filesystem that went on with the manifest, and that asked for room.
    resumed: AtomicU64,
    no_room: AtomicU64,
}

fn count(c: &AtomicU64, n: usize) {
    c.fetch_add(n as u64, Ordering::Relaxed);
}

fn root() -> PathBuf {
    PathBuf::from("/ssd")
}

fn ns() -> Namespace {
    NamespaceBuilder::new([13; 16], 1, 1).geometry(1, 24, 8, 5000, STRIDE as u32).build().unwrap()
}

fn open(sim: &SimFs, cfg: &SsdCacheConfig) -> Result<(SsdPrefixCache, OpenReport), SsdCacheError> {
    SsdPrefixCache::open_on(Arc::new(sim.clone()), &root(), &ns(), cfg.clone())
}

/// A frame of a manifest, and its bytes there.
type Written<'a> = (&'a [u8], Frame);

/// The frames of a manifest that nothing has happened to: those of the snapshot one behind the other, the others in blocks
/// of their own.
fn frames_of(bytes: &[u8]) -> Result<(ManifestHeader, Vec<Written<'_>>), String> {
    let header = ManifestHeader::decode(bytes).map_err(|e| format!("the header: {e}"))?;
    let mut frames: Vec<Written> = vec![];
    let mut at = MANIFEST_HEADER_BYTES;
    while at < bytes.len() {
        let (frame, n) = Frame::decode(&bytes[at..]).ok_or_else(|| format!("no frame at {at}"))?;
        ensure!(frame.txn == header.first_txn + frames.len() as u64, "frame {} comes after {}", frame.txn, frames.len());
        frames.push((&bytes[at..at + n], frame));
        at += n;
        if frames.len() >= header.snapshot_frames as usize {
            at = align_up(at as u64, BLOCK) as usize;
        }
    }
    Ok((header, frames))
}

/// A record without its age, which a lost touch may change.
type Record = (u64, (Kind, Key, Key, u64, Loc));

fn records(entries: &[Entry]) -> BTreeMap<u64, (Kind, Key, Key, u64, Loc)> {
    entries.iter().map(|e| (e.seq, (e.kind, e.key, e.parent, e.position, e.loc))).collect()
}

/// The records that the operations of a manifest leave, by number.
#[derive(Default)]
struct Model(BTreeMap<u64, (Kind, Key, Key, u64, Loc)>);

impl Model {
    fn named(&self, kind: Kind, key: Key) -> Option<Record> {
        self.0.iter().find(|(_, r)| (r.0, r.1) == (kind, key)).map(|(seq, r)| (*seq, *r))
    }

    /// Whatever does not hang from the root goes.
    fn cut(&mut self) {
        loop {
            let strips: HashSet<Key> = self.0.values().filter(|r| r.0 == Kind::Kv).map(|r| r.1).chain([ns().key()]).collect();
            let before = self.0.len();
            self.0.retain(|_, r| strips.contains(if r.0 == Kind::Kv { &r.2 } else { &r.1 }));
            if self.0.len() == before {
                return;
            }
        }
    }

    fn apply(&mut self, op: &Op) {
        match *op {
            Op::Put { kind, key, parent, position, seq, loc, .. } => {
                if let Some((old, _)) = self.named(kind, key) {
                    // Two records under one name: a deletion between them is lost. The later one counts.
                    if old >= seq {
                        return;
                    }
                    self.0.remove(&old);
                    self.cut();
                }
                self.0.insert(seq, (kind, key, parent, position, loc));
            }
            Op::Del { kind, key, loc } => {
                if let Some((seq, _)) = self.named(kind, key).filter(|(_, r)| r.4 == loc) {
                    self.0.remove(&seq);
                }
            }
            Op::Touch { .. } => {}
        }
        self.cut();
    }

    /// What of it an open keeps, with log segments of these lengths: a KV strip has to lead to a restore point.
    fn kept(mut self, lengths: &HashMap<String, u64>) -> BTreeMap<u64, (Kind, Key, Key, u64, Loc)> {
        self.0.retain(|_, r| lengths.get(&segment_file_name(r.4.segment)).is_some_and(|len| *len >= r.4.end()));
        self.cut();
        let mut leads: HashSet<Key> = self.0.values().filter(|r| r.0 == Kind::Checkpoint).map(|r| r.1).collect();
        let above: HashMap<Key, Key> = self.0.values().filter(|r| r.0 == Kind::Kv).map(|r| (r.1, r.2)).collect();
        for mut key in leads.clone() {
            while let Some(parent) = above.get(&key).filter(|parent| leads.insert(**parent)) {
                key = *parent;
            }
        }
        self.0.retain(|_, r| leads.contains(&r.1));
        self.0
    }
}

struct Case<'a> {
    rng: Rng,
    seed: u64,
    talks: Vec<Vec<u32>>,
    tally: &'a Tally,
}

impl Case<'_> {
    /// A conversation, new or branching off an earlier one, or an earlier one again.
    fn talk(&mut self) -> Vec<u32> {
        if !self.talks.is_empty() && self.rng.one_in(3) {
            return self.rng.pick(&self.talks).clone();
        }
        let mut tokens = if self.talks.is_empty() || self.rng.one_in(3) { vec![] } else { self.rng.pick(&self.talks).clone() };
        tokens.truncate(self.rng.below(tokens.len() as u64 + 1) as usize);
        let more = 1 + self.rng.below(4 * STRIDE) as usize;
        tokens.extend(prompt(self.seed.wrapping_mul(256) + self.talks.len() as u64, more));
        self.talks.push(tokens.clone());
        tokens
    }

    /// Saves and reads for a while, in more than one process. Returns the filesystem as the last one leaves it.
    fn history(&mut self) -> Result<SimFs, String> {
        let sim = SimFs::new();
        sim.set_punch_supported(!self.rng.one_in(5));
        let cfg = SsdCacheConfig {
            budget_bytes: *self.rng.pick(&[96 << 10, 128 << 10, 192 << 10, 1 << 20]),
            segment_bytes: *self.rng.pick(&[16 << 10, 64 << 10]),
            manifest_slack_bytes: *self.rng.pick(&[4 * BLOCK, 1 << 20, 1 << 20]),
            deletions_per_frame: *self.rng.pick(&[2, 1 << 12]),
            ..small()
        };
        let mut cache = open(&sim, &cfg).map_err(|e| format!("a new store does not open: {e}"))?.0;
        for _ in 0..8 + self.rng.below(32) {
            match self.rng.below(16) {
                0 => {
                    drop(cache);
                    cache = open(&sim, &cfg).map_err(|e| format!("does not open again: {e}"))?.0;
                }
                1..=3 if !self.talks.is_empty() => {
                    let tokens = self.rng.pick(&self.talks).clone();
                    let _ = restore(&cache, &tokens, 0, tokens.len() as u64, 1);
                }
                // The next bytes that are given back stay where they are, or the next manifest that is replaced does.
                4 => sim.inject(Fault { kind: OpKind::Punch, path_contains: "seg-".into(), nth: 0, error: std::io::ErrorKind::Other }),
                5 => sim.inject(Fault { kind: OpKind::Remove, path_contains: "MANIFEST".into(), nth: 0, error: std::io::ErrorKind::Other }),
                _ => {
                    let tokens = self.talk();
                    let mut points: Vec<u64> = (0..1 + self.rng.below(3)).map(|_| 1 + self.rng.below(tokens.len() as u64)).collect();
                    points.sort_unstable();
                    points.dedup();
                    spill(&cache, &tokens, &points);
                }
            }
        }
        ensure!(cache.flush(WAIT) && cache.writes_enabled(), "the store does not write any more");
        drop(cache);
        sim.clear_faults();
        Ok(sim)
    }

    /// Spoils a manifest in one place or in a few.
    fn spoil(&mut self, bytes: &mut Vec<u8>) {
        for _ in 0..1 + self.rng.below(3) {
            let block = |rng: &mut Rng| rng.below(bytes.len().div_ceil(B) as u64) as usize * B;
            let at = block(&mut self.rng);
            let end = (at + B * (1 + self.rng.below(3) as usize)).min(bytes.len());
            match self.rng.below(6) {
                0 => {
                    let at = self.rng.below(bytes.len() as u64) as usize;
                    bytes[at] ^= 1 << self.rng.below(8);
                }
                1 => bytes[at..end].fill(0),
                2 => bytes[at..end].iter_mut().for_each(|b| *b = self.rng.next_u64() as u8),
                3 | 4 => {
                    // The drive has written a block to the place of another one, and maybe nothing to its own.
                    let from = block(&mut self.rng);
                    let n = (bytes.len() - from.max(at)).min(B);
                    let moved = bytes[from..from + n].to_vec();
                    if self.rng.one_in(2) {
                        bytes[from..from + n].fill(0);
                    }
                    bytes[at..at + n].copy_from_slice(&moved);
                }
                _ => bytes.truncate(1 + self.rng.below(bytes.len() as u64) as usize),
            }
        }
    }

    fn run(&mut self) -> Checked {
        let sim = self.history()?;
        let dir = root().join(ns().dir_name());
        let files = sim.list(&dir).map_err(|e| e.to_string())?;
        let lengths: HashMap<String, u64> = files.iter().map(|f| (f.name.clone(), f.len)).collect();
        let mut manifests: Vec<u64> = files.iter().filter_map(|f| parse_manifest_file_name(&f.name)).collect();
        manifests.sort_unstable();
        let read = |generation: u64| sim.read_file(&dir.join(manifest_file_name(generation))).ok_or("no manifest");
        let generation = manifests.pop().ok_or("no manifest")?;
        let good = read(generation)?;
        let (header, frames) = frames_of(&good)?;
        // The one before it, and whether the snapshot was taken at its end.
        let older = manifests.pop();
        let next_to_it = older == Some(generation - 1);
        let older = older.map(read).transpose()?.unwrap_or_default();
        let older = if older.is_empty() { vec![] } else { frames_of(&older)?.1 };
        let model = |older: &[(&[u8], Frame)], valid: &[bool]| {
            let mut model = Model::default();
            let left = frames.iter().zip(valid).filter(|(_, valid)| **valid).map(|(frame, _)| frame);
            older.iter().chain(left).flat_map(|(_, frame)| &frame.ops).for_each(|op| model.apply(op));
            model.kept(&lengths)
        };
        let whole = model(&[], &vec![true; frames.len()]);

        let mut bad = good.clone();
        self.spoil(&mut bad);
        // The last four bytes pad a frame. They are not checked, but they have to be there.
        let is_there = |frame: &[u8]| {
            let mut places = (MANIFEST_HEADER_BYTES..bad.len()).step_by(8).filter_map(|at| bad.get(at..at + frame.len()));
            places.any(|now| now[..frame.len() - 4] == frame[..frame.len() - 4])
        };
        let header_is_valid = bad.get(..MANIFEST_HEADER_BYTES) == Some(&good[..MANIFEST_HEADER_BYTES]);
        let valid: Vec<bool> = frames.iter().map(|(bytes, _)| bad.len() >= MANIFEST_HEADER_BYTES && is_there(bytes)).collect();
        // From further back it would bring back what has been deleted since. That is better than nothing, and than nothing else.
        let complete = header_is_valid && !valid[..header.snapshot_frames as usize].contains(&false);
        let older = if !complete && (next_to_it || !valid.contains(&true)) { &older[..] } else { &[] };
        let left = model(older, &valid);
        let hit = valid.iter().filter(|valid| !**valid).count();
        count(&self.tally.made_up_for, !older.is_empty() as usize);
        count(&self.tally.frames, hit);
        count(&self.tally.records, whole.keys().filter(|seq| !left.contains_key(seq)).count());
        count(&self.tally.headers, !header_is_valid as usize);
        count(&self.tally.snapshots, valid[..header.snapshot_frames as usize].contains(&false) as usize);

        sim.overwrite(&dir.join(manifest_file_name(generation)), bad);
        let roomy = SsdCacheConfig { budget_bytes: 1 << 30, ..small() };
        if self.rng.one_in(3) {
            sim.fill();
        }
        let (cache, report) = match open(&sim, &roomy) {
            Err(SsdCacheError::Full(_)) => {
                count(&self.tally.no_room, 1);
                sim.set_capacity(u64::MAX);
                open(&sim, &roomy)
            }
            opened => opened,
        }
        .map_err(|e| format!("a damaged manifest keeps the store shut: {e}"))?;
        count(&self.tally.resumed, (report.replayed_generation == Some(report.generation)) as usize);
        sim.set_capacity(u64::MAX);
        let entries = cache.entries();
        let found = records(&entries);
        ensure!(
            found == left,
            "{hit} of {} frames were hit. {} records should be left and are not, {} should not be there: {report:?}",
            frames.len(),
            left.keys().filter(|seq| !found.contains_key(seq)).count(),
            found.keys().filter(|seq| !left.contains_key(seq)).count()
        );
        // How many are missing can be told only if the header says where they begin, and only up to the last one left.
        if header_is_valid {
            let there = frames.len() - hit;
            let up_to = valid.iter().rposition(|valid| *valid).map_or(0, |last| last + 1).max(header.snapshot_frames as usize);
            let replayed = older.len() + there;
            ensure!(
                (report.replayed_frames, report.lost_frames) == (replayed as u64, (up_to - there) as u64),
                "{there} of {up_to} frames are left: {report:?}"
            );
        }

        // Nothing is unreadable but what had been deleted, and nothing is wrong.
        let unreadable: HashSet<u64> = entries.iter().filter(|e| cache.read(e.kind, &e.key).is_err()).map(|e| e.seq).collect();
        count(&self.tally.back, found.keys().filter(|seq| !whole.contains_key(seq)).count());
        count(&self.tally.unreadable, unreadable.len());
        if let Some(seq) = unreadable.iter().find(|seq| whole.contains_key(seq)) {
            return Err(format!("the record {seq} was there and cannot be read"));
        }
        audit_except(&cache, |e| unreadable.contains(&e.seq))?;
        let there: u64 = entries.iter().filter(|e| !unreadable.contains(&e.seq)).map(|e| e.loc.stored_bytes).sum();
        let files = sim.list(&dir).map_err(|e| e.to_string())?;
        let log: u64 = files.iter().filter(|f| f.name.starts_with("seg-")).map(|f| f.allocated).sum();
        ensure!(log == there + cache.stats().dead_bytes, "{log} B in the log, {there} of records and {} dead", cache.stats().dead_bytes);

        // Whoever comes back gets what is left, until all that cannot be read is out of the way.
        for round in 0.. {
            ensure!(round < 100, "there is no end to what cannot be read");
            let before = cache.stats().corrupt_records;
            for tokens in &self.talks {
                let (now, limit) = (cache.entries(), tokens.len() as u64);
                let want = expected(&cache, &now, tokens, (0, limit, 1), |e| unreadable.contains(&e.seq));
                match restore(&cache, tokens, 0, limit, 1) {
                    Some(Ok((position, got))) => {
                        ensure!(want.position == Some(position), "a restore to {position} instead of {:?}", want.position);
                        exact_up_to(&cache, tokens, 0, position, &got)?;
                    }
                    Some(Err(e)) => ensure!(want.position.is_none(), "a restore failed that had {:?} left: {e}", want.position),
                    None => ensure!(want.position.is_none(), "a restore found nothing and had {:?} left", want.position),
                }
                ensure!(cache.flush(WAIT), "the writer does not answer");
            }
            if cache.stats().corrupt_records == before {
                break;
            }
        }
        // And all of it can be saved again.
        for tokens in &self.talks {
            let end = tokens.len() as u64;
            spill(&cache, tokens, &[end]);
            match restore(&cache, tokens, 0, end, 1) {
                Some(Ok((position, got))) if position == end => exact(&cache, tokens, 0, end, &got)?,
                other => return Err(format!("what was saved again does not come back: {other:?}; {:?}", cache.stats())),
            }
        }
        ensure!(cache.writes_enabled(), "the writing has stopped");
        let now = records(&cache.entries());
        let cut = sim.image().materialize(Unsynced::Dropped, DirOps::Undone);
        drop(cache);
        for (what, sim) in [("a power cut", cut), ("a restart", sim)] {
            let (cache, report) = open(&sim, &roomy).map_err(|e| format!("after {what}: {e}"))?;
            ensure!(records(&cache.entries()) == now, "after {what} it is not what it was: {report:?}");
        }
        Ok(())
    }
}

/// The sizes of the crash matrix: a KV strip is one stored block, a GDP checkpoint two.
fn small() -> SsdCacheConfig {
    SsdCacheConfig { min_free_bytes: 0, chunk_bytes: 32 << 10, chunks: 2, read_buffer_bytes: 32 << 10, hash_threads: 1, ..SsdCacheConfig::default() }
}

#[test]
fn a_damaged_manifest_costs_what_the_damage_hits() {
    let tally = Tally::default();
    let cases = replay_histories(CASES, |seed| {
        let mut case = Case { rng: Rng::new(seed ^ 0x6d61_6e69), seed, talks: vec![], tally: &tally };
        case.run().map_err(|e| format!("case {seed}: {e}"))
    });
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let t = &tally;
    eprintln!(
        "{cases} cases: {} frames hit ({} cases with one of the snapshot, {} with the header, {} with an older manifest that made up for it), \
         {} records lost for it, {} back that had been deleted ({} of them unreadable), {} openings went on with the damaged manifest and {} \
         asked for room",
        n(&t.frames),
        n(&t.snapshots),
        n(&t.headers),
        n(&t.made_up_for),
        n(&t.records),
        n(&t.back),
        n(&t.unreadable),
        n(&t.resumed),
        n(&t.no_room)
    );
    if cases >= CASES {
        for (what, c, least) in [
            ("frames hit", &t.frames, cases),
            ("cases with a frame of the snapshot hit", &t.snapshots, cases / 10),
            ("headers hit", &t.headers, cases / 10),
            ("older manifests that made up for it", &t.made_up_for, cases / 100),
            ("records lost", &t.records, cases),
            ("records back", &t.back, cases / 10),
            ("unreadable ones", &t.unreadable, cases / 10),
            ("openings that went on with the damaged manifest", &t.resumed, cases / 40),
            ("openings that asked for room", &t.no_room, cases / 40),
        ] {
            assert!(n(c) >= least, "only {} {what} in {cases} cases", n(c));
        }
    }
}

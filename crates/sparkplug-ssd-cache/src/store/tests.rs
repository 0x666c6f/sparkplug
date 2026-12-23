//! The store on the simulated filesystem: what it keeps, what it evicts, what it refuses, and
//! what it does when the drive lies or fails. Crash recovery has its own matrix in
//! `tests/crash_matrix.rs`.
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::format::{manifest_file_name, segment_file_name, MARKER_FILE, TMP_SUFFIX};
use crate::key::{chain, key_of};
use crate::sim::{CrashImage, DirOps, Fault, OpKind, SimFs, Unsynced};
use crate::testing::{audit, exact, exact_up_to, fill_node, prompt, restore, spill, Collected};
use crate::vfs::{OpenOpts, Vfs};
use crate::NamespaceBuilder;

const STRIDE: u64 = 8;
/// One layer of 24 + 8 B per position: a KV strip of 256 B (and 32 B of ids), one block stored.
const STRIP: u64 = 4096;
/// A GDP state of 5,000 B: two blocks stored.
const CKPT: u64 = 8192;
/// Four KV strips and their GDP checkpoint.
const PATH: u64 = 4 * STRIP + CKPT;

fn ns(tag: &str) -> Namespace {
    NamespaceBuilder::new([3; 16], 1, 1).geometry(1, 24, 8, 5000, STRIDE as u32).label("test", tag).build().unwrap()
}

fn cfg(budget: u64) -> SsdCacheConfig {
    SsdCacheConfig {
        budget_bytes: budget,
        min_free_bytes: 0,
        segment_bytes: 64 << 10,
        chunk_bytes: 32 << 10,
        chunks: 2,
        read_buffer_bytes: 16 << 10,
        hash_threads: 1,
        // Appended frames each start a block: rewritten as soon as it is mostly history, the
        // manifest stays within the few kilobytes of headroom the budgets below leave it.
        manifest_slack_bytes: 0,
        io: IoMode::Auto,
        observer: None,
        ..SsdCacheConfig::default()
    }
}

struct Rig {
    sim: SimFs,
    root: PathBuf,
    ns: Namespace,
}

impl Rig {
    fn new() -> Rig {
        Rig { sim: SimFs::new(), root: PathBuf::from("/ssd"), ns: ns("a") }
    }

    fn try_open(&self, cfg: SsdCacheConfig) -> Result<(SsdPrefixCache, OpenReport), SsdCacheError> {
        SsdPrefixCache::open_on(Arc::new(self.sim.clone()), &self.root, &self.ns, cfg)
    }

    fn open(&self, cfg: SsdCacheConfig) -> (SsdPrefixCache, OpenReport) {
        self.try_open(cfg).unwrap()
    }

    fn dir(&self) -> PathBuf {
        self.root.join(self.ns.dir_name())
    }

    /// Storage the log segments of this namespace occupy.
    fn log_bytes(&self) -> u64 {
        self.sim.list(&self.dir()).unwrap().iter().filter(|e| e.name.starts_with("seg-")).map(|e| e.allocated).sum()
    }

    fn segment_path(&self, loc: &Loc) -> PathBuf {
        self.dir().join(segment_file_name(loc.segment))
    }

    /// Changes bytes of a log segment behind the store's back.
    fn damage(&self, loc: &Loc, edit: impl FnOnce(&mut [u8])) {
        let path = self.segment_path(loc);
        let mut bytes = self.sim.read_file(&path).unwrap();
        edit(&mut bytes[loc.offset as usize..loc.end() as usize]);
        self.sim.overwrite(&path, bytes);
    }

    /// A sector of the record goes bad: the drive does not return it any more.
    fn spoil(&self, loc: &Loc) {
        let at = loc.end() - 1;
        self.sim.spoil(&self.segment_path(loc), at..at + 1, std::io::ErrorKind::Other);
    }
}

const WAIT: Duration = Duration::from_secs(30);

/// A prompt of `strips` whole strips and a tail.
fn path(seed: u64, strips: u64) -> Vec<u32> {
    prompt(seed, (strips * STRIDE) as usize + 3)
}

fn entry(cache: &SsdPrefixCache, kind: Kind, position: u64) -> Entry {
    let all: Vec<Entry> = cache.entries().into_iter().filter(|e| e.kind == kind && e.position == position).collect();
    assert_eq!(all.len(), 1, "exactly one {} at {position}", kind.name());
    all[0].clone()
}

/// The deepest restore of `tokens` from nothing, checked byte for byte; `None` on a miss.
fn restored(cache: &SsdPrefixCache, tokens: &[u32]) -> Option<u64> {
    let (position, got) = restore(cache, tokens, 0, tokens.len() as u64 - 1, STRIDE)?.unwrap();
    exact(cache, tokens, 0, position, &got).unwrap();
    Some(position)
}

/// One record of a hand-made transaction.
struct Raw {
    kind: Kind,
    key: Key,
    parent: Key,
    position: u64,
    tokens: Vec<u32>,
}

/// Hands over one transaction made of exactly `records`, bypassing the driver's planning, and does not
/// commit it yet.
fn raw_open(cache: &SsdPrefixCache, parent: Key, records: &[Raw]) -> SpillTxn {
    let mut txn = cache.begin(parent).unwrap();
    let mut chunk = cache.chunk().unwrap();
    for r in records {
        let payload = chunk.push(r.kind, r.key, r.parent, r.position).unwrap();
        fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, payload);
    }
    txn.submit(chunk);
    txn
}

/// Commits such a transaction. Returns whether it is durable.
fn raw_txn(cache: &SsdPrefixCache, parent: Key, records: &[Raw]) -> bool {
    let receipt = raw_open(cache, parent, records).commit().unwrap();
    assert!(cache.flush(WAIT));
    receipt.committed().expect("the writer is done with it")
}

/// The records of the first `strips` strips of `tokens`, and optionally the GDP checkpoint at their end.
fn raw_path(cache: &SsdPrefixCache, tokens: &[u32], strips: usize, checkpoint: bool) -> Vec<Raw> {
    let keys: Vec<Key> = chain(cache.root(), tokens, STRIDE as usize).collect();
    let above = |i: usize| if i == 0 { cache.root() } else { keys[i - 1] };
    let s = STRIDE as usize;
    let mut out: Vec<Raw> = (0..strips)
        .map(|i| Raw { kind: Kind::Kv, key: keys[i], parent: above(i), position: ((i + 1) * s) as u64, tokens: tokens[i * s..(i + 1) * s].to_vec() })
        .collect();
    if checkpoint {
        out.push(Raw { kind: Kind::Checkpoint, key: keys[strips - 1], parent: above(strips - 1), position: (strips * s) as u64, tokens: vec![] });
    }
    out
}

#[test]
fn a_spilled_path_restores_byte_for_byte_and_survives_a_reopen() {
    let rig = Rig::new();
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.replayed_generation, report.generation, report.strips), (None, 1, 0));
    let tokens = path(1, 20);
    assert_eq!(spill(&cache, &tokens, &[64, 160]), 2);
    let s = cache.stats();
    assert_eq!((s.spilled_strips, s.spilled_checkpoints, s.txns_committed, s.txns_aborted), (20, 2, 2, 0));
    assert_eq!((s.live_strips, s.live_checkpoints, s.live_bytes), (20, 2, 20 * STRIP + 2 * CKPT));
    assert_eq!(s.spilled_bytes, s.live_bytes);
    assert_eq!(rig.log_bytes(), s.live_bytes, "the log holds the live records and nothing else");

    // Another prompt is a miss; this one restores to its deepest restore point.
    assert!(restore(&cache, &path(2, 20), 0, 162, STRIDE).is_none());
    let (position, got) = restore(&cache, &tokens, 0, 162, STRIDE).unwrap().unwrap();
    assert_eq!(position, 160);
    exact(&cache, &tokens, 0, 160, &got).unwrap();
    // With state up to 64 already in the slot, only the strips above it are read.
    let (position, got) = restore(&cache, &tokens, 64, 162, STRIDE).unwrap().unwrap();
    assert_eq!((position, got.strips.len()), (160, 12));
    exact(&cache, &tokens, 64, 160, &got).unwrap();
    // The limit is the last position a restore may resume at.
    assert_eq!(restore(&cache, &tokens, 0, 159, STRIDE).unwrap().unwrap().0, 64);
    // A restore that gains too little is not worth its reads.
    assert!(restore(&cache, &tokens, 64, 162, 128).is_none());
    assert!(restore(&cache, &tokens, 160, 162, STRIDE).is_none());
    // A prompt that leaves the path after 100 tokens restores from the last restore point before that.
    let mut other = tokens.clone();
    other[100] ^= 1;
    let (position, got) = restore(&cache, &other, 0, 162, STRIDE).unwrap().unwrap();
    assert_eq!(position, 64);
    exact(&cache, &other, 0, 64, &got).unwrap();
    // Of the seven, two could not have gained enough wherever they ended, and did not look.
    let s = cache.stats();
    assert_eq!((s.lookups, s.lookup_hits, s.restores, s.restore_failures), (5, 4, 4, 0));
    assert_eq!(audit(&cache).unwrap(), 22);
    let generation = cache.stats().manifest_generation;
    drop(cache);

    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.replayed_generation, report.generation, report.torn_tail), (Some(generation), generation + 1, false));
    assert_eq!((report.strips, report.checkpoints, report.dropped_records, report.orphan_segments), (20, 2, 0, 0));
    assert_eq!(restored(&cache, &tokens), Some(160));
    assert_eq!(audit(&cache).unwrap(), 22);
    assert!(!rig.sim.list(&rig.dir()).unwrap().iter().any(|e| e.name == manifest_file_name(generation)), "the replayed generation is removed");
}

/// A lookup makes its keys in batches of 1, 2, 4, 8 and then 16, and looks at the ends below the nodes
/// afterwards. Where the prompt leaves the path, where the limit falls and where the restore points
/// are must make no difference.
#[test]
fn a_lookup_finds_the_deepest_restore_point_wherever_it_has_to_stop() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 40);
    let len = tokens.len() as u64;
    // On the grid, and where a prompt ended: below the root, twice below one node, below a node that
    // is a restore point and below one that is not.
    let ends = [5, 4 * STRIDE + 1, 4 * STRIDE + 7, 20 * STRIDE + 3, 40 * STRIDE + 2];
    let mut points: Vec<u64> = [1, 3, 4, 15, 16, 31, 40].map(|strips| strips * STRIDE).into_iter().chain(ends).collect();
    points.sort_unstable();
    spill(&cache, &tokens, &points);
    let around = |at: u64| [at - 1, at, at + 1];
    let shares = (0..=40).map(|strips| strips * STRIDE).chain(ends.into_iter().flat_map(around));
    let limits = (1..=41).flat_map(|strips| [strips * STRIDE - 1, strips * STRIDE]).chain(ends.into_iter().flat_map(around)).chain([0, u64::MAX]);
    let floors = [(0, 1), (0, 2 * STRIDE), (3 * STRIDE, 1), (4 * STRIDE + 1, STRIDE), (15 * STRIDE, STRIDE), (15 * STRIDE + 1, 2 * STRIDE), (0, 1000)];
    for shared in shares.filter(|&s| s < len) {
        let mut prompt = tokens.clone();
        prompt[shared as usize] ^= 1;
        for limit in limits.clone() {
            for (floor, gain) in floors {
                let worth_it = |p: u64| p > floor && (p >= floor + gain || p == limit.min(len));
                let want = points.iter().copied().filter(|&p| p <= shared && p <= limit && worth_it(p)).max();
                let found = cache.find(&prompt, floor, limit, gain);
                let case = format!("{shared} tokens shared, limit {limit}, floor {floor}, gain {gain}");
                assert_eq!(found.as_ref().map(|f| f.position()), want, "{case}");
                // The plan: every strip that reaches above the floor once, in order, then the GDP checkpoint.
                let plan: Vec<_> = found.iter().flat_map(|f| f.plan.iter().map(|r| (r.kind, r.position))).collect();
                let strips = want.into_iter().flat_map(|p| (floor / STRIDE + 1..=p.div_ceil(STRIDE)).map(move |i| (Kind::Kv, (i * STRIDE).min(p))));
                assert_eq!(plan, strips.chain(want.map(|p| (Kind::Checkpoint, p))).collect::<Vec<_>>(), "{case}");
            }
        }
    }
}

#[test]
fn a_prompt_that_ended_off_the_grid_is_restored_to_its_end() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    // Three prompts that share four strips and end below the fourth, two of them after as many tokens,
    // and one that ended before its first strip was full.
    let stem = path(1, 4)[..4 * STRIDE as usize].to_vec();
    let prompts: Vec<Vec<u32>> = [(2, 3), (3, 3), (4, 6)].map(|(seed, n)| [&stem[..], &prompt(seed, n)].concat()).to_vec();
    let short = prompt(5, 4);
    for p in prompts.iter().chain([&short]) {
        assert_eq!(spill(&cache, p, &[p.len() as u64]), 1);
        assert_eq!(spill(&cache, p, &[p.len() as u64]), 0, "it is there");
    }
    let s = cache.stats();
    assert_eq!((s.live_strips, s.live_checkpoints), (8, 4), "four shared strips, and one of every prompt's own");
    let check = |cache: &SsdPrefixCache| {
        for p in prompts.iter().chain([&short]) {
            let len = p.len() as u64;
            // The same prompt again, whose last token is new to the cache, and one that goes on.
            for more in [1, 20] {
                let again = [&p[..], &prompt(6, more)].concat();
                assert_eq!(restored(cache, &again), (more == 1 || len > STRIDE).then_some(len), "{len} tokens and {more} more");
            }
            // With the state of the first strip already in the slot, only the rest of the path is read.
            if len > STRIDE {
                let (position, got) = restore(cache, &[&p[..], &[7]].concat(), STRIDE + 1, len, 1).unwrap().unwrap();
                assert_eq!((position, got.strips.len()), (len, 4));
                exact(cache, p, STRIDE, len, &got).unwrap();
            }
        }
        // One that leaves a prompt before its end finds nothing: the four strips hold no restore point.
        let mut other = prompts[2].clone();
        other[4 * STRIDE as usize + 4] ^= 1;
        assert_eq!(restored(cache, &other), None);
        assert_eq!(audit(cache).unwrap(), 12);
    };
    check(&cache);
    // A conversation about the first prompt hangs from the strips, not from its end.
    let on = [&prompts[0][..], &prompt(8, 24)].concat();
    assert_eq!(spill(&cache, &on, &[7 * STRIDE]), 1);
    assert_eq!(restored(&cache, &on), Some(7 * STRIDE));
    let s = cache.stats();
    assert_eq!((s.live_strips, s.live_checkpoints), (11, 5));
    drop(cache);

    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.strips, report.checkpoints, report.dropped_records), (11, 5, 0));
    assert_eq!(restored(&cache, &on), Some(7 * STRIDE));
    // The ends go like every other restore point, and take only their own strip with them.
    assert_eq!(restored(&cache, &[&prompts[1][..], &[7]].concat()), Some(prompts[1].len() as u64));
    let end = key_of(cache.root(), &prompts[1], STRIDE as usize);
    let loc = cache.entries().into_iter().find(|e| e.key == end && e.kind == Kind::Kv).unwrap().loc;
    rig.damage(&loc, |rec| rec[RECORD_HEADER_BYTES + 3] ^= 1);
    let err = restore(&cache, &[&prompts[1][..], &[7]].concat(), 0, 4 * STRIDE + 3, 1).unwrap().unwrap_err();
    assert_eq!(err, RestoreError::Corrupt { kind: Kind::Kv, position: 4 * STRIDE + 3, error: RecordError::Payload });
    assert!(cache.flush(WAIT));
    let s = cache.stats();
    assert_eq!((s.live_strips, s.live_checkpoints), (10, 4));
    assert_eq!(restored(&cache, &[&prompts[0][..], &[7]].concat()), Some(4 * STRIDE + 3), "its neighbour of the same length is still there");
}

/// The buffers records are made in are used again. What a short strip has no positions for reads as
/// zeros, not as state of an earlier record.
#[test]
fn a_short_strip_is_zero_past_its_last_position() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    for _ in 0..3 {
        assert!(raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 6, true)), "every buffer has held whole strips");
    }
    let layout = cache.layout();
    let mut chunks: Vec<Chunk> = std::iter::from_fn(|| cache.chunk()).collect();
    assert_eq!(chunks.len(), 2);
    for chunk in &mut chunks {
        let payload = chunk.push(Kind::Kv, cache.root(), cache.root(), STRIDE + 3).unwrap();
        assert_eq!(payload.len() as u64, layout.payload_bytes(Kind::Kv));
        assert!(payload.iter().all(|&b| b == 0));
    }
    // A record that names another token where it should have none is not the one that was asked for.
    drop(chunks);
    let end = &tokens[..2 * STRIDE as usize + 3];
    let key = key_of(cache.root(), end, STRIDE as usize);
    let above = chain(cache.root(), end, STRIDE as usize).last().unwrap();
    let mut ids = end[2 * STRIDE as usize..].to_vec();
    ids.push(9);
    let records = [
        Raw { kind: Kind::Kv, key, parent: above, position: end.len() as u64, tokens: ids },
        Raw { kind: Kind::Checkpoint, key, parent: above, position: end.len() as u64, tokens: vec![] },
    ];
    assert!(raw_txn(&cache, above, &records));
    let err = restore(&cache, &tokens, 0, end.len() as u64, 1).unwrap().unwrap_err();
    assert_eq!(err, RestoreError::Corrupt { kind: Kind::Kv, position: end.len() as u64, error: RecordError::Tokens });
}

#[test]
fn what_is_already_there_is_not_spilled_again() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 10);
    assert_eq!(spill(&cache, &tokens, &[40, 80]), 2);
    assert_eq!(spill(&cache, &tokens, &[40, 80]), 0, "every node and both GDP checkpoints are present");
    // A new restore point on an existing path costs one GDP checkpoint and no KV strip.
    assert_eq!(spill(&cache, &tokens, &[40, 64, 80]), 1);
    let s = cache.stats();
    assert_eq!((s.spilled_strips, s.spilled_checkpoints), (10, 3));
    // A branch shares the strips it has in common.
    let mut branch = tokens.clone();
    branch[50] ^= 1;
    assert_eq!(spill(&cache, &branch, &[80]), 1);
    let s = cache.stats();
    assert_eq!((s.spilled_strips, s.live_strips, s.live_checkpoints), (14, 14, 4), "six strips are shared, four are new");
    assert_eq!(restored(&cache, &branch), Some(80));
    assert_eq!(restored(&cache, &tokens), Some(80));

    // A transaction that carries what the index already holds adds nothing and keeps no bytes.
    let before = rig.log_bytes();
    raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 5, true));
    let s = cache.stats();
    assert_eq!((s.duplicate_records, s.live_strips, s.live_checkpoints, s.txns_aborted), (6, 14, 4, 0));
    assert_eq!(rig.log_bytes(), before);
    // One that brings one new GDP checkpoint among duplicates commits just that.
    raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 3, true));
    let s = cache.stats();
    assert_eq!((s.duplicate_records, s.live_strips, s.live_checkpoints), (9, 14, 5));
    assert_eq!(rig.log_bytes(), before + CKPT);
    assert_eq!(audit(&cache).unwrap(), 19);
}

#[test]
fn a_transaction_that_would_break_the_tree_is_discarded_whole() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    let keys: Vec<Key> = chain(cache.root(), &tokens, STRIDE as usize).collect();

    // KV strips that end in no GDP checkpoint lead nowhere.
    assert!(!raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 4, false)));
    // A parent that is not in the index.
    let mut records = raw_path(&cache, &tokens, 4, true);
    assert!(!raw_txn(&cache, keys[1], &records.split_off(2)));
    // A strip at the wrong position.
    let mut records = raw_path(&cache, &tokens, 4, true);
    records[2].position += STRIDE;
    assert!(!raw_txn(&cache, cache.root(), &records));
    // A GDP checkpoint at a position that is not its node's.
    let mut records = raw_path(&cache, &tokens, 4, true);
    records[4].position -= STRIDE;
    assert!(!raw_txn(&cache, cache.root(), &records));
    // A GDP checkpoint on a node nobody has.
    assert!(!raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 4, true)[4..]));
    // A hole in the path.
    let mut records = raw_path(&cache, &tokens, 4, true);
    records.remove(1);
    assert!(!raw_txn(&cache, cache.root(), &records));
    // An end a whole strip after the node it is to hang from, one that has no GDP checkpoint, and a
    // strip that is to hang from an end.
    let s = STRIDE as usize;
    let strip = |parent: Key, from: usize, to: usize| {
        let key = child_key(&parent, &tokens[from..to]);
        [
            Raw { kind: Kind::Kv, key, parent, position: to as u64, tokens: tokens[from..to].iter().copied().take(s).collect() },
            Raw { kind: Kind::Checkpoint, key, parent, position: to as u64, tokens: vec![] },
        ]
    };
    assert!(!raw_txn(&cache, cache.root(), &strip(cache.root(), 0, s + 3)));
    assert!(!raw_txn(&cache, cache.root(), &strip(cache.root(), 0, 3)[..1]));
    let [end, end_state] = strip(cache.root(), 0, 3);
    let [below, below_state] = strip(end.key, 3, s);
    assert!(!raw_txn(&cache, cache.root(), &[end, end_state, below, below_state]));

    let s = cache.stats();
    assert_eq!((s.txns_committed, s.txns_aborted, s.live_bytes), (0, 9, 0));
    assert!(cache.entries().is_empty());
    assert_eq!(rig.log_bytes(), 0, "what was written for them went back to the filesystem");
    cache.check().unwrap();
    // The same records in order are fine.
    assert!(raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 4, true)));
    assert_eq!(restored(&cache, &tokens), Some(32));
}

/// A reader finds a record bad, and before the writer has deleted it comes a transaction that brings the same
/// record again. Taken for a duplicate, the good copy would go the way of the bad one, and its author would
/// have been told that it is safe.
#[test]
fn a_good_copy_is_not_taken_for_the_duplicate_of_a_bad_record() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 4);
    spill(&cache, &tokens, &[16, 32]);
    for (kind, position) in [(Kind::Checkpoint, 32), (Kind::Kv, 24)] {
        let bad = entry(&cache, kind, position);
        assert!(cache.sh().lock().index.quarantine(kind, &bad.key, &Rec { loc: bad.loc, seq: bad.seq }));
        assert!(!raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 4, true)), "{kind:?} at {position}");
        // Now the writer hears of it, and the same transaction again is a different matter.
        cache.sh().lock().drops.push((kind, bad.key));
        assert!(raw_txn(&cache, cache.root(), &raw_path(&cache, &tokens, 4, true)), "{kind:?} at {position}");
        assert!(entry(&cache, kind, position).seq > bad.seq);
        assert_eq!(restored(&cache, &tokens), Some(32));
    }
    let s = cache.stats();
    assert_eq!((s.txns_aborted, s.live_strips, s.live_checkpoints), (2, 4, 2));
    assert_eq!(rig.log_bytes(), 4 * STRIP + 2 * CKPT);
}

/// The record a reader finds bad lies far above the node that a transaction hangs from. That node is as good as
/// ever, and goes all the same: what commits below it would be gone in the next moment, and its author would have
/// been told that it is safe.
#[test]
fn nothing_commits_below_a_record_that_is_about_to_go() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[16, 32]);
    let mut above = raw_path(&cache, &tokens, 6, true);
    let below = above.split_off(4);
    let txn = raw_open(&cache, above[3].key, &below);
    assert!(cache.flush(WAIT), "all of it is written");
    let bad = entry(&cache, Kind::Kv, 8);
    {
        let mut st = cache.sh().lock();
        assert!(st.index.quarantine(Kind::Kv, &bad.key, &Rec { loc: bad.loc, seq: bad.seq }));
        st.drops.push((Kind::Kv, bad.key));
    }
    let receipt = txn.commit().unwrap();
    assert!(cache.flush(WAIT));
    assert_eq!(receipt.committed(), Some(false));
    let s = cache.stats();
    assert_eq!((s.txns_committed, s.txns_aborted, s.live_bytes, rig.log_bytes()), (2, 1, 0, 0), "everything hung from the first strip");
    // Its author plans again, and brings the whole path.
    assert_eq!(spill(&cache, &tokens, &[16, 32, 48]), 3);
    assert_eq!(restored(&cache, &tokens), Some(48));
}

/// The reader may also be too late for that check: the frame is on the drive, which can take a while, and its
/// author waits for the answer.
#[test]
fn a_receipt_is_no_promise_for_what_was_found_bad_during_the_commit() {
    let rig = Rig::new();
    let door = Arc::new(Door::default());
    let (cache, _) = rig.open(SsdCacheConfig { observer: Some(door.clone()), ..cfg(1 << 20) });
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[16, 32]);
    let mut above = raw_path(&cache, &tokens, 6, true);
    let below = above.split_off(4);
    door.until(|s| {
        *s = DoorState { closed: true, writer_is_there: false };
        true
    });
    let receipt = raw_open(&cache, above[3].key, &below).commit().unwrap();
    door.until(|s| s.writer_is_there);
    rig.spoil(&entry(&cache, Kind::Kv, 8).loc);
    assert!(restore(&cache, &tokens, 0, 50, STRIDE).unwrap().is_err(), "nothing leads around the first strip");
    assert_eq!(receipt.committed(), None);
    door.close(false);
    assert!(cache.flush(WAIT));
    assert_eq!(receipt.committed(), Some(false));
    let s = cache.stats();
    assert_eq!((s.txns_committed, s.txns_aborted, s.live_bytes, rig.log_bytes()), (3, 0, 0, 0));
    assert_eq!(spill(&cache, &tokens, &[16, 32, 48]), 3);
    assert_eq!(restored(&cache, &tokens), Some(48));
}

#[test]
fn a_receipt_says_what_became_of_a_transaction() {
    let rig = Rig::new();
    let mut config = cfg(2 * PATH + 8192);
    config.min_free_bytes = 100_000;
    rig.sim.set_capacity(1 << 20);
    let (cache, _) = rig.open(config);
    let (a, b) = (path(1, 6), path(2, 4));
    let whole = |tokens: &[u32]| raw_path(&cache, tokens, 4, true);
    assert!(raw_txn(&cache, cache.root(), &whole(&a)));
    assert!(raw_txn(&cache, cache.root(), &whole(&a)), "what was there already is as good as written");
    // Two more paths take the room of the first. What was to hang from its end has nowhere to go.
    assert!(raw_txn(&cache, cache.root(), &whole(&b)) && raw_txn(&cache, cache.root(), &whole(&path(3, 4))));
    let mut longer = raw_path(&cache, &a, 6, true);
    let below = longer.split_off(4);
    assert!(!raw_txn(&cache, longer[3].key, &below));
    // The filesystem is full.
    rig.sim.set_capacity(100_000);
    assert!(!raw_txn(&cache, cache.root(), &whole(&a)));
    assert_eq!(cache.stats().txns_refused, 1);
    rig.sim.set_capacity(1 << 20);
    // A store that closes finishes what it was given first.
    let mut txn = cache.begin(cache.root()).unwrap();
    let mut chunk = cache.chunk().unwrap();
    for r in whole(&b) {
        fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    }
    txn.submit(chunk);
    let receipt = txn.commit().unwrap();
    drop(cache);
    assert_eq!(receipt.committed(), Some(true));
    // A drive that fails keeps nothing.
    let (cache, _) = rig.open(cfg(1 << 20));
    rig.sim.inject(Fault { kind: OpKind::Sync, path_contains: "seg-".into(), nth: 0, error: std::io::ErrorKind::Other });
    assert!(!raw_txn(&cache, cache.root(), &raw_path(&cache, &a, 4, true)));
}

#[test]
fn an_abandoned_transaction_leaves_no_bytes() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 4);
    let mut txn = cache.begin(cache.root()).unwrap();
    let mut chunk = cache.chunk().unwrap();
    for r in raw_path(&cache, &tokens, 4, true) {
        fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    }
    txn.submit(chunk);
    assert!(cache.flush(WAIT));
    assert_eq!(rig.log_bytes(), PATH, "written, named by nothing");
    assert!(cache.entries().is_empty(), "and invisible");
    drop(txn);
    assert!(cache.flush(WAIT));
    let s = cache.stats();
    assert_eq!((s.txns_aborted, s.txns_committed, rig.log_bytes()), (1, 0, 0));
    // A transaction whose owner vanished without a word is discarded by the next one.
    let mut txn = cache.begin(cache.root()).unwrap();
    let mut chunk = cache.chunk().unwrap();
    let r = &raw_path(&cache, &tokens, 1, false)[0];
    fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    txn.submit(chunk);
    std::mem::forget(txn);
    assert_eq!(spill(&cache, &tokens, &[32]), 1);
    assert_eq!((cache.stats().txns_aborted, rig.log_bytes()), (2, PATH));
    assert_eq!(restored(&cache, &tokens), Some(32));
}

#[test]
fn eviction_takes_the_least_recently_used_restore_point() {
    let rig = Rig::new();
    let budget = 3 * PATH + 8192;
    let (cache, _) = rig.open(cfg(budget));
    let (a, b, c, d, e) = (path(1, 4), path(2, 4), path(3, 4), path(4, 4), path(5, 4));
    for p in [&a, &b, &c] {
        assert_eq!(spill(&cache, p, &[32]), 1);
    }
    assert_eq!(cache.stats().evicted_checkpoints, 0);
    // Using `a` makes `b` the oldest.
    assert_eq!(restored(&cache, &a), Some(32));
    assert_eq!(spill(&cache, &d, &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.evicted_strips, s.evicted_bytes), (1, 4, PATH));
    assert_eq!(restored(&cache, &b), None);
    assert_eq!(spill(&cache, &e, &[32]), 1);
    assert_eq!(restored(&cache, &c), None, "`c` was older than the restored `a`");
    for p in [&a, &d, &e] {
        assert_eq!(restored(&cache, p), Some(32));
    }
    let s = cache.stats();
    assert_eq!((s.live_bytes, s.evicted_checkpoints, s.txns_committed), (3 * PATH, 2, 5));
    assert!(s.live_bytes + s.manifest_bytes <= budget);
    assert_eq!(rig.log_bytes(), 3 * PATH, "evicted records were punched out of the log");
    assert_eq!(audit(&cache).unwrap(), 15);
}

#[test]
fn evicting_a_restore_point_keeps_the_strips_another_one_needs() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(65_536));
    let one = path(1, 6);
    let mut two = one.clone();
    two[35] ^= 1; // leaves the path inside the fifth strip
    assert_eq!(spill(&cache, &one, &[48]), 1);
    assert_eq!(spill(&cache, &two, &[48]), 1);
    assert_eq!(cache.stats().live_bytes, 8 * STRIP + 2 * CKPT);
    // Room for a third path means the oldest restore point goes: its GDP checkpoint and the two
    // strips only it needed. The four shared strips stay.
    assert_eq!(spill(&cache, &path(3, 4), &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.evicted_strips), (1, 2));
    assert_eq!(restored(&cache, &two), Some(48));
    assert_eq!(restored(&cache, &one), None, "four of its strips are there, but no restore point");
    assert_eq!(cache.present(&chain(cache.root(), &one, STRIDE as usize).collect::<Vec<_>>()), 4);
    assert_eq!(audit(&cache).unwrap(), 6 + 1 + 4 + 1);
}

/// An open transaction pins the node it hangs from, so evicting the conversation beside it leaves
/// that node alone although nothing else leads through it. A replay knows no pins: it must not
/// prune the node, or everything committed below it is gone after a restart.
#[test]
fn a_conversation_committed_below_a_document_its_neighbour_left_survives_a_restart() {
    let rig = Rig::new();
    let mut config = cfg(60_000);
    // The eviction stays in the manifest as history instead of being compacted into a snapshot.
    config.manifest_slack_bytes = 1 << 20;
    let (cache, _) = rig.open(config.clone());
    // `a` is a document of two strips and a conversation of six about it; `b` another about the same.
    let a = path(1, 8);
    let mut b = a[..2 * STRIDE as usize].to_vec();
    b.extend(path(2, 4));
    assert_eq!(spill(&cache, &a, &[64]), 1);
    // Room for `b` means `a` goes, but the document is what the transaction of `b` hangs from.
    let first_turn = &b[..4 * STRIDE as usize + 1];
    assert_eq!(spill(&cache, first_turn, &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.evicted_strips, s.txns_committed), (1, 6, 2));
    // The next turn of `b` hangs from its first.
    assert_eq!(spill(&cache, &b, &[48]), 1);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.txns_committed, s.manifest_rewrites), (1, 3, 0));
    assert_eq!((s.live_strips, s.live_checkpoints), (6, 2));
    assert_eq!(restored(&cache, &b), Some(48));
    drop(cache);

    let (cache, report) = rig.open(config);
    assert_eq!((report.strips, report.checkpoints, report.dropped_records, report.orphan_segments), (6, 2, 0, 0));
    assert_eq!(restored(&cache, &b), Some(48));
    assert_eq!(restored(&cache, first_turn), Some(32));
    assert_eq!(restored(&cache, &a), None);
    assert_eq!(audit(&cache).unwrap(), 8);
}

#[test]
fn a_restore_point_in_use_is_never_evicted() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(2 * PATH + 8192));
    let (a, b, c, d) = (path(1, 4), path(2, 4), path(3, 4), path(4, 4));
    spill(&cache, &a, &[32]);
    spill(&cache, &b, &[32]);
    let held = cache.find(&a, 0, 34, STRIDE).unwrap();
    assert_eq!((held.position(), held.bytes()), (32, PATH));
    // `b` is used after `a`: `a` is now the oldest, and a restore holds it.
    assert_eq!(restored(&cache, &b), Some(32));
    assert_eq!(spill(&cache, &c, &[32]), 1);
    assert_eq!(restored(&cache, &b), None, "the unpinned one went instead");
    let mut sink = Collected::default();
    held.run(&a, &mut sink).unwrap();
    exact(&cache, &a, 0, 32, &sink).unwrap();
    // Released, it is the oldest again.
    assert_eq!(spill(&cache, &d, &[32]), 1);
    assert_eq!(restored(&cache, &a), None);
    assert_eq!(restored(&cache, &c), Some(32));
    assert_eq!(restored(&cache, &d), Some(32));
    assert_eq!(audit(&cache).unwrap(), 10);
}

#[test]
fn a_path_larger_than_the_budget_is_refused_and_leaves_nothing() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(40_000));
    assert!(cache.fits_path(32) && !cache.fits_path(96));
    let small = path(1, 4);
    spill(&cache, &small, &[32]);
    // Twelve strips and a GDP checkpoint are 57,344 B: more than everything the budget allows.
    assert_eq!(spill(&cache, &path(2, 12), &[96]), 1);
    let s = cache.stats();
    assert_eq!((s.txns_refused, s.txns_committed, s.live_bytes), (1, 1, 0), "making room evicted what was there, and it still did not fit");
    assert_eq!(rig.log_bytes(), 0);
    assert!(cache.entries().is_empty());
    cache.check().unwrap();
    assert_eq!(spill(&cache, &small, &[32]), 1, "the store still works");
    assert_eq!(restored(&cache, &small), Some(32));
}

#[test]
fn the_free_space_reserve_comes_before_the_budget() {
    let rig = Rig::new();
    let mut config = cfg(1 << 20);
    config.min_free_bytes = 100_000;
    rig.sim.set_capacity(200_000);
    let (cache, _) = rig.open(config);
    let (a, b, c) = (path(1, 4), path(2, 4), path(3, 4));
    assert_eq!(spill(&cache, &a, &[32]), 1);
    assert_eq!(restored(&cache, &a), Some(32));
    // The filesystem fills up for other reasons: the next spill has to give storage back first.
    rig.sim.set_capacity(150_000);
    assert_eq!(spill(&cache, &b, &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.live_bytes), (1, PATH));
    assert_eq!((restored(&cache, &a), restored(&cache, &b)), (None, Some(32)));
    // And when giving everything back is not enough, nothing is written.
    rig.sim.set_capacity(120_000);
    assert_eq!(spill(&cache, &c, &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.txns_refused, s.live_bytes, rig.log_bytes()), (1, 0, 0));
    assert!(!s.writes_disabled, "a full filesystem is not a failed drive");
}

#[test]
fn a_damaged_kv_strip_takes_what_hangs_below_it_and_the_restore_goes_back_before_it() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[24, 48]);
    // One flipped bit in the state bytes of the fifth strip.
    rig.damage(&entry(&cache, Kind::Kv, 40).loc, |rec| rec[RECORD_HEADER_BYTES + 100] ^= 0x10);
    let end = entry(&cache, Kind::Checkpoint, 48).key;
    assert!(cache.has_checkpoint(&end));
    let (position, got) = restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap();
    assert_eq!((position, got.strips.iter().map(|s| s.0).collect::<Vec<_>>()), (24, vec![8, 16, 24, 32]), "the fourth came with the first three");
    exact_up_to(&cache, &tokens, 0, 24, &got).unwrap();
    assert!(!cache.has_checkpoint(&end), "whether or not the writer got to it");
    assert!(cache.flush(WAIT));
    let s = cache.stats();
    assert_eq!((s.corrupt_records, s.read_errors), (1, 0));
    assert_eq!((s.lookups, s.lookup_hits, s.restores, s.shortened_restores, s.restore_failures), (1, 1, 1, 1, 0));
    assert_eq!((s.restored_strips, s.restored_bytes), (4, 4 * STRIP + CKPT));
    // Strips 40 and 48 and the GDP checkpoint at 48 are gone, and with them strip 32, which led nowhere else.
    assert_eq!((s.live_strips, s.live_checkpoints), (3, 1));
    assert_eq!(rig.log_bytes(), 3 * STRIP + CKPT);
    assert_eq!(restored(&cache, &tokens), Some(24));
    assert_eq!(cache.stats().shortened_restores, 1, "the lookup knows by now");
    // The next spill of the same path puts it back.
    assert_eq!(spill(&cache, &tokens, &[48]), 1);
    assert_eq!(restored(&cache, &tokens), Some(48));
    assert_eq!(audit(&cache).unwrap(), 8);
}

#[test]
fn a_damaged_gdp_checkpoint_is_dropped_alone() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[24, 48]);
    // The checkpoint at 24 reads as zeros, as if a hole had been punched under it. Nobody notices
    // while restores go to 48: its bytes are not read.
    rig.damage(&entry(&cache, Kind::Checkpoint, 24).loc, |rec| rec.fill(0));
    assert_eq!(restored(&cache, &tokens), Some(48));
    let err = restore(&cache, &tokens, 0, 30, STRIDE).unwrap().unwrap_err();
    assert!(matches!(err, RestoreError::Corrupt { kind: Kind::Checkpoint, position: 24, .. }), "{err:?}");
    assert!(cache.flush(WAIT));
    let s = cache.stats();
    assert_eq!((s.corrupt_records, s.live_strips, s.live_checkpoints), (1, 6, 1), "the node stays: the restore point at 48 needs its strip");
    assert!(restore(&cache, &tokens, 0, 30, STRIDE).is_none());
    assert_eq!(restored(&cache, &tokens), Some(48));
    // A header whose CRC no longer holds, on the deepest restore point: its strips lead nowhere now.
    rig.damage(&entry(&cache, Kind::Checkpoint, 48).loc, |rec| rec[20] ^= 1);
    let err = restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap_err();
    assert_eq!(err, RestoreError::Corrupt { kind: Kind::Checkpoint, position: 48, error: RecordError::Crc });
    assert!(cache.flush(WAIT));
    assert!(cache.entries().is_empty());
    assert_eq!(rig.log_bytes(), 0);
    cache.check().unwrap();
}

#[test]
fn records_that_are_valid_but_not_the_ones_asked_for_are_rejected() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[48]);
    // The drive returns the strip of position 16 where the strip of position 8 lives (a misdirected
    // write, a stale block): its checksums hold, its identity does not.
    let (first, second) = (entry(&cache, Kind::Kv, 8).loc, entry(&cache, Kind::Kv, 16).loc);
    assert_eq!(first.segment, second.segment);
    let path_ = rig.segment_path(&first);
    let mut bytes = rig.sim.read_file(&path_).unwrap();
    let copy = bytes[second.offset as usize..second.end() as usize].to_vec();
    bytes[first.offset as usize..first.end() as usize].copy_from_slice(&copy);
    rig.sim.overwrite(&path_, bytes);
    let err = restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap_err();
    assert_eq!(err, RestoreError::Corrupt { kind: Kind::Kv, position: 8, error: RecordError::Mismatch("key") });
    assert!(cache.flush(WAIT));
    assert!(cache.entries().is_empty(), "everything hangs below the first strip");
    assert_eq!(rig.log_bytes(), 0);

    // Records whose key and checksums are right but whose token ids are not the prompt's: a key
    // collision would look like this, and so would a spill that filed state under the wrong prefix.
    let mut records = raw_path(&cache, &tokens, 4, true);
    records[2].tokens[5] ^= 1;
    raw_txn(&cache, cache.root(), &records);
    assert_eq!(cache.stats().live_checkpoints, 1);
    let err = restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap_err();
    assert_eq!(err, RestoreError::Corrupt { kind: Kind::Kv, position: 24, error: RecordError::Tokens });
    assert!(cache.flush(WAIT));
    assert_eq!(cache.stats().corrupt_records, 2);
    assert!(cache.entries().is_empty());
}

#[test]
fn a_read_error_is_a_miss_and_the_path_is_dropped() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[48]);
    // The log segment is shorter than the manifest says (truncated behind the store's back).
    let loc = entry(&cache, Kind::Kv, 8).loc;
    let seg = rig.segment_path(&loc);
    let bytes = rig.sim.read_file(&seg).unwrap();
    rig.sim.overwrite(&seg, bytes[..bytes.len() / 2].to_vec());
    let err = restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap_err();
    assert!(matches!(err, RestoreError::Io(_)), "{err:?}");
    assert!(cache.flush(WAIT));
    assert!(cache.entries().is_empty());
    assert!(restore(&cache, &tokens, 0, 50, STRIDE).is_none());
    // A reopen would have found the same: an entry whose log segment cannot hold it does not exist.
    spill(&cache, &tokens, &[48]);
    let loc = entry(&cache, Kind::Checkpoint, 48).loc;
    drop(cache);
    let seg = rig.segment_path(&loc);
    let bytes = rig.sim.read_file(&seg).unwrap();
    rig.sim.overwrite(&seg, bytes[..loc.offset as usize + 100].to_vec());
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.strips, report.checkpoints, report.dropped_records), (0, 0, 7));
    assert!(cache.entries().is_empty());
    assert_eq!(rig.log_bytes(), 0);
}

/// Many conversations begin alike and share their first strips. One read brings those and the first strips of
/// one conversation's own: when it fails for a sector of the latter, the others lose nothing.
#[test]
fn a_bad_sector_in_one_conversation_costs_the_others_nothing() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let stem = path(1, 2)[..2 * STRIDE as usize].to_vec();
    let conversations: Vec<Vec<u32>> = (2..5).map(|seed| [&stem[..], &path(seed, 6)].concat()).collect();
    for c in &conversations {
        spill(&cache, c, &[4 * STRIDE, 8 * STRIDE]);
    }
    let there = |cache: &SsdPrefixCache| conversations.iter().map(|c| restored(cache, c)).collect::<Vec<_>>();
    assert_eq!(there(&cache), [Some(64); 3]);
    let own = key_of(cache.root(), &conversations[0][..3 * STRIDE as usize], STRIDE as usize);
    let bad = cache.entries().into_iter().find(|e| e.key == own).unwrap();
    rig.spoil(&bad.loc);
    let err = restore(&cache, &conversations[0], 0, 66, STRIDE).unwrap().unwrap_err();
    assert_eq!(err, RestoreError::Io("KV strip at position 24: a bad sector".into()), "it says which record it was");
    assert!(cache.flush(WAIT));
    assert_eq!(there(&cache), [None, Some(64), Some(64)]);
    let s = cache.stats();
    assert_eq!((s.read_errors, s.corrupt_records, s.live_checkpoints), (2, 1, 4));
}

/// The three reads of this restore: three strips, three more behind the first GDP checkpoint, and the second one.
const READS: u64 = 3;

fn six_strips() -> (Rig, SsdPrefixCache, Vec<u32>) {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 6);
    assert_eq!(spill(&cache, &tokens, &[24, 48]), 2);
    (rig, cache, tokens)
}

fn fail_a_read(rig: &Rig, nth: u64, error: std::io::ErrorKind) {
    rig.sim.inject(Fault { kind: OpKind::Read, path_contains: "seg-".into(), nth, error });
}

#[test]
fn a_read_that_fails_once_costs_nothing() {
    let (rig, cache, tokens) = six_strips();
    for nth in 0..READS {
        fail_a_read(&rig, nth, std::io::ErrorKind::Other);
        assert_eq!(restored(&cache, &tokens), Some(48), "read {nth}");
        assert_eq!(rig.sim.pending_faults(), 0, "read {nth}");
    }
    fail_a_read(&rig, READS, std::io::ErrorKind::Other);
    assert_eq!((restored(&cache, &tokens), rig.sim.clear_faults()), (Some(48), 1), "there is no other read");
    let s = cache.stats();
    assert_eq!((s.read_errors, s.corrupt_records, s.shortened_restores, s.restore_failures), (READS, 0, 0, 0));
    assert_eq!(audit(&cache).unwrap(), 8);
}

/// A record that fails twice in a row is given up. Without memory the kernel has not asked the drive, though, and
/// that says nothing about the record: the next request may have it.
#[test]
fn what_the_kernel_had_no_memory_for_stays() {
    use std::io::ErrorKind::{Other, OutOfMemory, TimedOut};
    for (error, stays) in [(OutOfMemory, true), (TimedOut, false), (Other, false)] {
        for (nth, before) in [(0, None), (1, Some(24)), (2, Some(24))] {
            let (rig, cache, tokens) = six_strips();
            let case = format!("read {nth} fails with {error:?}");
            fail_a_read(&rig, nth, error);
            fail_a_read(&rig, 0, error);
            match restore(&cache, &tokens, 0, 50, STRIDE).unwrap() {
                Ok((position, got)) => {
                    assert_eq!(Some(position), before, "{case}");
                    exact_up_to(&cache, &tokens, 0, position, &got).unwrap();
                }
                Err(e) => assert!(before.is_none() && matches!(e, RestoreError::Io(_)), "{case}: {e}"),
            }
            assert!(cache.flush(WAIT));
            let s = cache.stats();
            assert_eq!((s.read_errors, s.corrupt_records), (2, !stays as u64), "{case}");
            assert_eq!(restored(&cache, &tokens), if stays { Some(48) } else { before }, "{case}");
        }
    }
}

/// Before a lost record there may be the end of an earlier prompt, off the grid. That takes its short strip as
/// well, unless a whole one was delivered that covers it.
#[test]
fn a_restore_goes_back_to_where_an_earlier_prompt_ended() {
    let cases: [(u64, Kind, u64, &[u64], u64); 6] = [
        (0, Kind::Kv, 24, &[8, 16, 21], 21),
        (0, Kind::Kv, 32, &[8, 16, 24, 29], 29),
        (0, Kind::Checkpoint, 40, &[8, 16, 24, 32, 40], 29),
        // On top of a prefix in RAM that ends within a strip.
        (18, Kind::Kv, 24, &[21], 21),
        (26, Kind::Kv, 32, &[29], 29),
        (26, Kind::Checkpoint, 40, &[32, 40], 29),
    ];
    for (floor, kind, lost, strips, end) in cases {
        let rig = Rig::new();
        let (cache, _) = rig.open(cfg(1 << 20));
        let tokens = path(1, 6);
        spill(&cache, &tokens, &[16, 21, 29, 40]);
        rig.spoil(&entry(&cache, kind, lost).loc);
        let case = format!("{} at {lost} lost, {floor} in RAM", kind.name());
        let (position, got) = restore(&cache, &tokens, floor, 50, 1).unwrap().unwrap();
        assert_eq!((position, got.strips.iter().map(|s| s.0).collect::<Vec<_>>()), (end, strips.to_vec()), "{case}");
        exact_up_to(&cache, &tokens, floor, end, &got).unwrap();
        // The next one goes there at once.
        assert!(cache.flush(WAIT));
        let (position, got) = restore(&cache, &tokens, floor, 50, 1).unwrap().unwrap();
        assert_eq!((position, cache.stats().shortened_restores), (end, 1), "{case}");
        exact(&cache, &tokens, floor, end, &got).unwrap();
    }
}

/// The caller can compute a short way faster than the drive brings it, and that is no different after a loss.
#[test]
fn a_restore_goes_back_only_as_far_as_it_is_worth_it() {
    let cases = [(0, 24, true), (0, 25, false), (8, 16, true), (9, 16, false), (23, 1, true), (24, 1, false), (30, 8, false)];
    // The end of the very prompt is worth it whatever it gains: that is where this one sets out for.
    for (limit, cases) in [(50, &cases[..]), (48, &[(0, 24, true), (0, 100, false), (40, 100, false)])] {
        for &(floor, min_gain, goes_back) in cases {
            let (rig, cache, tokens) = six_strips();
            rig.spoil(&entry(&cache, Kind::Checkpoint, 48).loc);
            let got = restore(&cache, &tokens, floor, limit, min_gain).unwrap();
            let case = format!("{floor} in RAM, limit {limit}, gain {min_gain}: {got:?}");
            assert_eq!(got.ok().map(|(position, _)| position), goes_back.then_some(24), "{case}");
            assert_eq!(cache.stats().restore_failures, !goes_back as u64, "{case}");
        }
    }
}

/// Every restore point that is lost can cost two reads that the drive takes long to fail.
#[test]
fn a_restore_gives_up_after_the_fourth_restore_point() {
    for bad in [3, 4, 5] {
        let rig = Rig::new();
        let (cache, _) = rig.open(cfg(1 << 20));
        let tokens = path(1, 6);
        spill(&cache, &tokens, &[8, 16, 24, 32, 40, 48]);
        for i in 0..bad {
            rig.spoil(&entry(&cache, Kind::Checkpoint, 48 - i * STRIDE).loc);
        }
        let got = restore(&cache, &tokens, 0, 50, STRIDE).unwrap();
        assert!(cache.flush(WAIT));
        let s = cache.stats();
        if bad == 3 {
            assert_eq!((got.unwrap().0, s.read_errors, s.corrupt_records), (24, 6, 3));
        } else {
            // It is about the first one that was lost, the one the request was to resume at.
            assert_eq!(got.unwrap_err(), RestoreError::Io("GDP checkpoint at position 48: a bad sector".into()));
            assert_eq!((s.read_errors, s.corrupt_records), (8, 4), "whatever lies before it");
            assert_eq!(restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap().0, if bad == 4 { 16 } else { 8 });
        }
    }
}

/// Looks at how often the nodes of the restore points at 24 and 48 are pinned when the GDP checkpoint arrives,
/// and takes it or not.
struct Watch<'a> {
    cache: &'a SsdPrefixCache,
    nodes: [Key; 2],
    pins: Option<(u64, [u32; 2])>,
    refuse: Option<(Kind, u64)>,
}

impl Watch<'_> {
    fn pins(&self) -> [u32; 2] {
        let st = self.cache.sh().lock();
        self.nodes.map(|key| st.index.get(&key).map_or(0, |n| n.pins))
    }

    fn take(&self, kind: Kind, position: u64) -> Result<(), String> {
        if self.refuse == Some((kind, position)) {
            return Err("the device is gone".into());
        }
        Ok(())
    }
}

impl RestoreSink for Watch<'_> {
    fn strip(&mut self, position: u64, _: &[u8]) -> Result<(), String> {
        self.take(Kind::Kv, position)
    }

    fn checkpoint(&mut self, position: u64, _: &[u8]) -> Result<(), String> {
        self.pins = Some((position, self.pins()));
        self.take(Kind::Checkpoint, position)
    }
}

#[test]
fn a_restore_that_goes_back_holds_the_new_restore_point_and_lets_go_of_the_old_one() {
    let (rig, cache, tokens) = six_strips();
    let nodes = [24, 48].map(|at| entry(&cache, Kind::Checkpoint, at).key);
    let mut watch = Watch { cache: &cache, nodes, pins: None, refuse: None };
    let found = cache.find(&tokens, 0, 50, STRIDE).unwrap();
    assert_eq!((found.position(), watch.pins()), (48, [0, 1]));
    rig.spoil(&entry(&cache, Kind::Checkpoint, 48).loc);
    assert_eq!(found.run(&tokens, &mut watch), Ok(24));
    assert_eq!((watch.pins, watch.pins()), (Some((24, [1, 0])), [0, 0]));
    // It counts as used now, and the strips that led to the old one go once nobody holds them.
    assert!(cache.flush(WAIT));
    assert_eq!((cache.stats().live_strips, cache.stats().live_checkpoints), (3, 1));
    assert_eq!(rig.log_bytes(), 3 * STRIP + CKPT);
}

/// What the device refuses is no fault of the record. It ends the restore, also one that has gone back before.
#[test]
fn an_error_of_the_sink_ends_the_restore_and_drops_nothing() {
    for (refuse, damaged) in [((Kind::Kv, 16), 0), ((Kind::Checkpoint, 48), 0), ((Kind::Checkpoint, 24), 1)] {
        let (rig, cache, tokens) = six_strips();
        if damaged > 0 {
            rig.spoil(&entry(&cache, Kind::Kv, 40).loc);
        }
        let nodes = [24, 48].map(|at| entry(&cache, Kind::Checkpoint, at).key);
        let mut watch = Watch { cache: &cache, nodes, pins: None, refuse: Some(refuse) };
        let error = cache.find(&tokens, 0, 50, STRIDE).unwrap().run(&tokens, &mut watch).unwrap_err();
        assert_eq!(error, RestoreError::Sink("the device is gone".into()), "{refuse:?}");
        assert!(cache.flush(WAIT));
        let s = cache.stats();
        assert_eq!((s.restores, s.shortened_restores, s.restore_failures, s.corrupt_records), (0, 0, 1, damaged), "{refuse:?}");
        assert_eq!((watch.pins(), restored(&cache, &tokens)), ([0, 0], Some(if damaged > 0 { 24 } else { 48 })), "{refuse:?}");
    }
}

/// A restore was found, and before it runs another one comes to a damaged record of the same path. The path is
/// deleted and written again. The late one finds the old records gone, or damaged where the drive cannot punch
/// holes, and leaves the new ones alone.
#[test]
fn a_late_restore_does_not_drop_what_came_in_place_of_a_damaged_record() {
    for punch in [true, false] {
        let rig = Rig::new();
        rig.sim.set_punch_supported(punch);
        let (cache, _) = rig.open(cfg(1 << 20));
        let tokens = path(1, 6);
        spill(&cache, &tokens, &[16, 48]);
        let late = cache.find(&tokens, 0, 50, STRIDE).unwrap();
        rig.damage(&entry(&cache, Kind::Kv, 40).loc, |rec| rec[300] ^= 1);
        assert_eq!(restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap().0, 16);
        assert!(cache.flush(WAIT));
        assert_eq!((cache.stats().live_strips, spill(&cache, &tokens, &[48])), (2, 1));

        let mut sink = Collected::default();
        assert_eq!(late.run(&tokens, &mut sink), Ok(16), "punched: {punch}");
        exact_up_to(&cache, &tokens, 0, 16, &sink).unwrap();
        assert!(cache.flush(WAIT));
        let s = cache.stats();
        assert_eq!((s.corrupt_records, s.shortened_restores, s.live_strips, s.live_checkpoints), (1, 2, 6, 2), "punched: {punch}");
        assert_eq!((restored(&cache, &tokens), audit(&cache)), (Some(48), Ok(8)), "punched: {punch}");
    }
}

/// The writer may be busy for a while, or have no room to record a deletion. Until it gets to a bad GDP
/// checkpoint, lookups pass it by and find what lies deeper.
#[test]
fn a_bad_gdp_checkpoint_does_not_hide_what_lies_below_it() {
    let rig = Rig::new();
    let door = Arc::new(Door::default());
    let (cache, _) = rig.open(SsdCacheConfig { observer: Some(door.clone()), ..cfg(1 << 20) });
    let tokens = path(1, 6);
    spill(&cache, &tokens, &[24, 48]);
    let bad = entry(&cache, Kind::Checkpoint, 24);
    // The writer stands at the door with another conversation.
    door.close(true);
    door.until(|s| {
        s.writer_is_there = false;
        true
    });
    let (mut txn, mut chunk) = (cache.begin(cache.root()).unwrap(), cache.chunk().unwrap());
    for r in raw_path(&cache, &path(2, 1), 1, true) {
        fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    }
    txn.submit(chunk);
    txn.commit().unwrap();
    door.until(|s| s.writer_is_there);

    rig.damage(&bad.loc, |rec| rec[300] ^= 1);
    // Two that were on their way there find the same.
    for found in [(); 2].map(|()| cache.find(&tokens, 0, 30, STRIDE).unwrap()) {
        let error = found.run(&tokens, &mut Collected::default()).unwrap_err();
        assert!(matches!(error, RestoreError::Corrupt { kind: Kind::Checkpoint, position: 24, .. }), "{error}");
    }
    assert_eq!(cache.stats().corrupt_records, 1, "one record");
    assert!(cache.find(&tokens, 0, 30, STRIDE).is_none() && !cache.has_checkpoint(&bad.key));
    assert_eq!(restored(&cache, &tokens), Some(48));
    assert!(cache.entries().iter().any(|e| e.seq == bad.seq), "nobody has deleted it yet");

    door.close(false);
    assert!(cache.flush(WAIT));
    assert!(!cache.entries().iter().any(|e| e.seq == bad.seq));
    assert_eq!((restored(&cache, &tokens), audit(&cache)), (Some(48), Ok(9)));
}

/// A drive that is gone for a while takes no deletion either. What a restore gives up then is gone for this
/// process, and the next one finds all of it.
#[test]
fn a_drive_that_neither_reads_nor_writes_loses_nothing() {
    let (rig, cache, tokens) = six_strips();
    fail_a_read(&rig, 0, std::io::ErrorKind::Other);
    fail_a_read(&rig, 0, std::io::ErrorKind::Other);
    rig.sim.inject(Fault { kind: OpKind::Write, path_contains: "MANIFEST".into(), nth: 0, error: std::io::ErrorKind::Other });
    let error = restore(&cache, &tokens, 0, 50, STRIDE).unwrap().unwrap_err();
    assert_eq!(error, RestoreError::Io("KV strip at position 8: injected fault".into()));
    assert!(cache.flush(WAIT));
    assert_eq!((rig.sim.pending_faults(), cache.writes_enabled(), cache.entries().len()), (0, false, 0));
    drop(cache);
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.strips, report.checkpoints, report.dropped_records), (6, 2, 0));
    assert_eq!((restored(&cache, &tokens), audit(&cache)), (Some(48), Ok(8)));
}

/// A manifest that is there but cannot be read just now names entries all the same: opening without
/// it would take their log segments for orphans and delete them.
#[test]
fn a_manifest_that_cannot_be_read_fails_the_open_and_costs_nothing() {
    // The drive, the process's file limit, the permissions, the memory.
    for errno in [libc::EIO, libc::EMFILE, libc::EACCES, libc::ENOMEM] {
        for kind in [OpKind::Open, OpKind::Stat, OpKind::Read] {
            let what = format!("{kind:?} fails with {}", std::io::Error::from_raw_os_error(errno));
            let rig = Rig::new();
            let (cache, _) = rig.open(cfg(1 << 20));
            let tokens = path(1, 4);
            spill(&cache, &tokens, &[16, 32]);
            drop(cache);
            let (ops, files) = (rig.sim.ops(), rig.sim.list(&rig.dir()).unwrap());
            rig.sim.inject(Fault { kind, path_contains: "MANIFEST".into(), nth: 0, error: std::io::Error::from_raw_os_error(errno).kind() });
            let err = rig.try_open(cfg(1 << 20)).err().unwrap_or_else(|| panic!("{what}: opened without the manifest"));
            assert!(matches!(&err, SsdCacheError::Io(s) if s.contains("MANIFEST")), "{what}: {err}");
            assert_eq!(rig.sim.ops(), ops, "{what}: the failed open changed the filesystem");
            assert_eq!(rig.sim.list(&rig.dir()).unwrap(), files, "{what}");
            // Once the manifest can be read again, everything is there.
            let (cache, report) = rig.open(cfg(1 << 20));
            assert_eq!((report.strips, report.checkpoints, report.dropped_records, report.orphan_segments), (4, 2, 0, 0), "{what}");
            assert_eq!(restored(&cache, &tokens), Some(32), "{what}");
            assert_eq!(audit(&cache).unwrap(), 6, "{what}");
        }
    }
}

/// A crash can bring back a manifest that a newer one had replaced. It names records that were
/// deleted since and none that were added, so it does not stand in for the newer one while that
/// cannot be read.
#[test]
fn an_older_manifest_does_not_stand_in_for_one_that_cannot_be_read() {
    let mut rig = Rig::new();
    let tokens = path(1, 4);
    let (cache, _) = rig.open(cfg(1 << 20));
    spill(&cache, &tokens, &[32]);
    let first = cache.stats().manifest_generation;
    rig.sim.sync_dir(&rig.dir()).unwrap();
    drop(cache);
    let (cache, report) = rig.open(cfg(1 << 20));
    let second = report.generation;
    drop(cache);
    let image = rig.sim.image();
    let (old, new) = (manifest_file_name(first), manifest_file_name(second));
    // What happens when a look of `kind` at the manifest `name` fails. Both are there again.
    let mut open_failing = |kind, name: &str, errno| {
        rig.sim = image.materialize(Unsynced::Kept, DirOps::Undone);
        let files = rig.sim.list(&rig.dir()).unwrap();
        assert_eq!(files.iter().filter(|f| f.name == old || f.name == new).count(), 2, "{files:?}");
        rig.sim.inject(Fault { kind, path_contains: name.into(), nth: 0, error: std::io::Error::from_raw_os_error(errno).kind() });
        let opened = rig.try_open(cfg(1 << 20));
        if opened.is_err() {
            assert_eq!(rig.sim.list(&rig.dir()).unwrap(), files, "the failed open changed the filesystem");
        }
        opened.map(|(cache, report)| (report.replayed_generation, restored(&cache, &tokens)))
    };
    for kind in [OpKind::Open, OpKind::Stat, OpKind::Read] {
        let err = open_failing(kind, &new, libc::EIO).expect_err("it opened without the newest manifest");
        assert!(matches!(&err, SsdCacheError::Io(s) if s.contains(&new)), "{err}");
        // The older one is not even looked at when the newest is whole.
        assert_eq!(open_failing(kind, &old, libc::EIO), Ok((Some(second), Some(32))));
    }
    // One that is gone by the time it is opened is no reason to wait.
    assert_eq!(open_failing(OpKind::Open, &new, libc::ENOENT), Ok((Some(first), Some(32))));
}

/// Whichever look at the filesystem fails while the store opens — an open, a read, a stat, a
/// listing — nothing that was committed is lost by it.
#[test]
fn no_single_failed_look_at_open_loses_an_entry() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let prompts: Vec<Vec<u32>> = (0..4).map(|i| path(i, 6)).collect();
    for p in &prompts {
        assert_eq!(spill(&cache, p, &[24, 48]), 2);
    }
    // Something to reclaim, so that the open also has log segments to repair.
    let mut txn = cache.begin(cache.root()).unwrap();
    let mut chunk = cache.chunk().unwrap();
    let r = &raw_path(&cache, &path(9, 1), 1, false)[0];
    fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    txn.submit(chunk);
    assert!(cache.flush(WAIT));
    let image = rig.sim.image();
    drop(txn);
    drop(cache);
    let (mut refused, mut survived) = (0, 0);
    for kind in OpKind::LOOKS {
        for nth in 0.. {
            let rig = Rig { sim: image.materialize(Unsynced::Kept, DirOps::Kept), ..Rig::new() };
            rig.sim.inject(Fault { kind, path_contains: String::new(), nth, error: std::io::Error::from_raw_os_error(libc::EIO).kind() });
            let first = rig.try_open(cfg(1 << 20));
            if rig.sim.clear_faults() == 1 {
                break; // the open looks this way fewer times than that
            }
            match first {
                Ok((cache, _)) => {
                    assert_eq!(cache.entries().len(), 32, "look {nth} of kind {kind:?} failed");
                    survived += 1;
                }
                Err(e) => {
                    assert!(matches!(e, SsdCacheError::Io(_)), "look {nth} of kind {kind:?} failed: {e}");
                    refused += 1;
                }
            }
            let (cache, report) = rig.open(cfg(1 << 20));
            assert_eq!((report.strips, report.checkpoints, report.dropped_records), (24, 8, 0), "after look {nth} of kind {kind:?} failed");
            assert_eq!(audit(&cache).unwrap(), 32);
            for p in &prompts {
                assert_eq!(restored(&cache, p), Some(48));
            }
        }
    }
    assert!(refused >= 6 && survived >= 1, "{refused} refused, {survived} survived");
}

#[test]
fn a_node_whose_checkpoint_was_dropped_under_a_reader_is_pruned_when_the_reader_lets_go() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 4);
    spill(&cache, &tokens, &[32]);
    rig.damage(&entry(&cache, Kind::Checkpoint, 32).loc, |rec| rec[RECORD_HEADER_BYTES + 7] ^= 1);
    // Two restores hold the same restore point; the first to read finds the damage.
    let held = cache.find(&tokens, 0, 34, STRIDE).unwrap();
    let reader = cache.find(&tokens, 0, 34, STRIDE).unwrap();
    assert!(reader.run(&tokens, &mut Collected::default()).is_err());
    assert!(cache.flush(WAIT));
    // The GDP checkpoint is gone; the node stays while the other restore holds it.
    let s = cache.stats();
    assert_eq!((s.live_strips, s.live_checkpoints), (4, 0));
    cache.check().unwrap();
    assert!(cache.find(&tokens, 0, 34, STRIDE).is_none());
    // Its read fails too (the record was punched), and when it lets go the strips that lead nowhere go.
    assert!(held.run(&tokens, &mut Collected::default()).is_err());
    assert!(cache.flush(WAIT));
    assert!(cache.entries().is_empty());
    assert_eq!(rig.log_bytes(), 0);
    cache.check().unwrap();
}

#[test]
fn a_write_error_stops_writing_for_good_and_restores_keep_working() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let (a, b) = (path(1, 4), path(2, 4));
    spill(&cache, &a, &[32]);
    rig.sim.inject(Fault { kind: OpKind::Write, path_contains: "seg-".into(), nth: 0, error: std::io::ErrorKind::Other });
    assert_eq!(spill(&cache, &b, &[32]), 1);
    let s = cache.stats();
    assert!(s.writes_disabled && !cache.writes_enabled());
    assert_eq!((s.write_errors, s.txns_committed), (1, 1));
    assert!(cache.begin(cache.root()).is_none());
    assert_eq!(spill(&cache, &b, &[32]), 0, "the drive works again, the store does not try it");
    assert_eq!(restored(&cache, &a), Some(32));
    assert_eq!(restored(&cache, &b), None);
    drop(cache);
    // A restart is the only way back.
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.strips, report.checkpoints), (4, 1));
    assert!(cache.writes_enabled());
    assert_eq!(spill(&cache, &b, &[32]), 1);
    assert_eq!(restored(&cache, &b), Some(32));
    assert_eq!(rig.log_bytes(), 2 * PATH);
}

#[test]
fn a_failed_flush_is_never_retried() {
    for (target, committed_after_reopen) in [("seg-", false), ("MANIFEST", true)] {
        let rig = Rig::new();
        let (cache, _) = rig.open(cfg(1 << 20));
        let (a, b) = (path(1, 4), path(2, 4));
        spill(&cache, &a, &[32]);
        rig.sim.inject(Fault { kind: OpKind::Sync, path_contains: target.into(), nth: 0, error: std::io::ErrorKind::Other });
        let before = rig.sim.trace().len();
        spill(&cache, &b, &[32]);
        spill(&cache, &path(3, 4), &[32]);
        let s = cache.stats();
        assert!(s.writes_disabled, "{target}");
        assert_eq!((s.write_errors, s.txns_committed), (1, 1), "{target}");
        // Everything the drive was asked to do from the failed flush on: nothing. No second flush,
        // no punch, no further write, for this transaction or the next.
        let after: Vec<OpKind> = rig.sim.trace()[before..].iter().map(|(k, _)| *k).collect();
        let expected = if target == "seg-" { vec![OpKind::Write] } else { vec![OpKind::Write, OpKind::Sync, OpKind::Write] };
        assert_eq!(after, expected, "{target}: up to the flush that failed, and no further");
        // Not acknowledged, so not visible: whatever the drive did with it.
        assert_eq!(restored(&cache, &b), None, "{target}");
        assert_eq!(restored(&cache, &a), Some(32));
        let ops = rig.sim.ops();
        drop(cache);
        assert_eq!(rig.sim.ops(), ops, "{target}: shutting down does not try the drive again either");
        // The simulated file still holds what was written before the failed flush. A frame that
        // reached the manifest names records that were left untouched for exactly this case; data
        // that no frame names is reclaimed.
        let (cache, report) = rig.open(cfg(1 << 20));
        assert_eq!(report.checkpoints, if committed_after_reopen { 2 } else { 1 }, "{target}");
        assert_eq!(restored(&cache, &b), committed_after_reopen.then_some(32), "{target}");
        assert_eq!(rig.log_bytes(), report.live_bytes, "{target}");
        audit(&cache).unwrap();
    }
}

/// Three prompts. The first two are in the store when `mark` is taken; since then the first has gone on,
/// the second has got another restore point on a strip from before, and the third is new.
struct Doubt {
    prompts: [Vec<u32>; 3],
    mark: u64,
}

impl Doubt {
    /// Records since the mark: four strips and a checkpoint, one checkpoint, and five strips and two.
    const RECORDS: u64 = 5 + 1 + 7;

    fn in_a(cache: &SsdPrefixCache) -> Doubt {
        let prompts = [path(1, 8), path(2, 4), path(3, 4)];
        spill(cache, &prompts[0], &[32]);
        spill(cache, &prompts[1], &[16, 32]);
        let mark = cache.mark();
        spill(cache, &prompts[0], &[64]);
        spill(cache, &prompts[1], &[24]);
        spill(cache, &prompts[2], &[32, 34]);
        Doubt { prompts, mark }
    }

    fn restored(&self, cache: &SsdPrefixCache) -> [Option<u64>; 3] {
        [0, 1, 2].map(|i| restored(cache, &self.prompts[i]))
    }

    /// What is there is what was there at the mark.
    fn is_gone(&self, cache: &SsdPrefixCache) {
        assert_eq!(self.restored(cache), [Some(32), Some(32), None]);
        assert_eq!(cache.entries().iter().map(|e| (e.kind, e.position)).filter(|e| *e == (Kind::Checkpoint, 24)).count(), 0);
        assert_eq!(audit(cache).unwrap(), 5 + 6);
    }
}

#[test]
fn what_was_written_since_a_mark_goes_for_good_and_nothing_follows_it() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let doubt = Doubt::in_a(&cache);
    assert_eq!(doubt.restored(&cache), [Some(64), Some(32), Some(34)]);
    assert_eq!(cache.distrust(doubt.mark, WAIT), Ok(Doubt::RECORDS));
    doubt.is_gone(&cache);
    let s = cache.stats();
    assert!(s.writes_disabled && !cache.writes_enabled());
    assert_eq!((s.write_errors, s.evicted_strips, s.corrupt_records), (0, 0, 0), "nothing is wrong with the drive or the records");
    assert_eq!(rig.log_bytes(), s.live_bytes, "their bytes are free again");
    assert_eq!(spill(&cache, &path(4, 4), &[32]), 0);
    assert_eq!(cache.distrust(doubt.mark, WAIT), Ok(0), "twice is no harm");
    drop(cache);
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.strips, report.checkpoints, report.dropped_records), (8, 3, 0));
    doubt.is_gone(&cache);
    // The next process writes again, and a mark of its own is past all that was there before it.
    let mark = cache.mark();
    assert_eq!(spill(&cache, &doubt.prompts[2], &[32]), 1);
    assert_eq!(cache.distrust(mark, WAIT), Ok(5));
    doubt.is_gone(&cache);
}

#[test]
fn a_transaction_that_was_under_way_does_not_commit_after_a_distrust() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let tokens = path(1, 4);
    let mark = cache.mark();
    let begin = || {
        let mut txn = cache.begin(cache.root()).unwrap();
        let mut chunk = cache.chunk().unwrap();
        for r in raw_path(&cache, &tokens, 4, true) {
            fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
        }
        txn.submit(chunk);
        txn
    };
    let open = begin();
    assert_eq!(cache.distrust(mark, WAIT), Ok(0));
    let receipt = open.commit().unwrap();
    assert!(cache.flush(WAIT));
    assert_eq!(receipt.committed(), Some(false));
    assert!(cache.begin(cache.root()).is_none());
    assert!(cache.entries().is_empty());
    assert_eq!(rig.log_bytes(), 0);
    drop(cache);
    assert_eq!(rig.open(cfg(1 << 20)).1.strips, 0);
}

/// The drive takes no write any more, or has refused one before. What is on it cannot be told apart then,
/// but it can still be forgotten.
#[test]
fn a_drive_that_takes_no_deletion_loses_the_whole_namespace() {
    let manifest = |kind| Fault { kind, path_contains: "MANIFEST".into(), nth: 0, error: std::io::ErrorKind::StorageFull };
    for kind in [OpKind::Write, OpKind::Sync] {
        let rig = Rig::new();
        let (cache, _) = rig.open(cfg(1 << 20));
        let doubt = Doubt::in_a(&cache);
        rig.sim.inject(manifest(kind));
        assert_eq!(cache.distrust(doubt.mark, WAIT), Ok(Doubt::RECORDS), "{kind:?}");
        assert_eq!(doubt.restored(&cache), [Some(32), Some(32), None], "what is beyond doubt still serves this process");
        drop(cache);
        let (cache, report) = rig.open(cfg(1 << 20));
        assert_eq!((report.replayed_generation, report.strips), (None, 0), "{kind:?}");
        assert_eq!(rig.log_bytes(), 0);
        assert_eq!(spill(&cache, &doubt.prompts[0], &[32]), 1);
    }

    // The frame of the last transaction may be on the drive or not.
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let mark = cache.mark();
    rig.sim.inject(manifest(OpKind::Sync));
    spill(&cache, &path(1, 4), &[32]);
    assert!(cache.entries().is_empty());
    assert_eq!(cache.distrust(mark, WAIT), Ok(0));
    drop(cache);
    assert_eq!(rig.open(cfg(1 << 20)).1.strips, 0);

    // An error before the mark puts nothing in doubt.
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    spill(&cache, &path(1, 4), &[32]);
    rig.sim.inject(manifest(OpKind::Write));
    spill(&cache, &path(2, 4), &[32]);
    assert!(!cache.writes_enabled());
    assert_eq!(cache.distrust(cache.mark(), WAIT), Ok(0));
    drop(cache);
    assert_eq!(restored(&rig.open(cfg(1 << 20)).0, &path(1, 4)), Some(32));

    // Not even that works: whoever asked has to know, and which directory it is.
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let doubt = Doubt::in_a(&cache);
    rig.sim.inject(manifest(OpKind::Write));
    rig.sim.inject(manifest(OpKind::Remove));
    let error = cache.distrust(doubt.mark, WAIT).unwrap_err().to_string();
    assert!(error.contains(&rig.dir().display().to_string()), "{error}");
}

/// Holds the writer up, right after it has committed something, for as long as it is closed.
#[derive(Default)]
struct Door {
    state: Mutex<DoorState>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct DoorState {
    closed: bool,
    writer_is_there: bool,
}

impl Door {
    /// Changes the state, or looks at it until `done`.
    fn until(&self, mut done: impl FnMut(&mut DoorState) -> bool) {
        let (_state, late) = self.changed.wait_timeout_while(self.state.lock().unwrap(), WAIT, |s| !done(s)).unwrap();
        assert!(!late.timed_out(), "nobody comes to the door");
        self.changed.notify_all();
    }

    fn close(&self, closed: bool) {
        self.until(|s| {
            s.closed = closed;
            true
        });
    }
}

impl Observer for Door {
    fn committed(&self, _: &[(Kind, Key)]) {
        self.until(|s| {
            s.writer_is_there = true;
            true
        });
        self.until(|s| !s.closed);
    }
}

#[test]
fn a_distrust_does_not_wait_forever_for_a_drive_that_hangs() {
    let rig = Rig::new();
    let door = Arc::new(Door::default());
    let (cache, _) = rig.open(SsdCacheConfig { observer: Some(door.clone()), ..cfg(1 << 20) });
    let mark = cache.mark();
    door.close(true);
    let mut txn = cache.begin(cache.root()).unwrap();
    let mut chunk = cache.chunk().unwrap();
    for r in raw_path(&cache, &path(1, 4), 4, true) {
        fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    }
    txn.submit(chunk);
    txn.commit().unwrap();
    // Before that, the distrust could still stop the transaction, and the writer would never get to the door.
    door.until(|s| s.writer_is_there);
    // First the writer does not answer, and then its queue is full.
    for _ in 0..40 {
        let error = cache.distrust(mark, Duration::from_millis(2)).unwrap_err().to_string();
        assert!(error.contains("in time") && error.contains(&rig.dir().display().to_string()), "{error}");
    }
    door.close(false);
    assert_eq!(cache.distrust(mark, WAIT), Ok(0), "the ones before it have done it");
    assert!(cache.entries().is_empty());
}

/// Once the answer is there, no power cut brings a record back that is in doubt. Before that one may be
/// back, whole. What is beyond doubt is there either way.
#[test]
fn no_crash_brings_back_what_is_in_doubt() {
    // With a drive that takes the deletions, and with one that does not.
    for full in [false, true] {
        let run = |crash_at: Option<u64>| {
            let rig = Rig::new();
            let (cache, _) = rig.open(cfg(1 << 20));
            let doubt = Doubt::in_a(&cache);
            if full {
                rig.sim.inject(Fault { kind: OpKind::Write, path_contains: "MANIFEST".into(), nth: 0, error: std::io::ErrorKind::StorageFull });
            }
            let before = rig.sim.ops();
            if let Some(op) = crash_at {
                rig.sim.crash_at(op);
            }
            let told = cache.distrust(doubt.mark, WAIT).is_ok();
            let ops = rig.sim.ops() - before;
            let image = rig.sim.crash_image().unwrap_or_else(|| rig.sim.image());
            (rig, doubt, told, ops, image)
        };
        let (_, _, told, ops, _) = run(None);
        assert!(told && ops >= 2, "{ops} operations");
        for crash_at in (0..ops).map(Some).chain([None]) {
            let (rig, doubt, told, _, image) = run(crash_at);
            assert!(told || crash_at.is_some());
            for (bytes, dirs) in image.variants(8) {
                let context = format!("full: {full}, crash at {crash_at:?}, {bytes:?}, {dirs:?}");
                let after = Rig { sim: image.materialize(bytes, dirs), root: rig.root.clone(), ns: rig.ns.clone() };
                let (cache, _) = after.open(cfg(1 << 20));
                audit(&cache).unwrap_or_else(|e| panic!("{context}: {e}"));
                match doubt.restored(&cache) {
                    [Some(32), Some(32), None] => {}
                    [None, None, None] if full => {}
                    [Some(64), Some(32), Some(34)] if !told => {}
                    other => panic!("{context}: {other:?}, told: {told}"),
                }
            }
        }
    }
}

/// The last run wrote a deletion to the manifest and its flush failed: the next open reads it from
/// the page cache, but a power cut would take it back. The open must not reclaim a byte on its word
/// alone, or a cut in the middle of it leaves a manifest that names records of zeros.
#[test]
fn an_open_reclaims_nothing_before_its_own_manifest_is_durable() {
    let rig = Rig::new();
    let mut config = cfg(2 * PATH + PATH / 2 + 8192);
    config.manifest_slack_bytes = 1 << 20;
    let (cache, _) = rig.open(config.clone());
    let (a, b, c) = (path(1, 4), path(2, 4), path(3, 4));
    // One log segment holds both, so that it outlives `a`: its bytes are punched out of it.
    spill(&cache, &a, &[32]);
    spill(&cache, &b, &[32]);
    assert_eq!(cache.entries().iter().map(|e| e.loc.segment).collect::<std::collections::BTreeSet<_>>().len(), 1);
    rig.sim.inject(Fault { kind: OpKind::Sync, path_contains: "MANIFEST".into(), nth: 0, error: std::io::ErrorKind::Other });
    // `c` needs the room of `a`, whose deletion is written and not flushed.
    spill(&cache, &c, &[32]);
    assert!(cache.stats().writes_disabled);
    drop(cache);
    let left = rig.sim.image();
    let opening = {
        let rig = Rig { sim: SimFs::resume(&left), ..Rig::new() };
        let (cache, _) = rig.open(config.clone());
        assert_eq!((restored(&cache, &a), restored(&cache, &b)), (None, Some(32)), "the deletion is read back from the page cache");
        rig.sim.ops()
    };
    let mut states = 0;
    for op in 0..opening {
        let rig = Rig { sim: SimFs::resume(&left), ..Rig::new() };
        rig.sim.crash_at(op);
        let _ = rig.try_open(config.clone());
        let cut = rig.sim.crash_image().expect("the opening has that many operations");
        for (bytes, dirs) in cut.variants(16) {
            let rig = Rig { sim: cut.materialize(bytes, dirs), ..Rig::new() };
            let (cache, _) = rig.open(config.clone());
            let state = format!("power cut before operation {op} of the opening, {:?}, with {bytes:?} and {dirs:?}", cut.interrupted);
            audit(&cache).unwrap_or_else(|e| panic!("{state}: {e}"));
            assert_eq!(restored(&cache, &b), Some(32), "{state}");
            states += 1;
        }
    }
    assert!(states > 200, "{states} states");
}

#[test]
fn without_hole_punching_dead_bytes_count_until_their_log_segment_goes() {
    let rig = Rig::new();
    rig.sim.set_punch_supported(false);
    let (cache, _) = rig.open(cfg(2 * PATH + 8192));
    let (a, b, c) = (path(1, 4), path(2, 4), path(3, 4));
    spill(&cache, &a, &[32]);
    spill(&cache, &b, &[32]);
    assert_eq!(cache.stats().segments, 1);
    // Evicting `a` frees nothing on this filesystem, so `b` goes too; then their log segment is
    // empty and unlinking it does what punching could not.
    assert_eq!(spill(&cache, &c, &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.dead_bytes, s.live_bytes, s.segments), (2, 0, PATH, 1));
    assert_eq!(rig.log_bytes(), PATH);
    assert_eq!(restored(&cache, &c), Some(32));
    // An aborted transaction's bytes are dead until then as well.
    let mut txn = cache.begin(cache.root()).unwrap();
    let mut chunk = cache.chunk().unwrap();
    let r = &raw_path(&cache, &a, 1, false)[0];
    fill_node(&cache.layout(), r.kind, &r.key, &r.tokens, chunk.push(r.kind, r.key, r.parent, r.position).unwrap());
    txn.submit(chunk);
    drop(txn);
    assert!(cache.flush(WAIT));
    assert_eq!(cache.stats().dead_bytes, STRIP);
    drop(cache);
    // A reopen truncates what follows the last live record.
    let (cache, report) = rig.open(cfg(2 * PATH + 8192));
    assert_eq!((report.reclaimed_bytes, cache.stats().dead_bytes), (STRIP, 0));
    assert_eq!(rig.log_bytes(), PATH);
}

#[test]
fn a_manifest_that_is_mostly_history_is_rewritten() {
    let rig = Rig::new();
    // Appended frames each start a block: the manifest has four of them before it is rewritten.
    let mut config = cfg(PATH + 4 * BLOCK);
    config.manifest_slack_bytes = 2 * BLOCK;
    let (cache, _) = rig.open(config.clone());
    let (a, b) = (path(1, 4), path(2, 4));
    spill(&cache, &a, &[32]);
    assert_eq!(cache.stats().manifest_rewrites, 0);
    // Spilling `b` evicts `a`: five puts, five deletions and five puts for five live records.
    spill(&cache, &b, &[32]);
    let s = cache.stats();
    assert_eq!((s.manifest_rewrites, s.manifest_generation, s.evicted_checkpoints), (1, 2, 1));
    assert_eq!(s.manifest_bytes, 128 + 32 + 5 * 120 + 8, "a header and one frame of five puts");
    let names: Vec<String> = rig.sim.list(&rig.dir()).unwrap().into_iter().map(|e| e.name).filter(|n| n.starts_with("MANIFEST")).collect();
    assert_eq!(names, vec![manifest_file_name(2)]);
    drop(cache);
    let (cache, report) = rig.open(config);
    assert_eq!((report.replayed_generation, report.generation, report.checkpoints), (Some(2), 3, 1));
    assert_eq!(restored(&cache, &b), Some(32));
    assert_eq!(restored(&cache, &a), None);
}

/// A deletion has to be recorded before it gives anything back. The manifest holds storage for that.
#[test]
fn a_filesystem_with_nothing_left_does_not_stop_the_writing() {
    let mut config = cfg(4 << 20);
    config.manifest_slack_bytes = 16 * BLOCK;
    config.deletions_per_frame = 2;
    let run = |punch: bool| {
        let rig = Rig::new();
        rig.sim.set_punch_supported(punch);
        let (cache, _) = rig.open(config.clone());
        for seed in 0..40 {
            spill(&cache, &path(seed, 4), &[32]);
        }
        rig.sim.fill();
        // Each one takes the room of older ones, and the manifest more frames than it held storage for at first.
        let new = (100..130).filter(|&seed| {
            spill(&cache, &path(seed, 4), &[32]);
            restored(&cache, &path(seed, 4)) == Some(32)
        });
        let new = new.count();
        audit(&cache).unwrap();
        let s = cache.stats();
        (new, s.write_errors, s.writes_disabled, [0, 39].map(|seed| restored(&cache, &path(seed, 4))))
    };
    assert_eq!(run(true), (30, 0, false, [None, Some(32)]));
    // A filesystem that holds nothing for a file cannot take the first deletion. What is there can be read.
    assert_eq!(run(false), (0, 1, true, [None, Some(32)]));
}

#[test]
fn what_finds_no_room_is_refused_until_there_is_some() {
    let rig = Rig::new();
    let mut config = cfg(1 << 20);
    config.min_free_bytes = 100_000;
    let (cache, _) = rig.open(config);
    rig.sim.fill();
    spill(&cache, &path(1, 4), &[32]);
    let s = cache.stats();
    assert_eq!((s.txns_refused, s.txns_committed, s.write_errors, s.writes_disabled), (1, 0, 0, false));
    rig.sim.set_capacity(u64::MAX);
    spill(&cache, &path(1, 4), &[32]);
    assert_eq!(restored(&cache, &path(1, 4)), Some(32));
}

/// What a process can leave to one that starts on a full filesystem.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Left {
    Whole,
    /// It ended in the middle of a frame.
    Torn,
    /// A log segment is gone, with the restore point of `path(1, 4)`.
    Holed,
}

/// Restore points, each in a log segment of its own, on a filesystem that somebody else has filled since.
fn left_full(left: Left) -> (Rig, SsdCacheConfig) {
    let rig = Rig::new();
    let mut config = cfg(1 << 20);
    config.manifest_slack_bytes = 16 * BLOCK;
    config.segment_bytes = 32 << 10;
    let (cache, _) = rig.open(config.clone());
    spill(&cache, &path(1, 4), &[32]);
    let segment = cache.entries()[0].loc;
    for seed in 2..8 {
        spill(&cache, &path(seed, 4), &[32]);
    }
    assert_eq!(cache.stats().segments, 7);
    drop(cache);
    match left {
        Left::Whole => {}
        Left::Torn => {
            let file = rig.sim.open(&rig.dir().join(manifest_file_name(1)), OpenOpts::WRITE).unwrap();
            file.write_at(crate::format::align_up(file.size().unwrap(), BLOCK), &[7; 100]).unwrap();
        }
        Left::Holed => {
            rig.sim.remove_file(&rig.segment_path(&segment)).unwrap();
            rig.sim.sync_dir(&rig.dir()).unwrap();
        }
    }
    rig.sim.fill();
    (rig, config)
}

/// An open writes a manifest of its own, and goes on with the last one where there is no room for it.
#[test]
fn an_open_on_a_full_filesystem_goes_on_with_the_manifest_that_is_there() {
    for left in [Left::Whole, Left::Torn, Left::Holed] {
        let (rig, config) = left_full(left);
        let first = (left != Left::Holed).then_some(32);
        let manifests = || -> Vec<String> { rig.sim.list(&rig.dir()).unwrap().into_iter().map(|e| e.name).filter(|n| n.starts_with("MANIFEST")).collect() };
        for torn in [left == Left::Torn, false] {
            let (cache, report) = rig.open(config.clone());
            assert_eq!((report.replayed_generation, report.generation, report.torn_tail), (Some(1), 1, torn), "{left:?}");
            assert_eq!((restored(&cache, &path(1, 4)), restored(&cache, &path(2, 4))), (first, Some(32)), "{left:?}");
            assert_eq!(manifests(), vec![manifest_file_name(1)], "{left:?}");
            audit(&cache).unwrap();
        }
        // It is a manifest like any other: the next restore point takes the room of an older one.
        let (cache, _) = rig.open(config.clone());
        spill(&cache, &path(8, 4), &[32]);
        assert!(!cache.stats().writes_disabled);
        let there: Vec<Option<u64>> = (1..9).map(|seed| restored(&cache, &path(seed, 4))).collect();
        assert!(there[7].is_some() && there.contains(&None), "{left:?}: {there:?}");
        drop(cache);
        rig.sim.set_capacity(u64::MAX);
        let (cache, report) = rig.open(config);
        assert_eq!((report.replayed_generation, report.generation, report.dropped_records), (Some(1), 2, 0), "{left:?}");
        assert_eq!((1..9).map(|seed| restored(&cache, &path(seed, 4))).collect::<Vec<_>>(), there, "{left:?}");
        audit(&cache).unwrap();
    }
}

#[test]
fn no_crash_of_an_open_on_a_full_filesystem_loses_an_entry() {
    let mut states = 0;
    for left in [Left::Whole, Left::Torn, Left::Holed] {
        let (rig, config) = left_full(left);
        let image = rig.sim.image();
        let first = (left != Left::Holed).then_some(32);
        for op in 0.. {
            let rig = Rig { sim: SimFs::resume(&image), ..Rig::new() };
            rig.sim.fill();
            rig.sim.crash_at(op);
            drop(rig.try_open(config.clone()));
            let Some(cut) = rig.sim.crash_image() else { break };
            for (bytes, dirs) in cut.variants(8) {
                let rig = Rig { sim: cut.materialize(bytes, dirs), ..Rig::new() };
                let state = format!("{left:?}, cut before operation {op} ({:?}), {bytes:?}, {dirs:?}", cut.interrupted);
                let check = |cache: SsdPrefixCache| {
                    audit(&cache).unwrap_or_else(|e| panic!("{state}: {e}"));
                    assert_eq!((restored(&cache, &path(1, 4)), restored(&cache, &path(2, 4))), (first, Some(32)), "{state}");
                };
                rig.sim.fill();
                match rig.try_open(config.clone()) {
                    Ok((cache, _)) => check(cache),
                    // The power cut took the storage that was held, and what is lost has to be recorded.
                    Err(e) => assert!(left == Left::Holed && matches!(e, SsdCacheError::Full(_)), "{state}: {e}"),
                }
                rig.sim.set_capacity(u64::MAX);
                check(rig.open(config.clone()).0);
                states += 1;
            }
        }
    }
    assert!(states > 250, "{states} states");
}

/// What an open reads need not be on the drive: a process was killed before it flushed it, or the flush failed. On a
/// full filesystem the open goes on with it all the same, and what it adds is worth nothing without it.
#[test]
fn what_an_open_on_a_full_filesystem_goes_on_with_is_on_the_drive_first() {
    let (rig, config) = left_full(Left::Whole);
    let (image, seeds) = (rig.sim.image(), 1..10);
    let there = |cache: &SsdPrefixCache| seeds.clone().map(|seed| restored(cache, &path(seed, 4))).collect::<Vec<_>>();
    let goes_on_with = |image: &CrashImage, direct: bool, state: &str| {
        let rig = Rig { sim: SimFs::resume(image), ..Rig::new() };
        rig.sim.set_direct_supported(direct);
        rig.sim.fill();
        // It gives up older restore points at once, and more for the new one.
        let config = SsdCacheConfig { min_free_bytes: 64 << 10, ..config.clone() };
        let (cache, report) = rig.open(config.clone());
        for new in [false, true] {
            if new {
                spill(&cache, &path(9, 4), &[32]);
            }
            let left = there(&cache);
            let rig = Rig { sim: rig.sim.image().materialize(Unsynced::Dropped, DirOps::Undone), ..Rig::new() };
            let (cache, _) = rig.open(config.clone());
            assert_eq!((there(&cache), cache.stats().corrupt_records), (left, 0), "{state}, new: {new}");
        }
        let saved = there(&cache)[8].is_some();
        assert_eq!(there(&cache)[..7].contains(&None), saved, "{state}: it gives up nothing for nothing");
        rig.sim.set_capacity(u64::MAX);
        spill(&cache, &path(9, 4), &[32]);
        assert_eq!((there(&cache)[8], cache.stats().write_errors), (Some(32), 0), "{state}");
        (report.generation, saved)
    };
    let goes_on = |image: &CrashImage, state: String| {
        let outcome = goes_on_with(image, true, &state);
        assert_eq!(goes_on_with(image, false, &format!("{state}, no direct I/O")), outcome, "{state}");
        outcome
    };
    let mut outcomes = vec![];
    for op in 0.. {
        let rig = Rig { sim: SimFs::resume(&image), ..Rig::new() };
        rig.sim.crash_at(op);
        drop(rig.try_open(config.clone()));
        let Some(cut) = rig.sim.crash_image() else { break };
        outcomes.push(goes_on(&cut, format!("the open before was killed before operation {op} ({:?})", cut.interrupted)));
    }
    // Between the removal of the old manifest and the reservation for the new one there is a moment with neither, and
    // then nothing can be recorded. Everything else goes on.
    assert_eq!(outcomes.iter().filter(|o| !o.1).collect::<Vec<_>>(), [&(2, false)], "{outcomes:?}");
    assert!(outcomes.contains(&(1, true)) && outcomes.contains(&(2, true)), "{outcomes:?}");
    for nth in 0..2 {
        let rig = Rig { sim: SimFs::resume(&image), ..Rig::new() };
        let (cache, _) = rig.open(config.clone());
        rig.sim.inject(Fault { kind: OpKind::Sync, path_contains: "MANIFEST".into(), nth, error: std::io::ErrorKind::Other });
        for seed in [8, 9] {
            spill(&cache, &path(seed, 4), &[32]);
        }
        assert!(cache.stats().writes_disabled);
        drop(cache);
        assert_eq!(goes_on(&rig.sim.image(), format!("flush {nth} of the manifest failed")), (2, true));
    }
}

/// The last frame may be a restore point that somebody was told is saved. If the drive has it, an open on a full
/// filesystem does not write it again: a drive can lose the block that it is writing when the power goes.
#[test]
fn an_open_on_a_full_filesystem_leaves_alone_what_is_safe() {
    let rig = Rig::new();
    let config = SsdCacheConfig { manifest_slack_bytes: 1 << 20, ..cfg(1 << 20) };
    let (cache, _) = rig.open(config.clone());
    spill(&cache, &path(1, 4), &[32]);
    // Killed here: a stop would write one more, with the order of use.
    let image = rig.sim.image();
    drop(cache);
    let mut cuts = vec![];
    for op in 0.. {
        let rig = Rig { sim: SimFs::resume(&image), ..Rig::new() };
        rig.sim.fill();
        rig.sim.crash_at(op);
        let opened = rig.try_open(config.clone()).map(|(_, report)| report.generation);
        let Some(cut) = rig.sim.crash_image() else {
            assert_eq!(opened.unwrap(), 1, "it goes on with the manifest that is there");
            break;
        };
        for seed in 0..20 {
            let rig = Rig { sim: cut.materialize(Unsynced::Noise(seed), DirOps::Kept), ..Rig::new() };
            let (cache, _) = rig.open(config.clone());
            assert_eq!(restored(&cache, &path(1, 4)), Some(32), "a power cut before operation {op} of the open ({:?})", cut.interrupted);
        }
        cuts.extend(cut.interrupted);
    }
    let last = manifest_file_name(1);
    assert!(cuts.iter().any(|(kind, path)| *kind == OpKind::Sync && path.ends_with(&last)), "{cuts:?}");
}

/// The manifest of a server from before it held storage, on a filesystem that is full: a deletion cannot be recorded.
#[test]
fn without_storage_for_the_record_nothing_is_given_up_and_nothing_fails() {
    let rig = Rig::new();
    let mut config = cfg(1 << 20);
    let (cache, _) = rig.open(config.clone());
    for seed in 1..4 {
        spill(&cache, &path(seed, 4), &[32]);
    }
    drop(cache);
    rig.sim.fill();
    config.manifest_slack_bytes = 16 * BLOCK;
    let (cache, _) = rig.open(config.clone());
    spill(&cache, &path(4, 4), &[32]);
    assert_eq!([1, 2, 3, 4].map(|seed| restored(&cache, &path(seed, 4))), [Some(32), Some(32), Some(32), None]);
    let s = cache.stats();
    assert_eq!((s.txns_refused, s.evicted_checkpoints, s.write_errors, s.writes_disabled), (1, 0, 0, false));
    // Nor does the end try to save the order of use.
    let writes = || rig.sim.trace().iter().filter(|(kind, _)| *kind == OpKind::Write).count();
    let before = writes();
    drop(cache);
    assert_eq!(writes(), before);

    let (cache, _) = rig.open(config);
    rig.sim.set_capacity(u64::MAX);
    spill(&cache, &path(4, 4), &[32]);
    assert_eq!([1, 2, 3, 4].map(|seed| restored(&cache, &path(seed, 4))), [Some(32); 4]);
}

/// A new directory needs a few blocks. With fewer it says so, and with room again nothing is in its way.
#[test]
fn an_open_that_finds_no_room_at_all_says_that_the_filesystem_is_full() {
    let mut opened = 0;
    for blocks in 0..6 {
        let rig = Rig::new();
        rig.sim.set_capacity(blocks * BLOCK);
        match rig.try_open(cfg(1 << 20)) {
            Ok(_) => opened += 1,
            Err(e) => assert!(matches!(e, SsdCacheError::Full(_)) && opened == 0, "with {blocks} blocks: {e}"),
        }
        rig.sim.set_capacity(u64::MAX);
        let (cache, _) = rig.open(cfg(1 << 20));
        spill(&cache, &path(1, 4), &[32]);
        assert_eq!(restored(&cache, &path(1, 4)), Some(32));
    }
    assert!((1..6).contains(&opened), "{opened} of 6 opened");
}

/// Until there is room for a new manifest the old one gets longer, and has the LRU order that the new one would have had.
#[test]
fn a_rewrite_of_the_manifest_that_finds_no_room_is_put_off() {
    let rig = Rig::new();
    let mut config = cfg(1 << 20);
    config.manifest_slack_bytes = 1 << 20;
    let (cache, _) = rig.open(config);
    for seed in 1..=12 {
        spill(&cache, &path(seed, 4), &[32]);
    }
    drop(cache);
    rig.sim.fill();
    let attempts = || rig.sim.trace().iter().filter(|(kind, file)| *kind == OpKind::Create && file.ends_with(TMP_SUFFIX)).count();
    // Without slack, twelve frames are too long.
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!(report.generation, 1);
    let before = attempts();
    assert_eq!(restored(&cache, &path(1, 4)), Some(32));
    for _ in 0..3 {
        assert!(cache.flush(WAIT));
        assert_eq!(attempts(), before + 1, "once, until it has grown");
    }
    let s = cache.stats();
    assert_eq!((s.manifest_rewrites, s.write_errors, s.writes_disabled), (0, 0, false));
    drop(cache);
    let (cache, _) = rig.open(cfg(1 << 20));
    let last_used = cache.entries().into_iter().filter(|e| e.kind == Kind::Checkpoint).max_by_key(|e| e.tick).unwrap();
    assert_eq!(last_used.key, key_of(cache.root(), &path(1, 4)[..32], STRIDE as usize));
    assert!(cache.flush(WAIT));
    rig.sim.set_capacity(u64::MAX);
    spill(&cache, &path(13, 4), &[32]);
    let s = cache.stats();
    assert_eq!((s.manifest_rewrites, s.manifest_generation, s.live_checkpoints), (1, 2, 13));
    // The next one comes when the new one is long, not when it is as long as the old one was.
    for seed in 14..=18 {
        spill(&cache, &path(seed, 4), &[32]);
    }
    assert_eq!(cache.stats().manifest_rewrites, 2);
}

#[test]
fn a_stale_namespace_is_emptied_before_anything_live_is_evicted() {
    let rig = Rig::new();
    let old = Rig { sim: rig.sim.clone(), root: rig.root.clone(), ns: ns("an older build") };
    let (a, b, c) = (path(1, 4), path(2, 4), path(3, 4));
    let (cache, _) = old.open(cfg(1 << 20));
    spill(&cache, &a, &[32]);
    drop(cache);

    let budget = PATH + PATH / 2 + 8192;
    let (cache, report) = rig.open(cfg(budget));
    assert_eq!(report.foreign_bytes, PATH + 4096, "its log and its manifest");
    assert_eq!(restored(&cache, &a), None, "another namespace's entries are not this one's");
    spill(&cache, &b, &[32]);
    let s = cache.stats();
    assert_eq!((s.stale_namespaces_removed, s.evicted_checkpoints, s.foreign_bytes), (1, 0, 0));
    assert_eq!(restored(&cache, &b), Some(32));
    assert_eq!(old.log_bytes(), 0);
    // What is left of it is an empty directory with its lock file, which opens as an empty namespace.
    let (other, report) = old.open(cfg(1 << 20));
    assert_eq!((report.strips, report.replayed_generation), (0, None));
    spill(&other, &a, &[32]);
    assert_eq!(restored(&other, &a), Some(32));
    // While a process serves it, it is not stale: this namespace has to live within what is left.
    assert_eq!(spill(&cache, &c, &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.stale_namespaces_removed, s.evicted_checkpoints, s.txns_refused), (1, 1, 1), "evicting its own entry was not enough");
    assert_eq!(restored(&other, &a), Some(32));
    assert!(cache.entries().is_empty());
}

#[test]
fn a_namespace_that_could_not_be_counted_still_counts_against_the_budget() {
    let rig = Rig::new();
    let old = Rig { sim: rig.sim.clone(), root: rig.root.clone(), ns: ns("an older build") };
    let (cache, _) = old.open(cfg(1 << 20));
    spill(&cache, &path(1, 4), &[32]);
    drop(cache);
    let budget = PATH + PATH / 2 + 8192;
    // At the open, and at the count before an eviction: the other namespace cannot be listed.
    rig.sim.inject(Fault { kind: OpKind::List, path_contains: old.ns.dir_name(), nth: 0, error: std::io::ErrorKind::Other });
    let (cache, report) = rig.open(cfg(budget));
    assert_eq!(report.foreign_bytes, 0, "the open could not look");
    assert_eq!(cache.stats().foreign_bytes, PATH + 4096, "the writer looked again");
    rig.sim.inject(Fault { kind: OpKind::List, path_contains: old.ns.dir_name(), nth: 0, error: std::io::ErrorKind::Other });
    assert_eq!(spill(&cache, &path(2, 4), &[32]), 1);
    let s = cache.stats();
    assert_eq!((s.stale_namespaces_removed, s.foreign_bytes, s.txns_committed), (1, 0, 1));
    assert!(rig.log_bytes() + old.log_bytes() <= budget, "{} B and {} B", rig.log_bytes(), old.log_bytes());
}

#[test]
fn only_a_directory_that_is_ours_or_empty_is_used() {
    let rig = Rig::new();
    // A directory with someone else's files and no marker is refused, and nothing in it is touched.
    rig.sim.create_dir_all(&rig.root).unwrap();
    let stranger = rig.root.join("thesis.tex");
    rig.sim.open(&stranger, crate::vfs::OpenOpts::CREATE).unwrap().write_at(0, b"years of work").unwrap();
    let err = rig.try_open(cfg(1 << 20)).err().unwrap();
    assert!(matches!(err, SsdCacheError::NotACacheDir(_)), "{err}");
    assert_eq!(rig.sim.list(&rig.root).unwrap().len(), 1);
    // Nor is a file that only bears the name of the directory every fresh ext filesystem has.
    rig.sim.rename(&stranger, &rig.root.join("lost+found")).unwrap();
    assert!(matches!(rig.try_open(cfg(1 << 20)), Err(SsdCacheError::NotACacheDir(_))));
    rig.sim.rename(&rig.root.join("lost+found"), &stranger).unwrap();
    // With the marker (a directory this code created, to which someone added a file) it opens.
    rig.sim.open(&rig.root.join(MARKER_FILE), crate::vfs::OpenOpts::CREATE).unwrap();
    let (cache, _) = rig.open(cfg(1 << 20));
    // One process per namespace.
    let err = rig.try_open(cfg(1 << 20)).err().unwrap();
    assert!(matches!(err, SsdCacheError::Locked(_)), "{err}");
    drop(cache);
    assert!(rig.try_open(cfg(1 << 20)).is_ok());
    assert_eq!(rig.sim.read_file(&stranger).unwrap(), b"years of work");
    // A budget that cannot hold one restore point is a configuration error, not a silent no-op.
    let err = rig.try_open(cfg(STRIP + CKPT - 1)).err().unwrap();
    assert!(matches!(err, SsdCacheError::Config(_)), "{err}");
}

#[test]
fn the_root_of_a_fresh_ext4_volume_is_an_empty_directory() {
    let rig = Rig::new();
    let reserved = rig.root.join("lost+found");
    rig.sim.create_dir_all(&reserved).unwrap();
    let (cache, _) = rig.open(cfg(1 << 20));
    assert_eq!(spill(&cache, &path(1, 4), &[32]), 1);
    drop(cache);
    let (cache, report) = rig.open(cfg(1 << 20));
    assert_eq!((report.checkpoints, restored(&cache, &path(1, 4))), (1, Some(32)));
    assert!(rig.sim.list(&rig.root).unwrap().iter().any(|e| e.name == "lost+found" && e.is_dir));
}

#[test]
fn a_lowered_budget_is_enforced_at_open_and_the_lru_order_survives_the_restart() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(1 << 20));
    let (a, b, c) = (path(1, 4), path(2, 4), path(3, 4));
    for p in [&a, &b, &c] {
        spill(&cache, p, &[32]);
    }
    // `a` is used last; nothing is written afterwards, so only the shutdown records it.
    assert_eq!(restored(&cache, &a), Some(32));
    drop(cache);
    let (cache, report) = rig.open(cfg(2 * PATH + 8192));
    assert_eq!((report.strips, report.checkpoints, report.live_bytes), (8, 2, 2 * PATH));
    assert_eq!(cache.stats().evicted_checkpoints, 1);
    assert_eq!((restored(&cache, &a), restored(&cache, &b), restored(&cache, &c)), (Some(32), None, Some(32)));
    assert_eq!(rig.log_bytes(), 2 * PATH);
    audit(&cache).unwrap();
}

#[test]
fn a_long_path_spans_chunks_and_log_segments_and_restores_in_several_reads() {
    let rig = Rig::new();
    let (cache, _) = rig.open(cfg(4 << 20));
    let tokens = path(9, 100);
    assert_eq!(spill(&cache, &tokens, &[80, 400, 800]), 3);
    let s = cache.stats();
    assert_eq!((s.live_strips, s.live_checkpoints), (100, 3));
    assert!(s.segments >= 6, "{} log segments of 64 KiB for 424 KiB", s.segments);
    let (position, got) = restore(&cache, &tokens, 0, 802, STRIDE).unwrap().unwrap();
    assert_eq!(position, 800);
    exact(&cache, &tokens, 0, 800, &got).unwrap();
    let (position, got) = restore(&cache, &tokens, 400, 802, STRIDE).unwrap().unwrap();
    exact(&cache, &tokens, 400, position, &got).unwrap();
    assert_eq!(audit(&cache).unwrap(), 103);
    drop(cache);
    let (cache, report) = rig.open(cfg(4 << 20));
    assert_eq!((report.strips, report.checkpoints), (100, 3));
    assert_eq!(restored(&cache, &tokens), Some(800));
}

#[test]
fn readers_and_the_writer_never_see_each_others_half_done_work() {
    let rig = Rig::new();
    // Room for four paths: the writer evicts constantly while the reader restores.
    let (cache, _) = rig.open(cfg(4 * PATH + 8192));
    let prompts: Vec<Vec<u32>> = (0..12).map(|i| path(100 + i, 4)).collect();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let (mut hits, mut misses) = (0u32, 0u32);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for round in 0..40 {
                for p in prompts.iter().skip(round % 3).step_by(2) {
                    spill(&cache, p, &[32]);
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
        while !stop.load(Ordering::Relaxed) {
            for p in &prompts {
                match restore(&cache, p, 0, 34, STRIDE) {
                    // A restore that started is pinned: it must finish and be exact.
                    Some(r) => {
                        let (position, got) = r.expect("a pinned restore point was evicted or damaged under its reader");
                        exact(&cache, p, 0, position, &got).unwrap();
                        hits += 1;
                    }
                    None => misses += 1,
                }
            }
        }
    });
    assert!(cache.flush(WAIT));
    assert!(hits > 0 && misses > 0, "{hits} hits, {misses} misses");
    let s = cache.stats();
    assert_eq!((s.corrupt_records, s.restore_failures, s.write_errors), (0, 0, 0));
    assert!(s.evicted_checkpoints > 0 && s.live_bytes <= 4 * PATH);
    assert_eq!(rig.log_bytes(), s.live_bytes);
    audit(&cache).unwrap();
}

#[cfg(unix)]
#[test]
fn on_a_real_filesystem_with_direct_io() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("ssd");
    // Two layers of 96 + 32 B on a grid of 16: a KV strip of 4,096 B (8,192 B stored with ids and
    // header); a GDP state of 100,000 B (102,400 B stored).
    let ns = NamespaceBuilder::new([9; 16], 1, 1).geometry(2, 96, 32, 100_000, 16).build().unwrap();
    let (strip, ckpt) = (8192u64, 102_400u64);
    let path_bytes = 8 * strip + ckpt;
    let config = SsdCacheConfig {
        budget_bytes: 3 * path_bytes + 65_536,
        min_free_bytes: 1 << 30,
        segment_bytes: 256 << 10,
        chunk_bytes: 128 << 10,
        chunks: 2,
        ..SsdCacheConfig::default()
    };
    let on_disk = |name: &str| -> u64 {
        use crate::vfs::Vfs;
        crate::os::OsVfs.list(&dir.join(ns.dir_name())).unwrap().iter().filter(|e| e.name.starts_with(name)).map(|e| e.allocated).sum()
    };
    let prompts: Vec<Vec<u32>> = (0..5).map(|i| prompt(i, 8 * 16 + 5)).collect();
    let (cache, report) = SsdPrefixCache::open(&dir, &ns, config.clone()).unwrap();
    assert!(dir.join(MARKER_FILE).exists());
    for p in &prompts[..3] {
        assert_eq!(spill(&cache, p, &[128]), 1);
    }
    assert_eq!(on_disk("seg-"), 3 * path_bytes);
    for p in &prompts[..3] {
        let (position, got) = restore(&cache, p, 0, 132, 16).unwrap().unwrap();
        exact(&cache, p, 0, position, &got).unwrap();
    }
    // Two more paths evict the two oldest, and their blocks really go back to the filesystem.
    spill(&cache, &prompts[3], &[128]);
    spill(&cache, &prompts[4], &[128]);
    let s = cache.stats();
    assert_eq!((s.evicted_checkpoints, s.live_bytes, s.write_errors), (2, 3 * path_bytes, 0));
    assert_eq!(on_disk("seg-"), 3 * path_bytes, "st_blocks after hole punching");
    drop(cache);
    let (cache, reopened) = SsdPrefixCache::open(&dir, &ns, config).unwrap();
    assert_eq!(reopened.direct_io, report.direct_io);
    assert_eq!((reopened.strips, reopened.checkpoints, reopened.dropped_records), (24, 3, 0));
    for (i, p) in prompts.iter().enumerate() {
        let got = restore(&cache, p, 0, 132, 16);
        assert_eq!(got.is_some(), i >= 2, "path {i}");
        if let Some(r) = got {
            let (position, got) = r.unwrap();
            exact(&cache, p, 0, position, &got).unwrap();
        }
    }
    assert_eq!(audit(&cache).unwrap(), 27);
    eprintln!("real filesystem: direct_io={} open={} µs", reopened.direct_io, reopened.open_micros);
}

//! Support for this crate's tests, its crash matrix and its bench: state bytes that are a function
//! of their prefix key, and a driver that spills and restores them the way the engine's pool does.
//!
//! Because the bytes of a record follow from its key alone, a test can tell whether anything the
//! store returns — after any crash, in any order — is exactly right, without remembering what it
//! wrote.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::key::{chain, key_of};
use crate::store::{Chunk, Entry, RestoreError, RestoreSink, SpillTxn, SsdPrefixCache};
use crate::{Key, Kind, Layout};

const STRIP_SALT: u64 = 0x5354_5249_5053;
const CHECKPOINT_SALT: u64 = 0x434b_5054;

/// A seeded generator (SplitMix64): the same seed gives the same random history on every machine.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `0..n`; 0 if `n` is 0.
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }

    /// True once in `n` times.
    pub fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    pub fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len() as u64) as usize]
    }
}

/// Replays the random histories `0..count` on up to four threads and panics with the first one that
/// fails. `SPARKPLUG_SSD_SEED=n` replays the history of that seed alone, and
/// `SPARKPLUG_SSD_HISTORIES=n` changes how many there are. Returns how many were replayed.
pub fn replay_histories(count: u64, replay: impl Fn(u64) -> Result<(), String> + Sync) -> u64 {
    let var = |name: &str| std::env::var(name).ok().map(|v| v.parse::<u64>().unwrap_or_else(|_| panic!("{name}={v} is not a number")));
    if let Some(seed) = var("SPARKPLUG_SSD_SEED") {
        replay(seed).unwrap_or_else(|e| panic!("{e}"));
        return 1;
    }
    let count = var("SPARKPLUG_SSD_HISTORIES").unwrap_or(count);
    let next = AtomicU64::new(0);
    let failures: Mutex<Vec<(u64, String)>> = Mutex::new(vec![]);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= count {
                    break;
                }
                if let Err(e) = replay(seed) {
                    failures.lock().unwrap().push((seed, e));
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    if let Some((_, first)) = failures.first() {
        panic!("{} of {count} histories failed; the first:\n{first}", failures.len());
    }
    count
}

/// Fills `out` with bytes that depend on `key` and `salt` and on nothing else.
pub fn fill(key: &Key, salt: u64, out: &mut [u8]) {
    let mut rng = Rng::new(u64::from_le_bytes(key.0[8..16].try_into().unwrap()) ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for chunk in out.chunks_mut(8) {
        chunk.copy_from_slice(&rng.next_u64().to_le_bytes()[..chunk.len()]);
    }
}

/// The state bytes of the KV strip that ends at the node `key`.
pub fn strip_state(layout: &Layout, key: &Key) -> Vec<u8> {
    let mut v = vec![0u8; layout.strip_bytes as usize];
    fill(key, STRIP_SALT, &mut v);
    v
}

/// The GDP state at the node `key`.
pub fn checkpoint_state(layout: &Layout, key: &Key) -> Vec<u8> {
    let mut v = vec![0u8; layout.checkpoint_bytes as usize];
    fill(key, CHECKPOINT_SALT, &mut v);
    v
}

/// Writes the payload of the record of `kind` at the node `key`: for a whole KV strip, the ids of its
/// `tokens` and then its state; for a GDP checkpoint, the GDP state.
pub fn fill_payload(kind: Kind, key: &Key, tokens: &[u32], payload: &mut [u8]) {
    match kind {
        Kind::Kv => fill_strip(key, tokens, tokens.len() * 4, payload),
        Kind::Checkpoint => fill(key, CHECKPOINT_SALT, payload),
    }
}

/// [`fill_payload`], also for the strip at the end of a prompt, which has fewer `tokens` than the
/// stride of `layout`.
pub fn fill_node(layout: &Layout, kind: Kind, key: &Key, tokens: &[u32], payload: &mut [u8]) {
    match kind {
        Kind::Kv => fill_strip(key, tokens, layout.token_bytes() as usize, payload),
        Kind::Checkpoint => fill_payload(kind, key, tokens, payload),
    }
}

fn fill_strip(key: &Key, tokens: &[u32], token_bytes: usize, payload: &mut [u8]) {
    let (ids, state) = payload.split_at_mut(token_bytes);
    for (b, t) in ids.chunks_exact_mut(4).zip(tokens) {
        b.copy_from_slice(&t.to_le_bytes());
    }
    fill(key, STRIP_SALT, state);
}

/// `len` token ids that depend on `seed` alone.
pub fn prompt(seed: u64, len: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; len * 4];
    let mut key = [0u8; 32];
    key[8..16].copy_from_slice(&seed.to_le_bytes());
    fill(&Key(key), 0x0054_4f4b, &mut bytes);
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) % 150_000).collect()
}

const PATIENCE: Duration = Duration::from_secs(60);

fn take_chunk(cache: &SsdPrefixCache) -> Option<Chunk> {
    let started = Instant::now();
    loop {
        if let Some(c) = cache.chunk() {
            return Some(c);
        }
        if !cache.writes_enabled() {
            return None;
        }
        assert!(started.elapsed() < PATIENCE, "the writer never returned a chunk");
        std::thread::sleep(Duration::from_micros(50));
    }
}

fn begin(cache: &SsdPrefixCache, parent: Key, bytes: u64) -> Option<SpillTxn> {
    let started = Instant::now();
    loop {
        if let Some(t) = cache.begin_sized(parent, bytes) {
            return Some(t);
        }
        if !cache.writes_enabled() {
            return None;
        }
        assert!(started.elapsed() < PATIENCE, "the writer's queue never drained");
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// Spills the path of `tokens` with a GDP checkpoint at each of `restore_points` (ascending
/// positions, on the grid or not): one transaction per restore point, carrying the KV strips the
/// index does not hold yet and the GDP checkpoint, exactly as the engine's pool plans it. Waits for
/// the writer and returns the number of transactions handed to it.
pub fn spill(cache: &SsdPrefixCache, tokens: &[u32], restore_points: &[u64]) -> usize {
    let layout = cache.layout();
    let stride = layout.stride as usize;
    let keys: Vec<Key> = chain(cache.root(), tokens, stride).collect();
    let above = |i: usize| if i == 0 { cache.root() } else { keys[i - 1] };
    let mut done = cache.present(&keys);
    let mut sent = 0;
    'points: for &p in restore_points {
        assert!((1..=tokens.len() as u64).contains(&p), "restore point {p} is not one of this prompt");
        // The whole strips before it, and the node itself, which is one more if it is an end.
        let n = p as usize / stride;
        let node = key_of(cache.root(), &tokens[..p as usize], stride);
        let end = (p as usize % stride != 0).then_some(node);
        if cache.has_checkpoint(&node) {
            continue;
        }
        let first = done.min(n);
        // If all of its strips are there, the transaction hangs the GDP checkpoint on the node itself.
        let Some(mut txn) = begin(cache, above(first), layout.path_bytes((first * stride) as u64, p)) else { break };
        let Some(mut chunk) = take_chunk(cache) else { break };
        for (i, key) in keys[..n].iter().chain(&end).enumerate().skip(first) {
            if !chunk.fits(Kind::Kv) {
                txn.submit(chunk);
                let Some(next) = take_chunk(cache) else { break 'points };
                chunk = next;
            }
            let (from, to) = (i * stride, ((i + 1) * stride).min(p as usize));
            let payload = chunk.push(Kind::Kv, *key, above(i), to as u64).expect("a fresh chunk holds any record");
            fill_node(&layout, Kind::Kv, key, &tokens[from..to], payload);
        }
        if !chunk.fits(Kind::Checkpoint) {
            txn.submit(chunk);
            let Some(next) = take_chunk(cache) else { break };
            chunk = next;
        }
        let parent = above(layout.strip_start(p) as usize / stride);
        fill_payload(Kind::Checkpoint, &node, &[], chunk.push(Kind::Checkpoint, node, parent, p).expect("a fresh chunk holds any record"));
        txn.submit(chunk);
        txn.commit();
        sent += 1;
        done = done.max(n);
    }
    cache.flush(PATIENCE);
    sent
}

/// What a restore delivered, in the order it was delivered.
#[derive(Default)]
pub struct Collected {
    pub strips: Vec<(u64, Vec<u8>)>,
    pub checkpoint: Option<(u64, Vec<u8>)>,
    /// A KV strip arrived after the GDP checkpoint: the store must never do that.
    pub strip_after_checkpoint: bool,
}

impl std::fmt::Debug for Collected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let positions: Vec<u64> = self.strips.iter().map(|(p, _)| *p).collect();
        write!(f, "Collected {{ strips at {positions:?}, checkpoint at {:?} }}", self.checkpoint.as_ref().map(|(p, _)| *p))
    }
}

impl RestoreSink for Collected {
    fn strip(&mut self, position: u64, state: &[u8]) -> Result<(), String> {
        self.strip_after_checkpoint |= self.checkpoint.is_some();
        self.strips.push((position, state.to_vec()));
        Ok(())
    }

    fn checkpoint(&mut self, position: u64, state: &[u8]) -> Result<(), String> {
        self.checkpoint = Some((position, state.to_vec()));
        Ok(())
    }
}

/// Looks up `tokens` and runs the restore. `None` is a miss; `Some(Ok((position, delivered)))` a
/// restore that got to `position`.
pub fn restore(cache: &SsdPrefixCache, tokens: &[u32], floor: u64, limit: u64, min_gain: u64) -> Option<Result<(u64, Collected), RestoreError>> {
    let found = cache.find(tokens, floor, limit, min_gain)?;
    let mut sink = Collected::default();
    Some(found.run(tokens, &mut sink).map(|position| (position, sink)))
}

/// Whether `got` is exactly the state of `tokens` from `floor` up to `position`: every KV strip that
/// reaches above `floor` once, ascending, the last of them up to `position`, then the GDP checkpoint
/// there, all byte for byte.
pub fn exact(cache: &SsdPrefixCache, tokens: &[u32], floor: u64, position: u64, got: &Collected) -> Result<(), String> {
    let stride = cache.layout().stride as u64;
    let want: Vec<u64> = (floor / stride + 1..=position.div_ceil(stride)).map(|i| (i * stride).min(position)).collect();
    let have: Vec<u64> = got.strips.iter().map(|(p, _)| *p).collect();
    if want != have {
        return Err(format!("KV strips delivered at {have:?}, expected {want:?}"));
    }
    exact_up_to(cache, tokens, floor, position, got)
}

/// As [`exact`], for a restore that lost a record on the way: the strips it had delivered by then may
/// reach further than `position`.
pub fn exact_up_to(cache: &SsdPrefixCache, tokens: &[u32], floor: u64, position: u64, got: &Collected) -> Result<(), String> {
    let layout = cache.layout();
    let key = |p: u64| key_of(cache.root(), &tokens[..p as usize], layout.stride as usize);
    if got.strip_after_checkpoint {
        return Err("a KV strip was delivered after the GDP checkpoint".into());
    }
    let mut reached = layout.strip_start(floor + 1);
    for (p, bytes) in &got.strips {
        if layout.strip_start(*p) != reached {
            return Err(format!("the KV strip at {p} was delivered when the slot had those up to {reached}"));
        }
        if *bytes != strip_state(&layout, &key(*p)) {
            return Err(format!("the KV strip at {p} is not the one that was spilled"));
        }
        reached = *p;
    }
    if reached.max(floor) < position {
        return Err(format!("the KV strips end at {reached}, before {position}"));
    }
    match &got.checkpoint {
        Some((p, bytes)) if *p == position && *bytes == checkpoint_state(&layout, &key(position)) => Ok(()),
        Some((p, _)) => Err(format!("the GDP checkpoint delivered for {p} is not the one spilled at {position}")),
        None => Err("no GDP checkpoint was delivered".into()),
    }
}

/// What a restore comes to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Where it ends; `None` if it delivers no restore point.
    pub position: Option<u64>,
    /// The records it needed and could not use, in the order it came to them.
    pub lost: Vec<Entry>,
}

/// What a restore of `tokens` has to come to if the records that `bad` tells of cannot be used: the rule of
/// ADR-008 ("Reading") written down a second time, from what `entries` an index holds and without a walk.
pub fn expected(cache: &SsdPrefixCache, entries: &[Entry], tokens: &[u32], (floor, limit, min_gain): (u64, u64, u64), bad: impl Fn(&Entry) -> bool) -> Outcome {
    let stride = cache.layout().stride as u64;
    // The records of this prompt, by position.
    let of_prompt = |kind: Kind| -> BTreeMap<u64, &Entry> {
        let prefix = |e: &&Entry| e.kind == kind && e.position <= limit && e.key == key_of(cache.root(), &tokens[..e.position as usize], stride as usize);
        entries.iter().filter(prefix).map(|e| (e.position, e)).collect()
    };
    let (strips, checkpoints) = (of_prompt(Kind::Kv), of_prompt(Kind::Checkpoint));
    let (mut have, mut before) = (floor, limit + 1);
    let mut lost: Vec<Entry> = vec![];
    // Four restore points are tried.
    while lost.len() < 4 {
        // Only the lookup itself may be after the very end of the prompt.
        let worth_it = |p: u64| p > floor && (p >= floor + min_gain || (p == limit && lost.is_empty()));
        let Some((&position, checkpoint)) = checkpoints.range(..before).rev().find(|(p, _)| worth_it(**p)) else { break };
        let from = have;
        let leads_there = |s: &&&Entry| s.position > from && (s.position == position || (s.position < position && s.position % stride == 0));
        let mut stopped = None;
        for record in strips.values().filter(leads_there).chain([checkpoint]) {
            if bad(record) {
                stopped = Some((*record).clone());
                break;
            }
            if record.kind == Kind::Kv {
                have = record.position;
            }
        }
        let Some(record) = stopped else { return Outcome { position: Some(position), lost } };
        before = record.position;
        lost.push(record);
    }
    Outcome { position: None, lost }
}

/// What `entries` are left without the records `lost`: with a KV strip goes what hangs from it, and then
/// every strip that leads to no restore point.
pub fn without(root: Key, entries: &[Entry], lost: &[Entry]) -> Vec<Entry> {
    let left = |e: &&Entry| lost.iter().all(|l| l.seq != e.seq);
    let strips: HashMap<Key, &Entry> = entries.iter().filter(|e| e.kind == Kind::Kv).filter(left).map(|e| (e.key, e)).collect();
    let mut stay = HashSet::new();
    for end in entries.iter().filter(|e| e.kind == Kind::Checkpoint).filter(left) {
        let path: Vec<&Entry> = std::iter::successors(strips.get(&end.key), |strip| strips.get(&strip.parent)).copied().collect();
        if path.last().is_some_and(|first| first.parent == root) {
            stay.insert(end.seq);
            stay.extend(path.iter().map(|strip| strip.seq));
        }
    }
    entries.iter().filter(|e| stay.contains(&e.seq)).cloned().collect()
}

/// Checks every record the index holds: it must read back verified and be exactly the bytes its
/// key implies. Returns how many records there are.
pub fn audit(cache: &SsdPrefixCache) -> Result<usize, String> {
    audit_except(cache, |_| false)
}

/// As [`audit`], where the test damaged some records itself: those may fail their checks. No record
/// may ever pass them with other bytes.
pub fn audit_except(cache: &SsdPrefixCache, damaged: impl Fn(&Entry) -> bool) -> Result<usize, String> {
    cache.check()?;
    let layout = cache.layout();
    let entries = cache.entries();
    for e in &entries {
        let payload = match cache.read(e.kind, &e.key) {
            Ok(payload) => payload,
            Err(_) if damaged(e) => continue,
            Err(err) => return Err(format!("{} {:?} at {}: {err}", e.kind.name(), e.key, e.position)),
        };
        let want = match e.kind {
            Kind::Kv => strip_state(&layout, &e.key),
            Kind::Checkpoint => checkpoint_state(&layout, &e.key),
        };
        let state = if e.kind == Kind::Kv { &payload[layout.token_bytes() as usize..] } else { &payload[..] };
        if state != want.as_slice() {
            return Err(format!("{} {:?} at {} verified but holds other bytes", e.kind.name(), e.key, e.position));
        }
    }
    Ok(entries.len())
}

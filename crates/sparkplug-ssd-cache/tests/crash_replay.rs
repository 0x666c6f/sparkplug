//! Randomized crash-replay (ADR-008, "what a crash loses").
//!
//! The crash matrix (`crash_matrix.rs`, gate G-K2) crashes one fixed history at every file
//! operation. A fixed history only visits the states its author thought of. Here the history itself
//! is random: conversations that share documents, branch, take turns and repeat a prompt, with restore
//! points on the grid and where a prompt ended, under budgets small enough to evict all the time, with restores (some held open while the writer evicts around them),
//! abandoned transactions, bit rot, failing reads and writes, clean restarts under another
//! configuration, another build that serves its own namespace from the same directory in between,
//! somebody else who fills the filesystem and leaves room again (or uses up a quota, of which the filesystem says
//! nothing), or takes what the store gives back at any moment, and ends at random file operations, in the middle of
//! an opening too: power cuts, and processes that are killed and leave unflushed bytes for the next one to see and
//! a later power cut to take.
//!
//! At every quiet point:
//!
//! - the index holds exactly what was acknowledged and not deleted since;
//! - a lookup finds exactly what those entries imply, and a restore delivers the exact bytes;
//! - a restore that comes to a damaged record ends at the restore point before it, and what goes for it is
//!   that record, what hangs from it, and nothing else. A read that fails once costs nothing;
//! - every allocated byte of the log is accounted for, within the budget, and what was evicted was
//!   used less recently than everything that stayed;
//! - a power cut *now* that loses every unsynced byte and directory operation reopens to the same
//!   entries, but for those whose deletion found no storage to be recorded in;
//! - a full filesystem alone has not stopped the writing, if the manifest can hold storage there. A deletion waits
//!   for that storage, and for nothing else.
//!
//! A clean restart loses nothing and keeps the LRU order, unless the filesystem was full from one opening
//! to the next. After a power cut everything acknowledged is there. An open that fails because the drive
//! could not be read costs nothing. Opening is the one time the store deletes on the word of what it
//! reads, so some openings are ended at every one of their file operations, not at one.
//!
//! "Everything" is every record that leads to a restore point. KV strips whose GDP checkpoint was
//! dropped as corrupt lead nowhere; they stay only while a reader holds them.
//!
//! A history is a function of its seed, but for one race: a restore that finds damage wakes the
//! writer before it lets go of the path, so the damage is deleted in one step or in two, and what
//! comes after may differ. On a busy machine that was one history in 400.
//!
//! A failure prints the seed and what was done; `SPARKPLUG_SSD_SEED=n` runs that history alone,
//! `SPARKPLUG_SSD_HISTORIES=n` runs more of them.
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sparkplug_ssd_cache::format::{segment_file_name, RECORD_HEADER_BYTES};
use sparkplug_ssd_cache::key::{chain, key_of};
use sparkplug_ssd_cache::sim::{CrashImage, DirOps, Fault, OpKind, SimFs, Unsynced};
use sparkplug_ssd_cache::testing::{
    audit_except, exact, exact_up_to, expected, fill_payload, prompt, replay_histories, restore, spill, without, Collected, Outcome, Rng,
};
use sparkplug_ssd_cache::vfs::{OpenOpts, VFile, Vfs};
use sparkplug_ssd_cache::{
    Entry, IoMode, Key, Kind, Namespace, NamespaceBuilder, Observer, OpenReport, Restore, RestoreError, SsdCacheConfig, SsdCacheError, SsdPrefixCache,
};

/// The geometry of the crash matrix: a KV strip is one stored block, a GDP checkpoint two.
const STRIDE: u64 = 8;
const WAIT: Duration = Duration::from_secs(30);

/// Histories per run: about two seconds of work on four threads.
const HISTORIES: u64 = 400;

type Records = HashSet<(Kind, Key)>;
type Checked = Result<(), String>;

macro_rules! ensure {
    ($cond:expr, $($why:tt)+) => {
        if !$cond {
            return Err(format!($($why)+));
        }
    };
}

/// Adds a line to a history's log.
macro_rules! note {
    ($history:expr, $($what:tt)+) => {{
        let line = format!($($what)+);
        writeln!($history.log, "  {line}").unwrap();
    }};
}

#[derive(Default)]
struct Acks {
    /// What the store acknowledged and has not since begun to delete.
    there: Mutex<Records>,
    /// What it could not delete: the next open may find it.
    left: Mutex<Records>,
}

impl Observer for Acks {
    fn committed(&self, records: &[(Kind, Key)]) {
        self.there.lock().unwrap().extend(records.iter().copied());
    }

    fn deleting(&self, records: &[(Kind, Key)]) {
        let mut g = self.there.lock().unwrap();
        for r in records {
            g.remove(r);
        }
    }

    fn left(&self, records: &[(Kind, Key)]) {
        self.left.lock().unwrap().extend(records.iter().copied());
    }
}

impl Acks {
    fn with(records: Records) -> Arc<Acks> {
        Arc::new(Acks { there: Mutex::new(records), left: Mutex::default() })
    }

    fn get(&self) -> Records {
        self.there.lock().unwrap().clone()
    }

    fn left(&self) -> Records {
        self.left.lock().unwrap().clone()
    }

    /// The last run is over, and this is what it left. The next one has something to say about that already while it
    /// opens the store.
    fn take_left(&self) -> Records {
        std::mem::take(&mut *self.left.lock().unwrap())
    }
}

fn root() -> PathBuf {
    PathBuf::from("/ssd")
}

fn ns(tag: &str) -> Namespace {
    NamespaceBuilder::new([7; 16], 1, 1).geometry(1, 24, 8, 5000, STRIDE as u32).label("build", tag).build().unwrap()
}

/// The namespace of another build, served from the same directory at other times.
fn other_build() -> Namespace {
    ns("another build")
}

fn config(rng: &mut Rng) -> SsdCacheConfig {
    SsdCacheConfig {
        // From two short conversations to more than a history writes.
        budget_bytes: *rng.pick(&[52 << 10, 64 << 10, 80 << 10, 112 << 10, 160 << 10, 1 << 20]),
        min_free_bytes: 0,
        segment_bytes: *rng.pick(&[16 << 10, 48 << 10, 64 << 10, 256 << 10]),
        chunk_bytes: *rng.pick(&[8 << 10, 16 << 10, 32 << 10]),
        chunks: 1 + rng.below(3) as usize,
        read_buffer_bytes: *rng.pick(&[8 << 10, 64 << 10]),
        hash_threads: 1,
        // Rewritten at once, after a few frames, or never: what is history in the manifest and what
        // is snapshot differs. It is also what the manifest has in hand for deletions, and a frame takes a block.
        manifest_slack_bytes: *rng.pick(&[0, 4096, 2 * 4096, 4 * 4096, 1 << 20]),
        deletions_per_frame: *rng.pick(&[2, 1 << 12]),
        io: *rng.pick(&[IoMode::Auto, IoMode::Auto, IoMode::Buffered]),
        observer: None,
        ..SsdCacheConfig::default()
    }
}

/// How often each thing the histories are for happened: a generator that stopped producing it
/// would pass every check.
#[derive(Default)]
struct Tally {
    steps: AtomicU64,
    restarts: AtomicU64,
    /// Runs that ended at a random file operation, of either kind.
    crashes: AtomicU64,
    crashes_while_opening: AtomicU64,
    /// Those that ended the process and left the power on.
    kills: AtomicU64,
    swept_openings: AtomicU64,
    evictions: AtomicU64,
    restores: AtomicU64,
    /// Those to where a prompt ended, off the grid.
    restored_ends: AtomicU64,
    held_restores: AtomicU64,
    /// Restores that lost a record and went on from an earlier restore point, and those that had none left.
    shortened_restores: AtomicU64,
    damaged_restores: AtomicU64,
    /// Restores of which a read failed, once.
    retried_restores: AtomicU64,
    other_builds: AtomicU64,
    failed_opens: AtomicU64,
    write_failures: AtomicU64,
    /// Times that somebody else filled the filesystem.
    fillings: AtomicU64,
    /// Restore points that were saved, and openings that went on with the old manifest, while it was full.
    saved_when_full: AtomicU64,
    opened_when_full: AtomicU64,
    /// Steps in a run that could not record a deletion.
    left: AtomicU64,
    /// Openings that did not find the little room they need.
    no_room: AtomicU64,
}

fn count(c: &AtomicU64) {
    count_if(c, true);
}

fn count_if(c: &AtomicU64, so: bool) {
    c.fetch_add(so as u64, Ordering::Relaxed);
}

/// A restore point found and not read yet: it pins its node.
struct Held {
    restore: Restore,
    tokens: Vec<u32>,
    path: Vec<Key>,
    /// The records it is going to read, and the files they are in. What is deleted meanwhile can be read as long as
    /// nobody punches it, also in a file that was unlinked.
    records: Vec<(Entry, Arc<dyn VFile>)>,
}

struct History<'a> {
    rng: Rng,
    cfg: SsdCacheConfig,
    /// Whether this drive can punch holes, and whether it can hold storage for a file.
    punch: bool,
    reserve: bool,
    /// Whether it is a quota that is used up when the filesystem is full.
    quota: bool,
    /// Whether the filesystem counts what it gets back only later: in the next step.
    late: bool,
    /// Whether somebody else who has filled the filesystem goes on taking what comes free.
    rival: bool,
    sim: SimFs,
    cache: Option<SsdPrefixCache>,
    acks: Arc<Acks>,
    documents: Vec<Vec<u32>>,
    talks: Vec<Vec<u32>>,
    /// The prompts of the last few turns.
    prompts: Vec<Vec<u32>>,
    /// The parent of every node any conversation of this history has.
    parents: HashMap<Key, Key>,
    held: Vec<Held>,
    /// Records the test flipped a bit of, or a sector of which has gone bad, by number: a later record of
    /// the same node is intact again.
    damaged: HashSet<u64>,
    /// Those of them with the bad sector.
    unreadable: HashSet<u64>,
    /// Damaged records that a restore has come to since the last open. They are entries until their deletion
    /// is recorded, and no lookup finds them.
    found: Vec<Entry>,
    /// What the runs before the last open could not delete: that open may have found it.
    back: Records,
    /// A transaction was abandoned without a word: its bytes are neither live nor dead.
    orphan_txn: bool,
    /// Somebody else has taken all the room there was.
    full: bool,
    /// The last open went on with the old manifest.
    resumed: bool,
    /// The manifest may hold no storage, and as long as there is none a deletion waits: the filesystem was full at
    /// the last open, or full since then with nothing coming back from a deletion.
    starved: bool,
    /// Something else than that may have stopped the writing since the last open, or this store cannot hold
    /// storage for its manifest.
    may_stop: bool,
    next_seed: u64,
    log: String,
    tally: &'a Tally,
}

/// The log segment a record is in.
fn segment_path(e: &Entry) -> PathBuf {
    root().join(ns("live").dir_name()).join(segment_file_name(e.loc.segment))
}

/// The entries of the store as records.
fn records(entries: &[Entry]) -> Records {
    entries.iter().map(|e| (e.kind, e.key)).collect()
}

/// The nodes with a GDP checkpoint, least recently used first.
fn lru(entries: &[Entry]) -> Vec<(u64, Key)> {
    let mut order: Vec<(u64, Key)> = entries.iter().filter(|e| e.kind == Kind::Checkpoint).map(|e| (e.tick, e.key)).collect();
    order.sort();
    order
}

/// The nodes that lead to the end of `tokens`: whole strips, and a shorter last one if it does not lie
/// on the grid.
fn path_to(root: Key, tokens: &[u32]) -> Vec<Key> {
    let mut path: Vec<Key> = chain(root, tokens, STRIDE as usize).collect();
    if tokens.len() as u64 % STRIDE != 0 {
        path.push(key_of(root, tokens, STRIDE as usize));
    }
    path
}

/// Whether a record is of the path of `tokens`, or of a prompt that ended on the way.
fn is_of(root: Key, e: &Entry, tokens: &[u32]) -> bool {
    tokens.get(..e.position as usize).is_some_and(|start| key_of(root, start, STRIDE as usize) == e.key)
}

impl<'a> History<'a> {
    fn new(seed: u64, tally: &'a Tally) -> History<'a> {
        let mut rng = Rng::new(seed);
        let cfg = config(&mut rng);
        let punch = !rng.one_in(6);
        let reserve = punch || rng.one_in(2);
        let (quota, late, rival) = (rng.one_in(3), rng.one_in(6), rng.one_in(2));
        // Documents end anywhere, not only on the grid.
        let documents = (0..3).map(|i| prompt(seed.wrapping_mul(1000) + i, 5 + rng.below(4 * STRIDE) as usize)).collect();
        let mut history = History {
            cfg,
            punch,
            reserve,
            quota,
            late,
            rival,
            sim: SimFs::new(),
            cache: None,
            acks: Arc::default(),
            documents,
            talks: vec![],
            prompts: vec![],
            parents: HashMap::new(),
            held: vec![],
            damaged: HashSet::new(),
            unreadable: HashSet::new(),
            found: vec![],
            back: Records::default(),
            orphan_txn: false,
            full: false,
            resumed: false,
            starved: false,
            may_stop: false,
            next_seed: seed.wrapping_mul(1000) + 100,
            log: String::new(),
            rng,
            tally,
        };
        history.sim = history.as_it_was(SimFs::new());
        history
    }

    fn cache(&self) -> SsdPrefixCache {
        self.cache.clone().expect("the store is open between steps")
    }

    /// Token ids no other call returns.
    fn fresh_tokens(&mut self, n: usize) -> Vec<u32> {
        self.next_seed += 1;
        prompt(self.next_seed, n)
    }

    fn mount(&self, image: &CrashImage, bytes: Unsynced, dirs: DirOps) -> SimFs {
        self.as_it_was(image.materialize(bytes, dirs))
    }

    /// The filesystem of `image` with only the process gone: everything it wrote is there to see,
    /// and the unflushed part of it is still not on the drive.
    fn resume(&self, image: &CrashImage) -> SimFs {
        self.as_it_was(SimFs::resume(image))
    }

    fn as_it_was(&self, sim: SimFs) -> SimFs {
        sim.set_punch_supported(self.punch);
        sim.set_reserve_supported(self.reserve);
        sim.set_quota(self.quota);
        sim
    }

    /// Somebody else takes all the room there is, and may go on doing so.
    fn fill(&mut self, sim: &SimFs) {
        sim.fill();
        if self.rival {
            sim.set_rival(self.rng.next_u64(), 1 + self.rng.below(6));
        }
    }

    /// One of the things a power cut can do to what was not flushed.
    fn some_loss(&mut self) -> (Unsynced, DirOps) {
        let seed = self.rng.next_u64();
        let bytes = *self.rng.pick(&[Unsynced::Kept, Unsynced::Dropped, Unsynced::Torn(seed), Unsynced::Noise(seed)]);
        (bytes, *self.rng.pick(&[DirOps::Kept, DirOps::Undone, DirOps::Prefix(seed)]))
    }

    /// The filesystem the next process finds after a run that ended at `image`.
    fn next_mount(&mut self, image: &CrashImage) -> SimFs {
        let sim = if self.rng.one_in(2) {
            note!(self, "the process was killed before {:?}", image.interrupted);
            count(&self.tally.kills);
            self.resume(image)
        } else {
            let (bytes, dirs) = self.some_loss();
            note!(self, "the power went before {:?}, with unsynced bytes {bytes:?} and directory operations {dirs:?}", image.interrupted);
            self.mount(image, bytes, dirs)
        };
        if self.full {
            self.fill(&sim);
        }
        sim
    }

    /// Whatever a power cut at `image` does, what `acks` holds is there afterwards.
    fn survives(&mut self, image: &CrashImage, acks: &Acks, states: usize) -> Checked {
        for _ in 0..states {
            let loss = self.some_loss();
            let sim = self.mount(image, loss.0, loss.1);
            let full = self.full && self.rng.one_in(2);
            if full {
                self.fill(&sim);
            }
            let acks = Acks::with(acks.get());
            let when = || format!("after a power cut before {:?} ({loss:?}, full: {full})", image.interrupted);
            let opened = match self.open_on(&sim, self.cfg.clone(), &acks) {
                Err(SsdCacheError::Full(_)) if full => {
                    sim.set_rival(0, 0);
                    sim.set_capacity(u64::MAX);
                    self.open_on(&sim, self.cfg.clone(), &acks)
                }
                opened => opened,
            };
            let (cache, _) = opened.map_err(|e| format!("{}, it does not open: {e}", when()))?;
            self.audit(&cache).map_err(|e| format!("{}: {e}", when()))?;
            self.is_there(&cache, &acks, &when())?;
        }
        Ok(())
    }

    /// Ends the opening that is due at every one of its file operations in turn.
    fn sweep_the_opening(&mut self) -> Checked {
        count(&self.tally.swept_openings);
        let left = self.sim.image();
        for op in 0.. {
            let sim = self.resume(&left);
            if self.full {
                sim.fill();
            }
            sim.crash_at(op);
            // What this opening evicts under a lower budget is no loss.
            let acks = Acks::with(self.acks.get());
            let opened = self.open_on(&sim, self.cfg.clone(), &acks);
            let Some(cut) = sim.crash_image() else { break };
            drop(opened);
            self.survives(&cut, &acks, 2).map_err(|e| format!("in the opening, {op} operations into it, {e}"))?;
        }
        Ok(())
    }

    fn open_on(&self, sim: &SimFs, cfg: SsdCacheConfig, acks: &Arc<Acks>) -> Result<(SsdPrefixCache, OpenReport), SsdCacheError> {
        let observer: Arc<dyn Observer> = acks.clone();
        SsdPrefixCache::open_on(Arc::new(sim.clone()), &root(), &ns("live"), SsdCacheConfig { observer: Some(observer), ..cfg })
    }

    /// The nodes that lead to the end of `tokens`, whose parents are known from now on.
    fn path_of(&mut self, tokens: &[u32]) -> Vec<Key> {
        let mut parent = ns("live").key();
        let keys = path_to(parent, tokens);
        for key in &keys {
            self.parents.insert(*key, parent);
            parent = *key;
        }
        keys
    }

    /// The records that lead to a GDP checkpoint among them.
    fn anchored(&self, records: &Records) -> Records {
        let mut out = Records::new();
        for &(_, node) in records.iter().filter(|r| r.0 == Kind::Checkpoint) {
            out.insert((Kind::Checkpoint, node));
            let mut at = Some(&node);
            while let Some(key) = at.filter(|k| out.insert((Kind::Kv, **k))) {
                at = self.parents.get(key).filter(|p| self.parents.contains_key(p));
            }
        }
        out.retain(|r| records.contains(r));
        out
    }

    fn audit(&self, cache: &SsdPrefixCache) -> Checked {
        audit_except(cache, |e| self.damaged.contains(&e.seq)).map(drop)
    }

    /// A process of another build runs on the same directory and leaves a conversation behind.
    fn another_build_runs(&mut self) {
        note!(self, "another build runs on the same directory");
        count(&self.tally.other_builds);
        let tokens = self.fresh_tokens(35);
        // Within its own budget, or it would empty this namespace to make room for its own.
        let roomy = SsdCacheConfig { budget_bytes: 1 << 30, ..self.cfg.clone() };
        // A crash that was scheduled earlier may hit it.
        if let Ok((other, _)) = SsdPrefixCache::open_on(Arc::new(self.sim.clone()), &root(), &other_build(), roomy) {
            spill(&other, &tokens, &[32]);
        }
    }

    // ---- what happens ---------------------------------------------------------------------------

    fn step(&mut self) -> Checked {
        count(&self.tally.steps);
        self.sim.set_late(self.late);
        if self.full && self.rng.one_in(2) {
            // What the store has given back is gone again.
            self.sim.fill();
        }
        self.starved |= self.full && (self.rival || !self.punch);
        match self.rng.below(100) {
            0..=38 => self.turn()?,
            39..=41 => self.fill_or_make_room(),
            42..=55 => self.look_up()?,
            56..=66 => self.hold(),
            67..=77 => self.let_go()?,
            78..=81 => self.abandon(),
            82..=85 => self.damage(None),
            86..=88 => self.break_the_drive(),
            89..=93 => self.restart()?,
            _ => {
                let after = self.rng.below(12);
                note!(self, "this run will end in {after} file operations");
                self.sim.crash_at(after);
            }
        }
        if self.sim.has_crashed() {
            return self.crash();
        }
        self.quiet_point()
    }

    /// The next turn of a conversation, or a new one: about a document, or branching off another.
    fn turn(&mut self) -> Checked {
        let talk = if self.talks.len() < 2 || self.rng.one_in(3) {
            let mut start = if self.talks.is_empty() || self.rng.one_in(2) {
                self.rng.pick(&self.documents).clone()
            } else {
                let from = self.rng.pick(&self.talks).clone();
                let cut = 1 + self.rng.below(from.len() as u64) as usize;
                from[..cut].to_vec()
            };
            if self.rng.one_in(8) {
                start.clear();
            }
            if self.talks.len() == 8 {
                self.talks.remove(0);
            }
            self.talks.push(start);
            self.talks.len() - 1
        } else {
            self.rng.below(self.talks.len() as u64) as usize
        };
        let more = 1 + self.rng.below(4 * STRIDE) as usize;
        let more = self.fresh_tokens(more);
        // Up to three restore points: before the last token of the prompt, and the last position on the
        // grid of the prompt and of the response.
        let prompt_end = self.talks[talk].len() as u64 + self.rng.below(more.len() as u64);
        self.talks[talk].extend(more);
        let tokens = self.talks[talk].clone();
        let on_grid = |p: u64| p - p % STRIDE;
        let mut points: Vec<u64> = [on_grid(prompt_end), prompt_end, on_grid(tokens.len() as u64)].into_iter().filter(|&p| p > 0).collect();
        points.sort_unstable();
        points.dedup();
        while points.len() > 1 && self.rng.one_in(2) {
            let i = self.rng.below(points.len() as u64) as usize;
            points.remove(i);
        }
        note!(self, "turn of conversation {talk}: {} tokens, restore points {points:?}", tokens.len());
        if self.prompts.len() == 8 {
            self.prompts.remove(0);
        }
        self.prompts.push(tokens[..=prompt_end as usize].to_vec());

        let mut path = self.path_of(&tokens);
        path.extend(self.path_of(&tokens[..prompt_end as usize]));
        let cache = self.cache();
        let before = cache.entries();
        let evicted_before = cache.stats().evicted_checkpoints;
        if spill(&cache, &tokens, &points) > 0 {
            // The next transaction makes the writer discard one whose owner vanished.
            self.orphan_txn = false;
        }
        if self.sim.has_crashed() {
            return Ok(());
        }
        if self.full {
            let have = records(&cache.entries());
            let old = records(&before);
            self.tally.saved_when_full.fetch_add(have.difference(&old).filter(|r| r.0 == Kind::Checkpoint).count() as u64, Ordering::Relaxed);
        }
        if cache.stats().evicted_checkpoints == evicted_before {
            return Ok(());
        }
        count(&self.tally.evictions);
        // Least recently used first: whatever went was older than whatever stayed. What this spill
        // looked at is younger than its old tick, and what is pinned is no candidate.
        let after: HashSet<Key> = lru(&cache.entries()).iter().map(|c| c.1).collect();
        let exempt: HashSet<Key> = path.into_iter().chain(self.held.iter().filter_map(|h| h.path.last().copied())).collect();
        let old = lru(&before);
        let candidates = || old.iter().filter(|c| !exempt.contains(&c.1));
        let youngest_gone = candidates().filter(|c| !after.contains(&c.1)).map(|c| c.0).max();
        let oldest_kept = candidates().filter(|c| after.contains(&c.1)).map(|c| c.0).min();
        if let (Some(gone), Some(kept)) = (youngest_gone, oldest_kept) {
            ensure!(gone < kept, "a restore point last used at {gone} was evicted before one last used at {kept}");
        }
        Ok(())
    }

    /// A prompt as a request would bring it: the prompt of an earlier turn again, or a conversation,
    /// cut, continued, or neither.
    fn some_prompt(&mut self) -> Option<Vec<u32>> {
        if self.talks.is_empty() {
            return None;
        }
        if self.rng.one_in(3) {
            return Some(self.rng.pick(&self.prompts).clone());
        }
        let mut tokens = self.rng.pick(&self.talks).clone();
        if self.rng.one_in(3) {
            tokens.truncate(1 + self.rng.below(tokens.len() as u64) as usize);
        }
        if self.rng.one_in(3) {
            let n = 1 + self.rng.below(2 * STRIDE) as usize;
            tokens.extend(self.fresh_tokens(n));
        }
        Some(tokens)
    }

    fn look_up(&mut self) -> Checked {
        let Some(tokens) = self.some_prompt() else { return Ok(()) };
        if self.rng.one_in(6) {
            self.damage(Some(&tokens));
        }
        let limit = tokens.len() as u64 - 1;
        let floor = if self.rng.one_in(3) { self.rng.below(limit + 1) } else { 0 };
        let min_gain = *self.rng.pick(&[1, STRIDE, 2 * STRIDE]);
        let cache = self.cache();
        let before = without(cache.root(), &cache.entries(), &self.found);
        let want = expected(&cache, &before, &tokens, (floor, limit, min_gain), |e| self.damaged.contains(&e.seq));
        note!(self, "a prompt of {} tokens with {floor} in RAM: {:?} on the SSD, after {} damaged records", tokens.len(), want.position, want.lost.len());
        // An error that passes costs nothing. (Next to a bad sector it may hit a neighbour that failed with it: a
        // record that fails twice in a row is given up.)
        let flaky = self.rng.one_in(10) && !before.iter().any(|e| self.unreadable.contains(&e.seq) && is_of(cache.root(), e, &tokens));
        if flaky {
            let nth = self.rng.below(3);
            self.sim.inject(Fault { kind: OpKind::Read, path_contains: "seg-".into(), nth, error: std::io::ErrorKind::Other });
        }
        let got = restore(&cache, &tokens, floor, limit, min_gain);
        if flaky && !self.sim.forget_faults(OpKind::Read) {
            note!(self, "a read of it failed, once");
            count(&self.tally.retried_restores);
        }
        match got {
            None => ensure!(want.position.is_none() && want.lost.is_empty(), "a lookup missed the restore point at {:?}", want.position),
            Some(got) => {
                if let Ok((position, _)) = &got {
                    count(&self.tally.restores);
                    self.tally.restored_ends.fetch_add((position % STRIDE != 0) as u64, Ordering::Relaxed);
                }
                self.came_to(&want, &tokens, floor, got)?;
            }
        }
        let lost = want.lost;
        self.it_goes_and_nothing_else(before, lost)
    }

    /// Whether a restore came to what it had to come to.
    fn came_to(&self, want: &Outcome, tokens: &[u32], floor: u64, got: Result<(u64, Collected), RestoreError>) -> Checked {
        let cache = self.cache();
        // The writer deletes what a restore finds damaged while that goes on, and this run may end there: every
        // read after that fails. What was delivered is right all the same.
        let ended = self.sim.has_crashed() && !want.lost.is_empty();
        match got {
            Ok((position, got)) => {
                ensure!(ended || want.position == Some(position), "a restore to {position}, expected {:?}", want.position);
                if want.lost.is_empty() {
                    exact(&cache, tokens, floor, position, &got)?;
                } else {
                    exact_up_to(&cache, tokens, floor, position, &got)?;
                    count(&self.tally.shortened_restores);
                }
            }
            Err(e) => {
                ensure!(ended || want.position.is_none(), "a restore failed that had {:?} left: {e}", want.position);
                let first = want.lost.first().ok_or_else(|| format!("a restore over intact records failed: {e}"))?;
                let place = format!("{} at position {}: ", first.kind.name(), first.position);
                ensure!(!matches!(e, RestoreError::Sink(_)) && e.to_string().contains(&place), "the first record lost was the {place}{e}");
                count(&self.tally.damaged_restores);
            }
        }
        Ok(())
    }

    /// The records `lost` were found to be damaged. They go, with what hangs from them, and of what was there
    /// `before` nothing else.
    fn it_goes_and_nothing_else(&mut self, before: Vec<Entry>, lost: Vec<Entry>) -> Checked {
        let cache = self.cache();
        ensure!(cache.flush(WAIT), "the writer does not answer");
        if self.sim.has_crashed() {
            return Ok(());
        }
        let entries = cache.entries();
        let there: HashSet<u64> = entries.iter().map(|e| e.seq).collect();
        let gone: Vec<Entry> = without(cache.root(), &before, &lost).into_iter().filter(|e| !there.contains(&e.seq)).collect();
        ensure!(gone.is_empty(), "with {} damaged records went {} that had nothing to do with them: {gone:?}", lost.len(), gone.len());
        self.found.extend(lost);
        // Where a deletion cannot be recorded for want of room, it waits.
        ensure!(self.starved || self.found.iter().all(|e| !there.contains(&e.seq)), "a damaged record is still there");
        self.found.retain(|e| there.contains(&e.seq));
        Ok(())
    }

    fn hold(&mut self) {
        if self.talks.is_empty() {
            return;
        }
        let tokens = self.rng.pick(&self.talks).clone();
        let cache = self.cache();
        if let Some(restore) = cache.find(&tokens, 0, tokens.len() as u64 - 1, 1) {
            note!(self, "holding the restore point at {}", restore.position());
            let path = path_to(cache.root(), &tokens[..restore.position() as usize]);
            let mut records = cache.entries();
            records.retain(|e| if e.kind == Kind::Kv { path.contains(&e.key) } else { path.last() == Some(&e.key) });
            let file = |e: &Entry| self.sim.open(&segment_path(e), OpenOpts::READ).expect("a live record's log segment exists");
            let records = records.into_iter().map(|e| (e.clone(), file(&e))).collect();
            self.held.push(Held { restore, tokens, path, records });
        }
    }

    /// A restore that was held for a while is read, or given up.
    fn let_go(&mut self) -> Checked {
        if self.held.is_empty() {
            return Ok(());
        }
        let i = self.rng.below(self.held.len() as u64) as usize;
        let Held { restore, tokens, records, .. } = self.held.swap_remove(i);
        let position = restore.position();
        if self.rng.one_in(3) {
            note!(self, "giving up the restore point at {position}");
            return Ok(());
        }
        note!(self, "reading the held restore point at {position}");
        let cache = self.cache();
        let before = without(cache.root(), &cache.entries(), &self.found);
        // It sets out for what it found then. Meanwhile a record of that may have been damaged, or another restore came
        // to a damaged one, and the writer deleted what hung from it and what led to nothing else.
        let known: Vec<Entry> = before.iter().chain(records.iter().map(|(e, _)| e)).cloned().collect();
        let punched = |e: &Entry| {
            let mut magic = [0; 8];
            records.iter().any(|(r, file)| r.seq == e.seq && (file.read_at(e.loc.offset, &mut magic).is_err() || magic == [0; 8]))
        };
        let want = expected(&cache, &known, &tokens, (0, position, 1), |e| self.damaged.contains(&e.seq) || punched(e));
        let mut sink = Collected::default();
        let got = restore.run(&tokens, &mut sink).map(|at| (at, sink));
        count(&self.tally.held_restores);
        self.came_to(&want, &tokens, 0, got)?;
        let there: HashSet<u64> = before.iter().map(|e| e.seq).collect();
        let lost = want.lost.into_iter().filter(|e| there.contains(&e.seq)).collect();
        self.it_goes_and_nothing_else(before, lost)
    }

    /// A transaction whose owner aborts it half-way, or vanishes.
    fn abandon(&mut self) {
        let tokens = self.fresh_tokens(STRIDE as usize);
        let cache = self.cache();
        let key = chain(cache.root(), &tokens, STRIDE as usize).next().unwrap();
        let (Some(mut txn), Some(mut chunk)) = (cache.begin(cache.root()), cache.chunk()) else { return };
        fill_payload(Kind::Kv, &key, &tokens, chunk.push(Kind::Kv, key, cache.root(), STRIDE).expect("a fresh chunk holds any record"));
        txn.submit(chunk);
        self.orphan_txn = self.rng.one_in(2);
        note!(self, "a transaction is {}", if self.orphan_txn { "forgotten" } else { "aborted" });
        if self.orphan_txn {
            std::mem::forget(txn);
        }
    }

    /// One bit of one record rots, or the drive cannot read one of its sectors any more: of any record, or of
    /// one that belongs to `prompt`.
    fn damage(&mut self, prompt: Option<&[u32]>) {
        let cache = self.cache();
        let entries = cache.entries();
        let of_prompt = |e: &Entry| prompt.is_none_or(|tokens| is_of(cache.root(), e, tokens));
        // One flip per record: a second one of the same bit would heal it. And not in the order of
        // a hash map: a history is a function of its seed.
        let mut entries: Vec<&Entry> = entries.iter().filter(|e| !self.damaged.contains(&e.seq) && of_prompt(e)).collect();
        entries.sort_by_key(|e| (e.key, e.kind));
        if entries.is_empty() {
            return;
        }
        let e = *self.rng.pick(&entries);
        let path = segment_path(e);
        if self.rng.one_in(3) {
            let at = e.loc.offset + self.rng.below(e.loc.stored_bytes);
            self.sim.spoil(&path, at..at + 1, std::io::ErrorKind::Other);
            note!(self, "a sector of the {} at {} goes bad", e.kind.name(), e.position);
            self.unreadable.insert(e.seq);
        } else {
            let covered = RECORD_HEADER_BYTES as u64 + cache.layout().payload_bytes(e.kind);
            let at = e.loc.offset + self.rng.below(covered);
            let mut bytes = self.sim.read_file(&path).expect("a live record's log segment exists");
            bytes[at as usize] ^= 1 << self.rng.below(8);
            self.sim.overwrite(&path, bytes);
            note!(self, "a bit of the {} at {} rots", e.kind.name(), e.position);
        }
        self.damaged.insert(e.seq);
    }

    /// Somebody else takes all the room there is, or gives it back.
    fn fill_or_make_room(&mut self) {
        self.full = !self.full;
        if self.full {
            note!(self, "somebody else fills the filesystem");
            count(&self.tally.fillings);
            self.fill(&self.sim.clone());
        } else {
            self.make_room();
        }
    }

    fn make_room(&mut self) {
        note!(self, "there is room");
        self.full = false;
        self.sim.set_rival(0, 0);
        self.sim.set_capacity(u64::MAX);
    }

    /// Some write or flush will fail.
    fn break_the_drive(&mut self) {
        let kind = *self.rng.pick(&[
            OpKind::Write,
            OpKind::Sync,
            OpKind::Create,
            OpKind::SyncDir,
            OpKind::Rename,
            OpKind::Punch,
            OpKind::Reserve,
            OpKind::SetLen,
            OpKind::Remove,
            OpKind::List,
        ]);
        let place = if kind == OpKind::List { "" } else { *self.rng.pick(&["", "seg-", "MANIFEST"]) };
        let nth = self.rng.below(5);
        let error = *self.rng.pick(&[std::io::ErrorKind::Other, std::io::ErrorKind::StorageFull]);
        note!(self, "the drive will fail a {kind:?} of {place:?} with {error:?}, after {nth} of them");
        self.may_stop = true;
        self.sim.inject(Fault { kind, path_contains: place.into(), nth, error });
    }

    fn restart(&mut self) -> Checked {
        self.held.clear();
        let cache = self.cache.take().unwrap();
        ensure!(cache.flush(WAIT), "the writer does not answer");
        let armed = self.sim.pending_faults();
        let had_failed = !cache.writes_enabled();
        let order = lru(&cache.entries());
        count(&self.tally.restarts);
        self.tally.write_failures.fetch_add(had_failed as u64, Ordering::Relaxed);
        // The shutdown itself writes (the LRU order of this run), and that can fail like any write.
        drop(cache);
        if self.sim.has_crashed() {
            return self.crash();
        }
        let fired = self.sim.clear_faults() < armed;
        let failed = had_failed || fired || (self.full && self.may_stop);
        // Then its manifest may hold no storage, not even for the order.
        let starved = self.full && self.starved;
        if self.rng.one_in(3) {
            self.cfg = config(&mut self.rng);
        }
        // On a full filesystem it would empty this namespace to make room for its own.
        if self.rng.one_in(4) && !self.full {
            self.another_build_runs();
        }
        note!(self, "restart with a budget of {} B", self.cfg.budget_bytes);
        let (cache, report, clean) = self.open()?;
        let after = lru(&cache.entries());
        if clean && !failed {
            ensure!(report.dropped_records == 0 || !self.back.is_empty(), "a clean restart dropped {} records", report.dropped_records);
            let mut have = records(&cache.entries());
            let want = self.acks.get();
            have.retain(|r| want.contains(r) || !self.back.contains(r));
            ensure!(have == want, "a clean restart lost {} records and invented {}", want.difference(&have).count(), have.difference(&want).count());
            // What a lower budget evicted at open was the old end of the order the last run left.
            let after = after.iter().map(|c| c.1).filter(|key| want.contains(&(Kind::Checkpoint, *key)));
            let (order, after): (Vec<Key>, Vec<Key>) = (order.iter().map(|c| c.1).collect(), after.collect());
            ensure!(starved || order.ends_with(&after), "the LRU order changed over a restart: {order:?}, then {after:?}");
        }
        self.settle_in(cache)
    }

    /// The run ends at a scheduled operation.
    fn crash(&mut self) -> Checked {
        self.held.clear();
        self.cache = None;
        count(&self.tally.crashes);
        let image = self.sim.crash_image().expect("the filesystem crashed");
        let acks = self.acks.clone();
        self.survives(&image, &acks, 3)?;
        // The history goes on from there.
        self.sim = self.next_mount(&image);
        let (cache, _, _) = self.open()?;
        self.settle_in(cache)
    }

    /// Opens the store, through failures to read the drive and crashes while opening. Returns
    /// whether neither happened.
    fn open(&mut self) -> Result<(SsdPrefixCache, OpenReport, bool), String> {
        self.orphan_txn = false;
        if self.rng.one_in(6) {
            self.sweep_the_opening()?;
        }
        let mut clean = true;
        if self.rng.one_in(4) {
            let (kind, place, nth) = if self.rng.one_in(3) {
                (OpKind::List, other_build().dir_name(), self.rng.below(2))
            } else {
                (*self.rng.pick(&OpKind::LOOKS), String::new(), self.rng.below(6))
            };
            note!(self, "the drive will fail a {kind:?} of {place:?} while opening, after {nth} of them");
            self.sim.inject(Fault { kind, path_contains: place, nth, error: std::io::ErrorKind::Other });
            clean = false;
        }
        if self.rng.one_in(8) {
            let kind = *self.rng.pick(&[OpKind::Create, OpKind::Write, OpKind::Sync, OpKind::Rename, OpKind::SyncDir]);
            let nth = self.rng.below(2);
            note!(self, "there will be no room for a {kind:?} while opening, after {nth} of them");
            self.sim.inject(Fault { kind, path_contains: String::new(), nth, error: std::io::ErrorKind::StorageFull });
            clean = false;
        }
        if self.rng.one_in(5) {
            let after = self.rng.below(10);
            note!(self, "the opening will end after {after} file operations");
            self.sim.crash_at(after);
            clean = false;
        }
        self.back.clear();
        loop {
            let armed = self.sim.pending_faults();
            self.back.extend(self.acks.take_left());
            let opened = self.open_on(&self.sim, self.cfg.clone(), &self.acks);
            if self.sim.has_crashed() {
                // Scheduled just now, or by an earlier step.
                clean = false;
                drop(opened);
                count(&self.tally.crashes_while_opening);
                let image = self.sim.crash_image().unwrap();
                self.sim = self.next_mount(&image);
                continue;
            }
            match opened {
                Ok((cache, report)) => {
                    let fired = self.sim.clear_faults() < armed;
                    self.resumed = report.replayed_generation == Some(report.generation);
                    if self.full && self.resumed {
                        count(&self.tally.opened_when_full);
                    }
                    self.starved = self.full;
                    self.found.clear();
                    self.may_stop = fired || !self.reserve || self.cfg.manifest_slack_bytes == 0;
                    return Ok((cache, report, clean));
                }
                Err(e @ SsdCacheError::Full(_)) if self.full => {
                    note!(self, "the open failed: {e}");
                    count(&self.tally.no_room);
                    clean = false;
                    self.make_room();
                }
                Err(e) => {
                    ensure!(!clean && matches!(e, SsdCacheError::Io(_) | SsdCacheError::Full(_)), "does not open: {e}");
                    ensure!(self.sim.clear_faults() < armed, "the open failed without a fault: {e}");
                    note!(self, "the open failed: {e}");
                    count(&self.tally.failed_opens);
                }
            }
        }
    }

    /// Checks what an open found against what had been acknowledged, and goes on from there.
    fn settle_in(&mut self, cache: SsdPrefixCache) -> Checked {
        self.audit(&cache)?;
        self.is_there(&cache, &self.acks, "after opening")?;
        // More than was acknowledged may be there: a commit the crash hid from its author, or a
        // deletion that never became durable.
        *self.acks.there.lock().unwrap() = records(&cache.entries());
        // New records get the numbers from this one on, also those of the last run that no manifest had come to name.
        let next = cache.mark();
        self.damaged.retain(|&seq| seq < next);
        self.unreadable.retain(|&seq| seq < next);
        self.cache = Some(cache);
        Ok(())
    }

    // ---- what must hold -------------------------------------------------------------------------

    fn is_there(&self, cache: &SsdPrefixCache, acks: &Acks, when: &str) -> Checked {
        let have = records(&cache.entries());
        let lost: Vec<(Kind, Key)> = self.anchored(&acks.get()).difference(&have).copied().collect();
        ensure!(lost.is_empty(), "{when}: {} acknowledged records are gone: {lost:?}", lost.len());
        Ok(())
    }

    fn quiet_point(&mut self) -> Checked {
        let cache = self.cache();
        ensure!(cache.flush(WAIT), "the writer does not answer");
        if self.sim.has_crashed() {
            return self.crash();
        }
        self.audit(&cache)?;
        ensure!(self.starved || cache.waiting_deletions() == 0, "{} deletions wait, and not for storage", cache.waiting_deletions());
        let entries = cache.entries();
        let (have, acked) = (records(&entries), self.acks.get());
        let stats = cache.stats();
        if cache.writes_enabled() {
            ensure!(have == acked, "{} entries, {} acknowledged", have.len(), acked.len());
        } else {
            // What a reader found corrupt is dropped from the index, but no deletion can be recorded.
            ensure!(have.is_subset(&acked), "an entry nobody acknowledged");
        }
        if stats.writes_disabled {
            ensure!(stats.write_errors > 0, "writing stopped without an error");
            ensure!(self.may_stop, "a full filesystem stopped the writing");
        }

        // Space: every allocated byte is live or known to be dead, and all of it within the budget.
        // Counted on a copy: a listing that is due to fail is meant for the store.
        let image = self.sim.image();
        let files = SimFs::resume(&image);
        let log_bytes = |ns: Namespace| -> u64 {
            let files = files.list(&root().join(ns.dir_name())).unwrap_or_default();
            files.iter().filter(|e| e.name.starts_with("seg-")).map(|e| e.allocated).sum()
        };
        let used = log_bytes(ns("live"));
        ensure!(entries.iter().map(|e| e.loc.stored_bytes).sum::<u64>() == stats.live_bytes, "live bytes drifted");
        if !self.orphan_txn {
            ensure!(used == stats.live_bytes + stats.dead_bytes, "{used} B allocated, {} live and {} dead", stats.live_bytes, stats.dead_bytes);
        }
        let all = used + log_bytes(other_build());
        // Where a drive does not take the deletions that a lower budget asks for, or not yet, what the last run
        // left stays, and nothing comes to it.
        ensure!(
            all <= self.cfg.budget_bytes || ((stats.writes_disabled || self.starved) && stats.txns_committed == 0),
            "{all} B allocated with a budget of {}",
            self.cfg.budget_bytes
        );

        // A power cut now, and everything not flushed is lost.
        if cache.writes_enabled() {
            let sim = self.mount(&image, Unsynced::Dropped, DirOps::Undone);
            let roomy = SsdCacheConfig { budget_bytes: 1 << 30, ..self.cfg.clone() };
            let (after, report) = self.open_on(&sim, roomy, &Arc::default()).map_err(|e| format!("a power cut now would leave what does not open: {e}"))?;
            let place =
                |entries: &[Entry]| -> HashMap<(Kind, Key), _> { entries.iter().map(|e| ((e.kind, e.key), (e.parent, e.position, e.loc, e.seq))).collect() };
            let (mut now, mut then) = (place(&entries), place(&after.entries()));
            let anchored = self.anchored(&have);
            now.retain(|r, _| anchored.contains(r));
            let left = self.acks.left();
            count_if(&self.tally.left, !left.is_empty());
            then.retain(|r, _| now.contains_key(r) || !left.contains(r));
            ensure!(
                now == then,
                "a power cut now would leave {} entries of {} ({} dropped, {} strips and {} checkpoints found)",
                then.len(),
                now.len(),
                report.dropped_records,
                report.strips,
                report.checkpoints
            );
            self.audit(&after).map_err(|e| format!("after a power cut now: {e}"))?;
        }
        Ok(())
    }

    /// The store still does its job: a new conversation is taken and comes back.
    fn still_works(&mut self) -> Checked {
        self.sim.clear_faults();
        self.sim.cancel_crash();
        self.late = false;
        self.sim.set_late(false);
        self.make_room();
        // An old manifest, or the deletions that a lower budget took, can use up all of these little budgets.
        let cache = loop {
            self.restart()?;
            self.sim.cancel_crash();
            let cache = self.cache();
            ensure!(cache.flush(WAIT), "the writer does not answer");
            if !self.resumed && cache.writes_enabled() && cache.stats().evicted_checkpoints == 0 {
                break cache;
            }
        };
        let tokens = self.fresh_tokens(2 * STRIDE as usize + 3);
        self.path_of(&tokens[..18]);
        ensure!(spill(&cache, &tokens, &[18]) == 1, "a new conversation was not taken");
        match restore(&cache, &tokens, 0, 18, STRIDE) {
            Some(Ok((18, got))) => exact(&cache, &tokens, 0, 18, &got)?,
            other => return Err(format!("a new conversation does not come back: {other:?}; {:?}", cache.stats())),
        }
        self.quiet_point()
    }

    fn run(&mut self) -> Checked {
        if self.rng.one_in(4) {
            self.another_build_runs();
        }
        let (cache, _, _) = self.open()?;
        self.settle_in(cache)?;
        for _ in 0..20 + self.rng.below(30) {
            self.step()?;
        }
        self.still_works()
    }
}

/// Runs the history of `seed`; on a failure returns what it did.
fn replay(seed: u64, tally: &Tally) -> Checked {
    let mut h = History::new(seed, tally);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| h.run())).unwrap_or_else(|_| Err("panicked (see above)".into()));
    outcome.map_err(|e| {
        let drive =
            format!("punches holes: {}, holds storage: {}, has a quota: {}, is late: {}, has a rival: {}", h.punch, h.reserve, h.quota, h.late, h.rival);
        format!("history {seed}: {e}\nthe drive {drive}; last configuration {:?}\n{}", h.cfg, h.log)
    })
}

#[test]
fn random_histories_lose_nothing_that_was_acknowledged() {
    let tally = Tally::default();
    let histories = replay_histories(HISTORIES, |seed| replay(seed, &tally));
    // Enough of everything these histories are for.
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let t = &tally;
    eprintln!(
        "{histories} histories, {} steps: {} restarts, {} crashes and {} while opening ({} of them kills), {} openings swept, {} opens failed by a read, \
         {} spills that evicted, {} restores ({} of them to where a prompt ended) and {} held ones, {} restores that damage shortened and {} that it left \
         nothing for, {} with a read that failed once, \
         {} runs of another build in between, {} runs that ended with writing stopped, {} times a full filesystem, on which {} restore points were saved, \
         {} openings went on with the old manifest and {} found no room, {} steps ended with a deletion that was not recorded",
        n(&t.steps),
        n(&t.restarts),
        n(&t.crashes),
        n(&t.crashes_while_opening),
        n(&t.kills),
        n(&t.swept_openings),
        n(&t.failed_opens),
        n(&t.evictions),
        n(&t.restores),
        n(&t.restored_ends),
        n(&t.held_restores),
        n(&t.shortened_restores),
        n(&t.damaged_restores),
        n(&t.retried_restores),
        n(&t.other_builds),
        n(&t.write_failures),
        n(&t.fillings),
        n(&t.saved_when_full),
        n(&t.opened_when_full),
        n(&t.no_room),
        n(&t.left)
    );
    if histories >= HISTORIES {
        for (what, c, least) in [
            ("restarts", &t.restarts, histories),
            ("crashes", &t.crashes, histories / 2),
            ("crashes while opening", &t.crashes_while_opening, histories / 4),
            ("kills", &t.kills, histories / 4),
            ("openings swept", &t.swept_openings, histories / 4),
            ("opens a read failed", &t.failed_opens, histories / 8),
            ("spills that evicted", &t.evictions, histories),
            ("restores", &t.restores, histories),
            ("restores to where a prompt ended", &t.restored_ends, histories / 4),
            ("held restores", &t.held_restores, histories / 4),
            ("restores that damage shortened", &t.shortened_restores, histories / 20),
            ("restores that damage left nothing for", &t.damaged_restores, histories / 20),
            ("restores with a read that failed once", &t.retried_restores, histories / 20),
            ("runs of another build", &t.other_builds, histories / 4),
            ("runs that ended with writing stopped", &t.write_failures, histories / 10),
            ("times a full filesystem", &t.fillings, histories / 4),
            ("restore points saved on a full filesystem", &t.saved_when_full, histories / 4),
            ("openings that went on with the old manifest", &t.opened_when_full, histories / 10),
            ("openings that found no room", &t.no_room, histories / 100),
            ("steps that ended with a deletion not recorded", &t.left, histories / 100),
        ] {
            assert!(n(c) >= least, "only {} {what} in {histories} histories", n(c));
        }
    }
}

//! Random damage (ADR-008, gate G-K7): a damaged record costs what hangs from it, and nothing else.
//!
//! Every case files conversations that branch off each other and end anywhere, so that most records lead to more
//! than one restore point. Then far more of them go bad than a drive should ever lose: a bit flips, the drive does
//! not return a sector, the kernel has no memory for a read. Or a read fails that would work the next time.
//!
//! First several requests resume at once, while the writer deletes what they come to and saves another
//! conversation. Nobody can say in which order that happens, but:
//!
//! - each request resumes at the deepest restore point that is intact, unless four damaged records or more lie in
//!   the way;
//! - what it was given is exact, in order, and nothing twice;
//! - every record that is intact and hangs from intact ones only is still there.
//!
//! Then one at a time, on top of any prefix in RAM, up to any limit and for any least gain. Now each has to come to
//! exactly what the rule in the ADR says (`testing::expected`), and exactly what it lost goes. What is left at the
//! end is there after a restart, and after a power cut.
//!
//! A case is a function of its seed but for the threads of the first part. A failure prints the seed;
//! `SPARKPLUG_SSD_SEED=n` runs that case alone, `SPARKPLUG_SSD_HISTORIES=n` runs more of them.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use sparkplug_ssd_cache::format::{segment_file_name, strip_start, RECORD_HEADER_BYTES};
use sparkplug_ssd_cache::key::key_of;
use sparkplug_ssd_cache::sim::{DirOps, Fault, OpKind, SimFs, Unsynced};
use sparkplug_ssd_cache::testing::{audit_except, exact, exact_up_to, expected, prompt, replay_histories, restore, spill, without, Collected, Rng};
use sparkplug_ssd_cache::{Entry, IoMode, Key, Kind, Namespace, NamespaceBuilder, RestoreError, SsdCacheConfig, SsdPrefixCache, Stats};

const STRIDE: u64 = 8;
const WAIT: Duration = Duration::from_secs(30);

/// Cases per run: about two seconds of work on four threads.
const CASES: u64 = 500;

type Checked = Result<(), String>;
type Records = HashSet<(Kind, Key)>;
type Got = Option<Result<(u64, Collected), RestoreError>>;

macro_rules! ensure {
    ($cond:expr, $($why:tt)+) => {
        if !$cond {
            return Err(format!($($why)+));
        }
    };
}

/// What has become of a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Harm {
    Flipped,
    Unreadable,
    /// The next one to read it may have more luck: it stays.
    NoMemory,
}

/// How often what the cases are for happened.
#[derive(Default)]
struct Tally {
    whole: AtomicU64,
    shortened: AtomicU64,
    failed: AtomicU64,
    /// Restores that would have found another restore point if they had gone on.
    gave_up: AtomicU64,
    /// Of the requests that came at once, those for a prompt with damaged records.
    at_once: AtomicU64,
    /// Reads that failed and worked the next time.
    passed: AtomicU64,
    /// Records that were found damaged, and all that were left each time one was.
    lost: AtomicU64,
    spared: AtomicU64,
    no_memory: AtomicU64,
}

fn count(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

struct Request {
    tokens: Vec<u32>,
    floor: u64,
    limit: u64,
    min_gain: u64,
}

struct Case<'a> {
    rng: Rng,
    seed: u64,
    sim: SimFs,
    cfg: SsdCacheConfig,
    talks: Vec<Vec<u32>>,
    /// The damaged records, by number.
    harmed: HashMap<u64, Harm>,
    tally: &'a Tally,
}

fn root() -> PathBuf {
    PathBuf::from("/ssd")
}

fn ns() -> Namespace {
    NamespaceBuilder::new([11; 16], 1, 1).geometry(1, 24, 8, 5000, STRIDE as u32).build().unwrap()
}

fn numbers(entries: &[Entry]) -> BTreeSet<u64> {
    entries.iter().map(|e| e.seq).collect()
}

fn delta(before: &Stats, after: &Stats) -> [u64; 4] {
    let of = |s: &Stats| [s.restores, s.shortened_restores, s.restore_failures, s.corrupt_records];
    let (before, after) = (of(before), of(after));
    std::array::from_fn(|i| after[i] - before[i])
}

impl<'a> Case<'a> {
    fn new(seed: u64, tally: &'a Tally) -> Case<'a> {
        let mut rng = Rng::new(seed ^ 0x6461_6d61_6765);
        let cfg = SsdCacheConfig {
            budget_bytes: 64 << 20,
            min_free_bytes: 0,
            segment_bytes: *rng.pick(&[32 << 10, 256 << 10]),
            chunk_bytes: 32 << 10,
            chunks: 2,
            // From one GDP checkpoint to most of a conversation in one read.
            read_buffer_bytes: *rng.pick(&[8 << 10, 16 << 10, 128 << 10]),
            hash_threads: 1,
            io: *rng.pick(&[IoMode::Auto, IoMode::Buffered]),
            ..SsdCacheConfig::default()
        };
        let sim = SimFs::new();
        sim.set_punch_supported(!rng.one_in(4));
        Case { rng, seed, sim, cfg, talks: vec![], harmed: HashMap::new(), tally }
    }

    fn open(&self, sim: &SimFs) -> Result<SsdPrefixCache, String> {
        Ok(SsdPrefixCache::open_on(Arc::new(sim.clone()), &root(), &ns(), self.cfg.clone()).map_err(|e| format!("does not open: {e}"))?.0)
    }

    /// A conversation that branches off an earlier one, or begins with nothing, and its restore points.
    fn next_talk(&mut self) -> (Vec<u32>, Vec<u64>) {
        let mut tokens = match self.talks.len() as u64 {
            0 => vec![],
            n => {
                let from = &self.talks[self.rng.below(n) as usize];
                from[..self.rng.below(from.len() as u64 + 1) as usize].to_vec()
            }
        };
        let more = 1 + self.rng.below(6 * STRIDE) as usize;
        tokens.extend(prompt(self.seed.wrapping_mul(64) + self.talks.len() as u64, more));
        let mut points = BTreeSet::new();
        for _ in 0..1 + self.rng.below(6) {
            let at = 1 + self.rng.below(tokens.len() as u64);
            points.insert(if self.rng.one_in(2) { at } else { at - at % STRIDE });
        }
        points.remove(&0);
        self.talks.push(tokens.clone());
        (tokens, points.into_iter().collect())
    }

    /// One record in a few goes bad; or most GDP checkpoints and nothing else, so many in a row that a restore gives
    /// up before it comes to one that is intact.
    fn harm(&mut self, cache: &SsdPrefixCache, kinds: &[Harm]) {
        let mut entries = cache.entries();
        entries.sort_by_key(|e| e.seq);
        let (checkpoints, one_in) = (self.rng.one_in(5), 2 + self.rng.below(16));
        for e in entries {
            let spared = if checkpoints { e.kind == Kind::Kv || self.rng.one_in(4) } else { !self.rng.one_in(one_in) };
            if spared {
                continue;
            }
            let harm = *self.rng.pick(kinds);
            let path = root().join(ns().dir_name()).join(segment_file_name(e.loc.segment));
            let covered = RECORD_HEADER_BYTES as u64 + cache.layout().payload_bytes(e.kind);
            let at = e.loc.offset + self.rng.below(covered);
            match harm {
                Harm::Flipped => {
                    let mut bytes = self.sim.read_file(&path).expect("a live record's log segment exists");
                    bytes[at as usize] ^= 1 << self.rng.below(8);
                    self.sim.overwrite(&path, bytes);
                }
                Harm::Unreadable => self.sim.spoil(&path, at..at + 1, ErrorKind::Other),
                Harm::NoMemory => self.sim.spoil(&path, at..at + 1, ErrorKind::OutOfMemory),
            }
            self.harmed.insert(e.seq, harm);
        }
    }

    /// A prompt as it comes: a conversation again, longer or cut, on top of what the caller has in RAM.
    fn request(&mut self) -> Request {
        let mut tokens = self.rng.pick(&self.talks).clone();
        if self.rng.one_in(3) {
            tokens.truncate(1 + self.rng.below(tokens.len() as u64) as usize);
        } else {
            tokens.extend(prompt(u64::MAX, 1 + self.rng.below(12) as usize));
        }
        let limit = tokens.len() as u64 - self.rng.below(2);
        let floor = if self.rng.one_in(2) { self.rng.below(limit + 1) } else { 0 };
        Request { tokens, floor, limit, min_gain: *self.rng.pick(&[1, 1, STRIDE, 3 * STRIDE]) }
    }

    /// What this is about, without a word on how a restore goes about it: how far the prompt `r` can resume by the
    /// records that are `intact`. At the least, that is the deepest restore point with everything intact that leads
    /// to it. At the most, a strip may be missing where the caller has the tokens in RAM, and the last one where a
    /// longer one covers it.
    fn bounds(root: Key, intact: &Records, r: &Request) -> (Option<u64>, Option<u64>) {
        let keys: Vec<Key> = (1..=r.limit as usize).map(|p| key_of(root, &r.tokens[..p], STRIDE as usize)).collect();
        let has = |kind: Kind, p: u64| keys.get(p as usize - 1).is_some_and(|key| intact.contains(&(kind, *key)));
        let strips = |p: u64, from: u64| (1..=strip_start(p, STRIDE) / STRIDE).map(|i| i * STRIDE).filter(|at| *at > from).all(|at| has(Kind::Kv, at));
        let worth_it = |p: &u64| *p > r.floor && (*p >= r.floor + r.min_gain || *p == r.limit);
        let points = || (1..=r.limit).filter(worth_it).filter(|p| has(Kind::Checkpoint, *p));
        let least = points().filter(|&p| has(Kind::Kv, p) && strips(p, 0)).max();
        let most = points().filter(|&p| (p..=p.next_multiple_of(STRIDE)).any(|end| has(Kind::Kv, end)) && strips(p, r.floor)).max();
        (least, most)
    }

    /// Whether a restore came to what is possible, from what was there `before` it and what may have been `added`.
    fn came_far_enough(&self, cache: &SsdPrefixCache, before: &[Entry], added: &Records, r: &Request, got: &Got) -> Checked {
        let mut intact: Records = before.iter().filter(|e| !self.harmed.contains_key(&e.seq)).map(|e| (e.kind, e.key)).collect();
        let (least, _) = Self::bounds(cache.root(), &intact, r);
        intact.extend(added);
        let (_, most) = Self::bounds(cache.root(), &intact, r);
        let in_the_way = self.damage_to(cache, before, r);
        let at = match got {
            Some(Ok((at, got))) => {
                exact_up_to(cache, &r.tokens, r.floor, *at, got)?;
                Some(*at)
            }
            _ => None,
        };
        ensure!(at <= most, "a restore to {at:?}, and beyond {most:?} nothing is intact");
        ensure!(at >= least || in_the_way >= 4, "a restore to {at:?} that had {least:?}, with {in_the_way} damaged records in the way: {got:?}");
        count(&self.tally.gave_up, (at < least) as u64);
        Ok(())
    }

    /// How many damaged records belong to the prompt.
    fn damage_to(&self, cache: &SsdPrefixCache, entries: &[Entry], r: &Request) -> usize {
        let of_prompt = |e: &&Entry| e.position <= r.limit && e.key == key_of(cache.root(), &r.tokens[..e.position as usize], STRIDE as usize);
        entries.iter().filter(|e| self.harmed.contains_key(&e.seq)).filter(of_prompt).count()
    }

    /// Several requests resume at the same time.
    fn at_once(&mut self, cache: &SsdPrefixCache) -> Checked {
        let requests: Vec<Request> = (0..2 + self.rng.below(4)).map(|_| self.request()).collect();
        let (tokens, points) = self.next_talk();
        let before = cache.entries();
        let start = Barrier::new(requests.len() + 1);
        let got: Vec<Got> = std::thread::scope(|scope| {
            let start = &start;
            let one = |r: &'_ Request| {
                start.wait();
                restore(cache, &r.tokens, r.floor, r.limit, r.min_gain)
            };
            let running: Vec<_> = requests.iter().map(|r| scope.spawn(move || one(r))).collect();
            start.wait();
            spill(cache, &tokens, &points);
            running.into_iter().map(|r| r.join().expect("a restore panicked")).collect()
        });
        ensure!(cache.flush(WAIT), "the writer does not answer");
        // Whatever that conversation brought may have gone again with a damaged record above it.
        let mut added = Records::new();
        for &p in &points {
            let key = |at: u64| key_of(cache.root(), &tokens[..at as usize], STRIDE as usize);
            added.extend((1..=p / STRIDE).map(|i| (Kind::Kv, key(i * STRIDE))).chain([(Kind::Kv, key(p)), (Kind::Checkpoint, key(p))]));
        }
        for (r, got) in requests.iter().zip(&got) {
            self.came_far_enough(cache, &before, &added, r, got).map_err(|e| format!("of {} at once: {e}", requests.len()))?;
            count(&self.tally.at_once, (self.damage_to(cache, &before, r) > 0) as u64);
        }
        let droppable: Vec<Entry> = before.iter().filter(|e| self.harmed.get(&e.seq).is_some_and(|h| *h != Harm::NoMemory)).cloned().collect();
        let (have, spared) = (numbers(&cache.entries()), numbers(&without(cache.root(), &before, &droppable)));
        ensure!(spared.is_subset(&have), "{} records are gone that had nothing to do with the damage", spared.difference(&have).count());
        Ok(())
    }

    /// One request resumes, and nothing else goes on.
    fn alone(&mut self, cache: &SsdPrefixCache) -> Checked {
        let r = self.request();
        let (before, stats) = (cache.entries(), cache.stats());
        let want = expected(cache, &before, &r.tokens, (r.floor, r.limit, r.min_gain), |e| self.harmed.contains_key(&e.seq));
        let got = restore(cache, &r.tokens, r.floor, r.limit, r.min_gain);
        ensure!(cache.flush(WAIT), "the writer does not answer");
        self.came_far_enough(cache, &before, &Records::new(), &r, &got)?;
        let shortened = !want.lost.is_empty();
        let outcome = match (&got, want.position) {
            (None, None) if !shortened => [0, 0, 0],
            (Some(Ok((at, got))), Some(position)) if *at == position => {
                if !shortened {
                    exact(cache, &r.tokens, r.floor, position, got)?;
                }
                count(if shortened { &self.tally.shortened } else { &self.tally.whole }, 1);
                [1, shortened as u64, 0]
            }
            (Some(Err(e)), None) if shortened => {
                let first = &want.lost[0];
                let place = format!("{} at position {}: ", first.kind.name(), first.position);
                ensure!(e.to_string().contains(&place), "the first record lost was the {place}{e}");
                count(&self.tally.failed, 1);
                [0, 0, 1]
            }
            _ => return Err(format!("a restore came to {got:?} and not to {want:?}")),
        };
        let lost: Vec<Entry> = want.lost.into_iter().filter(|e| self.harmed[&e.seq] != Harm::NoMemory).collect();
        let (have, left) = (numbers(&cache.entries()), numbers(&without(cache.root(), &before, &lost)));
        ensure!(
            have == left,
            "with {} records lost, {} went too many and {} too few",
            lost.len(),
            left.difference(&have).count(),
            have.difference(&left).count()
        );
        let [restores, shortened, failures, corrupt] = delta(&stats, &cache.stats());
        ensure!(([restores, shortened, failures], corrupt) == (outcome, lost.len() as u64), "counted {:?} for {outcome:?}", delta(&stats, &cache.stats()));
        if !lost.is_empty() {
            count(&self.tally.lost, lost.len() as u64);
            count(&self.tally.spared, left.len() as u64);
        }
        Ok(())
    }

    fn run(&mut self) -> Checked {
        let cache = self.open(&self.sim)?;
        for _ in 0..3 + self.rng.below(5) {
            let (tokens, points) = self.next_talk();
            spill(&cache, &tokens, &points);
        }
        // An error that passes costs nothing by itself. Next to a sector that stays bad it may hit a healthy record
        // that failed together with it, and a record that fails twice is given up: here it comes with flipped bits.
        let passing = self.rng.one_in(3);
        self.harm(&cache, if passing { &[Harm::Flipped] } else { &[Harm::Flipped, Harm::Unreadable, Harm::NoMemory] });
        if passing {
            let nth = self.rng.below(6);
            self.sim.inject(Fault { kind: OpKind::Read, path_contains: "seg-".into(), nth, error: ErrorKind::Other });
        }
        self.at_once(&cache)?;
        for _ in 0..12 {
            self.alone(&cache)?;
        }
        count(&self.tally.passed, (passing && self.sim.clear_faults() == 0) as u64);
        audit_except(&cache, |e| self.harmed.contains_key(&e.seq))?;
        count(&self.tally.no_memory, cache.entries().iter().filter(|e| self.harmed.get(&e.seq) == Some(&Harm::NoMemory)).count() as u64);

        // What is left is what the next process finds, whether this one ends or the power goes.
        let left = numbers(&cache.entries());
        let cut = self.sim.image().materialize(Unsynced::Dropped, DirOps::Undone);
        drop(cache);
        for (sim, when) in [(&cut, "a power cut"), (&self.sim, "a restart")] {
            let have = numbers(&self.open(sim)?.entries());
            ensure!(have == left, "after {when} {} records are back and {} are gone", have.difference(&left).count(), left.difference(&have).count());
        }
        Ok(())
    }
}

#[test]
fn a_damaged_record_costs_what_hangs_from_it_and_nothing_else() {
    let tally = Tally::default();
    let cases = replay_histories(CASES, |seed| {
        let mut case = Case::new(seed, &tally);
        case.run().map_err(|e| format!("SPARKPLUG_SSD_SEED={seed}: {e}\n{:?}, {} records damaged", case.cfg, case.harmed.len()))
    });
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let t = &tally;
    eprintln!(
        "{cases} cases: {} restores of the deepest restore point, {} of an earlier one, {} that found none and {} that gave up; {} came at once with others for a \
         damaged prompt; {} records lost and {} left in place around them, {} there was no memory for stayed; {} reads that failed once",
        n(&t.whole),
        n(&t.shortened),
        n(&t.failed),
        n(&t.gave_up),
        n(&t.at_once),
        n(&t.lost),
        n(&t.spared),
        n(&t.no_memory),
        n(&t.passed)
    );
    if cases >= CASES {
        for (what, c, least) in [
            ("restores of the deepest restore point", &t.whole, cases),
            ("restores of an earlier restore point", &t.shortened, cases / 4),
            ("restores that found none", &t.failed, cases / 4),
            ("restores that gave up", &t.gave_up, cases / 100),
            ("requests at once for a damaged prompt", &t.at_once, cases / 2),
            ("records without memory that stayed", &t.no_memory, cases / 4),
            ("reads that failed once", &t.passed, cases / 8),
        ] {
            assert!(n(c) >= least, "only {} {what} in {cases} cases", n(c));
        }
    }
}

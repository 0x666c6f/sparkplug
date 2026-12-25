//! Random traffic over `SsdStatePool`.
//!
//! `state_pool.rs` tests the situations its author thought of. Here the traffic is random:
//! conversations that share documents, branch, take turns and overlap on a few slots, with drafts or
//! without, under every cache policy, cancelled half-way or not, with idle work in between, with a RAM tier behind the
//! slots or without, under budgets for GDP checkpoints, for the tier and for the drive that are often
//! too small, with memory for every slot or on demand and less than that. The engine stops cleanly, is killed or loses its
//! power, in the middle of a commit too;
//! records rot; the drive fails a call, or the device does, or a check finds that the device computes
//! wrong things.
//!
//! The driver (`common`) checks every byte of every lease, slot and record. On top of that:
//!
//! - a lease resumes exactly where the better of RAM and drive allows, and nowhere else: the prompt
//!   is compared, token by token, with every prefix there is in a slot, in the RAM tier and on the
//!   drive;
//! - when the idle work is done, every restore point worth keeping is on the drive, so that an
//!   engine that starts now resumes each conversation where this one would;
//! - the idle work ends, whatever failed;
//! - once a check has failed, no later engine finds a record written since the last one that passed,
//!   and every other one that leads to a restore point is still there.
//!
//! A history is a function of its seed, except that the writer thread runs freely in some of them.
//! A failure prints the seed and what was done; `SPARKPLUG_SSD_SEED=n` runs that history alone,
//! `SPARKPLUG_SSD_HISTORIES=n` runs more of them.
mod common;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::ErrorKind;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use sparkplug_core::arch::StateGeometry;
use sparkplug_core::error::{BackendError, StateError};
use sparkplug_core::ids::{Position, TokenId};
use sparkplug_core::state::{CachePolicy, CheckpointKind, Outcome, PoolConfig, StatePool};

use sparkplug_ssd_cache::key::key_of;
use sparkplug_ssd_cache::sim::{CrashImage, DirOps, Fault, OpKind, SimFs, Unsynced};
use sparkplug_ssd_cache::testing::{expected as restores_to, replay_histories, Rng};
use sparkplug_ssd_cache::{Entry, Key, Kind, SsdCacheConfig};

use common::*;
use CachePolicy::{Bypass, UseAndStore, UseOnly};

/// Histories per run, and steps in each: about two seconds of work on four threads.
const HISTORIES: u64 = 300;
const STEPS: usize = 200;
/// Tokens of the longest prompts.
const LONGEST: u64 = 1_300;

/// What the histories did, so that a change that stops them from doing it does not go unnoticed.
#[derive(Default)]
struct Tally {
    steps: AtomicU64,
    requests: AtomicU64,
    from_ram: AtomicU64,
    /// Of these, the ones no slot had a prefix as long for.
    from_tier: AtomicU64,
    from_drive: AtomicU64,
    /// Restores from the drive of the very prompt: there was nothing to prefill.
    whole: AtomicU64,
    /// Restores from the drive to where another prompt ended, off the grid.
    ends: AtomicU64,
    /// Restores from the drive on top of a prefix in RAM.
    extended: AtomicU64,
    failed_restores: AtomicU64,
    /// Restores that ended at an earlier restore point than the index promised, because a record was damaged.
    shortened: AtomicU64,
    aborted_spills: AtomicU64,
    /// Requests that the device had no memory for: refused before they had a slot, and ended in one.
    refused: AtomicU64,
    starved: AtomicU64,
    complete: AtomicU64,
    evictions: AtomicU64,
    clean_restarts: AtomicU64,
    crashes: AtomicU64,
    device_failures: AtomicU64,
    drive_failures: AtomicU64,
    failed_checks: AtomicU64,
    /// Records that a failed check has put in doubt.
    in_doubt: AtomicU64,
}

/// The device has no memory for what was asked. That ends one request, and nothing else.
fn no_memory(error: &StateError) -> bool {
    matches!(error, StateError::Backend(BackendError::OutOfMemory(_)))
}

fn count(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

/// A request that holds a slot.
struct Open {
    request: Request,
    /// What it will answer, last token first.
    response: Vec<TokenId>,
    policy: CachePolicy,
}

struct World<'a> {
    rng: Rng,
    tally: &'a Tally,
    log: &'a Mutex<String>,
    engine: Option<Engine>,
    open: Vec<Open>,
    /// The token sequences requests are made from: documents, prompts and answers so far.
    talks: Vec<Vec<TokenId>>,
    /// The conversation the last request was about.
    focus: usize,
    next_stream: u32,
    /// The writer finishes everything before the next step: the history repeats exactly, and what
    /// the drive holds is known at every step.
    lockstep: bool,
    /// No fault was injected since this engine started: everything has to work.
    sound: bool,
    /// Per slot: its last request was one whose state is kept.
    keeps: Vec<bool>,
    /// The mark of the last check of the device that passed.
    mark: u64,
}

fn geometry(rng: &mut Rng) -> StateGeometry {
    StateGeometry {
        kv_layers: 1 + rng.below(3) as u16,
        kv_row_bytes: 24,
        index_key_bytes: 8,
        recurrent_bytes: *rng.pick(&[500, 3_840, 5_000]),
        checkpoint_grid: 64,
        ring_entries: 2 + rng.below(3) as u8,
    }
}

fn setup(rng: &mut Rng, geometry: StateGeometry) -> Setup {
    // Stored: a KV strip is one or two blocks, a GDP checkpoint one or two.
    let path = 20 * 8_192;
    let pool = PoolConfig {
        slots: 1 + rng.below(4) as u32,
        // The second leaves the last strip of the longest prompts no more room than they need.
        capacity_tokens: *rng.pick(&[1_600, LONGEST + 5]),
        checkpoint_budget: (4 + rng.below(30)) * geometry.recurrent_bytes,
        turn_keep: 1 + rng.below(8) as u32,
    };
    let slot = pool.capacity_tokens * geometry.kv_layers as u64 * (geometry.kv_row_bytes + geometry.index_key_bytes) as u64;
    Setup {
        geometry,
        pool,
        anchor_interval: *rng.pick(&[0, 128, 256, 640]),
        max_rows: *rng.pick(&[64, 100, 500, 8_192]),
        // A strip of KV rows is 2 to 6 KiB here, and a GDP state up to 5 kB.
        ram_tier: *rng.pick(&[0, 0, 0, 20 << 10, 60 << 10, 200 << 10, 1 << 20]),
        // A little more than one slot needs, and up to half of what the others do.
        memory: rng.one_in(2).then(|| slot + slot / 8 + rng.below((pool.slots as u64 - 1) * slot / 2)),
        ssd: SsdCacheConfig {
            budget_bytes: *rng.pick(&[path, 2 * path, 4 * path, 64 << 20, 64 << 20, 64 << 20]),
            min_free_bytes: 0,
            segment_bytes: *rng.pick(&[32 << 10, 256 << 10]),
            chunk_bytes: *rng.pick(&[0, 32 << 10, 200 << 10]),
            chunks: 1 + rng.below(3) as usize,
            read_buffer_bytes: *rng.pick(&[0, 64 << 10]),
            hash_threads: 1,
            manifest_slack_bytes: *rng.pick(&[0, 16 << 10]),
            min_gain: *rng.pick(&[0, 1, 64, 128, 300]),
            idle_delay: Duration::ZERO,
            staging_bytes: *rng.pick(&[0, 10_000, 1 << 20]),
            ..SsdCacheConfig::default()
        },
    }
}

impl World<'_> {
    fn e(&mut self) -> &mut Engine {
        self.engine.as_mut().unwrap()
    }

    fn note(&self, what: impl std::fmt::Display) {
        writeln!(self.log.lock().unwrap_or_else(|e| e.into_inner()), "  {what}").unwrap();
    }

    fn fresh(&mut self, most: u64) -> Vec<TokenId> {
        self.next_stream += 1;
        stream(self.next_stream, 1 + self.rng.below(most) as usize)
    }

    /// Everything handed to the writer so far is on the drive, or never will be.
    fn settle_writer(&mut self) {
        assert!(self.e().cache().flush(WAIT));
    }

    fn step(&mut self) {
        count(&self.tally.steps, 1);
        if self.lockstep {
            self.settle_writer();
        }
        let slots = self.e().setup.pool.slots as usize;
        match self.rng.below(200) {
            0..=59 if self.open.len() < slots => self.arrive(),
            0..=119 if !self.open.is_empty() => self.advance(),
            120..=164 => self.units(),
            165..=183 if self.open.is_empty() => self.drain(),
            184..=187 => self.restart(),
            188..=190 if self.lockstep => self.crash(),
            191..=193 => self.fault(),
            194..=196 => self.rot(),
            197 => self.mark = self.e().cache().mark(),
            198 => self.failed_check(),
            _ if self.open.len() < slots => self.arrive(),
            _ => self.advance(),
        }
    }

    // ---- requests --------------------------------------------------------------------------------

    fn arrive(&mut self) {
        let mut prompt = match self.talks.len() as u64 {
            0 => vec![],
            n => {
                // Often the same conversation again: a short branch of it first, all of it next.
                if !self.rng.one_in(3) {
                    self.focus = self.rng.below(n) as usize;
                }
                let talk = &self.talks[self.focus.min(n as usize - 1)];
                // Another conversation, the next turn, a repeat of an old prompt, a branch.
                let keep = match self.rng.below(10) {
                    0..=1 => 0,
                    2..=6 => talk.len(),
                    _ => 1 + self.rng.below(talk.len() as u64) as usize,
                };
                talk[..keep].to_vec()
            }
        };
        if prompt.is_empty() || self.rng.below(10) < 7 {
            let most = *self.rng.pick(&[30, 150, 700]);
            prompt.extend(self.fresh(most));
        }
        prompt.truncate(LONGEST as usize);
        let mut response = self.fresh(200);
        response.truncate(self.e().setup.pool.capacity_tokens as usize - prompt.len());
        response.reverse();
        let policy = *self.rng.pick(&[UseAndStore, UseAndStore, UseAndStore, UseAndStore, UseAndStore, UseAndStore, UseOnly, Bypass]);
        let drafts = !self.rng.one_in(3);
        self.e().drafts = drafts;
        let expected = (self.lockstep && self.sound).then(|| self.expected(&prompt, policy));
        let (before, inner) = (self.e().ssd(), self.e().pool.stats());
        let slots = 0..self.e().setup.pool.slots;
        let had: Vec<usize> = slots.clone().map(|slot| self.e().pool.history(slot).len()).collect();
        let request = match self.e().acquire(&prompt, policy) {
            Ok(r) => r,
            Err(e) if no_memory(&e) => {
                self.note(format_args!("no memory for a request of {} tokens", prompt.len()));
                count(&self.tally.refused, 1);
                // An idle slot that it began to resume in was cut back to what the prompt shares with it.
                for slot in slots {
                    self.keeps[slot as usize] &= self.e().pool.history(slot).len() == had[slot as usize];
                }
                return self.e().check();
            }
            Err(e) => return self.device_failed(e),
        };
        let after = self.e().ssd();
        let (slot, at) = (request.lease.slot, request.restored);
        let from_drive = after.restores > before.restores;
        self.note(format_args!(
            "request on slot {slot}: {policy:?}, drafts: {drafts}, {} tokens, resumed at {at}{}",
            prompt.len(),
            if from_drive { " from the drive" } else { "" }
        ));
        if let Some((ram, want)) = expected {
            // Without memory for what the drive has, the request goes on from what RAM has.
            let short = self.e().pool.stats().kv_growth_refused > inner.kv_growth_refused;
            let want = if short && !from_drive { ram } else { want };
            assert_eq!(at, want, "with {ram} in RAM");
            assert_eq!(from_drive, want > ram);
        }
        count(&self.tally.requests, 1);
        count(if from_drive { &self.tally.from_drive } else { &self.tally.from_ram }, (at > 0) as u64);
        if from_drive {
            count(&self.tally.extended, (after.restored_tokens - before.restored_tokens < at) as u64);
            let whole = at + 1 == prompt.len() as Position;
            count(if whole { &self.tally.whole } else { &self.tally.ends }, (whole || at % GRID != 0) as u64);
        }
        let from_tier = self.e().pool.stats().tier.restores - inner.tier.restores;
        count(&self.tally.from_tier, from_tier);
        self.keeps[slot as usize] = false;
        self.open.push(Open { request, response, policy });
    }

    /// Where a lease for `prompt` has to start: at the deepest restore point RAM has for it, in a slot
    /// or in the RAM tier, and at the better one of that and the deepest on the drive. For a request that
    /// drafts, only those with the drafter's KV rows count.
    fn expected(&mut self, prompt: &[TokenId], policy: CachePolicy) -> (Position, Position) {
        if policy == Bypass {
            return (0, 0);
        }
        let e = self.engine.as_ref().unwrap();
        let limit = prompt.len() as Position - 1;
        let mut ram = 0;
        for slot in 0..e.setup.pool.slots {
            let shared = e.pool.history(slot).iter().zip(prompt).take_while(|(a, b)| a == b).count() as Position;
            let shared = if e.drafts { shared.min(e.pool.drafted(slot)) } else { shared };
            ram = e.pool.checkpoints(slot).iter().map(|c| c.0).filter(|&at| at <= shared.min(limit)).fold(ram, Position::max);
        }
        for prefix in e.pool.inner().ram_tier_prefixes(e.drafts) {
            let at = prefix.len() as Position;
            if at <= limit && prompt.starts_with(&prefix) {
                ram = ram.max(at);
            }
        }
        // Then the drive, under the name that leads further by the index. A record that cannot be read sends the
        // restore back to an earlier restore point under the same name.
        let entries = e.cache().entries();
        let gain = (ram, limit, e.setup.ssd.min_gain);
        let names = [bare(prompt), prompt.to_vec()].into_iter().skip(e.drafts as usize);
        let name = names.max_by_key(|name| restores_to(e.cache(), &entries, name, gain, |_| false).position).unwrap();
        let found = restores_to(e.cache(), &entries, &name, gain, |r| e.cache().read(r.kind, &r.key).is_err());
        count(&self.tally.shortened, (found.position.is_some() && !found.lost.is_empty()) as u64);
        (ram, found.position.unwrap_or(ram))
    }

    /// One pass or a few decode steps of one request; it ends when it has said everything, or when
    /// its client leaves.
    fn advance(&mut self) {
        let i = self.rng.below(self.open.len() as u64) as usize;
        let mut open = self.open.swap_remove(i);
        let slot = open.request.lease.slot;
        let mut done = Ok(false);
        for _ in 0..1 + self.rng.below(80) {
            let e = self.engine.as_mut().unwrap();
            done = match e.pass(&mut open.request) {
                Ok(true) => Ok(false),
                Ok(false) => match open.response.pop() {
                    Some(next) => e.step(&mut open.request, next).map(|()| false),
                    None => Ok(true),
                },
                Err(e) => Err(e),
            };
            if !matches!(done, Ok(false)) {
                break;
            }
        }
        match done {
            Err(e) if no_memory(&e) => {
                self.note(format_args!("slot {slot} has no memory to go on at {}", open.request.len));
                count(&self.tally.starved, 1);
                self.release(open, Outcome::Cancelled);
            }
            Err(e) => {
                self.open.push(open);
                self.device_failed(e)
            }
            Ok(false) if !self.rng.one_in(8) => self.open.push(open),
            Ok(done) => {
                self.note(format_args!("slot {slot} {} at {}", if done { "finished" } else { "cancelled" }, open.request.len));
                self.release(open, if done { Outcome::Ok } else { Outcome::Cancelled });
            }
        }
    }

    fn release(&mut self, open: Open, outcome: Outcome) {
        let r = open.request;
        if r.len > 0 && outcome != Outcome::Faulted {
            self.talks.push(r.tokens.clone());
            if self.talks.len() > 12 {
                let i = self.rng.below(12) as usize;
                self.talks.remove(i);
            }
        }
        self.keeps[r.lease.slot as usize] = open.policy == UseAndStore && outcome != Outcome::Faulted;
        self.e().release(r, outcome);
    }

    // ---- idle work -------------------------------------------------------------------------------

    fn units(&mut self) {
        for _ in 0..1 + self.rng.below(12) {
            if self.lockstep {
                self.settle_writer();
            }
            if self.e().unit().is_none() {
                break;
            }
        }
    }

    /// The engine is idle for long enough. What is worth keeping is on the drive then.
    fn drain(&mut self) {
        // Idle work reads nothing, but the audit after it does: the fault is for a restore.
        self.e().fs.forget_faults(OpKind::Read);
        let units = self.e().idle();
        let s = self.e().ssd();
        self.note(format_args!("idle: {units} units, {} restore points on the drive", s.store.live_checkpoints));
        let nothing_lost = s.store.evicted_checkpoints + s.store.txns_refused + s.store.corrupt_records == 0;
        if !self.sound || !nothing_lost {
            return;
        }
        assert_eq!(s.unsaved_slots, 0);
        let e = self.engine.as_ref().unwrap();
        let on_drive: HashSet<Key> = e.cache().entries().iter().filter(|r| r.kind == Kind::Checkpoint).map(|r| r.key).collect();
        for slot in (0..e.setup.pool.slots).filter(|&s| self.keeps[s as usize]) {
            let (history, mut held) = (e.pool.history(slot), e.pool.checkpoints(slot));
            let deepest = held.iter().map(|c| c.0).max();
            // Off the grid is where a prompt ended. A path longer than the whole budget is not
            // written.
            held.retain(|&(at, kind, _)| (at % GRID != 0 || kind != CheckpointKind::Tail || Some(at) == deepest) && e.cache().fits_path(at));
            let whole = held.iter().all(|c| c.0 <= e.pool.drafted(slot));
            let name = if whole { history } else { bare(&history) };
            for (at, kind, _) in held {
                let key = key_of(e.cache().root(), &name[..at as usize], GRID as usize);
                assert!(on_drive.contains(&key), "the {kind:?} checkpoint of slot {slot} at {at} is not on the drive");
                count(&self.tally.complete, 1);
            }
        }
    }

    // ---- when something ends or fails ------------------------------------------------------------

    /// This engine is over. The requests it had are not.
    fn bury(&mut self) -> Engine {
        let e = self.engine.take().unwrap();
        let s = e.ssd();
        count(&self.tally.failed_restores, s.failed_restores);
        count(&self.tally.aborted_spills, s.aborted_spills);
        count(&self.tally.evictions, (s.store.evicted_checkpoints > 0) as u64);
        self.open.clear();
        e
    }

    fn start(&mut self, old: Engine, fs: SimFs, setup: Setup) {
        self.keeps = vec![false; setup.pool.slots as usize];
        let e = old.restart_on(fs, setup);
        e.audit();
        self.mark = e.cache().mark();
        self.engine = Some(e);
        self.sound = true;
    }

    fn next_setup(&mut self) -> Setup {
        let geometry = self.e().setup.geometry;
        if self.rng.one_in(3) {
            setup(&mut self.rng, geometry)
        } else {
            self.e().setup.clone()
        }
    }

    fn restart(&mut self) {
        if self.rng.one_in(2) {
            // Let it say everything first, as a shutdown does.
            while let Some(open) = self.open.pop() {
                self.release(open, Outcome::Cancelled);
            }
            self.drain();
        }
        self.note("restart");
        self.e().fs.cancel_crash();
        let (fs, setup) = (self.e().fs.clone(), self.next_setup());
        if fs.clear_faults() == 0 && !fs.has_crashed() {
            count(&self.tally.clean_restarts, 1);
        }
        let fs = match fs.crash_image() {
            Some(image) => SimFs::resume(&image),
            None => fs,
        };
        let old = self.bury();
        self.start(old, fs, setup);
    }

    /// The process or the power goes at one of the next file operations.
    fn crash(&mut self) {
        let at = self.rng.below(30);
        self.e().fs.crash_at(at);
        self.sound = false;
        for _ in 0..200 {
            if self.e().fs.has_crashed() || self.e().unit().is_none() {
                break;
            }
            self.settle_writer();
        }
        let e = self.e();
        e.fs.cancel_crash();
        let image = e.fs.crash_image().unwrap_or_else(|| e.fs.image());
        let fs = self.after_a_crash(&image);
        self.note(format_args!("crash at file operation {at} from here"));
        count(&self.tally.crashes, 1);
        let setup = self.next_setup();
        let old = self.bury();
        self.start(old, fs, setup);
    }

    /// The process goes, or the power, and with it some of what was not flushed.
    fn after_a_crash(&mut self, image: &CrashImage) -> SimFs {
        let seed = self.rng.next_u64();
        match self.rng.below(5) {
            0 => SimFs::resume(image),
            1 => image.materialize(Unsynced::Kept, DirOps::Undone),
            2 => image.materialize(Unsynced::Dropped, DirOps::Kept),
            3 => image.materialize(Unsynced::Torn(seed), DirOps::Prefix(seed)),
            _ => image.materialize(Unsynced::Noise(seed), DirOps::Prefix(seed)),
        }
    }

    /// The device turns out to compute wrong things, nobody knows since when: the last check that passed
    /// says since when at the earliest. The process ends as soon as the drive has taken it.
    fn failed_check(&mut self) {
        if self.lockstep {
            self.settle_writer();
        }
        let (mark, sound) = (self.mark, self.sound && self.lockstep);
        let id = |r: &Entry| (r.seq, r.kind.name(), r.key);
        let before = self.e().cache().entries();
        let told = self.e().pool.monitor().unwrap().distrust(mark, WAIT);
        self.note(format_args!("a check failed: {told:?} records since {mark}"));
        assert!(told.is_ok() || !self.sound, "{told:?}");
        assert_eq!(self.e().unit(), None, "something is still written");
        count(&self.tally.failed_checks, 1);
        count(&self.tally.in_doubt, *told.as_ref().unwrap_or(&0));
        let image = self.e().fs.image();
        // If the drive has not taken it, somebody deletes the directory.
        let fs = if told.is_ok() { self.after_a_crash(&image) } else { SimFs::new() };
        let setup = self.e().setup.clone();
        let old = self.bury();
        self.start(old, fs, setup);
        let after: BTreeSet<_> = self.e().cache().entries().iter().map(id).collect();
        assert!(after.iter().all(|r| r.0 < mark), "a record in doubt is back");
        if sound {
            // Strips whose last GDP checkpoint was in doubt lead nowhere any more, and the open drops them.
            let strips: HashMap<Key, &Entry> = before.iter().filter(|r| r.kind == Kind::Kv).map(|r| (r.key, r)).collect();
            let mut kept = BTreeSet::new();
            for end in before.iter().filter(|r| r.kind == Kind::Checkpoint && r.seq < mark) {
                kept.insert(id(end));
                kept.extend(std::iter::successors(strips.get(&end.key), |strip| strips.get(&strip.parent)).map(|strip| id(strip)));
            }
            let (missing, more) = (kept.difference(&after).count(), after.difference(&kept).count());
            assert!(after == kept, "of {} records beyond doubt {missing} are gone, and {more} others are there", kept.len());
        }
    }

    fn fault(&mut self) {
        self.sound = false;
        let nth = self.rng.below(12);
        if self.rng.one_in(2) {
            self.note(format_args!("device fault in {nth} transfers"));
            self.e().device.fail_in = Some(nth);
        } else {
            let kind = *self.rng.pick(&[OpKind::Read, OpKind::Read, OpKind::Write, OpKind::Sync, OpKind::Create, OpKind::Punch]);
            self.note(format_args!("drive fault: {kind:?} in {nth} operations"));
            self.e().fs.inject(Fault { kind, path_contains: String::new(), nth, error: ErrorKind::Other });
            count(&self.tally.drive_failures, 1);
        }
    }

    /// The engine stops at the first call the device fails, and every request with it.
    fn device_failed(&mut self, error: StateError) {
        assert!(!self.sound && matches!(error, StateError::Backend(_)), "{error}");
        self.note("the device failed");
        count(&self.tally.device_failures, 1);
        while let Some(open) = self.open.pop() {
            // Its slot holds half a pass: only the inner pool's word that it is gone counts.
            let r = open.request;
            self.e().pool.release(r.lease, Outcome::Faulted);
        }
        let old = self.bury();
        let (fs, setup) = (old.fs.clone(), old.setup.clone());
        fs.clear_faults();
        self.start(old, fs, setup);
    }

    /// A record on the drive goes bad.
    fn rot(&mut self) {
        self.settle_writer();
        let mut entries = self.e().cache().entries();
        entries.sort_by_key(|r| (r.loc.segment, r.loc.offset));
        if entries.is_empty() || self.e().fs.has_crashed() {
            return;
        }
        let record = &entries[self.rng.below(entries.len() as u64) as usize];
        let (what, harm) = if self.rng.one_in(3) { ("sector", Engine::spoil as fn(&mut Engine, &Entry)) } else { ("byte", Engine::damage as _) };
        self.note(format_args!("a {what} of the {} at {} goes bad", record.kind.name(), record.position));
        harm(self.e(), record);
    }
}

fn replay(seed: u64, tally: &Tally) -> Result<(), String> {
    let log = Mutex::new(String::new());
    let played = catch_unwind(AssertUnwindSafe(|| {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x7373_6470_6f6f_6c21);
        let geometry = geometry(&mut rng);
        let setup = setup(&mut rng, geometry);
        let lockstep = !rng.one_in(4);
        let slots = setup.pool.slots as usize;
        let (anchors, memory) = (setup.anchor_interval, setup.memory);
        writeln!(log.lock().unwrap(), "  {geometry:?}\n  {:?}, memory: {memory:?}, anchors every {anchors}, {:?}, lockstep: {lockstep}", setup.pool, setup.ssd)
            .unwrap();
        let engine = Some(Engine::with(setup));
        let keeps = vec![false; slots];
        let mut w = World { rng, tally, log: &log, engine, open: vec![], talks: vec![], focus: 0, next_stream: 0, lockstep, sound: true, keeps, mark: 1 };
        for _ in 0..STEPS {
            w.step();
        }
        w.restart();
        w.bury();
    }));
    played.map_err(|panic| {
        let why = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
        format!("SPARKPLUG_SSD_SEED={seed}: {why}\n{}", log.into_inner().unwrap_or_else(|e| e.into_inner()))
    })
}

#[test]
fn random_traffic_resumes_where_it_should_and_never_sees_a_wrong_byte() {
    let tally = Tally::default();
    let histories = replay_histories(HISTORIES, |seed| replay(seed, &tally));
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let t = &tally;
    eprintln!(
        "{histories} histories, {} steps, {} requests: {} resumed from RAM and {} from the drive; the RAM tier had {} of them, {} went from the drive on top of a \
         prefix in RAM, {} to the end of the very prompt and {} to that of another; {} were refused and {} ended for want of memory; {} restores that damage shortened and {} that failed, {} aborted spills, {} runs that evicted; {} restore \
         points checked after idle work; {} clean restarts, {} crashes, {} device and {} drive failures; {} failed checks put {} records in doubt",
        n(&t.steps),
        n(&t.requests),
        n(&t.from_ram),
        n(&t.from_drive),
        n(&t.from_tier),
        n(&t.extended),
        n(&t.whole),
        n(&t.ends),
        n(&t.refused),
        n(&t.starved),
        n(&t.shortened),
        n(&t.failed_restores),
        n(&t.aborted_spills),
        n(&t.evictions),
        n(&t.complete),
        n(&t.clean_restarts),
        n(&t.crashes),
        n(&t.device_failures),
        n(&t.drive_failures),
        n(&t.failed_checks),
        n(&t.in_doubt)
    );
    if histories >= HISTORIES {
        for (what, c, least) in [
            ("requests", &t.requests, 10 * histories),
            ("requests that resumed from RAM", &t.from_ram, 2 * histories),
            ("requests that resumed from the drive", &t.from_drive, histories),
            ("requests that resumed from the RAM tier", &t.from_tier, histories / 10),
            ("restores on top of a prefix in RAM", &t.extended, histories / 10),
            ("restores to the end of the very prompt", &t.whole, histories / 15),
            ("restores to the end of another prompt", &t.ends, histories / 10),
            ("requests refused for want of memory", &t.refused, histories / 20),
            ("requests ended for want of memory", &t.starved, histories / 4),
            ("restores that damage shortened", &t.shortened, histories / 20),
            ("failed restores", &t.failed_restores, histories / 10),
            ("aborted spills", &t.aborted_spills, histories / 4),
            ("runs that evicted", &t.evictions, histories / 4),
            ("restore points checked after idle work", &t.complete, 4 * histories),
            ("clean restarts", &t.clean_restarts, histories),
            ("crashes", &t.crashes, histories / 2),
            ("device failures", &t.device_failures, histories / 10),
            ("drive failures", &t.drive_failures, histories / 4),
            ("failed checks", &t.failed_checks, histories / 4),
            ("records in doubt", &t.in_doubt, histories / 2),
        ] {
            assert!(n(c) >= least, "only {} {what} in {histories} histories", n(c));
        }
    }
}

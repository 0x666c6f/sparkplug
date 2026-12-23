//! A filesystem in memory that remembers what a power cut would keep.
//!
//! For every file it holds two contents: what the process sees, and what was durable at the last
//! `sync_data`. For every directory it holds the entries as the process sees them and as they
//! were at the last `sync_dir`, plus the operations in between, in order. A directory is an entry
//! of the one above it like any other: if a power cut takes it, it takes along everything in it,
//! however often that was flushed. A test schedules a
//! crash at the n-th mutating operation; the store then sees every operation fail, and the test
//! takes the [`CrashImage`] and materializes the filesystems a real crash could leave behind:
//! unsynced bytes kept, dropped, torn block by block or replaced by noise, and unsynced directory
//! operations kept, undone, or applied up to some point.
//!
//! A [`Fault`] makes one chosen operation fail instead of happening: a write or a flush, but also a
//! read, an open, a stat or a listing. Those only look, so they are no crash points. After a flush that
//! failed, everybody still reads what was written, and no later flush brings it to the drive: Linux takes
//! such pages for written. Only direct I/O shows what the drive has.
//!
//! A fault fires once. Sectors that have gone bad ([`SimFs::spoil`]) fail every read that touches them,
//! until somebody writes them again.
//!
//! Direct handles check what `O_DIRECT` demands (block-aligned offset, length and buffer), so the
//! simulation also catches I/O the real drive would refuse.
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::format::BLOCK;
use crate::vfs::{DirEntry, OpenOpts, VFile, Vfs};

const B: usize = BLOCK as usize;

/// The kinds of operation. The first eleven change the filesystem, and each one of them is a crash
/// point; the others only look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// Creating one directory. One that is there already takes none.
    CreateDir,
    Create,
    Write,
    Sync,
    SetLen,
    Punch,
    Reserve,
    Rename,
    Remove,
    RemoveDir,
    SyncDir,
    /// Opening a file that exists.
    Open,
    Read,
    /// A file's length or the storage it occupies.
    Stat,
    /// Listing a directory.
    List,
}

impl OpKind {
    /// The operations that only look.
    pub const LOOKS: [OpKind; 4] = [OpKind::Open, OpKind::Read, OpKind::Stat, OpKind::List];
}

/// What happens to bytes written since a file's last `sync_data` when the power goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsynced {
    /// Everything written reached the drive.
    Kept,
    /// Nothing did: every file is as of its last `sync_data`.
    Dropped,
    /// Each changed block independently survived or did not; the length is anywhere in between.
    Torn(u64),
    /// As `Torn`, and a changed block may also hold garbage.
    Noise(u64),
}

/// What happens to creations, renames and removals since a directory's last `sync_dir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirOps {
    Kept,
    Undone,
    /// The first operations, up to a point chosen from the seed, are kept.
    Prefix(u64),
}

/// An error to inject: the `nth` next operation of `kind` on a path containing `path_contains`
/// fails with `error` instead of happening.
#[derive(Clone, Debug)]
pub struct Fault {
    pub kind: OpKind,
    pub path_contains: String,
    pub nth: u64,
    pub error: io::ErrorKind,
}

#[derive(Clone)]
struct FileObj {
    data: Vec<u8>,
    durable: Vec<u8>,
    /// Per block: occupies storage (written and not punched, or reserved, which may be past the end).
    alloc: Vec<bool>,
    /// The blocks that a flush that failed has left in memory only. They get to the drive when somebody writes
    /// them once more.
    stranded: BTreeSet<usize>,
    /// The blocks written since the last flush: the drive may be at any of them when the power goes, also at one
    /// that says the same as before.
    written: BTreeSet<usize>,
    /// The blocks the drive cannot read, and what it answers.
    bad: BTreeMap<usize, io::ErrorKind>,
    modified: u64,
}

impl FileObj {
    fn new(modified: u64) -> FileObj {
        let (stranded, written, bad) = Default::default();
        FileObj { data: vec![], durable: vec![], alloc: vec![], stranded, written, bad, modified }
    }

    /// Fails if a block of `bytes` has gone bad.
    fn readable(&self, bytes: std::ops::Range<usize>) -> io::Result<()> {
        match self.bad.range(bytes.start / B..bytes.end.div_ceil(B)).next() {
            Some((_, error)) => Err(io::Error::new(*error, "a bad sector")),
            None => Ok(()),
        }
    }

    /// The blocks in which the process sees something else than the drive has.
    fn unflushed(&self) -> impl Iterator<Item = usize> + '_ {
        let block = |of: &[u8], i: usize| of.get(i * B..).map(|rest| rest[..rest.len().min(B)].to_vec()).unwrap_or_default();
        (0..self.data.len().div_ceil(B)).filter(move |&i| block(&self.data, i) != block(&self.durable, i))
    }

    fn flush(&mut self) {
        let mut flushed = self.data.clone();
        for &i in &self.stranded {
            let there = i * B..((i + 1) * B).min(flushed.len());
            for at in there {
                flushed[at] = self.durable.get(at).copied().unwrap_or(0);
            }
        }
        self.durable = flushed;
        self.written.clear();
    }

    fn allocated(&self) -> u64 {
        self.alloc.iter().filter(|a| **a).count() as u64 * BLOCK
    }

    fn has(&self, block: usize) -> bool {
        self.alloc.get(block).is_some_and(|a| *a)
    }

    /// Gives storage to `blocks`.
    fn allocate(&mut self, blocks: std::ops::Range<usize>) {
        self.alloc.resize(self.alloc.len().max(blocks.end), false);
        self.alloc[blocks].fill(true);
    }
}

#[derive(Clone, Debug)]
enum DirOp {
    CreateDir(PathBuf),
    RemoveDir(PathBuf),
    Create(PathBuf, usize),
    Rename(PathBuf, PathBuf, usize),
    Remove(PathBuf),
}

impl DirOp {
    fn dir(&self) -> &Path {
        let p = match self {
            DirOp::CreateDir(p) | DirOp::RemoveDir(p) | DirOp::Create(p, _) | DirOp::Remove(p) | DirOp::Rename(_, p, _) => p,
        };
        p.parent().unwrap_or(Path::new(""))
    }

    fn apply(&self, dirs: &mut BTreeSet<PathBuf>, names: &mut BTreeMap<PathBuf, usize>) {
        match self {
            DirOp::CreateDir(p) => {
                dirs.insert(p.clone());
            }
            DirOp::RemoveDir(p) => {
                dirs.remove(p);
            }
            DirOp::Create(p, id) => {
                names.insert(p.clone(), *id);
            }
            DirOp::Rename(from, to, id) => {
                names.remove(from);
                names.insert(to.clone(), *id);
            }
            DirOp::Remove(p) => {
                names.remove(p);
            }
        }
    }
}

#[derive(Clone, Default)]
struct Tree {
    files: Vec<FileObj>,
    names: BTreeMap<PathBuf, usize>,
    /// The entries of every directory that its last `sync_dir` found. Whether they can be reached after a
    /// power cut is a question of the directories above them.
    durable_names: BTreeMap<PathBuf, usize>,
    dirs: BTreeSet<PathBuf>,
    durable_dirs: BTreeSet<PathBuf>,
    /// Directory operations not yet covered by a `sync_dir`, oldest first.
    journal: Vec<DirOp>,
}

/// Whether every directory above `path` is one of `dirs`.
fn reachable(path: &Path, dirs: &BTreeSet<PathBuf>) -> bool {
    path.ancestors().skip(1).filter(|a| !a.as_os_str().is_empty()).all(|a| dirs.contains(a))
}

struct Inner {
    tree: Tree,
    /// File ids with an exclusive lock, and the handle holding each.
    locks: BTreeMap<usize, u64>,
    next_handle: u64,
    ops: u64,
    reads: u64,
    trace: Vec<(OpKind, String)>,
    crash_at: Option<u64>,
    crashed: Option<CrashImage>,
    faults: Vec<Fault>,
    capacity: Option<u64>,
    quota: bool,
    /// Somebody else, who strikes before one in so many operations.
    rival: Option<(Rng, u64)>,
    /// The least that `free_bytes` has said since [`SimFs::set_late`].
    shown: Option<u64>,
    punch_supported: bool,
    reserve_supported: bool,
    direct_supported: bool,
    clock: u64,
}

/// The filesystem as a crash at one instant found it.
#[derive(Clone)]
pub struct CrashImage {
    tree: Tree,
    /// Mutating operations that had completed.
    pub ops: u64,
    /// The operation the crash prevented, if it was scheduled rather than taken with [`SimFs::image`].
    pub interrupted: Option<(OpKind, String)>,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            (self.next() >> 11) % n
        }
    }
}

impl CrashImage {
    /// One filesystem this crash could have left, ready to be opened.
    pub fn materialize(&self, bytes: Unsynced, dirs: DirOps) -> SimFs {
        let (mut there, mut names) = match dirs {
            DirOps::Kept => (self.tree.dirs.clone(), self.tree.names.clone()),
            DirOps::Undone | DirOps::Prefix(_) => (self.tree.durable_dirs.clone(), self.tree.durable_names.clone()),
        };
        if let DirOps::Prefix(seed) = dirs {
            let keep = Rng::new(seed).below(self.tree.journal.len() as u64 + 1) as usize;
            for op in &self.tree.journal[..keep] {
                op.apply(&mut there, &mut names);
            }
        }
        let all = there.clone();
        there.retain(|d| reachable(d, &all));
        names.retain(|p, _| reachable(p, &there));
        let mut files = Vec::with_capacity(self.tree.files.len());
        for (id, f) in self.tree.files.iter().enumerate() {
            let content = match bytes {
                Unsynced::Kept => f.data.clone(),
                Unsynced::Dropped => f.durable.clone(),
                Unsynced::Torn(seed) => tear(f, &mut Rng::new(seed ^ (id as u64) << 32), false),
                Unsynced::Noise(seed) => tear(f, &mut Rng::new(seed ^ (id as u64) << 32), true),
            };
            let alloc = content.chunks(B).map(|b| b.iter().any(|&x| x != 0)).collect();
            files.push(FileObj { durable: content.clone(), data: content, alloc, bad: f.bad.clone(), ..FileObj::new(f.modified) });
        }
        let tree = Tree { files, durable_names: names.clone(), names, durable_dirs: there.clone(), dirs: there, journal: vec![] };
        SimFs::from_tree(tree)
    }

    /// The crash states the recovery tests open: every combination of the deterministic choices,
    /// and `random` seeded ones.
    pub fn variants(&self, random: u64) -> Vec<(Unsynced, DirOps)> {
        let mut v = vec![];
        for b in [Unsynced::Kept, Unsynced::Dropped] {
            for d in [DirOps::Kept, DirOps::Undone] {
                v.push((b, d));
            }
        }
        for s in 0..random {
            let seed = self.ops.wrapping_mul(1_000_003).wrapping_add(s);
            v.push((Unsynced::Torn(seed), DirOps::Kept));
            v.push((Unsynced::Noise(seed), DirOps::Prefix(seed)));
            v.push((Unsynced::Torn(seed), DirOps::Undone));
        }
        v
    }
}

/// A file after a crash with some of its unsynced blocks lost.
fn tear(f: &FileObj, rng: &mut Rng, noise: bool) -> Vec<u8> {
    let (old, new) = (&f.durable, &f.data);
    let (lo, hi) = (old.len().min(new.len()), old.len().max(new.len()));
    let len = match rng.below(3) {
        0 => old.len(),
        1 => new.len(),
        _ => (lo + rng.below((hi - lo) as u64 + 1) as usize).min(hi),
    };
    let block = |src: &Vec<u8>, i: usize| -> Vec<u8> {
        let mut b = vec![0u8; B];
        if i * B < src.len() {
            let end = ((i + 1) * B).min(src.len());
            b[..end - i * B].copy_from_slice(&src[i * B..end]);
        }
        b
    };
    let mut out = Vec::with_capacity(len);
    for i in 0..len.div_ceil(B) {
        let (o, n) = (block(old, i), block(new, i));
        let pick = if o == n && !(noise && f.written.contains(&i)) {
            o
        } else {
            match rng.below(if noise { 3 } else { 2 }) {
                0 => o,
                1 => n,
                _ => (0..B).map(|_| rng.next() as u8).collect(),
            }
        };
        out.extend_from_slice(&pick);
    }
    out.truncate(len);
    out
}

/// The simulated filesystem. Clones share one state.
#[derive(Clone)]
pub struct SimFs {
    inner: Arc<Mutex<Inner>>,
}

impl Default for SimFs {
    fn default() -> Self {
        SimFs::new()
    }
}

fn crashed() -> io::Error {
    io::Error::other("simulated crash: the filesystem is gone")
}

fn full_up(quota: bool) -> io::Error {
    if quota {
        return io::Error::new(io::ErrorKind::QuotaExceeded, "the quota of the simulated filesystem is used up");
    }
    io::Error::new(io::ErrorKind::StorageFull, "the simulated filesystem is full")
}

impl SimFs {
    /// A filesystem with nothing but its root directory.
    pub fn new() -> SimFs {
        SimFs::with_dir(Path::new("/"))
    }

    /// A filesystem on which `dir` has been for long: it and what is above it is durable.
    pub fn with_dir(dir: &Path) -> SimFs {
        let dirs: BTreeSet<PathBuf> = dir.ancestors().map(Path::to_path_buf).collect();
        SimFs::from_tree(Tree { durable_dirs: dirs.clone(), dirs, ..Tree::default() })
    }

    /// The filesystem of `image` as a process that starts now finds it when only the last process
    /// went and not the power: every byte is there, and what was not flushed still is not.
    pub fn resume(image: &CrashImage) -> SimFs {
        SimFs::from_tree(image.tree.clone())
    }

    fn from_tree(tree: Tree) -> SimFs {
        let inner = Inner {
            tree,
            locks: BTreeMap::new(),
            next_handle: 1,
            ops: 0,
            reads: 0,
            trace: vec![],
            crash_at: None,
            crashed: None,
            faults: vec![],
            capacity: None,
            quota: false,
            rival: None,
            shown: None,
            punch_supported: true,
            reserve_supported: true,
            direct_supported: true,
            clock: 1,
        };
        SimFs { inner: Arc::new(Mutex::new(inner)) }
    }

    /// Crashes instead of executing the mutating operation number `op` (0-based, counted from now
    /// on top of the operations already done).
    pub fn crash_at(&self, op: u64) {
        let mut g = self.inner.lock().unwrap();
        g.crash_at = Some(g.ops + op);
    }

    /// Cancels a scheduled crash that has not happened.
    pub fn cancel_crash(&self) {
        self.inner.lock().unwrap().crash_at = None;
    }

    /// Mutating operations executed so far.
    pub fn ops(&self) -> u64 {
        self.inner.lock().unwrap().ops
    }

    /// File reads executed so far.
    pub fn reads(&self) -> u64 {
        self.inner.lock().unwrap().reads
    }

    /// The executed mutating operations, in order.
    pub fn trace(&self) -> Vec<(OpKind, String)> {
        self.inner.lock().unwrap().trace.clone()
    }

    pub fn has_crashed(&self) -> bool {
        self.inner.lock().unwrap().crashed.is_some()
    }

    /// The image of the scheduled crash, once it happened.
    pub fn crash_image(&self) -> Option<CrashImage> {
        self.inner.lock().unwrap().crashed.clone()
    }

    /// The image a crash at this instant would leave (the filesystem keeps running).
    pub fn image(&self) -> CrashImage {
        let g = self.inner.lock().unwrap();
        CrashImage { tree: g.tree.clone(), ops: g.ops, interrupted: None }
    }

    pub fn inject(&self, fault: Fault) {
        self.inner.lock().unwrap().faults.push(fault);
    }

    /// Injected faults that have not fired.
    pub fn pending_faults(&self) -> usize {
        self.inner.lock().unwrap().faults.len()
    }

    /// Forgets the injected faults that have not fired. Returns how many there were.
    pub fn clear_faults(&self) -> usize {
        std::mem::take(&mut self.inner.lock().unwrap().faults).len()
    }

    /// Forgets the injected faults of `kind` that have not fired. Returns whether there were any.
    pub fn forget_faults(&self, kind: OpKind) -> bool {
        let faults = &mut self.inner.lock().unwrap().faults;
        let before = faults.len();
        faults.retain(|f| f.kind != kind);
        faults.len() < before
    }

    /// Total bytes the filesystem can hold; `free_bytes` is what is left of it, and a write that needs more fails with
    /// as much of it done as there was room for.
    pub fn set_capacity(&self, bytes: u64) {
        self.inner.lock().unwrap().capacity = Some(bytes);
    }

    /// Whether that limit is a quota: then `free_bytes` knows nothing of it, and what goes beyond it fails with another
    /// error.
    pub fn set_quota(&self, yes: bool) {
        self.inner.lock().unwrap().quota = yes;
    }

    /// Whether `free_bytes` leaves out what is given back from now on, as a filesystem does that counts it at its next
    /// commit. A write finds it there all the same.
    pub fn set_late(&self, yes: bool) {
        self.inner.lock().unwrap().shown = yes.then_some(u64::MAX);
    }

    /// Somebody else takes all that is left.
    pub fn fill(&self) {
        let mut g = self.inner.lock().unwrap();
        g.capacity = Some(g.used());
    }

    /// Somebody else goes on writing: before one in `n` operations that change something, by chance, they take all that is
    /// left. With an `n` of 0 they have stopped.
    pub fn set_rival(&self, seed: u64, n: u64) {
        self.inner.lock().unwrap().rival = (n > 0).then(|| (Rng::new(seed), n));
    }

    /// Whether `punch` and `reserve` work (a filesystem without them answers `Ok(false)`).
    pub fn set_punch_supported(&self, yes: bool) {
        let mut g = self.inner.lock().unwrap();
        (g.punch_supported, g.reserve_supported) = (yes, yes);
    }

    /// Whether `reserve` works, whatever `punch` does: FAT has the one and not the other.
    pub fn set_reserve_supported(&self, yes: bool) {
        self.inner.lock().unwrap().reserve_supported = yes;
    }

    /// Whether there is direct I/O. Without it every handle is a buffered one, and nobody can tell what the drive has.
    pub fn set_direct_supported(&self, yes: bool) {
        self.inner.lock().unwrap().direct_supported = yes;
    }

    /// The current bytes of a file (tests corrupt and inspect files through this and [`SimFs::overwrite`]).
    pub fn read_file(&self, path: &Path) -> Option<Vec<u8>> {
        let g = self.inner.lock().unwrap();
        g.tree.names.get(path).map(|&id| g.tree.files[id].data.clone())
    }

    /// Replaces a file's bytes behind the store's back, durably (bit rot, a lost write, an edit). Sectors that
    /// have gone bad stay as they are.
    pub fn overwrite(&self, path: &Path, bytes: Vec<u8>) {
        let mut g = self.inner.lock().unwrap();
        let id = *g.tree.names.get(path).expect("overwrite of a file that does not exist");
        let f = &mut g.tree.files[id];
        f.alloc = bytes.chunks(B).map(|b| b.iter().any(|&x| x != 0)).collect();
        f.durable = bytes.clone();
        f.data = bytes;
        f.stranded.clear();
        f.written.clear();
    }

    /// The sectors that hold `bytes` of a file go bad: from now on every read that touches one of them fails with
    /// `error`, until they are written again or punched.
    pub fn spoil(&self, path: &Path, bytes: std::ops::Range<u64>, error: io::ErrorKind) {
        let mut g = self.inner.lock().unwrap();
        let id = *g.tree.names.get(path).expect("bad sectors in a file that does not exist");
        let blocks = bytes.start as usize / B..(bytes.end as usize).div_ceil(B);
        g.tree.files[id].bad.extend(blocks.map(|i| (i, error)));
    }

    /// Storage occupied by every file under `dir`.
    pub fn allocated_under(&self, dir: &Path) -> u64 {
        let g = self.inner.lock().unwrap();
        g.tree.names.iter().filter(|(p, _)| p.starts_with(dir)).map(|(_, &id)| g.tree.files[id].allocated()).sum()
    }
}

impl Inner {
    /// Accounts for one mutating operation: the scheduled crash, an injected fault, or go ahead.
    fn begin(&mut self, kind: OpKind, path: &Path) -> io::Result<()> {
        if self.crashed.is_some() {
            return Err(crashed());
        }
        let name = path.to_string_lossy().into_owned();
        if self.crash_at == Some(self.ops) {
            self.crashed = Some(CrashImage { tree: self.tree.clone(), ops: self.ops, interrupted: Some((kind, name)) });
            return Err(crashed());
        }
        self.fault(kind, &name)?;
        self.ops += 1;
        self.clock += 1;
        self.trace.push((kind, name));
        if self.rival.as_mut().is_some_and(|(rng, n)| rng.below(*n) == 0) {
            self.capacity = Some(self.used());
        }
        Ok(())
    }

    /// Accounts for one operation that only looks: an injected fault, or go ahead.
    fn look(&mut self, kind: OpKind, path: impl FnOnce(&Inner) -> PathBuf) -> io::Result<()> {
        self.alive()?;
        if !self.faults.is_empty() {
            let name = path(self).to_string_lossy().into_owned();
            self.fault(kind, &name)?;
        }
        self.reads += (kind == OpKind::Read) as u64;
        Ok(())
    }

    /// Fails if an injected fault is due.
    fn fault(&mut self, kind: OpKind, name: &str) -> io::Result<()> {
        if let Some(i) = self.faults.iter().position(|f| f.kind == kind && name.contains(&f.path_contains)) {
            if self.faults[i].nth == 0 {
                let f = self.faults.remove(i);
                return Err(io::Error::new(f.error, "injected fault"));
            }
            self.faults[i].nth -= 1;
        }
        Ok(())
    }

    fn alive(&self) -> io::Result<()> {
        if self.crashed.is_some() {
            Err(crashed())
        } else {
            Ok(())
        }
    }

    fn used(&self) -> u64 {
        self.tree.names.values().map(|&id| self.tree.files[id].allocated()).sum()
    }

    /// Bytes that are left.
    fn free(&self) -> u64 {
        self.capacity.map_or(u64::MAX / 4, |c| c.saturating_sub(self.used()))
    }

    fn path_of(&self, id: usize) -> PathBuf {
        self.tree.names.iter().find(|(_, &i)| i == id).map(|(p, _)| p.clone()).unwrap_or_else(|| PathBuf::from(format!("<unlinked #{id}>")))
    }
}

impl Vfs for SimFs {
    fn create_dir_all(&self, dir: &Path) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        let missing: Vec<&Path> = dir.ancestors().filter(|a| !a.as_os_str().is_empty() && !g.tree.dirs.contains(*a)).collect();
        for d in missing.into_iter().rev() {
            g.begin(OpKind::CreateDir, d)?;
            g.tree.dirs.insert(d.to_path_buf());
            g.tree.journal.push(DirOp::CreateDir(d.to_path_buf()));
        }
        Ok(())
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<DirEntry>> {
        let mut g = self.inner.lock().unwrap();
        g.look(OpKind::List, |_| dir.to_path_buf())?;
        if !g.tree.dirs.contains(dir) {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no such directory"));
        }
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        let mut out: Vec<DirEntry> = g
            .tree
            .dirs
            .iter()
            .filter(|d| d.parent() == Some(dir))
            .map(|d| DirEntry { name: name(d), is_dir: true, len: 0, allocated: 0, modified: 0 })
            .collect();
        for (p, &id) in g.tree.names.iter().filter(|(p, _)| p.parent() == Some(dir)) {
            let f = &g.tree.files[id];
            out.push(DirEntry { name: name(p), is_dir: false, len: f.data.len() as u64, allocated: f.allocated(), modified: f.modified });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    fn open(&self, path: &Path, opts: OpenOpts) -> io::Result<Arc<dyn VFile>> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        let id = match g.tree.names.get(path).copied() {
            Some(id) => {
                g.look(OpKind::Open, |_| path.to_path_buf())?;
                id
            }
            None if opts.create => {
                if !path.parent().is_some_and(|d| g.tree.dirs.contains(d)) {
                    return Err(io::Error::new(io::ErrorKind::NotFound, "no such directory"));
                }
                g.begin(OpKind::Create, path)?;
                let id = g.tree.files.len();
                let modified = g.clock;
                g.tree.files.push(FileObj::new(modified));
                g.tree.names.insert(path.to_path_buf(), id);
                g.tree.journal.push(DirOp::Create(path.to_path_buf(), id));
                id
            }
            None => return Err(io::Error::new(io::ErrorKind::NotFound, "no such file")),
        };
        let handle = g.next_handle;
        g.next_handle += 1;
        let direct = opts.direct && g.direct_supported;
        Ok(Arc::new(SimFile { fs: self.inner.clone(), id, handle, direct, writable: opts.write }))
    }

    fn on_drive(&self, path: &Path, offset: u64, bytes: &[u8]) -> io::Result<Option<bool>> {
        let mut g = self.inner.lock().unwrap();
        g.look(OpKind::Read, |_| path.to_path_buf())?;
        let Some(&id) = g.tree.names.get(path) else { return Err(io::Error::new(io::ErrorKind::NotFound, "no such file")) };
        if !g.direct_supported {
            return Ok(None);
        }
        let f = &g.tree.files[id];
        let there = |at: usize| if f.stranded.contains(&(at / B)) { f.durable.get(at) } else { f.data.get(at) };
        let start = offset as usize;
        f.readable(start..start + bytes.len())?;
        Ok(Some(bytes.iter().enumerate().all(|(i, byte)| there(start + i) == Some(byte))))
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        let Some(&id) = g.tree.names.get(from) else { return Err(io::Error::new(io::ErrorKind::NotFound, "rename of a missing file")) };
        g.begin(OpKind::Rename, to)?;
        g.tree.names.remove(from);
        g.tree.names.insert(to.to_path_buf(), id);
        g.tree.journal.push(DirOp::Rename(from.to_path_buf(), to.to_path_buf(), id));
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        if !g.tree.names.contains_key(path) {
            return Err(io::Error::new(io::ErrorKind::NotFound, "remove of a missing file"));
        }
        g.begin(OpKind::Remove, path)?;
        g.tree.names.remove(path);
        g.tree.journal.push(DirOp::Remove(path.to_path_buf()));
        Ok(())
    }

    fn remove_dir(&self, dir: &Path) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        if g.tree.names.keys().any(|p| p.parent() == Some(dir)) || g.tree.dirs.iter().any(|d| d.parent() == Some(dir)) {
            return Err(io::Error::new(io::ErrorKind::DirectoryNotEmpty, "directory not empty"));
        }
        g.begin(OpKind::RemoveDir, dir)?;
        g.tree.dirs.remove(dir);
        g.tree.journal.push(DirOp::RemoveDir(dir.to_path_buf()));
        Ok(())
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        if !g.tree.dirs.contains(dir) {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no such directory"));
        }
        g.begin(OpKind::SyncDir, dir)?;
        let t = &mut g.tree;
        t.durable_names.retain(|p, _| p.parent() != Some(dir));
        for (p, &id) in t.names.iter().filter(|(p, _)| p.parent() == Some(dir)) {
            t.durable_names.insert(p.clone(), id);
        }
        t.durable_dirs.retain(|d| d.parent() != Some(dir));
        t.durable_dirs.extend(t.dirs.iter().filter(|d| d.parent() == Some(dir)).cloned());
        t.journal.retain(|op| op.dir() != dir);
        Ok(())
    }

    fn free_bytes(&self, _dir: &Path) -> io::Result<u64> {
        let mut g = self.inner.lock().unwrap();
        g.alive()?;
        let free = if g.quota { u64::MAX / 4 } else { g.free() };
        g.shown = g.shown.map(|shown| shown.min(free));
        Ok(g.shown.unwrap_or(free))
    }
}

struct SimFile {
    fs: Arc<Mutex<Inner>>,
    id: usize,
    handle: u64,
    direct: bool,
    writable: bool,
}

impl SimFile {
    /// What `O_DIRECT` requires of a transfer.
    fn check_direct(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        if self.direct && (offset % BLOCK != 0 || buf.len() % B != 0 || buf.as_ptr() as usize % B != 0) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "direct I/O needs a block-aligned offset, length and buffer"));
        }
        Ok(())
    }
}

impl VFile for SimFile {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let mut g = self.fs.lock().unwrap();
        g.look(OpKind::Read, |g| g.path_of(self.id))?;
        self.check_direct(offset, buf)?;
        let f = &g.tree.files[self.id];
        let (start, end) = (offset as usize, offset as usize + buf.len());
        if end > f.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read past the end of the file"));
        }
        f.readable(start..end)?;
        buf.copy_from_slice(&f.data[start..end]);
        Ok(())
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        let mut g = self.fs.lock().unwrap();
        g.alive()?;
        if !self.writable {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "file is not open for writing"));
        }
        self.check_direct(offset, data)?;
        let path = g.path_of(self.id);
        g.begin(OpKind::Write, &path)?;
        let (clock, quota, mut left) = (g.clock, g.quota, g.free() / BLOCK);
        let f = &mut g.tree.files[self.id];
        let (start, end) = (offset as usize, offset as usize + data.len());
        // The first block that there is no storage for.
        let full = (start / B..end.div_ceil(B)).find(|&i| {
            let new = !f.has(i);
            let none = new && left == 0;
            left -= (new && !none) as u64;
            none
        });
        let done = full.map_or(end, |i| (i * B).max(start));
        if done > start {
            f.data.resize(f.data.len().max(done), 0);
            f.data[start..done].copy_from_slice(&data[..done - start]);
            f.allocate(start / B..done.div_ceil(B));
            f.stranded.retain(|i| !(start / B..done.div_ceil(B)).contains(i));
            f.bad.retain(|i, _| !(start / B..done.div_ceil(B)).contains(i));
            f.written.extend(start / B..done.div_ceil(B));
            f.modified = clock;
        }
        match full {
            Some(_) => Err(full_up(quota)),
            None => Ok(()),
        }
    }

    fn sync_data(&self) -> io::Result<()> {
        let mut g = self.fs.lock().unwrap();
        g.alive()?;
        let path = g.path_of(self.id);
        let begun = g.begin(OpKind::Sync, &path);
        g.alive()?;
        let f = &mut g.tree.files[self.id];
        if begun.is_ok() {
            f.flush();
        } else {
            f.stranded = f.unflushed().collect();
        }
        begun
    }

    fn set_len(&self, len: u64) -> io::Result<()> {
        let mut g = self.fs.lock().unwrap();
        g.alive()?;
        let path = g.path_of(self.id);
        g.begin(OpKind::SetLen, &path)?;
        let f = &mut g.tree.files[self.id];
        f.data.resize(len as usize, 0);
        // What was reserved past the end goes too.
        let blocks = f.data.len().div_ceil(B);
        f.alloc.resize(blocks, false);
        f.stranded.retain(|&i| i < blocks);
        f.bad.retain(|&i, _| i < blocks);
        Ok(())
    }

    fn size(&self) -> io::Result<u64> {
        let mut g = self.fs.lock().unwrap();
        g.look(OpKind::Stat, |g| g.path_of(self.id))?;
        Ok(g.tree.files[self.id].data.len() as u64)
    }

    fn allocated(&self) -> io::Result<u64> {
        let mut g = self.fs.lock().unwrap();
        g.look(OpKind::Stat, |g| g.path_of(self.id))?;
        Ok(g.tree.files[self.id].allocated())
    }

    fn punch(&self, offset: u64, len: u64) -> io::Result<bool> {
        let mut g = self.fs.lock().unwrap();
        g.alive()?;
        if !g.punch_supported {
            return Ok(false);
        }
        let path = g.path_of(self.id);
        g.begin(OpKind::Punch, &path)?;
        let f = &mut g.tree.files[self.id];
        let end = ((offset + len) as usize).min(f.data.len());
        let start = (offset as usize).min(end);
        f.data[start..end].fill(0);
        // Only whole blocks return to the filesystem.
        let (first, last) = (start.div_ceil(B), end / B);
        if first < last {
            f.alloc[first..last].fill(false);
            f.stranded.retain(|i| !(first..last).contains(i));
            f.bad.retain(|i, _| !(first..last).contains(i));
        }
        Ok(true)
    }

    fn reserve(&self, offset: u64, len: u64) -> io::Result<bool> {
        let mut g = self.fs.lock().unwrap();
        g.alive()?;
        if !g.reserve_supported {
            return Ok(false);
        }
        let path = g.path_of(self.id);
        g.begin(OpKind::Reserve, &path)?;
        let (quota, mut left) = (g.quota, g.free() / BLOCK);
        let f = &mut g.tree.files[self.id];
        for i in offset as usize / B..((offset + len) as usize).div_ceil(B) {
            if !f.has(i) {
                // As ext4 does it: what there was room for stays reserved.
                left = left.checked_sub(1).ok_or_else(|| full_up(quota))?;
                f.allocate(i..i + 1);
            }
        }
        Ok(true)
    }

    fn try_lock(&self) -> io::Result<bool> {
        let mut g = self.fs.lock().unwrap();
        g.alive()?;
        match g.locks.get(&self.id) {
            Some(&h) if h != self.handle => Ok(false),
            _ => {
                g.locks.insert(self.id, self.handle);
                Ok(true)
            }
        }
    }

    fn drop_cache(&self, _offset: u64, _len: u64) {}

    fn is_direct(&self) -> bool {
        self.direct
    }
}

impl Drop for SimFile {
    fn drop(&mut self) {
        if let Ok(mut g) = self.fs.lock() {
            if g.locks.get(&self.id) == Some(&self.handle) {
                g.locks.remove(&self.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::AlignedBuf;

    fn fs_with_dir() -> (SimFs, PathBuf) {
        let dir = PathBuf::from("/c/ns");
        (SimFs::with_dir(&dir), dir)
    }

    /// Flushing a directory says nothing about the entry it has in the one above it.
    #[test]
    fn a_new_directory_can_vanish_with_all_that_was_flushed_in_it() {
        let (fs, above) = fs_with_dir();
        let (new, dir) = (above.join("new"), above.join("new/dir"));
        let ops = fs.ops();
        fs.create_dir_all(&dir).unwrap();
        fs.create_dir_all(&dir).unwrap();
        assert_eq!((fs.ops() - ops, fs.trace().last().unwrap().0), (2, OpKind::CreateDir), "one for each that was missing");
        let f = fs.open(&dir.join("f"), OpenOpts::CREATE).unwrap();
        f.write_at(0, b"flushed").unwrap();
        f.sync_data().unwrap();
        fs.sync_dir(&dir).unwrap();
        let after = |dirs| {
            let fs = fs.image().materialize(Unsynced::Dropped, dirs);
            (fs.list(&new).is_ok(), fs.list(&dir).is_ok(), fs.read_file(&dir.join("f")).is_some())
        };
        assert_eq!((after(DirOps::Kept), after(DirOps::Undone)), ((true, true, true), (false, false, false)));
        // The journal has the two directories, and a crash keeps none, one or both.
        let some: BTreeSet<_> = (0..64).map(|seed| after(DirOps::Prefix(seed))).collect();
        assert_eq!(some, BTreeSet::from([(false, false, false), (true, false, false), (true, true, true)]));
        // The lower one is safe, and cannot be reached without the upper one.
        fs.sync_dir(&new).unwrap();
        assert_eq!(after(DirOps::Undone), (false, false, false));
        fs.sync_dir(&above).unwrap();
        assert_eq!(after(DirOps::Undone), (true, true, true));
        // A removal that was not flushed can be undone as well, and with it that of what was inside.
        fs.remove_file(&dir.join("f")).unwrap();
        fs.remove_dir(&dir).unwrap();
        assert_eq!((after(DirOps::Kept), after(DirOps::Undone)), ((true, false, false), (true, true, true)));
        fs.sync_dir(&new).unwrap();
        assert_eq!(after(DirOps::Undone), (true, false, false));
        assert_eq!(fs.sync_dir(&dir).unwrap_err().kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn unsynced_bytes_survive_a_crash_only_if_kept() {
        let (fs, dir) = fs_with_dir();
        let f = fs.open(&dir.join("m"), OpenOpts::CREATE).unwrap();
        f.write_at(0, b"durable!").unwrap();
        f.sync_data().unwrap();
        fs.sync_dir(&dir).unwrap();
        f.write_at(8, b" volatile").unwrap();
        let image = fs.image();
        let kept = image.materialize(Unsynced::Kept, DirOps::Kept);
        assert_eq!(kept.read_file(&dir.join("m")).unwrap(), b"durable! volatile");
        let dropped = image.materialize(Unsynced::Dropped, DirOps::Kept);
        assert_eq!(dropped.read_file(&dir.join("m")).unwrap(), b"durable!");
        // The running filesystem is unaffected by taking an image.
        assert_eq!(fs.read_file(&dir.join("m")).unwrap(), b"durable! volatile");
    }

    #[test]
    fn a_file_whose_directory_entry_was_never_synced_can_vanish_and_a_removed_one_can_return() {
        let (fs, dir) = fs_with_dir();
        let old = fs.open(&dir.join("old"), OpenOpts::CREATE).unwrap();
        old.write_at(0, b"old").unwrap();
        old.sync_data().unwrap();
        fs.sync_dir(&dir).unwrap();
        let new = fs.open(&dir.join("new.tmp"), OpenOpts::CREATE).unwrap();
        new.write_at(0, b"new").unwrap();
        new.sync_data().unwrap();
        fs.rename(&dir.join("new.tmp"), &dir.join("new")).unwrap();
        fs.remove_file(&dir.join("old")).unwrap();
        let image = fs.image();
        let names = |fs: &SimFs| fs.list(&dir).unwrap().into_iter().map(|e| e.name).collect::<Vec<_>>();
        assert_eq!(names(&image.materialize(Unsynced::Kept, DirOps::Kept)), ["new"]);
        let undone = image.materialize(Unsynced::Kept, DirOps::Undone);
        assert_eq!(names(&undone), ["old"]);
        assert_eq!(undone.read_file(&dir.join("old")).unwrap(), b"old");
        // Some prefix of create, rename, remove: every seed gives one of the four consistent states.
        let mut seen = BTreeSet::new();
        for seed in 0..64 {
            seen.insert(names(&image.materialize(Unsynced::Kept, DirOps::Prefix(seed))));
        }
        let want: BTreeSet<Vec<String>> =
            [vec!["old"], vec!["new.tmp", "old"], vec!["new", "old"], vec!["new"]].iter().map(|v| v.iter().map(|s| s.to_string()).collect()).collect();
        assert_eq!(seen, want);
        // After sync_dir nothing can be undone.
        fs.sync_dir(&dir).unwrap();
        assert_eq!(names(&fs.image().materialize(Unsynced::Dropped, DirOps::Undone)), ["new"]);
    }

    #[test]
    fn a_scheduled_crash_stops_the_operation_and_everything_after_it() {
        let (fs, dir) = fs_with_dir();
        let f = fs.open(&dir.join("a"), OpenOpts::CREATE).unwrap();
        f.write_at(0, b"one").unwrap();
        assert_eq!(fs.ops(), 2);
        fs.crash_at(1);
        f.write_at(3, b"two").unwrap();
        assert!(f.write_at(6, b"three").is_err(), "the crash point");
        assert!(fs.has_crashed());
        assert!(f.read_at(0, &mut [0u8; 3]).is_err());
        assert!(fs.open(&dir.join("a"), OpenOpts::READ).is_err());
        assert!(fs.list(&dir).is_err());
        let image = fs.crash_image().unwrap();
        assert_eq!(image.ops, 3);
        assert_eq!(image.interrupted.as_ref().unwrap().0, OpKind::Write);
        let after = image.materialize(Unsynced::Kept, DirOps::Kept);
        assert_eq!(after.read_file(&dir.join("a")).unwrap(), b"onetwo");
        assert_eq!(fs.trace().len(), 3);
    }

    #[test]
    fn torn_and_noisy_variants_are_deterministic_and_never_touch_synced_blocks() {
        let (fs, dir) = fs_with_dir();
        let f = fs.open(&dir.join("seg"), OpenOpts::CREATE.direct(true)).unwrap();
        let mut a = AlignedBuf::new(4 * B);
        a.fill(0x11);
        f.write_at(0, &a).unwrap();
        f.sync_data().unwrap();
        fs.sync_dir(&dir).unwrap();
        let mut b = AlignedBuf::new(8 * B);
        b.fill(0x22);
        f.write_at(4 * BLOCK, &b).unwrap();
        let image = fs.image();
        let mut lengths = BTreeSet::new();
        for seed in 0..200 {
            for bytes in [Unsynced::Torn(seed), Unsynced::Noise(seed)] {
                let got = image.materialize(bytes, DirOps::Kept).read_file(&dir.join("seg")).unwrap();
                assert_eq!(got, image.materialize(bytes, DirOps::Kept).read_file(&dir.join("seg")).unwrap(), "same seed, same file");
                assert!(got.len() >= 4 * B && got.len() <= 12 * B);
                assert!(got[..4 * B].iter().all(|&x| x == 0x11), "synced blocks are intact");
                for blk in got[4 * B..].chunks(B) {
                    let uniform = |v: u8| blk.iter().all(|&x| x == v);
                    assert!(uniform(0x22) || uniform(0) || matches!(bytes, Unsynced::Noise(_)));
                }
                lengths.insert(got.len());
            }
        }
        assert!(lengths.len() > 3, "the length is torn too");
    }

    #[test]
    fn direct_handles_refuse_unaligned_transfers() {
        let (fs, dir) = fs_with_dir();
        let f = fs.open(&dir.join("seg"), OpenOpts::CREATE.direct(true)).unwrap();
        let buf = AlignedBuf::new(2 * B);
        assert!(f.write_at(0, &buf).is_ok());
        assert!(f.write_at(512, &buf).is_err(), "offset");
        assert!(f.write_at(0, &buf[..B + 1]).is_err(), "length");
        assert!(f.write_at(0, &buf[1..B + 1]).is_err(), "buffer address");
        let ro = fs.open(&dir.join("seg"), OpenOpts::READ).unwrap();
        assert!(ro.write_at(0, b"x").is_err());
    }

    #[test]
    fn punching_frees_whole_blocks_and_capacity_counts_what_is_allocated() {
        let (fs, dir) = fs_with_dir();
        fs.set_capacity(100 * BLOCK);
        let f = fs.open(&dir.join("seg"), OpenOpts::CREATE).unwrap();
        f.write_at(0, &vec![9u8; 10 * B]).unwrap();
        assert_eq!(f.allocated().unwrap(), 10 * BLOCK);
        assert_eq!(fs.free_bytes(&dir).unwrap(), 90 * BLOCK);
        assert!(f.punch(2 * BLOCK, 3 * BLOCK).unwrap());
        assert_eq!(f.allocated().unwrap(), 7 * BLOCK);
        assert_eq!(f.size().unwrap(), 10 * BLOCK);
        let mut r = vec![1u8; 3 * B];
        f.read_at(2 * BLOCK, &mut r).unwrap();
        assert!(r.iter().all(|&x| x == 0));
        fs.set_punch_supported(false);
        assert!(!f.punch(0, BLOCK).unwrap());
        assert_eq!(f.allocated().unwrap(), 7 * BLOCK);
        assert_eq!(fs.allocated_under(&dir), 7 * BLOCK);
    }

    #[test]
    fn a_rival_takes_what_comes_free() {
        let (fs, dir) = fs_with_dir();
        let f = fs.open(&dir.join("seg"), OpenOpts::CREATE).unwrap();
        f.write_at(0, &[1; 4 * B]).unwrap();
        fs.set_capacity(10 * BLOCK);
        fs.set_rival(1, 1);
        assert_eq!(f.write_at(4 * BLOCK, &[1; B]).unwrap_err().kind(), io::ErrorKind::StorageFull);
        assert!(f.punch(0, BLOCK).unwrap());
        assert_eq!(fs.free_bytes(&dir).unwrap(), BLOCK, "it takes that with the next operation");
        assert_eq!(f.reserve(4 * BLOCK, BLOCK).unwrap_err().kind(), io::ErrorKind::StorageFull);
        fs.set_rival(0, 0);
        assert!(f.punch(BLOCK, BLOCK).unwrap());
        f.write_at(4 * BLOCK, &[1; B]).unwrap();
    }

    #[test]
    fn a_quota_and_storage_that_comes_back_late_do_not_show_in_what_is_free() {
        let (fs, dir) = fs_with_dir();
        fs.set_capacity(10 * BLOCK);
        let f = fs.open(&dir.join("seg"), OpenOpts::CREATE).unwrap();
        f.write_at(0, &[1; 8 * B]).unwrap();
        fs.set_late(true);
        assert_eq!(fs.free_bytes(&dir).unwrap(), 2 * BLOCK);
        assert!(f.punch(0, 4 * BLOCK).unwrap());
        assert_eq!(fs.free_bytes(&dir).unwrap(), 2 * BLOCK, "it does not show yet");
        f.write_at(8 * BLOCK, &[2; 6 * B]).unwrap();
        assert_eq!(fs.free_bytes(&dir).unwrap(), 0);
        fs.set_late(false);
        assert_eq!(fs.free_bytes(&dir).unwrap(), 0, "and all of it is used again");
        assert!(f.punch(4 * BLOCK, BLOCK).unwrap());
        assert_eq!(fs.free_bytes(&dir).unwrap(), BLOCK);

        fs.set_quota(true);
        assert!(fs.free_bytes(&dir).unwrap() > 1 << 40, "nobody asks the quota");
        let error = f.write_at(14 * BLOCK, &[3; 2 * B]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::QuotaExceeded);
        assert_eq!(f.size().unwrap(), 15 * BLOCK, "with as much of it done as there was room for");
        assert_eq!(f.reserve(16 * BLOCK, BLOCK).unwrap_err().kind(), io::ErrorKind::QuotaExceeded);
    }

    #[test]
    fn locks_exclude_other_handles_and_faults_fire_once() {
        let (fs, dir) = fs_with_dir();
        let a = fs.open(&dir.join("LOCK"), OpenOpts::CREATE).unwrap();
        let b = fs.open(&dir.join("LOCK"), OpenOpts::CREATE).unwrap();
        assert!(a.try_lock().unwrap());
        assert!(a.try_lock().unwrap(), "re-locking one's own lock is fine");
        assert!(!b.try_lock().unwrap());
        drop(a);
        assert!(b.try_lock().unwrap());

        fs.inject(Fault { kind: OpKind::Sync, path_contains: "MAN".into(), nth: 1, error: io::ErrorKind::StorageFull });
        let m = fs.open(&dir.join("MANIFEST-1"), OpenOpts::CREATE).unwrap();
        assert!(m.sync_data().is_ok(), "the first matching operation passes");
        assert!(b.sync_data().is_ok(), "other files are not affected");
        assert_eq!(m.sync_data().unwrap_err().kind(), io::ErrorKind::StorageFull);
        assert!(m.sync_data().is_ok(), "a fault fires once");
    }

    #[test]
    fn after_a_flush_that_failed_only_a_new_write_gets_to_the_drive() {
        let (fs, dir) = fs_with_dir();
        let path = dir.join("m");
        let f = fs.open(&path, OpenOpts::CREATE).unwrap();
        f.write_at(0, &[1; 3 * B]).unwrap();
        f.sync_data().unwrap();
        fs.sync_dir(&dir).unwrap();
        f.write_at(BLOCK, &[2; 3 * B]).unwrap();
        fs.inject(Fault { kind: OpKind::Sync, path_contains: "m".into(), nth: 0, error: io::ErrorKind::Other });
        assert!(f.sync_data().is_err());
        f.write_at(BLOCK, &[3; 1]).unwrap();
        f.sync_data().unwrap();
        // Of the four blocks the second was written again, and the last was never there.
        let blocks = |fs: &SimFs| fs.read_file(&path).unwrap().chunks(B).map(|b| (b[0], b[1])).collect::<Vec<_>>();
        assert_eq!(blocks(&fs), [(1, 1), (3, 2), (2, 2), (2, 2)]);
        let on_the_drive = |fs: &SimFs| blocks(&fs.image().materialize(Unsynced::Dropped, DirOps::Undone));
        assert_eq!(on_the_drive(&fs), [(1, 1), (3, 2), (1, 1), (0, 0)]);
        // The next process sees what this one saw, and its flush does as little.
        let next = SimFs::resume(&fs.image());
        let f = next.open(&path, OpenOpts::WRITE).unwrap();
        f.sync_data().unwrap();
        assert_eq!((blocks(&next), on_the_drive(&next)), (blocks(&fs), on_the_drive(&fs)));
        f.punch(2 * BLOCK, BLOCK).unwrap();
        f.write_at(3 * BLOCK, &[4; B]).unwrap();
        f.sync_data().unwrap();
        assert_eq!(on_the_drive(&next), [(1, 1), (3, 2), (0, 0), (4, 4)]);
    }

    #[test]
    fn direct_io_shows_what_the_drive_has() {
        let (fs, dir) = fs_with_dir();
        let path = dir.join("m");
        let f = fs.open(&path, OpenOpts::CREATE).unwrap();
        f.write_at(0, &[1; B + 10]).unwrap();
        f.sync_data().unwrap();
        f.write_at(BLOCK, &[2; B]).unwrap();
        let has = |offset: u64, bytes: &[u8]| fs.on_drive(&path, offset, bytes).unwrap() == Some(true);
        assert!(has(BLOCK, &[2; B]), "whoever asks has it written first");
        fs.inject(Fault { kind: OpKind::Sync, path_contains: "m".into(), nth: 0, error: io::ErrorKind::Other });
        assert!(f.sync_data().is_err());
        assert_eq!(fs.read_file(&path).unwrap()[B..], [2; B]);
        assert_eq!((has(BLOCK, &[2; B]), has(BLOCK, &[1; 10]), has(0, &[1; B])), (false, true, true));
        f.write_at(BLOCK, &[2; B]).unwrap();
        assert_eq!((has(BLOCK, &[2; B]), has(BLOCK, &[2; B + 1])), (true, false));
        assert_eq!(fs.on_drive(&dir.join("another"), 0, &[1]).unwrap_err().kind(), io::ErrorKind::NotFound);
        // A read that fails is no answer, and without direct I/O nobody can tell.
        fs.inject(Fault { kind: OpKind::Read, path_contains: "m".into(), nth: 0, error: io::ErrorKind::Other });
        assert!(fs.on_drive(&path, 0, &[1; B]).is_err() && has(0, &[1; B]));
        fs.set_direct_supported(false);
        assert_eq!(fs.on_drive(&path, 0, &[1; B]).unwrap(), None);
        assert!(!fs.open(&path, OpenOpts::READ.direct(true)).unwrap().is_direct());
    }

    #[test]
    fn a_bad_sector_fails_every_read_that_touches_it_until_it_is_written_again() {
        let (fs, dir) = fs_with_dir();
        let path = dir.join("seg");
        let f = fs.open(&path, OpenOpts::CREATE).unwrap();
        f.write_at(0, &[1; 6 * B]).unwrap();
        f.sync_data().unwrap();
        fs.sync_dir(&dir).unwrap();
        fs.spoil(&path, 2 * BLOCK + 100..3 * BLOCK + 1, io::ErrorKind::Other);
        // Which of the blocks can be read, one by one.
        let good = |f: &Arc<dyn VFile>| (0..6).filter(|i| f.read_at(i * BLOCK, &mut [0; B]).is_ok()).collect::<Vec<u64>>();
        assert_eq!((good(&f), good(&f)), (vec![0, 1, 4, 5], vec![0, 1, 4, 5]), "again and again");
        assert!(f.read_at(BLOCK, &mut [0; 2 * B]).is_err() && f.read_at(BLOCK, &mut [0; B]).is_ok());
        assert!(fs.on_drive(&path, 2 * BLOCK, &[1; B]).is_err() && fs.on_drive(&path, BLOCK, &[1; B]).unwrap() == Some(true));
        // Neither a crash nor a new process mends it. What was there is still in the file for whoever looks past the drive.
        for next in [fs.image().materialize(Unsynced::Dropped, DirOps::Undone), SimFs::resume(&fs.image())] {
            let f = next.open(&path, OpenOpts::WRITE).unwrap();
            assert_eq!(good(&f), [0, 1, 4, 5]);
            f.write_at(2 * BLOCK, &[2; B]).unwrap();
            assert_eq!(good(&f), [0, 1, 2, 4, 5]);
            assert!(f.punch(3 * BLOCK, BLOCK).unwrap());
            assert_eq!(good(&f), [0, 1, 2, 3, 4, 5]);
        }
        fs.spoil(&path, 5 * BLOCK..6 * BLOCK, io::ErrorKind::Other);
        f.set_len(5 * BLOCK).unwrap();
        f.set_len(6 * BLOCK).unwrap();
        assert_eq!(good(&f), [0, 1, 4, 5], "a sector that was cut off is not the one that comes in its place");
        fs.overwrite(&path, vec![3; 6 * B]);
        assert_eq!(good(&f), [0, 1, 4, 5]);
    }

    /// The drive does not look at what it writes: a block that says the same as before is lost like any other.
    #[test]
    fn a_block_that_is_written_again_is_at_risk_until_the_next_flush() {
        let (fs, dir) = fs_with_dir();
        let path = dir.join("m");
        let f = fs.open(&path, OpenOpts::CREATE).unwrap();
        f.write_at(0, &[1; 2 * B]).unwrap();
        f.sync_data().unwrap();
        let lost = || {
            let after = |seed| fs.image().materialize(Unsynced::Noise(seed), DirOps::Kept).read_file(&path).unwrap();
            [0, 1].map(|i| (0..50).any(|seed| after(seed)[i * B..][..B] != [1; B]))
        };
        assert_eq!(lost(), [false, false]);
        f.write_at(BLOCK, &[1; B]).unwrap();
        assert_eq!(lost(), [false, true]);
        assert_eq!(fs.image().materialize(Unsynced::Torn(1), DirOps::Kept).read_file(&path).unwrap(), [1; 2 * B], "half of it is as good as all");
        f.sync_data().unwrap();
        assert_eq!(lost(), [false, false]);
    }

    #[test]
    fn looking_can_fail_too_and_is_no_crash_point() {
        let (fs, dir) = fs_with_dir();
        let path = dir.join("MANIFEST-1");
        let f = fs.open(&path, OpenOpts::CREATE).unwrap();
        f.write_at(0, b"bytes").unwrap();
        let ops = fs.ops();
        let look = |kind: OpKind| -> io::Result<()> {
            match kind {
                OpKind::Open => fs.open(&path, OpenOpts::READ).map(drop),
                OpKind::Read => f.read_at(0, &mut [0u8; 5]),
                OpKind::Stat => f.size().map(drop),
                OpKind::List => fs.list(&dir).map(drop),
                _ => unreachable!("{kind:?} changes the filesystem"),
            }
        };
        for kind in OpKind::LOOKS {
            let place = if kind == OpKind::List { "ns" } else { "MANIFEST" };
            fs.inject(Fault { kind, path_contains: place.into(), nth: 0, error: io::ErrorKind::PermissionDenied });
            for other in OpKind::LOOKS.iter().filter(|k| **k != kind) {
                look(*other).unwrap();
            }
            assert_eq!(look(kind).unwrap_err().kind(), io::ErrorKind::PermissionDenied, "{kind:?}");
            look(kind).unwrap();
        }
        assert_eq!((fs.ops(), fs.trace().len() as u64), (ops, ops));
        assert_eq!(fs.reads(), 4, "one in each round about another kind, and the one after the fault");
        fs.inject(Fault { kind: OpKind::Read, path_contains: "elsewhere".into(), nth: 0, error: io::ErrorKind::Other });
        look(OpKind::Read).unwrap();
        assert_eq!((fs.forget_faults(OpKind::Stat), fs.pending_faults()), (false, 1));
        assert_eq!((fs.forget_faults(OpKind::Read), fs.pending_faults()), (true, 0));
        fs.inject(Fault { kind: OpKind::Read, path_contains: "elsewhere".into(), nth: 0, error: io::ErrorKind::Other });
        assert_eq!((fs.clear_faults(), fs.pending_faults()), (1, 0));
        // A crash that was scheduled and cancelled does not happen.
        fs.crash_at(0);
        fs.cancel_crash();
        f.write_at(0, b"after").unwrap();
        assert!(!fs.has_crashed());
    }
}

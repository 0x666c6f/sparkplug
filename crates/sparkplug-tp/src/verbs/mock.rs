//! A verbs provider inside this process: adapters on a net, and the objects of `verbs.h` behind
//! the same function table that libibverbs fills ([`verbs`]). It stands in for the ConnectX-7
//! that Spark A does not show, so it is strict where a real one is, and it says why:
//!
//! - **Objects.** Queue pairs move `RESET` → `INIT` → `RTR` → `RTS` with the attributes
//!   `ibv_modify_qp(3)` requires for a reliable connection and values a port accepts. Domains,
//!   regions, queues and contexts can only be released once and after what was made from them.
//! - **Writes.** A work request needs a queue pair in `RTS`, a free slot in the send queue, a
//!   gather list inside a region of the same domain and a destination inside a region with
//!   `IBV_ACCESS_REMOTE_WRITE`. Slots come free when a completion is *polled*, inline data is
//!   taken at the post, everything else when the packet leaves: a send area that is refilled too
//!   early shows in what arrives. Local and remote keys differ, so a mix-up does not work by luck.
//! - **Wire.** A write travels in packets of the path MTU, in order per queue pair, and lands word
//!   by word from front to back, each word visible before the next, as posted PCIe writes are.
//!   Packets that find no queue pair connected back to theirs, with the packet number it expects,
//!   are lost, and the write fails with `IBV_WC_RETRY_EXC_ERR`.
//! - **Time** is a choice ([`Delivery`]): at the post, by a thread, or packet by packet under the
//!   control of a test.
//! - **Faults** on request: a cut cable, calls that fail, completions that are held back, and an
//!   adapter that breaks the ordering or the data ([`Glitch`]).
//!
//! What breaks a rule is refused as a device would, and also written down: [`Net::check`] returns
//! it with every object that was not released. What the mock does not model: congestion, receive
//! queues, reads and atomics, InfiniBand, more than one port per device, and any timing.
use super::ffi::*;
use super::Verbs;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

/// When the adapters of a net do what was posted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// Within the post, on the thread that posts.
    Immediate,
    /// On a thread of the net, packet by packet, while the ranks run.
    Thread,
    /// When the test says so: [`Net::step`], [`Net::run`].
    Manual,
}

/// A call that can be made to fail ([`Net::fail_next`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Call {
    OpenDevice,
    AllocPd,
    RegMr,
    CreateCq,
    CreateQp,
    ModifyQp,
    PostSend,
}

/// What a broken adapter does to the next write that is not inline ([`Net::glitch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glitch {
    /// It carries out the write posted after it first.
    Overtaken,
    /// It drops the last packet and reports success.
    TailLost,
    /// It flips the lowest bit of the last word.
    BitFlipped,
}

/// One adapter with one port. [`AdapterSpec::default`] is a ConnectX-7 in a Spark: RoCE at
/// 200 Gb/s, MTU 4096, a GID table with a link-local and an IPv4 address in both RoCE versions.
#[derive(Debug, Clone)]
pub struct AdapterSpec {
    pub vendor_part_id: u32,
    /// `enum ibv_port_state`.
    pub state: c_int,
    pub link_layer: u8,
    /// `enum ibv_mtu`.
    pub mtu: c_int,
    /// Work requests a queue pair can hold.
    pub max_qp_wr: c_int,
    /// Stands for `/sys/class/infiniband/<name>`, where the versions of the GIDs are read. Without
    /// it a rail has to name its GID.
    pub sysfs: Option<PathBuf>,
}

impl Default for AdapterSpec {
    fn default() -> Self {
        AdapterSpec {
            vendor_part_id: super::CONNECTX7,
            state: IBV_PORT_ACTIVE,
            link_layer: IBV_LINK_LAYER_ETHERNET,
            mtu: IBV_MTU_4096,
            max_qp_wr: 32_768,
            sysfs: None,
        }
    }
}

/// The GID entry with the IPv4 address of a mock adapter, in RoCE v2.
pub const GID_INDEX: u32 = 3;
/// Entries of the GID table; odd ones are RoCE v2.
const GIDS: usize = 4;

/// Objects that are alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Live {
    pub contexts: usize,
    pub pds: usize,
    pub mrs: usize,
    pub cqs: usize,
    pub qps: usize,
}

/// What has been carried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Traffic {
    /// Writes that completed.
    pub writes: u64,
    pub packets: u64,
    pub bytes: u64,
}

struct Adapter {
    spec: AdapterSpec,
    gids: [[u8; 16]; GIDS],
}

struct Region {
    pd: u32,
    start: u64,
    bytes: u64,
    access: c_int,
    rkey: u32,
}

enum Source {
    Inline(Vec<u64>),
    Memory { address: u64, lkey: u32 },
}

struct Work {
    id: u64,
    signaled: bool,
    source: Source,
    to: u64,
    rkey: u32,
    bytes: u64,
    sent: u64,
}

struct Pair {
    adapter: usize,
    pd: u32,
    cq: u32,
    state: c_int,
    cap: ibv_qp_cap,
    sig_all: bool,
    access: c_uint,
    path: Option<Path>,
    sq_psn: u32,
    queue: VecDeque<Work>,
    /// Slots of the send queue in use, up to the completions that were polled.
    used: u32,
    /// Finished work requests that asked for no completion since the last one that did.
    silent: u32,
}

/// Where the packets of a queue pair go.
#[derive(Clone, Copy)]
struct Path {
    mtu: c_int,
    qp: u32,
    psn: u32,
    gid: [u8; 16],
    own_gid: u32,
}

struct Queue {
    adapter: usize,
    depth: usize,
    entries: VecDeque<(ibv_wc, u32)>,
    held: VecDeque<(ibv_wc, u32)>,
}

struct State {
    delivery: Delivery,
    adapters: Vec<Adapter>,
    contexts: BTreeMap<u32, usize>,
    pds: BTreeMap<u32, usize>,
    /// By local key.
    regions: BTreeMap<u32, Region>,
    queues: BTreeMap<u32, Queue>,
    pairs: BTreeMap<u32, Pair>,
    next: u32,
    /// The queue pair that was served last.
    cursor: u32,
    cut: bool,
    hold: bool,
    glitch: Option<Glitch>,
    failing: Vec<(Call, c_int)>,
    violations: Vec<String>,
    lost: Vec<String>,
    traffic: Traffic,
    closing: bool,
}

struct Inner {
    state: Mutex<State>,
    work: Condvar,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Adapters that reach each other. Dropping it ends its thread; its devices stay listed, without
/// a net, for as long as the process runs.
pub struct Net {
    inner: Arc<Inner>,
    thread: Option<JoinHandle<()>>,
}

impl Net {
    pub fn new(delivery: Delivery) -> Net {
        let state = State {
            delivery,
            adapters: Vec::new(),
            contexts: BTreeMap::new(),
            pds: BTreeMap::new(),
            regions: BTreeMap::new(),
            queues: BTreeMap::new(),
            pairs: BTreeMap::new(),
            next: 0x40,
            cursor: 0,
            cut: false,
            hold: false,
            glitch: None,
            failing: Vec::new(),
            violations: Vec::new(),
            lost: Vec::new(),
            traffic: Traffic::default(),
            closing: false,
        };
        let inner = Arc::new(Inner { state: Mutex::new(state), work: Condvar::new() });
        let theirs = Arc::clone(&inner);
        let thread = std::thread::Builder::new().name("mock-adapters".into()).spawn(move || carry(&theirs)).expect("a thread for the adapters");
        Net { inner, thread: Some(thread) }
    }

    /// Adds a ConnectX-7 to the net and returns its device name, which is unique in the process.
    pub fn adapter(&self, label: &str) -> String {
        self.adapter_with(label, AdapterSpec::default())
    }

    pub fn adapter_with(&self, label: &str, spec: AdapterSpec) -> String {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("mock{n}_{label}");
        let link_local = Ipv6Addr::from([0xfe80, 0, 0, 0, 0, 0, (n >> 16) as u16, n as u16]).octets();
        let ipv4 = Ipv4Addr::from(0x0a00_0000 | n).to_ipv6_mapped().octets();
        // SAFETY: plain data; all-zero names and paths are empty strings.
        let mut ffi: ibv_device = unsafe { std::mem::zeroed() };
        (ffi.node_type, ffi.transport_type) = (IBV_NODE_CA, IBV_TRANSPORT_IB);
        copy_name(&mut ffi.name, &name);
        copy_name(&mut ffi.dev_name, &format!("uverbs{n}"));
        if let Some(path) = &spec.sysfs {
            copy_name(&mut ffi.ibdev_path, &path.to_string_lossy());
        }
        let mut state = self.inner.lock();
        let id = state.adapters.len() as u32;
        state.adapters.push(Adapter { spec, gids: [link_local, link_local, ipv4, ipv4] });
        drop(state);
        lock_devices().push(Device(handle(ffi, &self.inner, id)));
        name
    }

    pub fn set_delivery(&self, delivery: Delivery) {
        self.inner.lock().delivery = delivery;
        self.inner.work.notify_all();
    }

    /// Carries one packet, or one write that fails. `false` if there is nothing to do.
    pub fn step(&self) -> bool {
        self.inner.lock().step()
    }

    /// Carries everything that was posted; the number of steps it took.
    pub fn run(&self) -> usize {
        let mut state = self.inner.lock();
        std::iter::from_fn(|| state.step().then_some(())).count()
    }

    /// Pulls the cable: every write that is not complete, and every later one, fails.
    pub fn cut(&self) {
        self.inner.lock().cut = true;
        self.inner.work.notify_all();
    }

    /// Lets `call` fail once, with `errno`.
    pub fn fail_next(&self, call: Call, errno: c_int) {
        self.inner.lock().failing.push((call, errno));
    }

    /// Keeps completions from being polled until it is called again with `false`.
    pub fn hold_completions(&self, hold: bool) {
        let mut state = self.inner.lock();
        state.hold = hold;
        if !hold {
            for queue in state.queues.values_mut() {
                let held = std::mem::take(&mut queue.held);
                queue.entries.extend(held);
            }
        }
    }

    pub fn glitch(&self, glitch: Glitch) {
        self.inner.lock().glitch = Some(glitch);
    }

    pub fn live(&self) -> Live {
        let s = self.inner.lock();
        Live { contexts: s.contexts.len(), pds: s.pds.len(), mrs: s.regions.len(), cqs: s.queues.len(), qps: s.pairs.len() }
    }

    pub fn traffic(&self) -> Traffic {
        self.inner.lock().traffic
    }

    /// Why packets were lost, if any were.
    pub fn lost(&self) -> Vec<String> {
        self.inner.lock().lost.clone()
    }

    /// Every rule that was broken and every object that is still alive, or `Ok`.
    pub fn check(&self) -> Result<(), String> {
        let (live, violations) = (self.live(), self.inner.lock().violations.clone());
        if violations.is_empty() && live == Live::default() {
            Ok(())
        } else {
            Err(format!("not released: {live:?}; rules broken: {violations:#?}"))
        }
    }
}

impl Drop for Net {
    fn drop(&mut self) {
        self.inner.lock().closing = true;
        self.inner.work.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The thread of a net: works only under [`Delivery::Thread`], and lets go of the state between
/// two packets, so that the ranks see messages half delivered.
fn carry(inner: &Inner) {
    let mut state = inner.lock();
    while !state.closing {
        if state.delivery == Delivery::Thread && state.step() {
            drop(state);
            std::hint::spin_loop();
            state = inner.lock();
        } else {
            state = inner.work.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl State {
    fn id(&mut self) -> u32 {
        // Consecutive objects get numbers that are not consecutive.
        self.next += 7;
        self.next
    }

    /// Writes a broken rule down and returns the errno for it.
    fn refuse(&mut self, why: String) -> c_int {
        self.violations.push(why);
        libc::EINVAL
    }

    /// The errno `call` has been told to fail with.
    fn told_to_fail(&mut self, call: Call) -> Option<c_int> {
        let at = self.failing.iter().position(|f| f.0 == call)?;
        Some(self.failing.remove(at).1)
    }

    /// One packet of the next queue pair that has work.
    fn step(&mut self) -> bool {
        let has_work = |(&n, p): (&u32, &Pair)| (!p.queue.is_empty()).then_some(n);
        let next = self.pairs.range(self.cursor + 1..).find_map(has_work).or_else(|| self.pairs.iter().find_map(has_work));
        let Some(number) = next else { return false };
        self.cursor = number;
        let pair = &self.pairs[&number];
        let head = &pair.queue[0];
        let hit = self.glitch.filter(|_| !matches!(head.source, Source::Inline(_)));
        let overtaken = hit == Some(Glitch::Overtaken) && head.sent == 0 && pair.queue.len() > 1;
        let index = usize::from(overtaken);
        if overtaken {
            self.glitch = None;
        }
        let status = match self.packet(number, index, hit) {
            Ok(false) => return true,
            Ok(true) => IBV_WC_SUCCESS,
            Err((status, why)) => {
                self.lost.push(format!("queue pair {number:#x}: {why}"));
                status
            }
        };
        let work = self.pairs.get_mut(&number).and_then(|p| p.queue.remove(index)).expect("the work request that was served");
        self.finish(number, &work, status);
        true
    }

    /// Carries the next packet of work request `index`; whether it was the last one.
    fn packet(&mut self, number: u32, index: usize, glitch: Option<Glitch>) -> Result<bool, (c_int, String)> {
        let pair = &self.pairs[&number];
        let work = &pair.queue[index];
        let gone = |why: String| (IBV_WC_RETRY_EXC_ERR, why);
        if self.cut {
            return Err(gone("the cable is cut".into()));
        }
        let path = pair.path.expect("a queue pair in RTS has a path");
        let own_gid = self.adapters[pair.adapter].gids[path.own_gid as usize];
        let peer = self.pairs.get(&path.qp).ok_or_else(|| gone(format!("there is no queue pair {:#x}", path.qp)))?;
        let back = peer
            .path
            .filter(|_| peer.state == IBV_QPS_RTR || peer.state == IBV_QPS_RTS)
            .ok_or_else(|| gone(format!("queue pair {:#x} is not ready to receive", path.qp)))?;
        let there = &self.adapters[peer.adapter];
        if there.gids[back.own_gid as usize] != path.gid || there.spec.state != IBV_PORT_ACTIVE {
            return Err(gone(format!("the adapter of queue pair {:#x} does not answer to {}", path.qp, Ipv6Addr::from(path.gid))));
        }
        if back.qp != number || back.gid != own_gid || back.own_gid % 2 != path.own_gid % 2 {
            return Err(gone(format!("queue pair {:#x} is connected to another one", path.qp)));
        }
        if back.psn != pair.sq_psn {
            return Err(gone(format!("the peer expects packet number {:#x}, this side starts with {:#x}", back.psn, pair.sq_psn)));
        }
        if back.mtu != path.mtu {
            return Err(gone(format!("the path MTUs differ: {} here, {} there", path.mtu, back.mtu)));
        }

        let inside = |r: &Region, start: u64| start >= r.start && work.bytes <= r.bytes && start - r.start <= r.bytes - work.bytes;
        let from = match &work.source {
            Source::Inline(words) => words.as_ptr() as u64,
            Source::Memory { address, lkey } => {
                let region = self.regions.get(lkey).filter(|r| r.pd == pair.pd && inside(r, *address));
                region
                    .map(|_| *address)
                    .ok_or_else(|| (IBV_WC_LOC_PROT_ERR, format!("{} B at {address:#x} are not in the region of key {lkey:#x}", work.bytes)))?
            }
        };
        let target = self.regions.values().find(|r| r.rkey == work.rkey && r.pd == peer.pd && inside(r, work.to));
        if target.is_none_or(|r| r.access & IBV_ACCESS_REMOTE_WRITE == 0) || peer.access & IBV_ACCESS_REMOTE_WRITE as c_uint == 0 {
            let why = format!("{} B at {:#x} may not be written with key {:#x}", work.bytes, work.to, work.rkey);
            self.pairs.get_mut(&path.qp).expect("looked up above").state = IBV_QPS_ERR;
            return Err((IBV_WC_REM_ACCESS_ERR, why));
        }

        let bytes = (work.bytes - work.sent).min(128 << path.mtu);
        let (from, to) = (from + work.sent, work.to + work.sent);
        let last = work.sent + bytes == work.bytes;
        if !(last && glitch == Some(Glitch::TailLost)) {
            let flip = u64::from(last && glitch == Some(Glitch::BitFlipped));
            for at in (0..bytes).step_by(8) {
                // SAFETY: both words are inside live registered regions (checked above) or the
                // inline copy; the owner of a region deregisters it, which takes the lock held
                // here, before it lets go of the memory. Lengths and addresses are multiples of 8
                // (`post_send` refuses others). Every access from any side is atomic.
                unsafe {
                    let word = (*((from + at) as *const AtomicU64)).load(Ordering::Acquire);
                    let word = if at + 8 == bytes { word ^ flip } else { word };
                    (*((to + at) as *const AtomicU64)).store(word, Ordering::Release);
                }
            }
        }
        if last && matches!(glitch, Some(Glitch::TailLost | Glitch::BitFlipped)) {
            self.glitch = None;
        }
        self.traffic.packets += 1;
        self.traffic.bytes += bytes;
        self.pairs.get_mut(&number).expect("looked up above").queue[index].sent += bytes;
        Ok(last)
    }

    /// Ends a work request: a completion if it asked for one or failed. After a failure the queue
    /// pair is in the error state and whatever is queued is flushed.
    fn finish(&mut self, number: u32, work: &Work, status: c_int) {
        let pair = self.pairs.get_mut(&number).expect("the queue pair of a work request");
        pair.silent += 1;
        if status == IBV_WC_SUCCESS {
            self.traffic.writes += 1;
        }
        if work.signaled || pair.sig_all || status != IBV_WC_SUCCESS {
            let releases = std::mem::take(&mut pair.silent);
            let vendor_err = if status == IBV_WC_SUCCESS { 0 } else { 0x80 | status as u32 };
            let wc =
                ibv_wc { wr_id: work.id, status, opcode: IBV_WC_RDMA_WRITE, vendor_err, byte_len: work.bytes as u32, qp_num: number, ..Default::default() };
            let queue = self.queues.get_mut(&pair.cq).expect("a queue pair keeps its completion queue alive");
            if queue.entries.len() + queue.held.len() == queue.depth {
                self.violations.push(format!("completion queue {:#x} of {} entries is overrun", pair.cq, queue.depth));
            }
            if self.hold { &mut queue.held } else { &mut queue.entries }.push_back((wc, releases));
        }
        if status != IBV_WC_SUCCESS {
            pair.state = IBV_QPS_ERR;
            for flushed in std::mem::take(&mut pair.queue) {
                self.finish(number, &flushed, IBV_WC_WR_FLUSH_ERR);
            }
        }
    }

    /// Takes one work request into the send queue, or says why not.
    fn accept(&mut self, number: u32, wr: &ibv_send_wr) -> Result<(), c_int> {
        let Some(pair) = self.pairs.get(&number) else { return Err(self.refuse(format!("a post to queue pair {number:#x}, which is destroyed"))) };
        if pair.state != IBV_QPS_RTS && pair.state != IBV_QPS_ERR {
            let state = pair.state;
            return Err(self.refuse(format!("a post to queue pair {number:#x} in state {state}, before RTS")));
        }
        if pair.used == pair.cap.max_send_wr {
            // The caller has to be ready for this one: not a broken rule, an error to handle.
            let slots = pair.used;
            self.violations.push(format!("the send queue of {number:#x} is full: {slots} work requests are not known to be complete"));
            return Err(libc::ENOMEM);
        }
        let inline = wr.send_flags & IBV_SEND_INLINE != 0;
        // SAFETY: by the contract of `ibv_post_send` the list holds `num_sge` entries.
        let list = unsafe { std::slice::from_raw_parts(wr.sg_list, wr.num_sge.clamp(0, 1) as usize) };
        // SAFETY: an RDMA WRITE carries the `rdma` member of the union.
        let rdma = unsafe { wr.wr.rdma };
        let [sge] = list else { return Err(self.refuse(format!("a gather list of {} entries, not 1", wr.num_sge))) };
        let (max_inline, max_sge) = (pair.cap.max_inline_data, pair.cap.max_send_sge);
        let why = if wr.opcode != IBV_WR_RDMA_WRITE {
            Some(format!("opcode {}, where only RDMA WRITE is modelled", wr.opcode))
        } else if wr.num_sge as u32 > max_sge {
            Some(format!("{} gather entries on a queue pair made for {max_sge}", wr.num_sge))
        } else if inline && sge.length > max_inline {
            Some(format!("{} B inline on a queue pair made for {max_inline}", sge.length))
        } else if sge.length == 0 || (u64::from(sge.length) | rdma.remote_addr | if inline { 0 } else { sge.addr }) % 8 != 0 {
            Some(format!("{} B from {:#x} to {:#x}: the mock moves whole aligned words", sge.length, sge.addr, rdma.remote_addr))
        } else {
            None
        };
        if let Some(why) = why {
            return Err(self.refuse(why));
        }
        let source = if inline {
            // SAFETY: by the contract of an inline post the bytes are readable now.
            let bytes = unsafe { std::slice::from_raw_parts(sge.addr as *const u8, sge.length as usize) };
            Source::Inline(bytes.chunks_exact(8).map(|b| u64::from_ne_bytes(b.try_into().expect("8 bytes"))).collect())
        } else {
            Source::Memory { address: sge.addr, lkey: sge.lkey }
        };
        let work = Work {
            id: wr.wr_id,
            signaled: wr.send_flags & IBV_SEND_SIGNALED != 0,
            source,
            to: rdma.remote_addr,
            rkey: rdma.rkey,
            bytes: u64::from(sge.length),
            sent: 0,
        };
        let pair = self.pairs.get_mut(&number).expect("looked up above");
        pair.used += 1;
        if pair.state == IBV_QPS_ERR {
            self.finish(number, &work, IBV_WC_WR_FLUSH_ERR);
        } else {
            pair.queue.push_back(work);
        }
        Ok(())
    }

    /// `ibv_modify_qp` for a reliable connection.
    fn modify(&mut self, number: u32, attr: &ibv_qp_attr, mask: c_int) -> Result<(), c_int> {
        let Some(pair) = self.pairs.get(&number) else { return Err(self.refuse(format!("ibv_modify_qp of {number:#x}, which is destroyed"))) };
        let (from, to, adapter) = (pair.state, attr.qp_state, pair.adapter);
        // `ibv_modify_qp(3)`, the table for IBV_QPT_RC.
        let required = match (from, to) {
            (IBV_QPS_RESET, IBV_QPS_INIT) => IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
            (IBV_QPS_INIT, IBV_QPS_RTR) => {
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER
            }
            (IBV_QPS_RTR, IBV_QPS_RTS) => IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_TIMEOUT,
            _ => return Err(self.refuse(format!("queue pair {number:#x} cannot go from state {from} to {to}"))),
        };
        if mask != required {
            return Err(self.refuse(format!("state {from} to {to} needs the attributes {required:#x}, the mask is {mask:#x}")));
        }
        let mut path = None;
        let why = match to {
            IBV_QPS_INIT => {
                let known = (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC) as c_uint;
                (attr.port_num != 1 || attr.pkey_index != 0 || attr.qp_access_flags & !known != 0)
                    .then(|| format!("port {}, partition key {}, access {:#x}", attr.port_num, attr.pkey_index, attr.qp_access_flags))
            }
            IBV_QPS_RTR => {
                let (route, port) = (&attr.ah_attr.grh, &self.adapters[adapter].spec);
                let own_gid = u32::from(route.sgid_index);
                // SAFETY: every bit pattern of the union is a valid `[u8; 16]`.
                let gid = unsafe { route.dgid.raw };
                path = Some(Path { mtu: attr.path_mtu, qp: attr.dest_qp_num, psn: attr.rq_psn, gid, own_gid });
                if attr.ah_attr.is_global != 1 || attr.ah_attr.port_num != 1 || own_gid >= GIDS as u32 || route.hop_limit == 0 {
                    Some(format!(
                        "an address without a route: global {}, port {}, GID entry {own_gid}, hop limit {}",
                        attr.ah_attr.is_global, attr.ah_attr.port_num, route.hop_limit
                    ))
                } else if !(IBV_MTU_256..=port.mtu).contains(&attr.path_mtu) {
                    Some(format!("a path MTU of code {} on a port with {}", attr.path_mtu, port.mtu))
                } else if attr.rq_psn >> 24 != 0 || attr.dest_qp_num >> 24 != 0 || attr.min_rnr_timer > 31 {
                    Some(format!("packet number {:#x}, queue pair {:#x}, timer {}", attr.rq_psn, attr.dest_qp_num, attr.min_rnr_timer))
                } else {
                    None
                }
            }
            _ => (attr.sq_psn >> 24 != 0 || attr.timeout > 31 || attr.retry_cnt > 7 || attr.rnr_retry > 7)
                .then(|| format!("packet number {:#x}, timeout {}, retries {} and {}", attr.sq_psn, attr.timeout, attr.retry_cnt, attr.rnr_retry)),
        };
        if let Some(why) = why {
            return Err(self.refuse(format!("state {from} to {to}: {why}")));
        }
        let pair = self.pairs.get_mut(&number).expect("looked up above");
        pair.state = to;
        match to {
            IBV_QPS_INIT => pair.access = attr.qp_access_flags,
            IBV_QPS_RTR => pair.path = path,
            _ => pair.sq_psn = attr.sq_psn,
        }
        Ok(())
    }
}

/// A verbs struct with what the mock needs to find its record. Never freed, so that a pointer
/// that is used or released once too often is reported instead of read.
#[repr(C)]
struct Handle<T> {
    ffi: T,
    net: Arc<Inner>,
    id: u32,
}

fn handle<T>(ffi: T, net: &Arc<Inner>, id: u32) -> *mut Handle<T> {
    Box::into_raw(Box::new(Handle { ffi, net: Arc::clone(net), id }))
}

/// # Safety
/// `raw` must come from this provider.
unsafe fn of<'a, T>(raw: *mut T) -> &'a Handle<T> {
    // SAFETY: the struct is the first field of a `#[repr(C)]` handle that is never freed.
    unsafe { &*raw.cast::<Handle<T>>() }
}

struct Device(*mut Handle<ibv_device>);

// SAFETY: a device is never freed and never written after it is listed.
unsafe impl Send for Device {}

fn lock_devices() -> MutexGuard<'static, Vec<Device>> {
    static DEVICES: Mutex<Vec<Device>> = Mutex::new(Vec::new());
    DEVICES.lock().unwrap_or_else(PoisonError::into_inner)
}

fn copy_name(field: &mut [c_char], text: &str) {
    assert!(text.len() < field.len(), "{text:?} does not fit a verbs name");
    for (to, from) in field.iter_mut().zip(text.bytes()) {
        *to = c_char::from_ne_bytes([from]);
    }
}

fn set_errno(code: c_int) {
    // SAFETY: the location of this thread's errno is always writable.
    unsafe { *libc::__errno_location() = code };
}

/// Null, with `errno` set, for the calls that return a pointer.
fn null<T>(code: c_int) -> *mut T {
    set_errno(code);
    std::ptr::null_mut()
}

/// The function table of this provider. Its devices are the adapters of every [`Net`] in the
/// process, by name.
pub fn verbs() -> Verbs {
    Verbs {
        library: None,
        get_device_list,
        free_device_list,
        get_device_name,
        get_device_guid,
        open_device,
        close_device,
        query_device,
        query_port,
        query_gid,
        alloc_pd,
        dealloc_pd,
        reg_mr,
        dereg_mr,
        create_cq,
        destroy_cq,
        create_qp,
        destroy_qp,
        modify_qp,
    }
}

// The functions below have the contracts of their namesakes in `verbs.h`: pointers they are given
// came from this provider, and out-parameters are writable.

unsafe extern "C" fn get_device_list(count: *mut c_int) -> *mut *mut ibv_device {
    let mut list: Vec<*mut ibv_device> = lock_devices().iter().map(|d| d.0.cast()).collect();
    if !count.is_null() {
        // SAFETY: contract above.
        unsafe { *count = list.len() as c_int };
    }
    list.push(std::ptr::null_mut());
    Box::into_raw(list.into_boxed_slice()).cast()
}

unsafe extern "C" fn free_device_list(list: *mut *mut ibv_device) {
    // SAFETY: the list was made above: a boxed slice that ends with its only null.
    unsafe {
        let entries = (0..).take_while(|&i| !(*list.add(i)).is_null()).count();
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(list, entries + 1)));
    }
}

unsafe extern "C" fn get_device_name(device: *mut ibv_device) -> *const c_char {
    // SAFETY: contract above.
    unsafe { of(device) }.ffi.name.as_ptr()
}

unsafe extern "C" fn get_device_guid(device: *mut ibv_device) -> u64 {
    // SAFETY: contract above.
    (0xb83f_d203_0000_0000 | u64::from(unsafe { of(device) }.id)).to_be()
}

unsafe extern "C" fn open_device(device: *mut ibv_device) -> *mut ibv_context {
    // SAFETY: contract above.
    let d = unsafe { of(device) };
    let mut state = d.net.lock();
    if let Some(code) = state.told_to_fail(Call::OpenDevice) {
        return null(code);
    }
    // SAFETY: plain data; an all-zero table has no functions but the two set below, and the lock
    // is never used.
    let mut ffi: ibv_context = unsafe { std::mem::zeroed() };
    (ffi.device, ffi.cmd_fd, ffi.async_fd, ffi.num_comp_vectors) = (device, -1, -1, 1);
    ffi.ops.poll_cq = Some(poll_cq);
    ffi.ops.post_send = Some(post_send);
    let id = state.id();
    state.contexts.insert(id, d.id as usize);
    handle(ffi, &d.net, id).cast()
}

unsafe extern "C" fn close_device(context: *mut ibv_context) -> c_int {
    // SAFETY: contract above.
    let c = unsafe { of(context) };
    let mut state = c.net.lock();
    match state.contexts.remove(&c.id) {
        None => state.refuse(format!("context {:#x} is closed twice", c.id)),
        // A probe may have the same device open; the last context counts.
        Some(adapter) => {
            let last = !state.contexts.values().any(|&a| a == adapter);
            if last && (state.pds.values().any(|&a| a == adapter) || state.queues.values().any(|q| q.adapter == adapter)) {
                state.refuse(format!("context {:#x} is closed before its domains and queues", c.id));
            }
            0
        }
    }
}

unsafe extern "C" fn query_device(context: *mut ibv_context, attr: *mut ibv_device_attr) -> c_int {
    // SAFETY: contract above.
    let c = unsafe { of(context) };
    let state = c.net.lock();
    let Some(&adapter) = state.contexts.get(&c.id) else { return libc::EINVAL };
    let spec = &state.adapters[adapter].spec;
    // SAFETY: plain data, then written whole to the caller's struct.
    unsafe {
        let mut a: ibv_device_attr = std::mem::zeroed();
        copy_name(&mut a.fw_ver, "28.0.0-mock");
        (a.vendor_id, a.vendor_part_id, a.phys_port_cnt) = (super::MELLANOX_OUI, spec.vendor_part_id, 1);
        (a.max_qp_wr, a.max_cqe, a.max_sge, a.max_mr_size) = (spec.max_qp_wr, 4_194_303, 30, u64::MAX);
        (a.max_qp, a.max_cq, a.max_mr, a.max_pd) = (131_072, 16_777_216, 16_777_216, 8_388_608);
        *attr = a;
    }
    0
}

unsafe extern "C" fn query_port(context: *mut ibv_context, port: u8, attr: *mut ibv_port_attr) -> c_int {
    // SAFETY: contract above.
    let c = unsafe { of(context) };
    let state = c.net.lock();
    let Some(&adapter) = state.contexts.get(&c.id).filter(|_| port == 1) else { return libc::EINVAL };
    let spec = &state.adapters[adapter].spec;
    let a = ibv_port_attr {
        state: spec.state,
        max_mtu: IBV_MTU_4096,
        active_mtu: spec.mtu,
        gid_tbl_len: 255,
        max_msg_sz: 1 << 30,
        link_layer: spec.link_layer,
        // 4X HDR: 200 Gb/s.
        active_width: 2,
        active_speed: 64,
        ..Default::default()
    };
    // SAFETY: contract above.
    unsafe { *attr = a };
    0
}

unsafe extern "C" fn query_gid(context: *mut ibv_context, port: u8, index: c_int, gid: *mut ibv_gid) -> c_int {
    // SAFETY: contract above.
    let c = unsafe { of(context) };
    let state = c.net.lock();
    let Some(&adapter) = state.contexts.get(&c.id).filter(|_| port == 1 && (0..255).contains(&index)) else { return -1 };
    let raw = state.adapters[adapter].gids.get(index as usize).copied().unwrap_or([0; 16]);
    // SAFETY: contract above.
    unsafe { *gid = ibv_gid { raw } };
    0
}

unsafe extern "C" fn alloc_pd(context: *mut ibv_context) -> *mut ibv_pd {
    // SAFETY: contract above.
    let c = unsafe { of(context) };
    let mut state = c.net.lock();
    if let Some(code) = state.told_to_fail(Call::AllocPd) {
        return null(code);
    }
    let Some(&adapter) = state.contexts.get(&c.id) else { return null(state.refuse("a domain on a closed context".into())) };
    let id = state.id();
    state.pds.insert(id, adapter);
    handle(ibv_pd { context, handle: id }, &c.net, id).cast()
}

unsafe extern "C" fn dealloc_pd(pd: *mut ibv_pd) -> c_int {
    // SAFETY: contract above.
    let p = unsafe { of(pd) };
    let mut state = p.net.lock();
    if state.regions.values().any(|r| r.pd == p.id) || state.pairs.values().any(|q| q.pd == p.id) {
        state.refuse(format!("domain {:#x} is released before its regions and queue pairs", p.id));
        return libc::EBUSY;
    }
    match state.pds.remove(&p.id) {
        Some(_) => 0,
        None => state.refuse(format!("domain {:#x} is released twice", p.id)),
    }
}

unsafe extern "C" fn reg_mr(pd: *mut ibv_pd, addr: *mut c_void, length: usize, access: c_int) -> *mut ibv_mr {
    // SAFETY: contract above.
    let p = unsafe { of(pd) };
    let mut state = p.net.lock();
    if let Some(code) = state.told_to_fail(Call::RegMr) {
        return null(code);
    }
    let known = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
    // `ibv_reg_mr(3)`: remote write needs local write.
    let remote_only = access & (IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC) != 0 && access & IBV_ACCESS_LOCAL_WRITE == 0;
    if !state.pds.contains_key(&p.id) || addr.is_null() || length == 0 || access & !known != 0 || remote_only {
        return null(state.refuse(format!("a region of {length} B at {addr:p} with access {access:#x}")));
    }
    let (lkey, rkey) = (state.id() << 8, state.id() << 8 | 1);
    state.regions.insert(lkey, Region { pd: p.id, start: addr as u64, bytes: length as u64, access, rkey });
    handle(ibv_mr { context: p.ffi.context, pd, addr, length, handle: lkey, lkey, rkey }, &p.net, lkey).cast()
}

unsafe extern "C" fn dereg_mr(mr: *mut ibv_mr) -> c_int {
    // SAFETY: contract above.
    let m = unsafe { of(mr) };
    let mut state = m.net.lock();
    match state.regions.remove(&m.id) {
        Some(_) => 0,
        None => state.refuse(format!("region {:#x} is released twice", m.id)),
    }
}

unsafe extern "C" fn create_cq(context: *mut ibv_context, cqe: c_int, _: *mut c_void, channel: *mut c_void, vector: c_int) -> *mut ibv_cq {
    // SAFETY: contract above.
    let c = unsafe { of(context) };
    let mut state = c.net.lock();
    if let Some(code) = state.told_to_fail(Call::CreateCq) {
        return null(code);
    }
    let Some(&adapter) = state.contexts.get(&c.id).filter(|_| cqe > 0 && channel.is_null() && vector == 0) else {
        return null(state.refuse(format!("a completion queue of {cqe} entries on vector {vector}")));
    };
    let id = state.id();
    state.queues.insert(id, Queue { adapter, depth: cqe as usize, entries: VecDeque::new(), held: VecDeque::new() });
    // SAFETY: plain data; the lock and the condition are never used.
    let mut ffi: ibv_cq = unsafe { std::mem::zeroed() };
    (ffi.context, ffi.handle, ffi.cqe) = (context, id, cqe);
    handle(ffi, &c.net, id).cast()
}

unsafe extern "C" fn destroy_cq(cq: *mut ibv_cq) -> c_int {
    // SAFETY: contract above.
    let q = unsafe { of(cq) };
    let mut state = q.net.lock();
    if state.pairs.values().any(|p| p.cq == q.id) {
        state.refuse(format!("completion queue {:#x} is destroyed before its queue pairs", q.id));
        return libc::EBUSY;
    }
    match state.queues.remove(&q.id) {
        Some(_) => 0,
        None => state.refuse(format!("completion queue {:#x} is destroyed twice", q.id)),
    }
}

unsafe extern "C" fn create_qp(pd: *mut ibv_pd, init: *mut ibv_qp_init_attr) -> *mut ibv_qp {
    // SAFETY: contract above.
    let (p, init) = unsafe { (of(pd), &mut *init) };
    let mut state = p.net.lock();
    if let Some(code) = state.told_to_fail(Call::CreateQp) {
        return null(code);
    }
    let (Some(&adapter), false) = (state.pds.get(&p.id), init.send_cq.is_null() || init.send_cq != init.recv_cq) else {
        return null(state.refuse("a queue pair without a domain or with other than one completion queue".into()));
    };
    // SAFETY: contract above.
    let cq = unsafe { of(init.send_cq) }.id;
    let max_wr = state.adapters[adapter].spec.max_qp_wr as u32;
    let of_this_adapter = state.queues.get(&cq).is_some_and(|q| q.adapter == adapter);
    let cap = init.cap;
    if !of_this_adapter
        || init.qp_type != IBV_QPT_RC
        || !init.srq.is_null()
        || !(1..=max_wr).contains(&cap.max_send_wr)
        || !(1..=30).contains(&cap.max_send_sge)
        || cap.max_inline_data > 512
    {
        return null(state.refuse(format!("a queue pair of type {} with {cap:?}", init.qp_type)));
    }
    let id = state.id();
    let pair = Pair {
        adapter,
        pd: p.id,
        cq,
        state: IBV_QPS_RESET,
        cap,
        sig_all: init.sq_sig_all != 0,
        access: 0,
        path: None,
        sq_psn: 0,
        queue: VecDeque::new(),
        used: 0,
        silent: 0,
    };
    state.pairs.insert(id, pair);
    // SAFETY: plain data; the lock and the condition are never used.
    let mut ffi: ibv_qp = unsafe { std::mem::zeroed() };
    (ffi.context, ffi.pd, ffi.send_cq, ffi.recv_cq) = (p.ffi.context, pd, init.send_cq, init.recv_cq);
    (ffi.handle, ffi.qp_num, ffi.qp_type, ffi.state) = (id, id, IBV_QPT_RC, IBV_QPS_RESET);
    handle(ffi, &p.net, id).cast()
}

unsafe extern "C" fn destroy_qp(qp: *mut ibv_qp) -> c_int {
    // SAFETY: contract above.
    let q = unsafe { of(qp) };
    let mut state = q.net.lock();
    match state.pairs.remove(&q.id) {
        Some(pair) => {
            // Its completions go with it.
            if let Some(queue) = state.queues.get_mut(&pair.cq) {
                queue.entries.retain(|(wc, _)| wc.qp_num != q.id);
                queue.held.retain(|(wc, _)| wc.qp_num != q.id);
            }
            0
        }
        None => state.refuse(format!("queue pair {:#x} is destroyed twice", q.id)),
    }
}

unsafe extern "C" fn modify_qp(qp: *mut ibv_qp, attr: *mut ibv_qp_attr, mask: c_int) -> c_int {
    // SAFETY: contract above.
    let (q, attr) = unsafe { (of(qp), &*attr) };
    let mut state = q.net.lock();
    if let Some(code) = state.told_to_fail(Call::ModifyQp) {
        return code;
    }
    match state.modify(q.id, attr, mask) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

unsafe extern "C" fn post_send(qp: *mut ibv_qp, wr: *mut ibv_send_wr, bad: *mut *mut ibv_send_wr) -> c_int {
    // SAFETY: contract above.
    let q = unsafe { of(qp) };
    let mut state = q.net.lock();
    let told = state.told_to_fail(Call::PostSend);
    let (mut next, mut status) = (wr, 0);
    while !next.is_null() {
        // SAFETY: contract above: a chain of valid work requests that ends with null.
        let request = unsafe { &*next };
        if let Err(code) = told.map_or_else(|| state.accept(q.id, request), Err) {
            // SAFETY: contract above.
            unsafe { *bad = next };
            status = code;
            break;
        }
        next = request.next;
    }
    if state.delivery == Delivery::Immediate {
        while state.step() {}
    }
    drop(state);
    q.net.work.notify_one();
    status
}

unsafe extern "C" fn poll_cq(cq: *mut ibv_cq, entries: c_int, wc: *mut ibv_wc) -> c_int {
    // SAFETY: contract above.
    let c = unsafe { of(cq) };
    let mut state = c.net.lock();
    let Some(queue) = state.queues.get_mut(&c.id) else { return -state.refuse(format!("completion queue {:#x} is polled after it is destroyed", c.id)) };
    let taken = queue.entries.len().min(entries.max(0) as usize);
    let taken: Vec<_> = queue.entries.drain(..taken).collect();
    for (i, (entry, releases)) in taken.iter().enumerate() {
        // SAFETY: contract above: `entries` completions fit, and `i` is below that.
        unsafe { *wc.add(i) = *entry };
        if let Some(pair) = state.pairs.get_mut(&entry.qp_num) {
            pair.used -= releases;
        }
    }
    taken.len() as c_int
}

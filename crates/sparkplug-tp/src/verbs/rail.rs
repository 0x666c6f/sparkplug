//! One rail: a port of an adapter, the window registered with it, and the one reliable queue pair
//! to the peer that carries every write of the rail.
//!
//! `Rail::open` does what needs no peer: device, port and GID, protection domain, registration,
//! completion queue, queue pair in `INIT`, and a write of the rank to itself. `Rail::connect`
//! takes the peer's [`RailEnd`] and moves the queue pair to `RTR` and `RTS`. From then on
//! `Rail::post_message` posts the two writes of an exchange as one chain, and `Rail::poll`
//! reaps completions.
//!
//! - **Order.** The payload write and the flag write are on one reliable queue pair, in that
//!   order, and the region is registered without `IBV_ACCESS_RELAXED_ORDERING`: the adapter must
//!   not let the flag overtake the payload on its way to memory.
//! - **Inline flag.** The flag's eight bytes travel in the work request: the adapter does not
//!   fetch them, and the word they come from may change as soon as the post returns.
//! - **Completions.** Only the flag write asks for one. Completions of a queue pair come in order,
//!   so it also says that the adapter is done with the payload. A write that fails completes with
//!   its status whether it asked or not, and everything after it is flushed.
use super::ffi::{self, *};
use super::window::{Layout, Window, LINE};
use super::{check, port_state, Verbs};
use std::ffi::{c_int, c_uint};
use std::time::{Duration, Instant};
use std::{fmt, io};

/// Which port of which adapter a rail uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RailSpec {
    /// The verbs name of the device: `rocep1s0f0` and the like.
    pub device: String,
    /// From 1.
    pub port: u8,
    /// Entry of the port's GID table. `None` takes the RoCE v2 entry with an IPv4 address, else one
    /// with a routable IPv6 address, else a link-local one.
    pub gid_index: Option<u32>,
}

impl RailSpec {
    /// Port 1 of `device`, with a GID of its choice.
    pub fn new(device: impl Into<String>) -> RailSpec {
        RailSpec { device: device.into(), port: 1, gid_index: None }
    }

    /// `DEVICE[:PORT[:GID_INDEX]]`.
    pub fn parse(text: &str) -> Option<RailSpec> {
        let mut parts = text.split(':');
        let mut spec = RailSpec::new(parts.next().filter(|d| !d.is_empty())?);
        if let Some(port) = parts.next() {
            spec.port = port.parse().ok().filter(|&p| p > 0)?;
        }
        if let Some(index) = parts.next() {
            spec.gid_index = Some(index.parse().ok()?);
        }
        parts.next().is_none().then_some(spec)
    }
}

impl fmt::Display for RailSpec {
    /// What [`RailSpec::parse`] reads.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.device, self.port)?;
        self.gid_index.map_or(Ok(()), |index| write!(f, ":{index}"))
    }
}

/// How hard an adapter tries before it gives a write up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Persistence {
    /// It waits 4.096 µs · 2ⁿ for an acknowledgement, 1 to 31. To an adapter 0 means a wait without
    /// end, in which no write ever fails: a transport does not start with it.
    pub ack_timeout: u8,
    /// Then it sends again, this many times, 0 to 7.
    pub retries: u8,
}

/// What a rank must know of the other end of a rail: exchanged over the control connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RailEnd {
    pub qp_num: u32,
    /// The packet sequence number this end starts sending with, 24 bits.
    pub psn: u32,
    pub rkey: u32,
    /// Address of the window in the memory of its rank.
    pub base: u64,
    /// `enum ibv_mtu` of the port.
    pub mtu: u32,
    pub gid: [u8; 16],
}

impl RailEnd {
    pub const WORDS: usize = 10;

    pub fn encode(&self) -> [u32; RailEnd::WORDS] {
        let gid = |i: usize| u32::from_be_bytes([self.gid[4 * i], self.gid[4 * i + 1], self.gid[4 * i + 2], self.gid[4 * i + 3]]);
        [self.qp_num, self.psn, self.rkey, self.base as u32, (self.base >> 32) as u32, self.mtu, gid(0), gid(1), gid(2), gid(3)]
    }

    pub fn decode(w: &[u32; RailEnd::WORDS]) -> RailEnd {
        let mut gid = [0u8; 16];
        for (bytes, word) in gid.chunks_exact_mut(4).zip(&w[6..]) {
            bytes.copy_from_slice(&word.to_be_bytes());
        }
        RailEnd { qp_num: w[0], psn: w[1], rkey: w[2], base: u64::from(w[3]) | u64::from(w[4]) << 32, mtu: w[5], gid }
    }

    /// Refuses an end that no rank has, for a window of `bytes`: the numbers of the peer go into work
    /// requests, and its base into the address of every write.
    fn check(&self, bytes: usize) -> Result<(), String> {
        let is_mtu = (IBV_MTU_256 as u32..=IBV_MTU_4096 as u32).contains(&self.mtu);
        let is_window = self.base % LINE as u64 == 0 && self.base.checked_add(bytes as u64).is_some();
        if self.qp_num >> 24 == 0 && self.psn >> 24 == 0 && is_mtu && is_window {
            return Ok(());
        }
        Err(format!(
            "the peer names an end that cannot be: queue pair {:#x}, packet number {:#x}, MTU code {}, a window at {:#x}",
            self.qp_num, self.psn, self.mtu, self.base
        ))
    }
}

/// A verbs object and the function that releases it. The library stays loaded for the life of the
/// process ([`crate::dl::Library`]), so the function outlives the object.
struct Owned<T> {
    raw: *mut T,
    release: unsafe extern "C" fn(*mut T) -> c_int,
}

impl<T> Owned<T> {
    /// `raw` as `what` returned it: null means that it failed and set `errno`.
    fn new(what: &str, raw: *mut T, release: unsafe extern "C" fn(*mut T) -> c_int) -> Result<Owned<T>, String> {
        if raw.is_null() {
            return Err(format!("{what}: {}", io::Error::last_os_error()));
        }
        Ok(Owned { raw, release })
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: `raw` came from the create call that `release` belongs to and is released once.
        // The owner drops its objects before the ones they were made from.
        unsafe { (self.release)(self.raw) };
    }
}

/// Work requests a queue pair needs beside the two of each mailbox: greeting and abort.
const SPARE: usize = 2;

/// A connected or connecting queue pair with its registered window.
pub(crate) struct Rail {
    // Dropped in this order: each object before those it was made from.
    qp: Owned<ibv_qp>,
    cq: Owned<ibv_cq>,
    mr: Owned<ibv_mr>,
    pd: Owned<ibv_pd>,
    _context: Owned<ibv_context>,
    /// `rocep1s0f0 port 1`, for messages.
    name: String,
    port: u8,
    gid_index: u32,
    end: RailEnd,
    remote: Option<RailEnd>,
}

// SAFETY: verbs objects may be used from any thread; the queue pair and the completion queue are
// used by one thread at a time because every use needs `&mut self`.
unsafe impl Send for Rail {}

impl Rail {
    /// Opens the rail for `mailboxes` messages in flight and proves it by a write to itself.
    pub(crate) fn open(verbs: &Verbs, spec: &RailSpec, window: &Window, mailboxes: usize) -> Result<Rail, String> {
        let name = format!("{} port {}", spec.device, spec.port);
        let fail = |e: String| format!("{name}: {e}");
        let info = verbs.device(&spec.device)?;
        let attr = info.attr.as_ref().ok_or_else(|| fail(info.error.clone().unwrap_or_default()))?;
        let port = info.ports.iter().find(|p| p.port == spec.port).ok_or_else(|| fail(format!("the device has {} ports", info.ports.len())))?;
        if let Some(e) = &port.error {
            return Err(fail(e.clone()));
        }
        if port.attr.state != IBV_PORT_ACTIVE {
            return Err(fail(format!("the port is {}: is the cable in and the interface up?", port_state(port.attr.state))));
        }
        if port.attr.link_layer != IBV_LINK_LAYER_ETHERNET {
            return Err(fail("the port is not Ethernet; the data plane speaks RoCE v2".into()));
        }
        let gid = match spec.gid_index {
            Some(index) => port.gids.iter().find(|g| g.index == index).ok_or_else(|| fail(format!("entry {index} of the GID table is empty")))?,
            None => port.roce_v2_gid().ok_or_else(|| fail("no RoCE v2 entry in the GID table: does the interface have an address?".into()))?,
        };
        let depth = 2 * mailboxes + SPARE;
        let limit = attr.max_qp_wr.min(attr.max_cqe).max(0) as usize;
        if depth > limit {
            return Err(fail(format!("{mailboxes} mailboxes need {depth} work requests, the device takes {limit}")));
        }
        let largest = (0..window.layout().mailboxes()).map(|m| Layout::message_bytes(window.layout().capacity(m))).max().unwrap_or(0);
        if largest > port.attr.max_msg_sz as usize {
            return Err(fail(format!("a message of {largest} B is larger than the port's {} B", port.attr.max_msg_sz)));
        }

        let context = Owned::new("ibv_open_device", verbs.open(&spec.device).map_err(fail)?, verbs.close_device).map_err(fail)?;
        // SAFETY: the context is open; the domain is released before it.
        let pd = Owned::new("ibv_alloc_pd", unsafe { (verbs.alloc_pd)(context.raw) }, verbs.dealloc_pd).map_err(fail)?;
        let access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        // SAFETY: the range is the whole window, which outlives the rail (its owner drops the
        // rails first).
        let mr = unsafe { (verbs.reg_mr)(pd.raw, window.base().cast(), window.layout().bytes(), access) };
        let mr =
            Owned::new("ibv_reg_mr", mr, verbs.dereg_mr).map_err(|e| fail(format!("{e}, for {} B of window{}", window.layout().bytes(), memlock_hint())))?;
        // SAFETY: a polled queue: no channel, no context pointer, completion vector 0. It holds a
        // completion for every work request, since all of them complete when the queue pair fails.
        let cq = unsafe { (verbs.create_cq)(context.raw, depth as c_int, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        let cq = Owned::new("ibv_create_cq", cq, verbs.destroy_cq).map_err(fail)?;
        let qp = create_qp(verbs, &pd, &cq, depth).map_err(fail)?;
        // SAFETY: both objects are live; the fields are plain data the provider filled.
        let (qp_num, rkey) = unsafe { ((*qp.raw).qp_num, (*mr.raw).rkey) };
        let end = RailEnd { qp_num, psn: random_psn(), rkey, base: window.address(0), mtu: port.attr.active_mtu as u32, gid: gid.gid };
        let mut rail = Rail { qp, cq, mr, pd, _context: context, port: spec.port, gid_index: gid.index, end, remote: None, name: name.clone() };
        rail.init(verbs, rail.qp.raw).map_err(fail)?;
        rail.self_test(verbs, window).map_err(|e| fail(format!("a write to itself failed: {e}")))?;
        Ok(rail)
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// What the peer needs to connect to this end.
    pub(crate) fn end(&self) -> RailEnd {
        self.end
    }

    fn init(&self, verbs: &Verbs, qp: *mut ibv_qp) -> Result<(), String> {
        let mut attr = zeroed_attr();
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = self.port;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE as c_uint;
        modify(verbs, qp, &mut attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS, "to INIT")
    }

    /// `INIT` to `RTS`: this end sends with `psn` to `remote`.
    fn ready(&self, verbs: &Verbs, qp: *mut ibv_qp, psn: u32, remote: &RailEnd, persistence: Persistence) -> Result<(), String> {
        let mut attr = zeroed_attr();
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = self.end.mtu.min(remote.mtu) as c_int;
        attr.dest_qp_num = remote.qp_num;
        attr.rq_psn = remote.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = self.port;
        attr.ah_attr.grh.dgid = ibv_gid { raw: remote.gid };
        attr.ah_attr.grh.sgid_index = self.gid_index as u8;
        attr.ah_attr.grh.hop_limit = 64;
        let mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        modify(verbs, qp, &mut attr, mask, "to RTR")?;
        let mut attr = zeroed_attr();
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = psn;
        attr.timeout = persistence.ack_timeout;
        attr.retry_cnt = persistence.retries;
        attr.rnr_retry = 7;
        attr.max_rd_atomic = 1;
        let mask = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_TIMEOUT;
        modify(verbs, qp, &mut attr, mask, "to RTS")
    }

    /// Connects to the peer's end, whose window has the layout of `window`. The peer may write from its
    /// own `connect` on, this end from now.
    pub(crate) fn connect(&mut self, verbs: &Verbs, window: &Window, remote: &RailEnd, persistence: Persistence) -> Result<(), String> {
        let ready = remote.check(window.layout().bytes()).and_then(|()| self.ready(verbs, self.qp.raw, self.end.psn, remote, persistence));
        ready.map_err(|e| format!("{}: {e}", self.name))?;
        self.remote = Some(*remote);
        Ok(())
    }

    /// One write from this window to this window through a queue pair connected to itself: it
    /// proves this crate's mirror of the verbs structs and of the function table against the
    /// provider that is loaded, before a peer is involved (ADR-009 "Providers").
    fn self_test(&mut self, verbs: &Verbs, window: &Window) -> Result<(), String> {
        let qp = create_qp(verbs, &self.pd, &self.cq, 1)?;
        self.init(verbs, qp.raw)?;
        // SAFETY: the queue pair is live.
        let own = RailEnd { qp_num: unsafe { (*qp.raw).qp_num }, ..self.end };
        self.ready(verbs, qp.raw, own.psn, &own, Persistence { ack_timeout: 14, retries: 7 })?;
        let word = window.word(window.layout().self_test());
        word.store(0, std::sync::atomic::Ordering::Relaxed);
        let token = u64::from(own.qp_num) << 32 | u64::from(own.psn) | 1 << 63;
        post_word(qp.raw, &own, window.layout().self_test(), token, 0)?;
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut completed = 0;
        while completed == 0 {
            completed = self.poll(|_| ())?;
            if completed == 0 && Instant::now() >= deadline {
                return Err("no completion within a second".into());
            }
        }
        match word.load(std::sync::atomic::Ordering::Acquire) {
            found if found == token => Ok(()),
            found => Err(format!("it completed, but the word is {found:#x} and not {token:#x}")),
        }
    }

    fn remote(&self) -> Result<RailEnd, String> {
        self.remote.ok_or_else(|| "the queue pair is not connected".into())
    }

    /// Posts message `seq` of `values` values from the send area of mailbox `m`: the message, then
    /// its flag. The completion reports `m`.
    pub(crate) fn post_message(&mut self, window: &Window, m: usize, seq: u64, values: usize) -> Result<(), String> {
        let (layout, remote) = (window.layout(), self.remote()?);
        // SAFETY: the region is live; its key is plain data.
        let lkey = unsafe { (*self.mr.raw).lkey };
        let mut message = ibv_sge { addr: window.address(layout.send(m)), length: Layout::message_bytes(values) as u32, lkey };
        let mut flag = ibv_sge { addr: std::ptr::from_ref(&seq) as u64, length: 8, lkey: 0 };
        let mut second = write_to(&remote, layout.flag(m), &mut flag, IBV_SEND_INLINE | IBV_SEND_SIGNALED, m as u64);
        let mut first = write_to(&remote, layout.receive(m), &mut message, 0, m as u64);
        first.next = &mut second;
        post(self.qp.raw, &mut first)
    }

    /// Posts one word into the peer's window; the completion reports `id`.
    pub(crate) fn post_word(&mut self, at: usize, value: u64, id: u64) -> Result<(), String> {
        post_word(self.qp.raw, &self.remote()?, at, value, id)
    }

    /// Reports every completed write that asked for it to `done` and returns how many there were.
    /// An error is the first write that failed: the queue pair is dead from then on.
    pub(crate) fn poll(&mut self, mut done: impl FnMut(u64)) -> Result<usize, String> {
        let mut completions = [ibv_wc::default(); 16];
        let mut total = 0;
        loop {
            // SAFETY: the queue is live and the array holds 16 entries.
            let n = unsafe { ffi::poll_cq(self.cq.raw, completions.len() as c_int, completions.as_mut_ptr()) };
            if n < 0 {
                return Err(format!("ibv_poll_cq failed with {n}"));
            }
            for wc in &completions[..n as usize] {
                if wc.status != IBV_WC_SUCCESS {
                    return Err(format!("work request {:#x}: {}, vendor error {:#x}", wc.wr_id, wc_status(wc.status), wc.vendor_err));
                }
                done(wc.wr_id);
            }
            total += n as usize;
            if (n as usize) < completions.len() {
                return Ok(total);
            }
        }
    }
}

fn zeroed_attr() -> ibv_qp_attr {
    // SAFETY: plain data for which all-zero is valid, as C callers initialise it.
    unsafe { std::mem::zeroed() }
}

fn create_qp(verbs: &Verbs, pd: &Owned<ibv_pd>, cq: &Owned<ibv_cq>, depth: usize) -> Result<Owned<ibv_qp>, String> {
    // SAFETY: plain data; all-zero means no context, no shared receive queue, no signal for all.
    let mut init: ibv_qp_init_attr = unsafe { std::mem::zeroed() };
    (init.send_cq, init.recv_cq, init.qp_type) = (cq.raw, cq.raw, IBV_QPT_RC);
    // Nothing is received: one entry, since not every provider takes zero.
    init.cap = ibv_qp_cap { max_send_wr: depth as u32, max_recv_wr: 1, max_send_sge: 1, max_recv_sge: 1, max_inline_data: 8 };
    // SAFETY: the domain and the queue are live and of one context.
    let raw = unsafe { (verbs.create_qp)(pd.raw, &mut init) };
    Owned::new("ibv_create_qp", raw, verbs.destroy_qp)
}

fn modify(verbs: &Verbs, qp: *mut ibv_qp, attr: &mut ibv_qp_attr, mask: c_int, step: &str) -> Result<(), String> {
    // SAFETY: the queue pair is live and the attributes named by the mask are set.
    check(&format!("ibv_modify_qp {step}"), unsafe { (verbs.modify_qp)(qp, attr, mask) })
}

/// An RDMA WRITE of `source` into the peer's window at `at`.
fn write_to(remote: &RailEnd, at: usize, source: &mut ibv_sge, flags: c_uint, id: u64) -> ibv_send_wr {
    // SAFETY: plain data; all-zero ends the chain and names nothing.
    let mut wr: ibv_send_wr = unsafe { std::mem::zeroed() };
    (wr.wr_id, wr.sg_list, wr.num_sge, wr.opcode, wr.send_flags) = (id, source, 1, IBV_WR_RDMA_WRITE, flags);
    wr.wr.rdma = ibv_send_wr_rdma { remote_addr: remote.base + at as u64, rkey: remote.rkey };
    wr
}

fn post_word(qp: *mut ibv_qp, remote: &RailEnd, at: usize, value: u64, id: u64) -> Result<(), String> {
    let mut source = ibv_sge { addr: std::ptr::from_ref(&value) as u64, length: 8, lkey: 0 };
    let mut wr = write_to(remote, at, &mut source, IBV_SEND_INLINE | IBV_SEND_SIGNALED, id);
    post(qp, &mut wr)
}

fn post(qp: *mut ibv_qp, first: &mut ibv_send_wr) -> Result<(), String> {
    let mut bad = std::ptr::null_mut();
    // SAFETY: the queue pair is live; the chain, its gather lists and its inline sources live on
    // the stack of the callers until this returns, and the provider copies them before that. The
    // one source it reads later is the registered send area.
    check("ibv_post_send", unsafe { ffi::post_send(qp, first, &mut bad) })
}

/// A start for the packet sequence numbers, 24 bits, that a late packet of an earlier connection
/// between the same two adapters is unlikely to share.
fn random_psn() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.finish() as u32 & 0xff_ffff
}

/// Registration locks the pages: the usual reason for a refusal is the limit on locked memory.
fn memlock_hint() -> String {
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `limit` is writable.
    let known = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } == 0;
    match limit.rlim_cur {
        soft if known && soft != libc::RLIM_INFINITY => format!(" (this process may lock {soft} B: ulimit -l)"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rail_is_named_by_device_port_and_gid() {
        let spec = |port, gid_index| Some(RailSpec { device: "rocep1s0f0".into(), port, gid_index });
        assert_eq!(RailSpec::parse("rocep1s0f0"), spec(1, None));
        assert_eq!(RailSpec::parse("rocep1s0f0:2"), spec(2, None));
        assert_eq!(RailSpec::parse("rocep1s0f0:1:3"), spec(1, Some(3)));
        for text in ["rocep1s0f0:2", "rocep1s0f0:1:3"] {
            assert_eq!(RailSpec::parse(text).unwrap().to_string(), text);
        }
        for bad in ["", ":1", "rocep1s0f0:0", "rocep1s0f0:", "rocep1s0f0:one", "rocep1s0f0:1:x", "rocep1s0f0:1:3:4"] {
            assert_eq!(RailSpec::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn an_end_survives_the_control_connection() {
        let end = RailEnd {
            qp_num: 0x00ab_cdef,
            psn: 0xff_ffff,
            rkey: 0x1234_5678,
            base: 0xffff_9abc_def0_1000,
            mtu: 5,
            gid: std::net::Ipv6Addr::from([0, 0, 0, 0, 0, 0xffff, 0xc0a8, 0x6401]).octets(),
        };
        assert_eq!(RailEnd::decode(&end.encode()), end);
        assert!(random_psn() <= 0xff_ffff);
    }

    #[test]
    fn an_end_that_cannot_be_is_refused() {
        let bytes = 1 << 20;
        let end = RailEnd { qp_num: 0xff_ffff, psn: 0xff_ffff, rkey: u32::MAX, base: u64::MAX - bytes as u64 - 4095, mtu: 5, gid: [0xff; 16] };
        assert_eq!(end.check(bytes), Ok(()), "every number at its limit");
        for bad in [
            RailEnd { qp_num: 1 << 24, ..end },
            RailEnd { psn: 1 << 24, ..end },
            RailEnd { mtu: 0, ..end },
            RailEnd { mtu: 6, ..end },
            RailEnd { mtu: u32::MAX, ..end },
            // The last page: the window would end beyond the address space.
            RailEnd { base: u64::MAX - 4095, ..end },
            RailEnd { base: 0x7f00_0000_1008, ..end },
        ] {
            let why = bad.check(bytes).unwrap_err();
            assert!(why.contains(&format!("a window at {:#x}", bad.base)), "{why}");
        }
    }
}

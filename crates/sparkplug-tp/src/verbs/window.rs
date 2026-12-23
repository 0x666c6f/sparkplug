//! The exchange window (ADR-009 "Exchange protocol"): one page-aligned region of host memory per
//! rank, registered with every adapter it uses. The CUDA backend registers the same region with
//! `cudaHostRegister`, so that a kernel's epilogue and prologue take the place of [`Window::fill`]
//! and [`Window::take`] without a change to what lies in memory.
//!
//! ```text
//! header        one line each: abort word, self-test word, one greeting word per rail
//! doorbells     8 B per mailbox: the sequence number of the newest message in its send area
//! per mailbox   send area      [ descriptor line ][ payload, padded to a line ]
//!               receive area   [ descriptor line ][ payload, padded to a line ][ flag line ]
//! ```
//!
//! A line is 128 B, the device's cache line. The descriptor holds the sequence number and the
//! number of FP32 values of the message behind it.
//!
//! **Sending** is three steps in the sender's own memory: payload, descriptor, then the doorbell
//! with `Release` (`st.release.sys` on the device). Whoever posts, a proxy thread or the caller,
//! loads the doorbell with `Acquire`, writes descriptor and payload as one RDMA WRITE into the
//! receive area of the same mailbox in the peer's window, and then the sequence number into its
//! flag. Both writes are on one reliable queue pair, which delivers in order: the flag publishes
//! the message.
//!
//! **Receiving.** The flag says which message is complete; the descriptor says which message the
//! area holds. They differ in two cases: the next message has begun to arrive, or the flag has
//! overtaken its payload. Both are the reader's cue that the payload is not the message it asked
//! for. An area is read between two looks at the descriptor, and since a write lands front to
//! back, a payload that changed under the reader shows a changed descriptor at the second look.
//!
//! Every word another party may write at any time is an atomic here, payload included: a broken
//! protocol gives a wrong value and an error, not undefined behaviour.
use std::sync::atomic::{fence, AtomicU64, Ordering};

/// Bytes of a line: descriptor, flag and every word of the header have one of their own.
pub const LINE: usize = 128;
const WORD: usize = 8;

/// Where everything lies in a window, in bytes from its start. A function of the mailboxes'
/// capacities and the number of rails, so that two ranks with the same options agree on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    rails: usize,
    capacities: Vec<usize>,
    /// Start of the send area of each mailbox.
    areas: Vec<usize>,
    bytes: usize,
}

/// Payload bytes of `values` FP32 values, padded to whole words; `None` if they overflow.
fn payload_bytes(values: usize) -> Option<usize> {
    values.div_ceil(2).checked_mul(WORD)
}

impl Layout {
    /// `None` if the window would not fit the address space.
    pub fn new(capacities: &[usize], rails: usize) -> Option<Layout> {
        let lines = |bytes: usize| bytes.checked_next_multiple_of(LINE);
        let mut at = LINE.checked_mul(2usize.checked_add(rails)?)?;
        at = at.checked_add(lines(capacities.len().checked_mul(WORD)?)?)?;
        let mut areas = Vec::with_capacity(capacities.len());
        for &values in capacities {
            areas.push(at);
            let payload = lines(payload_bytes(values)?)?;
            // Send: descriptor and payload. Receive: descriptor, payload and flag.
            at = at.checked_add(payload.checked_mul(2)?)?.checked_add(3 * LINE)?;
        }
        isize::try_from(at).ok()?;
        Some(Layout { rails, capacities: capacities.to_vec(), areas, bytes: at })
    }

    /// Bytes of the whole window.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn mailboxes(&self) -> usize {
        self.capacities.len()
    }

    /// FP32 values mailbox `m` holds.
    pub fn capacity(&self, m: usize) -> usize {
        self.capacities[m]
    }

    /// The sticky abort word: 0, or anything else once TP = 2 is over.
    pub fn abort(&self) -> usize {
        0
    }

    /// The word a rank writes to itself at start, to prove its copy of the verbs ABI.
    pub fn self_test(&self) -> usize {
        LINE
    }

    /// The word the peer writes first on rail `rail`.
    pub fn greeting(&self, rail: usize) -> usize {
        assert!(rail < self.rails);
        LINE * (2 + rail)
    }

    /// The doorbell of mailbox `m`: written by this rank, read by whoever posts for it.
    pub fn doorbell(&self, m: usize) -> usize {
        assert!(m < self.mailboxes());
        LINE * (2 + self.rails) + WORD * m
    }

    /// The descriptor of the message to send; its payload follows one line later.
    pub fn send(&self, m: usize) -> usize {
        self.areas[m]
    }

    /// The descriptor of the received message; its payload follows one line later.
    pub fn receive(&self, m: usize) -> usize {
        self.areas[m] + self.message_lines(m)
    }

    /// The flag the peer raises after a message is in the receive area.
    pub fn flag(&self, m: usize) -> usize {
        self.receive(m) + self.message_lines(m)
    }

    /// Bytes an area takes for its largest message, in whole lines.
    fn message_lines(&self, m: usize) -> usize {
        Layout::message_bytes(self.capacities[m]).next_multiple_of(LINE)
    }

    /// Bytes from the descriptor to the end of a message of `values` values: what one RDMA WRITE
    /// carries. `usize::MAX` for a message no layout holds.
    pub fn message_bytes(values: usize) -> usize {
        payload_bytes(values).map_or(usize::MAX, |payload| payload.saturating_add(LINE))
    }
}

/// What a mailbox says about the message it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Descriptor {
    pub seq: u64,
    /// FP32 values in the payload.
    pub values: u64,
}

/// What a look into a receive area found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Taken {
    /// The message asked for, whole.
    Whole,
    /// The area holds this message, not the one asked for, before the copy or after it.
    Other(Descriptor),
    /// The right message with another number of values.
    Length(u64),
}

/// The memory of a window.
#[derive(Debug)]
pub struct Window {
    base: std::ptr::NonNull<AtomicU64>,
    layout: Layout,
}

// SAFETY: the memory is a private mapping owned by this value, and every access goes through
// `AtomicU64`s.
unsafe impl Send for Window {}
// SAFETY: as above.
unsafe impl Sync for Window {}

impl Window {
    /// Zeroed, page-aligned memory for `layout`, which a child process does not inherit: with a
    /// copy-on-write copy in a child, the pages an adapter was given could stop being this
    /// process's pages.
    pub fn new(layout: Layout) -> std::io::Result<Window> {
        // SAFETY: a new anonymous private mapping; no existing memory is touched.
        let base =
            unsafe { libc::mmap(std::ptr::null_mut(), layout.bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        if base == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // Owned from here on: a failure below unmaps it.
        let window = Window { base: std::ptr::NonNull::new(base.cast()).expect("mmap does not return address 0"), layout };
        // SAFETY: the range is the mapping made above.
        if unsafe { libc::madvise(base, window.layout.bytes, libc::MADV_DONTFORK) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(window)
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The first byte, for `ibv_reg_mr` and `cudaHostRegister`.
    pub fn base(&self) -> *mut u8 {
        self.base.as_ptr().cast()
    }

    /// The address of a byte of the window, as a work request names it.
    pub fn address(&self, offset: usize) -> u64 {
        debug_assert!(offset < self.layout.bytes);
        self.base() as u64 + offset as u64
    }

    /// The word at `offset`.
    pub fn word(&self, offset: usize) -> &AtomicU64 {
        &self.words(offset, 1)[0]
    }

    fn words(&self, offset: usize, count: usize) -> &[AtomicU64] {
        // Checked: a sum that wrapped would pass for an offset inside the window.
        let end = count.checked_mul(WORD).and_then(|bytes| offset.checked_add(bytes));
        assert!(
            offset % WORD == 0 && end.is_some_and(|end| end <= self.layout.bytes),
            "{count} words at {offset} are not words of a window of {} bytes",
            self.layout.bytes
        );
        // SAFETY: the range is inside the mapping (just checked), which is aligned to a page and
        // lives as long as `self`; zeroed memory is valid for `AtomicU64`, and all access to it
        // is atomic.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr().add(offset / WORD), count) }
    }

    fn descriptor(&self, at: usize) -> Descriptor {
        let words = self.words(at, 2);
        Descriptor { seq: words[0].load(Ordering::Relaxed), values: words[1].load(Ordering::Relaxed) }
    }

    /// Leaves message `seq` in the send area of mailbox `m` and rings its doorbell. The adapter
    /// must be done with the message before, and the payload must fit the mailbox.
    pub fn fill(&self, m: usize, seq: u64, payload: &[f32]) {
        assert!(payload.len() <= self.layout.capacity(m));
        let at = self.layout.send(m);
        let header = self.words(at, 2);
        header[0].store(seq, Ordering::Relaxed);
        header[1].store(payload.len() as u64, Ordering::Relaxed);
        let words = self.words(at + LINE, payload.len().div_ceil(2));
        for (word, pair) in words.iter().zip(payload.chunks(2)) {
            let (a, b) = (pair[0].to_ne_bytes(), pair.get(1).copied().unwrap_or(0.0).to_ne_bytes());
            word.store(u64::from_ne_bytes([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]), Ordering::Relaxed);
        }
        self.word(self.layout.doorbell(m)).store(seq, Ordering::Release);
    }

    /// The doorbell of mailbox `m`: the sequence number of the newest message that is ready to be
    /// posted, 0 before the first.
    pub fn rung(&self, m: usize) -> u64 {
        self.word(self.layout.doorbell(m)).load(Ordering::Acquire)
    }

    /// The message whose doorbell was rung last on mailbox `m`.
    pub fn announced(&self, m: usize) -> Descriptor {
        let seq = self.rung(m);
        Descriptor { seq, values: self.descriptor(self.layout.send(m)).values }
    }

    /// The flag of mailbox `m`: the sequence number of the newest message that arrived whole.
    pub fn flag(&self, m: usize) -> u64 {
        self.word(self.layout.flag(m)).load(Ordering::Acquire)
    }

    /// What the receive area of mailbox `m` holds or is about to hold.
    pub fn held(&self, m: usize) -> Descriptor {
        self.descriptor(self.layout.receive(m))
    }

    /// Copies message `seq` out of the receive area of mailbox `m`, once its flag was seen.
    pub fn take(&self, m: usize, seq: u64, out: &mut [f32]) -> Taken {
        let before = self.held(m);
        if before.seq != seq {
            return Taken::Other(before);
        }
        if before.values != out.len() as u64 || out.len() > self.layout.capacity(m) {
            return Taken::Length(before.values);
        }
        let words = self.words(self.layout.receive(m) + LINE, out.len().div_ceil(2));
        for (pair, word) in out.chunks_mut(2).zip(words) {
            let b = word.load(Ordering::Relaxed).to_ne_bytes();
            pair[0] = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            if let Some(second) = pair.get_mut(1) {
                *second = f32::from_ne_bytes([b[4], b[5], b[6], b[7]]);
            }
        }
        // The payload was loaded before what follows: if one of those loads saw a word of the next
        // message, this one sees its descriptor, which landed earlier.
        fence(Ordering::Acquire);
        match self.held(m) {
            after if after == before => Taken::Whole,
            after => Taken::Other(after),
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`, unmapped once; every adapter has deregistered it,
        // since its users drop their rails before the window.
        unsafe { libc::munmap(self.base.as_ptr().cast(), self.layout.bytes) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn areas_are_disjoint_aligned_and_inside_the_window() {
        let capacities = [0, 1, 31, 32, 33, 9_216, 4_096];
        for rails in [1, 2, 4] {
            let l = Layout::new(&capacities, rails).unwrap();
            // (start, bytes) of everything the layout names.
            let mut parts = vec![(l.abort(), WORD), (l.self_test(), WORD)];
            parts.extend((0..rails).map(|r| (l.greeting(r), WORD)));
            for (m, &values) in capacities.iter().enumerate() {
                parts.push((l.doorbell(m), WORD));
                for at in [l.send(m), l.receive(m), l.flag(m)] {
                    assert_eq!(at % LINE, 0, "mailbox {m}");
                }
                parts.extend([(l.send(m), Layout::message_bytes(values)), (l.receive(m), Layout::message_bytes(values)), (l.flag(m), WORD)]);
            }
            parts.sort_unstable();
            for pair in parts.windows(2) {
                assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{pair:?} overlap with {rails} rails");
            }
            let last = parts.last().unwrap();
            assert!(last.0 + last.1 <= l.bytes());
            // Words that different parties write never share a line, except the doorbells of one rank.
            let lines: Vec<usize> = (0..capacities.len()).map(|m| l.flag(m) / LINE).chain((0..rails).map(|r| l.greeting(r) / LINE)).chain([0, 1]).collect();
            assert_eq!(lines.iter().collect::<std::collections::HashSet<_>>().len(), lines.len());
        }
        assert_eq!(Layout::new(&[usize::MAX / 8], 1), None);
        assert_eq!(Layout::new(&[usize::MAX], 1), None);
    }

    /// The window of the whole step graph, two banks per exchange point, is the one the plan
    /// accounts for ([`crate::rankview::Plan::exchange_window_bytes`]) plus the lines around each
    /// message: 0.13 %.
    #[test]
    fn the_window_of_the_step_graph_has_the_size_the_plan_accounts_for() {
        use crate::rankview::{Deployment, Plan, StepShape};
        let (plan, deployment) = (Plan::nemochonk_nano(), Deployment::DEFAULT);
        let rows = |p: &crate::rankview::ExchangePoint| if p.draft.is_some() { deployment.max_draft_rows } else { deployment.max_rows } as usize;
        let points = plan.exchange_points(&StepShape::C1_K2);
        let capacities: Vec<usize> = points.iter().flat_map(|p| [rows(p) * p.width as usize; crate::collective::BANKS]).collect();
        assert_eq!(capacities.len(), 222);
        let bytes = Layout::new(&capacities, 2).unwrap().bytes() as u64;
        let header = 4 * LINE + (222 * WORD).next_multiple_of(LINE);
        assert_eq!(bytes, (capacities.iter().sum::<usize>() * 2 * 4 + 222 * 3 * LINE + header) as u64);
        let planned = plan.exchange_window_bytes(&deployment);
        assert!(bytes > planned && bytes - planned < planned / 700, "{bytes} B against {planned} B planned");
    }

    #[test]
    fn a_message_goes_through_a_window_and_a_changed_one_shows() {
        let w = Window::new(Layout::new(&[4, 5], 1).unwrap()).unwrap();
        assert_eq!((w.announced(1), w.flag(1)), (Descriptor { seq: 0, values: 0 }, 0));
        let payload = [1.5, -0.0, f32::NAN, f32::INFINITY, 1e-40];
        w.fill(1, 7, &payload);
        assert_eq!(w.announced(1), Descriptor { seq: 7, values: 5 });
        // What the adapter does: the message, then the flag.
        let (from, to) = (w.layout().send(1), w.layout().receive(1));
        let deliver = |bytes: usize| {
            for at in (0..bytes).step_by(WORD) {
                w.word(to + at).store(w.word(from + at).load(Ordering::Relaxed), Ordering::Relaxed);
            }
        };
        let mut out = [0f32; 5];
        assert_eq!(w.take(1, 7, &mut out), Taken::Other(Descriptor { seq: 0, values: 0 }), "nothing arrived");
        deliver(Layout::message_bytes(5));
        assert_eq!(w.take(1, 7, &mut out), Taken::Whole);
        assert_eq!(out.map(f32::to_bits), payload.map(f32::to_bits), "bit for bit, NaN and subnormals included");
        assert_eq!(w.take(1, 7, &mut [0f32; 3]), Taken::Length(5));
        // The next message has begun to arrive: only its descriptor and first values are there.
        w.fill(1, 8, &[2.0; 5]);
        deliver(LINE + WORD);
        assert_eq!(w.take(1, 7, &mut out), Taken::Other(Descriptor { seq: 8, values: 5 }));
        assert_eq!(w.announced(0).seq, 0, "the other mailbox is untouched");
    }

    /// `word` is public, and what it returns is dereferenced: no offset may lead outside, the ones
    /// whose end wraps around the address space included.
    #[test]
    fn a_word_outside_the_window_is_refused_and_not_reached() {
        let w = Window::new(Layout::new(&[4], 1).unwrap()).unwrap();
        let bytes = w.layout().bytes();
        assert_eq!(w.word(bytes - WORD).load(Ordering::Relaxed), 0, "the last word");
        for outside in [bytes, bytes - 4, bytes + WORD, usize::MAX - 7, usize::MAX - 15, usize::MAX] {
            let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.word(outside).load(Ordering::Relaxed))).unwrap_err();
            let why = refused.downcast_ref::<String>().expect("a message");
            assert!(why.contains(&format!("1 words at {outside} are not words of a window of {bytes} bytes")), "{why}");
        }
        let many = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.words(0, usize::MAX / WORD + 2).len()));
        assert!(many.unwrap_err().downcast_ref::<String>().is_some_and(|why| why.contains("are not words of a window")), "a length that wraps to one word");
    }

    #[test]
    fn a_child_process_does_not_inherit_the_window() {
        let w = Window::new(Layout::new(&[1024], 1).unwrap()).unwrap();
        let at = w.base() as usize;
        let map = std::fs::read_to_string("/proc/self/smaps").unwrap();
        // The entry that holds the window. It need not begin there: the kernel joins neighbours of
        // one kind, such as the window of a test that runs at the same time.
        let range = |line: &str| {
            let (from, to) = line.split_whitespace().next()?.split_once('-')?;
            Some(usize::from_str_radix(from, 16).ok()?..usize::from_str_radix(to, 16).ok()?)
        };
        let mut lines = map.lines().skip_while(|l| !range(l).is_some_and(|r| r.contains(&at)));
        let flags = lines.find(|l| l.starts_with("VmFlags:")).expect("the window is mapped, and the kernel prints VmFlags");
        assert!(flags.split_whitespace().any(|f| f == "dc"), "dc is `do not copy area on fork`: {flags}");
    }
}

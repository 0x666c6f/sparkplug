//! The receive area of one (source rank, channel) of the TCP transport: written by the
//! connection's receive thread straight from the socket, read by `get` and `peek`.
//!
//! On the device a mailbox is one region the network adapter writes, then a flag it raises. Here
//! the writer is a thread that `recv`s the payload into the mailbox itself — no buffer in
//! between — and the readers are other threads, so the region must never be read while it is
//! being written. A mailbox therefore has **two slots**: the writer fills the one that is not
//! published, and a reader pins the published one while it copies.
//!
//! **Slot protocol.** Message `n` (counted from 1) lives in slot `n % 2`, and `published` is the
//! newest complete message. A reader loads `published`, raises the reader count of that slot,
//! and loads `published` again: if it moved, the slot may be refilled, and the reader lets go and
//! starts over with the newer message. The writer of message `n + 2` — the next one into slot
//! `n % 2` — first waits until that slot's reader count is zero. All four operations are
//! sequentially consistent, so of a reader's increment and the writer's last look at the count,
//! one comes first: if the increment, the writer waits for the copy; if the look, the reader's
//! second load already sees `published ≥ n + 1` and it backs off before touching the slot. No
//! slot is read while it is written, in any interleaving.
//!
//! The writer waits only for copies that are under way, and a copy never blocks; a reader never
//! waits for the writer, and always finds the newest complete message: a `peek` during a long
//! receive returns the previous message whole, not half of the next.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

struct Slot {
    seq: UnsafeCell<u64>,
    len: UnsafeCell<usize>,
    values: UnsafeCell<Box<[f32]>>,
}

/// One mailbox: two slots, the count of messages published and the flag.
pub(crate) struct Mailbox {
    /// Messages published so far; message `n` is in slot `n % 2`. 0: none yet.
    published: AtomicU64,
    /// The sequence number of the newest message: the flag word that `get` spins on.
    flag: AtomicU64,
    readers: [AtomicU32; 2],
    slots: [Slot; 2],
}

/// A reader's hold on a slot. It ends with the scope, also when the reader panics: the writer waits
/// for the count of the slot to fall and would wait for ever.
struct Hold<'a>(&'a AtomicU32);

impl<'a> Hold<'a> {
    fn new(readers: &'a AtomicU32) -> Hold<'a> {
        readers.fetch_add(1, SeqCst);
        Hold(readers)
    }
}

impl Drop for Hold<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

// SAFETY: every access to a slot's `UnsafeCell`s follows the slot protocol of the module
// documentation: the single writer fills a slot only while no reader holds it and while it is
// not the published one, and readers touch only a slot they hold. The atomics need no argument.
unsafe impl Sync for Mailbox {}

/// The bytes of `values`, for `sendmsg`.
pub(crate) fn as_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: an f32 has no padding, u8 has alignment 1, and the length is the exact byte length
    // of the same allocation; the borrow keeps it alive and immutable.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

fn as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: as in `as_bytes`, and every bit pattern written through the bytes is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

impl Mailbox {
    /// A mailbox for at most `capacity` values. The slots are zeroed allocations, which the
    /// kernel backs with memory only where a message lands.
    pub(crate) fn new(capacity: usize) -> Mailbox {
        let slot = || Slot { seq: UnsafeCell::new(0), len: UnsafeCell::new(0), values: UnsafeCell::new(vec![0f32; capacity].into_boxed_slice()) };
        Mailbox { published: AtomicU64::new(0), flag: AtomicU64::new(0), readers: [AtomicU32::new(0), AtomicU32::new(0)], slots: [slot(), slot()] }
    }

    /// The flag: the sequence number of the newest complete message, 0 before the first.
    pub(crate) fn flag(&self) -> u64 {
        self.flag.load(SeqCst)
    }

    /// Fills the next slot with `len` values through `fill`, which receives the slot as bytes,
    /// then publishes it under `seq` and raises the flag. If `fill` fails nothing is published.
    ///
    /// Only one thread may write a mailbox (the receive thread of its connection), and `len` must
    /// not exceed the capacity.
    pub(crate) fn write<E>(&self, seq: u64, len: usize, fill: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Result<(), E> {
        let n = self.published.load(SeqCst) + 1;
        let index = (n % 2) as usize;
        // The slot held message n − 2: wait for the copies of it that are under way.
        while self.readers[index].load(SeqCst) != 0 {
            std::hint::spin_loop();
        }
        let slot = &self.slots[index];
        // SAFETY: slot `index` is not the published one (that is `n − 1`), its reader count was
        // seen at zero after `published` reached `n − 1`, so no reader holds it or can take it
        // before `published` moves again (module documentation); this thread is the only writer.
        let values = unsafe { &mut *slot.values.get() };
        fill(as_bytes_mut(&mut values[..len]))?;
        // SAFETY: as above; the reads of these two fields by readers happen only after they
        // observe `published == n`, which is stored below.
        unsafe {
            *slot.seq.get() = seq;
            *slot.len.get() = len;
        }
        self.published.store(n, SeqCst);
        // The flag goes last and publishes everything above.
        self.flag.store(seq, SeqCst);
        Ok(())
    }

    /// Runs `read` on the newest complete message — its sequence number and its values — while
    /// holding its slot. `None` before the first message.
    pub(crate) fn read<R>(&self, read: impl FnOnce(u64, &[f32]) -> R) -> Option<R> {
        loop {
            let n = self.published.load(SeqCst);
            if n == 0 {
                return None;
            }
            let index = (n % 2) as usize;
            let _hold = Hold::new(&self.readers[index]);
            if self.published.load(SeqCst) != n {
                // A newer message is complete and this slot may be refilled: take the newer one.
                continue;
            }
            let slot = &self.slots[index];
            // SAFETY: this thread holds slot `index` (its count is raised and `published` still
            // equals `n` after the raise), so the writer does not touch it until the count drops;
            // the writer's stores to the slot happened before its store of `published == n`.
            return Some(unsafe {
                let len = *slot.len.get();
                read(*slot.seq.get(), &(&*slot.values.get())[..len])
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn fill_with(value: f32) -> impl FnOnce(&mut [u8]) -> Result<(), ()> {
        move |bytes| {
            for chunk in bytes.chunks_exact_mut(4) {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(())
        }
    }

    #[test]
    fn a_mailbox_holds_the_newest_complete_message() {
        let m = Mailbox::new(4);
        assert_eq!((m.flag(), m.read(|s, v| (s, v.to_vec()))), (0, None));
        m.write(5, 3, fill_with(1.5)).unwrap();
        assert_eq!((m.flag(), m.read(|s, v| (s, v.to_vec()))), (5, Some((5, vec![1.5; 3]))));
        m.write(9, 4, fill_with(-2.0)).unwrap();
        assert_eq!(m.read(|s, v| (s, v.to_vec())), Some((9, vec![-2.0; 4])));
        m.write(10, 0, fill_with(0.0)).unwrap();
        assert_eq!(m.read(|s, v| (s, v.len())), Some((10, 0)));
    }

    #[test]
    fn a_fill_that_fails_publishes_nothing() {
        let m = Mailbox::new(2);
        m.write(1, 2, fill_with(3.0)).unwrap();
        assert_eq!(
            m.write(2, 2, |bytes: &mut [u8]| {
                bytes.fill(0xff);
                Err("the connection broke")
            }),
            Err("the connection broke")
        );
        assert_eq!((m.flag(), m.read(|s, v| (s, v.to_vec()))), (1, Some((1, vec![3.0; 2]))));
        // The torn slot is filled again by the next message.
        m.write(2, 1, fill_with(4.0)).unwrap();
        assert_eq!(m.read(|s, v| (s, v.to_vec())), Some((2, vec![4.0])));
    }

    #[test]
    fn a_reader_that_panics_lets_go_of_its_slot() {
        let m = Mailbox::new(1);
        m.write(1, 1, fill_with(1.0)).unwrap();
        let reader = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.read(|_, _| panic!("in the middle of a copy"))));
        assert!(reader.is_err());
        assert_eq!(m.readers.each_ref().map(|r| r.load(SeqCst)), [0, 0], "the writer would wait for this reader for ever");
        for seq in 2..=5 {
            m.write(seq, 1, fill_with(seq as f32)).unwrap();
        }
        assert_eq!(m.read(|s, v| (s, v.to_vec())), Some((5, vec![5.0])));
    }

    /// One writer publishes messages whose every value is its sequence number and whose length
    /// follows from it; readers check every snapshot they take for exactly that. A slot that was
    /// read while being written shows as a mix of two numbers or a wrong length.
    #[test]
    fn readers_never_see_a_message_that_is_being_written() {
        const MESSAGES: u64 = 60_000;
        const CAPACITY: usize = 512;
        let length = |seq: u64| 1 + (seq as usize * 7919) % CAPACITY;
        let m = Mailbox::new(CAPACITY);
        let done = AtomicBool::new(false);
        let reads = std::thread::scope(|scope| {
            let readers: Vec<_> = (0..3)
                .map(|_| {
                    scope.spawn(|| {
                        let (mut reads, mut last) = (0u64, 0u64);
                        while !done.load(SeqCst) {
                            if let Some((seq, ok)) = m.read(|s, v| (s, v.len() == length(s) && v.iter().all(|&x| x == s as f32))) {
                                assert!(ok, "message {seq} was read while it was written");
                                assert!(seq >= last, "message {seq} after {last}: the newest message went backwards");
                                (reads, last) = (reads + 1, seq);
                            }
                        }
                        reads
                    })
                })
                .collect();
            for seq in 1..=MESSAGES {
                m.write(seq, length(seq), fill_with(seq as f32)).unwrap();
            }
            done.store(true, SeqCst);
            readers.into_iter().map(|r| r.join().unwrap()).sum::<u64>()
        });
        assert_eq!(m.read(|s, v| (s, v.len())), Some((MESSAGES, length(MESSAGES))));
        assert!(reads > 0);
    }
}

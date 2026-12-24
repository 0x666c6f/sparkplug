//! Slot isolation, checked on every kernel call the reference runs.
//!
//! A step program advances several conversations, each in its own slot, and a kernel finds the slot
//! of a row by indexing: control block `b`, slot record `b`, and behind the record the slot's GDP
//! ring, KV rows and indexer keys. One wrong index puts a row of one conversation into the state
//! of another, and nothing has to fail: both streams go on, one of them from a state that is not
//! its own. The backend that defines what a kernel computes refuses it instead:
//!
//! - **A slot's state is its own.** The state allocations (`MemClass::State`) that a step's slot
//!   record names belong, from that step on, to the slot its control block names
//!   (`SpkStepCtl::slot_id`). A record that names another slot's is refused before the kernel
//!   runs, and so is any access a kernel makes to the state of a slot it does not run for — a
//!   kernel without a slot record runs for none.
//! - **In a shared pool a slot's state is its pages** (ADR-017). The KV arrays belong to all slots, and a
//!   page of them to those whose page tables name it ([`crate::backend::Backend::pages_named`]). A kernel
//!   reaches the pages that its slot's table names, and writes only into one that no other conversation,
//!   running, idle or published, names as well.
//! - **The entries of a call do not meet.** No entry writes a byte that another entry reads or
//!   writes. A batched call then computes the same whatever the order of its entries, which is
//!   what allows a kernel to take the rows of all of them in one launch.
//!
//! Prefill calls have no control block: theirs is the slot their record's state belongs to, once a
//! step has run in it. What the host does between calls — restoring checkpoints, forking a prefix
//! from one slot into another — is not a kernel's access and is not checked.
//!
//! What this cannot see is an entry that runs whole, control block and record, in the place of
//! another. That is a program computing the wrong streams, and only their outputs tell
//! (`sparkplug-models/tests/isolation.rs`).
use super::common::read_ctl;
use super::Mem;
use crate::backend::{Dev, KernelCall, OwnedCall, SpkSlotView, SPK_KV_PAGE_SHIFT};
use crate::error::BackendError;
use crate::ids::SlotId;

type Kernel = fn(&mut Mem, &KernelCall<'_>) -> Result<(), BackendError>;

/// The kernel call that is running, as [`Mem`] judges its accesses.
pub(super) struct Running {
    family: &'static str,
    /// The slot whose state it may reach.
    slot: Option<SlotId>,
    /// The page table of its slot record: the pages of a shared pool it may reach.
    table: Vec<u32>,
    /// Its entry in a batched call, whose accesses are logged.
    entry: Option<u32>,
}

/// A range of writable memory an entry of a batched call read or wrote.
#[derive(Clone, Copy)]
pub(super) struct Access {
    start: Dev,
    end: Dev,
    entry: u32,
    write: bool,
}

impl Running {
    /// Refuses an access to state that belongs to a slot this call does not run for.
    pub(super) fn admit(&self, owner: Option<SlotId>, addr: Dev, len: u64, write: bool) -> Result<(), BackendError> {
        let Some(owner) = owner.filter(|o| self.slot != Some(*o)) else { return Ok(()) };
        let what = if write { "writes" } else { "reads" };
        let who = self.slot.map_or("a call without a slot".into(), |s| format!("slot {s}"));
        Err(BackendError::Invalid(format!("{} for {who} {what} the state of slot {owner} at [{addr:#x}, +{len})", self.family)))
    }

    /// Refuses an access to a page of a shared pool that the call's page table does not name, and a write into
    /// one that somebody else names too. `at` is the access's place in an array of the pool, whose pages have
    /// so many `names` and `page_bytes` bytes each.
    pub(super) fn admit_pages(&self, names: &[u32], page_bytes: u64, at: u64, len: u64, write: bool) -> Result<(), BackendError> {
        let who = || self.slot.map_or("a call without a slot".into(), |s| format!("slot {s}"));
        for page in at / page_bytes.max(1)..(at + len).div_ceil(page_bytes.max(1)) {
            let named = names.get(page as usize).copied().unwrap_or(0);
            let what = match (self.table.iter().any(|&e| e as u64 == page), write) {
                (true, true) if named > 1 => format!("writes into page {page} of the KV pool, which {named} conversations name"),
                (true, _) => continue,
                (false, _) => format!("{} page {page} of the KV pool, which its table does not name", if write { "writes" } else { "reads" }),
            };
            return Err(BackendError::Invalid(format!("{} for {} {what}", self.family, who())));
        }
        Ok(())
    }

    /// Adds an access to the log of a batched call; a range that goes on where the last one ended
    /// extends it.
    pub(super) fn record(&self, log: &mut Vec<Access>, start: Dev, len: u64, write: bool) {
        let Some(entry) = self.entry else { return };
        match log.last_mut() {
            Some(a) if (a.entry, a.write, a.end) == (entry, write, start) => a.end += len,
            _ => log.push(Access { start, end: start + len, entry, write }),
        }
    }
}

/// Runs a call that is not the calls of several entries.
pub(super) fn call(m: &mut Mem, call: &KernelCall<'_>, kernel: Kernel) -> Result<(), BackendError> {
    run(m, call.family(), blocks_of(call), None, |m| kernel(m, call))
}

/// Runs a call of the dense families or of a draft tree's step, which is one slot's: the control
/// block at `ctl` names it (0 for a prefill pass), the slot record is at `record` (0: a kernel
/// without one).
pub(super) fn one_slot(
    m: &mut Mem,
    family: &'static str,
    ctl: Dev,
    record: Dev,
    kernel: impl FnOnce(&mut Mem) -> Result<(), BackendError>,
) -> Result<(), BackendError> {
    run(m, family, (ctl, record), None, kernel)
}

/// Runs a batched call: the calls of its entries, one after the other, which may not have met.
pub(super) fn entries(m: &mut Mem, calls: &[OwnedCall], kernel: Kernel) -> Result<(), BackendError> {
    m.take_log();
    for (b, c) in calls.iter().enumerate() {
        let c = c.as_call();
        run(m, c.family(), blocks_of(&c), Some(b as u32), |m| kernel(m, &c))?;
    }
    let log = m.take_log();
    match meeting(&log) {
        None => Ok(()),
        Some((a, b)) => {
            let what = |x: Access| if x.write { "writes" } else { "reads" };
            let at = (a.start.max(b.start), a.end.min(b.end));
            Err(BackendError::Invalid(format!(
                "{}: entry {} {} [{:#x}, +{}), which entry {} {}",
                calls[0].family(),
                a.entry,
                what(a),
                at.0,
                at.1 - at.0,
                b.entry,
                what(b)
            )))
        }
    }
}

/// The control block and the slot record of a call; 0 for one it does not have.
fn blocks_of(call: &KernelCall<'_>) -> (Dev, Dev) {
    match *call {
        KernelCall::GdpDecode(a) => (a.ctl, a.slot),
        KernelCall::GdpPrefill(a) => (0, a.slot),
        KernelCall::DsaIndex(a) => (a.ctl, a.slot),
        KernelCall::SmqaAttend(a) => (a.ctl, a.slot),
        _ => (0, 0),
    }
}

fn run(
    m: &mut Mem,
    family: &'static str,
    blocks: (Dev, Dev),
    entry: Option<u32>,
    kernel: impl FnOnce(&mut Mem) -> Result<(), BackendError>,
) -> Result<(), BackendError> {
    if !m.guarded() {
        return kernel(m);
    }
    let (slot, table) = (slot_of(m, family, blocks)?, table_of(m, blocks.1)?);
    m.set_running(Some(Running { family, slot, table, entry }));
    let r = kernel(m);
    m.set_running(None);
    r
}

/// The page table that a call's slot record names; empty without one.
fn table_of(m: &Mem, record: Dev) -> Result<Vec<u32>, BackendError> {
    if record == 0 {
        return Ok(vec![]);
    }
    let v = SpkSlotView::from_bytes(&m.read(record, SpkSlotView::BYTES)?);
    if v.page_table == 0 {
        return Ok(vec![]);
    }
    m.u32s(v.page_table, v.capacity_tokens.div_ceil(1 << SPK_KV_PAGE_SHIFT) as usize)
}

/// The slot a call with these control block and slot record runs for. A step's is the one its
/// control block names, and the state its record names becomes that slot's; a prefill's is the one
/// its record's state belongs to, if a step has run in it.
fn slot_of(m: &mut Mem, family: &'static str, (ctl, record): (Dev, Dev)) -> Result<Option<SlotId>, BackendError> {
    // A kernel reports the record it misses.
    if record == 0 {
        return Ok(None);
    }
    let v = SpkSlotView::from_bytes(&m.read(record, SpkSlotView::BYTES)?);
    let layers = v.kv_layers as usize;
    let state = v.kv_rows.iter().take(layers).chain(v.index_keys.iter().take(layers)).chain([&v.ring]);
    let refuse = |what: String| Err(BackendError::Invalid(format!("{family}: {what}")));
    if ctl != 0 {
        let slot = read_ctl(m, ctl)?.slot_id;
        for &at in state {
            if let Some(owner) = m.claim(at, slot).filter(|o| *o != slot) {
                return refuse(format!("the control block names slot {slot}, the slot record the state of slot {owner} (at {at:#x})"));
            }
        }
        return Ok(Some(slot));
    }
    let mut slot = None;
    for owner in state.filter_map(|&at| m.owner(at)) {
        if *slot.get_or_insert(owner) != owner {
            return refuse(format!("the slot record names the state of slots {} and {owner}", slot.unwrap_or_default()));
        }
    }
    Ok(slot)
}

/// Two accesses of different entries to one byte, at least one of them a write.
fn meeting(log: &[Access]) -> Option<(Access, Access)> {
    // Each entry's writes as disjoint ranges, then those of all entries in address order: if any
    // two of them meet, two neighbours do.
    let mut writes: Vec<Access> = vec![];
    let mut sorted: Vec<Access> = log.iter().filter(|a| a.write).copied().collect();
    sorted.sort_by_key(|a| (a.entry, a.start));
    for a in sorted {
        match writes.last_mut() {
            Some(w) if w.entry == a.entry && a.start <= w.end => w.end = w.end.max(a.end),
            _ => writes.push(a),
        }
    }
    writes.sort_by_key(|w| w.start);
    if let Some(w) = writes.windows(2).find(|w| w[1].start < w[0].end) {
        return Some((w[1], w[0]));
    }
    log.iter().filter(|a| !a.write).find_map(|r| {
        let from = writes.partition_point(|w| w.end <= r.start);
        writes[from..].iter().take_while(|w| w.start < r.end).find(|w| w.entry != r.entry).map(|w| (*r, *w))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(entry: u32, start: Dev, end: Dev, write: bool) -> Access {
        Access { start, end, entry, write }
    }

    fn meets(log: &[Access]) -> Option<(u32, u32)> {
        meeting(log).map(|(a, b)| (a.entry, b.entry))
    }

    /// Four pages of 16 bytes, one of them free: the call's table names pages 2 and 1, and page 1 has two names.
    #[test]
    fn a_call_reaches_the_pages_of_its_table_and_writes_into_those_nobody_else_names() {
        let mut m = Mem::default();
        let (array, table, record) = (m.alloc(64), m.alloc(8), m.alloc(SpkSlotView::BYTES as u64));
        m.hold_state(array);
        m.name_pages([array].into_iter(), &[1, 2, 1, 0]);
        m.put_u32(table, &[2, 1]).unwrap();
        let mut view = SpkSlotView { kv_layers: 1, capacity_tokens: 512, page_table: table, ..Default::default() };
        view.kv_rows[0] = array;
        m.write(record, &view.to_bytes()).unwrap();
        let mut run = |record: Dev, at: u64, len: usize, write: bool| {
            let access = |m: &mut Mem| if write { m.write(array + at, &vec![1; len]) } else { m.read(array + at, len).map(drop) };
            one_slot(&mut m, "K", 0, record, access).map_err(|e| e.to_string())
        };
        for (at, len) in [(16, 32), (16, 1), (47, 1)] {
            assert_eq!(run(record, at, len, false), Ok(()), "{at}, {len}");
        }
        assert_eq!(run(record, 32, 16, true), Ok(()));
        for (at, len, write, what) in [
            (16, 16, true, "writes into page 1 of the KV pool, which 2 conversations name"),
            (31, 2, true, "writes into page 1 of the KV pool, which 2 conversations name"),
            (0, 1, true, "writes page 0 of the KV pool, which its table does not name"),
            (15, 2, false, "reads page 0 of the KV pool, which its table does not name"),
            (47, 2, false, "reads page 3 of the KV pool, which its table does not name"),
        ] {
            let e = run(record, at, len, write).unwrap_err();
            assert!(e.contains(what), "{at}, {len}: {e}");
        }
        assert!(run(0, 32, 1, false).unwrap_err().contains("a call without a slot reads page 2"));
        // The host is not held to anything.
        m.write(array, &[0; 64]).unwrap();
    }

    #[test]
    fn entries_meet_where_one_writes_what_another_touches() {
        let (r, w) = (false, true);
        // Neighbouring ranges, common reads, and an entry over its own bytes are not meetings.
        assert_eq!(meets(&[access(0, 0, 8, w), access(1, 8, 16, w), access(0, 100, 200, r), access(1, 100, 200, r)]), None);
        assert_eq!(meets(&[access(0, 0, 8, w), access(0, 4, 12, w), access(0, 0, 12, r), access(1, 12, 20, w)]), None);
        // Two writes, also when a longer one of the first entry covers several of the second's.
        assert_eq!(meets(&[access(0, 0, 9, w), access(1, 8, 16, w)]), Some((1, 0)));
        assert_eq!(meets(&[access(1, 20, 24, w), access(1, 28, 32, w), access(0, 0, 30, w)]), Some((1, 0)));
        // A read of what another entry writes, whichever came first in the log.
        assert_eq!(meets(&[access(2, 6, 7, r), access(0, 0, 4, w), access(1, 4, 8, w)]), Some((2, 1)));
        assert_eq!(meets(&[access(0, 0, 4, w), access(1, 4, 8, w), access(1, 0, 8, r)]), Some((1, 0)));
        // An entry's own write in front of the other's does not hide it.
        assert_eq!(meets(&[access(0, 0, 4, w), access(1, 4, 8, w), access(0, 0, 8, r)]), Some((0, 1)));
    }
}

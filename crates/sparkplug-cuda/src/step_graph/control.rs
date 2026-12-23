//! The control memory step graphs are captured against, and the host's side of it.
//!
//! Five allocations with engine lifetime, all `SPK_MEM_CONTROL` except the staging ring:
//!
//! | Record | Size | Who writes |
//! |---|---|---|
//! | working control blocks `SpkStepCtl[16]` | 8,192 B | the graph (entry 0 is the fast path's own block) |
//! | working slot records `SpkSlotView[16]` | 4,736 B | `spk_sg_begin`; the host for entry 0 on the fast path |
//! | batch control blocks `SpkStepCtl[16]` | 8,192 B | `spk_sg_end`; the host when a slot joins |
//! | slot table `SpkSlotView[slots]` | 296 B per slot | the host, once per slot |
//! | batch view `SpkBatchView` | 256 B | the host when the batch changes; `spk_sg_end` (window) |
//! | staging: `SpkStagingView`, then the record ring | 128 B + 128 B per record | `spk_sg_end`; pinned, the host reads in place |
//!
//! Between two steps of an unchanged batch the host writes none of it: the device advances the
//! windows and the ring, and the host reads one [`SpkSgRecord`] per slot from pinned memory.
use sparkplug_core::arch::ControlAddrs;
use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;

use super::glue::*;
use super::key::GraphKey;

const CTL: u64 = SpkStepCtl::BYTES as u64;
const SLOT: u64 = SpkSlotView::BYTES as u64;

/// Records of the staging ring when the caller has no reason to choose: 1,023 records and the
/// view fill 128 KiB, hours of headroom over the one record per slot and step the host consumes.
pub const DEFAULT_RING_RECORDS: u32 = 1023;

/// The addresses a step graph bakes: what an emitter binds its programs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ControlMap {
    /// `SpkStepCtl[16]`, the working control blocks.
    pub work_ctls: Dev,
    /// `SpkSlotView[16]`, the working slot records.
    pub entry_slots: Dev,
    /// The batch view.
    pub batch: Dev,
    /// The staging view; 0 when nothing is published.
    pub staging: Dev,
}

impl ControlMap {
    /// The control block entry `b` of a graph runs on.
    pub fn ctl(&self, entry: u32) -> Dev {
        assert!(entry < SPK_SG_MAX_ENTRIES, "graph entry {entry} out of range");
        self.work_ctls + entry as u64 * CTL
    }

    /// The slot record entry `b` of a graph runs on.
    pub fn slot(&self, entry: u32) -> Dev {
        assert!(entry < SPK_SG_MAX_ENTRIES, "graph entry {entry} out of range");
        self.entry_slots + entry as u64 * SLOT
    }

    /// The control addresses a program bound for entry `b` takes: the entry's working records,
    /// and the prefill addresses of `prefill` (ids, checkpoint bitmap and buffer) unchanged.
    pub fn entry(&self, entry: u32, prefill: &ControlAddrs) -> ControlAddrs {
        ControlAddrs { ctl: self.ctl(entry), slot: self.slot(entry), ..*prefill }
    }

    /// The glue arguments of a graph of shape `key` (flags as [`GraphKey::end_flags`] gives them).
    pub fn sg_args(&self, key: &GraphKey) -> SpkSgArgs {
        let batched = key.is_batched();
        SpkSgArgs {
            ctls: self.work_ctls,
            batch: if batched { self.batch } else { 0 },
            entry_slots: self.entry_slots,
            staging: self.staging,
            entries: key.batch as u32,
            k: key.k as u32,
            verify: key.verify as u32,
            flags: key.end_flags(self.staging != 0),
        }
    }
}

/// The control memory and the host's bookkeeping of it.
pub struct StepControl {
    slots: u32,
    work_ctls: Buf,
    entry_slots: Buf,
    batch_ctls: Buf,
    slot_table: Buf,
    batch_view: Buf,
    staging: Option<Buf>,
    records: u32,
    /// Host copies of the slot table.
    views: Vec<SpkSlotView>,
    /// Records consumed.
    read_seq: u64,
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, BackendError> {
    Err(BackendError::Invalid(msg.into()))
}

impl StepControl {
    /// Allocates the control memory for `slots` slots and a staging ring of `ring_records`
    /// records (0: no staging; the host then reads control blocks with [`Self::read_fast`] and
    /// [`Self::read_batch_ctl`]).
    pub fn new(backend: &mut dyn Backend, slots: u32, ring_records: u32) -> Result<StepControl, BackendError> {
        let mut made = vec![];
        Self::allocate(backend, slots, ring_records, &mut made).inspect_err(|_| made.into_iter().for_each(|buf| backend.free(buf)))
    }

    /// [`Self::new`], which frees what is in `made` if this fails.
    fn allocate(backend: &mut dyn Backend, slots: u32, ring_records: u32, made: &mut Vec<Buf>) -> Result<StepControl, BackendError> {
        if slots == 0 {
            return invalid("step control: no slots");
        }
        let mut alloc = |bytes, class| backend.alloc(bytes, class).inspect(|buf| made.push(*buf));
        let work_ctls = alloc(SPK_SG_MAX_ENTRIES as u64 * CTL, MemClass::Control)?;
        let entry_slots = alloc(SPK_SG_MAX_ENTRIES as u64 * SLOT, MemClass::Control)?;
        let batch_ctls = alloc(SPK_MAX_BATCH as u64 * CTL, MemClass::Control)?;
        let slot_table = alloc(slots as u64 * SLOT, MemClass::Control)?;
        let batch_view = alloc(SpkBatchView::BYTES as u64, MemClass::Control)?;
        let staging = if ring_records > 0 {
            let ring_bytes = ring_records as u64 * SpkSgRecord::BYTES as u64;
            let buf = alloc(SPK_SG_RING_OFFSET + ring_bytes, MemClass::Staging)?;
            let ring = buf.dev + SPK_SG_RING_OFFSET;
            let host = backend.host_ptr(ring, ring_bytes).map_or(ring, |p| p as u64);
            let view = SpkStagingView {
                host,
                dev: ring,
                bytes: ring_bytes,
                write_seq: 0,
                read_seq: 0,
                record_bytes: SpkSgRecord::BYTES as u32,
                records: ring_records,
                pad: [0; 16],
            };
            let mut head = [0u8; SPK_SG_RING_OFFSET as usize];
            head[..SpkStagingView::BYTES].copy_from_slice(&staging_view_to_bytes(&view));
            backend.write(buf.dev, &head)?;
            Some(buf)
        } else {
            None
        };
        let mut c = StepControl {
            slots,
            work_ctls,
            entry_slots,
            batch_ctls,
            slot_table,
            batch_view,
            staging,
            records: ring_records,
            views: vec![SpkSlotView::default(); slots as usize],
            read_seq: 0,
        };
        // A valid, empty batch view from the start: graphs may be captured before the first batch.
        c.write_batch(backend, &[0], 0, 1)?;
        Ok(c)
    }

    /// Returns the allocations to the backend.
    pub fn free(self, backend: &mut dyn Backend) {
        for buf in [self.work_ctls, self.entry_slots, self.batch_ctls, self.slot_table, self.batch_view].into_iter().chain(self.staging) {
            backend.free(buf);
        }
    }

    pub fn map(&self) -> ControlMap {
        ControlMap { work_ctls: self.work_ctls.dev, entry_slots: self.entry_slots.dev, batch: self.batch_view.dev, staging: self.staging.map_or(0, |s| s.dev) }
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// The persistent control block of batch entry `e`.
    pub fn batch_ctl(&self, entry: u32) -> Dev {
        assert!(entry < SPK_MAX_BATCH, "batch entry {entry} out of range");
        self.batch_ctls.dev + entry as u64 * CTL
    }

    /// A control block for a slot that starts decoding: defaults, the slot id, and a
    /// `next_drafts[]` that holds no draft.
    pub fn fresh_ctl(slot_id: u32) -> SpkStepCtl {
        SpkStepCtl { slot_id, rows: 1, next_drafts: [SPK_NO_DRAFT; 8], ..Default::default() }
    }

    /// Writes the slot table entry of `slot_id` (once per slot, when its state is allocated).
    pub fn write_slot_record(&mut self, backend: &mut dyn Backend, slot_id: u32, view: &SpkSlotView) -> Result<(), BackendError> {
        if slot_id >= self.slots {
            return invalid(format!("slot {slot_id} of {}", self.slots));
        }
        self.views[slot_id as usize] = *view;
        backend.write(self.slot_table.dev + slot_id as u64 * SLOT, &view.to_bytes())
    }

    /// Makes `ctl.slot_id` the slot of the fast path: its control block becomes working block 0
    /// and its slot record working record 0.
    pub fn write_fast(&mut self, backend: &mut dyn Backend, ctl: &SpkStepCtl) -> Result<(), BackendError> {
        if ctl.slot_id >= self.slots {
            return invalid(format!("slot {} of {}", ctl.slot_id, self.slots));
        }
        let ctl = SpkStepCtl { batch: 0, batch_index: 0, flags_in: ctl.flags_in & !SPK_CTL_IN_PADDING, ..*ctl };
        backend.write(self.work_ctls.dev, &ctl.to_bytes())?;
        backend.write(self.entry_slots.dev, &self.views[ctl.slot_id as usize].to_bytes())
    }

    /// The fast path's control block, after a sync.
    pub fn read_fast(&self, backend: &mut dyn Backend) -> Result<SpkStepCtl, BackendError> {
        read_ctl(backend, self.work_ctls.dev)
    }

    pub fn write_batch_ctl(&self, backend: &mut dyn Backend, entry: u32, ctl: &SpkStepCtl) -> Result<(), BackendError> {
        backend.write(self.batch_ctl(entry), &ctl.to_bytes())
    }

    pub fn read_batch_ctl(&self, backend: &mut dyn Backend, entry: u32) -> Result<SpkStepCtl, BackendError> {
        read_ctl(backend, self.batch_ctl(entry))
    }

    /// Moves the fast path's slot into batch entry `entry` (the batch grew past one slot).
    pub fn fast_to_batch(&self, backend: &mut dyn Backend, entry: u32) -> Result<SpkStepCtl, BackendError> {
        let ctl = self.read_fast(backend)?;
        self.write_batch_ctl(backend, entry, &ctl)?;
        Ok(ctl)
    }

    /// Moves batch entry `entry` onto the fast path (the batch shrank to that slot).
    pub fn batch_to_fast(&mut self, backend: &mut dyn Backend, entry: u32) -> Result<SpkStepCtl, BackendError> {
        let ctl = self.read_batch_ctl(backend, entry)?;
        self.write_fast(backend, &ctl)?;
        Ok(ctl)
    }

    /// Writes the batch view for the slots `slot_ids` (batch entry `e` drives `slot_ids[e]`), with
    /// the window at entry 0. Called when the batch composition or its K changes; the entries'
    /// control blocks are written separately.
    pub fn write_batch(&mut self, backend: &mut dyn Backend, slot_ids: &[u32], k: u8, graph_batch: u32) -> Result<(), BackendError> {
        if slot_ids.is_empty() || slot_ids.len() > SPK_MAX_BATCH as usize {
            return invalid(format!("a batch of {} slots (1..={SPK_MAX_BATCH})", slot_ids.len()));
        }
        if let Some(bad) = slot_ids.iter().find(|&&s| s >= self.slots) {
            return invalid(format!("slot {bad} of {}", self.slots));
        }
        let mut view = SpkBatchView {
            batch_size: slot_ids.len() as u32,
            graph_batch,
            k_drafts: k as u32,
            flags: 0,
            ctls: self.batch_ctls.dev,
            slot_table: self.slot_table.dev,
            staging: self.staging.map_or(0, |s| s.dev),
            ..Default::default()
        };
        view.slot_ids[..slot_ids.len()].copy_from_slice(slot_ids);
        backend.write(self.batch_view.dev, &view.to_bytes())
    }

    /// The batch view as the device holds it, after a sync.
    pub fn read_batch(&self, backend: &mut dyn Backend) -> Result<SpkBatchView, BackendError> {
        let mut b = [0u8; SpkBatchView::BYTES];
        backend.read(self.batch_view.dev, &mut b)?;
        Ok(SpkBatchView::from_bytes(&b))
    }

    /// The records published since the last call, oldest first. Waits for enqueued work.
    ///
    /// On the device the ring is pinned host memory: after the sync this is a plain read, with no
    /// copy enqueued (`Backend::read` on a host-visible range).
    pub fn poll(&mut self, backend: &mut dyn Backend) -> Result<Vec<SpkSgRecord>, BackendError> {
        let Some(staging) = self.staging else { return Ok(vec![]) };
        let mut head = [0u8; SpkStagingView::BYTES];
        backend.read(staging.dev, &mut head)?;
        let view = staging_view_from_bytes(&head);
        let pending = view.write_seq.wrapping_sub(self.read_seq);
        if pending > self.records as u64 {
            return Err(BackendError::Device(format!(
                "staging ring overrun: {pending} records pending in a ring of {} (the host must poll at least once per {} slot steps)",
                self.records, self.records
            )));
        }
        let mut out = Vec::with_capacity(pending as usize);
        let mut b = [0u8; SpkSgRecord::BYTES];
        for seq in self.read_seq..view.write_seq {
            backend.read(view.dev + (seq % self.records as u64) * SpkSgRecord::BYTES as u64, &mut b)?;
            let rec = SpkSgRecord::from_bytes(&b);
            if rec.seq != seq {
                return Err(BackendError::Device(format!("staging ring: record {seq} carries sequence number {}", rec.seq)));
            }
            out.push(rec);
        }
        self.read_seq = view.write_seq;
        Ok(out)
    }

    /// Records consumed so far.
    pub fn read_seq(&self) -> u64 {
        self.read_seq
    }
}

fn read_ctl(backend: &mut dyn Backend, at: Dev) -> Result<SpkStepCtl, BackendError> {
    let mut b = [0u8; SpkStepCtl::BYTES];
    backend.read(at, &mut b)?;
    Ok(SpkStepCtl::from_bytes(&b))
}

#[cfg(test)]
mod tests {
    use sparkplug_core::arch::{HeadMode, StepPart};
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_core::weights::HostRegion;

    use super::*;
    use crate::step_graph::key::GraphKey;

    #[test]
    fn the_map_addresses_working_records_by_entry() {
        let mut be = ReferenceBackend::new();
        let c = StepControl::new(&mut be, 4, 16).unwrap();
        let map = c.map();
        assert_eq!(map.ctl(3) - map.ctl(0), 3 * 512);
        assert_eq!(map.slot(7) - map.slot(0), 7 * 296);
        let prefill = ControlAddrs { ids: 0x10, checkpoint_bitmap: 0x20, checkpoint_out: 0x30, ..Default::default() };
        let e = map.entry(2, &prefill);
        assert_eq!((e.ctl, e.slot, e.ids, e.checkpoint_out), (map.ctl(2), map.slot(2), 0x10, 0x30));
        // The fast path passes no batch view; a batched graph does, and both publish.
        let fast = map.sg_args(&GraphKey::fast(2, 1, HeadMode::Screen));
        assert_eq!((fast.batch, fast.entries, fast.k, fast.verify, fast.flags), (0, 1, 2, 1, SPK_SG_ADVANCE | SPK_SG_PUBLISH));
        let b4 = map.sg_args(&GraphKey::batched(4, 0, 0, HeadMode::Screen));
        assert_eq!((b4.batch, b4.entries, b4.staging), (map.batch, 4, map.staging));
        let target = map.sg_args(&GraphKey::batched(2, 2, 2, HeadMode::Full).with_part(StepPart::TargetOnly));
        assert_eq!(target.flags, 0);
        c.free(&mut be);
        assert_eq!(be.mem().allocated_bytes(), 0);
    }

    /// The reference backend for as many more allocations and host writes as `left` says; it refuses the next.
    struct Refusing {
        inner: ReferenceBackend,
        left: u32,
    }

    impl Refusing {
        fn one(&mut self) -> Result<(), BackendError> {
            self.left = self.left.checked_sub(1).ok_or(BackendError::OutOfMemory(0))?;
            Ok(())
        }
    }

    impl Backend for Refusing {
        fn caps(&self) -> &DeviceCaps {
            self.inner.caps()
        }
        fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
            self.one()?;
            self.inner.alloc(bytes, class)
        }
        fn free(&mut self, buf: Buf) {
            self.inner.free(buf)
        }
        fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
            self.one()?;
            self.inner.write(dst, data)
        }
        fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
            self.inner.read(src, out)
        }
        fn adopt(&mut self, _: HostRegion, _: bool) -> Result<Dev, BackendError> {
            unreachable!()
        }
        fn copy(&mut self, _: BufSlice, _: BufSlice) -> Result<(), BackendError> {
            unreachable!()
        }
        fn launch(&mut self, _: &KernelCall<'_>) -> Result<(), BackendError> {
            unreachable!()
        }
        fn begin_graph(&mut self) -> Result<(), BackendError> {
            unreachable!()
        }
        fn end_graph(&mut self) -> Result<GraphId, BackendError> {
            unreachable!()
        }
        fn run_graph(&mut self, _: GraphId) -> Result<(), BackendError> {
            unreachable!()
        }
        fn sync(&mut self) -> Result<(), BackendError> {
            unreachable!()
        }
    }

    #[test]
    fn control_memory_that_cannot_be_made_is_given_back() {
        // Six allocations, and the staging view and the batch view written into two of them.
        for left in 0..8 {
            let mut be = Refusing { inner: ReferenceBackend::new(), left };
            assert!(StepControl::new(&mut be, 4, 16).is_err(), "all of it was made with {left}");
            assert_eq!(be.inner.mem().allocated_bytes(), 0, "after {left}");
        }
        let mut be = Refusing { inner: ReferenceBackend::new(), left: 8 };
        StepControl::new(&mut be, 4, 16).unwrap().free(&mut be);
        assert_eq!(be.inner.mem().allocated_bytes(), 0);
    }

    #[test]
    fn the_host_side_writes_what_the_glue_reads() {
        let mut be = ReferenceBackend::new();
        let mut c = StepControl::new(&mut be, 4, 8).unwrap();
        for s in 0..4u32 {
            c.write_slot_record(&mut be, s, &SpkSlotView { ring: 0x1000 + s as u64, ring_entries: 4, ..Default::default() }).unwrap();
        }
        assert!(c.write_slot_record(&mut be, 4, &SpkSlotView::default()).is_err());
        // Fast path: slot 2's control block and slot record are working entry 0.
        let mut ctl = StepControl::fresh_ctl(2);
        ctl.window_ids[0] = 99;
        ctl.batch = 0xDEAD;
        c.write_fast(&mut be, &ctl).unwrap();
        let back = c.read_fast(&mut be).unwrap();
        assert_eq!((back.slot_id, back.window_ids[0], back.batch, back.next_drafts[0]), (2, 99, 0, SPK_NO_DRAFT));
        let slot0 = SpkSlotView::from_bytes(&be.mem().read(c.map().slot(0), SpkSlotView::BYTES).unwrap());
        assert_eq!(slot0.ring, 0x1002);
        // The batch grows: the fast slot becomes entry 0, another slot entry 1.
        c.fast_to_batch(&mut be, 0).unwrap();
        c.write_batch_ctl(&mut be, 1, &StepControl::fresh_ctl(3)).unwrap();
        c.write_batch(&mut be, &[2, 3], 2, 2).unwrap();
        let bv = c.read_batch(&mut be).unwrap();
        assert_eq!((bv.batch_size, bv.graph_batch, bv.k_drafts, &bv.slot_ids[..2]), (2, 2, 2, &[2, 3][..]));
        assert_eq!((bv.ctls, bv.staging), (c.batch_ctl(0), c.map().staging));
        assert_eq!(c.read_batch_ctl(&mut be, 0).unwrap().window_ids[0], 99);
        assert!(c.write_batch(&mut be, &[], 0, 1).is_err());
        assert!(c.write_batch(&mut be, &[9], 0, 1).is_err());
        // And shrinks again onto the other slot.
        let ctl = c.batch_to_fast(&mut be, 1).unwrap();
        assert_eq!(ctl.slot_id, 3);
        assert_eq!(SpkSlotView::from_bytes(&be.mem().read(c.map().slot(0), SpkSlotView::BYTES).unwrap()).ring, 0x1003);
    }

    #[test]
    fn poll_returns_new_records_in_order_and_detects_an_overrun() {
        let mut be = ReferenceBackend::new();
        let mut c = StepControl::new(&mut be, 1, 4).unwrap();
        c.write_fast(&mut be, &StepControl::fresh_ctl(0)).unwrap();
        let end = c.map().sg_args(&GraphKey::fast(0, 0, HeadMode::Full));
        assert!(c.poll(&mut be).unwrap().is_empty());
        for step in 0..3 {
            for _ in 0..=step {
                sg_end(be.mem_mut(), &end).unwrap();
            }
            let recs = c.poll(&mut be).unwrap();
            assert_eq!(recs.len(), step + 1);
            assert!(recs.windows(2).all(|w| w[1].seq == w[0].seq + 1));
        }
        assert_eq!(c.read_seq(), 6);
        for _ in 0..5 {
            sg_end(be.mem_mut(), &end).unwrap();
        }
        assert!(matches!(c.poll(&mut be), Err(BackendError::Device(m)) if m.contains("overrun")));
    }

    #[test]
    fn without_a_ring_nothing_is_published() {
        let mut be = ReferenceBackend::new();
        let mut c = StepControl::new(&mut be, 1, 0).unwrap();
        assert_eq!(c.map().staging, 0);
        assert_eq!(c.map().sg_args(&GraphKey::fast(0, 0, HeadMode::Full)).flags, SPK_SG_ADVANCE);
        assert!(c.poll(&mut be).unwrap().is_empty());
        assert!(StepControl::new(&mut be, 0, 0).is_err());
    }
}

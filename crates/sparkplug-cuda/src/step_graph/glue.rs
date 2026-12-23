//! The step-graph glue: the two records `include/sparkplug_m2.h` adds, and the CPU definition of
//! `spk_sg_begin` / `spk_sg_end`.
//!
//! A captured graph bakes every pointer it uses. What changes from one step to the next — which
//! slots decode, how many drafts each holds, which entries are padding — therefore has to reach
//! the kernels through memory at fixed addresses. The glue is that indirection:
//!
//! * a graph of `B` entries runs on *working* records, `ctls[b]` and `entry_slots[b]`, `b < B`;
//! * [`sg_begin`] loads them from the batch view's window `[first, first + B)`, repeating the
//!   window's first entry into the padding entries, and trims or pads each window to the drafts
//!   the graph verifies;
//! * [`sg_end`] moves the drafter's proposals into the next window, stores the live records
//!   back, appends one [`SpkSgRecord`] per live entry to the pinned staging ring, and moves the
//!   batch window on if the caller chose a graph smaller than the batch.
//!
//! Everything here is integer logic on control records, so the kernels (`step_graph_ffi.cu`) and
//! these functions agree bit for bit; `tests/m2_glue.rs` compares them on the device.
use std::mem::{offset_of, size_of};

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::reference::Mem;

/// A slot of `next_drafts[]` that holds no draft: the drafter cut its proposal there.
pub use sparkplug_core::backend::SPK_NO_DRAFT;
/// `SpkSgArgs::flags`: move `next_drafts[]` into the window — the next step's rows.
pub const SPK_SG_ADVANCE: u32 = 1;
/// `SpkSgArgs::flags`: append one record per live entry to the staging ring.
pub const SPK_SG_PUBLISH: u32 = 2;
/// `SpkBatchView::flags`, bits 8..12: the first batch entry of the next launch's window.
pub const SPK_BV_FIRST_SHIFT: u32 = 8;
pub const SPK_BV_FIRST_MASK: u32 = 0x1F;
/// `SpkStepCtl::flags_in`, bit 31: set by `spk_sg_begin` on the working block of a padding
/// entry. A kernel whose state writes are not idempotent under repetition skips them when set.
pub const SPK_CTL_IN_PADDING: u32 = 0x8000_0000;
/// The staging buffer starts with its `SpkStagingView`; the record ring follows at this offset.
pub const SPK_SG_RING_OFFSET: u64 = 128;
/// Largest batch of one graph, with room for one draft per slot.
pub const SPK_SG_MAX_ENTRIES: u32 = SPK_MAX_ENTRIES;
const _: () = assert!(std::mem::align_of::<SpkSgArgs>() == 8 && std::mem::align_of::<SpkSgRecord>() == 8);
/// Drafts a window can hold besides the committed token.
pub const MAX_DRAFTS: u32 = 7;

/// Arguments of `spk_sg_begin` and `spk_sg_end`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkSgArgs {
    /// `SpkStepCtl[entries]`, the working control blocks.
    pub ctls: Dev,
    /// The `SpkBatchView`; 0 (NULL) = the B = 1 fast path.
    pub batch: Dev,
    /// `SpkSlotView[entries]`, the working slot records; may be 0 when `batch` is.
    pub entry_slots: Dev,
    /// The `SpkStagingView`; 0 = nothing is published.
    pub staging: Dev,
    /// B of the graph: 1, 2, 4, 8 or 16.
    pub entries: u32,
    /// K: drafts the graph's drafter proposes per slot.
    pub k: u32,
    /// L: drafts the graph verifies per slot (rows = 1 + L).
    pub verify: u32,
    /// `SPK_SG_*`.
    pub flags: u32,
}

/// One slot's result of one step, as the host reads it from pinned memory.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkSgRecord {
    /// Index of the record since the ring was created.
    pub seq: u64,
    /// `ctl.position` after the step.
    pub position: u64,
    pub context_len: u64,
    pub slot_id: u32,
    /// Entry in the batch view; 0 on the fast path.
    pub batch_index: u32,
    pub n_emit: u32,
    pub n_acc: u32,
    pub emit_ids: [u32; 8],
    pub flags_out: u32,
    pub ring_base: u32,
    pub commit_row: u32,
    /// Rows of the slot's next step: 1 + the drafts in its window.
    pub next_rows: u32,
    /// The slot's next `window_ids[]`.
    pub next_window: [u32; 8],
    pub active_routes: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<SpkSgArgs>() == 48);
const _: () = assert!(offset_of!(SpkSgArgs, entries) == 32 && offset_of!(SpkSgArgs, flags) == 44);
const _: () = assert!(size_of::<SpkSgRecord>() == 128);
const _: () = assert!(offset_of!(SpkSgRecord, emit_ids) == 40 && offset_of!(SpkSgRecord, next_window) == 88 && offset_of!(SpkSgRecord, reserved) == 124);
const _: () = assert!(offset_of!(SpkStagingView, write_seq) == 24 && offset_of!(SpkStagingView, records) == 44);
const _: () = assert!(offset_of!(SpkBatchView, flags) == 12 && offset_of!(SpkBatchView, slot_ids) == 16);

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl SpkSgRecord {
    pub const BYTES: usize = 128;

    pub fn to_bytes(&self) -> [u8; 128] {
        let mut b = [0u8; 128];
        b[0..8].copy_from_slice(&self.seq.to_le_bytes());
        b[8..16].copy_from_slice(&self.position.to_le_bytes());
        b[16..24].copy_from_slice(&self.context_len.to_le_bytes());
        let words = [self.slot_id, self.batch_index, self.n_emit, self.n_acc]
            .into_iter()
            .chain(self.emit_ids)
            .chain([self.flags_out, self.ring_base, self.commit_row, self.next_rows])
            .chain(self.next_window)
            .chain([self.active_routes, self.reserved]);
        for (i, w) in words.enumerate() {
            b[24 + 4 * i..28 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> SpkSgRecord {
        assert!(b.len() >= Self::BYTES);
        let w = |i: usize| u32_at(b, 24 + 4 * i);
        SpkSgRecord {
            seq: u64_at(b, 0),
            position: u64_at(b, 8),
            context_len: u64_at(b, 16),
            slot_id: w(0),
            batch_index: w(1),
            n_emit: w(2),
            n_acc: w(3),
            emit_ids: std::array::from_fn(|i| w(4 + i)),
            flags_out: w(12),
            ring_base: w(13),
            commit_row: w(14),
            next_rows: w(15),
            next_window: std::array::from_fn(|i| w(16 + i)),
            active_routes: w(24),
            reserved: w(25),
        }
    }

    /// The tokens the step emitted.
    pub fn emitted(&self) -> &[u32] {
        &self.emit_ids[..(self.n_emit as usize).min(8)]
    }

    /// Drafts in the slot's next window: the `verify` of the graph its next step needs.
    pub fn next_drafts(&self) -> u32 {
        self.next_rows.saturating_sub(1)
    }
}

/// `SpkStagingView` at its C offsets.
pub fn staging_view_to_bytes(v: &SpkStagingView) -> [u8; 64] {
    let mut b = [0u8; 64];
    for (i, x) in [v.host, v.dev, v.bytes, v.write_seq, v.read_seq].into_iter().enumerate() {
        b[8 * i..8 * i + 8].copy_from_slice(&x.to_le_bytes());
    }
    b[40..44].copy_from_slice(&v.record_bytes.to_le_bytes());
    b[44..48].copy_from_slice(&v.records.to_le_bytes());
    b
}

pub fn staging_view_from_bytes(b: &[u8]) -> SpkStagingView {
    assert!(b.len() >= SpkStagingView::BYTES);
    SpkStagingView {
        host: u64_at(b, 0),
        dev: u64_at(b, 8),
        bytes: u64_at(b, 16),
        write_seq: u64_at(b, 24),
        read_seq: u64_at(b, 32),
        record_bytes: u32_at(b, 40),
        records: u32_at(b, 44),
        pad: [0; 16],
    }
}

/// `(struct, size, [(field, offset)])` of the two structs, in the order of `spk_m2_abi_table`.
pub fn abi_layout() -> AbiLayout {
    macro_rules! layout {
        ($t:ty, $name:literal, [$($f:ident),*]) => {
            ($name, size_of::<$t>(), vec![$((stringify!($f), offset_of!($t, $f))),*])
        };
    }
    vec![
        layout!(SpkSgArgs, "SpkSgArgs", [ctls, batch, entry_slots, staging, entries, k, verify, flags]),
        layout!(
            SpkSgRecord,
            "SpkSgRecord",
            [
                seq,
                position,
                context_len,
                slot_id,
                batch_index,
                n_emit,
                n_acc,
                emit_ids,
                flags_out,
                ring_base,
                commit_row,
                next_rows,
                next_window,
                active_routes,
                reserved
            ]
        ),
    ]
}

/// The window of a batch view a launch works on: `(first, live)` — its first batch entry and how
/// many of the graph's `entries` are real slots. The rest are padding.
pub fn batch_window(bv: &SpkBatchView, entries: u32) -> (u32, u32) {
    let first = ((bv.flags >> SPK_BV_FIRST_SHIFT) & SPK_BV_FIRST_MASK).min(SPK_MAX_BATCH - 1);
    let live = bv.batch_size.min(SPK_MAX_BATCH).saturating_sub(first).min(entries);
    (first, live)
}

/// Trims or pads a control block's window to `verify` drafts — what `spk_sg_begin` does to each
/// entry. A pad repeats the previous window token: a guess the verification accepts or rejects
/// like any other, so it can cost nothing but the row it occupies.
pub fn fit_window(ctl: &mut SpkStepCtl, verify: u32) {
    let verify = verify.min(MAX_DRAFTS);
    let have = ctl.k_drafts.min(MAX_DRAFTS).min(verify);
    for i in have as usize..verify as usize {
        ctl.window_ids[1 + i] = ctl.window_ids[i];
    }
    ctl.k_drafts = verify;
    ctl.rows = 1 + verify;
}

/// Moves the leading proposals of `next_drafts[]` — at most `k`, none after a stop — into
/// `window_ids[1..]` and sets `k_drafts` and `rows` for the next step: what `spk_sg_end` does to
/// each live entry with `SPK_SG_ADVANCE`. Returns the number of drafts moved.
pub fn advance_window(ctl: &mut SpkStepCtl, k: u32) -> u32 {
    let mut n = 0u32;
    if ctl.flags_out & CTL_STOP_HIT == 0 {
        while n < k.min(MAX_DRAFTS) && ctl.next_drafts[n as usize] != SPK_NO_DRAFT {
            n += 1;
        }
    }
    for i in 0..n as usize {
        ctl.window_ids[1 + i] = ctl.next_drafts[i];
    }
    ctl.k_drafts = n;
    ctl.rows = 1 + n;
    ctl.next_drafts = [SPK_NO_DRAFT; 8];
    n
}

/// The record `spk_sg_end` publishes for a control block.
pub fn record_of(ctl: &SpkStepCtl, seq: u64, batch_index: u32) -> SpkSgRecord {
    SpkSgRecord {
        seq,
        position: ctl.position,
        context_len: ctl.context_len,
        slot_id: ctl.slot_id,
        batch_index,
        n_emit: ctl.n_emit,
        n_acc: ctl.n_acc,
        emit_ids: ctl.emit_ids,
        flags_out: ctl.flags_out,
        ring_base: ctl.ring_base,
        commit_row: ctl.commit_row,
        next_rows: ctl.rows,
        next_window: ctl.window_ids,
        active_routes: ctl.active_routes,
        reserved: 0,
    }
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, BackendError> {
    Err(BackendError::Invalid(msg.into()))
}

/// The launcher's checks, shared by both glue calls.
fn check(a: &SpkSgArgs, what: &str) -> Result<(), BackendError> {
    if a.ctls == 0 {
        return invalid(format!("{what}: null working control blocks"));
    }
    if a.entries == 0 || a.entries > SPK_SG_MAX_ENTRIES {
        return invalid(format!("{what}: {} entries (1..={SPK_SG_MAX_ENTRIES})", a.entries));
    }
    if a.k > MAX_DRAFTS || a.verify > MAX_DRAFTS {
        return invalid(format!("{what}: k = {}, verify = {} (at most {MAX_DRAFTS} drafts fit a window)", a.k, a.verify));
    }
    Ok(())
}

fn read_ctl(m: &Mem, at: Dev) -> Result<SpkStepCtl, BackendError> {
    Ok(SpkStepCtl::from_bytes(&m.read(at, SpkStepCtl::BYTES)?))
}

const CTL: u64 = SpkStepCtl::BYTES as u64;
const SLOT: u64 = SpkSlotView::BYTES as u64;

/// `spk_sg_begin` on the CPU.
pub fn sg_begin(m: &mut Mem, a: &SpkSgArgs) -> Result<(), BackendError> {
    check(a, "sg_begin")?;
    if a.batch == 0 || a.entry_slots == 0 {
        return invalid("sg_begin: a batched graph needs the batch view and the working slot records");
    }
    let bv = SpkBatchView::from_bytes(&m.read(a.batch, SpkBatchView::BYTES)?);
    let (first, live) = batch_window(&bv, a.entries);
    for b in 0..a.entries {
        let src = if b < live { first + b } else { first };
        let mut ctl = read_ctl(m, bv.ctls + src as u64 * CTL)?;
        fit_window(&mut ctl, a.verify);
        ctl.batch_index = src;
        ctl.batch = a.batch;
        ctl.flags_in = if b < live { ctl.flags_in & !SPK_CTL_IN_PADDING } else { ctl.flags_in | SPK_CTL_IN_PADDING };
        m.write(a.ctls + b as u64 * CTL, &ctl.to_bytes())?;
        let slot = bv.slot_ids[src as usize];
        let record = m.read(bv.slot_table + slot as u64 * SLOT, SpkSlotView::BYTES)?;
        m.write(a.entry_slots + b as u64 * SLOT, &record)?;
    }
    Ok(())
}

/// `spk_sg_end` on the CPU.
pub fn sg_end(m: &mut Mem, a: &SpkSgArgs) -> Result<(), BackendError> {
    check(a, "sg_end")?;
    if a.batch == 0 && a.entries != 1 {
        return invalid("sg_end: the fast path has one entry");
    }
    let batch = if a.batch != 0 { Some(SpkBatchView::from_bytes(&m.read(a.batch, SpkBatchView::BYTES)?)) } else { None };
    let (first, live) = batch.as_ref().map_or((0, 1), |bv| batch_window(bv, a.entries));
    let mut staging = if a.staging != 0 && a.flags & SPK_SG_PUBLISH != 0 {
        Some(staging_view_from_bytes(&m.read(a.staging, SpkStagingView::BYTES)?)).filter(|v| v.records > 0 && v.dev != 0)
    } else {
        None
    };
    for b in 0..live {
        let at = a.ctls + b as u64 * CTL;
        let mut ctl = read_ctl(m, at)?;
        if a.flags & SPK_SG_ADVANCE != 0 {
            advance_window(&mut ctl, a.k);
        }
        m.write(at, &ctl.to_bytes())?;
        if let Some(bv) = &batch {
            m.write(bv.ctls + (first + b) as u64 * CTL, &ctl.to_bytes())?;
        }
        if let Some(v) = &staging {
            let seq = v.write_seq + b as u64;
            let rec = record_of(&ctl, seq, if batch.is_some() { first + b } else { 0 });
            m.write(v.dev + (seq % v.records as u64) * SpkSgRecord::BYTES as u64, &rec.to_bytes())?;
        }
    }
    if let Some(v) = &mut staging {
        v.write_seq += live as u64;
        m.write(a.staging + offset_of!(SpkStagingView, write_seq) as u64, &v.write_seq.to_le_bytes())?;
    }
    if let Some(bv) = &batch {
        // The next launch of this graph takes the next window; after the last one, the first again.
        let next = if first + a.entries < bv.batch_size.min(SPK_MAX_BATCH) { first + a.entries } else { 0 };
        let flags = bv.flags & !(SPK_BV_FIRST_MASK << SPK_BV_FIRST_SHIFT) | next << SPK_BV_FIRST_SHIFT;
        m.write(a.batch + offset_of!(SpkBatchView, flags) as u64, &flags.to_le_bytes())?;
    }
    Ok(())
}

/// `include/sparkplug_m2.h`, for the tests that hold the Rust mirrors to it. Without the `cuda`
/// feature no compiler sees the header, so these tests are what keeps the two sides equal.
#[cfg(test)]
pub(crate) const HEADER: &str = include_str!("../../include/sparkplug_m2.h");

/// The integer after `name` in the header (`#define name v`, or `name = v` in an enum).
#[cfg(test)]
pub(crate) fn header_constant(name: &str) -> Option<u64> {
    let mut rest = HEADER;
    while let Some(at) = rest.find(name) {
        let before_ok = rest[..at].chars().next_back().is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        let tail = &rest[at + name.len()..];
        rest = tail;
        if !before_ok || tail.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let v = tail.trim_start().trim_start_matches('=').trim_start();
        let digits: String = v.chars().take_while(|c| c.is_ascii_hexdigit() || *c == 'x').collect();
        let parsed = match digits.strip_prefix("0x") {
            Some(h) => u64::from_str_radix(h, 16).ok(),
            None => digits.parse().ok(),
        };
        if parsed.is_some() {
            return parsed;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_constants_match_the_rust_ones() {
        for (name, v) in [
            ("SPK_NO_DRAFT", SPK_NO_DRAFT as u64),
            ("SPK_SG_ADVANCE", SPK_SG_ADVANCE as u64),
            ("SPK_SG_PUBLISH", SPK_SG_PUBLISH as u64),
            ("SPK_BV_FIRST_SHIFT", SPK_BV_FIRST_SHIFT as u64),
            ("SPK_BV_FIRST_MASK", SPK_BV_FIRST_MASK as u64),
            ("SPK_CTL_IN_PADDING", SPK_CTL_IN_PADDING as u64),
            ("SPK_SG_RING_OFFSET", SPK_SG_RING_OFFSET),
            ("SPK_SG_MAX_ENTRIES", SPK_SG_MAX_ENTRIES as u64),
        ] {
            assert_eq!(header_constant(name), Some(v), "{name}");
        }
    }

    /// Every `SPK_M2_ASSERT(sizeof(T) == n` and `SPK_M2_ASSERT(offsetof(T, f) == n` of the header
    /// against the Rust mirrors, and every mirrored field against the header.
    #[test]
    fn header_layout_asserts_match_the_rust_mirrors() {
        let layout = abi_layout();
        let mut seen = 0;
        for line in HEADER.lines() {
            let Some(body) = line.trim().strip_prefix("SPK_M2_ASSERT(") else { continue };
            let number = |s: &str| s.split("==").nth(1).and_then(|v| v.trim().split([',', ' ', '&']).next()?.parse::<usize>().ok());
            if let Some(rest) = body.strip_prefix("sizeof(") {
                let name = rest.split(')').next().unwrap();
                if let Some((_, size, _)) = layout.iter().find(|l| l.0 == name) {
                    assert_eq!(number(rest), Some(*size), "sizeof({name})");
                    seen += 1;
                }
            } else if let Some(rest) = body.strip_prefix("offsetof(") {
                let (name, field) = rest.split(')').next().unwrap().split_once(", ").unwrap();
                if let Some((_, _, fields)) = layout.iter().find(|l| l.0 == name) {
                    let off = fields.iter().find(|f| f.0 == field).unwrap_or_else(|| panic!("{name}.{field} is not mirrored")).1;
                    assert_eq!(number(rest), Some(off), "offsetof({name}, {field})");
                    seen += 1;
                }
            }
        }
        // Both sizes, and every field that is not at offset 0 or the reserved tail.
        let expected: usize = layout.iter().map(|(_, _, f)| 1 + f.iter().filter(|x| x.1 != 0 && x.0 != "reserved").count()).sum();
        assert_eq!(seen, expected);
    }

    #[test]
    fn records_and_staging_views_round_trip_at_their_c_offsets() {
        let rec = SpkSgRecord {
            seq: 9,
            position: 1 << 40,
            context_len: 77,
            slot_id: 3,
            batch_index: 5,
            n_emit: 2,
            n_acc: 1,
            emit_ids: [11, 12, 0, 0, 0, 0, 0, 0],
            flags_out: 2,
            ring_base: 3,
            commit_row: 1,
            next_rows: 3,
            next_window: [12, 40, 41, 0, 0, 0, 0, 0],
            active_routes: 6,
            reserved: 0,
        };
        let b = rec.to_bytes();
        assert_eq!(u32_at(&b, offset_of!(SpkSgRecord, n_emit)), 2);
        assert_eq!(u32_at(&b, offset_of!(SpkSgRecord, emit_ids) + 4), 12);
        assert_eq!(u32_at(&b, offset_of!(SpkSgRecord, next_window) + 8), 41);
        assert_eq!(u32_at(&b, offset_of!(SpkSgRecord, active_routes)), 6);
        assert_eq!(SpkSgRecord::from_bytes(&b), rec);
        assert_eq!(rec.emitted(), [11, 12]);
        assert_eq!(rec.next_drafts(), 2);

        let view = SpkStagingView { host: 1, dev: 2, bytes: 3, write_seq: 4, read_seq: 5, record_bytes: 128, records: 7, pad: [0; 16] };
        let b = staging_view_to_bytes(&view);
        assert_eq!(u64_at(&b, offset_of!(SpkStagingView, write_seq)), 4);
        assert_eq!(u32_at(&b, offset_of!(SpkStagingView, records)), 7);
        assert_eq!(staging_view_from_bytes(&b), view);
    }

    #[test]
    fn a_window_is_trimmed_or_padded_to_what_the_graph_verifies() {
        let mut ctl = SpkStepCtl { k_drafts: 2, rows: 3, ..Default::default() };
        ctl.window_ids[..3].copy_from_slice(&[10, 20, 30]);
        let mut same = ctl;
        fit_window(&mut same, 2);
        assert_eq!((same.k_drafts, same.rows, &same.window_ids[..3]), (2, 3, &[10, 20, 30][..]));
        let mut trimmed = ctl;
        fit_window(&mut trimmed, 0);
        assert_eq!((trimmed.k_drafts, trimmed.rows, trimmed.window_ids[0]), (0, 1, 10));
        let mut padded = SpkStepCtl { k_drafts: 1, rows: 2, ..Default::default() };
        padded.window_ids[..2].copy_from_slice(&[10, 20]);
        fit_window(&mut padded, 3);
        // The pads repeat the last token the window really holds.
        assert_eq!((padded.k_drafts, padded.rows, &padded.window_ids[..4]), (3, 4, &[10, 20, 20, 20][..]));
    }

    #[test]
    fn advancing_takes_the_leading_drafts_and_none_after_a_stop() {
        let base = SpkStepCtl { k_drafts: 2, rows: 3, next_drafts: [50, 51, SPK_NO_DRAFT, 53, 0, 0, 0, 0], ..Default::default() };
        let mut c = base;
        assert_eq!(advance_window(&mut c, 2), 2);
        assert_eq!((c.k_drafts, c.rows, &c.window_ids[1..3]), (2, 3, &[50, 51][..]));
        assert_eq!(c.next_drafts, [SPK_NO_DRAFT; 8]);
        // The drafter cut its proposal at the third draft: K = 4 still yields two.
        let mut c = base;
        assert_eq!(advance_window(&mut c, 4), 2);
        // K = 0: a graph without a drafter leaves a one-row window.
        let mut c = base;
        assert_eq!(advance_window(&mut c, 0), 0);
        assert_eq!((c.k_drafts, c.rows), (0, 1));
        let mut c = SpkStepCtl { flags_out: CTL_STOP_HIT, ..base };
        assert_eq!(advance_window(&mut c, 2), 0);
        assert_eq!((c.k_drafts, c.rows), (0, 1));
    }

    #[test]
    fn the_batch_window_counts_live_entries() {
        let mut bv = SpkBatchView { batch_size: 11, ..Default::default() };
        assert_eq!(batch_window(&bv, 8), (0, 8));
        bv.flags = 8 << SPK_BV_FIRST_SHIFT;
        assert_eq!(batch_window(&bv, 8), (8, 3));
        bv.batch_size = 3;
        bv.flags = 0;
        assert_eq!(batch_window(&bv, 4), (0, 3));
        assert_eq!(batch_window(&bv, 2), (0, 2));
    }

    /// A control record of each kind in reference memory.
    struct Rig {
        m: Mem,
        work: Dev,
        slots: Dev,
        batch: Dev,
        ctls: Dev,
        table: Dev,
        staging: Dev,
        ring: Dev,
    }

    fn rig(batch_size: u32, slot_ids: &[u32], records: u32) -> Rig {
        let mut m = Mem::default();
        let work = m.alloc(u64::from(SPK_SG_MAX_ENTRIES) * CTL);
        let slots = m.alloc(u64::from(SPK_SG_MAX_ENTRIES) * SLOT);
        let batch = m.alloc(256);
        let ctls = m.alloc(16 * CTL);
        let table = m.alloc(16 * SLOT);
        let staging = m.alloc(SPK_SG_RING_OFFSET + records as u64 * 128);
        let ring = staging + SPK_SG_RING_OFFSET;
        let mut bv = SpkBatchView { batch_size, graph_batch: 0, k_drafts: 0, ctls, slot_table: table, staging, ..Default::default() };
        bv.slot_ids[..slot_ids.len()].copy_from_slice(slot_ids);
        m.write(batch, &bv.to_bytes()).unwrap();
        for s in 0..16u64 {
            let view = SpkSlotView { ring: 0x1000 * (s + 1), ring_entries: 4, ..Default::default() };
            m.write(table + s * SLOT, &view.to_bytes()).unwrap();
        }
        for (e, &slot) in slot_ids.iter().enumerate() {
            let mut c = SpkStepCtl { slot_id: slot, position: 100 + e as u64, k_drafts: e as u32 % 3, next_drafts: [SPK_NO_DRAFT; 8], ..Default::default() };
            c.window_ids[..3].copy_from_slice(&[7 + e as u32, 70 + e as u32, 700 + e as u32]);
            m.write(ctls + e as u64 * CTL, &c.to_bytes()).unwrap();
        }
        let view = SpkStagingView { host: ring, dev: ring, bytes: records as u64 * 128, write_seq: 0, read_seq: 0, record_bytes: 128, records, pad: [0; 16] };
        m.write(staging, &staging_view_to_bytes(&view)).unwrap();
        Rig { m, work, slots, batch, ctls, table, staging, ring }
    }

    #[test]
    fn begin_gathers_the_window_and_pads_with_its_first_entry() {
        let mut r = rig(3, &[4, 9, 2], 8);
        let a = SpkSgArgs { ctls: r.work, batch: r.batch, entry_slots: r.slots, staging: 0, entries: 4, k: 0, verify: 1, flags: 0 };
        sg_begin(&mut r.m, &a).unwrap();
        for b in 0..4u64 {
            let src = if b < 3 { b } else { 0 };
            let c = read_ctl(&r.m, r.work + b * CTL).unwrap();
            assert_eq!((c.slot_id, c.batch_index, c.batch), ([4, 9, 2][src as usize], src as u32, r.batch));
            assert_eq!((c.k_drafts, c.rows), (1, 2));
            assert_eq!(c.flags_in & SPK_CTL_IN_PADDING != 0, b >= 3);
            // Entry 0 held no draft: its row 1 repeats its committed token.
            let want = if src == 0 { [7, 7] } else { [7 + src as u32, 70 + src as u32] };
            assert_eq!(&c.window_ids[..2], &want);
            let slot = SpkSlotView::from_bytes(&r.m.read(r.slots + b * SLOT, SpkSlotView::BYTES).unwrap());
            assert_eq!(slot.ring, 0x1000 * ([4u64, 9, 2][src as usize] + 1));
        }
        // The batch's own blocks are untouched until the end of the step.
        assert_eq!(read_ctl(&r.m, r.ctls).unwrap().k_drafts, 0);
        assert!(r.table != 0);
    }

    #[test]
    fn end_scatters_live_entries_publishes_them_and_moves_the_window() {
        let mut r = rig(3, &[4, 9, 2], 8);
        let mut a = SpkSgArgs { ctls: r.work, batch: r.batch, entry_slots: r.slots, staging: r.staging, entries: 2, k: 2, verify: 0, flags: 0 };
        // First launch: entries 0 and 1.
        sg_begin(&mut r.m, &a).unwrap();
        for b in 0..2u64 {
            let mut c = read_ctl(&r.m, r.work + b * CTL).unwrap();
            c.n_emit = 1;
            c.emit_ids[0] = 900 + b as u32;
            c.position += 1;
            c.window_ids[0] = 900 + b as u32;
            c.next_drafts = [60 + b as u32, if b == 0 { 61 } else { SPK_NO_DRAFT }, 0, 0, 0, 0, 0, 0];
            r.m.write(r.work + b * CTL, &c.to_bytes()).unwrap();
        }
        a.flags = SPK_SG_ADVANCE | SPK_SG_PUBLISH;
        sg_end(&mut r.m, &a).unwrap();
        let bv = SpkBatchView::from_bytes(&r.m.read(r.batch, 256).unwrap());
        assert_eq!(batch_window(&bv, 2), (2, 1), "the window moved to the third slot");
        let c0 = read_ctl(&r.m, r.ctls).unwrap();
        assert_eq!((c0.k_drafts, c0.rows, &c0.window_ids[..3]), (2, 3, &[900, 60, 61][..]));
        let c1 = read_ctl(&r.m, r.ctls + CTL).unwrap();
        assert_eq!((c1.k_drafts, c1.rows, &c1.window_ids[..2]), (1, 2, &[901, 60 + 1][..]));
        // Second launch: entry 2 and one padding entry, which leaves no trace.
        sg_begin(&mut r.m, &a).unwrap();
        let pad = read_ctl(&r.m, r.work + CTL).unwrap();
        assert_eq!((pad.slot_id, pad.flags_in & SPK_CTL_IN_PADDING), (2, SPK_CTL_IN_PADDING));
        sg_end(&mut r.m, &a).unwrap();
        let bv = SpkBatchView::from_bytes(&r.m.read(r.batch, 256).unwrap());
        assert_eq!(batch_window(&bv, 2), (0, 2), "after the last window, the first again");
        let view = staging_view_from_bytes(&r.m.read(r.staging, 64).unwrap());
        assert_eq!(view.write_seq, 3);
        let recs: Vec<SpkSgRecord> = (0..3).map(|i| SpkSgRecord::from_bytes(&r.m.read(r.ring + i * 128, 128).unwrap())).collect();
        assert_eq!(recs.iter().map(|x| (x.seq, x.slot_id, x.batch_index)).collect::<Vec<_>>(), [(0, 4, 0), (1, 9, 1), (2, 2, 2)]);
        assert_eq!((recs[0].emitted(), recs[0].next_rows, recs[0].position), (&[900][..], 3, 101));
        assert_eq!(recs[1].next_drafts(), 1);
        assert_eq!(read_ctl(&r.m, r.ctls + 2 * CTL).unwrap().flags_in & SPK_CTL_IN_PADDING, 0);
    }

    #[test]
    fn the_fast_path_end_works_in_place_and_wraps_the_ring() {
        let mut r = rig(1, &[5], 2);
        let a = SpkSgArgs { ctls: r.work, batch: 0, entry_slots: 0, staging: r.staging, entries: 1, k: 1, verify: 0, flags: SPK_SG_ADVANCE | SPK_SG_PUBLISH };
        for step in 0..3u32 {
            let c = SpkStepCtl { slot_id: 5, n_emit: 1, position: step as u64 + 1, next_drafts: [80 + step, 0, 0, 0, 0, 0, 0, 0], ..Default::default() };
            r.m.write(r.work, &c.to_bytes()).unwrap();
            sg_end(&mut r.m, &a).unwrap();
            let c = read_ctl(&r.m, r.work).unwrap();
            assert_eq!((c.k_drafts, c.window_ids[1]), (1, 80 + step));
        }
        // Three records through a ring of two: record 2 overwrote record 0.
        let at = |i: u64| SpkSgRecord::from_bytes(&r.m.read(r.ring + i * 128, 128).unwrap());
        assert_eq!((at(0).seq, at(1).seq, at(0).batch_index), (2, 1, 0));
        assert_eq!(staging_view_from_bytes(&r.m.read(r.staging, 64).unwrap()).write_seq, 3);
    }

    #[test]
    fn the_launcher_checks_reject_malformed_calls() {
        let mut r = rig(2, &[0, 1], 4);
        let good = SpkSgArgs { ctls: r.work, batch: r.batch, entry_slots: r.slots, staging: r.staging, entries: 2, k: 2, verify: 2, flags: 0 };
        assert!(sg_begin(&mut r.m, &good).is_ok());
        for bad in [
            SpkSgArgs { ctls: 0, ..good },
            SpkSgArgs { entries: 0, ..good },
            SpkSgArgs { entries: 17, ..good },
            SpkSgArgs { verify: 8, ..good },
            SpkSgArgs { batch: 0, ..good },
            SpkSgArgs { entry_slots: 0, ..good },
        ] {
            assert!(matches!(sg_begin(&mut r.m, &bad), Err(BackendError::Invalid(_))), "{bad:?}");
        }
        assert!(matches!(sg_end(&mut r.m, &SpkSgArgs { batch: 0, ..good }), Err(BackendError::Invalid(_))));
    }
}

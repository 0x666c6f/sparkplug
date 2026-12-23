//! K15 and K16 on K and V that a slot keeps in a ring. The kernels are the arena's: what they get here is a
//! memory in which the slot has an arena, whose rows stand in the ring.
use super::super::common::invalid;
use super::{attend, dflash, elem, qkv, Memory, Slot};
use crate::backend::{Dev, SpkSlotView};
use crate::backend_v3::{Elem, SpkAttendBlockArgs, SpkAttendV3Args, SpkInRing, SpkQkvArgs, SpkRowsAt};
use crate::error::BackendError;

/// Where that arena begins: above every address that a host or a device has.
const ARENA: Dev = 1 << 62;

struct Ring<'a> {
    m: &'a mut dyn Memory,
    /// The slot's record.
    slot: Dev,
    /// The first row of the ring.
    first: Dev,
    rows: u64,
    row_bytes: u64,
    /// The position after the launch's last row, which is the last that the ring has.
    end: u64,
}

impl Ring<'_> {
    /// Where the `n` bytes at `at` are.
    fn place(&self, at: Dev, n: usize) -> Result<Dev, BackendError> {
        let Some(at) = at.checked_sub(ARENA).filter(|_| self.row_bytes != 0) else { return Ok(at) };
        let (p, offset) = (at / self.row_bytes, at % self.row_bytes);
        if p >= self.end || p + self.rows < self.end || offset + n as u64 > self.row_bytes {
            return invalid(format!("position {p}, in a ring of {} rows with those before {}", self.rows, self.end));
        }
        Ok(self.first + p % self.rows * self.row_bytes + offset)
    }
}

impl Ring<'_> {
    /// The slot's record as a launch in the ring reads it: one layer of KV rows, in the arena.
    fn one_layer(&self, at: Dev, out: &mut [u8]) {
        if at == self.slot {
            let mut view = SpkSlotView::from_bytes(out);
            (view.kv_rows[0], view.kv_layers) = (ARENA, 1);
            out.copy_from_slice(&view.to_bytes());
        }
    }
}

impl Memory for Ring<'_> {
    fn load(&mut self, at: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        let from = self.place(at, out.len())?;
        self.m.load(from, out)?;
        self.one_layer(at, out);
        Ok(())
    }

    fn fetch(&mut self, at: Dev, n: usize) -> Result<Vec<u8>, BackendError> {
        let from = self.place(at, n)?;
        let mut out = self.m.fetch(from, n)?;
        self.one_layer(at, &mut out);
        Ok(out)
    }

    fn store(&mut self, at: Dev, bytes: &[u8]) -> Result<(), BackendError> {
        let to = self.place(at, bytes.len())?;
        self.m.store(to, bytes)
    }
}

/// Runs `launch` on the rows at `at`. A row of the ring has `layers` layers of `heads` KV heads and their width.
fn in_ring(
    m: &mut dyn Memory,
    at: &SpkRowsAt,
    ring_rows: u32,
    (layers, heads, e): (u32, [u32; 2], Elem),
    launch: impl FnOnce(&mut dyn Memory) -> Result<(), BackendError>,
) -> Result<(), BackendError> {
    let slot = Slot::open(m, at)?;
    let row_bytes = layers as u64 * 2 * heads[0] as u64 * heads[1] as u64 * e.bytes();
    if ring_rows < at.rows || ring_rows == 0 {
        return invalid(format!("{} rows in a ring of {ring_rows}", at.rows));
    }
    slot.owns(0, ring_rows as u64 * row_bytes)?;
    let (first, end) = (slot.entry(0)?, slot.p0 + at.rows as u64);
    launch(&mut Ring { m, slot: at.slot, first, rows: ring_rows as u64, row_bytes, end })
}

pub fn qkv(m: &mut dyn Memory, a: &SpkInRing<SpkQkvArgs>) -> Result<(), BackendError> {
    let q = &a.args;
    in_ring(m, &q.at, a.ring_rows, (q.layers, [q.kv_heads, q.head_dim], elem(q.elem)?), |m| qkv::qkv(m, q))
}

pub fn attend(m: &mut dyn Memory, a: &SpkInRing<SpkAttendV3Args>) -> Result<(), BackendError> {
    let k = &a.args;
    in_ring(m, &k.at, a.ring_rows, (k.layers, [k.kv_heads, k.head_dim], elem(k.elem)?), |m| attend::attend(m, k))
}

pub fn attend_block(m: &mut dyn Memory, a: &SpkInRing<SpkAttendBlockArgs>) -> Result<(), BackendError> {
    let k = &a.args;
    in_ring(m, &k.at, a.ring_rows, (k.layers, [k.kv_heads, k.head_dim], Elem::Bf16), |m| dflash::attend_block(m, k))
}

/// The ring after a pass serves every position that the pass reached, as long as it has room for the pass
/// and for what the next row looks back to. So the records of a pass are all the same.
pub fn keep(m: &mut dyn Memory, at: &SpkRowsAt) -> Result<(), BackendError> {
    let slot = Slot::open(m, at)?;
    if slot.view.ring_entries != 1 {
        return invalid(format!("a ring of {} entries is no ring of KV rows", slot.view.ring_entries));
    }
    let ring = slot.entry(0)?;
    let mut bytes = None;
    for r in 0..at.rows {
        for to in slot.after(r)?.into_iter().filter(|to| *to != ring) {
            if bytes.is_none() {
                bytes = Some(m.bytes(ring, slot.view.recurrent_bytes as usize)?);
            }
            m.store(to, bytes.as_deref().expect("read above"))?;
        }
    }
    Ok(())
}

//! The reference backend's view of memory: a table of regions it may address.
//!
//! On a unified-memory machine a device address *is* a host address, and the reference backend
//! models exactly that: allocations are host buffers whose addresses it hands out, and adopted
//! regions (the weight image) are addressed in place. Every access is bounds-checked against the
//! region table and copies in or out, so no Rust reference ever aliases backend memory.
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::guard::{Access, Running};
use crate::backend::Dev;
use crate::error::BackendError;
use crate::ids::SlotId;
use crate::numerics;

struct Region {
    len: u64,
    writable: bool,
    /// A state allocation, and the slot it belongs to once a step has run in it ([`super::guard`]).
    state: bool,
    owner: Option<SlotId>,
    /// An array of a shared KV pool, and how many conversations name each of its pages: they own it, page by
    /// page, and no slot does.
    names: Option<Arc<[u32]>>,
    /// Owned storage for allocations; `None` for adopted regions (owned by the caller).
    _owned: Option<Box<[u64]>>,
}

impl Region {
    /// The bytes from `addr` to the end of the region, which begins at `start`.
    fn left(&self, start: Dev, addr: Dev) -> u64 {
        (start + self.len).saturating_sub(addr)
    }
}

/// The most bytes of decoded tensors [`Mem::memo`] keeps: the tiny fixture's tables fit many times
/// over, a tensor of a real model does not and is decoded on every call, as before.
const MEMO_BYTES: usize = 64 << 20;

#[derive(Default)]
pub struct Mem {
    regions: BTreeMap<u64, Region>,
    allocated: u64,
    /// Decoded forms of tensors in read-only regions, by `(address, bytes, tag)` ([`Mem::memo`]).
    memo: HashMap<(Dev, u64, u64), Arc<Vec<f32>>>,
    memo_bytes: usize,
    /// Slot isolation ([`super::guard`]): off, the kernel that is running (`None`: the host), and
    /// the accesses of the batched call it belongs to.
    unguarded: bool,
    running: Option<Running>,
    log: RefCell<Vec<Access>>,
}

impl Mem {
    /// Allocates zeroed, 8-byte-aligned memory.
    pub fn alloc(&mut self, bytes: u64) -> Dev {
        let words = bytes.div_ceil(8).max(1) as usize;
        let mut b = vec![0u64; words].into_boxed_slice();
        let addr = b.as_mut_ptr() as u64;
        self.regions.insert(addr, Region { len: bytes, writable: true, state: false, owner: None, names: None, _owned: Some(b) });
        self.allocated += bytes;
        addr
    }

    pub fn free(&mut self, addr: Dev) {
        self.forget();
        if let Some(r) = self.regions.remove(&addr) {
            if r._owned.is_some() {
                self.allocated -= r.len;
            }
        }
    }

    /// Registers caller-owned memory. The caller guarantees it outlives every access.
    pub fn adopt(&mut self, addr: Dev, bytes: u64, writable: bool) {
        self.forget();
        self.regions.insert(addr, Region { len: bytes, writable, state: false, owner: None, names: None, _owned: None });
    }

    /// Whether kernels are held to the state of their own slot (on unless a test turns it off, to
    /// see what a fault does): see [`super::guard`].
    pub fn guard_slots(&mut self, on: bool) {
        self.unguarded = !on;
    }

    pub(super) fn guarded(&self) -> bool {
        !self.unguarded
    }

    /// Makes the allocation at `addr` one a slot can own.
    pub(super) fn hold_state(&mut self, addr: Dev) {
        if let Some(r) = self.regions.get_mut(&addr) {
            r.state = true;
        }
    }

    /// Makes the allocations at `arrays` those of a shared KV pool whose pages have so many `names`.
    pub(super) fn name_pages(&mut self, arrays: impl Iterator<Item = Dev>, names: &[u32]) {
        let names: Arc<[u32]> = names.into();
        for addr in arrays {
            if let Some(r) = self.regions.get_mut(&addr) {
                r.names = Some(names.clone());
            }
        }
    }

    /// The slot that owns the allocation `addr` lies in.
    pub(super) fn owner(&self, addr: Dev) -> Option<SlotId> {
        self.regions.range(..=addr).next_back().filter(|(start, r)| addr < *start + r.len).and_then(|(_, r)| r.owner)
    }

    /// The slot that owns the state allocation `addr` lies in: `slot`, if none did. `None` where
    /// there is no state, and where it belongs to the slots page by page.
    pub(super) fn claim(&mut self, addr: Dev, slot: SlotId) -> Option<SlotId> {
        let (_, r) = self.regions.range_mut(..=addr).next_back().filter(|(start, r)| r.state && r.names.is_none() && addr < **start + r.len)?;
        Some(*r.owner.get_or_insert(slot))
    }

    pub(super) fn set_running(&mut self, k: Option<Running>) {
        self.running = k;
    }

    pub(super) fn take_log(&mut self) -> Vec<Access> {
        std::mem::take(self.log.get_mut())
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    /// Whether `[addr, addr + len)` lies in a region nothing can write through this table: an
    /// adopted read-only image, whose bytes stay what they are for as long as it is adopted.
    fn read_only(&self, addr: Dev, len: u64) -> bool {
        match self.regions.range(..=addr).next_back() {
            Some((&start, r)) => !r.writable && len <= r.left(start, addr),
            None => false,
        }
    }

    fn forget(&mut self) {
        self.memo.clear();
        self.memo_bytes = 0;
    }

    /// `decode()`, computed once for a tensor that cannot change: every `(address, bytes)` of
    /// `sources` must lie in a read-only region, otherwise — or when the result is too large to
    /// keep — it is computed on every call. `tag` tells apart different decodings of one tensor.
    /// What a kernel computes does not depend on which of the two happened.
    pub fn memo(
        &mut self,
        sources: &[(Dev, u64)],
        tag: u64,
        decode: impl FnOnce(&Mem) -> Result<Vec<f32>, BackendError>,
    ) -> Result<Arc<Vec<f32>>, BackendError> {
        let stable = !sources.is_empty() && sources.iter().all(|&(a, n)| self.read_only(a, n));
        if !stable {
            return Ok(Arc::new(decode(self)?));
        }
        let key = (sources[0].0, sources[0].1, tag);
        if let Some(hit) = self.memo.get(&key) {
            return Ok(hit.clone());
        }
        let v = Arc::new(decode(self)?);
        let bytes = v.len() * 4;
        if self.memo_bytes + bytes <= MEMO_BYTES {
            self.memo_bytes += bytes;
            self.memo.insert(key, v.clone());
        }
        Ok(v)
    }

    fn check(&self, addr: Dev, len: u64, write: bool) -> Result<(), BackendError> {
        if len == 0 {
            return Ok(());
        }
        if addr == 0 {
            return Err(BackendError::Invalid("NULL dereference".into()));
        }
        let (&start, r) = self.regions.range(..=addr).next_back().ok_or_else(|| BackendError::Invalid(format!("address {addr:#x} is not mapped")))?;
        if len > r.left(start, addr) {
            return Err(BackendError::Invalid(format!("access [{addr:#x}, +{len}) leaves region [{start:#x}, +{})", r.len)));
        }
        if write && !r.writable {
            return Err(BackendError::Invalid(format!("write to read-only region at {addr:#x}")));
        }
        if let Some(k) = &self.running {
            k.admit(r.owner, addr, len, write)?;
            if let Some(names) = r.names.as_deref().filter(|n| !n.is_empty()) {
                k.admit_pages(names, r.len / names.len() as u64, addr - start, len, write)?;
            }
            if r.writable {
                k.record(&mut self.log.borrow_mut(), addr, len, write);
            }
        }
        Ok(())
    }

    pub fn read(&self, addr: Dev, len: usize) -> Result<Vec<u8>, BackendError> {
        // A length from a descriptor: it is held to the region before anything of that size is asked for.
        self.check(addr, len as u64, false)?;
        let mut out = vec![0u8; len];
        Self::copy_out(addr, &mut out);
        Ok(out)
    }

    /// [`Self::read`] into `out`: the host's reads of the control block allocate nothing.
    pub fn read_into(&self, addr: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.check(addr, out.len() as u64, false)?;
        Self::copy_out(addr, out);
        Ok(())
    }

    /// Copies `out.len()` bytes at `addr`, a range that [`Self::check`] has passed.
    fn copy_out(addr: Dev, out: &mut [u8]) {
        if !out.is_empty() {
            // SAFETY: the range lies inside a live region (checked by the caller); regions are either owned
            // by this table or adopted under the caller's lifetime guarantee. We copy, so no
            // reference to the region outlives this call.
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
        }
    }

    pub fn write(&mut self, addr: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.check(addr, data.len() as u64, true)?;
        if !data.is_empty() {
            // SAFETY: as in `read`, and the region is writable.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
        }
        Ok(())
    }

    pub fn copy(&mut self, dst: Dev, src: Dev, len: u64) -> Result<(), BackendError> {
        let data = self.read(src, len as usize)?;
        self.write(dst, &data)
    }

    pub fn fill(&mut self, dst: Dev, len: u64, byte: u8) -> Result<(), BackendError> {
        self.write(dst, &vec![byte; len as usize])
    }

    pub fn bf16(&self, addr: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
        Ok(numerics::bf16_slice_to_f32(&self.read(addr, n * 2)?))
    }
    pub fn f16(&self, addr: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
        Ok(numerics::f16_slice_to_f32(&self.read(addr, n * 2)?))
    }
    pub fn f32s(&self, addr: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
        Ok(numerics::f32_slice(&self.read(addr, n * 4)?))
    }
    pub fn u32s(&self, addr: Dev, n: usize) -> Result<Vec<u32>, BackendError> {
        Ok(self.read(addr, n * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub fn i32s(&self, addr: Dev, n: usize) -> Result<Vec<i32>, BackendError> {
        Ok(self.u32s(addr, n)?.into_iter().map(|v| v as i32).collect())
    }
    pub fn put_bf16(&mut self, addr: Dev, v: &[f32]) -> Result<(), BackendError> {
        self.write(addr, &numerics::f32_to_bf16_bytes(v))
    }
    pub fn put_f16(&mut self, addr: Dev, v: &[f32]) -> Result<(), BackendError> {
        self.write(addr, &numerics::f32_to_f16_bytes(v))
    }
    pub fn put_f32(&mut self, addr: Dev, v: &[f32]) -> Result<(), BackendError> {
        self.write(addr, &numerics::f32_bytes(v))
    }
    pub fn put_u32(&mut self, addr: Dev, v: &[u32]) -> Result<(), BackendError> {
        self.write(addr, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }
    pub fn put_i32(&mut self, addr: Dev, v: &[i32]) -> Result<(), BackendError> {
        self.write(addr, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accesses_are_bounds_checked() {
        let mut m = Mem::default();
        let a = m.alloc(16);
        m.write(a + 8, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(m.read(a + 8, 8).unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(m.read(a + 9, 8).is_err());
        assert!(m.read(0, 1).is_err());
        let ro = [9u8; 4];
        m.adopt(ro.as_ptr() as u64, 4, false);
        assert_eq!(m.read(ro.as_ptr() as u64, 4).unwrap(), vec![9; 4]);
        assert!(m.write(ro.as_ptr() as u64, &[0]).is_err());
        m.free(a);
        assert!(m.read(a, 1).is_err());
    }

    /// Its end is a small address again if it wraps, and so in front of the end of any region.
    #[test]
    fn an_access_past_the_last_address_is_refused() {
        let mut m = Mem::default();
        m.alloc(16);
        let table = [0u64; 2];
        m.adopt(table.as_ptr() as u64, 16, false);
        for addr in [u64::MAX - 3, u64::MAX - 7, u64::MAX] {
            assert!(m.read(addr, 8).is_err() && m.write(addr, &[1; 8]).is_err(), "{addr:#x}");
            assert!(!m.read_only(addr, 8), "{addr:#x}");
        }
    }

    #[test]
    fn an_empty_allocation_has_no_bytes_and_gives_none_back() {
        let mut m = Mem::default();
        let (some, none) = (m.alloc(24), m.alloc(0));
        assert_eq!(m.allocated_bytes(), 24);
        assert!(m.read(none, 0).is_ok() && m.read(none, 1).is_err() && m.write(none, &[1]).is_err());
        m.free(none);
        assert_eq!(m.allocated_bytes(), 24);
        m.free(some);
        assert_eq!(m.allocated_bytes(), 0);
    }

    #[test]
    fn memo_keeps_only_what_cannot_change() {
        fn decode(m: &mut Mem, src: &[(Dev, u64)], tag: u64, calls: &mut u32) -> Vec<f32> {
            let (addr, len) = src[0];
            let v = m.memo(src, tag, |m| {
                *calls += 1;
                Ok(m.read(addr, len as usize)?.iter().map(|&b| b as f32).collect())
            });
            v.unwrap().to_vec()
        }
        let mut m = Mem::default();
        let ro = [1u8, 2, 3, 4];
        let ro_addr = ro.as_ptr() as u64;
        m.adopt(ro_addr, 4, false);
        let mut calls = 0;
        // A read-only tensor is decoded once per tag.
        assert_eq!(decode(&mut m, &[(ro_addr, 4)], 0, &mut calls), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(decode(&mut m, &[(ro_addr, 4)], 0, &mut calls), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(calls, 1);
        decode(&mut m, &[(ro_addr, 4)], 1, &mut calls);
        assert_eq!(calls, 2);
        // Writable memory is decoded every time, and so is a tensor with a writable part.
        let rw = m.alloc(4);
        m.write(rw, &[5, 6, 7, 8]).unwrap();
        for _ in 0..2 {
            assert_eq!(decode(&mut m, &[(rw, 4)], 0, &mut calls), vec![5.0, 6.0, 7.0, 8.0]);
            decode(&mut m, &[(ro_addr, 4), (rw, 4)], 2, &mut calls);
        }
        assert_eq!(calls, 6);
        // A range that leaves its region is not kept either.
        decode(&mut m, &[(ro_addr, 2)], 3, &mut calls);
        decode(&mut m, &[(ro_addr, 2)], 3, &mut calls);
        assert_eq!(calls, 7);
        // Adopting again, at this address or any other, forgets; so does a free.
        m.adopt(ro_addr, 4, false);
        decode(&mut m, &[(ro_addr, 4)], 0, &mut calls);
        assert_eq!(calls, 8);
        m.free(rw);
        decode(&mut m, &[(ro_addr, 4)], 0, &mut calls);
        assert_eq!(calls, 9);
    }
}

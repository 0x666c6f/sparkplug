//! The reference backend's view of memory: a table of regions it may address.
//!
//! On a unified-memory machine a device address *is* a host address, and the reference backend
//! models exactly that: allocations are host buffers whose addresses it hands out, and adopted
//! regions (the weight image) are addressed in place. Every access is bounds-checked against the
//! region table and copies in or out, so no Rust reference ever aliases backend memory.
use std::collections::BTreeMap;

use crate::backend::Dev;
use crate::error::BackendError;
use crate::numerics;

struct Region {
    len: u64,
    writable: bool,
    /// Owned storage for allocations; `None` for adopted regions (owned by the caller).
    _owned: Option<Box<[u64]>>,
}

#[derive(Default)]
pub struct Mem {
    regions: BTreeMap<u64, Region>,
    allocated: u64,
}

impl Mem {
    /// Allocates zeroed, 8-byte-aligned memory.
    pub fn alloc(&mut self, bytes: u64) -> Dev {
        let words = bytes.div_ceil(8).max(1) as usize;
        let mut b = vec![0u64; words].into_boxed_slice();
        let addr = b.as_mut_ptr() as u64;
        self.regions.insert(addr, Region { len: bytes.max(1), writable: true, _owned: Some(b) });
        self.allocated += bytes;
        addr
    }

    pub fn free(&mut self, addr: Dev) {
        if let Some(r) = self.regions.remove(&addr) {
            if r._owned.is_some() {
                self.allocated -= r.len;
            }
        }
    }

    /// Registers caller-owned memory. The caller guarantees it outlives every access.
    pub fn adopt(&mut self, addr: Dev, bytes: u64, writable: bool) {
        self.regions.insert(addr, Region { len: bytes, writable, _owned: None });
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    fn check(&self, addr: Dev, len: u64, write: bool) -> Result<(), BackendError> {
        if len == 0 {
            return Ok(());
        }
        if addr == 0 {
            return Err(BackendError::Invalid("NULL dereference".into()));
        }
        let (start, r) = self.regions.range(..=addr).next_back().ok_or_else(|| BackendError::Invalid(format!("address {addr:#x} is not mapped")))?;
        if addr + len > start + r.len {
            return Err(BackendError::Invalid(format!("access [{addr:#x}, +{len}) leaves region [{start:#x}, +{})", r.len)));
        }
        if write && !r.writable {
            return Err(BackendError::Invalid(format!("write to read-only region at {addr:#x}")));
        }
        Ok(())
    }

    pub fn read(&self, addr: Dev, len: usize) -> Result<Vec<u8>, BackendError> {
        self.check(addr, len as u64, false)?;
        let mut out = vec![0u8; len];
        if len > 0 {
            // SAFETY: the range lies inside a live region (checked above); regions are either owned
            // by this table or adopted under the caller's lifetime guarantee. We copy, so no
            // reference to the region outlives this call.
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), len) };
        }
        Ok(out)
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
}

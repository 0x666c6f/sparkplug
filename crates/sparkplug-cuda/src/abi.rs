//! The C side of the ABI, as compiled from `include/sparkplug_cuda.h` by `build.rs`.
//!
//! The build already fails if a size, offset or constant differs; [`c_layout`] exposes the
//! C compiler's own `sizeof`/`offsetof` values so a test can compare them with
//! `sparkplug_core::backend::abi_layout()` at run time as well.

unsafe extern "C" {
    static spk_abi_table_len: u64;
    static spk_abi_table: [u64; 0];
    static spk_abi_version: u32;
}

/// `sizeof` and `offsetof` values in `abi_layout()` order: per struct, its size then its fields.
pub fn c_layout() -> Vec<u64> {
    // SAFETY: the C object defines `spk_abi_table` with exactly `spk_abi_table_len` elements and
    // never writes either.
    unsafe {
        let n = spk_abi_table_len as usize;
        std::slice::from_raw_parts(std::ptr::addr_of!(spk_abi_table) as *const u64, n).to_vec()
    }
}

/// `SPK_ABI_VERSION` as the header defines it.
pub fn c_abi_version() -> u32 {
    // SAFETY: a constant defined by the C object.
    unsafe { spk_abi_version }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::backend::{abi_layout, SPK_ABI_VERSION};

    #[test]
    fn c_header_layout_matches_the_rust_mirrors() {
        let rust: Vec<u64> =
            abi_layout().into_iter().flat_map(|(_, size, fields)| std::iter::once(size as u64).chain(fields.into_iter().map(|f| f.1 as u64))).collect();
        assert_eq!(c_layout(), rust);
        assert_eq!(c_abi_version(), SPK_ABI_VERSION);
    }

    #[test]
    fn documented_struct_sizes() {
        // ARCHITECTURE.md §5.3: the step control block is 512 bytes, the slot record 288.
        let sizes: Vec<(&str, usize)> = abi_layout().into_iter().map(|(n, s, _)| (n, s)).collect();
        assert!(sizes.contains(&("SpkStepCtl", 512)));
        assert!(sizes.contains(&("SpkSlotView", 288)));
        assert!(sizes.contains(&("SpkWeight", 88)));
        // ADR-003 (revised): the batch view and the 16 MiB staging buffer's record.
        assert!(sizes.contains(&("SpkBatchView", 256)));
        assert!(sizes.contains(&("SpkStagingView", 64)));
        assert_eq!(c_layout()[0], 152, "SpkDeviceInfo");
    }
}

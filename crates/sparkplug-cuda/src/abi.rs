//! The C layout and version checked at build time against sparkplug-core.
pub use sparkplug_cuda_abi::{c_abi_version, c_layout};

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
        // ARCHITECTURE.md §5.3: the step control block is 512 bytes, the slot record 296.
        let sizes: Vec<(&str, usize)> = abi_layout().into_iter().map(|(n, s, _)| (n, s)).collect();
        assert!(sizes.contains(&("SpkStepCtl", 512)));
        assert!(sizes.contains(&("SpkSlotView", 296)));
        assert!(sizes.contains(&("SpkWeight", 88)));
        // ADR-003 (revised): the batch view and the 16 MiB staging buffer's record.
        assert!(sizes.contains(&("SpkBatchView", 256)));
        assert!(sizes.contains(&("SpkStagingView", 64)));
        assert_eq!(c_layout()[0], 152, "SpkDeviceInfo");
    }
}

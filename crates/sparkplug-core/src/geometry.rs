//! Byte geometry of state and scratch records shared by architectures, pools and kernels.

/// FP8 KV row of one position: key and value codes, then the per-128-group f32 scales of the key,
/// then those of the value. `head_dim = 256` gives the documented 528 B.
pub const fn kv_row_bytes(head_dim: u32) -> u32 {
    2 * head_dim + 2 * 4 * head_dim.div_ceil(128)
}

/// Indexer key of one position: `idx_dim` FP8 codes and one f32 scale (132 B for 128).
pub const fn index_key_bytes(idx_dim: u32) -> u32 {
    idx_dim + 4
}

/// Geometry of one GDP mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpGeom {
    pub heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub householder: u32,
}

impl GdpGeom {
    pub const fn q_dim(&self) -> u32 {
        self.heads * self.key_dim
    }
    pub const fn k_dim(&self) -> u32 {
        self.heads * self.householder * self.key_dim
    }
    pub const fn v_dim(&self) -> u32 {
        self.heads * self.householder * self.value_dim
    }
    pub const fn o_dim(&self) -> u32 {
        self.heads * self.value_dim
    }
    pub const fn conv_channels(&self) -> u32 {
        self.q_dim() + self.k_dim() + self.v_dim()
    }
    /// Recurrent state: f32 `[heads, value_dim, key_dim]`.
    pub const fn recurrent_bytes(&self) -> u64 {
        self.heads as u64 * self.value_dim as u64 * self.key_dim as u64 * 4
    }
    /// Conv window: BF16 `[channels, 3]`, oldest input first.
    pub const fn conv_bytes(&self) -> u64 {
        self.conv_channels() as u64 * 3 * 2
    }
    /// One mixer's record in a ring entry or checkpoint (887,808 B for NemoChonk-Nano).
    pub const fn state_bytes(&self) -> u64 {
        self.recurrent_bytes() + self.conv_bytes()
    }
    /// f32 values of the prefill/decode record of one (head, token) on CUDA (K09/K10):
    /// `e | β[nh] | pad to 4 | k̂[nh][dk] | v[nh][dv] | q̂[dk]` — 708 for NemoChonk-Nano.
    pub const fn record_floats(&self) -> u64 {
        ((self.householder as u64 + 1 + 3) & !3) + self.householder as u64 * (self.key_dim as u64 + self.value_dim as u64) + self.key_dim as u64
    }
    /// Bytes of the K09/K10 records scratch for one row (67,968 B for NemoChonk-Nano).
    pub const fn record_bytes(&self) -> u64 {
        self.heads as u64 * self.record_floats() * 4
    }
    /// f32 values of one head's factor record (`SPK_GDP_FACTOR_COMMIT`): the operands of one
    /// token's state update, `k̂[nh][dk] | v'[nh][dv] | e` — 577 for NemoChonk-Nano.
    pub const fn factor_floats(&self) -> u64 {
        self.householder as u64 * (self.key_dim as u64 + self.value_dim as u64) + 1
    }
    /// Bytes from one head's share of a mixer's recurrent block to the next; a factor record sits
    /// at the start of its head's share.
    pub const fn head_bytes(&self) -> u64 {
        self.value_dim as u64 * self.key_dim as u64 * 4
    }
}

/// Layout of the `Groups` route-grouping record of K05 (CUDA_KERNELS.md K05):
/// `i32 size; i32 expert[limit]; i32 count[limit]; i32 token[slots]; i32 slot[slots]; f32 weight[slots]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupsLayout {
    pub limit: u32,
    pub slots: u32,
}

impl GroupsLayout {
    pub const fn new(n_experts: u32, rows: u32, top_k: u32) -> Self {
        GroupsLayout { limit: n_experts + (rows * top_k).div_ceil(16), slots: n_experts * 32 + rows * top_k }
    }
    pub const fn bytes(&self) -> u64 {
        4 * (1 + 2 * self.limit as u64 + 3 * self.slots as u64)
    }
    pub const fn expert_off(&self) -> u64 {
        4
    }
    pub const fn count_off(&self) -> u64 {
        4 + 4 * self.limit as u64
    }
    pub const fn token_off(&self) -> u64 {
        4 + 8 * self.limit as u64
    }
    pub const fn slot_off(&self) -> u64 {
        self.token_off() + 4 * self.slots as u64
    }
    pub const fn weight_off(&self) -> u64 {
        self.slot_off() + 4 * self.slots as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn documented_state_sizes() {
        assert_eq!(kv_row_bytes(256), 528);
        assert_eq!(index_key_bytes(128), 132);
        let g = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };
        assert_eq!((g.q_dim(), g.k_dim(), g.v_dim(), g.o_dim()), (3072, 9216, 4608, 1536));
        assert_eq!(g.recurrent_bytes(), 786_432);
        assert_eq!(g.conv_bytes(), 101_376);
        assert_eq!(g.state_bytes(), 887_808);
        assert_eq!(32 * g.state_bytes(), 28_409_856);
    }

    #[test]
    fn groups_layout_matches_the_baseline_at_8192_rows() {
        // CUDA_KERNELS.md K05: 1,224,708 B at 8,192 rows.
        assert_eq!(GroupsLayout::new(512, 8192, 10).bytes(), 1_224_708);
    }
}

//! Small identifier types shared by every crate (ARCHITECTURE.md §3).

/// A token id in the model's vocabulary.
pub type TokenId = u32;
/// An absolute position in a sequence.
pub type Position = u64;
/// A block index (0–39 for NemoChonk-Nano, 40 for the MTP block).
pub type BlockIdx = u16;
/// A slot of the state pool.
pub type SlotId = u32;

/// Identifies one request for its whole life.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

/// Architecture identifier stored in the artifact header (WEIGHT_FORMAT.md §3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArchId(pub u32);

impl ArchId {
    pub const NEMOCHONK_NANO: ArchId = ArchId(1);
    /// A dense GQA transformer of the Llama-3 / Mistral-dense family: RMSNorm, RoPE, grouped-query
    /// attention, SwiGLU MLP, no routed experts (ADR-011's `dense` profile).
    pub const DENSE_GQA: ArchId = ArchId(2);
    pub const TINY_FIXTURE: ArchId = ArchId(0x8000_0001);
    /// The tiny dense test architecture: the `DENSE_GQA` program over test dimensions.
    pub const TINY_DENSE: ArchId = ArchId(0x8000_0002);

    pub fn name(self) -> &'static str {
        match self {
            ArchId::NEMOCHONK_NANO => "nemochonk_nano",
            ArchId::DENSE_GQA => "dense_gqa",
            ArchId::TINY_FIXTURE => "tiny_fixture",
            ArchId::TINY_DENSE => "tiny_dense",
            _ => "unknown",
        }
    }

    /// The architectures of the dense GQA program (`sparkplug_models::dense`).
    pub fn is_dense(self) -> bool {
        matches!(self, ArchId::DENSE_GQA | ArchId::TINY_DENSE)
    }

    /// The test architectures, which every backend may run on the CPU reference.
    pub fn is_test_fixture(self) -> bool {
        matches!(self, ArchId::TINY_FIXTURE | ArchId::TINY_DENSE)
    }
}

/// Quantization recipe identifier stored in the artifact header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecipeId(pub u32);

impl RecipeId {
    pub const W25_INT4_MXFP8: RecipeId = RecipeId(1);
    pub const MXFP4: RecipeId = RecipeId(2);
    /// A model without routed experts: every linear `INT4G32_T16`, embeddings and norms BF16 (the
    /// recipe of a dense GQA artifact, ADR-011's trunk format of the `dense` profile).
    pub const INT4: RecipeId = RecipeId(3);

    pub fn name(self) -> &'static str {
        match self {
            RecipeId::W25_INT4_MXFP8 => "w25-int4-mxfp8",
            RecipeId::MXFP4 => "mxfp4",
            RecipeId::INT4 => "int4",
            _ => "unknown",
        }
    }

    pub fn from_name(s: &str) -> Option<RecipeId> {
        match s {
            "w25-int4-mxfp8" => Some(RecipeId::W25_INT4_MXFP8),
            "mxfp4" => Some(RecipeId::MXFP4),
            "int4" => Some(RecipeId::INT4),
            _ => None,
        }
    }
}

/// Rounds down to the 64-token checkpoint grid.
pub fn floor64(p: Position) -> Position {
    p & !63
}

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
    pub const TINY_FIXTURE: ArchId = ArchId(0x8000_0001);

    pub fn name(self) -> &'static str {
        match self {
            ArchId::NEMOCHONK_NANO => "nemochonk_nano",
            ArchId::TINY_FIXTURE => "tiny_fixture",
            _ => "unknown",
        }
    }
}

/// Quantization recipe identifier stored in the artifact header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecipeId(pub u32);

impl RecipeId {
    pub const W25_INT4_MXFP8: RecipeId = RecipeId(1);
    pub const MXFP4: RecipeId = RecipeId(2);

    pub fn name(self) -> &'static str {
        match self {
            RecipeId::W25_INT4_MXFP8 => "w25-int4-mxfp8",
            RecipeId::MXFP4 => "mxfp4",
            _ => "unknown",
        }
    }

    pub fn from_name(s: &str) -> Option<RecipeId> {
        match s {
            "w25-int4-mxfp8" => Some(RecipeId::W25_INT4_MXFP8),
            "mxfp4" => Some(RecipeId::MXFP4),
            _ => None,
        }
    }
}

/// Rounds down to the 64-token checkpoint grid.
pub fn floor64(p: Position) -> Position {
    p & !63
}

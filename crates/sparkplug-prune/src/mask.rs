//! The prune pack: the live masks, the active-index tables and, optionally, the compacted
//! records of every expert of a model, in one self-describing blob (`SPPRMASK`).
//!
//! The blob follows the conventions of `.splug` (docs/WEIGHT_FORMAT.md §1–§3): little-endian, a
//! 256-byte header at offset 0 whose common fields sit at the offsets `.splug` uses, zero-filled
//! padding, the same three alignments, CRC32C on everything small and BLAKE3 on everything large,
//! a 64-byte footer, header written last. Every offset is relative to the start of the blob, so
//! the blob can be a file of its own or a section of a `.splug` artifact.
//!
//! ```text
//! offset 0
//! ┌──────────────────────────────────────────────────────────────┐
//! │ PackHeader (256 B) + zero padding to 4 KiB                   │
//! ├──────────────────────────────────────────────────────────────┤
//! │ layer table    layer_count × 128 B           (4 KiB aligned) │
//! │ expert table   expert_count × 32 B           (4 KiB aligned) │  index region
//! │ per layer: mask plane, then index-table plane                │  [4096, index_end)
//! │                fixed stride per expert  (each 4 KiB aligned) │
//! ├────────── records_offset (2 MiB aligned, optional) ──────────┤
//! │ per layer (2 MiB aligned): compacted expert records,         │  records region
//! │                each on an `align_record` boundary            │
//! ├────────────── footer_offset (4 KiB aligned) ─────────────────┤
//! │ PackFooter (64 B) + zero padding to 4 KiB                    │
//! └──────────────────────────────────────────────────────────────┘
//! file_bytes
//! ```
//!
//! Everything a kernel needs for expert `e` of a layer is found with arithmetic on the layer
//! entry: its mask words at `mask_offset + e·mask_stride`, its index table at `ait_offset +
//! e·ait_stride`, its record through expert-table entry `first_expert + e`. Nothing is parsed.
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::bits::{LiveMask, BLOCK};
use crate::error::{PruneError, Result};
use crate::payload::{up, FfnGeom, PayloadKind, RecordLayout, ALIGN_SECTION, ALIGN_TENSOR, ALIGN_TILE};
use crate::plan::{locate, AitEntry, Located, PrunePlan};

pub const MAGIC: [u8; 8] = *b"SPPRMASK";
pub const MAGIC_END: [u8; 8] = *b"SPPRMEND";
pub const VERSION_MAJOR: u32 = 1;
pub const VERSION_MINOR: u32 = 0;
pub const HEADER_BYTES: usize = 256;
pub const FOOTER_BYTES: usize = 64;
pub const ENDIAN_TAG: u32 = 0x0102_0304;
pub const LAYER_ENTRY_BYTES: usize = 128;
pub const EXPERT_ENTRY_BYTES: usize = 32;
/// `CRC32C | BLAKE3`, the `.splug` value.
pub const CHECKSUM_KIND: u32 = 3;

/// The blob holds compacted records, not only masks.
pub const FLAG_HAS_RECORDS: u64 = 1;
/// Every mask was checked lossless against the record it applies to: the pruned experts compute
/// bit for bit what the dense records compute.
pub const FLAG_LOSSLESS: u64 = 2;

/// Layer flag: the experts have a `gate_proj`.
pub const LAYER_GATED: u32 = 1;

/// Expert flag: no unit is dead; the record is the unpruned record.
pub const EXPERT_DENSE: u32 = 1;
/// Expert flag: no unit is live; the record is empty and the expert outputs `+0`.
pub const EXPERT_EMPTY: u32 = 2;
/// Expert flag: no stored scale group has lost a unit (`n_live == group_granule × n_groups`).
/// The compact record is then an ordinary record of `n_live` hidden units: compact row `r` feeds
/// compact column `r`, groups are whole, and a kernel needs neither the mask nor the index table.
pub const EXPERT_ALIGNED: u32 = 4;

/// How the masks of a pack were decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Criterion {
    /// A unit is dead when its `down_proj` column is exactly zero as stored.
    ExactZero = 1,
    /// A unit is dead when no weight of its `down_proj` column exceeds `epsilon` in magnitude.
    Epsilon = 2,
    /// The masks come from elsewhere, for example from the checkpoint a quantized artifact was
    /// converted from.
    External = 3,
}

impl Criterion {
    pub fn from_u32(v: u32) -> Option<Criterion> {
        [Criterion::ExactZero, Criterion::Epsilon, Criterion::External].into_iter().find(|c| *c as u32 == v)
    }

    pub fn name(self) -> &'static str {
        match self {
            Criterion::ExactZero => "exact-zero",
            Criterion::Epsilon => "epsilon",
            Criterion::External => "external",
        }
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

fn blake3_of(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

const TENSOR: u64 = ALIGN_TENSOR as u64;
const SECTION: u64 = ALIGN_SECTION as u64;

fn up64(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// Bytes of one expert's row in a mask plane: one little-endian `u64` per 64 hidden units,
/// zero-padded to a 128-byte boundary.
pub fn mask_stride(hidden: usize) -> usize {
    up(hidden.div_ceil(BLOCK) * 8, ALIGN_TILE)
}

/// Bytes of one expert's row in an index-table plane: one `{u32 row_base, u32 group_base}` per
/// 64 hidden units and a final entry holding the totals, zero-padded to a 128-byte boundary.
pub fn ait_stride(hidden: usize) -> usize {
    up((hidden.div_ceil(BLOCK) + 1) * 8, ALIGN_TILE)
}

/// `PackHeader`: 256 bytes at offset 0.
///
/// | Offset | Size | Field | `.splug` field at the same offset |
/// |---:|---:|---|---|
/// | 0 | 8 | `magic` = `"SPPRMASK"` | `magic` |
/// | 8 | 4 | `version_major` = 1 | `version_major` |
/// | 12 | 4 | `version_minor` = 0 | `version_minor` |
/// | 16 | 4 | `header_bytes` = 256 | `header_bytes` |
/// | 20 | 4 | `endian_tag` = `0x01020304` | `endian_tag` |
/// | 24 | 8 | `file_bytes` | `file_bytes` |
/// | 32 | 8 | `flags` | `flags` |
/// | 40 | 4 | `criterion` | |
/// | 44 | 4 | `epsilon` (binary32) | |
/// | 48 | 8 | `layer_table_offset` | `section_table_offset` |
/// | 56 | 4 | `layer_count` | `section_count` |
/// | 60 | 4 | `layer_entry_bytes` = 128 | `section_entry_bytes` |
/// | 64 | 8 | `expert_table_offset` | `tensor_table_offset` |
/// | 72 | 4 | `expert_count` | `tensor_count` |
/// | 76 | 4 | `expert_entry_bytes` = 32 | `tensor_desc_bytes` |
/// | 80 | 8 | `planes_offset` | |
/// | 88 | 8 | `index_end` | |
/// | 96 | 8 | `records_offset` | `payload_offset` |
/// | 104 | 8 | `records_end` | |
/// | 112 | 4 | `align_tile` = 128 | `align_tile` |
/// | 116 | 4 | `align_tensor` = 4096 | `align_tensor` |
/// | 120 | 4 | `align_section` = 2097152 | `align_section` |
/// | 124 | 4 | `checksum_kind` = 3 | `checksum_kind` |
/// | 128 | 32 | `index_blake3` over `[4096, index_end)` | `index_blake3` |
/// | 160 | 32 | `records_blake3` over `[records_offset, records_end)` | `payload_blake3` |
/// | 192 | 16 | `source_id` | `uuid` |
/// | 208 | 8 | `total_units` | |
/// | 216 | 8 | `footer_offset` | `footer_offset` |
/// | 224 | 8 | `live_units` | |
/// | 232 | 4 | `layer_table_crc32c` | |
/// | 236 | 4 | `expert_table_crc32c` | |
/// | 240 | 4 | `align_record` | |
/// | 244 | 8 | reserved, zero | |
/// | 252 | 4 | `header_crc32c` over `[0, 252)` | `header_crc32c` |
#[derive(Debug, Clone, PartialEq)]
pub struct PackHeader {
    pub version_major: u32,
    pub version_minor: u32,
    pub file_bytes: u64,
    pub flags: u64,
    pub criterion: Criterion,
    pub epsilon: f32,
    pub layer_table_offset: u64,
    pub layer_count: u32,
    pub expert_table_offset: u64,
    pub expert_count: u32,
    pub planes_offset: u64,
    pub index_end: u64,
    pub records_offset: u64,
    pub records_end: u64,
    pub align_tile: u32,
    pub align_tensor: u32,
    pub align_section: u32,
    pub checksum_kind: u32,
    pub index_blake3: [u8; 32],
    pub records_blake3: [u8; 32],
    /// Identifies what the masks were computed from; all zero when unknown.
    pub source_id: [u8; 16],
    /// Hidden units over every expert of every layer.
    pub total_units: u64,
    pub footer_offset: u64,
    /// Hidden units that are live.
    pub live_units: u64,
    pub layer_table_crc32c: u32,
    pub expert_table_crc32c: u32,
    /// Alignment of every record inside its layer's records.
    pub align_record: u32,
    /// As stored; recomputed by `encode`.
    pub header_crc32c: u32,
}

impl PackHeader {
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut b = [0u8; HEADER_BYTES];
        b[0..8].copy_from_slice(&MAGIC);
        put32(&mut b, 8, self.version_major);
        put32(&mut b, 12, self.version_minor);
        put32(&mut b, 16, HEADER_BYTES as u32);
        put32(&mut b, 20, ENDIAN_TAG);
        put64(&mut b, 24, self.file_bytes);
        put64(&mut b, 32, self.flags);
        put32(&mut b, 40, self.criterion as u32);
        put32(&mut b, 44, self.epsilon.to_bits());
        put64(&mut b, 48, self.layer_table_offset);
        put32(&mut b, 56, self.layer_count);
        put32(&mut b, 60, LAYER_ENTRY_BYTES as u32);
        put64(&mut b, 64, self.expert_table_offset);
        put32(&mut b, 72, self.expert_count);
        put32(&mut b, 76, EXPERT_ENTRY_BYTES as u32);
        put64(&mut b, 80, self.planes_offset);
        put64(&mut b, 88, self.index_end);
        put64(&mut b, 96, self.records_offset);
        put64(&mut b, 104, self.records_end);
        put32(&mut b, 112, self.align_tile);
        put32(&mut b, 116, self.align_tensor);
        put32(&mut b, 120, self.align_section);
        put32(&mut b, 124, self.checksum_kind);
        b[128..160].copy_from_slice(&self.index_blake3);
        b[160..192].copy_from_slice(&self.records_blake3);
        b[192..208].copy_from_slice(&self.source_id);
        put64(&mut b, 208, self.total_units);
        put64(&mut b, 216, self.footer_offset);
        put64(&mut b, 224, self.live_units);
        put32(&mut b, 232, self.layer_table_crc32c);
        put32(&mut b, 236, self.expert_table_crc32c);
        put32(&mut b, 240, self.align_record);
        let crc = crc32c::crc32c(&b[..252]);
        put32(&mut b, 252, crc);
        b
    }

    /// Parses and checks magic, endianness, version, entry sizes, alignments and the CRC.
    pub fn decode(b: &[u8]) -> Result<PackHeader> {
        if b.len() < HEADER_BYTES {
            return Err(PruneError::Truncated("prune pack header".into()));
        }
        if b[0..8] != MAGIC {
            return Err(PruneError::BadMagic("not a prune pack (SPPRMASK)".into()));
        }
        if u32_at(b, 20) != ENDIAN_TAG {
            return Err(PruneError::invalid("endian tag"));
        }
        let version_major = u32_at(b, 8);
        if version_major != VERSION_MAJOR {
            return Err(PruneError::Version(version_major));
        }
        if u32_at(b, 16) != HEADER_BYTES as u32 || u32_at(b, 60) != LAYER_ENTRY_BYTES as u32 || u32_at(b, 76) != EXPERT_ENTRY_BYTES as u32 {
            return Err(PruneError::invalid("header or entry sizes"));
        }
        let stored = u32_at(b, 252);
        if crc32c::crc32c(&b[..252]) != stored {
            return Err(PruneError::Checksum("header_crc32c".into()));
        }
        if b[244..252].iter().any(|&x| x != 0) {
            return Err(PruneError::invalid("non-zero reserved header bytes"));
        }
        let h = PackHeader {
            version_major,
            version_minor: u32_at(b, 12),
            file_bytes: u64_at(b, 24),
            flags: u64_at(b, 32),
            criterion: Criterion::from_u32(u32_at(b, 40)).ok_or_else(|| PruneError::invalid(format!("criterion {}", u32_at(b, 40))))?,
            epsilon: f32::from_bits(u32_at(b, 44)),
            layer_table_offset: u64_at(b, 48),
            layer_count: u32_at(b, 56),
            expert_table_offset: u64_at(b, 64),
            expert_count: u32_at(b, 72),
            planes_offset: u64_at(b, 80),
            index_end: u64_at(b, 88),
            records_offset: u64_at(b, 96),
            records_end: u64_at(b, 104),
            align_tile: u32_at(b, 112),
            align_tensor: u32_at(b, 116),
            align_section: u32_at(b, 120),
            checksum_kind: u32_at(b, 124),
            index_blake3: b[128..160].try_into().unwrap(),
            records_blake3: b[160..192].try_into().unwrap(),
            source_id: b[192..208].try_into().unwrap(),
            total_units: u64_at(b, 208),
            footer_offset: u64_at(b, 216),
            live_units: u64_at(b, 224),
            layer_table_crc32c: u32_at(b, 232),
            expert_table_crc32c: u32_at(b, 236),
            align_record: u32_at(b, 240),
            header_crc32c: stored,
        };
        if h.align_tile as usize != ALIGN_TILE || h.align_tensor as usize != ALIGN_TENSOR || h.align_section as usize != ALIGN_SECTION {
            return Err(PruneError::invalid("alignment constants"));
        }
        if h.checksum_kind != CHECKSUM_KIND {
            return Err(PruneError::invalid("checksum kind"));
        }
        check_align_record(h.align_record)?;
        if h.flags & !(FLAG_HAS_RECORDS | FLAG_LOSSLESS) != 0 {
            return Err(PruneError::invalid(format!("unknown header flags {:#x}", h.flags)));
        }
        check_epsilon(h.criterion, h.epsilon)?;
        Ok(h)
    }

    pub fn has_records(&self) -> bool {
        self.flags & FLAG_HAS_RECORDS != 0
    }

    pub fn is_lossless(&self) -> bool {
        self.flags & FLAG_LOSSLESS != 0
    }

    pub fn pruned_units(&self) -> u64 {
        self.total_units.saturating_sub(self.live_units)
    }
}

fn check_align_record(a: u32) -> Result<()> {
    if !a.is_power_of_two() || (a as usize) < ALIGN_TILE || a as usize > ALIGN_SECTION {
        return Err(PruneError::invalid(format!("record alignment {a} is not a power of two between {ALIGN_TILE} and {ALIGN_SECTION}")));
    }
    Ok(())
}

fn check_epsilon(criterion: Criterion, epsilon: f32) -> Result<()> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(PruneError::invalid(format!("epsilon {epsilon} is not a finite non-negative number")));
    }
    if criterion == Criterion::ExactZero && epsilon != 0.0 {
        return Err(PruneError::invalid(format!("epsilon {epsilon} with the {} criterion", criterion.name())));
    }
    Ok(())
}

/// `PackFooter`: 64 bytes at `footer_offset` — magic, `file_bytes`, a copy of the header CRC, its
/// own CRC over `[0, 20)`, and a copy of `records_blake3`. Detects truncation with one read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackFooter {
    pub file_bytes: u64,
    pub header_crc32c: u32,
    pub records_blake3: [u8; 32],
}

impl PackFooter {
    pub fn encode(&self) -> [u8; FOOTER_BYTES] {
        let mut b = [0u8; FOOTER_BYTES];
        b[0..8].copy_from_slice(&MAGIC_END);
        put64(&mut b, 8, self.file_bytes);
        put32(&mut b, 16, self.header_crc32c);
        let crc = crc32c::crc32c(&b[..20]);
        put32(&mut b, 20, crc);
        b[24..56].copy_from_slice(&self.records_blake3);
        b
    }

    pub fn decode(b: &[u8]) -> Result<PackFooter> {
        if b.len() < FOOTER_BYTES {
            return Err(PruneError::Truncated("prune pack footer".into()));
        }
        if b[0..8] != MAGIC_END {
            return Err(PruneError::invalid("footer magic"));
        }
        if crc32c::crc32c(&b[..20]) != u32_at(b, 20) {
            return Err(PruneError::Checksum("footer_crc32c".into()));
        }
        if b[56..64].iter().any(|&x| x != 0) {
            return Err(PruneError::invalid("non-zero reserved footer bytes"));
        }
        Ok(PackFooter { file_bytes: u64_at(b, 8), header_crc32c: u32_at(b, 16), records_blake3: b[24..56].try_into().unwrap() })
    }
}

/// One layer of experts: 128 bytes.
///
/// | Offset | Size | Field |
/// |---:|---:|---|
/// | 0 | 4 | `layer_id` |
/// | 4 | 4 | `payload_kind` (`.splug` `TensorFormat` value, or `0x8000 + n`) |
/// | 8 | 4 | `n_experts` |
/// | 12 | 4 | `hidden` |
/// | 16 | 4 | `d_in` |
/// | 20 | 4 | `d_out` |
/// | 24 | 4 | `flags` (bit 0: gated) |
/// | 28 | 4 | `first_expert`: index of the layer's first entry in the expert table |
/// | 32 | 4 | `row_granule`: `up_proj` rows stored together (16 for `INT4G32_T16`, else 1) |
/// | 36 | 4 | `group_granule`: hidden units per `down_proj` scale group (1, 32 or 64) |
/// | 40 | 4 | `mask_stride` |
/// | 44 | 4 | `ait_stride` |
/// | 48 | 8 | `mask_offset` |
/// | 56 | 8 | `ait_offset` |
/// | 64 | 8 | `records_offset` (0 without records) |
/// | 72 | 8 | `records_bytes` |
/// | 80 | 8 | `dense_record_bytes`: size of one unpruned record |
/// | 88 | 8 | `live_units` over the layer |
/// | 96 | 4 | `mask_crc32c` over `n_experts × mask_stride` bytes |
/// | 100 | 4 | `ait_crc32c` over `n_experts × ait_stride` bytes |
/// | 104 | 8 | `aux`: the WHT64 sign mask for `W25Q2`, else 0 |
/// | 112 | 4 | `col_granule`: `down_proj` columns stored or dropped together (1, 32 or 64) |
/// | 116 | 12 | reserved, zero |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerEntry {
    pub layer_id: u32,
    pub kind: PayloadKind,
    pub n_experts: u32,
    pub geom: FfnGeom,
    pub first_expert: u32,
    pub mask_stride: u32,
    pub ait_stride: u32,
    pub mask_offset: u64,
    pub ait_offset: u64,
    pub records_offset: u64,
    pub records_bytes: u64,
    pub dense_record_bytes: u64,
    pub live_units: u64,
    pub mask_crc32c: u32,
    pub ait_crc32c: u32,
    pub aux: u64,
}

impl LayerEntry {
    pub fn encode(&self) -> [u8; LAYER_ENTRY_BYTES] {
        let mut b = [0u8; LAYER_ENTRY_BYTES];
        put32(&mut b, 0, self.layer_id);
        put32(&mut b, 4, self.kind as u32);
        put32(&mut b, 8, self.n_experts);
        put32(&mut b, 12, self.geom.hidden as u32);
        put32(&mut b, 16, self.geom.d_in as u32);
        put32(&mut b, 20, self.geom.d_out as u32);
        put32(&mut b, 24, if self.geom.gated { LAYER_GATED } else { 0 });
        put32(&mut b, 28, self.first_expert);
        put32(&mut b, 32, self.kind.row_granule() as u32);
        put32(&mut b, 36, self.kind.group_granule() as u32);
        put32(&mut b, 40, self.mask_stride);
        put32(&mut b, 44, self.ait_stride);
        put64(&mut b, 48, self.mask_offset);
        put64(&mut b, 56, self.ait_offset);
        put64(&mut b, 64, self.records_offset);
        put64(&mut b, 72, self.records_bytes);
        put64(&mut b, 80, self.dense_record_bytes);
        put64(&mut b, 88, self.live_units);
        put32(&mut b, 96, self.mask_crc32c);
        put32(&mut b, 100, self.ait_crc32c);
        put64(&mut b, 104, self.aux);
        put32(&mut b, 112, self.kind.col_granule() as u32);
        b
    }

    pub fn decode(b: &[u8]) -> Result<LayerEntry> {
        if b.len() < LAYER_ENTRY_BYTES {
            return Err(PruneError::Truncated("layer entry".into()));
        }
        let kind = PayloadKind::from_u32(u32_at(b, 4)).ok_or_else(|| PruneError::unsupported(format!("payload kind {:#x}", u32_at(b, 4))))?;
        let flags = u32_at(b, 24);
        if flags & !LAYER_GATED != 0 {
            return Err(PruneError::invalid(format!("unknown layer flags {flags:#x}")));
        }
        let geom = FfnGeom { hidden: u32_at(b, 12) as usize, d_in: u32_at(b, 16) as usize, d_out: u32_at(b, 20) as usize, gated: flags & LAYER_GATED != 0 };
        geom.validate(kind)?;
        if u32_at(b, 32) as usize != kind.row_granule() || u32_at(b, 36) as usize != kind.group_granule() || u32_at(b, 112) as usize != kind.col_granule() {
            return Err(PruneError::invalid(format!("granules of a {kind} layer")));
        }
        if b[116..128].iter().any(|&x| x != 0) {
            return Err(PruneError::invalid("non-zero reserved layer entry bytes"));
        }
        let e = LayerEntry {
            layer_id: u32_at(b, 0),
            kind,
            n_experts: u32_at(b, 8),
            geom,
            first_expert: u32_at(b, 28),
            mask_stride: u32_at(b, 40),
            ait_stride: u32_at(b, 44),
            mask_offset: u64_at(b, 48),
            ait_offset: u64_at(b, 56),
            records_offset: u64_at(b, 64),
            records_bytes: u64_at(b, 72),
            dense_record_bytes: u64_at(b, 80),
            live_units: u64_at(b, 88),
            mask_crc32c: u32_at(b, 96),
            ait_crc32c: u32_at(b, 100),
            aux: u64_at(b, 104),
        };
        if e.dense_record_bytes != RecordLayout::dense(kind, geom)?.bytes as u64 {
            return Err(PruneError::invalid(format!("dense record size of a {kind} layer")));
        }
        Ok(e)
    }

    pub fn blocks(&self) -> usize {
        self.geom.hidden.div_ceil(BLOCK)
    }

    pub fn total_units(&self) -> u64 {
        self.n_experts as u64 * self.geom.hidden as u64
    }

    pub fn pruned_units(&self) -> u64 {
        self.total_units().saturating_sub(self.live_units)
    }
}

/// One expert: 32 bytes.
///
/// | Offset | Size | Field |
/// |---:|---:|---|
/// | 0 | 8 | `record_offset`, relative to the layer's `records_offset` |
/// | 8 | 4 | `record_bytes` (0 without records, and for an empty expert) |
/// | 12 | 4 | `n_live`: stored `up_proj` rows |
/// | 16 | 4 | `n_groups`: stored `down_proj` scale groups |
/// | 20 | 4 | `flags` (bit 0 dense, bit 1 empty, bit 2 aligned) |
/// | 24 | 4 | `record_crc32c` of the stored record |
/// | 28 | 4 | `source_crc32c` of the dense record the mask was computed from, 0 if unknown |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExpertEntry {
    pub record_offset: u64,
    pub record_bytes: u32,
    pub n_live: u32,
    pub n_groups: u32,
    pub flags: u32,
    pub record_crc32c: u32,
    pub source_crc32c: u32,
}

impl ExpertEntry {
    pub fn encode(&self) -> [u8; EXPERT_ENTRY_BYTES] {
        let mut b = [0u8; EXPERT_ENTRY_BYTES];
        put64(&mut b, 0, self.record_offset);
        put32(&mut b, 8, self.record_bytes);
        put32(&mut b, 12, self.n_live);
        put32(&mut b, 16, self.n_groups);
        put32(&mut b, 20, self.flags);
        put32(&mut b, 24, self.record_crc32c);
        put32(&mut b, 28, self.source_crc32c);
        b
    }

    pub fn decode(b: &[u8]) -> Result<ExpertEntry> {
        if b.len() < EXPERT_ENTRY_BYTES {
            return Err(PruneError::Truncated("expert entry".into()));
        }
        Ok(ExpertEntry {
            record_offset: u64_at(b, 0),
            record_bytes: u32_at(b, 8),
            n_live: u32_at(b, 12),
            n_groups: u32_at(b, 16),
            flags: u32_at(b, 20),
            record_crc32c: u32_at(b, 24),
            source_crc32c: u32_at(b, 28),
        })
    }

    pub fn is_dense(&self) -> bool {
        self.flags & EXPERT_DENSE != 0
    }

    pub fn is_empty(&self) -> bool {
        self.flags & EXPERT_EMPTY != 0
    }

    /// True if a kernel can run this expert without its mask and index table.
    pub fn is_aligned(&self) -> bool {
        self.flags & EXPERT_ALIGNED != 0
    }
}

/// The flags the counts of an expert imply.
pub fn expert_flags(kind: PayloadKind, hidden: usize, n_live: usize, n_groups: usize) -> u32 {
    (if n_live == hidden { EXPERT_DENSE } else { 0 })
        | (if n_live == 0 { EXPERT_EMPTY } else { 0 })
        | (if n_live == kind.group_granule() * n_groups { EXPERT_ALIGNED } else { 0 })
}

/// A layer as the writer is told about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerSpec {
    pub layer_id: u32,
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    pub n_experts: u32,
    /// The WHT64 sign mask for `W25Q2`, else 0.
    pub aux: u64,
}

/// What a pack is written with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackOptions {
    pub criterion: Criterion,
    pub epsilon: f32,
    /// Sets [`FLAG_LOSSLESS`]. The caller asserts it checked every mask against its record
    /// (`repack::check_lossless`); `pipeline::repack` does.
    pub lossless: bool,
    /// Store the compacted records, not only the masks and index tables.
    pub store_records: bool,
    pub source_id: [u8; 16],
    pub align_record: u32,
}

impl Default for PackOptions {
    fn default() -> PackOptions {
        PackOptions { criterion: Criterion::ExactZero, epsilon: 0.0, lossless: false, store_records: true, source_id: [0; 16], align_record: ALIGN_TILE as u32 }
    }
}

/// Where the index region of a pack lies. A pure function of the layer list, so that a reader
/// can recompute it and refuse anything else.
#[derive(Debug, Clone, PartialEq, Eq)]
struct IndexLayout {
    expert_table_offset: u64,
    planes_offset: u64,
    /// `(mask_offset, ait_offset, first_expert)` per layer.
    layers: Vec<(u64, u64, u32)>,
    index_end: u64,
    expert_count: u32,
}

fn index_layout(layers: &[(usize, u32)]) -> Result<IndexLayout> {
    let too_big = || PruneError::unsupported("more than 2^32 experts in one pack");
    // Where a plane of `n` rows of `stride` bytes ends, rounded up to a page. The layer list of
    // a blob is not trusted: its sizes must not wrap.
    let plane_end = |start: u64, n: u32, stride: usize| -> Result<u64> {
        let end = (n as u64).checked_mul(stride as u64).and_then(|bytes| start.checked_add(bytes)).filter(|&end| end < 1 << 62);
        end.map(|end| up64(end, TENSOR)).ok_or_else(|| PruneError::invalid("the index region does not fit a 62-bit offset"))
    };
    let mut expert_count = 0u32;
    let mut firsts = Vec::with_capacity(layers.len());
    for &(_, n) in layers {
        firsts.push(expert_count);
        expert_count = expert_count.checked_add(n).ok_or_else(too_big)?;
    }
    let expert_table_offset = up64(TENSOR + layers.len() as u64 * LAYER_ENTRY_BYTES as u64, TENSOR);
    let planes_offset = up64(expert_table_offset + expert_count as u64 * EXPERT_ENTRY_BYTES as u64, TENSOR);
    let mut off = planes_offset;
    let mut out = Vec::with_capacity(layers.len());
    for (&(hidden, n), first) in layers.iter().zip(firsts) {
        let mask_offset = off;
        let ait_offset = plane_end(mask_offset, n, mask_stride(hidden))?;
        off = plane_end(ait_offset, n, ait_stride(hidden))?;
        out.push((mask_offset, ait_offset, first));
    }
    Ok(IndexLayout { expert_table_offset, planes_offset, layers: out, index_end: off, expert_count })
}

/// Something a pack can be written to.
pub trait Sink: Write + Seek {
    /// Makes everything written so far durable.
    fn sync(&mut self) -> std::io::Result<()>;
}

impl Sink for std::fs::File {
    fn sync(&mut self) -> std::io::Result<()> {
        self.sync_all()
    }
}

impl Sink for std::io::Cursor<Vec<u8>> {
    fn sync(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Writes a prune pack. Experts are pushed in layer order, then expert order; records go to the
/// sink as they arrive, the index region and the footer follow, the header is written last.
pub struct PackWriter<W: Sink> {
    out: W,
    opts: PackOptions,
    layers: Vec<LayerEntry>,
    experts: Vec<ExpertEntry>,
    masks: Vec<Vec<u8>>,
    aits: Vec<Vec<u8>>,
    index: IndexLayout,
    /// `(layer, expert in layer)` of the next push.
    next: (usize, u32),
    /// End of the last record written.
    pos: u64,
    records_offset: u64,
    hasher: blake3::Hasher,
    hashed_to: u64,
}

fn io_err(e: std::io::Error) -> PruneError {
    PruneError::Io(format!("writing the prune pack: {e}"))
}

impl<W: Sink> PackWriter<W> {
    pub fn new(out: W, specs: &[LayerSpec], opts: PackOptions) -> Result<PackWriter<W>> {
        check_align_record(opts.align_record)?;
        check_epsilon(opts.criterion, opts.epsilon)?;
        if specs.is_empty() {
            return Err(PruneError::invalid("a prune pack needs at least one layer"));
        }
        for s in specs {
            s.geom.validate(s.kind)?;
            if s.n_experts == 0 {
                return Err(PruneError::invalid(format!("layer {} has no experts", s.layer_id)));
            }
        }
        unique_layer_ids(specs.iter().map(|s| s.layer_id))?;
        let index = index_layout(&specs.iter().map(|s| (s.geom.hidden, s.n_experts)).collect::<Vec<_>>())?;
        let mut layers = Vec::with_capacity(specs.len());
        let (mut masks, mut aits) = (Vec::new(), Vec::new());
        for (s, &(mask_offset, ait_offset, first_expert)) in specs.iter().zip(&index.layers) {
            let (ms, as_) = (mask_stride(s.geom.hidden), ait_stride(s.geom.hidden));
            masks.push(vec![0u8; s.n_experts as usize * ms]);
            aits.push(vec![0u8; s.n_experts as usize * as_]);
            layers.push(LayerEntry {
                layer_id: s.layer_id,
                kind: s.kind,
                n_experts: s.n_experts,
                geom: s.geom,
                first_expert,
                mask_stride: ms as u32,
                ait_stride: as_ as u32,
                mask_offset,
                ait_offset,
                records_offset: 0,
                records_bytes: 0,
                dense_record_bytes: RecordLayout::dense(s.kind, s.geom)?.bytes as u64,
                live_units: 0,
                mask_crc32c: 0,
                ait_crc32c: 0,
                aux: s.aux,
            });
        }
        let records_offset = up64(index.index_end, SECTION);
        Ok(PackWriter {
            out,
            opts,
            layers,
            experts: Vec::with_capacity(index.expert_count as usize),
            masks,
            aits,
            pos: index.index_end,
            index,
            next: (0, 0),
            records_offset,
            hasher: blake3::Hasher::new(),
            hashed_to: records_offset,
        })
    }

    /// Sets or clears [`FLAG_LOSSLESS`]: a repacker knows only after the last expert whether every
    /// mask passed its check.
    pub fn set_lossless(&mut self, lossless: bool) {
        self.opts.lossless = lossless;
    }

    /// The layer and the expert index the next [`push`](Self::push) describes, if any is left.
    pub fn next_expert(&self) -> Option<(u32, u32)> {
        self.layers.get(self.next.0).map(|l| (l.layer_id, self.next.1))
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        self.out.seek(SeekFrom::Start(offset)).map_err(io_err)?;
        self.out.write_all(data).map_err(io_err)
    }

    /// Hashes the zero gap up to `offset`, then `data`, and writes `data` there.
    fn write_record(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        const ZEROS: [u8; 4096] = [0; 4096];
        let mut gap = offset - self.hashed_to;
        while gap > 0 {
            let n = gap.min(ZEROS.len() as u64) as usize;
            self.hasher.update(&ZEROS[..n]);
            gap -= n as u64;
        }
        self.hasher.update_rayon(data);
        self.hashed_to = offset + data.len() as u64;
        if data.is_empty() {
            return Ok(());
        }
        self.write_at(offset, data)
    }

    /// Adds the next expert: its plan, its compacted record if the pack stores records, and the
    /// CRC32C of the dense record the mask was computed from (0 if unknown).
    pub fn push(&mut self, plan: &PrunePlan, record: Option<&[u8]>, source_crc32c: u32) -> Result<()> {
        let (li, e) = self.next;
        let Some(layer) = self.layers.get(li).copied() else {
            return Err(PruneError::invalid("every expert of the pack is already written"));
        };
        if plan.kind() != layer.kind || plan.geom() != layer.geom {
            return Err(PruneError::invalid(format!(
                "a {} plan for expert {e} of layer {}, which holds {} experts of another shape",
                plan.kind(),
                layer.layer_id,
                layer.kind
            )));
        }
        let (ms, as_) = (layer.mask_stride as usize, layer.ait_stride as usize);
        let row = &mut self.masks[li][e as usize * ms..(e as usize + 1) * ms];
        for (i, w) in plan.mask().words().iter().enumerate() {
            put64(row, 8 * i, *w);
        }
        let row = &mut self.aits[li][e as usize * as_..(e as usize + 1) * as_];
        for (i, a) in plan.ait().iter().enumerate() {
            put32(row, 8 * i, a.row_base);
            put32(row, 8 * i + 4, a.group_base);
        }
        let mut entry = ExpertEntry {
            n_live: plan.n_live() as u32,
            n_groups: plan.n_groups() as u32,
            flags: expert_flags(layer.kind, layer.geom.hidden, plan.n_live(), plan.n_groups()),
            source_crc32c,
            ..ExpertEntry::default()
        };
        match (self.opts.store_records, record) {
            (true, Some(rec)) => {
                let want = plan.compact_layout()?.bytes;
                if rec.len() != want {
                    return Err(PruneError::invalid(format!("expert {e} of layer {}: a record of {} bytes, the plan needs {want}", layer.layer_id, rec.len())));
                }
                entry.record_bytes = u32::try_from(rec.len()).map_err(|_| PruneError::unsupported("an expert record of 4 GiB or more"))?;
                if e == 0 {
                    self.pos = up64(self.pos, SECTION);
                    self.layers[li].records_offset = self.pos;
                }
                let offset = up64(self.pos, self.opts.align_record as u64);
                entry.record_offset = offset - self.layers[li].records_offset;
                entry.record_crc32c = crc32c::crc32c(rec);
                self.write_record(offset, rec)?;
                self.pos = offset + rec.len() as u64;
                self.layers[li].records_bytes = self.pos - self.layers[li].records_offset;
            }
            (true, None) => return Err(PruneError::invalid("this pack stores records: a record is needed for every expert")),
            (false, Some(_)) => return Err(PruneError::invalid("this pack stores masks only")),
            (false, None) => {}
        }
        self.layers[li].live_units += plan.n_live() as u64;
        self.experts.push(entry);
        self.next = if e + 1 == layer.n_experts { (li + 1, 0) } else { (li, e + 1) };
        Ok(())
    }

    /// Writes the index region, the footer and, last, the header.
    pub fn finish(mut self) -> Result<(W, PackHeader)> {
        if let Some(l) = self.layers.get(self.next.0) {
            return Err(PruneError::invalid(format!("layer {} has {} experts, only {} were written", l.layer_id, l.n_experts, self.next.1)));
        }
        let has = self.opts.store_records;
        let (records_offset, records_end) = if has { (self.records_offset, self.pos.max(self.records_offset)) } else { (0, 0) };
        if has {
            // The hash covers the whole region, trailing alignment gap of an empty layer included.
            self.write_record(records_end, &[])?;
        }
        let footer_offset = up64(if has { records_end } else { self.index.index_end }, TENSOR);
        let file_bytes = footer_offset + TENSOR;

        let mut index = vec![0u8; (self.index.index_end - TENSOR) as usize];
        let at = |off: u64| (off - TENSOR) as usize;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.mask_crc32c = crc32c::crc32c(&self.masks[i]);
            layer.ait_crc32c = crc32c::crc32c(&self.aits[i]);
            index[i * LAYER_ENTRY_BYTES..(i + 1) * LAYER_ENTRY_BYTES].copy_from_slice(&layer.encode());
            index[at(layer.mask_offset)..at(layer.mask_offset) + self.masks[i].len()].copy_from_slice(&self.masks[i]);
            index[at(layer.ait_offset)..at(layer.ait_offset) + self.aits[i].len()].copy_from_slice(&self.aits[i]);
        }
        let et = at(self.index.expert_table_offset);
        for (i, e) in self.experts.iter().enumerate() {
            index[et + i * EXPERT_ENTRY_BYTES..et + (i + 1) * EXPERT_ENTRY_BYTES].copy_from_slice(&e.encode());
        }
        let records_blake3 = if has { *self.hasher.finalize().as_bytes() } else { blake3_of(&[]) };
        let header = PackHeader {
            version_major: VERSION_MAJOR,
            version_minor: VERSION_MINOR,
            file_bytes,
            flags: (if has { FLAG_HAS_RECORDS } else { 0 }) | (if self.opts.lossless { FLAG_LOSSLESS } else { 0 }),
            criterion: self.opts.criterion,
            epsilon: self.opts.epsilon,
            layer_table_offset: TENSOR,
            layer_count: self.layers.len() as u32,
            expert_table_offset: self.index.expert_table_offset,
            expert_count: self.index.expert_count,
            planes_offset: self.index.planes_offset,
            index_end: self.index.index_end,
            records_offset,
            records_end,
            align_tile: ALIGN_TILE as u32,
            align_tensor: ALIGN_TENSOR as u32,
            align_section: ALIGN_SECTION as u32,
            checksum_kind: CHECKSUM_KIND,
            index_blake3: blake3_of(&index),
            records_blake3,
            source_id: self.opts.source_id,
            total_units: self.layers.iter().map(|l| l.total_units()).sum(),
            footer_offset,
            live_units: self.layers.iter().map(|l| l.live_units).sum(),
            layer_table_crc32c: crc32c::crc32c(&index[..self.layers.len() * LAYER_ENTRY_BYTES]),
            expert_table_crc32c: crc32c::crc32c(&index[et..et + self.experts.len() * EXPERT_ENTRY_BYTES]),
            align_record: self.opts.align_record,
            header_crc32c: 0,
        };
        let encoded = header.encode();
        let header = PackHeader { header_crc32c: u32_at(&encoded, 252), ..header };

        self.write_at(TENSOR, &index)?;
        let mut page = vec![0u8; ALIGN_TENSOR];
        page[..FOOTER_BYTES].copy_from_slice(&PackFooter { file_bytes, header_crc32c: header.header_crc32c, records_blake3 }.encode());
        self.write_at(footer_offset, &page)?;
        self.out.sync().map_err(io_err)?;
        // The header goes last: a crash before this point leaves no blob with a valid header.
        let mut page = vec![0u8; ALIGN_TENSOR];
        page[..HEADER_BYTES].copy_from_slice(&encoded);
        self.write_at(0, &page)?;
        self.out.sync().map_err(io_err)?;
        Ok((self.out, header))
    }
}

/// A file being written under a temporary name next to its destination. [`commit`](Self::commit)
/// renames it into place; dropping it without committing removes it. With [`PackWriter`], which
/// writes the header last and syncs before and after it, a pack exists under its final name only
/// once it is complete and durable.
#[derive(Debug)]
pub struct PackFile {
    file: Option<std::fs::File>,
    tmp: PathBuf,
    dst: PathBuf,
}

/// Checks that a finished pack may take the place of what is at `dst`: of nothing, of an empty file or
/// of an earlier pack. Whatever else has that name keeps it. `model.sppr` is one slip away from the
/// `model.splug` it is made from, and nothing is left of a file that another is renamed over.
fn check_place(dst: &Path) -> Result<()> {
    let io = |e| PruneError::io(dst.display(), e);
    match std::fs::metadata(dst) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(io(e)),
        // Not opened to see what it is: a pipe would wait for its writer.
        Ok(there) if !there.is_file() => return Err(PruneError::invalid(format!("{} is not a regular file", dst.display()))),
        Ok(_) => {}
    }
    let mut head = Vec::new();
    std::fs::File::open(dst).and_then(|f| f.take(MAGIC.len() as u64).read_to_end(&mut head)).map_err(io)?;
    if head.is_empty() || head == MAGIC {
        return Ok(());
    }
    Err(PruneError::invalid(format!("{} exists and is not a prune pack: give the pack another name, or remove that file first", dst.display())))
}

impl PackFile {
    /// Starts a pack that [`commit`](Self::commit) will call `dst`. An earlier pack of that name, or an
    /// empty file, will make way for it. Any other file is refused here, before there is work to lose.
    pub fn begin(dst: &Path) -> Result<PackFile> {
        let name = dst.file_name().ok_or_else(|| PruneError::invalid(format!("{} is not a file path", dst.display())))?;
        check_place(dst)?;
        // Only a file that was not there before is this pack's to write and to remove. What has the
        // name can be a link to anywhere, or another pack that this process writes for the same place.
        let mut tries = 0u32;
        loop {
            let mut tmp = name.to_os_string();
            tmp.push(format!(".tmp.{}", std::process::id()));
            if tries > 0 {
                tmp.push(format!(".{tries}"));
            }
            let tmp = dst.with_file_name(tmp);
            match std::fs::File::create_new(&tmp) {
                Ok(file) => return Ok(PackFile { file: Some(file), tmp, dst: dst.to_path_buf() }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && tries < 1000 => tries += 1,
                Err(e) => return Err(PruneError::io(tmp.display(), e)),
            }
        }
    }

    fn file(&mut self) -> &mut std::fs::File {
        self.file.as_mut().expect("the file is open until commit")
    }

    /// Syncs the pack and gives it its name. A file that [`begin`](Self::begin) would have refused may
    /// have taken that name since; it keeps it, and the pack is removed.
    pub fn commit(mut self) -> Result<()> {
        let file = self.file.take().expect("the file is open until commit");
        let io = |e| PruneError::io(self.dst.display(), e);
        let placed = file.sync_all().map_err(io).and_then(|()| check_place(&self.dst)).and_then(|()| std::fs::rename(&self.tmp, &self.dst).map_err(io));
        if let Err(e) = placed {
            let _ = std::fs::remove_file(&self.tmp);
            return Err(e);
        }
        if let Some(dir) = self.dst.parent().filter(|d| !d.as_os_str().is_empty()) {
            // Makes the rename durable; a directory that cannot be opened is not an error.
            if let Ok(d) = std::fs::File::open(dir) {
                let _ = d.sync_all();
            }
        }
        Ok(())
    }
}

impl Write for PackFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.file().write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file().flush()
    }
}

impl Seek for PackFile {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.file().seek(pos)
    }
}

impl Sink for PackFile {
    fn sync(&mut self) -> std::io::Result<()> {
        self.file().sync_all()
    }
}

impl Drop for PackFile {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// A pack is addressed by `(layer_id, expert)`: no two of its layers share an id.
fn unique_layer_ids(ids: impl Iterator<Item = u32>) -> Result<()> {
    let mut ids: Vec<u32> = ids.collect();
    ids.sort_unstable();
    match ids.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(PruneError::invalid(format!("two layers with the id {}", w[0]))),
        None => Ok(()),
    }
}

fn slice<'a>(bytes: &'a [u8], offset: u64, len: u64, what: &str) -> Result<&'a [u8]> {
    let end = offset.checked_add(len).filter(|&e| e <= bytes.len() as u64);
    match end {
        Some(end) => Ok(&bytes[offset as usize..end as usize]),
        None => Err(PruneError::Truncated(format!("{what} at {offset}+{len} in a blob of {} bytes", bytes.len()))),
    }
}

fn all_zero(b: &[u8]) -> bool {
    b.iter().all(|&x| x == 0)
}

fn need_zero(bytes: &[u8], from: u64, to: u64, what: &str) -> Result<()> {
    if from < to && !all_zero(slice(bytes, from, to - from, what)?) {
        return Err(PruneError::invalid(format!("non-zero padding: {what}")));
    }
    Ok(())
}

/// A parsed prune pack over borrowed bytes — a file mapping, a `.splug` section or a buffer.
/// Parsing reads the header, the footer and the layer table; planes and records stay where they
/// are and are handed out as sub-slices.
#[derive(Debug, Clone)]
pub struct PackView<'a> {
    bytes: &'a [u8],
    header: PackHeader,
    layers: Vec<LayerEntry>,
}

impl<'a> PackView<'a> {
    /// Checks the header, the footer, the table checksums and that the index region is laid out
    /// exactly as its layer list implies. Does not hash the planes or the records: see
    /// [`verify_index`](Self::verify_index) and [`verify_records`](Self::verify_records).
    pub fn parse(bytes: &'a [u8]) -> Result<PackView<'a>> {
        let header = PackHeader::decode(bytes)?;
        if header.file_bytes != bytes.len() as u64 {
            return Err(PruneError::Truncated(format!("the header says {} bytes, the blob has {}", header.file_bytes, bytes.len())));
        }
        let footer = PackFooter::decode(slice(bytes, header.footer_offset, FOOTER_BYTES as u64, "footer")?)?;
        if footer.file_bytes != header.file_bytes || footer.header_crc32c != header.header_crc32c || footer.records_blake3 != header.records_blake3 {
            return Err(PruneError::invalid("footer and header disagree"));
        }
        if header.layer_count == 0 || header.layer_table_offset != TENSOR {
            return Err(PruneError::invalid("layer table placement"));
        }
        let table = slice(bytes, TENSOR, header.layer_count as u64 * LAYER_ENTRY_BYTES as u64, "layer table")?;
        if crc32c::crc32c(table) != header.layer_table_crc32c {
            return Err(PruneError::Checksum("layer_table_crc32c".into()));
        }
        let layers = table.chunks_exact(LAYER_ENTRY_BYTES).map(LayerEntry::decode).collect::<Result<Vec<_>>>()?;
        if layers.iter().any(|l| l.n_experts == 0) {
            return Err(PruneError::invalid("a layer without experts"));
        }
        unique_layer_ids(layers.iter().map(|l| l.layer_id))?;
        let want = index_layout(&layers.iter().map(|l| (l.geom.hidden, l.n_experts)).collect::<Vec<_>>())?;
        let placed = layers.iter().zip(&want.layers).all(|(l, &(m, a, f))| {
            (l.mask_offset, l.ait_offset, l.first_expert) == (m, a, f)
                && l.mask_stride as usize == mask_stride(l.geom.hidden)
                && l.ait_stride as usize == ait_stride(l.geom.hidden)
        });
        if !placed
            || header.expert_table_offset != want.expert_table_offset
            || header.expert_count != want.expert_count
            || header.planes_offset != want.planes_offset
            || header.index_end != want.index_end
        {
            return Err(PruneError::invalid("the index region is not laid out as its layer list implies"));
        }
        if header.index_end > header.file_bytes || header.records_end > header.file_bytes {
            return Err(PruneError::Truncated(format!("a region of the pack ends beyond its {} bytes", header.file_bytes)));
        }
        let (records_offset, records_end) = (header.records_offset, header.records_end);
        let tail = if header.has_records() {
            if records_offset != up64(header.index_end, SECTION) || records_end < records_offset {
                return Err(PruneError::invalid("records region placement"));
            }
            records_end
        } else {
            if records_offset != 0 || records_end != 0 {
                return Err(PruneError::invalid("a records region in a pack without records"));
            }
            header.index_end
        };
        if header.footer_offset != up64(tail, TENSOR) || header.file_bytes != header.footer_offset + TENSOR {
            return Err(PruneError::invalid("footer placement"));
        }
        let experts = slice(bytes, header.expert_table_offset, header.expert_count as u64 * EXPERT_ENTRY_BYTES as u64, "expert table")?;
        if crc32c::crc32c(experts) != header.expert_table_crc32c {
            return Err(PruneError::Checksum("expert_table_crc32c".into()));
        }
        if layers.iter().any(|l| l.live_units > l.total_units()) {
            return Err(PruneError::invalid("a layer with more live units than units"));
        }
        // Each layer holds at most 2^56 units; the sums are checked all the same.
        let sum = |f: &dyn Fn(&LayerEntry) -> u64| layers.iter().try_fold(0u64, |acc, l| acc.checked_add(f(l)));
        if sum(&|l| l.total_units()) != Some(header.total_units) || sum(&|l| l.live_units) != Some(header.live_units) {
            return Err(PruneError::invalid("unit totals of the header and of the layer table disagree"));
        }
        Ok(PackView { bytes, header, layers })
    }

    pub fn header(&self) -> &PackHeader {
        &self.header
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn layer_entries(&self) -> &[LayerEntry] {
        &self.layers
    }

    pub fn layers(&self) -> impl Iterator<Item = LayerView<'a>> + '_ {
        self.layers.iter().map(|l| LayerView {
            bytes: self.bytes,
            entry: *l,
            expert_table_offset: self.header.expert_table_offset,
            has_records: self.header.has_records(),
        })
    }

    /// The `i`-th layer of the pack.
    pub fn layer(&self, i: usize) -> Result<LayerView<'a>> {
        self.layers().nth(i).ok_or_else(|| PruneError::invalid(format!("layer index {i} of {}", self.layers.len())))
    }

    /// The layer with this `layer_id`.
    pub fn find_layer(&self, layer_id: u32) -> Option<LayerView<'a>> {
        self.layers().find(|l| l.entry.layer_id == layer_id)
    }

    /// Bytes of the compacted records, alignment gaps between records excluded.
    pub fn stored_record_bytes(&self) -> Result<u64> {
        let mut total = 0u64;
        for l in self.layers() {
            for e in 0..l.entry.n_experts {
                total += l.entry_of(e)?.record_bytes as u64;
            }
        }
        Ok(total)
    }

    /// Verifies the index region: its BLAKE3, the plane checksums, zero padding, and for every
    /// expert that the index table is the prefix sum of its mask, that its entry matches its
    /// mask, and that its record lies where the canonical layout puts it.
    pub fn verify_index(&self) -> Result<()> {
        let (b, h) = (self.bytes, &self.header);
        if blake3_of(slice(b, TENSOR, h.index_end - TENSOR, "index region")?) != h.index_blake3 {
            return Err(PruneError::Checksum("index_blake3".into()));
        }
        need_zero(b, HEADER_BYTES as u64, TENSOR, "after the header")?;
        need_zero(b, TENSOR + self.layers.len() as u64 * LAYER_ENTRY_BYTES as u64, h.expert_table_offset, "after the layer table")?;
        need_zero(b, h.expert_table_offset + h.expert_count as u64 * EXPERT_ENTRY_BYTES as u64, h.planes_offset, "after the expert table")?;
        need_zero(b, h.footer_offset + FOOTER_BYTES as u64, h.file_bytes, "after the footer")?;
        let mut pos = h.index_end;
        for layer in self.layers() {
            let l = layer.entry;
            let masks = slice(b, l.mask_offset, l.n_experts as u64 * l.mask_stride as u64, "mask plane")?;
            let aits = slice(b, l.ait_offset, l.n_experts as u64 * l.ait_stride as u64, "index-table plane")?;
            if crc32c::crc32c(masks) != l.mask_crc32c {
                return Err(PruneError::Checksum(format!("mask plane of layer {}", l.layer_id)));
            }
            if crc32c::crc32c(aits) != l.ait_crc32c {
                return Err(PruneError::Checksum(format!("index-table plane of layer {}", l.layer_id)));
            }
            need_zero(b, l.mask_offset + masks.len() as u64, l.ait_offset, "after a mask plane")?;
            need_zero(b, l.ait_offset + aits.len() as u64, up64(l.ait_offset + aits.len() as u64, TENSOR), "after an index-table plane")?;
            if h.has_records() {
                pos = up64(pos, SECTION);
                if l.records_offset != pos {
                    return Err(PruneError::invalid(format!("records of layer {} are not where the layout puts them", l.layer_id)));
                }
            } else if l.records_offset != 0 || l.records_bytes != 0 {
                return Err(PruneError::invalid("layer records in a pack without records"));
            }
            let (blocks, mut live) = (l.blocks(), 0u64);
            for e in 0..l.n_experts {
                let x = layer.expert(e)?;
                let bad = |what: &str| PruneError::invalid(format!("expert {e} of layer {}: {what}", l.layer_id));
                if !all_zero(&x.mask_row[blocks * 8..]) || !all_zero(&x.ait_row[(blocks + 1) * 8..]) {
                    return Err(bad("non-zero padding in a mask or index-table row"));
                }
                let plan = x.plan()?;
                if x.ait() != plan.ait() {
                    return Err(bad("the index table is not the prefix sum of the mask"));
                }
                let en = x.entry;
                if (en.n_live as usize, en.n_groups as usize) != (plan.n_live(), plan.n_groups())
                    || en.flags != expert_flags(l.kind, l.geom.hidden, plan.n_live(), plan.n_groups())
                {
                    return Err(bad("the entry disagrees with the mask"));
                }
                live += en.n_live as u64;
                if h.has_records() {
                    let offset = up64(pos, h.align_record as u64);
                    if en.record_bytes as usize != plan.compact_layout()?.bytes || l.records_offset.checked_add(en.record_offset) != Some(offset) {
                        return Err(bad("the record is not where the layout puts it, or not the size its mask implies"));
                    }
                    pos = offset + en.record_bytes as u64;
                } else if en.record_bytes != 0 || en.record_offset != 0 || en.record_crc32c != 0 {
                    return Err(bad("a record in a pack without records"));
                }
            }
            if live != l.live_units {
                return Err(PruneError::invalid(format!("live units of layer {}", l.layer_id)));
            }
            if h.has_records() && l.records_bytes != pos - l.records_offset {
                return Err(PruneError::invalid(format!("records size of layer {}", l.layer_id)));
            }
        }
        if h.has_records() && pos.max(h.records_offset) != h.records_end {
            return Err(PruneError::invalid("records_end"));
        }
        Ok(())
    }

    /// Verifies the records region: its BLAKE3, every record's CRC32C and the zero gaps. Call
    /// after [`verify_index`](Self::verify_index), which establishes where the records are.
    pub fn verify_records(&self) -> Result<()> {
        let (b, h) = (self.bytes, &self.header);
        if !h.has_records() {
            return if h.records_blake3 == blake3_of(&[]) { Ok(()) } else { Err(PruneError::Checksum("records_blake3".into())) };
        }
        let records = slice(b, h.records_offset, h.records_end - h.records_offset, "records region")?;
        if blake3::Hasher::new().update_rayon(records).finalize().as_bytes()[..] != h.records_blake3 {
            return Err(PruneError::Checksum("records_blake3".into()));
        }
        need_zero(b, h.index_end, h.records_offset, "before the records")?;
        need_zero(b, h.records_end, h.footer_offset, "after the records")?;
        let mut pos = h.records_offset;
        for layer in self.layers() {
            for e in 0..layer.entry.n_experts {
                let x = layer.expert(e)?;
                let start = layer.entry.records_offset + x.entry.record_offset;
                need_zero(b, pos, start, "between records")?;
                let rec = x.record.ok_or_else(|| PruneError::invalid("a pack with records without a record"))?;
                if crc32c::crc32c(rec) != x.entry.record_crc32c {
                    return Err(PruneError::Checksum(format!("record of expert {e} of layer {}", layer.entry.layer_id)));
                }
                pos = start + rec.len() as u64;
            }
        }
        need_zero(b, pos, h.records_end, "after the last record")
    }

    /// Both verifications.
    pub fn verify(&self) -> Result<()> {
        self.verify_index()?;
        self.verify_records()
    }
}

/// One layer of a pack.
#[derive(Debug, Clone, Copy)]
pub struct LayerView<'a> {
    bytes: &'a [u8],
    entry: LayerEntry,
    expert_table_offset: u64,
    has_records: bool,
}

impl<'a> LayerView<'a> {
    pub fn entry(&self) -> &LayerEntry {
        &self.entry
    }

    fn entry_of(&self, e: u32) -> Result<ExpertEntry> {
        if e >= self.entry.n_experts {
            return Err(PruneError::invalid(format!("expert {e} of {} in layer {}", self.entry.n_experts, self.entry.layer_id)));
        }
        let at = self.expert_table_offset + (self.entry.first_expert as u64 + e as u64) * EXPERT_ENTRY_BYTES as u64;
        ExpertEntry::decode(slice(self.bytes, at, EXPERT_ENTRY_BYTES as u64, "expert entry")?)
    }

    /// Expert `e` of the layer: three slices into the blob and its 32-byte entry.
    pub fn expert(&self, e: u32) -> Result<ExpertView<'a>> {
        let (l, entry) = (&self.entry, self.entry_of(e)?);
        let mask_row = slice(self.bytes, l.mask_offset + e as u64 * l.mask_stride as u64, l.mask_stride as u64, "mask row")?;
        let ait_row = slice(self.bytes, l.ait_offset + e as u64 * l.ait_stride as u64, l.ait_stride as u64, "index-table row")?;
        let record = if self.has_records {
            let at = l.records_offset.checked_add(entry.record_offset).ok_or_else(|| PruneError::invalid("record offset overflow"))?;
            Some(slice(self.bytes, at, entry.record_bytes as u64, "expert record")?)
        } else {
            None
        };
        Ok(ExpertView { kind: l.kind, geom: l.geom, index: e, entry, mask_row, ait_row, record })
    }

    pub fn experts(&self) -> impl Iterator<Item = Result<ExpertView<'a>>> + '_ {
        (0..self.entry.n_experts).map(|e| self.expert(e))
    }
}

/// One expert of a pack.
#[derive(Debug, Clone, Copy)]
pub struct ExpertView<'a> {
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    /// Index of the expert in its layer.
    pub index: u32,
    pub entry: ExpertEntry,
    mask_row: &'a [u8],
    ait_row: &'a [u8],
    record: Option<&'a [u8]>,
}

impl<'a> ExpertView<'a> {
    fn blocks(&self) -> usize {
        self.geom.hidden.div_ceil(BLOCK)
    }

    /// The mask as stored: one little-endian `u64` per 64 hidden units, bit `i` of word `b` set
    /// when unit `64·b + i` is live.
    pub fn mask_bytes(&self) -> &'a [u8] {
        &self.mask_row[..self.blocks() * 8]
    }

    /// The index table as stored: `blocks + 1` entries of `{u32 row_base, u32 group_base}`.
    pub fn ait_bytes(&self) -> &'a [u8] {
        &self.ait_row[..(self.blocks() + 1) * 8]
    }

    #[inline]
    pub fn mask_word(&self, block: usize) -> u64 {
        u64_at(self.mask_row, block * 8)
    }

    #[inline]
    pub fn ait_entry(&self, block: usize) -> AitEntry {
        AitEntry { row_base: u32_at(self.ait_row, block * 8), group_base: u32_at(self.ait_row, block * 8 + 4) }
    }

    pub fn mask_words(&self) -> Vec<u64> {
        (0..self.blocks()).map(|b| self.mask_word(b)).collect()
    }

    pub fn ait(&self) -> Vec<AitEntry> {
        (0..=self.blocks()).map(|b| self.ait_entry(b)).collect()
    }

    /// The mask words without a copy, when the blob is 8-byte aligned in memory (a page-aligned
    /// mapping always is) and the host is little-endian.
    pub fn mask_words_zero_copy(&self) -> Option<&'a [u64]> {
        if !cfg!(target_endian = "little") {
            return None;
        }
        // SAFETY: every bit pattern is a valid `u64`; `align_to` only reinterprets the aligned
        // middle of the slice, and a misaligned slice is refused below.
        let (head, words, tail) = unsafe { self.mask_bytes().align_to::<u64>() };
        (head.is_empty() && tail.is_empty()).then_some(words)
    }

    /// Where hidden unit `unit` lives in the compact record: its row, its column and its scale
    /// group, from one mask word and one index-table entry.
    pub fn locate(&self, unit: usize) -> Result<Located> {
        if unit >= self.geom.hidden {
            return Err(PruneError::invalid(format!("unit {unit} of {}", self.geom.hidden)));
        }
        Ok(locate(self.mask_word(unit / BLOCK), self.ait_entry(unit / BLOCK), unit % BLOCK, self.kind))
    }

    /// The compacted record, if the pack stores records.
    pub fn record(&self) -> Option<&'a [u8]> {
        self.record
    }

    pub fn live_mask(&self) -> Result<LiveMask> {
        LiveMask::from_words(self.geom.hidden, self.mask_words())
    }

    pub fn plan(&self) -> Result<PrunePlan> {
        PrunePlan::new(self.kind, self.geom, self.live_mask()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const MX: PayloadKind = PayloadKind::Mxfp4;
    const W25: PayloadKind = PayloadKind::W25Q2;

    fn spec(layer_id: u32, kind: PayloadKind, hidden: usize, n: u32) -> LayerSpec {
        LayerSpec { layer_id, kind, geom: FfnGeom::new(hidden, 64, 32), n_experts: n, aux: 0 }
    }

    fn masks_only(specs: &[LayerSpec], dead: impl Fn(u32, u32) -> Vec<usize>) -> Vec<u8> {
        let mut w = PackWriter::new(Cursor::new(Vec::new()), specs, PackOptions { store_records: false, ..PackOptions::default() }).unwrap();
        for s in specs {
            for e in 0..s.n_experts {
                let plan = PrunePlan::new(s.kind, s.geom, LiveMask::from_dead_indices(s.geom.hidden, dead(s.layer_id, e))).unwrap();
                w.push(&plan, None, 0xABCD_0000 + e).unwrap();
            }
        }
        w.finish().unwrap().0.into_inner()
    }

    #[test]
    fn strides_are_tile_aligned() {
        assert_eq!((mask_stride(4096), ait_stride(4096)), (512, 640), "the reference expert: 64 words, 65 entries");
        assert_eq!((mask_stride(64), ait_stride(64)), (128, 128));
        assert_eq!((mask_stride(100), ait_stride(100)), (128, 128));
        assert_eq!((mask_stride(1024), ait_stride(1024)), (128, 256));
    }

    #[test]
    fn header_layout_is_byte_exact() {
        let h = PackHeader {
            version_major: 1,
            version_minor: 0,
            file_bytes: 0x1122_3344_5566,
            flags: FLAG_HAS_RECORDS | FLAG_LOSSLESS,
            criterion: Criterion::Epsilon,
            epsilon: 0.5,
            layer_table_offset: 4096,
            layer_count: 28,
            expert_table_offset: 8192,
            expert_count: 14_336,
            planes_offset: 466_944,
            index_end: 17_000_000,
            records_offset: 18_874_368,
            records_end: 20_000_000,
            align_tile: 128,
            align_tensor: 4096,
            align_section: 2_097_152,
            checksum_kind: 3,
            index_blake3: [0xA1; 32],
            records_blake3: [0xB2; 32],
            source_id: [0xC3; 16],
            total_units: 58_720_256,
            footer_offset: 20_000_768,
            live_units: 57_472_080,
            layer_table_crc32c: 0xDEAD_BEEF,
            expert_table_crc32c: 0x0BAD_F00D,
            align_record: 128,
            header_crc32c: 0,
        };
        let b = h.encode();
        assert_eq!(&b[0..8], b"SPPRMASK");
        assert_eq!((u32_at(&b, 8), u32_at(&b, 12), u32_at(&b, 16), u32_at(&b, 20)), (1, 0, 256, 0x0102_0304));
        assert_eq!(b[20..24], [0x04, 0x03, 0x02, 0x01], "little-endian on disk");
        assert_eq!((u64_at(&b, 24), u64_at(&b, 32)), (0x1122_3344_5566, 3));
        assert_eq!((u32_at(&b, 40), f32::from_bits(u32_at(&b, 44))), (2, 0.5));
        assert_eq!((u64_at(&b, 48), u32_at(&b, 56), u32_at(&b, 60)), (4096, 28, 128));
        assert_eq!((u64_at(&b, 64), u32_at(&b, 72), u32_at(&b, 76)), (8192, 14_336, 32));
        assert_eq!((u64_at(&b, 80), u64_at(&b, 88), u64_at(&b, 96), u64_at(&b, 104)), (466_944, 17_000_000, 18_874_368, 20_000_000));
        assert_eq!((u32_at(&b, 112), u32_at(&b, 116), u32_at(&b, 120), u32_at(&b, 124)), (128, 4096, 2_097_152, 3));
        assert_eq!((b[128], b[159], b[160], b[191], b[192], b[207]), (0xA1, 0xA1, 0xB2, 0xB2, 0xC3, 0xC3));
        assert_eq!((u64_at(&b, 208), u64_at(&b, 216), u64_at(&b, 224)), (58_720_256, 20_000_768, 57_472_080));
        assert_eq!((u32_at(&b, 232), u32_at(&b, 236), u32_at(&b, 240)), (0xDEAD_BEEF, 0x0BAD_F00D, 128));
        assert!(b[244..252].iter().all(|&x| x == 0));
        assert_eq!(u32_at(&b, 252), crc32c::crc32c(&b[..252]));
        let back = PackHeader::decode(&b).unwrap();
        assert_eq!(PackHeader { header_crc32c: 0, ..back.clone() }, h);
        assert_eq!((back.pruned_units(), back.has_records(), back.is_lossless()), (1_248_176, true, true));
    }

    #[test]
    fn header_decode_refuses_what_it_should() {
        let good = PackHeader::decode(&masks_only(&[spec(0, MX, 128, 2)], |_, _| vec![])).unwrap().encode();
        let reseal = |mut b: [u8; 256]| {
            let crc = crc32c::crc32c(&b[..252]);
            put32(&mut b, 252, crc);
            b
        };
        let with = |o: usize, v: u32| {
            let mut b = good;
            put32(&mut b, o, v);
            reseal(b)
        };
        assert!(PackHeader::decode(&good).is_ok());
        assert!(matches!(PackHeader::decode(&good[..255]), Err(PruneError::Truncated(_))));
        let mut b = good;
        b[0] = b'X';
        assert!(matches!(PackHeader::decode(&b), Err(PruneError::BadMagic(_))));
        let mut b = good;
        b[100] ^= 1;
        assert!(matches!(PackHeader::decode(&b), Err(PruneError::Checksum(_))), "an unsealed change");
        assert!(matches!(PackHeader::decode(&with(8, 2)), Err(PruneError::Version(2))));
        assert!(PackHeader::decode(&with(12, 7)).is_ok(), "a newer minor version is readable");
        assert!(PackHeader::decode(&with(20, 0x0403_0201)).is_err(), "big-endian tag");
        assert!(PackHeader::decode(&with(16, 512)).is_err() && PackHeader::decode(&with(60, 64)).is_err() && PackHeader::decode(&with(76, 64)).is_err());
        assert!(PackHeader::decode(&with(40, 9)).is_err(), "unknown criterion");
        assert!(PackHeader::decode(&with(44, 1.0f32.to_bits())).is_err(), "an epsilon with the exact-zero criterion");
        assert!(PackHeader::decode(&with(112, 64)).is_err() && PackHeader::decode(&with(116, 8192)).is_err() && PackHeader::decode(&with(120, 4096)).is_err());
        assert!(PackHeader::decode(&with(124, 1)).is_err(), "checksum kind");
        assert!(PackHeader::decode(&with(240, 100)).is_err() && PackHeader::decode(&with(240, 64)).is_err(), "record alignment");
        assert!(PackHeader::decode(&with(244, 1)).is_err(), "reserved bytes");
        assert!(PackHeader::decode(&with(32, 0x10)).is_err(), "unknown flag");
    }

    #[test]
    fn entries_round_trip() {
        let l = LayerEntry {
            layer_id: 7,
            kind: PayloadKind::W25Q2,
            n_experts: 512,
            geom: FfnGeom::NEMOCHONK_EXPERT,
            first_expert: 1024,
            mask_stride: 512,
            ait_stride: 640,
            mask_offset: 1 << 20,
            ait_offset: 2 << 20,
            records_offset: 4 << 20,
            records_bytes: 900_000_000,
            dense_record_bytes: 1_769_472,
            live_units: 2_000_000,
            mask_crc32c: 1,
            ait_crc32c: 2,
            aux: crate::numerics::W25_SIGN_MASK,
        };
        let b = l.encode();
        assert_eq!((u32_at(&b, 4), u32_at(&b, 32), u32_at(&b, 36), u32_at(&b, 112)), (18, 1, 64, 64), "kind and granules are stored");
        let mx = LayerEntry { kind: MX, dense_record_bytes: 3_342_336, aux: 0, ..l }.encode();
        assert_eq!((u32_at(&mx, 4), u32_at(&mx, 32), u32_at(&mx, 36), u32_at(&mx, 112)), (19, 1, 32, 1), "MXFP4: scales per 32 columns, columns one by one");
        let mut bad = mx;
        put32(&mut bad, 112, 32);
        assert!(LayerEntry::decode(&bad).is_err(), "an MXFP4 layer whose columns come in groups");
        assert_eq!(LayerEntry::decode(&b).unwrap(), l);
        assert_eq!((l.blocks(), l.total_units(), l.pruned_units()), (64, 2_097_152, 97_152));
        let mut bad = b;
        put32(&mut bad, 36, 32);
        assert!(LayerEntry::decode(&bad).is_err(), "a W25 layer with 32-unit scale groups");
        let mut bad = b;
        put64(&mut bad, 80, 1);
        assert!(LayerEntry::decode(&bad).is_err(), "dense record size");
        let mut bad = b;
        put32(&mut bad, 4, 99);
        assert!(matches!(LayerEntry::decode(&bad), Err(PruneError::Unsupported(_))));
        let mut bad = b;
        bad[120] = 1;
        assert!(LayerEntry::decode(&bad).is_err(), "reserved bytes");

        let e = ExpertEntry {
            record_offset: 0x1_0000_0080,
            record_bytes: 1_700_000,
            n_live: 4000,
            n_groups: 63,
            flags: 0,
            record_crc32c: 0xAAAA_5555,
            source_crc32c: 0x1234_5678,
        };
        let eb = e.encode();
        assert_eq!(
            (u64_at(&eb, 0), u32_at(&eb, 8), u32_at(&eb, 12), u32_at(&eb, 16), u32_at(&eb, 20), u32_at(&eb, 24), u32_at(&eb, 28)),
            (0x1_0000_0080, 1_700_000, 4000, 63, 0, 0xAAAA_5555, 0x1234_5678)
        );
        assert_eq!(ExpertEntry::decode(&eb).unwrap(), e);
        assert_eq!(expert_flags(W25, 4096, 4096, 64), EXPERT_DENSE | EXPERT_ALIGNED);
        assert_eq!(expert_flags(W25, 4096, 0, 0), EXPERT_EMPTY | EXPERT_ALIGNED);
        assert_eq!(expert_flags(W25, 4096, 4000, 63), 0);
        assert_eq!(expert_flags(W25, 4096, 4032, 63), EXPERT_ALIGNED);
        assert_eq!(expert_flags(MX, 4096, 4059, 128), 0, "scattered dead units leave ragged groups");
        assert_eq!(expert_flags(MX, 4096, 4064, 127), EXPERT_ALIGNED);
        assert_eq!(expert_flags(PayloadKind::RawF16, 4096, 4000, 4000), EXPERT_ALIGNED, "raw columns are their own groups");
    }

    #[test]
    fn a_masks_only_pack_round_trips_and_is_page_structured() {
        let specs = [spec(3, MX, 256, 5), spec(4, W25, 128, 3)];
        let dead = |layer: u32, e: u32| match (layer, e) {
            (3, 1) => (0..32).chain([40, 200]).collect(),
            (3, 2) => (0..256).collect(),
            (4, 0) => (64..128).collect(),
            _ => vec![],
        };
        let blob = masks_only(&specs, dead);
        let v = PackView::parse(&blob).unwrap();
        v.verify().unwrap();
        let h = v.header();
        assert_eq!((h.layer_count, h.expert_count, h.total_units, h.live_units), (2, 8, 5 * 256 + 3 * 128, 5 * 256 + 3 * 128 - 34 - 256 - 64));
        assert_eq!((h.layer_table_offset, h.expert_table_offset, h.planes_offset), (4096, 8192, 12288));
        assert_eq!((h.records_offset, h.records_end, h.has_records()), (0, 0, false));
        assert_eq!((h.footer_offset, h.file_bytes), (h.index_end, h.index_end + 4096));
        assert_eq!(blob.len() as u64 % 4096, 0);
        let l3 = v.find_layer(3).unwrap();
        assert_eq!((l3.entry().mask_offset, l3.entry().ait_offset, l3.entry().first_expert), (12288, 16384, 0));
        let l4 = v.layer(1).unwrap();
        assert_eq!((l4.entry().layer_id, l4.entry().mask_offset, l4.entry().first_expert, l4.entry().pruned_units()), (4, 20480, 5, 64));
        // Expert 1 of layer 3: group 0 dropped, unit 40 dead in a stored group, unit 200 too.
        let x = l3.expert(1).unwrap();
        assert_eq!((x.entry.n_live, x.entry.n_groups, x.entry.flags, x.entry.source_crc32c), (222, 7, 0, 0xABCD_0001));
        assert_eq!(x.mask_word(0), !0u64 << 32 & !(1 << 40));
        assert_eq!(x.locate(5).unwrap(), Located::default());
        assert_eq!(x.locate(40).unwrap(), Located { row: None, col: None, group: Some(0) }, "MXFP4: a dead unit has no column; its group is stored");
        assert_eq!(x.locate(41).unwrap(), Located { row: Some(8), col: Some(8), group: Some(0) });
        assert_eq!(x.locate(255).unwrap(), Located { row: Some(221), col: Some(221), group: Some(6) });
        assert!(x.locate(256).is_err());
        assert_eq!(x.ait().last(), Some(&AitEntry { row_base: 222, group_base: 7 }));
        assert_eq!(l4.expert(1).unwrap().locate(70).unwrap(), Located { row: Some(70), col: Some(70), group: Some(1) });
        assert_eq!(x.plan().unwrap().n_dead(), 34);
        assert!(x.record().is_none());
        assert_eq!(l3.expert(2).unwrap().entry.flags, EXPERT_EMPTY | EXPERT_ALIGNED);
        assert_eq!(l3.expert(0).unwrap().entry.flags, EXPERT_DENSE | EXPERT_ALIGNED);
        assert_eq!(l4.expert(0).unwrap().entry.flags, EXPERT_ALIGNED, "a W25 expert that lost a whole block");
        assert!(l3.expert(5).is_err() && v.layer(2).is_err() && v.find_layer(9).is_none());
        assert_eq!(v.stored_record_bytes().unwrap(), 0);
    }

    #[test]
    fn the_writer_refuses_misuse() {
        let specs = [spec(0, MX, 128, 2)];
        let plan = PrunePlan::dense(MX, specs[0].geom).unwrap();
        let other = PrunePlan::dense(W25, specs[0].geom).unwrap();
        let new = |opts| PackWriter::new(Cursor::new(Vec::new()), &specs, opts);
        let mut w = new(PackOptions { store_records: false, ..PackOptions::default() }).unwrap();
        assert_eq!(w.next_expert(), Some((0, 0)));
        assert!(w.push(&other, None, 0).is_err(), "a plan of another kind");
        assert!(w.push(&plan, Some(&[0u8; 16]), 0).is_err(), "a record for a masks-only pack");
        w.push(&plan, None, 0).unwrap();
        assert!(w.finish().is_err(), "one expert is missing");
        let mut w = new(PackOptions::default()).unwrap();
        assert!(w.push(&plan, None, 0).is_err(), "a pack with records needs the record");
        assert!(w.push(&plan, Some(&[0u8; 16]), 0).is_err(), "a record of the wrong size");
        let rec = vec![0u8; plan.compact_layout().unwrap().bytes];
        w.push(&plan, Some(&rec), 0).unwrap();
        w.push(&plan, Some(&rec), 0).unwrap();
        assert_eq!(w.next_expert(), None);
        assert!(w.push(&plan, Some(&rec), 0).is_err(), "one expert too many");
        assert!(new(PackOptions { align_record: 100, ..PackOptions::default() }).is_err());
        assert!(new(PackOptions { epsilon: 0.1, ..PackOptions::default() }).is_err(), "exact-zero has no epsilon");
        assert!(new(PackOptions { criterion: Criterion::Epsilon, epsilon: f32::NAN, ..PackOptions::default() }).is_err());
        // What is wrong with an epsilon is said: "epsilon inf with the epsilon criterion" named the two and no reason.
        let said = |criterion, epsilon| match new(PackOptions { criterion, epsilon, ..PackOptions::default() }) {
            Err(PruneError::Invalid(why)) => why,
            _ => String::new(),
        };
        assert_eq!(said(Criterion::Epsilon, f32::INFINITY), "epsilon inf is not a finite non-negative number");
        assert_eq!(said(Criterion::Epsilon, -1.0), "epsilon -1 is not a finite non-negative number");
        assert_eq!(said(Criterion::ExactZero, 0.1), "epsilon 0.1 with the exact-zero criterion");
        assert!(PackWriter::new(Cursor::new(Vec::new()), &[], PackOptions::default()).is_err());
        assert!(PackWriter::new(Cursor::new(Vec::new()), &[spec(0, MX, 128, 0)], PackOptions::default()).is_err());
        assert!(PackWriter::new(Cursor::new(Vec::new()), &[spec(0, W25, 100, 1)], PackOptions::default()).is_err());
        let twice = PackWriter::new(Cursor::new(Vec::new()), &[spec(3, MX, 128, 1), spec(4, MX, 128, 1), spec(3, W25, 128, 2)], PackOptions::default());
        assert!(twice.err().is_some_and(|e| e.to_string().contains("two layers with the id 3")), "a pack is addressed by (layer id, expert)");
    }

    /// Writes a pack file of `bytes`, as [`PackWriter`] does: all of it under the temporary name.
    fn write_pack(dst: &Path, bytes: &[u8]) -> Result<()> {
        let mut file = PackFile::begin(dst)?;
        file.write_all(bytes).unwrap();
        file.commit()
    }

    /// The names in a directory, in order.
    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    #[test]
    fn a_pack_file_takes_the_place_of_a_pack_or_of_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let dst = dir.path().join("model.sppr");
        let pack = |rest: &str| [&MAGIC[..], rest.as_bytes()].concat();
        let there = || (std::fs::read(&dst).unwrap(), names(dir.path()));
        let alone = |bytes: &[u8]| (bytes.to_vec(), vec!["model.sppr".to_string()]);
        write_pack(&dst, &pack("the first")).unwrap();
        assert_eq!(there(), alone(&pack("the first")));
        write_pack(&dst, &pack("the second")).unwrap();
        assert_eq!(there(), alone(&pack("the second")), "an earlier pack makes way");
        std::fs::write(&dst, b"").unwrap();
        write_pack(&dst, &pack("the third")).unwrap();
        assert_eq!(there(), alone(&pack("the third")), "an empty file has nothing to lose");
        // Anything else stays, however close it comes to a pack: another container, a text, less
        // than a magic, a magic in another place, the magic of a footer.
        let shard = [&2u64.to_le_bytes()[..], b"{}"].concat();
        let others: [&[u8]; 6] = [&crate::splug::MAGIC, &shard, b"{}", &MAGIC[..7], b"\0SPPRMASK", &MAGIC_END];
        for other in others {
            std::fs::write(&dst, other).unwrap();
            let refusal = write_pack(&dst, &pack("the fourth")).unwrap_err();
            assert!(matches!(&refusal, PruneError::Invalid(m) if m.contains("is not a prune pack")), "{other:?}: {refusal}");
            assert_eq!(there(), alone(other));
        }
    }

    #[test]
    fn a_pack_is_written_to_a_file_that_nobody_else_has() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        let (dst, taken) = (at("model.sppr"), format!("model.sppr.tmp.{}", std::process::id()));
        // The name of the temporary file can be guessed, and there is a link under it that leads elsewhere.
        std::fs::write(at("letters"), "not a pack").unwrap();
        std::os::unix::fs::symlink(at("letters"), at(&taken)).unwrap();
        write_pack(&dst, &[&MAGIC[..], b" alone"].concat()).unwrap();
        assert_eq!(std::fs::read(at("letters")).unwrap(), b"not a pack", "the link is not followed");
        assert!(std::fs::symlink_metadata(&dst).unwrap().is_file());
        assert_eq!(names(dir.path()), ["letters", "model.sppr", taken.as_str()], "nor taken away");
        // Two packs of one name in one process: whoever comes last has the name, and each is whole.
        let of = |who: &str, n: usize| [&MAGIC[..], who.repeat(n).as_bytes()].concat();
        let (mut first, mut second) = (PackFile::begin(&dst).unwrap(), PackFile::begin(&dst).unwrap());
        first.write_all(&of("first", 900)).unwrap();
        second.write_all(&of("second", 3)).unwrap();
        for (file, bytes) in [(second, of("second", 3)), (first, of("first", 900))] {
            file.commit().unwrap();
            assert!(std::fs::read(&dst).unwrap() == bytes, "{} bytes", bytes.len());
        }
        assert_eq!(names(dir.path()).len(), 3);
    }

    #[test]
    fn a_file_that_comes_while_a_pack_is_written_keeps_its_name() {
        // The name was free when the repack began. A model is 50 GB to read, and by the time the pack is
        // complete a converter has put an artifact there.
        let dir = tempfile::tempdir().unwrap();
        let dst = dir.path().join("model.splug");
        let begun = || {
            let mut file = PackFile::begin(&dst).unwrap();
            file.write_all(&MAGIC).unwrap();
            file
        };
        let file = begun();
        std::fs::write(&dst, crate::splug::MAGIC).unwrap();
        let refusal = file.commit().unwrap_err();
        assert!(refusal.to_string().contains("is not a prune pack"), "{refusal}");
        assert_eq!((std::fs::read(&dst).unwrap(), names(dir.path())), (crate::splug::MAGIC.to_vec(), vec!["model.splug".to_string()]));
        // A pack that another process has finished makes way, as it would have at the start.
        std::fs::remove_file(&dst).unwrap();
        let file = begun();
        std::fs::write(&dst, [&MAGIC[..], b" of another process"].concat()).unwrap();
        file.commit().unwrap();
        assert_eq!((std::fs::read(&dst).unwrap(), names(dir.path())), (MAGIC.to_vec(), vec!["model.splug".to_string()]));
    }

    #[test]
    fn a_name_that_leads_elsewhere_is_judged_by_what_is_there() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        std::fs::write(at("model.splug"), crate::splug::MAGIC).unwrap();
        std::fs::write(at("monday.sppr"), MAGIC).unwrap();
        for (link, target) in [("artifact", "model.splug"), ("latest", "monday.sppr"), ("dangling", "nowhere")] {
            symlink(at(target), at(link)).unwrap();
        }
        let refused = |name: &str, why: &str| {
            let before = names(dir.path());
            let refusal = PackFile::begin(&at(name)).unwrap_err();
            assert!(matches!(&refusal, PruneError::Invalid(m) if m.contains(why)), "{name}: {refusal}");
            assert_eq!(names(dir.path()), before, "{name}");
        };
        refused("artifact", "is not a prune pack");
        assert_eq!(std::fs::read_link(at("artifact")).unwrap(), at("model.splug"));
        // A pack takes the place of the link and not of the pack that the link leads to.
        for link in ["latest", "dangling"] {
            write_pack(&at(link), &[&MAGIC[..], b" of today"].concat()).unwrap();
            assert!(std::fs::symlink_metadata(at(link)).unwrap().is_file(), "{link}");
        }
        assert_eq!(std::fs::read(at("monday.sppr")).unwrap(), MAGIC);
        // What is no file at all is refused at once and not by the rename at the end.
        std::fs::create_dir(at("folder")).unwrap();
        let _socket = std::os::unix::net::UnixListener::bind(at("socket")).unwrap();
        refused("folder", "is not a regular file");
        refused("socket", "is not a regular file");
    }
}

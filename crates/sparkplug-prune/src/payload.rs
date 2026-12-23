//! Payload kinds, FFN geometry and the byte layout of one expert record, dense or compacted.
//!
//! An expert is a feed-forward block over a hidden axis of `hidden` units:
//!
//! ```text
//! up_proj   [hidden, d_in]    rows are hidden units     (the checkpoint's `w1`)
//! gate_proj [hidden, d_in]    rows are hidden units     (gated FFNs only)
//! down_proj [d_out, hidden]   columns are hidden units  (the checkpoint's `w2`)
//! ```
//!
//! A record stores these matrices one after another. `W25Q2` and `MXFP4` records are the
//! `[W1 codes | S1 | W2 codes | S2]` records of WEIGHT_FORMAT.md §6.5 and §6.6, byte for byte.
use std::ops::Range;

use crate::error::{PruneError, Result};
use crate::numerics::W25_SIGN_MASK;

/// One warp-wide coalesced load; every plane of a compacted record starts on this boundary.
pub const ALIGN_TILE: usize = 128;
/// Base page; tables and planes of a prune pack start on this boundary.
pub const ALIGN_TENSOR: usize = 4096;
/// PMD size; the records of a layer start on this boundary.
pub const ALIGN_SECTION: usize = 2 * 1024 * 1024;

/// Rounds `x` up to a multiple of `a`.
#[inline]
pub const fn up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// How the weights of an expert are stored. The values are `.splug` `TensorFormat` values where
/// `.splug` 1.0 defines the format; kinds it does not define use `0x8000 + n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum PayloadKind {
    /// Row-major bfloat16.
    RawBf16 = 1,
    /// Row-major IEEE binary32.
    RawF32 = 2,
    /// Asymmetric INT4, groups of 32 columns, 16-row tiles in tensor-core order (§6.3).
    Int4G32T16 = 16,
    /// 2-bit codes, FP16 scale per 64 columns, WHT64-rotated input basis (§6.5).
    W25Q2 = 18,
    /// E2M1 codes, E8M0 scale per 32 columns (§6.6).
    Mxfp4 = 19,
    /// Row-major IEEE binary16. Not a `.splug` 1.0 format.
    RawF16 = 0x8001,
}

impl PayloadKind {
    pub const ALL: [PayloadKind; 6] =
        [PayloadKind::RawF16, PayloadKind::RawBf16, PayloadKind::RawF32, PayloadKind::Int4G32T16, PayloadKind::W25Q2, PayloadKind::Mxfp4];

    pub fn from_u32(v: u32) -> Option<PayloadKind> {
        PayloadKind::ALL.into_iter().find(|k| *k as u32 == v)
    }

    pub fn name(self) -> &'static str {
        match self {
            PayloadKind::RawBf16 => "bf16",
            PayloadKind::RawF32 => "f32",
            PayloadKind::Int4G32T16 => "int4",
            PayloadKind::W25Q2 => "w25",
            PayloadKind::Mxfp4 => "mxfp4",
            PayloadKind::RawF16 => "f16",
        }
    }

    pub fn parse(s: &str) -> Option<PayloadKind> {
        let s = s.to_ascii_lowercase();
        PayloadKind::ALL.into_iter().find(|k| k.name() == s).or(match s.as_str() {
            "fp16" | "raw_f16" => Some(PayloadKind::RawF16),
            "raw_bf16" => Some(PayloadKind::RawBf16),
            "fp32" | "raw_f32" => Some(PayloadKind::RawF32),
            "int4g32_t16" | "int4-g32" => Some(PayloadKind::Int4G32T16),
            "w25q2" => Some(PayloadKind::W25Q2),
            _ => None,
        })
    }

    /// Bytes of one raw element, for the raw kinds.
    pub fn raw_elem_bytes(self) -> Option<usize> {
        match self {
            PayloadKind::RawF16 | PayloadKind::RawBf16 => Some(2),
            PayloadKind::RawF32 => Some(4),
            _ => None,
        }
    }

    /// Hidden rows of `up_proj` / `gate_proj` that are stored together. A compacted matrix keeps
    /// its live rows in order and pads the last tile with zero rows.
    pub fn row_granule(self) -> usize {
        match self {
            PayloadKind::Int4G32T16 => 16,
            _ => 1,
        }
    }

    /// Hidden columns of `down_proj` that share one scale (and, for `INT4G32_T16`, one zero
    /// point): the scale groups of the hidden axis. A stored column keeps the scale of the group
    /// it was quantized in, so the scales of a group are stored for as long as one of its units
    /// is live. The raw kinds have no scales; each of their columns is a group of its own.
    pub fn group_granule(self) -> usize {
        match self {
            PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => 1,
            PayloadKind::Int4G32T16 | PayloadKind::Mxfp4 => 32,
            PayloadKind::W25Q2 => 64,
        }
    }

    /// Hidden columns of `down_proj` whose codes are stored or dropped together. One for the
    /// kinds that store the codes of a column independently of its neighbours: the raw kinds,
    /// and `MXFP4`, whose E2M1 nibbles share nothing but a scale. A whole scale group for
    /// `INT4G32_T16`, whose 16 × 16 tensor-core fragments cannot lose a column, and for `W25Q2`,
    /// whose columns live in the rotated basis of their 64-unit block.
    pub fn col_granule(self) -> usize {
        match self {
            PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 | PayloadKind::Mxfp4 => 1,
            PayloadKind::Int4G32T16 => 32,
            PayloadKind::W25Q2 => 64,
        }
    }

    /// Hidden units that a transform between the activation and `down_proj` mixes together. For
    /// `W25Q2` the 64-point rotation makes every stored column a mix of the 64 units of its
    /// block, so a unit is removable only together with its whole block.
    pub fn unit_granule(self) -> usize {
        match self {
            PayloadKind::W25Q2 => 64,
            _ => 1,
        }
    }

    /// True if the hidden activations are rotated in blocks of 64 before `down_proj`.
    pub fn rotates_hidden(self) -> bool {
        self == PayloadKind::W25Q2
    }

    /// `aux` of a tensor or layer of this kind (WEIGHT_FORMAT.md §3.3): the WHT64 sign mask for
    /// `W25Q2`, else 0.
    pub fn aux(self) -> u64 {
        if self.rotates_hidden() {
            W25_SIGN_MASK
        } else {
            0
        }
    }

    pub fn supports_gate(self) -> bool {
        !matches!(self, PayloadKind::W25Q2 | PayloadKind::Mxfp4)
    }

    /// The `.splug` 1.0 `TensorFormat` value of this kind, if it has one.
    pub fn splug_format(self) -> Option<u16> {
        match self {
            PayloadKind::RawF16 => None,
            k => Some(k as u32 as u16),
        }
    }
}

impl std::fmt::Display for PayloadKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Shape of one expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FfnGeom {
    /// Hidden units: rows of `up_proj`, columns of `down_proj` (4,096 for the reference model).
    pub hidden: usize,
    /// Input width of `up_proj` (768).
    pub d_in: usize,
    /// Output width of `down_proj` (768).
    pub d_out: usize,
    /// True if the expert has a `gate_proj` next to `up_proj`.
    pub gated: bool,
}

impl FfnGeom {
    pub const fn new(hidden: usize, d_in: usize, d_out: usize) -> FfnGeom {
        FfnGeom { hidden, d_in, d_out, gated: false }
    }

    pub const fn gated(hidden: usize, d_in: usize, d_out: usize) -> FfnGeom {
        FfnGeom { hidden, d_in, d_out, gated: true }
    }

    /// The routed experts of the reference model: `W1[4096, 768]`, `W2[768, 4096]`.
    pub const NEMOCHONK_EXPERT: FfnGeom = FfnGeom::new(4096, 768, 768);

    /// Checks that `kind` can store this shape.
    pub fn validate(&self, kind: PayloadKind) -> Result<()> {
        let bad = |m: String| Err(PruneError::unsupported(format!("{kind} expert {self:?}: {m}")));
        if self.hidden == 0 || self.d_in == 0 || self.d_out == 0 {
            return bad("empty dimension".into());
        }
        if self.hidden > 1 << 24 || self.d_in > 1 << 24 || self.d_out > 1 << 24 {
            return bad("dimension above 2^24".into());
        }
        if self.gated && !kind.supports_gate() {
            return bad("this record layout has no gate plane".into());
        }
        let need = |what: &str, v: usize, m: usize| if v % m == 0 { Ok(()) } else { bad(format!("{what} {v} is not a multiple of {m}")) };
        match kind {
            PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => Ok(()),
            PayloadKind::Int4G32T16 => {
                need("d_in", self.d_in, 32)?;
                need("hidden", self.hidden, 32)?;
                need("d_out", self.d_out, 16)
            }
            PayloadKind::Mxfp4 => {
                need("d_in", self.d_in, 32)?;
                need("hidden", self.hidden, 32)
            }
            PayloadKind::W25Q2 => {
                need("d_in", self.d_in, 64)?;
                need("hidden", self.hidden, 64)
            }
        }
    }
}

/// A byte range inside a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plane {
    pub offset: usize,
    pub bytes: usize,
}

impl Plane {
    pub fn range(&self) -> Range<usize> {
        self.offset..self.offset + self.bytes
    }

    pub fn of<'a>(&self, record: &'a [u8]) -> &'a [u8] {
        &record[self.range()]
    }
}

/// The planes of one stored matrix. `INT4G32_T16` and the raw kinds keep everything in `codes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixPlanes {
    pub codes: Plane,
    pub scales: Option<Plane>,
    /// Rows the matrix holds values for.
    pub rows: usize,
    /// Rows physically stored: `rows` rounded up to the tile height for tiled kinds.
    pub stored_rows: usize,
    pub cols: usize,
    /// Scale groups per row. `cols ÷ group granule` for every matrix but a compacted `MXFP4`
    /// `down_proj`, whose groups have lost single columns.
    pub groups: usize,
}

/// Bytes per 16-row tile of an `INT4G32_T16` matrix with `k` columns (§6.3).
pub const fn int4_stride(k: usize) -> usize {
    up((k / 32) * 296, ALIGN_TILE)
}

/// `(codes bytes, scales bytes, stored rows)` of a `[rows, cols]` matrix with `groups` scale
/// groups per row. An `MXFP4` row is `ceil(cols / 2)` bytes: the last nibble of a row with an odd
/// number of columns is zero padding.
fn matrix_bytes(kind: PayloadKind, rows: usize, cols: usize, groups: usize) -> (usize, Option<usize>, usize) {
    match kind {
        PayloadKind::RawF16 | PayloadKind::RawBf16 => (rows * cols * 2, None, rows),
        PayloadKind::RawF32 => (rows * cols * 4, None, rows),
        PayloadKind::Int4G32T16 => {
            let stored = up(rows, 16);
            (stored / 16 * int4_stride(cols), None, stored)
        }
        PayloadKind::W25Q2 => (rows * cols / 4, Some(rows * groups * 2), rows),
        PayloadKind::Mxfp4 => (rows * cols.div_ceil(2), Some(rows * groups), rows),
    }
}

/// Where everything of one expert record is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordLayout {
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    /// Hidden units with a stored `up_proj` row.
    pub n_live: usize,
    /// Scale groups of the hidden axis with at least one live unit: the groups `down_proj`
    /// stores scales for.
    pub n_groups: usize,
    /// Stored `down_proj` columns: the live units where columns go one by one (column granule
    /// 1), every column of the stored groups elsewhere.
    pub n_cols: usize,
    pub up: MatrixPlanes,
    pub gate: Option<MatrixPlanes>,
    pub down: MatrixPlanes,
    /// Record size, a multiple of [`ALIGN_TILE`] for every layout this crate writes.
    pub bytes: usize,
}

impl RecordLayout {
    fn build(kind: PayloadKind, geom: FfnGeom, n_live: usize, n_groups: usize, pad_planes: bool) -> Result<RecordLayout> {
        geom.validate(kind)?;
        let g = kind.group_granule();
        // Every stored group holds between one and `g` live units.
        if n_live > geom.hidden || n_groups > geom.hidden / g || n_groups > n_live || n_live > g * n_groups {
            return Err(PruneError::invalid(format!("{kind}: {n_live} live units in {n_groups} groups of {g} do not fit {} hidden units", geom.hidden)));
        }
        let n_cols = if kind.col_granule() == 1 { n_live } else { g * n_groups };
        let mut off = 0usize;
        let mut place = |bytes: usize| {
            let p = Plane { offset: off, bytes };
            off += if pad_planes { up(bytes, ALIGN_TILE) } else { bytes };
            p
        };
        let mut matrix = |rows: usize, cols: usize, groups: usize| {
            let (codes, scales, stored_rows) = matrix_bytes(kind, rows, cols, groups);
            MatrixPlanes { codes: place(codes), scales: scales.map(&mut place), rows, stored_rows, cols, groups }
        };
        let up_m = matrix(n_live, geom.d_in, geom.d_in / g);
        let gate = geom.gated.then(|| matrix(n_live, geom.d_in, geom.d_in / g));
        let down = matrix(geom.d_out, n_cols, n_groups);
        Ok(RecordLayout { kind, geom, n_live, n_groups, n_cols, up: up_m, gate, down, bytes: off })
    }

    /// The layout of an unpruned record. For `W25Q2` and `MXFP4` this is the `.splug` record,
    /// planes back to back; the other kinds start every plane on a 128-byte boundary.
    pub fn dense(kind: PayloadKind, geom: FfnGeom) -> Result<RecordLayout> {
        let pad = !matches!(kind, PayloadKind::W25Q2 | PayloadKind::Mxfp4);
        RecordLayout::build(kind, geom, geom.hidden, geom.hidden / kind.group_granule(), pad)
    }

    /// The layout of a compacted record: `n_live` rows of `up_proj` (and `gate_proj`), the
    /// `down_proj` columns and scales of `n_groups` stored groups, every plane on a 128-byte
    /// boundary.
    pub fn compact(kind: PayloadKind, geom: FfnGeom, n_live: usize, n_groups: usize) -> Result<RecordLayout> {
        RecordLayout::build(kind, geom, n_live, n_groups, true)
    }

    /// True if no stored scale group has lost a unit: stored rows and stored columns then
    /// coincide, and a kernel needs only the two counts.
    pub fn is_aligned(&self) -> bool {
        self.n_live == self.kind.group_granule() * self.n_groups
    }

    /// The matrices whose rows are hidden units: `up_proj`, then `gate_proj` if there is one.
    pub fn row_matrices(&self) -> impl Iterator<Item = MatrixPlanes> {
        std::iter::once(self.up).chain(self.gate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_model_records_match_the_format_specification() {
        // WEIGHT_FORMAT.md §6.5: [0, 786432, 884736, 1671168], 1,769,472 B.
        let w25 = RecordLayout::dense(PayloadKind::W25Q2, FfnGeom::NEMOCHONK_EXPERT).unwrap();
        assert_eq!(w25.up.codes, Plane { offset: 0, bytes: 786_432 });
        assert_eq!(w25.up.scales, Some(Plane { offset: 786_432, bytes: 98_304 }));
        assert_eq!(w25.down.codes, Plane { offset: 884_736, bytes: 786_432 });
        assert_eq!(w25.down.scales, Some(Plane { offset: 1_671_168, bytes: 98_304 }));
        assert_eq!(w25.bytes, 1_769_472);
        // §6.6: [0, 1572864, 1671168, 3244032], 3,342,336 B.
        let mx = RecordLayout::dense(PayloadKind::Mxfp4, FfnGeom::NEMOCHONK_EXPERT).unwrap();
        assert_eq!(
            (mx.up.codes.bytes, mx.up.scales.unwrap().offset, mx.down.codes.offset, mx.down.scales.unwrap().offset),
            (1_572_864, 1_572_864, 1_671_168, 3_244_032)
        );
        assert_eq!(mx.bytes, 3_342_336);
    }

    #[test]
    fn an_unpruned_compact_record_is_the_dense_record_at_the_reference_geometry() {
        for kind in PayloadKind::ALL {
            let g = FfnGeom::NEMOCHONK_EXPERT;
            let dense = RecordLayout::dense(kind, g).unwrap();
            let compact = RecordLayout::compact(kind, g, g.hidden, g.hidden / kind.group_granule()).unwrap();
            assert_eq!(dense, compact, "{kind}");
            assert!(dense.is_aligned() && dense.n_cols == g.hidden, "{kind}");
            assert_eq!(dense.bytes % ALIGN_TILE, 0, "{kind}");
        }
    }

    #[test]
    fn documented_int4_tile_strides() {
        // WEIGHT_FORMAT.md §6.3 table.
        assert_eq!(int4_stride(1536), 14_208);
        assert_eq!(int4_stride(3072), 28_416);
        assert_eq!(int4_stride(4096), 37_888);
        assert_eq!(int4_stride(12288), 113_664);
        assert_eq!(int4_stride(32), 384, "ceil128(296)");
        assert_eq!(int4_stride(0), 0);
        // The shared expert's W1 [4096, 3072] is 256 tiles of 28,416 B = 7,274,496 B (§8.4).
        let l = RecordLayout::dense(PayloadKind::Int4G32T16, FfnGeom::new(4096, 3072, 3072)).unwrap();
        assert_eq!(l.up.codes.bytes, 7_274_496);
        assert_eq!(l.down.codes.bytes, 3072 / 16 * 37_888);
    }

    #[test]
    fn compact_layouts_shrink_with_rows_and_column_groups() {
        let g = FfnGeom::NEMOCHONK_EXPERT;
        // One W25 row is 192 B of codes and 24 B of scales; one 64-column group is 768 × 18 B.
        let a = RecordLayout::compact(PayloadKind::W25Q2, g, 4096, 64).unwrap();
        let b = RecordLayout::compact(PayloadKind::W25Q2, g, 4096 - 64, 63).unwrap();
        assert_eq!(a.bytes - b.bytes, 64 * 216 + 768 * 18);
        assert_eq!((b.n_cols, b.down.cols, b.down.groups, b.is_aligned()), (4032, 4032, 63, true));
        // One MXFP4 row is 384 + 24 B; one 32-column group is 768 × 17 B.
        let a = RecordLayout::compact(PayloadKind::Mxfp4, g, 4096, 128).unwrap();
        let b = RecordLayout::compact(PayloadKind::Mxfp4, g, 4096 - 32, 127).unwrap();
        assert_eq!(a.bytes - b.bytes, 32 * 408 + 768 * 17);
        // Planes are padded to 128 B: 5 live W25 rows are 960 B of codes and 120 → 128 B of scales.
        let c = RecordLayout::compact(PayloadKind::W25Q2, g, 5, 1).unwrap();
        assert_eq!((c.n_cols, c.is_aligned()), (64, false), "five live units keep the 64 columns of their block");
        assert_eq!(c.up.codes.bytes, 960);
        assert_eq!(c.up.scales.unwrap().offset, 1024);
        assert_eq!(c.down.codes.offset, 1024 + 128);
        assert_eq!(c.bytes % ALIGN_TILE, 0);
        // INT4 rows are stored in whole tiles, INT4 columns in whole groups.
        let i = RecordLayout::compact(PayloadKind::Int4G32T16, FfnGeom::new(64, 32, 16), 17, 1).unwrap();
        assert_eq!((i.up.rows, i.up.stored_rows, i.up.codes.bytes, i.n_cols), (17, 32, 2 * 384, 32));
        // An expert with nothing left is an empty record.
        assert_eq!(RecordLayout::compact(PayloadKind::Mxfp4, g, 0, 0).unwrap().bytes, 0);
    }

    #[test]
    fn mxfp4_and_raw_columns_go_one_unit_at_a_time() {
        let g = FfnGeom::NEMOCHONK_EXPERT;
        let full = RecordLayout::compact(PayloadKind::Mxfp4, g, 4096, 128).unwrap();
        // Two scattered dead units: two rows of 384 B of codes (their 48 B of scales vanish in the
        // padding of the plane) and one byte less in each of the 768 rows of down_proj. All 128
        // scale groups are still stored.
        let two = RecordLayout::compact(PayloadKind::Mxfp4, g, 4094, 128).unwrap();
        assert_eq!((two.n_cols, two.down.cols, two.down.groups, two.is_aligned()), (4094, 4094, 128, false));
        assert_eq!(two.down.codes.bytes, 768 * 2047);
        assert_eq!(two.down.scales.unwrap().bytes, 98_304);
        assert_eq!(full.bytes - two.bytes, 2 * 384 + 768);
        // An odd number of columns pads each row with one zero nibble.
        let one = RecordLayout::compact(PayloadKind::Mxfp4, g, 4095, 128).unwrap();
        assert_eq!((one.down.codes.bytes, full.bytes - one.bytes), (768 * 2048, 384));
        // Sixteen dead units free 384 B of row scales as well: 16 × 408 + 16 × 384.
        let sixteen = RecordLayout::compact(PayloadKind::Mxfp4, g, 4080, 128).unwrap();
        assert_eq!(full.bytes - sixteen.bytes, 16 * 408 + 16 * 384);
        // A raw expert has no scales: 2 B per element, rows and columns alike.
        let raw = RecordLayout::compact(PayloadKind::RawF16, g, 4000, 4000).unwrap();
        assert_eq!((raw.n_cols, raw.is_aligned()), (4000, true));
        assert_eq!(raw.bytes, up(4000 * 768 * 2, 128) + up(768 * 4000 * 2, 128));
    }

    #[test]
    fn geometry_rules() {
        assert!(FfnGeom::new(100, 7, 3).validate(PayloadKind::RawF16).is_ok());
        assert!(FfnGeom::new(100, 64, 16).validate(PayloadKind::W25Q2).is_err(), "hidden must be a multiple of 64");
        assert!(FfnGeom::new(128, 96, 16).validate(PayloadKind::W25Q2).is_err(), "d_in must be a multiple of 64");
        assert!(FfnGeom::new(64, 32, 24).validate(PayloadKind::Int4G32T16).is_err(), "d_out must be a multiple of 16");
        assert!(FfnGeom::gated(64, 32, 16).validate(PayloadKind::Mxfp4).is_err(), "MXFP4 records have no gate plane");
        assert!(FfnGeom::gated(64, 32, 16).validate(PayloadKind::Int4G32T16).is_ok());
        let small = FfnGeom::new(64, 32, 16);
        assert!(RecordLayout::compact(PayloadKind::Mxfp4, small, 10, 3).is_err(), "64 hidden units are two groups");
        assert!(RecordLayout::compact(PayloadKind::Mxfp4, small, 40, 1).is_err(), "a group holds at most 32 live units");
        assert!(RecordLayout::compact(PayloadKind::Mxfp4, small, 1, 2).is_err(), "a stored group holds at least one");
        assert!(RecordLayout::compact(PayloadKind::Mxfp4, small, 33, 2).is_ok());
        assert!(RecordLayout::compact(PayloadKind::RawBf16, small, 65, 65).is_err());
        assert!(RecordLayout::compact(PayloadKind::RawBf16, small, 60, 64).is_err(), "a raw column is its own group");
    }

    #[test]
    fn kind_ids_follow_the_splug_format_table() {
        assert_eq!(PayloadKind::RawBf16 as u32, 1);
        assert_eq!(PayloadKind::Int4G32T16.splug_format(), Some(16));
        assert_eq!(PayloadKind::W25Q2.splug_format(), Some(18));
        assert_eq!(PayloadKind::Mxfp4.splug_format(), Some(19));
        assert_eq!(PayloadKind::RawF16.splug_format(), None);
        for k in PayloadKind::ALL {
            assert_eq!(PayloadKind::from_u32(k as u32), Some(k));
            assert_eq!(PayloadKind::parse(k.name()), Some(k));
            assert_eq!(64 % k.group_granule(), 0, "a mask word holds whole scale groups");
            assert!(k.col_granule() == 1 || k.col_granule() == k.group_granule(), "columns go one by one or a group at a time");
            assert_eq!(k.group_granule() % k.unit_granule(), 0, "units that die together share their scale group");
        }
        assert_eq!(PayloadKind::parse("W25Q2"), Some(PayloadKind::W25Q2));
        assert_eq!(PayloadKind::parse("gguf"), None);
    }
}

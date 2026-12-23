//! From a live mask to a compacted expert: which `up_proj` rows, which `down_proj` columns and
//! which scale groups are stored, and the active-index table a kernel uses to find them.
//!
//! Three rules define the compact layout, and all of them keep stored order:
//!
//! 1. **Rows.** Row `r` of the compact `up_proj` (and `gate_proj`) is the `r`-th live unit.
//! 2. **Scale groups.** A scale group of `down_proj` (1, 32 or 64 units, [`PayloadKind::group_granule`])
//!    is stored if and only if at least one of its units is live. Its scales are copied.
//! 3. **Columns.** Where the codes of a column are stored on their own (raw kinds, `MXFP4`), the
//!    compact `down_proj` holds the columns of the live units and nothing else: compact column
//!    `r` is compact row `r`. Where codes come in whole groups (`INT4G32_T16`, `W25Q2`), it holds
//!    every column of the stored groups in place; a dead unit of a stored group keeps its column,
//!    and the activation fed to that column is `+0`.
//!
//! The mask therefore determines the layout completely. The active-index table is redundant
//! with the mask (it holds prefix counts) and exists so that a kernel can find any unit's row,
//! column and scale group with one 8-byte load and one population count, without scanning the
//! mask.
use crate::bits::{Bits, LiveMask, BLOCK};
use crate::codec::{ColumnScan, Moves};
use crate::error::{PruneError, Result};
use crate::payload::{FfnGeom, PayloadKind, RecordLayout};

/// One entry of the active-index table: what precedes a 64-unit block in the compact record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AitEntry {
    /// Live units before the block: the compact row of the block's first live unit.
    pub row_base: u32,
    /// Stored scale groups before the block.
    pub group_base: u32,
}

/// Where one hidden unit lives in a compact record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Located {
    /// Compact `up_proj` row; `None` if the unit is dead.
    pub row: Option<u32>,
    /// Compact `down_proj` column; `None` if the unit has no stored column.
    pub col: Option<u32>,
    /// Compact scale group of that column; `None` if the unit's group is not stored.
    pub group: Option<u32>,
}

/// The mask bits of one scale group inside a 64-unit block word.
#[inline]
fn group_bits(word: u64, group: usize, granule: usize) -> u64 {
    let shifted = word >> (group * granule);
    if granule == BLOCK {
        shifted
    } else {
        shifted & ((1u64 << granule) - 1)
    }
}

/// Stored scale groups of a block word.
#[inline]
fn groups_in(word: u64, granule: usize) -> u32 {
    if granule == 1 {
        return word.count_ones();
    }
    (0..BLOCK / granule).filter(|&g| group_bits(word, g, granule) != 0).count() as u32
}

/// Where unit `bit` of a block lives in the compact record, from the block's mask word and its
/// active-index entry alone. This is the arithmetic a kernel performs.
#[inline]
pub fn locate(word: u64, entry: AitEntry, bit: usize, kind: PayloadKind) -> Located {
    debug_assert!(bit < BLOCK);
    let g = kind.group_granule();
    let below = word & ((1u64 << bit) - 1);
    // Saturating, so that a corrupt table read from a file yields a wrong index, never a panic;
    // readers bound every index they use.
    let row = ((word >> bit) & 1 == 1).then(|| entry.row_base.saturating_add(below.count_ones()));
    let in_block = bit / g;
    if group_bits(word, in_block, g) == 0 {
        return Located { row, col: None, group: None };
    }
    let before = if g == 1 { below.count_ones() } else { (0..in_block).filter(|&k| group_bits(word, k, g) != 0).count() as u32 };
    let group = entry.group_base.saturating_add(before);
    let col = if kind.col_granule() == 1 { row } else { Some(group.saturating_mul(g as u32).saturating_add((bit % g) as u32)) };
    Located { row, col, group: Some(group) }
}

/// The active-index table of a mask: one entry per 64-unit block and a final entry holding the
/// totals `(live units, stored scale groups)`.
pub fn ait_of(mask: &LiveMask, group_granule: usize) -> Vec<AitEntry> {
    let mut out = Vec::with_capacity(mask.words().len() + 1);
    let mut e = AitEntry::default();
    for &w in mask.words() {
        out.push(e);
        e.row_base += w.count_ones();
        e.group_base += groups_in(w, group_granule);
    }
    out.push(e);
    out
}

/// How one expert is compacted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrunePlan {
    kind: PayloadKind,
    geom: FfnGeom,
    mask: LiveMask,
    n_live: usize,
    n_groups: usize,
}

impl PrunePlan {
    pub fn new(kind: PayloadKind, geom: FfnGeom, mask: LiveMask) -> Result<PrunePlan> {
        geom.validate(kind)?;
        if mask.hidden() != geom.hidden {
            return Err(PruneError::invalid(format!("mask of {} units for an expert of {}", mask.hidden(), geom.hidden)));
        }
        let g = kind.group_granule();
        let n_groups = (0..geom.hidden / g).filter(|&gi| mask.bits().any_in(gi * g, g)).count();
        Ok(PrunePlan { kind, geom, n_live: mask.n_live(), n_groups, mask })
    }

    /// The plan that drops nothing.
    pub fn dense(kind: PayloadKind, geom: FfnGeom) -> Result<PrunePlan> {
        PrunePlan::new(kind, geom, LiveMask::all_live(geom.hidden))
    }

    pub fn kind(&self) -> PayloadKind {
        self.kind
    }

    pub fn geom(&self) -> FfnGeom {
        self.geom
    }

    pub fn mask(&self) -> &LiveMask {
        &self.mask
    }

    /// Hidden units that keep an `up_proj` row.
    pub fn n_live(&self) -> usize {
        self.n_live
    }

    pub fn n_dead(&self) -> usize {
        self.geom.hidden - self.n_live
    }

    /// Stored scale groups of `down_proj`.
    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Stored `down_proj` columns.
    pub fn n_cols(&self) -> usize {
        if self.kind.col_granule() == 1 {
            self.n_live
        } else {
            self.kind.group_granule() * self.n_groups
        }
    }

    /// Dead units that keep a (zero-fed) `down_proj` column because codes are stored in whole
    /// groups and their group is stored. Always zero for the raw kinds and for `MXFP4`.
    pub fn n_dead_cols_kept(&self) -> usize {
        self.n_cols() - self.n_live
    }

    pub fn is_dense(&self) -> bool {
        self.n_live == self.geom.hidden
    }

    pub fn is_empty(&self) -> bool {
        self.n_live == 0
    }

    /// True if no stored scale group has lost a unit. A kernel then needs neither the mask nor
    /// the index table: the compact record is an ordinary record of `n_live` hidden units.
    pub fn is_aligned(&self) -> bool {
        self.n_live == self.kind.group_granule() * self.n_groups
    }

    /// `(compact row, hidden unit)` for every live unit.
    pub fn rows(&self) -> Vec<(usize, usize)> {
        self.mask.iter_live().enumerate().collect()
    }

    /// `(compact group, original group)` for every stored scale group.
    pub fn groups(&self) -> Vec<(usize, usize)> {
        let g = self.kind.group_granule();
        (0..self.geom.hidden / g).filter(|&gi| self.mask.bits().any_in(gi * g, g)).enumerate().collect()
    }

    /// `(compact column, hidden unit)` for every stored `down_proj` column.
    pub fn cols(&self) -> Vec<(usize, usize)> {
        if self.kind.col_granule() == 1 {
            return self.rows();
        }
        let g = self.kind.group_granule();
        self.groups().into_iter().flat_map(|(k, gi)| (0..g).map(move |i| (k * g + i, gi * g + i))).collect()
    }

    /// The stored scale group of every stored `down_proj` column.
    pub fn group_of_col(&self) -> Vec<u32> {
        let g = self.kind.group_granule();
        let mut compact = vec![0u32; self.geom.hidden / g];
        for (k, gi) in self.groups() {
            compact[gi] = k as u32;
        }
        self.cols().into_iter().map(|(_, unit)| compact[unit / g]).collect()
    }

    /// Compact `down_proj` column of a hidden unit, if it has one.
    pub fn col_of_unit(&self, unit: usize) -> Option<usize> {
        let l = locate(self.mask.words()[unit / BLOCK], self.ait()[unit / BLOCK], unit % BLOCK, self.kind);
        l.col.map(|c| c as usize)
    }

    /// What compaction moves, as `(compact, dense)` index pairs.
    pub fn moves(&self) -> Moves {
        Moves { rows: self.rows(), cols: self.cols(), groups: self.groups() }
    }

    pub fn ait(&self) -> Vec<AitEntry> {
        ait_of(&self.mask, self.kind.group_granule())
    }

    pub fn dense_layout(&self) -> Result<RecordLayout> {
        RecordLayout::dense(self.kind, self.geom)
    }

    pub fn compact_layout(&self) -> Result<RecordLayout> {
        RecordLayout::compact(self.kind, self.geom, self.n_live, self.n_groups)
    }

    /// Bytes of the dense record minus bytes of the compact one.
    pub fn record_bytes_saved(&self) -> Result<usize> {
        Ok(self.dense_layout()?.bytes.saturating_sub(self.compact_layout()?.bytes))
    }
}

/// The lossless mask of a column scan: a unit is dead when its `down_proj` column is exactly
/// zero, and, for kinds that mix units before `down_proj` (`W25Q2`), when every column of its
/// 64-unit block is.
pub fn lossless_mask(kind: PayloadKind, scan: &ColumnScan) -> LiveMask {
    LiveMask::from_dead(&scan.zero).close_over_groups(kind.unit_granule())
}

/// The lossy mask of a column scan: a unit is dead when no weight of its `down_proj` column
/// exceeds `epsilon` in magnitude. `scan` must carry `max_abs` for an `epsilon` above zero; with
/// `epsilon = 0` this is [`lossless_mask`].
pub fn epsilon_mask(kind: PayloadKind, scan: &ColumnScan, epsilon: f32) -> Result<LiveMask> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(PruneError::invalid(format!("epsilon {epsilon} is not a finite non-negative number")));
    }
    if epsilon == 0.0 {
        return Ok(lossless_mask(kind, scan));
    }
    let max_abs = scan.max_abs.as_ref().ok_or_else(|| PruneError::invalid("the column scan was made without magnitudes"))?;
    let mut dead = Bits::zeros(max_abs.len());
    for (c, &m) in max_abs.iter().enumerate() {
        dead.set(c, m <= epsilon);
    }
    Ok(LiveMask::from_dead(&dead).close_over_groups(kind.unit_granule()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{scan_columns, Int4Dense};

    fn plan(kind: PayloadKind, hidden: usize, dead: impl IntoIterator<Item = usize>) -> PrunePlan {
        let geom = FfnGeom::new(hidden, 64, 16);
        PrunePlan::new(kind, geom, LiveMask::from_dead_indices(hidden, dead)).unwrap()
    }

    fn ait(pairs: &[(u32, u32)]) -> Vec<AitEntry> {
        pairs.iter().map(|&(row_base, group_base)| AitEntry { row_base, group_base }).collect()
    }

    #[test]
    fn raw_kinds_drop_columns_one_by_one() {
        let p = plan(PayloadKind::RawF16, 128, [0, 5, 64, 127]);
        assert_eq!((p.n_live(), p.n_groups(), p.n_cols(), p.n_dead_cols_kept()), (124, 124, 124, 0));
        assert!(p.is_aligned(), "a raw column is its own group: nothing is ever ragged");
        assert_eq!(p.col_of_unit(5), None);
        assert_eq!(p.col_of_unit(6), Some(4));
        assert_eq!(p.col_of_unit(126), Some(123));
        assert_eq!(p.rows()[..3], [(0, 1), (1, 2), (2, 3)]);
        assert_eq!(p.cols(), p.rows());
        // Rows, columns and groups coincide for a granule of one.
        assert_eq!(p.ait(), ait(&[(0, 0), (62, 62), (124, 124)]));
    }

    #[test]
    fn mxfp4_drops_columns_one_by_one_and_scales_a_whole_group_at_a_time() {
        // 32-unit groups: group 0 fully dead, group 1 one unit dead, group 3 fully dead.
        let p = plan(PayloadKind::Mxfp4, 128, (0..32).chain([40]).chain(96..128));
        assert_eq!((p.n_live(), p.n_groups(), p.n_cols(), p.n_dead_cols_kept()), (63, 2, 63, 0));
        assert!(!p.is_aligned(), "group 1 has lost a unit");
        assert_eq!(p.groups(), vec![(0, 1), (1, 2)]);
        assert_eq!(p.col_of_unit(3), None, "group 0 is gone");
        assert_eq!(p.col_of_unit(40), None, "a dead unit has no column, whatever its group");
        assert_eq!((p.col_of_unit(39), p.col_of_unit(41), p.col_of_unit(64)), (Some(7), Some(8), Some(31)));
        assert_eq!(p.ait(), ait(&[(0, 0), (31, 1), (63, 2)]));
        // Columns 0..31 are the 31 live units of group 1, columns 31..63 the 32 of group 2.
        let map = p.group_of_col();
        assert_eq!(map.len(), 63);
        assert!(map[..31].iter().all(|&g| g == 0) && map[31..].iter().all(|&g| g == 1));
        // Whole groups only: aligned.
        let p = plan(PayloadKind::Mxfp4, 128, (0..32).chain(96..128));
        assert_eq!((p.n_live(), p.n_groups(), p.n_cols(), p.is_aligned()), (64, 2, 64, true));
    }

    #[test]
    fn group_kinds_drop_columns_a_whole_group_at_a_time() {
        // INT4: the same mask keeps the column of the dead unit 40, fed +0.
        let p = plan(PayloadKind::Int4G32T16, 128, (0..32).chain([40]).chain(96..128));
        assert_eq!((p.n_live(), p.n_groups(), p.n_cols(), p.n_dead_cols_kept()), (63, 2, 64, 1));
        assert_eq!(p.col_of_unit(3), None, "group 0 is gone");
        assert_eq!(p.col_of_unit(40), Some(8), "a dead unit of a stored group keeps its column");
        assert_eq!(p.col_of_unit(64), Some(32));
        assert_eq!(p.cols().len(), 64);
        assert_eq!(p.cols()[8], (8, 40));
        assert_eq!(p.ait(), ait(&[(0, 0), (31, 1), (63, 2)]));
        // 64-unit groups: only a fully dead block goes.
        let p = plan(PayloadKind::W25Q2, 192, (0..64).chain([70]));
        assert_eq!((p.n_live(), p.n_groups(), p.n_cols(), p.is_aligned()), (127, 2, 128, false));
        assert_eq!(p.groups(), vec![(0, 1), (1, 2)]);
        assert_eq!(p.col_of_unit(70), Some(6));
        assert_eq!(p.group_of_col()[..64], [0u32; 64]);
    }

    #[test]
    fn locate_agrees_with_the_plan_for_every_unit_and_kind() {
        // A mask with every situation: dead groups, dead blocks, scattered units, a full block.
        let dead: Vec<usize> = (0..32).chain([33, 34, 63]).chain(64..128).chain([130, 200, 255]).chain(256..300).collect();
        for kind in [PayloadKind::RawBf16, PayloadKind::Int4G32T16, PayloadKind::Mxfp4, PayloadKind::W25Q2] {
            let p = PrunePlan::new(kind, FfnGeom::new(320, 64, 16), LiveMask::from_dead_indices(320, dead.clone())).unwrap();
            let (ait, g) = (p.ait(), kind.group_granule());
            let rows: std::collections::HashMap<usize, usize> = p.rows().into_iter().map(|(r, u)| (u, r)).collect();
            let cols: std::collections::HashMap<usize, usize> = p.cols().into_iter().map(|(c, u)| (u, c)).collect();
            let groups: std::collections::HashMap<usize, usize> = p.groups().into_iter().map(|(k, gi)| (gi, k)).collect();
            let map = p.group_of_col();
            for unit in 0..320 {
                let l = locate(p.mask().words()[unit / 64], ait[unit / 64], unit % 64, kind);
                assert_eq!(l.row.map(|r| r as usize), rows.get(&unit).copied(), "{kind} row of unit {unit}");
                assert_eq!(l.col.map(|c| c as usize), cols.get(&unit).copied(), "{kind} column of unit {unit}");
                assert_eq!(l.group.map(|k| k as usize), groups.get(&(unit / g)).copied(), "{kind} group of unit {unit}");
                if let (Some(c), Some(k)) = (l.col, l.group) {
                    assert_eq!(map[c as usize], k, "{kind}: the column map agrees with locate at unit {unit}");
                }
                assert_eq!(l.col.map(|c| c as usize), p.col_of_unit(unit));
            }
            let last = ait.last().unwrap();
            assert_eq!((last.row_base as usize, last.group_base as usize), (p.n_live(), p.n_groups()), "{kind} totals");
            assert_eq!(ait.len(), 320 / 64 + 1);
            assert_eq!(p.cols().len(), p.n_cols(), "{kind}");
            let m = p.moves();
            assert_eq!((m.rows.len(), m.cols.len(), m.groups.len()), (p.n_live(), p.n_cols(), p.n_groups()));
            assert_eq!(m.reversed().reversed(), m);
        }
    }

    #[test]
    fn a_partial_last_block_is_handled_for_raw_kinds() {
        let p = plan(PayloadKind::RawF32, 100, [99, 64]);
        assert_eq!((p.n_live(), p.n_cols()), (98, 98));
        let ait = p.ait();
        assert_eq!(ait.len(), 3);
        assert_eq!(locate(p.mask().words()[1], ait[1], 98 - 64, PayloadKind::RawF32), Located { row: Some(97), col: Some(97), group: Some(97) });
        assert_eq!(locate(p.mask().words()[1], ait[1], 99 - 64, PayloadKind::RawF32), Located::default());
    }

    #[test]
    fn dense_and_empty_plans() {
        let d = PrunePlan::dense(PayloadKind::W25Q2, FfnGeom::NEMOCHONK_EXPERT).unwrap();
        assert!(d.is_dense() && !d.is_empty() && d.is_aligned());
        assert_eq!(d.record_bytes_saved().unwrap(), 0);
        assert_eq!(d.compact_layout().unwrap(), d.dense_layout().unwrap());
        let e = PrunePlan::new(PayloadKind::W25Q2, FfnGeom::NEMOCHONK_EXPERT, LiveMask::none_live(4096)).unwrap();
        assert!(e.is_empty() && e.is_aligned());
        assert_eq!((e.n_cols(), e.n_groups(), e.compact_layout().unwrap().bytes), (0, 0, 0));
        assert_eq!(e.record_bytes_saved().unwrap(), 1_769_472);
        assert!(PrunePlan::new(PayloadKind::W25Q2, FfnGeom::NEMOCHONK_EXPERT, LiveMask::all_live(64)).is_err());
        // The reference expert with 37 scattered dead units, as the checkpoint has them: 37 rows
        // and 37 columns less, every scale group still stored.
        let p = PrunePlan::new(PayloadKind::Mxfp4, FfnGeom::NEMOCHONK_EXPERT, LiveMask::from_dead_indices(4096, (0..37).map(|i| i * 101))).unwrap();
        assert_eq!((p.n_live(), p.n_cols(), p.n_groups()), (4059, 4059, 128));
        assert_eq!(p.record_bytes_saved().unwrap(), 37 * 384 + 6 * 128 + 768 * 18);
    }

    #[test]
    fn masks_from_scans() {
        let mut zero = Bits::zeros(128);
        for c in (0..64).chain([70]) {
            zero.set(c, true);
        }
        let max_abs: Vec<f32> = (0..128)
            .map(|c| {
                if zero.get(c) {
                    0.0
                } else if c == 100 {
                    1e-4
                } else {
                    0.5
                }
            })
            .collect();
        let scan = ColumnScan { zero, nonfinite: Bits::zeros(128), max_abs: Some(max_abs) };
        // Unit-granular kinds take every zero column; W25 takes whole 64-unit blocks only.
        assert_eq!(lossless_mask(PayloadKind::Mxfp4, &scan).n_dead(), 65);
        assert_eq!(lossless_mask(PayloadKind::W25Q2, &scan).iter_dead().collect::<Vec<_>>(), (0..64).collect::<Vec<_>>());
        assert_eq!(epsilon_mask(PayloadKind::Mxfp4, &scan, 0.0).unwrap(), lossless_mask(PayloadKind::Mxfp4, &scan));
        assert_eq!(epsilon_mask(PayloadKind::Mxfp4, &scan, 1e-3).unwrap().n_dead(), 66);
        assert!(epsilon_mask(PayloadKind::Mxfp4, &scan, -1.0).is_err() && epsilon_mask(PayloadKind::Mxfp4, &scan, f32::NAN).is_err());
        let no_mag = ColumnScan { max_abs: None, ..scan };
        assert!(epsilon_mask(PayloadKind::Mxfp4, &no_mag, 0.1).is_err());
    }

    #[test]
    fn no_epsilon_calls_a_non_finite_column_dead() {
        // The magnitude of such a column is +Inf, which an infinite epsilon would not tell from a small one.
        let mut nonfinite = Bits::zeros(64);
        nonfinite.set(9, true);
        let max_abs: Vec<f32> = (0..64).map(|c| if c == 9 { f32::INFINITY } else { 1e30 }).collect();
        let scan = ColumnScan { zero: Bits::zeros(64), nonfinite, max_abs: Some(max_abs) };
        assert!(matches!(epsilon_mask(PayloadKind::RawF32, &scan, f32::INFINITY), Err(PruneError::Invalid(_))));
        assert_eq!(epsilon_mask(PayloadKind::RawF32, &scan, f32::MAX).unwrap().iter_live().collect::<Vec<_>>(), [9]);
    }

    #[test]
    fn an_epsilon_of_zero_is_the_exact_criterion_under_a_zero_scale_too() {
        // [16 rows, 64 columns] of INT4 codes 5 over zero points 0: group 0 is scaled by 1 and group 1 by
        // ±0. The products of group 1 are zero and its codes are not, so its columns are not stored zeros.
        let mut m = Int4Dense::zeros(16, 64);
        m.codes.fill(5);
        for r in 0..16 {
            m.scale[2 * r] = 0x3F80;
            m.scale[2 * r + 1] = if r % 2 == 0 { 0x8000 } else { 0 };
        }
        let kind = PayloadKind::Int4G32T16;
        let scan = scan_columns(kind, &m.pack(), None, 16, 64, true).unwrap();
        assert_eq!((scan.zero.count_ones(), &scan.max_abs.as_ref().unwrap()[32..]), (0, &[0.0f32; 32][..]));
        for zero in [0.0, -0.0] {
            assert_eq!(epsilon_mask(kind, &scan, zero).unwrap(), lossless_mask(kind, &scan), "what the record check then accepts");
        }
        // Any epsilon above zero is about magnitudes, and takes the group.
        assert_eq!(epsilon_mask(kind, &scan, f32::MIN_POSITIVE).unwrap().iter_dead().collect::<Vec<_>>(), (32..64).collect::<Vec<_>>());
    }
}

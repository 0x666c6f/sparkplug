//! What to do with the units a criterion calls dead: at which granularity to remove them, and
//! when an expert is better left alone.
use crate::bits::LiveMask;
use crate::error::Result;
use crate::mask::{ait_stride, mask_stride};
use crate::payload::{FfnGeom, PayloadKind};
use crate::plan::PrunePlan;

/// How finely dead units are removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Granularity {
    /// Every dead unit loses its `up_proj` row and, where columns are stored one by one (raw
    /// kinds, `MXFP4`), its `down_proj` column; a scale group goes when all of its units are
    /// dead. Saves the most. An expert left with a scale group that has lost some of its units
    /// needs its mask and index table at run time (to find where each group starts, or which
    /// column a row feeds), so an expert for which that index costs more than the scattered units
    /// save is pruned aligned instead.
    Unit,
    /// Only whole dead scale groups are removed, rows and columns together. The compact record is
    /// an ordinary record of fewer hidden units: a kernel needs one number per expert, its live
    /// count, and the mask and index table are never read on the hot path.
    Aligned,
}

impl Granularity {
    pub const ALL: [Granularity; 2] = [Granularity::Unit, Granularity::Aligned];

    pub fn name(self) -> &'static str {
        match self {
            Granularity::Unit => "unit",
            Granularity::Aligned => "aligned",
        }
    }

    pub fn parse(s: &str) -> Option<Granularity> {
        Granularity::ALL.into_iter().find(|g| g.name() == s)
    }

    /// The mask this granularity removes, given the units that are dead.
    pub fn restrict(self, kind: PayloadKind, dead: &LiveMask) -> LiveMask {
        match self {
            Granularity::Unit => dead.clone(),
            Granularity::Aligned => dead.close_over_groups(kind.group_granule()),
        }
    }
}

/// Bytes of index a kernel reads per visit of an expert: nothing when every stored scale group
/// is whole ([`PrunePlan::is_aligned`]), else the expert's mask row and index-table row.
pub fn hot_index_bytes(plan: &PrunePlan) -> usize {
    if plan.is_aligned() {
        0
    } else {
        mask_stride(plan.geom().hidden) + ait_stride(plan.geom().hidden)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    pub granularity: Granularity,
    /// An expert is pruned only if it then streams at least this many bytes fewer per visit,
    /// index included. Below that it is stored dense.
    pub min_gain_bytes: usize,
    /// Remove every dead unit the granularity allows, whatever its index costs. The masks are
    /// then the census itself: for a masks-only pack whose masks another repack takes over and
    /// prices again in its own payload kind ([`crate::pipeline::MaskSource::Pack`]).
    pub census: bool,
}

impl Default for Policy {
    fn default() -> Policy {
        Policy { granularity: Granularity::Unit, min_gain_bytes: 1, census: false }
    }
}

/// What the policy decided for one expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub plan: PrunePlan,
    /// Bytes the compact record is smaller than the dense one.
    pub record_bytes_saved: usize,
    /// Bytes of mask and index table the kernel reads per visit.
    pub index_bytes: usize,
}

impl Decision {
    /// Bytes one visit of the expert stops streaming. Never negative for a priced plan; a
    /// census plan can cost more index than it saves.
    pub fn net_bytes(&self) -> i64 {
        self.record_bytes_saved as i64 - self.index_bytes as i64
    }
}

impl Policy {
    /// The plan for an expert of `kind` whose dead units are the clear bits of `dead`.
    ///
    /// At unit granularity the aligned plan is priced too, and wins when it streams no more
    /// bytes per visit: a few scattered dead units can save less than the mask and index table
    /// they make the kernel read, most easily where rows are tiled or padded.
    pub fn decide(&self, kind: PayloadKind, geom: FfnGeom, dead: &LiveMask) -> Result<Decision> {
        if self.census {
            let plan = PrunePlan::new(kind, geom, self.granularity.restrict(kind, dead))?;
            let (record_bytes_saved, index_bytes) = (plan.record_bytes_saved()?, hot_index_bytes(&plan));
            return Ok(Decision { plan, record_bytes_saved, index_bytes });
        }
        let aligned = self.price(kind, geom, Granularity::Aligned.restrict(kind, dead))?;
        if self.granularity == Granularity::Aligned {
            return Ok(aligned);
        }
        let unit = self.price(kind, geom, dead.clone())?;
        Ok(if unit.net_bytes() > aligned.net_bytes() { unit } else { aligned })
    }

    fn price(&self, kind: PayloadKind, geom: FfnGeom, mask: LiveMask) -> Result<Decision> {
        let plan = PrunePlan::new(kind, geom, mask)?;
        let record_bytes_saved = plan.record_bytes_saved()?;
        let index_bytes = hot_index_bytes(&plan);
        // The bar is whatever the caller says it is: compared with the gain, and not added to anything.
        let gain = record_bytes_saved.checked_sub(index_bytes);
        if plan.is_dense() || gain.is_none_or(|gain| gain < self.min_gain_bytes) {
            return Ok(Decision { plan: PrunePlan::dense(kind, geom)?, record_bytes_saved: 0, index_bytes: 0 });
        }
        Ok(Decision { plan, record_bytes_saved, index_bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: FfnGeom = FfnGeom::NEMOCHONK_EXPERT;
    /// Mask row and index-table row of a 4,096-unit expert.
    const INDEX: usize = 512 + 640;

    fn dead(units: impl IntoIterator<Item = usize>) -> LiveMask {
        LiveMask::from_dead_indices(4096, units)
    }

    #[test]
    fn unit_granularity_removes_every_dead_row_and_what_columns_the_kind_allows() {
        let p = Policy::default();
        // MXFP4: a row is 384 + 24 B, a column 384 B, the scales of a 32-unit group 768 B.
        // Group 0 and five scattered units: 37 rows, 37 columns, one group of scales.
        let d = p.decide(PayloadKind::Mxfp4, G, &dead((0..32).chain(100..105))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.plan.n_groups()), (4096 - 37, 4096 - 37, 127));
        // Row scales: 37 × 24 = 888 B, of which 768 B come off the padded plane. Columns: 4,059
        // nibbles are 2,030 bytes a row.
        assert_eq!(d.record_bytes_saved, 37 * 384 + 768 + 768 * 18 + 768);
        assert_eq!(d.index_bytes, INDEX, "group 3 has lost five units: the kernel needs the mask and the index table");
        assert_eq!(d.net_bytes(), (d.record_bytes_saved - INDEX) as i64);
        // W25: a row is 192 + 24 B, a 64-column block 768 × 18 B; single columns cannot go.
        let d = p.decide(PayloadKind::W25Q2, G, &dead((64..128).chain(1..9))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.plan.n_groups()), (4096 - 72, 4096 - 64, 63));
        assert_eq!(d.record_bytes_saved, 72 * 216 + 768 * 18 - 64, "minus the padding of the row scales to 128 B");
        // Raw: 2 B per element in the row and in the column, and never an index.
        let d = p.decide(PayloadKind::RawBf16, G, &dead([7, 9, 4000])).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.index_bytes), (4093, 4093, 0));
        assert_eq!(d.record_bytes_saved, 3 * 768 * 2 * 2);
    }

    #[test]
    fn unit_granularity_falls_back_to_aligned_when_the_index_costs_more() {
        let p = Policy::default();
        // One scattered dead unit beside a dead block: its 216 B do not pay for 1,152 B of index.
        let d = p.decide(PayloadKind::W25Q2, G, &dead((64..128).chain([5]))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.index_bytes), (4032, 4032, 0));
        assert_eq!(d.record_bytes_saved, 64 * 216 + 768 * 18);
        // One scattered MXFP4 unit beside a dead group: 33 live rows less would leave 4,063 columns,
        // an odd count that frees no column byte, and 384 B of row for 1,152 B of index. Aligned.
        let d = p.decide(PayloadKind::Mxfp4, G, &dead((0..32).chain([100]))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.index_bytes), (4064, 4064, 0));
        assert!(d.plan.is_aligned());
        // Two are worth it: 2 × 384 B of rows and 768 B of columns against the index.
        let d = p.decide(PayloadKind::Mxfp4, G, &dead((0..32).chain([100, 101]))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.index_bytes), (4062, 4062, INDEX));
        // INT4 rows are stored in 16-row tiles: 3 scattered rows free no tile.
        let g = FfnGeom::new(256, 64, 32);
        let d = p.decide(PayloadKind::Int4G32T16, g, &LiveMask::from_dead_indices(256, (0..96).chain([100, 101, 110]))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.index_bytes), (160, 160, 0));
    }

    #[test]
    fn aligned_granularity_keeps_rows_and_columns_together() {
        let p = Policy { granularity: Granularity::Aligned, ..Policy::default() };
        let d = p.decide(PayloadKind::Mxfp4, G, &dead((0..32).chain([100, 101, 102]))).unwrap();
        assert_eq!((d.plan.n_live(), d.plan.n_cols(), d.plan.n_groups(), d.index_bytes), (4096 - 32, 4096 - 32, 127, 0));
        assert_eq!(d.record_bytes_saved, 32 * 408 + 768 * 17);
        // W25 groups are 64 wide: a dead 32-group alone removes nothing.
        let d = p.decide(PayloadKind::W25Q2, G, &dead(0..32)).unwrap();
        assert!(d.plan.is_dense());
        assert_eq!(Granularity::Aligned.restrict(PayloadKind::RawF16, &dead([7])).n_dead(), 1, "raw columns are their own group");
        assert_eq!(Granularity::Aligned.restrict(PayloadKind::Mxfp4, &dead((0..32).chain([40]))).n_dead(), 32);
    }

    #[test]
    fn an_expert_that_would_not_gain_stays_dense() {
        let p = Policy::default();
        // One dead unit of MXFP4: 384 B of row codes (its 24 B of scales vanish in the padding, its
        // column in the odd nibble) against 1,152 B of mask and index table. Nothing gained.
        let d = p.decide(PayloadKind::Mxfp4, G, &dead([10])).unwrap();
        assert!(d.plan.is_dense());
        assert_eq!((d.record_bytes_saved, d.index_bytes, d.net_bytes()), (0, 0, 0));
        // Two are worth it: 2 × 384 B of rows and one byte in each of the 768 rows of down_proj.
        let d = p.decide(PayloadKind::Mxfp4, G, &dead([10, 2000])).unwrap();
        assert_eq!((d.plan.n_dead(), d.record_bytes_saved, d.net_bytes()), (2, 1536, 384));
        // A higher bar keeps it dense again.
        let strict = Policy { min_gain_bytes: 4096, ..p };
        assert!(strict.decide(PayloadKind::Mxfp4, G, &dead([10, 2000])).unwrap().plan.is_dense());
        assert!(p.decide(PayloadKind::Mxfp4, G, &LiveMask::all_live(4096)).unwrap().plan.is_dense());
        // W25 rows alone: 216 B each, five do not pay for the index, six do.
        assert!(p.decide(PayloadKind::W25Q2, G, &dead([1, 2, 3, 4, 5])).unwrap().plan.is_dense());
        assert_eq!(p.decide(PayloadKind::W25Q2, G, &dead([1, 2, 3, 4, 5, 6])).unwrap().net_bytes(), 6 * 192 + 128 - INDEX as i64);
        assert_eq!(hot_index_bytes(&PrunePlan::dense(PayloadKind::Mxfp4, G).unwrap()), 0);
        assert_eq!((Granularity::parse("aligned"), Granularity::parse("x")), (Some(Granularity::Aligned), None));
    }

    #[test]
    fn a_bar_is_met_to_the_byte_and_one_out_of_reach_keeps_every_expert_dense() {
        // Two scattered MXFP4 units gain 384 B a visit: that much meets the bar, and a byte more does not.
        let at = |min_gain_bytes| Policy { min_gain_bytes, ..Policy::default() }.decide(PayloadKind::Mxfp4, G, &dead([10, 2000])).unwrap();
        assert_eq!((at(384).net_bytes(), at(384).plan.n_dead(), at(385).plan.n_dead()), (384, 2, 0));
        // At the top of the range the index does not fit on top of the bar. A sum that wraps would make
        // the highest bar the lowest one.
        for min_gain_bytes in [usize::MAX, usize::MAX - INDEX + 1, usize::MAX - INDEX] {
            for granularity in Granularity::ALL {
                for kind in PayloadKind::ALL {
                    let p = Policy { granularity, min_gain_bytes, census: false };
                    let d = p.decide(kind, G, &dead((0..64).chain([100, 101, 2000]))).unwrap();
                    assert!(d.plan.is_dense() && d.net_bytes() == 0, "{kind}, {min_gain_bytes}: {} units dropped", d.plan.n_dead());
                }
            }
        }
    }

    #[test]
    fn a_census_keeps_every_dead_unit_whatever_it_costs() {
        // The single unit that a priced plan leaves alone: a census records it, at a net loss a
        // repack in another kind is free to price differently.
        let census = Policy { census: true, ..Policy::default() };
        let d = census.decide(PayloadKind::Mxfp4, G, &dead([10])).unwrap();
        assert_eq!((d.plan.n_dead(), d.record_bytes_saved, d.index_bytes, d.net_bytes()), (1, 384, INDEX, 384 - INDEX as i64));
        // An aligned census keeps whole dead groups only.
        let aligned = Policy { granularity: Granularity::Aligned, census: true, ..Policy::default() };
        let d = aligned.decide(PayloadKind::Mxfp4, G, &dead((0..32).chain([100]))).unwrap();
        assert_eq!((d.plan.n_dead(), d.index_bytes), (32, 0));
    }
}

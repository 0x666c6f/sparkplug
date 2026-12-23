//! The repacker: dense expert record → compact record and back, plus the two checks that decide
//! what a mask is allowed to do to a payload.
use crate::bits::{Bits, LiveMask};
use crate::codec::{scan_record_columns, scan_record_rows, transfer, ColumnScan};
use crate::error::{PruneError, Result};
use crate::payload::{PayloadKind, RecordLayout};
use crate::plan::{epsilon_mask, lossless_mask, PrunePlan};

/// What the weights of one dense record say about its hidden units. A repack asks three things of a
/// record, and one pass over it answers them all: which units are dead, whether a plan is lossless,
/// and whether it can be carried out.
pub(crate) struct UnitScan {
    kind: PayloadKind,
    columns: ColumnScan,
    /// Units of a gated expert with an Inf or NaN weight in their `up_proj` or `gate_proj` row. Nothing
    /// clamps their activation, which is then not finite for any input: `0 · NaN` is in every output of
    /// the dense record, and dropping such a unit takes it out. `None` for the clamped ReLU² of a
    /// routed expert, which is finite whatever its row holds.
    unbounded: Option<Bits>,
}

impl UnitScan {
    /// Scans a whole record. `max_abs`: also what an epsilon above zero is compared with.
    pub fn of(record: &[u8], layout: &RecordLayout, max_abs: bool) -> Result<UnitScan> {
        let columns = scan_record_columns(record, layout, max_abs)?;
        let unbounded = if layout.geom.gated { scan_record_rows(record, layout)?.into_iter().map(|rows| rows.nonfinite).reduce(|a, b| a.or(&b)) } else { None };
        Ok(UnitScan { kind: layout.kind, columns, unbounded })
    }

    /// The mask that the record gives itself: without the units that [`lossless_mask`] calls dead, or
    /// [`epsilon_mask`] with an epsilon. A unit whose activation is not finite is never one of them.
    pub fn live_mask(&self, epsilon: Option<f32>) -> Result<LiveMask> {
        let live = match epsilon {
            Some(epsilon) => epsilon_mask(self.kind, &self.columns, epsilon)?,
            None => lossless_mask(self.kind, &self.columns),
        };
        Ok(match &self.unbounded {
            Some(units) => LiveMask::from_live(live.bits().or(units)),
            None => live,
        })
    }

    /// [`check_lossless`] on the record that was scanned.
    pub fn check_lossless(&self, plan: &PrunePlan) -> Result<()> {
        let granule = plan.kind().unit_granule();
        for block in 0..plan.geom().hidden / granule {
            let (start, bits) = (block * granule, plan.mask().bits());
            if bits.all_in(start, granule) {
                continue;
            }
            if granule > 1 && bits.any_in(start, granule) {
                return Err(PruneError::NotLossless(format!(
                    "units {start}..{} are rotated together by {}: dropping some of them changes every column of the block",
                    start + granule,
                    plan.kind()
                )));
            }
            if let Some(unit) = (start..start + granule).find(|&u| !bits.get(u) && !self.columns.zero.get(u)) {
                return Err(PruneError::NotLossless(format!("unit {unit} is dropped but its down_proj column is not exactly zero")));
            }
        }
        match self.unbounded.as_ref().and_then(|units| plan.mask().bits().not().and(units).iter_ones().next()) {
            Some(unit) => Err(PruneError::NotLossless(format!("unit {unit} is dropped but its activation is not finite: a row of it holds Inf or NaN"))),
            None => Ok(()),
        }
    }

    /// [`check_droppable`] on the record that was scanned.
    pub fn check_droppable(&self, plan: &PrunePlan) -> Result<()> {
        let mut dropped = Bits::ones(plan.geom().hidden);
        for (_, unit) in plan.cols() {
            dropped.set(unit, false);
        }
        match dropped.and(&self.columns.nonfinite).iter_ones().next() {
            Some(unit) => Err(PruneError::invalid(format!("down_proj column {unit} holds non-finite weights and cannot be dropped"))),
            None => Ok(()),
        }
    }
}

/// Checks that `plan` is lossless for this record: every unit it drops has an exactly-zero
/// `down_proj` column and, in a gated expert, no Inf or NaN in its rows; and for kinds that rotate
/// the hidden activations every unit of a block is dropped together and the block's columns are all
/// zero.
///
/// When this holds, the pruned expert computes bit for bit what the dense record computes
/// (docs/V2_DEAD_NEURON_PRUNING.md §4).
pub fn check_lossless(record: &[u8], plan: &PrunePlan) -> Result<()> {
    UnitScan::of(record, &plan.dense_layout()?, false)?.check_lossless(plan)
}

/// Checks the one condition compaction itself needs, whatever the mask: a dropped `down_proj`
/// column holds no Inf or NaN weight. Such a weight would turn the `+0` activation it is fed
/// into a NaN in the dense record, and dropping the column would silently remove that NaN.
pub fn check_droppable(record: &[u8], plan: &PrunePlan) -> Result<()> {
    let dense = plan.dense_layout()?;
    if plan.n_cols() == dense.n_cols {
        return Ok(());
    }
    UnitScan { kind: dense.kind, columns: scan_record_columns(record, &dense, false)?, unbounded: None }.check_droppable(plan)
}

/// Compacts a dense record: the `up_proj` (and `gate_proj`) rows of the live units in order, then
/// the stored `down_proj` columns and scale groups in order. Codes and scales are copied, never
/// recomputed.
pub fn compact(record: &[u8], plan: &PrunePlan) -> Result<Vec<u8>> {
    check_droppable(record, plan)?;
    compact_checked(record, plan)
}

/// [`compact`] of a record that [`check_droppable`] has passed with this plan.
pub(crate) fn compact_checked(record: &[u8], plan: &PrunePlan) -> Result<Vec<u8>> {
    let (dense, small) = (plan.dense_layout()?, plan.compact_layout()?);
    if plan.is_dense() && dense == small && record.len() >= dense.bytes {
        return Ok(record[..dense.bytes].to_vec());
    }
    transfer(record, &dense, &small, &plan.moves())
}

/// Rebuilds a dense record from a compact one. Dropped rows, columns and scale groups come back
/// as stored zeros, so the result is the *masked* expert in dense form: every live unit and every
/// stored column is byte-identical to the original, and the dropped units compute `+0`.
pub fn expand(compact: &[u8], plan: &PrunePlan) -> Result<Vec<u8>> {
    transfer(compact, &plan.compact_layout()?, &plan.dense_layout()?, &plan.moves().reversed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_record, scan_record_rows};
    use crate::eval::{DenseExpert, FfnSpec, Parity, PrunedExpert};
    use crate::fixture::{input, ExpertFixture, Planted, Rng};
    use crate::payload::FfnGeom;

    fn geom_for(kind: PayloadKind, gated: bool) -> FfnGeom {
        FfnGeom { hidden: 256, d_in: 64, d_out: 32, gated: gated && kind.supports_gate() }
    }

    #[test]
    fn compaction_keeps_every_live_value_and_expansion_restores_the_dense_shape() {
        for kind in PayloadKind::ALL {
            for gated in [false, true] {
                let geom = geom_for(kind, gated);
                let fx = ExpertFixture::generate(kind, geom, 11, &Planted::mixed());
                let plan = PrunePlan::new(kind, geom, fx.lossless_mask().unwrap()).unwrap();
                assert!(plan.n_dead() > 0, "{kind}: the fixture plants dead units");
                check_lossless(&fx.record, &plan).unwrap();
                let small = compact(&fx.record, &plan).unwrap();
                assert_eq!(small.len(), plan.compact_layout().unwrap().bytes);
                assert!(small.len() < fx.record.len(), "{kind}");
                // Every live row and every stored column decodes to the value it had.
                let dense = decode_record(&fx.record, &plan.dense_layout().unwrap(), None).unwrap();
                let packed = decode_record(&small, &plan.compact_layout().unwrap(), Some(&plan.group_of_col())).unwrap();
                assert_eq!((packed.up.rows(), packed.down.cols()), (plan.n_live(), plan.n_cols()), "{kind}");
                for (r, u) in plan.rows() {
                    for c in 0..geom.d_in {
                        assert_eq!(packed.up.value(r, c).to_bits(), dense.up.value(u, c).to_bits(), "{kind} up row {u}");
                        if let (Some(pg), Some(dg)) = (&packed.gate, &dense.gate) {
                            assert_eq!(pg.value(r, c).to_bits(), dg.value(u, c).to_bits(), "{kind} gate row {u}");
                        }
                    }
                }
                for u in 0..geom.hidden {
                    if let Some(col) = plan.col_of_unit(u) {
                        for n in 0..geom.d_out {
                            assert_eq!(packed.down.value(n, col).to_bits(), dense.down.value(n, u).to_bits(), "{kind} down column {u}");
                        }
                    }
                }
                // Expansion: live parts identical, dropped parts stored zeros.
                let back = expand(&small, &plan).unwrap();
                assert_eq!(back.len(), fx.record.len());
                let again = decode_record(&back, &plan.dense_layout().unwrap(), None).unwrap();
                let zero_rows = scan_record_rows(&back, &plan.dense_layout().unwrap()).unwrap();
                for u in 0..geom.hidden {
                    let live = plan.mask().is_live(u);
                    assert_eq!(zero_rows[0].zero.get(u), !live || fx.zero_rows.contains(&u), "{kind} row {u}");
                    for c in 0..geom.d_in {
                        let want = if live { dense.up.value(u, c) } else { 0.0 };
                        assert_eq!(again.up.value(u, c), want, "{kind} up[{u},{c}]");
                    }
                    for n in 0..geom.d_out {
                        let want = if plan.col_of_unit(u).is_some() { dense.down.value(n, u) } else { 0.0 };
                        assert_eq!(again.down.value(n, u), want, "{kind} down[{n},{u}]");
                    }
                }
                // Compaction is idempotent through expansion.
                assert_eq!(compact(&back, &plan).unwrap(), small, "{kind}");
            }
        }
    }

    #[test]
    fn a_dense_plan_reproduces_the_record_and_an_empty_one_removes_it() {
        for kind in PayloadKind::ALL {
            let geom = geom_for(kind, false);
            let fx = ExpertFixture::generate(kind, geom, 3, &Planted::none());
            let dense = PrunePlan::dense(kind, geom).unwrap();
            let same = compact(&fx.record, &dense).unwrap();
            // Byte-identical where the dense layout is already padded to 128 B (always, here).
            assert_eq!(RecordLayout::dense(kind, geom).unwrap(), RecordLayout::compact(kind, geom, 256, 256 / kind.group_granule()).unwrap());
            assert_eq!(same, fx.record, "{kind}");
            assert_eq!(expand(&same, &dense).unwrap(), fx.record, "{kind}");
            // Dropping everything is only lossless if everything is zero; here it is not.
            let none = PrunePlan::new(kind, geom, LiveMask::none_live(256)).unwrap();
            assert!(matches!(check_lossless(&fx.record, &none), Err(PruneError::NotLossless(_))), "{kind}");
            assert!(compact(&fx.record, &none).unwrap().is_empty());
        }
    }

    #[test]
    fn a_mask_that_drops_a_live_column_is_refused_as_lossless() {
        for kind in PayloadKind::ALL {
            let geom = geom_for(kind, false);
            let fx = ExpertFixture::generate(kind, geom, 5, &Planted::mixed());
            let mut mask = fx.lossless_mask().unwrap();
            // Kill one whole block that is alive in the fixture (unit 128 onwards is never planted).
            for u in 128..192 {
                mask.set_live(u, false);
            }
            let plan = PrunePlan::new(kind, geom, mask).unwrap();
            let err = check_lossless(&fx.record, &plan).unwrap_err();
            assert!(matches!(err, PruneError::NotLossless(_)), "{kind}: {err}");
            // Compaction itself still works: the mask is then a lossy one.
            assert_eq!(compact(&fx.record, &plan).unwrap().len(), plan.compact_layout().unwrap().bytes);
        }
    }

    #[test]
    fn w25_refuses_a_partial_block_even_if_its_units_look_dead() {
        let geom = geom_for(PayloadKind::W25Q2, false);
        let fx = ExpertFixture::generate(PayloadKind::W25Q2, geom, 9, &Planted::mixed());
        let mut mask = fx.lossless_mask().unwrap();
        let dead_block = mask.iter_dead().next().unwrap() / 64;
        mask.set_live(dead_block * 64 + 7, true);
        let plan = PrunePlan::new(PayloadKind::W25Q2, geom, mask).unwrap();
        let err = check_lossless(&fx.record, &plan).unwrap_err();
        assert!(err.to_string().contains("rotated together"), "{err}");
    }

    #[test]
    fn a_gated_unit_is_not_dead_if_a_weight_of_its_rows_is_not_finite() {
        // The column of the unit is exactly zero. But nothing clamps a gated activation: a NaN weight in
        // one of the unit's rows makes it NaN for every input, and `0 · NaN` is in every output of the
        // dense record. To drop the unit would be to change all of them.
        for kind in PayloadKind::ALL.into_iter().filter(|k| k.supports_gate()) {
            let geom = geom_for(kind, true);
            let good = ExpertFixture::generate(kind, geom, 17, &Planted::mixed());
            let plan = PrunePlan::new(kind, geom, good.lossless_mask().unwrap()).unwrap();
            let (dead, live) = (plan.mask().iter_dead().next().unwrap(), plan.mask().iter_live().next().unwrap());
            let x = input(&mut Rng::new(18), geom.d_in);
            let output = |fx: &ExpertFixture| DenseExpert::new(FfnSpec::swiglu(kind, geom).unwrap(), &fx.record).unwrap().forward(&x, 0.5).unwrap();
            assert!(output(&good).iter().all(|y| y.is_finite()), "{kind}");
            for gate in [false, true] {
                let mut fx = good.clone();
                fx.poison_row(dead, gate);
                assert!(output(&fx).iter().all(|y| y.is_nan()), "{kind}: what the dense record computes");
                let e = check_lossless(&fx.record, &plan).unwrap_err();
                assert!(matches!(&e, PruneError::NotLossless(m) if m.contains(&format!("unit {dead} "))), "{kind}: {e}");
                // The record's own mask keeps that unit and drops the others.
                let mask = fx.lossless_mask().unwrap();
                assert!(mask.is_live(dead) && mask.n_dead() == plan.n_dead() - 1, "{kind}: {} units dead", mask.n_dead());
                check_lossless(&fx.record, &PrunePlan::new(kind, geom, mask).unwrap()).unwrap();
                // The same weight in the rows of a live unit is copied like any other.
                let mut fx = good.clone();
                fx.poison_row(live, gate);
                assert_eq!(&fx.lossless_mask().unwrap(), plan.mask(), "{kind}");
                check_lossless(&fx.record, &plan).unwrap();
            }
        }
    }

    #[test]
    fn a_clamped_unit_is_dead_whatever_its_row_holds() {
        // The clamped ReLU² of a routed expert is finite for every row and every input, so a zero column is
        // all it takes.
        for kind in PayloadKind::ALL {
            let geom = geom_for(kind, false);
            let mut fx = ExpertFixture::generate(kind, geom, 19, &Planted::mixed());
            let plan = PrunePlan::new(kind, geom, fx.lossless_mask().unwrap()).unwrap();
            fx.poison_row(plan.mask().iter_dead().next().unwrap(), false);
            assert_eq!(&fx.lossless_mask().unwrap(), plan.mask(), "{kind}");
            check_lossless(&fx.record, &plan).unwrap();
            let spec = FfnSpec::routed_expert(kind, geom).unwrap();
            let x = input(&mut Rng::new(20), geom.d_in);
            let dense = DenseExpert::new(spec, &fx.record).unwrap().forward(&x, 0.5).unwrap();
            let pruned = PrunedExpert::from_plan(spec, &compact(&fx.record, &plan).unwrap(), &plan).unwrap().forward(&x, 0.5).unwrap();
            assert!(dense.iter().all(|y| y.is_finite()) && Parity::compare(&dense, &pruned).is_bit_exact(), "{kind}");
        }
    }

    #[test]
    fn a_non_finite_weight_blocks_dropping_its_column() {
        for kind in [PayloadKind::RawF16, PayloadKind::RawBf16, PayloadKind::RawF32, PayloadKind::Mxfp4, PayloadKind::W25Q2, PayloadKind::Int4G32T16] {
            let geom = geom_for(kind, false);
            let mut fx = ExpertFixture::generate(kind, geom, 13, &Planted::mixed());
            let mask = fx.lossless_mask().unwrap();
            let plan = PrunePlan::new(kind, geom, mask.clone()).unwrap();
            let victim = (0..geom.hidden).find(|&u| plan.col_of_unit(u).is_none()).expect("a dropped column");
            fx.poison_down(victim);
            // The poisoned column is no longer zero: the lossless mask of the new record keeps it,
            // and the old mask is refused both as lossless and as droppable.
            assert!(fx.lossless_mask().unwrap().is_live(victim), "{kind}");
            assert!(matches!(check_lossless(&fx.record, &plan), Err(PruneError::NotLossless(_))), "{kind}");
            let err = compact(&fx.record, &plan).unwrap_err();
            assert!(err.to_string().contains("non-finite"), "{kind}: {err}");
        }
    }

    #[test]
    fn a_weight_beyond_fp32_blocks_dropping_its_column_too() {
        // An MXFP4 scale of 2^127 is a number, and four times that is not one of FP32. The dense record of a
        // masked unit then computes `0 · Inf`: every output is NaN, and none of a pruned expert would be.
        let kind = PayloadKind::Mxfp4;
        let geom = geom_for(kind, false);
        let mut fx = ExpertFixture::generate(kind, geom, 21, &Planted::none());
        let down = fx.layout().down;
        let (unit, row) = (70, 3);
        fx.record[down.scales.unwrap().offset + row * down.groups + unit / 32] = 0xFE;
        let codes = down.codes.offset + row * (down.cols / 2);
        // Codes 1 to 3 of the other columns of the group stay below 2^128, code 6 of this one does not.
        fx.record[codes + 32..codes + 48].fill(0x13);
        let plan = |dead: std::ops::Range<usize>| PrunePlan::new(kind, geom, LiveMask::from_dead_indices(256, dead)).unwrap();
        let group = plan(64..96);
        assert!(compact(&fx.record, &group).is_ok(), "weights near the end of FP32 can go like any others");
        fx.record[codes + unit / 2] = 0x16;
        let dense = DenseExpert::new(FfnSpec::routed_expert(kind, geom).unwrap(), &fx.record).unwrap();
        let masked = dense.forward_masked(group.mask(), &input(&mut Rng::new(22), geom.d_in), 0.5).unwrap();
        assert!(masked[row].is_nan() && masked[row + 1].is_finite(), "what the dense record computes: {masked:?}");
        let err = check_droppable(&fx.record, &group).unwrap_err();
        assert!(err.to_string().contains("column 70 holds non-finite weights") && compact(&fx.record, &group).is_err(), "{err}");
        // Without that unit the others of its group can go.
        assert!(compact(&fx.record, &plan(64..70)).is_ok() && compact(&fx.record, &plan(71..96)).is_ok());
    }
}

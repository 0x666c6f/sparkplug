//! The CPU reference evaluator of an expert FFN and of a MoE layer, in three forms that must
//! agree bit for bit when pruning is lossless:
//!
//! - **reference**: the dense record, every hidden unit computed — a transcription of the
//!   engine's CPU reference for routed experts (`sparkplug-core`, kernels K06 and K08);
//! - **masked**: the dense record with the activation of every dead unit replaced by `+0`;
//! - **pruned**: the compact record, located through the mask words and the active-index table
//!   exactly as they are stored in a prune pack.
//!
//! `pruned ≡ masked` holds for every mask (it is a property of the repacker). `masked ≡
//! reference` holds when the mask is lossless for the payload (a property of the weights).
//! The proof is in docs/V2_DEAD_NEURON_PRUNING.md §4; `tests/parity.rs` checks both links.
use crate::bits::{LiveMask, BLOCK};
use crate::codec::{decode_record, DecodedExpert, Mat};
use crate::error::{PruneError, Result};
use crate::numerics::{clamped_relu2, round_f16, same_bits, silu, ulp_distance, wht64_rotate, W25_SIGN_MASK};
use crate::payload::{FfnGeom, PayloadKind, RecordLayout};
use crate::plan::{locate, AitEntry, PrunePlan};

/// The non-linearity between `up_proj` and `down_proj`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `h = clamped_relu2(up·x, clamp) · pre_scale`, `y = (down·h) · w · post_scale`: the routed
    /// experts of the reference model (clamp 16, 0.25 and 4). `h` is finite for every input.
    ClampedRelu2 { clamp: f32, pre_scale: f32, post_scale: f32 },
    /// `h = silu(gate·x) · (up·x)`, `y = (down·h) · w`: a gated FFN. `h` can overflow for
    /// extreme inputs; the parity guarantee then needs finite activations.
    SwiGlu,
}

impl Activation {
    /// The routed-expert activation of the reference model.
    pub const ROUTED_EXPERT: Activation = Activation::ClampedRelu2 { clamp: 16.0, pre_scale: 0.25, post_scale: 4.0 };

    fn post_scale(&self) -> f32 {
        match self {
            Activation::ClampedRelu2 { post_scale, .. } => *post_scale,
            Activation::SwiGlu => 1.0,
        }
    }
}

/// What an expert computes, beyond its stored bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FfnSpec {
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    pub activation: Activation,
    /// Round the hidden activations to FP16 before `down_proj`, as the engine's kernels do.
    pub round_hidden_f16: bool,
    /// The WHT64 sign mask, for kinds that rotate the hidden activations.
    pub sign_mask: u64,
}

impl FfnSpec {
    /// The engine's routed-expert semantics for a payload kind: clamped ReLU², FP16 hidden
    /// activations, and the WHT64 rotation for `W25Q2`.
    pub fn routed_expert(kind: PayloadKind, geom: FfnGeom) -> Result<FfnSpec> {
        let spec = FfnSpec { kind, geom, activation: Activation::ROUTED_EXPERT, round_hidden_f16: true, sign_mask: W25_SIGN_MASK };
        spec.validate()?;
        Ok(spec)
    }

    /// A gated SwiGLU FFN in FP32.
    pub fn swiglu(kind: PayloadKind, geom: FfnGeom) -> Result<FfnSpec> {
        let spec = FfnSpec { kind, geom, activation: Activation::SwiGlu, round_hidden_f16: false, sign_mask: W25_SIGN_MASK };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<()> {
        self.geom.validate(self.kind)?;
        match (self.activation, self.geom.gated) {
            (Activation::SwiGlu, false) => Err(PruneError::invalid("a SwiGLU expert needs a gate_proj")),
            (Activation::ClampedRelu2 { .. }, true) => Err(PruneError::invalid("a clamped-ReLU² expert has no gate_proj")),
            _ => Ok(()),
        }
    }

    /// Hidden activations of the stored rows, before rotation and rounding.
    fn activations(&self, m: &DecodedExpert, x: &[f32]) -> Vec<f32> {
        let up = m.up.dot_rows(x).into_iter();
        match (self.activation, &m.gate) {
            (Activation::ClampedRelu2 { clamp, pre_scale, .. }, _) => up.map(|u| clamped_relu2(u, clamp) * pre_scale).collect(),
            (Activation::SwiGlu, Some(gate)) => gate.dot_rows(x).into_iter().zip(up).map(|(g, u)| silu(g) * u).collect(),
            (Activation::SwiGlu, None) => unreachable!("validate() refuses an ungated SwiGLU expert"),
        }
    }

    /// The transform between the activations and `down_proj`, over the stored column space.
    fn finish_hidden(&self, h: &mut [f32]) {
        if self.kind.rotates_hidden() {
            wht64_rotate(h, self.sign_mask);
        }
        if self.round_hidden_f16 {
            h.iter_mut().for_each(|v| *v = round_f16(*v));
        }
    }

    fn output(&self, down: &Mat, h: &[f32], route_weight: f32) -> Vec<f32> {
        let post = self.activation.post_scale();
        down.dot_rows(h).into_iter().map(|y| y * route_weight * post).collect()
    }

    fn check_input(&self, x: &[f32]) -> Result<()> {
        if x.len() != self.geom.d_in {
            return Err(PruneError::invalid(format!("input of {} values for an expert of d_in {}", x.len(), self.geom.d_in)));
        }
        Ok(())
    }
}

/// A decoded dense expert: the unpruned reference.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseExpert {
    spec: FfnSpec,
    m: DecodedExpert,
}

impl DenseExpert {
    pub fn new(spec: FfnSpec, record: &[u8]) -> Result<DenseExpert> {
        spec.validate()?;
        Ok(DenseExpert { spec, m: decode_record(record, &RecordLayout::dense(spec.kind, spec.geom)?, None)? })
    }

    pub fn spec(&self) -> &FfnSpec {
        &self.spec
    }

    /// The reference output: every hidden unit computed.
    pub fn forward(&self, x: &[f32], route_weight: f32) -> Result<Vec<f32>> {
        Ok(self.finish(self.hidden(x)?, route_weight))
    }

    /// The masked output: as [`forward`](Self::forward), with the activation of every dead unit
    /// replaced by `+0` before the hidden transform.
    pub fn forward_masked(&self, mask: &LiveMask, x: &[f32], route_weight: f32) -> Result<Vec<f32>> {
        self.finish_masked(mask, self.hidden(x)?, route_weight)
    }

    /// The reference output and the masked one. The hidden activations are the same for both.
    pub fn forward_both(&self, mask: &LiveMask, x: &[f32], route_weight: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.hidden(x)?;
        Ok((self.finish(h.clone(), route_weight), self.finish_masked(mask, h, route_weight)?))
    }

    fn finish(&self, mut h: Vec<f32>, route_weight: f32) -> Vec<f32> {
        self.spec.finish_hidden(&mut h);
        self.spec.output(&self.m.down, &h, route_weight)
    }

    fn finish_masked(&self, mask: &LiveMask, mut h: Vec<f32>, route_weight: f32) -> Result<Vec<f32>> {
        if mask.hidden() != self.spec.geom.hidden {
            return Err(PruneError::invalid("mask and expert disagree on the hidden size"));
        }
        mask.iter_dead().for_each(|j| h[j] = 0.0);
        Ok(self.finish(h, route_weight))
    }

    /// The raw hidden activations, before the hidden transform.
    pub fn hidden(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.spec.check_input(x)?;
        Ok(self.spec.activations(&self.m, x))
    }
}

/// A decoded compact expert, addressed only through what a prune pack stores for it: the
/// compact record, the mask words and the active-index table.
#[derive(Debug, Clone, PartialEq)]
pub struct PrunedExpert {
    spec: FfnSpec,
    m: DecodedExpert,
    n_cols: usize,
    /// Compact `down_proj` column of each compact row.
    scatter: Vec<u32>,
}

impl PrunedExpert {
    pub fn new(spec: FfnSpec, compact: &[u8], mask_words: &[u64], ait: &[AitEntry]) -> Result<PrunedExpert> {
        spec.validate()?;
        let blocks = spec.geom.hidden.div_ceil(BLOCK);
        if mask_words.len() != blocks || ait.len() != blocks + 1 {
            return Err(PruneError::invalid(format!("{} mask words and {} index entries for {blocks} blocks", mask_words.len(), ait.len())));
        }
        // Counts alone do not tell a bit beyond the last unit from one of a unit.
        LiveMask::from_words(spec.geom.hidden, mask_words.to_vec())?;
        let (n_live, n_groups) = (ait[blocks].row_base as usize, ait[blocks].group_base as usize);
        if ait.windows(2).any(|w| w[0].row_base > w[1].row_base || w[0].group_base > w[1].group_base) {
            return Err(PruneError::invalid("the active-index table does not count upwards"));
        }
        let layout = RecordLayout::compact(spec.kind, spec.geom, n_live, n_groups)?;
        let n_cols = layout.n_cols;
        let bad = |b: usize| PruneError::invalid(format!("active-index table inconsistent with the mask at block {b}"));
        let mut scatter = Vec::with_capacity(n_live);
        // The stored scale group of every stored column, in column order.
        let mut group_of_col = Vec::with_capacity(n_cols);
        for (b, &word) in mask_words.iter().enumerate() {
            for bit in 0..BLOCK {
                let l = locate(word, ait[b], bit, spec.kind);
                if let (Some(col), Some(group)) = (l.col, l.group) {
                    if col as usize != group_of_col.len() || group as usize >= n_groups {
                        return Err(bad(b));
                    }
                    group_of_col.push(group);
                }
                if let Some(row) = l.row {
                    let col = l.col.ok_or_else(|| PruneError::invalid("a live unit without a stored column"))?;
                    if row as usize != scatter.len() || col as usize >= n_cols {
                        return Err(bad(b));
                    }
                    scatter.push(col);
                }
            }
        }
        if scatter.len() != n_live || group_of_col.len() != n_cols {
            return Err(PruneError::invalid(format!(
                "the mask has {} live units and {} stored columns, the index table says {n_live} and {n_cols}",
                scatter.len(),
                group_of_col.len()
            )));
        }
        Ok(PrunedExpert { spec, m: decode_record(compact, &layout, Some(&group_of_col))?, n_cols, scatter })
    }

    /// Convenience for callers that hold a plan rather than stored tables.
    pub fn from_plan(spec: FfnSpec, compact: &[u8], plan: &PrunePlan) -> Result<PrunedExpert> {
        PrunedExpert::new(spec, compact, plan.mask().words(), &plan.ait())
    }

    pub fn n_live(&self) -> usize {
        self.scatter.len()
    }

    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// The pruned output: activations of the live rows, placed in the stored column space (the
    /// identity where columns go one by one; elsewhere dead units of a stored group are fed
    /// `+0`), then the same transform and the same `down_proj` accumulation over the stored
    /// columns.
    pub fn forward(&self, x: &[f32], route_weight: f32) -> Result<Vec<f32>> {
        self.spec.check_input(x)?;
        let live = self.spec.activations(&self.m, x);
        let mut h = vec![0.0f32; self.n_cols];
        for (v, &col) in live.iter().zip(&self.scatter) {
            h[col as usize] = *v;
        }
        self.spec.finish_hidden(&mut h);
        Ok(self.spec.output(&self.m.down, &h, route_weight))
    }
}

/// Sums the slot outputs of one token in slot order, from `+0.0` (the slot reduction of K06,
/// before the latent norm).
pub fn sum_slots(d_out: usize, slots: impl IntoIterator<Item = impl AsRef<[f32]>>) -> Vec<f32> {
    let mut y = vec![0.0f32; d_out];
    for slot in slots {
        for (acc, v) in y.iter_mut().zip(slot.as_ref()) {
            *acc += v;
        }
    }
    y
}

/// One routed expert of a token: `(expert index, route weight)`.
pub type Route = (usize, f32);

/// A MoE layer of dense experts.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseLayer {
    pub experts: Vec<DenseExpert>,
}

impl DenseLayer {
    pub fn new(spec: FfnSpec, records: &[&[u8]]) -> Result<DenseLayer> {
        Ok(DenseLayer { experts: records.iter().map(|r| DenseExpert::new(spec, r)).collect::<Result<_>>()? })
    }

    pub fn forward(&self, x: &[f32], routes: &[Route]) -> Result<Vec<f32>> {
        let slots = routes.iter().map(|&(e, w)| self.expert(e)?.forward(x, w)).collect::<Result<Vec<_>>>()?;
        Ok(sum_slots(self.d_out(), slots))
    }

    pub fn forward_masked(&self, masks: &[LiveMask], x: &[f32], routes: &[Route]) -> Result<Vec<f32>> {
        let slots = routes
            .iter()
            .map(|&(e, w)| self.expert(e)?.forward_masked(masks.get(e).ok_or_else(|| PruneError::invalid(format!("no mask for expert {e}")))?, x, w))
            .collect::<Result<Vec<_>>>()?;
        Ok(sum_slots(self.d_out(), slots))
    }

    fn expert(&self, e: usize) -> Result<&DenseExpert> {
        self.experts.get(e).ok_or_else(|| PruneError::invalid(format!("route to expert {e} of {}", self.experts.len())))
    }

    fn d_out(&self) -> usize {
        self.experts.first().map_or(0, |e| e.spec.geom.d_out)
    }
}

/// A MoE layer of compact experts.
#[derive(Debug, Clone, PartialEq)]
pub struct PrunedLayer {
    pub experts: Vec<PrunedExpert>,
}

impl PrunedLayer {
    pub fn forward(&self, x: &[f32], routes: &[Route]) -> Result<Vec<f32>> {
        let slots = routes
            .iter()
            .map(|&(e, w)| self.experts.get(e).ok_or_else(|| PruneError::invalid(format!("route to expert {e} of {}", self.experts.len())))?.forward(x, w))
            .collect::<Result<Vec<_>>>()?;
        Ok(sum_slots(self.experts.first().map_or(0, |e| e.spec.geom.d_out), slots))
    }
}

/// How two output vectors compare.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Parity {
    /// Values compared.
    pub outputs: usize,
    /// Values whose bits differ (`+0` against `−0` counts; NaN against NaN does not).
    pub mismatched: usize,
    /// Largest distance in units in the last place; `u64::MAX` if a NaN faces a number.
    pub max_ulp: u64,
    /// Largest absolute difference among finite pairs.
    pub max_abs_diff: f32,
}

impl Parity {
    pub fn compare(a: &[f32], b: &[f32]) -> Parity {
        assert_eq!(a.len(), b.len(), "outputs of different length");
        let mut p = Parity { outputs: a.len(), ..Parity::default() };
        for (&x, &y) in a.iter().zip(b) {
            if !same_bits(x, y) {
                p.mismatched += 1;
            }
            p.max_ulp = p.max_ulp.max(ulp_distance(x, y));
            if x.is_finite() && y.is_finite() {
                p.max_abs_diff = p.max_abs_diff.max((x - y).abs());
            }
        }
        p
    }

    /// 0 ULP and identical bits everywhere.
    pub fn is_bit_exact(&self) -> bool {
        self.mismatched == 0
    }

    pub fn merge(&mut self, other: &Parity) {
        self.outputs += other.outputs;
        self.mismatched += other.mismatched;
        self.max_ulp = self.max_ulp.max(other.max_ulp);
        self.max_abs_diff = self.max_abs_diff.max(other.max_abs_diff);
    }
}

impl std::fmt::Display for Parity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_bit_exact() {
            write!(f, "bit-exact over {} outputs (0 ULP)", self.outputs)
        } else {
            write!(f, "{} of {} outputs differ, max {} ULP, max |Δ| {:e}", self.mismatched, self.outputs, self.max_ulp, self.max_abs_diff)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{input, ExpertFixture, Planted, Rng};
    use crate::repack::compact;

    fn spec_for(kind: PayloadKind, gated: bool) -> FfnSpec {
        let geom = FfnGeom { hidden: 256, d_in: 64, d_out: 32, gated };
        if gated {
            FfnSpec::swiglu(kind, geom).unwrap()
        } else {
            FfnSpec::routed_expert(kind, geom).unwrap()
        }
    }

    #[test]
    fn the_three_evaluators_agree_bit_for_bit_on_a_lossless_mask() {
        for kind in PayloadKind::ALL {
            for gated in [false, kind.supports_gate()] {
                let spec = spec_for(kind, gated);
                let fx = ExpertFixture::generate(kind, spec.geom, 77, &Planted::mixed());
                let plan = PrunePlan::new(kind, spec.geom, fx.lossless_mask().unwrap()).unwrap();
                let dense = DenseExpert::new(spec, &fx.record).unwrap();
                let pruned = PrunedExpert::from_plan(spec, &compact(&fx.record, &plan).unwrap(), &plan).unwrap();
                assert_eq!((pruned.n_live(), pruned.n_cols()), (plan.n_live(), plan.n_cols()));
                let mut rng = Rng::new(1);
                for _ in 0..8 {
                    let x = input(&mut rng, spec.geom.d_in);
                    let reference = dense.forward(&x, 0.37).unwrap();
                    assert!(reference.iter().any(|v| *v != 0.0), "{kind}: a fixture that computes nothing proves nothing");
                    let masked = dense.forward_masked(plan.mask(), &x, 0.37).unwrap();
                    let small = pruned.forward(&x, 0.37).unwrap();
                    assert!(Parity::compare(&reference, &masked).is_bit_exact(), "{kind} gated {gated}: masked vs reference");
                    assert!(Parity::compare(&masked, &small).is_bit_exact(), "{kind} gated {gated}: pruned vs masked");
                }
            }
        }
    }

    #[test]
    fn a_lossy_mask_changes_the_output_but_pruned_still_equals_masked() {
        for kind in PayloadKind::ALL {
            let spec = spec_for(kind, false);
            let fx = ExpertFixture::generate(kind, spec.geom, 78, &Planted::mixed());
            let mut mask = fx.lossless_mask().unwrap();
            (128..192).for_each(|u| mask.set_live(u, false));
            mask.set_live(200, false);
            let plan = PrunePlan::new(kind, spec.geom, mask).unwrap();
            let dense = DenseExpert::new(spec, &fx.record).unwrap();
            let pruned = PrunedExpert::from_plan(spec, &compact(&fx.record, &plan).unwrap(), &plan).unwrap();
            let x = input(&mut Rng::new(2), spec.geom.d_in);
            let (reference, masked, small) =
                (dense.forward(&x, 1.0).unwrap(), dense.forward_masked(plan.mask(), &x, 1.0).unwrap(), pruned.forward(&x, 1.0).unwrap());
            assert!(Parity::compare(&masked, &small).is_bit_exact(), "{kind}: the repacker is exact for any mask");
            let p = Parity::compare(&reference, &masked);
            assert!(!p.is_bit_exact() && p.max_abs_diff > 0.0, "{kind}: dropping live units must show: {p}");
            let (first, second) = dense.forward_both(plan.mask(), &x, 1.0).unwrap();
            assert!(Parity::compare(&reference, &first).is_bit_exact() && Parity::compare(&masked, &second).is_bit_exact(), "{kind}: the same two in one go");
        }
    }

    #[test]
    fn the_empty_and_the_dense_plan() {
        for kind in PayloadKind::ALL {
            let spec = spec_for(kind, false);
            let fx = ExpertFixture::generate(kind, spec.geom, 79, &Planted::none());
            let dense = DenseExpert::new(spec, &fx.record).unwrap();
            let x = input(&mut Rng::new(3), spec.geom.d_in);
            let reference = dense.forward(&x, 0.5).unwrap();
            let all = PrunePlan::dense(kind, spec.geom).unwrap();
            let same = PrunedExpert::from_plan(spec, &compact(&fx.record, &all).unwrap(), &all).unwrap();
            assert!(Parity::compare(&reference, &same.forward(&x, 0.5).unwrap()).is_bit_exact(), "{kind}");
            let none = PrunePlan::new(kind, spec.geom, LiveMask::none_live(256)).unwrap();
            let gone = PrunedExpert::from_plan(spec, &compact(&fx.record, &none).unwrap(), &none).unwrap();
            let y = gone.forward(&x, 0.5).unwrap();
            assert!(y.iter().all(|v| v.to_bits() == 0), "{kind}: an expert with nothing left outputs +0");
            assert!(Parity::compare(&y, &dense.forward_masked(none.mask(), &x, 0.5).unwrap()).is_bit_exact(), "{kind}");
        }
    }

    #[test]
    fn non_finite_inputs_keep_parity_for_the_clamped_activation() {
        // The clamp bounds every activation, so 0 · h is a zero even when the input is not a number.
        for kind in PayloadKind::ALL {
            let spec = spec_for(kind, false);
            let fx = ExpertFixture::generate(kind, spec.geom, 80, &Planted::mixed());
            let plan = PrunePlan::new(kind, spec.geom, fx.lossless_mask().unwrap()).unwrap();
            let dense = DenseExpert::new(spec, &fx.record).unwrap();
            let pruned = PrunedExpert::from_plan(spec, &compact(&fx.record, &plan).unwrap(), &plan).unwrap();
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 6.5e4, -6.5e4] {
                let mut x = input(&mut Rng::new(4), spec.geom.d_in);
                x[3] = bad;
                x[40] = -bad;
                let (reference, small) = (dense.forward(&x, 0.2).unwrap(), pruned.forward(&x, 0.2).unwrap());
                assert!(reference.iter().all(|v| v.is_finite()), "{kind}: clamped activations give finite outputs");
                assert!(Parity::compare(&reference, &small).is_bit_exact(), "{kind} with {bad}");
            }
        }
    }

    #[test]
    fn stored_tables_are_validated() {
        let spec = spec_for(PayloadKind::Mxfp4, false);
        let fx = ExpertFixture::generate(PayloadKind::Mxfp4, spec.geom, 81, &Planted::mixed());
        let plan = PrunePlan::new(PayloadKind::Mxfp4, spec.geom, fx.lossless_mask().unwrap()).unwrap();
        let small = compact(&fx.record, &plan).unwrap();
        let (words, ait) = (plan.mask().words().to_vec(), plan.ait());
        assert!(PrunedExpert::new(spec, &small, &words, &ait).is_ok());
        assert!(PrunedExpert::new(spec, &small, &words[1..], &ait).is_err(), "wrong word count");
        let mut bad = ait.clone();
        bad[2].row_base += 1;
        assert!(PrunedExpert::new(spec, &small, &words, &bad).is_err(), "a wrong row base");
        let mut bad = ait.clone();
        bad[4].row_base -= 1;
        assert!(PrunedExpert::new(spec, &small, &words, &bad).is_err(), "a wrong total");
        assert!(PrunedExpert::new(spec, &small[..small.len() - 1], &words, &ait).is_err(), "a short record");
        let dense = DenseExpert::new(spec, &fx.record).unwrap();
        assert!(dense.forward(&[0.0; 3], 1.0).is_err() && dense.forward_masked(&LiveMask::all_live(64), &[0.0; 64], 1.0).is_err());
        assert!(FfnSpec::swiglu(PayloadKind::RawF16, FfnGeom::new(64, 8, 8)).is_err());
        assert!(FfnSpec::routed_expert(PayloadKind::RawF16, FfnGeom::gated(64, 8, 8)).is_err());
    }

    #[test]
    fn a_mask_bit_beyond_the_last_unit_is_refused() {
        // 100 units leave 28 bits of the second mask word unused. Unit 99 goes and bit 100 comes: every
        // count of the index table still holds, and the row would belong to a unit that does not exist.
        let spec = FfnSpec::routed_expert(PayloadKind::RawF16, FfnGeom::new(100, 8, 4)).unwrap();
        let fx = ExpertFixture::generate(PayloadKind::RawF16, spec.geom, 82, &Planted { dead_units: vec![3], ..Planted::default() });
        let plan = PrunePlan::new(PayloadKind::RawF16, spec.geom, fx.lossless_mask().unwrap()).unwrap();
        let (small, mut words) = (compact(&fx.record, &plan).unwrap(), plan.mask().words().to_vec());
        assert!(PrunedExpert::new(spec, &small, &words, &plan.ait()).is_ok());
        words[1] ^= 1 << (99 - 64) | 1 << (100 - 64);
        let e = PrunedExpert::new(spec, &small, &words, &plan.ait()).unwrap_err();
        assert!(e.to_string().contains("beyond bit 100"), "{e}");
    }

    #[test]
    fn parity_reports_what_differs() {
        let p = Parity::compare(&[1.0, 0.0, f32::NAN], &[1.0, -0.0, f32::NAN]);
        assert_eq!((p.outputs, p.mismatched, p.max_ulp), (3, 1, 0), "the zeros differ in bits, not in value");
        assert!(!p.is_bit_exact());
        let q = Parity::compare(&[1.0], &[f32::from_bits(1.0f32.to_bits() + 2)]);
        assert_eq!((q.mismatched, q.max_ulp), (1, 2));
        let mut all = p;
        all.merge(&q);
        assert_eq!((all.outputs, all.mismatched, all.max_ulp), (4, 2, 2));
        assert!(Parity::compare(&[2.5, f32::NAN], &[2.5, f32::NAN]).to_string().contains("bit-exact"));
        assert!(q.to_string().contains("max 2 ULP"));
    }

    #[test]
    fn slots_are_summed_in_order_from_positive_zero() {
        assert_eq!(sum_slots(2, vec![vec![1.0, -0.0], vec![2.0, -0.0]]), vec![3.0, 0.0]);
        assert_eq!(sum_slots(2, vec![vec![-0.0, -0.0]])[0].to_bits(), 0);
        assert_eq!(sum_slots(3, Vec::<Vec<f32>>::new()), vec![0.0; 3]);
    }
}

//! The parity proof of docs/V2_DEAD_NEURON_PRUNING.md §4, as tests.
//!
//! Three evaluators of one expert are compared bit for bit — every `f32` of every output, signed
//! zeros included:
//!
//! - **reference**: the dense record, every hidden unit computed;
//! - **masked**: the dense record, the activation of every dead unit replaced by `+0`;
//! - **pruned**: the compact record, addressed through the stored mask and active-index table.
//!
//! Two links carry the guarantee. `pruned ≡ masked` is a property of the repacker and must hold
//! for *every* mask. `masked ≡ reference` is a property of the weights and holds when the mask is
//! lossless: every dropped unit has an exactly-zero `down_proj` column. Both are checked here for
//! every payload kind, on single experts and on routed multi-expert layers, and so are the
//! boundaries of the guarantee: lossy masks, non-finite inputs, non-finite weights.
use std::collections::BTreeSet;
use std::io::Cursor;

use sparkplug_prune::bits::LiveMask;
use sparkplug_prune::error::PruneError;
use sparkplug_prune::eval::{DenseExpert, DenseLayer, FfnSpec, Parity, PrunedExpert, PrunedLayer, Route};
use sparkplug_prune::fixture::{input, routes, ExpertFixture, LayerFixture, Planted, Rng};
use sparkplug_prune::mask::{ait_stride, mask_stride, PackView};
use sparkplug_prune::payload::{FfnGeom, PayloadKind, Plane, RecordLayout};
use sparkplug_prune::pipeline::{prove_parity, repack_to, spec_for, verify_parity, MaskSource, ParityOptions, RepackOptions};
use sparkplug_prune::plan::{epsilon_mask, PrunePlan};
use sparkplug_prune::policy::{Granularity, Policy};
use sparkplug_prune::repack::{check_droppable, check_lossless, compact, expand};
use sparkplug_prune::routes::{kept_routes, Goal, Reads, Replay, RouteTrace, VisitBytes};
use sparkplug_prune::source::FixtureSource;

const W25: PayloadKind = PayloadKind::W25Q2;
const MX: PayloadKind = PayloadKind::Mxfp4;
const INT4: PayloadKind = PayloadKind::Int4G32T16;

/// Geometries every kind can store, and for the raw kinds some with no structure at all: a hidden
/// size that is not a multiple of 64, odd widths, a single unit.
fn geoms(kind: PayloadKind) -> Vec<FfnGeom> {
    let mut v = vec![FfnGeom::new(256, 64, 32), FfnGeom::new(128, 128, 48), FfnGeom::new(64, 64, 16), FfnGeom::new(320, 64, 64)];
    if kind.raw_elem_bytes().is_some() {
        v.extend([FfnGeom::new(100, 24, 7), FfnGeom::new(257, 33, 5), FfnGeom::new(1, 3, 2)]);
    }
    if kind.supports_gate() {
        let gated: Vec<FfnGeom> = v.iter().map(|g| FfnGeom { gated: true, ..*g }).collect();
        v.extend(gated);
    }
    v
}

fn patterns(rng: &mut Rng, hidden: usize) -> Vec<Planted> {
    vec![
        Planted::none(),
        Planted::mixed(),
        Planted::random(rng, hidden, 0.1, 0.0),
        Planted::random(rng, hidden, 0.3, 0.5),
        Planted::random(rng, hidden, 0.9, 0.7),
        Planted { dead_blocks: (0..hidden.div_ceil(64)).collect(), ..Planted::default() },
        Planted { dead_units: (0..hidden).filter(|u| u % 2 == 1).collect(), ..Planted::default() },
    ]
}

/// What comparing the evaluators of some experts found.
#[derive(Debug, Default)]
struct Proof {
    experts: usize,
    /// Experts stored with fewer units.
    pruned: usize,
    /// Experts whose stored scale groups have lost units: the ones that need the index table.
    ragged: usize,
    empty: usize,
    reference_vs_pruned: Parity,
    masked_vs_pruned: Parity,
    /// The compact record expanded back to a dense one, against the compact record.
    expanded_vs_pruned: Parity,
    dense_bytes: usize,
    compact_bytes: usize,
}

impl Proof {
    fn bit_exact(&self) -> bool {
        self.reference_vs_pruned.is_bit_exact() && self.masked_vs_pruned.is_bit_exact() && self.expanded_vs_pruned.is_bit_exact()
    }
}

/// Compacts `fx` by `plan` and evaluates it every way on `inputs`.
fn evaluate(proof: &mut Proof, fx: &ExpertFixture, plan: &PrunePlan, inputs: &[(Vec<f32>, f32)]) {
    let spec = spec_for(fx.kind, fx.geom).unwrap();
    let small = compact(&fx.record, plan).unwrap();
    assert_eq!(small.len(), plan.compact_layout().unwrap().bytes);
    let dense = DenseExpert::new(spec, &fx.record).unwrap();
    // The evaluator is given what a pack stores: mask words and index table, not the plan.
    let pruned = PrunedExpert::new(spec, &small, plan.mask().words(), &plan.ait()).unwrap();
    assert_eq!((pruned.n_live(), pruned.n_cols()), (plan.n_live(), plan.n_cols()));
    let expanded = DenseExpert::new(spec, &expand(&small, plan).unwrap()).unwrap();
    for (x, w) in inputs {
        let y = pruned.forward(x, *w).unwrap();
        assert_eq!(y.len(), fx.geom.d_out);
        proof.reference_vs_pruned.merge(&Parity::compare(&dense.forward(x, *w).unwrap(), &y));
        proof.masked_vs_pruned.merge(&Parity::compare(&dense.forward_masked(plan.mask(), x, *w).unwrap(), &y));
        proof.expanded_vs_pruned.merge(&Parity::compare(&expanded.forward(x, *w).unwrap(), &y));
    }
    proof.experts += 1;
    proof.pruned += !plan.is_dense() as usize;
    proof.ragged += !plan.is_aligned() as usize;
    proof.empty += plan.is_empty() as usize;
    proof.dense_bytes += plan.dense_layout().unwrap().bytes;
    proof.compact_bytes += small.len();
}

fn some_inputs(rng: &mut Rng, d_in: usize, n: usize) -> Vec<(Vec<f32>, f32)> {
    (0..n).map(|_| (input(rng, d_in), 0.05 + 0.4 * rng.uniform())).collect()
}

#[test]
fn lossless_pruning_is_bit_exact_for_every_kind_shape_and_policy() {
    let mut rng = Rng::new(0xA1);
    for kind in PayloadKind::ALL {
        let mut proof = Proof::default();
        for geom in geoms(kind) {
            for (i, planted) in patterns(&mut rng, geom.hidden).iter().enumerate() {
                let fx = ExpertFixture::generate(kind, geom, 1000 + i as u64, planted);
                let dead = fx.lossless_mask().unwrap();
                assert_eq!(dead, fx.planted_mask(), "{kind}: the scan finds what was planted");
                let inputs = some_inputs(&mut rng, geom.d_in, 3);
                for granularity in Granularity::ALL {
                    for census in [true, false] {
                        let plan = Policy { granularity, min_gain_bytes: 1, census }.decide(kind, geom, &dead).unwrap().plan;
                        check_lossless(&fx.record, &plan).unwrap();
                        check_droppable(&fx.record, &plan).unwrap();
                        if granularity == Granularity::Aligned {
                            assert!(plan.is_aligned(), "{kind}: an aligned plan leaves no ragged group");
                        }
                        evaluate(&mut proof, &fx, &plan, &inputs);
                    }
                }
            }
        }
        assert!(proof.bit_exact(), "{kind}: {proof:?}");
        // The proof is not vacuous: experts were pruned, some to nothing, and bytes went away.
        assert!(proof.pruned * 4 > proof.experts && proof.empty > 0 && proof.compact_bytes < proof.dense_bytes, "{kind}: {proof:?}");
        assert!(proof.reference_vs_pruned.outputs > 5_000, "{kind}");
        // Ragged groups exist exactly where a scale group spans several units and can lose one.
        assert_eq!(proof.ragged > 0, matches!(kind, MX | INT4), "{kind}: {proof:?}");
    }
}

#[test]
fn every_mask_is_exact_against_the_masked_reference() {
    // Masks that have nothing to do with the weights: no column of these experts is zero.
    let mut rng = Rng::new(0xB2);
    for kind in PayloadKind::ALL {
        let mut proof = Proof::default();
        for geom in geoms(kind) {
            let fx = ExpertFixture::generate(kind, geom, 2000, &Planted::none());
            let inputs = some_inputs(&mut rng, geom.d_in, 2);
            for density in [0.02f32, 0.2, 0.5, 0.9, 0.99] {
                let mask = LiveMask::from_dead_indices(geom.hidden, (0..geom.hidden).filter(|_| rng.uniform() < density));
                let plan = PrunePlan::new(kind, geom, mask).unwrap();
                if !plan.is_dense() {
                    assert!(matches!(check_lossless(&fx.record, &plan), Err(PruneError::NotLossless(_))), "{kind}: a live column is dropped");
                }
                evaluate(&mut proof, &fx, &plan, &inputs);
            }
        }
        assert!(proof.masked_vs_pruned.is_bit_exact() && proof.expanded_vs_pruned.is_bit_exact(), "{kind}: {proof:?}");
        assert!(!proof.reference_vs_pruned.is_bit_exact(), "{kind}: dropping live units changes the output");
        assert!(proof.pruned > 0 && proof.masked_vs_pruned.outputs > 1_000, "{kind}");
    }
}

#[test]
fn w25_units_go_only_as_whole_rotated_blocks() {
    let geom = FfnGeom::new(256, 64, 32);
    let fx = ExpertFixture::generate(W25, geom, 7, &Planted { dead_blocks: vec![1, 3], ..Planted::default() });
    let mut rng = Rng::new(0xC3);
    let inputs = some_inputs(&mut rng, 64, 4);

    // Blocks 1 and 3: every scale of their 64 columns is zero. Lossless, aligned, bit-exact.
    let whole = PrunePlan::new(W25, geom, fx.lossless_mask().unwrap()).unwrap();
    assert_eq!((whole.n_dead(), whole.n_groups(), whole.is_aligned()), (128, 2, true));
    check_lossless(&fx.record, &whole).unwrap();
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &whole, &inputs);
    assert!(proof.bit_exact(), "{proof:?}");

    // Half of a dead block: its columns are zero, yet the plan is refused. The stored columns
    // of a block are a rotation of all 64 units, so a unit cannot leave alone.
    let half = PrunePlan::new(W25, geom, LiveMask::from_dead_indices(256, 64..96)).unwrap();
    assert!(matches!(check_lossless(&fx.record, &half), Err(PruneError::NotLossless(_))));
    // (It happens to be harmless here — the whole block is multiplied by zero scales — and the
    // repacker is still exact for it.)
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &half, &inputs);
    assert!(proof.masked_vs_pruned.is_bit_exact());

    // Units of a live block: lossy, and visibly so.
    let live = PrunePlan::new(W25, geom, LiveMask::from_dead_indices(256, 0..16)).unwrap();
    assert!(check_lossless(&fx.record, &live).is_err());
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &live, &inputs);
    assert!(proof.masked_vs_pruned.is_bit_exact() && !proof.reference_vs_pruned.is_bit_exact());
    assert_eq!(live.n_dead_cols_kept(), 16, "the dead units keep a zero-fed column in the rotated basis");
}

#[test]
fn an_epsilon_mask_is_lossy_but_exactly_what_it_says() {
    for kind in [PayloadKind::RawF16, PayloadKind::RawBf16, PayloadKind::RawF32] {
        let geom = FfnGeom::new(128, 32, 16);
        let mut fx = ExpertFixture::generate(kind, geom, 9, &Planted { dead_units: vec![3, 70], ..Planted::default() });
        for unit in [10, 11, 90] {
            fx.shrink_down(unit, 1e-4).unwrap();
        }
        let scan = sparkplug_prune::codec::scan_record_columns(&fx.record, &fx.layout(), true).unwrap();
        // ε = 0 is the exact-zero criterion.
        assert_eq!(epsilon_mask(kind, &scan, 0.0).unwrap(), fx.lossless_mask().unwrap());
        let near = epsilon_mask(kind, &scan, 2e-4).unwrap();
        assert_eq!(near.iter_dead().collect::<Vec<_>>(), [3, 10, 11, 70, 90], "{kind}");
        let plan = PrunePlan::new(kind, geom, near).unwrap();
        assert!(matches!(check_lossless(&fx.record, &plan), Err(PruneError::NotLossless(_))));
        let mut proof = Proof::default();
        evaluate(&mut proof, &fx, &plan, &some_inputs(&mut Rng::new(0xD4), 32, 6));
        assert!(proof.masked_vs_pruned.is_bit_exact(), "{kind}");
        let p = proof.reference_vs_pruned;
        assert!(!p.is_bit_exact() && p.max_abs_diff > 0.0 && p.max_abs_diff < 1e-2, "{kind}: small, and not nothing: {p}");
    }
}

#[test]
fn the_clamped_activation_keeps_parity_for_every_input_bit_pattern() {
    // tanh bounds the clamp and `max` discards a NaN: the hidden activation of a routed expert
    // is finite whatever comes in, so a dead unit's term is ±0 and never a NaN.
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, 1e30, -1e30, 0.0, -0.0, f32::MIN_POSITIVE, 1e-40];
    let mut rng = Rng::new(0xE5);
    for kind in [MX, W25, INT4, PayloadKind::RawF16, PayloadKind::RawBf16, PayloadKind::RawF32] {
        let geom = FfnGeom::new(128, 64, 16);
        let fx = ExpertFixture::generate(kind, geom, 11, &Planted::mixed());
        let plan = PrunePlan::new(kind, geom, fx.lossless_mask().unwrap()).unwrap();
        let mut inputs = Vec::new();
        for &s in &specials {
            // One special among ordinary values, then nothing but the special.
            let mut x = input(&mut rng, 64);
            x[rng.below(64)] = s;
            inputs.push((x, 0.3));
            inputs.push((vec![s; 64], 0.3));
        }
        inputs.push(((0..64).map(|_| f32::from_bits(rng.next_u64() as u32)).collect(), 0.3));
        let mut proof = Proof::default();
        evaluate(&mut proof, &fx, &plan, &inputs);
        assert!(proof.bit_exact(), "{kind}: {proof:?}");
        let dense = DenseExpert::new(spec_for(kind, geom).unwrap(), &fx.record).unwrap();
        assert!(inputs.iter().all(|(x, _)| dense.hidden(x).unwrap().iter().all(|h| h.is_finite() && *h >= 0.0)), "{kind}");
    }
}

#[test]
fn a_gated_ffn_needs_finite_activations_and_only_that() {
    // SwiGLU has no clamp: `silu(gate·x)·(up·x)` overflows for a large enough input. The dense
    // record then multiplies an infinite activation by a zero weight — NaN — while the pruned
    // record never computes that unit. The masked reference is still matched bit for bit.
    //
    // Four hidden units, two inputs, two outputs. Unit 1 is dead (its down_proj column is ±0)
    // and has large up and gate rows: 1e15·x₀ each.
    let geom = FfnGeom::gated(4, 2, 2);
    let layout = RecordLayout::dense(PayloadKind::RawF32, geom).unwrap();
    let mut record = vec![0u8; layout.bytes];
    let mut put = |plane: Plane, values: &[f32]| {
        for (i, v) in values.iter().enumerate() {
            record[plane.offset + 4 * i..plane.offset + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    };
    let rows = [1.0, 0.0, 1e15, 0.0, 0.5, 0.5, 0.0, 1.0];
    put(layout.up.codes, &rows);
    put(layout.gate.unwrap().codes, &rows);
    put(layout.down.codes, &[0.25, 0.0, -0.5, 1.0, -1.0, -0.0, 0.75, 0.5]);
    let fx = ExpertFixture { kind: PayloadKind::RawF32, geom, record, dead_units: vec![1], zero_rows: vec![] };
    assert_eq!(fx.lossless_mask().unwrap(), fx.planted_mask());
    let plan = PrunePlan::new(PayloadKind::RawF32, geom, fx.lossless_mask().unwrap()).unwrap();
    check_lossless(&fx.record, &plan).unwrap();
    let dense = DenseExpert::new(FfnSpec::swiglu(PayloadKind::RawF32, geom).unwrap(), &fx.record).unwrap();

    // Finite activations (1e30 for the dead unit): bit-exact.
    let finite = [(vec![1.0f32, 1.0], 0.5f32), (vec![-3.0, 0.25], 1.0), (vec![1e3, -1e3], 0.125)];
    assert!(finite.iter().all(|(x, _)| dense.hidden(x).unwrap().iter().all(|h| h.is_finite())));
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &plan, &finite);
    assert!(proof.bit_exact(), "{proof:?}");

    // x₀ = 1e10: the dead unit's activation is 1e25·1e25 = +Inf, every live one is finite.
    let overflow = [(vec![1e10f32, 1.0], 0.5f32)];
    let h = dense.hidden(&overflow[0].0).unwrap();
    assert!(h[1].is_infinite() && [0, 2, 3].iter().all(|&j| h[j].is_finite()), "{h:?}");
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &plan, &overflow);
    assert!(proof.masked_vs_pruned.is_bit_exact() && proof.expanded_vs_pruned.is_bit_exact());
    let p = proof.reference_vs_pruned;
    assert_eq!((p.mismatched, p.max_ulp), (2, u64::MAX), "Inf × 0 = NaN in the dense record, a number in the pruned one: {p}");
    assert!(dense.forward(&overflow[0].0, 0.5).unwrap().iter().all(|y| y.is_nan()));
}

#[test]
fn a_non_finite_weight_is_never_dropped_silently() {
    for kind in PayloadKind::ALL {
        let geom = FfnGeom::new(128, 64, 16);
        let mut fx = ExpertFixture::generate(kind, geom, 15, &Planted { dead_blocks: vec![0], ..Planted::default() });
        // A NaN weight in the column of unit 3, whose block is otherwise exactly zero.
        fx.poison_down(3);
        let scan = sparkplug_prune::codec::scan_record_columns(&fx.record, &fx.layout(), false).unwrap();
        assert!(scan.nonfinite.get(3) && !scan.zero.get(3), "{kind}: a column with a NaN is not a zero column");
        // The analyzer no longer calls the unit dead (for W25, INT4 and MXFP4 the NaN is in a
        // scale and takes its whole scale group with it).
        let dead = fx.lossless_mask().unwrap();
        assert!(dead.is_live(3), "{kind}");
        let plan = PrunePlan::new(kind, geom, dead).unwrap();
        check_lossless(&fx.record, &plan).unwrap();
        let mut proof = Proof::default();
        evaluate(&mut proof, &fx, &plan, &some_inputs(&mut Rng::new(0x17), 64, 3));
        assert!(proof.bit_exact(), "{kind}: {proof:?}");
        // And a mask that insists on dropping it is refused by the repacker itself.
        let forced = PrunePlan::new(kind, geom, LiveMask::from_dead_indices(128, 0..64)).unwrap();
        assert!(check_lossless(&fx.record, &forced).is_err(), "{kind}");
        assert!(check_droppable(&fx.record, &forced).is_err() && compact(&fx.record, &forced).is_err(), "{kind}");
    }
}

#[test]
fn routed_layers_sum_bit_exactly() {
    let mut rng = Rng::new(0x28);
    for kind in PayloadKind::ALL {
        for gated in [false, kind.supports_gate()] {
            let geom = FfnGeom { hidden: 256, d_in: 64, d_out: 32, gated };
            let layer = LayerFixture::generate(5, kind, geom, 16, 0x99, 0.3);
            assert!(layer.dead_units() > 0);
            let spec = spec_for(kind, geom).unwrap();
            let records: Vec<&[u8]> = layer.experts.iter().map(|e| e.record.as_slice()).collect();
            let dense = DenseLayer::new(spec, &records).unwrap();
            for policy in [Policy::default(), Policy { census: true, ..Policy::default() }, Policy { granularity: Granularity::Aligned, ..Policy::default() }] {
                let plans: Vec<PrunePlan> = layer.experts.iter().map(|e| policy.decide(kind, geom, &e.lossless_mask().unwrap()).unwrap().plan).collect();
                let masks: Vec<LiveMask> = plans.iter().map(|p| p.mask().clone()).collect();
                let pruned = PrunedLayer {
                    experts: layer
                        .experts
                        .iter()
                        .zip(&plans)
                        .map(|(e, p)| PrunedExpert::from_plan(spec, &compact(&e.record, p).unwrap(), p).unwrap())
                        .collect(),
                };
                let (mut vs_reference, mut vs_masked) = (Parity::default(), Parity::default());
                for top_k in [1usize, 2, 4, 8, 16] {
                    for _ in 0..3 {
                        let (x, r) = (input(&mut rng, 64), routes(&mut rng, 16, top_k));
                        let y = pruned.forward(&x, &r).unwrap();
                        vs_reference.merge(&Parity::compare(&dense.forward(&x, &r).unwrap(), &y));
                        vs_masked.merge(&Parity::compare(&dense.forward_masked(&masks, &x, &r).unwrap(), &y));
                    }
                }
                assert!(vs_reference.is_bit_exact() && vs_masked.is_bit_exact(), "{kind} gated={gated} {policy:?}: {vs_reference} / {vs_masked}");
                assert_eq!(vs_reference.outputs, 5 * 3 * 32);
            }
            assert!(dense.forward(&input(&mut rng, 64), &[(16, 0.5)]).is_err(), "a route to an expert the layer does not have");
        }
    }
}

#[test]
fn the_reference_expert_shape_is_bit_exact_and_sized_as_documented() {
    let geom = FfnGeom::NEMOCHONK_EXPERT;
    let mut rng = Rng::new(0x39);
    let inputs = some_inputs(&mut rng, 768, 2);

    // MXFP4, 711 scattered dead units — the median expert of the most affected block of the
    // reference checkpoint — plus one whole dead 32-unit scale group.
    let mut dead: Vec<usize> = Vec::new();
    while dead.len() < 711 {
        let u = rng.below(4096);
        if !(2048..2080).contains(&u) && !dead.contains(&u) {
            dead.push(u);
        }
    }
    let fx = ExpertFixture::generate(MX, geom, 41, &Planted { dead_units: dead, dead_groups: vec![64], ..Planted::default() });
    assert_eq!(fx.dead_units.len(), 743);
    let plan = Policy::default().decide(MX, geom, &fx.lossless_mask().unwrap()).unwrap().plan;
    assert_eq!((plan.n_live(), plan.n_cols(), plan.n_groups(), plan.is_aligned()), (3353, 3353, 127, false));
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &plan, &inputs);
    assert!(proof.bit_exact(), "{proof:?}");
    // [W1 codes | S1 | W2 codes | S2], each plane on a 128-byte boundary: 3353 rows of 384 B
    // codes and 24 B scales, 768 rows of ⌈3353 / 2⌉ B codes and 127 B scales.
    let up128 = |x: usize| x.div_ceil(128) * 128;
    assert_eq!(proof.compact_bytes, up128(3353 * 384) + up128(3353 * 24) + up128(768 * 1677) + up128(768 * 127));
    assert_eq!((proof.dense_bytes, proof.compact_bytes), (3_342_336, 2_753_536));

    // W25, three dead 64-unit blocks: an ordinary record of 3,904 hidden units.
    let fx = ExpertFixture::generate(W25, geom, 43, &Planted { dead_blocks: vec![0, 17, 63], ..Planted::default() });
    let plan = Policy::default().decide(W25, geom, &fx.lossless_mask().unwrap()).unwrap().plan;
    assert_eq!((plan.n_live(), plan.n_cols(), plan.n_groups(), plan.is_aligned()), (3904, 3904, 61, true));
    let mut proof = Proof::default();
    evaluate(&mut proof, &fx, &plan, &inputs);
    assert!(proof.bit_exact(), "{proof:?}");
    assert_eq!(proof.compact_bytes, RecordLayout::dense(W25, FfnGeom::new(3904, 768, 768)).unwrap().bytes, "the record of a smaller expert");
    assert_eq!((proof.dense_bytes, proof.compact_bytes), (1_769_472, 1_686_528));
}

#[test]
fn the_byte_counts_of_the_document_are_the_layouts() {
    // docs/V2_DEAD_NEURON_PRUNING.md §3.3 and §7, at the reference shape 4096 × 768 → 768.
    let geom = FfnGeom::NEMOCHONK_EXPERT;
    let dense = |kind: PayloadKind| RecordLayout::dense(kind, geom).unwrap().bytes;
    assert_eq!((dense(MX), dense(MX) / 4096), (3_342_336, 816));
    assert_eq!((dense(W25), dense(W25) / 4096), (1_769_472, 432));
    assert_eq!((dense(INT4), dense(INT4) / 4096), (3_653_632, 892));
    assert_eq!((dense(PayloadKind::RawF16), dense(PayloadKind::RawBf16), dense(PayloadKind::RawF16) / 4096), (12_582_912, 12_582_912, 3_072));
    assert_eq!(dense(PayloadKind::RawF32), 2 * 12_582_912);

    // What the default policy removes, and the index a visit then reads.
    let decide = |kind: PayloadKind, dead: Vec<usize>| {
        let d = Policy::default().decide(kind, geom, &LiveMask::from_dead_indices(4096, dead)).unwrap();
        (d.record_bytes_saved, d.index_bytes, d.plan.is_aligned())
    };
    // The record without one unit, whatever the index then costs.
    let unpriced = |kind: PayloadKind, dead: Vec<usize>| {
        Policy { census: true, ..Policy::default() }.decide(kind, geom, &LiveMask::from_dead_indices(4096, dead)).unwrap().record_bytes_saved
    };

    // MXFP4. One dead unit: a row of 384 B; its 24 B of scales stay inside the padded plane and
    // its nibble leaves the row length at ⌈4095 / 2⌉ B. Less than the 1,152 B of index: dense.
    assert_eq!(unpriced(MX, vec![7]), 384);
    assert_eq!(decide(MX, vec![7]), (0, 0, true));
    // Two dead units: two rows and one byte of every down_proj row.
    assert_eq!(decide(MX, vec![7, 1000]), (2 * 384 + 768, 512 + 640, false));
    // A whole scale group: 32 × 816 B, and nothing to index.
    assert_eq!(decide(MX, (0..32).collect()), (32 * 816, 0, true));
    // A group and one more unit. Removing all 33 saves 384 B more and costs the index; the policy
    // removes the group and leaves the unit.
    assert_eq!(unpriced(MX, (0..32).chain([100]).collect()), smaller_by(dense(MX), &[4063 * 384, 4063 * 24, 768 * 2032, 768 * 127]));
    assert_eq!(unpriced(MX, (0..32).chain([100]).collect()), 32 * 816 + 384);
    assert_eq!(decide(MX, (0..32).chain([100]).collect()), (32 * 816, 0, true));

    // W25: a unit alone is not lossless (`w25_units_go_only_as_whole_rotated_blocks`); a block is
    // 64 rows of 216 B, 12,288 B of codes and 1,536 B of scales.
    assert_eq!(decide(W25, (64..128).collect()), (27_648, 0, true));
    assert_eq!(27_648, 64 * 216 + 12_288 + 1_536);

    // INT4: rows go in tiles of 16 (7,168 B); a whole group also takes 296 B out of each of the
    // 48 down_proj tiles, which are then padded to 128 B again.
    assert_eq!(decide(INT4, (0..16).collect()), (7_168, 512 + 640, false));
    assert_eq!(decide(INT4, (0..32).collect()), (2 * 7_168 + 48 * (37_888 - (127usize * 296).div_ceil(128) * 128), 0, true));

    // Raw: a row and a column of 1,536 B each, never an index.
    assert_eq!(decide(PayloadKind::RawF16, vec![7]), (3_072, 0, true));
    assert_eq!(decide(PayloadKind::RawBf16, vec![7, 9, 4000]), (3 * 3_072, 0, true));
}

/// Bytes by which a record of these planes, each padded to 128 B, is smaller than `dense`.
fn smaller_by(dense: usize, planes: &[usize]) -> usize {
    dense - planes.iter().map(|p| p.div_ceil(128) * 128).sum::<usize>()
}

/// A model with a layer of every kind, gated and not, and a different dead pattern per expert.
fn model() -> FixtureSource {
    let layer = |id: u32, kind: PayloadKind, geom: FfnGeom, n: usize| (format!("layers.{id}"), LayerFixture::generate(id, kind, geom, n, 0x51, 0.25));
    FixtureSource::new(vec![
        layer(3, MX, FfnGeom::new(256, 64, 64), 12),
        layer(4, W25, FfnGeom::new(256, 64, 64), 12),
        layer(7, INT4, FfnGeom::new(128, 64, 32), 6),
        layer(8, INT4, FfnGeom::gated(128, 64, 32), 6),
        layer(9, PayloadKind::RawF16, FfnGeom::new(200, 48, 24), 5),
        layer(12, PayloadKind::RawBf16, FfnGeom::gated(96, 40, 24), 5),
        layer(13, PayloadKind::RawF32, FfnGeom::new(257, 33, 5), 4),
        layer(40, MX, FfnGeom::new(128, 64, 64), 8),
    ])
}

#[test]
fn what_a_pack_stores_evaluates_bit_exactly_against_its_source() {
    let source = model();
    let everything = ParityOptions { per_layer: None, inputs: 3, routes: 4, ..ParityOptions::default() };
    for policy in [Policy::default(), Policy { census: true, ..Policy::default() }, Policy { granularity: Granularity::Aligned, ..Policy::default() }] {
        for masks_only in [false, true] {
            let opts = RepackOptions { policy, masks_only, threads: 2, ..RepackOptions::default() };
            let (out, report) = repack_to(&source, MaskSource::Scan { epsilon: None }, Cursor::new(Vec::new()), &opts).unwrap();
            let blob = out.into_inner();
            let view = PackView::parse(&blob).unwrap();
            view.verify().unwrap();
            assert!(view.header().is_lossless() && view.header().has_records() != masks_only);
            assert!(report.header.pruned_units() > 0 && report.compact_bytes() < report.dense_bytes());
            let parity = verify_parity(&source, &view, &everything).unwrap();
            assert_eq!(parity.experts, 58);
            // At least the one expert per layer that was built with whole dead blocks.
            assert!(parity.pruned_experts >= 8, "{policy:?}: {}", parity.to_markdown());
            assert!(
                parity.reference_vs_pruned.is_bit_exact() && parity.masked_vs_pruned.is_bit_exact() && parity.layer_reference_vs_pruned.is_bit_exact(),
                "{policy:?}: {}",
                parity.to_markdown()
            );
            assert!(parity.holds() && parity.lossless_claimed);
            assert_eq!((parity.dense_bytes, parity.compact_bytes), (report.dense_bytes(), report.compact_bytes()));
        }
        // The same proof without a pack.
        let proved = prove_parity(&source, &policy, &everything).unwrap();
        assert!(proved.holds() && proved.reference_vs_pruned.is_bit_exact() && proved.experts == 58, "{policy:?}");
    }
}

#[test]
fn fewer_routes_and_compact_experts_go_together() {
    // Lever L6 decides which experts a row reads, and a pack how many bytes each of them is. The
    // routes that calibrated thresholds keep sum up to the same bits over either form of the experts.
    let source = model();
    let census = RepackOptions { policy: Policy { census: true, ..Policy::default() }, ..RepackOptions::default() };
    let packed = |masks_only| {
        let opts = RepackOptions { masks_only, ..census.clone() };
        repack_to(&source, MaskSource::Scan { epsilon: None }, Cursor::new(Vec::new()), &opts).unwrap().0.into_inner()
    };
    let (blob, masks) = (packed(false), packed(true));
    let view = PackView::parse(&blob).unwrap();

    // Three windows of three rows in every layer; layer 13 is one whose routes are not pruned.
    let mut rng = Rng::new(0x16);
    let mut trace = RouteTrace::default();
    let mut windows: Vec<(usize, Vec<Vec<Route>>)> = Vec::new();
    for i in (0..source.fixtures().len()).cycle().take(3 * source.fixtures().len()) {
        let layer = &source.fixtures()[i];
        let rows: Vec<Vec<Route>> = (0..3).map(|_| routes(&mut rng, layer.experts.len(), 4)).collect();
        trace.push(layer.layer_id, &rows).unwrap();
        windows.push((i, rows));
    }
    let replay = Replay::new(&trace, &[13]).unwrap();
    let best = replay.calibrate(Goal { mean_active: Some(2.5), max_kl: None }).unwrap().best;
    assert!(best.score.mean_active <= 2.5 && best.score.mean_active > 2.3, "{best:?}");

    let (mut parity, mut kept_in_all, mut by_hand) = (Parity::default(), 0, Reads { bytes: Some((0, 0)), ..Reads::default() });
    for (i, rows) in &windows {
        let (fixture, layer) = (&source.fixtures()[*i], view.layer(*i).unwrap());
        let spec = spec_for(fixture.kind, fixture.geom).unwrap();
        let records: Vec<&[u8]> = fixture.experts.iter().map(|e| e.record.as_slice()).collect();
        let dense = DenseLayer::new(spec, &records).unwrap();
        let compact = |e: u32| {
            let expert = layer.expert(e).unwrap();
            PrunedExpert::new(spec, expert.record().unwrap(), &expert.mask_words(), &expert.ait()).unwrap()
        };
        let pruned = PrunedLayer { experts: (0..records.len() as u32).map(compact).collect() };
        let mut read = BTreeSet::new();
        for row in rows {
            let kept = if fixture.layer_id == 13 { row.clone() } else { kept_routes(row, best.thresholds, 3.16) };
            let x = input(&mut rng, fixture.geom.d_in);
            parity.merge(&Parity::compare(&dense.forward(&x, &kept).unwrap(), &pruned.forward(&x, &kept).unwrap()));
            kept_in_all += kept.len();
            read.extend(kept.iter().map(|r| r.0));
        }
        // What the kernels would read of this window: every expert once, its stored record, and its
        // mask and index rows if a scale group of it has lost units.
        let (mut dense_bytes, mut pack_bytes) = by_hand.bytes.unwrap();
        for &e in &read {
            let entry = layer.expert(e as u32).unwrap().entry;
            let index = if entry.is_aligned() { 0 } else { mask_stride(fixture.geom.hidden) + ait_stride(fixture.geom.hidden) };
            dense_bytes += records[e].len() as u64;
            pack_bytes += u64::from(entry.record_bytes) + index as u64;
        }
        by_hand = Reads { windows: by_hand.windows + 1, records: by_hand.records + read.len() as u64, bytes: Some((dense_bytes, pack_bytes)) };
    }
    assert!(parity.is_bit_exact(), "{parity}");
    assert_eq!(kept_in_all as f64 / (3 * windows.len()) as f64, best.score.mean_active);
    let (dense_bytes, pack_bytes) = by_hand.bytes.unwrap();
    assert!(pack_bytes < dense_bytes);
    for pack in [&view, &PackView::parse(&masks).unwrap()] {
        let visits = VisitBytes::of_pack(pack).unwrap();
        assert_eq!(replay.reads(best.thresholds, Some(&visits)).unwrap(), by_hand, "a pack of masks only is priced as the one with records");
    }
}

#[test]
fn masks_of_one_kind_applied_to_another_are_flagged_and_still_exact_to_the_mask() {
    // The census of a checkpoint (MXFP4, where a dead unit is visible) handed to an artifact that
    // stores the same experts in W25, where the unit's column is no longer zero: the situation of
    // the reference model. The repacker refuses, then does it when told the loss is accepted.
    let (geom, n) = (FfnGeom::new(256, 64, 64), 8);
    let checkpoint = FixtureSource::new(vec![("layers.3".into(), LayerFixture::generate(3, MX, geom, n, 0x61, 0.3))]);
    let artifact = FixtureSource::new(vec![("blk.3.moe.experts".into(), LayerFixture::generate(3, W25, geom, n, 0x62, 0.0))]);
    let census = RepackOptions { policy: Policy { census: true, ..Policy::default() }, masks_only: true, ..RepackOptions::default() };
    let (out, report) = repack_to(&checkpoint, MaskSource::Scan { epsilon: None }, Cursor::new(Vec::new()), &census).unwrap();
    assert_eq!(report.header.pruned_units() as usize, checkpoint.fixtures()[0].dead_units(), "a census records every dead unit");
    let masks = out.into_inner();
    let masks = PackView::parse(&masks).unwrap();
    masks.verify().unwrap();

    let refused = repack_to(&artifact, MaskSource::Pack(&masks), Cursor::new(Vec::new()), &RepackOptions::default());
    assert!(matches!(refused, Err(PruneError::NotLossless(_))), "{:?}", refused.err());

    let lossy = RepackOptions { allow_lossy: true, ..RepackOptions::default() };
    let (out, report) = repack_to(&artifact, MaskSource::Pack(&masks), Cursor::new(Vec::new()), &lossy).unwrap();
    assert!(!report.header.is_lossless() && report.header.pruned_units() > 0);
    assert_eq!(report.header.criterion, sparkplug_prune::mask::Criterion::External);
    let blob = out.into_inner();
    let view = PackView::parse(&blob).unwrap();
    view.verify().unwrap();
    let parity = verify_parity(&artifact, &view, &ParityOptions { per_layer: None, ..ParityOptions::default() }).unwrap();
    assert!(parity.masked_vs_pruned.is_bit_exact() && !parity.reference_vs_pruned.is_bit_exact());
    assert!(parity.holds() && !parity.lossless_claimed, "a pack that claims nothing more than its mask holds");

    // A pack for another model is refused by shape.
    let other = FixtureSource::new(vec![("layers.3".into(), LayerFixture::generate(3, W25, FfnGeom::new(128, 64, 64), n, 1, 0.0))]);
    assert!(repack_to(&other, MaskSource::Pack(&masks), Cursor::new(Vec::new()), &lossy).is_err());
    // And a pack is refused against a source it was not made from.
    assert!(matches!(verify_parity(&checkpoint, &view, &ParityOptions::default()), Err(PruneError::Invalid(_))));
}

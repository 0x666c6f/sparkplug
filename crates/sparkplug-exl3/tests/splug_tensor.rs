//! The `TRELLIS_T16` tensor (ADR-010 "The tensor") outside the crate that defines it: a hybrid recipe goes through a
//! `.splug` image and the reader of `sparkplug-format`, and a record of the real size is decoded as a kernel does it.
use rayon::prelude::*;
use sparkplug_core::layouts::{ExpertGeom, W25_SIGN_MASK};
use sparkplug_core::numerics::{f16_to_f32, wht64_rotate};
use sparkplug_core::weights::{TensorRole, WeightStore};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_exl3::budget::{artifact_bytes, EXPERT};
use sparkplug_exl3::lane::{fragment, LANES, LANE_WEIGHTS};
use sparkplug_exl3::matrix::{rotate_input, sub_pos, SEQ, SUB};
use sparkplug_exl3::metrics::sqnr_db;
use sparkplug_exl3::recipe::{hybrid_ladder, Granularity, RateOption, RecipeProblem, RouteModel, MOE_BLOCKS};
use sparkplug_exl3::synth::{expert_like, gaussian, trellis_expert, ExpertLike};
use sparkplug_exl3::tensor::{write_tensor, FORMAT_ID};
use sparkplug_exl3::{Codebook, TailBiting, TrellisExpert, TrellisMatrix, TrellisSpec, TrellisTensor};
use sparkplug_format::checksum::crc32c;
use sparkplug_format::image::ImageBuilder;
use sparkplug_format::tables::SectionKind;
use sparkplug_format::MemStore;

const SMALL: ExpertGeom = ExpertGeom { n_mid: 128, k_lat: 64 };

/// `W · x` for a row-major matrix with `x.len()` columns.
fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// `W1` and `W2` of a small synthetic routed expert, as a checkpoint has them: not rotated.
fn weights(seed: u64) -> [Vec<f32>; 2] {
    [expert_like(seed, SMALL.n_mid, SMALL.k_lat, &ExpertLike::default()), expert_like(seed + 1, SMALL.k_lat, SMALL.n_mid, &ExpertLike::default())]
}

#[test]
fn a_hybrid_recipe_goes_through_a_splug_file() {
    // The bytes of exl3-2.0 as a rate per routed expert. The budget is that of the artifact, so the most routed
    // experts get the bits; six of the 512, from the most to the least routed, stand for the block.
    let problem = RecipeProblem { granularity: Granularity::Expert, routes: RouteModel::zipf(1.0), ..RecipeProblem::new(hybrid_ladder(7, 16).unwrap()) };
    let recipe = problem.solve_artifact(artifact_bytes(RateOption::trellis(4, 4).unwrap().record_bytes)).unwrap().recipe;
    let sample = [0usize, 30, 60, 120, 240, 511];
    let blocks = [0usize, 27];

    let mut image = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::W25_INT4_MXFP8);
    let mut written: Vec<Vec<TrellisExpert>> = Vec::new();
    for b in blocks {
        let specs = recipe.block_specs(b, 10, Codebook::Inst3).unwrap();
        let experts: Vec<TrellisExpert> = sample
            .par_iter()
            .map(|&e| {
                let [mut w1, mut w2] = weights((1_000 * b + 2 * e) as u64);
                rotate_input(&mut w1, SMALL.k_lat);
                rotate_input(&mut w2, SMALL.n_mid);
                TrellisExpert::quantize_split(&w1, &w2, SMALL, specs[e].0, specs[e].1, TailBiting::TwoPass).unwrap()
            })
            .collect();
        let (directory, bytes) = write_tensor(SMALL, &experts).unwrap();
        let block = MOE_BLOCKS[b];
        let section = image.section(SectionKind::Experts, block as u32, 0).unwrap();
        image.tensor(section, directory.descriptor(&format!("blk.{block}.moe.experts"), block as u16), bytes).unwrap();
        written.push(experts);
    }

    let store = MemStore::from_bytes(&image.build().unwrap()).unwrap();
    for (b, experts) in blocks.into_iter().zip(&written) {
        let view = store.tensor(TensorRole::MoeExperts, Some(MOE_BLOCKS[b] as u16)).unwrap();
        // Fails when `TensorFormat` lists the id: as the trellis, this line goes; as anything else, FORMAT_ID moves.
        assert_eq!((view.desc.format, view.desc.format()), (FORMAT_ID, None));
        assert_eq!(view.desc.crc32c, crc32c(view.host));
        let tensor = TrellisTensor::open(view.desc, view.host).unwrap();
        tensor.verify().unwrap();
        let mut sizes = Vec::new();
        for (e, expert) in experts.iter().enumerate() {
            let read = tensor.expert(e).unwrap();
            assert_eq!(&read, expert, "block {}, record {e}", MOE_BLOCKS[b]);
            sizes.push(tensor.record(e).len());
            // What the kernel computes with the stored weights, Ŵ · rotate(x), is W · x with the error of the weights.
            let (d1, d2) = read.dequantize();
            for (i, (w, d)) in weights((1_000 * b + 2 * sample[e]) as u64).iter().zip([d1, d2]).enumerate() {
                let x = gaussian(77 + e as u64, w.len() / [SMALL.n_mid, SMALL.k_lat][i]);
                let mut rotated = x.clone();
                wht64_rotate(&mut rotated, W25_SIGN_MASK);
                let mut basis = w.clone();
                rotate_input(&mut basis, x.len());
                let (of_weights, of_product) = (sqnr_db(&basis, &d), sqnr_db(&matvec(w, &x), &matvec(&d, &rotated)));
                assert!(of_weights > 7.0 && (of_product - of_weights).abs() < 2.5, "W{} of record {e}: {of_weights} dB, product {of_product} dB", i + 1);
                assert!(sqnr_db(&matvec(w, &x), &matvec(&d, &x)) < 1.0, "the weights are stored in the rotated basis");
            }
        }
        assert!(sizes.windows(2).all(|s| s[0] >= s[1]) && sizes[0] > sizes[5], "the most routed experts have the largest records: {sizes:?}");
    }
}

/// Every weight of `m`, from the words a lane loads, the hash and the two scales, in the order of ADR-010.
fn decode_by_lane(m: &TrellisMatrix) -> Vec<f32> {
    let (subs, bytes) = (m.cols / SUB, m.spec.stream_bytes());
    let mut out = vec![0f32; m.rows * m.cols];
    out.par_chunks_mut(SUB * m.cols).enumerate().for_each(|(tile, rows)| {
        for sub in 0..subs {
            let i = tile * subs + sub;
            let (stream, sub_scale) = (&m.streams[i * bytes..(i + 1) * bytes], f16_to_f32(m.sub_scales[i]));
            for lane in 0..LANES {
                for (e, raw) in fragment(&m.spec, stream, lane).into_iter().enumerate() {
                    let (r, c) = sub_pos(LANE_WEIGHTS * lane + e);
                    rows[r * m.cols + sub * SUB + c] = raw * sub_scale * f16_to_f32(m.row_scales[tile * SUB + r]);
                }
            }
        }
    });
    out
}

#[test]
fn a_record_of_the_real_size_decodes_by_lane_to_the_same_bits() {
    // 1.75 bits, the split record of the hybrid recipes: 1,435,136 bytes behind a directory of one line.
    let spec = |h: u32| TrellisSpec::new(14, h, SEQ, Codebook::Inst3).unwrap();
    let (directory, bytes) = write_tensor(EXPERT, &[trellis_expert(2026, EXPERT, spec(3), spec(4))]).unwrap();
    assert_eq!((bytes.len(), directory.range(0)), (1_435_264, 128..1_435_264));
    let desc = directory.descriptor("blk.3.moe.experts", 3);
    let expert = TrellisTensor::open(&desc, &bytes).unwrap().expert(0).unwrap();
    let (w1, w2) = expert.dequantize();
    for (m, w) in [(&expert.w1, w1), (&expert.w2, w2)] {
        let by_lane = decode_by_lane(m);
        assert_eq!(by_lane.len(), 4096 * 768);
        assert!(by_lane.iter().zip(&w).all(|(a, b)| a.to_bits() == b.to_bits()), "[{}, {}]", m.rows, m.cols);
    }
}

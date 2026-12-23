//! The claim of docs/V2_SHORTLIST_QUANT.md §2.6, checked from outside the crate: whatever the
//! screen, the context and the sampling parameters, the two-stage head returns the token of
//! `sparkplug_core::sampler::sample_logits` on the exact logits of the whole vocabulary, and what
//! it reports about the step (the kept count, the log-probability, the proof) is true.
use std::ops::Range;

use rayon::prelude::*;
use sparkplug_core::ids::TokenId;
use sparkplug_core::sampler::{kept_candidates, sample_logits};
use sparkplug_exl3::budget::PRACTICAL_GB_S;
use sparkplug_exl3::synth::{normal_at, uniform_at};
use sparkplug_shortlist::estimator::{full_head, project, tolerated_relative_error, two_stage, HeadFormat, TwoStage, HALF_VOCAB};
use sparkplug_shortlist::fp::widen;
use sparkplug_shortlist::synth::{ContextSpec, HeadSpec, SynthHead};
use sparkplug_shortlist::trellis::trellis_screen;
use sparkplug_shortlist::{
    Basis, ByteModel, Decision, ExactHead, ExactRows, LowRankScreen, Proof, QuantizedScreen, Request, Screen, Tally, TieredScreen, TwoStageHead,
};

/// The six regimes of the benchmark.
fn regimes() -> Vec<ContextSpec> {
    let shapes = [ContextSpec::peaked(), ContextSpec::typical(), ContextSpec::flat()];
    shapes.into_iter().chain(shapes.into_iter().map(ContextSpec::anisotropic)).collect()
}

/// A basis calibrated on anisotropic hidden vectors no test measures.
fn calibrated(synth: &SynthHead, rank: usize) -> Basis {
    let samples: Vec<Vec<f32>> = (0..48u64).map(|i| synth.context(&ContextSpec::peaked().anisotropic(), 500_000 + i).unwrap().h).collect();
    Basis::calibrate(&samples, rank, 6, 3).unwrap()
}

/// One screen of every kind, from far too coarse to exact.
fn screens(synth: &SynthHead) -> Vec<Box<dyn Screen>> {
    let head = &synth.head;
    let (vocab, dim) = (head.vocab(), head.dim());
    let basis = calibrated(synth, 16);
    // Three vectors that are neither unit nor orthogonal: the bounds hold for any basis.
    let skewed = Basis::raw((0..3 * dim as u64).map(|i| 0.3 + normal_at(77, 0, i) as f64).collect(), dim).unwrap();
    let mut all: Vec<Box<dyn Screen>> = Vec::new();
    for bits in [2u32, 4, 5, 6, 8] {
        all.push(Box::new(QuantizedScreen::uniform(head, bits).unwrap()));
    }
    all.push(Box::new(LowRankScreen::new(head, basis.clone(), None).unwrap()));
    for bits in [3u32, 5, 7] {
        all.push(Box::new(LowRankScreen::new(head, basis.clone(), Some(bits)).unwrap()));
    }
    all.push(Box::new(LowRankScreen::new(head, skewed, Some(6)).unwrap()));
    all.push(Box::new(trellis_screen(head, 4, 8).unwrap()));
    all.push(Box::new(trellis_screen(head, 7, 8).unwrap()));
    let tiers: Vec<Box<dyn Screen>> = vec![
        Box::new(ExactRows::new(head, 0..vocab / 16, 16.0).unwrap()),
        Box::new(QuantizedScreen::uniform_rows(head, vocab / 16..vocab / 4, 6).unwrap()),
        Box::new(LowRankScreen::rows(head, vocab / 4..vocab, basis, Some(5)).unwrap()),
    ];
    all.push(Box::new(TieredScreen::new(tiers).unwrap()));
    all.push(Box::new(ExactRows::new(head, 0..vocab, 16.0).unwrap()));
    all
}

/// Greedy, then sampling parameters drawn from the ranges a request may use.
fn requests(context: u64) -> Vec<Request> {
    let pick = |stream: u32, k: u64, options: &[f32]| options[(uniform_at(900 + context, stream, k) * options.len() as f32) as usize % options.len()];
    let mut all = vec![Request::greedy(), Request::nucleus(1.0, 0.9, context, 3)];
    for k in 0..6u64 {
        all.push(Request {
            temperature: pick(0, k, &[0.3, 0.7, 1.0, 1.0, 1.5]),
            top_k: pick(1, k, &[0.0, 0.0, 1.0, 5.0, 40.0]) as u32,
            top_p: pick(2, k, &[1.0, 1.0, 0.95, 0.9, 0.5]),
            min_p: pick(3, k, &[0.0, 0.0, 0.005, 0.05, 0.3]),
            seed: 1_000 * context + k,
            position: 17 * k + context,
        });
    }
    all
}

/// How many tokens the reference sampler keeps: `sparkplug_core::sampler::kept_candidates`, then
/// `top_k` and `top_p` as `sampler::draw` cuts them.
fn reference_kept(logits: &[f32], request: &Request) -> usize {
    if request.temperature == 0.0 {
        return 1;
    }
    let kept = kept_candidates(logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l)), request.temperature, request.min_p);
    let mut keep = kept.len();
    if request.top_k > 0 {
        keep = keep.min(request.top_k as usize);
    }
    if request.top_p < 1.0 {
        let mut total = 0.0f64;
        for k in &kept[..keep] {
            total += k.2;
        }
        let (mut cum, mut n) = (0.0f64, 0);
        for k in &kept[..keep] {
            n += 1;
            cum += k.2;
            if cum >= request.top_p as f64 * total {
                break;
            }
        }
        keep = n.max(1);
    }
    keep
}

/// Checks a decision, and everything it says about its step, against the reference sampler on the
/// exact logits of the whole vocabulary. Returns the token.
fn check(decision: &Decision, full: &[f32], request: &Request, what: &str) -> TokenId {
    let reference = sample_logits(full, request.temperature, request.top_k, request.top_p, request.min_p, request.seed, request.position);
    assert_eq!(decision.token, reference.token, "{what}, {request:?}: {decision:?}");
    let (low, high) = decision.logprob;
    assert!(low <= reference.logprob && reference.logprob <= high && high <= 0.0, "{what}, {request:?}: {reference:?}, {decision:?}");
    assert!(decision.tiles <= decision.rescored && decision.tiles * 16 >= decision.rescored, "{what}: {decision:?}");
    let Some(proof) = decision.proof else {
        assert_eq!(decision.kept, (1, full.len()));
        return reference.token;
    };
    // Where no row is left out there is nothing to be above, and the best logit may be −∞ like the bound.
    assert!(decision.margin() > 0.0 || decision.rescored == full.len(), "{what}, {request:?}: a certificate has a safe candidate, {decision:?}");
    let kept = reference_kept(full, request);
    assert!(decision.kept.0 <= kept && kept <= decision.kept.1, "{what}, {request:?}: the sampler keeps {kept}, {decision:?}");
    match proof {
        Proof::Top1 => assert_eq!((request.temperature, decision.kept), (0.0, (1, 1))),
        Proof::Set => assert!(request.temperature > 0.0 && decision.kept == (kept, kept), "{what}, {request:?}: {kept} kept, {decision:?}"),
        Proof::Draw => assert!(request.temperature > 0.0),
    }
    reference.token
}

#[test]
fn every_screen_gives_the_token_of_the_full_head() {
    let synth = SynthHead::generate(HeadSpec::new(2_048, 512)).unwrap();
    let head = &synth.head;
    let screens = screens(&synth);
    let ladder = [32usize, 128, 512];
    let mut tally = Tally::new(&ladder);
    let mut certified_by_screen = vec![0u32; screens.len()];
    let (mut decisions, mut rows_behind_a_probe) = (0u32, 0u64);
    for (r, spec) in regimes().iter().enumerate() {
        for index in 0..5u64 {
            let context = synth.context(spec, 10 * r as u64 + index).unwrap();
            let full = head.logits(&context.h);
            let top = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let wide = widen(&context.h);
            for (s, screen) in screens.iter().enumerate() {
                let two = TwoStageHead::new(head, screen.as_ref()).unwrap().with_ladder(&ladder).unwrap();
                let screened = two.screen(&context.h).unwrap();
                // The interval of every row holds its exact sum, and its upper end, cast, its exact logit.
                for (row, &logit) in full.iter().enumerate() {
                    let (low, high) = screened.interval(row);
                    let sum = head.sum(row, &wide);
                    assert!(low <= sum && sum <= high, "{}: row {row} has {sum} outside [{low}, {high}]", screen.name());
                    assert!(logit <= high as f32 && logit >= low as f32);
                }
                assert!(screened.enough(top) <= screened.needed(), "{}: one radius cannot ask for more than two", screen.name());
                let probed = TwoStageHead::new(head, screen.as_ref()).unwrap().with_ladder(&ladder).unwrap().with_probe(TwoStageHead::PROBE);
                for request in requests(100 * r as u64 + index) {
                    // Once with the full logits at hand and once without: the same decision.
                    let decision = two.decide_with(&screened, &request, Some(&full)).unwrap();
                    assert_eq!(decision, two.decide(&screened, &request).unwrap());
                    let what = format!("{}, {} {}, context {index}", screen.name(), spec.name, if spec.anisotropic { "anisotropic" } else { "isotropic" });
                    let token = check(&decision, &full, &request, &what);
                    if decision.fallback() {
                        assert_eq!(decision.rescored, 512, "{what}: a fallback has tried every rung");
                    } else {
                        certified_by_screen[s] += 1;
                    }
                    // Behind a probe the candidates are others, the token is not.
                    let behind = probed.decide_with(&screened, &request, Some(&full)).unwrap();
                    assert_eq!(check(&behind, &full, &request, &what), token);
                    assert!((TwoStageHead::PROBE..=512).contains(&behind.rescored));
                    rows_behind_a_probe += behind.rescored as u64;
                    tally.record(&decision, screened.needed(), screened.enough(top), token);
                    decisions += 1;
                }
            }
        }
    }
    assert_eq!((tally.steps, tally.mismatches), (decisions as u64, 0));
    assert_eq!(decisions as usize, 6 * 5 * screens.len() * 8);
    // Every outcome occurs often enough for the equalities above to mean something.
    assert!(tally.top1 >= 100 && tally.set >= 200 && tally.draw >= 50 && tally.fallbacks >= 200, "{tally:?}");
    assert!(tally.certified.iter().all(|&n| n >= 20), "every rung certifies some steps: {:?}", tally.certified);
    assert!(rows_behind_a_probe < tally.rows, "{rows_behind_a_probe} rows rescored behind a probe, {} by the ladder alone", tally.rows);
    // The exact screen certifies every step, the coarsest ones none, and a finer code never fewer than a coarser one.
    let per_screen = 6 * 5 * 8;
    assert_eq!(certified_by_screen[screens.len() - 1], per_screen);
    assert_eq!(certified_by_screen[5], 0, "a basis alone bounds nothing of rows that lie outside it");
    assert!(certified_by_screen[0] < per_screen / 4, "2 bits: {certified_by_screen:?}");
    assert!(certified_by_screen[..5].windows(2).all(|w| w[0] <= w[1]), "uniform codes by bits: {certified_by_screen:?}");
    assert!(certified_by_screen[6..9].windows(2).all(|w| w[0] <= w[1]), "codes beside a basis by bits: {certified_by_screen:?}");
}

/// Values drawn one after the other from one stream.
struct Draws {
    seed: u64,
    drawn: u64,
}

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.drawn += 1;
        uniform_at(self.seed, 1, self.drawn) as f64
    }

    fn normal(&mut self) -> f64 {
        self.drawn += 1;
        normal_at(self.seed, 2, self.drawn) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize
    }

    fn pick<T: Copy>(&mut self, options: &[T]) -> T {
        options[self.below(options.len())]
    }

    /// `n` weights or hidden values: Gaussian; small integers, for ties; over nine orders of magnitude;
    /// for the most part zeros, of either sign; from the ends of the range of a single.
    fn values(&mut self, n: usize, scale: f64) -> Vec<f32> {
        let kind = self.pick(&[0, 0, 0, 1, 2, 3, 4]);
        let value = |draws: &mut Self| match kind {
            0 => (draws.normal() * scale) as f32,
            1 => draws.below(5) as f32 - 2.0,
            2 => (draws.normal() * scale * 10f64.powi(draws.below(9) as i32 - 4)) as f32,
            3 if draws.uniform() < 0.8 => draws.pick(&[0.0, -0.0]),
            3 => (draws.normal() * scale) as f32,
            _ => draws.pick(&[1e-45, -1e-45, 3e38, -3e38, 1.0, -1.0, 0.0, 1e-38, 1e20]),
        };
        (0..n).map(|_| value(self)).collect()
    }

    /// A screen of `head` of any kind, with a joint radius or without.
    fn screen(&mut self, head: &ExactHead) -> Box<dyn Screen> {
        let (vocab, dim, joint) = (head.vocab(), head.dim(), self.uniform() < 0.6);
        let codes = |screen: QuantizedScreen| -> Box<dyn Screen> { Box::new(if joint { screen.with_joint_radius(head).unwrap() } else { screen }) };
        let split = |draws: &mut Self, rows: Range<usize>| -> Box<dyn Screen> {
            let (rank, scale) = (1 + draws.below(4), draws.pick(&[1.0, 1.0, 0.3, 1e-10, 1e10, 1e-90, 1e-200, 1e200]));
            let vectors: Vec<f64> = (0..rank * dim).map(|_| draws.normal() * scale).collect();
            let basis = if draws.uniform() < 0.5 { Basis::orthonormal(vectors, dim) } else { Basis::raw(vectors, dim) };
            let screen = LowRankScreen::rows(head, rows, basis.unwrap(), draws.pick(&[None, Some(2), Some(5), Some(8)])).unwrap();
            Box::new(if joint { screen.with_joint_radius(head).unwrap() } else { screen })
        };
        match self.below(6) {
            0 | 1 => codes(QuantizedScreen::uniform(head, 1 + self.below(8) as u32).unwrap()),
            2 => split(self, 0..vocab),
            3 if dim % 64 == 0 => codes(QuantizedScreen::q2_g64(head).unwrap()),
            4 if vocab >= 3 => {
                let (hot, warm) = (vocab / 3, vocab / 3 * 2);
                let exact = Box::new(ExactRows::new(head, 0..hot, 16.0).unwrap());
                Box::new(TieredScreen::new(vec![exact, codes(QuantizedScreen::uniform_rows(head, hot..warm, 6).unwrap()), split(self, warm..vocab)]).unwrap())
            }
            _ => Box::new(ExactRows::new(head, 0..vocab, 16.0).unwrap()),
        }
    }
}

/// Decisions on one head no model would have, of `least` rows or some more, with ten requests from the ends of
/// their ranges: how many end in each proof and in the full pass.
fn on_a_head_of_any_kind(case: u64, least: usize) -> [u64; 4] {
    let draws = &mut Draws { seed: 0x5EED_0000 + case, drawn: 0 };
    let (vocab, dim) = (least + draws.below(120), draws.pick(&[1, 2, 3, 8, 9, 16, 64]));
    let scale = draws.pick(&[1.0, 1.0, 1.0, 0.1, 1e3, 1e-20, 1e15, 1e-38, 1e30]);
    let mut rows = draws.values(vocab * dim, scale);
    // Now and then a row twice, for a tie the ids have to break.
    let (from, to) = (draws.below(vocab), draws.below(vocab));
    if draws.uniform() < 0.3 {
        rows.copy_within(from * dim..(from + 1) * dim, to * dim);
    }
    let head = ExactHead::new(vocab, dim, rows).unwrap();
    let scale = draws.pick(&[1.0, 1.0, 3.0, 10.0, 0.01, 1e-20, 1e10, 1e-38, 1e30]);
    let mut h = draws.values(dim, scale);
    // Towards one row, for a clear winner.
    let (row, length) = (draws.below(vocab), draws.pick(&[0.0, 1.0, 5.0, 20.0]));
    let norm = head.row(row).iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    if length * norm > 0.0 {
        h.iter_mut().zip(head.row(row)).for_each(|(h, &w)| *h = *h * 0.1 + (length / norm * w as f64) as f32);
    }
    let (full, wide, screen) = (head.logits(&h), widen(&h), draws.screen(&head));
    let what = format!("case {case}, [{vocab}, {dim}], {}", screen.name());

    let mut ladder = vec![1 + draws.below(30)];
    for _ in 0..draws.below(3) {
        ladder.push(ladder[ladder.len() - 1] + 1 + draws.below(30.max(least)));
    }
    let with_ladder = |ladder: &[usize]| TwoStageHead::new(&head, screen.as_ref()).unwrap().with_ladder(ladder).unwrap();
    let (two, probed) = (with_ladder(&ladder), with_ladder(&ladder).with_probe(1 + draws.below(8)));
    let step = two.screen(&h).unwrap();
    let errors: Vec<f64> = (0..vocab)
        .map(|row| {
            let ((low, high), sum) = (step.interval(row), head.sum(row, &wide));
            assert!(low <= sum && sum <= high, "{what}: row {row} has {sum:e} outside [{low:e}, {high:e}]");
            sum - step.score(row)
        })
        .collect();
    let together = errors.iter().map(|e| e * e).sum::<f64>().sqrt();
    assert!(together <= step.joint_radius() * (1.0 + 1e-12) || step.joint_radius() == f64::INFINITY, "{what}: {together:e} beyond {:e}", step.joint_radius());
    // The two counts a screen gives: as many candidates prove the argmax, and of the smaller one not one fewer.
    let (needed, enough) = (step.needed(), step.enough(full.iter().copied().fold(f32::NEG_INFINITY, f32::max)));
    assert!(1 <= enough && enough <= needed && needed <= vocab, "{what}: {enough} are enough, {needed} are asked for");
    let proven = |candidates: usize| !with_ladder(&[candidates]).step(&h, &Request::greedy()).unwrap().fallback();
    assert!(proven(needed) && proven(enough) && (enough == 1 || !proven(enough - 1)), "{what}: {enough} are enough, {needed} are asked for");
    let scored = (0..vocab).all(|row| step.score(row).is_finite());

    let mut seen = [0; 4];
    for position in 0..10 {
        let request = Request {
            temperature: draws.pick(&[0.0, -0.0, 1e-45, 1e-38, 1e-30, 1e-5, 0.1, 0.5, 1.0, 1.0, 1.0, 3.0, 100.0, 1e30, 3e38]),
            top_k: draws.pick(&[0, 0, 0, 1, 2, 5, 40, vocab as u32, u32::MAX]),
            top_p: draws.pick(&[1.0, 1.0, 1.0, 0.999999, 0.95, 0.9, 0.5, 0.1, 1e-30, 1e-45]),
            min_p: draws.pick(&[0.0, 0.0, 0.0, 1e-45, 1e-10, 0.005, 0.05, 0.5, 1.0]),
            seed: case,
            position,
        };
        // A margin that takes every row leaves the reference sampler all of them.
        if scored {
            let all = two.margin_rule(&step, f64::INFINITY, 1, vocab, &request).unwrap();
            assert_eq!(all, Some((request.reference(&full), vocab)), "{what}, {request:?}");
        }
        for head in [&two, &probed] {
            let decision = head.decide(&step, &request).unwrap();
            check(&decision, &full, &request, &what);
            seen[match decision.proof {
                Some(Proof::Top1) => 0,
                Some(Proof::Set) => 1,
                Some(Proof::Draw) => 2,
                None => 3,
            }] += 1;
        }
    }
    seen
}

/// `SHORTLIST_CASES` asks for more heads than a run of the tests has time for.
#[test]
fn heads_of_any_kind_give_the_token_of_the_full_head() {
    let cases: u64 = std::env::var("SHORTLIST_CASES").map_or(2_000, |v| v.parse().expect("a number"));
    let add = |a: [u64; 4], b: [u64; 4]| std::array::from_fn(|i| a[i] + b[i]);
    // One in fifty has more rows than the reference sampler sorts, 4,096: it draws from the others in other ways.
    for (cases, least) in [(cases, 1), (cases / 50, 4_096)] {
        let seen = (0..cases).into_par_iter().map(|case| on_a_head_of_any_kind(case, least)).reduce(|| [0; 4], add);
        println!("{cases} heads of {least} rows and more: {seen:?} decisions by Top1, Set, Draw and the full head");
        assert!(seen.iter().all(|&n| n >= cases / 4), "Top1, Set, Draw, full head: {seen:?}");
    }
}

#[test]
fn the_first_rung_with_enough_candidates_proves_the_argmax() {
    let synth = SynthHead::generate(HeadSpec::new(2_048, 512)).unwrap();
    let head = &synth.head;
    let ladder = [16usize, 64, 256, 1_024];
    let mut seen = [0u32; 5];
    for screen in screens(&synth) {
        let two = TwoStageHead::new(head, screen.as_ref()).unwrap().with_ladder(&ladder).unwrap();
        for (r, spec) in regimes().iter().enumerate() {
            for index in 0..4u64 {
                let context = synth.context(spec, 300 + 10 * r as u64 + index).unwrap();
                let full = head.logits(&context.h);
                let top = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let screened = two.screen(&context.h).unwrap();
                let decision = two.decide(&screened, &Request::greedy()).unwrap();
                // The rows whose upper bound reaches the top logit decide the rung, exactly.
                let enough = screened.enough(top);
                match ladder.iter().position(|&m| m >= enough) {
                    Some(rung) => {
                        assert_eq!((decision.proof, decision.rescored), (Some(Proof::Top1), ladder[rung]), "{}: {enough} candidates are enough", screen.name());
                        assert_eq!(decision.best, top);
                        seen[rung] += 1;
                    }
                    None => {
                        assert_eq!((decision.proof, decision.rescored), (None, 1_024), "{}: {enough} candidates would be needed", screen.name());
                        seen[4] += 1;
                    }
                }
                assert_eq!(decision.token, Request::greedy().reference(&full));
            }
        }
    }
    assert!(seen.iter().all(|&n| n >= 5), "steps per rung and fallbacks: {seen:?}");
}

#[test]
fn at_the_dimension_of_the_model_one_radius_decides() {
    // 3,072 dimensions as in NemoChonk-Nano, 4,096 rows to keep the test short.
    let synth = SynthHead::generate(HeadSpec::new(4_096, 3_072)).unwrap();
    let head = &synth.head;
    let basis = calibrated(&synth, 32);
    let coarse = QuantizedScreen::uniform(head, 3).unwrap();
    let fine = QuantizedScreen::uniform(head, 4).unwrap();
    let with_basis = LowRankScreen::new(head, basis.clone(), Some(4)).unwrap();
    assert!((coarse.relative_error() - 0.193).abs() < 0.005 && (fine.relative_error() - 0.107).abs() < 0.005);
    // The last rung of the usual ladder would be this whole vocabulary: stop at 1,024.
    let ladder = [256usize, 1_024];
    let run = |screen: &dyn Screen, spec: &ContextSpec| {
        let two = TwoStageHead::new(head, screen).unwrap().with_ladder(&ladder).unwrap();
        let mut tally = Tally::new(&ladder);
        let mut tolerated = (f64::INFINITY, 0f64);
        for index in 0..6u64 {
            let context = synth.context(spec, index).unwrap();
            let full = head.logits(&context.h);
            let mut sorted = full.clone();
            sorted.sort_unstable_by(|a, b| b.total_cmp(a));
            // What a quantized screen may have with 256 candidates: the gap to the 257th logit over ‖w‖·‖h‖, rows of norm 1.
            let norm = context.h.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
            let error = tolerated_relative_error((sorted[0] - sorted[256]) as f64, 1.0, norm);
            tolerated = (tolerated.0.min(error), tolerated.1.max(error));
            let screened = two.screen(&context.h).unwrap();
            let decision = two.decide(&screened, &Request::greedy()).unwrap();
            tally.record(&decision, screened.needed(), screened.enough(sorted[0]), Request::greedy().reference(&full));
        }
        assert_eq!(tally.mismatches, 0);
        (tally, tolerated)
    };

    // Isotropic hidden vectors: a relative row error of 0.13 is tolerated; 4 bits have 0.107, 3 bits 0.193.
    let peaked = ContextSpec::peaked();
    let (four, tolerated) = run(&fine, &peaked);
    assert!(tolerated.0 > 0.12 && tolerated.1 < 0.15, "tolerated at 256 candidates: {tolerated:?}");
    assert_eq!((four.certified_by(0), four.fallback_rate()), (1.0, 0.0), "4 bits prove every argmax with 256 candidates");
    let (three, _) = run(&coarse, &peaked);
    assert_eq!(three.fallback_rate(), 1.0, "3 bits prove none");
    // The rescore needs far fewer candidates than the screen alone would ask for.
    assert!(four.enough_quantile(1.0) <= 256 && four.needed_quantile(0.0) > 2_000, "{} against {}", four.enough_quantile(1.0), four.needed_quantile(0.0));

    // 95 % of the hidden vector where the rows read nothing: the same 4 bits prove nothing, unless a basis takes that part out.
    let hidden = peaked.anisotropic();
    let (quantized, tolerated) = run(&fine, &hidden);
    assert!(tolerated.1 < 0.04, "tolerated by a quantized screen: {tolerated:?}");
    assert_eq!(quantized.fallback_rate(), 1.0);
    let (split, _) = run(&with_basis, &hidden);
    assert_eq!(split.fallback_rate(), 0.0, "4 bits beside a basis of rank 32 prove every argmax");

    // The measured rates as the estimator takes them: the 4-bit screen on a head of 131,072 rows.
    let bytes = four.bytes(&ByteModel { vocab: 4_096, dim: 3_072, screen_bytes: fine.bytes_per_step(), exact_bits: 16.0, tile_reads: false });
    // On 4,096 rows the 256 rescored ones are a sixteenth of the head: 3.19 times fewer bytes. On 131,072 rows it is 3.95 times.
    assert!((bytes.reduction() - 3.19).abs() < 0.01, "{} times fewer bytes than the FP16 pass", bytes.reduction());
    let head_cost = two_stage(
        HALF_VOCAB,
        &TwoStage {
            name: "4-bit screen".into(),
            screen_bits: fine.bits_per_weight(),
            fixed_bytes: 0.0,
            rows_read: four.mean_rows(),
            rows_read_worst: 4_096.0,
            exact: HeadFormat::Fp16,
            fallback_rate: four.fallback_rate(),
        },
    );
    let fp16 = full_head(HALF_VOCAB, HeadFormat::Fp16, "FP16");
    assert!(
        (head_cost.mb - (131_072.0 * 1_542.0 + 3.0 * 256.0 * 6_144.0) / 1e6).abs() < 1e-6,
        "{} MB: the screen and three rescores of 256 rows",
        head_cost.mb
    );
    let (two_stages, full) = (project(&head_cost, PRACTICAL_GB_S), project(&fp16, PRACTICAL_GB_S));
    assert!((fp16.mb / head_cost.mb - 3.89).abs() < 0.01, "{} times fewer bytes with three hidden vectors per step", fp16.mb / head_cost.mb);
    assert!(two_stages.one_spark.tokens_per_second > full.one_spark.tokens_per_second + 10.0);
    assert!(two_stages.two_sparks.tokens_per_second > full.two_sparks.tokens_per_second + 10.0);
}

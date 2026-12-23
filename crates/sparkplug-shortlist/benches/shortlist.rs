//! The measurements of docs/V2_SHORTLIST_QUANT.md §2: hit rates and bytes of the certified
//! two-stage head on synthetic Zipfian contexts, and the GB10 estimate built on them. CPU only.
//! `cargo bench -p sparkplug-shortlist`. The probe of section 7 is newer than the tables of the document.
//!
//! Environment: `SHORTLIST_VOCAB` (rows of the head, default 131072), `SHORTLIST_DIM` (default
//! 3072), `SHORTLIST_CONTEXTS` (contexts per regime, default 32), `SHORTLIST_TRELLIS_L` (state
//! bits of the encoder of the trellis screens, default 10; 0 leaves them out).
use std::time::Instant;

use sparkplug_core::ids::TokenId;
use sparkplug_exl3::budget::{PEAK_GB_S, PRACTICAL_GB_S};
use sparkplug_shortlist::estimator::{
    full_head, largest_relative_error, project, today, tolerated_relative_error, two_stage, Geometry, HeadCost, HeadFormat, TwoStage, HALF_VOCAB, NEMOCHONK,
};
use sparkplug_shortlist::synth::{ContextSpec, HeadSpec, SynthHead};
use sparkplug_shortlist::trellis::trellis_screen;
use sparkplug_shortlist::{Basis, ByteModel, ExactHead, ExactRows, LowRankScreen, QuantizedScreen, Request, Screen, Tally, TieredScreen, TwoStageHead};

/// A setting from the environment. What is not a number ends the run: with the default in its place the tables
/// would be of another head than the one asked for.
fn env(name: &str, default: u32) -> u32 {
    std::env::var(name).map_or(default, |v| v.parse().unwrap_or_else(|e| panic!("{name}={v}: {e}")))
}

struct Entry {
    screen: Box<dyn Screen>,
    /// `‖W − Q‖_F / ‖W‖_F` where the screen is a quantized copy of the head.
    relative_error: Option<f64>,
    seconds: f64,
}

fn entry<S: Screen + 'static>(build: impl FnOnce() -> (S, Option<f64>)) -> Entry {
    let start = Instant::now();
    let (screen, relative_error) = build();
    let entry = Entry { screen: Box::new(screen), relative_error, seconds: start.elapsed().as_secs_f64() };
    eprintln!("  built {} in {:.1} s", entry.screen.name(), entry.seconds);
    entry
}

fn uniform(head: &ExactHead, bits: u32) -> Entry {
    entry(|| {
        let screen = QuantizedScreen::uniform(head, bits).expect("bits in range");
        let error = screen.relative_error();
        (screen, Some(error))
    })
}

/// The regimes: three shapes of the next-token distribution, each from an isotropic and from an anisotropic hidden vector.
fn regimes() -> Vec<(String, ContextSpec)> {
    let mut all = Vec::new();
    for anisotropic in [false, true] {
        for spec in [ContextSpec::peaked(), ContextSpec::typical(), ContextSpec::flat()] {
            let spec = if anisotropic { spec.anisotropic() } else { spec };
            all.push((format!("{}, {}", spec.name, if anisotropic { "anisotropic" } else { "isotropic" }), spec));
        }
    }
    all
}

const SAMPLING: [&str; 4] = ["T = 1, top_p 0.9", "T = 0.7, top_k 40, top_p 0.95", "T = 1, min_p 0.02", "T = 1, nothing cut"];

/// The requests of one context: greedy, then those of [`SAMPLING`].
fn requests(index: u64) -> [Request; 5] {
    let request = |temperature, top_k, top_p, min_p| Request { temperature, top_k, top_p, min_p, seed: 7_919 * index + 13, position: index };
    [Request::greedy(), request(1.0, 0, 0.9, 0.0), request(0.7, 40, 0.95, 0.0), request(1.0, 0, 1.0, 0.02), request(1.0, 0, 1.0, 0.0)]
}

/// What a regime looks like to a certificate, as means over its contexts.
#[derive(Default, Clone, Copy)]
struct Shape {
    cos_top: f64,
    blind_share: f64,
    basis_share: f64,
    p_top: f64,
    sigma: f64,
    top_sigmas: f64,
    norm: f64,
    /// Top logit minus the best logit left out by 256, 1,024 and 4,096 candidates.
    gap: [f64; 3],
    /// The relative row error a quantized screen and a screen with the basis may have at 1,024 candidates.
    tolerated: [f64; 2],
}

impl Shape {
    fn add(&mut self, other: &Shape, share: f64) {
        let pairs = [
            (&mut self.cos_top, other.cos_top),
            (&mut self.blind_share, other.blind_share),
            (&mut self.basis_share, other.basis_share),
            (&mut self.p_top, other.p_top),
            (&mut self.sigma, other.sigma),
            (&mut self.top_sigmas, other.top_sigmas),
            (&mut self.norm, other.norm),
        ];
        pairs.into_iter().for_each(|(mine, theirs)| *mine += theirs * share);
        self.gap.iter_mut().zip(other.gap).for_each(|(mine, theirs)| *mine += theirs * share);
        self.tolerated.iter_mut().zip(other.tolerated).for_each(|(mine, theirs)| *mine += theirs * share);
    }
}

/// Root mean square norm of the rows of a head.
fn row_norm(head: &ExactHead) -> f64 {
    (head.values().iter().map(|&v| v as f64 * v as f64).sum::<f64>() / head.vocab() as f64).sqrt()
}

fn shape(logits: &[f32], targets: &[u32], h: &[f32], cos_top: f64, blind_share: f64, basis_share: f64, row_norm: f64) -> Shape {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mass: f64 = logits.iter().map(|&l| (l as f64 - top).exp()).sum();
    let others: Vec<f64> = (0..logits.len()).filter(|i| !targets.contains(&(*i as u32))).map(|i| logits[i] as f64).collect();
    let mean = others.iter().sum::<f64>() / others.len() as f64;
    let sigma = (others.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / others.len() as f64).sqrt();
    let mut sorted = logits.to_vec();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let gap = TwoStageHead::LADDER.map(|m| if m < sorted.len() { top - sorted[m] as f64 } else { f64::INFINITY });
    let norm = h.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
    let tolerated = [tolerated_relative_error(gap[1], row_norm, norm), tolerated_relative_error(gap[1], row_norm, norm * (1.0 - basis_share).max(0.0).sqrt())];
    Shape { cos_top, blind_share, basis_share, p_top: 1.0 / mass, sigma, top_sigmas: (top - mean) / sigma, norm, gap, tolerated }
}

/// What the screens did on the contexts of every regime.
struct Run {
    /// `[screen][regime]`, temperature 0.
    greedy: Vec<Vec<Tally>>,
    /// `[screen][regime][request of SAMPLING]`.
    sampled: Vec<Vec<Vec<Tally>>>,
    /// `[screen][regime]`: overflows, wrong tokens, candidates of the margin rule.
    margin: Vec<Vec<(u64, u64, u64)>>,
    /// `[screen][regime]` behind a probe: temperature 0, then the requests of [`SAMPLING`] together.
    probed: Vec<Vec<[Tally; 2]>>,
    shapes: Vec<Shape>,
}

fn run(synth: &SynthHead, screens: &[Entry], basis: Option<&Basis>, regimes: &[(String, ContextSpec)], contexts: usize) -> Run {
    // Every screen twice: with the ladder alone, and with a probe in front of it.
    let heads: Vec<[TwoStageHead<'_>; 2]> = screens
        .iter()
        .map(|e| [0, TwoStageHead::PROBE].map(|rows| TwoStageHead::new(&synth.head, e.screen.as_ref()).expect("a screen of this head").with_probe(rows)))
        .collect();
    let ladder = TwoStageHead::LADDER;
    let mut out = Run {
        greedy: vec![vec![Tally::new(&ladder); regimes.len()]; screens.len()],
        sampled: vec![vec![vec![Tally::new(&ladder); SAMPLING.len()]; regimes.len()]; screens.len()],
        margin: vec![vec![(0, 0, 0); regimes.len()]; screens.len()],
        probed: vec![vec![[Tally::new(&ladder), Tally::new(&ladder)]; regimes.len()]; screens.len()],
        shapes: vec![Shape::default(); regimes.len()],
    };
    let norm = row_norm(&synth.head);
    for (r, (name, spec)) in regimes.iter().enumerate() {
        let start = Instant::now();
        for index in 0..contexts as u64 {
            let context = synth.context(spec, index).expect("a context of this head");
            let full = synth.head.logits(&context.h);
            let top = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let basis_share = basis.map_or(0.0, |b| b.energy_share(&context.h));
            out.shapes[r].add(&shape(&full, &context.targets, &context.h, context.cos_top, context.blind_share, basis_share, norm), 1.0 / contexts as f64);
            let requests = requests(index);
            let references: Vec<TokenId> = requests.iter().map(|request| request.reference(&full)).collect();
            for (i, [head, behind_a_probe]) in heads.iter().enumerate() {
                let screened = head.screen(&context.h).expect("a finite hidden vector");
                let (needed, enough) = (screened.needed(), screened.enough(top));
                for (q, (request, &reference)) in requests.iter().zip(&references).enumerate() {
                    let decision = head.decide_with(&screened, request, Some(&full)).expect("a valid request");
                    let tally = if q == 0 { &mut out.greedy[i][r] } else { &mut out.sampled[i][r][q - 1] };
                    tally.record(&decision, needed, enough, reference);
                    let decision = behind_a_probe.decide_with(&screened, request, Some(&full)).expect("a valid request");
                    out.probed[i][r][(q > 0) as usize].record(&decision, needed, enough, reference);
                }
                match head.margin_rule(&screened, 10.0, 16, 512, &requests[0]).expect("a valid request") {
                    None => out.margin[i][r].0 += 1,
                    Some((token, candidates)) => {
                        out.margin[i][r].1 += (token != references[0]) as u64;
                        out.margin[i][r].2 += candidates as u64;
                    }
                }
            }
        }
        eprintln!("  {name}: {contexts} contexts in {:.1} s", start.elapsed().as_secs_f64());
    }
    out
}

fn percent(share: f64) -> String {
    format!("{:.1} %", 100.0 * share)
}

fn header(first: &str, regimes: &[(String, ContextSpec)]) {
    println!("| {first} | {} |", regimes.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(" | "));
    println!("|---|{}", "---|".repeat(regimes.len()));
}

fn main() {
    // All of them before the first head is built, which takes a while.
    let [vocab, dim, contexts] =
        [("SHORTLIST_VOCAB", 131_072), ("SHORTLIST_DIM", 3_072), ("SHORTLIST_CONTEXTS", 32)].map(|(name, default)| env(name, default) as usize);
    let l_bits = env("SHORTLIST_TRELLIS_L", 10);
    assert!(contexts > 0, "without a context every rate of the tables is one of nothing");
    let geometry = Geometry { vocab: vocab as u64, dim: dim as u64 };
    println!("sparkplug-shortlist benchmark: head [{vocab}, {dim}], {contexts} contexts per regime, {} threads, CPU only", rayon::current_num_threads());
    let start = Instant::now();
    let synth = SynthHead::generate(HeadSpec::new(vocab, dim)).expect("a head of this shape");
    eprintln!("head generated in {:.1} s", start.elapsed().as_secs_f64());
    let regimes = regimes();

    // The basis of the low-rank screens: calibrated on anisotropic contexts no regime measures.
    let start = Instant::now();
    let kinds = [ContextSpec::peaked(), ContextSpec::typical(), ContextSpec::flat()];
    let samples: Vec<Vec<f32>> = (0..96u64).map(|i| synth.context(&kinds[i as usize % 3].anisotropic(), 1_000_000 + i).expect("a context").h).collect();
    let rank = 32.min(dim / 8).max(1);
    let basis = Basis::calibrate(&samples, rank, 6, 11).expect("finite samples");
    eprintln!("basis of rank {rank} calibrated on {} hidden vectors in {:.1} s", samples.len(), start.elapsed().as_secs_f64());

    let head = &synth.head;
    // Token ids are frequency ranks: the hot tier is the most frequent 32nd of the vocabulary, the warm one goes on to a quarter.
    let (hot, warm) = (vocab / 32, vocab / 4);
    let tiers = |parts: Vec<Box<dyn Screen>>| (TieredScreen::new(parts).expect("tiers of one head"), None);
    let quantized =
        |rows: std::ops::Range<usize>, bits: u32| -> Box<dyn Screen> { Box::new(QuantizedScreen::uniform_rows(head, rows, bits).expect("rows of the head")) };
    let with_basis = |rows: std::ops::Range<usize>, bits: u32| -> Box<dyn Screen> {
        Box::new(LowRankScreen::rows(head, rows, basis.clone(), Some(bits)).expect("rows of the head"))
    };
    let mut screens: Vec<Entry> = [2u32, 3, 4, 5, 6, 8].iter().map(|&bits| uniform(head, bits)).collect();
    // The code of today's screen, with a radius.
    screens.insert(
        0,
        entry(|| {
            let screen = QuantizedScreen::q2_g64(head).expect("columns in groups of 64");
            let error = screen.relative_error();
            (screen, Some(error))
        }),
    );
    screens.push(entry(|| (LowRankScreen::new(head, basis.clone(), None).expect("a basis of the head"), None)));
    for bits in [3u32, 4, 5, 6] {
        screens.push(entry(|| (LowRankScreen::new(head, basis.clone(), Some(bits)).expect("a basis of the head"), None)));
    }
    // The trellis code of ADR-010 at 2.0, 3.0, 3.5 and 4.0 bits.
    for half_bits in [4u32, 6, 7, 8].into_iter().filter(|_| l_bits > 0) {
        screens.push(entry(|| {
            let screen = trellis_screen(head, half_bits, l_bits).expect("rows and columns in sixteens");
            let error = screen.relative_error();
            (screen, Some(error))
        }));
    }
    screens.push(entry(|| {
        tiers(vec![Box::new(ExactRows::new(head, 0..hot, 16.0).expect("rows of the head")), quantized(hot..warm, 5), quantized(warm..vocab, 4)])
    }));
    screens.push(entry(|| tiers(vec![with_basis(0..hot, 6), with_basis(hot..warm, 5), with_basis(warm..vocab, 4)])));

    let Run { greedy, sampled, margin, probed, shapes } = run(&synth, &screens, Some(&basis), &regimes, contexts);
    let all = || greedy.iter().flatten().chain(sampled.iter().flatten().flatten());
    let (decisions, mismatches): (u64, u64) = (all().map(|t| t.steps).sum(), all().map(|t| t.mismatches).sum());

    println!("\n## 1. The contexts [ASSUMPTION: synthetic]\n");
    println!("Means over {contexts} contexts. The tolerated error is what decides: the relative row error ‖w − q‖ / ‖w‖ a screen may have and still prove the argmax with 1,024 candidates.\n");
    println!("| regime | ‖h‖ | cos(h, top row) | share of ‖h‖² in the blind subspace | in the calibrated basis | p(top) at T = 1 | σ of the other logits | top logit, σ above their mean | top logit minus the 257th | minus the 1,025th | minus the 4,097th | tolerated error, quantized screen | with the basis | Gaussian model of the first |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for ((name, _), s) in regimes.iter().zip(&shapes) {
        let model = largest_relative_error(s.top_sigmas, geometry, 1_024.0, 1.0 / (1.0 - s.blind_share).max(1e-9).sqrt());
        println!(
            "| {name} | {:.1} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} | {:.4} | {:.4} | {model:.4} |",
            s.norm, s.cos_top, s.blind_share, s.basis_share, s.p_top, s.sigma, s.top_sigmas, s.gap[0], s.gap[1], s.gap[2], s.tolerated[0], s.tolerated[1]
        );
    }

    println!("\n## 2. The screens [MEASURED: synthetic head, CPU]\n");
    println!("| screen | stored bits per weight | MB per step | relative row error | SQNR dB | build s |");
    println!("|---|---|---|---|---|---|");
    for e in &screens {
        let bytes = e.screen.bytes_per_step() as f64;
        let error = e.relative_error.map_or("— | —".to_string(), |v| format!("{v:.4} | {:.2}", -20.0 * v.log10()));
        println!("| {} | {:.3} | {:.1} | {error} | {:.1} |", e.screen.name(), bytes * 8.0 / (vocab * dim) as f64, bytes / 1e6, e.seconds);
    }

    println!("\n## 3. Temperature 0: hit rate and bytes against an exact FP16 pass [MEASURED: synthetic, CPU]\n");
    println!("{decisions} decisions in this run, sections 3 and 4 together; {mismatches} differ from the reference sampler on the full exact logits.\n");
    for (r, (name, _)) in regimes.iter().enumerate() {
        println!("### {name}\n");
        println!("| screen | certified at 256 | by 1,024 | by 4,096 | full pass | candidates that prove the argmax, median | p95 | candidates the screen alone asks for, median | rows rescored | tiles | screen MB | rescore MB by rows | by tiles | full pass MB | total MB | fewer bytes than FP16 | by tiles |");
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (i, e) in screens.iter().enumerate() {
            let t = &greedy[i][r];
            let model = ByteModel { vocab, dim, screen_bytes: e.screen.bytes_per_step(), exact_bits: 16.0, tile_reads: false };
            let (rows, tiles) = (t.bytes(&model), t.bytes(&ByteModel { tile_reads: true, ..model }));
            println!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {:.0} | {:.0} | {:.1} | {:.2} | {:.2} | {:.1} | {:.1} | {:.2}× | {:.2}× |",
                e.screen.name(),
                percent(t.certified_by(0)),
                percent(t.certified_by(1)),
                percent(t.certified_by(2)),
                percent(t.fallback_rate()),
                t.enough_quantile(0.5),
                t.enough_quantile(0.95),
                t.needed_quantile(0.5),
                t.mean_rows(),
                t.mean_tiles(),
                rows.screen / 1e6,
                rows.rescore / 1e6,
                tiles.rescore / 1e6,
                rows.fallback / 1e6,
                rows.total() / 1e6,
                rows.reduction(),
                tiles.reduction()
            );
        }
        println!();
    }

    println!("## 4. Sampling: what is proven [MEASURED: synthetic, CPU]\n");
    println!("Per cell: steps with the kept set proven / with only the drawn token proven / decided by the full pass, in percent.\n");
    for (q, request) in SAMPLING.iter().enumerate() {
        println!("### {request}\n");
        header("screen", &regimes);
        for (i, e) in screens.iter().enumerate() {
            let cell =
                |t: &Tally| format!("{:.0} / {:.0} / {:.0}", 100.0 * t.set_rate(), 100.0 * (t.certified_rate() - t.set_rate()), 100.0 * t.fallback_rate());
            println!("| {} | {} |", e.screen.name(), (0..regimes.len()).map(|r| cell(&sampled[i][r][q])).collect::<Vec<_>>().join(" | "));
        }
        println!();
    }

    println!("## 5. The margin rule of K13 on the same scores: margin 10, floor 16, cap 512, no certificate [MEASURED: synthetic, CPU]\n");
    println!("Temperature 0. Per cell: overflows to the full head / wrong tokens among the other steps / their mean candidates.\n");
    header("screen", &regimes);
    for (i, e) in screens.iter().enumerate() {
        let cell = |&(overflows, wrong, candidates): &(u64, u64, u64)| {
            let decided = contexts as u64 - overflows;
            format!(
                "{:.0} % / {wrong} of {decided} / {:.0}",
                100.0 * overflows as f64 / contexts as f64,
                if decided > 0 { candidates as f64 / decided as f64 } else { 0.0 }
            )
        };
        println!("| {} | {} |", e.screen.name(), margin[i].iter().map(cell).collect::<Vec<_>>().join(" | "));
    }

    println!("\n## 6. The head on the GB10: bytes, time, and the c1 step of SPEC.md §4.2\n");
    println!(
        "[ROOFLINE] = streamed bytes ÷ bandwidth + 2.5 µs per launch, one Spark. [ESTIMATE] = the TP = 2 model of ADR-009, each rank streaming half the head."
    );
    println!("Two-stage rows take the hit rate and the rows rescored from section 3, measured on [{vocab}, {dim}] and averaged over the regimes a row names [ASSUMPTION: synthetic]; 3 final hidden vectors per step; a screen is listed where it certifies at least half of the steps.\n");
    let pools: [(&str, &[usize]); 4] =
        [("peaked and typical, isotropic", &[0, 1]), ("flat, isotropic", &[2]), ("peaked and typical, anisotropic", &[3, 4]), ("flat, anisotropic", &[5])];
    for target in [HALF_VOCAB, NEMOCHONK] {
        println!("### {} vocabulary rows × {}\n", target.vocab, target.dim);
        println!("| head | contexts | exact logits | steps with a full pass | MB per step | ms @225 | ms @273 | worst step ms @225 | step MB | 1 Spark tok/s @225 [ROOFLINE] | @273 [ROOFLINE] | 2 Sparks TP = 2 tok/s @225 [ESTIMATE] |");
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
        let row = |cost: &HeadCost, contexts: &str, exact: &str, full_passes: &str| {
            let (practical, peak) = (project(cost, PRACTICAL_GB_S), project(cost, PEAK_GB_S));
            println!(
                "| {} | {contexts} | {exact} | {full_passes} | {:.1} | {:.3} | {:.3} | {:.3} | {:.1} | {:.1} | {:.1} | {:.1} |",
                cost.name,
                cost.mb,
                cost.ms(PRACTICAL_GB_S),
                cost.ms(PEAK_GB_S),
                cost.worst_ms(PRACTICAL_GB_S),
                practical.step_mb,
                practical.one_spark.tokens_per_second,
                peak.one_spark.tokens_per_second,
                practical.two_sparks.tokens_per_second
            );
        };
        row(&full_head(target, HeadFormat::Fp16, "FP16, full pass"), "any", "FP16", "100 %");
        row(&full_head(target, HeadFormat::Int8, "INT8, full pass"), "any", "INT8", "100 %");
        row(&full_head(target, HeadFormat::Int4G32, "INT4-g32, full pass"), "any", "INT4-g32", "100 %");
        row(&today(target), "any", "INT4-g32, not proven", "not counted");
        for (label, pool) in pools {
            for (i, e) in screens.iter().enumerate() {
                let mean = |f: &dyn Fn(&Tally) -> f64| pool.iter().map(|&r| f(&greedy[i][r])).sum::<f64>() / pool.len() as f64;
                let (fallback_rate, rows_read) = (mean(&|t| t.fallback_rate()), mean(&|t| t.mean_rows()));
                if fallback_rate > 0.5 {
                    continue;
                }
                let head = TwoStage {
                    name: format!("{} + rescore", e.screen.name()),
                    screen_bits: e.screen.bytes_per_step() as f64 * 8.0 / (vocab * dim) as f64,
                    fixed_bytes: 0.0,
                    rows_read,
                    rows_read_worst: 4_096.0,
                    exact: HeadFormat::Fp16,
                    fallback_rate,
                };
                // One full pass serves the three hidden vectors of a step and runs when any of them needs it.
                let full_passes = percent(1.0 - (1.0 - fallback_rate).powi(3));
                row(&two_stage(target, &head), label, "FP16, proven", &full_passes);
                row(&two_stage(target, &TwoStage { exact: HeadFormat::Int4G32, ..head }), label, "INT4-g32, proven", &full_passes);
            }
        }
        println!();
    }

    println!("## 7. A probe of {} rows in front of the ladder [MEASURED: synthetic, CPU]\n", TwoStageHead::PROBE);
    let behind = || probed.iter().flatten().flatten();
    println!(
        "Per cell: rows rescored per step by the ladder alone / behind the probe; steps decided by the full pass, in percent, the same way. {} decisions behind the probe, {} differ from the reference sampler.\n",
        behind().map(|t| t.steps).sum::<u64>(),
        behind().map(|t| t.mismatches).sum::<u64>()
    );
    for (k, what) in ["Temperature 0", "The four requests of section 4 together"].iter().enumerate() {
        println!("### {what}\n");
        header("screen", &regimes);
        for (i, e) in screens.iter().enumerate() {
            let cell = |r: usize| {
                let alone = if k == 0 { std::slice::from_ref(&greedy[i][r]) } else { &sampled[i][r] };
                let mean = |f: fn(&Tally) -> f64| alone.iter().map(f).sum::<f64>() / alone.len() as f64;
                let with = &probed[i][r][k];
                let (rows, full) = ([mean(Tally::mean_rows), with.mean_rows()], [mean(Tally::fallback_rate), with.fallback_rate()]);
                format!("{:.0} / {:.0}; {:.0} / {:.0}", rows[0], rows[1], 100.0 * full[0], 100.0 * full[1])
            };
            println!("| {} | {} |", e.screen.name(), (0..regimes.len()).map(cell).collect::<Vec<_>>().join(" | "));
        }
        println!();
    }
}

//! The loops of the prototype one by one: what a decoder, an encoder, a rotation and the checks of a tensor cost on the
//! CPU. `cargo bench -p sparkplug-exl3 --bench hot_loops`, a few seconds; one fast core under `taskset -c`.
//!
//! Every figure is the fastest of several runs: another job on the machine only ever makes a run slower. The inputs do
//! not fit into the branch predictor or the first cache by repetition: a decoder reads 4,096 bit streams, not one.
use sparkplug_exl3::budget::{artifact_bytes, EXPERT, EXPERT_WEIGHTS};
use sparkplug_exl3::lane::{fragment, LANES};
use sparkplug_exl3::matrix::{rotate_input, unrotate_input, SEQ};
use sparkplug_exl3::metrics::relative_mse;
use sparkplug_exl3::recipe::{hybrid_ladder, sample_steps, Granularity, RateOption, RecipeProblem, RouteModel};
use sparkplug_exl3::synth::{gaussian, trellis_expert};
use sparkplug_exl3::tensor::write_tensor;
use sparkplug_exl3::{Codebook, Decoder, Encoder, TailBiting, TrellisMatrix, TrellisSpec, TrellisTensor};
use std::hint::black_box;
use std::time::Instant;

/// Seconds of the fastest of `runs` runs.
fn fastest(runs: usize, mut run: impl FnMut()) -> f64 {
    let time = |_| {
        let start = Instant::now();
        run();
        start.elapsed().as_secs_f64()
    };
    (0..runs).map(time).fold(f64::INFINITY, f64::min)
}

fn main() {
    let threads = rayon::current_num_threads();
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool of one thread");
    let spec = |l: u32, h: u32| TrellisSpec::new(l, h, SEQ, Codebook::Inst3).expect("a valid code");
    println!("| loop | cost |\n|---|---|");

    // A routed expert of the real size per rate: 24,576 bit streams in no order a cache could learn.
    let mut out = [0f32; SEQ];
    for h in 3..=8 {
        let expert = trellis_expert(h as u64, EXPERT, spec(16, h), spec(16, h));
        let bytes = spec(16, h).stream_bytes();
        let streams = &expert.w1.streams[..4096 * bytes];
        let mut decoder = Decoder::new(spec(16, h));
        let secs = fastest(20, || {
            for stream in streams.chunks_exact(bytes) {
                decoder.decode(black_box(stream), &mut out);
                black_box(&out);
            }
        });
        println!("| decode a bit stream, L 16, {:.1} bits | {:.3} ns/weight |", h as f64 / 2.0, secs * 1e9 / (4096 * SEQ) as f64);
        if h == 4 {
            let secs = fastest(5, || {
                for stream in streams[..512 * bytes].chunks_exact(bytes) {
                    for lane in 0..LANES {
                        black_box(fragment(&spec(16, 4), black_box(stream), lane));
                    }
                }
            });
            println!("| decode lane by lane, L 16, 2.0 bits | {:.3} ns/weight |", secs * 1e9 / (512 * SEQ) as f64);
            let weights = EXPERT_WEIGHTS as f64 / 2.0;
            let secs = fastest(5, || drop(black_box(one.install(|| expert.w1.dequantize()))));
            println!("| dequantize [4096, 768], L 16, 2.0 bits, 1 thread | {:.3} ms, {:.3} ns/weight |", secs * 1e3, secs * 1e9 / weights);
            let secs = fastest(15, || drop(black_box(expert.w1.dequantize())));
            println!("| dequantize [4096, 768], L 16, 2.0 bits, {threads} threads | {:.3} ms, {:.3} ns/weight |", secs * 1e3, secs * 1e9 / weights);

            let experts = vec![expert; 8];
            let secs = fastest(5, || drop(black_box(write_tensor(EXPERT, &experts).expect("eight records"))));
            let (directory, bytes) = write_tensor(EXPERT, &experts).expect("eight records");
            println!("| write a tensor of 8 records | {:.3} ms, {:.2} GB/s |", secs * 1e3, bytes.len() as f64 / secs / 1e9);
            let descriptor = directory.descriptor("blk.3.moe.experts", 3);
            let tensor = TrellisTensor::open(&descriptor, &bytes).expect("a valid tensor");
            let secs = fastest(5, || one.install(|| black_box(&tensor).verify()).expect("valid records"));
            println!("| verify a tensor of 8 records, 1 thread | {:.3} ms, {:.2} GB/s |", secs * 1e3, bytes.len() as f64 / secs / 1e9);
        }
    }

    let secs = fastest(20, || drop(black_box(Codebook::Inst3.table(black_box(16)))));
    println!("| table of 3INST, L 16 | {:.1} µs |", secs * 1e6);
    let secs = fastest(20, || drop(black_box(Codebook::Mad1.table(black_box(16)))));
    println!("| table of 1MAD, L 16 | {:.1} µs |", secs * 1e6);
    let secs = fastest(20, || drop(black_box(Decoder::new(black_box(spec(16, 4))))));
    println!("| a new decoder, L 16 | {:.1} µs |", secs * 1e6);
    for h in [4, 5] {
        let secs = fastest(20, || drop(black_box(Encoder::new(black_box(spec(16, h)), TailBiting::TwoPass))));
        println!("| a new encoder, L 16, {:.1} bits | {:.1} µs |", h as f64 / 2.0, secs * 1e6);
    }

    let x = gaussian(4242, 4 * SEQ);
    for (l, runs) in [(16, 6), (14, 20), (12, 40), (10, 80), (8, 200)] {
        for h in 3..=8 {
            let mut encoder = Encoder::new(spec(l, h), TailBiting::TwoPass);
            let mut stream = vec![0u8; spec(l, h).stream_bytes()];
            let secs = fastest(runs, || {
                for x in x.chunks_exact(SEQ) {
                    encoder.encode(black_box(x), &mut stream).expect("finite weights");
                    black_box(&stream);
                }
            });
            println!("| encode, L {l}, {:.1} bits | {:.3} µs/weight |", h as f64 / 2.0, secs * 1e6 / x.len() as f64);
        }
    }
    let small = gaussian(7, 64 * SEQ);
    for l in [12, 16] {
        let secs = fastest(4, || drop(black_box(TrellisMatrix::quantize(&small, 64, SEQ, spec(l, 4), TailBiting::TwoPass).expect("finite weights"))));
        println!("| quantize [64, 256], L {l}, 2.0 bits, {threads} threads | {:.2} ms |", secs * 1e3);
    }

    let (rows, cols) = (4096, 768);
    let mut w = gaussian(2026, rows * cols);
    let reference = w.clone();
    let secs = fastest(20, || rotate_input(black_box(&mut w), cols));
    println!("| rotate [4096, 768] | {:.3} ms, {:.3} ns/weight |", secs * 1e3, secs * 1e9 / w.len() as f64);
    w.copy_from_slice(&reference);
    let secs = fastest(20, || unrotate_input(black_box(&mut w), cols));
    println!("| rotate [4096, 768] back | {:.3} ms, {:.3} ns/weight |", secs * 1e3, secs * 1e9 / w.len() as f64);
    let secs = fastest(20, || {
        black_box(relative_mse(black_box(&reference), black_box(&w)));
    });
    println!("| relative squared error of [4096, 768] | {:.3} ms, {:.3} ns/weight |", secs * 1e3, secs * 1e9 / w.len() as f64);

    let problem = RecipeProblem {
        granularity: Granularity::Expert,
        routes: RouteModel::zipf(1.0),
        ..RecipeProblem::new(hybrid_ladder(7, 16).expect("rates of the family"))
    };
    let budget = artifact_bytes(RateOption::trellis(4, 4).expect("2.0 bits").record_bytes);
    let secs = fastest(10, || drop(black_box(problem.solve_artifact(black_box(budget)).expect("a budget above the floor"))));
    println!("| solve a recipe of 14,336 units | {:.3} ms |", secs * 1e3);
    let recipe = problem.solve_artifact(budget).expect("a budget above the floor").recipe;
    let secs = fastest(4, || {
        black_box(sample_steps(&recipe, &problem.routes, 200, 7));
    });
    println!("| sample 200 steps, {threads} threads | {:.3} ms |", secs * 1e3);
}

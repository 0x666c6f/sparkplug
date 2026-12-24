//! The kernels of the image encoder on the device: each launch against the same launch on the reference backend, then
//! whole passes against `encode_images_traced`, on small seeded inputs. `examples/vision_encoder.rs` does it with the
//! published weights. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]
use sparkplug_core::backend::{Backend, Dev, MemClass};
use sparkplug_core::numerics::{f32_slice, f32_to_bf16_bytes};
use sparkplug_core::reference::vision::{encode_images, encode_images_traced, rope_2d_angle, VisionEncoderConfig, VisionStage};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_cuda::vision::*;
use sparkplug_cuda::CudaBackend;

#[path = "vision/fixture.rs"]
mod fixture;
use fixture::{open, pictures, tiny, weights};

/// Seeded values in -1..1, the same on every machine.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / 8_388_608.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

/// Rows as the encoder has them: a few coordinates far above the others.
fn activations(n: usize, seed: u64) -> Vec<f32> {
    noise(n, seed).into_iter().enumerate().map(|(i, v)| if i % 97 == 3 { 300.0 * v } else { v }).collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn put(b: &mut dyn Backend, bytes: &[u8]) -> Dev {
    let buf = b.alloc(bytes.len() as u64, MemClass::Scratch).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn get(b: &mut dyn Backend, at: Dev, n: usize) -> Vec<f32> {
    let mut out = vec![0u8; 4 * n];
    b.read(at, &mut out).unwrap();
    f32_slice(&out)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// `|got - want| / |want|`; infinite with a value that is not a number.
fn relative(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        diff += (f64::from(*g) - f64::from(*w)).powi(2);
        norm += f64::from(*w).powi(2);
    }
    let r = (diff / norm.max(f64::MIN_POSITIVE)).sqrt();
    if r.is_finite() {
        r
    } else {
        f64::INFINITY
    }
}

const GUARD: f32 = 12_345.5;

/// What a call writes into `y`, which holds `before` and a line of guards behind it, on a backend.
fn written<B: VisionBackend>(b: &mut B, before: &[f32], make: &dyn Fn(&mut B, Dev) -> VisionCall) -> Vec<f32> {
    let guarded: Vec<f32> = before.iter().copied().chain([GUARD; 32]).collect();
    let y = put(b, &bytes(&guarded));
    let call = make(b, y);
    b.launch_vision(&call).unwrap();
    let mut out = get(b, y, guarded.len());
    assert!(out.split_off(before.len()) == [GUARD; 32], "{} wrote behind its result", call.name());
    out
}

struct Product {
    rows: usize,
    n: usize,
    k: usize,
    epilogue: u32,
}

/// The product of the first `rows` of the inputs of `p`.
fn product<B: VisionBackend>(b: &mut B, p: &Product, rows: usize) -> Vec<f32> {
    let (n, k) = (p.n, p.k);
    let x = activations(p.rows * k, 1);
    let spread = (3.0 / k as f32).sqrt();
    let w = |seed| f32_to_bf16_bytes(&noise(n * k, seed).iter().map(|v| v * spread).collect::<Vec<_>>());
    let before = if p.epilogue == SPK_VIS_ADD { activations(p.rows * n, 4) } else { vec![GUARD; p.rows * n] };
    written(b, &before[..rows * n], &|b, y| {
        let mut a = SpkVisLinearArgs {
            w: put(b, &w(2)),
            x: put(b, &bytes(&x[..rows * k])),
            y,
            rows: rows as u32,
            n: n as u32,
            k: k as u32,
            epilogue: p.epilogue,
            ..Default::default()
        };
        if p.epilogue == SPK_VIS_GATE {
            a.w2 = put(b, &w(3));
        }
        if p.epilogue == SPK_VIS_ROPE {
            let hd = if n % 128 == 0 { 128 } else { 8 };
            let (cols, positions) = (7.min(rows), 110);
            let table: Vec<f32> = (0..positions * hd / 2)
                .flat_map(|i| {
                    let (sin, cos) = rope_2d_angle(i % (hd / 2), i / (hd / 2), i / (hd / 2), hd, 10000.0).sin_cos();
                    [cos, sin]
                })
                .collect();
            (a.rope, a.cols, a.head_dim, a.positions) = (put(b, &bytes(&table)), cols as u32, hd as u32, positions as u32);
        }
        VisionCall::Linear(a)
    })
}

#[test]
fn products() {
    let epilogues = [SPK_VIS_NONE, SPK_VIS_ADD, SPK_VIS_ROPE, SPK_VIS_GATE, SPK_VIS_GELU_TANH, SPK_VIS_GELU_ERF];
    // One of everything; a tile less one row; whole tiles; parts of tiles in both directions; the convolution's inputs.
    for (rows, n, k) in [(1, 8, 8), (127, 24, 40), (128, 128, 32), (300, 200, 48), (130, 256, 592), (257, 384, 256)] {
        for epilogue in epilogues {
            let (mut gpu, mut cpu) = (CudaBackend::new().unwrap(), ReferenceBackend::new());
            let p = Product { rows, n, k, epilogue };
            let (got, want) = (product(&mut gpu, &p, rows), product(&mut cpu, &p, rows));
            let error = relative(&got, &want);
            println!("[{n}, {k}] over {rows} rows, epilogue {epilogue}: {error:.2e}");
            assert!(error < 1e-6, "[{n}, {k}] over {rows} rows, epilogue {epilogue}: {error:e}");
            // The same bits again, and for the first rows without the others.
            assert_eq!(bits(&product(&mut gpu, &p, rows)), bits(&got));
            let few = rows.div_ceil(3);
            assert_eq!(bits(&product(&mut gpu, &p, few)), bits(&got[..few * n]));
        }
    }
}

#[test]
fn norms() {
    for (rows, d) in [(1, 8), (3, 200), (500, 256), (77, 2048)] {
        // The last rows are what block 30 leaves (values up to 3.6e5), one row is zero.
        let mut x = activations(rows * d, 9);
        x[(rows - 1) * d..].iter_mut().for_each(|v| *v *= 1200.0);
        x[rows / 2 * d..][..d].iter_mut().for_each(|v| *v *= if rows > 2 { 0.0 } else { 1.0 });
        let weight = f32_to_bf16_bytes(&noise(d, 5).iter().map(|v| 1.0 + v / 4.0).collect::<Vec<_>>());
        let args = |weight, x, y| SpkVisNormArgs { weight, x, y, rows: rows as u32, d: d as u32, eps: 1e-5, reserved: 0 };
        let (mut gpu, mut cpu) = (CudaBackend::new().unwrap(), ReferenceBackend::new());
        let want = written(&mut cpu, &vec![0.0; rows * d], &|b, y| VisionCall::Norm(args(put(b, &weight), put(b, &bytes(&x)), y)));
        let got = written(&mut gpu, &vec![0.0; rows * d], &|b, y| VisionCall::Norm(args(put(b, &weight), put(b, &bytes(&x)), y)));
        let error = relative(&got, &want);
        println!("{rows} rows of {d}: {error:.2e}");
        assert!(error < 1e-6, "{rows} rows of {d}: {error:e}");
        let in_place = written(&mut gpu, &x, &|b, y| VisionCall::Norm(args(put(b, &weight), y, y)));
        assert_eq!(bits(&in_place), bits(&got));
    }
}

fn attention<B: VisionBackend>(b: &mut B, [rows, heads, hd]: [usize; 3], size: f32) -> Vec<f32> {
    let n = rows * heads * hd;
    let part = |seed, by: f32| bytes(&noise(n, seed).iter().map(|v| v * by).collect::<Vec<_>>());
    written(b, &vec![GUARD; n], &|b, out| {
        VisionCall::Attend(SpkVisAttendArgs {
            q: put(b, &part(21, size)),
            k: put(b, &part(22, size)),
            v: put(b, &part(23, 1.0)),
            out,
            rows: rows as u32,
            heads: heads as u32,
            head_dim: hd as u32,
            scale: (hd as f32).powf(-0.5),
        })
    })
}

#[test]
fn attention_of_a_picture() {
    // Tiles of 128 queries and 64 keys, 32 keys at a time: less than one, one, one and a bit, many.
    for shape in [[1, 2, 16], [4, 1, 8], [32, 2, 128], [33, 3, 24], [64, 2, 128], [65, 1, 128], [128, 1, 128], [129, 2, 40], [748, 2, 128]] {
        // Scores of a few units, and of some hundred, as block 30 has them: the largest takes nearly all there.
        for size in [1.0f32, 17.0] {
            let (mut gpu, mut cpu) = (CudaBackend::new().unwrap(), ReferenceBackend::new());
            let (got, want) = (attention(&mut gpu, shape, size), attention(&mut cpu, shape, size));
            let error = relative(&got, &want);
            println!("{shape:?}, values up to {size}: {error:.2e}");
            assert!(error < if size > 1.0 { 2e-5 } else { 2e-6 }, "{shape:?}, values up to {size}: {error:e}");
            assert_eq!(bits(&attention(&mut gpu, shape, size)), bits(&got));
        }
    }
}

/// Every patch of the largest picture. The oracle here is FP64 and takes some of the queries, spread over the picture.
/// FP32 itself is some 1e-5 away from it after so many additions, so the kernel is held to what the reference's own
/// arithmetic does to the same queries.
#[test]
fn attention_of_the_largest_picture() {
    let (rows, hd) = (12_100usize, 128usize);
    let mut gpu = CudaBackend::new().unwrap();
    let got = attention(&mut gpu, [rows, 1, hd], 4.0);
    assert!(bits(&got) == bits(&attention(&mut gpu, [rows, 1, hd], 4.0)));
    let part = |seed, by: f32| noise(rows * hd, seed).iter().map(|v| v * by).collect::<Vec<f32>>();
    let (q, k, v) = (part(21, 4.0), part(22, 4.0), part(23, 1.0));
    let (mut device, mut single, mut double) = (vec![], vec![], vec![]);
    for i in (0..rows).step_by(173).chain([rows - 1]) {
        let q = &q[i * hd..][..hd];
        device.extend_from_slice(&got[i * hd..][..hd]);
        let scale = (hd as f64).powf(-0.5);
        let wide: Vec<f64> = k.chunks_exact(hd).map(|k| k.iter().zip(q).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() * scale).collect();
        let narrow: Vec<f32> = k.chunks_exact(hd).map(|k| k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale as f32).collect();
        let (top, top32) = (wide.iter().copied().fold(f64::NEG_INFINITY, f64::max), narrow.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let (total, total32) = (wide.iter().map(|s| (s - top).exp()).sum::<f64>(), narrow.iter().map(|s| (s - top32).exp()).sum::<f32>());
        for c in 0..hd {
            double.push(wide.iter().zip(v.chunks_exact(hd)).map(|(s, v)| (s - top).exp() / total * f64::from(v[c])).sum::<f64>() as f32);
            single.push(narrow.iter().zip(v.chunks_exact(hd)).map(|(s, v)| (s - top32).exp() / total32 * v[c]).sum::<f32>());
        }
    }
    let (error, reference) = (relative(&device, &double), relative(&single, &double));
    println!("{} of {rows} rows: {error:.2e}, the reference in FP32 {reference:.2e}", device.len() / hd);
    assert!(error < 1.5 * reference, "{error:e}, the reference in FP32 {reference:e}");
}

#[test]
fn cells_as_rows() {
    for (rows, cols, side, channels, stride, interleaved) in
        [(1, 1, 14, 3, 592, 0), (22, 34, 14, 3, 592, 0), (3, 5, 4, 3, 48, 0), (11, 17, 2, 256, 1024, 1), (55, 1, 2, 32, 128, 1)]
    {
        let x = noise((rows * cols * side * side * channels) as usize, 6);
        let args = |x, y| VisionCall::Unfold(SpkVisUnfoldArgs { x, y, rows, cols, side, channels, stride, interleaved });
        let before = vec![GUARD; (rows * cols * stride) as usize];
        let got = written(&mut CudaBackend::new().unwrap(), &before, &|b, y| args(put(b, &bytes(&x)), y));
        assert!(got == written(&mut ReferenceBackend::new(), &before, &|b, y| args(put(b, &bytes(&x)), y)), "{rows} by {cols} cells of {side}");
    }
}

/// The patches and the heads of the published encoder at an eighth of its width.
fn narrow() -> VisionEncoderConfig {
    VisionEncoderConfig {
        hidden_size: 256,
        intermediate_size: 768,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        text_hidden_size: 384,
        ..VisionEncoderConfig::nemochonk_nano()
    }
}

#[test]
fn whole_passes() {
    for (cfg, cells) in [(tiny(), vec![(1, 2), (1, 1), (2, 3), (4, 4)]), (narrow(), vec![(1, 1), (5, 9), (11, 2), (1, 55)])] {
        for gelu in [true, false] {
            let cfg = VisionEncoderConfig { projector_gelu_tanh_approximate: gelu, ..cfg };
            let (w, images) = (weights(&cfg, 292), pictures(&cfg, &cells));
            let mut gpu = CudaBackend::new().unwrap();
            let encoder = open(&mut gpu, &cfg, &w, cells.iter().map(|(h, w)| 4 * h * w).max().unwrap()).unwrap();
            let mut all = vec![];
            for image in &images {
                let mut want: Vec<(VisionStage, Vec<f32>)> = vec![];
                encode_images_traced(&cfg, &w.reference, std::slice::from_ref(image), &mut |stage, rows| want.push((stage, rows.to_vec()))).unwrap();
                let mut at = want.iter();
                let mut worst = 0.0f64;
                encoder
                    .encode_traced(&mut gpu, image, &mut |stage, rows| {
                        let (expected, want) = at.next().unwrap();
                        assert_eq!(stage, *expected);
                        worst = worst.max(relative(rows, want));
                    })
                    .unwrap();
                assert!(at.next().is_none());
                println!("width {}, {} by {} pixels: {worst:.2e} at the worst stage", cfg.hidden_size, image.width, image.height);
                assert!(worst < 5e-6, "{} by {}: {worst:e}", image.width, image.height);
                all.push(encoder.encode(&mut gpu, image).unwrap().read(&mut gpu).unwrap());
            }
            // Once more, in another order, without the reads between the launches: the same bits.
            for (image, first) in images.iter().zip(&all).rev() {
                assert_eq!(bits(&encoder.encode(&mut gpu, image).unwrap().read(&mut gpu).unwrap()), bits(first));
                // And in pieces, each waited for, down to one launch at a time.
                for nanos in [0, 100_000] {
                    let mut pass = encoder.begin(&mut gpu, image).unwrap();
                    let rows = loop {
                        let rows = encoder.advance(&mut gpu, &mut pass, nanos).unwrap();
                        gpu.sync().unwrap();
                        if let Some(rows) = rows {
                            break rows;
                        }
                    };
                    assert_eq!(bits(&rows.read(&mut gpu).unwrap()), bits(first), "{nanos} ns");
                }
            }
            let batch = encode_images(&cfg, &w.reference, &images).unwrap();
            assert!(relative(&all.concat(), &batch) < 5e-6);
            encoder.close(&mut gpu);
        }
    }
}

#[test]
fn a_capture_takes_no_launch_of_the_encoder() {
    let mut gpu = CudaBackend::new().unwrap();
    let at = put(&mut gpu, &[0u8; 4096]);
    let call = VisionCall::Norm(SpkVisNormArgs { weight: at, x: at + 1024, y: at + 2048, rows: 1, d: 8, eps: 1e-5, reserved: 0 });
    gpu.begin_graph().unwrap();
    assert!(gpu.launch_vision(&call).unwrap_err().to_string().contains("during a graph capture"));
    gpu.abort_graph();
    gpu.launch_vision(&call).unwrap();
    gpu.sync().unwrap();
}

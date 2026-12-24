//! `vision_encoder`: runs the image encoder on the device (`sparkplug_cuda::vision`) with the published weights, and
//! compares every stage with saved ones, or times it.
//!
//! ```text
//! vision_encoder --weights <DIR> --expect <DIR> [--tolerance 5e-4] [<PICTURE>...]
//! vision_encoder --weights <DIR> --time 448x448,1540x1540 [--runs 10] [--turns 1024]
//! ```
//!
//! `--weights` is a checkpoint directory as `convert` reads one. Of it the 276 tensors of
//! `docs/P6_PIXTRAL_VISION_SPEC.md` §2 are read, each checked for its name, shape and type.
//!
//! `--expect` holds stages under the names that `vision_reference --out` (sparkplug-format) gives them:
//! `<picture>.<stage>.f32`, or `.f64` for an oracle in FP64. A picture enters as its saved `pixels`, so nothing of the
//! preprocessing is compared here; `<picture>.tokens.u32` says how many rows of tokens it has. Without names, every
//! picture that has a saved `adapter` is run. A picture named without one is only held against the other two conditions.
//! The program fails if the adapter's rows are further than `--tolerance` from the saved ones by relative L2,
//! `|got - want| / |want|`, if any stage has a value that is not finite, if a second pass gives the adapter other bits,
//! or if nothing was compared.
//!
//! `--time` runs seeded pictures of these sizes (height by width, whole tokens of 28 pixels): one pass first, then
//! `--runs` that are timed from the pixels on the host to the end of the last kernel. The figures are worth something
//! only while nothing else uses the device, which this program cannot see. `--turns` also runs each picture in turns, as
//! the engine does beside streams that decode: each as long as a prefill pass of so many rows is taken to be
//! (`NANOS_A_ROW`), with the pixels' copy in the first.
use std::path::{Path, PathBuf};
use std::time::Instant;

use sparkplug_core::backend::Backend;
use sparkplug_core::error::BackendError;
use sparkplug_core::reference::vision::{VisionEncoderConfig, VisionImageInput, VisionStage};
use sparkplug_cuda::vision::{VisionEncoder, VisionMemory, NANOS_A_ROW};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::convert::safetensors::Checkpoint;

type Failure = Box<dyn std::error::Error>;

fn open(b: &mut CudaBackend, dir: &Path, cfg: &VisionEncoderConfig, max_patches: usize) -> Result<VisionEncoder, Failure> {
    let checkpoint = Checkpoint::open(dir)?;
    let start = Instant::now();
    let encoder = VisionEncoder::open(b, cfg, max_patches, &mut |name, shape| {
        let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
        checkpoint.expect(name, &shape, "BF16").and_then(|_| checkpoint.read_finite(name)).map_err(|e| BackendError::Invalid(e.to_string()))
    })?;
    let VisionMemory { weights, angles, scratch } = encoder.memory();
    println!(
        "device memory for up to {max_patches} patches: weights {weights}, angles {angles}, scratch {scratch}, together {} bytes; filled in {:.1} s",
        encoder.memory().total(),
        start.elapsed().as_secs_f64()
    );
    Ok(encoder)
}

/// A saved stage as FP64, if there is one.
fn saved(dir: &Path, picture: &str, stage: &str) -> Result<Option<Vec<f64>>, Failure> {
    let (wide, narrow) = (dir.join(format!("{picture}.{stage}.f64")), dir.join(format!("{picture}.{stage}.f32")));
    if wide.exists() {
        return Ok(Some(std::fs::read(wide)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("eight bytes"))).collect()));
    }
    if narrow.exists() {
        return Ok(Some(std::fs::read(narrow)?.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes(c.try_into().expect("four bytes")))).collect()));
    }
    Ok(None)
}

/// A picture from its saved pixels. Its rows of tokens each end with one that is not `[IMG]`: a break, or the end.
fn picture(dir: &Path, name: &str, cfg: &VisionEncoderConfig) -> Result<VisionImageInput, Failure> {
    let file = dir.join(format!("{name}.tokens.u32"));
    let tokens: Vec<u32> = std::fs::read(&file)
        .map_err(|e| format!("{}: {e}", file.display()))?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect();
    let cols = tokens.iter().take_while(|&&t| t == tokens[0]).count();
    let side = cfg.patch_size * cfg.spatial_merge_size;
    let (height, width) = (tokens.len() / (cols + 1) * side, cols * side);
    let chw: Vec<f32> = saved(dir, name, "pixels")?.ok_or(format!("{name} has no saved pixels"))?.into_iter().map(|v| v as f32).collect();
    if tokens.len() % (cols + 1) != 0 || chw.len() != cfg.num_channels * height * width {
        return Err(format!("{name}: {} values are not the pixels of {} tokens in rows of {cols}", chw.len(), tokens.len()).into());
    }
    Ok(VisionImageInput { height, width, chw })
}

fn stage_name(stage: VisionStage) -> String {
    match stage {
        VisionStage::PatchEmbedding => "patch_embedding".into(),
        VisionStage::PreNorm => "pre_norm".into(),
        VisionStage::Layer(n) => format!("layer_{n:02}"),
        VisionStage::ProjectorNorm => "projector_norm".into(),
        VisionStage::Merged => "merged".into(),
        VisionStage::Adapter => "adapter".into(),
    }
}

/// The largest difference of one value, and the relative L2 error: NaN with a value that is not a number.
fn distance(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut worst, mut diff, mut norm) = (0.0f64, 0.0f64, 0.0f64);
    for (got, want) in got.iter().zip(want) {
        let d = f64::from(*got) - want;
        (worst, diff, norm) = (worst.max(d.abs()), diff + d * d, norm + want * want);
    }
    (worst, (diff / norm).sqrt())
}

fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|v| v.to_bits()).collect()
}

fn compare(b: &mut CudaBackend, cfg: &VisionEncoderConfig, weights: &Path, dir: &Path, names: &[String], tolerance: f64) -> Result<Vec<String>, Failure> {
    let images = names.iter().map(|name| picture(dir, name, cfg)).collect::<Result<Vec<_>, _>>()?;
    let patches = |image: &VisionImageInput| image.height * image.width / (cfg.patch_size * cfg.patch_size);
    let encoder = open(b, weights, cfg, images.iter().map(patches).max().ok_or("no picture to run")?)?;
    let (mut failures, mut compared) = (vec![], 0);
    for (name, image) in names.iter().zip(&images) {
        println!("{name}: {} by {} pixels, {} patches", image.width, image.height, patches(image));
        let (mut stages, mut first) = (vec![], vec![]);
        encoder.encode_traced(b, image, &mut |stage, rows| {
            let stage = stage_name(stage);
            if let Some(at) = rows.iter().position(|v| !v.is_finite()) {
                failures.push(format!("{name}.{stage} has {} at {at}", rows[at]));
            }
            first = rows.to_vec();
            stages.push((stage, first.clone()));
        })?;
        for (stage, rows) in &stages {
            let Some(want) = saved(dir, name, stage)? else { continue };
            if want.len() != rows.len() {
                return Err(format!("{name}.{stage}: {} values here, {} saved", rows.len(), want.len()).into());
            }
            let (worst, relative) = distance(rows, &want);
            println!("{name}: {stage:<18} max abs {worst:.3e}  relative L2 {relative:.3e}");
            if stage == "adapter" {
                compared += 1;
                if relative.is_nan() || relative > tolerance {
                    failures.push(format!("{name}.adapter at {relative:.3e}"));
                }
            }
        }
        let again = encoder.encode(b, image)?.read(b)?;
        let same = bits(&again) == bits(&first);
        println!(
            "{name}: {} rows of {}, a second pass has {} bits",
            again.len() / cfg.text_hidden_size,
            cfg.text_hidden_size,
            if same { "the same" } else { "OTHER" }
        );
        if !same {
            failures.push(format!("{name}: two passes differ"));
        }
    }
    encoder.close(b);
    if compared == 0 {
        failures.push("no saved adapter to compare with".into());
    }
    Ok(failures)
}

fn time(
    b: &mut CudaBackend,
    cfg: &VisionEncoderConfig,
    weights: &Path,
    sizes: &[(usize, usize)],
    runs: usize,
    turn: Option<u64>,
) -> Result<Vec<String>, Failure> {
    let side = cfg.patch_size;
    let encoder = open(b, weights, cfg, sizes.iter().map(|(h, w)| h / side * (w / side)).max().ok_or("no size to time")?)?;
    let mut failures = vec![];
    for &(height, width) in sizes {
        let image = VisionImageInput::synthetic(height, width, cfg.num_channels, 1);
        let first = encoder.encode(b, &image)?.read(b)?;
        let mut ms = Vec::with_capacity(runs);
        for _ in 0..runs {
            let start = Instant::now();
            encoder.encode(b, &image)?;
            b.sync()?;
            ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let last = encoder.encode(b, &image)?.read(b)?;
        ms.sort_by(f64::total_cmp);
        println!(
            "{width} by {height}: {} patches, {} image tokens: {runs} passes, median {:.1} ms, {:.1} to {:.1}",
            height / side * (width / side),
            first.len() / cfg.text_hidden_size,
            ms[runs / 2],
            ms[0],
            ms[runs - 1]
        );
        if bits(&first) != bits(&last) || first.iter().any(|v| !v.is_finite()) {
            failures.push(format!("{width} by {height}: two passes differ, or a value is not finite"));
        }
        let Some(rows) = turn else { continue };
        let (mut turns, mut whole) = (vec![], vec![]);
        for _ in 0..runs {
            let begun = Instant::now();
            let mut start = begun;
            let mut pass = encoder.begin(b, &image)?;
            let done = loop {
                let done = encoder.advance(b, &mut pass, rows * NANOS_A_ROW)?;
                b.sync()?;
                turns.push(start.elapsed().as_secs_f64() * 1e3);
                start = Instant::now();
                if let Some(done) = done {
                    break done;
                }
            };
            whole.push(begun.elapsed().as_secs_f64() * 1e3);
            if bits(&done.read(b)?) != bits(&first) {
                failures.push(format!("{width} by {height}: a pass in turns has other bits"));
            }
        }
        turns.sort_by(f64::total_cmp);
        whole.sort_by(f64::total_cmp);
        println!(
            "{width} by {height}: in turns of {rows} rows ({} ms): {} turns, median {:.1} ms, the longest {:.1} ms; a pass {:.1} ms",
            rows * NANOS_A_ROW / 1_000_000,
            turns.len() / runs,
            turns[turns.len() / 2],
            turns[turns.len() - 1],
            whole[runs / 2]
        );
    }
    encoder.close(b);
    Ok(failures)
}

fn main() -> Result<(), Failure> {
    let usage = "usage: vision_encoder --weights <DIR> (--expect <DIR> [--tolerance 5e-4] [<PICTURE>...] | --time <HxW,...> [--runs 10] [--turns <ROWS>])";
    let (mut weights, mut expect, mut tolerance, mut sizes, mut runs, mut names) = (None, None, 5e-4, vec![], 10usize, vec![]);
    let mut turn = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--weights" => weights = Some(PathBuf::from(value()?)),
            "--expect" => expect = Some(PathBuf::from(value()?)),
            "--tolerance" => tolerance = value()?.parse()?,
            "--runs" => runs = value()?.parse::<usize>()?.max(1),
            "--turns" => turn = Some(value()?.parse()?),
            "--time" => {
                for size in value()?.split(',') {
                    let (h, w) = size.split_once('x').ok_or(usage)?;
                    sizes.push((h.parse()?, w.parse()?));
                }
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}\n{usage}").into()),
            name => names.push(name.to_string()),
        }
    }
    let weights = weights.ok_or(usage)?;
    if expect.is_some() != sizes.is_empty() {
        return Err(usage.into());
    }
    let cfg = VisionEncoderConfig::nemochonk_nano();
    let mut b = CudaBackend::new()?;
    let failures = match expect {
        Some(dir) => {
            if names.is_empty() {
                for file in std::fs::read_dir(&dir)? {
                    let file = file?.file_name();
                    let name = file.to_str().and_then(|f| f.strip_suffix(".adapter.f32").or(f.strip_suffix(".adapter.f64")));
                    names.extend(name.map(str::to_string));
                }
                names.sort();
                names.dedup();
            }
            compare(&mut b, &cfg, &weights, &dir, &names, tolerance)?
        }
        None => time(&mut b, &cfg, &weights, &sizes, runs, turn)?,
    };
    if failures.is_empty() {
        return Ok(());
    }
    Err(failures.join(", ").into())
}

//! `vision_reference`: runs the CPU reference of the vision encoder (`sparkplug_core::reference::vision`) on the
//! published weights, and compares what it computes with files from another implementation.
//!
//! ```text
//! vision_reference --weights <DIR> [--out <DIR>] [--expect <DIR>] [--tolerance 1e-3] [--layers 1,10,20,30]
//!                  <PICTURE.ppm>...
//! vision_reference --pixels-only [--out <DIR>] [--expect <DIR>] [--tolerance 1e-3] <PICTURE.ppm>...
//! ```
//!
//! `--weights` is a checkpoint directory as `convert` reads one: `consolidated*.safetensors` that hold the 276
//! tensors of `docs/P6_PIXTRAL_VISION_SPEC.md` §2. The text model's tensors need not be there. Every name, shape
//! and type is checked against `VisionEncoderConfig::nemochonk_nano().tensor_inventory()` before anything runs.
//!
//! A picture is a binary PPM (`P6`, 255 at most a value), which holds what a decoder returns and nothing else.
//! Each is preprocessed and encoded alone. With `--out`, the stages are written as little-endian FP32,
//! `<picture>.<stage>.f32`: `pixels` (`[3, H, W]`), `patch_embedding`, `pre_norm`, `layer_NN` for the blocks of
//! `--layers`, `projector_norm`, `merged`, `adapter` and `adapter_other_gelu` (the adapter with the GELU that
//! `params.json` does not name); the prompt's tokens as `<picture>.tokens.u32`. With `--pixels-only` the encoder
//! does not run and no weights are read: the pixels and the tokens are all there is.
//!
//! With `--expect`, every stage for which that directory has a file of the same name (`.f32`, or `.f64` for an
//! oracle in FP64) is compared with it: the largest difference of one value and the relative L2 error,
//! `|got - want| / |want|`. The program fails if a stage is beyond `--tolerance`, or if there is no file to
//! compare the adapter's result with.
//!
//! The reference is scalar code on one thread: 16 by 16 image tokens take it minutes, a picture of full size
//! hours. The times it prints are those of this processor and nothing a device will see. They are seconds that the
//! process spent computing where the system counts them (Linux), so that other work on the machine does not
//! lengthen them, and seconds by the clock elsewhere.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sparkplug_core::reference::vision::{
    encode_images_traced, vision_language_adapter, VisionEncoderConfig, VisionEncoderWeights, VisionImageInput, VisionLayerWeights, VisionStage,
};
use sparkplug_core::reference::vision_preprocess::{preprocess_rgb, VisionPreprocessConfig};
use sparkplug_format::convert::safetensors::Checkpoint;

type Failure = Box<dyn std::error::Error>;

/// The published tensors as FP32, each checked for its name, shape and type on the way.
fn load(dir: &Path, cfg: &VisionEncoderConfig) -> Result<VisionEncoderWeights, Failure> {
    let checkpoint = Checkpoint::open(dir)?;
    let inventory = cfg.tensor_inventory();
    let expected: BTreeSet<&str> = inventory.iter().map(|(name, _)| name.as_str()).collect();
    let prefixes = ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."];
    let unknown: Vec<&String> = checkpoint.tensors.keys().filter(|n| prefixes.iter().any(|p| n.starts_with(p)) && !expected.contains(n.as_str())).collect();
    if !unknown.is_empty() {
        return Err(format!("the checkpoint has vision tensors that the reference does not know: {unknown:?}").into());
    }
    let mut bytes = 0;
    let mut tensors = Vec::with_capacity(inventory.len());
    for (name, shape) in &inventory {
        let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
        bytes += checkpoint.expect(name, &shape, "BF16")?.len;
        tensors.push(checkpoint.read_f32(name)?);
    }
    println!("weights: {} tensors, all BF16 with the shapes of the reference, {bytes} bytes", tensors.len());
    let mut next = tensors.into_iter();
    let mut take = move || next.next().expect("one tensor for every name of the inventory");
    Ok(VisionEncoderWeights {
        patch_conv: take(),
        ln_pre: take(),
        layers: (0..cfg.num_hidden_layers)
            .map(|_| VisionLayerWeights {
                attention_norm: take(),
                wq: take(),
                wk: take(),
                wv: take(),
                wo: take(),
                ffn_norm: take(),
                w1: take(),
                w2: take(),
                w3: take(),
            })
            .collect(),
        pre_mm_projector_norm: take(),
        merging_layer: take(),
        adapter_w_in: take(),
        adapter_w_out: take(),
    })
}

/// A binary PPM: `P6`, width, height and the largest value in text, one white-space byte, then RGB rows.
fn read_ppm(path: &Path) -> Result<(usize, usize, Vec<u8>), Failure> {
    let data = std::fs::read(path)?;
    let mut at = 0;
    let mut field = || -> Option<&[u8]> {
        loop {
            while data.get(at)?.is_ascii_whitespace() {
                at += 1;
            }
            if data[at] != b'#' {
                break;
            }
            while *data.get(at)? != b'\n' {
                at += 1;
            }
        }
        let start = at;
        while !data.get(at)?.is_ascii_whitespace() {
            at += 1;
        }
        Some(&data[start..at])
    };
    let bad = || format!("{} is not a binary PPM of 8 bits a value", path.display());
    let magic = field().ok_or_else(bad)?.to_vec();
    let mut number = || field().and_then(|f| std::str::from_utf8(f).ok()?.parse::<usize>().ok());
    let (width, height, max) = (number().ok_or_else(bad)?, number().ok_or_else(bad)?, number().ok_or_else(bad)?);
    let pixels = width.checked_mul(height).and_then(|n| n.checked_mul(3)).ok_or_else(bad)?;
    if magic != b"P6" || max == 0 || max > 255 || data.len() != at + 1 + pixels {
        return Err(bad().into());
    }
    Ok((width, height, data[at + 1..].to_vec()))
}

/// Seconds this process has computed for, or seconds by the clock where the system does not say.
fn seconds(start: Instant) -> f64 {
    let computed = std::fs::read_to_string("/proc/self/schedstat").ok().and_then(|stat| stat.split_whitespace().next()?.parse::<f64>().ok());
    computed.map_or_else(|| start.elapsed().as_secs_f64(), |nanoseconds| nanoseconds / 1e9)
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

/// What `--expect` has for a stage, as FP64.
fn expected(dir: &Path, picture: &str, stage: &str) -> Result<Option<Vec<f64>>, Failure> {
    let (wide, narrow) = (dir.join(format!("{picture}.{stage}.f64")), dir.join(format!("{picture}.{stage}.f32")));
    if wide.exists() {
        return Ok(Some(std::fs::read(wide)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("eight bytes"))).collect()));
    }
    if narrow.exists() {
        return Ok(Some(std::fs::read(narrow)?.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes(c.try_into().expect("four bytes")))).collect()));
    }
    Ok(None)
}

struct Run {
    out: Option<PathBuf>,
    expect: Option<PathBuf>,
    tolerance: f64,
    layers: Vec<usize>,
    /// Stages beyond the tolerance, and pictures whose result had nothing to be compared with.
    failures: Vec<String>,
}

impl Run {
    /// Writes a stage and compares it. Returns whether there was a file to compare it with.
    fn stage(&mut self, picture: &str, stage: &str, rows: &[f32]) -> Result<bool, Failure> {
        if let Some(out) = &self.out {
            std::fs::write(out.join(format!("{picture}.{stage}.f32")), rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let Some(want) = self.expect.as_ref().map(|dir| expected(dir, picture, stage)).transpose()?.flatten() else {
            return Ok(false);
        };
        if want.len() != rows.len() {
            return Err(format!("{picture}.{stage}: {} values here, {} expected", rows.len(), want.len()).into());
        }
        let (mut worst, mut diff, mut norm) = (0.0f64, 0.0f64, 0.0f64);
        for (got, want) in rows.iter().zip(&want) {
            let d = f64::from(*got) - want;
            (worst, diff, norm) = (worst.max(d.abs()), diff + d * d, norm + want * want);
        }
        let relative = (diff / norm).sqrt();
        // A NaN on either side is beyond every tolerance.
        let within = relative <= self.tolerance;
        println!("{picture}: {stage:<18} max abs {worst:.3e}  relative L2 {relative:.3e}{}", if within { "" } else { "  BEYOND THE TOLERANCE" });
        if !within {
            self.failures.push(format!("{picture}.{stage}"));
        }
        Ok(true)
    }

    fn picture(&mut self, cfg: &VisionEncoderConfig, weights: Option<&VisionEncoderWeights>, path: &Path) -> Result<(), Failure> {
        let picture = path.file_stem().and_then(|s| s.to_str()).ok_or("a picture needs a name")?.to_string();
        let (width, height, rgb) = read_ppm(path)?;
        let pre = preprocess_rgb(&VisionPreprocessConfig::nemochonk_nano(), &rgb, width, height)?;
        let (rows, cols) = (pre.height / cfg.patch_size, pre.width / cfg.patch_size);
        let (n, m) = ((rows * cols) as f64, pre.counts.num_img_tokens as f64);
        println!(
            "{picture}: {width} by {height} pixels, resized to {} by {}: {} patches, {} by {} image tokens, {} tokens in the prompt",
            pre.width,
            pre.height,
            rows * cols,
            pre.counts.width_tokens,
            pre.counts.height_tokens,
            pre.counts.total_tokens
        );
        if let Some(out) = &self.out {
            std::fs::write(out.join(format!("{picture}.tokens.u32")), pre.tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let compared = self.stage(&picture, "pixels", &pre.chw)?;
        let Some(weights) = weights else {
            if self.expect.is_some() && !compared {
                self.failures.push(format!("{picture}.pixels (nothing to compare them with)"));
            }
            return Ok(());
        };

        // Multiplications with their additions, by the kind of kernel that a device needs for them.
        let (d, i, t, l) = (cfg.hidden_size as f64, cfg.intermediate_size as f64, cfg.text_hidden_size as f64, cfg.num_hidden_layers as f64);
        let taps = (cfg.num_channels * cfg.patch_size * cfg.patch_size) as f64;
        let merge = (cfg.spatial_merge_size * cfg.spatial_merge_size) as f64;
        println!(
            "{picture}: multiply-adds: patch convolution {:.3e}, wq wk wv wo {:.3e}, w1 w2 w3 {:.3e},",
            n * d * taps,
            l * n * 4.0 * d * d,
            l * n * 3.0 * d * i
        );
        println!(
            "{picture}:   attention scores {:.3e}, attention sums {:.3e}, merger {:.3e}, adapter {:.3e}",
            l * n * n * d,
            l * n * n * d,
            m * d * d * merge,
            m * (t * d + t * t)
        );
        println!(
            "{picture}: other work: {:.3e} values through an RMSNorm, {:.3e} through RoPE, {:.3e} scores through a softmax, {:.3e} SiLU, {:.3e} GELU",
            (2.0 * l + 2.0) * n * d,
            2.0 * l * n * d,
            l * n * n * cfg.num_attention_heads as f64,
            l * n * i,
            m * t
        );

        let image = VisionImageInput { height: pre.height, width: pre.width, chw: pre.chw };
        let mut seen: Vec<(VisionStage, f64, Vec<f32>)> = Vec::new();
        let (start, layers) = (Instant::now(), &self.layers);
        let began = seconds(start);
        encode_images_traced(cfg, weights, std::slice::from_ref(&image), &mut |stage, rows| {
            let keep = !matches!(stage, VisionStage::Layer(n) if !layers.contains(&n));
            seen.push((stage, seconds(start) - began, if keep { rows.to_vec() } else { Vec::new() }));
        })?;
        let at = |stage: VisionStage| seen.iter().find(|(s, _, _)| *s == stage).map(|(_, at, _)| *at).expect("every stage is shown");
        println!(
            "{picture}: {:.1} s: patch convolution and ln_pre {:.2} s, {} blocks {:.1} s, norm and merger {:.2} s, adapter {:.2} s",
            at(VisionStage::Adapter),
            at(VisionStage::PreNorm),
            cfg.num_hidden_layers,
            at(VisionStage::Layer(cfg.num_hidden_layers)) - at(VisionStage::PreNorm),
            at(VisionStage::Merged) - at(VisionStage::Layer(cfg.num_hidden_layers)),
            at(VisionStage::Adapter) - at(VisionStage::Merged)
        );

        let mut compared = false;
        for (stage, _, rows) in seen.iter().filter(|(_, _, rows)| !rows.is_empty()) {
            compared = self.stage(&picture, &stage_name(*stage), rows)?;
        }
        if self.expect.is_some() && !compared {
            self.failures.push(format!("{picture}.adapter (nothing to compare it with)"));
        }

        // The adapter once more with the other GELU, on the same input.
        let rows = |stage: VisionStage| seen.iter().find(|(s, _, _)| *s == stage).map(|(_, _, rows)| rows.as_slice()).expect("every stage is shown");
        let named = rows(VisionStage::Adapter);
        let tanh = cfg.projector_gelu_tanh_approximate;
        let other =
            vision_language_adapter(rows(VisionStage::Merged), &weights.adapter_w_in, &weights.adapter_w_out, cfg.hidden_size, cfg.text_hidden_size, !tanh)?;
        let (mut dot, mut a2, mut b2, mut diff, mut worst) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (a, b) in named.iter().zip(&other).map(|(a, b)| (f64::from(*a), f64::from(*b))) {
            (dot, a2, b2, diff, worst) = (dot + a * b, a2 + a * a, b2 + b * b, diff + (a - b) * (a - b), worst.max((a - b).abs()));
        }
        println!(
            "{picture}: tanh GELU against the exact one in the adapter: relative L2 {:.3e}, 1 - cosine {:.3e}, max abs {worst:.3e}",
            (diff / if tanh { b2 } else { a2 }).sqrt(),
            1.0 - dot / (a2 * b2).sqrt()
        );
        self.stage(&picture, "adapter_other_gelu", &other)?;
        Ok(())
    }
}

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut weights, mut out, mut expect, mut tolerance, mut layers, mut pictures) = (None, None, None, 1e-3, vec![1, 10, 20, 30], Vec::new());
    let mut pixels_only = false;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--weights" => weights = Some(PathBuf::from(value()?)),
            "--pixels-only" => pixels_only = true,
            "--out" => out = Some(PathBuf::from(value()?)),
            "--expect" => expect = Some(PathBuf::from(value()?)),
            "--tolerance" => tolerance = value()?.parse()?,
            "--layers" => layers = value()?.split(',').map(str::parse).collect::<Result<_, _>>()?,
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}").into()),
            picture => pictures.push(PathBuf::from(picture)),
        }
    }
    if pictures.is_empty() || weights.is_some() == pixels_only {
        return Err("usage: vision_reference (--weights <DIR> | --pixels-only) [--out <DIR>] [--expect <DIR>] [--tolerance 1e-3] [--layers 1,10,20,30] <PICTURE.ppm>..."
            .into());
    }
    if let Some(out) = &out {
        std::fs::create_dir_all(out)?;
    }
    let cfg = VisionEncoderConfig::nemochonk_nano();
    let weights = weights.map(|dir| load(&dir, &cfg)).transpose()?;

    let mut run = Run { out, expect, tolerance, layers, failures: Vec::new() };
    for picture in &pictures {
        run.picture(&cfg, weights.as_ref(), picture)?;
    }
    if run.failures.is_empty() {
        return Ok(());
    }
    Err(format!("not within a relative L2 error of {tolerance:e}: {}", run.failures.join(", ")).into())
}

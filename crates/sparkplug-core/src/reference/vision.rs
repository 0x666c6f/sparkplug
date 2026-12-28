//! The Pixtral-family vision encoder in scalar FP32: patch convolution, RMSNorm, transformer blocks
//! with a two-dimensional RoPE and attention that stays inside each picture, the 2 by 2 patch
//! merger and the adapter into the text model's width. It is the oracle a device encoder is tested
//! against, as [`super::ReferenceBackend`] is for the text kernels, and what that backend runs for
//! `serve --vision`.
//!
//! The steps and their order are those of `mistral_inference` (`vision_encoder.py`, `rope.py`,
//! `transformer_layers.py`, `transformer.py`) for a checkpoint in Mistral's own layout:
//! `docs/P6_PIXTRAL_VISION_SPEC.md` has the sources, the tensor names and what is still open.
//!
//! Matrices are row-major `[rows, columns]`; a linear layer's weight is `[out, in]` as in the
//! checkpoint, and no layer has a bias. A batch of pictures is one sequence of patches, picture
//! after picture, each picture row by row. The code is written to be read and compared with, not to
//! be fast: a picture of full size takes it hours.

use std::f64::consts::PI;

/// Shape and constants of a vision encoder, from the `vision_encoder` block of `params.json` and the
/// text model's width.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionEncoderConfig {
    /// Width of a patch's vector in the encoder.
    pub hidden_size: usize,
    /// Width inside the feed-forward network.
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: usize,
    /// Side of one patch in pixels.
    pub patch_size: usize,
    /// Patches per side that the merger turns into one image token.
    pub spatial_merge_size: usize,
    /// The longest side the position table reaches, in pixels.
    pub max_image_size: usize,
    /// `dim` of the text model: the width of what the adapter returns.
    pub text_hidden_size: usize,
    pub rope_theta: f64,
    /// Epsilon of every RMSNorm of the encoder.
    pub norm_eps: f64,
    /// The adapter's GELU: the tanh approximation if true, the exact one (erf) if false.
    pub projector_gelu_tanh_approximate: bool,
    /// `[IMG]`
    pub image_token_id: u32,
    /// `[IMG_BREAK]`
    pub image_break_token_id: u32,
    /// `[IMG_END]`
    pub image_end_token_id: u32,
}

impl VisionEncoderConfig {
    /// NemoChonk-Nano as its `params.json` describes it: 30 layers of width 2,048 with 16 heads,
    /// patches of 14 merged 2 by 2, an adapter into 3,072.
    pub fn nemochonk_nano() -> Self {
        VisionEncoderConfig {
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 30,
            num_attention_heads: 16,
            num_channels: 3,
            patch_size: 14,
            spatial_merge_size: 2,
            max_image_size: 1540,
            text_hidden_size: 3072,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            projector_gelu_tanh_approximate: true,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn validate(&self) -> Result<(), String> {
        let sizes = [
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_channels,
            self.patch_size,
            self.spatial_merge_size,
            self.max_image_size,
            self.text_hidden_size,
        ];
        if sizes.contains(&0) {
            return Err("every size of a vision encoder must be positive".into());
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(format!("hidden_size {} is not a multiple of {} heads", self.hidden_size, self.num_attention_heads));
        }
        if self.head_dim() % 2 != 0 {
            return Err(format!("RoPE needs an even head_dim, not {}", self.head_dim()));
        }
        if self.max_image_size < self.patch_size * self.spatial_merge_size {
            return Err("max_image_size is smaller than one image token".into());
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err("rope_theta must be positive and finite".into());
        }
        if !(self.norm_eps.is_finite() && self.norm_eps >= 0.0) {
            return Err("norm_eps must be finite and not negative".into());
        }
        let (img, brk, end) = (self.image_token_id, self.image_break_token_id, self.image_end_token_id);
        if img == brk || img == end || brk == end {
            return Err("[IMG], [IMG_BREAK] and [IMG_END] must be three different tokens".into());
        }
        Ok(())
    }

    /// Every tensor of the encoder, the merger and the adapter by its name in a consolidated
    /// checkpoint, with its shape, in the order of [`VisionEncoderWeights`].
    pub fn tensor_inventory(&self) -> Vec<(String, Vec<usize>)> {
        let (d, i, p) = (self.hidden_size, self.intermediate_size, self.patch_size);
        let merged = d * self.spatial_merge_size * self.spatial_merge_size;
        let mut all =
            vec![("vision_encoder.patch_conv.weight".to_string(), vec![d, self.num_channels, p, p]), ("vision_encoder.ln_pre.weight".to_string(), vec![d])];
        for layer in 0..self.num_hidden_layers {
            let name = |tensor: &str| format!("vision_encoder.transformer.layers.{layer}.{tensor}.weight");
            all.push((name("attention_norm"), vec![d]));
            for w in ["wq", "wk", "wv", "wo"] {
                all.push((name(&format!("attention.{w}")), vec![d, d]));
            }
            all.push((name("ffn_norm"), vec![d]));
            all.push((name("feed_forward.w1"), vec![i, d]));
            all.push((name("feed_forward.w2"), vec![d, i]));
            all.push((name("feed_forward.w3"), vec![i, d]));
        }
        all.push(("pre_mm_projector_norm.weight".to_string(), vec![d]));
        all.push(("patch_merger.merging_layer.weight".to_string(), vec![d, merged]));
        all.push(("vision_language_adapter.w_in.weight".to_string(), vec![self.text_hidden_size, d]));
        all.push(("vision_language_adapter.w_out.weight".to_string(), vec![self.text_hidden_size, self.text_hidden_size]));
        all
    }

    /// Values in all tensors of [`Self::tensor_inventory`].
    pub fn parameter_count(&self) -> u64 {
        self.tensor_inventory().iter().map(|(_, shape)| shape.iter().map(|&n| n as u64).product::<u64>()).sum()
    }
}

/// One transformer block: two norms, attention and a gated feed-forward network.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionLayerWeights {
    /// `[hidden]`
    pub attention_norm: Vec<f32>,
    /// `[hidden, hidden]`
    pub wq: Vec<f32>,
    /// `[hidden, hidden]`
    pub wk: Vec<f32>,
    /// `[hidden, hidden]`
    pub wv: Vec<f32>,
    /// `[hidden, hidden]`
    pub wo: Vec<f32>,
    /// `[hidden]`
    pub ffn_norm: Vec<f32>,
    /// `[intermediate, hidden]`: the gate, through SiLU.
    pub w1: Vec<f32>,
    /// `[hidden, intermediate]`: back to the encoder's width.
    pub w2: Vec<f32>,
    /// `[intermediate, hidden]`: what the gate multiplies.
    pub w3: Vec<f32>,
}

/// All weights, named as in the checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionEncoderWeights {
    /// `vision_encoder.patch_conv.weight`, `[hidden, channels, patch, patch]`
    pub patch_conv: Vec<f32>,
    /// `vision_encoder.ln_pre.weight`, `[hidden]`
    pub ln_pre: Vec<f32>,
    pub layers: Vec<VisionLayerWeights>,
    /// `pre_mm_projector_norm.weight`, `[hidden]`
    pub pre_mm_projector_norm: Vec<f32>,
    /// `patch_merger.merging_layer.weight`, `[hidden, hidden * merge * merge]`
    pub merging_layer: Vec<f32>,
    /// `vision_language_adapter.w_in.weight`, `[text_hidden, hidden]`
    pub adapter_w_in: Vec<f32>,
    /// `vision_language_adapter.w_out.weight`, `[text_hidden, text_hidden]`
    pub adapter_w_out: Vec<f32>,
}

/// SplitMix64: the stream that [`VisionEncoderWeights::synthetic`] and [`VisionImageInput::synthetic`]
/// draw from. A test in another language repeats it to build the same fixture.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// The top 24 bits as a value in -1..1, exact in FP32.
    fn unit(&mut self) -> f64 {
        (self.next() >> 40) as f64 / 8_388_608.0 - 1.0
    }

    /// `n` values in `offset - spread .. offset + spread`, each computed in FP64 and rounded once.
    fn tensor(&mut self, n: usize, offset: f64, spread: f64) -> Vec<f32> {
        (0..n).map(|_| (offset + self.unit() * spread) as f32).collect()
    }
}

impl VisionEncoderWeights {
    /// Weights for a test, the same for the same `cfg` and `seed` on every machine: one SplitMix64
    /// stream in the order of [`VisionEncoderConfig::tensor_inventory`]. A norm's weights lie in
    /// 0.75..1.25; a matrix's in plus and minus `sqrt(3 / inputs)`, which keeps the size of what goes
    /// through it.
    ///
    /// # Panics
    /// If `cfg` is not valid.
    pub fn synthetic(cfg: &VisionEncoderConfig, seed: u64) -> Self {
        cfg.validate().expect("a valid vision encoder");
        let mut rng = SplitMix64(seed);
        let (d, i, t) = (cfg.hidden_size, cfg.intermediate_size, cfg.text_hidden_size);
        let merged = d * cfg.spatial_merge_size * cfg.spatial_merge_size;
        let conv_in = cfg.num_channels * cfg.patch_size * cfg.patch_size;
        let matrix = |rng: &mut SplitMix64, out: usize, inputs: usize| rng.tensor(out * inputs, 0.0, (3.0 / inputs as f64).sqrt());
        let norm = |rng: &mut SplitMix64| rng.tensor(d, 1.0, 0.25);
        let patch_conv = matrix(&mut rng, d, conv_in);
        let ln_pre = norm(&mut rng);
        let layers = (0..cfg.num_hidden_layers)
            .map(|_| VisionLayerWeights {
                attention_norm: norm(&mut rng),
                wq: matrix(&mut rng, d, d),
                wk: matrix(&mut rng, d, d),
                wv: matrix(&mut rng, d, d),
                wo: matrix(&mut rng, d, d),
                ffn_norm: norm(&mut rng),
                w1: matrix(&mut rng, i, d),
                w2: matrix(&mut rng, d, i),
                w3: matrix(&mut rng, i, d),
            })
            .collect();
        VisionEncoderWeights {
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm: norm(&mut rng),
            merging_layer: matrix(&mut rng, d, merged),
            adapter_w_in: matrix(&mut rng, t, d),
            adapter_w_out: matrix(&mut rng, t, t),
        }
    }

    /// The weights from their tensors in the order of [`VisionEncoderConfig::tensor_inventory`].
    pub fn of(cfg: &VisionEncoderConfig, tensors: Vec<Vec<f32>>) -> Result<Self, String> {
        cfg.validate()?;
        let (have, want) = (tensors.len(), cfg.tensor_inventory().len());
        if have != want {
            return Err(format!("{have} tensors for an encoder of {want}"));
        }
        let mut tensors = tensors.into_iter();
        let mut next = || tensors.next().expect("as many as the inventory has");
        let (patch_conv, ln_pre) = (next(), next());
        let layers = (0..cfg.num_hidden_layers)
            .map(|_| VisionLayerWeights {
                attention_norm: next(),
                wq: next(),
                wk: next(),
                wv: next(),
                wo: next(),
                ffn_norm: next(),
                w1: next(),
                w2: next(),
                w3: next(),
            })
            .collect();
        let (pre_mm_projector_norm, merging_layer) = (next(), next());
        let weights = VisionEncoderWeights { patch_conv, ln_pre, layers, pre_mm_projector_norm, merging_layer, adapter_w_in: next(), adapter_w_out: next() };
        weights.validate(cfg)?;
        Ok(weights)
    }

    /// The tensors in the order of [`VisionEncoderConfig::tensor_inventory`].
    pub fn tensors(&self) -> Vec<&[f32]> {
        let mut all: Vec<&[f32]> = vec![&self.patch_conv, &self.ln_pre];
        for l in &self.layers {
            all.extend([&l.attention_norm, &l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_norm, &l.w1, &l.w2, &l.w3].map(|t| t.as_slice()));
        }
        all.extend([&self.pre_mm_projector_norm, &self.merging_layer, &self.adapter_w_in, &self.adapter_w_out].map(|t| t.as_slice()));
        all
    }

    /// Every tensor has the length its shape in `cfg` asks for.
    pub fn validate(&self, cfg: &VisionEncoderConfig) -> Result<(), String> {
        cfg.validate()?;
        let (have, want) = (self.tensors(), cfg.tensor_inventory());
        if have.len() != want.len() {
            return Err(format!("{} layers of weights for an encoder of {}", self.layers.len(), cfg.num_hidden_layers));
        }
        for (tensor, (name, shape)) in have.iter().zip(&want) {
            expect_len(name, tensor.len(), shape.iter().product())?;
        }
        Ok(())
    }
}

/// One picture as the encoder reads it: normalized pixels, `[channels, height, width]`.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionImageInput {
    /// Rows of pixels.
    pub height: usize,
    /// Pixels per row.
    pub width: usize,
    pub chw: Vec<f32>,
}

impl VisionImageInput {
    /// A picture of noise in -2..2 for a test, from the stream of [`VisionEncoderWeights::synthetic`].
    pub fn synthetic(height: usize, width: usize, channels: usize, seed: u64) -> Self {
        VisionImageInput { height, width, chw: SplitMix64(seed).tensor(channels * height * width, 0.0, 2.0) }
    }
}

fn expect_len(what: &str, got: usize, want: usize) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{what} has {got} values, not {want}"))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x @ weight^T`: rows of `inputs` values through a weight of `[outputs, inputs]`.
fn linear(x: &[f32], weight: &[f32], inputs: usize, outputs: usize) -> Vec<f32> {
    debug_assert!(x.len() % inputs == 0 && weight.len() == inputs * outputs);
    let mut y = Vec::with_capacity(x.len() / inputs * outputs);
    for row in x.chunks_exact(inputs) {
        y.extend(weight.chunks_exact(inputs).map(|w| dot(row, w)));
    }
    y
}

fn add_into(x: &mut [f32], branch: &[f32]) {
    for (a, b) in x.iter_mut().zip(branch) {
        *a += b;
    }
}

/// Patches per column and per row of a picture, `(H_p, W_p)`, once its size is one the encoder takes:
/// sides that are whole patches, a patch grid that is whole merged cells, nothing beyond
/// `max_image_size`.
pub fn patch_grid(cfg: &VisionEncoderConfig, image: &VisionImageInput) -> Result<(usize, usize), String> {
    cfg.validate()?;
    let (h, w) = (image.height, image.width);
    let cell = cfg.patch_size * cfg.spatial_merge_size;
    if h == 0 || w == 0 || h % cell != 0 || w % cell != 0 {
        return Err(format!("an image of {w} by {h} pixels is not a whole number of {cell} by {cell} cells"));
    }
    if h > cfg.max_image_size || w > cfg.max_image_size {
        return Err(format!("an image of {w} by {h} pixels is beyond {} a side", cfg.max_image_size));
    }
    expect_len("the image", image.chw.len(), cfg.num_channels * h * w)?;
    Ok((h / cfg.patch_size, w / cfg.patch_size))
}

/// Row and column of every patch of a batch within its own picture, in the order of the sequence.
pub fn patch_positions(grids: &[(usize, usize)]) -> Vec<(usize, usize)> {
    grids.iter().flat_map(|&(rows, cols)| (0..rows).flat_map(move |r| (0..cols).map(move |c| (r, c)))).collect()
}

/// The patch convolution: kernel and stride of one patch, no bias. `weight` is
/// `[hidden, channels, patch, patch]`; the result is `[H_p * W_p, hidden]`, patches row by row.
pub fn patch_embed_conv2d(cfg: &VisionEncoderConfig, weight: &[f32], image: &VisionImageInput) -> Result<Vec<f32>, String> {
    let (rows, cols) = patch_grid(cfg, image)?;
    let (d, ch, p) = (cfg.hidden_size, cfg.num_channels, cfg.patch_size);
    expect_len("patch_conv", weight.len(), d * ch * p * p)?;
    let mut out = Vec::with_capacity(rows * cols * d);
    let mut patch = vec![0.0f32; ch * p * p];
    for pr in 0..rows {
        for pc in 0..cols {
            // The patch in the kernel's order: channel, then row, then column.
            for c in 0..ch {
                for ky in 0..p {
                    let line = &image.chw[(c * image.height + pr * p + ky) * image.width + pc * p..][..p];
                    patch[(c * p + ky) * p..][..p].copy_from_slice(line);
                }
            }
            out.extend(weight.chunks_exact(ch * p * p).map(|kernel| dot(&patch, kernel)));
        }
    }
    Ok(out)
}

/// RMSNorm of every row of `x` (rows as wide as `weight`): `x / sqrt(mean(x^2) + eps) * weight`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    let d = weight.len();
    if d == 0 || x.len() % d != 0 {
        return Err(format!("{} values are not rows of {d}", x.len()));
    }
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let mean_square = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        out.extend(row.iter().zip(weight).map(|(v, w)| v * scale * w));
    }
    Ok(out)
}

/// The angle that pair `pair` of a head turns by for the patch at (`row`, `col`).
///
/// A head has `head_dim / 2` pairs and as many frequencies, `theta^(-2m / head_dim)` for `m` from 0.
/// The first half of the pairs turns with the row and takes the even frequencies in order; the
/// second half turns with the column and takes the odd ones. Computed in FP32, as the published
/// code builds its table.
pub fn rope_2d_angle(pair: usize, row: usize, col: usize, head_dim: usize, theta: f32) -> f32 {
    let row_pairs = (head_dim / 2).div_ceil(2);
    let (position, m) = if pair < row_pairs { (row, 2 * pair) } else { (col, 2 * (pair - row_pairs) + 1) };
    let freq = 1.0 / theta.powf((2 * m) as f32 / head_dim as f32);
    position as f32 * freq
}

/// Two-dimensional RoPE in Mistral's own pairing: within every head, values `2j` and `2j + 1` are one
/// complex number, turned by [`rope_2d_angle`]. `x` is `[patches, num_heads * head_dim]`, one
/// position per patch. (A checkpoint converted for `transformers` pairs value `j` with value
/// `j + head_dim / 2` and has the rows of `wq` and `wk` reordered to match.)
pub fn apply_rope_2d(x: &mut [f32], positions: &[(usize, usize)], num_heads: usize, head_dim: usize, theta: f32) -> Result<(), String> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(format!("RoPE needs an even head_dim, not {head_dim}"));
    }
    expect_len("the rows to rotate", x.len(), positions.len() * num_heads * head_dim)?;
    for (token, &(row, col)) in x.chunks_exact_mut((num_heads * head_dim).max(1)).zip(positions) {
        for head in token.chunks_exact_mut(head_dim) {
            for (pair, v) in head.chunks_exact_mut(2).enumerate() {
                let (sin, cos) = rope_2d_angle(pair, row, col, head_dim, theta).sin_cos();
                (v[0], v[1]) = (v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos);
            }
        }
    }
    Ok(())
}

fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    for s in scores.iter_mut() {
        *s /= sum;
    }
}

/// The attention branch of one block over a batch of pictures: `wq`, `wk` and `wv`, RoPE on queries
/// and keys, per head `softmax(q . k / sqrt(head_dim))` over the patches of the same picture, then
/// `wo`. No patch sees a patch of another picture (a block-diagonal mask), and inside a picture
/// every patch sees every patch: nothing is causal.
///
/// `x` is the normed input `[patches, hidden]`, `grids` the `(H_p, W_p)` of each picture in order.
/// Returns what is added to the residual, `[patches, hidden]`.
pub fn multi_image_attention(cfg: &VisionEncoderConfig, layer: &VisionLayerWeights, x: &[f32], grids: &[(usize, usize)]) -> Result<Vec<f32>, String> {
    cfg.validate()?;
    let (d, heads, hd) = (cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim());
    let patches: usize = grids.iter().map(|&(rows, cols)| rows * cols).sum();
    expect_len("the attention input", x.len(), patches * d)?;
    for (name, w) in [("wq", &layer.wq), ("wk", &layer.wk), ("wv", &layer.wv), ("wo", &layer.wo)] {
        expect_len(name, w.len(), d * d)?;
    }
    let positions = patch_positions(grids);
    let mut q = linear(x, &layer.wq, d, d);
    let mut k = linear(x, &layer.wk, d, d);
    let v = linear(x, &layer.wv, d, d);
    apply_rope_2d(&mut q, &positions, heads, hd, cfg.rope_theta as f32)?;
    apply_rope_2d(&mut k, &positions, heads, hd, cfg.rope_theta as f32)?;

    let scale = (hd as f64).powf(-0.5) as f32;
    let mut mixed = vec![0.0f32; patches * d];
    let mut first = 0;
    for &(rows, cols) in grids {
        // The keys of this picture and no others.
        let picture = first..first + rows * cols;
        let mut scores = vec![0.0f32; picture.len()];
        for i in picture.clone() {
            for head in 0..heads {
                let at = |token: usize| token * d + head * hd..token * d + (head + 1) * hd;
                for (s, j) in scores.iter_mut().zip(picture.clone()) {
                    *s = dot(&q[at(i)], &k[at(j)]) * scale;
                }
                softmax(&mut scores);
                for (&weight, j) in scores.iter().zip(picture.clone()) {
                    for (o, value) in mixed[at(i)].iter_mut().zip(&v[at(j)]) {
                        *o += weight * value;
                    }
                }
            }
        }
        first = picture.end;
    }
    Ok(linear(&mixed, &layer.wo, d, d))
}

/// The feed-forward branch of one block: `(silu(x @ w1^T) * (x @ w3^T)) @ w2^T`. `x` is the normed
/// input `[patches, hidden]`; returns what is added to the residual.
pub fn swiglu_ffn(cfg: &VisionEncoderConfig, layer: &VisionLayerWeights, x: &[f32]) -> Result<Vec<f32>, String> {
    cfg.validate()?;
    let (d, i) = (cfg.hidden_size, cfg.intermediate_size);
    if x.len() % d != 0 {
        return Err(format!("{} values are not rows of {d}", x.len()));
    }
    expect_len("w1", layer.w1.len(), i * d)?;
    expect_len("w2", layer.w2.len(), d * i)?;
    expect_len("w3", layer.w3.len(), i * d)?;
    let mut gated = linear(x, &layer.w1, d, i);
    for (gate, up) in gated.iter_mut().zip(linear(x, &layer.w3, d, i)) {
        *gate = *gate / (1.0 + (-*gate).exp()) * up;
    }
    Ok(linear(&gated, &layer.w2, i, d))
}

/// The gathering half of the patch merger, as `torch.nn.functional.unfold` with a kernel and stride
/// of `merge` orders it. `x` is one picture's patches `[H_p * W_p, hidden]`, `grid` its
/// `(H_p, W_p)`. Each merged cell, row by row, becomes one row of `hidden * merge * merge` values:
/// the value of channel `c` of the patch at row `dr`, column `dc` of the cell is at
/// `c * merge * merge + dr * merge + dc`. Channels come first, not patches.
pub fn patch_unfold_2d(x: &[f32], hidden: usize, grid: (usize, usize), merge: usize) -> Result<Vec<f32>, String> {
    let (rows, cols) = grid;
    if hidden == 0 || merge == 0 || rows == 0 || cols == 0 || rows % merge != 0 || cols % merge != 0 {
        return Err(format!("a grid of {rows} by {cols} patches is not a whole number of {merge} by {merge} cells"));
    }
    expect_len("the patches to merge", x.len(), rows * cols * hidden)?;
    let mut out = Vec::with_capacity(x.len());
    for mr in 0..rows / merge {
        for mc in 0..cols / merge {
            let start = (mr * merge * cols + mc * merge) * hidden;
            append_cell(&mut out, &x[start..], hidden, cols, merge);
        }
    }
    Ok(out)
}

// The input slice starts at the top-left patch of this cell. Rows retain the picture stride.
fn append_cell(out: &mut Vec<f32>, patches: &[f32], hidden: usize, cols: usize, merge: usize) {
    for c in 0..hidden {
        for dr in 0..merge {
            for dc in 0..merge {
                out.push(patches[(dr * cols + dc) * hidden + c]);
            }
        }
    }
}

// The encoder already validated the grids and weights. Reuse one cell across all pictures
// and write each projected row directly into the batch, preserving linear's dot order.
fn merge_packed(x: &[f32], hidden: usize, grids: &[(usize, usize)], merge: usize, weight: &[f32]) -> Vec<f32> {
    if grids.is_empty() {
        return Vec::new();
    }
    if merge == 1 {
        return linear(x, weight, hidden, hidden);
    }
    let width = hidden * merge * merge;
    let mut merged = Vec::with_capacity(x.len() / width * hidden);
    let mut cell = Vec::with_capacity(width);
    let mut first = 0;
    for &(rows, cols) in grids {
        let picture = &x[first * hidden..(first + rows * cols) * hidden];
        for row in (0..rows).step_by(merge) {
            for col in (0..cols).step_by(merge) {
                cell.clear();
                let start = (row * cols + col) * hidden;
                append_cell(&mut cell, &picture[start..], hidden, cols, merge);
                merged.extend(weight.chunks_exact(width).map(|w| dot(&cell, w)));
            }
        }
        first += rows * cols;
    }
    debug_assert_eq!(first * hidden, x.len());
    merged
}

/// The patch merger for one picture: [`patch_unfold_2d`], then the merging layer
/// (`[hidden, hidden * merge * merge]`, no bias). Returns `[H_p / merge * W_p / merge, hidden]`.
pub fn patch_merge_2d(x: &[f32], hidden: usize, grid: (usize, usize), merge: usize, weight: &[f32]) -> Result<Vec<f32>, String> {
    let cells = patch_unfold_2d(x, hidden, grid, merge)?;
    expect_len("merging_layer", weight.len(), hidden * hidden * merge * merge)?;
    Ok(linear(&cells, weight, hidden * merge * merge, hidden))
}

/// The error function, to about 1e-14: its series below 3, a continued fraction for the rest.
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let value = if a < 3.0 {
        let (mut term, mut sum) = (a, a);
        for n in 1..200 {
            term *= -a * a / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 {
                break;
            }
        }
        sum * 2.0 / PI.sqrt()
    } else if a < 6.0 {
        let tail = (1..=60).rev().fold(0.0, |t, k| (k as f64 / (2.0 * a * a)) / (1.0 + t));
        1.0 - (-a * a).exp() / (a * PI.sqrt()) / (1.0 + tail)
    } else {
        1.0
    };
    value.copysign(x)
}

/// GELU with the tanh approximation: `0.5 u (1 + tanh(sqrt(2 / pi) (u + 0.044715 u^3)))`.
pub fn gelu_tanh(u: f32) -> f32 {
    let inner = (2.0 / PI).sqrt() as f32 * (u + 0.044715 * u * u * u);
    0.5 * u * (1.0 + inner.tanh())
}

/// The exact GELU: `0.5 u (1 + erf(u / sqrt(2)))`. It differs from [`gelu_tanh`] by up to 4.8e-4.
pub fn gelu_erf(u: f32) -> f32 {
    (0.5 * f64::from(u) * (1.0 + erf(f64::from(u) / 2.0f64.sqrt()))) as f32
}

/// The adapter into the text model: `w_in` (`[text_hidden, hidden]`), GELU, `w_out`
/// (`[text_hidden, text_hidden]`), no bias. `x` is `[image tokens, hidden]`; `gelu_tanh_approximate`
/// picks [`gelu_tanh`] over [`gelu_erf`].
pub fn vision_language_adapter(
    x: &[f32],
    w_in: &[f32],
    w_out: &[f32],
    hidden: usize,
    text_hidden: usize,
    gelu_tanh_approximate: bool,
) -> Result<Vec<f32>, String> {
    if hidden == 0 || text_hidden == 0 || x.len() % hidden != 0 {
        return Err(format!("{} values are not rows of {hidden}", x.len()));
    }
    expect_len("w_in", w_in.len(), text_hidden * hidden)?;
    expect_len("w_out", w_out.len(), text_hidden * text_hidden)?;
    let mut h = linear(x, w_in, hidden, text_hidden);
    let gelu = if gelu_tanh_approximate { gelu_tanh } else { gelu_erf };
    for v in h.iter_mut() {
        *v = gelu(*v);
    }
    Ok(linear(&h, w_out, text_hidden, text_hidden))
}

/// A point of the forward pass at which [`encode_images_traced`] shows what it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionStage {
    /// What the patch convolution returns for all pictures, `[patches, hidden]`, before `ln_pre`.
    PatchEmbedding,
    /// After `ln_pre`: what the first block reads.
    PreNorm,
    /// The residual after block `n`, counted from 1.
    Layer(usize),
    /// After `pre_mm_projector_norm`: what the merger reads.
    ProjectorNorm,
    /// What the merging layer returns, `[image tokens, hidden]`: the adapter's input.
    Merged,
    /// The adapter's result, `[image tokens, text_hidden_size]`: what [`encode_images`] returns.
    Adapter,
}

/// The whole encoder for one batch of pictures: the embedding of every image token of every
/// picture, `[image tokens, text_hidden_size]`, pictures in order and each row by row, which is the
/// order of the `[IMG]` tokens in the prompt.
///
/// Patch convolution per picture; `ln_pre`; the blocks, each `x += attention(norm(x))` and then
/// `x += ffn(norm(x))`; `pre_mm_projector_norm`; the patch merger per picture; the adapter.
pub fn encode_images(cfg: &VisionEncoderConfig, weights: &VisionEncoderWeights, images: &[VisionImageInput]) -> Result<Vec<f32>, String> {
    encode_images_traced(cfg, weights, images, &mut |_, _| {})
}

/// [`encode_images`], which shows `see` the rows of every [`VisionStage`] in the order of the pass:
/// what a device encoder, or another implementation, is compared with layer by layer.
pub fn encode_images_traced(
    cfg: &VisionEncoderConfig,
    weights: &VisionEncoderWeights,
    images: &[VisionImageInput],
    see: &mut dyn FnMut(VisionStage, &[f32]),
) -> Result<Vec<f32>, String> {
    weights.validate(cfg)?;
    let grids = images.iter().map(|image| patch_grid(cfg, image)).collect::<Result<Vec<_>, _>>()?;
    let (d, eps) = (cfg.hidden_size, cfg.norm_eps as f32);

    let mut x = {
        let mut patches = Vec::new();
        for image in images {
            patches.extend(patch_embed_conv2d(cfg, &weights.patch_conv, image)?);
        }
        see(VisionStage::PatchEmbedding, &patches);
        rmsnorm(&patches, &weights.ln_pre, eps)?
    };
    see(VisionStage::PreNorm, &x);
    for (n, layer) in weights.layers.iter().enumerate() {
        let attention = multi_image_attention(cfg, layer, &rmsnorm(&x, &layer.attention_norm, eps)?, &grids)?;
        add_into(&mut x, &attention);
        let ffn = swiglu_ffn(cfg, layer, &rmsnorm(&x, &layer.ffn_norm, eps)?)?;
        add_into(&mut x, &ffn);
        see(VisionStage::Layer(n + 1), &x);
    }
    let x = rmsnorm(&x, &weights.pre_mm_projector_norm, eps)?;
    see(VisionStage::ProjectorNorm, &x);

    let merged = merge_packed(&x, d, &grids, cfg.spatial_merge_size, &weights.merging_layer);
    see(VisionStage::Merged, &merged);
    let out = vision_language_adapter(&merged, &weights.adapter_w_in, &weights.adapter_w_out, d, cfg.text_hidden_size, cfg.projector_gelu_tanh_approximate)?;
    see(VisionStage::Adapter, &out);
    Ok(out)
}

/// Puts the encoder's rows where the prompt has `[IMG]`: the n-th `image_token_id` of `token_ids`
/// gets row n of `image_embeddings`. Every other row of `text_embeddings` (`[tokens, hidden]`),
/// those of `[IMG_BREAK]` and `[IMG_END]` among them, stays as the text model's table gave it.
/// Nothing is written unless the prompt has exactly as many `[IMG]` as there are rows.
pub fn inject_image_embeddings(
    token_ids: &[u32],
    text_embeddings: &mut [f32],
    hidden: usize,
    image_token_id: u32,
    image_embeddings: &[f32],
) -> Result<(), String> {
    if hidden == 0 {
        return Err("an embedding has at least one value".into());
    }
    expect_len("the prompt's embeddings", text_embeddings.len(), token_ids.len() * hidden)?;
    if image_embeddings.len() % hidden != 0 {
        return Err(format!("{} values are not rows of {hidden}", image_embeddings.len()));
    }
    let (slots, rows) = (token_ids.iter().filter(|&&t| t == image_token_id).count(), image_embeddings.len() / hidden);
    if slots != rows {
        return Err(format!("the prompt has {slots} image tokens, the encoder returned {rows} rows"));
    }
    let places = token_ids.iter().enumerate().filter(|(_, &t)| t == image_token_id).map(|(i, _)| i);
    for (place, row) in places.zip(image_embeddings.chunks_exact(hidden)) {
        text_embeddings[place * hidden..][..hidden].copy_from_slice(row);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The small encoder of these tests: width 32 in 2 heads of 16, 2 layers, patches of 4 merged
    /// 2 by 2, an adapter into 24.
    fn tiny() -> VisionEncoderConfig {
        VisionEncoderConfig {
            hidden_size: 32,
            intermediate_size: 48,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            patch_size: 4,
            max_image_size: 32,
            text_hidden_size: 24,
            ..VisionEncoderConfig::nemochonk_nano()
        }
    }

    const WEIGHT_SEED: u64 = 260;

    /// 16 wide and 8 high, 8 by 8, 24 wide and 16 high: 2 + 1 + 6 image tokens from 8 + 4 + 24 patches.
    fn fixture_images() -> Vec<VisionImageInput> {
        vec![VisionImageInput::synthetic(8, 16, 3, 1), VisionImageInput::synthetic(8, 8, 3, 2), VisionImageInput::synthetic(16, 24, 3, 3)]
    }

    fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (f64::from(*x) - y).abs()).fold(0.0, f64::max)
    }

    /// The published steps once more in FP64, each written the long way and by another route than
    /// above: the convolution over a `[hidden, H_p, W_p]` volume, RoPE from a table of complex
    /// numbers, attention over the whole sequence with a mask of minus infinity, and the merger
    /// through a general `unfold`.
    mod oracle {
        use super::super::{VisionEncoderConfig, VisionEncoderWeights, VisionImageInput};

        fn linear(x: &[Vec<f64>], w: &[f32], outputs: usize) -> Vec<Vec<f64>> {
            let inputs = w.len() / outputs;
            x.iter().map(|row| (0..outputs).map(|o| (0..inputs).map(|i| row[i] * f64::from(w[o * inputs + i])).sum()).collect()).collect()
        }

        fn rmsnorm(x: &[Vec<f64>], w: &[f32], eps: f64) -> Vec<Vec<f64>> {
            x.iter()
                .map(|row| {
                    let mean = row.iter().map(|v| v * v).sum::<f64>() / row.len() as f64;
                    row.iter().zip(w).map(|(v, w)| v / (mean + eps).sqrt() * f64::from(*w)).collect()
                })
                .collect()
        }

        /// `precompute_freqs_cis_2d`: for every (row, column) the angles of a head's pairs.
        fn angle_table(head_dim: usize, side: usize, theta: f64) -> Vec<Vec<Vec<f64>>> {
            let freqs: Vec<f64> = (0..head_dim).step_by(2).map(|i| 1.0 / theta.powf(i as f64 / head_dim as f64)).collect();
            let by_row: Vec<f64> = freqs.iter().copied().step_by(2).collect();
            let by_col: Vec<f64> = freqs.iter().copied().skip(1).step_by(2).collect();
            (0..side).map(|r| (0..side).map(|c| by_row.iter().map(|f| r as f64 * f).chain(by_col.iter().map(|f| c as f64 * f)).collect()).collect()).collect()
        }

        fn rotate(x: &mut [Vec<f64>], angles: &[&Vec<f64>], head_dim: usize) {
            for (token, angles) in x.iter_mut().zip(angles) {
                for head in token.chunks_exact_mut(head_dim) {
                    for (j, angle) in angles.iter().enumerate() {
                        let (re, im) = (head[2 * j], head[2 * j + 1]);
                        let (turn_re, turn_im) = (angle.cos(), angle.sin());
                        head[2 * j] = re * turn_re - im * turn_im;
                        head[2 * j + 1] = re * turn_im + im * turn_re;
                    }
                }
            }
        }

        /// `unfold` of a `[channels, height, width]` volume with a square kernel and the same stride:
        /// `[channels * kernel * kernel, blocks]`, as the PyTorch documentation defines it.
        fn unfold(volume: &[Vec<Vec<f64>>], kernel: usize) -> Vec<Vec<f64>> {
            let (height, width) = (volume[0].len(), volume[0][0].len());
            let (out_h, out_w) = (height / kernel, width / kernel);
            let mut columns = vec![vec![0.0; out_h * out_w]; volume.len() * kernel * kernel];
            for (c, plane) in volume.iter().enumerate() {
                for kh in 0..kernel {
                    for kw in 0..kernel {
                        for (block, value) in columns[(c * kernel + kh) * kernel + kw].iter_mut().enumerate() {
                            let (top, left) = (block / out_w * kernel, block % out_w * kernel);
                            *value = plane[top + kh][left + kw];
                        }
                    }
                }
            }
            columns
        }

        pub fn erf_gelu(u: f64) -> f64 {
            // Abramowitz and Stegun 7.1.26 would be too coarse: integrate the density instead.
            let (steps, upper) = (20_000, u / 2.0f64.sqrt());
            let h = upper / steps as f64;
            let f = |t: f64| (-t * t).exp();
            let simpson = (0..steps).map(|i| f(i as f64 * h) + 4.0 * f((i as f64 + 0.5) * h) + f((i + 1) as f64 * h)).sum::<f64>() * h / 6.0;
            0.5 * u * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * simpson)
        }

        pub fn encode(cfg: &VisionEncoderConfig, w: &VisionEncoderWeights, images: &[VisionImageInput]) -> Vec<f64> {
            let (d, p, heads, hd) = (cfg.hidden_size, cfg.patch_size, cfg.num_attention_heads, cfg.head_dim());
            let table = angle_table(hd, cfg.max_image_size / p, cfg.rope_theta);
            let mut x: Vec<Vec<f64>> = Vec::new();
            let mut angles = Vec::new();
            let mut owner = Vec::new();
            let mut grids = Vec::new();
            for (n, image) in images.iter().enumerate() {
                let (rows, cols) = (image.height / p, image.width / p);
                let pixel = |c: usize, y: usize, x: usize| f64::from(image.chw[(c * image.height + y) * image.width + x]);
                // Conv2d gives [hidden, rows, cols]; flatten(1).permute(1, 0) turns it into tokens.
                let mut volume = vec![vec![vec![0.0; cols]; rows]; d];
                for (o, plane) in volume.iter_mut().enumerate() {
                    for (r, line) in plane.iter_mut().enumerate() {
                        for (c, value) in line.iter_mut().enumerate() {
                            for ch in 0..cfg.num_channels {
                                for ky in 0..p {
                                    for kx in 0..p {
                                        let weight = w.patch_conv[((o * cfg.num_channels + ch) * p + ky) * p + kx];
                                        *value += f64::from(weight) * pixel(ch, r * p + ky, c * p + kx);
                                    }
                                }
                            }
                        }
                    }
                }
                for token in 0..rows * cols {
                    x.push((0..d).map(|o| volume[o][token / cols][token % cols]).collect());
                    angles.push(&table[token / cols][token % cols]);
                    owner.push(n);
                }
                grids.push((rows, cols));
            }
            let total = x.len();
            let mut x = rmsnorm(&x, &w.ln_pre, cfg.norm_eps);
            for layer in &w.layers {
                let normed = rmsnorm(&x, &layer.attention_norm, cfg.norm_eps);
                let (mut q, mut k, v) = (linear(&normed, &layer.wq, d), linear(&normed, &layer.wk, d), linear(&normed, &layer.wv, d));
                rotate(&mut q, &angles, hd);
                rotate(&mut k, &angles, hd);
                let mut mixed = vec![vec![0.0; d]; total];
                for head in 0..heads {
                    let span = head * hd..(head + 1) * hd;
                    for i in 0..total {
                        let scores: Vec<f64> = (0..total)
                            .map(|j| {
                                let mask = if owner[i] == owner[j] { 0.0 } else { f64::NEG_INFINITY };
                                span.clone().map(|e| q[i][e] * k[j][e]).sum::<f64>() * (hd as f64).powf(-0.5) + mask
                            })
                            .collect();
                        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let sum: f64 = scores.iter().map(|s| (s - max).exp()).sum();
                        for (j, s) in scores.iter().enumerate() {
                            for e in span.clone() {
                                mixed[i][e] += (s - max).exp() / sum * v[j][e];
                            }
                        }
                    }
                }
                for (row, branch) in x.iter_mut().zip(linear(&mixed, &layer.wo, d)) {
                    row.iter_mut().zip(branch).for_each(|(a, b)| *a += b);
                }
                let normed = rmsnorm(&x, &layer.ffn_norm, cfg.norm_eps);
                let (gate, up) = (linear(&normed, &layer.w1, cfg.intermediate_size), linear(&normed, &layer.w3, cfg.intermediate_size));
                let gated: Vec<Vec<f64>> = gate.iter().zip(&up).map(|(g, u)| g.iter().zip(u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect()).collect();
                for (row, branch) in x.iter_mut().zip(linear(&gated, &layer.w2, d)) {
                    row.iter_mut().zip(branch).for_each(|(a, b)| *a += b);
                }
            }
            let x = rmsnorm(&x, &w.pre_mm_projector_norm, cfg.norm_eps);

            let s = cfg.spatial_merge_size;
            let mut cells: Vec<Vec<f64>> = Vec::new();
            let mut first = 0;
            for (rows, cols) in grids {
                // view(h, w, d).permute(2, 0, 1): a [hidden, rows, cols] volume again.
                let volume: Vec<Vec<Vec<f64>>> =
                    (0..d).map(|c| (0..rows).map(|r| (0..cols).map(|col| x[first + r * cols + col][c]).collect()).collect()).collect();
                let columns = unfold(&volume, s);
                // view(-1, blocks).t(): one row per block.
                cells.extend((0..columns[0].len()).map(|block| columns.iter().map(|column| column[block]).collect::<Vec<f64>>()));
                first += rows * cols;
            }
            let merged = linear(&cells, &w.merging_layer, d);
            let gelu = |u: f64| {
                if cfg.projector_gelu_tanh_approximate {
                    0.5 * u * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (u + 0.044715 * u.powi(3))).tanh())
                } else {
                    erf_gelu(u)
                }
            };
            let hidden: Vec<Vec<f64>> =
                linear(&merged, &w.adapter_w_in, cfg.text_hidden_size).iter().map(|row| row.iter().map(|&u| gelu(u)).collect()).collect();
            linear(&hidden, &w.adapter_w_out, cfg.text_hidden_size).concat()
        }
    }

    #[test]
    fn nemochonk_nano_is_the_checkpoint() {
        let cfg = VisionEncoderConfig::nemochonk_nano();
        cfg.validate().unwrap();
        assert_eq!(cfg.head_dim(), 128);
        let inventory = cfg.tensor_inventory();
        assert_eq!(inventory.len(), 276);
        assert_eq!(cfg.parameter_count(), 1_669_615_616);
        // Two bytes a value in BF16.
        assert_eq!(cfg.parameter_count() * 2, 3_339_231_232);
        let shape = |name: &str| inventory.iter().find(|(n, _)| n == name).map(|(_, s)| s.clone()).unwrap();
        assert_eq!(shape("vision_encoder.patch_conv.weight"), [2048, 3, 14, 14]);
        assert_eq!(shape("vision_encoder.transformer.layers.29.feed_forward.w2.weight"), [2048, 6144]);
        assert_eq!(shape("vision_encoder.transformer.layers.0.attention.wq.weight"), [2048, 2048]);
        assert_eq!(shape("patch_merger.merging_layer.weight"), [2048, 8192]);
        assert_eq!(shape("vision_language_adapter.w_in.weight"), [3072, 2048]);
        assert_eq!(shape("vision_language_adapter.w_out.weight"), [3072, 3072]);
        assert_eq!(inventory.iter().filter(|(n, _)| n.starts_with("vision_encoder.transformer.layers.")).count(), 270);
        // A picture of full size: 110 by 110 patches, 55 by 55 image tokens.
        let full = VisionImageInput { height: 1540, width: 1540, chw: vec![0.0; 3 * 1540 * 1540] };
        assert_eq!(patch_grid(&cfg, &full).unwrap(), (110, 110));
    }

    #[test]
    fn a_config_that_cannot_be_is_refused() {
        let cfg = tiny();
        cfg.validate().unwrap();
        for bad in [
            VisionEncoderConfig { hidden_size: 0, ..cfg },
            VisionEncoderConfig { num_attention_heads: 3, ..cfg },
            // A head of 1 value has no pair to rotate.
            VisionEncoderConfig { num_attention_heads: 32, ..cfg },
            VisionEncoderConfig { max_image_size: 7, ..cfg },
            VisionEncoderConfig { rope_theta: 0.0, ..cfg },
            VisionEncoderConfig { norm_eps: f64::NAN, ..cfg },
            VisionEncoderConfig { image_break_token_id: 10, ..cfg },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn synthetic_weights_are_the_same_every_time() {
        let cfg = tiny();
        let w = VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED);
        w.validate(&cfg).unwrap();
        assert_eq!(w, VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED));
        assert_ne!(w, VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED + 1));
        assert_eq!(w.tensors().iter().map(|t| t.len() as u64).sum::<u64>(), cfg.parameter_count());
        assert!(w.ln_pre.iter().all(|v| (0.75..1.25).contains(v)));
        let bound = (3.0f64 / 32.0).sqrt() as f32;
        assert!(w.layers[1].wq.iter().all(|v| v.abs() <= bound) && w.layers[1].wq.iter().any(|v| v.abs() > 0.9 * bound));
        // The start of the stream and its two ends in the weights, as Python finds them.
        assert_eq!(SplitMix64(WEIGHT_SEED).next(), 0xbebd_1e51_f35a_ee1b);
        assert_eq!((w.patch_conv[0].to_bits(), w.adapter_w_out[24 * 24 - 1].to_bits()), (0x3dfa_f478, 0xbe1f_9762));

        let mut short = w.clone();
        short.layers.pop();
        assert!(short.validate(&cfg).is_err());
        let mut wrong = w.clone();
        wrong.merging_layer.pop();
        assert!(wrong.validate(&cfg).unwrap_err().contains("patch_merger.merging_layer.weight"));
    }

    #[test]
    fn rope_2d_agrees_with_fp64() {
        let (heads, hd, theta) = (2, 16, 10000.0f64);
        let positions = [(0, 0), (0, 1), (3, 0), (5, 7), (109, 109)];
        let start: Vec<f32> = SplitMix64(7).tensor(positions.len() * heads * hd, 0.0, 1.0);
        let mut x = start.clone();
        apply_rope_2d(&mut x, &positions, heads, hd, theta as f32).unwrap();

        // One value at a time, from the definition.
        let mut want = Vec::new();
        for (t, &(row, col)) in positions.iter().enumerate() {
            for e in 0..heads * hd {
                let (j, odd) = ((e % hd) / 2, e % 2 == 1);
                let angle = if j < hd / 4 {
                    row as f64 * theta.powf(-((4 * j) as f64) / hd as f64)
                } else {
                    col as f64 * theta.powf(-((4 * (j - hd / 4) + 2) as f64) / hd as f64)
                };
                let (a, b) = (f64::from(start[t * heads * hd + e - usize::from(odd)]), f64::from(start[t * heads * hd + e - usize::from(odd) + 1]));
                want.push(if odd { a * angle.sin() + b * angle.cos() } else { a * angle.cos() - b * angle.sin() });
            }
        }
        // An angle of 109 in FP32 is off by up to 4e-6.
        assert!(max_abs_diff(&x[..4 * heads * hd], &want[..4 * heads * hd]) <= 2e-6);
        assert!(max_abs_diff(&x, &want) <= 2e-5);

        // A rotation keeps the length of every pair, and (0, 0) keeps the values.
        assert_eq!(x[..heads * hd], start[..heads * hd]);
        for (after, before) in x.chunks_exact(2).zip(start.chunks_exact(2)) {
            let (a, b) = (after[0].hypot(after[1]), before[0].hypot(before[1]));
            assert!((a - b).abs() <= 1e-6, "{a} is not {b}");
        }
    }

    /// The first half of a head's pairs turns with the row alone, the second with the column alone.
    #[test]
    fn rope_2d_keeps_rows_and_columns_apart() {
        let (heads, hd) = (2, 16);
        let start: Vec<f32> = SplitMix64(8).tensor(heads * hd, 0.0, 1.0);
        let at = |row: usize, col: usize| {
            let mut x = start.clone();
            apply_rope_2d(&mut x, &[(row, col)], heads, hd, 10000.0).unwrap();
            x
        };
        let (base, other_col, other_row) = (at(3, 5), at(3, 9), at(4, 5));
        for head in 0..heads {
            let (row_half, col_half) = (head * hd..head * hd + hd / 2, head * hd + hd / 2..(head + 1) * hd);
            assert_eq!(base[row_half.clone()], other_col[row_half.clone()]);
            assert_eq!(base[col_half.clone()], other_row[col_half.clone()]);
            assert!(base[col_half.clone()].iter().zip(&other_col[col_half]).all(|(a, b)| a != b));
            assert!(base[row_half.clone()].iter().zip(&other_row[row_half]).all(|(a, b)| a != b));
        }
        // The first pair of each half has the highest frequency of its axis: 1 and theta^(-2/16).
        assert_eq!(rope_2d_angle(0, 3, 5, hd, 10000.0), 3.0);
        assert_eq!(rope_2d_angle(4, 3, 5, hd, 10000.0), 5.0 * (1.0 / 10000.0f32.powf(2.0 / 16.0)));
        assert_eq!(rope_2d_angle(1, 3, 5, hd, 10000.0), 3.0 * (1.0 / 10000.0f32.powf(4.0 / 16.0)));
        // What the scores see is the difference of positions: the same shift of both leaves q . k.
        let dot_at = |a: (usize, usize), b: (usize, usize)| dot(&at(a.0, a.1), &at(b.0, b.1));
        assert!((dot_at((1, 2), (4, 6)) - dot_at((11, 22), (14, 26))).abs() <= 1e-4);
        assert!(apply_rope_2d(&mut [0.0; 6], &[(0, 0)], 2, 3, 10000.0).is_err());
        assert!(apply_rope_2d(&mut [0.0; 7], &[(0, 0)], 2, 4, 10000.0).is_err());
    }

    /// Two pictures in one batch: the first one's rows do not change by a bit when the second is
    /// another picture, or absent.
    #[test]
    fn a_picture_does_not_see_its_neighbour() {
        let cfg = tiny();
        let w = VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED);
        let (a, b) = (VisionImageInput::synthetic(8, 16, 3, 1), VisionImageInput::synthetic(8, 8, 3, 2));
        let other = VisionImageInput::synthetic(8, 8, 3, 99);
        let t = cfg.text_hidden_size;

        let alone = encode_images(&cfg, &w, std::slice::from_ref(&a)).unwrap();
        let with_b = encode_images(&cfg, &w, &[a.clone(), b.clone()]).unwrap();
        let with_other = encode_images(&cfg, &w, &[a.clone(), other.clone()]).unwrap();
        assert_eq!((alone.len(), with_b.len()), (2 * t, 3 * t));
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&with_b[..2 * t]), bits(&with_other[..2 * t]));
        assert_eq!(bits(&with_b[..2 * t]), bits(&alone));
        // The second picture's row is its own, wherever it stands in the batch.
        assert_ne!(bits(&with_b[2 * t..]), bits(&with_other[2 * t..]));
        assert_eq!(bits(&with_b[2 * t..]), bits(&encode_images(&cfg, &w, std::slice::from_ref(&b)).unwrap()));
        let swapped = encode_images(&cfg, &w, &[b, a]).unwrap();
        assert_eq!(bits(&swapped[..t]), bits(&with_b[2 * t..]));
        assert_eq!(bits(&swapped[t..]), bits(&alone));

        // The attention step alone, on rows that are not zero anywhere.
        let x: Vec<f32> = SplitMix64(5).tensor(12 * 32, 0.0, 1.0);
        let mut changed = x.clone();
        changed[8 * 32..].iter_mut().for_each(|v| *v = -*v + 0.5);
        let grids = [(2, 4), (2, 2)];
        let (one, two) = (multi_image_attention(&cfg, &w.layers[0], &x, &grids).unwrap(), multi_image_attention(&cfg, &w.layers[0], &changed, &grids).unwrap());
        assert_eq!(bits(&one[..8 * 32]), bits(&two[..8 * 32]));
        assert_ne!(bits(&one[8 * 32..]), bits(&two[8 * 32..]));
        // As one picture of 12 patches the same rows do see each other.
        let joined = multi_image_attention(&cfg, &w.layers[0], &x, &[(2, 6)]).unwrap();
        assert_ne!(bits(&one[..8 * 32]), bits(&joined[..8 * 32]));
        assert!(multi_image_attention(&cfg, &w.layers[0], &x, &[(2, 4)]).is_err());
    }

    /// A grid of 4 rows and 6 columns with 3 channels, value = 100 * patch + channel: where each
    /// value lands in a merged row.
    #[test]
    fn the_merger_gathers_channels_first() {
        let (hidden, rows, cols, merge) = (3, 4, 6, 2);
        let x: Vec<f32> = (0..rows * cols).flat_map(|p| (0..hidden).map(move |c| (100 * p + c) as f32)).collect();
        let cells = patch_unfold_2d(&x, hidden, (rows, cols), merge).unwrap();
        assert_eq!(cells.len(), 6 * 12);
        // The first cell holds patches 0, 1, 6 and 7: channel 0 of the four, then channel 1, then 2.
        assert_eq!(cells[..12], [0.0, 100.0, 600.0, 700.0, 1.0, 101.0, 601.0, 701.0, 2.0, 102.0, 602.0, 702.0]);
        // The second cell is the next one to the right: patches 2, 3, 8 and 9.
        assert_eq!(cells[12..16], [200.0, 300.0, 800.0, 900.0]);
        // The fourth cell starts the second row of cells: patches 12, 13, 18 and 19.
        assert_eq!(cells[36..40], [1200.0, 1300.0, 1800.0, 1900.0]);
        // The last cell: patches 16, 17, 22 and 23, channel 2 at the end.
        assert_eq!(cells[5 * 12 + 8..], [1602.0, 1702.0, 2202.0, 2302.0]);
        for (cell, row) in cells.chunks_exact(12).enumerate() {
            for (at, &value) in row.iter().enumerate() {
                let (c, dr, dc) = (at / 4, at % 4 / 2, at % 2);
                let patch = (cell / 3 * 2 + dr) * cols + cell % 3 * 2 + dc;
                assert_eq!(value, (100 * patch + c) as f32, "cell {cell}, value {at}");
            }
        }

        // A merging layer that picks one input shows the same through the whole merger.
        let mut weight = vec![0.0f32; hidden * hidden * merge * merge];
        weight[5] = 1.0; // output 0 takes channel 1, row 0, column 1 of the cell
        weight[12 + 2] = 1.0; // output 1 takes channel 0, row 1, column 0
        weight[24 + 11] = 1.0; // output 2 takes channel 2, row 1, column 1
        let merged = patch_merge_2d(&x, hidden, (rows, cols), merge, &weight).unwrap();
        assert_eq!(merged[..3], [101.0, 600.0, 702.0]);
        assert_eq!(merged[15..], [1701.0, 2200.0, 2302.0]);

        assert!(patch_unfold_2d(&x, hidden, (3, 8), merge).is_err());
        assert!(patch_unfold_2d(&x[1..], hidden, (rows, cols), merge).is_err());
        assert!(patch_merge_2d(&x, hidden, (rows, cols), merge, &weight[1..]).is_err());
        // With nothing to merge the rows pass as they are.
        assert_eq!(patch_unfold_2d(&x, hidden, (rows, cols), 1).unwrap(), x);
    }

    #[test]
    fn packed_merger_matches_separate_unequal_pictures_in_both_orders() {
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let hidden = 7;
        for merge in [1, 2, 3] {
            let weight = SplitMix64(77).tensor(hidden * hidden * merge * merge, 0.0, 0.5);
            let a = (2 * merge, 4 * merge);
            let b = (3 * merge, 3 * merge);
            for grids in [[a, b], [b, a]] {
                let mut patches = Vec::new();
                let mut expected = Vec::new();
                for (i, grid) in grids.iter().copied().enumerate() {
                    let picture = SplitMix64(88 + i as u64).tensor(grid.0 * grid.1 * hidden, 0.0, 1.0);
                    expected.extend(patch_merge_2d(&picture, hidden, grid, merge, &weight).unwrap());
                    patches.extend(picture);
                }
                let actual = merge_packed(&patches, hidden, &grids, merge, &weight);
                assert_eq!(bits(&actual), bits(&expected));
            }
        }
    }

    #[test]
    fn the_patch_convolution_reads_patch_by_patch() {
        let cfg = VisionEncoderConfig { hidden_size: 2, num_attention_heads: 1, intermediate_size: 2, text_hidden_size: 2, ..tiny() };
        // 8 rows of 16 pixels, value = 1000 * channel + 16 * row + column.
        let chw: Vec<f32> = (0..3).flat_map(|c| (0..8 * 16).map(move |i| (1000 * c + i) as f32)).collect();
        let image = VisionImageInput { height: 8, width: 16, chw };
        // Output 0 reads channel 1, row 2, column 3 of a patch; output 1 sums channel 2.
        let mut weight = vec![0.0f32; 2 * 3 * 4 * 4];
        weight[16 + 2 * 4 + 3] = 1.0;
        weight[48 + 2 * 16..].fill(1.0);
        let out = patch_embed_conv2d(&cfg, &weight, &image).unwrap();
        assert_eq!(out.len(), 2 * 4 * 2);
        for (patch, row) in out.chunks_exact(2).enumerate() {
            let (pr, pc) = (patch / 4, patch % 4);
            assert_eq!(row[0], (1000 + 16 * (pr * 4 + 2) + pc * 4 + 3) as f32, "patch {patch}");
            let sum: usize = (0..4).flat_map(|y| (0..4).map(move |x| (y, x))).map(|(y, x)| 2000 + 16 * (pr * 4 + y) + pc * 4 + x).sum();
            assert_eq!(row[1], sum as f32, "patch {patch}");
        }
        assert_eq!(patch_positions(&[(2, 4), (1, 2)]), [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (0, 0), (0, 1)]);

        for (height, width) in [(8, 12), (4, 8), (0, 8), (40, 8)] {
            let image = VisionImageInput { height, width, chw: vec![0.0; 3 * height * width] };
            assert!(patch_grid(&cfg, &image).is_err(), "{width} by {height}");
        }
        assert!(patch_grid(&cfg, &VisionImageInput { height: 8, width: 8, chw: vec![0.0; 5] }).is_err());
    }

    #[test]
    fn the_small_steps_by_hand() {
        // mean(x^2) = (9 + 16) / 2 = 12.5; x / sqrt(12.5) * weight.
        let normed = rmsnorm(&[3.0, 4.0, 0.0, 0.0], &[1.0, 2.0], 0.0).unwrap();
        assert!(normed[2].is_nan(), "zero over zero without an epsilon");
        assert!(max_abs_diff(&normed[..2], &[3.0 / 12.5f64.sqrt(), 8.0 / 12.5f64.sqrt()]) <= 1e-6);
        assert_eq!(rmsnorm(&[0.0, 0.0], &[1.0, 2.0], 1e-5).unwrap(), [0.0, 0.0]);
        // Where the values are small the epsilon decides: 1e-3 / sqrt(5e-7 + 1e-5).
        let small = rmsnorm(&[1e-3, 0.0], &[1.0, 1.0], 1e-5).unwrap();
        assert!(max_abs_diff(&small, &[1e-3 / (5e-7f64 + 1e-5).sqrt(), 0.0]) <= 1e-6 && (small[0] - 0.3086).abs() < 1e-4);
        assert!(rmsnorm(&[1.0; 3], &[1.0; 2], 1e-5).is_err());

        // One input, one hidden value: silu(2 * 1) * (3 * 1) * 0.5.
        let cfg = VisionEncoderConfig { hidden_size: 2, intermediate_size: 1, num_attention_heads: 1, ..tiny() };
        let layer =
            VisionLayerWeights { w1: vec![2.0, 0.0], w3: vec![0.0, 3.0], w2: vec![0.5, -1.0], ..VisionEncoderWeights::synthetic(&cfg, 1).layers.remove(0) };
        let out = swiglu_ffn(&cfg, &layer, &[1.0, 1.0]).unwrap();
        let silu = 2.0 / (1.0 + (-2.0f64).exp());
        assert!(max_abs_diff(&out, &[silu * 3.0 * 0.5, -silu * 3.0]) <= 1e-6);
        assert!(swiglu_ffn(&cfg, &layer, &[1.0; 3]).is_err());

        // The two GELUs at known points; erf(1 / sqrt 2) = 0.682689492137086.
        assert!((f64::from(gelu_erf(1.0)) - 0.5 * 1.682_689_492_137_086).abs() <= 1e-7);
        assert!((f64::from(gelu_tanh(1.0)) - 0.841_191_990_608_3).abs() <= 1e-7);
        assert_eq!((gelu_erf(0.0), gelu_tanh(0.0)), (0.0, 0.0));
        for (x, want) in [
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (2.999, 0.999_977_769_831_400_2),
            (3.0, 0.999_977_909_503_001_4),
            (3.5, 0.999_999_256_901_627_6),
            (7.0, 1.0),
        ] {
            assert!((erf(x) - want).abs() <= 1e-13 && (erf(-x) + want).abs() <= 1e-13, "erf({x}) = {}", erf(x));
        }
        // The two differ by a little everywhere, and by no more than 4.8e-4.
        let gap = (-800..=800).map(|i| i as f32 / 100.0).map(|u| (gelu_erf(u) - gelu_tanh(u)).abs()).fold(0.0, f32::max);
        assert!((4.6e-4..4.8e-4).contains(&gap), "{gap}");
        for u in [-3.0, -0.7, 0.3, 2.2] {
            assert!((f64::from(gelu_erf(u as f32)) - oracle::erf_gelu(u)).abs() <= 1e-7, "{u}");
        }

        // The adapter: w_in, GELU, w_out.
        let out = vision_language_adapter(&[1.0, 2.0], &[1.0, 0.0, 0.0, -1.0], &[1.0, 1.0, 2.0, 0.0], 2, 2, true).unwrap();
        let (g1, g2) = (f64::from(gelu_tanh(1.0)), f64::from(gelu_tanh(-2.0)));
        assert!(max_abs_diff(&out, &[g1 + g2, 2.0 * g1]) <= 1e-7);
        let exact = vision_language_adapter(&[1.0, 2.0], &[1.0, 0.0, 0.0, -1.0], &[1.0, 1.0, 2.0, 0.0], 2, 2, false).unwrap();
        assert!(exact != out && max_abs_diff(&exact, &[f64::from(gelu_erf(1.0)) + f64::from(gelu_erf(-2.0)), 2.0 * f64::from(gelu_erf(1.0))]) <= 1e-7);
        assert!(vision_language_adapter(&[1.0; 3], &[1.0; 4], &[1.0; 4], 2, 2, true).is_err());
        assert!(vision_language_adapter(&[1.0; 2], &[1.0; 3], &[1.0; 4], 2, 2, true).is_err());
    }

    /// The whole encoder against the FP64 oracle, with either GELU.
    #[test]
    fn the_encoder_agrees_with_fp64() {
        for tanh in [true, false] {
            let cfg = VisionEncoderConfig { projector_gelu_tanh_approximate: tanh, ..tiny() };
            let w = VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED);
            let images = fixture_images();
            let got = encode_images(&cfg, &w, &images).unwrap();
            let want = oracle::encode(&cfg, &w, &images);
            assert_eq!(got.len(), 9 * cfg.text_hidden_size);
            let err = max_abs_diff(&got, &want);
            assert!(err <= 1e-5, "max abs error {err}");
            // The values are of order one: the bound means something.
            let mean_abs = want.iter().map(|v| v.abs()).sum::<f64>() / want.len() as f64;
            assert!((0.05..5.0).contains(&mean_abs), "{mean_abs}");
        }
        // The two GELUs give two different encoders.
        let (a, b) = (tiny(), VisionEncoderConfig { projector_gelu_tanh_approximate: false, ..tiny() });
        let w = VisionEncoderWeights::synthetic(&a, WEIGHT_SEED);
        let (ya, yb) = (encode_images(&a, &w, &fixture_images()).unwrap(), encode_images(&b, &w, &fixture_images()).unwrap());
        let gap = ya.iter().zip(&yb).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        assert!(gap > 1e-5 && gap < 5e-3, "{gap}");
    }

    #[test]
    fn the_encoder_refuses_what_does_not_fit() {
        let cfg = tiny();
        let w = VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED);
        assert_eq!(encode_images(&cfg, &w, &[]).unwrap(), Vec::<f32>::new());
        assert!(encode_images(&cfg, &w, &[VisionImageInput::synthetic(8, 12, 3, 1)]).is_err());
        assert!(encode_images(&cfg, &w, &[VisionImageInput::synthetic(40, 8, 3, 1)]).is_err());
        assert!(encode_images(&cfg, &w, &[VisionImageInput::synthetic(8, 8, 1, 1)]).is_err());
        let other = VisionEncoderConfig { num_hidden_layers: 3, ..cfg };
        assert!(encode_images(&other, &w, &fixture_images()).is_err());
        // A shape that cannot be is an error in every step that takes one, not a division by zero.
        let (no_heads, no_patch) = (VisionEncoderConfig { num_attention_heads: 0, ..cfg }, VisionEncoderConfig { patch_size: 0, ..cfg });
        assert!(multi_image_attention(&no_heads, &w.layers[0], &[0.0; 64], &[(1, 2)]).is_err());
        assert!(swiglu_ffn(&no_heads, &w.layers[0], &[0.0; 64]).is_err());
        assert!(patch_grid(&no_patch, &fixture_images()[0]).is_err());
        assert!(patch_embed_conv2d(&no_patch, &w.patch_conv, &fixture_images()[0]).is_err());
    }

    /// Every stage is shown once, in the order of the pass, and each is what the step of its name
    /// makes of the stage before it.
    #[test]
    fn a_traced_pass_shows_every_stage() {
        let cfg = tiny();
        let w = VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED);
        let images = fixture_images();
        let grids = [(2, 4), (2, 2), (4, 6)];
        let (d, eps) = (cfg.hidden_size, cfg.norm_eps as f32);
        let mut seen: Vec<(VisionStage, Vec<f32>)> = Vec::new();
        let out = encode_images_traced(&cfg, &w, &images, &mut |stage, rows| seen.push((stage, rows.to_vec()))).unwrap();
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&out), bits(&encode_images(&cfg, &w, &images).unwrap()));

        use VisionStage::*;
        assert_eq!(seen.iter().map(|(stage, _)| *stage).collect::<Vec<_>>(), [PatchEmbedding, PreNorm, Layer(1), Layer(2), ProjectorNorm, Merged, Adapter]);
        let rows = |stage: VisionStage| seen.iter().find(|(s, _)| *s == stage).map(|(_, rows)| rows.as_slice()).unwrap();
        assert_eq!([PatchEmbedding, PreNorm, Layer(1), Layer(2), ProjectorNorm].map(|s| rows(s).len()), [36 * d; 5]);
        assert_eq!((rows(Merged).len(), rows(Adapter).len()), (9 * d, 9 * cfg.text_hidden_size));

        let conv: Vec<f32> = images.iter().flat_map(|image| patch_embed_conv2d(&cfg, &w.patch_conv, image).unwrap()).collect();
        assert_eq!(bits(rows(PatchEmbedding)), bits(&conv));
        assert_eq!(bits(rows(PreNorm)), bits(&rmsnorm(&conv, &w.ln_pre, eps).unwrap()));
        for (n, layer) in w.layers.iter().enumerate() {
            let mut x = rows(if n == 0 { PreNorm } else { Layer(n) }).to_vec();
            let attention = multi_image_attention(&cfg, layer, &rmsnorm(&x, &layer.attention_norm, eps).unwrap(), &grids).unwrap();
            add_into(&mut x, &attention);
            let ffn = swiglu_ffn(&cfg, layer, &rmsnorm(&x, &layer.ffn_norm, eps).unwrap()).unwrap();
            add_into(&mut x, &ffn);
            assert_eq!(bits(rows(Layer(n + 1))), bits(&x), "block {}", n + 1);
            assert_ne!(bits(rows(Layer(n + 1))), bits(rows(if n == 0 { PreNorm } else { Layer(n) })));
        }
        assert_eq!(bits(rows(ProjectorNorm)), bits(&rmsnorm(rows(Layer(2)), &w.pre_mm_projector_norm, eps).unwrap()));
        let mut merged = Vec::new();
        let mut first = 0;
        for (rows_p, cols_p) in grids {
            merged.extend(patch_merge_2d(&rows(ProjectorNorm)[first * d..][..rows_p * cols_p * d], d, (rows_p, cols_p), 2, &w.merging_layer).unwrap());
            first += rows_p * cols_p;
        }
        assert_eq!(bits(rows(Merged)), bits(&merged));
        assert_eq!(
            bits(rows(Adapter)),
            bits(&vision_language_adapter(rows(Merged), &w.adapter_w_in, &w.adapter_w_out, d, cfg.text_hidden_size, true).unwrap())
        );
        assert_eq!(bits(rows(Adapter)), bits(&out));

        // Nothing is shown of a pass that cannot start.
        let mut count = 0;
        assert!(encode_images_traced(&cfg, &w, &[VisionImageInput::synthetic(8, 12, 3, 1)], &mut |_, _| count += 1).is_err());
        assert_eq!(count, 0);
    }

    /// Image rows go to `[IMG]` and nowhere else.
    #[test]
    fn injection_touches_image_tokens_only() {
        let cfg = tiny();
        let w = VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED);
        let images = fixture_images();
        let encoded = encode_images(&cfg, &w, &images).unwrap();
        let hidden = cfg.text_hidden_size;
        let (img, brk, end) = (cfg.image_token_id, cfg.image_break_token_id, cfg.image_end_token_id);
        // BOS, text, then the three pictures (2 by 1, 1 by 1 and 3 by 2 tokens) with text between.
        let prompt = [1, 3, 500, img, img, end, 501, img, end, img, img, img, brk, img, img, img, end, 502, 4];
        assert_eq!(prompt.iter().filter(|&&t| t == img).count() * hidden, encoded.len());
        let table: Vec<f32> = (0..prompt.len() * hidden).map(|i| -1000.0 - i as f32).collect();
        let mut rows = table.clone();
        inject_image_embeddings(&prompt, &mut rows, hidden, img, &encoded).unwrap();

        let mut next = 0;
        for (place, &token) in prompt.iter().enumerate() {
            let (got, was) = (&rows[place * hidden..][..hidden], &table[place * hidden..][..hidden]);
            if token == img {
                assert_eq!(got, &encoded[next * hidden..][..hidden], "token {place}");
                next += 1;
            } else {
                assert!(got.iter().zip(was).all(|(a, b)| a.to_bits() == b.to_bits()), "token {place}");
            }
        }
        assert_eq!(next, 9);

        // One row too few, one too many, a ragged row: refused, and nothing written.
        let mut untouched = table.clone();
        assert!(inject_image_embeddings(&prompt, &mut untouched, hidden, img, &encoded[hidden..]).is_err());
        assert!(inject_image_embeddings(&prompt[..prompt.len() - 4], &mut untouched[..(prompt.len() - 4) * hidden], hidden, img, &encoded).is_err());
        assert!(inject_image_embeddings(&prompt, &mut untouched, hidden, img, &encoded[1..]).is_err());
        assert!(inject_image_embeddings(&prompt, &mut untouched[1..], hidden, img, &encoded).is_err());
        assert!(inject_image_embeddings(&prompt, &mut untouched, 0, img, &encoded).is_err());
        assert_eq!(untouched, table);
        // A prompt without pictures takes no rows.
        inject_image_embeddings(&[1, 500, 4], &mut untouched[..3 * hidden], hidden, img, &[]).unwrap();
        assert_eq!(untouched, table);
    }

    fn fixture_output(tanh: bool) -> Vec<f32> {
        let cfg = VisionEncoderConfig { projector_gelu_tanh_approximate: tanh, ..tiny() };
        encode_images(&cfg, &VisionEncoderWeights::synthetic(&cfg, WEIGHT_SEED), &fixture_images()).unwrap()
    }

    /// Values that `verify_vision.py`, an implementation of its own in Python with numpy in FP64,
    /// computed for the fixture of these tests: index and value, then the sum and the sum of the
    /// absolute values of all 216. The tanh GELU first, the exact one second.
    type Golden = (&'static [(usize, f64)], f64, f64);
    const PYTHON: [Golden; 2] = [PYTHON_TANH, PYTHON_ERF];
    const PYTHON_TANH: Golden = (
        &[
            (0, 0.22083352896019354),
            (1, -0.11981852160101819),
            (23, 1.5128488322837466),
            (24, -0.262774985846846),
            (47, 0.0015767403325811947),
            (48, -0.22009713435345626),
            (71, 0.47259603827216606),
            (100, -0.3984389906141462),
            (143, -0.157101875957154),
            (144, 0.03204744393072706),
            (200, 0.3880379960919741),
            (215, 0.6209030541743986),
        ],
        14.934604781150977,
        97.2606015386115,
    );
    const PYTHON_ERF: Golden = (
        &[
            (0, 0.22092108448417683),
            (1, -0.11984622292415095),
            (23, 1.5131357718573173),
            (24, -0.2626810993659607),
            (47, 0.0016580605937975652),
            (48, -0.22015522696642426),
            (71, 0.47275655179852033),
            (100, -0.3984918451049073),
            (143, -0.1571597627580237),
            (144, 0.03222975646689445),
            (200, 0.38807831739697685),
            (215, 0.6210989338972606),
        ],
        14.936295579401335,
        97.26558364556864,
    );

    #[test]
    fn the_encoder_agrees_with_python() {
        for (tanh, (samples, sum, abs_sum)) in [true, false].into_iter().zip(PYTHON) {
            let got = fixture_output(tanh);
            assert_eq!(got.len(), 216);
            assert_eq!(samples.len(), 12);
            for &(at, want) in samples {
                assert!((f64::from(got[at]) - want).abs() <= 1e-5, "value {at}: {} is not {want}", got[at]);
            }
            let (got_sum, got_abs): (f64, f64) = got.iter().fold((0.0, 0.0), |(s, a), &v| (s + f64::from(v), a + f64::from(v).abs()));
            assert!((got_sum - sum).abs() <= 216.0 * 1e-5 && (got_abs - abs_sum).abs() <= 216.0 * 1e-5, "sums {got_sum} and {got_abs}");
        }
    }
}

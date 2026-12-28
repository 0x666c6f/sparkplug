//! Image preprocessing for the Pixtral-family vision encoder, as `mistral_common` does it
//! (`tokens/tokenizers/image.py`): how many image tokens a picture takes, the token run that stands
//! for it in the prompt, and the pixel tensor the encoder reads ([`super::vision`]).
//!
//! The sizes and the token run are exact: they are integer arithmetic and one rounding. The pixels
//! follow the same steps (white behind transparency, an area resize in FP32, CLIP normalization in
//! FP32). The resize is my own implementation of the area rule. It gave OpenCV's values to the bit on
//! x86-64. OpenCV's build for aarch64 fuses each multiplication with the addition that follows it,
//! which this code does not: there a quarter of the values differ in their last bits, by at most
//! 7e-5 on the scale of 0 to 255. `docs/P6_PIXTRAL_VISION_SPEC.md` has the measurements.
//!
//! Decoding a file is not done here: the functions take 8-bit RGB or RGBA rows, top to bottom.

/// Mean of the CLIP dataset per channel (RGB), for pixels in 0..=1.
pub const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
/// Standard deviation of the CLIP dataset per channel (RGB).
pub const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Pillow keeps a side in a C `int`: nothing larger can reach the sizing rule.
const MAX_SIDE: usize = i32::MAX as usize;
/// A source pixel that a destination pixel covers by less than this is left out of an area average,
/// so that a boundary that is an integer up to rounding does not add a tap.
const MIN_COVER: f64 = 1e-3;

/// What the sizing rule and the normalization need to know about a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionPreprocessConfig {
    /// Side of one patch of the encoder, in pixels.
    pub patch_size: usize,
    /// Patches per side that the patch merger turns into one image token (1: no merger).
    pub spatial_merge_size: usize,
    /// The longer side of a picture is scaled down to this before it is counted.
    pub max_image_size: usize,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    /// `[IMG]`
    pub image_token_id: u32,
    /// `[IMG_BREAK]`
    pub image_break_token_id: u32,
    /// `[IMG_END]`
    pub image_end_token_id: u32,
}

impl VisionPreprocessConfig {
    /// The `vision_encoder` block of NemoChonk-Nano's `params.json`: patches of 14, merged 2 by 2, at
    /// most 1,540 pixels a side.
    pub fn nemochonk_nano() -> Self {
        VisionPreprocessConfig {
            patch_size: 14,
            spatial_merge_size: 2,
            max_image_size: 1540,
            mean: CLIP_MEAN,
            std: CLIP_STD,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
        }
    }

    /// Pixtral-12B as it is reported: patches of 16, no merger, at most 1,024 pixels a side. Its
    /// `params.json` was not read for this file.
    pub fn pixtral_12b() -> Self {
        VisionPreprocessConfig { patch_size: 16, spatial_merge_size: 1, max_image_size: 1024, ..Self::nemochonk_nano() }
    }

    /// Pixels per side that one image token stands for.
    pub fn stride(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.patch_size == 0 || self.spatial_merge_size == 0 || self.max_image_size == 0 {
            return Err("patch_size, spatial_merge_size and max_image_size must be positive".into());
        }
        if self.max_image_size > MAX_SIDE || self.patch_size.checked_mul(self.spatial_merge_size).is_none_or(|s| s > MAX_SIDE) {
            return Err("patch_size * spatial_merge_size and max_image_size must fit in 31 bits".into());
        }
        if self.std.iter().any(|s| !s.is_finite() || *s == 0.0) || self.mean.iter().any(|m| !m.is_finite()) {
            return Err("mean must be finite, std finite and not zero".into());
        }
        Ok(())
    }
}

/// The token grid of one picture and the size it is resized to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTokenCounts {
    /// `[IMG]` tokens per row.
    pub width_tokens: usize,
    /// Rows.
    pub height_tokens: usize,
    /// `width_tokens * height_tokens`: the rows the encoder returns.
    pub num_img_tokens: usize,
    /// `height_tokens - 1`: every row but the last ends with `[IMG_BREAK]`.
    pub num_break_tokens: usize,
    /// Always 1: the last row ends with `[IMG_END]`.
    pub num_end_tokens: usize,
    /// `height_tokens * (width_tokens + 1)`: what the picture takes in the prompt.
    pub total_tokens: usize,
    /// `width_tokens * patch_size * spatial_merge_size`
    pub resized_width: usize,
    /// `height_tokens * patch_size * spatial_merge_size`
    pub resized_height: usize,
}

/// Python's `round` of a float: the nearest integer, a tie to the even one.
pub fn round_half_to_even(x: f64) -> f64 {
    let floor = x.floor();
    let diff = x - floor;
    if diff > 0.5 || (diff == 0.5 && floor % 2.0 != 0.0) {
        floor + 1.0
    } else {
        floor
    }
}

/// `ImageEncoder._image_to_num_tokens` and the size that `ImageEncoder.__call__` resizes to.
///
/// A picture with a side over `max_image_size` is counted as if both sides were divided by the same
/// ratio (rounded half to even, at least 1); each side then takes as many tokens as cover it. The
/// resize itself goes from the source straight to `resized_width` by `resized_height`.
pub fn image_token_counts(cfg: &VisionPreprocessConfig, width: usize, height: usize) -> Result<ImageTokenCounts, String> {
    cfg.validate()?;
    if width == 0 || height == 0 {
        return Err(format!("an image of {width} by {height} pixels has no pixels"));
    }
    if width > MAX_SIDE || height > MAX_SIDE {
        return Err(format!("an image of {width} by {height} pixels has a side over {MAX_SIDE}"));
    }
    let max = cfg.max_image_size as f64;
    let ratio = f64::max(height as f64 / max, width as f64 / max);
    let (w, h) = if ratio > 1.0 {
        let scaled = |side: usize| round_half_to_even(side as f64 / ratio).max(1.0) as usize;
        (scaled(width), scaled(height))
    } else {
        (width, height)
    };
    let stride = cfg.stride();
    let width_tokens = (w - 1) / stride + 1;
    let height_tokens = (h - 1) / stride + 1;
    Ok(ImageTokenCounts {
        width_tokens,
        height_tokens,
        num_img_tokens: width_tokens * height_tokens,
        num_break_tokens: height_tokens - 1,
        num_end_tokens: 1,
        total_tokens: height_tokens * (width_tokens + 1),
        resized_width: width_tokens * stride,
        resized_height: height_tokens * stride,
    })
}

/// The token run of one picture: `([IMG] * width_tokens + [IMG_BREAK]) * height_tokens`, its last
/// token replaced by `[IMG_END]`. Several pictures are their runs one after the other.
pub fn build_image_tokens(counts: &ImageTokenCounts, img_id: u32, break_id: u32, end_id: u32) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(counts.total_tokens);
    for _ in 0..counts.height_tokens {
        tokens.extend(std::iter::repeat_n(img_id, counts.width_tokens));
        tokens.push(break_id);
    }
    if let Some(last) = tokens.last_mut() {
        *last = end_id;
    }
    tokens
}

/// RGBA over a white background, as Pillow pastes with the picture's own alpha as the mask: per
/// channel `t = c * a + 255 * (255 - a) + 128`, then `(t + (t >> 8)) >> 8`, which is `t / 255`
/// rounded. Returns RGB, three bytes a pixel.
///
/// # Panics
/// If `rgba` is not a whole number of pixels.
pub fn composite_rgba_over_white(rgba: &[u8]) -> Vec<u8> {
    assert!(rgba.len() % 4 == 0, "RGBA takes four bytes a pixel");
    let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.chunks_exact(4) {
        let a = u32::from(px[3]);
        for &c in &px[..3] {
            let t = u32::from(c) * a + 255 * (255 - a) + 128;
            rgb.push(((t + (t >> 8)) >> 8) as u8);
        }
    }
    rgb
}

/// One source pixel's share of a destination pixel along one axis.
struct Tap {
    dst: usize,
    src: usize,
    weight: f32,
}

/// The shares along one axis that shrinks (`src >= dst`): each destination pixel averages the
/// stretch of `src / dst` source pixels it covers, the two at its ends by the part covered.
fn area_taps(src: usize, dst: usize) -> Vec<Tap> {
    let scale = 1.0 / (dst as f64 / src as f64);
    let mut taps = Vec::with_capacity(src + 2 * dst);
    for d in 0..dst {
        let from = d as f64 * scale;
        let to = from + scale;
        let cell = scale.min(src as f64 - from);
        let last = (to.floor() as usize).min(src - 1);
        let first = (from.ceil() as usize).min(last);
        if first as f64 - from > MIN_COVER {
            taps.push(Tap { dst: d, src: first - 1, weight: ((first as f64 - from) / cell) as f32 });
        }
        for s in first..last {
            taps.push(Tap { dst: d, src: s, weight: (1.0 / cell) as f32 });
        }
        if to - last as f64 > MIN_COVER {
            taps.push(Tap { dst: d, src: last, weight: ((to - last as f64).min(1.0).min(cell) / cell) as f32 });
        }
    }
    taps
}

// The public resize keeps all rows. Preprocessing consumes one row at a time and reuses it.
fn destination_row(out: &mut [f32], width: usize, y: usize) -> &mut [f32] {
    let len = width * 3;
    let start = if out.len() == len { 0 } else { y * len };
    &mut out[start..][..len]
}

/// Both axes shrink or keep their size: the average of the covered area, rows of the source first
/// reduced along x and then summed along y, all in FP32.
fn resize_area_shrink(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize, out: &mut [f32], mut finish_row: impl FnMut(usize, &[f32])) {
    let xtaps = area_taps(src_w, dst_w);
    let ytaps = area_taps(src_h, dst_h);
    let mut row = vec![0.0f32; dst_w * 3];
    let mut row_of = usize::MAX;
    // Taps are in destination order. Finish each row before starting the next one.
    for taps in ytaps.chunk_by(|a, b| a.dst == b.dst) {
        let y = taps[0].dst;
        let dst = destination_row(out, dst_w, y);
        for (i, yt) in taps.iter().enumerate() {
            if row_of != yt.src {
                let line = &rgb[yt.src * src_w * 3..][..src_w * 3];
                for group in xtaps.chunk_by(|a, b| a.dst == b.dst) {
                    let mut sum = [0.0f32; 3];
                    for xt in group {
                        let px = &line[xt.src * 3..][..3];
                        for c in 0..3 {
                            sum[c] += f32::from(px[c]) * xt.weight;
                        }
                    }
                    row[group[0].dst * 3..][..3].copy_from_slice(&sum);
                }
                row_of = yt.src;
            }
            if i == 0 {
                for (o, r) in dst.iter_mut().zip(&row) {
                    *o = r * yt.weight;
                }
            } else {
                for (o, r) in dst.iter_mut().zip(&row) {
                    *o += r * yt.weight;
                }
            }
        }
        finish_row(y, dst);
    }
}

/// For each destination pixel along one axis: the first of the two source pixels it mixes, and the
/// share of the second. Where the axis grows this is the area average again (a destination pixel
/// covers at most two source pixels); where it shrinks only two of the covered pixels count.
fn pair_taps(src: usize, dst: usize) -> impl Iterator<Item = (usize, f32)> {
    let inv_scale = dst as f64 / src as f64;
    let scale = 1.0 / inv_scale;
    (0..dst).map(move |d| {
        let s = (d as f64 * scale).floor() as usize;
        if s >= src - 1 {
            return (src - 1, 0.0);
        }
        let f = ((d + 1) as f64 - (s + 1) as f64 * inv_scale) as f32;
        (s, if f <= 0.0 { 0.0 } else { f - f.floor() })
    })
}

/// An axis grows: every destination pixel mixes two neighbours per axis, in FP32.
fn resize_area_grow(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize, out: &mut [f32], mut finish_row: impl FnMut(usize, &[f32])) {
    let xtaps: Vec<_> = pair_taps(src_w, dst_w).collect();
    let line = |y: usize| &rgb[y * src_w * 3..][..src_w * 3];
    for (y, (y0, fy)) in pair_taps(src_h, dst_h).enumerate() {
        let top = line(y0);
        let bottom = line((y0 + 1).min(src_h - 1));
        let dst = destination_row(out, dst_w, y);
        for (pixel, &(x0, fx)) in dst.chunks_exact_mut(3).zip(&xtaps) {
            let x1 = (x0 + 1).min(src_w - 1);
            let (top_left, top_right) = (&top[x0 * 3..][..3], &top[x1 * 3..][..3]);
            let (bottom_left, bottom_right) = (&bottom[x0 * 3..][..3], &bottom[x1 * 3..][..3]);
            for c in 0..3 {
                let upper = f32::from(top_left[c]) * (1.0 - fx) + f32::from(top_right[c]) * fx;
                let lower = f32::from(bottom_left[c]) * (1.0 - fx) + f32::from(bottom_right[c]) * fx;
                pixel[c] = upper * (1.0 - fy) + lower * fy;
            }
        }
        finish_row(y, dst);
    }
}

// A completed row is ready to normalize only after all of its vertical taps.
fn resize_area_into(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize, out: &mut [f32], finish_row: impl FnMut(usize, &[f32])) {
    if src_w >= dst_w && src_h >= dst_h {
        resize_area_shrink(rgb, src_w, src_h, dst_w, dst_h, out, finish_row);
    } else {
        resize_area_grow(rgb, src_w, src_h, dst_w, dst_h, out, finish_row);
    }
}

/// Resizes 8-bit RGB (`src_h` rows of `src_w` pixels) to FP32 RGB in 0..=255, rows of pixels of
/// three values, by the area rule of `cv2.resize(..., interpolation=cv2.INTER_AREA)` on an FP32
/// array.
///
/// With no axis growing, a destination pixel is the average of the source area it covers. As soon
/// as one axis grows, each destination pixel mixes two neighbours per axis by their covered parts,
/// which is the area average along an axis that grows and a coarser pick along one that shrinks.
/// A size that does not change is copied. The result is not rounded.
///
/// # Panics
/// If a side is zero or `rgb` is not `src_w * src_h` pixels.
pub fn resize_area_f32(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    assert!(src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0, "an image has no side of zero pixels");
    assert!(rgb.len() == src_w * src_h * 3, "RGB takes three bytes a pixel");
    let mut out = vec![0.0; dst_w * dst_h * 3];
    resize_area_into(rgb, src_w, src_h, dst_w, dst_h, &mut out, |_, _| {});
    out
}

/// `normalize` of `mistral_common`, all in FP32: each value divided by 255, less its channel's
/// mean, divided by its channel's deviation; pixels of three values in, three planes out
/// (`[3, h, w]`).
///
/// # Panics
/// If `rgb_hwc_f32` is not `w * h` pixels.
pub fn normalize_clip_chw(rgb_hwc_f32: &[f32], w: usize, h: usize, mean: [f64; 3], std: [f64; 3]) -> Vec<f32> {
    assert!(rgb_hwc_f32.len() == w * h * 3, "RGB takes three values a pixel");
    let mut chw = vec![0.0f32; rgb_hwc_f32.len()];
    normalize_into(rgb_hwc_f32, &mut chw, 0, mean, std);
    chw
}

// Write a whole image or a row at the same pixel offset in each channel plane.
fn normalize_into(rgb: &[f32], chw: &mut [f32], offset: usize, mean: [f64; 3], std: [f64; 3]) {
    let plane = chw.len() / 3;
    for c in 0..3 {
        let (mean, std) = (mean[c] as f32, std[c] as f32);
        let start = c * plane + offset;
        for (o, px) in chw[start..start + rgb.len() / 3].iter_mut().zip(rgb.chunks_exact(3)) {
            *o = (px[c] / 255.0 - mean) / std;
        }
    }
}

/// One picture, ready for the encoder and for the prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessedImage {
    /// Pixels per row of `chw`: `counts.resized_width`.
    pub width: usize,
    /// Rows of `chw`: `counts.resized_height`.
    pub height: usize,
    /// `[3, height, width]`, normalized.
    pub chw: Vec<f32>,
    pub counts: ImageTokenCounts,
    /// The picture's run in the prompt ([`build_image_tokens`]).
    pub tokens: Vec<u32>,
}

/// 8-bit RGB to the encoder's input and the prompt's tokens.
pub fn preprocess_rgb(cfg: &VisionPreprocessConfig, rgb: &[u8], width: usize, height: usize) -> Result<PreprocessedImage, String> {
    let counts = image_token_counts(cfg, width, height)?;
    if width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err(format!("{} bytes are not {width} by {height} pixels of RGB", rgb.len()));
    }
    let (w, h) = (counts.resized_width, counts.resized_height);
    // At the original size each area average is one byte with weight one.
    let chw = if (w, h) == (width, height) {
        let mut chw = Vec::with_capacity(rgb.len());
        for c in 0..3 {
            let (mean, std) = (cfg.mean[c] as f32, cfg.std[c] as f32);
            chw.extend(rgb.chunks_exact(3).map(|px| (f32::from(px[c]) / 255.0 - mean) / std));
        }
        chw
    } else {
        let mut chw = vec![0.0; w * h * 3];
        let mut row = vec![0.0; w * 3];
        resize_area_into(rgb, width, height, w, h, &mut row, |y, row| {
            normalize_into(row, &mut chw, y * w, cfg.mean, cfg.std);
        });
        chw
    };
    Ok(PreprocessedImage {
        width: w,
        height: h,
        chw,
        counts,
        tokens: build_image_tokens(&counts, cfg.image_token_id, cfg.image_break_token_id, cfg.image_end_token_id),
    })
}

/// 8-bit RGBA: white behind the transparency, then as [`preprocess_rgb`].
pub fn preprocess_rgba(cfg: &VisionPreprocessConfig, rgba: &[u8], width: usize, height: usize) -> Result<PreprocessedImage, String> {
    if width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(rgba.len()) {
        return Err(format!("{} bytes are not {width} by {height} pixels of RGBA", rgba.len()));
    }
    preprocess_rgb(cfg, &composite_rgba_over_white(rgba), width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMG: u32 = 10;
    const BRK: u32 = 12;
    const END: u32 = 13;

    /// (width, height) to (width_tokens, height_tokens, total_tokens, resized_width, resized_height).
    type Row = ((usize, usize), (usize, usize, usize, usize, usize));

    fn check(cfg: &VisionPreprocessConfig, table: &[Row]) {
        for &((w, h), (wt, ht, total, rw, rh)) in table {
            let c = image_token_counts(cfg, w, h).unwrap();
            assert_eq!((c.width_tokens, c.height_tokens, c.total_tokens, c.resized_width, c.resized_height), (wt, ht, total, rw, rh), "{w} by {h}");
            assert_eq!(c.num_img_tokens, wt * ht, "{w} by {h}");
            assert_eq!(c.num_break_tokens + c.num_end_tokens, ht, "{w} by {h}");
            assert_eq!(c.num_img_tokens + c.num_break_tokens + c.num_end_tokens, c.total_tokens, "{w} by {h}");
            assert_eq!(build_image_tokens(&c, IMG, BRK, END).len(), total, "{w} by {h}");
        }
    }

    /// Worked by hand: patches of 14 merged 2 by 2 make a token of 28 pixels a side, 1,540 at most.
    #[test]
    fn token_counts_of_nemochonk_nano() {
        check(
            &VisionPreprocessConfig::nemochonk_nano(),
            &[
                ((1, 1), (1, 1, 2, 28, 28)),
                ((28, 28), (1, 1, 2, 28, 28)),
                ((29, 28), (2, 1, 3, 56, 28)),
                ((28, 29), (1, 2, 4, 28, 56)),
                ((56, 84), (2, 3, 9, 56, 84)),
                ((1024, 768), (37, 28, 1064, 1036, 784)),
                ((1024, 1024), (37, 37, 1406, 1036, 1036)),
                ((1539, 1539), (55, 55, 3080, 1540, 1540)),
                ((1540, 1540), (55, 55, 3080, 1540, 1540)),
                // 1541 / (1541 / 1540) is 1540 again.
                ((1541, 1541), (55, 55, 3080, 1540, 1540)),
                // 1080 * 1540 / 1920 = 866.25: 866 pixels, 31 rows.
                ((1920, 1080), (55, 31, 1736, 1540, 868)),
                // 3024 * 1540 / 4032 = 1155: 42 rows.
                ((4032, 3024), (55, 42, 2352, 1540, 1176)),
                // The shorter side would round to 0 pixels: it is kept at 1.
                ((10000, 1), (55, 1, 56, 1540, 28)),
                ((1, 10000), (1, 55, 110, 28, 1540)),
            ],
        );
    }

    /// Worked by hand: patches of 16 and no merger, 1,024 at most.
    #[test]
    fn token_counts_of_pixtral_12b() {
        check(
            &VisionPreprocessConfig::pixtral_12b(),
            &[
                ((1, 1), (1, 1, 2, 16, 16)),
                ((16, 16), (1, 1, 2, 16, 16)),
                ((17, 16), (2, 1, 3, 32, 16)),
                ((512, 512), (32, 32, 1056, 512, 512)),
                ((1024, 1024), (64, 64, 4160, 1024, 1024)),
                ((1025, 1025), (64, 64, 4160, 1024, 1024)),
                // 1080 / 1.875 = 576: 36 rows.
                ((1920, 1080), (64, 36, 2340, 1024, 576)),
                ((10000, 1), (64, 1, 65, 1024, 16)),
                ((1, 10000), (1, 64, 128, 16, 1024)),
            ],
        );
    }

    /// A side that lands on a half goes to the even neighbour, which decides a row of tokens.
    #[test]
    fn a_tie_rounds_to_the_even_side() {
        for (x, want) in [(0.5, 0.0), (1.5, 2.0), (2.5, 2.0), (3.5, 4.0), (28.5, 28.0), (29.5, 30.0), (2.4999, 2.0), (2.5001, 3.0), (7.0, 7.0)] {
            assert_eq!(round_half_to_even(x), want, "{x}");
        }
        check(
            &VisionPreprocessConfig::nemochonk_nano(),
            &[
                // Half of 57 is 28.5: 28 pixels and one row. Rounding up would take two.
                ((3080, 57), (55, 1, 56, 1540, 28)),
                // Half of 113 is 56.5: 56 pixels and two rows, not three.
                ((3080, 113), (55, 2, 112, 1540, 56)),
                // Half of 59 is 29.5: 30 pixels, two rows either way.
                ((3080, 59), (55, 2, 112, 1540, 56)),
                // 0.5 rounds to 0 and is kept at 1; 1.5 rounds to 2.
                ((3080, 1), (55, 1, 56, 1540, 28)),
                ((3080, 3), (55, 1, 56, 1540, 28)),
                ((57, 3080), (1, 55, 110, 28, 1540)),
            ],
        );
        check(&VisionPreprocessConfig::pixtral_12b(), &[((2048, 33), (64, 1, 65, 1024, 16)), ((2048, 35), (64, 2, 130, 1024, 32))]);
    }

    #[test]
    fn sizes_that_cannot_be_counted_are_refused() {
        let cfg = VisionPreprocessConfig::nemochonk_nano();
        assert!(image_token_counts(&cfg, 0, 5).is_err());
        assert!(image_token_counts(&cfg, 5, 0).is_err());
        assert!(image_token_counts(&cfg, MAX_SIDE + 1, 5).is_err());
        assert!(image_token_counts(&cfg, MAX_SIDE, MAX_SIDE).is_ok());
        assert!(image_token_counts(&VisionPreprocessConfig { patch_size: 0, ..cfg }, 5, 5).is_err());
        assert!(VisionPreprocessConfig { std: [1.0, 0.0, 1.0], ..cfg }.validate().is_err());
        assert!(preprocess_rgb(&cfg, &[0; 11], 2, 2).is_err());
        assert!(preprocess_rgba(&cfg, &[0; 12], 2, 2).is_err());
    }

    #[test]
    fn token_run_of_a_grid_and_of_two_pictures() {
        let cfg = VisionPreprocessConfig::nemochonk_nano();
        // Three tokens a row, two rows.
        let wide = image_token_counts(&cfg, 84, 56).unwrap();
        assert_eq!((wide.width_tokens, wide.height_tokens), (3, 2));
        assert_eq!(build_image_tokens(&wide, IMG, BRK, END), [IMG, IMG, IMG, BRK, IMG, IMG, IMG, END]);
        // Two tokens a row, three rows.
        let tall = image_token_counts(&cfg, 56, 84).unwrap();
        assert_eq!(build_image_tokens(&tall, IMG, BRK, END), [IMG, IMG, BRK, IMG, IMG, BRK, IMG, IMG, END]);
        let one = image_token_counts(&cfg, 1, 1).unwrap();
        assert_eq!(build_image_tokens(&one, IMG, BRK, END), [IMG, END]);

        // Pictures follow each other in the order of the request, each with its own end.
        let prompt: Vec<u32> = [wide, one, tall].iter().flat_map(|c| build_image_tokens(c, IMG, BRK, END)).collect();
        assert_eq!(prompt, [IMG, IMG, IMG, BRK, IMG, IMG, IMG, END, IMG, END, IMG, IMG, BRK, IMG, IMG, BRK, IMG, IMG, END]);
        assert_eq!(prompt.iter().filter(|&&t| t == END).count(), 3);
        assert_eq!(prompt.iter().filter(|&&t| t == IMG).count(), wide.num_img_tokens + one.num_img_tokens + tall.num_img_tokens);
    }

    #[test]
    fn transparency_shows_white() {
        // Opaque: the colour. Fully transparent: white, whatever the colour says.
        assert_eq!(composite_rgba_over_white(&[10, 20, 30, 255]), [10, 20, 30]);
        assert_eq!(composite_rgba_over_white(&[10, 20, 30, 0]), [255, 255, 255]);
        assert_eq!(composite_rgba_over_white(&[0, 0, 0, 0, 255, 255, 255, 255]), [255; 6]);
        // Half: (c * 128 + 255 * 127) / 255, rounded. 0 gives 127, 100 gives 177.2, 255 stays.
        assert_eq!(composite_rgba_over_white(&[0, 100, 255, 128]), [127, 177, 255]);
        // One step of alpha: black gives 254, and at alpha 254 it gives 1.
        assert_eq!(composite_rgba_over_white(&[0, 0, 0, 1, 0, 0, 0, 254]), [254, 254, 254, 1, 1, 1]);
        // The rounded division is exact for every colour and alpha.
        for a in 0..=255u32 {
            for c in 0..=255u32 {
                let want = ((c * a + 255 * (255 - a)) as f64 / 255.0).round() as u8;
                assert_eq!(composite_rgba_over_white(&[c as u8, 0, 0, a as u8])[0], want, "colour {c}, alpha {a}");
            }
        }
    }

    fn close(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tol, "value {i}: {g} is not {w}");
        }
    }

    #[test]
    fn a_picture_already_at_size_keeps_every_channel_bit() {
        let cfg = VisionPreprocessConfig::nemochonk_nano();
        let (w, h) = (56, 28);
        let rgb: Vec<u8> = (0..=255).cycle().take(w * h * 3).collect();
        let p = preprocess_rgb(&cfg, &rgb, w, h).unwrap();
        assert_eq!((p.width, p.height), (w, h));
        let resized = resize_area_f32(&rgb, w, h, w, h);
        let want = normalize_clip_chw(&resized, w, h, cfg.mean, cfg.std);
        assert_eq!(p.chw.len(), want.len());
        assert!(p.chw.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn resized_rows_match_whole_image_normalization_bit_for_bit() {
        let cfg = VisionPreprocessConfig { max_image_size: 84, ..VisionPreprocessConfig::nemochonk_nano() };
        for (w, h) in [(31, 57), (119, 111), (111, 119), (127, 5), (1, 200), (84, 55)] {
            let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 73 + i / 17) as u8).collect();
            let p = preprocess_rgb(&cfg, &rgb, w, h).unwrap();
            let resized = resize_area_f32(&rgb, w, h, p.width, p.height);
            let area = p.width * p.height;
            assert_eq!(p.chw.len(), area * 3);
            for (i, px) in resized.chunks_exact(3).enumerate() {
                for (c, &v) in px.iter().enumerate() {
                    let want = (v / 255.0 - cfg.mean[c] as f32) / cfg.std[c] as f32;
                    assert_eq!(p.chw[c * area + i].to_bits(), want.to_bits(), "{w}x{h} pixel {i} channel {c}");
                }
            }
        }
    }

    #[test]
    fn resize_keeps_copies_averages_and_repeats() {
        let img: Vec<u8> = (0..4 * 2 * 3).map(|i| (i * 9 + 5) as u8).collect();
        let as_f32: Vec<f32> = img.iter().map(|&b| f32::from(b)).collect();
        // The same size: a copy, bit for bit.
        assert_eq!(resize_area_f32(&img, 4, 2, 4, 2), as_f32);

        // Half the size in both: each pixel is the mean of four.
        let mean = |px: [usize; 4], c: usize| px.iter().map(|&p| as_f32[p * 3 + c]).sum::<f32>() / 4.0;
        let want: Vec<f32> = [[0, 1, 4, 5], [2, 3, 6, 7]].iter().flat_map(|&px| (0..3).map(move |c| (px, c))).map(|(px, c)| mean(px, c)).collect();
        close(&resize_area_f32(&img, 4, 2, 2, 1), &want, 1e-4);

        // Twice the size in both: each pixel four times.
        let big = resize_area_f32(&img, 4, 2, 8, 4);
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(big[(y * 8 + x) * 3..][..3], as_f32[((y / 2) * 4 + x / 2) * 3..][..3], "pixel {x}, {y}");
            }
        }
    }

    /// Three pixels to four, and four to three: the covered parts, worked by hand.
    #[test]
    fn resize_weighs_by_the_covered_part() {
        let line = [0u8, 0, 0, 90, 90, 90, 240, 240, 240];
        // Each new pixel covers 0.75 old ones: [0, 0.75], [0.75, 1.5], [1.5, 2.25], [2.25, 3].
        let grown = resize_area_f32(&line, 3, 1, 4, 1);
        let want = [0.0, (0.25 * 0.0 + 0.5 * 90.0) / 0.75, (0.5 * 90.0 + 0.25 * 240.0) / 0.75, 240.0];
        close(&grown, &want.iter().flat_map(|&v| [v; 3]).collect::<Vec<f32>>(), 1e-4);

        let line = [0u8, 0, 0, 30, 30, 30, 90, 90, 90, 240, 240, 240];
        // Each new pixel covers 4/3 old ones: [0, 1.33], [1.33, 2.67], [2.67, 4].
        let shrunk = resize_area_f32(&line, 4, 1, 3, 1);
        let want = [(0.0 + 30.0 / 3.0) * 0.75, (30.0 * 2.0 / 3.0 + 90.0 * 2.0 / 3.0) * 0.75, (90.0 / 3.0 + 240.0) * 0.75];
        close(&shrunk, &want.iter().flat_map(|&v| [v; 3]).collect::<Vec<f32>>(), 1e-4);
        // The same along y.
        close(&resize_area_f32(&line, 1, 4, 1, 3), &shrunk, 1e-4);
    }

    /// One axis shrinks while the other grows: two neighbours per axis, as the rule says. 5 wide to
    /// 2 wide takes pixels 0 and 1 by 0.4 and 0.6, then 2 and 3 by 0.2 and 0.8; pixel 4 is not read.
    #[test]
    fn resize_with_one_axis_growing_mixes_pairs() {
        let line = [10u8, 10, 10, 20, 20, 20, 40, 40, 40, 80, 80, 80, 160, 160, 160];
        let got = resize_area_f32(&line, 5, 1, 2, 2);
        let want = [0.4 * 10.0 + 0.6 * 20.0, 0.2 * 40.0 + 0.8 * 80.0];
        close(&got, &want.iter().chain(&want).flat_map(|&v| [v; 3]).collect::<Vec<f32>>(), 1e-4);
    }

    /// One colour through the resize and the normalization. Where an axis grows, or nothing is
    /// resized, the colour stays and its normalized value is the formula's. Where both shrink, a
    /// source pixel covered by less than a thousandth is left out and not made up for, so a pixel may
    /// come out darker by up to four thousandths, and never lighter.
    #[test]
    fn one_colour_through_resize_and_normalization() {
        let cfg = VisionPreprocessConfig::nemochonk_nano();
        let colour = [255u8, 128, 0];
        // (255/255 - 0.48145466) / 0.26862954, (128/255 - 0.4578275) / 0.26130258, (0 - 0.40821073) / 0.27577711
        let want = [1.930_336_1_f32, 0.168_897_32, -1.480_219_8];
        for (w, h, shrinks) in [(28, 28, false), (5, 3, false), (100, 37, false), (61, 200, false), (3000, 20, false), (1700, 1601, true), (1541, 1543, true)] {
            let rgb: Vec<u8> = colour.iter().copied().cycle().take(w * h * 3).collect();
            let c = image_token_counts(&cfg, w, h).unwrap();
            assert_eq!(shrinks, w > c.resized_width && h > c.resized_height, "{w} by {h}");
            let resized = resize_area_f32(&rgb, w, h, c.resized_width, c.resized_height);
            for px in resized.chunks_exact(3) {
                for (v, full) in px.iter().zip([255.0f32, 128.0, 0.0]) {
                    let low = if shrinks { full * (1.0 - 4e-3) - 1e-4 } else { full - 1e-4 };
                    assert!((low..=full + 1e-4).contains(v), "{v} of {full} in {w} by {h}");
                }
            }
            let p = preprocess_rgb(&cfg, &rgb, w, h).unwrap();
            assert_eq!((p.width, p.height, p.counts), (c.resized_width, c.resized_height, c));
            assert_eq!(p.chw.len(), 3 * p.width * p.height);
            assert_eq!(p.tokens, build_image_tokens(&c, 10, 12, 13));
            assert_eq!(p.chw, normalize_clip_chw(&resized, p.width, p.height, cfg.mean, cfg.std));
            if !shrinks {
                for (ch, plane) in p.chw.chunks_exact(p.width * p.height).enumerate() {
                    assert!(plane.iter().all(|v| (v - want[ch]).abs() <= 2e-6), "channel {ch} of {w} by {h}");
                }
            }
        }

        // Without a resize the normalization is exact: FP32 at every step.
        let exact = preprocess_rgb(&cfg, &colour.iter().copied().cycle().take(28 * 28 * 3).collect::<Vec<u8>>(), 28, 28).unwrap();
        for (ch, plane) in exact.chw.chunks_exact(28 * 28).enumerate() {
            let v = (f32::from(colour[ch]) / 255.0 - CLIP_MEAN[ch] as f32) / CLIP_STD[ch] as f32;
            assert!(plane.iter().all(|p| p.to_bits() == v.to_bits() && *p == want[ch]), "channel {ch}");
        }
    }

    #[test]
    fn normalization_moves_pixels_into_planes() {
        // Two pixels a row, two rows; value = 10 * pixel + channel.
        let hwc: Vec<f32> = (0..4).flat_map(|p| (0..3).map(move |c| (10 * p + c) as f32)).collect();
        let chw = normalize_clip_chw(&hwc, 2, 2, [0.0; 3], [1.0 / 255.0; 3]);
        close(&chw, &[0.0, 10.0, 20.0, 30.0, 1.0, 11.0, 21.0, 31.0, 2.0, 12.0, 22.0, 32.0], 1e-4);
    }

    #[test]
    fn rgba_is_rgb_over_white() {
        let cfg = VisionPreprocessConfig::nemochonk_nano();
        let rgba: Vec<u8> = (0..30 * 40).flat_map(|i| [(i * 7) as u8, (i * 13) as u8, (i * 29) as u8, (i * 3) as u8]).collect();
        let over_white = composite_rgba_over_white(&rgba);
        assert_eq!(preprocess_rgba(&cfg, &rgba, 30, 40).unwrap(), preprocess_rgb(&cfg, &over_white, 30, 40).unwrap());
        // A transparent picture is a white one.
        let clear = preprocess_rgba(&cfg, &[0; 4 * 28 * 28], 28, 28).unwrap();
        assert_eq!(clear, preprocess_rgb(&cfg, &[255; 3 * 28 * 28], 28, 28).unwrap());
    }
}

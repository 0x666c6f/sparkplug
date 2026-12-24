//! Pictures of any size: a width and a height are a stranger's numbers. What `image_token_counts` and `preprocess_rgb`
//! make of them is held against the rule itself, in whole numbers and in FP64, for random sizes with the thinnest and
//! the largest among them.
//!
//! `IMAGE_FUZZ=n` tries n times as many, and `IMAGE_SEED` others.
use sparkplug_core::reference::vision_preprocess::{
    build_image_tokens, image_token_counts, preprocess_rgb, preprocess_rgba, resize_area_f32, VisionPreprocessConfig,
};

/// SplitMix64: a small seeded generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A number from `lo` to `hi`.
    fn within(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % (hi - lo + 1) as u64) as usize
    }
    /// A side: as many of 1 to 100 pixels as of 10⁶ to 10⁸, and some that no picture has.
    fn side(&mut self) -> usize {
        match self.next() % 16 {
            0 => 0,
            1 => usize::MAX - self.within(0, 3),
            2 => (1 << 31) - 3 + self.within(0, 5),
            3 => (1usize << self.within(0, 63)).saturating_sub(self.within(0, 1)),
            _ => {
                let bits = self.within(1, 31);
                self.within(1, 1 << bits)
            }
        }
    }
}

fn setting(name: &str, otherwise: u64) -> u64 {
    std::env::var(name).ok().map_or(otherwise, |v| v.parse().unwrap_or_else(|_| panic!("{name} is a number")))
}

const LONGEST: usize = i32::MAX as usize;

#[test]
fn any_width_and_height_has_the_tokens_of_the_rule_or_is_refused() {
    let mut rng = Rng(setting("IMAGE_SEED", 1));
    let (mut counted, mut refused, mut scaled) = (0u64, 0u64, 0u64);
    for i in 0..400_000 * setting("IMAGE_FUZZ", 1) {
        let mut cfg = if i % 2 == 0 { VisionPreprocessConfig::nemochonk_nano() } else { VisionPreprocessConfig::pixtral_12b() };
        if i % 4 == 3 {
            (cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size) = (rng.side(), rng.within(0, 5), rng.side());
        }
        let (w, h) = (rng.side(), rng.side());
        let stride = cfg.patch_size as u128 * cfg.spatial_merge_size as u128;
        let sound = stride > 0 && stride <= LONGEST as u128 && (1..=LONGEST).contains(&cfg.max_image_size);
        let what = format!("{w} by {h}, {} times {}, {} at most", cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size);
        let c = match image_token_counts(&cfg, w, h) {
            Ok(c) => c,
            Err(why) => {
                assert!(!sound || ![w, h].iter().all(|s| (1..=LONGEST).contains(s)), "{what}: {why}");
                refused += 1;
                continue;
            }
        };
        assert!(sound && [w, h].iter().all(|s| (1..=LONGEST).contains(s)), "{what}");
        counted += 1;
        let (longer, max) = (w.max(h) as u128, cfg.max_image_size as u128);
        for (side, tokens, resized) in [(w, c.width_tokens, c.resized_width), (h, c.height_tokens, c.resized_height)] {
            // In whole numbers: `s` pixels are a scaled side if they are within half a pixel of `side * max / longer`.
            // The rule itself goes through FP64, so next to a tie either of the two will do.
            let covers = |s: u128| (s.max(1) - 1) / stride + 1 == tokens as u128;
            if longer <= max {
                assert!(covers(side as u128), "{what}: {tokens} tokens for {side}");
            } else {
                scaled += 1;
                let (n, d) = (side as u128 * max, longer);
                let near = 1 + d / 1_000_000;
                let (low, high) = ((2 * n).saturating_sub(near) / (2 * d), (2 * n + near) / (2 * d));
                let fits = (low..=high + 1).any(|s| (2 * s * d).abs_diff(2 * n) <= d + near && covers(s));
                assert!(fits, "{what}: {tokens} tokens for {side}");
            }
            assert_eq!(resized as u128, tokens as u128 * stride, "{what}");
        }
        let rows = c.height_tokens as u128;
        assert_eq!(c.num_img_tokens as u128, c.width_tokens as u128 * rows, "{what}");
        assert_eq!(c.total_tokens as u128, c.num_img_tokens as u128 + rows, "{what}");
        assert_eq!((c.num_break_tokens + c.num_end_tokens) as u128, rows, "{what}");
        if c.total_tokens < 4000 {
            let run = build_image_tokens(&c, 10, 12, 13);
            assert_eq!(run.len(), c.total_tokens, "{what}");
            assert_eq!(run.iter().filter(|&&t| t == 10).count(), c.num_img_tokens, "{what}");
            assert_eq!(run.iter().position(|&t| t == 13), Some(run.len() - 1), "{what}");
        }
    }
    println!("{counted} counted, {scaled} sides scaled, {refused} refused");
    assert!(counted > 150_000 && scaled > 100_000 && refused > 50_000, "{counted}, {scaled}, {refused}");
}

/// The average of the source area that a destination pixel covers, in FP64 and by the definition.
fn average(rgb: &[u8], (sw, sh): (usize, usize), (dw, dh): (usize, usize), (x, y, c): (usize, usize, usize)) -> f64 {
    let cover = |src: usize, dst: usize, d: usize| {
        let (from, to) = (d as f64 * src as f64 / dst as f64, (d + 1) as f64 * src as f64 / dst as f64);
        let (first, last) = (from.floor() as usize, (to.ceil() as usize).min(src));
        (first..last).map(move |s| (s, (to.min(s as f64 + 1.0) - from.max(s as f64)).max(0.0) / (to - from))).collect::<Vec<_>>()
    };
    let across = cover(sw, dw, x);
    cover(sh, dh, y).iter().map(|&(sy, wy)| wy * across.iter().map(|&(sx, wx)| wx * f64::from(rgb[(sy * sw + sx) * 3 + c])).sum::<f64>()).sum()
}

#[test]
fn any_picture_is_resized_to_averages_of_its_own_pixels() {
    let mut rng = Rng(setting("IMAGE_SEED", 1) ^ 0xA5EA);
    let (mut shrunk, mut grown) = (0u64, 0u64);
    for _ in 0..1200 * setting("IMAGE_FUZZ", 1) {
        let (sw, sh) = match rng.next() % 4 {
            0 => (rng.within(1, 3), rng.within(1, 3000)),
            1 => (rng.within(1, 3000), rng.within(1, 3)),
            _ => (rng.within(1, 70), rng.within(1, 70)),
        };
        let (dw, dh) = match rng.next() % 3 {
            0 => (rng.within(1, 90), rng.within(1, 90)),
            _ => (rng.within(1, sw), rng.within(1, sh)),
        };
        let what = format!("{sw} by {sh} to {dw} by {dh}");
        let rgb: Vec<u8> = (0..sw * sh * 3).map(|_| rng.next() as u8).collect();
        let out = resize_area_f32(&rgb, sw, sh, dw, dh);
        assert_eq!(out.len(), dw * dh * 3, "{what}");
        let shrinks = sw >= dw && sh >= dh;
        *(if shrinks { &mut shrunk } else { &mut grown }) += 1;
        for c in 0..3 {
            let of = |v: &u8| f32::from(*v);
            let channel = || rgb.iter().skip(c).step_by(3).map(of);
            let (low, high) = (channel().fold(f32::MAX, f32::min), channel().fold(f32::MIN, f32::max));
            for (i, &v) in out.iter().skip(c).step_by(3).enumerate() {
                assert!(v >= low - 0.01 && v <= high + 0.01, "{what}: {v} at {i} is none of its pixels' averages");
                // A share under a thousandth of a pixel is left out, and the sum is in FP32.
                if shrinks && i % 7 == 0 {
                    let want = average(&rgb, (sw, sh), (dw, dh), (i % dw, i / dw, c));
                    assert!((f64::from(v) - want).abs() < 0.6, "{what}: {v} at {i}, and the average is {want}");
                }
            }
        }
    }
    println!("{shrunk} shrunk, {grown} grown");
    assert!(shrunk > 500 && grown > 100, "{shrunk}, {grown}");
}

/// The way of a request: the bytes have to be as many as the sides say, and what comes out has the sizes that were
/// counted.
#[test]
fn any_bytes_are_refused_or_become_the_picture_that_was_counted() {
    let mut rng = Rng(setting("IMAGE_SEED", 1) ^ 0xB17E);
    let mut cfg = VisionPreprocessConfig::nemochonk_nano();
    // Small, so that a picture over the limit has few pixels.
    cfg.max_image_size = 140;
    let (mut ready, mut refused) = (0u64, 0u64);
    for _ in 0..400 * setting("IMAGE_FUZZ", 1) {
        let (w, h) = (rng.within(0, 300), rng.within(1, 200));
        let deep = 3 + rng.within(0, 1);
        let (mut len, mut sides) = (w * h * deep, (w, h));
        match rng.next() % 8 {
            0 => len += 1,
            1 => len = len.saturating_sub(deep),
            2 => sides = (h, w + 1),
            // Sides whose product is the same once it has gone round 64 bits.
            3 => (sides, len) = ((1 << 32, 1 << 32), 0),
            4 => (sides, len) = ((usize::MAX, 3), usize::MAX.wrapping_mul(3).wrapping_mul(deep) % 5000),
            _ => {}
        }
        let bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        let fits = sides.0 as u128 * sides.1 as u128 * deep as u128 == len as u128 && sides.0 > 0 && sides.1 > 0;
        let read = if deep == 3 { preprocess_rgb(&cfg, &bytes, sides.0, sides.1) } else { preprocess_rgba(&cfg, &bytes, sides.0, sides.1) };
        assert_eq!(read.is_ok(), fits, "{len} bytes for {sides:?} times {deep}: {:?}", read.err());
        match read {
            Ok(p) => {
                assert_eq!(p.counts, image_token_counts(&cfg, sides.0, sides.1).unwrap());
                assert_eq!((p.width, p.height), (p.counts.resized_width, p.counts.resized_height));
                assert_eq!((p.chw.len(), p.tokens.len()), (p.width * p.height * 3, p.counts.total_tokens));
                assert!(p.chw.iter().all(|v| v.abs() < 3.0), "a pixel out of range");
                ready += 1;
            }
            Err(_) => refused += 1,
        }
    }
    println!("{ready} ready, {refused} refused");
    assert!(ready > 80 && refused > 150, "{ready}, {refused}");
}

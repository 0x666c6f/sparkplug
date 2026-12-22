//! Rows of logits that look like those of a language model.
#![allow(dead_code)]

use crate::rng::Rng;

/// Fills a row with noise: most of a vocabulary lies in a wide bell, far below what comes next.
/// A model that is sure of a token has it, and a few others, well above the rest. One that is not
/// has a thousand tokens near the best.
pub fn fill(row: &mut [f32], rng: &mut Rng, sure_of: Option<u32>) {
    for two in row.chunks_mut(2) {
        let (a, b) = gauss(rng);
        two[0] = 2.0 * a - 1.0;
        if let Some(second) = two.get_mut(1) {
            *second = 2.0 * b - 1.0;
        }
    }
    if let Some(token) = sure_of {
        for _ in 0..12 {
            let other = rng.below(row.len());
            row[other] = 9.0 + rng.below(8) as f32;
        }
        row[token as usize] = 19.0;
    }
}

/// Two independent numbers of the standard normal distribution.
pub fn gauss(rng: &mut Rng) -> (f32, f32) {
    let mut unit = || (rng.next() >> 40) as f32 / (1u32 << 24) as f32;
    let (radius, angle) = ((-2.0 * (1.0 - unit()).ln()).sqrt(), std::f32::consts::TAU * unit());
    (radius * angle.cos(), radius * angle.sin())
}

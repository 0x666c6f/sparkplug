//! Which tokens of a row of logits a sampler has to look at, under a mask.
//!
//! A sampler draws from the tokens that come near the best one, and these are few. To find them
//! token by token takes a while, because inside a string nearly the whole vocabulary is allowed.
//! Here a row is searched by the words of its mask: 64 logits are compared at a time, and what comes
//! out are bits, as the mask has them. The first pass finds the best allowed token, and the second
//! those above a floor. The sampler would keep nothing from below it, so what it draws from the rest
//! is the same token with the same probability, bit for bit.
use crate::vocab::bits;

/// The logits for the bits of one word of a mask.
const BLOCK: usize = 64;
/// Logits compared by one loop that becomes vector instructions.
const LANES: usize = 16;
/// The best token weighs 1 and comes first. What weighs less than this changes no sum of 1 and more
/// in double precision: it is a quarter of the last place, and less than a half is rounded away.
const NO_WEIGHT: f64 = 1.0 / (1u64 << 54) as f64;

/// The tokens of a row that a mask allows and that a sampler may draw, by number.
///
/// The sampler is that of `sparkplug_core::sampler`: a token weighs `exp(logit/T − best/T)`, and
/// `min_p` keeps those that weigh as much. The list has every token that is kept, and maybe a few
/// that just miss it, which the sampler drops. So it is for the sampler what the whole row is, and
/// `top_k`, `top_p`, the draw and the probabilities come out the same.
///
/// It keeps its memory from one row to the next.
#[derive(Debug, Clone, Default)]
pub struct Candidates {
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

impl Candidates {
    pub fn new() -> Candidates {
        Candidates::default()
    }

    /// Finds the candidates of a row, in place of those found before. Returns whether there are
    /// any: there are none if the mask is empty, or if no allowed logit is a number above −∞.
    ///
    /// At temperature 0, and at one so small that `best/T` is no number any more, only the best token
    /// is a candidate, the first of them if several are as good. With `min_p` 0 the sampler keeps all
    /// tokens, and those are left out that weigh too little to change a sum in double precision.
    ///
    /// # Panics
    /// If the mask does not have a word for every 64 logits.
    #[must_use]
    pub fn find(&mut self, logits: &[f32], mask: &[u64], temperature: f32, min_p: f32) -> bool {
        assert_eq!(mask.len(), logits.len().div_ceil(BLOCK), "words of a mask");
        self.tokens.clear();
        self.logits.clear();
        let (mut best, mut most) = (None, f32::NEG_INFINITY);
        blocks(logits, mask, |first, block, word| {
            for bit in bits(places(block, |logit| logit > most) & word) {
                let logit = block[bit as usize];
                if logit > most {
                    (best, most) = (Some(first + bit), logit);
                }
            }
        });
        let Some(best) = best else { return false };
        if let Some(floor) = floor(most, temperature, min_p) {
            blocks(logits, mask, |first, block, word| {
                for bit in bits(places(block, |logit| logit >= floor) & word) {
                    self.tokens.push(first + bit);
                    self.logits.push(block[bit as usize]);
                }
            });
        } else {
            self.tokens.push(best);
            self.logits.push(most);
        }
        true
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The tokens, ascending.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The logit of each of the [`tokens`](Self::tokens). As a row of its own it can be given to a
    /// sampler that takes whole rows; what that returns is the place of a token here.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// The tokens with their logits.
    pub fn iter(&self) -> impl Iterator<Item = (u32, f32)> + Clone + '_ {
        self.tokens.iter().copied().zip(self.logits.iter().copied())
    }
}

/// A logit below which no token weighs `min_p`, or none if only the best one counts.
///
/// The sampler divides, subtracts and compares in single precision, so what it takes for the
/// weight of a token is off by some 2⁻²⁴ of the numbers it works with, which are as large as
/// `best/T`. The margin is several times that, and a thousandth in any case.
fn floor(best: f32, temperature: f32, min_p: f32) -> Option<f32> {
    let most = (best / temperature) as f64;
    if temperature <= 0.0 || !most.is_finite() || min_p.is_nan() {
        return None;
    }
    let least = (min_p as f64).clamp(NO_WEIGHT, 1.0).ln();
    let margin = 1e-3 + 1e-6 * (most.abs() - least);
    // Rounding keeps the order, so a logit that is not below the product is not below this.
    Some(((most + least - margin) * temperature as f64) as f32)
}

/// Calls `look` with every word of the mask that allows something, with the logits for its bits and
/// the token of the first one.
fn blocks(logits: &[f32], mask: &[u64], mut look: impl FnMut(u32, &[f32; BLOCK], u64)) {
    const SOME: usize = 8;
    for (i, (logits, words)) in logits.chunks(SOME * BLOCK).zip(mask.chunks(SOME)).enumerate() {
        if words.iter().fold(0, |any, word| any | word) == 0 {
            continue;
        }
        for (j, (logits, word)) in logits.chunks(BLOCK).zip(words).enumerate().filter(|(_, (_, word))| **word != 0) {
            let first = ((i * SOME + j) * BLOCK) as u32;
            if let Ok(block) = logits.try_into() {
                look(first, block, *word);
            } else {
                // The last ones may be fewer. What is not a number is no candidate.
                let mut block = [f32::NAN; BLOCK];
                block[..logits.len()].copy_from_slice(logits);
                look(first, &block, *word);
            }
        }
    }
}

/// Where the logits are for which `is` holds, as bits.
#[inline]
fn places(block: &[f32; BLOCK], is: impl Fn(f32) -> bool) -> u64 {
    let mut places = 0;
    for (i, some) in block.chunks_exact(LANES).enumerate() {
        let mut bits = [0u16; LANES];
        for (place, (bit, logit)) in bits.iter_mut().zip(some).enumerate() {
            *bit = if is(*logit) { 1 << place } else { 0 };
        }
        places |= (bits.iter().fold(0, |all, bit| all | bit) as u64) << (i * LANES);
    }
    places
}

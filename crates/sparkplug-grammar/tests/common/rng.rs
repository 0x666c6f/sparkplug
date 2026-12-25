#![allow(dead_code)]

/// SplitMix64: the tests are the same on every run.
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    /// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
    pub fn setting(name: &str, default: usize) -> usize {
        std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
    }

    pub fn seed(of: u64) -> Rng {
        Rng(of + 1000 * Self::setting("GRAMMAR_SEED", 0) as u64)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// True once in `n`.
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    pub fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len())]
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

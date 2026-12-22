//! The constants of the n-gram hash.
//!
//! The reference derives them from the vocabulary, the size of the table and a seed; checkpoints
//! store them beside the table too. They say which row stands for an n-gram, so a constant that is
//! off by one reads the rows of other n-grams and nothing fails: [`super::check`] holds the stored
//! ones to these.

/// One head per hash: head `h` owns `head_rows[h]` rows of the table, from `head_offsets[h]` on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHash {
    /// By distance from the current token: what a token's id is multiplied by.
    pub multipliers: Vec<u64>,
    /// Distinct primes, so that n-grams which collide in one head do not in the next.
    pub head_rows: Vec<u64>,
    pub head_offsets: Vec<u64>,
}

impl NgramHash {
    /// The constants of a model's first n-gram layer, for n-grams of up to `max_n` tokens. (The
    /// reference seeds a second layer differently and goes on to the next primes; no released model
    /// has one, and [`super::Config`] refuses it.)
    pub fn derive(vocab: u64, max_n: u64, heads: u64, rows_from: u64, seed: u64) -> NgramHash {
        // A product `id · multiplier` stays below 2⁶³: the reference computes in signed integers.
        let half = (i64::MAX as u64 / vocab.max(1) / 2).max(1);
        let multipliers = (1..=max_n).map(|i| 2 * (splitmix64(seed.wrapping_add(GAMMA.wrapping_mul(i))) % half) + 1).collect();
        let head_rows: Vec<u64> = (rows_from..).filter(|&n| is_prime(n)).take(heads as usize).collect();
        let head_offsets = head_rows.iter().scan(0, |at, n| Some(std::mem::replace(at, *at + n))).collect();
        NgramHash { multipliers, head_rows, head_offsets }
    }

    /// Rows of every head together.
    pub fn rows(&self) -> u64 {
        self.head_rows.iter().sum()
    }
}

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(x: u64) -> u64 {
    let x = x.wrapping_add(GAMMA);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn is_prime(n: u64) -> bool {
    n >= 2 && (n == 2 || n % 2 == 1) && (3..).step_by(2).take_while(|d| d * d <= n).all(|d| n % d != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The constants Qwen4-35B-A3B's checkpoint stores (revision `c93e56b8`), read from its shards.
    #[test]
    fn the_released_constants() {
        let h = NgramHash::derive(248_320, 3, 16, 10_000_000, 1234);
        assert_eq!(h.multipliers, [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
        let rows = [19, 79, 103, 121, 139, 141, 169, 189, 223, 229, 247, 253, 261, 271, 303, 339].map(|r| 10_000_000 + r);
        assert_eq!(h.head_rows, rows);
        let mut at = 0;
        for (o, n) in h.head_offsets.iter().zip(rows) {
            assert_eq!(*o, at);
            at += n;
        }
        assert_eq!((h.head_offsets[1], h.head_offsets[15], h.rows()), (10_000_019, 150_002_747, 160_003_086));
    }

    #[test]
    fn primes() {
        let found: Vec<u64> = (0..60).filter(|&n| is_prime(n)).collect();
        assert_eq!(found, [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]);
        assert!(!is_prime(3161 * 3163) && is_prime(3163));
    }
}

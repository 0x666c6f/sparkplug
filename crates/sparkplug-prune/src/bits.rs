//! Bit sets over the hidden axis of an FFN. One 64-bit word per 64 hidden units: the same block
//! the W25 rotation works on and two 32-column scale groups of the INT4 and MXFP4 formats.
use crate::error::{PruneError, Result};

/// Hidden units per mask word (and per active-index block).
pub const BLOCK: usize = 64;

/// A plain bit set of `len` bits in little-endian 64-bit words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bits {
    len: usize,
    words: Vec<u64>,
}

impl Bits {
    pub fn zeros(len: usize) -> Bits {
        Bits { len, words: vec![0; len.div_ceil(BLOCK)] }
    }

    pub fn ones(len: usize) -> Bits {
        let mut b = Bits { len, words: vec![u64::MAX; len.div_ceil(BLOCK)] };
        b.trim();
        b
    }

    /// Builds from words; bits at or beyond `len` must be clear.
    pub fn from_words(len: usize, words: Vec<u64>) -> Result<Bits> {
        if words.len() != len.div_ceil(BLOCK) {
            return Err(PruneError::invalid(format!("{} mask words for {len} bits", words.len())));
        }
        let b = Bits { len, words };
        if b.tail_bits() != 0 {
            return Err(PruneError::invalid(format!("mask bits set beyond bit {len}")));
        }
        Ok(b)
    }

    fn tail_bits(&self) -> u64 {
        match (self.len % BLOCK, self.words.last()) {
            (0, _) | (_, None) => 0,
            (r, Some(&w)) => w >> r,
        }
    }

    fn trim(&mut self) {
        let r = self.len % BLOCK;
        if r != 0 {
            if let Some(w) = self.words.last_mut() {
                *w &= (1u64 << r) - 1;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        debug_assert!(i < self.len);
        (self.words[i / BLOCK] >> (i % BLOCK)) & 1 == 1
    }

    #[inline]
    pub fn set(&mut self, i: usize, v: bool) {
        assert!(i < self.len, "bit {i} of {}", self.len);
        let m = 1u64 << (i % BLOCK);
        if v {
            self.words[i / BLOCK] |= m;
        } else {
            self.words[i / BLOCK] &= !m;
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Indices of the set bits, ascending.
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut rest = w;
            std::iter::from_fn(move || {
                if rest == 0 {
                    return None;
                }
                let bit = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                Some(wi * BLOCK + bit)
            })
        })
    }

    /// True if every bit of `[start, start + n)` is set.
    pub fn all_in(&self, start: usize, n: usize) -> bool {
        (start..start + n).all(|i| self.get(i))
    }

    /// True if any bit of `[start, start + n)` is set.
    pub fn any_in(&self, start: usize, n: usize) -> bool {
        (start..start + n).any(|i| self.get(i))
    }

    pub fn not(&self) -> Bits {
        let mut b = Bits { len: self.len, words: self.words.iter().map(|w| !w).collect() };
        b.trim();
        b
    }

    pub fn and(&self, other: &Bits) -> Bits {
        assert_eq!(self.len, other.len);
        Bits { len: self.len, words: self.words.iter().zip(&other.words).map(|(a, b)| a & b).collect() }
    }

    pub fn or(&self, other: &Bits) -> Bits {
        assert_eq!(self.len, other.len);
        Bits { len: self.len, words: self.words.iter().zip(&other.words).map(|(a, b)| a | b).collect() }
    }
}

/// Which hidden units of one expert are kept: bit `j` set means unit `j` is **live**.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveMask(Bits);

impl LiveMask {
    pub fn all_live(hidden: usize) -> LiveMask {
        LiveMask(Bits::ones(hidden))
    }

    pub fn none_live(hidden: usize) -> LiveMask {
        LiveMask(Bits::zeros(hidden))
    }

    /// The complement of a set of dead units.
    pub fn from_dead(dead: &Bits) -> LiveMask {
        LiveMask(dead.not())
    }

    pub fn from_live(live: Bits) -> LiveMask {
        LiveMask(live)
    }

    pub fn from_words(hidden: usize, words: Vec<u64>) -> Result<LiveMask> {
        Ok(LiveMask(Bits::from_words(hidden, words)?))
    }

    /// From the indices of the dead units.
    pub fn from_dead_indices(hidden: usize, dead: impl IntoIterator<Item = usize>) -> LiveMask {
        let mut b = Bits::ones(hidden);
        for j in dead {
            b.set(j, false);
        }
        LiveMask(b)
    }

    pub fn hidden(&self) -> usize {
        self.0.len()
    }

    pub fn bits(&self) -> &Bits {
        &self.0
    }

    pub fn words(&self) -> &[u64] {
        self.0.words()
    }

    #[inline]
    pub fn is_live(&self, j: usize) -> bool {
        self.0.get(j)
    }

    pub fn set_live(&mut self, j: usize, live: bool) {
        self.0.set(j, live);
    }

    pub fn n_live(&self) -> usize {
        self.0.count_ones()
    }

    pub fn n_dead(&self) -> usize {
        self.hidden() - self.n_live()
    }

    pub fn is_dense(&self) -> bool {
        self.n_dead() == 0
    }

    /// Live unit indices, ascending: compact row `r` holds unit `iter_live().nth(r)`.
    pub fn iter_live(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter_ones()
    }

    pub fn iter_dead(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.hidden()).filter(move |&j| !self.is_live(j))
    }

    /// Makes every unit of a `granule`-sized group live if any unit of it is, so that units are
    /// only ever dropped a whole group at a time. `hidden` must be a multiple of `granule`.
    pub fn close_over_groups(&self, granule: usize) -> LiveMask {
        assert!(granule > 0 && self.hidden() % granule == 0, "hidden {} is not a multiple of {granule}", self.hidden());
        let mut out = self.clone();
        for g in 0..self.hidden() / granule {
            if self.0.any_in(g * granule, granule) {
                for j in g * granule..(g + 1) * granule {
                    out.0.set(j, true);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_basic_operations() {
        let mut b = Bits::zeros(130);
        assert_eq!(b.words().len(), 3);
        for i in [0, 63, 64, 129] {
            b.set(i, true);
        }
        assert_eq!(b.count_ones(), 4);
        assert_eq!(b.iter_ones().collect::<Vec<_>>(), vec![0, 63, 64, 129]);
        assert!(b.get(63) && !b.get(62));
        let n = b.not();
        assert_eq!(n.count_ones(), 126);
        assert_eq!(n.words()[2] >> 2, 0, "the tail stays clear");
        assert_eq!(b.and(&n).count_ones(), 0);
        assert_eq!(b.or(&n), Bits::ones(130));
        assert!(b.any_in(60, 4) && !b.any_in(1, 62) && Bits::ones(130).all_in(100, 30));
    }

    #[test]
    fn from_words_rejects_wrong_length_and_tail_bits() {
        assert!(Bits::from_words(64, vec![1]).is_ok());
        assert!(Bits::from_words(65, vec![1]).is_err());
        assert!(Bits::from_words(70, vec![0, 1 << 6]).is_err(), "bit 70 is out of range");
        assert!(Bits::from_words(70, vec![0, 1 << 5]).is_ok());
    }

    #[test]
    fn live_mask_counts_and_order() {
        let m = LiveMask::from_dead_indices(200, [3, 64, 199]);
        assert_eq!((m.n_live(), m.n_dead()), (197, 3));
        assert!(!m.is_live(64) && m.is_live(65) && !m.is_dense());
        assert_eq!(m.iter_dead().collect::<Vec<_>>(), vec![3, 64, 199]);
        let live: Vec<usize> = m.iter_live().collect();
        assert_eq!(live.len(), 197);
        assert!(live.windows(2).all(|w| w[0] < w[1]));
        assert!(LiveMask::all_live(200).is_dense());
        assert_eq!(LiveMask::none_live(128).n_live(), 0);
    }

    #[test]
    fn closing_over_groups_revives_partial_groups_only() {
        // Group 0 (units 0..32) fully dead, group 1 has one live unit, groups 2 and 3 are live.
        let dead: Vec<usize> = (0..32).chain(32..63).collect();
        let m = LiveMask::from_dead_indices(128, dead);
        let c = m.close_over_groups(32);
        assert!((0..32).all(|j| !c.is_live(j)), "a fully dead group stays dead");
        assert!((32..128).all(|j| c.is_live(j)), "a partly dead group is revived");
        assert_eq!(m.close_over_groups(1), m);
    }
}

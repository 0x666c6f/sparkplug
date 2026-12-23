//! A fixed-capacity max-heap: the frontier of every best-first search in the crate. It is given
//! its capacity once and never grows, so a search allocates nothing.

/// A frontier entry: the largest `key` comes out first, equal keys in increasing `tie`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Entry {
    pub key: f32,
    pub tie: u32,
    pub a: u32,
    pub b: u32,
    pub aux: f32,
}

#[inline]
fn before(x: &Entry, y: &Entry) -> bool {
    x.key > y.key || (x.key == y.key && x.tie < y.tie)
}

#[derive(Debug, Clone)]
pub(crate) struct Frontier {
    heap: Vec<Entry>,
    cap: usize,
}

impl Frontier {
    pub fn with_capacity(cap: usize) -> Self {
        Frontier { heap: Vec::with_capacity(cap), cap }
    }

    pub fn clear(&mut self) {
        self.heap.clear();
    }

    pub fn bytes(&self) -> usize {
        self.cap * std::mem::size_of::<Entry>()
    }

    /// Adds an entry; `false` when the frontier is full. A key that is not a number counts as 0.
    pub fn push(&mut self, mut e: Entry) -> bool {
        if self.heap.len() == self.cap {
            return false;
        }
        if e.key.is_nan() {
            e.key = 0.0;
        }
        self.heap.push(e);
        let mut i = self.heap.len() - 1;
        while i > 0 {
            let up = (i - 1) / 2;
            if !before(&self.heap[i], &self.heap[up]) {
                break;
            }
            self.heap.swap(i, up);
            i = up;
        }
        true
    }

    pub fn pop(&mut self) -> Option<Entry> {
        let n = self.heap.len();
        if n == 0 {
            return None;
        }
        self.heap.swap(0, n - 1);
        let top = self.heap.pop();
        let n = n - 1;
        let mut i = 0;
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut best = i;
            if l < n && before(&self.heap[l], &self.heap[best]) {
                best = l;
            }
            if r < n && before(&self.heap[r], &self.heap[best]) {
                best = r;
            }
            if best == i {
                break;
            }
            self.heap.swap(i, best);
            i = best;
        }
        top
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_come_out_by_key_then_by_tie() {
        let mut f = Frontier::with_capacity(8);
        let mut rng = crate::rng::SplitMix64(3);
        let mut want = vec![];
        for tie in 0..8u32 {
            let key = (rng.below(4) as f32) * 0.25;
            assert!(f.push(Entry { key, tie, a: tie, b: 0, aux: 0.0 }));
            want.push((key, tie));
        }
        assert!(!f.push(Entry { key: 9.0, tie: 9, a: 0, b: 0, aux: 0.0 }), "a full frontier refuses");
        want.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then(x.1.cmp(&y.1)));
        let got: Vec<(f32, u32)> = std::iter::from_fn(|| f.pop()).map(|e| (e.key, e.tie)).collect();
        assert_eq!(got, want);
        assert!(f.pop().is_none());
    }

    /// A best-first search takes entries out while it puts others in: at every moment the one that comes
    /// out is the first of a sorted list.
    #[test]
    fn a_search_gets_the_best_entry_there_is_at_every_moment() {
        let mut rng = crate::rng::SplitMix64(17);
        let mut f = Frontier::with_capacity(40);
        let mut model: Vec<(f32, u32)> = vec![];
        let (mut refused, mut empty) = (0, 0);
        for tie in 0..20_000u32 {
            // Now it fills up, now it runs dry.
            if rng.below(8) < if tie / 500 % 2 == 0 { 5 } else { 3 } {
                // Few keys, so that ties abound, and some that are no number.
                let key = if rng.below(16) == 0 { f32::NAN } else { rng.below(6) as f32 / 5.0 };
                let taken = f.push(Entry { key, tie, a: tie, b: 0, aux: 0.0 });
                assert_eq!(taken, model.len() < 40);
                refused += u32::from(!taken);
                if taken {
                    model.push((if key.is_nan() { 0.0 } else { key }, tie));
                }
            } else {
                let best = (0..model.len()).reduce(|b, i| if model[i].0 > model[b].0 || (model[i].0 == model[b].0 && model[i].1 < model[b].1) { i } else { b });
                empty += u32::from(best.is_none());
                assert_eq!(f.pop().map(|e| (e.key, e.tie)), best.map(|b| model.swap_remove(b)));
            }
        }
        assert!(refused > 100 && empty > 100, "full {refused} times, empty {empty} times");
    }
}

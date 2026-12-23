//! The Viterbi search of the encoder, laid out so that a compiler can vectorize it.
//!
//! The recursion is that of [`crate::trellis`]. When the window moves on by `a` bits after a weight, the `2^a` states
//! that differ in their low `a` bits only have the same successors. Such a **group** needs one number, the cost of the
//! cheapest path into it, and a weight `x` turns the costs of the groups before it into those of the groups after it:
//!
//! ```text
//! costs'[g] = min over c < 2^a of  costs[s mod groups] + (code[s] − x)²    where s = g · 2^a + c
//! ```
//!
//! That is a difference, a square, a sum and a minimum for each of the `2^L` states of a weight, and nearly all the work
//! of a conversion. Three things let it run at the speed of this arithmetic, and none of them changes a bit of the result:
//!
//! - **The forward pass notes no back pointers.** To note where a minimum lies, and not only how small it is, would take
//!   two more instructions per state. The pass keeps the costs before every few weights instead.
//! - **The traceback runs the recursion again, on a cone.** The states that lead to one group within those few weights are
//!   neighbours, 256 at most. From one kept row of costs back to the one before it, the traceback repeats the same
//!   operations on the same numbers for these states alone, and notes where the minima lie.
//! - **The states are dealt into rows.** The `c`-th states of 32 neighbouring groups lie side by side, and so do the costs
//!   they start from. One loop computes 32 groups and reads two places in memory, in order.
//!
//! | µs per weight, tail-biting in two passes, 1.5 to 4.0 bits | this search | back pointers, states in order |
//! |---|---|---|
//! | `L` = 16, a fast core of a Spark (Cortex-X925) | 9.9 to 12.8 | 38.6 to 52.0 |
//! | `L` = 16, a slow core (Cortex-A725) | 28.8 to 32.1 | 94 to 131 |
//! | `L` = 14, a fast core | 2.2 to 2.7 | 9.4 to 13.1 |
//!
//! `[MEASURED: one thread, 2026-12-23]`; `cargo bench -p sparkplug-exl3` times 2.5 bits.
use crate::trellis::TrellisSpec;

/// Groups that one loop computes side by side.
const ROW: usize = 32;
type Row = [f32; ROW];

/// The most states of a weight in a cone: `2^(L/2)` at 16 state bits.
const CONE: usize = 256;
/// The most weights a cone spans, [`every`]: 16 state bits at one bit per weight.
const SPAN: usize = 8;

/// Weights from one kept row of costs to the next: as many as move the window by half its width, or one. A cone of the
/// traceback then has about `2^(L/2)` states, next to nothing beside the `2^L` of every weight.
fn every(spec: &TrellisSpec) -> usize {
    (spec.l_bits / spec.half_bits).max(1) as usize
}

/// The search for the cheapest path through one code, with its buffers.
#[derive(Debug, Clone)]
pub(crate) struct Viterbi {
    spec: TrellisSpec,
    /// The value of every state, in the unit of the weights.
    code: Vec<f32>,
    /// The code dealt into rows for groups of `2^⌊h/2⌋` states and, at an odd rate, for groups of `2^⌈h/2⌉`.
    dealt_code: Vec<Vec<Row>>,
    /// The cost of the cheapest path into every group. Fewer groups than a row has places repeat themselves.
    costs: Vec<Row>,
    /// The same costs, dealt as the code of the next weight is.
    dealt_costs: Vec<Row>,
    /// The costs before every so many weights ([`every`]), [`Self::stride`] places each.
    kept: Vec<f32>,
}

impl Viterbi {
    /// The search for `spec`, a code that [`TrellisSpec::new`] accepts, whose state `s` has the value `code[s]`.
    pub fn new(spec: TrellisSpec, code: Vec<f32>) -> Self {
        let (low, high) = (spec.half_bits / 2, spec.half_bits.div_ceil(2));
        let most_groups = code.len() >> low;
        let rows = most_groups.div_ceil(ROW).max(1 << high);
        Viterbi {
            spec,
            dealt_code: (low..=high).map(|a| dealt(&code, a)).collect(),
            code,
            costs: vec![[0.0; ROW]; rows],
            dealt_costs: vec![[0.0; ROW]; rows],
            kept: vec![0.0; spec.seq_len.div_ceil(every(&spec)) * most_groups],
        }
    }

    /// The value of every state.
    pub fn code(&self) -> &[f32] {
        &self.code
    }

    /// The most groups a weight can start from: the places of a kept row.
    fn stride(&self) -> usize {
        self.code.len() >> (self.spec.half_bits / 2)
    }

    /// Groups that the states of weight `i` start from. The bit stream is circular: before the first weight comes the last.
    fn groups_before(&self, i: usize) -> usize {
        self.code.len() >> self.spec.advance(if i == 0 { self.spec.seq_len - 1 } else { i - 1 })
    }

    /// Finds the cheapest path for the weights `x` of a sequence, writes its states from weight `from` on to `path` and
    /// returns its cost. What `path` holds before weight `from` means nothing.
    ///
    /// `shared = None` leaves both ends open; `Some(o)` forces the low bits of the first state and the high bits of the
    /// last state to `o`, which closes the bit stream. Ties go to the lowest state, so the result does not depend on the
    /// platform. Where every path costs more than FP32 can hold the cost is infinite, and `path` means nothing.
    pub fn search(&mut self, x: &[f32], shared: Option<u32>, from: usize, path: &mut [u32]) -> f32 {
        debug_assert_eq!((x.len(), path.len()), (self.spec.seq_len, self.spec.seq_len));
        let (every, stride) = (every(&self.spec), self.stride());
        let mut groups = self.groups_before(0);
        for (g, cost) in self.costs.as_flattened_mut().iter_mut().enumerate() {
            *cost = match shared {
                Some(o) if g & (groups - 1) != o as usize => f32::INFINITY,
                _ => 0.0,
            };
        }
        for (i, &xi) in x.iter().enumerate() {
            if i % every == 0 && i + every > from {
                self.kept[i / every * stride..][..groups].copy_from_slice(&self.costs.as_flattened()[..groups]);
            }
            let a = self.spec.advance(i);
            let step = match a {
                1 => step::<2>,
                2 => step::<4>,
                3 => step::<8>,
                4 => step::<16>,
                5 => step::<32>,
                6 => step::<64>,
                7 => step::<128>,
                _ => step::<256>,
            };
            step(&self.dealt_code[(a - self.spec.half_bits / 2) as usize], xi, groups, &mut self.costs, &mut self.dealt_costs);
            groups = self.code.len() >> a;
        }
        let ends = &self.costs.as_flattened()[..groups];
        let end = match shared {
            Some(o) => o as usize,
            None => (1..groups).fold(0, |least, g| if ends[g] < ends[least] { g } else { least }),
        };
        let cost = ends[end];
        self.trace(x, end, from, path);
        cost
    }

    /// Follows the cheapest path into `group`, a group after the last weight, back to weight `from`.
    fn trace(&self, x: &[f32], mut group: usize, from: usize, path: &mut [u32]) {
        let (spec, every) = (self.spec, every(&self.spec));
        let mut end = x.len();
        while end > from {
            let start = (end - 1) / every * every;
            // The states of weight `i` in the cone of `group`, a group after weight `end − 1`: `count(i)` from `first(i)` on.
            let count = |i: usize| 1usize << (spec.offset(end) - spec.offset(i));
            let first = |i: usize| group * count(i) % self.code.len();
            let groups = self.groups_before(start);
            let kept = &self.kept[start / every * self.stride()..][..groups];
            let mut costs = [0.0; CONE];
            for (j, cost) in costs[..count(start)].iter_mut().enumerate() {
                *cost = kept[(first(start) + j) % groups];
            }
            let mut back = [[0u8; CONE]; SPAN];
            for i in start..end {
                let of_group = 1usize << spec.advance(i);
                for (g, code) in self.code[first(i)..][..count(i)].chunks_exact(of_group).enumerate() {
                    let (mut least, mut at) = (f32::INFINITY, 0);
                    for (c, &code) in code.iter().enumerate() {
                        let cost = cost_after(costs[g * of_group + c], code, x[i]);
                        if cost < least {
                            (least, at) = (cost, c);
                        }
                    }
                    costs[g] = least;
                    back[i - start][g] = at as u8;
                }
            }
            // The place of the path among the states of the cone.
            let mut j = 0;
            for i in (start..end).rev() {
                j = j << spec.advance(i) | back[i - start][j] as usize;
                path[i] = (first(i) + j) as u32;
            }
            group = path[start] as usize % groups;
            end = start;
        }
    }
}

/// What a path that costs `before` costs once it goes on to a state of the value `code` at a weight `x`. Both passes ask
/// here: the traceback decides as the forward pass did because it has the same FP32 numbers.
#[inline]
fn cost_after(before: f32, code: f32, x: f32) -> f32 {
    let d = code - x;
    before + d * d
}

/// Replaces the costs of the `groups` groups before a weight `x` by those of the groups after it, of `R` states each.
fn step<const R: usize>(dealt_code: &[Row], x: f32, groups: usize, costs: &mut [Row], dealt_costs: &mut [Row]) {
    // A block is `R` rows. In a small trellis its states start from fewer groups than it has places.
    let rows = groups.div_ceil(ROW);
    for r in rows..R {
        costs[r] = costs[r % rows];
    }
    let dealt_costs = &mut dealt_costs[..rows.max(R)];
    deal::<R>(costs, dealt_costs);
    for ((after, code), before) in costs.iter_mut().zip(blocks::<R>(dealt_code)).zip(blocks::<R>(dealt_costs).cycle()) {
        least(after, code, before, x);
    }
}

/// The least cost of a row of groups, each over its `R` states.
fn least<const R: usize>(after: &mut Row, code: &[Row; R], before: &[Row; R], x: f32) {
    for (w, after) in after.iter_mut().enumerate() {
        let cost = |c: usize| cost_after(before[c][w], code[c][w], x);
        *after = (1..R).fold(cost(0), |least, c| least.min(cost(c)));
    }
}

/// The blocks of `R` rows that `rows` consists of.
fn blocks<const R: usize>(rows: &[Row]) -> impl Iterator<Item = &[Row; R]> + Clone {
    rows.chunks_exact(R).map(|block| block.try_into().expect("a chunk of R rows"))
}

/// Deals every block of `from` to the `R` rows of a block of `to`, as cards are dealt: `to[c][w] = from[w · R + c]`.
fn deal<const R: usize>(from: &[Row], to: &mut [Row]) {
    for (from, to) in blocks::<R>(from).zip(to.chunks_exact_mut(R)) {
        let from = from.as_flattened();
        if R <= 4 {
            // Few rows are faster dealt group by group: LLVM makes paired loads and stores of it, and `ld4` of four rows.
            let to: &mut [Row; R] = to.try_into().expect("a chunk of R rows");
            for (w, group) in from.chunks_exact(R).enumerate() {
                for (row, &cost) in to.iter_mut().zip(group) {
                    row[w] = cost;
                }
            }
        } else {
            for (c, row) in to.iter_mut().enumerate() {
                for (w, cost) in row.iter_mut().enumerate() {
                    *cost = from[w * R + c];
                }
            }
        }
    }
}

/// The value of every state, dealt for groups of `2^a`. Fewer states than a block has places repeat themselves.
fn dealt(code: &[f32], a: u32) -> Vec<Row> {
    let of_group = 1usize << a;
    let state = |r: usize, w: usize| (r / of_group * ROW + w) * of_group + r % of_group;
    (0..code.len().div_ceil(ROW).max(of_group)).map(|r| std::array::from_fn(|w| code[state(r, w) % code.len()])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::Codebook;
    use crate::synth::gaussian;
    use rayon::prelude::*;
    use std::ops::RangeInclusive;

    /// The first of the least costs: ties go to the lowest state.
    fn least_of(costs: impl Iterator<Item = (usize, f32)>) -> (usize, f32) {
        costs.fold((0, f32::INFINITY), |least, next| if next.1 < least.1 { next } else { least })
    }

    /// The recursion as [`crate::trellis`] states it, state by state and with a back pointer for every group: the path and its cost.
    fn textbook(spec: &TrellisSpec, code: &[f32], x: &[f32], shared: Option<u32>) -> (Vec<u32>, f32) {
        let last = spec.seq_len - 1;
        let low_part = |s: usize, a: u32| s & ((code.len() >> a) - 1);
        let square = |s: usize, i: usize| (code[s] - x[i]) * (code[s] - x[i]);
        let starts = |s: usize| shared.is_none_or(|o| low_part(s, spec.advance(last)) == o as usize);
        let ends = |s: usize| shared.is_none_or(|o| s >> spec.advance(last) == o as usize);
        let mut costs: Vec<f32> = (0..code.len()).map(|s| if starts(s) { square(s, 0) } else { f32::INFINITY }).collect();
        let mut back = Vec::new();
        for i in 1..=last {
            let a = spec.advance(i - 1);
            let groups: Vec<(usize, f32)> = costs.chunks_exact(1 << a).map(|states| least_of(states.iter().copied().enumerate())).collect();
            costs = (0..code.len()).map(|s| groups[low_part(s, a)].1 + square(s, i)).collect();
            back.push(groups);
        }
        let (mut s, cost) = least_of(costs.into_iter().enumerate().filter(|&(s, _)| ends(s)));
        let mut path = vec![s as u32];
        for (i, groups) in back.iter().enumerate().rev() {
            let group = low_part(s, spec.advance(i));
            s = group << spec.advance(i) | groups[group].0;
            path.push(s as u32);
        }
        path.reverse();
        (path, cost)
    }

    fn viterbi(spec: TrellisSpec) -> Viterbi {
        let code = spec.codebook.table(spec.l_bits);
        Viterbi::new(spec, code.raw.iter().map(|&v| v / code.rms).collect())
    }

    /// Every code of these state widths, lengths and codebooks that [`TrellisSpec::new`] accepts, at every rate.
    fn codes(l_bits: RangeInclusive<u32>, lengths: &[usize], codebooks: &[Codebook]) -> Vec<TrellisSpec> {
        let mut codes = Vec::new();
        for l in l_bits {
            for h in 2..=16 {
                for &t in lengths {
                    codes.extend(codebooks.iter().filter_map(|&codebook| TrellisSpec::new(l, h, t, codebook).ok()));
                }
            }
        }
        codes
    }

    /// Open and closed, the search returns the path and the cost of the textbook, bit by bit.
    fn compare(spec: TrellisSpec, x: &[f32]) {
        let mut viterbi = viterbi(spec);
        let groups = viterbi.groups_before(0) as u32;
        for shared in [None, Some(0), Some(groups / 3), Some(groups - 1)] {
            let (want, want_cost) = textbook(&spec, viterbi.code(), x, shared);
            let mut path = vec![0; spec.seq_len];
            let cost = viterbi.search(x, shared, 0, &mut path);
            assert_eq!((&path, cost.to_bits()), (&want, want_cost.to_bits()), "{spec:?}, shared {shared:?}");
        }
    }

    #[test]
    fn the_search_is_the_textbook_recursion_to_the_last_bit() {
        // Trellises with fewer groups than a row has places, with as many and with more; lengths that are a multiple of the
        // distance between kept rows, and others. The rounded weights and the zeros are full of ties.
        let codes = codes(2..=10, &[4, 12, 16, 48, 100], &[Codebook::Inst3, Codebook::Mad1]);
        assert_eq!(codes.len(), 2 * (22 + 24 + 93 + 93 + 24), "an odd rate needs a multiple of 16 weights");
        codes.into_par_iter().for_each(|spec| {
            let x = gaussian(spec.l_bits as u64 * 100 + spec.half_bits as u64, spec.seq_len);
            compare(spec, &x);
            compare(spec, &x.iter().map(|v| v.round()).collect::<Vec<f32>>());
            compare(spec, &vec![0.0; spec.seq_len]);
        });
    }

    #[test]
    fn the_search_is_the_textbook_recursion_at_every_state_width_up_to_16() {
        let codes = codes(11..=16, &[32], &[Codebook::Inst3]);
        assert_eq!(codes.len(), 6 * 15);
        codes.into_par_iter().for_each(|spec| compare(spec, &gaussian(spec.half_bits as u64, spec.seq_len)));
    }

    #[test]
    fn a_search_can_stop_at_a_weight_on_its_way_back() {
        for h in [3, 4, 7, 8] {
            let spec = TrellisSpec::new(9, h, 64, Codebook::Inst3).unwrap();
            let x = gaussian(h as u64, 64);
            let mut whole = vec![0; 64];
            viterbi(spec).search(&x, None, 0, &mut whole);
            for from in 0..64 {
                // A search of its own: a row that it does not keep is not there from an earlier one.
                let mut path = vec![u32::MAX; 64];
                viterbi(spec).search(&x, None, from, &mut path);
                assert_eq!(path[from..], whole[from..], "h {h}, from weight {from}");
            }
        }
    }

    #[test]
    fn a_cone_fits_its_buffers() {
        for spec in codes(2..=16, &[256], &[Codebook::Inst3]) {
            let weights = every(&spec);
            let bits = (0..256 - weights).map(|i| spec.offset(i + weights) - spec.offset(i)).max().unwrap();
            assert!(weights <= SPAN && 1 << bits <= CONE.min(1 << spec.l_bits), "{spec:?}: {weights} weights, {bits} bits");
        }
    }

    #[test]
    fn dealing_costs_and_dealing_the_code_are_one_order() {
        fn check<const R: usize>() {
            let values: Vec<f32> = (0..3 * R * ROW).map(|v| v as f32).collect();
            let rows: Vec<Row> = values.chunks_exact(ROW).map(|row| row.try_into().unwrap()).collect();
            let mut to = vec![[0.0; ROW]; rows.len()];
            deal::<R>(&rows, &mut to);
            assert_eq!(to, dealt(&values, R.ilog2()), "{R} rows");
            assert_eq!((to[0][1], to[1][0], to[R][0]), (R as f32, 1.0, (R * ROW) as f32), "{R} rows");
        }
        check::<2>();
        check::<4>();
        check::<8>();
        check::<16>();
        check::<256>();
    }
}

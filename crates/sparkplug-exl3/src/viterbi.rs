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
//! of a conversion. Four things let it run at the speed of this arithmetic, and none of them changes a bit of the result:
//!
//! - **The forward pass notes no back pointers.** To note where a minimum lies, and not only how small it is, would take
//!   two more instructions per state. The pass keeps the costs before every few weights instead, and writes them where
//!   they are kept: nothing is copied.
//! - **The traceback runs the recursion again, on a cone.** The states that lead to one group within those few weights are
//!   neighbours, 256 at most. From one kept row of costs back to the one before it, the traceback repeats the same
//!   operations on the same numbers for these states alone, and notes where the minima lie.
//! - **The states are dealt into vectors.** The `c`-th states of four neighbouring groups are one vector, and so are the
//!   costs they start from: a vector unit computes four groups at a time.
//! - **The code lies in the order in which it is read.** Groups that lie `groups / 2^a` apart start from the same costs.
//!   All of them are computed before the next few: these costs are dealt once, into a buffer the first cache holds, and
//!   the code, which it does not hold, is one stream from its first value to its last.
//!
//! | µs per weight, tail-biting in two passes, 1.5 to 4.0 bits | this search | back pointers, states in order |
//! |---|---|---|
//! | `L` = 16, a fast core of a Spark (Cortex-X925) | 7.9 to 8.6 | 38.6 to 52.0 |
//! | `L` = 16, a slow core (Cortex-A725) | 26.3 to 28.1 | 94 to 131 |
//! | `L` = 14, a fast core | 2.0 to 2.1 | 9.4 to 13.1 |
//!
//! `[MEASURED: one thread, 2026-12-23]`; `cargo bench -p sparkplug-exl3 --bench hot_loops` times every rate.
use crate::trellis::TrellisSpec;

/// Groups computed side by side: the FP32 numbers of a NEON or an SSE register.
const LANES: usize = 4;
type Lanes = [f32; LANES];

/// The most states of a weight in a cone: `2^(L/2)` at 16 state bits.
const CONE: usize = 256;
/// The most weights a cone spans, [`every`]: 16 state bits at one bit per weight.
const SPAN: usize = 8;

/// Weights from one kept row of costs to the next: as many as move the window by half its width, or one. A cone of the
/// traceback then has about `2^(L/2)` states, next to nothing beside the `2^L` of every weight.
fn every(spec: &TrellisSpec) -> usize {
    (spec.l_bits / spec.half_bits).max(1) as usize
}

/// How a weight after which the window moves by `a` bits turns the costs before it into those after it.
#[derive(Debug, Clone)]
struct Step {
    /// The value of every state, in the order in which `run` reads them.
    code: Vec<Lanes>,
    /// Costs that `run` reads. A small trellis has fewer groups than are computed at once: they repeat themselves then.
    before: usize,
    /// Costs that `run` writes: one for every group, or a few turns of them.
    after: usize,
    run: fn(&[Lanes], f32, &[f32], &mut [f32]),
}

impl Step {
    fn new(spec: &TrellisSpec, code: &[f32], a: u32) -> Self {
        // How many vectors of groups are computed at once is measured: as many as LLVM unrolls into plain vector code.
        match a {
            1 => Self::with::<2, 4>(spec, code),
            2 => Self::with::<4, 2>(spec, code),
            3 => Self::with::<8, 2>(spec, code),
            4 => Self::with::<16, 2>(spec, code),
            5 => Self::with::<32, 1>(spec, code),
            6 => Self::with::<64, 1>(spec, code),
            7 => Self::with::<128, 1>(spec, code),
            _ => Self::with::<256, 1>(spec, code),
        }
    }

    /// The step for groups of `R` states, `N` vectors of them at once.
    fn with<const R: usize, const N: usize>(spec: &TrellisSpec, code: &[f32]) -> Self {
        // The shifts of two neighbouring weights add up to `h`, at an odd rate too: this is the shift before the weight.
        let groups = code.len() >> (spec.half_bits - R.ilog2());
        let before = groups.max(LANES * R * N);
        let (after, far) = (code.len().max(before) / R, before / R);
        let vector = |g: usize, c: usize| -> Lanes { std::array::from_fn(|lane| code[((g + lane) * R + c) & (code.len() - 1)]) };
        // The loops of `run`, one for one.
        let mut in_order = Vec::with_capacity(after * R / LANES);
        for first in (0..far).step_by(LANES * N) {
            for sharing in (first..after).step_by(far) {
                for g in (sharing..sharing + LANES * N).step_by(LANES) {
                    in_order.extend((0..R).map(|c| vector(g, c)));
                }
            }
        }
        Step { code: in_order, before, after, run: run::<R, N> }
    }
}

/// The costs `after` a weight `x`, of groups of `R` states each, from the costs `before` it.
fn run<const R: usize, const N: usize>(code: &[Lanes], x: f32, before: &[f32], after: &mut [f32]) {
    // Groups this far apart start from the same costs.
    let far = before.len() / R;
    let sharing = after.len() / far;
    let mut dealt = [[[0.0; LANES]; R]; N];
    for ((i, before), code) in before.chunks_exact(LANES * R * N).enumerate().zip(code.chunks_exact(sharing * R * N)) {
        deal(before, &mut dealt);
        for (after, code) in after.chunks_exact_mut(far).zip(code.chunks_exact(R * N)) {
            let after = &mut after[i * LANES * N..][..LANES * N];
            for ((after, code), before) in after.chunks_exact_mut(LANES).zip(code.chunks_exact(R)).zip(&dealt) {
                let cost = |c: usize| -> Lanes { std::array::from_fn(|lane| cost_after(before[c][lane], code[c][lane], x)) };
                let least = (1..R).fold(cost(0), |least, c| {
                    let cost = cost(c);
                    std::array::from_fn(|lane| least[lane].min(cost[lane]))
                });
                after.copy_from_slice(&least);
            }
        }
    }
}

/// Deals costs as the code is dealt: `to[v][c][lane]` is that of the `c`-th state of group `4 · v + lane`.
fn deal<const R: usize, const N: usize>(from: &[f32], to: &mut [[Lanes; R]; N]) {
    for (from, to) in from.chunks_exact(LANES * R).zip(to) {
        for (lane, group) in from.chunks_exact(R).enumerate() {
            for (vector, &cost) in to.iter_mut().zip(group) {
                vector[lane] = cost;
            }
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

/// Two different rows of `width` places each, the first one to read and the second one to write.
fn two_rows(rows: &mut [f32], width: usize, read: usize, write: usize) -> (&[f32], &mut [f32]) {
    let (low, high) = rows.split_at_mut(read.max(write) * width);
    if read < write {
        (&low[read * width..][..width], &mut high[..width])
    } else {
        (&high[..width], &mut low[write * width..][..width])
    }
}

/// The search for the cheapest path through one code, with its buffers.
#[derive(Debug, Clone)]
pub(crate) struct Viterbi {
    spec: TrellisSpec,
    /// The value of every state, in the unit of the weights.
    code: Vec<f32>,
    /// The steps for a shift by `⌊h/2⌋` bits and, at an odd rate, by `⌈h/2⌉`.
    steps: Vec<Step>,
    /// Costs of the cheapest path into every group, in rows of [`Self::width`] places: those before every so many weights
    /// ([`every`]), which the traceback starts from, then two rows for the weights between them.
    rows: Vec<f32>,
    width: usize,
}

impl Viterbi {
    /// The search for `spec`, a code that [`TrellisSpec::new`] accepts, whose state `s` has the value `code[s]`.
    pub fn new(spec: TrellisSpec, code: Vec<f32>) -> Self {
        let steps: Vec<Step> = (spec.half_bits / 2..=spec.half_bits.div_ceil(2)).map(|a| Step::new(&spec, &code, a)).collect();
        let width = steps.iter().map(|step| step.before).max().expect("a rate has a shift");
        Viterbi { spec, code, steps, rows: vec![0.0; (spec.seq_len.div_ceil(every(&spec)) + 2) * width], width }
    }

    /// The value of every state.
    pub fn code(&self) -> &[f32] {
        &self.code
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
        let (spec, width, every) = (self.spec, self.width, every(&self.spec));
        // Where the costs before weight `i` go: into a row of their own if the traceback comes back to them.
        let row = |i: usize| if i % every == 0 && i < x.len() && i + every > from { i / every } else { x.len().div_ceil(every) + i % 2 };
        let groups = self.groups_before(0);
        for (g, cost) in self.rows[row(0) * width..][..width].iter_mut().enumerate() {
            *cost = match shared {
                Some(o) if g & (groups - 1) != o as usize => f32::INFINITY,
                _ => 0.0,
            };
        }
        let step = |i: usize| &self.steps[(spec.advance(i) - spec.half_bits / 2) as usize];
        for (i, &xi) in x.iter().enumerate() {
            let (before, after) = two_rows(&mut self.rows, width, row(i), row(i + 1));
            (step(i).run)(&step(i).code, xi, &before[..step(i).before], &mut after[..step(i).after]);
            let groups = self.code.len() >> spec.advance(i);
            for g in groups..step(i + 1).before {
                after[g] = after[g - groups];
            }
        }
        let groups = self.groups_before(x.len());
        let ends = &self.rows[row(x.len()) * width..][..groups];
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
        // The costs and the back pointers of one cone. Each cone writes them before it reads them.
        let (mut costs, mut back) = ([0.0; CONE], [[0u8; CONE]; SPAN]);
        let mut end = x.len();
        while end > from {
            let start = (end - 1) / every * every;
            // The states of weight `i` in the cone of `group`, a group after weight `end − 1`: `count(i)` from `first(i)` on.
            let count = |i: usize| 1usize << (spec.offset(end) - spec.offset(i));
            let first = |i: usize| (group * count(i)) & (self.code.len() - 1);
            let groups = self.groups_before(start);
            let kept = &self.rows[start / every * self.width..][..groups];
            for (j, cost) in costs[..count(start)].iter_mut().enumerate() {
                *cost = kept[(first(start) + j) & (groups - 1)];
            }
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
            group = path[start] as usize & (groups - 1);
            end = start;
        }
    }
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

    /// One step against its definition. The costs a small trellis starts from repeat themselves; those it ends with do too.
    #[test]
    fn a_step_finds_the_cheapest_state_of_every_group() {
        for spec in codes(2..=12, &[16], &[Codebook::Inst3]) {
            let code = gaussian(spec.l_bits as u64, 1 << spec.l_bits);
            for a in [spec.half_bits / 2, spec.half_bits.div_ceil(2)] {
                let step = Step::new(&spec, &code, a);
                let costs: Vec<f32> = gaussian(spec.half_bits as u64, code.len() >> (spec.half_bits - a)).iter().map(|c| c.abs()).collect();
                let before: Vec<f32> = costs.iter().copied().cycle().take(step.before).collect();
                let mut after = vec![f32::NAN; step.after];
                (step.run)(&step.code, 0.5, &before, &mut after);
                assert!(after.len() >= code.len() >> a, "{spec:?}, a shift of {a}: every group has its cost");
                for (g, cost) in after.iter().enumerate() {
                    let states = (0..1 << a).map(|c| (g << a | c) % code.len());
                    let want = states.map(|s| cost_after(costs[s % costs.len()], code[s], 0.5)).fold(f32::INFINITY, f32::min);
                    assert_eq!(cost.to_bits(), want.to_bits(), "{spec:?}, a shift of {a}: group {g}");
                }
            }
        }
    }
}

//! Qwen Sparse Attention (QSA): gated attention over the tokens an index picks.
//!
//! The index is a small attention of its own that stops at the scores. Every group of four
//! consecutive tokens has one key; a query scores each complete group and attends to the best of them
//! up to a budget of tokens (2,048 in the released model), and to the tokens after the last complete
//! group whatever they score, which are not counted against the budget:
//!
//! ```text
//! key of a group    rotate(norm(mean of k over its tokens), position of its first token)
//! score             Σ over 4 heads of relu(rotate(norm(q_h), position) · key) / √dim
//! ```
//!
//! The attention itself is GQA with normalised queries and keys, RoPE on the first quarter of a
//! head, and a sigmoid gate on its output. With a context within the budget it attends to
//! everything.
//!
//! The heads that turn, q, k and the index's, are held in the order an artifact and a slot have their
//! elements in (`partial_rotation_order`), not the checkpoint's: sums in f32 depend on it.
use std::ops::Range;

use sparkplug_core::backend_v3::Elem;
use sparkplug_core::error::ArchError;
use sparkplug_core::layouts::partial_rotation_order;
use sparkplug_core::numerics::sigmoid;

use super::math::{dot, held, matvec, rms_norm, softmax, Rotation};
use super::{Config, Loader};

/// The positions one query attends to.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Selection {
    /// The groups the index picked, in ascending order.
    pub groups: Vec<usize>,
    /// The tokens after the last complete group, the query's own included.
    pub tail: Range<usize>,
}

impl Selection {
    /// The best `budget / group` of the complete groups among the first `seen` tokens. A sum of
    /// ReLUs is exactly zero for many groups, so equal scores are common: the older group wins, the
    /// one rule transformers writes down (`select_topk_indices(deterministic=True)`; what it runs by
    /// default leaves their order open, as vLLM and SGLang do).
    pub fn best(scores: &[f32], seen: usize, group: usize, budget: usize) -> Selection {
        let complete = seen / group;
        let mut groups: Vec<usize> = (0..complete).collect();
        groups.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        groups.truncate(budget / group);
        groups.sort_unstable();
        Selection { groups, tail: complete * group..seen }
    }

    pub fn positions(&self, group: usize) -> impl Iterator<Item = usize> + '_ {
        self.groups.iter().flat_map(move |g| g * group..(g + 1) * group).chain(self.tail.clone())
    }
}

/// The index of one block.
pub struct SparseIndex {
    rows: Elem,
    heads: usize,
    dim: usize,
    group: usize,
    budget: usize,
    eps: f32,
    rotation: Rotation,
    /// The rows of the query heads, then those of the key.
    input: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct IndexState {
    /// A key per complete group.
    pub keys: Vec<f32>,
    /// `k` of the tokens after the last complete group. A key is the norm of a mean, so it cannot be
    /// taken apart again: going back into a group needs these ([`super::Checkpoint`]).
    pub open: Vec<f32>,
}

impl SparseIndex {
    fn load(c: &Config, w: &mut Loader) -> Result<SparseIndex, ArchError> {
        let (a, i) = (&c.attention, &c.attention.index);
        let order = partial_rotation_order(i.dim, a.rotary_dim);
        Ok(SparseIndex {
            rows: w.rows,
            heads: i.heads,
            dim: i.dim,
            group: i.group,
            budget: i.budget,
            eps: c.eps,
            rotation: Rotation::new(a.rope_theta, a.rotary_dim).of_heads(i.dim),
            input: turning(w.get("index.input", &[(i.heads + 1) * i.dim, c.dim])?, c.dim, i.heads + 1, &order),
            q_norm: turning(w.get("index.q_norm", &[i.dim])?, 1, 1, &order),
            k_norm: turning(w.get("index.k_norm", &[i.dim])?, 1, 1, &order),
        })
    }

    /// Takes in the token at `position` and says which positions it attends to. A group is visible to
    /// the token that completes it.
    pub fn step(&self, st: &mut IndexState, position: usize, x: &[f32]) -> Selection {
        let e = self.rows;
        let mut q = held(e, matvec(e, &self.input, x));
        st.open.extend(q.split_off(self.heads * self.dim));
        if st.open.len() == self.group * self.dim {
            let mean: Vec<f32> = (0..self.dim).map(|i| st.open.iter().skip(i).step_by(self.dim).sum::<f32>() / self.group as f32).collect();
            let mut key = rms_norm(e, &mean, &self.k_norm, self.dim, self.eps);
            self.rotation.apply(&mut key, position + 1 - self.group);
            st.keys.extend(held(e, key));
            st.open.clear();
        }
        Selection::best(&self.scores(st, position, &q), position + 1, self.group, self.budget)
    }

    /// What the query heads `q` at `position` make of every complete group.
    fn scores(&self, st: &IndexState, position: usize, q: &[f32]) -> Vec<f32> {
        let mut q = rms_norm(self.rows, q, &self.q_norm, self.dim, self.eps);
        q.chunks_exact_mut(self.dim).for_each(|head| self.rotation.apply(head, position));
        let scale = (self.dim as f32).sqrt();
        let score = |key: &[f32]| q.chunks_exact(self.dim).map(|head| dot(self.rows, head, key).max(0.0)).sum::<f32>() / scale;
        st.keys.chunks_exact(self.dim).map(score).collect()
    }
}

/// Puts the rows, `width` values each, of the first `heads` heads of a matrix in this order.
fn turning(w: Vec<f32>, width: usize, heads: usize, order: &[usize]) -> Vec<f32> {
    let mut ordered = w.clone();
    for (h, head) in ordered.chunks_exact_mut(order.len() * width).take(heads).enumerate() {
        for (row, element) in head.chunks_exact_mut(width).zip(order) {
            row.copy_from_slice(&w[(h * order.len() + element) * width..][..width]);
        }
    }
    ordered
}

pub struct SparseAttention {
    rows: Elem,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rotation: Rotation,
    /// The rows of the q heads, the k heads, the v heads, then of the gate, one per element of the
    /// output.
    input: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    output: Vec<f32>,
    pub index: SparseIndex,
}

#[derive(Debug, Clone, Default)]
pub struct SparseState {
    /// `kv_heads · head_dim` values of K and of V per position.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub index: IndexState,
    /// What the last token attended to.
    pub selected: Selection,
}

impl SparseAttention {
    pub(super) fn load(c: &Config, w: &mut Loader) -> Result<SparseAttention, ArchError> {
        let a = &c.attention;
        let (q, kv) = (a.q_heads * a.head_dim, a.kv_heads * a.head_dim);
        let order = partial_rotation_order(a.head_dim, a.rotary_dim);
        Ok(SparseAttention {
            rows: w.rows,
            q_heads: a.q_heads,
            kv_heads: a.kv_heads,
            head_dim: a.head_dim,
            eps: c.eps,
            rotation: Rotation::new(a.rope_theta, a.rotary_dim).of_heads(a.head_dim),
            input: turning(w.get("input", &[2 * q + 2 * kv, c.dim])?, c.dim, a.q_heads + a.kv_heads, &order),
            q_norm: turning(w.get("q_norm", &[a.head_dim])?, 1, 1, &order),
            k_norm: turning(w.get("k_norm", &[a.head_dim])?, 1, 1, &order),
            output: w.get("output", &[c.dim, q])?,
            index: SparseIndex::load(c, w)?,
        })
    }

    /// The mixer's output for the next token.
    pub fn step(&self, st: &mut SparseState, x: &[f32]) -> Vec<f32> {
        let (e, hd, kv) = (self.rows, self.head_dim, self.kv_heads * self.head_dim);
        let position = st.k.len() / kv;
        let mut q = held(e, matvec(e, &self.input, x));
        let gate = q.split_off(self.q_heads * hd + 2 * kv);
        let v = q.split_off(self.q_heads * hd + kv);
        let k = q.split_off(self.q_heads * hd);
        let place = |x: Vec<f32>, norm: &[f32]| {
            let mut x = rms_norm(e, &x, norm, hd, self.eps);
            x.chunks_exact_mut(hd).for_each(|head| self.rotation.apply(head, position));
            held(e, x)
        };
        let q = place(q, &self.q_norm);
        st.k.extend(place(k, &self.k_norm));
        st.v.extend(v);

        st.selected = self.index.step(&mut st.index, position, x);
        let seen: Vec<usize> = st.selected.positions(self.index.group).collect();
        // The model divides by the root, a device's K16 multiplies by its inverse.
        let root = (hd as f32).sqrt();
        let scale = |z: f32| if e == Elem::F32 { z / root } else { z * (1.0 / root) };
        let mut out = Vec::with_capacity(q.len());
        for (h, q) in q.chunks_exact(hd).enumerate() {
            let head = h * self.kv_heads / self.q_heads * hd;
            let at = |p: usize| p * kv + head..p * kv + head + hd;
            let scores: Vec<f32> = seen.iter().map(|&s| scale(dot(e, q, &st.k[at(s)]))).collect();
            let mut o = vec![0f32; hd];
            for (p, &s) in softmax(e, &scores).iter().zip(&seen) {
                o.iter_mut().zip(&st.v[at(s)]).for_each(|(o, v)| *o += p * v);
            }
            out.extend(o);
        }
        out.iter_mut().zip(gate).for_each(|(o, g)| *o *= sigmoid(g));
        held(e, matvec(e, &self.output, &held(e, out)))
    }

    /// Forgets the tokens from `position` on. `open` is the index's unfinished group at that position.
    pub(super) fn rewind(&self, st: &mut SparseState, position: usize, open: &[f32]) {
        let kv = self.kv_heads * self.head_dim;
        st.k.truncate(position * kv);
        st.v.truncate(position * kv);
        st.index.keys.truncate(position / self.index.group * self.index.dim);
        st.index.open = open.to_vec();
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::close;
    use super::*;

    /// Two query heads and a key of two elements, over groups of two tokens. Inputs are unit vectors:
    /// a matrix has a column per token.
    fn index(rotary: usize, tokens: usize) -> SparseIndex {
        SparseIndex {
            rows: Elem::F32,
            heads: 2,
            dim: 2,
            group: 2,
            budget: 2,
            eps: 1e-7,
            rotation: Rotation::new(1e4, rotary),
            input: vec![0.0; 6 * tokens],
            q_norm: vec![1.0; 2],
            k_norm: vec![1.0; 2],
        }
    }

    fn unit_vector(i: usize, n: usize) -> Vec<f32> {
        (0..n).map(|j| (i == j) as u8 as f32).collect()
    }

    #[test]
    fn a_key_is_the_norm_of_a_mean_turned_to_where_its_group_begins() {
        // Two elements that turn: by one radian a position.
        let mut x = index(2, 5);
        for (token, k) in [[2.0, 0.0], [0.0, 2.0], [4.0, 0.0], [0.0, 0.0], [1.0, 7.0]].iter().enumerate() {
            (x.input[4 * 5 + token], x.input[5 * 5 + token]) = (k[0], k[1]);
        }
        let mut st = IndexState::default();
        let mut seen = vec![];
        for p in 0..5 {
            seen.push(x.step(&mut st, p, &unit_vector(p, 5)));
        }
        // The means are [1, 1] and [2, 0], their norms [1, 1] and [√2, 0]; the second begins at 2.
        let r = 2f32.sqrt();
        close(&st.keys, &[1.0, 1.0, r * 2f32.cos(), r * 2f32.sin()]);
        close(&st.open, &[1.0, 7.0]);
        // A group is there for the token that completes it, and then competes with the others.
        let of = |groups: &[usize], tail: Range<usize>| Selection { groups: groups.to_vec(), tail };
        assert_eq!(seen, [of(&[], 0..1), of(&[0], 2..2), of(&[0], 2..3), of(&[0], 4..4), of(&[0], 4..5)]);
    }

    #[test]
    fn a_score_adds_what_the_heads_like_and_nothing_for_what_they_do_not() {
        let x = index(0, 1);
        let st = IndexState { keys: vec![1.0, 1.0, 2f32.sqrt(), 0.0, -1.0, 1.0], open: vec![] };
        // The queries are [√2, 0] and [0, −√2] after their norm; dot products over √2.
        close(&x.scores(&st, 0, &[3.0, 0.0, 0.0, -5.0]), &[1.0, 2f32.sqrt(), 0.0]);
        // The first head likes the first two, the other the third. All in all the second is best.
        close(&x.scores(&st, 0, &[3.0, 0.0, -1.0, 0.0]), &[1.0, 2f32.sqrt(), 1.0]);
        // Turned together, a query and a key have the score they had: one step from each other here.
        let x = index(2, 1);
        let turned = IndexState { keys: vec![2f32.sqrt() * 8f32.cos(), 2f32.sqrt() * 8f32.sin()], open: vec![] };
        close(&x.scores(&turned, 9, &[1.0, 0.0, -1.0, 0.0]), &[2f32.sqrt() * 1f32.cos()]);
    }

    /// Two q heads over one KV head and two tokens: the second token's output worked out by hand.
    #[test]
    fn two_tokens_through_the_attention_by_hand() {
        let mut a = SparseAttention {
            rows: Elem::F32,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 2,
            eps: 0.0,
            rotation: Rotation::new(1e4, 0),
            input: vec![0.0; 12 * 2],
            q_norm: vec![1.0; 2],
            k_norm: vec![1.0; 2],
            output: (0..4).flat_map(|i| unit_vector(i, 4)).collect(),
            index: index(0, 2),
        };
        let mut token = |t: usize, rows: [f32; 12]| rows.iter().enumerate().for_each(|(i, x)| a.input[i * 2 + t] = *x);
        // Two q heads, k, v, and a gate for each element of the output.
        token(0, [1.0, 0.0, 1.0, 0.0, 5.0, 0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0]);
        token(1, [3.0, 0.0, 7.0, 7.0, 0.0, 9.0, 30.0, 40.0, 0.0, 100.0, -100.0, 0.0]);
        let mut st = SparseState::default();
        // Alone, a token attends to itself; its gates are half open.
        close(&a.step(&mut st, &[1.0, 0.0]), &[5.0, 10.0, 5.0, 10.0]);
        // The first head looks for the first key ([√2, 0] each, over √2), the second for both alike.
        let p = 2f32.sqrt().exp() / (2f32.sqrt().exp() + 1.0);
        let y = a.step(&mut st, &[0.0, 1.0]);
        close(&y, &[(p * 10.0 + (1.0 - p) * 30.0) / 2.0, p * 20.0 + (1.0 - p) * 40.0, 0.0, 15.0]);
        assert_eq!(st.selected, Selection { groups: vec![0], tail: 2..2 });
        // A token the index leaves out is not looked at, however well its key fits.
        a.index.budget = 0;
        close(&a.step(&mut st, &[1.0, 0.0]), &[5.0, 10.0, 5.0, 10.0]);
        assert_eq!(st.selected, Selection { groups: vec![], tail: 2..3 });
    }
}

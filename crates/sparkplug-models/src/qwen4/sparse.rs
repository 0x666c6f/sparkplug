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
use std::ops::Range;

use sparkplug_core::error::ArchError;
use sparkplug_core::numerics::sigmoid;

use super::math::{dot, matvec, rms_norm, softmax, Rotation};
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
    keys: Vec<f32>,
    /// `k` of the tokens after the last complete group. A key is the norm of a mean, so it cannot be
    /// taken apart again: going back into a group needs these ([`super::Checkpoint`]).
    pub(super) open: Vec<f32>,
}

impl SparseIndex {
    fn load(c: &Config, w: &mut Loader) -> Result<SparseIndex, ArchError> {
        let (a, i) = (&c.attention, &c.attention.index);
        Ok(SparseIndex {
            heads: i.heads,
            dim: i.dim,
            group: i.group,
            budget: i.budget,
            eps: c.eps,
            rotation: Rotation::new(a.rope_theta, a.rotary_dim),
            input: w.get("index.input", &[(i.heads + 1) * i.dim, c.dim])?,
            q_norm: w.get("index.q_norm", &[i.dim])?,
            k_norm: w.get("index.k_norm", &[i.dim])?,
        })
    }

    /// Takes in the token at `position` and says which positions it attends to. A group is visible to
    /// the token that completes it.
    pub fn step(&self, st: &mut IndexState, position: usize, x: &[f32]) -> Selection {
        let mut q = matvec(&self.input, x);
        st.open.extend(q.split_off(self.heads * self.dim));
        if st.open.len() == self.group * self.dim {
            let mean: Vec<f32> = (0..self.dim).map(|i| st.open.iter().skip(i).step_by(self.dim).sum::<f32>() / self.group as f32).collect();
            let mut key = rms_norm(&mean, &self.k_norm, self.dim, self.eps);
            self.rotation.apply(&mut key, position + 1 - self.group);
            st.keys.extend(key);
            st.open.clear();
        }
        let mut q = rms_norm(&q, &self.q_norm, self.dim, self.eps);
        q.chunks_exact_mut(self.dim).for_each(|head| self.rotation.apply(head, position));
        let scale = (self.dim as f32).sqrt();
        let score = |key: &[f32]| q.chunks_exact(self.dim).map(|head| dot(head, key).max(0.0)).sum::<f32>() / scale;
        let scores: Vec<f32> = st.keys.chunks_exact(self.dim).map(score).collect();
        Selection::best(&scores, position + 1, self.group, self.budget)
    }
}

pub struct SparseAttention {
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
    k: Vec<f32>,
    v: Vec<f32>,
    pub index: IndexState,
    /// What the last token attended to.
    pub selected: Selection,
}

impl SparseAttention {
    pub(super) fn load(c: &Config, w: &mut Loader) -> Result<SparseAttention, ArchError> {
        let a = &c.attention;
        let (q, kv) = (a.q_heads * a.head_dim, a.kv_heads * a.head_dim);
        Ok(SparseAttention {
            q_heads: a.q_heads,
            kv_heads: a.kv_heads,
            head_dim: a.head_dim,
            eps: c.eps,
            rotation: Rotation::new(a.rope_theta, a.rotary_dim),
            input: w.get("input", &[2 * q + 2 * kv, c.dim])?,
            q_norm: w.get("q_norm", &[a.head_dim])?,
            k_norm: w.get("k_norm", &[a.head_dim])?,
            output: w.get("output", &[c.dim, q])?,
            index: SparseIndex::load(c, w)?,
        })
    }

    /// The mixer's output for the next token.
    pub fn step(&self, st: &mut SparseState, x: &[f32]) -> Vec<f32> {
        let (hd, kv) = (self.head_dim, self.kv_heads * self.head_dim);
        let position = st.k.len() / kv;
        let mut q = matvec(&self.input, x);
        let gate = q.split_off(self.q_heads * hd + 2 * kv);
        let v = q.split_off(self.q_heads * hd + kv);
        let k = q.split_off(self.q_heads * hd);
        let place = |x: Vec<f32>, norm: &[f32]| {
            let mut x = rms_norm(&x, norm, hd, self.eps);
            x.chunks_exact_mut(hd).for_each(|head| self.rotation.apply(head, position));
            x
        };
        let q = place(q, &self.q_norm);
        st.k.extend(place(k, &self.k_norm));
        st.v.extend(v);

        st.selected = self.index.step(&mut st.index, position, x);
        let seen: Vec<usize> = st.selected.positions(self.index.group).collect();
        let mut out = Vec::with_capacity(q.len());
        for (h, q) in q.chunks_exact(hd).enumerate() {
            let head = h * self.kv_heads / self.q_heads * hd;
            let at = |p: usize| p * kv + head..p * kv + head + hd;
            let scores: Vec<f32> = seen.iter().map(|&s| dot(q, &st.k[at(s)]) / (hd as f32).sqrt()).collect();
            let mut o = vec![0f32; hd];
            for (p, &s) in softmax(&scores).iter().zip(&seen) {
                o.iter_mut().zip(&st.v[at(s)]).for_each(|(o, v)| *o += p * v);
            }
            out.extend(o);
        }
        out.iter_mut().zip(gate).for_each(|(o, g)| *o *= sigmoid(g));
        matvec(&self.output, &out)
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

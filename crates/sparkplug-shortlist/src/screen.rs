//! Stage 1, the screen: a cheap score for every vocabulary row with a proven distance to the
//! exact logit (docs/V2_SHORTLIST_QUANT.md §2.1 and §2.2).
//!
//! A screen stores, per row, an approximation and a few **radii**: norms of what the
//! approximation leaves out, computed when the screen is built. A step computes a few **gauges**
//! from the final hidden vector, norms again, and the Cauchy–Schwarz inequality gives
//! `|logit − score| ≤ Σ radius · gauge`. Three screens and a way to compose them:
//!
//! - [`QuantizedScreen`]: `b`-bit codes with one scale per row, or any decoded matrix (the trellis
//!   code of ADR-010 comes in through [`crate::trellis`]). One radius `‖w − q‖`, one gauge `‖h‖`.
//! - [`LowRankScreen`]: the coordinates of every row in a small basis at FP16, exact up to their
//!   rounding, plus optional codes for the rest of the row. The gauge of the codes is the norm of
//!   the hidden vector *outside* the basis, so a basis that holds most of the hidden vector's
//!   energy shrinks every radius product by that share.
//! - [`ExactRows`]: rows kept at full precision, radius 0: a hot tier.
//! - [`TieredScreen`]: one screen per range of rows. With token ids in frequency order this is a
//!   frequency-tiered screen: more bits where the competition for the top is.
//!
//! The radii bound the rows one by one: any row may be off by its whole radius, but not all of them
//! at once. A **joint radius** bounds them together, `‖logits − scores‖₂ ≤ Σ joint radius · gauge`,
//! with the largest singular value of what is left out in place of the norm of one row. It is a
//! number per screen, costs a pass over the head when it is built ([`crate::spectral`]) and nothing
//! per step. The argmax has no use for it, where one wrong row is enough; the normalizer of a
//! sampler, a sum over the vocabulary, lives on it ([`crate::tail`]).
use std::ops::Range;

use rayon::prelude::*;
use sparkplug_core::numerics::round_f16;
use sparkplug_exl3::synth::normal_at;

use crate::fp::{dot, larger, norm, norm_up, reach, unit_scale, up_f32, widen, MAX_LEN, SLACK};
use crate::head::ExactHead;
use crate::spectral::operator_norm_up;
use crate::ShortlistError;

/// Stage 1 of the two-stage head.
pub trait Screen: Send + Sync {
    /// Vocabulary rows the screen covers.
    fn vocab(&self) -> usize;
    fn dim(&self) -> usize;
    fn name(&self) -> String;
    /// Bytes one step streams to score every row: codes, scales, radii, and the basis if there is one.
    fn bytes_per_step(&self) -> u64;
    /// Writes, for every row `i`, a score and a radius with `|S_i − score[i]| ≤ radius[i]`, where
    /// `S_i` is [`ExactHead::sum`] of row `i` of the head the screen was built from and `h` is the
    /// widened final hidden vector. A row it has no bound for gets an infinite radius; a score or a
    /// radius that is not a number, or a negative radius, is taken for that, too.
    fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]);
    /// The joint radius: a bound of `‖S − score‖₂` over all rows, for the scores [`Screen::bounds`]
    /// writes for the same `h`. Infinite for a screen that knows none, which is always true; what is
    /// negative or not a number is taken for that, too.
    fn joint_radius(&self, h: &[f64]) -> f64 {
        let _ = h;
        f64::INFINITY
    }
    /// Refuses a head whose rows from `first` on are not those the screen was built from. Its bounds say
    /// nothing about other rows, and a certificate made with them would prove a wrong token. A screen
    /// that does not remember its rows cannot refuse any.
    fn check_source(&self, head: &ExactHead, first: usize) -> Result<(), ShortlistError> {
        let _ = (head, first);
        Ok(())
    }
}

/// Level spacing of the uniform quantizer with the least error on a unit Gaussian, by bits (Max, 1960).
const GAUSS_STEP: [f64; 8] = [1.596, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308];
/// Spacings tried per row, as multiples of the Gaussian one.
const STEP_SEARCH: [f64; 7] = [0.6, 0.72, 0.85, 1.0, 1.18, 1.4, 1.7];
/// The largest finite FP16 value.
const F16_MAX: f64 = 65_504.0;

/// The code of `w`, as the integer its unit is multiplied by. Up to 4 bits the levels are the odd
/// multiples of the unit (no level at zero, all `2^bits` codes used); above, the multiples up to
/// `±(2^(bits−1) − 1)`.
fn numerator(w: f64, unit: f64, bits: u32) -> i8 {
    if bits <= 4 {
        let half = 1i32 << (bits - 1);
        (2 * ((w / (2.0 * unit)).floor() as i32).clamp(-half, half - 1) + 1) as i8
    } else {
        let top = (1i32 << (bits - 1)) - 1;
        ((w / unit).round() as i32).clamp(-top, top) as i8
    }
}

/// Codes one row at `bits` bits and returns its unit, an FP16 value: the row is `code · unit`.
/// The unit is the best of [`STEP_SEARCH`] by squared error; 0 for a row that cannot be coded.
fn quantize_row<T: Copy + Into<f64>>(w: &[T], bits: u32, codes: &mut [i8]) -> f32 {
    let mean_square = w.iter().map(|&v| v.into() * v.into()).sum::<f64>() / w.len() as f64;
    let spacing = GAUSS_STEP[bits as usize - 1] * mean_square.sqrt() * if bits <= 4 { 0.5 } else { 1.0 };
    let mut best = (f64::INFINITY, 0f32);
    for multiple in STEP_SEARCH {
        let unit = round_f16((spacing * multiple).min(F16_MAX) as f32);
        if !(unit > 0.0 && unit.is_finite()) {
            continue;
        }
        let error: f64 = w.iter().map(|&v| (v.into() - numerator(v.into(), unit as f64, bits) as f64 * unit as f64).powi(2)).sum();
        if error < best.0 {
            best = (error, unit);
        }
    }
    let unit = best.1;
    if unit > 0.0 {
        codes.iter_mut().zip(w).for_each(|(c, &v)| *c = numerator(v.into(), unit as f64, bits));
    } else {
        codes.fill(0);
    }
    unit
}

fn check_bits(bits: u32) -> Result<(), ShortlistError> {
    if (1..=8).contains(&bits) {
        Ok(())
    } else {
        Err(ShortlistError::Screen(format!("{bits} bits per weight is outside 1..=8")))
    }
}

fn check_rows(head: &ExactHead, rows: &Range<usize>) -> Result<(), ShortlistError> {
    if rows.start < rows.end && rows.end <= head.vocab() {
        Ok(())
    } else {
        Err(ShortlistError::Shape(format!("rows {rows:?} of a head of {} rows", head.vocab())))
    }
}

/// Whether the `rows` rows of `head` from `first` on are those of dimension `dim` whose digest was `source` when a screen was built from them.
fn check_source(head: &ExactHead, first: usize, rows: usize, dim: usize, source: u64) -> Result<(), ShortlistError> {
    let rows = first..first.saturating_add(rows);
    check_rows(head, &rows)?;
    if head.dim() != dim {
        return Err(ShortlistError::Shape(format!("a screen of dimension {dim} and a head of {}", head.dim())));
    }
    if head.digest(rows.clone()) != source {
        return Err(ShortlistError::Screen(format!("rows {rows:?} of the head are not those the screen was built from")));
    }
    Ok(())
}

/// Bytes of `dim` codes of `bits` bits, packed.
fn packed(dim: usize, bits: u32) -> u64 {
    (dim as u64 * bits as u64).div_ceil(8)
}

#[derive(Debug, Clone, PartialEq)]
enum Stored {
    /// `codes[i][k] · unit[i]`.
    Codes { codes: Vec<i8>, unit: Vec<f32> },
    /// The approximation itself, as a decoder would hand it to the kernel.
    Decoded(Vec<f32>),
}

/// A quantized copy of the head: score `q_i · h`, radius `‖w_i − q_i‖ · ‖h‖`, and with
/// [`QuantizedScreen::with_joint_radius`] the joint radius `σ(W − Q) · ‖h‖`.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedScreen {
    /// The row of the head the first row of the screen is.
    first: usize,
    rows: usize,
    dim: usize,
    /// The digest of these rows of the head.
    source: u64,
    stored: Stored,
    /// `‖w_i − q_i‖` plus the slack of the two sums, rounded up.
    radius: Vec<f32>,
    /// The largest singular value of `W − Q` plus the same slack over all rows; infinite until it is asked for.
    joint: f64,
    bytes: u64,
    name: String,
    relative_error: f64,
}

/// `(‖w − q‖², ‖w‖², ‖q‖²)` of one row.
fn row_sums(w: &[f32], q: impl Iterator<Item = f64>) -> (f64, f64, f64) {
    w.iter().zip(q).fold((0.0, 0.0, 0.0), |acc, (&w, q)| {
        let w = w as f64;
        (acc.0 + (w - q) * (w - q), acc.1 + w * w, acc.2 + q * q)
    })
}

/// The stored radius of a row with these sums: the error norm and [`SLACK`] of both operands.
fn row_radius((error, w, q): (f64, f64, f64)) -> f32 {
    up_f32((error.sqrt() + SLACK * (w.sqrt() + q.sqrt())) * (1.0 + SLACK))
}

impl QuantizedScreen {
    /// `bits`-bit codes and one FP16 scale per row, for every row of `head`.
    pub fn uniform(head: &ExactHead, bits: u32) -> Result<Self, ShortlistError> {
        Self::uniform_rows(head, 0..head.vocab(), bits)
    }

    /// The same for a range of rows: a tier of a [`TieredScreen`].
    pub fn uniform_rows(head: &ExactHead, rows: Range<usize>, bits: u32) -> Result<Self, ShortlistError> {
        check_bits(bits)?;
        check_rows(head, &rows)?;
        let dim = head.dim();
        let mut codes = vec![0i8; rows.len() * dim];
        let per_row: Vec<(f32, (f64, f64, f64))> = codes
            .par_chunks_exact_mut(dim)
            .enumerate()
            .map(|(i, codes)| {
                let w = head.row(rows.start + i);
                let unit = quantize_row(w, bits, codes);
                (unit, row_sums(w, codes.iter().map(|&c| c as f64 * unit as f64)))
            })
            .collect();
        let bytes = rows.len() as u64 * (packed(dim, bits) + 2 + 4);
        let name = format!("uniform {bits}-bit");
        Ok(Self::assemble(head, rows, Stored::Codes { codes, unit: per_row.iter().map(|r| r.0).collect() }, per_row.iter().map(|r| r.1), bytes, name))
    }

    /// The code of today's Q2 screen (WEIGHT_FORMAT.md §6.7) on the rows of `head`, with a radius:
    /// 2-bit codes and an FP16 step and offset per row and group of 64 columns, 2.5 bits per
    /// weight. A weight is rebuilt as `code · step + offset` at FP16. The search is the one of the
    /// converter: the lowest and the highest value of a group, each pulled towards the mean by
    /// 0.70, 0.85 or 1.00, the pair with the least squared error.
    ///
    /// K13 derives its screen from the INT4-g32 head, which is its exact head. Here the exact head
    /// is whatever `head` holds; the radius is measured against it either way.
    pub fn q2_g64(head: &ExactHead) -> Result<Self, ShortlistError> {
        const GROUP: usize = 64;
        const FACTORS: [f32; 3] = [0.70, 0.85, 1.00];
        let (rows, dim) = (head.vocab(), head.dim());
        if dim % GROUP != 0 {
            return Err(ShortlistError::Screen(format!("the Q2 code needs columns in groups of {GROUP}, not {dim}")));
        }
        let mut decoded = vec![0f32; rows * dim];
        decoded.par_chunks_exact_mut(GROUP).zip(head.values().par_chunks_exact(GROUP)).for_each(|(out, v)| {
            let low = v.iter().copied().fold(f32::INFINITY, f32::min);
            let high = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let center = v.iter().sum::<f32>() / GROUP as f32;
            let mut best = f32::INFINITY;
            let mut rebuilt = [0f32; GROUP];
            for lower in FACTORS {
                for upper in FACTORS {
                    let offset = round_f16(center + (low - center) * lower);
                    let step = round_f16((center + (high - center) * upper - offset) / 3.0);
                    let mut error = 0f32;
                    for (r, &x) in rebuilt.iter_mut().zip(v) {
                        let code = ((x - offset) / step.max(1e-12)).round_ties_even().clamp(0.0, 3.0);
                        *r = round_f16(code * step + offset);
                        error += (*r - x) * (*r - x);
                    }
                    if error < best {
                        best = error;
                        out.copy_from_slice(&rebuilt);
                    }
                }
            }
        });
        Self::from_decoded(head, 0..rows, decoded, (rows * dim) as u64 * 5 / 16, "Q2 g64, 2.5-bit (the code of K13)")
    }

    /// A screen from the decoded rows of any quantizer. `stored_bytes` is what that quantizer
    /// stores for these rows; the radii are added to it.
    pub fn from_decoded(head: &ExactHead, rows: Range<usize>, decoded: Vec<f32>, stored_bytes: u64, name: impl Into<String>) -> Result<Self, ShortlistError> {
        check_rows(head, &rows)?;
        let dim = head.dim();
        if decoded.len() != rows.len() * dim {
            return Err(ShortlistError::Shape(format!("{} decoded values for {} rows of {dim}", decoded.len(), rows.len())));
        }
        if decoded.par_iter().any(|v| !v.is_finite()) {
            return Err(ShortlistError::NonFinite);
        }
        let sums: Vec<(f64, f64, f64)> =
            decoded.par_chunks_exact(dim).enumerate().map(|(i, q)| row_sums(head.row(rows.start + i), q.iter().map(|&v| v as f64))).collect();
        let bytes = stored_bytes.saturating_add(4 * rows.len() as u64);
        Ok(Self::assemble(head, rows, Stored::Decoded(decoded), sums.into_iter(), bytes, name.into()))
    }

    fn assemble(head: &ExactHead, rows: Range<usize>, stored: Stored, sums: impl Iterator<Item = (f64, f64, f64)>, bytes: u64, name: String) -> Self {
        let mut radius = Vec::with_capacity(rows.len());
        let (mut error, mut energy) = (0.0, 0.0);
        for s in sums {
            radius.push(row_radius(s));
            error += s.0;
            energy += s.1;
        }
        let relative_error = if error > 0.0 { (error / energy).sqrt() } else { 0.0 };
        QuantizedScreen {
            first: rows.start,
            rows: rows.len(),
            dim: head.dim(),
            source: head.digest(rows),
            stored,
            radius,
            joint: f64::INFINITY,
            bytes,
            name,
            relative_error,
        }
    }

    /// The same screen with its joint radius, from the head it was built from.
    ///
    /// Takes a pass over the rows for the Gram matrix of what the codes leave out, `rows · dim² / 2`
    /// multiply-adds. A head with other rows is refused: their joint radius would be a false bound.
    pub fn with_joint_radius(mut self, head: &ExactHead) -> Result<Self, ShortlistError> {
        self.check_source(head, self.first)?;
        let sums: Vec<(f64, f64, f64)> = (0..self.rows)
            .into_par_iter()
            .map(|i| {
                let mut q = vec![0f64; self.dim];
                self.decode(i, &mut q);
                row_sums(head.row(self.first + i), q.into_iter())
            })
            .collect();
        let left_out = operator_norm_up(self.rows, self.dim, |i, out| {
            self.decode(i, out);
            out.iter_mut().zip(head.row(self.first + i)).for_each(|(e, &w)| *e = w as f64 - *e);
        });
        let (w, q) = sums.iter().fold((0.0, 0.0), |acc, s| (acc.0 + s.1, acc.1 + s.2));
        self.joint = (left_out + SLACK * (w.sqrt() + q.sqrt())) * (1.0 + SLACK);
        Ok(self)
    }

    /// Row `i` as the codes have it.
    fn decode(&self, i: usize, out: &mut [f64]) {
        let at = i * self.dim..(i + 1) * self.dim;
        match &self.stored {
            Stored::Codes { codes, unit } => out.iter_mut().zip(&codes[at]).for_each(|(o, &c)| *o = c as f64 * unit[i] as f64),
            Stored::Decoded(decoded) => out.iter_mut().zip(&decoded[at]).for_each(|(o, &v)| *o = v as f64),
        }
    }

    /// `‖h‖` as every radius of this screen is multiplied by it.
    fn gauge(h: &[f64]) -> f64 {
        norm_up(h) * (1.0 + SLACK)
    }

    /// `‖W − Q‖_F / ‖W‖_F`: the radius of a typical row as a share of its norm. 0 for a perfect copy alone, and
    /// infinite for any other of a head of zeros.
    pub fn relative_error(&self) -> f64 {
        self.relative_error
    }

    /// Stored bits per weight, scales and radii included.
    pub fn bits_per_weight(&self) -> f64 {
        self.bytes as f64 * 8.0 / (self.rows * self.dim) as f64
    }
}

impl Screen for QuantizedScreen {
    fn vocab(&self) -> usize {
        self.rows
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn bytes_per_step(&self) -> u64 {
        self.bytes
    }

    fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
        assert!(h.len() == self.dim && score.len() == self.rows && radius.len() == self.rows);
        let gauge = Self::gauge(h);
        radius.par_iter_mut().zip(&self.radius).for_each(|(r, &stored)| *r = reach(stored as f64, gauge));
        match &self.stored {
            Stored::Codes { codes, unit } => {
                score.par_iter_mut().zip(codes.par_chunks_exact(self.dim)).zip(unit).for_each(|((s, codes), &unit)| *s = unit as f64 * dot(codes, h))
            }
            Stored::Decoded(decoded) => score.par_iter_mut().zip(decoded.par_chunks_exact(self.dim)).for_each(|(s, row)| *s = dot(row, h)),
        }
    }

    fn joint_radius(&self, h: &[f64]) -> f64 {
        // An infinite one stays infinite for a hidden vector of zeros.
        if self.joint.is_finite() {
            self.joint * Self::gauge(h)
        } else {
            f64::INFINITY
        }
    }

    fn check_source(&self, head: &ExactHead, first: usize) -> Result<(), ShortlistError> {
        check_source(head, first, self.rows, self.dim, self.source)
    }
}

/// A few directions of the hidden space, as rows `[rank, dim]`.
///
/// Every bound of [`LowRankScreen`] holds for any set of vectors. They are tight when the vectors
/// are orthonormal and hold most of the energy of the hidden vectors the head meets.
#[derive(Debug, Clone, PartialEq)]
pub struct Basis {
    rank: usize,
    dim: usize,
    vectors: Vec<f64>,
}

impl Basis {
    /// The vectors as given, `[rank, dim]` row-major.
    pub fn raw(vectors: Vec<f64>, dim: usize) -> Result<Self, ShortlistError> {
        if dim == 0 || dim > MAX_LEN || vectors.is_empty() || vectors.len() % dim != 0 || vectors.len() / dim > MAX_LEN {
            return Err(ShortlistError::Shape(format!("{} values for basis vectors of {dim}", vectors.len())));
        }
        if vectors.iter().any(|v| !v.is_finite()) {
            return Err(ShortlistError::NonFinite);
        }
        Ok(Basis { rank: vectors.len() / dim, dim, vectors })
    }

    /// The vectors made orthonormal by two passes of modified Gram–Schmidt. A vector that the
    /// earlier ones already span is dropped.
    pub fn orthonormal(vectors: Vec<f64>, dim: usize) -> Result<Self, ShortlistError> {
        let mut basis = Self::raw(vectors, dim)?;
        let mut kept = 0;
        for j in 0..basis.rank {
            let (done, rest) = basis.vectors.split_at_mut(kept * dim);
            let v = &mut rest[(j - kept) * dim..(j - kept + 1) * dim];
            let most = v.iter().map(|x| x.abs()).fold(0.0, larger);
            if most == 0.0 {
                continue;
            }
            // At a scale of its own, which changes no digit: near the ends of the range of a double the coordinates of the
            // vector along the others would lose theirs, or overflow.
            let scale = unit_scale(most);
            v.iter_mut().for_each(|x| *x *= scale);
            let before = norm(v);
            for _ in 0..2 {
                for u in done.chunks_exact(dim) {
                    let along = dot(u, v);
                    v.iter_mut().zip(u).for_each(|(x, &p)| *x -= along * p);
                }
            }
            let after = norm(v);
            if after > 1e-9 * before {
                v.iter_mut().for_each(|x| *x /= after);
                basis.vectors.copy_within(j * dim..(j + 1) * dim, kept * dim);
                kept += 1;
            }
        }
        if kept == 0 {
            return Err(ShortlistError::Shape("no basis vector is left after orthonormalization".into()));
        }
        basis.vectors.truncate(kept * dim);
        basis.rank = kept;
        Ok(basis)
    }

    /// The `rank` orthonormal directions that hold most of the energy of `samples`, final hidden
    /// vectors a calibration run recorded: block power iteration on their second moment, `sweeps`
    /// rounds from a start that `seed` fixes. The bits do not depend on the number of threads. Fewer than `rank` where
    /// the samples span fewer: a direction none of them has is dropped by the first round.
    pub fn calibrate(samples: &[Vec<f32>], rank: usize, sweeps: usize, seed: u64) -> Result<Self, ShortlistError> {
        let dim = samples.first().map_or(0, |s| s.len());
        if rank == 0 || dim == 0 || dim > MAX_LEN || rank > dim || samples.iter().any(|s| s.len() != dim) {
            return Err(ShortlistError::Shape(format!("a basis of rank {rank} from {} samples of {dim}", samples.len())));
        }
        if samples.iter().flatten().any(|v| !v.is_finite()) {
            return Err(ShortlistError::NonFinite);
        }
        let start = (0..(rank * dim) as u64).map(|i| normal_at(seed, 7, i) as f64).collect();
        let mut basis = Self::orthonormal(start, dim)?;
        let samples: Vec<Vec<f64>> = samples.iter().map(|s| widen(s)).collect();
        for _ in 0..sweeps {
            // Y = Q · (HᵀH): every sample adds its coordinates times itself. One thread adds up a vector of Y, in the
            // order of the samples: a sum split among threads would have other bits for another number of them.
            let mut moved = vec![0f64; basis.rank * dim];
            moved.par_chunks_exact_mut(dim).enumerate().for_each(|(j, out)| {
                for h in &samples {
                    let along = dot(basis.vector(j), h);
                    out.iter_mut().zip(h).for_each(|(o, &v)| *o += along * v);
                }
            });
            if moved.iter().all(|&v| v == 0.0) {
                break;
            }
            basis = Self::orthonormal(moved, dim)?;
        }
        Ok(basis)
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Basis vector `j`.
    pub fn vector(&self, j: usize) -> &[f64] {
        &self.vectors[j * self.dim..(j + 1) * self.dim]
    }

    /// `‖P h‖² / ‖h‖²`: the share of the energy of `h` an orthonormal basis holds.
    pub fn energy_share(&self, h: &[f32]) -> f64 {
        let h = widen(h);
        let inside: f64 = self.along(&h).iter().map(|c| c.powi(2)).sum();
        let all: f64 = h.iter().map(|v| v * v).sum();
        if all > 0.0 {
            inside / all
        } else {
            0.0
        }
    }

    /// The hidden vector as a screen with this basis sees it: its coordinates `c = P h`, what is
    /// left `h − Pᵀc`, and the coordinates of what is left, zero for an orthonormal basis in exact
    /// arithmetic.
    fn split(&self, h: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let along = self.along(h);
        let rest = self.without(h, &along);
        let leak = self.along(&rest);
        (along, rest, leak)
    }

    /// The coordinates `P x`.
    fn along(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rank).map(|j| dot(self.vector(j), x)).collect()
    }

    /// `x − Pᵀc`.
    fn without<T: Copy + Into<f64>>(&self, x: &[f64], coordinates: &[T]) -> Vec<f64> {
        let mut rest = x.to_vec();
        for (j, &c) in coordinates.iter().enumerate() {
            let c = c.into();
            rest.iter_mut().zip(self.vector(j)).for_each(|(r, &p)| *r -= c * p);
        }
        rest
    }
}

/// The head split along a [`Basis`] `P`: FP16 coordinates `â_i ≈ P w_i` for the part of a row
/// inside the basis, and optionally codes `q_i` for the rest `w_i − Pᵀâ_i`.
///
/// With `c = P h` and `r = h − Pᵀc` the score is `â_i · c + q_i · r`, and
///
/// ```text
/// w_i·h − score = (P w_i − â_i)·c + (w_i − Pᵀâ_i − q_i)·r + â_i·(P r)
/// ```
///
/// holds for every `P`, orthonormal or not, because `h = Pᵀc + r` by construction. Four radii per
/// row bound the three terms and the rounding: `‖P w_i − â_i‖`, `‖w_i − Pᵀâ_i − q_i‖`, `‖â_i‖` and
/// a multiple of [`SLACK`]. Their gauges are `‖c‖`, `‖r‖`, `‖P r‖` and `‖h‖ + ‖c‖`. The joint
/// radius ([`LowRankScreen::with_joint_radius`]) has the same gauges and, for each term, the largest
/// singular value of the matrix whose rows those are.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRankScreen {
    /// The row of the head the first row of the screen is.
    first: usize,
    rows: usize,
    dim: usize,
    /// The digest of these rows of the head.
    source: u64,
    basis: Basis,
    /// `[rows, rank]`, FP16 values.
    coordinates: Vec<f32>,
    /// Codes and units of what the basis leaves, if it is coded at all.
    rest: Option<(Vec<i8>, Vec<f32>)>,
    radii: Vec<[f32; 4]>,
    /// The joint radii in the order of `radii`, once they are asked for.
    joint: Option<[f64; 4]>,
    bytes: u64,
    name: String,
}

/// What a [`LowRankScreen`] leaves out of one row, and the norms its rounding is measured by.
struct LeftOut {
    /// `P w − â`: the rounding of the coordinates.
    rounding: Vec<f64>,
    /// `w − Pᵀâ − q`: what neither the basis nor the codes hold.
    rest: Vec<f64>,
    /// `‖w‖`, `‖â‖` and `‖q‖`.
    norms: [f64; 3],
}

impl LeftOut {
    /// `inside` is `P w`, `outside` is `w − Pᵀâ` and `stored` is `â`; a screen without codes gives none.
    fn new(w: &[f64], inside: &[f64], stored: &[f32], outside: Vec<f64>, codes: &[i8], unit: f32) -> Self {
        let coded: Vec<f64> = codes.iter().map(|&c| c as f64 * unit as f64).collect();
        let mut rest = outside;
        rest.iter_mut().zip(&coded).for_each(|(r, &q)| *r -= q);
        let rounding = inside.iter().zip(stored).map(|(&a, &s)| a - s as f64).collect();
        LeftOut { rounding, rest, norms: [norm_up(w), norm_up(stored), norm_up(&coded)] }
    }

    /// The stored radii of the row; `spread` is `(1 + ‖P‖)²`.
    fn radii(&self, spread: f64) -> [f32; 4] {
        let kept = [norm_up(&self.rounding), norm_up(&self.rest), self.norms[1], 0.0];
        with_slack(kept, spread, self.norms).map(|r| up_f32(r * (1.0 + SLACK)))
    }
}

/// Adds to the norms of the four terms what the rounding of the terms and of the two sums can come
/// to, given `‖w‖`, `‖â‖` and `‖q‖` of a row, or for all rows together the norms of the matrices.
fn with_slack(terms: [f64; 4], spread: f64, [w, a, q]: [f64; 3]) -> [f64; 4] {
    let basis = spread.sqrt();
    [terms[0] + SLACK * basis * w, terms[1] + SLACK * (w + basis * a), terms[2], terms[3] + SLACK * spread * (w + a + q)]
}

impl LowRankScreen {
    /// The screen of every row of `head`. `rest_bits` codes what the basis leaves of a row; `None`
    /// drops it, which is the pure low-rank screen.
    pub fn new(head: &ExactHead, basis: Basis, rest_bits: Option<u32>) -> Result<Self, ShortlistError> {
        Self::rows(head, 0..head.vocab(), basis, rest_bits)
    }

    /// The same for a range of rows.
    pub fn rows(head: &ExactHead, rows: Range<usize>, basis: Basis, rest_bits: Option<u32>) -> Result<Self, ShortlistError> {
        check_rows(head, &rows)?;
        rest_bits.map_or(Ok(()), check_bits)?;
        let (dim, rank) = (head.dim(), basis.rank());
        if basis.dim() != dim {
            return Err(ShortlistError::Shape(format!("a basis of dimension {} for a head of {dim}", basis.dim())));
        }
        let spread = Self::spread(&basis);
        let mut coordinates = vec![0f32; rows.len() * rank];
        let mut codes = vec![0i8; if rest_bits.is_some() { rows.len() * dim } else { 0 }];
        // Without codes every row still needs a slice to hand to the closure: an empty one.
        let code_rows: Vec<&mut [i8]> =
            if rest_bits.is_some() { codes.chunks_exact_mut(dim).collect() } else { (0..rows.len()).map(|_| Default::default()).collect() };
        let per_row: Vec<(f32, [f32; 4])> = coordinates
            .par_chunks_exact_mut(rank)
            .zip(code_rows)
            .enumerate()
            .map(|(i, (stored, codes))| {
                let w = widen(head.row(rows.start + i));
                let inside = basis.along(&w);
                stored.iter_mut().zip(&inside).for_each(|(s, &a)| *s = round_f16(a.clamp(-F16_MAX, F16_MAX) as f32));
                let outside = basis.without(&w, stored);
                let unit = rest_bits.map_or(0.0, |bits| quantize_row(&outside, bits, codes));
                (unit, LeftOut::new(&w, &inside, stored, outside, codes, unit).radii(spread))
            })
            .collect();
        let row_bytes = 2 * rank as u64 + rest_bits.map_or(0, |bits| packed(dim, bits) + 2) + 16;
        let bytes = rows.len() as u64 * row_bytes + (rank * dim) as u64 * 4;
        let name = match rest_bits {
            Some(bits) => format!("rank {rank} exact + {bits}-bit rest"),
            None => format!("rank {rank} exact"),
        };
        Ok(LowRankScreen {
            first: rows.start,
            rows: rows.len(),
            dim,
            source: head.digest(rows),
            basis,
            coordinates,
            rest: rest_bits.map(|_| (codes, per_row.iter().map(|r| r.0).collect())),
            radii: per_row.iter().map(|r| r.1).collect(),
            joint: None,
            bytes,
            name,
        })
    }

    /// The same screen with its joint radius, from the head it was built from: see
    /// [`QuantizedScreen::with_joint_radius`], for the cost and for what is refused.
    pub fn with_joint_radius(mut self, head: &ExactHead) -> Result<Self, ShortlistError> {
        self.check_source(head, self.first)?;
        let (rank, spread) = (self.basis.rank(), Self::spread(&self.basis));
        let norms: Vec<[f64; 3]> = (0..self.rows).into_par_iter().map(|i| self.left_out(head, i).norms).collect();
        let all_rows = [0, 1, 2].map(|k| norms.iter().map(|n| n[k] * n[k]).sum::<f64>().sqrt() * (1.0 + SLACK));
        let terms = [
            operator_norm_up(self.rows, rank, |i, out| out.copy_from_slice(&self.left_out(head, i).rounding)),
            operator_norm_up(self.rows, self.dim, |i, out| out.copy_from_slice(&self.left_out(head, i).rest)),
            operator_norm_up(self.rows, rank, |i, out| out.iter_mut().zip(self.stored(i)).for_each(|(o, &a)| *o = a as f64)),
            0.0,
        ];
        self.joint = Some(with_slack(terms, spread, all_rows).map(|r| r * (1.0 + SLACK)));
        Ok(self)
    }

    /// `(1 + ‖P‖)²`, with the Frobenius norm.
    fn spread(basis: &Basis) -> f64 {
        (1.0 + norm_up(&basis.vectors)).powi(2)
    }

    /// The stored coordinates of row `i`.
    fn stored(&self, i: usize) -> &[f32] {
        &self.coordinates[i * self.basis.rank()..(i + 1) * self.basis.rank()]
    }

    /// What the screen leaves out of its row `i`, as it was when the screen was built.
    fn left_out(&self, head: &ExactHead, i: usize) -> LeftOut {
        let (w, stored) = (widen(head.row(self.first + i)), self.stored(i));
        let (codes, unit) = self.rest.as_ref().map_or((&[][..], 0.0), |(codes, unit)| (&codes[i * self.dim..(i + 1) * self.dim], unit[i]));
        LeftOut::new(&w, &self.basis.along(&w), stored, self.basis.without(&w, stored), codes, unit)
    }

    /// The gauges of the four radii for a hidden vector and its [`Basis::split`].
    fn gauges(h: &[f64], along: &[f64], rest: &[f64], leak: &[f64]) -> [f64; 4] {
        [norm_up(along), norm_up(rest), norm_up(leak), norm_up(h) + norm_up(along)]
    }

    pub fn basis(&self) -> &Basis {
        &self.basis
    }
}

impl Screen for LowRankScreen {
    fn vocab(&self) -> usize {
        self.rows
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn bytes_per_step(&self) -> u64 {
        self.bytes
    }

    fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
        assert!(h.len() == self.dim && score.len() == self.rows && radius.len() == self.rows);
        let (along, rest, leak) = self.basis.split(h);
        let gauges = Self::gauges(h, &along, &rest, &leak);
        radius.par_iter_mut().zip(&self.radii).for_each(|(r, stored)| {
            *r = stored.iter().zip(&gauges).map(|(&radius, &gauge)| reach(radius as f64, gauge)).sum::<f64>() * (1.0 + SLACK);
        });
        let inside = score.par_iter_mut().zip(self.coordinates.par_chunks_exact(self.basis.rank()));
        match &self.rest {
            Some((codes, unit)) => inside
                .zip(codes.par_chunks_exact(self.dim))
                .zip(unit)
                .for_each(|(((s, a), codes), &unit)| *s = dot(a, &along) + unit as f64 * dot(codes, &rest)),
            None => inside.for_each(|(s, a)| *s = dot(a, &along)),
        }
    }

    fn joint_radius(&self, h: &[f64]) -> f64 {
        let Some(joint) = &self.joint else { return f64::INFINITY };
        let (along, rest, leak) = self.basis.split(h);
        joint.iter().zip(Self::gauges(h, &along, &rest, &leak)).map(|(&radius, gauge)| reach(radius, gauge)).sum::<f64>() * (1.0 + SLACK)
    }

    fn check_source(&self, head: &ExactHead, first: usize) -> Result<(), ShortlistError> {
        check_source(head, first, self.rows, self.dim, self.source)
    }
}

/// Rows kept as the exact head has them: score and logit agree, the radius is 0.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactRows {
    rows: ExactHead,
    bytes: u64,
}

impl ExactRows {
    /// `rows` of `head`, streamed at `bits_per_weight`: 16 for an FP16 plane, 4.625 for INT4-g32.
    pub fn new(head: &ExactHead, rows: Range<usize>, bits_per_weight: f64) -> Result<Self, ShortlistError> {
        check_rows(head, &rows)?;
        if !(bits_per_weight >= 0.0 && bits_per_weight.is_finite()) {
            return Err(ShortlistError::Screen(format!("{bits_per_weight} bits per weight")));
        }
        let dim = head.dim();
        let copy = ExactHead::new(rows.len(), dim, head.values()[rows.start * dim..rows.end * dim].to_vec())?;
        Ok(ExactRows { rows: copy, bytes: ((rows.len() * dim) as f64 * bits_per_weight / 8.0).ceil() as u64 })
    }
}

impl Screen for ExactRows {
    fn vocab(&self) -> usize {
        self.rows.vocab()
    }

    fn dim(&self) -> usize {
        self.rows.dim()
    }

    fn name(&self) -> String {
        "exact rows".into()
    }

    fn bytes_per_step(&self) -> u64 {
        self.bytes
    }

    fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
        assert!(h.len() == self.rows.dim() && score.len() == self.rows.vocab() && radius.len() == self.rows.vocab());
        score.par_iter_mut().enumerate().for_each(|(i, s)| *s = self.rows.sum(i, h));
        radius.fill(0.0);
    }

    fn joint_radius(&self, _h: &[f64]) -> f64 {
        0.0
    }

    fn check_source(&self, head: &ExactHead, first: usize) -> Result<(), ShortlistError> {
        check_source(head, first, self.rows.vocab(), self.rows.dim(), self.rows.digest(0..self.rows.vocab()))
    }
}

/// One screen per range of vocabulary rows, in row order.
pub struct TieredScreen {
    tiers: Vec<Box<dyn Screen>>,
    vocab: usize,
    dim: usize,
}

impl TieredScreen {
    /// The tiers cover rows `0..n₀`, `n₀..n₀+n₁`, … of the head they were built from. In another order they
    /// are refused when they meet that head ([`Screen::check_source`]).
    pub fn new(tiers: Vec<Box<dyn Screen>>) -> Result<Self, ShortlistError> {
        let dim = tiers.first().map_or(0, |t| t.dim());
        if tiers.is_empty() || tiers.iter().any(|t| t.dim() != dim) {
            return Err(ShortlistError::Shape("a tiered screen needs tiers of one dimension".into()));
        }
        // What a tier says of its size is any number: more rows together than a count holds are those of no head.
        let vocab = tiers
            .iter()
            .try_fold(0usize, |rows, t| rows.checked_add(t.vocab()))
            .ok_or_else(|| ShortlistError::Shape("the tiers of a tiered screen have more rows together than can be counted".into()))?;
        Ok(TieredScreen { tiers, vocab, dim })
    }
}

impl Screen for TieredScreen {
    fn vocab(&self) -> usize {
        self.vocab
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn name(&self) -> String {
        let parts: Vec<String> = self.tiers.iter().map(|t| format!("{} × {}", t.vocab(), t.name())).collect();
        format!("tiers [{}]", parts.join(" + "))
    }

    fn bytes_per_step(&self) -> u64 {
        self.tiers.iter().fold(0, |sum, t| sum.saturating_add(t.bytes_per_step()))
    }

    fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
        assert!(score.len() == self.vocab && radius.len() == self.vocab);
        let mut at = 0;
        for tier in &self.tiers {
            let end = at + tier.vocab();
            tier.bounds(h, &mut score[at..end], &mut radius[at..end]);
            at = end;
        }
    }

    /// The root of the sum of the squares of the joint radii of the tiers: infinite if one has none. What is
    /// negative or not a number is none, and its square would not show it.
    fn joint_radius(&self, h: &[f64]) -> f64 {
        let tiers: Vec<f64> = self.tiers.iter().map(|t| t.joint_radius(h)).collect();
        if tiers.iter().all(|&joint| joint >= 0.0) {
            norm_up(&tiers)
        } else {
            f64::INFINITY
        }
    }

    fn check_source(&self, head: &ExactHead, first: usize) -> Result<(), ShortlistError> {
        let mut at = first;
        self.tiers.iter().try_for_each(|tier| {
            tier.check_source(head, at)?;
            // Behind a tier that cannot refuse its rows the next one may stand beyond any count: that is no row of the head,
            // and a count that wrapped around would name one.
            at = at.checked_add(tier.vocab()).ok_or_else(|| ShortlistError::Shape(format!("tiers from row {first} on reach beyond any head")))?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_exl3::synth::gaussian;

    fn head(seed: u64, vocab: usize, dim: usize) -> ExactHead {
        ExactHead::new(vocab, dim, gaussian(seed, vocab * dim)).unwrap()
    }

    fn sqnr_db(screen: &QuantizedScreen) -> f64 {
        -20.0 * screen.relative_error().log10()
    }

    /// Checks `|S_i − score| ≤ radius` on every row and returns the largest `|S_i − score| / radius`.
    pub(crate) fn tightness(head: &ExactHead, screen: &dyn Screen, h: &[f32]) -> f64 {
        let wide = widen(h);
        let (mut score, mut radius) = (vec![0.0; screen.vocab()], vec![0.0; screen.vocab()]);
        screen.bounds(&wide, &mut score, &mut radius);
        let mut worst: f64 = 0.0;
        for i in 0..head.vocab() {
            let gap = (head.sum(i, &wide) - score[i]).abs();
            assert!(gap <= radius[i], "{}: row {i} is {gap} from its score, the radius is {}", screen.name(), radius[i]);
            if radius[i] > 0.0 {
                worst = worst.max(gap / radius[i]);
            }
        }
        worst
    }

    #[test]
    fn the_uniform_quantizer_reaches_the_gaussian_figures() {
        let head = head(1, 48, 1024);
        // Max's uniform quantizers on a unit Gaussian reach 4.40, 9.25, 14.27 and 19.38 dB at 1 to 4 bits;
        // the search of the unit per row does as well, and about 5.8 dB per bit above.
        for (bits, want) in [(1u32, 4.40), (2, 9.25), (3, 14.27), (4, 19.38), (5, 24.45), (6, 30.05), (7, 35.81), (8, 41.70)] {
            let screen = QuantizedScreen::uniform(&head, bits).unwrap();
            assert!((sqnr_db(&screen) - want).abs() < 0.25, "{bits} bits: {:.2} dB, expected {want}", sqnr_db(&screen));
            assert_eq!(screen.bytes_per_step(), 48 * (1024 * bits as u64 / 8 + 6));
            let Stored::Codes { codes, unit } = &screen.stored else { panic!("codes") };
            let top = if bits <= 4 { (1i32 << bits) - 1 } else { (1i32 << (bits - 1)) - 1 };
            assert!(codes.iter().all(|&c| (c as i32).abs() <= top && (bits > 4 || c % 2 != 0)), "{bits} bits: a code off the grid");
            assert!(unit.iter().all(|&u| u > 0.0 && round_f16(u) == u), "units are FP16 values");
        }
        assert!(QuantizedScreen::uniform(&head, 0).is_err() && QuantizedScreen::uniform(&head, 9).is_err());
        assert!(QuantizedScreen::uniform_rows(&head, 40..49, 4).is_err() && QuantizedScreen::uniform_rows(&head, 5..5, 4).is_err());
    }

    #[test]
    fn rows_that_cannot_be_coded_keep_a_valid_radius() {
        // A row of zeros, a row beyond the FP16 range, a row below it.
        let dim = 16;
        let mut rows = vec![0f32; 3 * dim];
        rows[dim..2 * dim].iter_mut().enumerate().for_each(|(k, v)| *v = 1e30 * (k as f32 - 7.5));
        rows[2 * dim..].iter_mut().enumerate().for_each(|(k, v)| *v = 1e-30 * (k as f32 - 7.5));
        let head = ExactHead::new(3, dim, rows).unwrap();
        let h: Vec<f32> = (0..dim).map(|k| 1.0 + k as f32).collect();
        for bits in [2, 6] {
            let screen = QuantizedScreen::uniform(&head, bits).unwrap();
            assert_eq!(screen.radius[0], 0.0);
            tightness(&head, &screen, &h);
        }
    }

    #[test]
    fn the_radius_is_reached_and_never_exceeded() {
        let (vocab, dim) = (64, 256);
        let head = head(2, vocab, dim);
        for bits in [2u32, 4, 8] {
            let screen = QuantizedScreen::uniform(&head, bits).unwrap();
            // Random hidden vectors stay far inside the radius: about 1/√dim of it.
            let random: Vec<f32> = gaussian(77 + bits as u64, dim);
            let typical = tightness(&head, &screen, &random);
            assert!(typical < 0.35, "{bits} bits: a random vector reaches {typical} of the radius");
            // The hidden vector along the error of row 9 reaches it.
            let Stored::Codes { codes, unit } = &screen.stored else { panic!("codes") };
            let along: Vec<f32> = (0..dim).map(|k| head.row(9)[k] - codes[9 * dim + k] as f32 * unit[9]).collect();
            let reached = tightness(&head, &screen, &along);
            assert!(reached > 0.999, "{bits} bits: the worst case reaches {reached} of the radius");
        }
    }

    #[test]
    fn a_decoded_matrix_is_a_screen() {
        let (vocab, dim) = (32, 64);
        let head = head(3, vocab, dim);
        // Any approximation will do: here the head rounded to multiples of 1/4.
        let decoded: Vec<f32> = head.values().iter().map(|v| (v * 4.0).round() / 4.0).collect();
        let screen = QuantizedScreen::from_decoded(&head, 0..vocab, decoded.clone(), 1_000, "quarters").unwrap();
        assert_eq!((screen.name(), screen.bytes_per_step()), ("quarters".to_string(), 1_000 + 4 * vocab as u64));
        assert!((screen.relative_error() - 0.25 / 12f64.sqrt()).abs() < 0.01, "uniform rounding error: {}", screen.relative_error());
        tightness(&head, &screen, &gaussian(5, dim));
        assert!(QuantizedScreen::from_decoded(&head, 0..vocab, decoded[1..].to_vec(), 0, "short").is_err());
        let mut broken = decoded;
        broken[17] = f32::NAN;
        assert!(matches!(QuantizedScreen::from_decoded(&head, 0..vocab, broken, 0, "nan"), Err(ShortlistError::NonFinite)));
    }

    #[test]
    fn the_code_of_todays_screen_gets_a_radius_like_any_other() {
        let (vocab, dim) = (48, 256);
        let head = head(8, vocab, dim);
        let screen = QuantizedScreen::q2_g64(&head).unwrap();
        // 2 bits of codes, 32 bits of step and offset per 64 weights, and the radius of the row.
        assert_eq!(screen.bytes_per_step(), (vocab * dim) as u64 * 5 / 16 + 4 * vocab as u64);
        assert!((screen.bits_per_weight() - (2.5 + 32.0 / dim as f64)).abs() < 1e-12);
        assert_eq!(screen.name(), "Q2 g64, 2.5-bit (the code of K13)");
        // A step and an offset per 64 weights fit a Gaussian row as well as one scale per row at the best spacing: 9.3 dB.
        let (q2, uniform) = (-20.0 * screen.relative_error().log10(), -20.0 * QuantizedScreen::uniform(&head, 2).unwrap().relative_error().log10());
        assert!((q2 - 9.33).abs() < 0.3 && (uniform - 9.29).abs() < 0.25, "Q2 g64 {q2:.2} dB, uniform 2-bit {uniform:.2} dB");
        tightness(&head, &screen, &gaussian(9, dim));
        // A constant group is rebuilt exactly, a group of other sizes is refused.
        let flat = ExactHead::new(1, 64, vec![0.375; 64]).unwrap();
        assert_eq!(QuantizedScreen::q2_g64(&flat).unwrap().relative_error(), 0.0);
        assert!(matches!(QuantizedScreen::q2_g64(&ExactHead::new(2, 96, gaussian(2, 192)).unwrap()), Err(ShortlistError::Screen(_))));
    }

    #[test]
    fn a_basis_is_orthonormal_and_finds_the_directions_of_the_energy() {
        let dim = 96;
        // Samples: two strong directions and weak noise.
        let (d1, d2) = (gaussian(10, dim), gaussian(11, dim));
        let samples: Vec<Vec<f32>> = (0..40u64)
            .map(|s| {
                let (a, b) = (normal_at(12, 0, s) * 20.0, normal_at(12, 1, s) * 10.0);
                (0..dim).map(|k| a * d1[k] + b * d2[k] + 0.1 * normal_at(13, s as u32, k as u64)).collect()
            })
            .collect();
        let basis = Basis::calibrate(&samples, 2, 6, 99).unwrap();
        assert_eq!((basis.rank(), basis.dim()), (2, dim));
        for i in 0..2 {
            for j in 0..2 {
                let gram = dot(basis.vector(i), basis.vector(j));
                assert!((gram - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12, "gram[{i}][{j}] = {gram}");
            }
        }
        assert!(samples.iter().all(|s| basis.energy_share(s) > 0.995), "two directions hold the energy of every sample");
        assert!(basis.energy_share(&gaussian(14, dim)) < 0.2, "and little of a random vector");
        // Dependent vectors are dropped, a basis of nothing is refused.
        let twice: Vec<f64> = d1.iter().chain(&d1).chain(&d2).map(|&v| v as f64).collect();
        assert_eq!(Basis::orthonormal(twice, dim).unwrap().rank(), 2);
        assert!(Basis::orthonormal(vec![0.0; dim], dim).is_err());
        assert!(Basis::raw(vec![1.0; dim + 1], dim).is_err() && Basis::calibrate(&samples, 0, 3, 1).is_err() && Basis::calibrate(&[], 2, 3, 1).is_err());
    }

    #[test]
    fn a_calibrated_basis_does_not_depend_on_the_number_of_threads() {
        let samples: Vec<Vec<f32>> = (0..300u64).map(|s| gaussian(1_000 + s, 48)).collect();
        let with = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| Basis::calibrate(&samples, 5, 6, 1).unwrap())
        };
        let alone = with(1);
        assert!([2, 3, 7].into_iter().all(|threads| with(threads) == alone));
    }

    #[test]
    fn vectors_of_any_scale_are_made_orthonormal() {
        // The squares of these underflow or overflow from about 1e±154 on.
        let dim = 40;
        let directions = gaussian(15, 2 * dim);
        for scale in [1e-300, 1e-200, 1e-170, 1e-100, 1.0, 1e100, 1e160, 1e200, 1e300] {
            let basis = Basis::orthonormal(directions.iter().map(|&v| v as f64 * scale).collect(), dim).unwrap();
            assert_eq!(basis.rank(), 2, "vectors of {scale:e}");
            for (i, j, want) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, 0.0)] {
                assert!((dot(basis.vector(i), basis.vector(j)) - want).abs() < 1e-12, "vectors of {scale:e}");
            }
        }
        // At the very ends, too, where products with a unit vector round to a few of the smallest doubles, or overflow.
        for scale in [1e-323, 1e-321, 1e-318, 1e-310, 4e307] {
            let there: Vec<f64> = directions.iter().map(|&v| v as f64 * scale).collect();
            let basis = Basis::orthonormal(there.clone(), dim).unwrap();
            assert_eq!(basis.rank(), 2, "vectors of {scale:e}");
            for (i, j, want) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, 0.0)] {
                assert!((dot(basis.vector(i), basis.vector(j)) - want).abs() < 1e-12, "vectors of {scale:e}");
            }
            // One the others span is dropped, whatever its own scale.
            let half: Vec<f64> = there[..dim].iter().map(|v| v * 2f64.powi(if scale < 1.0 { 900 } else { -900 })).collect();
            assert_eq!(Basis::orthonormal([&there[..], &there[..dim], &half, &vec![0.0; dim]].concat(), dim).unwrap(), basis, "vectors of {scale:e}");
        }
        // More vectors than the slack of a sum covers are refused, whatever their length, and longer ones before any is drawn.
        assert!(matches!(Basis::raw(vec![1.0; MAX_LEN + 1], 1), Err(ShortlistError::Shape(_))));
        assert!(matches!(Basis::calibrate(&[vec![1.0; MAX_LEN + 1]], MAX_LEN + 1, 1, 1), Err(ShortlistError::Shape(_))));
    }

    #[test]
    fn the_low_rank_bound_holds_for_any_basis() {
        let (vocab, dim) = (48, 128);
        let head = head(4, vocab, dim);
        let directions: Vec<f64> = gaussian(20, 6 * dim).iter().map(|&v| v as f64).collect();
        let orthonormal = Basis::orthonormal(directions.clone(), dim).unwrap();
        // Neither orthogonal nor normalized: the bound holds, it is only looser.
        let skewed = Basis::raw(directions.iter().map(|v| v * 0.3).collect(), dim).unwrap();
        let inside: Vec<f32> = (0..dim).map(|k| (3.0 * orthonormal.vector(0)[k] - 2.0 * orthonormal.vector(4)[k]) as f32).collect();
        for basis in [orthonormal, skewed] {
            for rest_bits in [None, Some(2), Some(5)] {
                let screen = LowRankScreen::new(&head, basis.clone(), rest_bits).unwrap();
                for h in [gaussian(21, dim), inside.clone(), vec![0.0; dim]] {
                    tightness(&head, &screen, &h);
                }
                let coded = rest_bits.map_or(0, |bits| dim as u64 * bits as u64 / 8 + 2);
                assert_eq!(screen.bytes_per_step(), vocab as u64 * (2 * 6 + coded + 16) + 6 * dim as u64 * 4);
            }
        }
        assert!(LowRankScreen::new(&head, Basis::raw(vec![1.0; 64], 64).unwrap(), None).is_err(), "a basis of another dimension");
    }

    #[test]
    fn a_basis_that_holds_the_hidden_vector_shrinks_the_radius() {
        let (vocab, dim) = (64, 256);
        let head = head(6, vocab, dim);
        let basis = Basis::orthonormal(gaussian(30, 4 * dim).iter().map(|&v| v as f64).collect(), dim).unwrap();
        // 99 % of the energy of h inside the basis.
        let noise = gaussian(31, dim);
        let h: Vec<f32> = (0..dim).map(|k| (40.0 * basis.vector(1)[k]) as f32 + 0.25 * noise[k]).collect();
        assert!(basis.energy_share(&h) > 0.98);
        let plain = QuantizedScreen::uniform(&head, 2).unwrap();
        let split = LowRankScreen::new(&head, basis, Some(2)).unwrap();
        let radius_of = |screen: &dyn Screen| {
            let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
            screen.bounds(&widen(&h), &mut score, &mut radius);
            radius.iter().sum::<f64>() / vocab as f64
        };
        tightness(&head, &split, &h);
        let (wide, narrow) = (radius_of(&plain), radius_of(&split));
        assert!(narrow < wide / 8.0, "mean radius {narrow} with the basis, {wide} without");
    }

    /// Checks `‖S − score‖₂ ≤ joint radius` and returns the left side over the right one.
    fn joint_tightness(head: &ExactHead, first: usize, screen: &dyn Screen, h: &[f32]) -> f64 {
        let wide = widen(h);
        let (mut score, mut radius) = (vec![0.0; screen.vocab()], vec![0.0; screen.vocab()]);
        screen.bounds(&wide, &mut score, &mut radius);
        let errors = score.iter().enumerate().map(|(i, s)| (head.sum(first + i, &wide) - s).powi(2)).sum::<f64>().sqrt();
        let joint = screen.joint_radius(&wide);
        assert!(errors <= joint, "{}: errors of {errors} together, the joint radius is {joint}", screen.name());
        // It never says more than the radii of the rows, and never less than the largest of them.
        let radii = radius.iter().map(|r| r * r).sum::<f64>().sqrt();
        assert!(joint <= radii * 1.02, "{}: {joint} against {radii} from the rows", screen.name());
        if joint > 0.0 {
            errors / joint
        } else {
            0.0
        }
    }

    /// The hidden vector the errors of all rows together are largest for, by power iteration on the
    /// errors of the unit vectors.
    fn worst_together(head: &ExactHead, screen: &dyn Screen) -> Vec<f32> {
        let (vocab, dim) = (screen.vocab(), screen.dim());
        let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
        let columns: Vec<Vec<f64>> = (0..dim)
            .map(|k| {
                let mut unit = vec![0.0; dim];
                unit[k] = 1.0;
                screen.bounds(&unit, &mut score, &mut radius);
                score.iter().enumerate().map(|(i, s)| head.row(i)[k] as f64 - s).collect()
            })
            .collect();
        let mut h = vec![1.0; dim];
        for _ in 0..300 {
            let mut errors = vec![0.0; vocab];
            columns.iter().zip(&h).for_each(|(column, &x)| errors.iter_mut().zip(column).for_each(|(e, &c)| *e += x * c));
            h = columns.iter().map(|column| dot(column, &errors)).collect();
            let norm = h.iter().map(|x| x * x).sum::<f64>().sqrt();
            h.iter_mut().for_each(|x| *x /= norm);
        }
        h.iter().map(|&x| x as f32).collect()
    }

    #[test]
    fn the_joint_radius_is_reached_and_never_exceeded() {
        let (vocab, dim) = (700, 64);
        let head = head(51, vocab, dim);
        for bits in [2u32, 5, 8] {
            let plain = QuantizedScreen::uniform(&head, bits).unwrap();
            let screen = plain.clone().with_joint_radius(&head).unwrap();
            // Nothing but the joint radius is new, and it costs no bytes per step.
            assert_eq!((screen.bytes_per_step(), &screen.radius, screen.name()), (plain.bytes_per_step(), &plain.radius, plain.name()));
            let random = joint_tightness(&head, 0, &screen, &gaussian(52, dim));
            assert!(random > 0.6 && random < 0.95, "{bits} bits: a random vector reaches {random} of the joint radius");
            let worst = joint_tightness(&head, 0, &screen, &worst_together(&head, &screen));
            assert!(worst > 0.985, "{bits} bits: the worst case reaches {worst} of the joint radius");
            // Random errors: as many rows can be off by their whole radius as (1 + √(vocab / dim))², of 700.
            let h = widen(&gaussian(53, dim));
            let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
            screen.bounds(&h, &mut score, &mut radius);
            let mean_square = radius.iter().map(|r| r * r).sum::<f64>() / vocab as f64;
            let (rows, edge) = (screen.joint_radius(&h).powi(2) / mean_square, (1.0 + (vocab as f64 / dim as f64).sqrt()).powi(2));
            assert!((rows / edge - 1.0).abs() < 0.12, "{bits} bits: a budget for {rows} rows, {edge} expected");
        }
    }

    #[test]
    fn every_kind_of_screen_has_a_joint_radius_when_it_is_asked_for() {
        let (vocab, dim) = (300, 128);
        let head = head(61, vocab, dim);
        let directions: Vec<f64> = gaussian(62, 6 * dim).iter().map(|&v| v as f64).collect();
        let orthonormal = Basis::orthonormal(directions.clone(), dim).unwrap();
        let skewed = Basis::raw(directions.iter().map(|v| v * 0.3).collect(), dim).unwrap();
        let inside: Vec<f32> = (0..dim).map(|k| (30.0 * orthonormal.vector(0)[k] - 2.0 * orthonormal.vector(4)[k]) as f32).collect();
        let vectors = [gaussian(63, dim), inside, vec![0.0; dim]];
        let decoded: Vec<f32> = head.values().iter().map(|v| (v * 4.0).round() / 4.0).collect();
        let mut screens: Vec<Box<dyn Screen>> = vec![
            Box::new(QuantizedScreen::uniform(&head, 3).unwrap().with_joint_radius(&head).unwrap()),
            Box::new(QuantizedScreen::q2_g64(&head).unwrap().with_joint_radius(&head).unwrap()),
            Box::new(QuantizedScreen::from_decoded(&head, 0..vocab, decoded, 1_000, "quarters").unwrap().with_joint_radius(&head).unwrap()),
            Box::new(ExactRows::new(&head, 0..vocab, 16.0).unwrap()),
        ];
        for (basis, bits) in [(&orthonormal, None), (&orthonormal, Some(4)), (&skewed, None), (&skewed, Some(6))] {
            screens.push(Box::new(LowRankScreen::new(&head, basis.clone(), bits).unwrap().with_joint_radius(&head).unwrap()));
        }
        for screen in &screens {
            for h in &vectors {
                joint_tightness(&head, 0, screen.as_ref(), h);
            }
            assert_eq!(screen.joint_radius(&vec![0.0; dim]), 0.0, "{}: no hidden vector, no error", screen.name());
        }
        // Until it is asked for there is none, whatever the hidden vector.
        let without: [Box<dyn Screen>; 2] =
            [Box::new(QuantizedScreen::uniform(&head, 3).unwrap()), Box::new(LowRankScreen::new(&head, orthonormal.clone(), Some(3)).unwrap())];
        assert!(without.iter().all(|s| vectors.iter().all(|h| s.joint_radius(&widen(h)) == f64::INFINITY)));
        // The basis takes most of a hidden vector out of the joint radius as it does out of the radii.
        let of = |screen: &dyn Screen| screen.joint_radius(&widen(&vectors[1]));
        let codes = QuantizedScreen::uniform(&head, 4).unwrap().with_joint_radius(&head).unwrap();
        assert!(of(screens[5].as_ref()) < of(&codes) / 50.0, "{} with the basis, {} without", of(screens[5].as_ref()), of(&codes));
    }

    #[test]
    fn tiers_share_a_joint_radius_and_need_one_each() {
        let (vocab, dim) = (400, 64);
        let head = head(71, vocab, dim);
        let basis = Basis::orthonormal(gaussian(72, 4 * dim).iter().map(|&v| v as f64).collect(), dim).unwrap();
        let exact = || ExactRows::new(&head, 0..40, 16.0).unwrap();
        let codes = QuantizedScreen::uniform_rows(&head, 40..240, 6).unwrap();
        let split = LowRankScreen::rows(&head, 240..400, basis, Some(4)).unwrap();
        let (codes_too, split_too) = (codes.clone().with_joint_radius(&head).unwrap(), split.clone().with_joint_radius(&head).unwrap());
        for h in [gaussian(73, dim), gaussian(74, dim)] {
            // Each tier for its own rows, then all of them.
            joint_tightness(&head, 40, &codes_too, &h);
            joint_tightness(&head, 240, &split_too, &h);
            let tiered = TieredScreen::new(vec![Box::new(exact()), Box::new(codes_too.clone()), Box::new(split_too.clone())]).unwrap();
            joint_tightness(&head, 0, &tiered, &h);
            let wide = widen(&h);
            let both = codes_too.joint_radius(&wide).hypot(split_too.joint_radius(&wide));
            assert!((tiered.joint_radius(&wide) / both - 1.0).abs() < 1e-8);
            // One tier that has none leaves the whole head without.
            let lacking = TieredScreen::new(vec![Box::new(exact()), Box::new(codes_too.clone()), Box::new(split.clone())]).unwrap();
            assert_eq!(lacking.joint_radius(&wide), f64::INFINITY);
        }
        // Rows of the head that the tier was not built from are refused, not bounded falsely.
        let other = self::head(75, vocab, dim);
        assert!(matches!(codes.clone().with_joint_radius(&other), Err(ShortlistError::Screen(_))));
        assert!(matches!(split.clone().with_joint_radius(&other), Err(ShortlistError::Screen(_))));
        // One weight is enough, as is a head of another shape.
        let mut values = head.values().to_vec();
        values[239 * dim + 7] += 0.5;
        let nudged = ExactHead::new(vocab, dim, values).unwrap();
        assert!(matches!(codes.clone().with_joint_radius(&nudged), Err(ShortlistError::Screen(_))));
        assert!(split.clone().with_joint_radius(&nudged).is_ok(), "row 239 belongs to the tier before");
        assert!(matches!(codes.clone().with_joint_radius(&self::head(71, 200, dim)), Err(ShortlistError::Shape(_))));
        assert!(matches!(codes.with_joint_radius(&self::head(71, vocab, 32)), Err(ShortlistError::Shape(_))));
        assert!(matches!(split.with_joint_radius(&self::head(71, vocab, 32)), Err(ShortlistError::Shape(_))));
    }

    #[test]
    fn rows_that_cannot_be_coded_keep_a_valid_joint_radius() {
        // A row of zeros, one beyond the FP16 range, one below it: errors sixty orders of magnitude apart.
        let dim = 16;
        let mut rows = vec![0f32; 3 * dim];
        rows[dim..2 * dim].iter_mut().enumerate().for_each(|(k, v)| *v = 1e30 * (k as f32 - 7.5));
        rows[2 * dim..].iter_mut().enumerate().for_each(|(k, v)| *v = 1e-30 * (k as f32 - 7.5));
        let head = ExactHead::new(3, dim, rows).unwrap();
        for bits in [2, 6] {
            let screen = QuantizedScreen::uniform(&head, bits).unwrap().with_joint_radius(&head).unwrap();
            for h in [gaussian(81, dim), (0..dim).map(|k| k as f32 - 7.5).collect()] {
                joint_tightness(&head, 0, &screen, &h);
            }
        }
        // A head of zeros has no error at all, unless something else is stored for it.
        let nothing = ExactHead::new(3, dim, vec![0.0; 3 * dim]).unwrap();
        let screen = QuantizedScreen::uniform(&nothing, 4).unwrap().with_joint_radius(&nothing).unwrap();
        assert_eq!((screen.joint_radius(&vec![1.0; dim]), screen.relative_error()), (0.0, 0.0));
        let (mut decoded, mut along) = (vec![0.0; 3 * dim], vec![0.0; dim]);
        (decoded[dim], along[0]) = (0.5, 1.0);
        let screen = QuantizedScreen::from_decoded(&nothing, 0..3, decoded, 0, "one value").unwrap().with_joint_radius(&nothing).unwrap();
        assert!(joint_tightness(&nothing, 0, &screen, &along) > 0.98 && screen.relative_error() == f64::INFINITY);
    }

    #[test]
    fn a_basis_of_any_scale_has_bounds_that_hold() {
        let (vocab, dim) = (24, 32);
        let head = head(83, vocab, dim);
        let directions = gaussian(84, 3 * dim);
        let (h, zeros) = (widen(&gaussian(85, dim)), vec![0.0; dim]);
        for exponent in [-320, -300, -200, -160, -120, -90, -85, -60, -30, -8, 0, 8, 30, 60, 100, 150, 200, 300] {
            let basis = Basis::raw(directions.iter().map(|&v| v as f64 * 10f64.powi(exponent)).collect(), dim).unwrap();
            for bits in [None, Some(5)] {
                let screen = LowRankScreen::new(&head, basis.clone(), bits).unwrap().with_joint_radius(&head).unwrap();
                let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
                screen.bounds(&h, &mut score, &mut radius);
                let gaps: Vec<f64> = (0..vocab).map(|i| head.sum(i, &h) - score[i]).collect();
                let (together, joint) = (gaps.iter().map(|g| g * g).sum::<f64>().sqrt(), screen.joint_radius(&h));
                if exponent <= 8 {
                    // Vectors that hold next to nothing of a row leave it all to the codes, and the bounds as they are without a basis.
                    assert!(gaps.iter().zip(&radius).all(|(gap, &r)| gap.abs() <= r && r.is_finite()), "1e{exponent}, {bits:?}: {gaps:?} {radius:?}");
                    assert!(together <= joint && joint <= norm_up(&radius) * 1.02, "1e{exponent}, {bits:?}: {together} within {joint}");
                } else {
                    // Coordinates beyond FP16 make bad scores, and those beyond a double none. No bound is false for that.
                    assert!(gaps.iter().zip(&radius).all(|(gap, &r)| gap.is_nan() || gap.abs() <= r), "1e{exponent}, {bits:?}: {gaps:?} {radius:?}");
                    assert!(together.is_nan() || together <= joint, "1e{exponent}, {bits:?}: {together} within {joint}");
                }
                screen.bounds(&zeros, &mut score, &mut radius);
                assert!(score.iter().chain(&radius).all(|&v| v == 0.0), "1e{exponent}, {bits:?}: no hidden vector, no error");
            }
        }
    }

    #[test]
    fn an_infinite_radius_leaves_nothing_of_a_hidden_vector_of_zeros() {
        // What no code comes near of a row of 3e38 is beyond a single: this row has no bound, the others keep theirs.
        let dim = 16;
        let mut rows = gaussian(86, 3 * dim);
        rows[..dim].fill(3e38);
        let head = ExactHead::new(3, dim, rows).unwrap();
        let basis = Basis::orthonormal(gaussian(87, 2 * dim).iter().map(|&v| v as f64).collect(), dim).unwrap();
        let screens: [Box<dyn Screen>; 2] = [
            Box::new(QuantizedScreen::uniform(&head, 4).unwrap().with_joint_radius(&head).unwrap()),
            Box::new(LowRankScreen::new(&head, basis, Some(4)).unwrap().with_joint_radius(&head).unwrap()),
        ];
        for screen in &screens {
            let (mut score, mut radius) = (vec![1.0; 3], vec![1.0; 3]);
            screen.bounds(&vec![1.0; dim], &mut score, &mut radius);
            assert!(radius[0] == f64::INFINITY && radius[1..].iter().all(|r| r.is_finite()), "{}: {radius:?}", screen.name());
            screen.bounds(&vec![0.0; dim], &mut score, &mut radius);
            assert_eq!((score, radius, screen.joint_radius(&vec![0.0; dim])), (vec![0.0; 3], vec![0.0; 3], 0.0), "{}", screen.name());
        }
    }

    #[test]
    fn a_screen_tells_the_rows_it_was_built_from() {
        let (vocab, dim) = (120, 64);
        let head = head(88, vocab, dim);
        let basis = Basis::orthonormal(gaussian(89, 3 * dim).iter().map(|&v| v as f64).collect(), dim).unwrap();
        let of = |rows: Range<usize>| -> [Box<dyn Screen>; 4] {
            let copy = head.values()[rows.start * dim..rows.end * dim].to_vec();
            [
                Box::new(QuantizedScreen::uniform_rows(&head, rows.clone(), 4).unwrap()),
                Box::new(QuantizedScreen::from_decoded(&head, rows.clone(), copy, 0, "a copy").unwrap()),
                Box::new(LowRankScreen::rows(&head, rows.clone(), basis.clone(), Some(3)).unwrap()),
                Box::new(ExactRows::new(&head, rows, 16.0).unwrap()),
            ]
        };
        // The same head but for the last bit of one weight.
        let nudged = |row: usize| {
            let mut values = head.values().to_vec();
            values[row * dim + 5] = f32::from_bits(values[row * dim + 5].to_bits() ^ 1);
            ExactHead::new(vocab, dim, values).unwrap()
        };
        let (inside, before, behind, narrow) = (nudged(79), nudged(39), nudged(80), self::head(88, vocab, 32));
        for screen in of(40..80) {
            let refuses = |head: &ExactHead, first: usize| matches!(screen.check_source(head, first), Err(ShortlistError::Screen(_)));
            let misses = |head: &ExactHead, first: usize| matches!(screen.check_source(head, first), Err(ShortlistError::Shape(_)));
            assert!([&head, &before, &behind].iter().all(|head| screen.check_source(head, 40).is_ok()), "{}", screen.name());
            assert!(refuses(&inside, 40) && refuses(&head, 0) && refuses(&head, 41), "{}", screen.name());
            assert!(misses(&head, 81) && misses(&head, usize::MAX) && misses(&narrow, 40), "{}", screen.name());
        }
        // Tiers of one size fit each other's places by their shape, but not by their rows.
        for kind in 0..4 {
            let tier = |rows: Range<usize>| of(rows).into_iter().nth(kind).unwrap();
            let in_order = TieredScreen::new(vec![tier(0..40), tier(40..80), tier(80..120)]).unwrap();
            assert!(in_order.check_source(&head, 0).is_ok());
            assert!([&inside, &before, &behind].iter().all(|other| in_order.check_source(other, 0).is_err()));
            let swapped = TieredScreen::new(vec![tier(0..40), tier(80..120), tier(40..80)]).unwrap();
            assert!(matches!(swapped.check_source(&head, 0), Err(ShortlistError::Screen(_))), "{}", swapped.name());
            // Tiers of tiers count on from where they stand.
            let nested = TieredScreen::new(vec![tier(0..40), Box::new(TieredScreen::new(vec![tier(40..80), tier(80..120)]).unwrap())]).unwrap();
            assert!(nested.check_source(&head, 0).is_ok() && nested.check_source(&head, 1).is_err());
        }
        assert!([-1.0, f64::NAN, f64::INFINITY].into_iter().all(|bits| matches!(ExactRows::new(&head, 0..9, bits), Err(ShortlistError::Screen(_)))));
    }

    /// Exact rows that say something else about their joint radius.
    struct Says(ExactRows, f64);

    impl Screen for Says {
        fn vocab(&self) -> usize {
            self.0.vocab()
        }
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn name(&self) -> String {
            format!("{} with a joint radius of {}", self.0.name(), self.1)
        }
        fn bytes_per_step(&self) -> u64 {
            self.0.bytes_per_step()
        }
        fn bounds(&self, h: &[f64], score: &mut [f64], radius: &mut [f64]) {
            self.0.bounds(h, score, radius)
        }
        fn joint_radius(&self, _h: &[f64]) -> f64 {
            self.1
        }
    }

    #[test]
    fn a_tier_whose_joint_radius_is_no_bound_leaves_none() {
        let dim = 16;
        let head = head(90, 30, dim);
        let of = |said: [f64; 2]| {
            let tier = |rows: Range<usize>, said: f64| -> Box<dyn Screen> { Box::new(Says(ExactRows::new(&head, rows, 16.0).unwrap(), said)) };
            TieredScreen::new(vec![tier(0..10, said[0]), tier(10..30, said[1])]).unwrap().joint_radius(&vec![1.0; dim])
        };
        // The square of −1 is that of 1: a tier that says it has no bound must not come out as one that has.
        for none in [-1.0, -1e-300, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!((of([none, 0.5]), of([0.5, none])), (f64::INFINITY, f64::INFINITY), "a tier that says {none}");
        }
        assert!(of([3.0, 4.0]) >= 5.0 && of([3.0, 4.0]) < 5.0 + 1e-7);
        // Radii whose squares leave the range of a double are added up all the same.
        assert!(of([3e-200, 4e-200]) >= 5e-200 && of([3e200, 4e200]) < 5.1e200);
        assert_eq!(of([0.0, 0.0]), 0.0);
    }

    /// A screen of no head: it says how large it is and bounds nothing, nor can it refuse any rows.
    struct Claims(usize, usize);

    impl Screen for Claims {
        fn vocab(&self) -> usize {
            self.0
        }
        fn dim(&self) -> usize {
            self.1
        }
        fn name(&self) -> String {
            format!("{} rows of no head", self.0)
        }
        fn bytes_per_step(&self) -> u64 {
            0
        }
        fn bounds(&self, _h: &[f64], score: &mut [f64], radius: &mut [f64]) {
            score.fill(0.0);
            radius.fill(f64::INFINITY);
        }
    }

    #[test]
    fn tiers_beyond_any_count_of_rows_are_refused_and_never_wrap_around() {
        let dim = 4;
        let head = head(91, 8, dim);
        // More rows together than a count holds.
        let tiers: Vec<Box<dyn Screen>> = vec![Box::new(Claims(usize::MAX, dim)), Box::new(Claims(2, dim))];
        assert!(matches!(TieredScreen::new(tiers), Err(ShortlistError::Shape(_))));
        // Behind a tier that cannot refuse any rows stands one of rows 3..7. From a first row at the end of the count its place is
        // beyond every head: not row 3, where a count that wrapped around would find its rows and say they are the right ones.
        let tiers: Vec<Box<dyn Screen>> = vec![Box::new(Claims(4, dim)), Box::new(ExactRows::new(&head, 3..7, 16.0).unwrap())];
        let tiered = TieredScreen::new(tiers).unwrap();
        assert!(matches!(tiered.check_source(&head, usize::MAX), Err(ShortlistError::Shape(_))));
        assert!(matches!(tiered.check_source(&head, usize::MAX - 3), Err(ShortlistError::Shape(_))));
        assert!(matches!(tiered.check_source(&head, 0), Err(ShortlistError::Screen(_))), "rows 4..8 are not rows 3..7");
        // One sample spans one direction, whatever rank is asked for.
        assert_eq!(Basis::calibrate(&[gaussian(92, 24)], 3, 4, 1).unwrap().rank(), 1);
        assert_eq!(Basis::calibrate(&[gaussian(92, 24)], 3, 0, 1).unwrap().rank(), 3, "without a sweep the start is all there is");
    }

    #[test]
    fn tiers_put_their_screens_side_by_side() {
        let (vocab, dim) = (96, 64);
        let head = head(8, vocab, dim);
        let tiers: Vec<Box<dyn Screen>> = vec![
            Box::new(ExactRows::new(&head, 0..16, 16.0).unwrap()),
            Box::new(QuantizedScreen::uniform_rows(&head, 16..48, 6).unwrap()),
            Box::new(QuantizedScreen::uniform_rows(&head, 48..96, 3).unwrap()),
        ];
        let tiered = TieredScreen::new(tiers).unwrap();
        assert_eq!((tiered.vocab(), tiered.dim()), (vocab, dim));
        assert_eq!(tiered.bytes_per_step(), 16 * 64 * 2 + 32 * (48 + 6) + 48 * (24 + 6));
        assert_eq!(tiered.name(), "tiers [16 × exact rows + 32 × uniform 6-bit + 48 × uniform 3-bit]");
        let h = gaussian(9, dim);
        tightness(&head, &tiered, &h);
        let wide = widen(&h);
        let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
        tiered.bounds(&wide, &mut score, &mut radius);
        // The exact tier has the logits themselves; the 3-bit tier has the widest radii.
        assert!((0..16).all(|i| radius[i] == 0.0 && score[i] == head.sum(i, &wide)));
        assert!(radius[20] > 0.0 && radius[60] > 4.0 * radius[20]);
        assert!(TieredScreen::new(vec![]).is_err());
        let other: Vec<Box<dyn Screen>> =
            vec![Box::new(ExactRows::new(&head, 0..16, 16.0).unwrap()), Box::new(QuantizedScreen::uniform(&self::head(1, 8, 32), 4).unwrap())];
        assert!(TieredScreen::new(other).is_err(), "tiers of two dimensions");
        // What a quantizer says it stores is any number, and ends at the largest.
        let most = QuantizedScreen::from_decoded(&head, 0..48, head.values()[..48 * dim].to_vec(), u64::MAX - 1, "a copy").unwrap();
        assert_eq!(most.bytes_per_step(), u64::MAX);
        let tiers: Vec<Box<dyn Screen>> = vec![Box::new(most), Box::new(ExactRows::new(&head, 48..96, 16.0).unwrap())];
        assert_eq!(TieredScreen::new(tiers).unwrap().bytes_per_step(), u64::MAX);
    }
}

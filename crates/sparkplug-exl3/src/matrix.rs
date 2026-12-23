//! Routed-expert matrices as trellis sequences: the sub-tile layout, the two scale planes and
//! the expert record (ADR-010 "Decision details").
//!
//! A `[rows, cols]` matrix is cut into 16-row tiles and each tile into 16×16 sub-tiles
//! (GLOSSARY.md). A sub-tile is one trellis sequence; weight `8·ℓ + e` of the sequence is the
//! element `e` of lane `ℓ` of the A-operand fragment (WEIGHT_FORMAT.md §6.2), so a warp decodes a
//! sequence straight into its fragment registers. The decoded weight is
//! `raw(state) · sub_scale[tile, sub] · row_scale[row]`, both scales FP16.
use crate::trellis::{Decoder, Encoder, TailBiting, TrellisSpec};
use crate::Exl3Error;
use rayon::prelude::*;
use sparkplug_core::layouts::{frag_col, frag_row, ExpertGeom, ALIGN_TILE, W25_SIGN_MASK};
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16};

/// Edge of a sub-tile.
pub const SUB: usize = 16;
/// Weights of a sub-tile: the length of a trellis sequence.
pub const SEQ: usize = SUB * SUB;

/// `bytes` rounded up to whole 128-byte lines. What a `u64` does not count is `u64::MAX`.
pub(crate) const fn lines(bytes: u64) -> u64 {
    bytes.div_ceil(ALIGN_TILE).saturating_mul(ALIGN_TILE)
}

/// `(row, column)` inside the sub-tile of sequence position `i = 8·ℓ + e`.
#[inline]
pub const fn sub_pos(i: usize) -> (usize, usize) {
    (frag_row(i / 8, i % 8), frag_col(i / 8, i % 8))
}

/// A positive FP16 scale: the bit pattern and its value. Zero stays zero, overflow saturates.
fn fp16_scale(x: f32) -> (u16, f32) {
    if x.is_nan() || x <= 0.0 {
        return (0, 0.0);
    }
    let bits = f32_to_f16(x.min(65_504.0));
    (bits, f16_to_f32(bits))
}

/// The scales of the 16 rows of a tile, from their rms: the nearest FP16 number.
///
/// Below 2⁻²⁵ that is zero, which erases the row, and used to erase whole matrices of small weights. Such a row gets the
/// least positive scale instead, 2⁻²⁴, and the sub-tile scales make up for the rest. Zero is left for a row that is even
/// then four times quieter than the loudest one of its tile: the rows of a sub-tile share the error of the code, and that
/// would be larger than its weights.
fn row_scales(rms: &[f32]) -> impl Iterator<Item = (u16, f32)> + '_ {
    let least = f16_to_f32(1);
    let loudest = rms.iter().copied().fold(0f32, f32::max).min(least);
    rms.iter().map(move |&rms| fp16_scale(if rms > 0.0 && 4.0 * rms >= loudest { rms.max(least) } else { rms }))
}

/// Finds a scale that [`TrellisMatrix::quantize`] does not write: a negative one, an infinite one or a NaN.
fn check_scales(what: &str, scales: impl Iterator<Item = u16>) -> Result<(), Exl3Error> {
    match scales.enumerate().find(|&(_, s)| s >= 0x7C00) {
        Some((i, s)) => Err(Exl3Error::Record(format!("{what} {i} is {}", f16_to_f32(s)))),
        None => Ok(()),
    }
}

/// The FP16 numbers of a plane.
fn fp16s(plane: &[u8]) -> impl Iterator<Item = u16> + '_ {
    plane.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
}

/// Writes the raw values of sub-tile `sub` to their places in the 16 rows of its tile, each times `sub_scale` and the scale
/// of its row. The order is that of [`sub_pos`], two neighbours at a time: bit 1 of an element's index in its lane says
/// which half of the rows it is in, bit 2 which half of the columns.
fn place(raw: &[f32; SEQ], sub: usize, sub_scale: f32, row_scales: &[f32; SUB], tile: &mut [f32]) {
    let cols = tile.len() / SUB;
    let (top, bottom) = tile.split_at_mut(SUB / 2 * cols);
    for (r, lanes) in raw.chunks_exact(4 * 8).enumerate() {
        let columns = r * cols + sub * SUB..r * cols + (sub + 1) * SUB;
        let (top, bottom) = (&mut top[columns.clone()], &mut bottom[columns]);
        let (above, below) = (row_scales[r], row_scales[SUB / 2 + r]);
        for (l, lane) in lanes.chunks_exact(8).enumerate() {
            for p in 0..2 {
                top[2 * l + p] = lane[p] * sub_scale * above;
                bottom[2 * l + p] = lane[2 + p] * sub_scale * below;
                top[8 + 2 * l + p] = lane[4 + p] * sub_scale * above;
                bottom[8 + 2 * l + p] = lane[6 + p] * sub_scale * below;
            }
        }
    }
}

/// One matrix in the trellis format. The fields are public: [`Self::check`] says whether they fit together.
#[derive(Debug, Clone, PartialEq)]
pub struct TrellisMatrix {
    pub rows: usize,
    pub cols: usize,
    pub spec: TrellisSpec,
    /// FP16 bit patterns, one per row.
    pub row_scales: Vec<u16>,
    /// FP16 bit patterns, one per sub-tile, tile by tile.
    pub sub_scales: Vec<u16>,
    /// The trellis streams, `spec.stream_bytes()` each, in the order of `sub_scales`.
    pub streams: Vec<u8>,
}

impl TrellisMatrix {
    /// Whether `spec` can code a `[rows, cols]` matrix. No size of one that passes overflows: decoded it fits into memory,
    /// and stored it is smaller.
    fn check_shape(rows: usize, cols: usize, spec: &TrellisSpec) -> Result<(), Exl3Error> {
        spec.check()?;
        if spec.seq_len != SEQ {
            return Err(Exl3Error::Spec(format!("a sub-tile holds {SEQ} weights, the code holds {}", spec.seq_len)));
        }
        if rows == 0 || cols == 0 || rows % SUB != 0 || cols % SUB != 0 {
            return Err(Exl3Error::Shape(format!("[{rows}, {cols}] is not a whole number of 16×16 sub-tiles")));
        }
        if rows.checked_mul(cols).is_none_or(|weights| weights > isize::MAX as usize / size_of::<f32>()) {
            return Err(Exl3Error::Shape(format!("[{rows}, {cols}] is more than memory holds")));
        }
        Ok(())
    }

    /// Whether the planes are as long as the shape and the rate say, and every scale is one that [`Self::quantize`] writes.
    pub fn check(&self) -> Result<(), Exl3Error> {
        Self::check_shape(self.rows, self.cols, &self.spec)?;
        let subs = self.rows / SUB * (self.cols / SUB);
        let (got, want) = ([self.streams.len(), self.sub_scales.len(), self.row_scales.len()], [subs * self.spec.stream_bytes(), subs, self.rows]);
        if got != want {
            return Err(Exl3Error::Shape(format!(
                "{} stream bytes, {} sub-tile scales and {} row scales for [{}, {}], which has {want:?}",
                got[0], got[1], got[2], self.rows, self.cols
            )));
        }
        check_scales("sub-tile scale", self.sub_scales.iter().copied())?;
        check_scales("row scale", self.row_scales.iter().copied())
    }

    /// Bytes of the three planes `[streams, sub-tile scales, row scales]`, each padded to whole 128-byte lines.
    ///
    /// Any shape and any code have a size, also those that [`Self::check`] refuses. A plane of more bytes than a `u64`
    /// counts has `u64::MAX`, and so has every sum it is a part of: no shape makes a size small again.
    pub fn plane_bytes(rows: usize, cols: usize, spec: &TrellisSpec) -> [u64; 3] {
        let subs = ((rows / SUB) as u64).saturating_mul((cols / SUB) as u64);
        [lines(subs.saturating_mul(spec.stream_bytes() as u64)), lines(subs.saturating_mul(2)), lines((rows as u64).saturating_mul(2))]
    }

    /// Bytes of a `[rows, cols]` matrix in a record: its three planes.
    fn matrix_bytes(rows: usize, cols: usize, spec: &TrellisSpec) -> u64 {
        Self::plane_bytes(rows, cols, spec).iter().fold(0, |bytes, &plane| bytes.saturating_add(plane))
    }

    /// Bytes this matrix occupies in a record.
    pub fn stored_bytes(&self) -> u64 {
        Self::matrix_bytes(self.rows, self.cols, &self.spec)
    }

    /// Stored bits per weight, scales and padding included.
    pub fn bits_per_weight(&self) -> f64 {
        self.stored_bytes() as f64 * 8.0 / (self.rows as f64 * self.cols as f64)
    }

    /// Quantizes `w` (row-major, already in the basis the kernel multiplies in).
    ///
    /// Refuses weights that are not finite, and weights that two FP16 scales cannot reach: a sub-tile with an rms above
    /// 4·10⁹. Weights below 10⁻¹⁵ round to zero.
    pub fn quantize(w: &[f32], rows: usize, cols: usize, spec: TrellisSpec, tail: TailBiting) -> Result<Self, Exl3Error> {
        Self::check_shape(rows, cols, &spec)?;
        if w.len() != rows * cols {
            return Err(Exl3Error::Shape(format!("{} weights for [{rows}, {cols}]", w.len())));
        }
        if w.iter().any(|v| !v.is_finite()) {
            return Err(Exl3Error::NonFinite);
        }
        let rms: Vec<f32> = w.chunks_exact(cols).map(|row| (row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / cols as f64).sqrt() as f32).collect();
        let scales: Vec<(u16, f32)> = rms.chunks_exact(SUB).flat_map(row_scales).collect();
        let subs_per_tile = cols / SUB;
        let mut sub_scales = vec![0u16; rows / SUB * subs_per_tile];
        let mut streams = vec![0u8; sub_scales.len() * spec.stream_bytes()];
        // A unit-rms random code serves a source of rms 1/ρ best, ρ² = 1 − 2^(−2·rate) (the
        // reproduction of a Gaussian at the rate-distortion bound has variance σ² − D).
        let rho = (1.0 - 2f64.powf(-2.0 * spec.rate_bpw())).sqrt() as f32;
        streams.par_chunks_mut(spec.stream_bytes()).zip(sub_scales.par_iter_mut()).enumerate().try_for_each_init(
            || (Encoder::new(spec, tail), [0f32; SEQ]),
            |(enc, x), (idx, (stream, scale))| -> Result<(), Exl3Error> {
                let (r0, c0) = (idx / subs_per_tile * SUB, idx % subs_per_tile * SUB);
                for (i, v) in x.iter_mut().enumerate() {
                    let (r, c) = sub_pos(i);
                    let rs = scales[r0 + r].1;
                    *v = if rs > 0.0 { w[(r0 + r) * cols + c0 + c] / rs } else { 0.0 };
                }
                let sigma = (x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / SEQ as f64).sqrt() as f32;
                if sigma == 0.0 {
                    return Ok(());
                }
                let unit = sigma * rho;
                x.iter_mut().for_each(|v| *v /= unit);
                enc.encode(x, stream)?;
                // Least-squares gain of the chosen path, then into units of the raw code. A scale is not negative: a path that
                // points away from the weights, as a code of four states can leave no better one, is best left out.
                let (num, den) = enc.values().zip(x.iter()).fold((0f64, 0f64), |(n, d), (c, &xi)| (n + c as f64 * xi as f64, d + c as f64 * c as f64));
                let gain = if num > 0.0 && den > 0.0 { (num / den) as f32 } else { 0.0 };
                let raw_scale = unit * gain / enc.code_rms();
                // FP16 rounds to infinity from here on. Where a row scale saturates, this scale makes up for it; nothing makes up
                // for this one.
                if raw_scale >= 65_520.0 {
                    return Err(Exl3Error::NonFinite);
                }
                *scale = fp16_scale(raw_scale).0;
                Ok(())
            },
        )?;
        Ok(TrellisMatrix { rows, cols, spec, row_scales: scales.iter().map(|s| s.0).collect(), sub_scales, streams })
    }

    /// Decodes the matrix, row-major. Panics if it does not pass [`Self::check`].
    pub fn dequantize(&self) -> Vec<f32> {
        self.check().expect("the planes of the matrix fit together");
        let (subs, bytes) = (self.cols / SUB, self.spec.stream_bytes());
        let mut out = vec![0f32; self.rows * self.cols];
        let tiles = out.par_chunks_mut(SUB * self.cols).zip(self.row_scales.par_chunks(SUB));
        let codes = self.streams.par_chunks(subs * bytes).zip(self.sub_scales.par_chunks(subs));
        tiles.zip(codes).for_each_init(
            || (Decoder::new(self.spec), [0f32; SEQ]),
            |(decoder, raw), ((tile, row_scales), (streams, sub_scales))| {
                let row_scales: [f32; SUB] = std::array::from_fn(|r| f16_to_f32(row_scales[r]));
                for (sub, (stream, &scale)) in streams.chunks_exact(bytes).zip(sub_scales).enumerate() {
                    decoder.decode(stream, raw);
                    place(raw, sub, f16_to_f32(scale), &row_scales, tile);
                }
            },
        );
        out
    }

    /// Appends the planes of the matrix, one that passes [`Self::check`], to a record.
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        let [streams, subs, rows] = Self::plane_bytes(self.rows, self.cols, &self.spec);
        let start = out.len();
        out.extend_from_slice(&self.streams);
        out.resize(start + streams as usize, 0);
        out.extend(self.sub_scales.iter().flat_map(|s| s.to_le_bytes()));
        out.resize(start + (streams + subs) as usize, 0);
        out.extend(self.row_scales.iter().flat_map(|s| s.to_le_bytes()));
        out.resize(start + (streams + subs + rows) as usize, 0);
    }

    /// The planes `[streams, sub-tile scales, row scales]` of what [`Self::write`] wrote and of nothing else, without their
    /// padding. Every bit stream is a valid one, so all that can be wrong is a scale that is negative or not finite, or
    /// padding that is not zero.
    fn planes<'a>(bytes: &'a [u8], rows: usize, cols: usize, spec: &TrellisSpec) -> Result<[&'a [u8]; 3], Exl3Error> {
        Self::check_shape(rows, cols, spec)?;
        let [streams, sub_scales, row_scales] = Self::plane_bytes(rows, cols, spec).map(|v| v as usize);
        if bytes.len() != streams + sub_scales + row_scales {
            return Err(Exl3Error::Record(format!("{} bytes for a matrix of {}", bytes.len(), streams + sub_scales + row_scales)));
        }
        let used = |what: &str, plane: &'a [u8], n: usize| {
            let (used, padding) = plane.split_at(n);
            if padding.iter().any(|&b| b != 0) {
                return Err(Exl3Error::Record(format!("the padding after the {what}s is not zero")));
            }
            Ok(used)
        };
        let subs = rows / SUB * (cols / SUB);
        let (streams, scales) = bytes.split_at(streams);
        let (sub_scales, row_scales) = scales.split_at(sub_scales);
        let streams = used("bit stream", streams, subs * spec.stream_bytes())?;
        let sub_scales = used("sub-tile scale", sub_scales, 2 * subs)?;
        check_scales("sub-tile scale", fp16s(sub_scales))?;
        let row_scales = used("row scale", row_scales, 2 * rows)?;
        check_scales("row scale", fp16s(row_scales))?;
        Ok([streams, sub_scales, row_scales])
    }

    fn read(bytes: &[u8], rows: usize, cols: usize, spec: TrellisSpec) -> Result<Self, Exl3Error> {
        let [streams, sub_scales, row_scales] = Self::planes(bytes, rows, cols, &spec)?;
        Ok(TrellisMatrix { rows, cols, spec, row_scales: fp16s(row_scales).collect(), sub_scales: fp16s(sub_scales).collect(), streams: streams.to_vec() })
    }
}

/// One routed expert, `W1 [n_mid, k_lat]` and `W2 [k_lat, n_mid]`, in the trellis format.
#[derive(Debug, Clone, PartialEq)]
pub struct TrellisExpert {
    pub w1: TrellisMatrix,
    pub w2: TrellisMatrix,
}

impl TrellisExpert {
    /// Bytes of one record `[W1 streams | W1 sub-tile scales | W1 row scales | W2 …]`.
    pub fn record_size(geom: ExpertGeom, spec: &TrellisSpec) -> u64 {
        Self::split_record_size(geom, spec, spec)
    }

    /// Bytes of one record whose two matrices have different codes: `W1` as `w1`, `W2` as `w2`.
    /// Rates of 3 and 4 half-bits make a record of 1.75 bits per weight out of two half-bit codes.
    /// Saturates at `u64::MAX`, as the planes do ([`TrellisMatrix::plane_bytes`]).
    pub fn split_record_size(geom: ExpertGeom, w1: &TrellisSpec, w2: &TrellisSpec) -> u64 {
        TrellisMatrix::matrix_bytes(geom.n_mid, geom.k_lat, w1).saturating_add(TrellisMatrix::matrix_bytes(geom.k_lat, geom.n_mid, w2))
    }

    pub fn quantize(w1: &[f32], w2: &[f32], geom: ExpertGeom, spec: TrellisSpec, tail: TailBiting) -> Result<Self, Exl3Error> {
        Self::quantize_split(w1, w2, geom, spec, spec, tail)
    }

    /// Quantizes `W1` with `spec_w1` and `W2` with `spec_w2`.
    pub fn quantize_split(w1: &[f32], w2: &[f32], geom: ExpertGeom, spec_w1: TrellisSpec, spec_w2: TrellisSpec, tail: TailBiting) -> Result<Self, Exl3Error> {
        Ok(TrellisExpert {
            w1: TrellisMatrix::quantize(w1, geom.n_mid, geom.k_lat, spec_w1, tail)?,
            w2: TrellisMatrix::quantize(w2, geom.k_lat, geom.n_mid, spec_w2, tail)?,
        })
    }

    pub fn dequantize(&self) -> (Vec<f32>, Vec<f32>) {
        (self.w1.dequantize(), self.w2.dequantize())
    }

    /// [`TrellisMatrix::check`] of both matrices.
    pub fn check(&self) -> Result<(), Exl3Error> {
        self.w1.check()?;
        self.w2.check()
    }

    /// The bytes of the record. Panics if the expert does not pass [`Self::check`].
    pub fn to_record(&self) -> Vec<u8> {
        self.check().expect("the planes of both matrices fit together");
        let mut out = Vec::with_capacity((self.w1.stored_bytes() + self.w2.stored_bytes()) as usize);
        self.write(&mut out);
        out
    }

    /// Appends the record of an expert that passes [`Self::check`].
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        self.w1.write(out);
        self.w2.write(out);
    }

    pub fn from_record(bytes: &[u8], geom: ExpertGeom, spec: TrellisSpec) -> Result<Self, Exl3Error> {
        Self::from_split_record(bytes, geom, spec, spec)
    }

    /// Reads a record whose `W1` was written with `spec_w1` and whose `W2` with `spec_w2`.
    pub fn from_split_record(bytes: &[u8], geom: ExpertGeom, spec_w1: TrellisSpec, spec_w2: TrellisSpec) -> Result<Self, Exl3Error> {
        let (w1, w2) = Self::split(bytes, geom, &spec_w1, &spec_w2)?;
        Ok(TrellisExpert { w1: TrellisMatrix::read(w1, geom.n_mid, geom.k_lat, spec_w1)?, w2: TrellisMatrix::read(w2, geom.k_lat, geom.n_mid, spec_w2)? })
    }

    /// The error of [`Self::from_split_record`], if there is one, without a copy of the record.
    pub(crate) fn check_split_record(bytes: &[u8], geom: ExpertGeom, spec_w1: &TrellisSpec, spec_w2: &TrellisSpec) -> Result<(), Exl3Error> {
        let (w1, w2) = Self::split(bytes, geom, spec_w1, spec_w2)?;
        TrellisMatrix::planes(w1, geom.n_mid, geom.k_lat, spec_w1)?;
        TrellisMatrix::planes(w2, geom.k_lat, geom.n_mid, spec_w2)?;
        Ok(())
    }

    /// The bytes of `W1` and of `W2` in a record.
    fn split<'a>(bytes: &'a [u8], geom: ExpertGeom, spec_w1: &TrellisSpec, spec_w2: &TrellisSpec) -> Result<(&'a [u8], &'a [u8]), Exl3Error> {
        // Before their sizes are computed: a geometry can be too large for that.
        TrellisMatrix::check_shape(geom.n_mid, geom.k_lat, spec_w1)?;
        TrellisMatrix::check_shape(geom.k_lat, geom.n_mid, spec_w2)?;
        let size = Self::split_record_size(geom, spec_w1, spec_w2);
        if bytes.len() as u64 != size {
            return Err(Exl3Error::Record(format!("{} bytes for a record of {size}", bytes.len())));
        }
        Ok(bytes.split_at(TrellisMatrix::matrix_bytes(geom.n_mid, geom.k_lat, spec_w1) as usize))
    }
}

/// Columns that the input rotation mixes with one another.
const WHT: usize = 64;

/// The rows of a matrix that the input rotation can work on.
fn rows_of(w: &mut [f32], cols: usize) -> std::slice::ChunksExactMut<'_, f32> {
    assert!(cols > 0 && cols % WHT == 0 && w.len() % cols == 0, "{} weights are not whole rows of {cols} columns, a multiple of {WHT}", w.len());
    w.chunks_exact_mut(cols)
}

/// The W25 input rotation `H(sign ⊙ x) / 8` on every 64-column block of every row (WEIGHT_FORMAT.md §6.5): the numbers of
/// [`sparkplug_core::numerics::wht64_rotate`]. Panics if `w` is not whole rows or a row not whole blocks.
pub fn rotate_input(w: &mut [f32], cols: usize) {
    for row in rows_of(w, cols) {
        flip_signs(row);
        hadamard(row);
    }
}

/// The inverse of [`rotate_input`]: `sign ⊙ H(y) / 8`.
pub fn unrotate_input(w: &mut [f32], cols: usize) {
    for row in rows_of(w, cols) {
        hadamard(row);
        flip_signs(row);
    }
}

/// `sign ⊙ x` on every block of a row.
fn flip_signs(row: &mut [f32]) {
    const SIGNS: [u32; WHT] = {
        let (mut signs, mut i) = ([0; WHT], 0);
        while i < WHT {
            signs[i] = ((W25_SIGN_MASK >> i) as u32 & 1) << 31;
            i += 1;
        }
        signs
    };
    for block in row.chunks_exact_mut(WHT) {
        for (v, sign) in block.iter_mut().zip(SIGNS) {
            *v = f32::from_bits(v.to_bits() ^ sign);
        }
    }
}

/// `H(x) / 8` on every block of a row. The six stages of the transform in three passes over the row, not block by block:
/// a loop as long as a row is one that the compiler turns into vector code.
fn hadamard(row: &mut [f32]) {
    two_stages::<1>(row, 1.0);
    two_stages::<4>(row, 1.0);
    two_stages::<16>(row, 0.125);
}

/// The stage of the transform that pairs elements `H` apart and the one that pairs them `2·H` apart, then a factor.
#[inline(always)]
fn two_stages<const H: usize>(row: &mut [f32], factor: f32) {
    for four in row.chunks_exact_mut(4 * H) {
        let (ab, cd) = four.split_at_mut(2 * H);
        let ((a, b), (c, d)) = (ab.split_at_mut(H), cd.split_at_mut(H));
        for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
            let (p, q, r, s) = (*a + *b, *a - *b, *c + *d, *c - *d);
            (*a, *b, *c, *d) = ((p + r) * factor, (q + s) * factor, (p - r) * factor, (q - s) * factor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::Codebook;
    use crate::metrics::{relative_mse, sqnr_db};
    use crate::synth::{expert_like, gaussian, random_bytes, uniform_at, ExpertLike};
    use sparkplug_core::numerics::wht64_rotate;

    fn spec(l: u32, h: u32) -> TrellisSpec {
        TrellisSpec::new(l, h, SEQ, Codebook::Inst3).unwrap()
    }

    /// A matrix of random bit streams with the scales `scale` draws from numbers in `[0, 1)`.
    fn random_matrix(seed: u64, rows: usize, cols: usize, spec: TrellisSpec, scale: impl Fn(f32) -> u16) -> TrellisMatrix {
        let subs = rows / SUB * (cols / SUB);
        let scales = |stream: u32, n: usize| (0..n as u64).map(|i| scale(uniform_at(seed, stream, i))).collect();
        TrellisMatrix {
            rows,
            cols,
            spec,
            row_scales: scales(20, rows),
            sub_scales: scales(21, subs),
            streams: random_bytes(seed, 22, subs * spec.stream_bytes()),
        }
    }

    #[test]
    fn sequence_order_covers_the_sub_tile_once() {
        let mut seen = [false; SEQ];
        for i in 0..SEQ {
            let (r, c) = sub_pos(i);
            assert!(r < SUB && c < SUB && !seen[r * SUB + c]);
            seen[r * SUB + c] = true;
        }
    }

    /// `raw · sub_scale · row_scale`, multiplied in this order and stored where [`sub_pos`] says: every other way to decode
    /// has to give these bits.
    #[test]
    fn dequantizing_is_the_definition_weight_by_weight() {
        // Zero, subnormal, ordinary and the largest scales, and a mix of all the finite ones.
        let scales: [fn(f32) -> u16; 5] = [|_| 0, |u| (u * 1024.0) as u16, |u| f32_to_f16(0.01 + u), |_| 0x7BFF, |u| (u * 31_744.0) as u16];
        for (i, (rows, cols)) in [(16, 16), (16, 80), (80, 16), (48, 64)].into_iter().enumerate() {
            for h in 2..=16 {
                for (l, codebook) in [(16, Codebook::Inst3), (9, Codebook::Mad1)] {
                    let spec = TrellisSpec::new(l, h, SEQ, codebook).unwrap();
                    let m = random_matrix(100 * h as u64 + i as u64, rows, cols, spec, scales[(h as usize + i) % 5]);
                    let decoded = m.dequantize();
                    for (at, v) in decoded.iter().enumerate() {
                        let (r, c) = (at / cols, at % cols);
                        let sub = r / SUB * (cols / SUB) + c / SUB;
                        let i = (0..SEQ).find(|&i| sub_pos(i) == (r % SUB, c % SUB)).unwrap();
                        let state = crate::trellis::window(&m.streams[sub * spec.stream_bytes()..][..spec.stream_bytes()], spec.offset(i), l);
                        let want = codebook.raw(state) * f16_to_f32(m.sub_scales[sub]) * f16_to_f32(m.row_scales[r]);
                        assert_eq!(v.to_bits(), want.to_bits(), "{spec:?}: weight [{r}, {c}] of [{rows}, {cols}]");
                    }
                }
            }
        }
    }

    #[test]
    fn record_sizes_of_the_routed_expert() {
        let geom = ExpertGeom { n_mid: 4096, k_lat: 768 };
        let sizes: Vec<u64> = [3, 4, 5, 6, 7, 8].iter().map(|&h| TrellisExpert::record_size(geom, &TrellisSpec::recipe(h).unwrap())).collect();
        assert_eq!(sizes, [1_238_528, 1_631_744, 2_024_960, 2_418_176, 2_811_392, 3_204_608]);
        // Streams are 393,216 bytes per half-bit; the scales add 58,880 bytes, 0.0749 bits per weight.
        assert!(sizes.windows(2).all(|w| w[1] - w[0] == 393_216));
        assert_eq!(sizes[0] - 3 * 393_216, 58_880);
        // Every plane is whole 128-byte lines without padding at this geometry.
        for h in 3..=8 {
            let planes = TrellisMatrix::plane_bytes(4096, 768, &TrellisSpec::recipe(h).unwrap());
            assert_eq!(planes, [196_608 * h as u64, 24_576, 8_192]);
        }
    }

    #[test]
    fn round_trip_through_a_record() {
        let geom = ExpertGeom { n_mid: 64, k_lat: 32 };
        let s = spec(8, 5);
        let (w1, w2) = (gaussian(1, 64 * 32), gaussian(2, 32 * 64));
        let expert = TrellisExpert::quantize(&w1, &w2, geom, s, TailBiting::TwoPass).unwrap();
        let record = expert.to_record();
        assert_eq!(record.len() as u64, TrellisExpert::record_size(geom, &s));
        assert_eq!(record.len() % 128, 0);
        let back = TrellisExpert::from_record(&record, geom, s).unwrap();
        assert_eq!(back, expert);
        assert_eq!(back.dequantize(), expert.dequantize());
        assert!(TrellisExpert::from_record(&record[1..], geom, s).is_err());
        // 8 sub-tiles of 80 bytes and 8 + 64 or 32 scales, padded to lines: the small geometry pays for padding.
        assert_eq!(expert.w1.stored_bytes(), 640 + 128 + 128);
        assert_eq!(expert.w2.stored_bytes(), 640 + 128 + 128);
    }

    #[test]
    fn a_record_can_hold_two_rates() {
        // The routed expert at 1.5 and 2.0 bits: 1.75 bits of bit streams, 1,435,136 bytes.
        let geom = ExpertGeom { n_mid: 4096, k_lat: 768 };
        let (low, high) = (TrellisSpec::recipe(3).unwrap(), TrellisSpec::recipe(4).unwrap());
        assert_eq!(TrellisExpert::split_record_size(geom, &low, &high), 1_435_136);
        assert_eq!(TrellisExpert::split_record_size(geom, &low, &high), TrellisExpert::split_record_size(geom, &high, &low));
        assert_eq!(TrellisExpert::split_record_size(geom, &high, &high), TrellisExpert::record_size(geom, &high));
        assert_eq!(2 * 1_435_136, TrellisExpert::record_size(geom, &low) + TrellisExpert::record_size(geom, &high));

        let geom = ExpertGeom { n_mid: 64, k_lat: 32 };
        let (s1, s2) = (spec(8, 3), spec(8, 4));
        let (w1, w2) = (gaussian(11, 64 * 32), gaussian(12, 32 * 64));
        let expert = TrellisExpert::quantize_split(&w1, &w2, geom, s1, s2, TailBiting::TwoPass).unwrap();
        let record = expert.to_record();
        assert_eq!(record.len() as u64, TrellisExpert::split_record_size(geom, &s1, &s2));
        assert_eq!(TrellisExpert::from_split_record(&record, geom, s1, s2).unwrap(), expert);
        assert!(TrellisExpert::from_split_record(&record, geom, s2, s2).is_err(), "a record of another size");
        // A record does not say which matrix has which rate, and both orders have one size: the rates
        // belong to the header. Read the other way round the record is another expert.
        let same = match TrellisExpert::from_split_record(&record, geom, s2, s1) {
            Ok(swapped) => swapped.dequantize() == expert.dequantize(),
            Err(_) => false,
        };
        assert!(!same, "the two rates are not interchangeable");
        // Each matrix is coded as it would be alone, so the error of the record is the mean of the two.
        let (d1, d2) = expert.dequantize();
        let alone = TrellisMatrix::quantize(&w2, 32, 64, s2, TailBiting::TwoPass).unwrap().dequantize();
        assert_eq!(d2, alone);
        assert!(sqnr_db(&w2, &d2) > sqnr_db(&w1, &d1) + 1.5, "the matrix with the extra half bit is the better one");
    }

    #[test]
    fn sqnr_rises_by_about_three_decibels_per_half_bit() {
        let (rows, cols) = (32, 128);
        let w = gaussian(77, rows * cols);
        let sqnr: Vec<f64> = [4, 5, 6, 7, 8]
            .iter()
            .map(|&h| sqnr_db(&w, &TrellisMatrix::quantize(&w, rows, cols, spec(10, h), TailBiting::TwoPass).unwrap().dequantize()))
            .collect();
        assert!(sqnr[0] > 10.2, "2.0 bits at L 10: {sqnr:?}");
        assert!(sqnr.windows(2).all(|p| p[1] - p[0] > 1.5 && p[1] - p[0] < 3.6), "steps of {sqnr:?}");
    }

    #[test]
    fn row_scales_absorb_uneven_rows_and_zero_rows_decode_to_zero() {
        let (rows, cols) = (32, 64);
        let flat = gaussian(5, rows * cols);
        let mut uneven = flat.clone();
        for (r, row) in uneven.chunks_exact_mut(cols).enumerate() {
            let gain = [1.0f32, 30.0, 0.01, 4.0][r % 4];
            row.iter_mut().for_each(|v| *v *= gain);
        }
        uneven[3 * cols..4 * cols].fill(0.0);
        let s = spec(8, 6);
        let q = TrellisMatrix::quantize(&uneven, rows, cols, s, TailBiting::TwoPass).unwrap();
        let d = q.dequantize();
        assert!(d[3 * cols..4 * cols].iter().all(|&v| v == 0.0));
        // Rows 16..32 form a tile the zero row is not part of: scaled or not, each row keeps its
        // own relative error, so no row pays for a loud neighbour.
        let flat_decoded = TrellisMatrix::quantize(&flat, rows, cols, s, TailBiting::TwoPass).unwrap().dequantize();
        for r in 16..rows {
            let row_db = sqnr_db(&uneven[r * cols..(r + 1) * cols], &d[r * cols..(r + 1) * cols]);
            let flat_db = sqnr_db(&flat[r * cols..(r + 1) * cols], &flat_decoded[r * cols..(r + 1) * cols]);
            assert!((row_db - flat_db).abs() < 0.5, "row {r}: {row_db} dB scaled, {flat_db} dB unscaled");
        }
        assert!(sqnr_db(&uneven, &d) > 13.0, "the loud rows carry the energy and are coded as well as any other");
        let zero = TrellisMatrix::quantize(&vec![0.0; rows * cols], rows, cols, s, TailBiting::TwoPass).unwrap();
        assert!(zero.dequantize().iter().all(|&v| v == 0.0));
    }

    /// A row below 2⁻²⁵ had the scale zero and lost its weights, and `quantize` said nothing.
    #[test]
    fn a_quiet_row_keeps_a_scale_unless_the_code_would_drown_it() {
        let least = 2f32.powi(-24);
        let bits = |rms: [f32; 4]| row_scales(&rms).map(|(bits, _)| bits).collect::<Vec<u16>>();
        // Ordinary rows have the nearest FP16 number, whoever their neighbours are, and rows of zeros have zero.
        for rms in [1.0, 0.02, 1.7e-5, 65_504.0, 3e30, 1.5 * least, 0.51 * least] {
            assert_eq!(bits([rms, 0.0, 1.0, rms]), [fp16_scale(rms).0, 0, 0x3C00, fp16_scale(rms).0], "rms {rms}");
        }
        assert_eq!(bits([0.0; 4]), [0; 4]);
        // The rows of a quiet tile have the least scale there is. One that is far quieter than the others is left out.
        assert_eq!(bits([0.4 * least; 4]), [1; 4]);
        assert_eq!(bits([1e-9, 0.9e-9, 0.3e-9, 0.2e-9]), [1, 1, 1, 0]);
        assert_eq!(bits([1e-30, 1e-30, 0.0, 1e-38]), [1, 1, 0, 0]);
        assert_eq!(bits([1.0, 0.4 * least, 0.26 * least, 0.24 * least]), [0x3C00, 1, 1, 0]);
        // Every scale is the value of its bits.
        assert!(row_scales(&[1e-9, 0.02, 3e30, 0.0]).all(|(bits, scale)| scale == f16_to_f32(bits)));
    }

    /// From 10⁻¹² to 10³⁷ a matrix is coded as well as at an rms of 1, or refused. It used to decode to zeros from 10⁻⁸ down,
    /// and at 10¹⁰ half of its decibels were gone.
    #[test]
    fn the_quality_does_not_depend_on_the_unit_of_the_weights() {
        let (rows, cols) = (32, 64);
        let w = gaussian(5, rows * cols);
        let sqnr = |factor: f32| -> Result<f64, Exl3Error> {
            let scaled: Vec<f32> = w.iter().map(|v| v * factor).collect();
            let m = TrellisMatrix::quantize(&scaled, rows, cols, spec(8, 4), TailBiting::TwoPass)?;
            m.check()?;
            Ok(sqnr_db(&scaled, &m.dequantize()))
        };
        let plain = sqnr(1.0).unwrap();
        for exponent in -12..=37 {
            let got = sqnr(10f32.powi(exponent));
            match got {
                Ok(db) => assert!(exponent <= 9 && (db - plain).abs() < 0.6, "10^{exponent}: {db} dB, {plain} dB at 1"),
                Err(e) => assert!(exponent > 9 && e == Exl3Error::NonFinite, "10^{exponent}: {e}"),
            }
        }
        // What is below the product of the two least scales rounds to zero, as in any format.
        assert_eq!(sqnr(1e-20), Ok(0.0));
        // One loud weight is enough, wherever it is.
        for at in [0, 777, rows * cols - 1] {
            let mut loud = w.clone();
            loud[at] = f32::MAX;
            assert_eq!(TrellisMatrix::quantize(&loud, rows, cols, spec(8, 4), TailBiting::TwoPass), Err(Exl3Error::NonFinite));
        }
    }

    /// Powers of two only move the exponents of the row scales, as long as FP16 has room for them.
    #[test]
    fn a_power_of_two_leaves_the_bit_streams_alone() {
        let (rows, cols) = (32, 64);
        let w = expert_like(8, rows, cols, &ExpertLike { base: 1.0, ..ExpertLike::default() });
        let quantize = |k: i32| {
            let scaled: Vec<f32> = w.iter().map(|v| v * 2f32.powi(k)).collect();
            TrellisMatrix::quantize(&scaled, rows, cols, spec(8, 5), TailBiting::TwoPass).unwrap()
        };
        let one = quantize(0);
        for k in -12..=12 {
            let other = quantize(k);
            assert_eq!((&other.streams, &other.sub_scales), (&one.streams, &one.sub_scales), "2^{k}");
            assert!(other.row_scales.iter().zip(&one.row_scales).all(|(&a, &b)| a as i32 == b as i32 + (k << 10)), "2^{k}");
        }
    }

    /// A code of few states has no path that points towards some sequences. Its gain was 1 then, and the relative squared
    /// error up to 1.77. That of zeros is 1.
    #[test]
    fn no_sub_tile_is_worse_than_zeros() {
        let mut left_out = 0;
        for l in 2..=4 {
            for h in 2..=2 * l {
                for codebook in [Codebook::Inst3, Codebook::Mad1] {
                    let s = TrellisSpec::new(l, h, SEQ, codebook).unwrap();
                    let noise = gaussian(h as u64, SEQ);
                    let sequences = [vec![1.0; SEQ], vec![-1.0; SEQ], noise.iter().map(|v| v.abs()).collect(), noise.iter().map(|v| -v.abs()).collect(), noise];
                    for w in &sequences {
                        let m = TrellisMatrix::quantize(w, SUB, SUB, s, TailBiting::TwoPass).unwrap();
                        let error = relative_mse(w, &m.dequantize());
                        assert!(error <= 1.0 + 1e-6, "{s:?}: a relative squared error of {error}");
                        left_out += (m.sub_scales == [0]) as usize;
                    }
                }
            }
        }
        assert!(left_out > 0, "some of these sequences are the ones");
    }

    #[test]
    fn the_result_does_not_depend_on_the_thread_count() {
        let (rows, cols) = (32, 64);
        let w = gaussian(9, rows * cols);
        let s = spec(8, 7);
        let many = TrellisMatrix::quantize(&w, rows, cols, s, TailBiting::TwoPass).unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| TrellisMatrix::quantize(&w, rows, cols, s, TailBiting::TwoPass).unwrap());
        assert_eq!(many, one);
    }

    #[test]
    fn the_input_rotation_keeps_the_error_and_tames_outliers() {
        let (rows, cols) = (32, 128);
        let w = expert_like(21, rows, cols, &ExpertLike::default());
        let s = spec(10, 6);
        let plain = sqnr_db(&w, &TrellisMatrix::quantize(&w, rows, cols, s, TailBiting::TwoPass).unwrap().dequantize());
        let mut rotated = w.clone();
        rotate_input(&mut rotated, cols);
        let mut decoded = TrellisMatrix::quantize(&rotated, rows, cols, s, TailBiting::TwoPass).unwrap().dequantize();
        let in_rotated_basis = sqnr_db(&rotated, &decoded);
        unrotate_input(&mut decoded, cols);
        let in_weight_basis = sqnr_db(&w, &decoded);
        assert!((in_rotated_basis - in_weight_basis).abs() < 0.01, "an orthonormal rotation keeps the error: {in_rotated_basis} against {in_weight_basis}");
        assert!(in_weight_basis > plain + 2.0, "rotated {in_weight_basis} dB, not rotated {plain} dB");
        let mut back = rotated.clone();
        unrotate_input(&mut back, cols);
        assert!(back.iter().zip(w.iter()).all(|(a, b)| (a - b).abs() <= 1e-6), "rotating back restores the weights");
    }

    /// The transform of the converter, block by block, is the oracle: the same operations, so the same bits.
    #[test]
    fn the_rotation_has_the_bits_of_the_converters() {
        for cols in [64, 128, 768] {
            let mut w = gaussian(cols as u64, 9 * cols);
            // Zeros of both signs, subnormal numbers, sums that overflow, an infinity and a NaN: a row each.
            w[cols..2 * cols].iter_mut().enumerate().for_each(|(i, v)| *v = if i % 3 == 0 { -0.0 } else { 0.0 });
            w[2 * cols..3 * cols].iter_mut().for_each(|v| *v *= 1e-41);
            w[3 * cols..4 * cols].iter_mut().for_each(|v| *v *= 1e38);
            w[4 * cols + 5] = f32::INFINITY;
            w[5 * cols + 63] = f32::NAN;
            let bits = |w: &[f32]| w.iter().map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() }).collect::<Vec<u32>>();

            let (mut got, mut want) = (w.clone(), w.clone());
            rotate_input(&mut got, cols);
            want.chunks_exact_mut(cols).for_each(|row| wht64_rotate(row, W25_SIGN_MASK));
            assert_eq!(bits(&got), bits(&want), "{cols} columns");

            let (mut got, mut want) = (w.clone(), w);
            unrotate_input(&mut got, cols);
            for row in want.chunks_exact_mut(cols) {
                wht64_rotate(row, 0);
                row.iter_mut().enumerate().filter(|(i, _)| (W25_SIGN_MASK >> (i % 64)) & 1 == 1).for_each(|(_, v)| *v = -*v);
            }
            assert_eq!(bits(&got), bits(&want), "{cols} columns, back");
        }
        rotate_input(&mut [], 64);
    }

    /// The weights behind the last whole row stayed as they were.
    #[test]
    #[should_panic(expected = "100 weights are not whole rows of 64 columns")]
    fn a_part_of_a_row_is_not_rotated() {
        rotate_input(&mut [1.0; 100], 64);
    }

    #[test]
    #[should_panic(expected = "are not whole rows of 96 columns, a multiple of 64")]
    fn a_part_of_a_block_is_not_rotated_back() {
        unrotate_input(&mut [1.0; 192], 96);
    }

    /// Their sizes overflowed: a panic in a debug build, and a size that is too small in any other.
    #[test]
    fn shapes_that_no_memory_holds_are_refused() {
        let s = spec(8, 4);
        for (rows, cols) in [(1 << 40, 1 << 40), (1 << 32, 1 << 32), (usize::MAX & !15, 16), (16, usize::MAX & !15), (1 << 31, 1 << 31)] {
            assert!(matches!(TrellisMatrix::quantize(&[], rows, cols, s, TailBiting::TwoPass), Err(Exl3Error::Shape(_))), "[{rows}, {cols}]");
            let geom = ExpertGeom { n_mid: rows, k_lat: cols };
            assert!(matches!(TrellisExpert::from_record(&[], geom, s), Err(Exl3Error::Shape(_))), "[{rows}, {cols}]");
        }
        for (rows, cols) in [(0, 16), (16, 0), (0, 0), (8, 16), (16, 24)] {
            let geom = ExpertGeom { n_mid: rows, k_lat: cols };
            assert!(matches!(TrellisExpert::from_record(&[], geom, s), Err(Exl3Error::Shape(_))), "[{rows}, {cols}]");
        }
    }

    /// The sizes of what `check_shape` refuses wrapped around: a panic in a debug build, and in any other a record of
    /// [2^34, 2^34] at 2.0 bits that is smaller than one of [4096, 768].
    #[test]
    fn a_size_too_large_to_count_is_not_a_small_one() {
        let (s, low) = (spec(8, 4), spec(8, 2));
        let matrix = |rows: usize, cols: usize, spec: TrellisSpec| TrellisMatrix { rows, cols, spec, row_scales: vec![], sub_scales: vec![], streams: vec![] };
        for (rows, cols) in [(1 << 34, 1 << 34), (usize::MAX & !15, 16), (16, usize::MAX & !15), (usize::MAX, usize::MAX), (1 << 62, 1 << 62)] {
            let geom = ExpertGeom { n_mid: rows, k_lat: cols };
            assert_eq!((TrellisExpert::record_size(geom, &s), TrellisExpert::split_record_size(geom, &low, &s)), (u64::MAX, u64::MAX), "[{rows}, {cols}]");
            assert_eq!(TrellisMatrix::plane_bytes(rows, cols, &s)[0], u64::MAX, "[{rows}, {cols}]");
            let m = matrix(rows, cols, s);
            assert!(m.stored_bytes() == u64::MAX && m.bits_per_weight() >= 0.0, "[{rows}, {cols}]: {} bits per weight", m.bits_per_weight());
        }
        // Planes that a u64 counts and whose sum it does not: 2^63 bytes of bit streams and as many of row scales.
        assert_eq!(TrellisMatrix::plane_bytes(1 << 62, 16, &low), [1 << 63, 1 << 59, 1 << 63]);
        assert_eq!(matrix(1 << 62, 16, low).stored_bytes(), u64::MAX);
        // Matrices that it counts and whose record it does not.
        let geom = ExpertGeom { n_mid: 3 << 60, k_lat: 16 };
        let (w1, w2) = (matrix(3 << 60, 16, low).stored_bytes(), matrix(16, 3 << 60, low).stored_bytes());
        assert_eq!((w1, w2, TrellisExpert::record_size(geom, &low)), ((3 << 62) + (3 << 57), (3 << 61) + (3 << 57) + 128, u64::MAX));
        // The scales of more rows than half a u64 counts, and of more sub-tiles.
        assert_eq!(TrellisMatrix::plane_bytes(usize::MAX, 0, &s), [0, 0, u64::MAX]);
        assert_eq!(TrellisMatrix::plane_bytes(1 << 63, 256, &TrellisSpec { half_bits: 0, ..s }), [0, u64::MAX, u64::MAX]);
        // A code that is none has as many bits as can be counted, not the few that are left of them.
        let endless = TrellisSpec { seq_len: usize::MAX, ..s };
        assert_eq!((endless.stream_bits(), TrellisMatrix::plane_bytes(16, 16, &endless)), (usize::MAX / 2, [1 << 60, 128, 128]));
        // And the largest sizes that are sizes stay what they were.
        assert_eq!(lines(u64::MAX - 127), u64::MAX - 127);
        assert_eq!((lines(u64::MAX - 126), lines(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(TrellisExpert::record_size(ExpertGeom { n_mid: 1 << 20, k_lat: 1 << 18 }, &spec(16, 16)), (1 << 39) + (1 << 32) + (5 << 19));
    }

    #[test]
    fn codes_that_are_none_are_refused() {
        let good = spec(16, 4);
        let bad = [
            TrellisSpec { l_bits: 20, ..good },
            TrellisSpec { l_bits: 0, ..good },
            TrellisSpec { half_bits: 0, ..good },
            TrellisSpec { half_bits: 40, ..good },
        ];
        for s in bad {
            assert!(matches!(TrellisMatrix::quantize(&[0.5; SEQ], SUB, SUB, s, TailBiting::TwoPass), Err(Exl3Error::Spec(_))), "{s:?}");
            // A record of the size such a code would have.
            let geom = ExpertGeom { n_mid: SUB, k_lat: SUB };
            let record = vec![0; TrellisExpert::record_size(geom, &s) as usize];
            assert!(matches!(TrellisExpert::from_record(&record, geom, s), Err(Exl3Error::Spec(_))), "{s:?}");
        }
    }

    /// The planes are public, so a matrix can hold anything. It used to go into a record cut short or padded, and to decode
    /// up to the first index out of range.
    #[test]
    fn a_matrix_whose_parts_do_not_fit_together_is_found() {
        let good = random_matrix(3, 32, 48, spec(12, 5), |u| f32_to_f16(0.5 + u));
        assert_eq!(good.check(), Ok(()));
        type Mutation = fn(&mut TrellisMatrix);
        let shapes: [Mutation; 9] = [
            |m| m.streams.truncate(m.streams.len() - 1),
            |m| m.streams.push(0),
            |m| m.streams.clear(),
            |m| m.sub_scales.truncate(5),
            |m| m.sub_scales.push(1),
            |m| m.row_scales.truncate(31),
            |m| m.row_scales.push(1),
            |m| m.rows = 48,
            |m| m.cols = 40,
        ];
        let scales: [Mutation; 4] = [|m| m.sub_scales[5] = 0x7C00, |m| m.row_scales[31] = 0x7E01, |m| m.row_scales[0] = 0x8000, |m| m.sub_scales[0] = 0xBC00];
        for (i, mutate) in shapes.into_iter().enumerate() {
            let mut bad = good.clone();
            mutate(&mut bad);
            assert!(matches!(bad.check(), Err(Exl3Error::Shape(_))), "shape {i}");
            let expert = TrellisExpert { w1: good.clone(), w2: bad };
            assert_eq!(expert.check(), expert.w2.check());
        }
        for (i, mutate) in scales.into_iter().enumerate() {
            let mut bad = good.clone();
            mutate(&mut bad);
            assert!(matches!(bad.check(), Err(Exl3Error::Record(_))), "scale {i}");
        }
        let other_rate = TrellisMatrix { spec: spec(12, 6), ..good.clone() };
        assert!(matches!(other_rate.check(), Err(Exl3Error::Shape(_))));
        let no_code = TrellisMatrix { spec: TrellisSpec { l_bits: 17, ..good.spec }, ..good };
        assert!(matches!(no_code.check(), Err(Exl3Error::Spec(_))));
    }

    #[test]
    #[should_panic(expected = "0 stream bytes, 1 sub-tile scales and 16 row scales for [16, 16]")]
    fn a_matrix_without_its_streams_does_not_decode() {
        TrellisMatrix { streams: vec![], ..random_matrix(1, SUB, SUB, spec(8, 4), |_| 1) }.dequantize();
    }

    #[test]
    #[should_panic(expected = "row scale 3 is inf")]
    fn a_matrix_with_an_infinite_scale_has_no_record() {
        let good = random_matrix(1, SUB, SUB, spec(8, 4), |_| 1);
        let mut bad = good.clone();
        bad.row_scales[3] = 0x7C00;
        TrellisExpert { w1: good, w2: bad }.to_record();
    }

    #[test]
    fn shapes_are_checked() {
        let s = spec(8, 4);
        assert!(matches!(TrellisMatrix::quantize(&[0.0; 16 * 24], 16, 24, s, TailBiting::TwoPass), Err(Exl3Error::Shape(_))));
        assert!(matches!(TrellisMatrix::quantize(&[0.0; 100], 16, 16, s, TailBiting::TwoPass), Err(Exl3Error::Shape(_))));
        let short = TrellisSpec::new(8, 4, 64, Codebook::Inst3).unwrap();
        assert!(matches!(TrellisMatrix::quantize(&[0.0; 256], 16, 16, short, TailBiting::TwoPass), Err(Exl3Error::Spec(_))));
        let mut w = vec![0.0f32; 256];
        w[7] = f32::INFINITY;
        assert_eq!(TrellisMatrix::quantize(&w, 16, 16, s, TailBiting::TwoPass), Err(Exl3Error::NonFinite));
    }
}

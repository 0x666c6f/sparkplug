//! Helpers shared by the reference kernels.
use std::cmp::Ordering;

use crate::backend::{Dev, SpkSlotView, SpkStepCtl, SpkWeight, SPK_ROWS_COMMIT};
use crate::error::BackendError;
use crate::layouts::{self, packed_int4, GroupMatrix};
use crate::numerics::{e4m3_to_f32, f32_to_e4m3};
use crate::weights::TensorFormat;

use super::Mem;

pub fn invalid<T>(msg: impl Into<String>) -> Result<T, BackendError> {
    Err(BackendError::Invalid(msg.into()))
}

pub(super) fn slot(m: &Mem, at: Dev, what: &str) -> Result<SpkSlotView, BackendError> {
    if at == 0 {
        return invalid(format!("{what} needs the active-slot record"));
    }
    Ok(SpkSlotView::from_bytes(&m.read(at, SpkSlotView::BYTES)?))
}

/// A decoded dense-linear weight.
pub enum Matrix {
    Group(GroupMatrix),
    Dense { n: usize, k: usize, w: Vec<f32> },
}

impl Matrix {
    pub fn load(m: &Mem, w: &SpkWeight) -> Result<Matrix, BackendError> {
        let (n, k) = (w.n as usize, w.k as usize);
        let bytes = m.read(w.dev, w.bytes as usize)?;
        // The shape and the size are a descriptor's: the tiles of the shape have to be there. A tile has fewer than
        // 2^39 bytes and a tensor fewer than 2^28 tiles, so the product is one of 64 bits.
        let tiles = |stride: u64, what: &str| {
            if (bytes.len() as u64) < (n / 16) as u64 * stride {
                invalid(format!("{what} weight shorter than its shape"))
            } else {
                Ok(())
            }
        };
        match TensorFormat::from_u16(w.format as u16) {
            Some(TensorFormat::Int4G32T16) => tiles(layouts::int4_stride(k as u64), "INT4").map(|()| Matrix::Group(layouts::int4_decode(&bytes, n, k))),
            Some(TensorFormat::Mxfp8T16) => tiles(layouts::mxfp8_stride(k as u64), "MXFP8").map(|()| Matrix::Group(layouts::mxfp8_decode(&bytes, n, k))),
            Some(TensorFormat::RawBf16) => {
                if (bytes.len() as u128) < n as u128 * k as u128 * 2 {
                    return invalid("BF16 weight shorter than its shape");
                }
                Ok(Matrix::Dense { n, k, w: layouts::bf16_decode(&bytes[..n * k * 2]) })
            }
            Some(TensorFormat::PackedInt4G256) => packed_int4(w, &bytes),
            other => invalid(format!("format {other:?} is not a dense linear format")),
        }
    }

    pub fn n(&self) -> usize {
        match self {
            Matrix::Group(g) => g.n,
            Matrix::Dense { n, .. } => *n,
        }
    }
    pub fn k(&self) -> usize {
        match self {
            Matrix::Group(g) => g.k,
            Matrix::Dense { k, .. } => *k,
        }
    }

    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        match self {
            Matrix::Group(g) => g.matvec(x, y),
            Matrix::Dense { n, k, w } => {
                for r in 0..*n {
                    y[r] = dot(&w[r * k..(r + 1) * k], x);
                }
            }
        }
    }

    /// `y = W · x` with each row's dot taken in the order of [`dot_lanes64`] (K11's indexer
    /// projection; the matrix is RAW_BF16 there).
    pub fn matvec_lanes64(&self, x: &[f32], y: &mut [f32]) {
        match self {
            Matrix::Dense { n, k, w } => {
                for r in 0..*n {
                    y[r] = dot_lanes64(&w[r * k..(r + 1) * k], x);
                }
            }
            Matrix::Group(_) => self.matvec(x, y),
        }
    }

    /// Exact logits of selected rows only (head rescore).
    pub fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        match self {
            Matrix::Group(g) => {
                let groups = g.k / 32;
                let row = &g.q[r * g.k..(r + 1) * g.k];
                (0..groups).map(|gi| g.scale[r * groups + gi] * dot(&row[gi * 32..gi * 32 + 32], &x[gi * 32..gi * 32 + 32])).sum()
            }
            Matrix::Dense { k, w, .. } => dot(&w[r * k..(r + 1) * k], x),
        }
    }
}

/// A `PACKED_INT4G256` matrix as the BF16 matrix it stands for: a kernel applies the two alike.
pub fn packed_int4(w: &SpkWeight, bytes: &[u8]) -> Result<Matrix, BackendError> {
    let (n, k) = (w.n as usize, w.k as usize);
    let whole = n % 16 == 0 && k % packed_int4::RUN == 0 && bytes.len() as u64 == (n / 16) as u64 * packed_int4::tile_stride(k as u64);
    if w.tile_rows != 16 || !whole {
        return invalid(format!("{} bytes in tiles of {} rows are no packed INT4 matrix [{n}, {k}]", bytes.len(), w.tile_rows));
    }
    Ok(Matrix::Dense { n, k, w: packed_int4::decode(bytes, n, k) })
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The dot product in the order K11 defines for the indexer projection `wk_wp · x`, whose result
/// is quantised into state (the FP8 indexer key) and therefore has to be the same number on every
/// backend: 64 strided partial sums — sum `j` adds the products of elements `j, j + 64, j + 128, …`
/// in that order — then sums `2l` and `2l + 1` are added, and the 32 values are reduced pairwise
/// with strides 16, 8, 4, 2, 1 (value `l` with value `l ^ stride`). The products of BF16 values
/// are exact, so the order of the additions is all there is to reproduce; a warp does it from
/// one coalesced 128-byte load per 64 elements (k11_dsa.cu, `k_dsa_dots`).
pub fn dot_lanes64(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 64];
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        s[i % 64] += x * y;
    }
    let mut v = [0.0f32; 32];
    for (l, v) in v.iter_mut().enumerate() {
        *v = s[2 * l] + s[2 * l + 1];
    }
    for stride in [16, 8, 4, 2, 1] {
        let p = v;
        for (l, v) in v.iter_mut().enumerate() {
            *v = p[l] + p[l ^ stride];
        }
    }
    v[0]
}

/// The order of a sort with the largest number first and every NaN last, after −∞ too. `partial_cmp` has no place for a
/// NaN, and to take it for the equal of every number is no order: 1 would equal it and it 2, but 1 is not 2. A sort by
/// that leaves numbers in the wrong places, or panics.
pub fn larger_first(a: f32, b: f32) -> Ordering {
    b.partial_cmp(&a).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// `x · rsqrt(mean(x²) + eps) · w`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

/// LayerNorm with weight and bias.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + eps).sqrt();
    x.iter().zip(w.iter().zip(b)).map(|(v, (g, bb))| (v - mean) * r * g + bb).collect()
}

/// The power of two at or above `amax / 448` (`(bits + 0x7FFFFF) & 0x7F800000`); 1 for zero.
pub fn fp8_pow2_scale(amax: f32) -> f32 {
    let s = f32::from_bits(((amax / 448.0).to_bits() + 0x7F_FFFF) & 0x7F80_0000);
    if s == 0.0 || !s.is_finite() {
        1.0
    } else {
        s
    }
}

/// FP8-quantises `x` with one power-of-two scale; returns (codes, scale).
pub fn fp8_quant(x: &[f32]) -> (Vec<u8>, f32) {
    let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let s = fp8_pow2_scale(amax);
    (x.iter().map(|v| f32_to_e4m3(v / s)).collect(), s)
}

pub fn fp8_dequant(codes: &[u8], scale: f32) -> Vec<f32> {
    codes.iter().map(|&c| e4m3_to_f32(c) * scale).collect()
}

pub fn read_ctl(m: &Mem, ctl: Dev) -> Result<SpkStepCtl, BackendError> {
    if ctl == 0 {
        return invalid("this call needs the step control block");
    }
    Ok(SpkStepCtl::from_bytes(&m.read(ctl, SpkStepCtl::BYTES)?))
}

pub fn write_ctl(m: &mut Mem, ctl: Dev, c: &SpkStepCtl) -> Result<(), BackendError> {
    m.write(ctl, &c.to_bytes())
}

/// The rows a call acts on: all, or the commit row of the step control block.
pub fn selected_rows(m: &Mem, rows: u32, row_sel: u32, ctl: Dev) -> Result<Vec<usize>, BackendError> {
    if row_sel == SPK_ROWS_COMMIT {
        let c = read_ctl(m, ctl)?;
        if c.commit_row >= rows {
            return invalid("commit row outside the window");
        }
        Ok(vec![c.commit_row as usize])
    } else {
        Ok((0..rows as usize).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compared as their places in a list are, all pairs of it: that is an order, whatever the values.
    #[test]
    fn larger_first_puts_every_nan_behind_minus_infinity() {
        let places = [
            vec![f32::INFINITY],
            vec![f32::MAX],
            vec![1.0],
            vec![f32::from_bits(1)],
            vec![0.0, -0.0],
            vec![-f32::from_bits(1)],
            vec![-1.0],
            vec![f32::MIN],
            vec![f32::NEG_INFINITY],
            [0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001, 0xFFFF_FFFF].map(f32::from_bits).to_vec(),
        ];
        let all: Vec<(usize, f32)> = places.iter().enumerate().flat_map(|(at, v)| v.iter().map(move |&x| (at, x))).collect();
        for (i, a) in &all {
            for (j, b) in &all {
                assert_eq!(larger_first(*a, *b), i.cmp(j), "{a:?} ({:#x}) and {b:?} ({:#x})", a.to_bits(), b.to_bits());
            }
        }
    }

    /// The LayerNorm behind K11's `x_ln` is written three times: in the reference of sparkplug-core, in the drafter of
    /// sparkplug-eagle3 and in the ranks of sparkplug-tp. Each has this test, with the same rows and digests: who changes
    /// the order of a sum in one of them changes it in all three. In FP32, as BF16 hides most of it. One value in 64 is
    /// 1,024 times larger, and the seed is one whose rows show a mean or a variance added in 8 to 256 lanes, in
    /// pairs, backwards or as the kernel adds it.
    #[test]
    fn layer_norm_has_the_bits_of_its_two_copies() {
        for (d, want) in [(300, 0x2F00_071E_39EF_76A0u64), (3072, 0x54D8_C001_1C29_18F2)] {
            let mut state = 811u32;
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state
            };
            let half_to_one = |r: u32| f32::from_bits(0x3F00_0000 | r & 0x007F_0000);
            let (mut x, mut weight, mut bias) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..d {
                let r = next();
                let exponent = 120 + (r >> 8 & 7) + if r >> 11 & 63 == 0 { 10 } else { 0 };
                x.push(f32::from_bits(r & 0x807F_0000 | exponent << 23));
                weight.push(half_to_one(next()));
                bias.push((half_to_one(next()) - 0.75) / 16.0);
            }
            let y = layer_norm(&x, &weight, &bias, 1e-6);
            assert_eq!(y.len(), d);
            let digest = y.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01B3));
            assert_eq!(digest, want, "{d} values: {digest:#018x}");
        }
    }
}

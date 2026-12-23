//! Byte-level codecs of the payload kinds: which stored weights are exactly zero, what the
//! stored bytes mean numerically, and how rows, columns and scale groups move between a dense
//! and a compacted record. Nothing here requantizes: compaction copies codes and scales, it
//! never recomputes one.
//!
//! **What "exactly zero" means per kind** (WEIGHT_FORMAT.md §6):
//!
//! | Kind | A stored weight is exactly zero when | It is non-finite when |
//! |---|---|---|
//! | raw FP16 / BF16 / F32 | its magnitude bits are zero (`+0` or `−0`) | its exponent is all ones |
//! | `MXFP4` | its E2M1 nibble is `0x0` or `0x8` and its group scale is not `0xFF` | its group scale is `0xFF` (NaN) |
//! | `W25Q2` | its group's FP16 scale is `±0` (no codebook entry is zero) | its group scale is Inf or NaN |
//! | `INT4G32_T16` | its code equals its group's zero point and the group scale is finite | its group scale is Inf or NaN |
use crate::bits::Bits;
use crate::error::{PruneError, Result};
use crate::numerics::{bf16_to_f32, e2m1_to_f32, e8m0_to_f32, f16_to_f32, frag_col, frag_row, w25_pos, W25_CODEBOOK};
use crate::payload::{int4_stride, MatrixPlanes, PayloadKind, RecordLayout};

/// What a scan of the columns of a `down_proj` found.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnScan {
    /// Columns whose every stored weight is exactly zero.
    pub zero: Bits,
    /// Columns holding at least one Inf or NaN weight. Never also `zero`.
    pub nonfinite: Bits,
    /// Largest `|w|` of each column, `+Inf` for a non-finite column; only when asked for.
    pub max_abs: Option<Vec<f32>>,
}

/// What a scan of the rows of an `up_proj` or `gate_proj` found.
#[derive(Debug, Clone, PartialEq)]
pub struct RowScan {
    pub zero: Bits,
    pub nonfinite: Bits,
}

/// A decoded matrix, in the form the reference evaluator computes with.
#[derive(Debug, Clone, PartialEq)]
pub enum Mat {
    /// Dense FP32 weights, row-major. `y[r] = Σ_c w[r,c]·x[c]`, summed in column order.
    Flat { rows: usize, cols: usize, w: Vec<f32> },
    /// `INT4G32_T16`: integer values and one scale per (row, 32 columns).
    /// `y[r] = Σ_g scale[r,g] · Σ_{c∈g} q[r,c]·x[c]`: the scale multiplies each group's partial
    /// sum, as the engine's kernels and its CPU reference do.
    Grouped { rows: usize, cols: usize, q: Vec<f32>, scale: Vec<f32> },
}

impl Mat {
    pub fn rows(&self) -> usize {
        match self {
            Mat::Flat { rows, .. } | Mat::Grouped { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Mat::Flat { cols, .. } | Mat::Grouped { cols, .. } => *cols,
        }
    }

    /// The canonical dot product of row `r` with `x`: accumulators start at `+0.0`, terms are
    /// added in increasing column order, multiply and add are separate operations.
    ///
    /// Starting at `+0.0` matters. An accumulator that starts there is never `−0.0`, so adding a
    /// term that is exactly `±0` leaves its bits unchanged: `x + (±0) = x` for `x ≠ 0`, and
    /// `(+0) + (±0) = +0`. This is what makes dropping zero terms bit-exact.
    #[inline]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        match self {
            Mat::Flat { cols, w, .. } => {
                let row = &w[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for (p, q) in row.iter().zip(x) {
                    acc += p * q;
                }
                acc
            }
            Mat::Grouped { cols, q, scale, .. } => {
                let g = cols / 32;
                let row = &q[r * cols..(r + 1) * cols];
                let mut total = 0.0f32;
                for gi in 0..g {
                    let mut acc = 0.0f32;
                    for c in gi * 32..gi * 32 + 32 {
                        acc += row[c] * x[c];
                    }
                    total += scale[r * g + gi] * acc;
                }
                total
            }
        }
    }

    /// The dense FP32 value of element `(r, c)`.
    pub fn value(&self, r: usize, c: usize) -> f32 {
        match self {
            Mat::Flat { cols, w, .. } => w[r * cols + c],
            Mat::Grouped { cols, q, scale, .. } => q[r * cols + c] * scale[r * (cols / 32) + c / 32],
        }
    }
}

fn need(what: &str, got: usize, want: usize) -> Result<()> {
    if got < want {
        return Err(PruneError::Truncated(format!("{what}: {got} bytes, need {want}")));
    }
    Ok(())
}

fn scales_of(kind: PayloadKind, scales: Option<&[u8]>) -> Result<&[u8]> {
    scales.ok_or_else(|| PruneError::invalid(format!("{kind} matrix without a scale plane")))
}

#[inline]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

/// Element `i` of a raw plane.
#[inline]
fn raw_elem(kind: PayloadKind, b: &[u8], i: usize) -> f32 {
    match kind {
        PayloadKind::RawF16 => f16_to_f32(u16_at(b, i)),
        PayloadKind::RawBf16 => bf16_to_f32(u16_at(b, i)),
        _ => f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]),
    }
}

/// The largest element of every row, or else of every column, of a raw matrix of `cols` columns that
/// fills `codes`, as its bits without the sign.
///
/// Without the sign, the bits of IEEE numbers are in the order of the magnitudes, with Inf after every
/// number and the NaNs after Inf. The largest therefore answers all that a scan asks: whether it is
/// zero, whether something is not finite ([`raw_infinity`]), and what the largest magnitude is.
fn largest_bits(kind: PayloadKind, codes: &[u8], cols: usize, by_row: bool) -> Vec<u32> {
    fn largest<const N: usize, T: Copy + Default + Ord + Into<u32>>(codes: &[u8], cols: usize, by_row: bool, bits: impl Fn([u8; N]) -> T) -> Vec<u32> {
        let bits = |b: &[u8]| bits(b.try_into().expect("a chunk of N bytes"));
        let rows = codes.chunks_exact((cols * N).max(1));
        if by_row {
            return rows.map(|row| row.chunks_exact(N).fold(T::default(), |m, b| m.max(bits(b))).into()).collect();
        }
        let mut most = vec![T::default(); cols];
        for row in rows {
            for (m, b) in most.iter_mut().zip(row.chunks_exact(N)) {
                *m = (*m).max(bits(b));
            }
        }
        most.into_iter().map(Into::into).collect()
    }
    match kind {
        PayloadKind::RawF32 => largest(codes, cols, by_row, |b| u32::from_le_bytes(b) & 0x7FFF_FFFF),
        _ => largest(codes, cols, by_row, |b| u16::from_le_bytes(b) & 0x7FFF),
    }
}

/// The bits of `+Inf` in a raw kind.
fn raw_infinity(kind: PayloadKind) -> u32 {
    match kind {
        PayloadKind::RawF16 => 0x7C00,
        PayloadKind::RawBf16 => 0x7F80,
        _ => 0x7F80_0000,
    }
}

/// The scale groups of a row of `cols` columns. Columns beyond the last whole group have no scale, and
/// a scan that passed over them would call a row zero that is not.
fn whole_groups(kind: PayloadKind, cols: usize) -> Result<usize> {
    let g = kind.group_granule();
    if cols % g != 0 {
        return Err(PruneError::invalid(format!("a scan of {kind} needs whole {g}-column groups, not {cols} columns")));
    }
    Ok(cols / g)
}

#[inline]
fn w25_code(codes: &[u8], group: usize, i: usize) -> usize {
    let (b, sh) = w25_pos(i);
    ((codes[group * 16 + b] >> sh) & 3) as usize
}

/// E2M1 nibble `(r, c)` of an `MXFP4` code plane of `cols` columns: rows are `ceil(cols / 2)`
/// bytes, even columns in the low nibble.
#[inline]
fn mxfp4_nibble(codes: &[u8], cols: usize, r: usize, c: usize) -> u8 {
    let byte = codes[r * cols.div_ceil(2) + c / 2];
    if c % 2 == 0 {
        byte & 0xF
    } else {
        byte >> 4
    }
}

/// An unpacked `INT4G32_T16` matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Int4Dense {
    pub rows: usize,
    pub cols: usize,
    /// `[rows, cols]` codes, 0–15.
    pub codes: Vec<u8>,
    /// `[rows, cols/32]` zero points, 0–15.
    pub zp: Vec<u8>,
    /// `[rows, cols/32]` BF16 scale bits.
    pub scale: Vec<u16>,
}

impl Int4Dense {
    pub fn zeros(rows: usize, cols: usize) -> Int4Dense {
        Int4Dense { rows, cols, codes: vec![0; rows * cols], zp: vec![0; rows * (cols / 32)], scale: vec![0; rows * (cols / 32)] }
    }

    /// Unpacks `stored_rows / 16` tiles (§6.3).
    pub fn unpack(tiles: &[u8], stored_rows: usize, cols: usize) -> Result<Int4Dense> {
        if stored_rows % 16 != 0 || cols % 32 != 0 {
            return Err(PruneError::invalid(format!("INT4G32_T16 [{stored_rows}, {cols}] is not whole tiles and groups")));
        }
        let (g, stride) = (cols / 32, int4_stride(cols));
        need("INT4G32_T16 tiles", tiles.len(), stored_rows / 16 * stride)?;
        let mut m = Int4Dense::zeros(stored_rows, cols);
        for t in 0..stored_rows / 16 {
            let tile = &tiles[t * stride..(t + 1) * stride];
            for gi in 0..g {
                let z = u64::from_le_bytes(tile[g * 288 + gi * 8..g * 288 + gi * 8 + 8].try_into().unwrap());
                for r in 0..16 {
                    m.zp[(16 * t + r) * g + gi] = ((z >> (4 * r)) & 0xF) as u8;
                    m.scale[(16 * t + r) * g + gi] = u16_at(&tile[g * 256..], gi * 16 + r);
                }
                for s in 0..2 {
                    for l in 0..32 {
                        let wi = ((2 * gi + s) * 32 + l) * 4;
                        let word = u32::from_le_bytes(tile[wi..wi + 4].try_into().unwrap());
                        for e in 0..8 {
                            let (r, c) = (frag_row(l, e), 32 * gi + 16 * s + frag_col(l, e));
                            m.codes[(16 * t + r) * cols + c] = ((word >> (4 * e)) & 0xF) as u8;
                        }
                    }
                }
            }
        }
        Ok(m)
    }

    /// Packs into `ceil(rows / 16)` tiles; rows past the end are zero (code 0, zero point 0,
    /// scale `+0.0`), which dequantizes to `+0`.
    pub fn pack(&self) -> Vec<u8> {
        let (cols, g, stride) = (self.cols, self.cols / 32, int4_stride(self.cols));
        let tiles = self.rows.div_ceil(16);
        let mut out = vec![0u8; tiles * stride];
        for (t, tile) in out.chunks_mut(stride.max(1)).enumerate().take(tiles) {
            for gi in 0..g {
                let mut zpw = 0u64;
                for r in 0..16 {
                    let row = 16 * t + r;
                    if row >= self.rows {
                        break;
                    }
                    let so = g * 256 + (gi * 16 + r) * 2;
                    tile[so..so + 2].copy_from_slice(&self.scale[row * g + gi].to_le_bytes());
                    zpw |= (self.zp[row * g + gi] as u64) << (4 * r);
                }
                tile[g * 288 + gi * 8..g * 288 + gi * 8 + 8].copy_from_slice(&zpw.to_le_bytes());
                for s in 0..2 {
                    for l in 0..32 {
                        let mut word = 0u32;
                        for e in 0..8 {
                            let (r, c) = (16 * t + frag_row(l, e), 32 * gi + 16 * s + frag_col(l, e));
                            if r < self.rows {
                                word |= (self.codes[r * cols + c] as u32) << (4 * e);
                            }
                        }
                        let o = ((2 * gi + s) * 32 + l) * 4;
                        tile[o..o + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    fn copy_row(&mut self, dst: usize, src: &Int4Dense, from: usize) {
        let (cols, g) = (self.cols, self.cols / 32);
        self.codes[dst * cols..(dst + 1) * cols].copy_from_slice(&src.codes[from * cols..(from + 1) * cols]);
        self.zp[dst * g..(dst + 1) * g].copy_from_slice(&src.zp[from * g..(from + 1) * g]);
        self.scale[dst * g..(dst + 1) * g].copy_from_slice(&src.scale[from * g..(from + 1) * g]);
    }

    fn copy_group(&mut self, dst: usize, src: &Int4Dense, from: usize) {
        let (dg, sg) = (self.cols / 32, src.cols / 32);
        for r in 0..self.rows {
            let (d, s) = (r * self.cols + dst * 32, r * src.cols + from * 32);
            self.codes[d..d + 32].copy_from_slice(&src.codes[s..s + 32]);
            self.zp[r * dg + dst] = src.zp[r * sg + from];
            self.scale[r * dg + dst] = src.scale[r * sg + from];
        }
    }
}

/// Finds the exactly-zero and the non-finite columns of a stored `[rows, cols]` matrix, and the
/// largest magnitude per column when `want_max_abs` is set. `rows` are the rows holding values.
pub fn scan_columns(kind: PayloadKind, codes: &[u8], scales: Option<&[u8]>, rows: usize, cols: usize, want_max_abs: bool) -> Result<ColumnScan> {
    let g = whole_groups(kind, cols)?;
    let mut zero = Bits::ones(cols);
    let mut nonfinite = Bits::zeros(cols);
    let mut max_abs = want_max_abs.then(|| vec![0.0f32; cols]);
    let bump = |m: &mut Option<Vec<f32>>, c: usize, v: f32| {
        if let Some(m) = m {
            let a = if v.is_finite() { v.abs() } else { f32::INFINITY };
            if a > m[c] {
                m[c] = a;
            }
        }
    };
    match kind {
        PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => {
            let bytes = rows * cols * kind.raw_elem_bytes().unwrap();
            need("raw matrix", codes.len(), bytes)?;
            for (c, bits) in largest_bits(kind, &codes[..bytes], cols, false).into_iter().enumerate() {
                zero.set(c, bits == 0);
                nonfinite.set(c, bits >= raw_infinity(kind));
                bump(&mut max_abs, c, raw_elem(kind, &bits.to_le_bytes(), 0));
            }
        }
        PayloadKind::Mxfp4 => {
            let scales = scales_of(kind, scales)?;
            need("MXFP4 codes", codes.len(), rows * cols / 2)?;
            need("MXFP4 scales", scales.len(), rows * g)?;
            // One OR over the rows finds every column with a non-zero magnitude.
            let mut mag = vec![0u8; cols / 2];
            let mut nan_group = vec![false; g];
            for r in 0..rows {
                for (m, b) in mag.iter_mut().zip(&codes[r * (cols / 2)..(r + 1) * (cols / 2)]) {
                    *m |= b & 0x77;
                }
                for (n, s) in nan_group.iter_mut().zip(&scales[r * g..(r + 1) * g]) {
                    *n |= *s == 0xFF;
                }
            }
            for c in 0..cols {
                let m = if c % 2 == 0 { mag[c / 2] & 0x07 } else { mag[c / 2] & 0x70 };
                nonfinite.set(c, nan_group[c / 32]);
                zero.set(c, m == 0 && !nan_group[c / 32]);
            }
            if max_abs.is_some() {
                for r in 0..rows {
                    for c in 0..cols {
                        let v = e2m1_to_f32(mxfp4_nibble(codes, cols, r, c)) * e8m0_to_f32(scales[r * g + c / 32]);
                        bump(&mut max_abs, c, v);
                    }
                }
            }
        }
        PayloadKind::W25Q2 => {
            let scales = scales_of(kind, scales)?;
            need("W25 codes", codes.len(), rows * g * 16)?;
            need("W25 scales", scales.len(), rows * g * 2)?;
            let mut any_nonzero = vec![false; g];
            let mut any_nonfinite = vec![false; g];
            for r in 0..rows {
                for gi in 0..g {
                    let s = u16_at(scales, r * g + gi);
                    any_nonzero[gi] |= s & 0x7FFF != 0;
                    any_nonfinite[gi] |= s & 0x7C00 == 0x7C00;
                }
            }
            for c in 0..cols {
                zero.set(c, !any_nonzero[c / 64]);
                nonfinite.set(c, any_nonfinite[c / 64]);
            }
            if max_abs.is_some() {
                for r in 0..rows {
                    for gi in 0..g {
                        let s = f16_to_f32(u16_at(scales, r * g + gi));
                        for i in 0..64 {
                            let v = f16_to_f32(W25_CODEBOOK[w25_code(codes, r * g + gi, i)]) * s;
                            bump(&mut max_abs, gi * 64 + i, v);
                        }
                    }
                }
            }
        }
        PayloadKind::Int4G32T16 => {
            let m = Int4Dense::unpack(codes, rows.div_ceil(16) * 16, cols)?;
            for r in 0..rows {
                for c in 0..cols {
                    let s = bf16_to_f32(m.scale[r * g + c / 32]);
                    if !s.is_finite() {
                        nonfinite.set(c, true);
                    }
                    let q = m.codes[r * cols + c] as f32 - m.zp[r * g + c / 32] as f32;
                    if q != 0.0 {
                        zero.set(c, false);
                    }
                    bump(&mut max_abs, c, q * s);
                }
            }
            zero = zero.and(&nonfinite.not());
        }
    }
    Ok(ColumnScan { zero, nonfinite, max_abs })
}

/// Finds the exactly-zero and the non-finite rows of a stored `[rows, cols]` matrix.
pub fn scan_rows(kind: PayloadKind, codes: &[u8], scales: Option<&[u8]>, rows: usize, cols: usize) -> Result<RowScan> {
    let g = whole_groups(kind, cols)?;
    let mut zero = Bits::ones(rows);
    let mut nonfinite = Bits::zeros(rows);
    match kind {
        PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => {
            let bytes = rows * cols * kind.raw_elem_bytes().unwrap();
            need("raw matrix", codes.len(), bytes)?;
            for (r, bits) in largest_bits(kind, &codes[..bytes], cols, true).into_iter().enumerate() {
                zero.set(r, bits == 0);
                nonfinite.set(r, bits >= raw_infinity(kind));
            }
        }
        PayloadKind::Mxfp4 => {
            let scales = scales_of(kind, scales)?;
            need("MXFP4 codes", codes.len(), rows * cols / 2)?;
            need("MXFP4 scales", scales.len(), rows * g)?;
            for r in 0..rows {
                let nf = scales[r * g..(r + 1) * g].contains(&0xFF);
                let mag = codes[r * (cols / 2)..(r + 1) * (cols / 2)].iter().fold(0u8, |a, b| a | (b & 0x77));
                zero.set(r, mag == 0 && !nf);
                nonfinite.set(r, nf);
            }
        }
        PayloadKind::W25Q2 => {
            let scales = scales_of(kind, scales)?;
            need("W25 scales", scales.len(), rows * g * 2)?;
            for r in 0..rows {
                let (mut mag, mut nf) = (0u16, false);
                for gi in 0..g {
                    let s = u16_at(scales, r * g + gi);
                    mag |= s & 0x7FFF;
                    nf |= s & 0x7C00 == 0x7C00;
                }
                zero.set(r, mag == 0);
                nonfinite.set(r, nf);
            }
        }
        PayloadKind::Int4G32T16 => {
            let m = Int4Dense::unpack(codes, rows.div_ceil(16) * 16, cols)?;
            for r in 0..rows {
                let nf = (0..g).any(|gi| !bf16_to_f32(m.scale[r * g + gi]).is_finite());
                let all_zp = (0..cols).all(|c| m.codes[r * cols + c] == m.zp[r * g + c / 32]);
                zero.set(r, all_zp && !nf);
                nonfinite.set(r, nf);
            }
        }
    }
    Ok(RowScan { zero, nonfinite })
}

/// Decodes a stored `[rows, cols]` matrix of whole scale groups into the form the evaluator
/// computes with.
pub fn decode(kind: PayloadKind, codes: &[u8], scales: Option<&[u8]>, rows: usize, cols: usize) -> Result<Mat> {
    decode_grouped(kind, codes, scales, rows, cols, cols / kind.group_granule(), None)
}

/// Decodes a stored `[rows, cols]` matrix with `groups` scale groups per row. `group_of_col`
/// names the stored scale group of every stored column; without it column `c` belongs to group
/// `c ÷ group granule`. Only `MXFP4` stores groups that have lost columns.
pub fn decode_grouped(
    kind: PayloadKind,
    codes: &[u8],
    scales: Option<&[u8]>,
    rows: usize,
    cols: usize,
    groups: usize,
    group_of_col: Option<&[u32]>,
) -> Result<Mat> {
    let whole = cols == kind.group_granule() * groups;
    match group_of_col {
        Some(map) if map.len() != cols || map.iter().any(|&g| g as usize >= groups) => {
            return Err(PruneError::invalid(format!("a column map of {} entries for {cols} columns in {groups} groups", map.len())));
        }
        Some(_) if kind != PayloadKind::Mxfp4 && !whole => return Err(PruneError::invalid(format!("{kind} columns come in whole groups"))),
        None if !whole => return Err(PruneError::invalid(format!("{kind}: {cols} columns in {groups} groups need a column map"))),
        _ => {}
    }
    match kind {
        PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => {
            need("raw matrix", codes.len(), rows * cols * kind.raw_elem_bytes().unwrap())?;
            Ok(Mat::Flat { rows, cols, w: (0..rows * cols).map(|i| raw_elem(kind, codes, i)).collect() })
        }
        PayloadKind::Mxfp4 => {
            let scales = scales_of(kind, scales)?;
            need("MXFP4 codes", codes.len(), rows * cols.div_ceil(2))?;
            need("MXFP4 scales", scales.len(), rows * groups)?;
            let mut w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let g = group_of_col.map_or(c / 32, |m| m[c] as usize);
                    w[r * cols + c] = e2m1_to_f32(mxfp4_nibble(codes, cols, r, c)) * e8m0_to_f32(scales[r * groups + g]);
                }
            }
            Ok(Mat::Flat { rows, cols, w })
        }
        PayloadKind::W25Q2 => {
            let scales = scales_of(kind, scales)?;
            let g = cols / 64;
            need("W25 codes", codes.len(), rows * g * 16)?;
            need("W25 scales", scales.len(), rows * g * 2)?;
            let mut w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for gi in 0..g {
                    let s = f16_to_f32(u16_at(scales, r * g + gi));
                    for i in 0..64 {
                        w[r * cols + gi * 64 + i] = f16_to_f32(W25_CODEBOOK[w25_code(codes, r * g + gi, i)]) * s;
                    }
                }
            }
            Ok(Mat::Flat { rows, cols, w })
        }
        PayloadKind::Int4G32T16 => {
            let m = Int4Dense::unpack(codes, rows.div_ceil(16) * 16, cols)?;
            let g = cols / 32;
            let q = (0..rows * cols).map(|i| m.codes[i] as f32 - m.zp[(i / cols) * g + (i % cols) / 32] as f32).collect();
            let scale = m.scale[..rows * g].iter().map(|&s| bf16_to_f32(s)).collect();
            Ok(Mat::Grouped { rows, cols, q, scale })
        }
    }
}

fn planes<'a>(record: &'a [u8], m: &MatrixPlanes) -> (&'a [u8], Option<&'a [u8]>) {
    (m.codes.of(record), m.scales.map(|s| s.of(record)))
}

/// Scans the `down_proj` columns of an unpruned record: one result per hidden unit.
pub fn scan_record_columns(record: &[u8], layout: &RecordLayout, want_max_abs: bool) -> Result<ColumnScan> {
    if layout.down.cols != layout.geom.hidden {
        return Err(PruneError::invalid("a column scan needs the unpruned record"));
    }
    need("expert record", record.len(), layout.bytes)?;
    let (codes, scales) = planes(record, &layout.down);
    scan_columns(layout.kind, codes, scales, layout.down.rows, layout.down.cols, want_max_abs)
}

/// Scans the rows of `up_proj` and, if the expert is gated, of `gate_proj`.
pub fn scan_record_rows(record: &[u8], layout: &RecordLayout) -> Result<Vec<RowScan>> {
    need("expert record", record.len(), layout.bytes)?;
    layout
        .row_matrices()
        .map(|m| {
            let (codes, scales) = planes(record, &m);
            scan_rows(layout.kind, codes, scales, m.rows, m.cols)
        })
        .collect()
}

/// The decoded matrices of one expert record.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedExpert {
    pub up: Mat,
    pub gate: Option<Mat>,
    pub down: Mat,
}

/// Decodes a record. `down_groups` names the stored scale group of every stored `down_proj`
/// column and is needed exactly when groups have lost columns ([`RecordLayout::is_aligned`] is
/// false for a kind whose columns go one by one).
pub fn decode_record(record: &[u8], layout: &RecordLayout, down_groups: Option<&[u32]>) -> Result<DecodedExpert> {
    need("expert record", record.len(), layout.bytes)?;
    let one = |m: &MatrixPlanes, map: Option<&[u32]>| {
        let (codes, scales) = planes(record, m);
        decode_grouped(layout.kind, codes, scales, m.rows, m.cols, m.groups, map)
    };
    Ok(DecodedExpert { up: one(&layout.up, None)?, gate: layout.gate.as_ref().map(|m| one(m, None)).transpose()?, down: one(&layout.down, down_groups)? })
}

/// `(code bytes, scale bytes)` of one row of a matrix, for the untiled kinds.
fn row_strides(kind: PayloadKind, m: &MatrixPlanes) -> (usize, usize) {
    match kind {
        PayloadKind::W25Q2 => (m.cols / 4, m.groups * 2),
        PayloadKind::Mxfp4 => (m.cols.div_ceil(2), m.groups),
        k => (m.cols * k.raw_elem_bytes().expect("tiled kinds do not come here"), 0),
    }
}

/// Neighbours that move together: `(destination, source, length)`.
type Run = (usize, usize, usize);

/// The runs of a move `[(destination, source)]`. Live units lie side by side more often than not, and
/// every row of a matrix moves the same columns: the runs are looked for once, and not in every row.
fn runs(pairs: &[(usize, usize)]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for &(to, from) in pairs {
        match out.last_mut() {
            Some((d, s, n)) if (*d + *n, *s + *n) == (to, from) => *n += 1,
            _ => out.push((to, from, 1)),
        }
    }
    out
}

/// Copies runs of items of `width` bytes.
fn copy_runs(src: &[u8], dst: &mut [u8], runs: &[Run], width: usize) {
    for &(to, from, n) in runs {
        dst[to * width..(to + n) * width].copy_from_slice(&src[from * width..(from + n) * width]);
    }
}

/// Copies the rows `map = [(dst row, src row)]` of a row-indexed matrix from `src` to `dst`.
fn move_rows(kind: PayloadKind, src: &[u8], sm: &MatrixPlanes, dst: &mut [u8], dm: &MatrixPlanes, map: &[(usize, usize)]) -> Result<()> {
    if kind == PayloadKind::Int4G32T16 {
        let s = Int4Dense::unpack(sm.codes.of(src), sm.stored_rows, sm.cols)?;
        let mut d = Int4Dense::zeros(dm.rows, dm.cols);
        for &(to, from) in map {
            d.copy_row(to, &s, from);
        }
        dst[dm.codes.range()].copy_from_slice(&d.pack());
        return Ok(());
    }
    let (cb, sb) = row_strides(kind, sm);
    let rows = runs(map);
    copy_runs(sm.codes.of(src), &mut dst[dm.codes.range()], &rows, cb);
    if let (Some(ss), Some(ds)) = (sm.scales, dm.scales) {
        copy_runs(ss.of(src), &mut dst[ds.range()], &rows, sb);
    }
    Ok(())
}

/// Copies runs of E2M1 nibbles of one row. `dst` is zero where it has not been written.
fn move_nibbles(src: &[u8], dst: &mut [u8], runs: &[Run]) {
    let nibble = |c: usize| if c % 2 == 0 { src[c / 2] & 0xF } else { src[c / 2] >> 4 };
    for &(mut to, mut from, mut n) in runs {
        // An odd first column, whole destination bytes, an even last column.
        if to % 2 == 1 {
            dst[to / 2] |= nibble(from) << 4;
            (to, from, n) = (to + 1, from + 1, n - 1);
        }
        let (whole, low) = (&mut dst[to / 2..to / 2 + n / 2], &src[from / 2..]);
        if from % 2 == 0 {
            whole.copy_from_slice(&low[..n / 2]);
        } else if n > 1 {
            // A destination byte is the high nibble of one source byte and the low nibble of the next.
            for (d, (a, b)) in whole.iter_mut().zip(low.iter().zip(&low[1..])) {
                *d = (a >> 4) | (b << 4);
            }
        }
        if n % 2 == 1 {
            dst[(to + n) / 2] |= nibble(from + n - 1);
        }
    }
}

/// Copies the columns of a column-indexed matrix: the code columns `cols = [(dst, src)]` for the
/// kinds whose columns go one by one, the whole groups `groups = [(dst, src)]` (codes and
/// scales) for the others, and the scales of `groups` in every kind that has scales.
fn move_cols(
    kind: PayloadKind,
    src: &[u8],
    sm: &MatrixPlanes,
    dst: &mut [u8],
    dm: &MatrixPlanes,
    cols: &[(usize, usize)],
    groups: &[(usize, usize)],
) -> Result<()> {
    if kind == PayloadKind::Int4G32T16 {
        let s = Int4Dense::unpack(sm.codes.of(src), sm.stored_rows, sm.cols)?;
        let mut d = Int4Dense::zeros(dm.rows, dm.cols);
        for &(to, from) in groups {
            d.copy_group(to, &s, from);
        }
        dst[dm.codes.range()].copy_from_slice(&d.pack());
        return Ok(());
    }
    let ((scb, ssb), (dcb, dsb)) = (row_strides(kind, sm), row_strides(kind, dm));
    let (cols, groups) = (runs(cols), runs(groups));
    for r in 0..sm.rows {
        let src_row = &src[sm.codes.offset + r * scb..sm.codes.offset + (r + 1) * scb];
        let dst_row = &mut dst[dm.codes.offset + r * dcb..dm.codes.offset + (r + 1) * dcb];
        match kind {
            PayloadKind::W25Q2 => copy_runs(src_row, dst_row, &groups, 16),
            PayloadKind::Mxfp4 => move_nibbles(src_row, dst_row, &cols),
            k => copy_runs(src_row, dst_row, &cols, k.raw_elem_bytes().expect("the tiled kind returned above")),
        }
        if let (Some(ss), Some(ds)) = (sm.scales, dm.scales) {
            let (so, d_o) = (ss.offset + r * ssb, ds.offset + r * dsb);
            copy_runs(&src[so..so + ssb], &mut dst[d_o..d_o + dsb], &groups, if kind == PayloadKind::W25Q2 { 2 } else { 1 });
        }
    }
    Ok(())
}

/// What moves between two layouts of one expert, as `(destination, source)` index pairs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Moves {
    /// Rows of `up_proj` and `gate_proj`.
    pub rows: Vec<(usize, usize)>,
    /// Code columns of `down_proj`.
    pub cols: Vec<(usize, usize)>,
    /// Scale groups of `down_proj`.
    pub groups: Vec<(usize, usize)>,
}

impl Moves {
    /// The same moves in the other direction.
    pub fn reversed(&self) -> Moves {
        let flip = |v: &[(usize, usize)]| v.iter().map(|&(a, b)| (b, a)).collect();
        Moves { rows: flip(&self.rows), cols: flip(&self.cols), groups: flip(&self.groups) }
    }
}

/// Moves an expert between two layouts of the same kind and geometry. Everything not written
/// stays zero, which is a stored zero in every kind.
pub fn transfer(src: &[u8], from: &RecordLayout, to: &RecordLayout, moves: &Moves) -> Result<Vec<u8>> {
    if from.kind != to.kind || from.geom != to.geom {
        return Err(PruneError::invalid("transfer between different kinds or geometries"));
    }
    need("expert record", src.len(), from.bytes)?;
    let fits = |pairs: &[(usize, usize)], dst: usize, src: usize| pairs.iter().all(|&(d, s)| d < dst && s < src);
    if !fits(&moves.rows, to.n_live, from.n_live) || !fits(&moves.cols, to.n_cols, from.n_cols) || !fits(&moves.groups, to.n_groups, from.n_groups) {
        return Err(PruneError::invalid("a move outside the layouts it connects"));
    }
    let mut dst = vec![0u8; to.bytes];
    for (sm, dm) in from.row_matrices().zip(to.row_matrices()) {
        move_rows(from.kind, src, &sm, &mut dst, &dm, &moves.rows)?;
    }
    move_cols(from.kind, src, &from.down, &mut dst, &to.down, &moves.cols, &moves.groups)?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Rng;
    use crate::numerics::{f32_to_bf16, f32_to_f16};

    fn f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
    }

    #[test]
    fn canonical_dot_ignores_exact_zero_terms_bit_for_bit() {
        // Values chosen so that every partial sum rounds: removing a zero term must not move one.
        let w = vec![0.1f32, 0.0, 0.7, -0.0, 1e-7, 0.0, 3.3];
        let x = vec![1.1f32, 5e20, 0.3, -7.0, 2.2, 1e-30, 0.9];
        let full = Mat::Flat { rows: 1, cols: 7, w: w.clone() }.dot_row(0, &x);
        let keep = [0usize, 2, 4, 6];
        let compact = Mat::Flat { rows: 1, cols: 4, w: keep.iter().map(|&i| w[i]).collect() };
        assert_eq!(compact.dot_row(0, &keep.iter().map(|&i| x[i]).collect::<Vec<_>>()).to_bits(), full.to_bits());
        // All terms negative zero: the sum is +0, with or without the zero terms.
        let z = Mat::Flat { rows: 1, cols: 3, w: vec![-0.0, -0.0, -0.0] };
        assert_eq!(z.dot_row(0, &[1.0, 2.0, 3.0]).to_bits(), 0);
        assert_eq!(Mat::Flat { rows: 1, cols: 0, w: vec![] }.dot_row(0, &[]).to_bits(), 0);
    }

    #[test]
    fn grouped_dot_scales_each_partial_sum() {
        let (mut q, mut x) = (vec![0.0f32; 64], vec![0.0f32; 64]);
        q[0] = 3.0;
        q[33] = -2.0;
        x[0] = 0.5;
        x[33] = 4.0;
        let m = Mat::Grouped { rows: 1, cols: 64, q, scale: vec![2.0, 0.25] };
        assert_eq!(m.dot_row(0, &x), 2.0 * 1.5 + 0.25 * -8.0);
        assert_eq!(m.value(0, 33), -0.5);
    }

    #[test]
    fn raw_scans_see_signed_zeros_and_non_finite_values() {
        // [3 rows, 4 cols] FP16: col 0 zero (+0, −0, +0), col 1 has a value, col 2 has a NaN, col 3 zero.
        let mut b = f16_bytes(&[0.0, 1.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0]);
        b[2 * 2..2 * 2 + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
        let s = scan_columns(PayloadKind::RawF16, &b, None, 3, 4, true).unwrap();
        assert_eq!(s.zero.iter_ones().collect::<Vec<_>>(), vec![0, 3]);
        assert_eq!(s.nonfinite.iter_ones().collect::<Vec<_>>(), vec![2]);
        assert_eq!(s.max_abs.unwrap(), vec![0.0, 1.0, f32::INFINITY, 0.0]);
        let r = scan_rows(PayloadKind::RawF16, &b, None, 3, 4).unwrap();
        assert_eq!(r.zero.iter_ones().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(r.nonfinite.iter_ones().collect::<Vec<_>>(), vec![0]);
        // BF16 and F32 use their own exponent masks.
        let bf: Vec<u8> = [0.0f32, f32::INFINITY, -0.0, 2.0].iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
        let s = scan_columns(PayloadKind::RawBf16, &bf, None, 2, 2, false).unwrap();
        assert_eq!((s.zero.count_ones(), s.nonfinite.iter_ones().collect::<Vec<_>>()), (1, vec![1]));
        let f: Vec<u8> = [0.0f32, f32::NAN, -0.0, 2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let s = scan_columns(PayloadKind::RawF32, &f, None, 2, 2, false).unwrap();
        assert_eq!((s.zero.iter_ones().collect::<Vec<_>>(), s.nonfinite.iter_ones().collect::<Vec<_>>()), (vec![0], vec![1]));
        assert!(matches!(scan_columns(PayloadKind::RawF32, &f[..15], None, 2, 2, false), Err(PruneError::Truncated(_))));
    }

    #[test]
    fn raw_scans_agree_with_the_values_for_every_kind_of_number() {
        // Random bit patterns, thinned out so that whole columns and rows of zeros occur: subnormals and
        // NaNs of either sign among them. What the scans say is held against the decoded values.
        let mut rng = Rng::new(0x5CA7);
        let (mut zeros, mut poisoned) = (0, 0);
        for kind in [PayloadKind::RawF16, PayloadKind::RawBf16, PayloadKind::RawF32] {
            for round in 0..40 {
                let (rows, cols) = (1 + rng.below(4), 1 + rng.below(70));
                let width = kind.raw_elem_bytes().unwrap();
                let sign_of_zero = [vec![0u8; width - 1], vec![0x80]].concat();
                let codes: Vec<u8> = (0..rows * cols)
                    .flat_map(|_| match rng.below(4) {
                        0 if round % 2 == 0 => rng.next_u64().to_le_bytes()[..width].to_vec(),
                        1 => sign_of_zero.clone(),
                        _ => vec![0; width],
                    })
                    .collect();
                let m = decode(kind, &codes, None, rows, cols).unwrap();
                let scan = scan_columns(kind, &codes, None, rows, cols, true).unwrap();
                assert_eq!(scan, ColumnScan { max_abs: scan.max_abs.clone(), ..scan_columns(kind, &codes, None, rows, cols, false).unwrap() });
                for c in 0..cols {
                    let column: Vec<f32> = (0..rows).map(|r| m.value(r, c)).collect();
                    let finite = column.iter().all(|v| v.is_finite());
                    let largest = if finite { column.iter().fold(0.0, |a: f32, v| a.max(v.abs())) } else { f32::INFINITY };
                    assert_eq!((scan.zero.get(c), scan.nonfinite.get(c)), (column.iter().all(|v| *v == 0.0), !finite), "{kind} {column:?}");
                    assert_eq!(scan.max_abs.as_ref().unwrap()[c].to_bits(), largest.to_bits(), "{kind} {column:?}");
                }
                let by_row = scan_rows(kind, &codes, None, rows, cols).unwrap();
                for r in 0..rows {
                    let row: Vec<f32> = (0..cols).map(|c| m.value(r, c)).collect();
                    assert_eq!((by_row.zero.get(r), by_row.nonfinite.get(r)), (row.iter().all(|v| *v == 0.0), row.iter().any(|v| !v.is_finite())), "{kind}");
                }
                (zeros, poisoned) = (zeros + scan.zero.count_ones(), poisoned + scan.nonfinite.count_ones());
            }
        }
        assert!(zeros > 100 && poisoned > 10, "both ways out were taken: {zeros} and {poisoned}");
        // And the numbers at the limits, which chance does not find: the smallest, the largest, Inf and the
        // NaN next to it.
        for (kind, inf) in [(PayloadKind::RawF16, 0x7C00u32), (PayloadKind::RawBf16, 0x7F80), (PayloadKind::RawF32, 0x7F80_0000)] {
            let width = kind.raw_elem_bytes().unwrap();
            for sign in [0, 1u32 << (8 * width - 1)] {
                for (bits, finite) in [(1, true), (inf - 1, true), (inf, false), (inf + 1, false)] {
                    let code = &(bits | sign).to_le_bytes()[..width];
                    let (column, row) = (scan_columns(kind, code, None, 1, 1, false).unwrap(), scan_rows(kind, code, None, 1, 1).unwrap());
                    assert_eq!((column.zero.get(0), column.nonfinite.get(0)), (false, !finite), "{kind} {bits:#x}");
                    assert_eq!((row.zero.get(0), row.nonfinite.get(0)), (false, !finite), "{kind} {bits:#x}");
                }
            }
        }
        // A matrix without columns or without rows has nothing to say, and is not an error.
        assert!(scan_columns(PayloadKind::RawF16, &[], None, 3, 0, true).unwrap().zero.is_empty());
        assert_eq!(scan_columns(PayloadKind::RawF16, &[], None, 0, 5, false).unwrap().zero.count_ones(), 5);
        assert_eq!(scan_rows(PayloadKind::RawF32, &[], None, 3, 0).unwrap().zero.count_ones(), 3);
    }

    #[test]
    fn a_scan_takes_whole_scale_groups_or_says_so() {
        // The columns beyond the last whole group have no scale to be read with. Leaving them out would
        // call a row zero that is not.
        let (codes, scales) = (vec![0u8; 4096], vec![0u8; 4096]);
        for (kind, cols) in
            [(PayloadKind::W25Q2, 100), (PayloadKind::W25Q2, 32), (PayloadKind::Mxfp4, 40), (PayloadKind::Mxfp4, 7), (PayloadKind::Int4G32T16, 40)]
        {
            for max_abs in [false, true] {
                let e = scan_columns(kind, &codes, Some(&scales), 1, cols, max_abs).unwrap_err();
                assert!(matches!(&e, PruneError::Invalid(m) if m.contains(&cols.to_string())), "{kind}: {e}");
            }
            let e = scan_rows(kind, &codes, Some(&scales), 1, cols).unwrap_err();
            assert!(matches!(&e, PruneError::Invalid(m) if m.contains(&cols.to_string())), "{kind}: {e}");
        }
    }

    #[test]
    fn mxfp4_zero_needs_a_zero_nibble_and_a_real_scale() {
        // [2 rows, 64 cols]: 32 code bytes and 2 scale bytes per row.
        let (rows, cols) = (2, 64);
        let mut codes = vec![0x11u8; rows * cols / 2];
        let mut scales = vec![127u8; rows * cols / 32];
        // Column 5 (high nibble of byte 2): +0 in row 0, −0 in row 1.
        codes[2] = 0x01;
        codes[32 + 2] = 0x81;
        // Column 40 (low nibble of byte 20) zero in row 0 only.
        codes[20] = 0x10;
        // Column 6 zero in both rows.
        codes[3] = 0x10;
        codes[32 + 3] = 0x18;
        let s = scan_columns(PayloadKind::Mxfp4, &codes, Some(&scales), rows, cols, true).unwrap();
        assert_eq!(s.zero.iter_ones().collect::<Vec<_>>(), vec![5, 6]);
        assert_eq!(s.max_abs.as_ref().unwrap()[5], 0.0);
        assert_eq!(s.max_abs.as_ref().unwrap()[40], 0.5);
        // A NaN scale in row 1, group 0 makes all of its 32 columns non-finite, zero nibble or not.
        scales[2] = 0xFF;
        let s = scan_columns(PayloadKind::Mxfp4, &codes, Some(&scales), rows, cols, true).unwrap();
        assert_eq!(s.zero.count_ones(), 0);
        assert_eq!(s.nonfinite.iter_ones().collect::<Vec<_>>(), (0..32).collect::<Vec<_>>());
        assert_eq!(s.max_abs.unwrap()[5], f32::INFINITY);
        // Rows: all-zero nibbles and a real scale.
        let z = vec![0x80u8; 32];
        let r = scan_rows(PayloadKind::Mxfp4, &[z.clone(), codes[..32].to_vec()].concat(), Some(&[127, 127, 127, 127]), 2, 64).unwrap();
        assert_eq!(r.zero.iter_ones().collect::<Vec<_>>(), vec![0]);
        let r = scan_rows(PayloadKind::Mxfp4, &[z.clone(), z].concat(), Some(&[127, 0xFF, 127, 127]), 2, 64).unwrap();
        assert_eq!((r.zero.iter_ones().collect::<Vec<_>>(), r.nonfinite.iter_ones().collect::<Vec<_>>()), (vec![1], vec![0]));
        assert!(scan_columns(PayloadKind::Mxfp4, &codes, None, rows, cols, false).is_err(), "MXFP4 needs its scale plane");
    }

    #[test]
    fn w25_zero_is_a_zero_scale_group() {
        // [2 rows, 128 cols]: 2 groups per row, 16 code bytes and one FP16 scale each.
        let codes = vec![0xE4u8; 2 * 2 * 16];
        let one = 0x3C00u16.to_le_bytes();
        let nz = 0x8000u16.to_le_bytes();
        let scales = [one, [0, 0], one, nz].concat();
        let s = scan_columns(PayloadKind::W25Q2, &codes, Some(&scales), 2, 128, true).unwrap();
        assert_eq!(s.zero.iter_ones().collect::<Vec<_>>(), (64..128).collect::<Vec<_>>(), "group 1 has scale +0 and −0");
        let m = s.max_abs.unwrap();
        assert!(m[..64].iter().all(|&v| v == 1.510_742_2 || v == 0.452_880_86));
        assert!(m[64..].iter().all(|&v| v == 0.0));
        let r = scan_rows(PayloadKind::W25Q2, &codes, Some(&[[0, 0], nz, one, [0, 0]].concat()), 2, 128).unwrap();
        assert_eq!(r.zero.iter_ones().collect::<Vec<_>>(), vec![0]);
        // An infinite scale is not zero and marks its group.
        let inf = 0x7C00u16.to_le_bytes();
        let s = scan_columns(PayloadKind::W25Q2, &codes, Some(&[[0, 0], inf, [0, 0], [0, 0]].concat()), 2, 128, false).unwrap();
        assert_eq!(s.zero.iter_ones().collect::<Vec<_>>(), (0..64).collect::<Vec<_>>());
        assert_eq!(s.nonfinite.iter_ones().collect::<Vec<_>>(), (64..128).collect::<Vec<_>>());
    }

    fn int4_fixture() -> Int4Dense {
        let (rows, cols) = (32, 64);
        let mut m = Int4Dense::zeros(rows, cols);
        for r in 0..rows {
            for gi in 0..2 {
                m.zp[r * 2 + gi] = ((r + 3 * gi) % 16) as u8;
                m.scale[r * 2 + gi] = f32_to_bf16(0.01 * (1 + r + gi) as f32);
            }
            for c in 0..cols {
                m.codes[r * cols + c] = ((r * 7 + c * 5 + 1) % 16) as u8;
            }
        }
        m
    }

    #[test]
    fn int4_pack_and_unpack_are_inverse_and_follow_the_tile_order() {
        let m = int4_fixture();
        let packed = m.pack();
        assert_eq!(packed.len(), 2 * int4_stride(64));
        assert_eq!(Int4Dense::unpack(&packed, 32, 64).unwrap(), m);
        // §6.2: element (row 9, col 3) of tile 0 is lane 5, element 3 → word 5, nibble 3.
        let mut one = Int4Dense::zeros(16, 32);
        one.codes[9 * 32 + 3] = 0xA;
        one.zp[2] = 7;
        one.scale[5] = 0x4000;
        let b = one.pack();
        assert_eq!(b.len(), 384);
        assert_eq!(b[5 * 4 + 1], 0xA0);
        assert_eq!(&b[256 + 10..256 + 12], &[0x00, 0x40], "scale of row 5");
        assert_eq!(b[288 + 1], 0x07, "zero point of row 2 is nibble 2");
        // A matrix of 17 rows is two tiles; the 15 rows of padding are zero.
        let mut odd = Int4Dense::zeros(17, 32);
        odd.codes[16 * 32] = 5;
        let b = odd.pack();
        assert_eq!(b.len(), 2 * 384);
        let back = Int4Dense::unpack(&b, 32, 32).unwrap();
        assert_eq!(back.codes[16 * 32], 5);
        assert_eq!(back.codes.iter().filter(|&&c| c != 0).count(), 1);
        assert!(Int4Dense::unpack(&b, 17, 32).is_err() && Int4Dense::unpack(&b[..700], 32, 32).is_err());
    }

    #[test]
    fn int4_zero_is_code_equal_to_zero_point_with_a_finite_scale() {
        let mut m = int4_fixture();
        // Column 10 zero in every row; column 40 zero in every row but with a NaN scale in row 3.
        for r in 0..m.rows {
            m.codes[r * 64 + 10] = m.zp[r * 2];
            m.codes[r * 64 + 40] = m.zp[r * 2 + 1];
        }
        let s = scan_columns(PayloadKind::Int4G32T16, &m.pack(), None, 32, 64, true).unwrap();
        assert_eq!(s.zero.iter_ones().collect::<Vec<_>>(), vec![10, 40]);
        assert_eq!(s.max_abs.as_ref().unwrap()[10], 0.0);
        m.scale[3 * 2 + 1] = 0x7FC0;
        let s = scan_columns(PayloadKind::Int4G32T16, &m.pack(), None, 32, 64, false).unwrap();
        assert_eq!(s.zero.iter_ones().collect::<Vec<_>>(), vec![10]);
        assert_eq!(s.nonfinite.iter_ones().collect::<Vec<_>>(), (32..64).collect::<Vec<_>>());
        // Row 4: every code on its zero point.
        let mut m = int4_fixture();
        for c in 0..64 {
            m.codes[4 * 64 + c] = m.zp[4 * 2 + c / 32];
        }
        let r = scan_rows(PayloadKind::Int4G32T16, &m.pack(), None, 32, 64).unwrap();
        assert_eq!(r.zero.iter_ones().collect::<Vec<_>>(), vec![4]);
        // The decoder returns integers and scales; value() is their product.
        let d = decode(PayloadKind::Int4G32T16, &m.pack(), None, 32, 64).unwrap();
        assert_eq!(d.value(4, 7), 0.0);
        assert_eq!(d.value(0, 0), (m.codes[0] as f32 - m.zp[0] as f32) * bf16_to_f32(m.scale[0]));
    }

    #[test]
    fn nibbles_move_one_by_one_and_in_runs() {
        // 24 source columns holding 1, 2, 3, … (mod 15, plus one so that none is zero).
        let val = |c: usize| (c % 15 + 1) as u8;
        let mut src = vec![0u8; 12];
        for c in 0..24 {
            src[c / 2] |= val(c) << (4 * (c % 2));
        }
        let read = |b: &[u8], c: usize| if c % 2 == 0 { b[c / 2] & 0xF } else { b[c / 2] >> 4 };
        // Every way a run can sit: equal parity from an even and from an odd column, shifted
        // parity, short runs, a single column.
        for keep in [
            (0..24).collect::<Vec<usize>>(),
            (1..24).collect(),
            (2..23).collect(),
            vec![0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 17, 18, 23],
            (3..14).chain(15..24).collect(),
            vec![7],
        ] {
            let pairs: Vec<(usize, usize)> = keep.iter().copied().enumerate().collect();
            let mut dst = vec![0u8; keep.len().div_ceil(2)];
            move_nibbles(&src, &mut dst, &runs(&pairs));
            for (to, &from) in keep.iter().enumerate() {
                assert_eq!(read(&dst, to), val(from), "column {from} → {to} of {keep:?}");
            }
            if keep.len() % 2 == 1 {
                assert_eq!(dst[keep.len() / 2] >> 4, 0, "the padding nibble of an odd row is zero");
            }
            // And back: the dropped columns come back as zero nibbles.
            let back_pairs: Vec<(usize, usize)> = pairs.iter().map(|&(a, b)| (b, a)).collect();
            let mut back = vec![0u8; 12];
            move_nibbles(&dst, &mut back, &runs(&back_pairs));
            for c in 0..24 {
                assert_eq!(read(&back, c), if keep.contains(&c) { val(c) } else { 0 }, "column {c} of {keep:?}");
            }
        }
    }

    #[test]
    fn nibbles_of_any_move_land_where_they_would_one_by_one() {
        let mut rng = Rng::new(0x41B);
        for round in 0..4000 {
            // Runs of 1 to 9 columns with gaps of 0 to 3 on both sides, in a source of random nibbles.
            let (mut pairs, mut to, mut from) = (Vec::new(), rng.below(4), rng.below(4));
            for _ in 0..rng.below(8) {
                let n = 1 + rng.below(9);
                pairs.extend((0..n).map(|k| (to + k, from + k)));
                (to, from) = (to + n + rng.below(4), from + n + rng.below(4));
            }
            let src: Vec<u8> = (0..from.div_ceil(2)).map(|_| rng.next_u64() as u8).collect();
            let mut dst = vec![0u8; to.div_ceil(2)];
            move_nibbles(&src, &mut dst, &runs(&pairs));
            let mut want = vec![0u8; dst.len()];
            for &(d, s) in &pairs {
                want[d / 2] |= ((src[s / 2] >> (4 * (s % 2))) & 0xF) << (4 * (d % 2));
            }
            assert_eq!(dst, want, "round {round}: {pairs:?}");
        }
    }

    #[test]
    fn mxfp4_columns_keep_the_scale_of_their_group_when_neighbours_go() {
        // [1 row, 64 cols]: group 0 scaled by 2, group 1 by 1/2; every code is 1.0 (nibble 2).
        let codes = vec![0x22u8; 32];
        let scales = [128u8, 126];
        let dense = decode(PayloadKind::Mxfp4, &codes, Some(&scales), 1, 64).unwrap();
        assert_eq!((dense.value(0, 0), dense.value(0, 63)), (2.0, 0.5));
        // Keep columns 3, 30, 31 of group 0 and 32, 40 of group 1: five columns, both groups.
        let keep = [3usize, 30, 31, 32, 40];
        let mut small = vec![0u8; 3];
        move_nibbles(&codes, &mut small, &runs(&keep.iter().copied().enumerate().collect::<Vec<_>>()));
        let map = [0u32, 0, 0, 1, 1];
        let m = decode_grouped(PayloadKind::Mxfp4, &small, Some(&scales), 1, 5, 2, Some(&map)).unwrap();
        assert_eq!((0..5).map(|c| m.value(0, c)).collect::<Vec<_>>(), vec![2.0, 2.0, 2.0, 0.5, 0.5]);
        // Only group 1 left: its scale is the only one stored.
        let m = decode_grouped(PayloadKind::Mxfp4, &small, Some(&scales[1..]), 1, 2, 1, Some(&[0, 0])).unwrap();
        assert_eq!((m.value(0, 0), m.value(0, 1)), (0.5, 0.5));
        // Without a map the columns must be whole groups; a map must fit.
        assert!(decode_grouped(PayloadKind::Mxfp4, &small, Some(&scales), 1, 5, 2, None).is_err());
        assert!(decode_grouped(PayloadKind::Mxfp4, &small, Some(&scales), 1, 5, 2, Some(&[0, 0, 0, 1, 2])).is_err());
        assert!(decode_grouped(PayloadKind::Mxfp4, &small, Some(&scales), 1, 5, 2, Some(&[0, 0, 0])).is_err());
        assert!(decode_grouped(PayloadKind::W25Q2, &[0u8; 16], Some(&[0, 0]), 1, 5, 1, Some(&[0; 5])).is_err(), "W25 columns come in whole groups");
        assert!(scan_columns(PayloadKind::Mxfp4, &small, Some(&scales), 1, 5, false).is_err());
    }

    #[test]
    fn decoders_match_the_scans_on_what_is_zero() {
        let codes = vec![0x80u8; 32];
        let d = decode(PayloadKind::Mxfp4, &codes, Some(&[127, 130]), 1, 64).unwrap();
        assert!((0..64).all(|c| d.value(0, c) == 0.0));
        let mut codes = vec![0x21u8; 32];
        codes[0] = 0x9F;
        let d = decode(PayloadKind::Mxfp4, &codes, Some(&[128, 127]), 1, 64).unwrap();
        assert_eq!((d.value(0, 0), d.value(0, 1), d.value(0, 2), d.value(0, 33)), (-12.0, -1.0, 1.0, 1.0));
        let d = decode(PayloadKind::W25Q2, &[0xE4u8; 16], Some(&0x4000u16.to_le_bytes()), 1, 64).unwrap();
        // 0xE4 = codes 0, 1, 2, 3 at shifts 0, 2, 4, 6: weights 0, 2, 4, 6 of the group.
        assert_eq!((d.value(0, 0), d.value(0, 2), d.value(0, 4), d.value(0, 6)), (-3.021_484_4, -0.905_761_7, 0.905_761_7, 3.021_484_4));
    }
}

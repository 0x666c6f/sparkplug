//! What the bytes of each tensor format mean (WEIGHT_FORMAT.md §6): the decoders the reference
//! backend computes with. The converter's packers (in `sparkplug-format`) are tested against them.
use crate::numerics::{bf16_to_f32, e2m1_to_f32, e4m3_to_f32, e8m0_to_f32, f16_to_f32, f32_slice, round_f16};

mod mxfp4_s2;
mod nvfp4;
pub mod packed_int4;

#[cfg(test)]
pub(crate) use mxfp4_s2::mxfp4_s2_record;
pub use mxfp4_s2::{Mxfp4S2Error, Mxfp4S2Offsets};

pub const ALIGN_TILE: u64 = 128;

/// Rounds `x` up to a multiple of `a`.
pub const fn up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// Row of element `e` of lane `l` in a 16×16 A-operand sub-tile (§6.2).
#[inline]
pub const fn frag_row(l: usize, e: usize) -> usize {
    l / 4 + 8 * ((e / 2) % 2)
}

/// Column of element `e` of lane `l` in a 16×16 A-operand sub-tile (§6.2).
#[inline]
pub const fn frag_col(l: usize, e: usize) -> usize {
    2 * (l % 4) + (e % 2) + 8 * (e / 4)
}

/// Bytes per 16-row tile of an `INT4G32_T16` matrix with `k` columns.
pub const fn int4_stride(k: u64) -> u64 {
    up((k / 32) * 296, ALIGN_TILE)
}

/// Bytes per 16-row tile of an `MXFP8_T16` matrix with `k` columns.
pub const fn mxfp8_stride(k: u64) -> u64 {
    up((k / 32) * 528, ALIGN_TILE)
}

/// A decoded group-quantized matrix: `W[n,k] = q[n,k] · scale[n, k/32]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupMatrix {
    pub n: usize,
    pub k: usize,
    /// Integer (INT4: `code − zp`) or E4M3 values, row-major `[n, k]`.
    pub q: Vec<f32>,
    /// `[n, k/32]` scales.
    pub scale: Vec<f32>,
}

impl GroupMatrix {
    /// The dense FP32 matrix (`q · scale` per element).
    pub fn dense(&self) -> Vec<f32> {
        let g = self.k / 32;
        let mut out = vec![0.0; self.n * self.k];
        for r in 0..self.n {
            for c in 0..self.k {
                out[r * self.k + c] = self.q[r * self.k + c] * self.scale[r * g + c / 32];
            }
        }
        out
    }

    /// `y[r] = Σ_g scale[r,g] · Σ_{k∈g} q[r,k]·x[k]`: the scale applied to each group's partial
    /// sum in FP32, as the kernels do (CUDA_KERNELS.md K03 parity note).
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        let g = self.k / 32;
        for r in 0..self.n {
            let row = &self.q[r * self.k..(r + 1) * self.k];
            let mut total = 0.0f32;
            for gi in 0..g {
                let mut acc = 0.0f32;
                for c in gi * 32..gi * 32 + 32 {
                    acc += row[c] * x[c];
                }
                total += self.scale[r * g + gi] * acc;
            }
            y[r] = total;
        }
    }
}

/// Decodes an `INT4G32_T16` tensor `[n, k]` (§6.3).
pub fn int4_decode(bytes: &[u8], n: usize, k: usize) -> GroupMatrix {
    let g = k / 32;
    let stride = int4_stride(k as u64) as usize;
    assert!(bytes.len() >= n / 16 * stride, "INT4 tensor too short");
    let mut q = vec![0.0f32; n * k];
    let mut scale = vec![0.0f32; n * g];
    for t in 0..n / 16 {
        let tile = &bytes[t * stride..(t + 1) * stride];
        let mut zp = vec![[0u8; 16]; g];
        for gi in 0..g {
            let zbytes = &tile[g * 288 + gi * 8..g * 288 + gi * 8 + 8];
            let z = u64::from_le_bytes(zbytes.try_into().unwrap());
            for r in 0..16 {
                zp[gi][r] = ((z >> (4 * r)) & 0xF) as u8;
                let s = &tile[g * 256 + gi * 32 + r * 2..g * 256 + gi * 32 + r * 2 + 2];
                scale[(16 * t + r) * g + gi] = bf16_to_f32(u16::from_le_bytes([s[0], s[1]]));
            }
        }
        for (gi, zg) in zp.iter().enumerate() {
            for s in 0..2 {
                for l in 0..32 {
                    let wi = ((2 * gi + s) * 32 + l) * 4;
                    let word = u32::from_le_bytes(tile[wi..wi + 4].try_into().unwrap());
                    for e in 0..8 {
                        let code = (word >> (4 * e)) & 0xF;
                        let r = frag_row(l, e);
                        let c = 32 * gi + 16 * s + frag_col(l, e);
                        q[(16 * t + r) * k + c] = code as f32 - zg[r] as f32;
                    }
                }
            }
        }
    }
    GroupMatrix { n, k, q, scale }
}

/// Decodes an `MXFP8_T16` tensor `[n, k]` (§6.4).
pub fn mxfp8_decode(bytes: &[u8], n: usize, k: usize) -> GroupMatrix {
    let g = k / 32;
    let stride = mxfp8_stride(k as u64) as usize;
    assert!(bytes.len() >= n / 16 * stride, "MXFP8 tensor too short");
    let mut q = vec![0.0f32; n * k];
    let mut scale = vec![0.0f32; n * g];
    for t in 0..n / 16 {
        let tile = &bytes[t * stride..(t + 1) * stride];
        for gi in 0..g {
            for r in 0..16 {
                scale[(16 * t + r) * g + gi] = e8m0_to_f32(tile[g * 512 + gi * 16 + r]);
            }
            for s in 0..2 {
                for l in 0..32 {
                    for e in 0..8 {
                        let code = tile[((2 * gi + s) * 32 + l) * 8 + e];
                        let r = frag_row(l, e);
                        let c = 32 * gi + 16 * s + frag_col(l, e);
                        q[(16 * t + r) * k + c] = e4m3_to_f32(code);
                    }
                }
            }
        }
    }
    GroupMatrix { n, k, q, scale }
}

/// Decodes a row-major BF16 matrix.
pub fn bf16_decode(bytes: &[u8]) -> Vec<f32> {
    crate::numerics::bf16_slice_to_f32(bytes)
}

/// The FP16 codebook of `W25Q2` (§6.5).
pub const W25_CODEBOOK: [u16; 4] = [0xBE0B, 0xB73F, 0x373F, 0x3E0B];

/// The WHT64 sign mask the W25 kernels are built for.
pub const W25_SIGN_MASK: u64 = 0x8777_7888_7888_7888;

/// Byte and shift of weight `i` inside a 64-weight, 16-byte W25 group.
#[inline]
pub const fn w25_pos(i: usize) -> (usize, u32) {
    (2 * (i / 8) + (i % 2), (2 * ((i / 2) % 4)) as u32)
}

/// Rows, and columns, that share a scale in an `FP8B128` record.
pub const FP8_BLOCK: usize = 128;

/// Geometry of one routed-expert record: `W1[n_mid, k_lat]`, `W2[k_lat, n_mid]`. A SwiGLU expert
/// (`FP8B128`) has two matrices of `W1`'s shape, the gate and the up projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGeom {
    pub n_mid: usize,
    pub k_lat: usize,
}

impl ExpertGeom {
    /// `[W1 codes | S1 | W2 codes | S2]` offsets and record size for `W25Q2`.
    pub fn w25_sub_offsets(&self) -> ([u64; 4], u64) {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        let w1 = n * k / 4;
        let s1 = n * (k / 64) * 2;
        let w2 = k * n / 4;
        let s2 = k * (n / 64) * 2;
        ([0, w1, w1 + s1, w1 + s1 + w2], w1 + s1 + w2 + s2)
    }

    /// `[W1 codes | S1 | W2 codes | S2]` offsets and record size for `MXFP4`.
    pub fn mxfp4_sub_offsets(&self) -> ([u64; 4], u64) {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        let w1 = n * k / 2;
        let s1 = n * (k / 32);
        let w2 = k * n / 2;
        let s2 = k * (n / 32);
        ([0, w1, w1 + s1, w1 + s1 + w2], w1 + s1 + w2 + s2)
    }

    /// `[W1 codes | S1 | W2 codes | S2]` offsets and record size for `FP8B128`. `W1` is the gate, then
    /// the up projection, and so is `S1`. Every plane starts at a multiple of 128 bytes.
    pub fn fp8_sub_offsets(&self) -> ([u64; 4], u64) {
        let (n, k) = (self.n_mid as u64, self.k_lat as u64);
        let scales = n.div_ceil(FP8_BLOCK as u64) * k.div_ceil(FP8_BLOCK as u64) * 4;
        let s1 = up(2 * n * k, ALIGN_TILE);
        let w2 = up(s1 + 2 * scales, ALIGN_TILE);
        let s2 = up(w2 + k * n, ALIGN_TILE);
        ([0, s1, w2, s2], s2 + scales)
    }
}

/// Decodes one W25 matrix `[rows, cols]` (codes plane + FP16 scale plane) to FP32 in the
/// rotated basis: `Ŵ_rot[n,k] = codebook[code] · scale[n, k/64]`.
pub fn w25_matrix_decode(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let gpr = cols / 64;
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for gi in 0..gpr {
            let grp = &codes[(r * gpr + gi) * 16..(r * gpr + gi) * 16 + 16];
            let so = (r * gpr + gi) * 2;
            let s = f16_to_f32(u16::from_le_bytes([scales[so], scales[so + 1]]));
            for i in 0..64 {
                let (b, sh) = w25_pos(i);
                let code = (grp[b] >> sh) & 3;
                out[r * cols + gi * 64 + i] = f16_to_f32(W25_CODEBOOK[code as usize]) * s;
            }
        }
    }
    out
}

/// Decodes one W25 expert record into `(W1_rot [n_mid, k_lat], W2_rot [k_lat, n_mid])`.
pub fn w25_expert_decode(record: &[u8], g: ExpertGeom) -> (Vec<f32>, Vec<f32>) {
    let (so, size) = g.w25_sub_offsets();
    assert!(record.len() as u64 >= size);
    let so: Vec<usize> = so.iter().map(|&v| v as usize).collect();
    let w1 = w25_matrix_decode(&record[so[0]..so[1]], &record[so[1]..so[2]], g.n_mid, g.k_lat);
    let w2 = w25_matrix_decode(&record[so[2]..so[3]], &record[so[3]..size as usize], g.k_lat, g.n_mid);
    (w1, w2)
}

/// Decodes one MXFP4 matrix `[rows, cols]` (packed E2M1 + E8M0 per 32 columns).
pub fn mxfp4_matrix_decode(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let byte = codes[r * cols / 2 + c / 2];
            let nib = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
            let s = e8m0_to_f32(scales[r * (cols / 32) + c / 32]);
            out[r * cols + c] = e2m1_to_f32(nib) * s;
        }
    }
    out
}

/// Decodes one MXFP4 expert record into `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])`.
pub fn mxfp4_expert_decode(record: &[u8], g: ExpertGeom) -> (Vec<f32>, Vec<f32>) {
    let (so, size) = g.mxfp4_sub_offsets();
    assert!(record.len() as u64 >= size);
    let so: Vec<usize> = so.iter().map(|&v| v as usize).collect();
    let w1 = mxfp4_matrix_decode(&record[so[0]..so[1]], &record[so[1]..so[2]], g.n_mid, g.k_lat);
    let w2 = mxfp4_matrix_decode(&record[so[2]..so[3]], &record[so[3]..size as usize], g.k_lat, g.n_mid);
    (w1, w2)
}

/// Decodes one matrix `[rows, cols]` of E4M3 codes, row-major, with an FP32 scale per block of
/// 128 × 128. The blocks at the right and the bottom edge may be smaller.
pub fn fp8_matrix_decode(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let (across, scales) = (cols.div_ceil(FP8_BLOCK), f32_slice(scales));
    codes[..rows * cols].iter().enumerate().map(|(i, &c)| e4m3_to_f32(c) * scales[i / cols / FP8_BLOCK * across + i % cols / FP8_BLOCK]).collect()
}

/// Decodes one FP8B128 expert record into `(W1 [2 · n_mid, k_lat], W2 [k_lat, n_mid])`. The gate and
/// the up projection have scales of their own, so a block never holds rows of both.
pub fn fp8_expert_decode(record: &[u8], g: ExpertGeom) -> (Vec<f32>, Vec<f32>) {
    let (so, size) = g.fp8_sub_offsets();
    assert!(record.len() as u64 >= size);
    let (n, k, so) = (g.n_mid, g.k_lat, so.map(|v| v as usize));
    let scales = n.div_ceil(FP8_BLOCK) * k.div_ceil(FP8_BLOCK) * 4;
    let half = |i: usize| fp8_matrix_decode(&record[i * n * k..], &record[so[1] + i * scales..][..scales], n, k);
    let w1 = [half(0), half(1)].concat();
    (w1, fp8_matrix_decode(&record[so[2]..], &record[so[3]..][..scales], k, n))
}

/// Where the rows of a q or k head go when only the first `rotary` of its `dim` elements turn: stored
/// row `j` is element `order[j]`. The model turns element `i` with `i + rotary / 2`; a kernel turns
/// `j` with `j + dim / 2`. In this order the two are one rotation, with frequencies of zero for the
/// elements that have no position, and with all of them turning it is the order they have.
pub fn partial_rotation_order(dim: usize, rotary: usize) -> Vec<usize> {
    assert!(dim % 2 == 0 && rotary % 2 == 0 && rotary <= dim, "{rotary} of {dim} elements turn");
    let (turning, still) = (rotary / 2, rotary + (dim - rotary) / 2);
    (0..turning).chain(rotary..still).chain(turning..rotary).chain(still..dim).collect()
}

/// Lane/slot → (row, column) of the first code of a Q2 word; the second code is at column + 16.
#[inline]
pub const fn q2_pos(word: usize, slot: usize) -> (usize, usize) {
    let lane = word % 32;
    let half = word / 32;
    let row = lane / 4 + ((slot / 2) % 2) * 8;
    let col = half * 32 + (slot / 4) * 8 + (lane % 4) * 2 + slot % 2;
    (row, col)
}

/// Decodes the Q2 screen (§6.7) to approximate FP32 rows `[v, d]`: `fp16(code·step + offset)`.
///
/// A row of a group takes four values only, so they are computed once per (row, group) and the
/// codes look them up: the same values as evaluating the expression per code, at a small fraction
/// of the cost (the FP16 conversions are exact software routines, and the main head of the real
/// artifact has 805 million codes, decoded on every launch of the reference K13 because the table
/// is too large to keep).
pub fn q2_decode(codes: &[u8], params: &[u8], v: usize, d: usize) -> Vec<f32> {
    let groups = d / 64;
    let mut out = vec![0.0; v * d];
    for t in 0..v / 16 {
        for gi in 0..groups {
            let mut values = [[0.0f32; 4]; 16];
            for (r, row) in values.iter_mut().enumerate() {
                let po = ((t * groups + gi) * 16 + r) * 4;
                let step = f16_to_f32(u16::from_le_bytes([params[po], params[po + 1]]));
                let off = f16_to_f32(u16::from_le_bytes([params[po + 2], params[po + 3]]));
                for (code, value) in row.iter_mut().enumerate() {
                    *value = round_f16(code as f32 * step + off);
                }
            }
            let base = (t * groups + gi) * 64;
            for w in 0..64 {
                let o = (base + w) * 4;
                let word = u32::from_le_bytes(codes[o..o + 4].try_into().unwrap());
                for slot in 0..8 {
                    let (r, c) = q2_pos(w, slot);
                    for (half, col) in [(0u32, c), (16, c + 16)] {
                        let code = (word >> (2 * slot as u32 + half)) & 3;
                        out[(16 * t + r) * d + gi * 64 + col] = values[r][code as usize];
                    }
                }
            }
        }
    }
    out
}

/// The Q2 copy (§6.7) of the rows `ids` of a head whose Q2 copy is `(codes, params)`, `d`
/// columns wide: row `i` of the result is row `ids[i]` of the head, code for code and parameter
/// for parameter. The Q2 search runs per row and group of 64 columns, so this is the copy the
/// converter would build of the selected rows — and the MTP draft head is the LM head's rows at
/// the shortlist's ids (`select_rows` in the converter), so its Q2 copy is the LM head's at those
/// rows. `ids.len()` must be a multiple of 16.
///
/// Within a tile's group, row `r`'s 64 codes are in the words `half · 32 + 4 · (r mod 8) + q`
/// (`half` 0 … 1, `q` 0 … 3) at the bits `0x0F0F_0F0F << 4 · (r / 8)` ([`q2_pos`]): moving a row
/// is one masked shift per word.
pub fn q2_gather_rows(codes: &[u8], params: &[u8], d: usize, ids: &[u32]) -> (Vec<u8>, Vec<u8>) {
    assert!(d % 64 == 0 && ids.len() % 16 == 0, "Q2G64 rows come in tiles of 16, columns in groups of 64");
    let groups = d / 64;
    let rows = ids.len();
    let mut out_codes = vec![0u8; rows * d / 4];
    let mut out_params = vec![0u8; rows * d / 16];
    let word = |b: &[u8], w: usize| u32::from_le_bytes([b[4 * w], b[4 * w + 1], b[4 * w + 2], b[4 * w + 3]]);
    for t in 0..rows / 16 {
        for g in 0..groups {
            let mut words = [0u32; 64];
            for (rd, &id) in ids[16 * t..16 * t + 16].iter().enumerate() {
                let (ts, rs) = (id as usize / 16, id as usize % 16);
                let (po_s, po_d) = (((ts * groups + g) * 16 + rs) * 4, ((t * groups + g) * 16 + rd) * 4);
                out_params[po_d..po_d + 4].copy_from_slice(&params[po_s..po_s + 4]);
                let src = (ts * groups + g) * 64;
                for half in 0..2 {
                    for q in 0..4 {
                        let bits = (word(codes, src + half * 32 + 4 * (rs % 8) + q) >> (4 * (rs / 8))) & 0x0F0F_0F0F;
                        words[half * 32 + 4 * (rd % 8) + q] |= bits << (4 * (rd / 8));
                    }
                }
            }
            let dst = (t * groups + g) * 64 * 4;
            for (w, v) in words.iter().enumerate() {
                out_codes[dst + 4 * w..dst + 4 * w + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    (out_codes, out_params)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The code of head row `row`, column `col` of a Q2 copy `d` columns wide, by [`q2_pos`].
    fn q2_code(codes: &[u8], d: usize, row: usize, col: usize) -> u32 {
        let (t, g, c) = (row / 16, col / 64, col % 64);
        let base = (t * (d / 64) + g) * 64;
        for w in 0..64 {
            for slot in 0..8 {
                let (r, c0) = q2_pos(w, slot);
                if r != row % 16 || (c0 != c && c0 + 16 != c) {
                    continue;
                }
                let o = (base + w) * 4;
                let word = u32::from_le_bytes(codes[o..o + 4].try_into().unwrap());
                return (word >> (2 * slot + if c0 == c { 0 } else { 16 })) & 3;
            }
        }
        unreachable!("every (row, column) has a slot")
    }

    #[test]
    fn a_gathered_q2_copy_is_the_selected_rows_code_for_code() {
        let (v, d) = (80, 192);
        // Deterministic pseudo-random bytes: every code and parameter pattern is a copy test.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u8
        };
        let codes: Vec<u8> = (0..v * d / 4).map(|_| next()).collect();
        let params: Vec<u8> = (0..v * d / 16).map(|_| next()).collect();
        // 32 rows, out of order, with a repeat, from every tile.
        let ids: Vec<u32> = (0..31u32).map(|i| (i * 37 + 5) % v as u32).chain([5]).collect();
        let (gc, gp) = q2_gather_rows(&codes, &params, d, &ids);
        assert_eq!((gc.len(), gp.len()), (32 * d / 4, 32 * d / 16));
        for (i, &id) in ids.iter().enumerate() {
            for col in 0..d {
                assert_eq!(q2_code(&gc, d, i, col), q2_code(&codes, d, id as usize, col), "row {i} (head row {id}), column {col}");
            }
            for g in 0..d / 64 {
                let (src, dst) = ((((id as usize / 16) * (d / 64) + g) * 16 + id as usize % 16) * 4, (((i / 16) * (d / 64) + g) * 16 + i % 16) * 4);
                assert_eq!(gp[dst..dst + 4], params[src..src + 4]);
            }
        }
        // So the decoded rows are the head's rows.
        let (all, some) = (q2_decode(&codes, &params, v, d), q2_decode(&gc, &gp, 32, d));
        for (i, &id) in ids.iter().enumerate() {
            let (a, b) = (&all[id as usize * d..(id as usize + 1) * d], &some[i * d..(i + 1) * d]);
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "row {i}");
        }
    }

    #[test]
    fn fragment_map_covers_each_subtile_element_once() {
        let mut seen = [[false; 16]; 16];
        for l in 0..32 {
            for e in 0..8 {
                let (r, c) = (frag_row(l, e), frag_col(l, e));
                assert!(!seen[r][c]);
                seen[r][c] = true;
            }
        }
        // Lane 0 holds (0,0),(0,1),(8,0),(8,1),(0,8),(0,9),(8,8),(8,9) — the m16n8k16 A fragment.
        let lane0: Vec<_> = (0..8).map(|e| (frag_row(0, e), frag_col(0, e))).collect();
        assert_eq!(lane0, vec![(0, 0), (0, 1), (8, 0), (8, 1), (0, 8), (0, 9), (8, 8), (8, 9)]);
    }

    #[test]
    fn documented_tile_strides() {
        // WEIGHT_FORMAT.md §6.3 / §6.4 tables.
        assert_eq!(int4_stride(1536), 14_208);
        assert_eq!(int4_stride(3072), 28_416);
        assert_eq!(int4_stride(4096), 37_888);
        assert_eq!(int4_stride(6144), 56_832);
        assert_eq!(int4_stride(12288), 113_664);
        assert_eq!(mxfp8_stride(3072), 50_688);
        assert_eq!(mxfp8_stride(4096), 67_584);
        assert_eq!(mxfp8_stride(768), 12_672);
    }

    #[test]
    fn documented_expert_records() {
        let g = ExpertGeom { n_mid: 4096, k_lat: 768 };
        assert_eq!(g.w25_sub_offsets(), ([0, 786_432, 884_736, 1_671_168], 1_769_472));
        assert_eq!(g.mxfp4_sub_offsets(), ([0, 1_572_864, 1_671_168, 3_244_032], 3_342_336));
        // Qwen4-35B-A3B's.
        let g = ExpertGeom { n_mid: 512, k_lat: 2048 };
        assert_eq!(g.fp8_sub_offsets(), ([0, 2_097_152, 2_097_664, 3_146_240], 3_146_496));
    }

    /// An expert of 130 × 200, so that no side is a whole number of blocks: a code of 1.0 everywhere
    /// makes every weight the scale of its block.
    #[test]
    fn a_weight_of_an_fp8_expert_has_the_scale_of_its_block_and_its_matrix() {
        let g = ExpertGeom { n_mid: 130, k_lat: 200 };
        let (so, size) = g.fp8_sub_offsets();
        assert_eq!((so, size), ([0, 52_096, 52_224, 78_336], 78_352));
        let mut record = vec![0u8; size as usize];
        record[..2 * 130 * 200].fill(0x38);
        record[so[2] as usize..][..200 * 130].fill(0x38);
        let put = |record: &mut Vec<u8>, at: u64, v: &[f32]| {
            v.iter().enumerate().for_each(|(i, x)| record[at as usize + 4 * i..][..4].copy_from_slice(&x.to_le_bytes()))
        };
        // Two blocks down and two across, of the gate, the up projection and the down projection.
        put(&mut record, so[1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        put(&mut record, so[3], &[9.0, 10.0, 11.0, 12.0]);
        let (w1, w2) = fp8_expert_decode(&record, g);
        let at = |r: usize, c: usize| w1[r * 200 + c];
        assert_eq!([at(0, 0), at(127, 127), at(127, 128), at(128, 127), at(129, 199)], [1.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!([at(130, 0), at(257, 128), at(258, 0), at(259, 199)], [5.0, 6.0, 7.0, 8.0]);
        assert_eq!([w2[0], w2[128], w2[128 * 130], w2[199 * 130 + 129]], [9.0, 10.0, 11.0, 12.0]);
        assert_eq!((w1.len(), w2.len()), (2 * 130 * 200, 200 * 130));
    }

    #[test]
    fn partial_rotations_as_documented() {
        // Eight elements of which four turn: 0 with 2 and 1 with 3 in the model, `j` with `j + 4` here.
        assert_eq!(partial_rotation_order(8, 4), [0, 1, 4, 5, 2, 3, 6, 7]);
        assert_eq!(partial_rotation_order(6, 6), [0, 1, 2, 3, 4, 5]);
        for (dim, rotary) in [(256, 64), (128, 64), (16, 8), (4, 0)] {
            let order = partial_rotation_order(dim, rotary);
            assert_eq!((0..dim).filter(|i| order.contains(i)).count(), dim);
            for j in 0..dim / 2 {
                let (a, b) = (order[j], order[j + dim / 2]);
                assert_eq!(a < rotary, b < rotary, "element {a} is stored to turn with {b}");
                assert!(a >= rotary || b == a + rotary / 2, "{a} turns with {b}");
            }
        }
    }

    #[test]
    fn w25_byte_interleave_matches_spec() {
        // byte 0 holds weights {0,2,4,6}, byte 1 {1,3,5,7}, byte 2 {8,10,12,14}, byte 3 {9,11,13,15}.
        let holders = |b: usize| (0..64).filter(|&i| w25_pos(i).0 == b).collect::<Vec<_>>();
        assert_eq!(holders(0), vec![0, 2, 4, 6]);
        assert_eq!(holders(1), vec![1, 3, 5, 7]);
        assert_eq!(holders(2), vec![8, 10, 12, 14]);
        assert_eq!(holders(3), vec![9, 11, 13, 15]);
        // As u32 words: weight 16w + 2p + j sits at bit (16 if p ≥ 4 else 0) + 8j + 2(p mod 4).
        for i in 0..64 {
            let (b, sh) = w25_pos(i);
            let bit_in_word = (b % 4) * 8 + sh as usize;
            let (w, p, j) = (i / 16, (i % 16) / 2, i % 2);
            assert_eq!(b / 4, w);
            assert_eq!(bit_in_word, (if p >= 4 { 16 } else { 0 }) + 8 * j + 2 * (p % 4));
        }
    }

    #[test]
    fn q2_word_map_covers_each_group_element_once() {
        let mut seen = vec![[false; 64]; 16];
        for w in 0..64 {
            for s in 0..8 {
                let (r, c) = q2_pos(w, s);
                for col in [c, c + 16] {
                    assert!(!seen[r][col], "dup {r} {col}");
                    seen[r][col] = true;
                }
            }
        }
        assert!(seen.iter().all(|row| row.iter().all(|&b| b)));
    }

    #[test]
    fn q2_decode_is_the_expression_of_each_code() {
        let (v, d) = (32, 128);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let codes: Vec<u8> = (0..v * d / 4).map(|_| next() as u8).collect();
        // Every bit pattern of FP16 occurs as a step or an offset somewhere: subnormals, infinities
        // and NaNs included.
        let mut params = Vec::new();
        for i in 0..v * d / 64 {
            let (step, off) = (if i % 4 == 0 { 0x7C00u16 + (i as u16 % 3) } else { next() as u16 }, next() as u16);
            params.extend_from_slice(&step.to_le_bytes());
            params.extend_from_slice(&off.to_le_bytes());
        }
        let got = q2_decode(&codes, &params, v, d);
        let groups = d / 64;
        for t in 0..v / 16 {
            for gi in 0..groups {
                for w in 0..64 {
                    let o = ((t * groups + gi) * 64 + w) * 4;
                    let word = u32::from_le_bytes(codes[o..o + 4].try_into().unwrap());
                    for slot in 0..8 {
                        let (r, c) = q2_pos(w, slot);
                        for (half, col) in [(0u32, c), (16, c + 16)] {
                            let code = (word >> (2 * slot as u32 + half)) & 3;
                            let po = ((t * groups + gi) * 16 + r) * 4;
                            let step = f16_to_f32(u16::from_le_bytes([params[po], params[po + 1]]));
                            let off = f16_to_f32(u16::from_le_bytes([params[po + 2], params[po + 3]]));
                            let want = round_f16(code as f32 * step + off);
                            let at = (16 * t + r) * d + gi * 64 + col;
                            assert_eq!(got[at].to_bits(), want.to_bits(), "row {} column {}", 16 * t + r, gi * 64 + col);
                        }
                    }
                }
            }
        }
    }
}

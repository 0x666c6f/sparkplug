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
use sparkplug_core::layouts::{frag_col, frag_row, up, ExpertGeom, ALIGN_TILE, W25_SIGN_MASK};
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16, wht64_rotate};

/// Edge of a sub-tile.
pub const SUB: usize = 16;
/// Weights of a sub-tile: the length of a trellis sequence.
pub const SEQ: usize = SUB * SUB;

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

/// One matrix in the trellis format.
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
    fn check(rows: usize, cols: usize, spec: &TrellisSpec) -> Result<(), Exl3Error> {
        if spec.seq_len != SEQ {
            return Err(Exl3Error::Spec(format!("a sub-tile holds {SEQ} weights, the code holds {}", spec.seq_len)));
        }
        if rows == 0 || cols == 0 || rows % SUB != 0 || cols % SUB != 0 {
            return Err(Exl3Error::Shape(format!("[{rows}, {cols}] is not a whole number of 16×16 sub-tiles")));
        }
        Ok(())
    }

    /// Bytes of the three planes `[streams, sub-tile scales, row scales]`, each padded to whole 128-byte lines.
    pub fn plane_bytes(rows: usize, cols: usize, spec: &TrellisSpec) -> [u64; 3] {
        let subs = (rows / SUB * (cols / SUB)) as u64;
        [up(subs * spec.stream_bytes() as u64, ALIGN_TILE), up(subs * 2, ALIGN_TILE), up(rows as u64 * 2, ALIGN_TILE)]
    }

    /// Bytes this matrix occupies in a record.
    pub fn stored_bytes(&self) -> u64 {
        Self::plane_bytes(self.rows, self.cols, &self.spec).iter().sum()
    }

    /// Stored bits per weight, scales and padding included.
    pub fn bits_per_weight(&self) -> f64 {
        self.stored_bytes() as f64 * 8.0 / (self.rows * self.cols) as f64
    }

    /// Quantizes `w` (row-major, already in the basis the kernel multiplies in).
    pub fn quantize(w: &[f32], rows: usize, cols: usize, spec: TrellisSpec, tail: TailBiting) -> Result<Self, Exl3Error> {
        Self::check(rows, cols, &spec)?;
        if w.len() != rows * cols {
            return Err(Exl3Error::Shape(format!("{} weights for [{rows}, {cols}]", w.len())));
        }
        if w.iter().any(|v| !v.is_finite()) {
            return Err(Exl3Error::NonFinite);
        }
        let scales: Vec<(u16, f32)> =
            w.chunks_exact(cols).map(|row| fp16_scale((row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / cols as f64).sqrt() as f32)).collect();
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
                // Least-squares gain of the chosen path, then into units of the raw code.
                let (num, den) = enc.values().zip(x.iter()).fold((0f64, 0f64), |(n, d), (c, &xi)| (n + c as f64 * xi as f64, d + c as f64 * c as f64));
                let gain = if num > 0.0 && den > 0.0 { (num / den) as f32 } else { 1.0 };
                *scale = fp16_scale(unit * gain / enc.code_rms()).0;
                Ok(())
            },
        )?;
        Ok(TrellisMatrix { rows, cols, spec, row_scales: scales.iter().map(|s| s.0).collect(), sub_scales, streams })
    }

    /// Decodes the matrix, row-major.
    pub fn dequantize(&self) -> Vec<f32> {
        let (cols, spec) = (self.cols, self.spec);
        let subs_per_tile = cols / SUB;
        let bytes = spec.stream_bytes();
        let mut out = vec![0f32; self.rows * cols];
        out.par_chunks_mut(SUB * cols).enumerate().for_each_init(
            || (Decoder::new(spec), [0f32; SEQ]),
            |(dec, raw), (tile, block)| {
                for sub in 0..subs_per_tile {
                    let idx = tile * subs_per_tile + sub;
                    dec.decode(&self.streams[idx * bytes..(idx + 1) * bytes], raw);
                    let ts = f16_to_f32(self.sub_scales[idx]);
                    for (i, &v) in raw.iter().enumerate() {
                        let (r, c) = sub_pos(i);
                        block[r * cols + sub * SUB + c] = v * ts * f16_to_f32(self.row_scales[tile * SUB + r]);
                    }
                }
            },
        );
        out
    }

    fn write(&self, out: &mut Vec<u8>) {
        let [streams, subs, rows] = Self::plane_bytes(self.rows, self.cols, &self.spec);
        let start = out.len();
        out.extend_from_slice(&self.streams);
        out.resize(start + streams as usize, 0);
        out.extend(self.sub_scales.iter().flat_map(|s| s.to_le_bytes()));
        out.resize(start + (streams + subs) as usize, 0);
        out.extend(self.row_scales.iter().flat_map(|s| s.to_le_bytes()));
        out.resize(start + (streams + subs + rows) as usize, 0);
    }

    /// Reads what [`Self::write`] wrote and nothing else. Every bit stream is a valid one, so all that can be
    /// wrong is a scale that is negative or not finite, or padding that is not zero.
    fn read(bytes: &[u8], rows: usize, cols: usize, spec: TrellisSpec) -> Result<Self, Exl3Error> {
        Self::check(rows, cols, &spec)?;
        let [streams, subs, row_plane] = Self::plane_bytes(rows, cols, &spec).map(|v| v as usize);
        if bytes.len() != streams + subs + row_plane {
            return Err(Exl3Error::Record(format!("{} bytes for a matrix of {}", bytes.len(), streams + subs + row_plane)));
        }
        let used = |what: &str, plane: &[u8], n: usize| -> Result<Vec<u8>, Exl3Error> {
            if plane[n..].iter().any(|&b| b != 0) {
                return Err(Exl3Error::Record(format!("the padding after the {what}s is not zero")));
            }
            Ok(plane[..n].to_vec())
        };
        let scales = |what: &str, plane: &[u8], n: usize| -> Result<Vec<u16>, Exl3Error> {
            let scales: Vec<u16> = used(what, plane, 2 * n)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            match scales.iter().position(|&s| s >= 0x7C00) {
                Some(i) => Err(Exl3Error::Record(format!("{what} {i} is {}", f16_to_f32(scales[i])))),
                None => Ok(scales),
            }
        };
        let n_sub = rows / SUB * (cols / SUB);
        Ok(TrellisMatrix {
            rows,
            cols,
            spec,
            streams: used("bit stream", &bytes[..streams], n_sub * spec.stream_bytes())?,
            sub_scales: scales("sub-tile scale", &bytes[streams..streams + subs], n_sub)?,
            row_scales: scales("row scale", &bytes[streams + subs..], rows)?,
        })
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
        let w1: u64 = TrellisMatrix::plane_bytes(geom.n_mid, geom.k_lat, spec).iter().sum();
        let w2: u64 = TrellisMatrix::plane_bytes(geom.k_lat, geom.n_mid, spec).iter().sum();
        w1 + w2
    }

    /// Bytes of one record whose two matrices have different codes: `W1` as `w1`, `W2` as `w2`.
    /// Rates of 3 and 4 half-bits make a record of 1.75 bits per weight out of two half-bit codes.
    pub fn split_record_size(geom: ExpertGeom, w1: &TrellisSpec, w2: &TrellisSpec) -> u64 {
        let first: u64 = TrellisMatrix::plane_bytes(geom.n_mid, geom.k_lat, w1).iter().sum();
        let second: u64 = TrellisMatrix::plane_bytes(geom.k_lat, geom.n_mid, w2).iter().sum();
        first + second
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

    pub fn to_record(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.w1.stored_bytes() + self.w2.stored_bytes()) as usize);
        self.w1.write(&mut out);
        self.w2.write(&mut out);
        out
    }

    pub fn from_record(bytes: &[u8], geom: ExpertGeom, spec: TrellisSpec) -> Result<Self, Exl3Error> {
        Self::from_split_record(bytes, geom, spec, spec)
    }

    /// Reads a record whose `W1` was written with `spec_w1` and whose `W2` with `spec_w2`.
    pub fn from_split_record(bytes: &[u8], geom: ExpertGeom, spec_w1: TrellisSpec, spec_w2: TrellisSpec) -> Result<Self, Exl3Error> {
        let size = Self::split_record_size(geom, &spec_w1, &spec_w2);
        if bytes.len() as u64 != size {
            return Err(Exl3Error::Record(format!("{} bytes for a record of {size}", bytes.len())));
        }
        let split = TrellisMatrix::plane_bytes(geom.n_mid, geom.k_lat, &spec_w1).iter().sum::<u64>() as usize;
        Ok(TrellisExpert {
            w1: TrellisMatrix::read(&bytes[..split], geom.n_mid, geom.k_lat, spec_w1)?,
            w2: TrellisMatrix::read(&bytes[split..], geom.k_lat, geom.n_mid, spec_w2)?,
        })
    }
}

/// The W25 input rotation `H(sign ⊙ x) / 8` on every 64-column block of every row (WEIGHT_FORMAT.md §6.5).
pub fn rotate_input(w: &mut [f32], cols: usize) {
    w.chunks_exact_mut(cols).for_each(|row| wht64_rotate(row, W25_SIGN_MASK));
}

/// The inverse of [`rotate_input`]: `sign ⊙ H(y) / 8`.
pub fn unrotate_input(w: &mut [f32], cols: usize) {
    for row in w.chunks_exact_mut(cols) {
        wht64_rotate(row, 0);
        for block in row.chunks_exact_mut(64) {
            for (i, v) in block.iter_mut().enumerate() {
                if (W25_SIGN_MASK >> i) & 1 == 1 {
                    *v = -*v;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::Codebook;
    use crate::metrics::sqnr_db;
    use crate::synth::{expert_like, gaussian, ExpertLike};

    fn spec(l: u32, h: u32) -> TrellisSpec {
        TrellisSpec::new(l, h, SEQ, Codebook::Inst3).unwrap()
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

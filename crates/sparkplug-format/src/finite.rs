//! Weights are finite. A NaN or an infinity in a checkpoint is damage, and quantizing hides it: as an
//! INT4 code it is an ordinary number. So the converter refuses a source that holds one
//! ([`check_source`]), and neither the converter nor `verify` accepts one in a stored tensor ([`Scan`]).
use sparkplug_core::layouts::{ExpertGeom, ALIGN_TILE};
use sparkplug_core::numerics::{bf16_to_f32, e4m3_to_f32, e8m0_to_f32, f16_to_f32};
use sparkplug_core::weights::TensorFormat;

use crate::FormatError;

/// An element type that can encode a value that is not finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Elem {
    Bf16,
    F16,
    F32,
    E4m3,
    E8m0,
}

impl Elem {
    /// The element type of a SafeTensors dtype; `None` for the integers.
    fn of_dtype(dtype: &str) -> Option<Elem> {
        match dtype {
            "BF16" => Some(Elem::Bf16),
            "F16" => Some(Elem::F16),
            "F32" => Some(Elem::F32),
            "F8_E8M0" => Some(Elem::E8m0),
            _ => None,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Elem::Bf16 | Elem::F16 => 2,
            Elem::F32 => 4,
            Elem::E4m3 | Elem::E8m0 => 1,
        }
    }

    /// The value of one element.
    fn value(self, b: &[u8]) -> f32 {
        match self {
            Elem::Bf16 => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            Elem::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            Elem::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Elem::E4m3 => e4m3_to_f32(b[0]),
            Elem::E8m0 => e8m0_to_f32(b[0]),
        }
    }

    /// How many elements of `b` are not finite. Tests bits, not values: it runs over whole tensors.
    fn count(self, b: &[u8]) -> u64 {
        // A byte counts up to 128 elements, and a register has room for sixteen bytes and not for as many `u64`.
        fn n<const N: usize>(b: &[u8], bad: impl Fn([u8; N]) -> bool) -> u64 {
            let few = |b: &[u8]| b.chunks_exact(N).map(|c| bad(c.try_into().unwrap()) as u8).sum::<u8>();
            b.chunks(128 * N).map(|b| few(b) as u64).sum()
        }
        match self {
            Elem::Bf16 => n(b, |c| u16::from_le_bytes(c) & 0x7F80 == 0x7F80),
            Elem::F16 => n(b, |c| u16::from_le_bytes(c) & 0x7C00 == 0x7C00),
            Elem::F32 => n(b, |c| u32::from_le_bytes(c) & 0x7F80_0000 == 0x7F80_0000),
            Elem::E4m3 => n(b, |[c]: [u8; 1]| c & 0x7F == 0x7F),
            Elem::E8m0 => n(b, |[c]: [u8; 1]| c == 0xFF),
        }
    }

    /// Index and value of the first element of `b` that is not finite.
    fn first(self, b: &[u8]) -> Option<(u64, f32)> {
        b.chunks_exact(self.bytes()).map(|c| self.value(c)).enumerate().find(|(_, v)| !v.is_finite()).map(|(i, v)| (i as u64, v))
    }
}

/// The first value of little-endian floats — BF16 if `width` is 2, F32 if 4 — that is NaN or infinite, and its index.
pub(crate) fn first_of(bytes: &[u8], width: usize) -> Option<(usize, f32)> {
    let elem = if width == 2 { Elem::Bf16 } else { Elem::F32 };
    if elem.count(bytes) == 0 {
        return None;
    }
    elem.first(bytes).map(|(i, v)| (i as usize, v))
}

/// Refuses source values that are not finite. `bytes` are rows `[r0, …)` of the checkpoint tensor
/// `name`; an integer dtype has nothing to check.
pub fn check_source(name: &str, dtype: &str, shape: &[u64], r0: u64, bytes: &[u8]) -> Result<(), FormatError> {
    let Some(elem) = Elem::of_dtype(dtype) else { return Ok(()) };
    let bad = elem.count(bytes);
    if bad == 0 {
        return Ok(());
    }
    let (i, value) = elem.first(bytes).expect("counted above");
    // Row-major position, from the last dimension to the first.
    let mut left = i + r0 * shape.iter().skip(1).product::<u64>();
    let mut at: Vec<u64> = shape.iter().rev().map(|&n| (left % n, left /= n).0).collect();
    at.reverse();
    Err(FormatError::Inventory(format!("{name}: non-finite values: {bad} of {}, the first {value} at {at:?}", bytes.len() / elem.bytes())))
}

/// Looks for values that are not finite in a stored tensor, whose bytes may arrive in pieces.
#[derive(Debug, Clone)]
pub struct Scan {
    /// Floating-point planes `[from, to)` of every record of `stride` bytes.
    planes: Vec<(u64, u64, Elem)>,
    stride: u64,
    pos: u64,
    bad: u64,
    first: Option<(u64, f32)>,
}

impl Scan {
    /// For a tensor of `bytes` bytes in `format`, with the tile or record size and the plane offsets
    /// of its descriptor. A format this build does not know has no planes to look at.
    pub fn new(format: Option<TensorFormat>, bytes: u64, stride: u64, so: &[u64; 4]) -> Scan {
        let so = so.map(|o| o.min(stride));
        let (stride, planes) = match format {
            Some(TensorFormat::RawBf16) => (bytes, vec![(0, bytes, Elem::Bf16)]),
            Some(TensorFormat::RawF32) => (bytes, vec![(0, bytes, Elem::F32)]),
            // One scale for the whole table, in the descriptor: the reader looks at that one.
            Some(TensorFormat::RawE4M3) => (bytes, vec![(0, bytes, Elem::E4m3)]),
            Some(TensorFormat::Q2G64Params) => (bytes, vec![(0, bytes, Elem::F16)]),
            Some(TensorFormat::Int4G32T16) => (stride, vec![(so[1], so[2], Elem::Bf16)]),
            Some(TensorFormat::Mxfp8T16) => (stride, vec![(0, so[1], Elem::E4m3), (so[1], stride, Elem::E8m0)]),
            // The scales and the offsets of a tile, side by side; at the end of a table's row, its factor.
            Some(TensorFormat::PackedInt4G256) => {
                let end = so[2].saturating_add(so[2].saturating_sub(so[1])).min(stride);
                let factor = if so[3] == 0 { (0, 0, Elem::F32) } else { (so[3], so[3].saturating_add(4).min(stride), Elem::F32) };
                (stride, vec![(so[1], end, Elem::F16), factor])
            }
            Some(TensorFormat::W25Q2) => (stride, vec![(so[1], so[2], Elem::F16), (so[3], stride, Elem::F16)]),
            Some(TensorFormat::Mxfp4) => (stride, vec![(so[1], so[2], Elem::E8m0), (so[3], stride, Elem::E8m0)]),
            // The MXFP4 record, then planes derived from its scales (ADR-013 §4). Both scale planes have one size.
            Some(TensorFormat::Mxfp4S2) => {
                let s2_end = so[3].saturating_add(so[2].saturating_sub(so[1])).min(stride);
                (stride, vec![(so[1], so[2], Elem::E8m0), (so[3], s2_end, Elem::E8m0)])
            }
            // Codes and the scales of their blocks, twice. What pads a plane to its tile and the record to
            // its page is zero, which every element type takes for a number.
            Some(TensorFormat::Fp8B128) => {
                let planes = [(0, so[1], Elem::E4m3), (so[1], so[2], Elem::F32), (so[2], so[3], Elem::E4m3), (so[3], stride, Elem::F32)];
                (stride, planes.to_vec())
            }
            // Every code is a number. The scales of its groups are E4M3, twice, and the record ends with six
            // FP32. The first plane has as many bytes as a matrix has elements.
            Some(TensorFormat::Nvfp4) => {
                let s2_end = so[3].saturating_add(so[1] / ExpertGeom::NVFP4_GROUP as u64).min(stride);
                let scalars = s2_end.checked_next_multiple_of(ALIGN_TILE).unwrap_or(stride).min(stride);
                let end = scalars.saturating_add(ExpertGeom::NVFP4_SCALARS).min(stride);
                (stride, vec![(so[1], so[2], Elem::E4m3), (so[3], s2_end, Elem::E4m3), (scalars, end, Elem::F32)])
            }
            Some(TensorFormat::RawU32 | TensorFormat::Q2G64Codes) | None => (bytes, vec![]),
        };
        Scan { planes, stride: stride.max(1), pos: 0, bad: 0, first: None }
    }

    /// The next bytes of the tensor: a multiple of 4, except for the last piece.
    pub fn feed(&mut self, bytes: &[u8]) {
        let (from, to) = (self.pos, self.pos + bytes.len() as u64);
        self.pos = to;
        for &(lo, hi, elem) in &self.planes {
            for record in (from / self.stride * self.stride..to).step_by(self.stride as usize) {
                let (a, b) = ((record + lo).max(from), (record + hi).min(to));
                if a >= b {
                    continue;
                }
                let plane = &bytes[(a - from) as usize..(b - from) as usize];
                let bad = elem.count(plane);
                if bad > 0 {
                    self.bad += bad;
                    let first = elem.first(plane).map(|(i, v)| (a + i * elem.bytes() as u64, v));
                    if self.first.is_none_or(|f| first.is_some_and(|n| n.0 < f.0)) {
                        self.first = first;
                    }
                }
            }
        }
    }

    /// `None` if everything fed so far is finite; otherwise what is not, for an error message.
    pub fn found(&self) -> Option<String> {
        self.first.map(|(at, v)| format!("non-finite values: {}, the first {v} at byte {at}", self.bad))
    }
}

/// The larger of two absolute errors. Unlike `f32::max`, a NaN stays: an error that cannot be
/// computed is not an error of zero.
pub fn worse(a: f32, b: f32) -> f32 {
    if a.is_nan() || b <= a {
        a
    } else {
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::{fp8, int4, mxfp8, nvfp4};
    use sparkplug_core::layouts::{int4_stride, mxfp8_stride, packed_int4, ExpertGeom};
    use sparkplug_core::numerics::f32_to_bf16_bytes;

    #[test]
    fn counting_bits_agrees_with_the_values() {
        for elem in [Elem::Bf16, Elem::F16] {
            for bits in 0..=u16::MAX {
                let b = bits.to_le_bytes();
                assert_eq!(elem.count(&b) == 1, !elem.value(&b).is_finite(), "{elem:?} {bits:#06x}");
            }
        }
        for elem in [Elem::E4m3, Elem::E8m0] {
            for bits in 0..=u8::MAX {
                assert_eq!(elem.count(&[bits]) == 1, !elem.value(&[bits]).is_finite(), "{elem:?} {bits:#04x}");
            }
        }
        for v in [0.0, -0.0, 1.5, f32::MAX, f32::MIN_POSITIVE, 1e-42, f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(Elem::F32.count(&v.to_le_bytes()) == 1, !v.is_finite(), "{v}");
        }
    }

    /// Elements are counted in blocks, whose size no length has to meet and no count may pass.
    #[test]
    fn every_element_of_a_tensor_may_be_bad() {
        let bad = [(Elem::Bf16, &[0xC0, 0x7F][..]), (Elem::F16, &[0x00, 0x7C]), (Elem::F32, &[0, 0, 0x80, 0xFF]), (Elem::E4m3, &[0x7F]), (Elem::E8m0, &[0xFF])];
        for (elem, bytes) in bad {
            for n in [0, 1, 127, 128, 129, 255, 256, 257, 1000] {
                let mut b = bytes.repeat(n);
                assert_eq!(elem.count(&b), n as u64, "{elem:?}");
                // One good element among them, in each block.
                for i in (0..n).step_by(100) {
                    b[i * bytes.len()..][..bytes.len()].fill(0);
                }
                assert_eq!(elem.count(&b), (n - n.div_ceil(100)) as u64, "{elem:?}");
            }
        }
    }

    #[test]
    fn a_source_is_refused_with_the_position_of_its_first_bad_value() {
        let mut v = vec![1f32; 24];
        check_source("w", "BF16", &[2, 3, 4], 0, &f32_to_bf16_bytes(&v)).unwrap();
        v[17] = f32::NEG_INFINITY;
        v[18] = f32::NAN;
        let e = check_source("w", "BF16", &[2, 3, 4], 0, &f32_to_bf16_bytes(&v)).unwrap_err();
        assert_eq!(e, FormatError::Inventory("w: non-finite values: 2 of 24, the first -inf at [1, 1, 1]".into()));
        // The same row read on its own.
        let e = check_source("w", "BF16", &[2, 3, 4], 1, &f32_to_bf16_bytes(&v[12..])).unwrap_err();
        assert_eq!(e, FormatError::Inventory("w: non-finite values: 2 of 12, the first -inf at [1, 1, 1]".into()));
        // Packed integers are not floats, whatever their bits.
        check_source("codes", "U8", &[4], 0, &[0xFF; 4]).unwrap();
        assert!(check_source("scales", "F8_E8M0", &[4], 0, &[0, 0xFE, 0x7F, 0xFF]).unwrap_err().to_string().contains("NaN at [3]"));
    }

    /// `bad` bytes at `at` of a zero tensor of three records, whole and in pieces.
    fn scan(format: TensorFormat, stride: u64, so: [u64; 4], at: u64, bad: &[u8]) -> Option<String> {
        let mut b = vec![0u8; 3 * stride as usize];
        b[at as usize..at as usize + bad.len()].copy_from_slice(bad);
        let run = |piece: usize| {
            let mut s = Scan::new(Some(format), b.len() as u64, stride, &so);
            b.chunks(piece).for_each(|c| s.feed(c));
            s.found()
        };
        let whole = run(b.len());
        for piece in [4, 12, 100, 4096] {
            assert_eq!(run(piece), whole, "{format:?} in pieces of {piece}");
        }
        whole
    }

    #[test]
    fn a_scan_looks_at_the_floating_point_planes_and_only_there() {
        let nan16 = [0xFFu8, 0xFF]; // NaN in BF16 and FP16; in E4M3 and E8M0, two of them
        let message = |n: u32, at: u64| Some(format!("non-finite values: {n}, the first NaN at byte {at}"));
        let k = 64;
        let (s, so) = (int4_stride(k), int4::sub_offsets(k));
        assert_eq!(scan(TensorFormat::Int4G32T16, s, so, s + so[1] + 6, &nan16), message(1, s + so[1] + 6), "a scale of the second tile");
        for at in [s + so[1] - 2, s + so[2]] {
            assert_eq!(scan(TensorFormat::Int4G32T16, s, so, at, &nan16), None, "codes and zero points are integers");
        }
        let (s, so) = (mxfp8_stride(k), mxfp8::sub_offsets(k));
        for at in [2 * s, s + so[1] - 1, s + so[1] + 31] {
            assert_eq!(scan(TensorFormat::Mxfp8T16, s, so, at, &nan16[..1]), message(1, at), "codes and scales can be NaN");
        }
        let g = ExpertGeom { n_mid: 128, k_lat: 64 };
        for (format, (so, s), n) in [(TensorFormat::W25Q2, g.w25_sub_offsets(), 1), (TensorFormat::Mxfp4, g.mxfp4_sub_offsets(), 2)] {
            for at in [so[1], s + so[2] - 2, s + so[3], 3 * s - 2] {
                assert_eq!(scan(format, s, so, at, &nan16), message(n, at), "{format:?} scales");
            }
            for at in [0, so[1] - 2, so[2], s + so[3] - 2] {
                assert_eq!(scan(format, s, so, at, &nan16), None, "{format:?} codes");
            }
        }
        // The codes of a release: the scales and the offsets of a tile, 32 bytes a run each.
        let k = 512;
        let (s, so) = (packed_int4::tile_stride(k), packed_int4::tile_sub_offsets(k));
        for at in [so[1], s + so[2] - 2, s + so[2], s + so[2] + 62] {
            assert_eq!(scan(TensorFormat::PackedInt4G256, s, so, at, &nan16), message(1, at), "a scale or an offset");
        }
        for at in [0, so[1] - 2, so[2] + 64] {
            assert_eq!(scan(TensorFormat::PackedInt4G256, s, so, at, &nan16), None, "codes, and the end of a tile");
        }
        // And of a row of a table, which ends with a factor in FP32.
        let (s, so) = (packed_int4::row_stride(k), packed_int4::row_sub_offsets(k));
        for at in [so[1], s + so[2] + 2] {
            assert_eq!(scan(TensorFormat::PackedInt4G256, s, so, at, &nan16), message(1, at), "a scale or an offset of a row");
        }
        assert_eq!(scan(TensorFormat::PackedInt4G256, s, so, s + so[3], &f32::NAN.to_le_bytes()), message(1, s + so[3]), "a factor");
        assert_eq!(scan(TensorFormat::PackedInt4G256, s, so, s + so[3] + 4, &nan16), None, "what comes after it");
        // The same planes in a longer record: the rest of it is derived from the scales, in integers.
        let (so, s) = (g.mxfp4_sub_offsets().0, 12_288);
        for at in [so[1], s + so[2] - 2, s + so[3], 2 * s + so[3] + 254] {
            assert_eq!(scan(TensorFormat::Mxfp4S2, s, so, at, &nan16), message(2, at), "MXFP4-S2 scales");
        }
        for at in [0, so[1] - 2, so[2], s + so[3] - 2, s + so[3] + 256, 3 * s - 2] {
            assert_eq!(scan(TensorFormat::Mxfp4S2, s, so, at, &nan16), None, "MXFP4-S2 codes and what is derived from the scales");
        }
        // 140 × 160 fills neither its blocks nor its tiles: planes of 44,800 + 32 + 22,400 + 16 bytes.
        let g = ExpertGeom { n_mid: 140, k_lat: 160 };
        let (s, so) = (fp8::stride(g), g.fp8_sub_offsets().0);
        for at in [0, s + 2 * 140 * 160 - 1, so[2], 2 * s + so[2] + 140 * 160 - 1] {
            assert_eq!(scan(TensorFormat::Fp8B128, s, so, at, &nan16[..1]), message(1, at), "an FP8 code");
        }
        for at in [so[1], s + so[1] + 28, so[3], 2 * s + so[3] + 12] {
            for v in [f32::NAN, f32::NEG_INFINITY] {
                let want = format!("non-finite values: 1, the first {v} at byte {at}");
                assert_eq!(scan(TensorFormat::Fp8B128, s, so, at, &v.to_le_bytes()), Some(want), "an FP8 scale");
            }
            // One byte of a scale: it is read as a number of four.
            assert_eq!(scan(TensorFormat::Fp8B128, s, so, at, &nan16[..1]), None);
        }
        // 48 × 80: planes of 3,840 + 480 + 1,920 + 240 bytes, of which only the first fills its last line.
        let g = ExpertGeom { n_mid: 48, k_lat: 80 };
        let (s, (so, size)) = (nvfp4::stride(g), g.nvfp4_sub_offsets());
        assert_eq!((so, size), ([0, 3_840, 4_352, 6_272], 6_528 + 24));
        for at in [so[1], s + so[1] + 479, so[3], 2 * s + so[3] + 239] {
            assert_eq!(scan(TensorFormat::Nvfp4, s, so, at, &nan16[..1]), message(1, at), "a scale of 16 columns");
        }
        for at in (0..6).map(|i| s + 6_528 + 4 * i) {
            let want = format!("non-finite values: 1, the first inf at byte {at}");
            assert_eq!(scan(TensorFormat::Nvfp4, s, so, at, &f32::INFINITY.to_le_bytes()), Some(want), "a scale of a matrix");
        }
        for at in [0, so[1] - 2, so[2], s + so[2] + 1_918] {
            assert_eq!(scan(TensorFormat::Nvfp4, s, so, at, &nan16), None, "no code of four bits is a NaN");
        }
        assert_eq!(scan(TensorFormat::RawE4M3, 16, [0; 4], 33, &nan16[..1]), message(1, 33));
        assert_eq!(scan(TensorFormat::RawE4M3, 16, [0; 4], 33, &[0x7E, 0xFE, 0x80]), None, "the largest codes, and minus zero");
        for format in [TensorFormat::RawBf16, TensorFormat::Q2G64Params] {
            assert_eq!(scan(format, 8, [0; 4], 22, &nan16), message(1, 22), "{format:?}");
        }
        let inf = scan(TensorFormat::RawF32, 8, [0; 4], 20, &f32::INFINITY.to_le_bytes());
        assert_eq!(inf.as_deref(), Some("non-finite values: 1, the first inf at byte 20"));
        for format in [TensorFormat::RawU32, TensorFormat::Q2G64Codes] {
            assert_eq!(scan(format, 8, [0; 4], 4, &[0xFF; 4]), None, "{format:?} stores integers");
        }
        // The first of several is the one nearest the start, whichever plane it is in.
        let (s, so) = (mxfp8_stride(k), mxfp8::sub_offsets(k));
        let mut b = vec![0u8; 2 * s as usize];
        for at in [so[1] + 3, s + 5] {
            b[at as usize] = 0xFF;
        }
        let mut x = Scan::new(Some(TensorFormat::Mxfp8T16), 2 * s, s, &so);
        x.feed(&b);
        assert_eq!(x.found(), message(2, so[1] + 3));
    }

    /// Descriptors reach a scan before they are trusted: no offset or stride makes it panic.
    #[test]
    fn nonsense_descriptors_do_not_panic() {
        for (stride, so) in [(0, [0; 4]), (7, [3, 5, 4, 1]), (64, [u64::MAX; 4]), (u64::MAX, [1, 2, 3, u64::MAX])] {
            use TensorFormat::*;
            for format in [Int4G32T16, Mxfp8T16, PackedInt4G256, W25Q2, Mxfp4, Mxfp4S2, Fp8B128, Nvfp4, RawBf16, RawE4M3] {
                let mut s = Scan::new(Some(format), 100, stride, &so);
                s.feed(&[0xFF; 50]);
                s.feed(&[0xFF; 50]);
                let _ = s.found();
            }
        }
    }

    #[test]
    fn the_worse_error_keeps_a_nan() {
        assert_eq!((worse(1.0, 2.0), worse(2.0, 1.0), worse(0.0, f32::INFINITY)), (2.0, 2.0, f32::INFINITY));
        assert!(worse(1.0, f32::NAN).is_nan() && worse(f32::NAN, 1.0).is_nan() && worse(f32::NAN, f32::INFINITY).is_nan());
    }
}

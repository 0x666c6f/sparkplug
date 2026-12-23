//! The `MXFP4_S2` expert record (format 22, ADR-013 §4): the `MXFP4` record unchanged, then the
//! S2 region, then zero padding to a whole 4 KiB page.
//!
//! | Plane | Offset (real geometry) | Size | Content |
//! |---|---:|---:|---|
//! | W1 codes | `sub_offsets[0]` = 0 | 1,572,864 | as `MXFP4` |
//! | S1 | `sub_offsets[1]` = 1,572,864 | 98,304 | as `MXFP4`; read only by fallback rows |
//! | W2 codes | `sub_offsets[2]` = 1,671,168 | 1,572,864 | as `MXFP4` |
//! | S2 | `sub_offsets[3]` = 3,244,032 | 98,304 | as `MXFP4`; read only by fallback rows |
//! | S1 words | `aux` = 3,342,336 | 32,768 | `u64 [n_mid]`, LE ([`crate::scales::pack_w1_row`]) |
//! | S2 bases | `aux` + 32,768 = 3,375,104 | 768 | `u8 [k_lat]` |
//! | S2 deltas | `aux` + 33,536 = 3,375,872 | 24,576 | `u8 [k_lat, 32]` |
//! | padding | 3,400,448 | 3,328 | zero |
//!
//! Record 3,403,776 B = 831 pages, so expert `e` still starts on a page and one latent MoE is
//! 512 × 3,403,776 B = exactly 831 × 2 MiB. Keeping the `MXFP4` planes whole makes the record a
//! superset: `sub_offsets` are the `MXFP4` ones, the `LOSSLESS_FROM_SOURCE` flag keeps its meaning
//! (the checkpoint bytes are there), and the first 3,342,336 bytes of each record are one that any
//! `MXFP4` kernel reads. `K08`'s kernels for S2 (`kernels/k08_s2.cu`) read 3,203,840 B per expert
//! instead (−4.14 %). The reference backend decodes these records too, with a decoder of its own
//! (`ExpertGeom::mxfp4_s2_exponents`), to which the tests hold [`decode_exponents`].
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{e2m1_to_f32, e8m0_to_f32};
use sparkplug_core::weights::{TensorDesc, TensorFormat};
use sparkplug_format::checksum::crc32c;
use sparkplug_format::FormatError;

use crate::error::{RecordFault, S2Error};
use crate::scales::{pack_w1_row, pack_w2_row, w1_exponent, w1_is_fallback, W1_MAX_BLOCKS, W2_BLOCKS, W2_FALLBACK, W2_LANES};
use crate::tensor::S2Tensor;

/// The `.splug` format code of an MXFP4-S2 expert tensor.
pub const FORMAT_ID: u16 = TensorFormat::Mxfp4S2 as u16;

/// Byte layout of one record for a geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub geom: ExpertGeom,
    /// The `MXFP4` planes: W1 codes, S1, W2 codes, S2.
    pub sub_offsets: [u64; 4],
    /// The `MXFP4` record size, which is also where the S2 region starts (`aux`).
    pub mxfp4_bytes: u64,
    pub s1_words: u64,
    pub s2_bases: u64,
    pub s2_deltas: u64,
    /// End of the S2 region.
    pub s2_end: u64,
    /// Record size: `s2_end` rounded up to a page (`stride_bytes`).
    pub record_bytes: u64,
}

impl Layout {
    /// For a geometry that the caller knows to be good. For the shape in a file there is [`Layout::try_new`]: where a
    /// record has more bytes than 64 bits can count, this panics or returns numbers that mean nothing, depending on the
    /// build.
    pub fn new(geom: ExpertGeom) -> Layout {
        let (sub_offsets, mxfp4_bytes) = geom.mxfp4_sub_offsets();
        let at = geom.mxfp4_s2_offsets();
        Layout { geom, sub_offsets, mxfp4_bytes, s1_words: at.words, s2_bases: at.bases, s2_deltas: at.deltas, s2_end: at.end, record_bytes: at.record }
    }

    /// The layout of any geometry that has one: whole blocks of 32 columns, and a record whose size fits 64 bits.
    pub fn try_new(geom: ExpertGeom) -> Result<Layout, S2Error> {
        let ExpertGeom { n_mid, k_lat } = geom;
        if n_mid == 0 || k_lat == 0 || n_mid % 32 != 0 || k_lat % 32 != 0 {
            return Err(S2Error::Geometry { n_mid, k_lat });
        }
        // The record is the largest number of a layout. A descriptor has 32 bits for a dimension, and with two of those
        // no term here leaves 128.
        let record = |n: u128, k: u128| (n * k + n * k / 16 + 8 * n + 33 * k).next_multiple_of(4096);
        if n_mid.max(k_lat) > u32::MAX as usize || record(n_mid as u128, k_lat as u128) > u64::MAX as u128 {
            return Err(S2Error::TooLarge { experts: 1, n_mid, k_lat });
        }
        Ok(Layout::new(geom))
    }

    /// Bytes per expert a kernel that decodes through the S2 region streams when no row falls
    /// back: both code planes and the S2 region; neither original exponent plane.
    pub fn streamed_bytes(&self) -> u64 {
        let codes = (self.sub_offsets[1] - self.sub_offsets[0]) + (self.sub_offsets[3] - self.sub_offsets[2]);
        codes + (self.s2_end - self.s1_words)
    }

    /// Exponent bytes per expert of the two forms: `(MXFP4 S1 + S2, S2 region)`.
    pub fn scale_bytes(&self) -> (u64, u64) {
        let orig = (self.sub_offsets[2] - self.sub_offsets[1]) + (self.mxfp4_bytes - self.sub_offsets[3]);
        (orig, self.s2_end - self.s1_words)
    }
}

/// What packing found in one record or tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PackStats {
    pub w1_rows: u64,
    pub w1_fallback: u64,
    pub w2_rows: u64,
    pub w2_fallback: u64,
}

impl PackStats {
    pub fn add(&mut self, o: PackStats) {
        self.w1_rows += o.w1_rows;
        self.w1_fallback += o.w1_fallback;
        self.w2_rows += o.w2_rows;
        self.w2_fallback += o.w2_fallback;
    }
    /// Share of rows (W1 and W2) that decode from the S2 region alone.
    pub fn packed_fraction(&self) -> f64 {
        let rows = self.w1_rows + self.w2_rows;
        if rows == 0 {
            return 0.0;
        }
        1.0 - (self.w1_fallback + self.w2_fallback) as f64 / rows as f64
    }
    /// Exponent bytes a kernel reads per expert on average: the S2 region plus, for each fallback
    /// row, its original exponents. `experts` is the number of records these stats cover.
    pub fn streamed_scale_bytes_per_expert(&self, lay: &Layout, experts: u64) -> f64 {
        let (w1_blocks, w2_blocks) = ((lay.geom.k_lat / 32) as u64, (lay.geom.n_mid / 32) as u64);
        let extra = self.w1_fallback * w1_blocks + self.w2_fallback * w2_blocks;
        (lay.s2_end - lay.s1_words) as f64 + extra as f64 / experts.max(1) as f64
    }
}

fn planes<'a>(rec: &'a [u8], lay: &Layout) -> (&'a [u8], &'a [u8], &'a [u8], &'a [u8]) {
    let so = lay.sub_offsets.map(|v| v as usize);
    (&rec[so[0]..so[1]], &rec[so[1]..so[2]], &rec[so[2]..so[3]], &rec[so[3]..lay.mxfp4_bytes as usize])
}

/// Whether records can be cut by `lay`: its fields are public, and [`Layout::new`] takes any geometry.
fn check_layout(lay: &Layout) -> Result<(), FormatError> {
    match Layout::try_new(lay.geom) {
        Ok(want) if want == *lay => Ok(()),
        Ok(_) => Err(FormatError::Invalid(format!("not the MXFP4_S2 layout of [{}, {}]", lay.geom.n_mid, lay.geom.k_lat))),
        Err(e) => Err(FormatError::Invalid(e.to_string())),
    }
}

/// [`check_layout`], and that `mxfp4_record` has the size of one.
fn check_mxfp4(lay: &Layout, mxfp4_record: &[u8]) -> Result<(), FormatError> {
    check_layout(lay)?;
    if mxfp4_record.len() as u64 != lay.mxfp4_bytes {
        return Err(FormatError::Invalid(format!("MXFP4 record of {} bytes, expected {}", mxfp4_record.len(), lay.mxfp4_bytes)));
    }
    Ok(())
}

/// Writes the S2 region of a record that [`check_mxfp4`] has seen to `region`, all of its bytes.
fn pack(lay: &Layout, mxfp4_record: &[u8], region: &mut [u8]) -> PackStats {
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    let (_, s1, _, s2) = planes(mxfp4_record, lay);
    let (words, rest) = region.split_at_mut((lay.s2_bases - lay.s1_words) as usize);
    let (bases, deltas) = rest.split_at_mut((lay.s2_deltas - lay.s2_bases) as usize);
    let mut st = PackStats { w1_rows: n as u64, w2_rows: k as u64, ..Default::default() };
    for (exponents, word) in s1.chunks_exact(k / 32).zip(words.chunks_exact_mut(8)) {
        let w = pack_w1_row(exponents);
        st.w1_fallback += w1_is_fallback(w) as u64;
        word.copy_from_slice(&w.to_le_bytes());
    }
    for (exponents, (base, stored)) in s2.chunks_exact(n / 32).zip(bases.iter_mut().zip(deltas.chunks_exact_mut(W2_LANES))) {
        let (b, d) = pack_w2_row(exponents);
        st.w2_fallback += (b == W2_FALLBACK) as u64;
        *base = b;
        stored.copy_from_slice(&d);
    }
    st
}

/// The S2 region of one `MXFP4` record (`s2_end − mxfp4_bytes` bytes) and its statistics.
pub fn s2_region(lay: &Layout, mxfp4_record: &[u8]) -> Result<(Vec<u8>, PackStats), FormatError> {
    check_mxfp4(lay, mxfp4_record)?;
    let mut region = vec![0; (lay.s2_end - lay.s1_words) as usize];
    let st = pack(lay, mxfp4_record, &mut region);
    Ok((region, st))
}

/// Appends one `MXFP4_S2` record made from one `MXFP4` record to `out`: that record, its S2 region, zero padding. An
/// error leaves `out` as it was.
pub fn encode_record(lay: &Layout, mxfp4_record: &[u8], out: &mut Vec<u8>) -> Result<PackStats, FormatError> {
    check_mxfp4(lay, mxfp4_record)?;
    let start = out.len();
    out.reserve(lay.record_bytes as usize);
    out.extend_from_slice(mxfp4_record);
    out.resize(start + lay.record_bytes as usize, 0);
    Ok(pack(lay, mxfp4_record, &mut out[start..][lay.s1_words as usize..lay.s2_end as usize]))
}

/// Checks that a record's S2 region and padding are exactly what its `MXFP4` planes pack to: the
/// condition under which decoding through the region is decoding the checkpoint.
///
/// The error says which row is wrong. [`S2Tensor`] says which expert as well.
pub fn verify_record(lay: &Layout, rec: &[u8]) -> Result<PackStats, FormatError> {
    check_layout(lay)?;
    if rec.len() as u64 != lay.record_bytes {
        return Err(FormatError::Invalid(format!("MXFP4_S2 record of {} bytes, expected {}", rec.len(), lay.record_bytes)));
    }
    Ok(check_record(lay, rec)?)
}

/// [`verify_record`] for a layout that [`Layout::try_new`] has made and a record of its size.
pub(crate) fn check_record(lay: &Layout, rec: &[u8]) -> Result<PackStats, RecordFault> {
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    let (_, s1, _, s2) = planes(rec, lay);
    let (b1, b2) = (k / 32, n / 32);
    let [words, bases, deltas, end] = [lay.s1_words, lay.s2_bases, lay.s2_deltas, lay.s2_end].map(|v| v as usize);
    let mut st = PackStats { w1_rows: n as u64, w2_rows: k as u64, ..Default::default() };
    for (row, (exponents, word)) in s1.chunks_exact(b1).zip(rec[words..bases].chunks_exact(8)).enumerate() {
        let (got, want) = (u64::from_le_bytes(word.try_into().unwrap()), pack_w1_row(exponents));
        if got != want {
            return Err(RecordFault::W1Word { row, got, want });
        }
        st.w1_fallback += w1_is_fallback(want) as u64;
    }
    let packed = rec[bases..deltas].iter().zip(rec[deltas..end].chunks_exact(W2_LANES));
    for (row, (exponents, (&base, stored))) in s2.chunks_exact(b2).zip(packed).enumerate() {
        let (want, d) = pack_w2_row(exponents);
        if base != want {
            return Err(RecordFault::W2Base { row, got: base, want });
        }
        if stored != d {
            let lane = (0..W2_LANES).find(|&l| stored[l] != d[l]).expect("a byte differs");
            return Err(RecordFault::W2Deltas { row, lane, got: stored[lane], want: d[lane] });
        }
        st.w2_fallback += (want == W2_FALLBACK) as u64;
    }
    // All of it at once, which the compiler vectorizes. The search for the first byte that is not zero it does not.
    if rec[end..].iter().fold(0, |any, &b| any | b) != 0 {
        let at = (end..rec.len()).find(|&at| rec[at] != 0).expect("a byte is not zero");
        return Err(RecordFault::Padding { at, got: rec[at] });
    }
    Ok(st)
}

/// The exponent planes `(S1, S2)` as a kernel decoding through the S2 region sees them: from the
/// words, bases and deltas, reading an original row only for a fallback row.
///
/// Does not check the record. One that [`verify_record`] refuses has exponents here too, the same in every build but not
/// always those that a kernel reads: a sum above 255 wraps, and in a geometry without a packed form no row counts as
/// packed.
///
/// # Panics
/// If `lay` is not the layout of its geometry, or `rec` ends before its S2 region does.
pub fn decode_exponents(lay: &Layout, rec: &[u8]) -> (Vec<u8>, Vec<u8>) {
    if let Err(e) = check_layout(lay) {
        panic!("{e}");
    }
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    assert!(rec.len() as u64 >= lay.s2_end, "{} bytes are no MXFP4_S2 record of [{n}, {k}], which has {}", rec.len(), lay.record_bytes);
    let (_, s1, _, s2) = planes(rec, lay);
    let (b1, b2) = (k / 32, n / 32);
    let [words, bases, deltas, end] = [lay.s1_words, lay.s2_bases, lay.s2_deltas, lay.s2_end].map(|v| v as usize);
    // A packed row never touches its original exponents: what decodes it is not given them.
    let mut e1 = Vec::with_capacity(n * b1);
    for (original, word) in s1.chunks_exact(b1).zip(rec[words..bases].chunks_exact(8)) {
        let word = u64::from_le_bytes(word.try_into().unwrap());
        if b1 > W1_MAX_BLOCKS || w1_is_fallback(word) {
            e1.extend_from_slice(original);
        } else {
            let row: [u8; W1_MAX_BLOCKS] = std::array::from_fn(|b| w1_exponent(word, &[], b));
            e1.extend_from_slice(&row[..b1]);
        }
    }
    let mut e2 = Vec::with_capacity(k * b2);
    for (original, (&base, d)) in s2.chunks_exact(b2).zip(rec[bases..deltas].iter().zip(rec[deltas..end].chunks_exact(W2_LANES))) {
        if b2 != W2_BLOCKS || base == W2_FALLBACK {
            e2.extend_from_slice(original);
        } else {
            // `w2_exponent` of the blocks in their order: every lane's first, then every lane's second.
            (0..4).for_each(|iter| e2.extend(d.iter().map(|d| base.wrapping_add((d >> (2 * iter)) & 3))));
        }
    }
    (e1, e2)
}

/// A matrix from its codes and the exponents of its blocks: the products of `mxfp4_matrix_decode` of `sparkplug-core`, bit
/// for bit. That one works out the value and the scale of every weight; here a byte of codes is looked up once, and a
/// scale serves its 32 columns. Where the exponent is 255 both have a NaN, and which one, Rust leaves open.
fn matrix_decode(codes: &[u8], exponents: &[u8]) -> Vec<f32> {
    debug_assert_eq!(codes.len(), 16 * exponents.len());
    // Of each byte the values of its two codes, that of the even column first.
    let values: [[f32; 2]; 256] = std::array::from_fn(|byte| [byte & 15, byte >> 4].map(|code| e2m1_to_f32(code as u8)));
    let mut w = vec![0.0; 2 * codes.len()];
    for ((block, codes), &e) in w.chunks_exact_mut(32).zip(codes.chunks_exact(16)).zip(exponents) {
        let scale = e8m0_to_f32(e);
        for (pair, &byte) in block.chunks_exact_mut(2).zip(codes) {
            let [even, odd] = values[byte as usize];
            (pair[0], pair[1]) = (even * scale, odd * scale);
        }
    }
    w
}

/// `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])` in FP32, decoded through the S2 region.
///
/// Does not check the record: that is [`verify_record`], or [`S2Tensor::expert`], which does both.
///
/// # Panics
/// If `lay` is not the layout of its geometry, or `rec` ends before its S2 region does.
pub fn expert_decode(lay: &Layout, rec: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let (e1, e2) = decode_exponents(lay, rec);
    let (c1, _, c2, _) = planes(rec, lay);
    (matrix_decode(c1, &e1), matrix_decode(c2, &e2))
}

/// The layout of the records behind `d`, after comparing every field that says where something is with what `format` has
/// for the shape. `format` is `MXFP4_S2`, or the `MXFP4` it is made from. Neither has tiles: `tile_rows` is 0
/// (WEIGHT_FORMAT.md §3.3). With `rank` 3 the fourth entry of `shape` means nothing, and every writer leaves 0 there.
pub(crate) fn check_desc(d: &TensorDesc, format: TensorFormat) -> Result<Layout, S2Error> {
    let same = |field, got: u64, want: u64| if got == want { Ok(()) } else { Err(S2Error::Field { format, field, got, want }) };
    same("format", d.format as u64, format as u64)?;
    same("rank", d.rank as u64, 3)?;
    same("shape[3]", d.shape[3] as u64, 0)?;
    let (experts, n_mid, k_lat) = (d.shape[0] as u64, d.shape[1] as usize, d.shape[2] as usize);
    let lay = Layout::try_new(ExpertGeom { n_mid, k_lat })?;
    // The larger of the two formats: what this one can count, `MXFP4` can as well.
    if experts.checked_mul(lay.record_bytes).is_none() {
        return Err(S2Error::TooLarge { experts, n_mid, k_lat });
    }
    let (stride, aux) = if format == TensorFormat::Mxfp4S2 { (lay.record_bytes, lay.s1_words) } else { (lay.mxfp4_bytes, 0) };
    same("stride_bytes", d.stride_bytes, stride)?;
    same("bytes", d.bytes, experts * stride)?;
    for (i, field) in ["sub_offsets[0]", "sub_offsets[1]", "sub_offsets[2]", "sub_offsets[3]"].into_iter().enumerate() {
        same(field, d.sub_offsets[i], lay.sub_offsets[i])?;
    }
    same("aux", d.aux, aux)?;
    same("group", d.group as u64, 32)?;
    same("tile_rows", d.tile_rows as u64, 0)?;
    Ok(lay)
}

/// Checks an `MXFP4_S2` descriptor against the layout its shape implies; returns the layout.
pub fn validate_desc(d: &TensorDesc) -> Result<Layout, FormatError> {
    check_desc(d, TensorFormat::Mxfp4S2).map_err(|e| e.in_tensor(&d.name))
}

/// Holds `bytes` to the checksum that `d` has for them. Nothing can once there is a tensor of the other format, which has
/// one of its own: an `MXFP4` record shows no damage by itself, and one of `MXFP4_S2` only that to its exponents, which it
/// has twice. 0 is no checksum: a descriptor has it until its tensor is in a file.
fn check_crc(d: &TensorDesc, bytes: &[u8]) -> Result<(), FormatError> {
    if d.crc32c == 0 {
        return Ok(());
    }
    match crc32c(bytes) {
        got if got == d.crc32c => Ok(()),
        got => Err(FormatError::Checksum(format!("{}: the CRC32C of its bytes is {got:#010x}, its descriptor has {:#010x}", d.name, d.crc32c))),
    }
}

/// An `MXFP4` expert tensor (descriptor and bytes) as `MXFP4_S2`: same name, role, layer, shape,
/// flags; new format, stride, size and `aux`. Requantizes nothing.
///
/// Who places the tensor in a file fills in the rest, as `ImageBuilder` does: `crc32c` is 0, and `offset` and
/// `section_index` still say where the old one was.
///
/// Refuses a descriptor that is not the one `MXFP4` has for its shape, and bytes that do not have its checksum. The new one
/// describes the planes where `MXFP4` has them and gets a checksum of its own, so what was wrong about the old one could
/// not be seen any more.
pub fn transcode(d: &TensorDesc, bytes: &[u8]) -> Result<(TensorDesc, Vec<u8>, PackStats), FormatError> {
    let lay = check_desc(d, TensorFormat::Mxfp4).map_err(|e| e.in_tensor(&d.name))?;
    let experts = d.shape[0] as u64;
    if bytes.len() as u64 != d.bytes {
        return Err(FormatError::Invalid(format!("{}: MXFP4 tensor of {} bytes for {experts} records", d.name, bytes.len())));
    }
    check_crc(d, bytes)?;
    let mut out = Vec::with_capacity((experts * lay.record_bytes) as usize);
    let mut st = PackStats::default();
    for rec in bytes.chunks(lay.mxfp4_bytes as usize) {
        st.add(encode_record(&lay, rec, &mut out)?);
    }
    let mut nd = d.clone();
    nd.format = FORMAT_ID;
    nd.stride_bytes = lay.record_bytes;
    nd.bytes = out.len() as u64;
    nd.aux = lay.s1_words;
    nd.crc32c = 0;
    Ok((nd, out, st))
}

/// The inverse of [`transcode`]: the `MXFP4` tensor inside an `MXFP4_S2` one, after checking every
/// record's S2 region, and then the checksum. The descriptor lacks what that of [`transcode`] lacks.
pub fn to_mxfp4(d: &TensorDesc, bytes: &[u8]) -> Result<(TensorDesc, Vec<u8>, PackStats), FormatError> {
    let tensor = S2Tensor::open(d, bytes).map_err(|err| err.in_tensor(&d.name))?;
    let size = tensor.layout().mxfp4_bytes as usize;
    let mut out = Vec::with_capacity(tensor.experts() * size);
    let mut st = PackStats::default();
    for e in 0..tensor.experts() {
        let (rec, found) = tensor.record(e).map_err(|err| err.in_tensor(&d.name))?;
        st.add(found);
        out.extend_from_slice(&rec[..size]);
    }
    // Last, because a damaged record can say which row it is.
    check_crc(d, bytes)?;
    let mut nd = d.clone();
    nd.format = TensorFormat::Mxfp4 as u16;
    nd.stride_bytes = size as u64;
    nd.bytes = out.len() as u64;
    nd.aux = 0;
    nd.crc32c = 0;
    Ok((nd, out, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::mxfp4_matrix_decode;
    use sparkplug_core::weights::TensorRole;
    use sparkplug_format::fixture::Rng;
    use sparkplug_format::image::desc;

    const REAL: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };

    #[test]
    fn real_record_geometry_is_the_documented_one() {
        let l = Layout::new(REAL);
        assert_eq!(l.sub_offsets, [0, 1_572_864, 1_671_168, 3_244_032]);
        assert_eq!((l.mxfp4_bytes, l.s1_words, l.s2_bases, l.s2_deltas, l.s2_end), (3_342_336, 3_342_336, 3_375_104, 3_375_872, 3_400_448));
        assert_eq!(l.record_bytes, 3_403_776);
        assert_eq!(l.record_bytes / 4096, 831);
        assert_eq!(512 * l.record_bytes, 831 * 2 * 1024 * 1024, "one latent MoE is a whole number of 2 MiB sections");
        assert_eq!(l.streamed_bytes(), 3_203_840);
        assert_eq!(l.scale_bytes(), (196_608, 58_112));
        // W1 3.0× and W2 3.88× fewer exponent bytes (the reference's "3.0x–3.88x").
        assert_eq!(98_304 / 32_768, 3);
        assert!((98_304.0f64 / (768.0 + 24_576.0) - 3.879).abs() < 1e-3);
        // Plane offsets the kernel loads with 8-, 16- and 128-byte vectors are 128-aligned.
        assert!([l.s1_words, l.s2_bases, l.s2_deltas].iter().all(|o| o % 128 == 0));
    }

    /// All 256 bytes of codes at all 256 exponents, against the reference's decoder.
    #[test]
    fn a_matrix_decodes_to_the_bits_of_the_reference() {
        // Row `e` has the exponent `e` in its 16 blocks, and the bytes in their order.
        let codes: Vec<u8> = (0..256 * 256).map(|i| i as u8).collect();
        let exponents: Vec<u8> = (0..256 * 16).map(|i| (i / 16) as u8).collect();
        let (got, want) = (matrix_decode(&codes, &exponents), mxfp4_matrix_decode(&codes, &exponents, 256, 512));
        assert_eq!((got.len(), want.len()), (256 * 512, 256 * 512));
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            // Which NaN a product is, Rust leaves open; that it is one, it does not.
            assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "exponent {}, column {}: {got:e}, not {want:e}", i / 512, i % 512);
            assert_eq!(got.is_nan(), i / 512 == 255);
        }
    }

    #[test]
    fn geometry_must_be_whole_blocks() {
        assert!(s2_region(&Layout::new(ExpertGeom { n_mid: 48, k_lat: 32 }), &[]).is_err());
        for (n_mid, k_lat) in [(48, 32), (32, 48), (0, 32), (32, 0)] {
            assert_eq!(Layout::try_new(ExpertGeom { n_mid, k_lat }), Err(S2Error::Geometry { n_mid, k_lat }));
        }
        // A dimension that no descriptor can say.
        let (n_mid, k_lat) = (1 << 32, 32);
        assert_eq!(Layout::try_new(ExpertGeom { n_mid, k_lat }), Err(S2Error::TooLarge { experts: 1, n_mid, k_lat }));
        assert_eq!(Layout::try_new(REAL), Ok(Layout::new(REAL)));
    }

    /// The descriptor of a shape with every number worked out in 128 bits, then cut to the 64 of its field; and whether
    /// a tensor of format 22 loses nothing by that.
    fn in_128_bits(format: TensorFormat, shape: [u32; 3]) -> (TensorDesc, bool) {
        let [experts, n, k] = shape.map(u128::from);
        let (codes, exponents) = (n * k / 2, n * k / 32);
        let mxfp4 = 2 * (codes + exponents);
        let record = (mxfp4 + 8 * n + k + 32 * k).div_ceil(4096) * 4096;
        let (stride, aux) = if format == TensorFormat::Mxfp4S2 { (record, mxfp4) } else { (mxfp4, 0) };
        let mut d = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, format as u16, &shape, (experts * stride) as u64);
        d.sub_offsets = [0, codes, codes + exponents, 2 * codes + exponents].map(|v| v as u64);
        (d.stride_bytes, d.aux, d.group) = (stride as u64, aux as u64, 32);
        (d, record.max(experts * record) <= u64::MAX as u128)
    }

    /// Fields of a descriptor get other numbers, near ones and far ones. It passes if it still is the one of the shape it
    /// has, and nothing in it makes the check panic.
    #[test]
    fn of_all_descriptors_of_a_shape_one_passes() {
        let mut rng = Rng::new(23);
        let mut seen = [0; 2];
        for i in 0..200_000 {
            let format = [TensorFormat::Mxfp4, TensorFormat::Mxfp4S2][i % 2];
            let (mut d, _) = in_128_bits(format, [[2, 4096, 768], [1, 64, 32], [0, 32, 1024]][i % 3]);
            for _ in 0..rng.next_u64() % 3 {
                let x = [0, 1, 2, 16, 32, 1024, 4096, 1 << 32, u64::MAX, rng.next_u64()][(rng.next_u64() % 10) as usize];
                match (rng.next_u64() % 15) as usize {
                    0 => d.format = x as u16,
                    1 => d.rank = x as u16,
                    at @ 2..=5 => d.shape[at - 2] = x as u32,
                    at @ 6..=9 => d.sub_offsets[at - 6] = x,
                    10 => d.stride_bytes = x,
                    11 => d.bytes = x,
                    12 => d.aux = x,
                    13 => d.group = x as u32,
                    _ => d.tile_rows = x as u32,
                }
            }
            let [experts, n, k, _] = d.shape;
            let whole = n > 0 && k > 0 && n % 32 == 0 && k % 32 == 0;
            let (want, fits) = in_128_bits(format, [experts, n, k]);
            let passes = check_desc(&d, format).is_ok();
            assert_eq!(passes, whole && fits && d == want, "{d:?}");
            seen[passes as usize] += 1;
        }
        assert!(seen.iter().all(|&n| n > 20_000), "{seen:?}");
    }

    /// All numbers of these descriptors are right modulo 2^64. That is not enough: the first two shapes make records of 4
    /// and of 11 pages that way, and the third one 64 experts of no bytes.
    #[test]
    fn a_descriptor_whose_sizes_do_not_fit_64_bits_is_refused_even_where_it_agrees_with_itself() {
        let mut shapes = vec![[1, 4_117_581_760, 4_216_465_472], [1, 4_132_526_368, 4_201_217_312], [64, 1 << 31, 1 << 31]];
        let wrapped = |i: usize, format| in_128_bits(format, shapes[i]).0;
        assert_eq!([0, 1].map(|i| wrapped(i, TensorFormat::Mxfp4S2).stride_bytes), [4 * 4096, 11 * 4096]);
        assert_eq!(wrapped(2, TensorFormat::Mxfp4).bytes, 0);
        // The most blocks of 32 columns that two geometries can have, and one more.
        for n in [4_117_581_760, u32::MAX - 31] {
            let (mut most, mut more) = (1, u32::MAX / 32);
            while more - most > 1 {
                let k = most.midpoint(more);
                *(if in_128_bits(TensorFormat::Mxfp4S2, [1, n, 32 * k]).1 { &mut most } else { &mut more }) = k;
            }
            shapes.extend([[1, n, 32 * most], [1, n, 32 * more]]);
        }
        let mut rng = Rng::new(22);
        // Numbers of any length: one shape in five has too many bytes.
        let mut number = || (rng.next_u64() >> (32 + rng.next_u64() % 32)) as u32;
        shapes.extend((0..20_000).map(|_| [number(), number() / 32 * 32, number() / 32 * 32]).filter(|s| s[1] > 0 && s[2] > 0));

        let mut seen = [0; 2];
        for shape in shapes {
            for format in [TensorFormat::Mxfp4, TensorFormat::Mxfp4S2] {
                let (d, fits) = in_128_bits(format, shape);
                match check_desc(&d, format) {
                    Ok(lay) => assert!(fits && (lay.geom.n_mid, lay.geom.k_lat) == (shape[1] as usize, shape[2] as usize), "{d:?}"),
                    Err(S2Error::TooLarge { .. }) => assert!(!fits, "{d:?}"),
                    Err(e) => panic!("{e}: {d:?}"),
                }
                seen[fits as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 5_000), "{seen:?}");
    }
}

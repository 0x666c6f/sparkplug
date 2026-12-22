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
//! (the checkpoint bytes are there), and the first 3,342,336 bytes of each record are what `K08`
//! reads today. A kernel built for S2 reads 3,203,840 B per expert instead of 3,342,336 (−4.14 %).
use sparkplug_core::layouts::{mxfp4_matrix_decode, ExpertGeom};
use sparkplug_core::weights::{TensorDesc, TensorFormat};
use sparkplug_format::FormatError;

use crate::scales::{pack_w1_row, pack_w2_row, w1_exponent, w1_is_fallback, w2_exponent, W2_FALLBACK, W2_LANES};

/// The `.splug` format code of an MXFP4-S2 expert tensor.
pub const FORMAT_ID: u16 = TensorFormat::Mxfp4S2 as u16;
const PAGE: u64 = 4096;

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
    pub fn new(geom: ExpertGeom) -> Layout {
        let (sub_offsets, mxfp4_bytes) = geom.mxfp4_sub_offsets();
        let (n, k) = (geom.n_mid as u64, geom.k_lat as u64);
        let s1_words = mxfp4_bytes;
        let s2_bases = s1_words + 8 * n;
        let s2_deltas = s2_bases + k;
        let s2_end = s2_deltas + k * W2_LANES as u64;
        Layout { geom, sub_offsets, mxfp4_bytes, s1_words, s2_bases, s2_deltas, s2_end, record_bytes: s2_end.div_ceil(PAGE) * PAGE }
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

fn check_geom(g: ExpertGeom) -> Result<(), FormatError> {
    if g.n_mid == 0 || g.k_lat == 0 || g.n_mid % 32 != 0 || g.k_lat % 32 != 0 {
        return Err(FormatError::Invalid(format!("MXFP4 geometry [{}, {}] is not a multiple of 32", g.n_mid, g.k_lat)));
    }
    Ok(())
}

/// The S2 region of one `MXFP4` record (`s2_end − mxfp4_bytes` bytes) and its statistics.
pub fn s2_region(lay: &Layout, mxfp4_record: &[u8]) -> Result<(Vec<u8>, PackStats), FormatError> {
    check_geom(lay.geom)?;
    if mxfp4_record.len() as u64 != lay.mxfp4_bytes {
        return Err(FormatError::Invalid(format!("MXFP4 record of {} bytes, expected {}", mxfp4_record.len(), lay.mxfp4_bytes)));
    }
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    let (_, s1, _, s2) = planes(mxfp4_record, lay);
    let (b1, b2) = (k / 32, n / 32);
    let mut out = Vec::with_capacity((lay.s2_end - lay.s1_words) as usize);
    let mut st = PackStats { w1_rows: n as u64, w2_rows: k as u64, ..Default::default() };
    for r in 0..n {
        let w = pack_w1_row(&s1[r * b1..(r + 1) * b1]);
        st.w1_fallback += w1_is_fallback(w) as u64;
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut deltas = Vec::with_capacity(k * W2_LANES);
    for r in 0..k {
        let (base, d) = pack_w2_row(&s2[r * b2..(r + 1) * b2]);
        st.w2_fallback += (base == W2_FALLBACK) as u64;
        out.push(base);
        deltas.extend_from_slice(&d);
    }
    out.extend_from_slice(&deltas);
    Ok((out, st))
}

/// One `MXFP4_S2` record from one `MXFP4` record: the record, its S2 region, zero padding.
pub fn encode_record(lay: &Layout, mxfp4_record: &[u8], out: &mut Vec<u8>) -> Result<PackStats, FormatError> {
    let (s2, st) = s2_region(lay, mxfp4_record)?;
    let start = out.len();
    out.extend_from_slice(mxfp4_record);
    out.extend_from_slice(&s2);
    out.resize(start + lay.record_bytes as usize, 0);
    Ok(st)
}

/// Checks that a record's S2 region and padding are exactly what its `MXFP4` planes pack to: the
/// condition under which decoding through the region is decoding the checkpoint.
pub fn verify_record(lay: &Layout, rec: &[u8]) -> Result<PackStats, FormatError> {
    if rec.len() as u64 != lay.record_bytes {
        return Err(FormatError::Invalid(format!("MXFP4_S2 record of {} bytes, expected {}", rec.len(), lay.record_bytes)));
    }
    let m = lay.mxfp4_bytes as usize;
    let (want, st) = s2_region(lay, &rec[..m])?;
    let got = &rec[m..lay.s2_end as usize];
    if let Some(i) = want.iter().zip(got).position(|(a, b)| a != b) {
        return Err(FormatError::Checksum(format!("S2 region byte {} differs from the packing of the record's own exponents", m + i)));
    }
    if rec[lay.s2_end as usize..].iter().any(|&b| b != 0) {
        return Err(FormatError::Invalid("non-zero MXFP4_S2 record padding".into()));
    }
    Ok(st)
}

/// The exponent planes `(S1, S2)` as a kernel decoding through the S2 region sees them: from the
/// words, bases and deltas, reading an original row only for a fallback row.
pub fn decode_exponents(lay: &Layout, rec: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    let (_, s1, _, s2) = planes(rec, lay);
    let (b1, b2) = (k / 32, n / 32);
    let word = |r: usize| {
        let o = lay.s1_words as usize + 8 * r;
        u64::from_le_bytes(rec[o..o + 8].try_into().unwrap())
    };
    let mut e1 = Vec::with_capacity(n * b1);
    for r in 0..n {
        let w = word(r);
        // A packed row never touches its original exponents: pass an empty row to prove it.
        let orig: &[u8] = if w1_is_fallback(w) { &s1[r * b1..(r + 1) * b1] } else { &[] };
        e1.extend((0..b1).map(|b| w1_exponent(w, orig, b)));
    }
    let mut e2 = Vec::with_capacity(k * b2);
    for r in 0..k {
        let base = rec[lay.s2_bases as usize + r];
        let d = &rec[lay.s2_deltas as usize + r * W2_LANES..lay.s2_deltas as usize + (r + 1) * W2_LANES];
        let orig: &[u8] = if base == W2_FALLBACK { &s2[r * b2..(r + 1) * b2] } else { &[] };
        e2.extend((0..b2).map(|b| w2_exponent(base, d, orig, b)));
    }
    (e1, e2)
}

/// `(W1 [n_mid, k_lat], W2 [k_lat, n_mid])` in FP32, decoded through the S2 region.
pub fn expert_decode(lay: &Layout, rec: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let (n, k) = (lay.geom.n_mid, lay.geom.k_lat);
    let (c1, _, c2, _) = planes(rec, lay);
    let (e1, e2) = decode_exponents(lay, rec);
    (mxfp4_matrix_decode(c1, &e1, n, k), mxfp4_matrix_decode(c2, &e2, k, n))
}

fn expert_geom_of(d: &TensorDesc) -> Result<(u64, ExpertGeom), FormatError> {
    if d.rank != 3 {
        return Err(FormatError::Invalid(format!("{}: expert tensors are rank 3 [experts, n_mid, k_lat]", d.name)));
    }
    let g = ExpertGeom { n_mid: d.shape[1] as usize, k_lat: d.shape[2] as usize };
    check_geom(g)?;
    Ok((d.shape[0] as u64, g))
}

/// Checks an `MXFP4_S2` descriptor against the layout its shape implies; returns the layout.
pub fn validate_desc(d: &TensorDesc) -> Result<Layout, FormatError> {
    if d.format != FORMAT_ID {
        return Err(FormatError::Invalid(format!("{}: format {} is not MXFP4_S2", d.name, d.format)));
    }
    let (experts, g) = expert_geom_of(d)?;
    let lay = Layout::new(g);
    let bad = |what: &str| Err(FormatError::Invalid(format!("{}: MXFP4_S2 {what}", d.name)));
    if d.stride_bytes != lay.record_bytes {
        return bad("stride is not the record size");
    }
    if Some(d.bytes) != experts.checked_mul(lay.record_bytes) {
        return bad("bytes ≠ experts × record");
    }
    if d.sub_offsets != lay.sub_offsets {
        return bad("sub_offsets are not the MXFP4 planes");
    }
    if d.aux != lay.s1_words {
        return bad("aux is not the S2 region offset");
    }
    if d.group != 32 {
        return bad("group is not 32");
    }
    Ok(lay)
}

/// An `MXFP4` expert tensor (descriptor and bytes) as `MXFP4_S2`: same name, role, layer, shape,
/// flags; new format, stride, size and `aux`. Requantizes nothing.
pub fn transcode(d: &TensorDesc, bytes: &[u8]) -> Result<(TensorDesc, Vec<u8>, PackStats), FormatError> {
    if d.format != TensorFormat::Mxfp4 as u16 {
        return Err(FormatError::Invalid(format!("{}: format {} is not MXFP4", d.name, d.format)));
    }
    let (experts, g) = expert_geom_of(d)?;
    let lay = Layout::new(g);
    if d.stride_bytes != lay.mxfp4_bytes || bytes.len() as u64 != experts * lay.mxfp4_bytes {
        return Err(FormatError::Invalid(format!("{}: MXFP4 tensor of {} bytes for {experts} records", d.name, bytes.len())));
    }
    let mut out = Vec::with_capacity((experts * lay.record_bytes) as usize);
    let mut st = PackStats::default();
    for rec in bytes.chunks(lay.mxfp4_bytes as usize) {
        st.add(encode_record(&lay, rec, &mut out)?);
    }
    let mut nd = d.clone();
    nd.format = FORMAT_ID;
    nd.stride_bytes = lay.record_bytes;
    nd.bytes = out.len() as u64;
    nd.sub_offsets = lay.sub_offsets;
    nd.aux = lay.s1_words;
    nd.group = 32;
    nd.crc32c = 0;
    Ok((nd, out, st))
}

/// The inverse of [`transcode`]: the `MXFP4` tensor inside an `MXFP4_S2` one, after checking every
/// record's S2 region.
pub fn to_mxfp4(d: &TensorDesc, bytes: &[u8]) -> Result<(TensorDesc, Vec<u8>, PackStats), FormatError> {
    let lay = validate_desc(d)?;
    if bytes.len() as u64 != d.bytes {
        return Err(FormatError::Truncated(format!("{}: {} of {} bytes", d.name, bytes.len(), d.bytes)));
    }
    let mut out = Vec::with_capacity((d.shape[0] as u64 * lay.mxfp4_bytes) as usize);
    let mut st = PackStats::default();
    for rec in bytes.chunks(lay.record_bytes as usize) {
        st.add(verify_record(&lay, rec)?);
        out.extend_from_slice(&rec[..lay.mxfp4_bytes as usize]);
    }
    let mut nd = d.clone();
    nd.format = TensorFormat::Mxfp4 as u16;
    nd.stride_bytes = lay.mxfp4_bytes;
    nd.bytes = out.len() as u64;
    nd.aux = 0;
    nd.crc32c = 0;
    Ok((nd, out, st))
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn geometry_must_be_whole_blocks() {
        assert!(s2_region(&Layout::new(ExpertGeom { n_mid: 48, k_lat: 32 }), &[]).is_err());
    }
}

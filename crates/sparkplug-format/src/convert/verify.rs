//! `convert --verify` (§8.2 step 5): check that the artifact holds the tensors its parameters call for,
//! no more and no less; re-read the whole file, check every CRC32C and BLAKE3 and all zero padding;
//! check `META_TOKTAB` against `META_TOKENIZER_JSON`; and re-derive a deterministic sample of every
//! tensor from its sources (exact equality: the converter is deterministic).
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::layouts::{int4_decode, mxfp8_decode, GroupMatrix};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, round_bf16};
use sparkplug_core::weights::{MetaKind, TensorDesc, TensorFormat, TensorRole};

use super::inventory::{tensors, Dims, Src};
use super::safetensors::Checkpoint;
use crate::checksum::{blake3, crc32c_append};
use crate::finite::Scan;
use crate::formats::int4;
use crate::formats::raw::check_shortlist;
use crate::formats::w25::W25File;
use crate::formats::{mxfp4, mxfp8, q2};
use crate::header::FOOTER_BYTES;
use crate::reader::Artifact;
use crate::toktab::TokTab;
use crate::{contents, FormatError};

/// Optional sources for the sampled dequantisation check.
#[derive(Debug, Clone, Default)]
pub struct VerifySources {
    pub checkpoint: Option<PathBuf>,
    pub w25: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    pub tensors: usize,
    /// Those of roles this build does not know: their checksums agree, nothing else was checked.
    pub unknown: Vec<String>,
    pub sections: usize,
    pub bytes_read: u64,
    /// Tensors whose sample was re-derived from a source.
    pub sampled_tensors: usize,
    pub sampled_rows: usize,
}

struct Reader<'a> {
    f: &'a File,
    path: &'a Path,
    read: u64,
}

impl Reader<'_> {
    fn at(&mut self, off: u64, len: u64) -> Result<Vec<u8>, FormatError> {
        let mut b = vec![0u8; len as usize];
        self.f.read_exact_at(&mut b, off).map_err(|e| FormatError::io(self.path.display(), e))?;
        self.read += len;
        Ok(b)
    }

    /// Streams `[off, off + len)` through `f` in 8 MiB chunks.
    fn stream(&mut self, off: u64, len: u64, f: &mut dyn FnMut(&[u8])) -> Result<(), FormatError> {
        let mut pos = 0;
        while pos < len {
            let n = (len - pos).min(8 << 20);
            let b = self.at(off + pos, n)?;
            f(&b);
            crate::pagecache::drop_range(self.f, off + pos, n);
            pos += n;
        }
        Ok(())
    }

    fn zeros(&mut self, off: u64, len: u64, what: &str) -> Result<(), FormatError> {
        let mut ok = true;
        self.stream(off, len, &mut |b| ok &= b.iter().all(|&x| x == 0))?;
        if !ok {
            return Err(FormatError::Invalid(format!("non-zero padding in {what} at [{off}, {})", off + len)));
        }
        Ok(())
    }
}

fn bad(m: String) -> FormatError {
    FormatError::Checksum(m)
}

/// Deterministic sample of row indices: first, last, and a stride walk.
fn sample_rows(n: usize, k: usize, salt: u64) -> Vec<usize> {
    let want = (4096 / k.max(1)).clamp(1, n);
    let mut rows: Vec<usize> = (0..want).map(|j| ((j as u64 * 0x9E37_79B9 + salt * 0x85EB_CA6B) % n as u64) as usize).collect();
    rows.push(0);
    rows.push(n - 1);
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn decode_tile(r: &mut Reader, t: &TensorDesc, tile: usize) -> Result<GroupMatrix, FormatError> {
    let b = r.at(t.offset + tile as u64 * t.stride_bytes, t.stride_bytes)?;
    let k = t.shape[1] as usize;
    Ok(if t.format() == Some(TensorFormat::Int4G32T16) { int4_decode(&b, 16, k) } else { mxfp8_decode(&b, 16, k) })
}

fn row_of(m: &GroupMatrix, r: usize) -> Vec<f32> {
    let d = m.dense();
    d[r * m.k..(r + 1) * m.k].to_vec()
}

/// Rows of row-stacked source matrices.
fn source_row(ck: &Checkpoint, parts: &[String], r: usize) -> Result<Vec<f32>, FormatError> {
    let mut base = 0;
    for p in parts {
        let e = ck.entry(p)?;
        let n = e.shape[0] as usize;
        if r < base + n {
            let b = ck.read_rows(p, (r - base) as u64, 1)?;
            return Ok(if e.dtype == "F32" { f32_slice(&b) } else { bf16_slice_to_f32(&b) });
        }
        base += n;
    }
    Err(FormatError::Invalid(format!("row {r} beyond the sources")))
}

/// The provenance has an entry for every tensor the converter wrote. One without its tensor is what
/// remains of a pair that an artifact may lack (`contents`) but this one had.
fn check_provenance(art: &Artifact, json: &[u8]) -> Result<(), FormatError> {
    let v: serde_json::Value = serde_json::from_slice(json).map_err(|e| FormatError::Invalid(format!("META_PROVENANCE: {e}")))?;
    let stored: HashSet<&str> = art.tensors.iter().map(|t| t.name.as_str()).collect();
    let written = v["per_tensor"].as_array().into_iter().flatten().filter_map(|e| e["name"].as_str());
    match written.into_iter().find(|n| !stored.contains(n)) {
        Some(n) => Err(FormatError::Invalid(format!("tensors missing: {n}, which META_PROVENANCE lists"))),
        None => Ok(()),
    }
}

/// Verifies an artifact. With `sources`, also re-derives a sample of every tensor.
pub fn verify(path: &Path, sources: Option<&VerifySources>) -> Result<VerifyReport, FormatError> {
    let (art, file) = Artifact::open(path)?;
    let h = art.header.clone();
    let mut r = Reader { f: &file, path, read: 0 };

    // Header page and footer page padding.
    r.zeros(256, 4096 - 256, "the header page")?;
    r.zeros(h.footer_offset + FOOTER_BYTES as u64, h.file_bytes - h.footer_offset - FOOTER_BYTES as u64, "the footer page")?;

    // Index region: zero outside the tables and blobs.
    let mut used: Vec<(u64, u64)> = vec![
        (h.section_table_offset, h.section_count as u64 * 64),
        (h.tensor_table_offset, h.tensor_count as u64 * 128),
        (h.string_table_offset, h.string_table_bytes),
    ];
    for s in art.sections.iter().filter(|s| s.kind().is_some_and(|k| k.is_meta())) {
        used.push((s.offset, s.bytes));
    }
    used.sort_unstable();
    let mut pos = 4096;
    for (o, l) in used {
        if o > pos {
            r.zeros(pos, o - pos, "the index region")?;
        }
        pos = pos.max(o + l);
    }
    r.zeros(pos, h.payload_offset - pos, "the index region")?;

    // The inventory, before the payload is read: an artifact may be tens of gigabytes.
    let meta = |r: &mut Reader, k: MetaKind| -> Result<Vec<u8>, FormatError> {
        let s = art.meta_section(k).ok_or_else(|| FormatError::Invalid(format!("missing {k:?}")))?;
        r.at(s.offset, s.bytes)
    };
    let params = meta(&mut r, MetaKind::Params)?;
    let held = contents::check(&art, &params)?;
    check_provenance(&art, &meta(&mut r, MetaKind::Provenance)?)?;

    // Payload: per section, tensor CRCs, zero gaps, section BLAKE3; then payload_blake3.
    let mut payload: Vec<(usize, &_)> = art.sections.iter().enumerate().filter(|(_, s)| s.kind().is_some_and(|k| !k.is_meta())).collect();
    payload.sort_by_key(|(_, s)| s.offset);
    let mut digests: HashMap<usize, [u8; 32]> = HashMap::new();
    let mut prev_end = h.payload_offset;
    for (i, s) in &payload {
        if s.offset < prev_end {
            return Err(FormatError::Invalid(format!("section {i} overlaps its predecessor")));
        }
        r.zeros(prev_end, s.offset - prev_end, "inter-section padding")?;
        let mut hasher = blake3::Hasher::new();
        let mut cur = s.offset;
        for t in art.tensors.iter().filter(|t| t.section_index as usize == *i) {
            if t.offset > cur {
                let gap = r.at(cur, t.offset - cur)?;
                if gap.iter().any(|&x| x != 0) {
                    return Err(FormatError::Invalid(format!("non-zero padding before {}", t.name)));
                }
                hasher.update(&gap);
            }
            let mut crc = 0u32;
            let mut scan = Scan::new(t.format(), t.bytes, t.stride_bytes, &t.sub_offsets);
            r.stream(t.offset, t.bytes, &mut |b| {
                crc = crc32c_append(crc, b);
                hasher.update(b);
                scan.feed(b);
            })?;
            if crc != t.crc32c {
                return Err(bad(format!("tensor {} CRC32C", t.name)));
            }
            if let Some(what) = scan.found() {
                return Err(FormatError::Invalid(format!("{}: {what}", t.name)));
            }
            cur = t.offset + t.bytes;
        }
        // A section without tensors (`fixture::inflate`) is content, not padding.
        let (tail, padding) = (s.offset + s.bytes - cur, cur > s.offset);
        let mut zero = true;
        r.stream(cur, tail, &mut |b| {
            hasher.update(b);
            zero &= b.iter().all(|&x| x == 0);
        })?;
        if padding && !zero {
            return Err(FormatError::Invalid(format!("non-zero padding after the last tensor of section {i}")));
        }
        if *hasher.finalize().as_bytes() != s.blake3 {
            return Err(bad(format!("section {i} ({}) BLAKE3", s.kind().map(|k| k.name()).unwrap_or("?"))));
        }
        digests.insert(*i, s.blake3);
        prev_end = s.offset + s.bytes;
    }
    r.zeros(prev_end, h.footer_offset - prev_end, "the padding before the footer")?;
    let mut cat = Vec::new();
    for (i, _) in art.sections.iter().enumerate() {
        if let Some(d) = digests.get(&i) {
            cat.extend_from_slice(d);
        }
    }
    if blake3(&cat) != h.payload_blake3 {
        return Err(bad("payload_blake3".into()));
    }

    // META_TOKTAB against META_TOKENIZER_JSON.
    let (json, tab) = (meta(&mut r, MetaKind::TokenizerJson)?, meta(&mut r, MetaKind::TokTab)?);
    if TokTab::from_tekken_json(&json)?.encode() != tab {
        return Err(FormatError::Invalid("META_TOKTAB does not match META_TOKENIZER_JSON".into()));
    }

    // Shortlist rules hold regardless of sources.
    let shortlist = match art.tensors.iter().find(|t| t.role == TensorRole::MtpShortlistIds as u16) {
        Some(t) => {
            let ids: Vec<u32> = r.at(t.offset, t.bytes)?.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            check_shortlist(&ids, held.dims.vocab as u32).map_err(contents::own)?;
            Some(ids)
        }
        None => None,
    };

    let (tensors, sections) = (art.tensors.len(), art.sections.len());
    let mut report = VerifyReport { tensors, unknown: held.unknown, sections, bytes_read: 0, sampled_tensors: 0, sampled_rows: 0 };
    sample_check(&art, &mut r, &params, shortlist.as_deref(), sources, &mut report)?;
    report.bytes_read = r.read;
    Ok(report)
}

fn sample_check(
    art: &Artifact,
    r: &mut Reader,
    params: &[u8],
    shortlist: Option<&[u32]>,
    sources: Option<&VerifySources>,
    rep: &mut VerifyReport,
) -> Result<(), FormatError> {
    let dims = Dims::from_params(params)?;
    let planned = tensors(&dims, art.recipe(), shortlist.map(|s| s.len() as u64), None)?;
    let src_of: HashMap<&str, &Src> = planned.iter().map(|p| (p.name.as_str(), &p.src)).collect();
    let ck = match sources.and_then(|s| s.checkpoint.as_ref()) {
        Some(p) => Some(Checkpoint::open(p)?),
        None => None,
    };
    let w25 = match sources.and_then(|s| s.w25.as_ref()) {
        Some(p) => Some(W25File::open(p)?),
        None => None,
    };
    let head = art.tensors.iter().find(|t| t.role == TensorRole::HeadInt4 as u16).cloned();
    let mismatch = |t: &TensorDesc, what: String| FormatError::Checksum(format!("{}: sampled dequantisation differs from the source ({what})", t.name));
    for (ti, t) in art.tensors.iter().enumerate() {
        let Some(src) = src_of.get(t.name.as_str()) else { continue };
        let (n, k) = (t.shape[0] as usize, t.shape.get(1).copied().unwrap_or(1) as usize);
        let mut checked = 0;
        match (src, &ck) {
            (Src::Raw(parts), Some(ck)) => {
                if t.bytes <= 64 << 20 {
                    let mut want = Vec::new();
                    for p in parts {
                        want.extend(ck.read(p)?);
                    }
                    if r.at(t.offset, t.bytes)? != want {
                        return Err(mismatch(t, "raw bytes".into()));
                    }
                    checked = 1;
                } else {
                    for row in sample_rows(n, k, ti as u64) {
                        let got = r.at(t.offset + row as u64 * t.stride_bytes, t.stride_bytes)?;
                        if got != ck.read_rows(&parts[0], row as u64, 1)? {
                            return Err(mismatch(t, format!("row {row}")));
                        }
                        checked += 1;
                    }
                }
            }
            (Src::Int4(parts), Some(ck)) => {
                for row in sample_rows(n, k, ti as u64) {
                    let w = source_row(ck, parts, row)?;
                    let q = int4::quantize(&w, 1, k);
                    let got = row_of(&decode_tile(r, t, row / 16)?, row % 16);
                    for (c, &g) in got.iter().enumerate() {
                        let want = q.value(0, c);
                        let scale = sparkplug_core::numerics::bf16_to_f32(q.scale[c / 32]);
                        // §8.2 bound for unclipped groups, widened by the BF16 rounding of the scale
                        // (up to 2^-8 of the 15-step range): |ŵ − w| ≤ 0.6 · scale.
                        if g != want || (!q.clipped[c / 32] && (g - w[c]).abs() > 0.6 * scale) {
                            return Err(mismatch(t, format!("row {row} col {c}: {g} vs {want}")));
                        }
                    }
                    checked += 1;
                }
            }
            (Src::Mxfp8Scaled(bases), Some(ck)) => {
                let w_parts: Vec<String> = bases.iter().map(|b| format!("{b}.weight")).collect();
                let s_parts: Vec<String> = bases.iter().map(|b| format!("{b}.qscale_weight")).collect();
                for row in sample_rows(n, k, ti as u64) {
                    let m = mxfp8::from_checkpoint(&source_row(ck, &w_parts, row)?, &source_row(ck, &s_parts, row)?, 1, k)?;
                    let got = row_of(&decode_tile(r, t, row / 16)?, row % 16);
                    if (0..k).any(|c| got[c] != m.value(0, c)) {
                        return Err(mismatch(t, format!("row {row}")));
                    }
                    checked += 1;
                }
            }
            (Src::Mxfp8Online(name), Some(ck)) => {
                for row in sample_rows(n, k, ti as u64) {
                    let m = mxfp8::online(&source_row(ck, std::slice::from_ref(name), row)?, 1, k);
                    let got = row_of(&decode_tile(r, t, row / 16)?, row % 16);
                    if (0..k).any(|c| got[c] != m.value(0, c)) {
                        return Err(mismatch(t, format!("row {row}")));
                    }
                    checked += 1;
                }
            }
            (Src::Mxfp4(prefix), Some(ck)) => {
                for e in [0, n / 2, n - 1] {
                    let x = format!("{prefix}.experts.{e}");
                    let mut rec = Vec::new();
                    let rd = |s: &str| ck.read(&format!("{x}.{s}"));
                    mxfp4::assemble(dims.expert_geom(), &rd("w1.weight")?, &rd("w1.weight_scale")?, &rd("w2.weight")?, &rd("w2.weight_scale")?, &mut rec)?;
                    if r.at(t.offset + e as u64 * t.stride_bytes, t.stride_bytes)? != rec {
                        return Err(mismatch(t, format!("expert {e}")));
                    }
                    checked += 1;
                }
            }
            (Src::W25(layer), _) if w25.is_some() => {
                let f = w25.as_ref().unwrap();
                for e in [0, n / 2, n - 1] {
                    let mut want = vec![0u8; t.stride_bytes as usize];
                    f.read_records(*layer, e as u64, &mut want)?;
                    if r.at(t.offset + e as u64 * t.stride_bytes, t.stride_bytes)? != want {
                        return Err(mismatch(t, format!("expert {e}")));
                    }
                    checked += 1;
                }
            }
            // Head-derived tensors are checked against the stored head (no source needed).
            (Src::Q2Codes | Src::Q2Params, _) if head.is_some() => {
                let hd = head.as_ref().unwrap();
                let groups = hd.shape[1] as usize / 64;
                let tiles = t.shape[0] as usize;
                for tile in sample_rows(tiles, 4096, ti as u64).into_iter().take(8) {
                    let m = decode_tile(r, hd, tile)?;
                    let dense = m.dense();
                    let (codes, params) = q2::build_tile(&|row, c| round_bf16(dense[row * m.k + c]), groups);
                    let want = if **src == Src::Q2Codes { codes } else { params };
                    if r.at(t.offset + tile as u64 * t.stride_bytes, t.stride_bytes)? != want {
                        return Err(mismatch(t, format!("tile {tile}")));
                    }
                    checked += 1;
                }
            }
            (Src::DraftHead, _) if head.is_some() && shortlist.is_some() => {
                let (hd, ids) = (head.as_ref().unwrap(), shortlist.unwrap());
                for row in sample_rows(n, k, ti as u64) {
                    let got = row_of(&decode_tile(r, t, row / 16)?, row % 16);
                    let id = ids[row] as usize;
                    if got != row_of(&decode_tile(r, hd, id / 16)?, id % 16) {
                        return Err(mismatch(t, format!("row {row} vs head row {id}")));
                    }
                    checked += 1;
                }
            }
            _ => {}
        }
        if checked > 0 {
            rep.sampled_tensors += 1;
            rep.sampled_rows += checked;
        }
    }
    Ok(())
}

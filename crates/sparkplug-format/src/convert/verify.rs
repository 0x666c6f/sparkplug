//! `convert --verify` (§8.2 step 5): check that the artifact holds exactly the tensors its own
//! parameters call for, re-read the whole file, check every CRC32C and BLAKE3 and all zero padding,
//! check `META_TOKTAB` against `META_TOKENIZER_JSON`, and re-derive a deterministic sample of every
//! tensor from its sources (exact equality: the converter is deterministic). Codes that a release made
//! are compared to the last one. A section of an unknown kind is ignored, as every reader does (§3.1): its
//! bytes are no padding, and nothing is said of them.
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::Value;
use sparkplug_core::layouts::{int4_decode, mxfp8_decode, packed_int4, GroupMatrix};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, round_bf16};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_core::RecipeId;

use super::inventory::{tensors, Dims, Planned, SecKey, Src};
use super::safetensors::Checkpoint;
use super::{dflash, muse, muse_packed, qwen4, tokenizer};
use crate::checksum::{blake3, blake3_update, both, crc32c_append, hex};
use crate::finite::Scan;
use crate::formats::int4;
use crate::formats::packed_int4::{rms_factor, unpack_row, unpack_tile};
use crate::formats::raw::{self, check_shortlist};
use crate::formats::{mxfp4, mxfp8, q2};
use crate::header::FOOTER_BYTES;
use crate::pagecache::{self, CHUNK};
use crate::reader::Artifact;
use crate::tables::SectionKind;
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
    /// What a part is streamed through.
    buffers: [Vec<u8>; 2],
}

impl Reader<'_> {
    fn at(&mut self, off: u64, len: u64) -> Result<Vec<u8>, FormatError> {
        let mut b = vec![0u8; len as usize];
        self.f.read_exact_at(&mut b, off).map_err(|e| FormatError::io(self.path.display(), e))?;
        self.read += len;
        Ok(b)
    }

    /// Streams `[off, off + len)` through `f` ([`pagecache::stream`]).
    fn stream(&mut self, off: u64, len: u64, f: &mut (dyn FnMut(&[u8]) + Send)) -> Result<(), FormatError> {
        pagecache::stream(self.f, (off, len), CHUNK, &mut self.buffers, f).map_err(|e| FormatError::io(self.path.display(), e))?;
        self.read += len;
        Ok(())
    }

    fn zeros(&mut self, off: u64, len: u64, what: &str) -> Result<(), FormatError> {
        let mut ok = true;
        self.stream(off, len, &mut |b| ok &= zero(b))?;
        if !ok {
            return Err(FormatError::Invalid(format!("non-zero padding in {what} at [{off}, {})", off + len)));
        }
        Ok(())
    }
}

fn zero(b: &[u8]) -> bool {
    b.iter().all(|&x| x == 0)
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

/// Row `r` of row-stacked source matrices, and whether its values are F32.
fn source_bytes(ck: &Checkpoint, parts: &[String], r: usize) -> Result<(Vec<u8>, bool), FormatError> {
    let mut base = 0;
    for p in parts {
        let e = ck.entry(p)?;
        let n = e.shape[0] as usize;
        if r < base + n {
            return Ok((ck.read_rows(p, (r - base) as u64, 1)?, e.dtype == "F32"));
        }
        base += n;
    }
    Err(FormatError::Invalid(format!("row {r} beyond the sources")))
}

fn source_row(ck: &Checkpoint, parts: &[String], r: usize) -> Result<Vec<f32>, FormatError> {
    let (b, f32s) = source_bytes(ck, parts, r)?;
    Ok(if f32s { f32_slice(&b) } else { bf16_slice_to_f32(&b) })
}

/// The first row of each of the row-stacked matrices `parts`.
fn first_rows(ck: &Checkpoint, parts: &[String]) -> Result<Vec<usize>, FormatError> {
    let mut end = 0;
    let first = |p: &String| {
        let rows = ck.entry(p)?.shape[0] as usize;
        end += rows;
        Ok(end - rows)
    };
    parts.iter().map(first).collect()
}

/// An artifact cannot show that its parameters were misread when it was written: its frequencies
/// are the ones they give either way. Reading the checkpoint again can.
fn same_params(stored: &[u8], source: &[u8]) -> Result<(), FormatError> {
    let json = |b: &[u8]| serde_json::from_slice::<serde_json::Value>(b).map_err(|e| FormatError::Invalid(format!("META_PARAMS: {e}")));
    let (a, b) = (json(stored)?, json(source)?);
    let keys: std::collections::BTreeSet<&String> = [&a, &b].iter().filter_map(|v| v.as_object()).flat_map(|m| m.keys()).collect();
    let differ: Vec<String> = keys.into_iter().filter(|k| a[k.as_str()] != b[k.as_str()]).map(|k| format!("{k} {} (the checkpoint: {})", a[k], b[k])).collect();
    if differ.is_empty() {
        return Ok(());
    }
    Err(FormatError::Invalid(format!("META_PARAMS is not what this checkpoint converts to: {}; convert it again", differ.join(", "))))
}

/// The provenance has an entry for every tensor the converter wrote. One without its tensor is what
/// remains of a pair that an artifact may lack (`contents`) but this one had.
fn check_provenance(art: &Artifact, json: &[u8]) -> Result<Value, FormatError> {
    let v: Value = serde_json::from_slice(json).map_err(|e| FormatError::Invalid(format!("META_PROVENANCE: {e}")))?;
    let stored: HashSet<&str> = art.tensors.iter().map(|t| t.name.as_str()).collect();
    let written = v["per_tensor"].as_array().into_iter().flatten().filter_map(|e| e["name"].as_str());
    match written.into_iter().find(|n| !stored.contains(n)) {
        Some(n) => Err(FormatError::Invalid(format!("tensors missing: {n}, which META_PROVENANCE lists"))),
        None => Ok(v),
    }
}

/// A recognized generated list describes the stored IDs, including their order and encoding.
fn check_generated_shortlist(provenance: &Value, stored: Option<(&[u8], &[u32])>) -> Result<(), FormatError> {
    let source = &provenance["sources"]["shortlist"];
    if source["method"] != "first" || source["version"].as_u64() != Some(1) {
        return Ok(());
    }
    let invalid = |why| FormatError::Invalid(format!("META_PROVENANCE shortlist (first version 1): {why}"));
    let (bytes, ids) = stored.ok_or_else(|| invalid("mtp.shortlist_ids is missing"))?;
    if source["rows"].as_u64() != Some(ids.len() as u64) {
        return Err(invalid("rows does not match the stored ID count"));
    }
    let digest = hex(&blake3(bytes));
    if source["ids_le_blake3"].as_str() != Some(digest.as_str()) {
        return Err(invalid("ids_le_blake3 does not match the stored ID bytes"));
    }
    if ids.iter().enumerate().any(|(row, &id)| id as usize != row) {
        return Err(invalid("stored IDs must be the consecutive sequence starting at 0"));
    }
    Ok(())
}

/// Holds a tensor of packed INT4 codes to its source, all of it: every tile (or row of a table) gives
/// back the bytes of the release, and every weight that a kernel reads in it is the release's formula on
/// those bytes. Returns the number of rows, or what differs.
fn check_packed(r: &mut Reader, t: &TensorDesc, ck: &Checkpoint, src: &Src) -> Result<Result<usize, String>, FormatError> {
    let (n, k, per) = (t.shape[0] as usize, t.shape[1] as usize, t.tile_rows as usize);
    // As many bytes as the converter packs at a time.
    let rows = 1024 / per * per;
    for first in (0..n).step_by(rows) {
        let rows = rows.min(n - first);
        let stored = r.at(t.offset + (first / per) as u64 * t.stride_bytes, (rows / per) as u64 * t.stride_bytes)?;
        let source = muse_packed::read(ck, src.modules(), first as u64, rows as u64)?;
        let (codes, params) = (per * k / 2, per * k / packed_int4::RUN * 2);
        let differs = |(i, tile): (usize, &[u8])| {
            let own = crate::formats::packed_int4::Rows {
                k,
                codes: source.codes[i * codes..][..codes].to_vec(),
                scales: source.scales[i * params..][..params].to_vec(),
                offsets: source.offsets[i * params..][..params].to_vec(),
            };
            let (back, weights) = match per {
                1 => (unpack_row(tile, k), packed_int4::decode_row(tile, k)),
                _ => (unpack_tile(tile, k), packed_int4::decode(tile, per, k)),
            };
            let at = first + i * per;
            let want = muse_packed::dequantize(&own);
            if back != own {
                return Some(format!("the codes of rows {at} to {}", at + per));
            }
            if let Some(j) = (0..want.len()).find(|&j| weights[j].to_bits() != want[j].to_bits()) {
                return Some(format!("row {} col {}: {} vs {}", at + j / k, j % k, weights[j], want[j]));
            }
            match src {
                Src::PackedRows { eps, .. } if packed_int4::row_factor(tile, k) != rms_factor(&want, *eps) => Some(format!("the factor of row {at}")),
                _ => None,
            }
        };
        if let Some(what) = stored.par_chunks(t.stride_bytes as usize).enumerate().find_map_first(differs) {
            return Ok(Err(what));
        }
    }
    Ok(Ok(n))
}

/// Verifies an artifact. With `sources`, also re-derives a sample of every tensor.
pub fn verify(path: &Path, sources: Option<&VerifySources>) -> Result<VerifyReport, FormatError> {
    verify_with_drafter(path, sources, None)
}

/// [`verify`], with the checkpoint of the drafter that the artifact has as well. Without it, the
/// drafter's tensors are checked as far as an artifact can be by itself.
pub fn verify_with_drafter(path: &Path, sources: Option<&VerifySources>, drafter: Option<&Path>) -> Result<VerifyReport, FormatError> {
    // On a thread of the pool: from there, giving a part of the work to another thread costs next to nothing.
    rayon::scope(|_| check_file(path, sources, drafter))
}

fn check_file(path: &Path, sources: Option<&VerifySources>, drafter: Option<&Path>) -> Result<VerifyReport, FormatError> {
    let (art, file) = Artifact::open(path)?;
    let h = art.header.clone();
    let mut r = Reader { f: &file, path, read: 0, buffers: Default::default() };
    let meta = |r: &mut Reader, k: SectionKind| -> Result<Vec<u8>, FormatError> {
        let s = art.sections.iter().find(|s| s.kind() == Some(k)).ok_or_else(|| FormatError::Invalid(format!("{} is missing", k.name())))?;
        r.at(s.offset, s.bytes)
    };
    let params = meta(&mut r, SectionKind::MetaParams)?;
    let held = contents::check(&art, &params)?;
    let provenance = check_provenance(&art, &meta(&mut r, SectionKind::MetaProvenance)?)?;

    // Header page and footer page padding.
    r.zeros(256, 4096 - 256, "the header page")?;
    r.zeros(h.footer_offset + FOOTER_BYTES as u64, h.file_bytes - h.footer_offset - FOOTER_BYTES as u64, "the footer page")?;

    // Index region: zero outside the tables and the sections.
    let mut used: Vec<(u64, u64)> = vec![
        (h.section_table_offset, h.section_count as u64 * 64),
        (h.tensor_table_offset, h.tensor_count as u64 * 128),
        (h.string_table_offset, h.string_table_bytes),
    ];
    for s in art.sections.iter().filter(|s| !art.is_payload(s)) {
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

    // Payload: per section, tensor CRCs, zero gaps, section BLAKE3; then payload_blake3.
    let mut payload: Vec<(usize, &_)> = art.sections.iter().enumerate().filter(|(_, s)| art.is_payload(s)).collect();
    payload.sort_by_key(|(_, s)| s.offset);
    let mut prev_end = h.payload_offset;
    for (i, s) in &payload {
        // The reader has seen that they do not overlap. An empty one takes no bytes, wherever it starts.
        if s.bytes > 0 {
            r.zeros(prev_end, s.offset - prev_end, "inter-section padding")?;
            prev_end = s.offset + s.bytes;
        }
        if s.kind().is_none() {
            continue;
        }
        let mut hasher = blake3::Hasher::new();
        let mut cur = s.offset;
        for t in art.tensors.iter().filter(|t| t.section_index as usize == *i) {
            // Less than a page, unless the file is not one of this converter's: then as long as the file says.
            if t.offset > cur {
                let mut padding = true;
                r.stream(cur, t.offset - cur, &mut |b| {
                    blake3_update(&mut hasher, b);
                    padding &= zero(b);
                })?;
                if !padding {
                    return Err(FormatError::Invalid(format!("non-zero padding before {}", t.name)));
                }
            }
            let mut crc = 0u32;
            let mut scan = Scan::new(t.format(), t.bytes, t.stride_bytes, &t.sub_offsets);
            r.stream(t.offset, t.bytes, &mut |b| {
                let sums = || both(b.len(), || crc = crc32c_append(crc, b), || scan.feed(b));
                both(b.len(), || blake3_update(&mut hasher, b), sums);
            })?;
            if crc != t.crc32c {
                return Err(FormatError::Checksum(format!("tensor {} CRC32C", t.name)));
            }
            if let Some(what) = scan.found() {
                return Err(FormatError::Invalid(format!("{}: {what}", t.name)));
            }
            cur = t.offset + t.bytes;
        }
        // A section without tensors (`fixture::inflate`) is content, not padding.
        let (tail, padding) = (s.offset + s.bytes - cur, cur > s.offset);
        let mut zeros = true;
        r.stream(cur, tail, &mut |b| {
            blake3_update(&mut hasher, b);
            zeros &= zero(b);
        })?;
        if padding && !zeros {
            return Err(FormatError::Invalid(format!("non-zero padding after the last tensor of section {i}")));
        }
        if *hasher.finalize().as_bytes() != s.blake3 {
            return Err(FormatError::Checksum(format!("section {i} ({}) BLAKE3", s.kind().map(|k| k.name()).unwrap_or("?"))));
        }
    }
    r.zeros(prev_end, h.footer_offset - prev_end, "the padding before the footer")?;
    if !art.payload_digest_agrees() {
        return Err(FormatError::Checksum("payload_blake3".into()));
    }
    // A tensor in any other section has a role that this version does not know: `contents` refuses the others.
    // The report names it and says that its checksum agrees.
    for t in art.tensors.iter().filter(|t| art.sections[t.section_index as usize].kind().is_none_or(|k| k.is_meta())) {
        let mut crc = 0u32;
        r.stream(t.offset, t.bytes, &mut |b| crc = crc32c_append(crc, b))?;
        if crc != t.crc32c {
            return Err(FormatError::Checksum(format!("tensor {} CRC32C", t.name)));
        }
    }

    // META_TOKTAB against META_TOKENIZER_JSON, and the tokenizer against the model.
    let (json, stored) = (meta(&mut r, SectionKind::MetaTokenizerJson)?, meta(&mut r, SectionKind::MetaTokTab)?);
    // The file is the artifact's own here, not a source: what does not parse is an invalid artifact.
    let tab = TokTab::from_json(&json).map_err(contents::own)?;
    if tab.encode() != stored {
        return Err(FormatError::Invalid("META_TOKTAB does not match META_TOKENIZER_JSON".into()));
    }
    if let Some(why) = tokenizer::misfit(&tab, &held.dims, &params) {
        return Err(FormatError::Invalid(format!("META_TOKENIZER_JSON is not this model's tokenizer: {why}")));
    }

    // Shortlist rules hold regardless of sources.
    let shortlist = match art.tensors.iter().find(|t| t.role == TensorRole::MtpShortlistIds as u16) {
        Some(t) => {
            let bytes = r.at(t.offset, t.bytes)?;
            let ids: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            check_shortlist(&ids, held.dims.vocab as u32).map_err(contents::own)?;
            Some((bytes, ids))
        }
        None => None,
    };
    check_generated_shortlist(&provenance, shortlist.as_ref().map(|(bytes, ids)| (bytes.as_slice(), ids.as_slice())))?;

    let (tensors, sections) = (art.tensors.len(), art.sections.len());
    let mut report = VerifyReport { tensors, unknown: held.unknown, sections, bytes_read: 0, sampled_tensors: 0, sampled_rows: 0 };
    sample_check(&art, &mut r, &params, shortlist.as_ref().map(|(_, ids)| ids.as_slice()), sources, drafter, &mut report)?;
    report.bytes_read = r.read;
    Ok(report)
}

fn sample_check(
    art: &Artifact,
    r: &mut Reader,
    params: &[u8],
    shortlist: Option<&[u32]>,
    sources: Option<&VerifySources>,
    drafter: Option<&Path>,
    rep: &mut VerifyReport,
) -> Result<(), FormatError> {
    let mut dims = Dims::from_params(params)?;
    let own = dims.dense.as_ref().and_then(|dd| dd.drafter.clone());
    let drafter = match (drafter, &own) {
        (None, _) => None,
        (Some(_), None) => return Err(FormatError::Inventory("the artifact has no drafter to compare with this one".into())),
        (Some(dir), Some(own)) => {
            let ck = Checkpoint::open(dir)?;
            if dflash::read(&dims, &ck)? != *own {
                return Err(FormatError::Invalid("META_PARAMS has another drafter than this checkpoint: convert it again".into()));
            }
            Some(ck)
        }
    };
    let ck = match sources.and_then(|s| s.checkpoint.as_ref()) {
        Some(p) => Some(Checkpoint::open(p)?),
        None => None,
    };
    // The parameters are the ones that the checkpoint's own file gives, and the sources are named as it names them.
    if let Some(ck) = &ck {
        // What the artifact says of its drafter, the model's checkpoint does not know.
        let (source, read) = match &own {
            Some(own) => dflash::attach(super::read_params(ck)?, own)?,
            None => super::read_params(ck)?,
        };
        same_params(params, &source)?;
        dims = read;
    }
    // Each source is what the converter would have taken for its tensor, by type and by shape: what follows reads the
    // rows that a tensor of this shape has.
    let mut planned = tensors(&dims, art.recipe(), shortlist.map(|s| s.len() as u64), ck.as_ref())?;
    if art.tensors.iter().any(|t| t.role().is_some_and(TensorRole::is_vision)) {
        planned.extend(super::vision::wanted(params, ck.as_ref())?);
    }
    let of: HashMap<&str, &Planned> = planned.iter().map(|p| (p.name.as_str(), p)).collect();
    let w25 = match sources.and_then(|s| s.w25.as_ref()) {
        Some(_) if art.recipe() != RecipeId::W25_INT4_MXFP8 => {
            return Err(FormatError::Inventory("the artifact has no W25 experts to compare with this file's".into()));
        }
        Some(p) => Some(super::open_w25(p, &dims)?),
        None => None,
    };
    let head = art.tensors.iter().find(|t| t.role == TensorRole::HeadInt4 as u16).cloned();
    let mismatch = |t: &TensorDesc, what: String| FormatError::Checksum(format!("{}: sampled dequantisation differs from the source ({what})", t.name));
    for (ti, t) in art.tensors.iter().enumerate() {
        // A tensor of a role that is not known may have the name of one that this artifact was made without.
        let Some(p) = of.get(t.name.as_str()).filter(|p| p.role as u16 == t.role) else { continue };
        let src = &p.src;
        // A drafter for a dense model comes from a checkpoint of its own.
        let ck = if own.is_some() && p.section == SecKey::Mtp { &drafter } else { &ck };
        let (n, k) = (t.shape[0] as usize, t.shape.get(1).copied().unwrap_or(1) as usize);
        let mut checked = 0;
        match (src, ck) {
            (Src::Raw(parts), Some(ck)) => {
                if let (Some(TensorFormat::RawE4M3), Some(n)) = (t.format(), dims.qwen4.as_ref().and_then(|c| c.ngram.as_ref())) {
                    let scale = qwen4::ngram_scale(ck, n)?;
                    if t.aux != scale.to_bits() as u64 {
                        return Err(mismatch(t, format!("the scale is {scale}, not {}", f32::from_bits(t.aux as u32))));
                    }
                }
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
                    // A row of every part among them: two parts may have changed places.
                    for row in sample_rows(n, k, ti as u64).into_iter().chain(first_rows(ck, parts)?) {
                        let got = r.at(t.offset + row as u64 * t.stride_bytes, t.stride_bytes)?;
                        if got != source_bytes(ck, parts, row)?.0 {
                            return Err(mismatch(t, format!("row {row}")));
                        }
                        checked += 1;
                    }
                }
            }
            (Src::Packed(_) | Src::PackedRows { .. }, Some(ck)) => {
                checked = check_packed(r, t, ck, src)?.map_err(|what| mismatch(t, what))?;
            }
            (Src::Widened(parts), Some(ck)) => {
                let values = parts.iter().map(|p| ck.read_f32(p)).collect::<Result<Vec<_>, _>>()?;
                if r.at(t.offset, t.bytes)? != raw::f32_bytes(&values.concat()) {
                    return Err(mismatch(t, "its values".into()));
                }
                checked = parts.len();
            }
            (Src::Centered(parts), Some(ck)) => {
                let mut w = Vec::new();
                for p in parts {
                    w.extend(ck.read_f32(p)?);
                }
                if r.at(t.offset, t.bytes)? != muse::centered(&w).0 {
                    return Err(mismatch(t, "1 + w".into()));
                }
                checked = parts.len();
            }
            (Src::NormedRows { part, eps }, Some(ck)) => {
                for row in sample_rows(n, k, ti as u64) {
                    let want = muse::normed_rows(&source_row(ck, std::slice::from_ref(part), row)?, k, *eps).0;
                    if r.at(t.offset + row as u64 * t.stride_bytes, t.stride_bytes)? != want {
                        return Err(mismatch(t, format!("row {row}")));
                    }
                    checked += 1;
                }
            }
            (Src::Qwen4(stored), Some(ck)) if t.format() != Some(TensorFormat::Int4G32T16) => {
                let format = t.format().ok_or_else(|| FormatError::Unsupported(format!("{}: format {}", t.name, t.format)))?;
                if r.at(t.offset, t.bytes)? != stored.raw(&qwen4::Weights::of(&dims, ck)?, format, t.dims())?.0 {
                    return Err(mismatch(t, "its values".into()));
                }
                checked = 1;
            }
            (Src::Int4(_) | Src::Int4Rope { .. } | Src::Qwen4(_), Some(ck)) => {
                let whole = match src {
                    Src::Qwen4(stored) => stored.read(&qwen4::Weights::of(&dims, ck)?, n)?,
                    _ => vec![],
                };
                for row in sample_rows(n, k, ti as u64) {
                    let w = match src {
                        Src::Int4(parts) => source_row(ck, parts, row)?,
                        Src::Int4Rope { parts, rope } => {
                            let (s, gain) = rope.source(row as u64);
                            source_row(ck, parts, s as usize)?.iter().map(|x| x * gain).collect()
                        }
                        Src::Qwen4(stored) => stored.arrange(&whole, [row], k),
                        _ => unreachable!(),
                    };
                    let q = int4::try_quantize(&w, 1, k)?;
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
                    let m = mxfp8::try_online(&source_row(ck, std::slice::from_ref(name), row)?, 1, k)?;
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
            (Src::Experts(form, prefix), Some(ck)) => {
                for e in [0, n / 2, n - 1] {
                    let record = qwen4::expert_record(ck, *form, prefix, dims.expert_geom(), e as u32)?;
                    let bytes = record.len() as u64;
                    if r.at(t.offset + e as u64 * bytes, bytes)? != record {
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
            // Derived from the parameters alone.
            (Src::RopeInvFreq, _) => {
                let (_, table) = dims.rope_table().ok_or_else(|| FormatError::Invalid(format!("{}: the model has no table of frequencies", t.name)))?;
                if r.at(t.offset, t.bytes)? != raw::f32_bytes(&table) {
                    return Err(mismatch(t, "inverse frequencies".into()));
                }
                checked = 1;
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
                    let want = if *src == Src::Q2Codes { codes } else { params };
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

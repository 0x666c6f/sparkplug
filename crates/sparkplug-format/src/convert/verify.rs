//! `convert --verify` (§8.2 step 5): check that the artifact holds exactly the tensors its own
//! parameters call for, re-read the whole file, check every CRC32C and BLAKE3 and all zero padding,
//! check `META_TOKTAB` against `META_TOKENIZER_JSON`, and re-derive a deterministic sample of every
//! tensor from its sources (exact equality: the converter is deterministic).
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::layouts::{int4_decode, mxfp8_decode, GroupMatrix};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, round_bf16};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};

use super::inventory::{drafter, tensors, Dims, Planned, Src};
use super::safetensors::Checkpoint;
use super::{muse, qwen4, tokenizer};
use crate::checksum::{blake3, crc32c_append};
use crate::finite::Scan;
use crate::formats::int4;
use crate::formats::w25::W25File;
use crate::formats::{fp8, mxfp4, mxfp8, not_finite, q2, raw};
use crate::header::{FLAG_HAS_Q2_SCREEN, FOOTER_BYTES};
use crate::reader::Artifact;
use crate::tables::SectionKind;
use crate::toktab::TokTab;
use crate::FormatError;

/// Optional sources for the sampled dequantisation check.
#[derive(Debug, Clone, Default)]
pub struct VerifySources {
    pub checkpoint: Option<PathBuf>,
    pub w25: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    pub tensors: usize,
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

/// The first value that is not finite in `b`, the bytes of `t` from its byte `at` on, by its place in
/// the tensor. `None` too in the formats whose groups share a scale: there a [`Scan`] says which byte.
fn poison(t: &TensorDesc, dims: &Dims, at: u64, b: &[u8]) -> Option<String> {
    let shape: Vec<u64> = t.dims().iter().map(|&x| x as u64).collect();
    let at_element = |width: usize, (i, v): (usize, f32)| not_finite(&t.name, &shape, at as usize / width + i, v);
    match t.format()? {
        TensorFormat::RawBf16 => raw::first_non_finite(b, 2).map(|found| at_element(2, found)),
        TensorFormat::RawF32 => raw::first_non_finite(b, 4).map(|found| at_element(4, found)),
        TensorFormat::RawE4M3 => fp8::first_nan(b).map(|i| at_element(1, (i, f32::NAN))),
        TensorFormat::Fp8B128 => fp8::first_not_finite(&t.name, dims.expert_geom(), t.stride_bytes, at, b),
        _ => None,
    }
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

/// The tensors that `art` has to hold: the converter's own list for its parameters and recipe.
///
/// Two things a conversion may leave out by choice, and the artifact says which it did. The Q2
/// screen is expected if the header's flag or a part of it is there; the draft head and its
/// shortlist if one of the two is, or if the provenance names a shortlist. And one thing no
/// conversion writes: the pair that a 3-tap drafter adds when it is grafted on, expected if a part
/// of it is there ([`drafter`]).
fn expected(art: &Artifact, dims: &Dims, provenance: &serde_json::Value) -> Result<Vec<Planned>, FormatError> {
    let first = |role: TensorRole| art.tensors.iter().find(|t| t.role == role as u16);
    let given = provenance["sources"]["shortlist"]["rows"].as_u64();
    let rows = first(TensorRole::MtpShortlistIds).or_else(|| first(TensorRole::MtpDraftHead)).map(|t| t.shape[0] as u64).or(given);
    let mut planned = tensors(dims, art.recipe(), rows, None)?;
    let parts = [TensorRole::HeadQ2Codes, TensorRole::HeadQ2Params];
    if art.header.flags & FLAG_HAS_Q2_SCREEN == 0 && parts.iter().all(|&r| first(r).is_none()) {
        planned.retain(|p| !parts.contains(&p.role));
    }
    let fusion = first(TensorRole::MtpFc3Tap);
    if dims.is_hybrid() && dims.has_mtp && fusion.or(first(TensorRole::MtpTaps)).is_some() {
        planned.extend(drafter(dims, fusion.and_then(|t| t.format()))?);
    }
    Ok(planned)
}

/// `art` holds the expected tensors, each as the converter lays it out, and no others. A reader that
/// only walks the tensors it finds takes an artifact with a block missing for a smaller model.
fn check_inventory(art: &Artifact, expected: &[Planned]) -> Result<(), FormatError> {
    let invalid = |m: String| Err(FormatError::Invalid(m));
    let present: HashSet<&str> = art.tensors.iter().map(|t| t.name.as_str()).collect();
    let missing: Vec<&str> = expected.iter().map(|p| p.name.as_str()).filter(|n| !present.contains(n)).collect();
    if let Some((first, rest)) = missing.split_first() {
        let more = match rest {
            [] => String::new(),
            [second] => format!(", and so is {second}"),
            _ => format!(", and {} more ({}, …)", rest.len(), rest[0]),
        };
        return invalid(format!("{first} is missing{more}: the {} model of its META_PARAMS needs it", art.arch().name()));
    }
    let mut expected: HashMap<&str, &Planned> = expected.iter().map(|p| (p.name.as_str(), p)).collect();
    for t in &art.tensors {
        match (expected.remove(t.name.as_str()), t.role()) {
            (Some(p), _) => {
                if let Some(d) = difference(art, t, p) {
                    return invalid(format!("{}: {d}", t.name));
                }
            }
            // Of a later version (§4.1).
            (None, None) => {}
            (None, Some(role)) => {
                return invalid(format!("{} ({role:?}, layer {:#x}) is a tensor the {} model does not have", t.name, t.layer, art.arch().name()))
            }
        }
    }
    Ok(())
}

/// The first field in which a descriptor differs from the converter's plan for it.
fn difference(art: &Artifact, t: &TensorDesc, p: &Planned) -> Option<String> {
    let role = |r: u16| TensorRole::from_u16(r).map_or(format!("{r:#06x}"), |r| format!("{r:?}"));
    let format = |f: u16| TensorFormat::from_u16(f).map_or(f.to_string(), |f| f.name().into());
    let place = |kind: Option<SectionKind>, index: u32| format!("{} {index}", kind.map_or("?", |k| k.name()));
    let section = &art.sections[t.section_index as usize];
    let (kind, index) = p.section.kind_and_index();
    // The scale of a table comes from the checkpoint; the reader has seen that it is one.
    let aux = if p.format == TensorFormat::RawE4M3 { t.aux } else { p.aux };
    let fields = [
        ("role", role(t.role), role(p.role as u16)),
        ("layer", format!("{:#x}", t.layer), format!("{:#x}", p.layer)),
        ("format", format(t.format), p.format.name().into()),
        ("shape", format!("{:?}", t.dims()), format!("{:?}", p.shape)),
        ("section", place(section.kind(), section.index), place(Some(kind), index)),
        ("bytes", t.bytes.to_string(), p.bytes.to_string()),
        ("stride", t.stride_bytes.to_string(), p.stride.to_string()),
        ("sub-offsets", format!("{:?}", t.sub_offsets), format!("{:?}", p.sub_offsets)),
        ("group", t.group.to_string(), p.group.to_string()),
        ("rows per tile", t.tile_rows.to_string(), p.tile_rows.to_string()),
        ("aux", format!("{:#x}", t.aux), format!("{aux:#x}")),
    ];
    fields.into_iter().find(|(_, got, want)| got != want).map(|(what, got, want)| format!("{what} {got}, this model's is {want}"))
}

/// Verifies an artifact. With `sources`, also re-derives a sample of every tensor.
pub fn verify(path: &Path, sources: Option<&VerifySources>) -> Result<VerifyReport, FormatError> {
    let (art, file) = Artifact::open(path)?;
    let h = art.header.clone();
    let mut r = Reader { f: &file, path, read: 0 };
    let meta = |r: &mut Reader, k: SectionKind| -> Result<Vec<u8>, FormatError> {
        let s = art.sections.iter().find(|s| s.kind() == Some(k)).ok_or_else(|| FormatError::Invalid(format!("{} is missing", k.name())))?;
        r.at(s.offset, s.bytes)
    };
    let params = meta(&mut r, SectionKind::MetaParams)?;
    let provenance: serde_json::Value =
        serde_json::from_slice(&meta(&mut r, SectionKind::MetaProvenance)?).map_err(|e| FormatError::Invalid(format!("META_PROVENANCE: {e}")))?;
    let dims = Dims::from_params(&params)?;
    check_inventory(&art, &expected(&art, &dims, &provenance)?)?;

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
            let (mut crc, mut done, mut found) = (0u32, 0, None);
            let mut scan = Scan::new(t.format(), t.bytes, t.stride_bytes, &t.sub_offsets);
            r.stream(t.offset, t.bytes, &mut |b| {
                crc = crc32c_append(crc, b);
                hasher.update(b);
                scan.feed(b);
                if let (None, Some(what)) = (&found, scan.found()) {
                    found = poison(t, &dims, done, b).or_else(|| Some(format!("{}: {what}", t.name)));
                }
                done += b.len() as u64;
            })?;
            if crc != t.crc32c {
                return Err(bad(format!("tensor {} CRC32C", t.name)));
            }
            if let Some(why) = found {
                return Err(FormatError::Invalid(why));
            }
            cur = t.offset + t.bytes;
        }
        if cur < s.offset + s.bytes {
            let tail = r.at(cur, s.offset + s.bytes - cur)?;
            hasher.update(&tail);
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

    // META_TOKTAB against META_TOKENIZER_JSON, and the tokenizer against the model.
    let (json, stored) = (meta(&mut r, SectionKind::MetaTokenizerJson)?, meta(&mut r, SectionKind::MetaTokTab)?);
    let tab = TokTab::from_json(&json)?;
    if tab.encode() != stored {
        return Err(FormatError::Invalid("META_TOKTAB does not match META_TOKENIZER_JSON".into()));
    }
    if let Some(why) = tokenizer::misfit(&tab, &dims, &params) {
        return Err(FormatError::Invalid(format!("META_TOKENIZER_JSON is not this model's tokenizer: {why}")));
    }

    // Shortlist rules hold regardless of sources.
    let shortlist = match art.tensors.iter().find(|t| t.role == TensorRole::MtpShortlistIds as u16) {
        Some(t) => {
            let ids: Vec<u32> = r.at(t.offset, t.bytes)?.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            if ids.windows(2).any(|w| w[0] >= w[1]) {
                return Err(FormatError::Invalid("shortlist is not strictly increasing".into()));
            }
            Some(ids)
        }
        None => None,
    };

    let mut report = VerifyReport { tensors: art.tensors.len(), sections: art.sections.len(), bytes_read: 0, sampled_tensors: 0, sampled_rows: 0 };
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
    let mut dims = Dims::from_params(params)?;
    let ck = match sources.and_then(|s| s.checkpoint.as_ref()) {
        Some(p) => Some(Checkpoint::open(p)?),
        None => None,
    };
    // The sources of an artifact with canonical parameters are named as the checkpoint at hand names
    // them, and the parameters are the ones the checkpoint's own file gives.
    if let (false, Some(ck)) = (dims.is_hybrid(), &ck) {
        let (source, read) = super::read_params(ck)?;
        same_params(params, &source)?;
        dims = read;
    }
    let planned = tensors(&dims, art.recipe(), shortlist.map(|s| s.len() as u64), None)?;
    let src_of: HashMap<&str, &Src> = planned.iter().map(|p| (p.name.as_str(), &p.src)).collect();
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
            (Src::Fp8(prefix), Some(ck)) => {
                for e in [0, n / 2, n - 1] {
                    let record = fp8::assemble(dims.expert_geom(), |part| ck.read(&format!("{prefix}.{e}.{part}")))?;
                    if r.at(t.offset + e as u64 * t.stride_bytes, t.stride_bytes)? != record {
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

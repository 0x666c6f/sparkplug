//! Transform + write (§8.2 step 3), seal (step 4) and publish (step 6). Workers `pwrite` each tensor
//! at its planned offset into a sparse temporary file; the header is written last, after the footer
//! and `fsync`. The file takes the output's name only once it has verified ([`Staged`]).
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use sparkplug_core::weights::{TensorFormat, TensorRole};
use sparkplug_core::{ArchId, RecipeId};

use super::dense;
use super::inventory::{Planned, SecKey, Src};
use super::plan::Plan;
use super::safetensors::Checkpoint;
use super::staged;
use super::verify::{verify_with_drafter, VerifyReport, VerifySources};
use super::{muse, muse_packed, prepare, qwen4, ConvertOptions, Inputs};
use crate::checksum::{blake3, blake3_update, crc32c, crc32c_append, hex};
use crate::finite::Scan;
use crate::formats::int4::{self, Int4Matrix};
use crate::formats::{mxfp4, mxfp8, packed_int4, q2, raw};
use crate::header::*;
use crate::pagecache;
use crate::tables::{encode_tensor, SectionEntry, SectionKind, SECTION_HOT, SECTION_OPTIONAL};
use crate::FormatError;

#[derive(Debug, Clone)]
pub struct ConvertReport {
    pub output: PathBuf,
    pub file_bytes: u64,
    pub tensors: usize,
    pub lossless_tensors: usize,
    pub payload_blake3: [u8; 32],
    pub verify: Option<VerifyReport>,
}

#[derive(Debug, Clone, Copy)]
struct Written {
    crc: u32,
    lossless: bool,
    max_abs_err: f32,
}

/// What the head-derived tensors (Q2 screen, draft head) are built from, computed once up front.
struct HeadDerived {
    head: Int4Matrix,
    q2: Option<(Vec<u8>, Vec<u8>)>,
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> FormatError + '_ {
    move |e| FormatError::io(path.display(), e)
}

fn read_stack_f32(inp: &Inputs, parts: &[String]) -> Result<Vec<f32>, FormatError> {
    // A single part is not copied: of a large model's head, a copy takes 4 GB.
    let mut w = Vec::new();
    for p in parts {
        let part = inp.ckpt.read_f32(p)?;
        if w.is_empty() {
            w = part;
        } else {
            w.extend(part);
        }
    }
    Ok(w)
}

/// The record of a tensor whose stored values were compared with the source. An error that is not
/// finite is a finite weight that its format cannot hold.
fn measured(t: &Planned, crc: u32, lossless: bool, max_abs_err: f32) -> Result<Written, FormatError> {
    if !max_abs_err.is_finite() {
        return Err(FormatError::Inventory(format!("{}: a weight is too large for {}", t.name, t.format.name())));
    }
    Ok(Written { crc, lossless, max_abs_err })
}

/// Refuses values that were computed from finite ones and are not finite themselves: the format holds less than the
/// source.
fn check_computed(t: &Planned, bytes: &[u8]) -> Result<(), FormatError> {
    let mut scan = Scan::new(Some(t.format), t.bytes, t.stride, &t.sub_offsets);
    scan.feed(bytes);
    match scan.found() {
        Some(what) => Err(FormatError::Inventory(format!("{}: a value is too large for {} ({what})", t.name, t.format.name()))),
        None => Ok(()),
    }
}

pub(crate) fn select_rows(head: &Int4Matrix, ids: &[u32]) -> Int4Matrix {
    let (k, g) = (head.k, head.k / 32);
    let mut m = Int4Matrix { n: ids.len(), k, codes: Vec::new(), zp: Vec::new(), scale: Vec::new(), clipped: Vec::new() };
    for &r in ids {
        let r = r as usize;
        m.codes.extend_from_slice(&head.codes[r * k..(r + 1) * k]);
        m.zp.extend_from_slice(&head.zp[r * g..(r + 1) * g]);
        m.scale.extend_from_slice(&head.scale[r * g..(r + 1) * g]);
        m.clipped.extend_from_slice(&head.clipped[r * g..(r + 1) * g]);
    }
    m
}

fn put(file: &File, path: &Path, t: &Planned, bytes: &[u8]) -> Result<u32, FormatError> {
    put_all(file, path, t, std::iter::once(Ok(bytes)))
}

/// Writes a tensor piece by piece (all of an n-gram table are 20 GB) and returns its CRC32C.
fn put_all<B: AsRef<[u8]>>(file: &File, path: &Path, t: &Planned, pieces: impl Iterator<Item = Result<B, FormatError>>) -> Result<u32, FormatError> {
    let (mut crc, mut done) = (0u32, 0u64);
    for piece in pieces {
        let piece = piece?;
        let b = piece.as_ref();
        // What would not fit belongs to the next tensor's place.
        if done + b.len() as u64 <= t.bytes {
            file.write_all_at(b, t.offset + done).map_err(io(path))?;
        }
        crc = crc32c_append(crc, b);
        done += b.len() as u64;
    }
    if done != t.bytes {
        return Err(FormatError::Inventory(format!("{}: produced {done} bytes, planned {}", t.name, t.bytes)));
    }
    Ok(crc)
}

/// Rows of a release's codes that are converted at a time: at most 17 MB of a drafter's widest matrix.
const PACKED_ROWS: usize = 1024;

/// The rows of the modules `parts`, as `pack` lays them out.
fn packed_pieces<'a>(
    ck: &'a Checkpoint,
    parts: &'a [String],
    n: usize,
    pack: impl Fn(&packed_int4::Rows) -> Vec<u8> + 'a,
) -> impl Iterator<Item = Result<Vec<u8>, FormatError>> + 'a {
    let rows = move |first: usize| muse_packed::read(ck, parts, first as u64, PACKED_ROWS.min(n - first) as u64);
    (0..n).step_by(PACKED_ROWS).map(move |first| rows(first).map(|m| pack(&m)))
}

fn write_tensor(t: &Planned, inp: &Inputs, hd: Option<&HeadDerived>, file: &File, path: &Path) -> Result<Written, FormatError> {
    let exact = |crc| Ok(Written { crc, lossless: true, max_abs_err: 0.0 });
    let (n, k) = (t.shape[0] as usize, t.shape.get(1).copied().unwrap_or(0) as usize);
    let quantized = |w: &[f32]| -> Result<Written, FormatError> {
        let m = int4::try_quantize(w, n, k)?;
        let err = int4::max_abs_err(&m, w);
        measured(t, put(file, path, t, &int4::pack(&m))?, err == 0.0, err)
    };
    match &t.src {
        Src::Raw(parts) => exact(put_all(file, path, t, parts.iter().map(|p| inp.source_of(t).read_finite(p)))?),
        Src::Packed(parts) => exact(put_all(file, path, t, packed_pieces(inp.source_of(t), parts, n, packed_int4::pack_tiles))?),
        Src::PackedRows { part, eps } => {
            let table = std::slice::from_ref(part);
            exact(put_all(file, path, t, packed_pieces(inp.source_of(t), table, n, |m| packed_int4::pack_rows(m, *eps)))?)
        }
        Src::Widened(parts) => {
            let values = parts.iter().map(|p| inp.source_of(t).read_f32(p)).collect::<Result<Vec<_>, _>>()?;
            exact(put(file, path, t, &raw::f32_bytes(&values.concat()))?)
        }
        Src::Int4(parts) => {
            let w = read_stack_f32(inp, parts)?;
            match hd {
                Some(h) if t.role == TensorRole::HeadInt4 => {
                    let err = int4::max_abs_err(&h.head, &w);
                    measured(t, put(file, path, t, &int4::pack(&h.head))?, err == 0.0, err)
                }
                _ => quantized(&w),
            }
        }
        Src::Int4Rope { parts, rope } => quantized(&rope.apply(&read_stack_f32(inp, parts)?, k)),
        Src::Qwen4(stored) => {
            let weights = qwen4::Weights::of(&inp.dims, &inp.ckpt)?;
            if t.format == TensorFormat::Int4G32T16 {
                return quantized(&stored.arrange(&stored.read(&weights, n)?, 0..n, k));
            }
            let (b, err) = stored.raw(&weights, t.format, &t.shape)?;
            measured(t, put(file, path, t, &b)?, err == 0.0, err)
        }
        Src::RopeInvFreq => {
            let (_, table) = inp.dims.rope_table().ok_or_else(|| FormatError::Invalid("RoPE frequencies of a model that has no table of them".into()))?;
            exact(put(file, path, t, &raw::f32_bytes(&table))?)
        }
        Src::Centered(parts) => {
            let (b, err) = muse::centered(&read_stack_f32(inp, parts)?);
            measured(t, put(file, path, t, &b)?, err == 0.0, err)
        }
        Src::NormedRows { part, eps } => {
            let (b, err) = muse::normed_rows(&inp.ckpt.read_f32(part)?, k, *eps);
            measured(t, put(file, path, t, &b)?, err == 0.0, err)
        }
        Src::DraftHead => {
            let h = hd.ok_or_else(|| FormatError::Invalid("draft head without the LM head".into()))?;
            let ids = inp.shortlist.as_ref().ok_or_else(|| FormatError::Inventory("draft head without a shortlist".into()))?;
            let crc = put(file, path, t, &int4::pack(&select_rows(&h.head, ids)))?;
            Ok(Written { crc, lossless: false, max_abs_err: f32::NAN })
        }
        Src::Mxfp8Scaled(bases) => {
            let w = read_stack_f32(inp, &bases.iter().map(|b| format!("{b}.weight")).collect::<Vec<_>>())?;
            let s = read_stack_f32(inp, &bases.iter().map(|b| format!("{b}.qscale_weight")).collect::<Vec<_>>())?;
            let m = mxfp8::from_checkpoint(&w, &s, n, k).map_err(|e| FormatError::Inventory(format!("{}: {e}", t.name)))?;
            measured(t, put(file, path, t, &mxfp8::pack(&m))?, m.lossless, m.max_abs_err)
        }
        Src::Mxfp8Online(name) => {
            let w = inp.ckpt.read_f32(name)?;
            let m = mxfp8::try_online(&w, n, k)?;
            measured(t, put(file, path, t, &mxfp8::pack(&m))?, m.lossless, m.max_abs_err)
        }
        Src::W25(layer) => {
            let w25 = inp.w25.as_ref().ok_or_else(|| FormatError::Inventory("W25 experts without --w25".into()))?;
            w25.check_bitwidths(*layer)?;
            let rec = w25.header.record_bytes();
            let experts = t.shape[0] as u64;
            let per = (64u64 << 20).div_ceil(rec).clamp(1, experts);
            let mut crc = 0u32;
            let mut e = 0;
            while e < experts {
                let cnt = per.min(experts - e);
                let mut buf = vec![0u8; (cnt * rec) as usize];
                w25.read_records(*layer, e, &mut buf)?;
                w25.check_scales(*layer, e, &buf)?;
                file.write_all_at(&buf, t.offset + e * rec).map_err(io(path))?;
                crc = crc32c_append(crc, &buf);
                e += cnt;
            }
            exact(crc)
        }
        Src::Mxfp4(prefix) => {
            let g = inp.dims.expert_geom();
            let mut crc = 0u32;
            for e in 0..t.shape[0] as u64 {
                let x = format!("{prefix}.experts.{e}");
                let mut rec = Vec::with_capacity(t.stride as usize);
                let r = |s: &str| inp.ckpt.read(&format!("{x}.{s}"));
                mxfp4::assemble(g, &r("w1.weight")?, &r("w1.weight_scale")?, &r("w2.weight")?, &r("w2.weight_scale")?, &mut rec).map_err(|e| match e {
                    FormatError::Inventory(m) => FormatError::Inventory(format!("{x}.{m}")),
                    e => e,
                })?;
                file.write_all_at(&rec, t.offset + e * t.stride).map_err(io(path))?;
                crc = crc32c_append(crc, &rec);
            }
            exact(crc)
        }
        Src::Experts(form, prefix) => {
            let g = inp.dims.expert_geom();
            let record = |e: u32| qwen4::expert_record(&inp.ckpt, *form, prefix, g, e);
            exact(put_all(file, path, t, (0..t.shape[0]).map(record))?)
        }
        Src::Q2Codes | Src::Q2Params => {
            let (codes, params) = hd.and_then(|h| h.q2.as_ref()).ok_or_else(|| FormatError::Invalid("Q2 screen without the LM head".into()))?;
            let b = if t.src == Src::Q2Codes { codes } else { params };
            check_computed(t, b)?;
            Ok(Written { crc: put(file, path, t, b)?, lossless: false, max_abs_err: f32::NAN })
        }
        Src::Shortlist => {
            let ids = inp.shortlist.as_ref().ok_or_else(|| FormatError::Inventory("shortlist tensor without --shortlist".into()))?;
            exact(put(file, path, t, &raw::u32_bytes(ids))?)
        }
    }
}

fn hash_range(file: &File, path: &Path, off: u64, len: u64) -> Result<[u8; 32], FormatError> {
    let mut h = blake3::Hasher::new();
    pagecache::stream(file, (off, len), pagecache::CHUNK, &mut Default::default(), &mut |b| blake3_update(&mut h, b)).map_err(io(path))?;
    Ok(*h.finalize().as_bytes())
}

/// The length of a file and its BLAKE3 in hexadecimal digits.
type Digest = (u64, String);

pub(super) fn hash_file(path: &Path) -> Result<Digest, FormatError> {
    let f = File::open(path).map_err(io(path))?;
    let len = f.metadata().map_err(io(path))?.len();
    Ok((len, hex(&hash_range(&f, path, 0, len)?)))
}

/// The least and the most that `META_PROVENANCE` can take, before a tensor is converted or a source is hashed.
/// Its place is in front of the payload, so that it cannot be found too small once the payload is written.
pub(super) fn provenance_sizes(opts: &ConvertOptions, inp: &Inputs, plan: &Plan) -> Result<[u64; 2], FormatError> {
    let size = |bytes: u64, lossless: bool| {
        let written = vec![Written { crc: 0, lossless, max_abs_err: f32::NAN }; plan.tensors.len()];
        Ok(provenance(opts, inp, plan, &written, &|_| Ok((bytes, hex(&[0; 32]))))?.len() as u64)
    };
    // An error is `null` here. As a number it has up to 24 characters.
    Ok([size(0, true)?, size(u64::MAX, false)? + 20 * plan.tensors.len() as u64])
}

/// The record of what went into the artifact (§5.4).
fn provenance(
    opts: &ConvertOptions,
    inp: &Inputs,
    plan: &Plan,
    written: &[Written],
    hash_file: &dyn Fn(&Path) -> Result<Digest, FormatError>,
) -> Result<Vec<u8>, FormatError> {
    let named = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
    let checkpoint = |dir: &Path, ck: &Checkpoint| -> Result<serde_json::Value, FormatError> {
        let mut shards = Vec::new();
        for s in &ck.shards {
            let (bytes, b3) = hash_file(&s.path)?;
            shards.push(serde_json::json!({"name": named(&s.path), "bytes": bytes, "blake3": b3}));
        }
        Ok(serde_json::json!({"dir_name": named(dir), "shards": shards}))
    };
    let mut sources = serde_json::json!({"checkpoint": checkpoint(&opts.checkpoint, &inp.ckpt)?});
    if let (Some(ck), Some(dir)) = (&inp.drafter, &opts.drafter) {
        sources["drafter"] = checkpoint(dir, ck)?;
    }
    if let (Some(w), Some(p)) = (&inp.w25, &opts.w25) {
        let (bytes, b3) = hash_file(p)?;
        sources["w25"] = serde_json::json!({"magic": "CHW25V01", "bytes": bytes, "blake3": b3, "wht64_sign_mask": format!("{:#018x}", w.header.sign_mask)});
    }
    if let (Some(ids), Some(p)) = (&inp.shortlist, &opts.shortlist) {
        sources["shortlist"] = serde_json::json!({"rows": ids.len(), "blake3": hash_file(p)?.1});
    } else if let Some(ids) = &inp.shortlist {
        sources["shortlist"] = serde_json::json!({
            "method": "first", "version": 1, "rows": ids.len(), "ids_le_blake3": hex(&blake3(&raw::u32_bytes(ids))),
        });
    }
    let mut notes: Vec<String> = Vec::new();
    if let Some(dd) = &plan.dims.dense {
        notes.push(match dd.layout {
            dense::SourceLayout::Consolidated => "q and k rows of each head permuted from interleaved RoPE pairs to rotate-half".into(),
            dense::SourceLayout::Hf | dense::SourceLayout::MuseGlimmer | dense::SourceLayout::MusePacked => "rotate-half RoPE rows as in the source".into(),
        });
        let gain = dd.rope_rows().gain;
        if gain != 1.0 {
            notes.push(format!("q and k rows multiplied by YaRN's attention factor {gain}"));
        }
        if plan.recipe == RecipeId::PACKED_INT4 {
            notes.push("every matrix in the 4-bit codes, scales and offsets of the source, in the order kernels read them: nothing was quantized".into());
            notes.push("the weights of the norms as in the source: those of the layers are around zero, and the model adds one".into());
            notes.push(format!("the reciprocal RMS (epsilon {}) of each embedding row after its codes: the model multiplies the row by it", dd.norm_eps));
        } else if dd.block.is_some() {
            notes.push("norm weights stored as 1 + w; the source has w".into());
            notes.push(format!("embedding rows divided by their RMS (epsilon {}), as the model does after looking one up", dd.norm_eps));
        }
    }
    if plan.dims.qwen4.is_some() {
        notes.push(match plan.recipe {
            RecipeId::NVFP4 => "routed experts in the NVFP4 codes and with the scales of the source, those of the draft layer in its BF16; its scales of activations are kept, and nothing applies them; n-gram table in its FP8 codes".into(),
            _ => "routed experts and n-gram table in the FP8 codes and with the scales of the source".to_string(),
        });
        notes.push("norm weights stored as 1 + w; the source has w, but for the norm of the recurrent mixer's output, which is as it was".into());
        notes.push("the rows of a gated residual's outer matrix by element, then stream".into());
        notes.push(match plan.recipe {
            RecipeId::FP8 | RecipeId::NVFP4 => "every other matrix in the BF16 of the source: nothing was quantized".into(),
            _ => "the rank of a gated residual filled up with zeros to a multiple of 32".to_string(),
        });
        notes.push("q and k rows of each head, and the elements of their norms, permuted so that a whole head turns, a part of it by nothing".into());
    }
    notes.extend(plan.left_out.iter().map(|l| l.to_string()));
    let per_tensor: Vec<_> = plan
        .tensors
        .iter()
        .zip(written)
        .map(|(t, w)| {
            let err = if w.max_abs_err.is_finite() { serde_json::json!(w.max_abs_err) } else { serde_json::Value::Null };
            serde_json::json!({"name": t.name, "lossless_from_source": w.lossless, "max_abs_requant_error": err})
        })
        .collect();
    // What the converter did to a weight, where the recipe has it do something.
    let quantization = match plan.recipe {
        RecipeId::FP8 | RecipeId::NVFP4 | RecipeId::PACKED_INT4 => serde_json::json!({}),
        _ => serde_json::json!({
            "int4": {"group": 32, "asymmetric": true, "mse_clip": true, "shrinks": int4::SHRINKS},
            "mxfp8": {"group": 32, "scale": "ue8m0"}
        }),
    };
    let v = serde_json::json!({
        "converter": {"name": "sparkplug", "version": env!("CARGO_PKG_VERSION"), "git_sha": opts.git_sha},
        "arch": plan.dims.arch.name(),
        "recipe": plan.recipe.name(),
        "sources": sources,
        "quantization": quantization,
        "per_tensor": per_tensor,
        "weights_license": match plan.dims.arch {
            ArchId::NEMOCHONK_NANO => "Mistral 5 Ecosystem Open-Weight License",
            a if a.is_test_fixture() => "test fixture (synthetic)",
            _ => "the source checkpoint's own (see its model card)",
        },
        "notes": notes,
    });
    serde_json::to_vec(&v).map_err(|e| FormatError::Invalid(e.to_string()))
}

pub(crate) fn section_flags(key: SecKey) -> u32 {
    match key {
        SecKey::Trunk | SecKey::Head => SECTION_HOT,
        SecKey::Mtp => SECTION_HOT | SECTION_OPTIONAL,
        SecKey::Embed | SecKey::Experts(_) | SecKey::Ngram => 0,
        SecKey::Vision => SECTION_OPTIONAL,
    }
}

/// A converted and sealed artifact, still under a temporary name beside its output. [`verify`] it,
/// then [`publish`] it; dropped before that it is removed, and the output is what it was.
///
/// [`verify`]: Staged::verify
/// [`publish`]: Staged::publish
pub struct Staged {
    file: staged::Staged,
    force: bool,
    threads: Option<usize>,
    sources: VerifySources,
    drafter: Option<PathBuf>,
    report: ConvertReport,
}

impl Staged {
    /// Where the artifact is until it is published.
    pub fn path(&self) -> &Path {
        self.file.path()
    }

    /// Verifies the artifact against its sources (§8.2 step 5), with the threads of the conversion.
    pub fn verify(&mut self) -> Result<(), FormatError> {
        let (path, sources, drafter) = (self.file.path(), Some(&self.sources), self.drafter.as_deref());
        self.report.verify = Some(pool(self.threads)?.install(|| verify_with_drafter(path, sources, drafter))?);
        Ok(())
    }

    /// Gives the artifact the output's name, atomically (§8.2 step 6). Whatever has that name by
    /// now is replaced only with `force`, and only by an artifact that verified.
    pub fn publish(self) -> Result<ConvertReport, FormatError> {
        let verified = self.report.verify.is_some();
        may_write(&self.report.output, self.force, verified)?;
        self.file.publish(verified)?;
        Ok(self.report)
    }
}

/// Whether an artifact may take the name `out`.
fn may_write(out: &Path, force: bool, verified: bool) -> Result<(), FormatError> {
    let refuse = |why: &str| Err(FormatError::Io(format!("{} exists ({why})", out.display())));
    match (staged::taken(out)?, force, verified) {
        (true, false, _) => refuse("use --force to overwrite"),
        (true, true, false) => refuse("only an artifact that has verified replaces it: convert without --no-verify, or to another file"),
        _ => Ok(()),
    }
}

/// Converts a checkpoint into a `.splug` artifact (§8.2), verified unless disabled. On any failure
/// the output is what it was: absent, or the artifact it held.
pub fn convert(opts: &ConvertOptions) -> Result<ConvertReport, FormatError> {
    let mut staged = stage(opts)?;
    if opts.verify {
        staged.verify()?;
    }
    staged.publish()
}

/// The threads of a conversion: as many as asked for, else one per processor.
fn pool(threads: Option<usize>) -> Result<rayon::ThreadPool, FormatError> {
    let named = rayon::ThreadPoolBuilder::new().num_threads(threads.unwrap_or(0)).thread_name(|i| format!("convert-{i}"));
    named.build().map_err(|e| FormatError::Io(e.to_string()))
}

/// Steps 1 to 4 of §8.2: the sealed artifact, under a temporary name.
pub fn stage(opts: &ConvertOptions) -> Result<Staged, FormatError> {
    stage_with_plan(opts, |_| {})
}

/// Like [`stage`], reporting the checked plan before creating any output file.
pub fn stage_with_plan(opts: &ConvertOptions, report: impl FnOnce(&Plan)) -> Result<Staged, FormatError> {
    if opts.output.extension().and_then(|e| e.to_str()) != Some("splug") {
        return Err(FormatError::Invalid(format!("output {} must end in .splug", opts.output.display())));
    }
    // Asked again when the artifact is published; minutes of work earlier, here.
    may_write(&opts.output, opts.force, opts.verify)?;
    let (inp, plan) = prepare(opts, false)?;
    report(&plan);
    let pool = pool(opts.threads)?;
    let (staged, file) = staged::Staged::create(&opts.output, opts.force)?;
    let tmp = staged.path().to_path_buf();
    // Sparse preallocation: every byte not written is a zero (padding is zero by construction).
    file.set_len(plan.file_bytes).map_err(io(&tmp))?;

    let needs_head = plan.tensors.iter().any(|t| matches!(t.src, Src::DraftHead | Src::Q2Codes | Src::Q2Params));
    // The head's own source: `output.weight`, `lm_head.weight`, or the embeddings when tied.
    let head_src = plan.tensors.iter().find_map(|t| match (&t.src, t.role) {
        (Src::Int4(parts), TensorRole::HeadInt4) => Some(parts.clone()),
        _ => None,
    });
    let hd = match (needs_head, head_src) {
        (false, _) => None,
        (true, None) => return Err(FormatError::Invalid("head-derived tensors without an INT4 LM head".into())),
        (true, Some(parts)) => Some(pool.install(|| -> Result<HeadDerived, FormatError> {
            let (d, v) = (plan.dims.d as usize, plan.dims.vocab as usize);
            let w = read_stack_f32(&inp, &parts)?;
            let head = int4::try_quantize(&w, v, d)?;
            let q2 = plan.tensors.iter().any(|t| t.src == Src::Q2Codes).then(|| q2::build(&head));
            Ok(HeadDerived { head, q2 })
        })?),
    };
    let written: Vec<Written> = pool.install(|| plan.tensors.par_iter().map(|t| write_tensor(t, &inp, hd.as_ref(), &file, &tmp)).collect::<Result<_, _>>())?;
    drop(hd);
    if opts.crash_before_seal {
        staged.leave();
        return Err(FormatError::Io(format!("simulated crash before seal; {} left unsealed", tmp.display())));
    }
    let payload_blake3 = pool.install(|| seal(opts, &inp, &plan, &written, &file, &tmp))?;
    if opts.damage_before_verify {
        damage(&file, &tmp, &plan)?;
    }
    let report = ConvertReport {
        output: opts.output.clone(),
        file_bytes: plan.file_bytes,
        tensors: plan.tensors.len(),
        lossless_tensors: written.iter().filter(|w| w.lossless).count(),
        payload_blake3,
        verify: None,
    };
    // A recipe that leaves the W25 file alone leaves nothing to compare with it.
    let sources = VerifySources { checkpoint: Some(opts.checkpoint.clone()), w25: opts.w25.clone().filter(|_| inp.w25.is_some()) };
    Ok(Staged { file: staged, force: opts.force, threads: opts.threads, sources, drafter: opts.drafter.clone(), report })
}

/// [`ConvertOptions::damage_before_verify`]: the first payload byte, flipped.
fn damage(file: &File, path: &Path, plan: &Plan) -> Result<(), FormatError> {
    let mut b = [0u8];
    file.read_exact_at(&mut b, plan.payload_offset).map_err(io(path))?;
    file.write_all_at(&[b[0] ^ 1], plan.payload_offset).map_err(io(path))
}

fn seal(opts: &ConvertOptions, inp: &Inputs, plan: &Plan, written: &[Written], file: &File, path: &Path) -> Result<[u8; 32], FormatError> {
    let page = ALIGN_TENSOR;
    let prov = provenance(opts, inp, plan, written, &hash_file)?;
    if prov.len() as u64 > plan.provenance_capacity {
        return Err(FormatError::Invalid(format!("META_PROVENANCE is {} bytes; capacity {}", prov.len(), plan.provenance_capacity)));
    }
    let toktab = inp.toktab.encode();
    let mut index = vec![0u8; (plan.payload_offset - page) as usize];
    let at = |off: u64| (off - page) as usize;

    // Section table: metadata blobs, then payload sections with their BLAKE3.
    let mut entries = Vec::new();
    let mut digests = Vec::new();
    for s in &plan.sections {
        let entry = match s.kind {
            SectionKind::MetaParams | SectionKind::MetaTokenizerJson | SectionKind::MetaTokTab | SectionKind::MetaProvenance => {
                let blob: &[u8] = match s.kind {
                    SectionKind::MetaParams => &inp.params,
                    SectionKind::MetaTokenizerJson => &inp.tokenizer_json,
                    SectionKind::MetaTokTab => &toktab,
                    _ => &prov,
                };
                index[at(s.offset)..at(s.offset) + blob.len()].copy_from_slice(blob);
                SectionEntry { kind: s.kind as u32, index: 0, offset: s.offset, bytes: blob.len() as u64, crc32c: crc32c(blob), flags: 0, blake3: blake3(blob) }
            }
            _ => {
                let d = hash_range(file, path, s.offset, s.bytes)?;
                digests.extend_from_slice(&d);
                SectionEntry {
                    kind: s.kind as u32,
                    index: s.index,
                    offset: s.offset,
                    bytes: s.bytes,
                    crc32c: 0,
                    flags: section_flags(s.key.unwrap()),
                    blake3: d,
                }
            }
        };
        entries.push(entry);
    }
    for (i, e) in entries.iter().enumerate() {
        let o = at(plan.section_table_offset) + 64 * i;
        index[o..o + 64].copy_from_slice(&e.encode());
    }
    // Tensor and string tables.
    let mut name_off = 0usize;
    for (i, (t, w)) in plan.tensors.iter().zip(written).enumerate() {
        let desc = sparkplug_core::weights::TensorDesc {
            name: t.name.clone(),
            role: t.role as u16,
            layer: t.layer,
            format: t.format as u16,
            section_index: plan.section_index(t.section) as u16,
            rank: t.shape.len() as u16,
            offset: t.offset,
            bytes: t.bytes,
            shape: std::array::from_fn(|j| t.shape.get(j).copied().unwrap_or(0)),
            group: t.group,
            tile_rows: t.tile_rows,
            stride_bytes: t.stride,
            sub_offsets: t.sub_offsets,
            aux: t.aux,
            crc32c: w.crc,
            flags: w.lossless as u32,
        };
        let o = at(plan.tensor_table_offset) + 128 * i;
        index[o..o + 128].copy_from_slice(&encode_tensor(&desc, name_off as u32));
        let so = at(plan.string_table_offset) + name_off;
        index[so..so + t.name.len()].copy_from_slice(t.name.as_bytes());
        name_off += t.name.len() + 1;
    }
    let payload_blake3 = blake3(&digests);
    let index_blake3 = blake3(&index);
    file.write_all_at(&index, page).map_err(io(path))?;

    let mut flags = FLAG_HAS_TOKTAB;
    if plan.tensors.iter().any(|t| t.section == SecKey::Mtp) {
        flags |= FLAG_HAS_MTP;
    }
    if plan.tensors.iter().any(|t| t.src == Src::Q2Codes) {
        flags |= FLAG_HAS_Q2_SCREEN;
    }
    if plan.tensors.iter().any(|t| t.section == SecKey::Vision) {
        flags |= FLAG_HAS_VISION;
    }
    if opts.reproducible {
        flags |= FLAG_REPRODUCIBLE;
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let uuid: [u8; 16] = if opts.reproducible {
        payload_blake3[..16].try_into().unwrap()
    } else {
        let mut seed = payload_blake3.to_vec();
        seed.extend_from_slice(&now.as_nanos().to_le_bytes());
        seed.extend_from_slice(&std::process::id().to_le_bytes());
        blake3(&seed)[..16].try_into().unwrap()
    };
    let header = FileHeader {
        version_major: VERSION_MAJOR,
        version_minor: VERSION_MINOR,
        file_bytes: plan.file_bytes,
        flags,
        arch_id: plan.dims.arch.0,
        recipe_id: plan.recipe.0,
        section_table_offset: plan.section_table_offset,
        section_count: plan.sections.len() as u32,
        tensor_table_offset: plan.tensor_table_offset,
        tensor_count: plan.tensors.len() as u32,
        string_table_offset: plan.string_table_offset,
        string_table_bytes: plan.string_table_bytes,
        payload_offset: plan.payload_offset,
        index_used_bytes: plan.index_bytes + prov.len() as u64,
        align_tile: ALIGN_TILE as u32,
        align_tensor: ALIGN_TENSOR as u32,
        align_section: ALIGN_SECTION as u32,
        checksum_kind: CHECKSUM_CRC32C | CHECKSUM_BLAKE3,
        index_blake3,
        payload_blake3,
        uuid,
        created_unix_s: if opts.reproducible { 0 } else { now.as_secs() },
        footer_offset: plan.footer_offset,
        header_crc32c: 0,
    };
    let hb = header.encode();
    let header_crc = u32::from_le_bytes(hb[252..256].try_into().unwrap());
    let footer = FileFooter { file_bytes: plan.file_bytes, header_crc32c: header_crc, payload_blake3 };
    file.write_all_at(&footer.encode(), plan.footer_offset).map_err(io(path))?;
    file.sync_all().map_err(io(path))?;
    file.write_all_at(&hb, 0).map_err(io(path))?;
    file.sync_all().map_err(io(path))?;
    // Written and synced: the converter's 32 or 54 GB of output need not stay resident.
    pagecache::drop_file(file);
    Ok(payload_blake3)
}

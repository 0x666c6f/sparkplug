//! The graft (ADR-013 §2.4, §11): a base `.splug` and a Hugging Face drafter file → an artifact
//! whose MTP block is the drafter's and whose every other byte is the base's.
//!
//! - Every payload section but `MTP` is copied verbatim and keeps its BLAKE3; the copy checks that
//!   digest and every tensor's CRC32C against the base. Sections after `MTP` move by a multiple of
//!   2 MiB, so their layout inside the section does not change.
//! - In `MTP`, the ten tensors the drafter determines are replaced in place — same names, roles,
//!   layer, formats, shapes and strides as the converter writes them; any difference is refused.
//!   The frozen ones (indexer, router biases, draft head, shortlist, routed experts) are copied. A
//!   3-tap drafter adds `mtp.eagle3.fc_3tap` and `mtp.eagle3.taps` at the end of the section; a
//!   plain one removes them if the base had them (a base can itself be a graft).
//! - The index is rebuilt: metadata copied, `META_PROVENANCE` the base's with the replaced
//!   tensors' entries updated and an `eagle3` record (file, size, SHA-256, Hub revision when the
//!   file is a published one, training metadata, scale checks).
//! - Payload, index and footer go to a temporary file, the header last after `fsync`; then
//!   [`sparkplug_format::verify`] re-reads the whole file (the inventory, every CRC32C, BLAKE3 and
//!   padding byte) and the grafted tensors are compared with the conversion. Only then does the
//!   file get its name ([`Staged`]).
//!
//! The engine needs nothing new to open the result: the tensors it binds for the MTP block are
//! where it looks for them, and so are the two new roles, which its hybrid program reads at the
//! MTP layer and takes only together (`TapPlan` in `sparkplug-models`). For a plain drafter, the graft writes the payload that
//! converting the checkpoint with the drafter's MTP tensors writes: every section digest is the
//! same (`tests/graft.rs`).
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::weights::{TensorDesc, TensorRole};
use sparkplug_core::ArchId;
use sparkplug_format::checksum::{blake3, crc32c_append, hex};
use sparkplug_format::convert::inventory::parse_pattern;
use sparkplug_format::convert::staged::Staged;
use sparkplug_format::header::{FileFooter, FileHeader, ALIGN_SECTION, ALIGN_TENSOR, ALIGN_TILE, FLAG_REPRODUCIBLE};
use sparkplug_format::reader::{Artifact, Validation};
use sparkplug_format::tables::{encode_tensor, SectionEntry, SectionKind};
use sparkplug_format::{FormatError, VerifyReport};

use crate::arch::Eagle3Arch;
use crate::inventory::{known_file, DrafterKind, HfError, HfFile, HfOverlay, QscaleCheck, TrainingMeta, HF_REPO, HF_REVISION};
use crate::splug::{check_scales, checked_plan, convert_with, plan_with, unused_with, Converted, DrafterError, FcFormat, Formats, Precision};

/// What to graft onto what.
#[derive(Debug, Clone)]
pub struct GraftOptions {
    /// The artifact whose trunk, head, embedding and experts the result keeps.
    pub base: PathBuf,
    /// The drafter: a SafeTensors file of the MTP block under the HF names, with or without
    /// `mtp_fc_3tap.weight`.
    pub drafter: PathBuf,
    pub output: PathBuf,
    /// How a 3-tap drafter's `mtp_fc_3tap` is stored; `None`: INT4, as spark.cu v7 loads it.
    pub fc: Option<FcFormat>,
    /// The trunk layers a 3-tap drafter reads; `None`: [`default_taps`].
    pub taps: Option<[u16; 3]>,
    /// Quantization threads (`None`: all cores).
    pub threads: Option<usize>,
    pub force: bool,
    /// Header `uuid` from the payload digest and `created_unix_s` = 0: the same inputs give the
    /// same bytes.
    pub reproducible: bool,
    /// Re-read and check the written file.
    pub verify: bool,
    /// Advise the kernel to drop the base's pages once copied. Off by default: the base may be the
    /// artifact a running server maps.
    pub drop_base_cache: bool,
    /// The commit the calling program was built from, for the provenance.
    pub git_sha: String,
}

impl GraftOptions {
    pub fn new(base: impl Into<PathBuf>, drafter: impl Into<PathBuf>, output: impl Into<PathBuf>) -> GraftOptions {
        GraftOptions {
            base: base.into(),
            drafter: drafter.into(),
            output: output.into(),
            fc: None,
            taps: None,
            threads: None,
            force: false,
            reproducible: false,
            verify: true,
            drop_base_cache: false,
            git_sha: "unknown".into(),
        }
    }
}

/// Why a graft did not happen.
#[derive(Debug, Clone, PartialEq)]
pub enum GraftError {
    /// Options that cannot work (`sparkplug` exit code 2).
    Usage(String),
    /// Reading or writing failed (6).
    Io(String),
    /// The base is not a valid artifact (3, or 6 for I/O), or it is a later version's and has something in it that
    /// this one cannot carry over (4).
    Base(FormatError),
    /// The drafter does not fit the base: names, shapes, formats, scales, taps (7).
    Mismatch(String),
    /// The written artifact failed verification (8).
    Verify(String),
}

impl std::fmt::Display for GraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraftError::Usage(s) => write!(f, "{s}"),
            GraftError::Io(s) => write!(f, "I/O error: {s}"),
            GraftError::Base(e) => write!(f, "base artifact: {e}"),
            GraftError::Mismatch(s) => write!(f, "the drafter does not fit the base: {s}"),
            GraftError::Verify(s) => write!(f, "verification failed: {s}"),
        }
    }
}

impl std::error::Error for GraftError {}

impl From<HfError> for GraftError {
    fn from(e: HfError) -> GraftError {
        match e {
            HfError::Io(m) => GraftError::Io(m),
            other => GraftError::Mismatch(other.to_string()),
        }
    }
}

impl From<DrafterError> for GraftError {
    fn from(e: DrafterError) -> GraftError {
        match e {
            DrafterError::Io(m) => GraftError::Io(m),
            DrafterError::Taps(m) => GraftError::Usage(format!("taps: {m}")),
            other => GraftError::Mismatch(other.to_string()),
        }
    }
}

/// An output that exists or cannot be written.
fn staging(e: FormatError) -> GraftError {
    match e {
        FormatError::Io(m) => GraftError::Io(m),
        other => GraftError::Io(other.to_string()),
    }
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> GraftError + '_ {
    move |e| GraftError::Io(format!("{}: {e}", path.display()))
}

/// The taps of spark.cu v7's drafter (`kEagle3Taps = {2, 20, 39}`) on the trunk it was trained
/// on, NemoChonk-Nano's 40 blocks; no default elsewhere.
pub fn default_taps(arch: ArchId, blocks: u16) -> Option<[u16; 3]> {
    (arch == ArchId::NEMOCHONK_NANO && blocks == 40).then_some([2, 20, 39])
}

fn dims(t: &TensorDesc) -> Vec<usize> {
    t.shape[..t.rank as usize].iter().map(|&x| x as usize).collect()
}

/// The drafter's architecture as a base artifact declares it. Dimensions come from `META_PARAMS`,
/// read with the engine's defaults (`HybridDims::from_params`: `norm_eps` 1e-5,
/// `squared_relu_tanh_clamp_scale` 16, `moe.routed_scale` 1); the MTP layer, the routed-expert
/// geometry, the shared expert's width and the shortlist come from the MTP tensors. The taps are
/// [`default_taps`], or `[0, 0, 0]` (none) where there is no default. Everything else is checked
/// ([`Eagle3Arch::check`]).
pub fn arch_of(art: &Artifact, params: &[u8]) -> Result<Eagle3Arch, GraftError> {
    let v: serde_json::Value = serde_json::from_slice(params).map_err(|e| GraftError::Base(FormatError::Invalid(format!("META_PARAMS: {e}"))))?;
    let at = |path: &str| -> &serde_json::Value {
        let mut x = &v;
        for k in path.split('.') {
            x = &x[k];
        }
        x
    };
    let int = |path: &str| -> Result<usize, GraftError> {
        at(path).as_u64().map(|x| x as usize).ok_or_else(|| GraftError::Mismatch(format!("META_PARAMS has no integer {path}")))
    };
    let float = |path: &str, default: f64| at(path).as_f64().unwrap_or(default) as f32;
    let norms = art
        .tensors
        .iter()
        .find(|t| t.role == TensorRole::MtpNorms as u16)
        .ok_or_else(|| GraftError::Mismatch("the base has no MTP block (no MTP_NORMS tensor); convert it from a checkpoint with MTP weights".into()))?;
    let ml = norms.layer;
    let find =
        |role: TensorRole, what: &str| art.find(role, Some(ml)).ok_or_else(|| GraftError::Mismatch(format!("the base's MTP block has no {role:?} ({what})")));
    let d = int("dim")?;
    if dims(norms) != [6, d] {
        return Err(GraftError::Mismatch(format!("{} is {:?}; META_PARAMS dim is {d}", norms.name, dims(norms))));
    }
    if int("n_kv_heads")? != 1 {
        return Err(GraftError::Mismatch("DSA with more than one KV head".into()));
    }
    let ex = find(TensorRole::MoeExperts, "the routed experts")?;
    let shared = find(TensorRole::MoeSharedW1, "the shared expert")?;
    let head = find(TensorRole::MtpDraftHead, "the draft head: convert the base with --shortlist")?;
    find(TensorRole::MtpShortlistIds, "the shortlist")?;
    find(TensorRole::MoeRouterBias, "the router biases")?;
    find(TensorRole::MtpIdxNorms, "the indexer norms")?;
    let experts = int("moe.num_experts")?;
    let (n_mid, k_lat) = match dims(ex)[..] {
        [e, n_mid, k_lat] if e == experts => (n_mid, k_lat),
        ref other => return Err(GraftError::Mismatch(format!("{} is {other:?}; META_PARAMS has {experts} experts", ex.name))),
    };
    let rows = |t: &TensorDesc| match dims(t)[..] {
        [n, k] if k == d => Ok(n),
        ref other => Err(GraftError::Mismatch(format!("{} is {other:?}, and no matrix of {d} columns", t.name))),
    };
    if let Some(p) = v["hybrid_layer_pattern"].as_str() {
        let blocks = parse_pattern(p).map_err(GraftError::Base)?.len();
        if blocks != ml as usize {
            return Err(GraftError::Mismatch(format!("the MTP tensors carry layer {ml}, the layer pattern has {blocks} blocks")));
        }
    }
    let a = Eagle3Arch {
        d_model: d,
        vocab: int("vocab_size")?,
        n_layers: ml,
        taps: default_taps(art.arch(), ml).unwrap_or([0; 3]),
        eps: float("norm_eps", 1e-5),
        heads: int("n_heads")?,
        head_dim: int("head_dim")?,
        idx_heads: int("dsa.n_heads")?,
        idx_dim: int("dsa.head_dim")?,
        idx_topk: int("dsa.topk")?,
        experts,
        top_k: int("moe.num_experts_per_tok")?,
        routed_scale: float("moe.routed_scale", 1.0),
        expert: ExpertGeom { n_mid, k_lat },
        shared_hidden: rows(shared)?,
        clamp: float("squared_relu_tanh_clamp_scale", 16.0),
        shortlist: rows(head)?,
    };
    a.check().map_err(|why| GraftError::Mismatch(format!("no drafter has the base's dimensions: {why}")))?;
    if let Some(e) = art.find(TensorRole::EmbedTok, None) {
        if dims(e) != [a.vocab, d] {
            return Err(GraftError::Mismatch(format!("{} is {:?}; META_PARAMS has vocab {} and dim {d}", e.name, dims(e), a.vocab)));
        }
    }
    Ok(a)
}

/// The drafter file as the graft identified it.
#[derive(Debug, Clone, PartialEq)]
pub struct DrafterIdentity {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: [u8; 32],
    /// The published file with this SHA-256, if it is one.
    pub published: Option<&'static HfFile>,
    /// The payload is in the published files' order.
    pub published_layout: bool,
    pub kind: DrafterKind,
    pub meta: TrainingMeta,
}

/// Where a tensor's bytes come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    /// The base, at this offset.
    Base(u64),
    /// The conversion, entry `i`.
    New(usize),
}

#[derive(Debug, Clone)]
struct Placed {
    desc: TensorDesc,
    from: Origin,
}

#[derive(Debug, Clone)]
struct Section {
    entry: SectionEntry,
    /// The base's entry, for a copied payload section.
    base: Option<SectionEntry>,
    is_mtp: bool,
    tensors: Vec<Placed>,
}

/// Everything known before converting: the base, the drafter, the MTP section to write.
struct Prepared {
    art: Artifact,
    base: File,
    arch: Eagle3Arch,
    formats: Formats,
    overlay: HfOverlay,
    identity: DrafterIdentity,
    qscales: Vec<QscaleCheck>,
    /// Metadata blobs in section-table order (the provenance excluded), with their section index.
    meta: Vec<(usize, SectionKind, Vec<u8>)>,
    /// The base's provenance blob and its section index, if any.
    provenance: Option<(usize, Vec<u8>)>,
    /// The base's MTP section index.
    mtp: usize,
    /// The new MTP section's tensors in order, without offsets; `New(i)` is plan entry `i`.
    mtp_tensors: Vec<Placed>,
    replaced: Vec<String>,
    added: Vec<String>,
    removed: Vec<String>,
    kept: Vec<String>,
}

/// The planned result, before or after writing.
#[derive(Debug, Clone)]
pub struct GraftPlan {
    pub base: PathBuf,
    pub output: PathBuf,
    pub arch: Eagle3Arch,
    pub kind: DrafterKind,
    /// The taps written (3-tap drafters).
    pub taps: Option<[u16; 3]>,
    /// `fc_3tap`'s format (3-tap drafters).
    pub fc: Option<FcFormat>,
    pub drafter: DrafterIdentity,
    /// The scales of the file against its weights, in name order.
    pub qscales: Vec<QscaleCheck>,
    /// MTP tensors: replaced in place, added, removed (a previous graft's), kept from the base.
    pub replaced: Vec<String>,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub kept: Vec<String>,
    /// HF tensors not stored: the FP8 scales of matrices sparkplug stores in INT4.
    pub dropped: Vec<String>,
    pub base_bytes: u64,
    pub file_bytes: u64,
    /// Bytes of the MTP section in the base and in the result.
    pub mtp_bytes: (u64, u64),
    pub tensors: usize,
    pub sections: usize,
}

/// One grafted tensor as written.
#[derive(Debug, Clone, PartialEq)]
pub struct GraftedTensor {
    pub name: String,
    pub format: &'static str,
    pub shape: Vec<usize>,
    pub bytes: u64,
    pub lossless: bool,
    pub max_abs_err: f32,
}

#[derive(Debug, Clone)]
pub struct GraftReport {
    pub plan: GraftPlan,
    pub tensors: Vec<GraftedTensor>,
    pub payload_blake3: [u8; 32],
    pub base_payload_blake3: [u8; 32],
    /// `verify` of the written file, when it ran.
    pub verify: Option<VerifyReport>,
    /// Wall times of the phases, measured: conversion, writing, verification.
    pub seconds: [f64; 3],
}

fn up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

fn describe(t: &TensorDesc) -> String {
    let f = t.format().map_or("?", |f| f.name());
    format!(
        "{} {f} {:?}, {} B, stride {}, sub-offsets {:?}, group {}, tile rows {}",
        t.name,
        dims(t),
        t.bytes,
        t.stride_bytes,
        t.sub_offsets,
        t.group,
        t.tile_rows
    )
}

/// Whether `new` can take `old`'s place: the same tensor in every field a reader or a kernel uses.
fn same_slot(old: &TensorDesc, new: &TensorDesc) -> bool {
    (&old.name, old.role, old.layer, old.format, old.rank, old.shape, old.bytes, old.stride_bytes, old.sub_offsets, old.group, old.tile_rows, old.aux)
        == (&new.name, new.role, new.layer, new.format, new.rank, new.shape, new.bytes, new.stride_bytes, new.sub_offsets, new.group, new.tile_rows, new.aux)
}

fn read_at(f: &File, path: &Path, off: u64, len: u64) -> Result<Vec<u8>, GraftError> {
    let mut b = vec![0u8; len as usize];
    f.read_exact_at(&mut b, off).map_err(io(path))?;
    Ok(b)
}

fn canonical_target(p: &Path) -> Option<PathBuf> {
    if let Ok(c) = p.canonicalize() {
        return Some(c);
    }
    let parent = p.parent().filter(|x| !x.as_os_str().is_empty()).unwrap_or(Path::new("."));
    Some(parent.canonicalize().ok()?.join(p.file_name()?))
}

/// Refuses a base that a graft would not leave as it is. A reader ignores a section of a kind that it does not know
/// (WEIGHT_FORMAT.md §3.1), and so nobody would notice that it is gone, or at another place than its content says. And
/// the index of the result is laid out for the alignments of this version.
fn check_base(art: &Artifact) -> Result<(), GraftError> {
    let refused = |why: String| Err(GraftError::Base(FormatError::Unsupported(why)));
    if let Some((i, s)) = art.sections.iter().enumerate().find(|(_, s)| s.kind().is_none()) {
        return refused(format!("section {i} is of kind {}, which this version does not know and cannot carry over", s.kind));
    }
    let h = &art.header;
    let (aligned, ours) = ([h.align_tile, h.align_tensor, h.align_section].map(u64::from), [ALIGN_TILE, ALIGN_TENSOR, ALIGN_SECTION]);
    if aligned != ours {
        return refused(format!("tiles, tensors and sections are aligned to {aligned:?} bytes, and not to {ours:?}"));
    }
    Ok(())
}

fn prepare(opts: &GraftOptions) -> Result<Prepared, GraftError> {
    if opts.output.extension().and_then(|e| e.to_str()) != Some("splug") {
        return Err(GraftError::Usage(format!("output {} must end in .splug", opts.output.display())));
    }
    if canonical_target(&opts.output).is_some() && canonical_target(&opts.output) == canonical_target(&opts.base) {
        return Err(GraftError::Usage("the output must be a new file, not the base".into()));
    }
    let (art, base) = Artifact::open(&opts.base).map_err(GraftError::Base)?;
    check_base(&art)?;
    let mut meta = Vec::new();
    let mut provenance = None;
    let mut params = None;
    for (i, s) in art.sections.iter().enumerate() {
        let Some(kind) = s.kind().filter(|k| k.is_meta()) else { continue };
        let blob = read_at(&base, &opts.base, s.offset, s.bytes)?;
        match kind {
            SectionKind::MetaProvenance => provenance = Some((i, blob)),
            _ => {
                if kind == SectionKind::MetaParams {
                    params = Some(blob.clone());
                }
                meta.push((i, kind, blob));
            }
        }
    }
    let params = params.ok_or_else(|| GraftError::Base(FormatError::Invalid("no META_PARAMS".into())))?;
    let mut arch = arch_of(&art, &params)?;

    let overlay = HfOverlay::open(&opts.drafter, &arch)?;
    let kind = overlay.kind();
    match kind {
        DrafterKind::ThreeTap => {
            arch.taps = opts.taps.or_else(|| default_taps(art.arch(), arch.n_layers)).ok_or_else(|| {
                GraftError::Usage(format!(
                    "{} is a 3-tap drafter and the base ({}, {} blocks) has no default taps: give them (--eagle3-taps L0,L1,LAST)",
                    opts.drafter.display(),
                    art.arch().name(),
                    arch.n_layers
                ))
            })?;
            arch.check_taps().map_err(GraftError::Usage)?;
        }
        DrafterKind::Plain if opts.taps.is_some() || opts.fc.is_some() => {
            return Err(GraftError::Usage(format!(
                "{} has no mtp_fc_3tap.weight (a plain MTP drafter): {} does not apply",
                opts.drafter.display(),
                if opts.taps.is_some() { "--eagle3-taps" } else { "--eagle3-fc" }
            )));
        }
        DrafterKind::Plain => {}
    }
    let formats = Formats { precision: Precision::Production, fc: opts.fc.unwrap_or_default(), kind };
    let plan = checked_plan(&arch, formats)?;
    let sha256 = overlay.sha256()?;
    let identity = DrafterIdentity {
        path: opts.drafter.clone(),
        bytes: overlay.bytes(),
        sha256,
        published: known_file(&sha256),
        published_layout: overlay.is_published_layout(),
        kind,
        meta: overlay.meta(),
    };
    overlay.check_finite()?;
    let qscales = overlay.check_qscales()?;

    // The MTP section: the base's tensors in order, the drafter's in their slots, new ones last.
    let mut mtp_secs = art.sections.iter().enumerate().filter(|(_, s)| s.kind() == Some(SectionKind::Mtp));
    let (mtp, _) = mtp_secs.next().ok_or_else(|| GraftError::Mismatch("the base has no MTP section".into()))?;
    if mtp_secs.next().is_some() {
        return Err(GraftError::Base(FormatError::Invalid("two MTP sections".into())));
    }
    let ml = arch.mtp_layer();
    let planned: Vec<TensorDesc> = plan.iter().map(|t| t.desc(ml)).collect();
    let fresh = |role: u16| role == TensorRole::MtpFc3Tap as u16 || role == TensorRole::MtpTaps as u16;
    let (mut replaced, mut added, mut removed, mut kept) = (vec![], vec![], vec![], vec![]);
    let mut mtp_tensors = Vec::new();
    for t in art.tensors.iter().filter(|t| t.section_index as usize == mtp) {
        if t.layer == ml && fresh(t.role) {
            if planned.iter().any(|p| p.role == t.role) {
                replaced.push(t.name.clone());
            } else {
                removed.push(t.name.clone());
            }
            continue;
        }
        match planned.iter().position(|p| p.role == t.role && t.layer == ml) {
            Some(i) => {
                if !same_slot(t, &planned[i]) {
                    return Err(GraftError::Mismatch(format!("the base stores {}; the drafter's tensor would be {}", describe(t), describe(&planned[i]))));
                }
                replaced.push(t.name.clone());
                mtp_tensors.push(Placed { desc: planned[i].clone(), from: Origin::New(i) });
            }
            None => {
                kept.push(t.name.clone());
                mtp_tensors.push(Placed { desc: t.clone(), from: Origin::Base(t.offset) });
            }
        }
    }
    for (i, p) in planned.iter().enumerate() {
        if fresh(p.role) {
            if !replaced.contains(&p.name) {
                added.push(p.name.clone());
            }
            mtp_tensors.push(Placed { desc: p.clone(), from: Origin::New(i) });
        } else if !mtp_tensors.iter().any(|x| x.from == Origin::New(i)) {
            return Err(GraftError::Mismatch(format!("the base's MTP block has no {} ({:?} at layer {ml})", p.name, TensorRole::from_u16(p.role))));
        }
    }
    Ok(Prepared { art, base, arch, formats, overlay, identity, qscales, meta, provenance, mtp, mtp_tensors, replaced, added, removed, kept })
}

/// The result's layout: section table, tensors with offsets, index offsets.
struct Layout {
    sections: Vec<Section>,
    /// Indices into `sections` of the payload sections, by offset.
    payload: Vec<usize>,
    /// `(section index, offset, blob)` of every metadata section, the provenance last.
    blobs: Vec<(usize, u64, Vec<u8>)>,
    section_table_offset: u64,
    tensor_table_offset: u64,
    string_table_offset: u64,
    strings: Vec<u8>,
    name_offs: Vec<u32>,
    payload_offset: u64,
    index_used: u64,
    footer_offset: u64,
    file_bytes: u64,
}

/// Room for the provenance beyond its estimate: the estimate's numbers are placeholders.
const PROVENANCE_SLACK: u64 = 16 * 1024;

fn layout(p: &Prepared, conv: Option<&[Converted]>, provenance: Vec<u8>, capacity: u64) -> Result<Layout, GraftError> {
    let h = &p.art.header;
    let (page, asec) = (h.align_tensor as u64, h.align_section as u64);
    if provenance.len() as u64 > capacity {
        return Err(GraftError::Base(FormatError::Invalid(format!("the provenance is {} bytes, {capacity} were planned", provenance.len()))));
    }
    // Section table: the base's order; a provenance section after the metadata if it had none.
    let mut sections: Vec<Section> =
        p.art.sections.iter().enumerate().map(|(i, s)| Section { entry: s.clone(), base: Some(s.clone()), is_mtp: i == p.mtp, tensors: vec![] }).collect();
    let prov_index = match p.provenance {
        Some((i, _)) => i,
        None => {
            let at = sections.iter().rposition(|s| s.entry.kind().is_some_and(|k| k.is_meta())).map_or(0, |i| i + 1);
            let entry = SectionEntry { kind: SectionKind::MetaProvenance as u32, index: 0, offset: 0, bytes: 0, crc32c: 0, flags: 0, blake3: [0; 32] };
            sections.insert(at, Section { entry, base: None, is_mtp: false, tensors: vec![] });
            at
        }
    };
    // Old section index → new.
    let remap = |i: usize| if p.provenance.is_none() && i >= prov_index { i + 1 } else { i };
    let mtp = remap(p.mtp);
    for t in &p.art.tensors {
        let s = remap(t.section_index as usize);
        if s != mtp {
            sections[s].tensors.push(Placed { desc: t.clone(), from: Origin::Base(t.offset) });
        }
    }
    sections[mtp].tensors = p.mtp_tensors.clone();
    if let Some(c) = conv {
        for t in &mut sections[mtp].tensors {
            if let Origin::New(j) = t.from {
                t.desc.crc32c = c[j].desc.crc32c;
                t.desc.flags = c[j].desc.flags;
            }
        }
    }
    let mut payload: Vec<usize> = (0..sections.len()).filter(|&i| sections[i].entry.kind().is_some_and(|k| !k.is_meta())).collect();
    payload.sort_by_key(|&i| sections[i].entry.offset);

    let n_tensors: usize = sections.iter().map(|s| s.tensors.len()).sum();
    let section_table_offset = page;
    let tensor_table_offset = section_table_offset + up(64 * sections.len() as u64, page);
    let string_table_offset = tensor_table_offset + up(128 * n_tensors as u64, page);
    let (mut strings, mut name_offs) = (Vec::new(), Vec::new());
    for &i in &payload {
        for t in &sections[i].tensors {
            name_offs.push(strings.len() as u32);
            strings.extend_from_slice(t.desc.name.as_bytes());
            strings.push(0);
        }
    }
    let mut off = string_table_offset + up(strings.len().max(1) as u64, page);
    let mut blobs = Vec::new();
    for (i, _, b) in &p.meta {
        blobs.push((remap(*i), off, b.clone()));
        off = up(off + b.len().max(1) as u64, page);
    }
    let prov_offset = off;
    let index_used = prov_offset + provenance.len() as u64;
    blobs.push((prov_index, prov_offset, provenance));
    let payload_offset = up(prov_offset + capacity, asec);

    // Payload: each section on a 2 MiB boundary; copied ones keep their inner layout.
    let mut cursor = payload_offset;
    for &i in &payload {
        let s = &mut sections[i];
        let start = up(cursor, asec);
        if s.is_mtp {
            let mut o = start;
            for t in &mut s.tensors {
                o = up(o, page);
                t.desc.offset = o;
                o += t.desc.bytes;
            }
            s.entry.bytes = o - start;
        } else {
            let base_off = s.entry.offset;
            for t in &mut s.tensors {
                t.desc.offset = t.desc.offset - base_off + start;
            }
        }
        s.entry.offset = start;
        cursor = start + s.entry.bytes;
    }
    for (si, s) in sections.iter_mut().enumerate() {
        for t in &mut s.tensors {
            t.desc.section_index = si as u16;
        }
    }
    let footer_offset = up(cursor, page);
    Ok(Layout {
        sections,
        payload,
        blobs,
        section_table_offset,
        tensor_table_offset,
        string_table_offset,
        strings,
        name_offs,
        payload_offset,
        index_used,
        footer_offset,
        file_bytes: footer_offset + page,
    })
}

fn tensor_json(name: &str, lossless: bool, err: Option<f32>) -> serde_json::Value {
    let err = err.filter(|e| e.is_finite()).map_or(serde_json::Value::Null, |e| serde_json::json!(e));
    serde_json::json!({"name": name, "lossless_from_source": lossless, "max_abs_requant_error": err, "source": "eagle3"})
}

fn qscale_json(q: &QscaleCheck) -> serde_json::Value {
    serde_json::json!({
        "name": q.name, "scales": q.scales, "pow2": q.pow2, "zero": q.zero, "reference": q.reference, "online": q.online,
        "weights": q.weights, "on_e4m3_grid": q.on_grid, "exponents": [q.min_exp, q.max_exp],
    })
}

fn identity_json(d: &DrafterIdentity) -> serde_json::Value {
    let published = d.published.map(|f| serde_json::json!({"repo": HF_REPO, "revision": HF_REVISION, "file": f.name, "base_model": f.base_model}));
    let meta: serde_json::Map<String, serde_json::Value> = d.meta.raw.iter().map(|(k, v)| (k.clone(), serde_json::Value::from(v.as_str()))).collect();
    serde_json::json!({
        "file": d.path.file_name().map(|n| n.to_string_lossy().into_owned()), "bytes": d.bytes, "sha256": hex(&d.sha256),
        "published": published, "published_layout": d.published_layout, "kind": d.kind.name(), "training_metadata": meta,
    })
}

/// The provenance of the result: the base's (JSON) with the per-tensor entries of the MTP tensors
/// replaced, removed or added, and an `eagle3` record. `conv` is `None` for the estimate.
fn provenance(p: &Prepared, git_sha: &str, conv: Option<&[Converted]>) -> Vec<u8> {
    let plan = plan_with(&p.arch, p.formats);
    let entries: Vec<serde_json::Value> = plan
        .iter()
        .enumerate()
        .map(|(i, t)| match conv {
            Some(c) => tensor_json(t.name, c[i].desc.flags & crate::splug::LOSSLESS_FROM_SOURCE != 0, Some(c[i].max_abs_err)),
            None => tensor_json(t.name, false, Some(0.012_345_678)),
        })
        .collect();
    let mut v: serde_json::Value = match &p.provenance {
        Some((_, b)) => match serde_json::from_slice::<serde_json::Value>(b) {
            Ok(x) if x.is_object() => x,
            _ => serde_json::json!({"base_provenance": String::from_utf8_lossy(b)}),
        },
        None => serde_json::json!({}),
    };
    let names: Vec<&str> = plan.iter().map(|t| t.name).collect();
    let mut per: Vec<serde_json::Value> = v["per_tensor"].as_array().cloned().unwrap_or_default();
    per.retain(|e| e["name"].as_str().is_none_or(|n| !p.removed.iter().any(|r| r == n)));
    for (name, e) in names.iter().zip(&entries) {
        match per.iter_mut().find(|x| x["name"] == *name) {
            Some(slot) => *slot = e.clone(),
            None => per.push(e.clone()),
        }
    }
    v["per_tensor"] = serde_json::Value::Array(per);
    let h = &p.art.header;
    v["eagle3"] = serde_json::json!({
        "grafted_by": {"name": "sparkplug", "version": env!("CARGO_PKG_VERSION"), "git_sha": git_sha},
        "drafter": identity_json(&p.identity),
        "taps": (p.formats.kind == DrafterKind::ThreeTap).then_some(p.arch.taps),
        "fc_3tap_format": (p.formats.kind == DrafterKind::ThreeTap).then_some(p.formats.fc.name()),
        "base": {"file_bytes": h.file_bytes, "payload_blake3": hex(&h.payload_blake3), "uuid": hex(&h.uuid)},
        "replaced": p.replaced, "added": p.added, "removed": p.removed,
        "hf_tensors_not_stored": unused_with(&p.arch, p.formats),
        "qscales": p.qscales.iter().map(qscale_json).collect::<Vec<_>>(),
    });
    let note = "eagle3: the MTP tensors named in eagle3.replaced / eagle3.added come from the drafter file; every other tensor and section is the base's, byte for byte";
    match v["notes"].as_array_mut() {
        Some(n) => n.push(note.into()),
        None => v["notes"] = serde_json::json!([note]),
    }
    serde_json::to_vec(&v).expect("JSON")
}

fn plan_of(p: &Prepared, opts: &GraftOptions, lay: &Layout) -> GraftPlan {
    let three = p.formats.kind == DrafterKind::ThreeTap;
    let base_mtp = p.art.sections[p.mtp].bytes;
    let mtp_new = lay.sections.iter().find(|s| s.is_mtp).map_or(0, |s| s.entry.bytes);
    GraftPlan {
        base: opts.base.clone(),
        output: opts.output.clone(),
        arch: p.arch.clone(),
        kind: p.formats.kind,
        taps: three.then_some(p.arch.taps),
        fc: three.then_some(p.formats.fc),
        drafter: p.identity.clone(),
        qscales: p.qscales.clone(),
        replaced: p.replaced.clone(),
        added: p.added.clone(),
        removed: p.removed.clone(),
        kept: p.kept.clone(),
        dropped: unused_with(&p.arch, p.formats),
        base_bytes: p.art.header.file_bytes,
        file_bytes: lay.file_bytes,
        mtp_bytes: (base_mtp, mtp_new),
        tensors: lay.sections.iter().map(|s| s.tensors.len()).sum(),
        sections: lay.sections.len(),
    }
}

fn capacity(estimate: &[u8], page: u64) -> u64 {
    up(estimate.len() as u64 + PROVENANCE_SLACK, page)
}

/// What [`graft`] would write, without writing anything, or why it would refuse the drafter. Reads the
/// base's index and metadata and the drafter's header, scales and weights (for the SHA-256 and to see that
/// they are finite and that the scales fit them).
pub fn dry_run(opts: &GraftOptions) -> Result<GraftPlan, GraftError> {
    let p = prepare(opts)?;
    check_scales(&p.arch, p.formats, &p.overlay)?;
    let est = provenance(&p, &opts.git_sha, None);
    let cap = capacity(&est, p.art.header.align_tensor as u64);
    let lay = layout(&p, None, est, cap)?;
    Ok(plan_of(&p, opts, &lay))
}

#[allow(clippy::unnecessary_cast)]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: `c` is a NUL-terminated path; `statvfs` only writes the struct it is given.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
}

struct Copier<'a> {
    base: &'a File,
    base_path: &'a Path,
    out: &'a File,
    out_path: &'a Path,
    buf: Vec<u8>,
}

impl Copier<'_> {
    /// Copies base `[src, src + len)` to the output at `dst`, through `h` and `crc`.
    fn copy(&mut self, src: u64, dst: u64, len: u64, h: &mut blake3::Hasher, mut crc: Option<&mut u32>) -> Result<(), GraftError> {
        let mut pos = 0;
        while pos < len {
            let n = (len - pos).min(self.buf.len() as u64) as usize;
            let b = &mut self.buf[..n];
            self.base.read_exact_at(b, src + pos).map_err(io(self.base_path))?;
            h.update_rayon(b);
            if let Some(c) = crc.as_deref_mut() {
                *c = crc32c_append(*c, b);
            }
            self.out.write_all_at(b, dst + pos).map_err(io(self.out_path))?;
            pos += n as u64;
        }
        Ok(())
    }
}

/// Writes the payload; returns the BLAKE3 of each payload section, in `lay.payload` order.
fn write_payload(p: &Prepared, opts: &GraftOptions, lay: &Layout, conv: &[Converted], out: &File, tmp: &Path) -> Result<Vec<[u8; 32]>, GraftError> {
    let mut c = Copier { base: &p.base, base_path: &opts.base, out, out_path: tmp, buf: vec![0u8; 8 << 20] };
    let zeros = vec![0u8; p.art.header.align_tensor as usize];
    let mut digests = Vec::new();
    for &i in &lay.payload {
        let s = &lay.sections[i];
        let mut h = blake3::Hasher::new();
        if s.is_mtp {
            let mut cur = s.entry.offset;
            for t in &s.tensors {
                h.update(&zeros[..(t.desc.offset - cur) as usize]);
                match t.from {
                    Origin::New(j) => {
                        h.update_rayon(&conv[j].bytes);
                        out.write_all_at(&conv[j].bytes, t.desc.offset).map_err(io(tmp))?;
                    }
                    Origin::Base(src) => {
                        let mut crc = 0u32;
                        c.copy(src, t.desc.offset, t.desc.bytes, &mut h, Some(&mut crc))?;
                        if crc != t.desc.crc32c {
                            return Err(GraftError::Base(FormatError::Checksum(format!("tensor {} CRC32C: the base is damaged", t.desc.name))));
                        }
                    }
                }
                cur = t.desc.offset + t.desc.bytes;
            }
            digests.push(*h.finalize().as_bytes());
        } else {
            let b = s.base.as_ref().expect("a copied section");
            let (src0, dst0) = (b.offset, s.entry.offset);
            let mut cur = 0u64;
            for t in &s.tensors {
                let rel = t.desc.offset - dst0;
                c.copy(src0 + cur, dst0 + cur, rel - cur, &mut h, None)?;
                let mut crc = 0u32;
                c.copy(src0 + rel, t.desc.offset, t.desc.bytes, &mut h, Some(&mut crc))?;
                if crc != t.desc.crc32c {
                    return Err(GraftError::Base(FormatError::Checksum(format!("tensor {} CRC32C: the base is damaged", t.desc.name))));
                }
                cur = rel + t.desc.bytes;
            }
            c.copy(src0 + cur, dst0 + cur, b.bytes - cur, &mut h, None)?;
            let d = *h.finalize().as_bytes();
            if d != b.blake3 {
                return Err(GraftError::Base(FormatError::Checksum(format!(
                    "section {i} ({}) BLAKE3: the base is damaged",
                    b.kind().map_or("?", |k| k.name())
                ))));
            }
            if opts.drop_base_cache {
                sparkplug_format::pagecache::drop_range(&p.base, b.offset, b.bytes);
            }
            digests.push(d);
        }
    }
    Ok(digests)
}

/// The index region `[4096, payload_offset)` and the header, for `digests` in `lay.payload` order.
fn index_and_header(p: &Prepared, opts: &GraftOptions, lay: &mut Layout, digests: &[[u8; 32]]) -> (Vec<u8>, FileHeader) {
    let h0 = &p.art.header;
    let page = h0.align_tensor as u64;
    for (&i, d) in lay.payload.iter().zip(digests) {
        lay.sections[i].entry.blake3 = *d;
    }
    for (si, off, b) in &lay.blobs {
        let e = &mut lay.sections[*si].entry;
        e.offset = *off;
        e.bytes = b.len() as u64;
        e.crc32c = sparkplug_format::checksum::crc32c(b);
        e.blake3 = blake3(b);
        e.flags = 0;
    }
    let mut index = vec![0u8; (lay.payload_offset - page) as usize];
    let at = |o: u64| (o - page) as usize;
    for (i, s) in lay.sections.iter().enumerate() {
        index[at(lay.section_table_offset) + 64 * i..][..64].copy_from_slice(&s.entry.encode());
    }
    let mut ti = 0;
    for &i in &lay.payload {
        for t in &lay.sections[i].tensors {
            index[at(lay.tensor_table_offset) + 128 * ti..][..128].copy_from_slice(&encode_tensor(&t.desc, lay.name_offs[ti]));
            ti += 1;
        }
    }
    index[at(lay.string_table_offset)..][..lay.strings.len()].copy_from_slice(&lay.strings);
    for (_, off, b) in &lay.blobs {
        index[at(*off)..][..b.len()].copy_from_slice(b);
    }
    // payload_blake3 covers the payload sections' digests in section-table order.
    let cat: Vec<u8> = lay.sections.iter().filter(|s| s.entry.kind().is_some_and(|k| !k.is_meta())).flat_map(|s| s.entry.blake3).collect();
    let payload_blake3 = blake3(&cat);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let uuid: [u8; 16] = if opts.reproducible {
        payload_blake3[..16].try_into().unwrap()
    } else {
        let mut seed = payload_blake3.to_vec();
        seed.extend_from_slice(&now.as_nanos().to_le_bytes());
        seed.extend_from_slice(&std::process::id().to_le_bytes());
        blake3(&seed)[..16].try_into().unwrap()
    };
    let flags = if opts.reproducible { h0.flags | FLAG_REPRODUCIBLE } else { h0.flags & !FLAG_REPRODUCIBLE };
    let header = FileHeader {
        file_bytes: lay.file_bytes,
        flags,
        section_table_offset: lay.section_table_offset,
        section_count: lay.sections.len() as u32,
        tensor_table_offset: lay.tensor_table_offset,
        tensor_count: ti as u32,
        string_table_offset: lay.string_table_offset,
        string_table_bytes: up(lay.strings.len().max(1) as u64, page),
        payload_offset: lay.payload_offset,
        index_used_bytes: lay.index_used,
        index_blake3: blake3(&index),
        payload_blake3,
        uuid,
        created_unix_s: if opts.reproducible { 0 } else { now.as_secs() },
        footer_offset: lay.footer_offset,
        header_crc32c: 0,
        ..h0.clone()
    };
    (index, header)
}

/// Grafts `opts.drafter` onto `opts.base` and writes `opts.output` (see the module docs).
pub fn graft(opts: &GraftOptions) -> Result<GraftReport, GraftError> {
    Staged::check_free(&opts.output, opts.force && opts.verify).map_err(staging)?;
    let p = prepare(opts)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads.unwrap_or(0))
        .thread_name(|i| format!("graft-{i}"))
        .build()
        .map_err(|e| GraftError::Io(e.to_string()))?;
    let page = p.art.header.align_tensor as u64;

    let t0 = Instant::now();
    let conv = pool.install(|| convert_with(&p.arch, p.formats, &p.overlay))?;
    let cap = capacity(&provenance(&p, &opts.git_sha, None), page);
    let mut lay = layout(&p, Some(&conv), provenance(&p, &opts.git_sha, Some(&conv)), cap)?;
    let plan = plan_of(&p, opts, &lay);
    let t_convert = t0.elapsed().as_secs_f64();

    let dir = opts.output.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if let Some(free) = free_bytes(dir) {
        if free < lay.file_bytes {
            return Err(GraftError::Io(format!("{} needs {} bytes; {} are free on {}", opts.output.display(), lay.file_bytes, free, dir.display())));
        }
    }
    let t1 = Instant::now();
    let (staged, out) = Staged::create(&opts.output, opts.force).map_err(staging)?;
    let tmp = staged.path().to_path_buf();
    out.set_len(lay.file_bytes).map_err(io(&tmp))?;
    let digests = pool.install(|| write_payload(&p, opts, &lay, &conv, &out, &tmp))?;
    let (index, header) = index_and_header(&p, opts, &mut lay, &digests);
    let hb = header.encode();
    let footer = FileFooter {
        file_bytes: header.file_bytes,
        header_crc32c: u32::from_le_bytes(hb[252..256].try_into().unwrap()),
        payload_blake3: header.payload_blake3,
    };
    // The reader's rules 2–6 on the new index before it is sealed.
    let check = FileHeader::decode(&hb).map_err(GraftError::Base)?;
    Artifact::parse_index(check, footer.clone(), &index, Validation::Full)
        .map_err(|e| GraftError::Base(FormatError::Invalid(format!("the graft's own index: {e}"))))?;
    out.write_all_at(&index, page).map_err(io(&tmp))?;
    out.write_all_at(&footer.encode(), lay.footer_offset).map_err(io(&tmp))?;
    out.sync_all().map_err(io(&tmp))?;
    out.write_all_at(&hb, 0).map_err(io(&tmp))?;
    out.sync_all().map_err(io(&tmp))?;
    sparkplug_format::pagecache::drop_file(&out);
    drop(out);
    let t_write = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let verify = if opts.verify { Some(verify_graft(&tmp, &conv)?) } else { None };
    staged.publish(verify.is_some()).map_err(staging)?;
    let t_verify = t2.elapsed().as_secs_f64();
    let tensors = conv
        .iter()
        .map(|c| GraftedTensor {
            name: c.desc.name.clone(),
            format: c.desc.format().map_or("?", |f| f.name()),
            shape: dims(&c.desc),
            bytes: c.desc.bytes,
            lossless: c.desc.flags & crate::splug::LOSSLESS_FROM_SOURCE != 0,
            max_abs_err: c.max_abs_err,
        })
        .collect();
    Ok(GraftReport {
        plan,
        tensors,
        payload_blake3: header.payload_blake3,
        base_payload_blake3: p.art.header.payload_blake3,
        verify,
        seconds: [t_convert, t_write, t_verify],
    })
}

/// `verify` of a written graft (every checksum and padding byte), then the grafted tensors' bytes
/// against the conversion.
fn verify_graft(path: &Path, conv: &[Converted]) -> Result<VerifyReport, GraftError> {
    let report = sparkplug_format::verify(path, None).map_err(|e| match e {
        FormatError::Io(m) => GraftError::Io(m),
        other => GraftError::Verify(other.to_string()),
    })?;
    let (art, f) = Artifact::open(path).map_err(|e| GraftError::Verify(e.to_string()))?;
    for c in conv {
        let t = art.by_name(&c.desc.name).ok_or_else(|| GraftError::Verify(format!("{} is not in the written file", c.desc.name)))?;
        if !same_slot(t, &c.desc) || read_at(&f, path, t.offset, t.bytes)? != c.bytes {
            return Err(GraftError::Verify(format!("{} differs from the conversion", c.desc.name)));
        }
    }
    Ok(report)
}

impl GraftPlan {
    pub fn to_json(&self) -> serde_json::Value {
        let a = &self.arch;
        serde_json::json!({
            "base": self.base, "output": self.output,
            "arch": {"d_model": a.d_model, "vocab": a.vocab, "blocks": a.n_layers, "mtp_layer": a.mtp_layer(), "experts": a.experts, "top_k": a.top_k,
                     "expert": [a.expert.n_mid, a.expert.k_lat], "shared_hidden": a.shared_hidden, "shortlist": a.shortlist, "eps": a.eps,
                     "routed_scale": a.routed_scale, "clamp": a.clamp},
            "kind": self.kind.name(), "taps": self.taps, "fc_3tap_format": self.fc.map(|f| f.name()),
            "drafter": identity_json(&self.drafter),
            "qscales": self.qscales.iter().map(qscale_json).collect::<Vec<_>>(),
            "replaced": self.replaced, "added": self.added, "removed": self.removed, "kept": self.kept, "hf_tensors_not_stored": self.dropped,
            "base_bytes": self.base_bytes, "file_bytes": self.file_bytes, "mtp_section_bytes": [self.mtp_bytes.0, self.mtp_bytes.1],
            "tensors": self.tensors, "sections": self.sections,
        })
    }

    pub fn render(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let d = &self.drafter;
        let _ = writeln!(s, "drafter {} ({} bytes, sha256 {})", d.path.display(), d.bytes, hex(&d.sha256));
        match d.published {
            Some(f) => {
                let _ = writeln!(s, "  published: {HF_REPO} @ {HF_REVISION} / {} (trained against {})", f.name, f.base_model);
            }
            None => {
                let _ = writeln!(s, "  not a published file (layout {})", if d.published_layout { "as published" } else { "of another serializer" });
            }
        }
        let m = &d.meta;
        if !m.method.is_empty() {
            let _ =
                writeln!(s, "  {} {} epoch {:?} step {:?}; val alpha {:?}; val E[L] {:?}", m.method, m.version, m.epoch, m.opt_step, m.val_alpha, m.val_e_l);
        }
        let _ =
            writeln!(s, "  {} drafter{}", self.kind.name(), self.taps.map_or(String::new(), |t| format!(", taps {t:?}, fc_3tap {}", self.fc.unwrap().name())));
        for q in &self.qscales {
            let _ = writeln!(
                s,
                "  {}: {} scales, {} powers of two, {} = reference, {} = online, exponents [{}, {}], {:.2}% of weights on the E4M3 grid",
                q.name,
                q.scales,
                q.pow2,
                q.reference,
                q.online,
                q.min_exp,
                q.max_exp,
                100.0 * q.on_grid as f64 / q.weights.max(1) as f64
            );
        }
        let a = &self.arch;
        let _ = writeln!(
            s,
            "base {} ({} bytes): d {} vocab {} blocks {} experts {}x[{}, {}] top-{} shortlist {}",
            self.base.display(),
            self.base_bytes,
            a.d_model,
            a.vocab,
            a.n_layers,
            a.experts,
            a.expert.n_mid,
            a.expert.k_lat,
            a.top_k,
            a.shortlist
        );
        let _ = writeln!(
            s,
            "MTP section: {} replaced, {} added, {} removed, {} kept; {} -> {} bytes",
            self.replaced.len(),
            self.added.len(),
            self.removed.len(),
            self.kept.len(),
            self.mtp_bytes.0,
            self.mtp_bytes.1
        );
        for n in &self.added {
            let _ = writeln!(s, "  + {n}");
        }
        for n in &self.removed {
            let _ = writeln!(s, "  - {n}");
        }
        let _ = writeln!(s, "not stored (scales of INT4 matrices): {}", self.dropped.join(", "));
        let _ = writeln!(s, "output {}: {} bytes, {} tensors in {} sections", self.output.display(), self.file_bytes, self.tensors, self.sections);
        s
    }
}

impl GraftReport {
    pub fn to_json(&self) -> serde_json::Value {
        let mut v = self.plan.to_json();
        v["grafted"] = self
            .tensors
            .iter()
            .map(|t| serde_json::json!({"name": t.name, "format": t.format, "shape": t.shape, "bytes": t.bytes, "lossless": t.lossless, "max_abs_err": t.max_abs_err}))
            .collect();
        v["payload_blake3"] = hex(&self.payload_blake3).into();
        v["base_payload_blake3"] = hex(&self.base_payload_blake3).into();
        v["verify"] = self
            .verify
            .as_ref()
            .map_or(serde_json::Value::Null, |r| serde_json::json!({"tensors": r.tensors, "sections": r.sections, "bytes_read": r.bytes_read}));
        v["seconds"] = serde_json::json!({"convert": self.seconds[0], "write": self.seconds[1], "verify": self.seconds[2]});
        v
    }
}

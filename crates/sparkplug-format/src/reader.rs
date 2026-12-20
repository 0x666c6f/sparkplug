//! Reading an artifact: the conformance checklist (§9) and `MmapStore` (§7).
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use sparkplug_core::layouts::W25_SIGN_MASK;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, BlockIdx, RecipeId, WeightError};

use crate::checksum::{blake3, crc32c};
use crate::header::{FileFooter, FileHeader, FOOTER_BYTES, HEADER_BYTES};
use crate::tables::{decode_tensor, SectionEntry, SectionKind};
use crate::FormatError;

/// A parsed, checked artifact index: header, footer, sections, tensors.
#[derive(Debug, Clone)]
pub struct Artifact {
    pub header: FileHeader,
    pub footer: FileFooter,
    pub sections: Vec<SectionEntry>,
    pub tensors: Vec<TensorDesc>,
    index: HashMap<(u16, u16), usize>,
}

fn invalid<T>(m: impl Into<String>) -> Result<T, FormatError> {
    Err(FormatError::Invalid(m.into()))
}

impl Artifact {
    /// Parses the index. `read(offset, len)` reads file bytes; `file_len` is the real file size.
    /// Applies checklist rules 1–6 (rule 7 is the caller's: never write).
    pub fn parse(file_len: u64, read: &mut dyn FnMut(u64, usize) -> Result<Vec<u8>, FormatError>) -> Result<Artifact, FormatError> {
        if file_len < 4096 + FOOTER_BYTES as u64 {
            return Err(FormatError::Truncated(format!("{file_len} bytes")));
        }
        // Rule 1: header, footer and file size.
        let header = FileHeader::decode(&read(0, HEADER_BYTES as usize)?)?;
        if header.file_bytes != file_len {
            return Err(FormatError::Truncated(format!("header says {} bytes, file has {file_len}", header.file_bytes)));
        }
        let pow2 = |x: u32| x != 0 && x.is_power_of_two();
        if !(pow2(header.align_tile) && pow2(header.align_tensor) && pow2(header.align_section)) {
            return invalid("alignment constants are not powers of two");
        }
        let (at, asec) = (header.align_tensor as u64, header.align_section as u64);
        if header.footer_offset % at != 0 || header.footer_offset + FOOTER_BYTES as u64 > file_len {
            return invalid("footer offset");
        }
        let footer = FileFooter::decode(&read(header.footer_offset, FOOTER_BYTES)?)?;
        if footer.file_bytes != header.file_bytes || footer.header_crc32c != header.header_crc32c || footer.payload_blake3 != header.payload_blake3 {
            return invalid("footer does not match the header");
        }
        if header.payload_offset % asec != 0 || header.payload_offset < 4096 || header.payload_offset > header.footer_offset {
            return invalid("payload offset");
        }
        // Rule 2: index_blake3 before trusting any table.
        let index = read(4096, (header.payload_offset - 4096) as usize)?;
        if blake3(&index) != header.index_blake3 {
            return Err(FormatError::Checksum("index_blake3".into()));
        }
        let region = |off: u64, len: u64, what: &str| -> Result<&[u8], FormatError> {
            if off < 4096 || off + len > header.payload_offset {
                return Err(FormatError::Invalid(format!("{what} outside the index region")));
            }
            Ok(&index[(off - 4096) as usize..(off - 4096 + len) as usize])
        };
        let st = region(header.section_table_offset, header.section_count as u64 * 64, "section table")?;
        let sections: Vec<SectionEntry> = st.chunks(64).map(SectionEntry::decode).collect();
        let strings = region(header.string_table_offset, header.string_table_bytes, "string table")?;
        let tt = region(header.tensor_table_offset, header.tensor_count as u64 * 128, "tensor table")?;
        let mut tensors = Vec::with_capacity(header.tensor_count as usize);
        for b in tt.chunks(128) {
            tensors.push(decode_tensor(b, strings)?);
        }
        for (i, s) in sections.iter().enumerate() {
            let kind = s.kind();
            let align = if kind.is_some_and(|k| k.is_meta()) { at } else { asec };
            if s.offset % align != 0 || s.offset + s.bytes > header.footer_offset {
                return invalid(format!("section {i}: offset {} / bytes {}", s.offset, s.bytes));
            }
            if kind.is_some_and(|k| k.is_meta()) && s.offset + s.bytes > header.payload_offset {
                return invalid(format!("metadata section {i} reaches into the payload"));
            }
            if kind.is_some_and(|k| k.is_meta()) {
                let b = region(s.offset, s.bytes, "metadata")?;
                if crc32c(b) != s.crc32c || blake3(b) != s.blake3 {
                    return Err(FormatError::Checksum(format!("metadata section {i}")));
                }
            }
        }
        // Rules 3–6, per tensor.
        let mut idx = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            let n = &t.name;
            if t.offset % at != 0 {
                return invalid(format!("{n}: offset {} is not {at}-aligned", t.offset));
            }
            let s = sections.get(t.section_index as usize).ok_or_else(|| FormatError::Invalid(format!("{n}: section index")))?;
            if t.offset < s.offset || t.offset + t.bytes > s.offset + s.bytes {
                return invalid(format!("{n}: range leaves its section"));
            }
            if i > 0 && tensors[i - 1].offset + tensors[i - 1].bytes > t.offset {
                return invalid(format!("{n}: overlaps {} (or the table is not sorted)", tensors[i - 1].name));
            }
            match t.format() {
                Some(f) if f.is_tiled() => {
                    let tr = t.tile_rows as u64;
                    if t.stride_bytes % header.align_tile as u64 != 0
                        || tr == 0
                        || t.shape[0] as u64 % tr != 0
                        || t.bytes != t.shape[0] as u64 / tr * t.stride_bytes
                    {
                        return invalid(format!("{n}: tiled stride/bytes"));
                    }
                }
                Some(f) if f.is_expert() => {
                    if t.bytes != t.shape[0] as u64 * t.stride_bytes {
                        return invalid(format!("{n}: expert bytes ≠ shape[0] × stride"));
                    }
                    if f == TensorFormat::W25Q2 && t.aux != W25_SIGN_MASK {
                        return invalid(format!("{n}: W25 sign mask {:#x} is not the one the kernels are built for", t.aux));
                    }
                }
                _ => {}
            }
            idx.insert((t.role, t.layer), i);
        }
        Ok(Artifact { header, footer, sections, tensors, index: idx })
    }

    pub fn open(path: &Path) -> Result<(Artifact, File), FormatError> {
        let f = File::open(path).map_err(|e| FormatError::io(path.display(), e))?;
        let len = f.metadata().map_err(|e| FormatError::io(path.display(), e))?.len();
        let mut read = |off: u64, n: usize| -> Result<Vec<u8>, FormatError> {
            let mut b = vec![0u8; n];
            f.read_exact_at(&mut b, off).map_err(|e| FormatError::io(path.display(), e))?;
            Ok(b)
        };
        let a = Artifact::parse(len, &mut read)?;
        Ok((a, f))
    }

    pub fn arch(&self) -> ArchId {
        ArchId(self.header.arch_id)
    }

    pub fn recipe(&self) -> RecipeId {
        RecipeId(self.header.recipe_id)
    }

    pub fn find(&self, role: TensorRole, layer: Option<BlockIdx>) -> Option<&TensorDesc> {
        self.index.get(&(role as u16, layer.unwrap_or(LAYER_GLOBAL))).map(|&i| &self.tensors[i])
    }

    pub fn by_name(&self, name: &str) -> Option<&TensorDesc> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn meta_section(&self, kind: MetaKind) -> Option<&SectionEntry> {
        let k = match kind {
            MetaKind::Params => SectionKind::MetaParams,
            MetaKind::TokenizerJson => SectionKind::MetaTokenizerJson,
            MetaKind::TokTab => SectionKind::MetaTokTab,
            MetaKind::Provenance => SectionKind::MetaProvenance,
        };
        self.sections.iter().find(|s| s.kind() == Some(k))
    }

    /// Bytes of the payload region `[payload_offset, footer_offset)`.
    pub fn payload_span(&self) -> u64 {
        self.header.footer_offset - self.header.payload_offset
    }
}

/// `--residency` (WEIGHT_FORMAT.md §7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyPolicy {
    Auto,
    Registered,
    Pageable,
    Pinned,
    Device,
    /// CPU only: the reference backend reads the mapping directly.
    Host,
}

impl ResidencyPolicy {
    pub fn from_name(s: &str) -> Option<ResidencyPolicy> {
        Some(match s {
            "auto" => ResidencyPolicy::Auto,
            "registered" => ResidencyPolicy::Registered,
            "pageable" => ResidencyPolicy::Pageable,
            "pinned" => ResidencyPolicy::Pinned,
            "device" => ResidencyPolicy::Device,
            "host" => ResidencyPolicy::Host,
            _ => return None,
        })
    }
}

/// Load-time options of `MmapStore`.
#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    pub residency: ResidencyPolicy,
    /// `madvise(MADV_POPULATE_READ)` each payload section (step 5 of §7.4).
    pub populate: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions { residency: ResidencyPolicy::Auto, populate: false }
    }
}

/// A read-only `MAP_SHARED` mapping placed on a 2 MiB boundary, inside a `PROT_NONE` reservation.
struct Mapping {
    reserve: *mut libc::c_void,
    reserve_len: usize,
    base: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only for its whole life and unmapped only on drop.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    fn new(file: &File, len: usize, align: usize) -> Result<Mapping, FormatError> {
        let reserve_len = len + align;
        // SAFETY: anonymous PROT_NONE reservation; checked for MAP_FAILED below.
        let reserve =
            unsafe { libc::mmap(std::ptr::null_mut(), reserve_len, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        if reserve == libc::MAP_FAILED {
            return Err(FormatError::Io(format!("mmap reservation of {reserve_len} bytes: {}", std::io::Error::last_os_error())));
        }
        let aligned = (reserve as usize).div_ceil(align) * align;
        // SAFETY: [aligned, aligned + len) lies inside the reservation we own; MAP_FIXED replaces it.
        let base = unsafe { libc::mmap(aligned as *mut libc::c_void, len, libc::PROT_READ, libc::MAP_SHARED | libc::MAP_FIXED, file.as_raw_fd(), 0) };
        if base == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // SAFETY: unmapping the reservation we created above.
            unsafe { libc::munmap(reserve, reserve_len) };
            return Err(FormatError::Io(format!("mmap of the artifact: {err}")));
        }
        Ok(Mapping { reserve, reserve_len, base: base as *const u8, len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `base` maps `len` readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }

    fn advise(&self, off: u64, len: u64, advice: libc::c_int) -> bool {
        // SAFETY: the range lies inside our mapping; madvise does not change memory contents.
        unsafe { libc::madvise(self.base.add(off as usize) as *mut libc::c_void, len as usize, advice) == 0 }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the reservation (which contains the file mapping) is ours and no borrow outlives self.
        unsafe { libc::munmap(self.reserve, self.reserve_len) };
    }
}

/// `MADV_POPULATE_READ` (Linux ≥ 5.14).
const MADV_POPULATE_READ: libc::c_int = 22;

/// The serving-path store: the file mapped once, read-only, 2 MiB-congruent (§7.4).
pub struct MmapStore {
    art: Artifact,
    map: Mapping,
    residency: Residency,
}

impl std::fmt::Debug for MmapStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapStore").field("tensors", &self.art.tensors.len()).field("residency", &self.residency).finish()
    }
}

impl MmapStore {
    pub fn open(path: &Path, residency: ResidencyPolicy) -> Result<MmapStore, FormatError> {
        MmapStore::open_with(path, OpenOptions { residency, ..OpenOptions::default() })
    }

    pub fn open_with(path: &Path, opts: OpenOptions) -> Result<MmapStore, FormatError> {
        let residency = match opts.residency {
            ResidencyPolicy::Auto | ResidencyPolicy::Host => Residency::HostOnly,
            other => {
                return Err(FormatError::Unsupported(format!("residency {other:?} needs the CUDA backend (build with --features cuda)")));
            }
        };
        let (art, file) = Artifact::open(path)?;
        let map = Mapping::new(&file, art.header.file_bytes as usize, art.header.align_section as usize)?;
        let (p0, span) = (art.header.payload_offset, art.payload_span());
        // Step 4: advice. Failures are not fatal: the kernel may not support huge pages here.
        if !map.advise(p0, span, libc::MADV_HUGEPAGE) {
            tracing::debug!("MADV_HUGEPAGE not applied");
        }
        map.advise(p0, span, libc::MADV_DONTDUMP);
        let mut order: Vec<&SectionEntry> = art.sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).collect();
        order.sort_by_key(|s| (s.kind().map(|k| k as u32).unwrap_or(u32::MAX) >= SectionKind::Embed as u32, s.offset));
        for s in &order {
            // SAFETY: plain advisory syscall on our own descriptor.
            unsafe { libc::posix_fadvise(file.as_raw_fd(), s.offset as libc::off_t, s.bytes as libc::off_t, libc::POSIX_FADV_WILLNEED) };
            if opts.populate && s.bytes > 0 && !map.advise(s.offset, s.bytes, MADV_POPULATE_READ) {
                return Err(FormatError::Io(format!("MADV_POPULATE_READ: {}", std::io::Error::last_os_error())));
            }
            if s.kind() == Some(SectionKind::Embed) {
                map.advise(s.offset, s.bytes, libc::MADV_RANDOM);
            }
        }
        tracing::info!(tensors = art.tensors.len(), file_bytes = art.header.file_bytes, residency = residency.name(), "artifact mapped");
        Ok(MmapStore { art, map, residency })
    }

    pub fn artifact(&self) -> &Artifact {
        &self.art
    }

    pub fn bytes(&self) -> &[u8] {
        self.map.bytes()
    }
}

pub(crate) fn view<'a>(art: &'a Artifact, bytes: &'a [u8], role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'a>, WeightError> {
    let d = art.find(role, layer).ok_or(WeightError::Missing { role: role as u16, layer })?;
    let host = &bytes[d.offset as usize..(d.offset + d.bytes) as usize];
    Ok(TensorView { desc: d, host, device_addr: host.as_ptr() as u64 })
}

pub(crate) fn meta<'a>(art: &Artifact, bytes: &'a [u8], kind: MetaKind) -> Option<&'a [u8]> {
    art.meta_section(kind).map(|s| &bytes[s.offset as usize..(s.offset + s.bytes) as usize])
}

pub(crate) fn payload(art: &Artifact, bytes: &[u8]) -> HostRegion {
    HostRegion { addr: bytes.as_ptr() as u64 + art.header.payload_offset, bytes: art.payload_span() }
}

impl WeightStore for MmapStore {
    fn arch_id(&self) -> ArchId {
        self.art.arch()
    }
    fn recipe(&self) -> RecipeId {
        self.art.recipe()
    }
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError> {
        view(&self.art, self.map.bytes(), role, layer)
    }
    fn tensors(&self) -> &[TensorDesc] {
        &self.art.tensors
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        meta(&self.art, self.map.bytes(), kind)
    }
    fn residency(&self) -> Residency {
        self.residency
    }
    fn total_bytes(&self) -> u64 {
        self.art.header.file_bytes
    }
    fn payload_region(&self) -> HostRegion {
        payload(&self.art, self.map.bytes())
    }
}

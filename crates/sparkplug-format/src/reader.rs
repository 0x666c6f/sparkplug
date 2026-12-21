//! Reading an artifact: the conformance checklist (§9) and `MmapStore` (§7).
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

use sparkplug_core::backend::{Backend, Buf, MemClass};
use sparkplug_core::error::BackendError;
use sparkplug_core::layouts::W25_SIGN_MASK;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, BlockIdx, RecipeId, WeightError};

use crate::checksum::{blake3, crc32c};
use crate::header::{FileFooter, FileHeader, FOOTER_BYTES, HEADER_BYTES};
use crate::tables::{decode_tensor, SectionEntry, SectionKind, SECTION_HOT};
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
    /// The tier the device is fastest on: `device` on a CUDA backend, `host` on the reference one.
    Auto,
    /// Hot sections (trunk, head, MTP) in device memory, the rest zero-copy from the page cache.
    Hybrid,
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
            "hybrid" => ResidencyPolicy::Hybrid,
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
    /// Run the streaming kernel once over zero-copy sections so the device's page-table entries
    /// exist before the first request (otherwise the first read of each page faults on the GPU).
    pub prefault: bool,
    /// `posix_fadvise(DONTNEED)` the file ranges copied into device or pinned memory. Off by
    /// default: the page-cache copy is reclaimable, and keeping it makes the next start a copy
    /// from memory instead of a 31.8 GB read from disk.
    pub drop_page_cache: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions { residency: ResidencyPolicy::Auto, populate: false, prefault: true, drop_page_cache: false }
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

    /// Bytes of this mapping the kernel maps with 2 MiB entries (`FilePmdMapped` of its VMAs).
    fn pmd_mapped_bytes(&self) -> u64 {
        let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else { return 0 };
        let (lo, hi) = (self.base as u64, self.base as u64 + self.len as u64);
        let (mut inside, mut total) = (false, 0u64);
        for line in smaps.lines() {
            let first = line.split_whitespace().next().unwrap_or("");
            if let Some((a, b)) = first.split_once('-') {
                if let (Ok(a), Ok(b)) = (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16)) {
                    inside = a >= lo && b <= hi;
                    continue;
                }
            }
            if inside && first == "FilePmdMapped:" {
                total += line.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024;
            }
        }
        total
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

/// Where one section's bytes live for the kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// The kernels dereference the host mapping (reference backend, tiers A and A′).
    Host,
    /// A copy in backend memory (tiers B and C).
    Copy(Buf),
}

/// What making the payload resident cost (WEIGHT_FORMAT.md §7.4; gate G-C0).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadReport {
    pub residency: &'static str,
    /// Header, footer and index checks; `mmap`; advice.
    pub map_s: f64,
    /// `MADV_POPULATE_READ` of the sections served from the page cache.
    pub populate_s: f64,
    /// `cudaHostRegister` (tier A).
    pub register_s: f64,
    /// Device or pinned allocations (tiers B, C).
    pub alloc_s: f64,
    /// Filling those allocations from the file.
    pub copy_s: f64,
    /// First streaming pass over the zero-copy sections (device page-table entries).
    pub prefault_s: f64,
    pub total_s: f64,
    pub device_bytes: u64,
    pub pinned_bytes: u64,
    /// Bytes served zero-copy from the page cache (registered or pageable).
    pub zero_copy_bytes: u64,
    /// Bytes of the mapping the host maps with 2 MiB entries after the load.
    pub pmd_mapped_bytes: u64,
}

fn backend_err(e: BackendError) -> FormatError {
    match e {
        BackendError::Unsupported(m) => FormatError::Unsupported(m),
        other => FormatError::Io(other.to_string()),
    }
}

/// The serving-path store: the file mapped once, read-only, 2 MiB-congruent (§7.4).
pub struct MmapStore {
    art: Artifact,
    map: Mapping,
    file: File,
    residency: Residency,
    /// Per section index: where its bytes live for the kernels.
    places: Vec<Place>,
    /// The region registered with the backend (tier A).
    registered: Option<HostRegion>,
}

impl std::fmt::Debug for MmapStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapStore").field("tensors", &self.art.tensors.len()).field("residency", &self.residency).finish()
    }
}

impl MmapStore {
    /// Opens for the reference backend: the kernels read the host mapping.
    pub fn open(path: &Path, residency: ResidencyPolicy) -> Result<MmapStore, FormatError> {
        MmapStore::open_with(path, OpenOptions { residency, ..OpenOptions::default() })
    }

    /// Opens for the reference backend. Device tiers need a device: see [`MmapStore::open_on`].
    pub fn open_with(path: &Path, opts: OpenOptions) -> Result<MmapStore, FormatError> {
        match opts.residency {
            ResidencyPolicy::Auto | ResidencyPolicy::Host => {}
            other => {
                return Err(FormatError::Unsupported(format!("residency {other:?} needs the CUDA backend (build with --features cuda)")));
            }
        }
        let store = MmapStore::map(path)?;
        for (_, s) in store.payload_sections() {
            // SAFETY: plain advisory syscall on our own descriptor.
            unsafe { libc::posix_fadvise(store.file.as_raw_fd(), s.offset as libc::off_t, s.bytes as libc::off_t, libc::POSIX_FADV_WILLNEED) };
            if opts.populate && s.bytes > 0 && !store.map.advise(s.offset, s.bytes, MADV_POPULATE_READ) {
                return Err(FormatError::Io(format!("MADV_POPULATE_READ: {}", std::io::Error::last_os_error())));
            }
        }
        tracing::info!(tensors = store.art.tensors.len(), file_bytes = store.art.header.file_bytes, residency = store.residency.name(), "artifact mapped");
        Ok(store)
    }

    /// Steps 1–4 of §7.4: checks, the 2 MiB-congruent mapping, advice. Nothing is read yet.
    fn map(path: &Path) -> Result<MmapStore, FormatError> {
        let (art, file) = Artifact::open(path)?;
        let map = Mapping::new(&file, art.header.file_bytes as usize, art.header.align_section as usize)?;
        let (p0, span) = (art.header.payload_offset, art.payload_span());
        // Failures are not fatal: the kernel may not support huge pages here. With the advice, a
        // page that is not cached yet is read in as part of a 2 MiB folio and mapped with one entry.
        if !map.advise(p0, span, libc::MADV_HUGEPAGE) {
            tracing::debug!("MADV_HUGEPAGE not applied");
        }
        map.advise(p0, span, libc::MADV_DONTDUMP);
        for s in art.sections.iter().filter(|s| s.kind() == Some(SectionKind::Embed)) {
            map.advise(s.offset, s.bytes, libc::MADV_RANDOM);
        }
        let places = vec![Place::Host; art.sections.len()];
        Ok(MmapStore { art, map, file, residency: Residency::HostOnly, places, registered: None })
    }

    /// Payload sections, hot ones first, then by offset.
    fn payload_sections(&self) -> Vec<(usize, SectionEntry)> {
        let mut order: Vec<(usize, SectionEntry)> =
            self.art.sections.iter().cloned().enumerate().filter(|(_, s)| s.kind().is_some_and(|k| !k.is_meta()) && s.bytes > 0).collect();
        order.sort_by_key(|(_, s)| (s.flags & SECTION_HOT == 0, s.offset));
        order
    }

    /// `MADV_POPULATE_READ` on the given sections, at most 8 at a time (§7.4 step 5).
    fn populate(&self, sections: &[(usize, SectionEntry)]) -> Result<(), FormatError> {
        let map = &self.map;
        for group in sections.chunks(8) {
            let ok = std::thread::scope(|sc| {
                let hs: Vec<_> = group.iter().map(|(_, s)| sc.spawn(move || map.advise(s.offset, s.bytes, MADV_POPULATE_READ))).collect();
                hs.into_iter().all(|h| h.join().unwrap_or(false))
            });
            if !ok {
                return Err(FormatError::Io(format!("MADV_POPULATE_READ: {}", std::io::Error::last_os_error())));
            }
        }
        Ok(())
    }

    /// Opens the artifact and makes its payload addressable by `backend`'s kernels under
    /// `opts.residency` (§7.3, §7.4). On a backend without a device (the reference backend),
    /// `auto` and `host` are the host mapping and every device tier is `Unsupported`.
    pub fn open_on(path: &Path, opts: OpenOptions, backend: &mut dyn Backend) -> Result<(MmapStore, LoadReport), FormatError> {
        let t0 = Instant::now();
        let info = backend.device_info();
        let policy = match (opts.residency, &info) {
            (ResidencyPolicy::Auto | ResidencyPolicy::Host, None) => {
                return Ok((MmapStore::open_with(path, opts)?, LoadReport { residency: "host", ..Default::default() }))
            }
            (other, None) => return Err(FormatError::Unsupported(format!("residency {other:?} needs the CUDA backend (build with --features cuda)"))),
            (ResidencyPolicy::Host, Some(_)) => return Err(FormatError::Unsupported("residency host is the reference backend's".into())),
            // Device memory streams fastest on every device measured so far (ADR-002, M0 update).
            (ResidencyPolicy::Auto, Some(_)) => ResidencyPolicy::Device,
            (p, Some(_)) => p,
        };
        let info = info.expect("checked above");
        let pageable = info.pageable_memory_access != 0 && info.pageable_uses_host_page_tables != 0;
        let mut store = MmapStore::map(path)?;
        let mut rep = LoadReport { map_s: t0.elapsed().as_secs_f64(), ..Default::default() };
        let sections = store.payload_sections();
        let (copied, zero_copy): (Vec<_>, Vec<_>) = match policy {
            ResidencyPolicy::Device | ResidencyPolicy::Pinned => (sections, vec![]),
            ResidencyPolicy::Hybrid => sections.into_iter().partition(|(_, s)| s.flags & SECTION_HOT != 0),
            _ => (vec![], sections),
        };
        match policy {
            ResidencyPolicy::Registered if info.host_register_supported == 0 => {
                return Err(FormatError::Unsupported("this device cannot register host memory (tier A)".into()));
            }
            ResidencyPolicy::Pageable | ResidencyPolicy::Hybrid if !pageable => {
                return Err(FormatError::Unsupported("this device cannot read pageable host memory through the host's page tables (tier A′)".into()));
            }
            _ => {}
        }
        let pinned = policy == ResidencyPolicy::Pinned;
        // Page-cache population and device allocation are independent and each costs up to a
        // second for the whole artifact: run them side by side. Sections the device reads through
        // the mapping (zero-copy tiers, and the kernel copy into device memory) are populated;
        // `pread` (pinned) and `cudaMemcpy` (devices without pageable access) want no populated
        // mapping — the latter is 2.5× slower from one on the GB10.
        let kernel_copy = !pinned && pageable;
        let t = Instant::now();
        let to_populate: Vec<(usize, SectionEntry)> = zero_copy.iter().chain(copied.iter().filter(|_| kernel_copy)).cloned().collect();
        let (bufs, populated) = std::thread::scope(|sc| {
            let pop = (!to_populate.is_empty()).then(|| sc.spawn(|| store.populate(&to_populate).map(|()| t.elapsed().as_secs_f64())));
            let mut bufs = Vec::with_capacity(copied.len());
            for (_, s) in &copied {
                // Padded to the kernels' 16-byte loads; State memory is not zero-filled by the shim.
                bufs.push(backend.alloc(s.bytes.next_multiple_of(4096), if pinned { MemClass::Staging } else { MemClass::State }));
            }
            if !copied.is_empty() {
                rep.alloc_s = t.elapsed().as_secs_f64();
            }
            (bufs, pop.map(|h| h.join().expect("populate thread")))
        });
        // Record every allocation before failing on any, so that `unload` frees them all.
        let mut failed = None;
        for ((i, _), buf) in copied.iter().zip(bufs) {
            match buf {
                Ok(buf) => store.places[*i] = Place::Copy(buf),
                Err(e) => failed = Some(backend_err(e)),
            }
        }
        if let Some(e) = failed.or(populated.as_ref().and_then(|p| p.as_ref().err().map(|e| FormatError::Io(e.to_string())))) {
            store.unload(backend)?;
            return Err(e);
        }
        if let Some(Ok(p)) = populated {
            rep.populate_s = p;
        }
        if !zero_copy.is_empty() {
            if policy == ResidencyPolicy::Registered {
                // One registration of the whole payload span, rounded up to a page.
                let t = Instant::now();
                let (p0, span) = (store.art.header.payload_offset, store.art.payload_span().next_multiple_of(4096));
                let region = HostRegion { addr: store.map.base as u64 + p0, bytes: span.min(store.map.len as u64 - p0) };
                let dev = backend.adopt(region, true).map_err(backend_err)?;
                if dev != region.addr {
                    let _ = backend.release(region);
                    return Err(FormatError::Unsupported("the device address of registered memory differs from its host address".into()));
                }
                store.registered = Some(region);
                rep.register_s = t.elapsed().as_secs_f64();
            }
            rep.zero_copy_bytes = zero_copy.iter().map(|(_, s)| s.bytes).sum();
            if opts.prefault {
                let t = Instant::now();
                for (_, s) in &zero_copy {
                    let addr = store.map.base as u64 + s.offset;
                    if policy != ResidencyPolicy::Registered {
                        // Advisory; a device that walks the host's page tables may not implement it.
                        let _ = backend.advise_read_mostly(addr, s.bytes);
                    }
                    backend.stream_read(addr, s.bytes / 16 * 16).map_err(backend_err)?;
                }
                rep.prefault_s = t.elapsed().as_secs_f64();
            }
        }
        if !copied.is_empty() {
            let t = Instant::now();
            for (i, s) in &copied {
                let Place::Copy(buf) = store.places[*i] else { unreachable!() };
                if pinned {
                    let host = backend
                        .host_ptr(buf.dev, s.bytes)
                        .ok_or_else(|| FormatError::Unsupported("pinned memory is not host-visible on this backend".into()))?;
                    store.fill_pinned(host, s)?;
                } else {
                    let src = &store.map.bytes()[s.offset as usize..(s.offset + s.bytes) as usize];
                    // Whole 16-byte words through the streaming kernel when the device can read
                    // the mapping; the rest (or everything, elsewhere) as ordered host writes.
                    let mut done = 0u64;
                    if kernel_copy {
                        let n16 = s.bytes / 16 * 16;
                        if n16 > 0 && backend.stream_copy(buf.dev, src.as_ptr() as u64, n16).map_err(backend_err)?.is_some() {
                            done = n16;
                        }
                    }
                    const CHUNK: u64 = 256 << 20;
                    for (k, c) in src[done as usize..].chunks(CHUNK as usize).enumerate() {
                        backend.write(buf.dev + done + k as u64 * CHUNK, c).map_err(backend_err)?;
                    }
                }
                if opts.drop_page_cache {
                    crate::pagecache::drop_range(&store.file, s.offset, s.bytes);
                }
            }
            rep.copy_s = t.elapsed().as_secs_f64();
            let total: u64 = copied.iter().map(|(_, s)| s.bytes).sum();
            if pinned {
                rep.pinned_bytes = total;
            } else {
                rep.device_bytes = total;
            }
        }
        store.residency = match policy {
            ResidencyPolicy::Hybrid => Residency::Hybrid,
            ResidencyPolicy::Registered => Residency::Registered,
            ResidencyPolicy::Pageable => Residency::Pageable,
            ResidencyPolicy::Pinned => Residency::Pinned,
            _ => Residency::Device,
        };
        rep.residency = store.residency.name();
        rep.pmd_mapped_bytes = store.map.pmd_mapped_bytes();
        rep.total_s = t0.elapsed().as_secs_f64();
        tracing::info!(
            tensors = store.art.tensors.len(),
            file_bytes = store.art.header.file_bytes,
            residency = rep.residency,
            map_s = rep.map_s,
            populate_s = rep.populate_s,
            register_s = rep.register_s,
            alloc_s = rep.alloc_s,
            copy_s = rep.copy_s,
            prefault_s = rep.prefault_s,
            total_s = rep.total_s,
            "artifact resident"
        );
        Ok((store, rep))
    }

    /// Fills pinned memory from the file with parallel `pread` (tier B).
    fn fill_pinned(&self, host: *mut u8, s: &SectionEntry) -> Result<(), FormatError> {
        const THREADS: u64 = 16;
        let per = s.bytes.div_ceil(THREADS).next_multiple_of(1 << 20);
        let (file, base) = (&self.file, host as usize);
        let ok = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..THREADS)
                .filter(|t| t * per < s.bytes)
                .map(|t| {
                    sc.spawn(move || {
                        let (off, len) = (t * per, per.min(s.bytes - t * per));
                        // SAFETY: `[base + off, base + off + len)` lies inside the section's pinned allocation,
                        // and no other thread writes that range.
                        let dst = unsafe { std::slice::from_raw_parts_mut((base + off as usize) as *mut u8, len as usize) };
                        file.read_exact_at(dst, s.offset + off).is_ok()
                    })
                })
                .collect();
            hs.into_iter().all(|h| h.join().unwrap_or(false))
        });
        if ok {
            Ok(())
        } else {
            Err(FormatError::Io("reading the artifact into pinned memory".into()))
        }
    }

    /// Returns backend memory and registrations taken by [`MmapStore::open_on`]; the store is the
    /// host mapping again. The backend must be the one it was opened on, with no work in flight.
    pub fn unload(&mut self, backend: &mut dyn Backend) -> Result<(), FormatError> {
        for p in self.places.iter_mut() {
            if let Place::Copy(buf) = *p {
                backend.free(buf);
            }
            *p = Place::Host;
        }
        if let Some(region) = self.registered.take() {
            backend.release(region).map_err(backend_err)?;
        }
        self.residency = Residency::HostOnly;
        Ok(())
    }

    /// The address kernels use for `bytes` at file offset `offset` of section `section`.
    fn device_addr(&self, section: usize, offset: u64) -> u64 {
        match self.places.get(section) {
            Some(Place::Copy(buf)) => buf.dev + (offset - self.art.sections[section].offset),
            _ => self.map.base as u64 + offset,
        }
    }

    /// `(device address, bytes)` of every payload section, hot ones first (the residency probe).
    pub fn section_ranges(&self) -> Vec<(String, u64, u64)> {
        self.payload_sections()
            .into_iter()
            .map(|(i, s)| {
                let name = match s.kind() {
                    Some(SectionKind::Experts) => format!("EXPERTS[{}]", s.index),
                    Some(k) => k.name().to_string(),
                    None => format!("section {i}"),
                };
                (name, self.device_addr(i, s.offset), s.bytes)
            })
            .collect()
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
        // `host` is always the mapping (the binding reads small tensors from it); the device
        // address follows the section's placement.
        let mut v = view(&self.art, self.map.bytes(), role, layer)?;
        v.device_addr = self.device_addr(v.desc.section_index as usize, v.desc.offset);
        Ok(v)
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

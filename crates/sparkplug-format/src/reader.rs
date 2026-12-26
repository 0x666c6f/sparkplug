//! Reading an artifact: the conformance checklist (§9) and `MmapStore` (§7).
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use sparkplug_core::backend::{Backend, Buf, MemClass, SpkDeviceInfo};
use sparkplug_core::error::BackendError;
use sparkplug_core::layouts::W25_SIGN_MASK;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, BlockIdx, RecipeId, WeightError};

use crate::checksum::{blake3, crc32c};
use crate::header::{FileFooter, FileHeader, ALIGN_SECTION, ALIGN_TENSOR, ALIGN_TILE, CHECKSUM_CRC32C, FOOTER_BYTES, HEADER_BYTES, MAX_INDEX_BYTES};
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

/// `off + len`, or `Invalid` when a hostile length wraps around.
fn end_of(off: u64, len: u64, what: &str) -> Result<u64, FormatError> {
    off.checked_add(len).ok_or_else(|| FormatError::Invalid(format!("{what}: offset + bytes overflows")))
}

/// A section, for a message: its place in the table and its kind.
fn section_name(sections: &[SectionEntry], i: usize) -> String {
    match sections[i].kind() {
        Some(k) => format!("section {i} ({})", k.name()),
        None => format!("section {i} (kind {})", sections[i].kind),
    }
}

/// Refuses a second section of a metadata kind, since one reader would take the first and another the last,
/// and a section that starts inside another, whatever their kinds. The caller has seen that no end overflows.
fn check_distinct(sections: &[SectionEntry]) -> Result<(), FormatError> {
    let mut seen = HashMap::new();
    for (i, s) in sections.iter().enumerate() {
        if let Some(k) = s.kind().filter(|k| k.is_meta()) {
            if let Some(first) = seen.insert(k, i) {
                return invalid(format!("duplicate {}: sections {first} and {i}", k.name()));
            }
        }
    }
    // In the order of the file, where an empty section comes before what starts at the same byte, a section that
    // overlaps any later one overlaps the next. An empty one of an unknown kind is nowhere in the file.
    let mut order: Vec<usize> = (0..sections.len()).filter(|&i| sections[i].kind().is_some() || sections[i].bytes > 0).collect();
    order.sort_by_key(|&i| (sections[i].offset, sections[i].bytes > 0));
    match order.windows(2).find(|w| sections[w[0]].offset + sections[w[0]].bytes > sections[w[1]].offset) {
        Some(w) => invalid(format!("{} overlaps {}", section_name(sections, w[1]), section_name(sections, w[0]))),
        None => Ok(()),
    }
}

/// How much of the index a reader recomputes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Validation {
    /// Rules 1–6 of §9, and the CRC32C and BLAKE3 of every metadata section.
    #[default]
    Full,
    /// Rules 1–6 only: the serving path (§7.4 step 3), which goes on to rule 8. `index_blake3`
    /// covers every byte of the metadata sections, so their own checksums can disagree only if the
    /// writer was wrong, and that is `convert --verify`'s to find.
    Serving,
}

/// BLAKE3 of the index region. From 1 MiB up the tree hash runs on a small thread pool: the
/// reference artifact's index is 36 MiB, tens of milliseconds on one core and a few on eight.
fn index_digest(index: &[u8]) -> [u8; 32] {
    const PARALLEL_FROM: usize = 1 << 20;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(POPULATE_THREADS);
    if index.len() >= PARALLEL_FROM && threads > 1 {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("splug-index-{i}")).build() {
            return pool.install(|| {
                let mut h = blake3::Hasher::new();
                h.update_rayon(index);
                *h.finalize().as_bytes()
            });
        }
    }
    blake3(index)
}

impl Artifact {
    /// Parses the index. `read(offset, len)` reads file bytes; `file_len` is the real file size.
    /// Applies checklist rules 1–6 (rule 7 is the caller's: never write) with [`Validation::Full`].
    pub fn parse(file_len: u64, read: &mut dyn FnMut(u64, usize) -> Result<Vec<u8>, FormatError>) -> Result<Artifact, FormatError> {
        let (header, footer) = Artifact::parse_head(file_len, read)?;
        let index = read(4096, (header.payload_offset - 4096) as usize)?;
        Artifact::parse_index(header, footer, &index, Validation::Full)
    }

    /// Rule 1: header, footer and file size (§7.4 step 1). Both records carry a CRC32C, so what
    /// this returns can be trusted to place the mapping; no table has been read yet.
    pub fn parse_head(file_len: u64, read: &mut dyn FnMut(u64, usize) -> Result<Vec<u8>, FormatError>) -> Result<(FileHeader, FileFooter), FormatError> {
        if file_len < 4096 + FOOTER_BYTES as u64 {
            return Err(FormatError::Truncated(format!("{file_len} bytes")));
        }
        let header = FileHeader::decode(&read(0, HEADER_BYTES as usize)?)?;
        if header.file_bytes != file_len {
            return Err(FormatError::Truncated(format!("header says {} bytes, file has {file_len}", header.file_bytes)));
        }
        // Kernels load whole tile lines and a device maps whole pages (§2): a file may promise more than this
        // version's constants, but the checks against its promises are worth nothing if it promises less.
        let promises = [
            ("align_tile", header.align_tile, ALIGN_TILE),
            ("align_tensor", header.align_tensor, ALIGN_TENSOR),
            ("align_section", header.align_section, ALIGN_SECTION),
        ];
        if let Some((name, align, least)) = promises.into_iter().find(|&(_, align, least)| !align.is_power_of_two() || u64::from(align) < least) {
            return invalid(format!("{name} is {align}, not a power of two from {least} up"));
        }
        let (at, asec) = (header.align_tensor as u64, header.align_section as u64);
        if header.footer_offset % at != 0 || end_of(header.footer_offset, FOOTER_BYTES as u64, "footer")? > file_len {
            return invalid("footer offset");
        }
        let footer = FileFooter::decode(&read(header.footer_offset, FOOTER_BYTES)?)?;
        if footer.file_bytes != header.file_bytes || footer.header_crc32c != header.header_crc32c || footer.payload_blake3 != header.payload_blake3 {
            return invalid("footer does not match the header");
        }
        if header.payload_offset % asec != 0 || header.payload_offset < 4096 || header.payload_offset > header.footer_offset {
            return invalid("payload offset");
        }
        if header.payload_offset - 4096 > MAX_INDEX_BYTES {
            return invalid(format!("an index region of {} bytes, and at most {MAX_INDEX_BYTES} are read", header.payload_offset - 4096));
        }
        Ok((header, footer))
    }

    /// Rules 2–6 over `index`, the file bytes `[4096, payload_offset)` (§7.4 step 3): the digest
    /// first, then the tables, which are copied out of `index`.
    pub fn parse_index(header: FileHeader, footer: FileFooter, index: &[u8], validation: Validation) -> Result<Artifact, FormatError> {
        if header.payload_offset < 4096 || index.len() as u64 != header.payload_offset - 4096 {
            return invalid("index region length");
        }
        // Rule 2: index_blake3 before trusting any table.
        if index_digest(index) != header.index_blake3 {
            return Err(FormatError::Checksum("index_blake3".into()));
        }
        let (at, asec) = (header.align_tensor as u64, header.align_section as u64);
        let region = |off: u64, len: u64, what: &str| -> Result<&[u8], FormatError> {
            let end = end_of(off, len, what)?;
            if off < 4096 || end > header.payload_offset {
                return Err(FormatError::Invalid(format!("{what} outside the index region")));
            }
            Ok(&index[(off - 4096) as usize..(end - 4096) as usize])
        };
        let st = region(header.section_table_offset, header.section_count as u64 * 64, "section table")?;
        let sections: Vec<SectionEntry> = st.chunks(64).map(SectionEntry::decode).collect();
        let strings = region(header.string_table_offset, header.string_table_bytes, "string table")?;
        let tt = region(header.tensor_table_offset, header.tensor_count as u64 * 128, "tensor table")?;
        let mut tensors = Vec::with_capacity(header.tensor_count as usize);
        // Descriptors that share the bytes of a name would each get a copy of up to 64 KB for their 128 bytes.
        let mut room = strings.len();
        for b in tt.chunks(128) {
            let t = decode_tensor(b, strings)?;
            room =
                room.checked_sub(t.name.len() + 1).ok_or_else(|| FormatError::Invalid("the names of the tensors are longer than the string table".into()))?;
            tensors.push(t);
        }
        for (i, s) in sections.iter().enumerate() {
            let meta = s.kind().is_some_and(|k| k.is_meta());
            // A section of an unknown kind is ignored (§3.1): it may start at any byte.
            let align = match s.kind() {
                Some(_) if meta => at,
                Some(_) => asec,
                None => 1,
            };
            let end = end_of(s.offset, s.bytes, &format!("section {i}"))?;
            if s.offset % align != 0 || end > header.footer_offset {
                return invalid(format!("section {i}: offset {} / bytes {}", s.offset, s.bytes));
            }
            if meta {
                if end > header.payload_offset {
                    return invalid(format!("metadata section {i} reaches into the payload"));
                }
                let b = region(s.offset, s.bytes, "metadata")?;
                if validation == Validation::Full && (crc32c(b) != s.crc32c || blake3(b) != s.blake3) {
                    return Err(FormatError::Checksum(format!("metadata section {i}")));
                }
            } else if s.kind().is_some() && s.offset < header.payload_offset {
                // The loader advises, populates and locks section ranges: they are payload.
                return invalid(format!("payload section {i} starts inside the index region"));
            } else if s.offset < header.payload_offset && s.bytes > 0 && (s.offset < 4096 || end > header.payload_offset) {
                return invalid(format!("{} lies neither in the index region nor in the payload", section_name(&sections, i)));
            }
        }
        check_distinct(&sections)?;
        // Rules 3–6, per tensor.
        let mut idx = HashMap::new();
        let mut names = HashMap::new();
        let mut prev_end = 0u64;
        for (i, t) in tensors.iter().enumerate() {
            let n = &t.name;
            if t.offset % at != 0 {
                return invalid(format!("{n}: offset {} is not {at}-aligned", t.offset));
            }
            let end = end_of(t.offset, t.bytes, n)?;
            let s = sections.get(t.section_index as usize).ok_or_else(|| FormatError::Invalid(format!("{n}: section index")))?;
            if t.offset < s.offset || end > s.offset + s.bytes {
                return invalid(format!("{n}: range leaves its section"));
            }
            if i > 0 && prev_end > t.offset {
                return invalid(format!("{n}: overlaps {} (or the table is not sorted)", tensors[i - 1].name));
            }
            prev_end = end;
            match t.format() {
                Some(f) if f.is_tiled() => {
                    let tr = t.tile_rows as u64;
                    if t.stride_bytes % header.align_tile as u64 != 0
                        || tr == 0
                        || t.shape[0] as u64 % tr != 0
                        || Some(t.bytes) != (t.shape[0] as u64 / tr).checked_mul(t.stride_bytes)
                    {
                        return invalid(format!("{n}: tiled stride/bytes"));
                    }
                }
                Some(f) if f.is_expert() => {
                    if Some(t.bytes) != (t.shape[0] as u64).checked_mul(t.stride_bytes) {
                        return invalid(format!("{n}: expert bytes ≠ shape[0] × stride"));
                    }
                    if f == TensorFormat::W25Q2 && t.aux != W25_SIGN_MASK {
                        return invalid(format!("{n}: W25 sign mask {:#x} is not the one the kernels are built for", t.aux));
                    }
                }
                Some(TensorFormat::RawE4M3) => {
                    let scale = u32::try_from(t.aux).ok().map(f32::from_bits).filter(|s| s.is_finite() && *s > 0.0);
                    if scale.is_none() {
                        return invalid(format!("{n}: {:#x} is not the scale of its codes, a positive FP32", t.aux));
                    }
                }
                _ => {}
            }
            // Only one of the two would be served. A role of a later version may have several.
            if let (Some(first), Some(role)) = (idx.insert((t.role, t.layer), i), t.role()) {
                return invalid(format!("{n}: a second {role:?} in layer {}, after {}", t.layer, tensors[first].name));
            }
            // By name as well, whatever the role: `by_name` would find the first of them only.
            if let Some(first) = names.insert(n.as_str(), i) {
                return invalid(format!("tensors {first} and {i} have one name, {n}"));
            }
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

    /// Opens `path` and applies rule 1 with two small `pread`s (§7.4 step 1).
    fn open_head(path: &Path) -> Result<(FileHeader, FileFooter, File), FormatError> {
        let f = File::open(path).map_err(|e| FormatError::io(path.display(), e))?;
        let len = f.metadata().map_err(|e| FormatError::io(path.display(), e))?.len();
        let mut read = |off: u64, n: usize| -> Result<Vec<u8>, FormatError> {
            let mut b = vec![0u8; n];
            f.read_exact_at(&mut b, off).map_err(|e| FormatError::io(path.display(), e))?;
            Ok(b)
        };
        let (header, footer) = Artifact::parse_head(len, &mut read)?;
        Ok((header, footer, f))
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

    /// Bytes of the payload region `[payload_offset, footer_offset)`, but for the image encoder at its end: no kernel
    /// reads that where it lies.
    pub fn payload_span(&self) -> u64 {
        let vision = self.sections.iter().find(|s| s.kind() == Some(SectionKind::Vision)).map(|s| s.offset);
        let last = vision.filter(|&at| self.sections.iter().all(|s| s.offset <= at));
        last.unwrap_or(self.header.footer_offset) - self.header.payload_offset
    }

    /// Whether `s` is a payload section: its kind says so, and where the kind is unknown, its place.
    pub(crate) fn is_payload(&self, s: &SectionEntry) -> bool {
        s.kind().map_or(s.offset >= self.header.payload_offset, |k| !k.is_meta())
    }

    /// Whether `payload_blake3` is the digest of the payload sections' digests. A writer that knows more kinds
    /// than this version counts in all of them (§3.1); one that does not leaves out the ones it ignores.
    pub(crate) fn payload_digest_agrees(&self) -> bool {
        let digest = |unknown: bool| {
            let mut h = blake3::Hasher::new();
            for s in self.sections.iter().filter(|s| self.is_payload(s) && (unknown || s.kind().is_some())) {
                h.update(&s.blake3);
            }
            *h.finalize().as_bytes()
        };
        digest(true) == self.header.payload_blake3 || digest(false) == self.header.payload_blake3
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

    /// Whether a backend without a device serves this policy (the host mapping).
    pub fn is_host(self) -> bool {
        matches!(self, ResidencyPolicy::Auto | ResidencyPolicy::Host)
    }

    /// The refusal of a device tier asked of a backend without a device.
    pub fn needs_device(self) -> FormatError {
        FormatError::Unsupported(format!("residency {self:?} needs the CUDA backend (build with --features cuda)"))
    }
}

/// `--mlock` (§7.4 step 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MlockPolicy {
    /// Lock the sections a device reads from the page cache when nothing else pins them (tiers A′
    /// and `hybrid`; tier A where registration does not page-lock), if `RLIMIT_MEMLOCK` allows.
    /// Never on the host tier. On the copy tiers only what is about to be copied, until it is.
    #[default]
    Auto,
    /// Lock every section served from the mapping; the load fails if the kernel refuses.
    On,
    Off,
}

impl MlockPolicy {
    pub fn from_name(s: &str) -> Option<MlockPolicy> {
        Some(match s {
            "auto" => MlockPolicy::Auto,
            "on" => MlockPolicy::On,
            "off" => MlockPolicy::Off,
            _ => return None,
        })
    }
}

/// Load-time options of `MmapStore`.
#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    pub residency: ResidencyPolicy,
    /// Host tier: `madvise(MADV_POPULATE_READ)` the payload (step 5 of §7.4). The device tiers
    /// populate what the device reads through the mapping whatever this says.
    pub populate: bool,
    /// Run the streaming kernel once over zero-copy sections so the device's page-table entries
    /// exist before the first request (otherwise the first read of each page faults on the GPU).
    pub prefault: bool,
    /// `posix_fadvise(DONTNEED)` the file ranges copied into device or pinned memory. Off by
    /// default: the page-cache copy is reclaimable, and keeping it makes the next start a copy
    /// from memory instead of a read of 32 or 54 GB from disk. Where memory has no room for both, the ranges
    /// copied first are given back all the same ([`ROOM_BESIDE`]).
    pub drop_page_cache: bool,
    /// The memory that the machine can still give, in bytes. `None`: what `/proc/meminfo` says.
    pub available: Option<u64>,
    /// The free memory in blocks that a device driver can use, in bytes, each time it is asked for. `None`: what
    /// `/proc/buddyinfo` says.
    pub free: Option<u64>,
    /// What the start allocates when the weights are placed ([`ROOM_BESIDE`]).
    pub beside: u64,
    /// Threads of step 5, 1 to [`POPULATE_THREADS`].
    pub populate_threads: usize,
    /// How far step 5 may be ahead of the copies into device memory ([`POPULATE_AHEAD`]).
    pub populate_ahead: u64,
    /// What step 3 recomputes. The serving default trusts `index_blake3` for the metadata blobs.
    pub validation: Validation,
    /// Step 7.
    pub mlock: MlockPolicy,
    /// `posix_fadvise(WILLNEED)` on each payload section before it is populated (step 4 as first
    /// written). Off by default: on a cold cache the kernel's read-ahead for `fadvise` fills the
    /// page cache with small folios, which is the slow state of M0_NOTES.md §4.2; a section read
    /// in by step 5 through the `MADV_HUGEPAGE` mapping arrives in 2 MiB folios.
    pub willneed: bool,
    /// `serve --verify-payload`: check every payload checksum through the mapping before use.
    pub verify_payload: bool,
    /// Read `FilePmdMapped` of the mapping from `/proc/self/smaps` into the report at the end of
    /// the load. It is outside every stage time but not free (measured: 2–5 ms for 3.5 GiB mapped
    /// with 2 MiB entries, 13 ms with 4 KiB ones), so the serving path turns it off and asks
    /// [`MmapStore::pmd_mapped_bytes`] once it is ready.
    pub measure_pmd: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions {
            residency: ResidencyPolicy::Auto,
            populate: true,
            prefault: true,
            drop_page_cache: false,
            available: None,
            free: None,
            beside: ROOM_BESIDE,
            populate_threads: POPULATE_THREADS,
            populate_ahead: POPULATE_AHEAD,
            validation: Validation::Serving,
            mlock: MlockPolicy::Auto,
            willneed: false,
            verify_payload: false,
            measure_pmd: true,
        }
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

    /// Gives the pages of section `[off, off + len)` of `file`, whose mapping this is, back to the machine. The kernel
    /// keeps what is still mapped, so that goes first, and a page of which only a part is named: no two sections share one.
    fn give_back(&self, file: &File, off: u64, len: u64) {
        let len = len.next_multiple_of(4096);
        self.advise(off, len, libc::MADV_DONTNEED);
        crate::pagecache::drop_range(file, off, len);
    }

    /// Makes `[off, off + len)` present in the page tables, reading it in if it is not cached
    /// (`MADV_POPULATE_READ`). The error is the `errno` of the calling thread.
    fn populate_range(&self, off: u64, len: u64) -> Result<(), i32> {
        if self.advise(off, len, MADV_POPULATE_READ) {
            return Ok(());
        }
        match std::io::Error::last_os_error().raw_os_error() {
            // A kernel older than 5.14 does not know the advice: fault the pages in by reading them.
            Some(libc::EINVAL) => {
                self.touch(off, len);
                Ok(())
            }
            e => Err(e.unwrap_or(libc::EIO)),
        }
    }

    /// Reads one byte of every 4 KiB page of `[off, off + len)`.
    fn touch(&self, off: u64, len: u64) -> u64 {
        let b = &self.bytes()[off as usize..(off + len) as usize];
        let mut sum = 0u64;
        for i in (0..b.len()).step_by(4096) {
            // SAFETY: `i < b.len()`; the volatile read keeps the access from being optimised away.
            sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(b.as_ptr().add(i)) } as u64);
        }
        sum
    }

    /// `mlock2(MLOCK_ONFAULT)`: a page stays resident once it is present; nothing is read in.
    fn lock_onfault(&self, off: u64, len: u64) -> std::io::Result<()> {
        // SAFETY: the range lies inside our mapping; locking changes no memory contents.
        let rc = unsafe { libc::syscall(libc::SYS_mlock2, self.base.add(off as usize) as *const libc::c_void, len as libc::size_t, MLOCK_ONFAULT) };
        if rc == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }

    fn unlock(&self, off: u64, len: u64) {
        // SAFETY: the range lies inside our mapping.
        unsafe { libc::munlock(self.base.add(off as usize) as *const libc::c_void, len as usize) };
    }

    /// Reads `[off, off + len)` in for a kernel that is about to copy it. With `lock` the pages stay until
    /// [`Mapping::unlock`]; a kernel that refuses the lock (`RLIMIT_MEMLOCK`) most likely keeps them that long anyway.
    fn hold(&self, off: u64, len: u64, lock: bool) -> Result<(), i32> {
        if lock {
            let _ = self.lock_onfault(off, len);
        }
        self.populate_range(off, len)?;
        // Only a page that the CPU has read is marked as accessed. The GPU faults on each of the others: 13 GB/s and not
        // 100 where the file is in folios of 4 KiB.
        self.touch(off, len);
        Ok(())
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
/// `MLOCK_ONFAULT` (Linux ≥ 4.4).
const MLOCK_ONFAULT: libc::c_uint = 1;
/// At most this many threads populate at once (§7.4 step 5).
pub const POPULATE_THREADS: usize = 8;
/// The unit of step 5. A section is populated in 2 MiB-aligned chunks of this size taken from one
/// queue, so every thread stays busy until the last section is in, whatever the section sizes are
/// (the reference artifact has one 4 GB section and 28 of 0.9 GB).
const POPULATE_CHUNK: u64 = 64 << 20;
/// How far step 5 may be ahead of the copies into device memory. A file and its copy do not always fit into
/// memory side by side: 54 GB twice are most of a GB10. Pages that were read in long before their copy
/// are gone again when the kernel comes to them, and it waits for the drive page by page. While it does, the GPU
/// cannot turn to another program. If one wants it and the drive is busy, the driver gives up after 4 s: Xid 109,
/// and "an illegal memory access" for the load.
pub const POPULATE_AHEAD: u64 = 2 << 30;

/// What a start needs beside the file and its copy: the slots and their caches, the kernels, other programs.
/// If there is no room for all of it, the kernel takes the pages of the file back that were used longest ago. Of a
/// file that an earlier start has read in, those are the ones that are copied next. So the loader gives back what
/// it has copied, until as much is free as the start has yet to allocate. Memory that the kernel can take back is not
/// enough, nor what is free in single pages: the driver takes blocks of 64 KiB and more, and waited up to 16 s of a start
/// for the kernel to make them out of the pages of files. But it gives back no more than is missing and
/// half of what the start has yet to allocate: the rest is memory that other files hold. Otherwise they would stay, and every
/// start would read its own file from the drive.
pub const ROOM_BESIDE: u64 = 16 << 30;

/// `sections` cut into `(offset, bytes)` chunks of at most `chunk` bytes, in the order given.
fn populate_chunks(sections: &[(usize, SectionEntry)], chunk: u64) -> Vec<(u64, u64)> {
    let mut out = vec![];
    for (_, s) in sections {
        let mut off = s.offset;
        while off < s.offset + s.bytes {
            let n = chunk.min(s.offset + s.bytes - off);
            out.push((off, n));
            off += n;
        }
    }
    out
}

/// Step 5 beside the copies of tier C: threads that read the chunks in, never more than `ahead` bytes before
/// the copy, and the one thread that copies them in the same order.
struct ReadAhead<'a> {
    map: &'a Mapping,
    chunks: Vec<(u64, u64)>,
    ahead: u64,
    /// Whether the pages are locked from when they are read in until they are copied.
    lock: bool,
    next: AtomicUsize,
    state: Mutex<AheadState>,
    changed: Condvar,
}

struct AheadState {
    /// Per chunk: its pages were read in.
    present: Vec<bool>,
    /// Bytes of the chunks that were copied.
    copied: u64,
    /// The first `errno`, 0 for none.
    errno: i32,
    /// The copying side is through, or has failed.
    over: bool,
}

impl<'a> ReadAhead<'a> {
    fn new(map: &'a Mapping, sections: &[(usize, SectionEntry)], ahead: u64, lock: bool) -> ReadAhead<'a> {
        let chunks = populate_chunks(sections, POPULATE_CHUNK);
        let state = Mutex::new(AheadState { present: vec![false; chunks.len()], copied: 0, errno: 0, over: false });
        ReadAhead { map, chunks, ahead, lock, next: AtomicUsize::new(0), state, changed: Condvar::new() }
    }

    fn state(&self) -> MutexGuard<'_, AheadState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, f: impl FnOnce(&mut AheadState)) {
        f(&mut self.state());
        self.changed.notify_all();
    }

    /// What each reading thread does.
    fn read_in(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(&(off, len)) = self.chunks.get(i) else { return };
            let before: u64 = self.chunks[..i].iter().map(|c| c.1).sum();
            let st = self.changed.wait_while(self.state(), |s| !s.over && s.errno == 0 && before + len > s.copied + self.ahead.max(len));
            let st = st.unwrap_or_else(PoisonError::into_inner);
            if st.over || st.errno != 0 {
                return;
            }
            drop(st);
            let read = self.map.hold(off, len, self.lock);
            self.change(|s| match read {
                Ok(()) => s.present[i] = true,
                Err(errno) => s.errno = errno,
            });
        }
    }

    /// Waits until chunk `i` was read in; returns the seconds.
    fn wait(&self, i: usize) -> Result<f64, FormatError> {
        let t = Instant::now();
        let st = self.changed.wait_while(self.state(), |s| !s.present[i] && s.errno == 0).unwrap_or_else(PoisonError::into_inner);
        match st.errno {
            0 => Ok(t.elapsed().as_secs_f64()),
            errno => Err(populate_err(errno)),
        }
    }

    /// A chunk of `len` bytes was copied.
    fn copied(&self, len: u64) {
        self.change(|s| s.copied += len);
    }
}

/// Ends the reading threads when the copying side leaves, whichever way it does.
struct Over<'a, 'b>(&'a ReadAhead<'b>);

impl Drop for Over<'_, '_> {
    fn drop(&mut self) {
        self.0.change(|s| s.over = true);
    }
}

fn populate_err(errno: i32) -> FormatError {
    FormatError::Io(format!("MADV_POPULATE_READ: {}", std::io::Error::from_raw_os_error(errno)))
}

/// The soft `RLIMIT_MEMLOCK` in bytes; `None` when it is unlimited or cannot be read.
fn memlock_limit() -> Option<u64> {
    let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `rl` is a valid out-pointer for the duration of the call.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
    (rc == 0 && rl.rlim_cur != libc::RLIM_INFINITY).then_some(rl.rlim_cur)
}

/// The free memory that a device driver gets without waiting, in bytes: what lies in blocks of 64 KiB and more. `None`
/// if the kernel does not say.
fn free_memory() -> Option<u64> {
    Some(free_blocks(&std::fs::read_to_string("/proc/buddyinfo").ok()?))
}

/// Of `/proc/buddyinfo`, a line `Node 0, zone Normal 3 1 …` with the free blocks of 1, 2, 4 … pages, the bytes in blocks
/// of 64 KiB and more.
fn free_blocks(buddyinfo: &str) -> u64 {
    let zone = |line: &str| line.split_whitespace().skip(4).enumerate().map(|(k, n)| (4096u64 << k, n.parse().unwrap_or(0u64))).collect::<Vec<_>>();
    buddyinfo.lines().flat_map(zone).filter(|(block, _)| *block >= 64 << 10).map(|(block, n)| block * n).sum()
}

/// Where one section's bytes live for the kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// The kernels dereference the host mapping (reference backend, tiers A and A′).
    Host,
    /// A copy in backend memory (tiers B and C).
    Copy(Buf),
}

/// What making the payload resident cost (WEIGHT_FORMAT.md §7.4; gate G-C0). Times are seconds
/// spent inside the loader: the two halves of a load ([`MmapStore::prepare`], then
/// [`MmapStore::place_on`]) may run with other start-up work in between or beside them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadReport {
    pub residency: &'static str,
    /// Steps 1–4: header, footer and index checks; `mmap`; advice.
    pub map_s: f64,
    /// The part of `map_s` spent checking: header, footer, `index_blake3`, tables (steps 1 and 3).
    pub verify_s: f64,
    /// `MADV_POPULATE_READ` of the sections served from the page cache (step 5), and how long the
    /// copies into device memory had to wait for theirs, which are read in beside them.
    pub populate_s: f64,
    /// `cudaHostRegister` (tier A, step 6).
    pub register_s: f64,
    /// Device or pinned allocations (tiers B, C).
    pub alloc_s: f64,
    /// Filling those allocations from the file.
    pub copy_s: f64,
    /// Holding the device's copies against the artifact's CRC32C (tier C); not part of `copy_s`.
    pub check_s: f64,
    /// First streaming pass over the zero-copy sections (device page-table entries).
    pub prefault_s: f64,
    /// `mlock2(MLOCK_ONFAULT)` (step 7).
    pub mlock_s: f64,
    /// `--verify-payload`; not part of `map_s`.
    pub verify_payload_s: f64,
    pub total_s: f64,
    /// Bytes of the index region `[4096, payload_offset)` that step 3 hashed.
    pub index_bytes: u64,
    pub device_bytes: u64,
    pub pinned_bytes: u64,
    /// Bytes served zero-copy from the page cache (registered or pageable).
    pub zero_copy_bytes: u64,
    /// Bytes locked by step 7.
    pub mlocked_bytes: u64,
    /// Bytes of the mapping the host maps with 2 MiB entries after the load.
    pub pmd_mapped_bytes: u64,
}

/// A backend's failure as this crate's error. A device that is out of memory or has failed keeps a kind of its
/// own: whoever reads `Io` as a file that cannot be read would send the operator to the file, and a command would
/// end with the exit code of an I/O error.
fn backend_err(e: BackendError) -> FormatError {
    match e {
        BackendError::Unsupported(m) => FormatError::Unsupported(m),
        BackendError::OutOfMemory(_) => FormatError::OutOfMemory(e.to_string()),
        other => FormatError::Device(other.to_string()),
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
        MmapStore::open_host(path, opts).map(|(store, _)| store)
    }

    /// [`MmapStore::open_with`], with what the load cost.
    pub fn open_host(path: &Path, opts: OpenOptions) -> Result<(MmapStore, LoadReport), FormatError> {
        if !opts.residency.is_host() {
            return Err(opts.residency.needs_device());
        }
        let (store, rep) = MmapStore::prepare(path, &opts)?;
        store.finish_host(&opts, rep)
    }

    /// Steps 1–4 of §7.4, in order: the header and footer checks, the 2 MiB-congruent mapping,
    /// the index check, the tables and the inventory, the advice. It needs no backend and touches
    /// no payload byte (unless `opts.verify_payload`), so a caller may run it beside device creation
    /// and finish with [`MmapStore::place_on`]. The store it returns is the host mapping.
    pub fn prepare(path: &Path, opts: &OpenOptions) -> Result<(MmapStore, LoadReport), FormatError> {
        let t0 = Instant::now();
        let (header, footer, file) = Artifact::open_head(path)?;
        let head_s = t0.elapsed().as_secs_f64();
        let map = Mapping::new(&file, header.file_bytes as usize, header.align_section as usize)?;
        // The index is hashed where it is mapped: no copy, and the tables are parsed from the
        // bytes that were hashed.
        let t = Instant::now();
        let p0 = header.payload_offset;
        let art = Artifact::parse_index(header, footer, &map.bytes()[4096..p0 as usize], opts.validation)?;
        let params = meta(&art, map.bytes(), MetaKind::Params).ok_or_else(|| FormatError::Invalid("no META_PARAMS".into()))?;
        crate::contents::check(&art, params)?;
        let verify_s = head_s + t.elapsed().as_secs_f64();
        let span = art.payload_span();
        // Failures are not fatal: the kernel may not support huge pages here. With the advice, a
        // page that is not cached yet is read in as part of a 2 MiB folio and mapped with one entry.
        if !map.advise(p0, span, libc::MADV_HUGEPAGE) {
            tracing::debug!("MADV_HUGEPAGE not applied");
        }
        map.advise(p0, span, libc::MADV_DONTDUMP);
        let places = vec![Place::Host; art.sections.len()];
        let store = MmapStore { art, map, file, residency: Residency::HostOnly, places, registered: None };
        if opts.willneed {
            for (_, s) in store.payload_sections() {
                // SAFETY: plain advisory syscall on our own descriptor.
                unsafe { libc::posix_fadvise(store.file.as_raw_fd(), s.offset as libc::off_t, s.bytes as libc::off_t, libc::POSIX_FADV_WILLNEED) };
            }
        }
        let mut rep = LoadReport { residency: "host", verify_s, map_s: t0.elapsed().as_secs_f64(), index_bytes: p0 - 4096, ..Default::default() };
        if opts.verify_payload {
            let t = Instant::now();
            store.verify_payload()?;
            rep.verify_payload_s = t.elapsed().as_secs_f64();
        }
        rep.total_s = t0.elapsed().as_secs_f64();
        Ok((store, rep))
    }

    /// The host tier's steps 5, 7 and 8.
    fn finish_host(self, opts: &OpenOptions, mut rep: LoadReport) -> Result<(MmapStore, LoadReport), FormatError> {
        let t0 = Instant::now();
        let sections = self.payload_sections();
        if opts.populate {
            self.populate(&sections, opts.populate_threads)?;
            rep.populate_s = t0.elapsed().as_secs_f64();
        }
        if opts.mlock == MlockPolicy::On {
            (rep.mlocked_bytes, rep.mlock_s) = self.lock(&sections, true)?;
        }
        self.advise_random_access();
        rep.residency = "host";
        rep.total_s += t0.elapsed().as_secs_f64();
        if opts.measure_pmd {
            rep.pmd_mapped_bytes = self.map.pmd_mapped_bytes();
        }
        tracing::info!(
            tensors = self.art.tensors.len(),
            file_bytes = self.art.header.file_bytes,
            residency = rep.residency,
            verify_s = rep.verify_s,
            map_s = rep.map_s,
            populate_s = rep.populate_s,
            total_s = rep.total_s,
            "artifact mapped"
        );
        Ok((self, rep))
    }

    /// The payload sections a tier makes resident, hot ones first, then by offset. The n-gram table
    /// is none of them: larger than all of a model but its experts, and read a few rows a token, it
    /// stays in the mapping, and in the page cache as far as there is room. The image encoder is none either:
    /// who wants it copies its tensors.
    fn payload_sections(&self) -> Vec<(usize, SectionEntry)> {
        let resident = |s: &SectionEntry| s.bytes > 0 && s.kind().is_some_and(|k| !k.is_meta() && !matches!(k, SectionKind::Ngram | SectionKind::Vision));
        let mut order: Vec<(usize, SectionEntry)> = self.art.sections.iter().cloned().enumerate().filter(|(_, s)| resident(s)).collect();
        order.sort_by_key(|(_, s)| (s.flags & SECTION_HOT == 0, s.offset));
        order
    }

    /// Step 5: `MADV_POPULATE_READ` over `sections` in the order given, from `threads` threads
    /// (at most [`POPULATE_THREADS`]) that share one queue of chunks.
    fn populate(&self, sections: &[(usize, SectionEntry)], threads: usize) -> Result<(), FormatError> {
        let chunks = populate_chunks(sections, POPULATE_CHUNK);
        let threads = threads.clamp(1, POPULATE_THREADS).min(chunks.len());
        let (next, failed, map) = (AtomicUsize::new(0), AtomicI32::new(0), &self.map);
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= chunks.len() || failed.load(Ordering::Relaxed) != 0 {
                break;
            }
            if let Err(errno) = map.populate_range(chunks[i].0, chunks[i].1) {
                let _ = failed.compare_exchange(0, errno, Ordering::Relaxed, Ordering::Relaxed);
            }
        };
        if threads <= 1 {
            work();
        } else {
            std::thread::scope(|sc| {
                for _ in 1..threads {
                    sc.spawn(work);
                }
                work();
            });
        }
        match failed.load(Ordering::Relaxed) {
            0 => Ok(()),
            errno => Err(populate_err(errno)),
        }
    }

    /// Copies section `s` from the mapping to backend memory at `dst`, a chunk in each launch. `ready` is called
    /// before each chunk and returns when its pages are there ([`POPULATE_AHEAD`]), `copied` after it.
    fn copy_section(
        &self,
        backend: &mut dyn Backend,
        dst: u64,
        s: &(usize, SectionEntry),
        kernel_copy: bool,
        ready: &mut dyn FnMut(u64, u64) -> Result<(), FormatError>,
        copied: &mut dyn FnMut(u64, u64),
    ) -> Result<(), FormatError> {
        for (off, len) in populate_chunks(std::slice::from_ref(s), POPULATE_CHUNK) {
            ready(off, len)?;
            self.copy_range(backend, dst + (off - s.1.offset), off, len, kernel_copy)?;
            copied(off, len);
        }
        Ok(())
    }

    /// Copies `[off, off + len)` of the mapping to backend memory at `dst`.
    fn copy_range(&self, backend: &mut dyn Backend, dst: u64, off: u64, len: u64, kernel_copy: bool) -> Result<(), FormatError> {
        let src = &self.map.bytes()[off as usize..(off + len) as usize];
        // Whole 16-byte words through the streaming kernel when the device can read the mapping;
        // the rest (or everything, elsewhere) as ordered host writes.
        let mut done = 0u64;
        if kernel_copy {
            let n16 = len / 16 * 16;
            if n16 > 0 && backend.stream_copy(dst, src.as_ptr() as u64, n16).map_err(backend_err)?.is_some() {
                done = n16;
            }
        }
        if done < len {
            backend.write(dst + done, &src[done as usize..]).map_err(backend_err)?;
        }
        Ok(())
    }

    /// Holds the backend's copy of section `i` against the CRC32C the artifact stores of each of its
    /// tensors, and copies the section once more when one differs. A program that runs on damaged
    /// weights still answers, only with other tokens, so nothing later would notice. Identical checksum failures
    /// may indicate a damaged file; differing failures suggest an unstable device copy ([`FormatError::Device`])
    /// and another start may go well. Returns the seconds taken; does nothing on a backend without the kernel.
    /// `all_done` is called before the second copy, and returns when the pages of the first are unlocked.
    fn check_copy(
        &self,
        backend: &mut dyn Backend,
        dst: u64,
        section: &(usize, SectionEntry),
        kernel_copy: bool,
        lock: bool,
        all_done: &dyn Fn(),
    ) -> Result<f64, FormatError> {
        let t0 = Instant::now();
        let (i, s) = section;
        if self.art.header.checksum_kind & CHECKSUM_CRC32C != 0 {
            if let Some(first) = self.damaged_copy(backend, dst, *i, s)? {
                tracing::warn!("device memory holds a damaged copy of {first}; copying section {i} again");
                all_done();
                let mut again = |off, len| if kernel_copy { self.map.hold(off, len, lock).map_err(populate_err) } else { Ok(()) };
                let mut copied = |off, len| {
                    if lock {
                        self.map.unlock(off, len)
                    }
                };
                self.copy_section(backend, dst, section, kernel_copy, &mut again, &mut copied)?;
                if let Some(what) = self.damaged_copy(backend, dst, *i, s)? {
                    if what != first {
                        return Err(FormatError::Device(format!(
                            "device memory holds a damaged copy of {what}, and the copy before was damaged in another way"
                        )));
                    }
                    return Err(FormatError::Checksum(format!("device memory holds a damaged copy of {what} (`--verify-payload` checks the file itself)")));
                }
            }
        }
        Ok(t0.elapsed().as_secs_f64())
    }

    /// The first tensor of section `i` whose copy, at `dst` for the section's first byte, does not
    /// have the artifact's CRC32C.
    fn damaged_copy(&self, backend: &mut dyn Backend, dst: u64, i: usize, s: &SectionEntry) -> Result<Option<String>, FormatError> {
        for t in self.art.tensors.iter().filter(|t| t.section_index as usize == i) {
            match backend.crc32c(dst + (t.offset - s.offset), t.bytes).map_err(backend_err)? {
                None => break,
                Some(crc) if crc != t.crc32c => {
                    return Ok(Some(format!("tensor {}: its CRC32C is {crc:#010x}, the artifact has {:#010x}", t.name, t.crc32c)));
                }
                Some(_) => {}
            }
        }
        Ok(None)
    }

    /// Step 7: `mlock2(MLOCK_ONFAULT)` on `sections`; returns the bytes locked and the seconds
    /// taken. Strict (`--mlock on`): a refusal is an error. Otherwise (`auto`) nothing is locked
    /// when `RLIMIT_MEMLOCK` is below the total or the kernel refuses, and the load goes on.
    fn lock(&self, sections: &[(usize, SectionEntry)], strict: bool) -> Result<(u64, f64), FormatError> {
        let t = Instant::now();
        let want: u64 = sections.iter().map(|(_, s)| s.bytes).sum();
        let limit = memlock_limit();
        if !strict && limit.is_some_and(|l| l < want) {
            tracing::info!(
                want_bytes = want,
                rlimit_memlock = limit.unwrap_or(0),
                "--mlock auto: RLIMIT_MEMLOCK is below the bytes served from the page cache; not locking"
            );
            return Ok((0, 0.0));
        }
        for (k, (_, s)) in sections.iter().enumerate() {
            if let Err(e) = self.map.lock_onfault(s.offset, s.bytes) {
                for (_, done) in &sections[..k] {
                    self.map.unlock(done.offset, done.bytes);
                }
                let limit = limit.map_or("unlimited".to_string(), |l| format!("{l} bytes"));
                if strict {
                    return Err(FormatError::Io(format!("mlock2(MLOCK_ONFAULT) of {} bytes at offset {}: {e} (RLIMIT_MEMLOCK is {limit})", s.bytes, s.offset)));
                }
                tracing::info!("--mlock auto: mlock2 refused ({e}; RLIMIT_MEMLOCK is {limit}); not locking");
                return Ok((0, t.elapsed().as_secs_f64()));
            }
        }
        Ok((want, t.elapsed().as_secs_f64()))
    }

    /// Step 8: `EMBED` and `NGRAM` are read one row at a time. Nothing has read `NGRAM` in, and where
    /// huge pages are advised the kernel reads 2 MiB for a row of 128 bytes, whatever else it is told.
    fn advise_random_access(&self) {
        for s in self.art.sections.iter().filter(|s| s.bytes > 0) {
            if s.kind() == Some(SectionKind::Ngram) {
                self.map.advise(s.offset, s.bytes, libc::MADV_NOHUGEPAGE);
            }
            if matches!(s.kind(), Some(SectionKind::Embed | SectionKind::Ngram)) {
                self.map.advise(s.offset, s.bytes, libc::MADV_RANDOM);
            }
        }
    }

    /// `serve --verify-payload`: the BLAKE3 of every payload section, the CRC32C of every tensor
    /// and `payload_blake3`, read through the mapping — the bytes checked are the bytes served,
    /// and a cold file comes in through the huge-page mapping. Returns the payload bytes hashed.
    /// Sections of an unknown kind are not served and not read. Padding is `convert --verify`'s to check.
    pub fn verify_payload(&self) -> Result<u64, FormatError> {
        use rayon::prelude::*;
        let (art, bytes) = (&self.art, self.map.bytes());
        let sections: Vec<(usize, &SectionEntry)> = art.sections.iter().enumerate().filter(|(_, s)| s.kind().is_some_and(|k| !k.is_meta())).collect();
        let check = |&(i, s): &(usize, &SectionEntry)| -> Result<(), FormatError> {
            let mut h = blake3::Hasher::new();
            h.update_rayon(&bytes[s.offset as usize..(s.offset + s.bytes) as usize]);
            if *h.finalize().as_bytes() != s.blake3 {
                return Err(FormatError::Checksum(format!("section {i} ({}) BLAKE3", s.kind().map_or("?", |k| k.name()))));
            }
            art.tensors.par_iter().filter(|t| t.section_index as usize == i).try_for_each(|t| {
                if crc32c(&bytes[t.offset as usize..(t.offset + t.bytes) as usize]) != t.crc32c {
                    return Err(FormatError::Checksum(format!("tensor {} CRC32C", t.name)));
                }
                Ok(())
            })
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("splug-verify-{i}"))
            .build()
            .map_err(|e| FormatError::Io(e.to_string()))?;
        pool.install(|| sections.par_iter().try_for_each(check))?;
        if !art.payload_digest_agrees() {
            return Err(FormatError::Checksum("payload_blake3".into()));
        }
        Ok(sections.iter().map(|(_, s)| s.bytes).sum())
    }

    /// Bytes of the mapping the kernel maps with 2 MiB entries right now (`FilePmdMapped`).
    pub fn pmd_mapped_bytes(&self) -> u64 {
        self.map.pmd_mapped_bytes()
    }

    /// Opens the artifact and makes its payload addressable by `backend`'s kernels under
    /// `opts.residency` (§7.3, §7.4). On a backend without a device (the reference backend),
    /// `auto` and `host` are the host mapping and every device tier is `Unsupported`.
    pub fn open_on(path: &Path, opts: OpenOptions, backend: &mut dyn Backend) -> Result<(MmapStore, LoadReport), FormatError> {
        // A tier the backend cannot serve is refused before the file is looked at.
        match (opts.residency, backend.device_info().is_some()) {
            (ResidencyPolicy::Auto | ResidencyPolicy::Host, false) => return MmapStore::open_host(path, opts),
            (other, false) => return Err(other.needs_device()),
            (ResidencyPolicy::Host, true) => return Err(FormatError::Unsupported("residency host is the reference backend's".into())),
            _ => {}
        }
        let (store, rep) = MmapStore::prepare(path, &opts)?;
        store.place_on(opts, backend, rep)
    }

    /// Steps 5–8 of §7.4 on `backend`, for a store and report that come from
    /// [`MmapStore::prepare`]: populate beside the device allocations, register or copy, lock. A load
    /// that fails has given back all it took: the backend may be asked for another tier next.
    pub fn place_on(self, opts: OpenOptions, backend: &mut dyn Backend, mut rep: LoadReport) -> Result<(MmapStore, LoadReport), FormatError> {
        let t0 = Instant::now();
        let info = backend.device_info();
        let policy = match (opts.residency, &info) {
            (ResidencyPolicy::Auto | ResidencyPolicy::Host, None) => return self.finish_host(&opts, rep),
            (other, None) => return Err(other.needs_device()),
            (ResidencyPolicy::Host, Some(_)) => return Err(FormatError::Unsupported("residency host is the reference backend's".into())),
            // Device memory streams fastest on every device measured so far (ADR-002, M0 update).
            (ResidencyPolicy::Auto, Some(_)) => ResidencyPolicy::Device,
            (p, Some(_)) => p,
        };
        let info = info.expect("checked above");
        let mut store = self;
        if let Err(e) = store.place(policy, &info, &opts, backend, &mut rep) {
            // `unload` asks for a backend with no work in flight, and the step that failed may have left some.
            // Whatever comes of the clean-up, what the caller has to know is why the load failed.
            let _ = backend.sync();
            let _ = store.unload(backend);
            return Err(e);
        }
        store.advise_random_access();
        store.residency = match policy {
            ResidencyPolicy::Hybrid => Residency::Hybrid,
            ResidencyPolicy::Registered => Residency::Registered,
            ResidencyPolicy::Pageable => Residency::Pageable,
            ResidencyPolicy::Pinned => Residency::Pinned,
            _ => Residency::Device,
        };
        rep.residency = store.residency.name();
        rep.total_s += t0.elapsed().as_secs_f64();
        if opts.measure_pmd {
            rep.pmd_mapped_bytes = store.map.pmd_mapped_bytes();
        }
        tracing::info!(
            tensors = store.art.tensors.len(),
            file_bytes = store.art.header.file_bytes,
            residency = rep.residency,
            verify_s = rep.verify_s,
            map_s = rep.map_s,
            populate_s = rep.populate_s,
            register_s = rep.register_s,
            alloc_s = rep.alloc_s,
            copy_s = rep.copy_s,
            check_s = rep.check_s,
            prefault_s = rep.prefault_s,
            mlock_s = rep.mlock_s,
            total_s = rep.total_s,
            "artifact resident"
        );
        Ok((store, rep))
    }

    /// The steps of [`MmapStore::place_on`] that can fail. A buffer or a registration is recorded in the store
    /// before anything else can go wrong, so that [`MmapStore::unload`] knows of it.
    fn place(
        &mut self,
        policy: ResidencyPolicy,
        info: &SpkDeviceInfo,
        opts: &OpenOptions,
        backend: &mut dyn Backend,
        rep: &mut LoadReport,
    ) -> Result<(), FormatError> {
        let pageable = info.pageable_memory_access != 0 && info.pageable_uses_host_page_tables != 0;
        let sections = self.payload_sections();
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
        // The device reads through the mapping what it serves zero-copy and what a kernel copies, and both
        // are populated; `pread` (pinned) and `cudaMemcpy` (devices without pageable access) want no populated
        // mapping: the latter is 2.5× slower from one on the GB10. What is served is read in whole, what is copied
        // only a little before its copy (`POPULATE_AHEAD`), beside the allocations, which cost up to a second.
        let kernel_copy = !pinned && pageable;
        let t = Instant::now();
        let store = &*self;
        let sum = |of: &[(usize, SectionEntry)]| of.iter().map(|(_, s)| s.bytes).sum::<u64>();
        let available = opts.available.or_else(|| sparkplug_core::telemetry::MemInfo::read().map(|m| m.available)).unwrap_or(u64::MAX);
        // How many bytes there is no room for. If any, what is about to be copied is locked: elsewhere nothing takes it
        // away, and the lock costs up to 40 ms a GiB.
        let missing = (2 * sum(&copied) + sum(&zero_copy) + opts.beside).saturating_sub(available);
        let short = missing > 0;
        let lock = kernel_copy && short && opts.mlock != MlockPolicy::Off;
        // Of the weights, what has no memory yet.
        let mut left = sum(&copied);
        // What was copied is given back until the rest of the start finds free memory, but not much more than is missing: the
        // next start has to read it from the drive again, and the kernel can take the pages of other files.
        let mut to_go = missing + opts.beside / 2;
        let ahead = ReadAhead::new(&store.map, if kernel_copy { &copied } else { &[] }, opts.populate_ahead, lock);
        let threads = opts.populate_threads.clamp(1, POPULATE_THREADS);
        let mut bufs = Vec::with_capacity(copied.len());
        let (made, populated, waited) = std::thread::scope(|sc| {
            let pop = (!zero_copy.is_empty()).then(|| sc.spawn(|| store.populate(&zero_copy, threads).map(|()| t.elapsed().as_secs_f64())));
            for _ in 0..threads.min(ahead.chunks.len()) {
                sc.spawn(|| ahead.read_in());
            }
            let over = Over(&ahead);
            // Unlocking and giving back walk through every page, 30 ms a GiB, which the copies need not wait for.
            let (later, jobs) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send + '_>>();
            sc.spawn(move || jobs.into_iter().for_each(|job| job()));
            // Until all of it is done so far: what is copied a second time is locked a second time.
            let all_done = || {
                let (tx, rx) = std::sync::mpsc::channel::<()>();
                let _ = later.send(Box::new(move || drop(tx)));
                let _ = rx.recv();
            };
            let (mut chunk, mut waited) = (0, 0.0);
            let made = copied.iter().try_for_each(|section| {
                let (i, s) = section;
                // Padded to the kernels' 16-byte loads; State memory is not zero-filled by the shim.
                let t = Instant::now();
                let buf = backend.alloc(s.bytes.next_multiple_of(4096), if pinned { MemClass::Staging } else { MemClass::State }).map_err(backend_err)?;
                bufs.push((*i, buf));
                rep.alloc_s += t.elapsed().as_secs_f64();
                let (t, before) = (Instant::now(), waited);
                if pinned {
                    let host = backend
                        .host_ptr(buf.dev, s.bytes)
                        .ok_or_else(|| FormatError::Unsupported("pinned memory is not host-visible on this backend".into()))?;
                    store.fill_pinned(host, s)?;
                } else {
                    let mut ready = |_, _| {
                        if kernel_copy {
                            waited += ahead.wait(chunk)?;
                            chunk += 1;
                        }
                        Ok(())
                    };
                    store.copy_section(backend, buf.dev, section, kernel_copy, &mut ready, &mut |off, len| {
                        if lock {
                            let _ = later.send(Box::new(move || store.map.unlock(off, len)));
                        }
                        ahead.copied(len);
                    })?;
                }
                rep.copy_s += t.elapsed().as_secs_f64() - (waited - before);
                if !pinned {
                    rep.check_s += store.check_copy(backend, buf.dev, section, kernel_copy, lock, &all_done)?;
                }
                left -= s.bytes;
                if opts.drop_page_cache || (short && to_go > 0 && opts.free.or_else(free_memory).unwrap_or(0) < left + opts.beside) {
                    to_go = to_go.saturating_sub(s.bytes);
                    let (off, len) = (s.offset, s.bytes);
                    let _ = later.send(Box::new(move || store.map.give_back(&store.file, off, len)));
                }
                Ok(())
            });
            drop(over);
            drop(later);
            let populated = pop.map(|h| h.join().unwrap_or_else(|_| Err(FormatError::Io("the thread that populates the page cache panicked".into()))));
            (made, populated, waited)
        });
        // The buffers there are, before the reason why there are no more.
        for (i, buf) in bufs {
            self.places[i] = Place::Copy(buf);
        }
        made?;
        // The two run beside each other.
        rep.populate_s = populated.transpose()?.unwrap_or(0.0).max(waited);
        let total = sum(&copied);
        if pinned {
            rep.pinned_bytes = total;
        } else {
            rep.device_bytes = total;
        }
        if !zero_copy.is_empty() {
            if policy == ResidencyPolicy::Registered {
                // One registration from the start of the payload to the end of the last section served,
                // rounded up to a page. Registering reads the pages in where a device walks the host's
                // page tables, so the n-gram table, which comes after them all, is left out of it.
                let t = Instant::now();
                let end = zero_copy.iter().map(|(_, s)| s.offset + s.bytes).max().expect("there are some");
                let p0 = self.art.header.payload_offset;
                let span = (end - p0).next_multiple_of(4096);
                let region = HostRegion { addr: self.map.base as u64 + p0, bytes: span.min(self.map.len as u64 - p0) };
                let dev = backend.adopt(region, true).map_err(backend_err)?;
                self.registered = Some(region);
                if dev != region.addr {
                    return Err(FormatError::Unsupported("the device address of registered memory differs from its host address".into()));
                }
                rep.register_s = t.elapsed().as_secs_f64();
            }
            rep.zero_copy_bytes = zero_copy.iter().map(|(_, s)| s.bytes).sum();
            // With host page tables `cudaHostRegister` populates but does not page-lock (§7.1), and
            // tier A′ registers nothing: the page-cache pages the device reads stay evictable.
            let unpinned = policy != ResidencyPolicy::Registered || info.pageable_uses_host_page_tables != 0;
            if opts.mlock == MlockPolicy::On || (opts.mlock == MlockPolicy::Auto && unpinned) {
                (rep.mlocked_bytes, rep.mlock_s) = self.lock(&zero_copy, opts.mlock == MlockPolicy::On)?;
            }
            if opts.prefault {
                let t = Instant::now();
                for section in &zero_copy {
                    let (addr, bytes) = (self.map.base as u64 + section.1.offset, section.1.bytes);
                    if policy != ResidencyPolicy::Registered {
                        // Advisory; a device that walks the host's page tables may not implement it.
                        let _ = backend.advise_read_mostly(addr, bytes);
                    }
                    // In chunks, so that the GPU can turn to another program between two of them.
                    for (off, len) in populate_chunks(std::slice::from_ref(section), POPULATE_CHUNK) {
                        if len >= 16 {
                            backend.stream_read(self.map.base as u64 + off, len / 16 * 16).map_err(backend_err)?;
                        }
                    }
                }
                rep.prefault_s = t.elapsed().as_secs_f64();
            }
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn section(offset: u64, bytes: u64) -> (usize, SectionEntry) {
        (0, SectionEntry { kind: SectionKind::Experts as u32, index: 0, offset, bytes, crc32c: 0, flags: 0, blake3: [0; 32] })
    }

    /// Single pages are free memory too, and of no use to the driver of a device.
    #[test]
    fn free_memory_is_counted_in_blocks_of_64_kib_and_more() {
        let text = "Node 0, zone      DMA      1      0      0      0      0      1\nNode 0, zone   Normal   9999   9999   9999   9999      3      0      2 \n";
        assert_eq!(free_blocks(text), (128 + 3 * 64 + 2 * 256) << 10);
        assert_eq!((free_blocks(""), free_blocks("no such file")), (0, 0));
        assert!(free_memory().is_none_or(|bytes| bytes > 0));
    }

    #[test]
    fn populate_chunks_cover_every_section_once_in_the_order_given() {
        let mib = 1u64 << 20;
        // A hot section listed first although it lies after the others in the file.
        let sections = [section(400 * mib, 150 * mib), section(2 * mib, 64 * mib), section(100 * mib, mib + 4096)];
        let chunks = populate_chunks(&sections, 64 * mib);
        assert_eq!(
            chunks,
            vec![(400 * mib, 64 * mib), (464 * mib, 64 * mib), (528 * mib, 22 * mib), (2 * mib, 64 * mib), (100 * mib, mib + 4096)],
            "hot first, each chunk at most 64 MiB, nothing outside a section"
        );
        assert_eq!(chunks.iter().map(|c| c.1).sum::<u64>(), sections.iter().map(|(_, s)| s.bytes).sum::<u64>());
        assert!(chunks.iter().all(|(off, _)| off % (2 * mib) == 0), "chunks of a 2 MiB-aligned section start 2 MiB-aligned");
        assert!(populate_chunks(&[section(2 * mib, 0)], 64 * mib).is_empty());
    }

    #[test]
    fn the_parallel_index_digest_is_the_serial_one() {
        for n in [0usize, 1, 4096, (1 << 20) - 1, 1 << 20, (3 << 20) + 17] {
            let data: Vec<u8> = (0..n).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes()[3]).collect();
            assert_eq!(index_digest(&data), blake3(&data), "{n} bytes");
        }
    }

    #[test]
    fn overflowing_ranges_are_invalid_not_wrapped() {
        assert_eq!(end_of(8, 16, "x"), Ok(24));
        assert!(matches!(end_of(u64::MAX - 4, 8, "tensor t"), Err(FormatError::Invalid(m)) if m.contains("tensor t")));
    }
}

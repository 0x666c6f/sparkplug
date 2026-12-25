//! Seam S3 — the load sequence of WEIGHT_FORMAT.md §7.4 on the CPU: what the serving path checks
//! and what it leaves to `--verify`, the stages it times, populate, lock, payload verification,
//! and the scaled fixture the cold-start measurements use.
use std::path::{Path, PathBuf};

use sparkplug_core::backend::{Backend, Buf, BufSlice, Dev, DeviceCaps, GraphId, KernelCall, MemClass, SpkDeviceInfo, StreamRead};
use sparkplug_core::error::BackendError;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorRole, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{RecipeId, Tokenizer};
use sparkplug_format::checksum::{blake3, crc32c};
use sparkplug_format::fixture::{self, Scale};
use sparkplug_format::reader::{MlockPolicy, OpenOptions, Validation, ROOM_BESIDE};
use sparkplug_format::tables::SectionKind;
use sparkplug_format::{verify, Artifact, FormatError, MemStore, MmapStore, ResidencyPolicy, Tekken};

fn tiny(dir: &Path) -> PathBuf {
    fixture::build_artifact(dir, 7, RecipeId::W25_INT4_MXFP8).unwrap().1.output
}

/// Re-seals a modified index region (index_blake3, header CRC, footer copy).
fn reseal(b: &mut [u8]) {
    let payload = u64::from_le_bytes(b[96..104].try_into().unwrap()) as usize;
    let footer = u64::from_le_bytes(b[216..224].try_into().unwrap()) as usize;
    let d = blake3(&b[4096..payload]);
    b[128..160].copy_from_slice(&d);
    let crc = crc32c(&b[..252]);
    b[252..256].copy_from_slice(&crc.to_le_bytes());
    b[footer + 16..footer + 20].copy_from_slice(&crc.to_le_bytes());
    let fcrc = crc32c(&b[footer..footer + 20]);
    b[footer + 20..footer + 24].copy_from_slice(&fcrc.to_le_bytes());
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn payload_bytes(art: &Artifact) -> u64 {
    art.sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).map(|s| s.bytes).sum()
}

/// The serving path trusts `index_blake3` for the metadata blobs and recomputes nothing else of
/// theirs; a full validation does. Damage to a blob is caught by both, through `index_blake3`.
#[test]
fn serving_validation_skips_only_the_metadata_section_checksums() {
    let dir = tempfile::tempdir().unwrap();
    let good = std::fs::read(tiny(dir.path())).unwrap();
    let (art, _) = Artifact::open(&tiny(dir.path())).unwrap();
    let st = art.header.section_table_offset as usize;
    let params = art.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaParams)).unwrap();

    // A writer that stored a wrong BLAKE3 for META_PARAMS, under a correct index digest.
    let mut b = good.clone();
    b[st + 64 * params + 32] ^= 1;
    reseal(&mut b);
    let p = write(dir.path(), "wrong-meta-digest.splug", &b);
    assert!(matches!(MemStore::from_bytes(&b), Err(FormatError::Checksum(m)) if m.contains("metadata section")));
    assert!(matches!(Artifact::open(&p), Err(FormatError::Checksum(_))), "the converter's reader is the full one");
    let full = OpenOptions { validation: Validation::Full, ..OpenOptions::default() };
    assert!(matches!(MmapStore::open_with(&p, full), Err(FormatError::Checksum(_))));
    let store = MmapStore::open(&p, ResidencyPolicy::Auto).unwrap();
    assert_eq!(store.metadata(MetaKind::Params).unwrap(), &good[art.sections[params].offset as usize..][..art.sections[params].bytes as usize]);

    // A flipped byte inside the blob itself: `index_blake3` is rule 2 on every path.
    let mut b = good.clone();
    b[art.sections[params].offset as usize + 3] ^= 0x20;
    let p = write(dir.path(), "damaged-blob.splug", &b);
    assert_eq!(MmapStore::open(&p, ResidencyPolicy::Auto).map(|_| ()), Err(FormatError::Checksum("index_blake3".into())));
    // And rule 1 still comes first.
    let mut b = good.clone();
    b[40] ^= 1;
    let p = write(dir.path(), "bad-header.splug", &b);
    assert!(matches!(MmapStore::open(&p, ResidencyPolicy::Auto), Err(FormatError::Checksum(m)) if m == "header_crc32c"));
    assert!(matches!(MmapStore::open(&write(dir.path(), "short.splug", &good[..good.len() - 4096]), ResidencyPolicy::Auto), Err(FormatError::Truncated(_))));
}

/// Lengths and offsets that would wrap or leave the payload are `Invalid` on both readers (a
/// table reaches these checks only under a valid `index_blake3`, so each case is re-sealed).
#[test]
fn hostile_table_entries_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = std::fs::read(tiny(dir.path())).unwrap();
    let (art, _) = Artifact::open(&tiny(dir.path())).unwrap();
    let (st, tt) = (art.header.section_table_offset as usize, art.header.tensor_table_offset as usize);
    let trunk = art.sections.iter().position(|s| s.kind() == Some(SectionKind::Trunk)).unwrap();
    let cases: [(&str, usize, u64); 4] = [
        ("tensor bytes that wrap", tt + 24, u64::MAX - 100),
        ("tensor offset near the end of the address space", tt + 16, u64::MAX - 4095),
        ("section bytes that wrap", st + 64 * trunk + 16, u64::MAX - 8),
        ("payload section inside the index region", st + 64 * trunk + 8, 0),
    ];
    for (what, at, value) in cases {
        let mut b = good.clone();
        b[at..at + 8].copy_from_slice(&value.to_le_bytes());
        reseal(&mut b);
        assert!(matches!(MemStore::from_bytes(&b), Err(FormatError::Invalid(_))), "{what}: full reader");
        let p = write(dir.path(), "hostile.splug", &b);
        assert!(matches!(MmapStore::open(&p, ResidencyPolicy::Auto), Err(FormatError::Invalid(_))), "{what}: serving reader");
    }
}

fn resident(addr: u64, bytes: u64) -> (usize, usize) {
    let pages = (bytes as usize).div_ceil(4096);
    let mut vec = vec![0u8; pages];
    // SAFETY: `[addr, addr + bytes)` is a live mapping of the store the caller holds; `vec` has one byte per page.
    let rc = unsafe { libc::mincore(addr as *mut libc::c_void, bytes as usize, vec.as_mut_ptr()) };
    assert_eq!(rc, 0, "mincore: {}", std::io::Error::last_os_error());
    (vec.iter().filter(|&&v| v & 1 == 1).count(), pages)
}

/// Whether a page of `[addr, addr + bytes)` is in a part of a mapping that is locked in memory (`lo` of its `VmFlags`).
fn locked(addr: u64, bytes: u64) -> bool {
    let mut inside = false;
    std::fs::read_to_string("/proc/self/smaps").unwrap().lines().any(|line| {
        let first = line.split_whitespace().next().unwrap_or("");
        let ends = first.split_once('-').and_then(|(a, b)| Some((u64::from_str_radix(a, 16).ok()?, u64::from_str_radix(b, 16).ok()?)));
        if let Some((from, to)) = ends {
            inside = from < addr + bytes && to > addr;
        }
        inside && first == "VmFlags:" && line.split_whitespace().any(|f| f == "lo")
    })
}

/// The host tier's load: every stage is timed, the payload is populated from a shared queue of
/// chunks, and the report is consistent with itself.
#[test]
fn host_load_reports_each_stage_and_populates_the_payload() {
    let dir = tempfile::tempdir().unwrap();
    // Two extra sections of 70 MiB: more than one populate chunk per section (holes: no disk blocks).
    let scaled = dir.path().join("scaled.splug");
    fixture::inflate(&tiny(dir.path()), &scaled, Scale { index_bytes: 4 << 20, extra_sections: 2, extra_section_bytes: 70 << 20, materialize: false }).unwrap();
    for threads in [1usize, 3, 8, 64] {
        let (store, rep) = MmapStore::open_host(&scaled, OpenOptions { populate_threads: threads, ..OpenOptions::default() }).unwrap();
        let art = store.artifact();
        assert_eq!(rep.residency, "host");
        assert_eq!(store.residency(), Residency::HostOnly);
        assert_eq!(rep.index_bytes, art.header.payload_offset - 4096);
        assert_eq!(rep.index_bytes, (4 << 20) - 4096);
        assert!(rep.verify_s > 0.0 && rep.map_s >= rep.verify_s, "{rep:?}");
        assert!(rep.populate_s > 0.0 && rep.total_s >= rep.map_s + rep.populate_s - 1e-9, "{rep:?}");
        assert_eq!((rep.mlocked_bytes, rep.device_bytes, rep.pinned_bytes, rep.zero_copy_bytes), (0, 0, 0, 0), "auto locks nothing on the host tier");
        for s in art.sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta()) && s.bytes > 0) {
            let (present, pages) = resident(store.bytes().as_ptr() as u64 + s.offset, s.bytes);
            assert_eq!(present, pages, "{threads} threads: section at {} is fully in the page cache after the load", s.offset);
        }
        assert!(rep.pmd_mapped_bytes <= art.header.file_bytes);
    }
    // Without populate nothing is timed for it, and the store serves the same bytes.
    let lazy = OpenOptions { populate: false, measure_pmd: false, ..OpenOptions::default() };
    let (store, rep) = MmapStore::open_host(&scaled, lazy).unwrap();
    assert_eq!((rep.populate_s, rep.pmd_mapped_bytes), (0.0, 0));
    let reference = MemStore::open(&tiny(dir.path())).unwrap();
    for role in [TensorRole::EmbedTok, TensorRole::HeadInt4, TensorRole::FinalNorm] {
        assert_eq!(store.tensor(role, None).unwrap().host, reference.tensor(role, None).unwrap().host, "{role:?}");
    }
}

/// `prepare` needs no backend; `place_on` finishes on one. Together they are `open_on`.
#[test]
fn prepare_then_place_is_open_on() {
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let opts = OpenOptions::default();
    let (prepared, rep) = MmapStore::prepare(&path, &opts).unwrap();
    assert!(rep.verify_s > 0.0 && rep.populate_s == 0.0, "prepare stops before step 5: {rep:?}");
    // The tokenizer needs only the prepared mapping: it can be built beside the device work.
    let tok = Tekken::from_store(&prepared).unwrap();
    assert_eq!(tok.special("[INST]"), Some(3));
    let mut backend = ReferenceBackend::new();
    let (placed, rep2) = prepared.place_on(opts, &mut backend, rep.clone()).unwrap();
    assert!(rep2.total_s >= rep.total_s && rep2.populate_s > 0.0);
    let (direct, _) = MmapStore::open_on(&path, opts, &mut backend).unwrap();
    assert_eq!(placed.tensors(), direct.tensors());
    assert_eq!(placed.tensor(TensorRole::EmbedTok, None).unwrap().host, direct.tensor(TensorRole::EmbedTok, None).unwrap().host);

    // A device tier on a backend without a device is refused before the file is looked at.
    for tier in [ResidencyPolicy::Device, ResidencyPolicy::Registered, ResidencyPolicy::Pageable, ResidencyPolicy::Pinned, ResidencyPolicy::Hybrid] {
        let o = OpenOptions { residency: tier, ..OpenOptions::default() };
        assert!(matches!(MmapStore::open_on(Path::new("/nonexistent/x.splug"), o, &mut backend), Err(FormatError::Unsupported(_))), "{tier:?}");
        assert!(matches!(MmapStore::open_with(&path, o), Err(FormatError::Unsupported(_))), "{tier:?}");
        let (prepared, rep) = MmapStore::prepare(&path, &o).unwrap();
        assert!(matches!(prepared.place_on(o, &mut backend, rep), Err(FormatError::Unsupported(_))), "{tier:?}");
    }
    assert!(matches!(MmapStore::open_on(Path::new("/nonexistent/x.splug"), opts, &mut backend), Err(FormatError::Io(_))));
}

/// A device that reads the host's page tables, on the reference backend: the copy kernel stores what
/// it reads, except that each of the first `damaged` copies comes out with one bit flipped.
struct FlakyDevice {
    inner: ReferenceBackend,
    damaged: usize,
    copies: usize,
    /// The copy, counted from 0, that the device refuses.
    refuses: Option<usize>,
    /// Another mapping of the file: address and bytes. Of each copy, `launches` has its bytes and the pages of the
    /// file in memory when it began, and whether its own pages were locked.
    watch: Option<(u64, u64)>,
    launches: Vec<(u64, usize, bool)>,
}

impl FlakyDevice {
    fn new(damaged: usize) -> FlakyDevice {
        FlakyDevice { inner: ReferenceBackend::new(), damaged, copies: 0, refuses: None, watch: None, launches: vec![] }
    }
}

impl Backend for FlakyDevice {
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        // SAFETY: a record of integers and bytes, for which zero is a value.
        let info: SpkDeviceInfo = unsafe { std::mem::zeroed() };
        Some(SpkDeviceInfo { pageable_memory_access: 1, pageable_uses_host_page_tables: 1, ..info })
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        if let Some((addr, len)) = self.watch {
            self.launches.push((bytes, resident(addr, len).0, locked(src, bytes)));
        }
        if self.refuses == Some(self.copies) {
            return Err(BackendError::Device("refused".into()));
        }
        // SAFETY: the loader passes a range of its own mapping.
        let mut data = unsafe { std::slice::from_raw_parts(src as *const u8, bytes as usize) }.to_vec();
        if self.copies < self.damaged {
            data[0] ^= 0x40;
        }
        self.copies += 1;
        self.inner.write(dst, &data)?;
        Ok(Some(StreamRead { seconds: 0.0, checksum: 0 }))
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        let mut data = vec![0u8; bytes as usize];
        self.inner.read(dev, &mut data)?;
        Ok(Some(crc32c(&data)))
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.inner.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
}

/// Weights are copied into device memory once and never read by the host again: the loader holds
/// every copy against the artifact's checksums, repeats a damaged one, and gives up on a device
/// that damages it again.
#[test]
fn a_damaged_device_copy_is_repeated_and_then_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let opts = OpenOptions { residency: ResidencyPolicy::Device, ..OpenOptions::default() };
    let sections = |damaged: usize| {
        let mut device = FlakyDevice::new(damaged);
        let opened = MmapStore::open_on(&path, opts, &mut device);
        (opened, device)
    };
    let (sound, device) = sections(0);
    let copies = device.copies;
    let n_sections = sound.unwrap().0.artifact().sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).count();
    assert_eq!(copies, n_sections, "a sound copy is made once");

    let (repaired, mut device) = sections(1);
    let (store, rep) = repaired.unwrap();
    assert_eq!((device.copies, rep.residency), (copies + 1, "device"));
    for t in store.tensors() {
        let v = store.tensor(t.role().unwrap(), (t.layer != LAYER_GLOBAL).then_some(t.layer)).unwrap();
        let mut on_device = vec![0u8; t.bytes as usize];
        device.read(v.device_addr, &mut on_device).unwrap();
        assert_eq!(crc32c(&on_device), t.crc32c, "{}", t.name);
    }

    let (refused, _) = sections(usize::MAX);
    assert!(matches!(refused, Err(FormatError::Checksum(ref m)) if m.contains("damaged copy of tensor")), "{:?}", refused.err());
}

fn vm_lck_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmLck:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 1024
}

/// `--mlock on` locks the payload (`mlock2(MLOCK_ONFAULT)`) or fails naming the limit.
#[test]
fn mlock_on_locks_the_payload_or_says_why_not() {
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let before = vm_lck_bytes();
    match MmapStore::open_host(&path, OpenOptions { mlock: MlockPolicy::On, ..OpenOptions::default() }) {
        Ok((store, rep)) => {
            let want = payload_bytes(store.artifact());
            assert_eq!(rep.mlocked_bytes, want);
            assert!(vm_lck_bytes() >= before + want, "VmLck grew by the payload: {} → {}", before, vm_lck_bytes());
            drop(store);
        }
        Err(FormatError::Io(m)) => assert!(m.contains("mlock2") && m.contains("RLIMIT_MEMLOCK"), "{m}"),
        Err(e) => panic!("unexpected error {e}"),
    }
    let (_store, rep) = MmapStore::open_host(&path, OpenOptions { mlock: MlockPolicy::Off, ..OpenOptions::default() }).unwrap();
    assert_eq!(rep.mlocked_bytes, 0);
    assert_eq!(MlockPolicy::from_name("on"), Some(MlockPolicy::On));
    assert_eq!(MlockPolicy::from_name("auto"), Some(MlockPolicy::Auto));
    assert_eq!(MlockPolicy::from_name("yes"), None);
}

/// Payload damage is not looked for on the serving path; `verify_payload` finds it through the
/// mapping, per section and per tensor.
#[test]
fn verify_payload_finds_what_the_serving_path_does_not_look_for() {
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let good = std::fs::read(&path).unwrap();
    let checked = OpenOptions { verify_payload: true, ..OpenOptions::default() };
    let (store, rep) = MmapStore::open_host(&path, checked).unwrap();
    assert!(rep.verify_payload_s > 0.0 && rep.total_s >= rep.map_s + rep.verify_payload_s - 1e-9);
    assert_eq!(store.verify_payload().unwrap(), payload_bytes(store.artifact()));
    let lm = store.artifact().by_name("head.lm").unwrap().clone();
    drop(store);

    let mut b = good.clone();
    b[lm.offset as usize + 1000] ^= 1;
    let bad = write(dir.path(), "payload-bit.splug", &b);
    MmapStore::open(&bad, ResidencyPolicy::Auto).unwrap();
    assert!(matches!(MmapStore::open_with(&bad, checked), Err(FormatError::Checksum(m)) if m.contains("BLAKE3")));
    // The same answer as the converter's verifier.
    assert!(matches!(verify(&bad, None), Err(FormatError::Checksum(_))));
}

/// The scaled fixture is a conforming artifact with the source's tensors, a larger index and
/// more payload; sparse unless materialised.
#[test]
fn inflate_writes_a_conforming_scaled_artifact() {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir().unwrap();
    let src = tiny(dir.path());
    let (small, _) = Artifact::open(&src).unwrap();
    for (name, scale) in [
        ("holes.splug", Scale { index_bytes: 6 << 20, extra_sections: 3, extra_section_bytes: 4 << 20, materialize: false }),
        ("noise.splug", Scale { index_bytes: 0, extra_sections: 1, extra_section_bytes: (2 << 20) + 1, materialize: true }),
    ] {
        let dst = dir.path().join(name);
        let file_bytes = fixture::inflate(&src, &dst, scale).unwrap();
        let meta = std::fs::metadata(&dst).unwrap();
        assert_eq!(meta.len(), file_bytes);
        let report = verify(&dst, None).unwrap();
        assert_eq!(report.sections, small.sections.len() + scale.extra_sections as usize);
        let (art, _) = Artifact::open(&dst).unwrap();
        assert_eq!(art.header.payload_offset, scale.index_bytes.max(small.header.payload_offset).next_multiple_of(2 << 20));
        assert_eq!((art.header.arch_id, art.header.recipe_id, art.tensors.len()), (small.header.arch_id, small.header.recipe_id, small.tensors.len()));
        assert_ne!(art.header.uuid, small.header.uuid, "a different payload is a different artifact");
        let extra = art.sections.last().unwrap();
        assert_eq!((extra.kind(), extra.bytes), (Some(SectionKind::Experts), scale.extra_section_bytes.next_multiple_of(2 << 20)));
        if scale.materialize {
            assert!(meta.blocks() * 512 >= extra.bytes, "noise occupies disk blocks");
        } else {
            assert!(meta.blocks() * 512 < file_bytes - 3 * extra.bytes + (1 << 20), "the extra sections are holes: {} blocks", meta.blocks());
            let tok = art.meta_section(MetaKind::TokenizerJson).unwrap();
            assert!(tok.bytes > 3 << 20, "the tokenizer blob carries the index padding, so a full validation hashes it");
        }
        // The same model: every tensor byte, and the tokenizer.
        let (a, b) = (MmapStore::open(&src, ResidencyPolicy::Auto).unwrap(), MmapStore::open(&dst, ResidencyPolicy::Auto).unwrap());
        for t in a.tensors() {
            let role = b.tensors().iter().find(|x| x.name == t.name).unwrap();
            assert_eq!(
                (role.bytes, role.crc32c, role.offset - art.header.payload_offset),
                (t.bytes, t.crc32c, t.offset - small.header.payload_offset),
                "{}",
                t.name
            );
        }
        assert_eq!(a.tensor(TensorRole::HeadInt4, None).unwrap().host, b.tensor(TensorRole::HeadInt4, None).unwrap().host);
        assert_eq!(Tekken::from_store(&b).unwrap().vocab_size(), fixture::VOCAB as u32);
    }
}

/// An artifact with two sections of 70 MiB more, which are holes: no page of them is in memory before somebody reads it.
fn with_holes(dir: &Path) -> std::path::PathBuf {
    let scaled = dir.join("scaled.splug");
    fixture::inflate(&tiny(dir), &scaled, Scale { index_bytes: 4 << 20, extra_sections: 2, extra_section_bytes: 70 << 20, materialize: false }).unwrap();
    scaled
}

/// A file and its copy do not always fit into memory side by side. So the pages are read in only a little ahead of their
/// copy, 64 MiB in a launch, and not all at first: then they were gone again, and the copies waited for the drive.
#[test]
fn the_file_is_read_in_only_a_little_ahead_of_its_copy() {
    const MIB: u64 = 1 << 20;
    let dir = tempfile::tempdir().unwrap();
    let path = with_holes(dir.path());
    let file = std::fs::File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    // SAFETY: a new read-only mapping of a file that nobody changes; it stays until the process ends.
    let addr = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ, libc::MAP_SHARED, std::os::fd::AsRawFd::as_raw_fd(&file), 0) };
    assert_ne!(addr, libc::MAP_FAILED);
    let before = resident(addr as u64, len).0;
    assert!((before as u64) < 16 * MIB / 4096, "{before} pages of the holes were in memory before the load");
    for threads in [8, 1] {
        assert!(sparkplug_format::pagecache::drop_file(&file));
        let mut device = FlakyDevice { watch: Some((addr as u64, len)), ..FlakyDevice::new(0) };
        let opts = OpenOptions { residency: ResidencyPolicy::Device, populate_threads: threads, populate_ahead: 0, ..OpenOptions::default() };
        let (store, rep) = MmapStore::open_on(&path, opts, &mut device).unwrap();
        // The last bytes of a section, fewer than 16, are written.
        let rest = rep.device_bytes - device.launches.iter().map(|l| l.0).sum::<u64>();
        assert!(rest < 16 * device.launches.len() as u64, "{threads} threads: {rest} bytes were not copied");
        let mut copied = 0;
        for (k, &(bytes, pages, _)) in device.launches.iter().enumerate() {
            assert!(bytes <= 64 * MIB, "{threads} threads: launch {k} reads {bytes} bytes");
            // What was copied, this chunk, and the index region with the small sections.
            let most = copied + bytes + 16 * MIB;
            assert!(
                pages as u64 * 4096 <= most,
                "{threads} threads: {pages} pages in memory at launch {k}, which is {} bytes ahead",
                pages as u64 * 4096 - copied
            );
            copied += bytes;
        }
        assert!(device.launches.len() > 4);
        drop(store);
    }
}

/// Where memory is short, what a launch reads stays in it until it was copied, unless `--mlock off` or `RLIMIT_MEMLOCK` forbids
/// that. A GPU that waits for a page from the drive cannot turn to another program, and the driver ends a load that keeps it
/// waiting for 4 s.
#[test]
fn what_is_about_to_be_copied_is_locked_until_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let path = with_holes(dir.path());
    // SAFETY: a record of two integers, which the call fills.
    let limit = unsafe {
        let mut l: libc::rlimit = std::mem::zeroed();
        assert_eq!(libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut l), 0);
        l.rlim_cur
    };
    for (mlock, available, damaged) in [(MlockPolicy::Auto, 0, 0), (MlockPolicy::Auto, 0, 1), (MlockPolicy::Off, 0, 0), (MlockPolicy::Auto, u64::MAX, 0)] {
        let mut device = FlakyDevice { watch: Some((0, 0)), ..FlakyDevice::new(damaged) };
        let opts = OpenOptions { residency: ResidencyPolicy::Device, mlock, available: Some(available), populate_ahead: 0, ..OpenOptions::default() };
        let (store, _) = MmapStore::open_on(&path, opts, &mut device).unwrap();
        let wanted = mlock != MlockPolicy::Off && available == 0;
        for (k, &(bytes, _, held)) in device.launches.iter().enumerate() {
            // One chunk is read in while the one before it is copied. A lower limit has room for small chunks only, and how many
            // of them depends on what is locked at that moment.
            let right = if !wanted || bytes > limit { !held } else { held || limit < 256 << 20 };
            assert!(right, "launch {k} of {bytes} bytes, locked: {held}, {mlock:?}, limit {limit}, {available} bytes available, {damaged} damaged copies");
        }
        assert!(!locked(store.bytes().as_ptr() as u64, store.bytes().len() as u64), "{mlock:?}: something is still locked");
    }
}

/// Where memory has no room for the file beside its copy, the loader gives back what it has copied until as much is free as the
/// start has yet to allocate, and no more. Else the driver has to wait until the kernel has made blocks it can use out of the
/// pages of files, and the kernel takes those that were used longest ago, which are copied next.
#[test]
fn what_was_copied_makes_room_for_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let path = with_holes(dir.path());
    let load = |available: u64, free: u64, beside: u64, drop_page_cache: bool| {
        let opts =
            OpenOptions { residency: ResidencyPolicy::Device, available: Some(available), free: Some(free), beside, drop_page_cache, ..OpenOptions::default() };
        let (store, rep) = MmapStore::open_on(&path, opts, &mut FlakyDevice::new(0)).unwrap();
        let base = store.bytes().as_ptr() as u64;
        let sections = store.artifact().sections.iter().filter(|s| s.bytes > 0 && s.kind().is_some_and(|k| !k.is_meta()));
        let there: Vec<(u64, (usize, usize))> = sections.map(|s| (s.bytes, resident(base + s.offset, s.bytes))).collect();
        (there, rep.device_bytes)
    };
    // The kernel gives a piece of 2 MiB back as a whole or not at all, so only the two sections of 70 MiB say something.
    let large = |bytes: u64| bytes > 64 << 20;
    let (all, bytes) = load(u64::MAX, 0, ROOM_BESIDE, false);
    let at: Vec<usize> = (0..all.len()).filter(|&k| large(all[k].0)).collect();
    assert_eq!(at.len(), 2);
    let after = |k: usize| all[k + 1..].iter().map(|s| s.0).sum::<u64>();
    for beside in [ROOM_BESIDE, 3 << 30] {
        let enough = 2 * bytes + beside;
        for (available, free, drop_page_cache, gone) in [
            (enough, 0, false, [false, false]),
            (enough - 1, u64::MAX, false, [false, false]),
            (enough - 1, after(at[0]) + beside, false, [false, false]),
            (enough - 1, after(at[0]) + beside - 1, false, [true, false]),
            (enough - 1, after(at[1]) + beside - 1, false, [true, true]),
            (enough - 1, 0, false, [true, true]),
            (enough, u64::MAX, true, [true, true]),
        ] {
            let (there, _) = load(available, free, beside, drop_page_cache);
            for (&k, gone) in at.iter().zip(gone) {
                let (pages, of) = there[k].1;
                let as_it_should = if gone { pages < of / 10 } else { pages == of };
                assert!(as_it_should, "{available} bytes available, {free} free, {beside} beside, section {k}: {pages} of its {of} pages are there");
            }
        }
    }
    // Not much more than is missing, or the next start has to read it all from the drive again: what is missing, and half of
    // what the start has yet to allocate.
    let until = |k: usize| all[..k].iter().map(|s| s.0).sum::<u64>();
    for (may_go, gone) in [(until(at[0]), [false, false]), (until(at[0]) + 1, [true, false]), (until(at[1]), [true, false]), (until(at[1]) + 1, [true, true])] {
        let (beside, missing) = (2, may_go - 1);
        let (there, _) = load(2 * bytes + beside - missing, 0, beside, false);
        let left: Vec<bool> = at.iter().map(|&k| there[k].1 .0 == there[k].1 .1).collect();
        assert_eq!(left, gone.map(|gone| !gone), "{may_go} bytes may go");
    }
}

/// A load that fails while threads still wait to read on ends, with the reason.
#[test]
fn a_load_that_fails_with_the_file_half_read_ends() {
    let dir = tempfile::tempdir().unwrap();
    let path = with_holes(dir.path());
    let opts = OpenOptions { residency: ResidencyPolicy::Device, populate_ahead: 0, ..OpenOptions::default() };
    let mut device = FlakyDevice { refuses: Some(1), ..FlakyDevice::new(0) };
    let refused = MmapStore::open_on(&path, opts, &mut device).map(|_| ());
    assert!(matches!(&refused, Err(FormatError::Device(m)) if m.contains("refused")), "{refused:?}");
    assert_eq!(device.inner.mem().allocated_bytes(), 0);

    // The file gets shorter behind the reader's back: an error of the file, not a signal.
    let (prepared, rep) = MmapStore::prepare(&path, &opts).unwrap();
    let sections = prepared.section_ranges();
    let cut = sections.iter().map(|(_, addr, _)| addr - prepared.bytes().as_ptr() as u64).max().unwrap();
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(cut).unwrap();
    let mut device = FlakyDevice::new(0);
    let short = prepared.place_on(opts, &mut device, rep).map(|_| ());
    assert!(matches!(&short, Err(FormatError::Io(m)) if m.contains("MADV_POPULATE_READ")), "{short:?}");
    assert!(device.copies > 2, "it had taken memory for several sections");
    assert_eq!(device.inner.mem().allocated_bytes(), 0);
}

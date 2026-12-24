//! Headers and tables that say anything: an artifact and a SafeTensors shard with random damage in the records that
//! place their bytes, sealed again so that no checksum stops them first. A reader refuses such a file or serves what
//! is in it. It does not panic, it reads nothing outside the file, and it takes no more memory than the file has.
//!
//! What it may accept is judged here by rules of the test's own, on whole numbers that do not overflow.
//! `FORMAT_FUZZ=n` tries n times as many files, and `FORMAT_SEED` others.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashSet;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use sparkplug_core::weights::{MetaKind, TensorFormat, WeightStore};
use sparkplug_core::RecipeId;
use sparkplug_format::checksum::{blake3, crc32c};
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::{self, Rng};
use sparkplug_format::reader::{OpenOptions, Validation};
use sparkplug_format::toktab::TokTab;
use sparkplug_format::{verify, Artifact, FormatError, MmapStore};

/// The system's allocator. It notes the largest block that it was asked for.
struct Noting;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes on to `System` as it came.
unsafe impl GlobalAlloc for Noting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        LARGEST.fetch_max(size, Relaxed);
        System.realloc(p, l, size)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOCATOR: Noting = Noting;

/// One test at a time: they share the note of the largest block.
static ALONE: Mutex<()> = Mutex::new(());

fn setting(name: &str, otherwise: u64) -> u64 {
    std::env::var(name).ok().map_or(otherwise, |v| v.parse().unwrap_or_else(|_| panic!("{name} is a number")))
}

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// The first and the last bytes of an artifact, which are all that its index checks read. The payload between them is
/// as in the file on the disk.
#[derive(Clone)]
struct Head {
    /// `[0, payload_offset)`.
    index: Vec<u8>,
    footer: Vec<u8>,
    footer_at: u64,
    file_len: u64,
}

impl Head {
    fn of(file: &[u8]) -> Head {
        let (payload, footer_at) = (u64_at(file, 96) as usize, u64_at(file, 216));
        Head { index: file[..payload].to_vec(), footer: file[footer_at as usize..].to_vec(), footer_at, file_len: file.len() as u64 }
    }

    /// Every checksum of the index and the footer over what is there now.
    fn seal(&mut self) {
        // The digest covers what the header calls the index, if this is what was read.
        let end = u64_at(&self.index, 96);
        if (4096..=self.index.len() as u64).contains(&end) {
            let digest = blake3(&self.index[4096..end as usize]);
            self.index[128..160].copy_from_slice(&digest);
        }
        let crc = crc32c(&self.index[..252]).to_le_bytes();
        self.index[252..256].copy_from_slice(&crc);
        self.footer[16..20].copy_from_slice(&crc);
        let crc = crc32c(&self.footer[..20]).to_le_bytes();
        self.footer[20..24].copy_from_slice(&crc);
    }

    /// The checksums of the metadata sections as well, which a sealed index has over its blobs.
    fn seal_sections(&mut self) {
        let (table, n) = (u64_at(&self.index, 48) as usize, u64_at(&self.index, 56) as u32 as usize);
        // The fields that say where the table is may be damaged too.
        let end = self.index.len() - 64;
        for at in (0..n).map(|i| table.saturating_add(64 * i)).take_while(|&at| at < end) {
            let (kind, off, len) = (u64_at(&self.index, at) as u32, u64_at(&self.index, at + 8), u64_at(&self.index, at + 16));
            let Some(blob) = off.checked_add(len).and_then(|end| self.index.get(off as usize..end as usize)) else { continue };
            if (1..16).contains(&kind) {
                let (crc, digest) = (crc32c(blob).to_le_bytes(), blake3(blob));
                self.index[at + 24..at + 28].copy_from_slice(&crc);
                self.index[at + 32..at + 64].copy_from_slice(&digest);
            }
        }
    }

    /// Reads it as a file of `file_len` bytes. A read outside of it fails the test: the reader has been told the length.
    fn parse(&self) -> Result<Artifact, FormatError> {
        Artifact::parse(self.file_len, &mut |off, n| {
            let end = off.checked_add(n as u64).filter(|&end| end <= self.file_len);
            let end = end.unwrap_or_else(|| panic!("reads {n} bytes from {off} of {}", self.file_len));
            // What lies in the payload is zeros here.
            let mut out = vec![0; n];
            for (from, bytes) in [(0, &self.index), (self.footer_at, &self.footer)] {
                let (a, b) = (off.max(from), end.min(from + bytes.len() as u64));
                if a < b {
                    out[(a - off) as usize..(b - off) as usize].copy_from_slice(&bytes[(a - from) as usize..(b - from) as usize]);
                }
            }
            Ok(out)
        })
    }
}

/// A number that one of a record's fields does not expect, or does: next to what it was, next to a power of two, a
/// place or a length of the file, or any at all.
fn odd(rng: &mut Rng, was: u64, places: &[u64]) -> u64 {
    let near = |rng: &mut Rng, v: u64| match below(rng, 6) {
        0 => v.wrapping_add(1),
        1 => v.wrapping_sub(1),
        2 => v.wrapping_add(4096),
        3 => v.wrapping_sub(4096),
        _ => v,
    };
    match below(rng, 8) {
        0 => 0,
        1 => near(rng, was),
        2 => {
            let v = 1 << below(rng, 64);
            near(rng, v)
        }
        3 => near(rng, u64::MAX),
        4 | 5 => {
            let v = places[below(rng, places.len())];
            near(rng, v)
        }
        6 => was.wrapping_mul(1 << below(rng, 6)),
        _ => rng.next_u64() >> below(rng, 64),
    }
}

/// The fields of the header, of a section and of a tensor: where each begins and how many bytes it has.
const HEADER: [(usize, usize); 21] = [
    (8, 4),
    (12, 4),
    (16, 4),
    (20, 4),
    (24, 8),
    (32, 8),
    (40, 4),
    (44, 4),
    (48, 8),
    (56, 4),
    (60, 4),
    (64, 8),
    (72, 4),
    (76, 4),
    (80, 8),
    (88, 8),
    (96, 8),
    (104, 8),
    (112, 4),
    (116, 4),
    (120, 4),
];
const SECTION: [(usize, usize); 6] = [(0, 4), (4, 4), (8, 8), (16, 8), (24, 4), (28, 4)];
const TENSOR: [(usize, usize); 23] = [
    (0, 4),
    (4, 2),
    (6, 2),
    (8, 2),
    (10, 2),
    (12, 2),
    (14, 2),
    (16, 8),
    (24, 8),
    (32, 4),
    (36, 4),
    (40, 4),
    (44, 4),
    (48, 4),
    (52, 4),
    (56, 8),
    (64, 8),
    (72, 8),
    (80, 8),
    (88, 8),
    (96, 8),
    (104, 4),
    (108, 4),
];

fn put(b: &mut [u8], (at, n): (usize, usize), v: u64) {
    if let Some(field) = b.get_mut(at..at + n) {
        field.copy_from_slice(&v.to_le_bytes()[..n]);
    }
}

fn get(b: &[u8], (at, n): (usize, usize)) -> u64 {
    let mut v = [0; 8];
    if let Some(field) = b.get(at..at + n) {
        v[..n].copy_from_slice(field);
    }
    u64::from_le_bytes(v)
}

/// One to three things that are wrong with `good`. With its places, a field may well point at another record.
fn damage(rng: &mut Rng, good: &Head) -> Head {
    let mut h = good.clone();
    let art = good.parse().expect("the file it begins with");
    let mut places = vec![good.file_len, good.footer_at, art.header.payload_offset, 4096];
    places.extend(art.sections.iter().flat_map(|s| [s.offset, s.bytes, s.offset + s.bytes]));
    places.extend((0..4).map(|_| &art.tensors[below(rng, art.tensors.len())]).flat_map(|t| [t.offset, t.bytes, t.offset + t.bytes]));
    let (sections, tensors) = (art.header.section_table_offset as usize, art.header.tensor_table_offset as usize);
    let strings = art.header.string_table_offset as usize..(art.header.string_table_offset + art.header.string_table_bytes) as usize;
    for _ in 0..1 + below(rng, 3) {
        let section = sections + 64 * below(rng, art.sections.len());
        let tensor = tensors + 128 * below(rng, art.tensors.len());
        match below(rng, 16) {
            0..=3 => {
                let f = HEADER[below(rng, HEADER.len())];
                let v = odd(rng, get(&h.index, f), &places);
                put(&mut h.index, f, v);
            }
            4..=7 => {
                let (at, n) = SECTION[below(rng, SECTION.len())];
                let v = odd(rng, get(&h.index, (section + at, n)), &places);
                put(&mut h.index, (section + at, n), v);
            }
            8..=11 => {
                let (at, n) = TENSOR[below(rng, TENSOR.len())];
                let v = odd(rng, get(&h.index, (tensor + at, n)), &places);
                put(&mut h.index, (tensor + at, n), v);
            }
            // One record in the place of another.
            12 => {
                let other = tensors + 128 * below(rng, art.tensors.len());
                h.index.copy_within(other..other + 128, tensor);
            }
            13 => {
                let other = sections + 64 * below(rng, art.sections.len());
                h.index.copy_within(other..other + 64, section);
            }
            14 => h.index[strings.start + below(rng, strings.len())] = rng.next_u64() as u8,
            // The file is shorter or longer than it was, and its header may know.
            _ => {
                h.file_len = match below(rng, 3) {
                    0 => below(rng, 8192) as u64,
                    1 => good.file_len - below(rng, good.footer.len()) as u64,
                    _ => good.file_len + below(rng, 8192) as u64,
                };
                if below(rng, 2) == 0 {
                    let len = h.file_len;
                    put(&mut h.index, (24, 8), len);
                    put(&mut h.footer, (8, 8), len);
                }
            }
        }
    }
    h
}

/// Whether what was accepted lies where it says: every section and tensor inside the file and to itself, each tensor
/// in its section, and its rows as many bytes as it has.
fn holds(a: &Artifact, file_len: u64) -> Result<(), String> {
    let end = |off: u64, len: u64| u128::from(off) + u128::from(len);
    let h = &a.header;
    let (payload, footer) = (h.payload_offset, u128::from(h.footer_offset));
    if h.file_bytes != file_len || end(h.footer_offset, 64) > u128::from(file_len) || !(4096..=h.footer_offset).contains(&payload) {
        return Err("the header's own places".into());
    }
    for (i, s) in a.sections.iter().enumerate() {
        let known = s.kind().is_some();
        let bound = if s.kind().is_some_and(|k| k.is_meta()) { u128::from(payload) } else { footer };
        if (known || s.bytes > 0) && (s.offset < 4096 || end(s.offset, s.bytes) > bound) {
            return Err(format!("section {i} is outside"));
        }
        for (j, t) in a.sections[..i].iter().enumerate() {
            if s.bytes > 0 && t.bytes > 0 && end(s.offset, 0) < end(t.offset, t.bytes) && end(t.offset, 0) < end(s.offset, s.bytes) {
                return Err(format!("sections {j} and {i} share bytes"));
            }
        }
    }
    let mut last = 0;
    let mut names = HashSet::new();
    for t in &a.tensors {
        let s = &a.sections[t.section_index as usize];
        if t.offset < s.offset || end(t.offset, t.bytes) > end(s.offset, s.bytes) || t.offset % 4096 != 0 {
            return Err(format!("{} is not in its section", t.name));
        }
        if u128::from(t.offset) < last {
            return Err(format!("{} lies in the one before", t.name));
        }
        last = end(t.offset, t.bytes);
        if !names.insert(&t.name) {
            return Err(format!("{} is there twice", t.name));
        }
        let rows = match t.format() {
            Some(f) if f.is_tiled() && t.tile_rows == 0 => return Err(format!("{} has tiles of no rows", t.name)),
            Some(f) if f.is_tiled() => Some(u128::from(t.shape[0]) / u128::from(t.tile_rows)),
            Some(f) if f.is_expert() => Some(u128::from(t.shape[0])),
            _ => None,
        };
        if rows.is_some_and(|n| n * u128::from(t.stride_bytes) != u128::from(t.bytes)) {
            return Err(format!("{} has other bytes than its rows", t.name));
        }
        if t.format() == Some(TensorFormat::RawE4M3) && !(f32::from_bits(t.aux as u32) > 0.0 && t.aux <= u64::from(u32::MAX)) {
            return Err(format!("{} has no scale", t.name));
        }
    }
    Ok(())
}

/// Everything that a store gives out. A range that is not in the file panics, or faults.
fn used(store: &dyn WeightStore) -> u64 {
    let mut sum = store.payload_region().bytes;
    for t in store.tensors() {
        if let Some(role) = t.role() {
            let v = store.tensor(role, Some(t.layer)).expect("a tensor of the table");
            assert_eq!(v.host.len() as u64, v.desc.bytes);
            sum += v.host.first().copied().map_or(0, u64::from) + v.host.last().copied().map_or(0, u64::from);
        }
    }
    for kind in [MetaKind::Params, MetaKind::TokenizerJson, MetaKind::TokTab, MetaKind::Provenance] {
        sum += store.metadata(kind).map_or(0, |b| b.len() as u64);
    }
    sum
}

#[test]
fn an_artifact_with_damaged_tables_is_refused_or_holds_what_it_says() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng::new(setting("FORMAT_SEED", 1));
    let (mut refused, mut accepted) = (0u64, 0u64);
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let sub = dir.path().join(recipe.name());
        std::fs::create_dir_all(&sub).unwrap();
        let path = fixture::build_artifact(&sub, 7, recipe).unwrap().1.output;
        let good = Head::of(&std::fs::read(&path).unwrap());
        holds(&good.parse().unwrap(), good.file_len).unwrap();
        for i in 0..400 * setting("FORMAT_FUZZ", 1) {
            let mut h = damage(&mut rng, &good);
            // One file in eight keeps the checksums that it had: they are what refuses it.
            let sealed = below(&mut rng, 8) != 0;
            if sealed {
                if below(&mut rng, 4) != 0 {
                    h.seal_sections();
                }
                h.seal();
            }
            LARGEST.store(0, Relaxed);
            let read = h.parse();
            let largest = LARGEST.load(Relaxed) as u64;
            // The index is read in one piece, as long as the header says that it is, and never longer than the file.
            let index = u64_at(&h.index, 96).min(h.file_len).max(good.index.len() as u64);
            assert!(largest <= 2 * index + (1 << 20), "{} {i}: a block of {largest} bytes for an index of {index}", recipe.name());
            match read {
                Ok(a) => {
                    holds(&a, h.file_len).unwrap_or_else(|why| panic!("{} {i}: accepted, and {why}", recipe.name()));
                    accepted += 1;
                }
                Err(_) => refused += 1,
            }
        }
    }
    println!("{refused} refused, {accepted} accepted");
    assert!(refused > 400 && accepted > 50, "{refused} refused, {accepted} accepted");
}

/// The same on the disk: the serving path goes on from the tables to the parameters and the inventory, and maps the
/// file. `verify` reads all of it.
#[test]
fn a_store_opens_a_damaged_artifact_only_if_all_of_it_can_be_read() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let path = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap().1.output;
    let whole = std::fs::read(&path).unwrap();
    let good = Head::of(&whole);
    let mut rng = Rng::new(setting("FORMAT_SEED", 1) ^ 0xD15C);
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    let options = OpenOptions { validation: Validation::Serving, ..OpenOptions::default() };
    let (mut refused, mut opened, mut verified) = (0u64, 0u64, 0u64);
    for i in 0..150 * setting("FORMAT_FUZZ", 1) {
        let mut h = damage(&mut rng, &good);
        h.seal_sections();
        h.seal();
        file.set_len(h.file_len).unwrap();
        file.write_all_at(&h.index[..h.index.len().min(h.file_len as usize)], 0).unwrap();
        let footer = &h.footer[..h.footer.len().min(h.file_len.saturating_sub(h.footer_at) as usize)];
        file.write_all_at(footer, h.footer_at.min(h.file_len)).unwrap();
        match MmapStore::open_with(&path, options) {
            Ok(store) => {
                opened += 1;
                std::hint::black_box(used(&store));
            }
            Err(FormatError::Io(m)) => panic!("{i}: a failure to read, and the file is whole: {m}"),
            Err(_) => refused += 1,
        }
        match verify(&path, None) {
            Ok(_) => verified += 1,
            Err(FormatError::Io(m)) => panic!("{i}: a failure to read, and the file is whole: {m}"),
            Err(_) => {}
        }
        // The payload is as it was unless the file was cut before its end.
        if h.file_len < good.file_len {
            let from = h.file_len.min(good.index.len() as u64) as usize;
            file.write_all_at(&whole[from..], from as u64).unwrap();
        }
    }
    println!("{refused} refused, {opened} opened, {verified} verified");
    assert!(refused > 60 && opened > 5 && verified <= opened, "{refused} refused, {opened} opened, {verified} verified");
}

/// The token table has offsets of its own. What it accepts gives out every token.
#[test]
fn a_damaged_token_table_is_refused_or_gives_out_every_token() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let good = TokTab::from_tekken_json(fixture::tekken_json().as_bytes()).unwrap().encode();
    let mut rng = Rng::new(setting("FORMAT_SEED", 1) ^ 0x70C);
    let (mut refused, mut accepted) = (0u64, 0u64);
    let fields = [(8, 4), (12, 4), (16, 4), (20, 4), (24, 8), (32, 8), (40, 8), (48, 8), (56, 4)];
    for _ in 0..20_000 * setting("FORMAT_FUZZ", 1) {
        let mut b = good.clone();
        let places = [good.len() as u64, u64_at(&good, 32), u64_at(&good, 40), u64_at(&good, 48)];
        for _ in 0..1 + below(&mut rng, 2) {
            match below(&mut rng, 4) {
                0 | 1 => {
                    let f = fields[below(&mut rng, fields.len())];
                    let v = odd(&mut rng, get(&b, f), &places);
                    put(&mut b, f, v);
                }
                // A word of the offsets, of the tokens or of the special tokens.
                2 => {
                    let at = 64 + below(&mut rng, (good.len() - 64) / 4) * 4;
                    let v = odd(&mut rng, get(&b, (at, 4)), &places);
                    put(&mut b, (at, 4), v);
                }
                _ => {
                    let len = below(&mut rng, good.len() + 8);
                    b.resize(len, 0);
                }
            }
        }
        if b.len() >= 64 {
            let crc = crc32c(&b[64..]).to_le_bytes();
            b[60..64].copy_from_slice(&crc);
        }
        LARGEST.store(0, Relaxed);
        let read = TokTab::decode(&b);
        let largest = LARGEST.load(Relaxed);
        // A special token's record of 64 bytes becomes a string and its place.
        assert!(largest <= 2 * b.len() + 4096, "a block of {largest} bytes for {}", b.len());
        match read {
            Ok(t) => {
                accepted += 1;
                let sum: usize = (0..t.n_regular()).map(|r| t.token(r).len()).sum();
                assert_eq!(sum, t.bytes.len());
                assert!(t.vocab_size() >= t.n_regular() && t.max_token_bytes() as usize <= sum);
            }
            Err(_) => refused += 1,
        }
    }
    println!("{refused} refused, {accepted} accepted");
    assert!(refused > 5000 && accepted > 500, "{refused} refused, {accepted} accepted");
}

// ---------------------------------------------------------------- SafeTensors

/// One tensor of a header, as numbers that need not fit in anything.
#[derive(Debug, Clone)]
struct Said {
    name: String,
    dtype: &'static str,
    shape: Vec<u128>,
    offsets: [u128; 2],
}

/// The types of the format with their bits, and one that is not known.
const TYPES: [(&str, u128); 8] = [("BOOL", 8), ("U8", 8), ("F4", 4), ("F6_E2M3", 6), ("BF16", 16), ("F32", 32), ("I64", 64), ("NEW", 0)];

/// Tensors that lie one after another from the first byte on, and how many bytes they take.
fn tensors(rng: &mut Rng) -> (Vec<Said>, u128) {
    let mut at = 0;
    let mut all: Vec<Said> = (0..below(rng, 6))
        .map(|i| {
            let (dtype, bits) = TYPES[below(rng, TYPES.len())];
            let mut shape: Vec<u128> = (0..below(rng, 4)).map(|_| below(rng, 6) as u128).collect();
            // A whole number of bytes.
            if bits < 8 {
                shape.push(4);
            }
            let n: u128 = shape.iter().product();
            let len = if bits == 0 { below(rng, 9) as u128 } else { n * bits / 8 };
            let begin = at;
            at += len;
            Said { name: format!("t{i}"), dtype, shape, offsets: [begin, at] }
        })
        .collect();
    // A header lists them in any order.
    for i in (1..all.len()).rev() {
        all.swap(i, below(rng, i + 1));
    }
    (all, at)
}

/// Whether `said` describes `data` bytes: every byte in one tensor, every tensor with the bytes it takes, every name
/// once, and no number that 64 bits do not hold.
fn describes(said: &[Said], data: u128) -> bool {
    let fits = |v: u128| v <= u128::from(u64::MAX);
    let mut by_place: Vec<&Said> = said.iter().collect();
    by_place.sort_by_key(|t| (t.offsets[0], t.offsets[1]));
    let mut at = 0;
    for t in &by_place {
        let [b, e] = t.offsets;
        if b != at || e < b || e > data {
            return false;
        }
        at = e;
        // The product without the zeros has to be a number as well: a reader that multiplies does not get past it.
        let Some(n) = t.shape.iter().filter(|d| **d > 0).try_fold(1u128, |n, d| n.checked_mul(*d).filter(|n| fits(*n))) else { return false };
        let n = if t.shape.contains(&0) { 0 } else { n };
        let bits = TYPES.iter().find(|(name, _)| *name == t.dtype).unwrap().1;
        if t.shape.iter().any(|d| !fits(*d)) || (bits > 0 && n * bits != (e - b) * 8) {
            return false;
        }
    }
    let names: HashSet<&str> = said.iter().map(|t| t.name.as_str()).collect();
    at == data && names.len() == said.len()
}

fn json(said: &[Said], rng: &mut Rng) -> String {
    let list = |v: &[u128]| v.iter().map(u128::to_string).collect::<Vec<_>>().join(",");
    let mut fields: Vec<String> = said
        .iter()
        .map(|t| {
            let mut f = [format!(r#""dtype":"{}""#, t.dtype), format!(r#""shape":[{}]"#, list(&t.shape)), format!(r#""data_offsets":[{}]"#, list(&t.offsets))];
            f.swap(0, below(rng, 3));
            format!(r#""{}":{{{}}}"#, t.name, f.join(","))
        })
        .collect();
    if below(rng, 2) == 0 {
        fields.insert(below(rng, fields.len() + 1), r#""__metadata__":{"format":"pt"}"#.into());
    }
    format!("{{{}}}", fields.join(","))
}

/// A shard whose header says one or two things that are wrong, or none, against the rules above. What is accepted gives
/// every tensor its own bytes.
#[test]
fn a_safetensors_header_is_accepted_if_it_describes_its_file_and_only_then() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("consolidated.safetensors");
    let mut rng = Rng::new(setting("FORMAT_SEED", 1) ^ 0x5AFE);
    let (mut refused, mut accepted, mut garbled) = (0u64, 0u64, 0u64);
    for i in 0..8000 * setting("FORMAT_FUZZ", 1) {
        let (mut said, bytes) = tensors(&mut rng);
        let mut data = bytes as usize;
        for _ in 0..below(&mut rng, 3) {
            if said.is_empty() || below(&mut rng, 8) == 0 {
                data = (data + 3).saturating_sub(below(&mut rng, 7));
                continue;
            }
            let (n, places) = (said.len(), [bytes as u64, 1 << 32, 1 << 63]);
            let other = said[below(&mut rng, n)].clone();
            let t = &mut said[below(&mut rng, n)];
            match below(&mut rng, 7) {
                0 | 1 => {
                    let k = below(&mut rng, 2);
                    t.offsets[k] = u128::from(odd(&mut rng, t.offsets[k] as u64, &places));
                }
                2 | 3 if !t.shape.is_empty() => {
                    let k = below(&mut rng, t.shape.len());
                    t.shape[k] = u128::from(odd(&mut rng, t.shape[k] as u64, &places));
                }
                // More than 64 bits hold.
                4 => t.offsets[1] += (1 + below(&mut rng, 3) as u128) << 64,
                5 => t.offsets = other.offsets,
                _ => t.name = other.name,
            }
        }
        let mut header = json(&said, &mut rng).into_bytes();
        // Now and then something that need not be JSON, or not of this kind.
        let garble = below(&mut rng, 6) == 0;
        if garble {
            for _ in 0..1 + below(&mut rng, 3) {
                let at = below(&mut rng, header.len());
                match below(&mut rng, 4) {
                    0 if header.len() > 1 => drop(header.remove(at)),
                    1 => header[at] = rng.next_u64() as u8,
                    2 => header.insert(at, b"{}[]\",:0-e.\\u"[below(&mut rng, 13)]),
                    _ => header.truncate(at.max(1)),
                }
            }
        }
        let content: Vec<u8> = (0..data).map(|k| (k * 7 + i as usize) as u8).collect();
        let len = if below(&mut rng, 12) == 0 { odd(&mut rng, header.len() as u64, &[data as u64]) } else { header.len() as u64 };
        let file = [&len.to_le_bytes()[..], &header, &content].concat();
        std::fs::write(&path, &file).unwrap();
        LARGEST.store(0, Relaxed);
        let read = Checkpoint::open(dir.path());
        let largest = LARGEST.load(Relaxed);
        assert!(largest <= 4 * file.len() + 65536, "{i}: a block of {largest} bytes for a file of {}", file.len());
        let text = String::from_utf8_lossy(&header);
        if !garble && len == header.len() as u64 {
            assert_eq!(read.is_ok(), describes(&said, data as u128), "{i}: {data} bytes, {text}\n{:?}", read.err());
        } else {
            garbled += 1;
        }
        match read {
            Ok(ck) => {
                accepted += 1;
                let mut bytes = 0;
                for (name, t) in &ck.tensors {
                    let b = ck.read(name).unwrap();
                    assert_eq!(b, file[t.start as usize..(t.start + t.len) as usize], "{i}: {name} of {text}");
                    bytes += b.len();
                    let rows = t.shape.first().copied().unwrap_or(0);
                    let r = rng.next_u64() % rows.saturating_add(2);
                    assert_eq!(ck.read_rows(name, r, 1).is_ok(), r < rows, "{i}: row {r} of {name} of {text}");
                    assert!(ck.read_rows(name, u64::MAX, 2).is_err());
                    let _ = ck.read_f32(name);
                }
                assert_eq!(bytes as u64, file.len() as u64 - 8 - len, "{i}: {text}");
            }
            Err(FormatError::Inventory(_)) => refused += 1,
            Err(e) => panic!("{i}: not an inventory error: {e}, {text}"),
        }
    }
    println!("{refused} refused, {accepted} accepted, {garbled} garbled");
    assert!(refused > 3000 && accepted > 2000, "{refused} refused, {accepted} accepted");
}
